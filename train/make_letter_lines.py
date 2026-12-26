# SPDX-License-Identifier: Apache-2.0
"""Makes lines for the reader from typed letters of 1890 to 1930, with text that volunteers have transcribed.

    python train/make_letter_lines.py [--pages 30000] [--hours 6] [--workers 3]

The Library of Congress asks everyone to stay below 150 images a minute, and blocks an address for an hour that
doesn't. It may refuse below that when it is busy, and it did so for 8 requests at once at 100 a minute. So this
takes 60 a minute, with at most 4 under way, as each picture takes about 4 seconds to come. All 31,626 pages would
take 9 hours, so `--hours` ends it earlier, and pages come in a random order so that what there is by then has some
of all folders. It waits long when it is refused. It can stop at any time: the next start goes on with the pages that
are missing. The result is DATA/lines/typed and typed-test.

The volunteers kept the lines of the pages, but nobody wrote down where a line is, nor whether a page is typed. So
the engine reads each page, and only lines that it reads much like the text there are kept. Handwriting drops out
by itself. The public benchmarks have pages of three other collections of the Library: Clara Barton, Theodore
Roosevelt and Joseph Holt. Never add those.
"""

import argparse
import csv
import http.client
import io
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from make_lines import SHARD, write  # noqa: E402
from make_scan_lines import Book, _state, match  # noqa: E402
from netra import known  # noqa: E402
from netra.charset import plain, to_charset  # noqa: E402
from netra.languages import RISE  # noqa: E402
from netra.paths import DATA  # noqa: E402
from netra.score import distance  # noqa: E402

SETS = "https://tile.loc.gov/storage-services/master/gdc/gdcdatasets/{0}/{0}.zip"
COLLECTIONS = {
    "2023446331": "National American Woman Suffrage Association Records",
    "2019667239": "Carrie Chapman Catt Papers",
}
NEVER = ("barton", "roosevelt", "rough rider", "holt")  # in benchmarks
LAST_YEAR = 1930
WIDTH = 1700  # pixels, about 200 dpi for a sheet of letter paper
A_MINUTE = 60
PAUSE = 65 * 60  # seconds after a refusal, as asking earlier starts their hour again
AT_ONCE = 4  # requests under way; each picture takes about 4 seconds to come, so one at a time gives only 15 a minute


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"}), timeout=60) as r:
        return r.read()


def clean(text: str) -> str:
    """What stands on the page, without most of what the volunteers say about it. A line that keeps a bracket gets
    no label."""
    text = re.sub(r"\[\*.*?\*\]", " ", text, flags=re.S)  # notes in the margin
    text = re.sub(r"\[+/?(?:underlined?|bold|italics?|centered?|typed?)\]+", "", text, flags=re.I)
    return to_charset(" ".join(text.split()))


def pages(folder: Path) -> list[tuple[str, str, str, str]]:
    """The name of each page that may be typed, train or test, its picture's address and its text."""
    csv.field_size_limit(10**9)
    found, keys = [], known.load()
    for number, name in COLLECTIONS.items():
        path = folder / f"{number}.zip"
        if not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(fetch(SETS.format(number)))
        with zipfile.ZipFile(path) as file:
            table = next(n for n in file.namelist() if n.endswith(".csv"))
            rows = list(csv.DictReader(io.TextIOWrapper(file.open(table), "utf-8", errors="replace")))
        for r in rows:
            text, years = r["Transcription"], [int(y) for y in re.findall(r"\b1[89]\d\d\b", r["Transcription"])]
            if any(n in (r["Campaign"] + r["Item"]).lower() for n in NEVER):
                continue
            if len(text) < 300 or text.count("[?") > 3 or max(years, default=0) > LAST_YEAR or 0 < max(years, default=0) < 1885:
                continue
            if known.page_in_benchmarks([text], keys):  # besides the campaigns that olmOCR-bench took its pages from
                continue
            split = "test" if random.Random(r["ItemId"]).random() < 0.05 else "train"
            address = re.sub(r"/full/[^/]*/", f"/full/{WIDTH},/", r["DownloadUrl"].replace("http:", "https:"))
            found.append((r["Asset"], split, address, clean(text)))
    random.Random(0).shuffle(found)
    return found


def lines_of(raw: bytes, text: str, models: str) -> tuple[list, int, int, int]:
    """The page's lines with their texts, how many lines it has, and the wrong and all characters of those kept."""
    import cv2
    import torch

    from netra import pipeline
    from netra.fastpage import FastPage

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    pipeline.Page = FastPage
    if not _state:
        _state["models"] = pipeline.Models(f"{models}/finder.ntr", f"{models}/reader.ntr")
    grey = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if grey is None:
        return [], 0, 0, 0
    page, found = FastPage(grey, 200), _state["models"].read(grey)
    lines, wrong, length = [], 0, 0
    for line, true in zip(found, match(Book(text), [x.text for x in found])):
        if true is None:
            continue
        crop = page.cut(line.place, RISE)
        if crop.shape[1] > 2048 or crop.shape[1] // 4 < len(true) * 1.1 + 1:
            continue
        lines.append((np.round(crop * 255).astype(np.uint8), true))
        wrong, length = wrong + distance(plain(true), plain(line.text)), length + len(true)
    return lines, len(found), wrong, length


class Library:
    """Gets pictures at the speed that the Library allows, several at a time. Requests start at most `a_minute`
    times a minute, however many are under way. A transfer that breaks off is tried once more. After three
    refusals in a row all requests wait `pause` seconds, and if the Library still refuses after that, it ends."""

    def __init__(self, a_minute: float, pause: float):
        self.gap, self.pause, self.next, self.refused = 60 / a_minute, pause, 0.0, 0
        self.paused, self.lock = False, threading.Lock()

    def start(self):
        """Waits for this request's turn."""
        with self.lock:
            now = time.time()
            self.next = max(self.next, now)
            wait, self.next = self.next - now, self.next + self.gap
        time.sleep(wait)

    def get(self, url: str) -> bytes | None:
        """The picture, nothing (b"") if there is none, or None if it wasn't to be had now."""
        for attempt in range(2):
            self.start()
            try:
                raw = fetch(url)
                problem = None if raw[:2] == b"\xff\xd8" else "no picture"
            except urllib.error.HTTPError as error:
                if error.code in (400, 404):
                    return b""
                problem = str(error)
            except (OSError, http.client.HTTPException) as error:
                problem = f"{type(error).__name__}: {error}"
                if attempt == 0:
                    continue
            break
        with self.lock:
            if problem is None:
                self.refused, self.paused = 0, False
                return raw
            self.refused += 1
            if self.refused < 3:
                return None
            if self.paused and self.refused >= 3 + AT_ONCE:
                raise SystemExit(f"the Library doesn't answer: {problem}")
            if not self.paused:
                # Requests that were under way when it began to refuse don't count.
                self.paused, self.refused = True, 3 - AT_ONCE
                self.next = max(self.next, time.time() + self.pause)
                print(f"refused ({problem}), so this waits {self.pause / 60:.0f} minutes", flush=True)
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="models")
    p.add_argument("--pages", type=int, default=100000)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--a-minute", type=float, default=A_MINUTE)
    p.add_argument("--pause", type=float, default=PAUSE)
    p.add_argument("--hours", type=float, default=0, help="after which no more pages are fetched; 0 for no end")
    a = p.parse_args()
    if a.a_minute > 140:
        p.error("the Library of Congress allows no more than 150 a minute")
    work = DATA / "letters"
    todo = pages(work)[: a.pages]
    folders = {"train": DATA / "lines" / "typed", "test": DATA / "lines" / "typed-test"}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    done_file = work / "done.txt"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    todo = [page for page in todo if page[0] not in done]
    random.Random(0).shuffle(todo)
    print(f"{len(todo)} pages to get, {len(done)} done before", flush=True)
    waiting, names, count, start = {"train": [], "test": []}, {"train": [], "test": []}, Counter(), time.time()
    library = Library(a.a_minute, a.pause)

    def flush(split: str):
        """Writes a shard, and only then says that its pages are done."""
        if waiting[split]:
            shard = len(list(folders[split].glob("*.npz")))
            write(folders[split] / f"{shard:05d}.npz", waiting[split], small=True)
        with open(done_file, "a") as f:
            f.write("".join(f"{name}\n" for name in names[split]))
        waiting[split], names[split] = [], []

    def take(name: str, split: str, job):
        lines, all_lines, wrong, length = job.result()
        waiting[split] += lines
        names[split].append(name)
        count.update(pages=1, typed=bool(lines), kept=len(lines), lines=all_lines, wrong=wrong, length=length)
        if len(waiting[split]) >= SHARD:
            flush(split)
        if count["pages"] % 100 == 0:
            print(f"{count['pages']} of {len(todo)} pages, {count['typed']} with lines, {count['kept']} of {count['lines']} lines, "
                  f"{count['wrong'] / max(count['length'], 1):.1%} read wrong, {time.time() - start:.0f} s", flush=True)

    with ProcessPoolExecutor(a.workers) as pool, ThreadPoolExecutor(AT_ONCE) as fetchers:
        jobs, coming, rest = [], deque(), iter(todo)
        while True:
            late = a.hours and time.time() - start > a.hours * 3600
            while not late and len(coming) < 2 * AT_ONCE and (page := next(rest, None)):
                coming.append((page, fetchers.submit(library.get, page[2])))
            if not coming:
                break
            (name, split, _, text), raw = coming.popleft()
            raw = raw.result()
            if raw:
                jobs.append((name, split, pool.submit(lines_of, raw, text, a.models)))
            elif raw is not None:
                names[split].append(name)  # it has no picture, so it doesn't come again
            while jobs and (jobs[0][2].done() or len(jobs) > 8 * a.workers):
                take(*jobs.pop(0))
        for job in jobs:
            take(*job)
    for split in waiting:
        flush(split)
    print(f"{count['kept']} lines from {count['typed']} of {count['pages']} pages")


if __name__ == "__main__":
    main()
