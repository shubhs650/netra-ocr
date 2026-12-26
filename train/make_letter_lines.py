# SPDX-License-Identifier: Apache-2.0
"""Makes lines for the reader from typed letters of 1890 to 1930, with text that volunteers have transcribed.

    python train/make_letter_lines.py --pages 30000 --workers 3

The Library of Congress asks everyone to stay below 150 images a minute, and blocks an address for an hour that
doesn't. So this takes 100 a minute, about 5 hours for all, and waits long when it is refused. It can stop at any
time: the next start goes on with the pages that are missing. The result is DATA/lines/typed and typed-test.

The volunteers kept the lines of the pages, but nobody wrote down where a line is, nor whether a page is typed. So
the engine reads each page, and only lines that it reads much like the text there are kept. Handwriting drops out
by itself. The public benchmarks have pages of three other collections of the Library: Clara Barton, Theodore
Roosevelt and Joseph Holt. Never add those.
"""

import argparse
import csv
import io
import random
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from make_lines import SHARD, write  # noqa: E402
from make_scan_lines import Book, _state, match  # noqa: E402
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
A_MINUTE = 100
PAUSE = 65 * 60  # seconds after a refusal, as asking earlier starts their hour again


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
    found = []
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
    """Gets pictures at the speed that the Library allows."""

    def __init__(self, a_minute: float, pause: float):
        self.gap, self.pause, self.next, self.refused = 60 / a_minute, pause, 0.0, 0

    def get(self, url: str) -> bytes | None:
        time.sleep(max(0, self.next - time.time()))
        self.next = time.time() + self.gap
        try:
            raw = fetch(url)
            self.refused = 0
            if raw[:2] == b"\xff\xd8":
                return raw
            problem = "no picture"
        except urllib.error.HTTPError as error:
            if error.code in (400, 404):
                return None
            problem = str(error)
        except OSError as error:
            problem = str(error)
        self.refused += 1
        if self.refused >= 3:
            if self.refused > 5:
                raise SystemExit(f"the Library doesn't answer: {problem}")
            print(f"refused ({problem}), so this waits {self.pause / 60:.0f} minutes", flush=True)
            time.sleep(self.pause)
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="models")
    p.add_argument("--pages", type=int, default=100000)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--a-minute", type=float, default=A_MINUTE)
    p.add_argument("--pause", type=float, default=PAUSE)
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

    with ProcessPoolExecutor(a.workers) as pool:
        jobs = []
        for name, split, address, text in todo:
            raw = library.get(address)
            if raw:
                jobs.append((name, split, pool.submit(lines_of, raw, text, a.models)))
            while jobs and (jobs[0][2].done() or len(jobs) > 8 * a.workers):
                take(*jobs.pop(0))
        for job in jobs:
            take(*job)
    for split in waiting:
        flush(split)
    print(f"{count['kept']} lines from {count['typed']} of {count['pages']} pages")


if __name__ == "__main__":
    main()
