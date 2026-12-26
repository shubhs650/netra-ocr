# SPDX-License-Identifier: Apache-2.0
"""Makes lines for the reader from real pages, with text that people have proofread.

    python train/make_scan_lines.py --models models --workers 4

It reads each page that fetch_scans.py got, finds the page in the book's text, and gives each line
the words that stand in its place there. The result is DATA/lines/real, in the shards that
make_lines.py describes, and DATA/lines/real-test from books that training never sees.

    python train/make_scan_lines.py --hindi --models models --workers 4
    python train/make_scan_lines.py --marathi --models models --workers 4

make DATA/lines/hindi-real, hindi-real-test and the same for Marathi from the scans that fetch_hindi.py got.

    python train/make_scan_lines.py --stream 48 --folder real-more --workers 4

gets 48 pages of each book itself and keeps only their lines, for the larger readers. The pages of a whole
library wouldn't fit on the disk.
"""

import argparse
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numba
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fetch_fonts import get  # noqa: E402
from fetch_scans import LIST, SCANS, grey_page, run_of_pages  # noqa: E402
from fetch_text import MIRROR  # noqa: E402
from make_lines import SHARD, write  # noqa: E402
from netra import devanagari, known  # noqa: E402
from netra.charset import ENGLISH, plain, to_charset  # noqa: E402
from netra.languages import RISE  # noqa: E402
from netra.paths import DATA, SOURCES  # noqa: E402
from netra.score import distance  # noqa: E402

RUN = 4  # words in a row that are looked up in the book
MOST_WRONG = 0.3  # a line that reads worse than this isn't sure to be where the text says it is
MOST_WRONG_BETWEEN = 0.6  # but it may, if both its neighbors are
PAGES = 25  # that one job reads, as some books have many more than others
STREAMED = 24  # the same for pages that aren't kept
DOWNLOADS = 14  # at once
_state = {}


# ---------------------------------------------------------------------------------------------
# The book's text, as print has it


def curl(text: str) -> str:
    """Typed quotes as printed ones."""
    text = re.sub(r"(^|[\s(\[—–‘“])\"", r"\1“", text)
    text = text.replace('"', "”")
    text = re.sub(r"(^|[\s(\[—–“])'", r"\1‘", text)
    return text.replace("'", "’")


def raw_book(number: str) -> str:
    """What Project Gutenberg typed, without what it says before and after."""
    path = SCANS / f"{number}.txt"
    if not path.exists():
        raw = get(MIRROR.format(number)).decode("utf-8-sig", errors="replace").replace("\r", "")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(raw)
    raw = path.read_text()
    found = re.search(r"\*\*\* ?START OF.*?\*\*\*(.*)\*\*\* ?END OF", raw, re.S)
    return found[1] if found else ""


def book_text(number: str) -> str:
    # Numbers of pages go. Those of footnotes stay, so that no line with one gets a label.
    text = re.sub(r"[\[{(](?:Pg|Page|p\.)\s*\d+[\]})]|\{\d+\}", " ", raw_book(number))
    text = re.sub(r"\[Illustration[^\]]*\]", " ", text)
    text = re.sub(r"-{2,}", "—", re.sub(r"[_=+]", "", text))
    text = re.sub(r"\.\.\.+", "...", text)
    return to_charset(curl(" ".join(text.split())))


class Book:
    def __init__(self, text: str):
        self.text = text
        self.words = [(m.start(), key(m[0])) for m in re.finditer(r"[^\s—]+", text)]
        self.words = [(at, word) for at, word in self.words if word]
        self.runs = defaultdict(list)
        for i in range(len(self.words) - RUN + 1):
            self.runs[tuple(w for _, w in self.words[i : i + RUN])].append(i)

    def find(self, read: str) -> tuple[int, int] | None:
        """The part of the text that these words come from, with some room around it."""
        words = [w for w in map(key, re.findall(r"[^\s—]+", read)) if w]
        votes = Counter()
        for i in range(len(words) - RUN + 1):
            places = self.runs.get(tuple(words[i : i + RUN]), ())
            if len(places) <= 3:
                votes.update((at - i) // 40 for at in places)
        if not votes:
            return None
        best, count = votes.most_common(1)[0]
        if count + votes[best + 1] < max(5, len(words) // 12):
            return None
        first = max(best * 40 - 60, 0)
        last = min(best * 40 + len(words) + 140, len(self.words) - 1)
        return self.words[first][0], self.words[last][0]


def key(word: str) -> str:
    return "".join(c for c in word.lower() if c.isalnum())


# ---------------------------------------------------------------------------------------------
# Where each line is in it


@numba.njit(cache=True)
def _align(a, b):
    """For each place between the characters of `a`, the place in `b` where the cheapest change of
    one into the other puts it. What `b` has before and after costs nothing."""
    n, m = len(a), len(b)
    cost = np.zeros((n + 1, m + 1), np.int32)
    for i in range(1, n + 1):
        cost[i, 0] = 2 * i
        for j in range(1, m + 1):
            same = cost[i - 1, j - 1] + (0 if a[i - 1] == b[j - 1] else 3)
            cost[i, j] = min(same, cost[i - 1, j] + 2, cost[i, j - 1] + 2)
    at = np.zeros(n + 1, np.int64)
    i, j = n, int(np.argmin(cost[n]))
    at[n] = j
    while i > 0:
        if j > 0 and cost[i, j] == cost[i - 1, j - 1] + (0 if a[i - 1] == b[j - 1] else 3):
            i, j = i - 1, j - 1
            at[i] = j
        elif cost[i, j] == cost[i - 1, j] + 2:
            i -= 1
            at[i] = j
        else:
            j -= 1
            at[i] = j
    return at


def codes(text: str) -> np.ndarray:
    return np.array([ord(c) for c in text.lower()], np.int64)


def snap(text: str, at: int) -> int:
    """Moves a cut to where a word ends or starts, if that is close."""
    for step in (0, -1, 1, -2, 2):
        k = at + step
        if k in (0, len(text)) or (0 < k < len(text) and (text[k] == " " or text[k - 1] in " —")):
            return k
    return at


def is_in_word(c: str) -> bool:
    return c.isalpha() or devanagari.is_in_word(c)


def is_english(text: str) -> bool:
    return all(c in ENGLISH for c in text)


def label(read: str, text: str, start: int, end: int, near: float, knows) -> str | None:
    """The true text of a line that was read as `read`, or `None` if that isn't sure."""
    start = snap(text, start)
    is_split = read.rstrip().endswith("-") and 0 < end < len(text)
    is_split = is_split and is_in_word(text[end - 1]) and is_in_word(text[end])
    if not is_split:
        end = snap(text, end)
    true = text[start:end].strip()
    if is_split:
        true += "-"
    if len(true) < 4 or not knows(true) or re.search(r"[\[\]*|^{}~<>\\]", true):
        return None
    a, b = plain(true), plain(read)
    if distance(a.lower(), b.lower()) > near * len(a):
        return None
    # Small capitals are typed in many ways, so a line in other cases than it reads is left out.
    if distance(a, b) - distance(a.lower(), b.lower()) > 1:
        return None
    return true


def hindi_knows(text: str) -> bool:
    return all(map(devanagari.is_known, text.split()))


def match(book: Book, reads: list[str], knows=is_english) -> list[str | None]:
    """The true text of each of a page's lines, if the reader `knows` its characters."""
    whole = " ".join(reads)
    found = book.find(whole)
    if found is None:
        return [None] * len(reads)
    text = book.text[found[0] : found[1]]
    at = _align(codes(whole), codes(text))
    spans, start = [], 0
    for read in reads:
        spans.append((int(at[start]), int(at[start + len(read)])))
        start += len(read) + 1
    labels = [label(r, text, a, b, MOST_WRONG, knows) for r, (a, b) in zip(reads, spans)]
    if sum(x is not None for x in labels) < 0.5 * len(labels):
        return [None] * len(reads)
    for i in range(1, len(labels) - 1):
        if labels[i] is None and labels[i - 1] and labels[i + 1]:
            labels[i] = label(reads[i], text, *spans[i], MOST_WRONG_BETWEEN, knows)
    return labels


# ---------------------------------------------------------------------------------------------


def lines_of(job) -> tuple[str, list, int, float]:
    """The lines on some of a book's pages with their texts, how many lines were read, and the share of errors."""
    import cv2
    import torch

    from netra import pipeline
    from netra.fastpage import FastPage

    number, item, split, folder, language, first, stream = job
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    pipeline.Page = FastPage
    if not _state:
        _state["models"] = pipeline.Models(f"{folder}/finder.ntr", f"{folder}/reader.ntr", wanted=language)
        _state["known"] = known.load()
    models = _state["models"]
    try:
        book = Book((SCANS / f"{item}.txt").read_text() if language in devanagari.LANGUAGES else book_text(number))
    except OSError:
        return split, [], 0, 0.0
    lines, count, wrong, length, rise = [], 0, 0, 0, 0
    if stream:
        raws, dpi, rise = stream
        pages = (page for raw in raws if (page := grey_page(raw, dpi)) is not None)
    else:
        paths = sorted((SCANS / item).glob("*[0-9].png"))[first : first + PAGES]
        pages = (cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in paths)
    for grey in pages:
        page = FastPage(grey, 200)
        found = models.read(grey)
        count += len(found)
        own = []
        for line, true in zip(found, match(book, [x.text for x in found], hindi_knows if language in devanagari.LANGUAGES else is_english)):
            if true is None:
                continue
            crop = page.cut(line.place, rise) if rise else page.cut(line.place)
            if crop.shape[1] > 2048 or crop.shape[1] // 4 < len(true) * 1.1 + 1:
                continue
            own.append((np.round(crop * 255).astype(np.uint8), true, distance(plain(true), plain(line.text))))
        # A line alone has too few words to tell whether its page is a benchmark's.
        if known.page_in_benchmarks([true for _, true, _ in own], _state["known"]):
            print(f"a page of {item} is a benchmark's: left out", flush=True)
            continue
        lines += [(crop, true) for crop, true, _ in own]
        wrong += sum(w for _, _, w in own)
        length += sum(len(true) for _, true, _ in own)
    return split, lines, count, wrong / max(length, 1)


def streamed(jobs, pool):
    """The results of `lines_of`, for pages that aren't on the disk. While some come in, others are read."""

    def one(job):
        *rest, (place, dpi, rise) = job
        try:
            raws = run_of_pages(rest[1], place, STREAMED)
        except (OSError, zipfile.BadZipFile):  # not every book has its pages in such a file
            raws = []
        return pool.submit(lines_of, (*rest, (raws, dpi, rise))).result()

    with ThreadPoolExecutor(DOWNLOADS) as threads:
        yield from threads.map(one, jobs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="models")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--first", type=int, default=0, help="the list's first book to use; the shards' names start with it")
    p.add_argument("--books", type=int, default=10000)
    p.add_argument("--list", default=LIST.name, help="which list in train/data_sources")
    p.add_argument("--name", default="", help="of the list, for its shards and its folder of test lines")
    p.add_argument("--hindi", action="store_true", help="the books of scans_hindi.tsv")
    p.add_argument("--marathi", action="store_true", help="the books of scans_marathi.tsv")
    p.add_argument("--stream", type=int, default=0, help="get so many pages of each book, and don't keep them")
    p.add_argument("--rise", action="store_true", help="cut the lines with room for the marks on capitals")
    p.add_argument("--split", choices=("train", "test"), help="only books of this one")
    p.add_argument("--folder", help="in DATA/lines, in place of real")
    a = p.parse_args()
    ours = "hi" if a.hindi else "mr" if a.marathi else None
    a.list = f"scans_{devanagari.LANGUAGES[ours]}.tsv" if ours else a.list
    rows = [r.split("\t") for r in (SOURCES / a.list).read_text().splitlines()[1:][a.first :][: a.books]]
    # The generator prints words of these books, and some of them only for tests.
    printed = {r.split("\t")[0]: r.split("\t")[1] for path in SOURCES.glob("books*.tsv") for r in path.read_text().splitlines()}
    rows = [r for r in rows if r[0] not in printed or ours and printed[r[0]] == r[2]]
    rows = [r for r in rows if a.split in (None, r[2])]
    if a.stream:
        # Some pages of every book come first, so that a run can be stopped. The places lie in the inner part of
        # the book, as the rest has titles, lists and covers.
        parts = max(1, a.stream // STREAMED)
        jobs = [(r[0], r[1], r[2], a.models, ours or "auto", 0, (0.15 + 0.7 * (k + 0.5) / parts, int(r[4]), RISE * a.rise))
                for k in range(parts) for r in rows if int(r[3]) * 0.7 > a.stream]
    else:
        jobs = [(r[0], r[1], r[2], a.models, ours or "auto", first, None)
                for r in rows for first in range(0, len([*(SCANS / r[1]).glob("*[0-9].png")]), PAGES)]
    waiting, shards, total, read, start = {"train": [], "test": []}, Counter(), 0, 0, time.time()
    kind = a.folder or (f"{devanagari.LANGUAGES[ours]}-real" if ours else "real")
    folders = {"train": DATA / "lines" / kind, "test": DATA / "lines" / f"{kind}-test{a.name and '-'}{a.name}"}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    def flush(split, least):
        lines = waiting[split]
        while len(lines) >= least and lines:
            some, lines[:] = lines[:SHARD], lines[SHARD:]
            write(folders[split] / f"{a.name}{a.first:04d}-{shards[split]:03d}.npz", some, small=a.stream > 0)
            shards[split] += 1

    with ProcessPoolExecutor(a.workers) as pool:
        for n, (split, lines, count, wrong) in enumerate(streamed(jobs, pool) if a.stream else pool.map(lines_of, jobs), 1):
            total, read = total + len(lines), read + count
            if wrong > 0.12:
                print(f"{jobs[n - 1][1]}: {wrong:.1%} errors in {len(lines)} lines", flush=True)
            waiting[split] += lines
            if split == "train" and len(waiting[split]) >= 4 * SHARD:
                rng.shuffle(waiting[split])
            flush(split, 4 * SHARD)
            if n % 20 == 0 or n == len(jobs) or a.stream and not count:
                print(f"{n} of {len(jobs)} parts of books, {total} of {read} lines, {time.time() - start:.0f} s", flush=True)
    for split, lines in waiting.items():
        rng.shuffle(lines)
        flush(split, 0)


if __name__ == "__main__":
    main()
