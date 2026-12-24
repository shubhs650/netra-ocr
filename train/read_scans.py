# SPDX-License-Identifier: Apache-2.0
"""Reads scanned pages of old books with the engine, and compares them with proofread text.

    python train/read_scans.py                 the page of each book that we tune with
    python train/read_scans.py --page 1        another page of each book, for reports

The books are those that `fetch_scans.py` keeps for tests, and five technical ones. No training uses
them. Project Gutenberg's text of a book doesn't say where pages begin, so each line that the engine
read is matched with the part of the book that is most like it. The order of the lines doesn't
matter here. Three things count apart:

- other text: lines that aren't like any part of the book. They are running titles, page numbers and
  labels in figures, which the book's text leaves out, or they are junk.
- missed text: what no line matches between two parts that lines match.
- long gaps between such parts, because a figure or a footnote may be elsewhere in the book's text.
"""

import argparse
import random
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numba
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fetch_scans import DPI, LIST, SCANS, fetch  # noqa: E402
from make_scan_lines import raw_book  # noqa: E402
from netra.charset import plain  # noqa: E402
from netra.paths import SOURCES  # noqa: E402
from netra.score import distance  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PIECE = 14  # characters that find a line in the book
LONG_GAP = 400  # characters
UNLIKE = 0.4  # errors for each character, from which on a line isn't in the book


def tidy(text: str) -> str:
    """The text without what printers and typists do in different ways."""
    text = re.sub(r"\.\.\.+", "...", text)
    text = re.sub(r" ?(-|—)+ ?", "-", plain(text))
    # Old print has thin spaces before some signs, and after a quote that opens.
    return re.sub(r" (?=[,.;:!?)])|(?<=\() |(?<![^ (-][\"'])(?<=[\"']) ", "", text).strip()


def book_text(number: str) -> str:
    text = re.sub(r"[\[{(](?:Pg|Page|p\.)\s*\d+[\]})]|\{\d+\}", " ", raw_book(number))
    text = re.sub(r"\[(Illustration|Footnote|Sidenote):?|[~{}\[\]─-╿]", " ", text)
    text = re.sub(r"(?<!\s)[_=+]|[_=+](?=\S)", "", text)
    return tidy(" ".join(text.split()))


@numba.njit(cache=True)
def _match(line, text):
    n = len(text)
    errors, starts = np.zeros(n + 1, np.int64), np.arange(n + 1)
    for i in range(len(line)):
        diagonal, start = errors[0], starts[0]
        errors[0] = i + 1
        for j in range(n):
            best, from_ = diagonal + (line[i] != text[j]), start
            if errors[j + 1] + 1 < best:
                best, from_ = errors[j + 1] + 1, starts[j + 1]
            if errors[j] + 1 < best:
                best, from_ = errors[j] + 1, starts[j]
            diagonal, start = errors[j + 1], starts[j + 1]
            errors[j + 1], starts[j + 1] = best, from_
    end = errors.argmin()
    return errors[end], starts[end], end


def match(line: str, text: str) -> tuple[int, int, int]:
    """The least errors between the line and any part of the text, and where that part is."""
    codes = [np.frombuffer(s.encode("utf-32-le"), np.uint32) for s in (line, text)]
    errors, start, end = _match(*codes)
    return int(errors), int(start), int(end)


def find_page(lines: list[str], text: str) -> str:
    """The part of the book that has this page, and some more to each side."""
    length = sum(len(line) + 1 for line in lines)
    votes, at = Counter(), 0
    for line in lines:
        for k in range(0, len(line) - PIECE, PIECE // 2):
            first = text.find(line[k : k + PIECE])
            if first >= 0 and text.find(line[k : k + PIECE], first + 1) < 0:
                votes[(first - at) // 500] += 1
        at += len(line) + 1
    if not votes:
        return ""
    first = max(votes, key=lambda v: votes[v] + votes[v + 1]) * 500
    return text[max(first - 1500, 0) : first + length + 2500]


def compare(lines: list[str], text: str) -> dict:
    part = find_page(lines, text)
    errors = length = 0
    spans, wrong, others = [], [], []
    for line in lines:
        # The book's text has whole words where a printed line ends within one.
        line = re.sub(r"(?<=\w)-$", "", line)
        found = match(line, part) if part and len(line) >= 4 else (len(line), 0, 0)
        if found[0] > UNLIKE * len(line):
            others.append(line)
            continue
        errors += found[0]
        length += found[2] - found[1]
        spans.append(found[1:])
        if found[0]:
            wrong.append((found[0], part[found[1] : found[2]], line))
    missed, jumps, reach = [], 0, None
    for start, end in sorted(spans):
        if reach is not None and start - reach >= LONG_GAP:
            jumps += 1
        elif reach is not None and start - reach > 3:
            gap = part[reach:start].strip()
            # A short line may have been matched with the same words elsewhere on the page.
            if all(distance(line, gap) > UNLIKE * len(gap) for line in lines):
                missed.append(gap)
        reach = max(reach or 0, end)
    return dict(errors=errors, length=length, jumps=jumps, wrong=wrong, others=others, missed=missed)


def one(job):
    number, item, page, program, models = job
    source = SCANS / item / f"{page}.png"
    image = source.with_suffix(".pgm")
    cv2.imwrite(str(image), cv2.imread(str(source), cv2.IMREAD_GRAYSCALE))
    run = subprocess.run([program, models, image, str(DPI), "0"], capture_output=True, text=True)
    image.unlink()
    if run.returncode != 0:
        raise RuntimeError(f"{item} {page}: {run.stdout}{run.stderr}")
    lines = [line.split("\t", 3)[3] for line in run.stdout.splitlines()]
    lines = [tidy(re.sub(r"[\[\]{}]", "", line)) for line in lines]
    return f"{item} {page}", len(lines), compare(lines, book_text(number))


def test_books() -> list[list[str]]:
    rows = [row.split("\t") for path in (SOURCES / "scans_technical.tsv", LIST)
            for row in path.read_text().splitlines()[1:]]
    return [row for row in rows if row[2] == "test"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=str(ROOT / "models"))
    p.add_argument("--page", type=int, default=0, help="which of a book's random pages")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--show", action="store_true", help="also show each line with errors")
    p.add_argument("--program", help="a bench/page.rs built before, instead of building it")
    a = p.parse_args()
    program = a.program or str(ROOT / "build/bench-page")
    if not a.program:
        subprocess.run([ROOT / "tools/rattle-build.sh", program, "bench/page.rs", "-O3"],
                       cwd=ROOT, check=True, capture_output=True)
    pages = []
    for number, item, _, count, dpi, *_ in test_books():
        # The first and last pages of a book have titles, lists and covers.
        inner = range(int(count) // 8, int(count) * 7 // 8)
        pages.append((number, item, random.Random(item).sample(inner, 8)[a.page], int(dpi)))
    with ThreadPoolExecutor(5) as pool:
        for why in pool.map(fetch, [page[1:] for page in pages]):
            if why:
                print(why)
        list(pool.map(raw_book, [page[0] for page in pages]))
    jobs = [(number, item, page, program, a.models) for number, item, page, _ in pages
            if (SCANS / item / f"{page}.png").exists()]
    sums, rates = Counter(), []
    with ProcessPoolExecutor(a.workers) as pool:
        for name, count, found in pool.map(one, jobs):
            row = dict(errors=found["errors"], length=found["length"], jumps=found["jumps"],
                       missed=sum(map(len, found["missed"])), others=sum(map(len, found["others"])))
            sums.update(row)
            rate = 100 * row["errors"] / max(row["length"], 1)
            rates.append(rate)
            print(f"{name:32}{count:4} lines,{row['length']:6} characters,{rate:6.2f}% errors, missed "
                  f"{row['missed']}, other {row['others']}, long gaps {row['jumps']}")
            if a.show:
                for errors, true, read in found["wrong"]:
                    print(f"  {errors:3} true: {true}\n      read: {read}")
                for kind in "missed", "others":
                    for text in found[kind]:
                        print(f"    {kind}: {text}")
    length = sums["length"]
    print(f"{len(jobs)} pages, {length} characters matched: {100 * sums['errors'] / length:.3f}% errors "
          f"(median page {np.median(rates):.3f}%), {100 * sums['missed'] / length:.2f}% missed, "
          f"{100 * sums['others'] / length:.2f}% other text, {sums['jumps']} long gaps")


if __name__ == "__main__":
    main()
