#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measures the reading order on real PDFs of 2026, against the order of the text in the PDFs.

    train/read_order.py PROGRAM [PROGRAM...] [--split train] [--pages 3] [--show 20]

A PROGRAM is a build of bench/page.rs. A pair is two lines that follow each other in the PDF and
belong to one sentence: the first ends in a small letter, a comma or a hyphen, and the second
starts with a small letter. The PDF's order isn't always the reader's: a figure's text or a
footnote can stand anywhere in it. So this compares programs, and most of what it counts as torn
is no mistake. A pair that comes out in the wrong order nearly always is one.
"""

import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_pdfs  # noqa: E402
import read_pdfs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FEWEST_CHARS = 400  # on a page
FEWEST_LINES = 8


def read(program: str, image: str, models: str = str(ROOT / "models")) -> list[tuple[list[int], str]]:
    """The box and the text of each line, in the order that the program gives them."""
    command = [program, models, image, "200", "0"]
    found = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    lines = []
    for line in found.splitlines():
        _, _, box, text = line.split("\t", 3)
        lines.append((json.loads(box), text))
    return lines


def places(lines, chars) -> list[float | None]:
    """Where each line is in the PDF's text, or None if too few of its characters are there."""
    x, y = (np.array([char[i] for char in chars], float) for i in (1, 2))
    owner = np.full(len(chars), -1)
    least = np.full(len(chars), np.inf)
    for i, ((x0, y0, x1, y1), _) in enumerate(lines):
        away = abs(y - (y0 + y1) / 2) / (y1 - y0 + 1)
        inside = (x > x0 - 3) & (x < x1 + 3) & (y > y0 - 2) & (y < y1 + 2) & (away < least)
        owner[inside], least[inside] = i, away[inside]
    found = []
    for i, (_, text) in enumerate(lines):
        own = np.flatnonzero(owner == i)
        is_known = len(own) >= max(12, 0.6 * len(text.replace(" ", "")))
        found.append(float(np.median(own)) if is_known else None)
    return found


def judge(lines, chars) -> dict:
    where = places(lines, chars)
    known = [i for i, place in enumerate(where) if place is not None]
    if len(known) < FEWEST_LINES:
        return {}
    middles = [(box[1] + box[3]) / 2 for box, _ in lines]
    top, bottom = min(middles), max(middles)
    edge = 0.03 * (bottom - top)

    def is_wide(i):
        x0, y0, x1, y1 = lines[i][0]
        return x1 - x0 > 10 * (y1 - y0)

    pairs, torn, swapped = 0, 0, []
    known.sort(key=lambda i: where[i])
    for a, b in zip(known, known[1:]):
        first, second = lines[a][1], lines[b][1]
        is_pair = re.search(r"[a-z,-]$", first) and re.match(r"[a-z]", second)
        if not is_pair or not is_wide(a) or len(second) <= 8:
            continue
        pairs += 1
        # Running heads and feet may stand between them.
        between = range(min(a, b) + 1, max(a, b))
        torn += b < a or any(top + edge <= middles[i] <= bottom - edge for i in between)
        if b < a:
            swapped.append((first[-40:], second[:40]))
    return {"pairs": pairs, "torn": torn, "swapped": swapped}


def judge_document(job) -> list[tuple[str, int, list[dict]]]:
    import pypdfium2

    name, programs, most = job
    document = pypdfium2.PdfDocument(fetch_pdfs.PDFS / f"{name}.pdf")
    image = f"/tmp/read_order-{os.getpid()}.pgm"
    judged = []
    for number in random.Random("o" + name).sample(range(len(document)), min(most, len(document))):
        page = document[number]
        if max(page.get_size()) > read_pdfs.LARGEST:
            continue
        chars = read_pdfs.true_chars(page)
        if len(chars) < FEWEST_CHARS:
            continue
        grey = page.render(scale=200 / 72, grayscale=True).to_numpy()
        cv2.imwrite(image, np.ascontiguousarray(grey.reshape(*grey.shape[:2], -1)[..., 0]))
        found = [judge(read(program, image), chars) for program in programs]
        if all(found):
            judged.append((name, number, found))
    return judged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("programs", nargs="+")
    parser.add_argument("--split", default="train")
    parser.add_argument("--pages", type=int, default=3, help="of each document")
    parser.add_argument("--show", type=int, default=0, help="this many pairs in the wrong order")
    args = parser.parse_args()
    with open(fetch_pdfs.LIST) as file:
        rows = [row for row in csv.DictReader(file, delimiter="\t") if row["split"] == args.split]
    names = [row["name"] for row in rows]
    names = [name for name in names if (fetch_pdfs.PDFS / f"{name}.pdf").exists()]
    jobs = [(name, args.programs, args.pages) for name in names]
    with ProcessPoolExecutor() as pool:
        pages = [page for some in pool.map(judge_document, jobs, chunksize=4) for page in some]
    print(f"{len(names)} documents, {len(pages)} pages")
    for k, program in enumerate(args.programs):
        found = [page[2][k] for page in pages]
        pairs, torn = (sum(one[key] for one in found) for key in ("pairs", "torn"))
        swapped = [len(one["swapped"]) for one in found]
        print(
            f"{program}: {pairs} pairs, {torn} torn, {sum(swapped)} in the wrong order"
            f" on {sum(n > 0 for n in swapped)} pages"
        )
        shown = [(name, number, pair) for name, number, one in pages for pair in one[k]["swapped"]]
        for name, number, pair in shown[: args.show]:
            print(f"    {name} {number}: {pair[0]} | {pair[1]}")


if __name__ == "__main__":
    main()
