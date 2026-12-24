# SPDX-License-Identifier: Apache-2.0
"""Measures whether pages of old books with columns are read down each column.

    python train/read_columns.py PROGRAM [PROGRAM...] [--models models] [--pairs 150]

A PROGRAM is a build of bench/page.rs. There are two kinds of pages, all from books that we train with:

- Pages of indexes, which data_sources/index_pages.tsv lists. Their entries go up in the alphabet, so
  each time that a line's first letter comes before that of the line above, the order may be wrong. A
  page in the right order has a few of these too.
- Two pages side by side in one image, with 0.4 to 2.5 heights of a line between them. The text should
  be that of the one page and then of the other, as the same program reads them alone.
"""

import argparse
import random
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fetch_scans import LIST, SCANS, fetch  # noqa: E402
from netra.paths import SOURCES  # noqa: E402
from netra.score import distance  # noqa: E402
from read_order import read  # noqa: E402

GAPS = (0.4, 0.7, 1.0, 1.5, 2.5)
HEIGHT = 24  # of a line, in pixels
MARGIN = 60
FEWEST_LINES = 24  # on a page of a pair


def lines_of(program: str, models: str, image: np.ndarray):
    with tempfile.NamedTemporaryFile(suffix=".pgm") as file:
        cv2.imwrite(file.name, image)
        return read(program, file.name, models)


def steps_back(lines) -> tuple[int, int]:
    starts = [re.sub(r"^[\W\d_]+", "", text)[:1] for _, text in lines]
    letters = [letter.lower() for letter in starts if letter.isupper()]
    return sum(b < a for a, b in zip(letters, letters[1:])), len(letters)


def judge_index(job) -> list[tuple[int, int]]:
    path, programs, models = job
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return [steps_back(lines_of(program, models, image)) for program in programs]


def text_part(image: np.ndarray, lines) -> tuple[np.ndarray, float]:
    """The page without its margins, and the height of its lines."""
    boxes = np.array([box for box, _ in lines])
    x0, y0 = np.maximum(boxes[:, :2].min(0) - (4, 10), 0)
    x1, y1 = boxes[:, 2:].max(0) + (4, 10)
    return image[y0:y1, x0:x1], float(np.median(boxes[:, 3] - boxes[:, 1]))


def side_by_side(parts, gap: float) -> list[np.ndarray]:
    """Two pages in one image, and each of them alone in the same place."""
    scaled = []
    for image, height in parts:
        scale = HEIGHT / height
        how = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        scaled.append(cv2.resize(image, None, fx=scale, fy=scale, interpolation=how))
    paper = [int(np.percentile(image, 85)) for image in scaled]
    between = round(gap * HEIGHT)
    height = max(image.shape[0] for image in scaled) + 2 * MARGIN
    width = sum(image.shape[1] for image in scaled) + between + 2 * MARGIN
    alone, x = [], MARGIN
    for image, own in zip(scaled, paper):
        page = np.full((height, width), paper[0], np.uint8)
        (h, w), like = image.shape, image.astype(int) + paper[0] - own
        page[MARGIN : MARGIN + h, x : x + w] = like.clip(0, 255)
        alone.append(page)
        x += w + between
    # Where the first page is, the second image is empty, and the other way around.
    end = MARGIN + scaled[0].shape[1] + between // 2
    return [np.hstack([alone[0][:, :end], alone[1][:, end:]]), *alone]


def judge_pair(job) -> list[tuple[int, int]] | None:
    paths, gap, programs, models = job
    images = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in paths]
    found = [lines_of(programs[0], models, image) for image in images]
    if min(map(len, found)) < FEWEST_LINES:
        return None
    pages = side_by_side([text_part(*page) for page in zip(images, found)], gap)
    results = []
    for program in programs:
        both, *alone = (" ".join(text for _, text in lines_of(program, models, page)) for page in pages)
        results.append((distance(" ".join(alone), both), sum(map(len, alone))))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("programs", nargs="+")
    parser.add_argument("--models", default=str(Path(__file__).resolve().parents[1] / "models"))
    parser.add_argument("--pairs", type=int, default=150)
    args = parser.parse_args()
    rows = [row.split("\t") for row in (SOURCES / "index_pages.tsv").read_text().splitlines()[1:]]
    books = [row.split("\t") for row in LIST.read_text().splitlines()[1:]]
    books = [(item, int(pages), int(dpi)) for _, item, split, pages, dpi, *_ in books if split == "train"]
    # Some pages have too few lines, so there are more pairs than needed. The pages are the first ones that
    # fetch_scans.py takes.
    some = [(item, random.Random(item).sample(range(pages // 8, pages * 7 // 8), 8)[0], dpi)
            for item, pages, dpi in random.Random("columns").sample(books, min(3 * args.pairs, len(books)))]
    with ThreadPoolExecutor(5) as pool:
        for why in pool.map(fetch, [(item, int(page), int(dpi)) for item, page, dpi in rows] + some):
            if why:
                print(why)

    def paths(pages):
        found = [SCANS / item / f"{page}.png" for item, page, *_ in pages]
        return [path for path in found if path.exists()]

    pages = paths(some)
    pairs = [(pair, GAPS[k % len(GAPS)], args.programs, args.models)
             for k, pair in enumerate(zip(pages[::2], pages[1::2]))]
    with ProcessPoolExecutor() as pool:
        indexes = list(pool.map(judge_index, [(path, args.programs, args.models) for path in paths(rows)]))
        judged = list(zip([gap for _, gap, *_ in pairs], pool.map(judge_pair, pairs)))
    judged = [(gap, result) for gap, result in judged if result][: args.pairs]
    for k, program in enumerate(args.programs):
        back, letters = map(sum, zip(*(result[k] for result in indexes)))
        print(f"{program}: {back} steps back in {letters} lines on {len(indexes)} index pages")
        sums = defaultdict(lambda: [0, 0])
        for gap, result in judged:
            for key in (gap, "all"):
                sums[key][0] += result[k][0]
                sums[key][1] += result[k][1]
        shares = [f"{key}: {100 * a / b:.2f}%" for key, (a, b) in sorted(sums.items(), key=lambda s: str(s[0]))]
        print(f"    text that differs in {len(judged)} pairs, by the gap: {', '.join(shares)}")


if __name__ == "__main__":
    main()
