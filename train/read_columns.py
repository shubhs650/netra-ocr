# SPDX-License-Identifier: Apache-2.0
"""Measures whether pages of old books with columns are read down each column.

    python train/read_columns.py PROGRAM [PROGRAM...] [--models models] [--pairs 150]

A PROGRAM is a build of bench/page.rs. There are five kinds of pages, of which the first three are from
books that we train with:

- Pages of indexes, which data_sources/index_pages.tsv lists. Their entries go up in the alphabet, so
  each time that a line's first letter comes before that of the line above, the order may be wrong. A
  page in the right order has a few of these too.
- Two pages side by side in one image, with 0.4 to 2.5 heights of a line between them. The text should
  be that of the one page and then of the other, as the same program reads them alone.
- The same with more space between the lines, as in typed letters, and still more after some of them.
- Made lists in two columns. Their entries end in Roman numerals, or in stars and question marks. The
  text should be that of the one column and then of the other.
- Two made letters from typewriters in one image, each with its own space between lines. The text
  should be that of the one letter and then of the other, as the same program reads them alone.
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
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from fetch_scans import LIST, SCANS, fetch  # noqa: E402
from fetch_fonts import FONTS  # noqa: E402
from netra.fonts import Fonts  # noqa: E402
from netra.paths import SOURCES  # noqa: E402
from netra.score import distance  # noqa: E402
from read_order import read  # noqa: E402

GAPS = (0.4, 0.7, 1.0, 1.5, 2.5)
HEIGHT = 24  # of a line, in pixels
MARGIN = 60
FEWEST_LINES = 24  # on a page of a pair
LISTS = 120
LETTERS = 120
NAMES = "Falco Buteo Aquila Strix Turdus Sylvia Parus Corvus Pica Sturnus Alauda Regulus Columba Otis Larus".split()
KINDS = "vulgaris minor major alba nigra viridis rufa communis arborea maritima montana cristata flava".split()
WORDS = "of the northern islands with notes on its nest and eggs by an old observer near river mouth".split()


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


def spread(image: np.ndarray, lines, rng: random.Random):
    """The page with more space between its rows, and where its lines are then. None if some lines are
    neither side by side nor below each other."""
    lines = sorted(lines, key=lambda line: line[0][1] + line[0][3])
    height = float(np.median([box[3] - box[1] for box, _ in lines]))
    parts, moved, start, down = [], [], 0, 0
    step = rng.choice((0.4, 0.8, 1.2))
    for k, (box, text) in enumerate(lines):
        above = lines[k - 1][0] if k else [0, -box[3], 0, 0]
        way = (box[1] + box[3] - above[1] - above[3]) / 2 / height
        if 0.4 < way < 0.9:
            return None
        if k and way >= 0.9:
            end = max(start, (above[3] + box[1]) // 2)
            more = round(height * step * (2.5 if rng.random() < 0.12 else 1))
            parts += [image[start:end], np.full((more, image.shape[1]), np.percentile(image, 85), np.uint8)]
            start, down = end, down + more
        moved.append(([box[0], box[1] + down, box[2], box[3] + down], text))
    return np.vstack([*parts, image[start:]]), moved


def made_letter(rng: random.Random, height: int, width: int, font, size: int) -> np.ndarray:
    """A page from a typewriter, with a date and an address on some, paragraphs, and an uneven right edge."""
    image = Image.new("L", (width, height), 235)
    draw = ImageDraw.Draw(image)
    step = size * rng.choice((1.2, 1.7, 2.2, 2.6))
    x, y = rng.randint(60, 220), rng.randint(70, 260)
    one = draw.textlength("m", font)
    if rng.random() < 0.6:
        draw.text((width - x - 14 * one, y), f"May 14, 19{rng.randint(10, 60)}", 40, font)
        y += int(2 * step)
    if rng.random() < 0.6:
        for line in ("Mr. John Harris", "12 Main Street", "Boston, Mass.", "", "Dear Sir:"):
            draw.text((x, y), line, 40, font)
            y += int(1.2 * size)
        y += int(0.6 * step)
    last = rng.choice((height - 100, rng.randint(height // 2, height - 100)))
    longest = int((width - x - rng.randint(40, 160)) / one)
    line = ""
    while y <= last:
        word = rng.choice(WORDS + KINDS)
        ends = len(line) > 5 and rng.random() < 0.012
        if ends or len(line) + 1 + len(word) > longest:
            draw.text((x, y), line, rng.randint(30, 60), font)
            y += int(step * (rng.choice((1, 1.5, 2)) if ends else 1))
            line = f"     {word}" if ends else word
        else:
            line = f"{line} {word}".lstrip() if line.strip() else word
    return np.array(image)


def judge_letters(job) -> list[tuple[int, int]]:
    seed, programs, models = job
    rng = random.Random(seed)
    size = rng.randint(22, 28)
    font = ImageFont.truetype(str(FONTS / Fonts("train").pick(rng, {"Monospace": 1}).file), size)
    height, width = rng.randint(1300, 1800), rng.randint(1000, 1300)
    a, b = (made_letter(rng, height, width, font, size) for _ in range(2))
    empty = np.full_like(a, 235)
    pages = [np.hstack(pair) for pair in ((a, b), (a, empty), (empty, b))]
    return [judge_pages(program, models, pages) for program in programs]


def judge_pages(program: str, models: str, pages: list[np.ndarray]) -> tuple[int, int]:
    """How far the text of the first page is from that of the others, and how long that is."""
    both, *alone = (" ".join(text for _, text in lines_of(program, models, page)) for page in pages)
    return distance(" ".join(alone), both), sum(map(len, alone))


def judge_pair(job) -> list[tuple[int, int]] | None:
    paths, gap, is_spread, programs, models = job
    images = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in paths]
    found = [lines_of(programs[0], models, image) for image in images]
    if min(map(len, found)) < FEWEST_LINES:
        return None
    parts = list(zip(images, found))
    if is_spread:
        rng = random.Random(str(paths[0]))
        parts = [spread(*part, rng) for part in parts]
        if None in parts:
            return None
    pages = side_by_side([text_part(*part) for part in parts], gap)
    return [judge_pages(program, models, pages) for program in programs]


def made_list(n: int, fonts: Fonts) -> tuple[np.ndarray, str]:
    """A list in two columns, and its text."""
    rng = random.Random(n)
    font = fonts.pick(rng, {"Serif": 1})
    size = rng.randint(24, 28)
    drawn = ImageFont.truetype(str(FONTS / font.file), size)
    step, wide, rows = round(size * rng.uniform(1.15, 1.6)), rng.randint(420, 620), rng.randint(18, 34)
    between = round(size * rng.choice((1, 1.6, 2.5)))
    image = Image.new("L", (2 * MARGIN + 2 * wide + between, 2 * MARGIN + (rows + 2) * step), rng.randint(225, 255))
    draw = ImageDraw.Draw(image)
    is_marked, has_dots, wraps = n % 2 == 1, rng.random() < 0.6, rng.random() < 0.6
    title = "CATALOGUE" if is_marked else "LIST OF PLATES"
    draw.text(((image.width - draw.textlength(title, drawn)) / 2, MARGIN), title, 30, drawn)
    text, number = [title], rng.randint(1, 60)
    for x in (MARGIN, MARGIN + wide + between):
        row = 0
        while row < rows:
            entry = f"{rng.choice(NAMES)} {rng.choice(KINDS)}"
            if wraps and rng.random() < 0.3 and row < rows - 1:
                while draw.textlength(entry, drawn) < 0.7 * wide:
                    entry += f" {rng.choice(WORDS)}"
                draw.text((x, MARGIN + (row + 2) * step), entry, 30, drawn)
                text.append(entry)
                row += 1
                entry = f"   {' '.join(rng.sample(WORDS, 3))}"
            number += rng.randint(1, 2)
            end = rng.choice("**???  ") if is_marked else roman(number)
            y, width = MARGIN + (row + 2) * step, draw.textlength(entry, drawn)
            left = x + width + size / 3 if is_marked else x + wide - draw.textlength(end, drawn)
            draw.text((x, y), entry, 30, drawn)
            draw.text((left, y), end, 30, drawn)
            if has_dots and not is_marked:
                for dot in np.arange(x + width + size, left - size, 0.6 * size):
                    draw.text((dot, y), ".", 30, drawn)
            text.append(f"{entry} {end}")
            row += 1
    return np.array(image), " ".join(text)


def roman(number: int) -> str:
    signs = ((100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"))
    text = ""
    for value, sign in signs:
        text += sign * (number // value)
        number %= value
    return text


def without_dots(text: str) -> str:
    return " ".join(re.sub(r"[.·…_]", " ", text).split())


def judge_list(job) -> list[tuple[int, int]]:
    image, text, programs, models = job
    text, results = without_dots(text), []
    for program in programs:
        found = without_dots(" ".join(line for _, line in lines_of(program, models, image)))
        results.append((distance(text, found), len(text)))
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
    pairs = [(pair, GAPS[k % len(GAPS)], is_spread, args.programs, args.models)
             for is_spread in (False, True) for k, pair in enumerate(zip(pages[::2], pages[1::2]))]
    fonts = Fonts("train")
    lists = [(*made_list(n, fonts), args.programs, args.models) for n in range(LISTS)]
    with ProcessPoolExecutor() as pool:
        indexes = list(pool.map(judge_index, [(path, args.programs, args.models) for path in paths(rows)]))
        judged = list(zip(pairs, pool.map(judge_pair, pairs)))
        judged_lists = list(pool.map(judge_list, lists))
        letters = list(pool.map(judge_letters, [(n, args.programs, args.models) for n in range(LETTERS)]))
    kinds = []
    for is_spread, name in ((False, "pairs"), (True, "pairs of spread pages")):
        some = [(job[1], result) for job, result in judged if result and job[2] == is_spread]
        kinds.append((some[: args.pairs], f"{name}, by the gap"))
    ends = [("numerals", "marks")[n % 2] for n in range(LISTS)]
    kinds.append((list(zip(ends, judged_lists)), "made lists, by the ends of the entries"))
    kinds.append(([("all", result) for result in letters], "pairs of made letters"))
    for k, program in enumerate(args.programs):
        back, count = map(sum, zip(*(result[k] for result in indexes)))
        print(f"{program}: {back} steps back in {count} lines on {len(indexes)} index pages")
        for some, name in kinds:
            sums = defaultdict(lambda: [0, 0])
            for group, result in some:
                for key in {group, "all"}:
                    sums[key][0] += result[k][0]
                    sums[key][1] += result[k][1]
            shares = [f"{key}: {100 * a / b:.2f}%" for key, (a, b) in sorted(sums.items(), key=lambda s: str(s[0]))]
            print(f"    text that differs in {len(some)} {name}: {', '.join(shares)}")


if __name__ == "__main__":
    main()
