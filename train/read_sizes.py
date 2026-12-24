# SPDX-License-Identifier: Apache-2.0
"""Reads the same few lines of modern pages in many sizes, from tiny print to a poster's title.

    tools/rattle-build.sh build/page bench/page.rs -O3
    python train/read_sizes.py build/page [another program] --split test

A size is the height of a line in pixels, and the program is always told 200 dpi. The lines are
blocks of up to three from the documents of `train/data_sources/pdfs_2026.tsv`, whose own text says
what is right. With `--pages`, they are whole pages at 200 dpi instead, each in another font that
training never sees, and a size is the height of the capitals in inches. A block or a page is bad if
more than a tenth of its characters are wrong.
"""

import argparse
import csv
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fetch_pdfs import LIST, PDFS  # noqa: E402
from netra.charset import plain  # noqa: E402
from netra.score import distance  # noqa: E402
from read_blocks import blocks  # noqa: E402

ROOT = Path(__file__).parent.parent
SIZES = (10, 14, 20, 30, 60, 110, 160, 240, 400, 700)
LONGEST = 30  # in heights
FEWEST = 9  # characters of a block
PAGES = 12  # a block is on one of a document's first pages
LARGEST = 4e7  # pixels
LONGEST_SIDE = 15_000

# Of the whole pages.
INCHES = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.2, 1.8)
FONTS = 48
WIDTH, HEIGHT = 1700, 2200
WORDS = 3000  # more than fit on a page


def draw(page, box, scale):
    """The part of the page in `box`, in PDF points from the top left, as grey pixels."""
    width, height = page.get_size()
    x0, y0, x1, y1 = box
    crop = (max(0, x0), max(0, height - y1), max(0, width - x1), max(0, y0))
    grey = page.render(scale=scale, grayscale=True, crop=crop).to_numpy()
    return grey.reshape(grey.shape[0], grey.shape[1], -1)[..., 0]


def errors(program, image, truth):
    """How many characters a program reads wrong, at most all of them."""
    command = [program, ROOT / "models", image, "200", "0"]
    lines = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    read = plain(" ".join(line.split("\t", 3)[3] for line in lines.splitlines()))
    return min(distance(truth, read), len(truth))


def write(image, grey):
    image.write_bytes(b"P5 %d %d 255\n" % (grey.shape[1], grey.shape[0]) + grey.tobytes())


def made_page(font, high, words, rng):
    """A page full of lines with capitals about `high` pixels high, and its text."""
    from PIL import Image, ImageDraw

    size = high / font.top
    drawn, step = font.at(size), 1.25 * (font.top + font.bottom) * size
    page = Image.new("L", (WIDTH, HEIGHT), 245)
    pen = ImageDraw.Draw(page)
    left, y = rng.randint(60, 140), rng.randint(60, 140) + high
    lines, line = [], ""
    for word in words:
        longer = f"{line} {word}".strip()
        if pen.textlength(longer, font=drawn) <= WIDTH - 2 * left:
            line = longer
            continue
        if line:
            pen.text((left, y), line, font=drawn, fill=25, anchor="ls")
            lines.append(line)
            y += step
        if y + 0.4 * high > HEIGHT - 60:
            break
        line = word if pen.textlength(word, font=drawn) <= WIDTH - 2 * left else ""
    return np.array(page), " ".join(lines)


def page_in_font(job):
    """The same as `document`, for a made page of each size in the font with that number."""
    from netra.fonts import Fonts
    from netra.paths import DATA

    number, programs = job
    families = {}
    for font in Fonts("test").fonts:
        if font.category != "Display":
            families.setdefault(font.family, font)
    names = sorted(families)
    random.Random(4).shuffle(names)
    font = families[names[number % len(names)]]
    text = (DATA / "text" / "test-general.txt").read_text(encoding="utf-8").split()
    out = []
    with tempfile.TemporaryDirectory() as folder:
        for size in INCHES:
            rng = random.Random(f"{number} {size}")
            start = rng.randrange(len(text) - WORDS)
            words = [word for word in text[start : start + WORDS] if set(word) <= font.chars]
            grey, truth = made_page(font, 200 * size, words, rng)
            truth, image = plain(truth), Path(folder) / f"{size}.pgm"
            write(image, grey)
            for k, program in enumerate(programs):
                out.append((size, k, errors(program, image, truth), len(truth)))
    return out


def document(job):
    """For each size and program, how many characters of one block are wrong and how many it has."""
    import pypdfium2
    from netra.pdftext import Page

    name, programs = job
    rng = random.Random(name)
    doc = pypdfium2.PdfDocument(PDFS / f"{name}.pdf")
    number = rng.randrange(min(len(doc), PAGES))
    found = []
    for block in blocks(Page(doc, number, 200), FEWEST):
        boxes = np.array([line.box for line in block])
        height = float(np.median(boxes[:, 3] - boxes[:, 2]))
        if len(block) <= 3 and (boxes[:, 1] - boxes[:, 0]).max() < LONGEST * height:
            found.append((block, boxes, height))
    if not found:
        return []
    block, boxes, height = rng.choice(found)
    truth = plain(" ".join(line.text for line in block))
    room = 0.2 * height
    box = np.array([*(boxes[:, [0, 2]].min(0) - room), *(boxes[:, [1, 3]].max(0) + room)])
    out = []
    with tempfile.TemporaryDirectory() as folder:
        for size in SIZES:
            w, h = (box[2:] - box[:2]) * size / height
            if w * h > LARGEST or w > LONGEST_SIDE:
                continue
            grey = draw(doc[number], box * 72 / 200, 200 / 72 * size / height)
            image = Path(folder) / f"{size}.pgm"
            write(image, grey)
            for k, program in enumerate(programs):
                out.append((size, k, errors(program, image, truth), len(truth)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("programs", nargs="+", help="builds of bench/page.rs")
    p.add_argument("--split", default="train", choices=("train", "test"))
    p.add_argument("--documents", type=int, default=160)
    p.add_argument("--pages", action="store_true", help="whole made pages instead of blocks")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    with open(LIST) as f:
        names = sorted(r["name"] for r in csv.DictReader(f, delimiter="\t") if r["split"] == a.split)
    names = [n for n in names if (PDFS / f"{n}.pdf").exists()]
    random.Random(1).shuffle(names)
    programs = [str(Path(program).resolve()) for program in a.programs]
    with ProcessPoolExecutor(a.workers) as pool:
        if a.pages:
            sizes, unit, one, keys = INCHES, "inches", page_in_font, range(FONTS)
        else:
            sizes, unit, one, keys = SIZES, "px", document, names[: a.documents]
        found = [row for rows in pool.map(one, [(key, programs) for key in keys]) for row in rows]
    for k, program in enumerate(a.programs):
        print(program)
        for size in sizes:
            rows = [(wrong, count) for s, j, wrong, count in found if (s, j) == (size, k)]
            share = 100 * np.mean([wrong / count for wrong, count in rows])
            bad = sum(wrong > 0.1 * count for wrong, count in rows)
            print(f"  {size:3} {unit}: {bad:3} of {len(rows)} bad, mean error rate {share:5.2f}%")


if __name__ == "__main__":
    main()
