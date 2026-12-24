# SPDX-License-Identifier: Apache-2.0
"""Counts errors in light text on dark boxes, such as the heads of tables, and in the dark text of
the same pages.

    python train/read_light.py --program build/page-proved --show 20
    python train/read_light.py --program build/page-proved --shadows

The pages come from the test documents of `train/data_sources/pdfs_2026.tsv`, or with
`--split train` from those that the limits in `netra/boxes.py` were chosen with. A line counts as
wrong as far as its characters aren't found in the lines read where it stands.

With `--shadows` the pages get made-up shadows instead, and what counts is how much of the text
changes. A page in a shadow must not be taken for a dark box.
"""

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fetch_pdfs import LIST, PDFS  # noqa: E402
from netra.charset import plain  # noqa: E402
from netra.score import distance  # noqa: E402

GROUNDS = (60, 110, 160, 256)  # a table row for boxes darker than each


def least_errors(text: str, read: str) -> int:
    """The edit distance of the text to the part of what was read that is nearest to it."""
    before = [0] * (len(read) + 1)
    for i, x in enumerate(text, 1):
        row = [i]
        for j, y in enumerate(read, 1):
            row.append(min(before[j] + 1, row[-1] + 1, before[j - 1] + (x != y)))
        before = row
    return min(before)


def read(grey: np.ndarray, program: str, models: str) -> list[tuple[list[int], str]]:
    """The boxes and the texts of a page's lines."""
    image = PDFS / "pages" / f"light-{os.getpid()}.pgm"
    image.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(image), grey)
    run = subprocess.run([program, models, image, "200", "0"], capture_output=True, text=True)
    image.unlink()
    if run.returncode != 0:
        raise RuntimeError(f"{run.stdout}{run.stderr}")
    lines = [line.split("\t", 3) for line in run.stdout.splitlines()]
    return [(json.loads(box), text) for _, _, box, text in lines]


def ground_of(grey: np.ndarray, box) -> tuple[bool, float] | None:
    """Whether a line is lighter than what it stands on, and the shade of that."""
    x0, x1, y0, y1 = (int(v) for v in box)
    area = grey[max(y0 - 2, 0) : y1 + 3, max(x0 - 2, 0) : x1 + 3]
    if area.size < 50 or np.ptp(area) < 60:
        return None
    low, middle, high = np.percentile(area, [2, 50, 98])
    return bool(high - middle > 1.5 * (middle - low)), float(middle)


def page_errors(job):
    """For each line of a page with light text: whether it is light, the shade behind it, errors,
    characters, its text and what was read there."""
    import pypdfium2

    from netra.pdftext import Page

    name, number, program, models = job
    page = Page(pypdfium2.PdfDocument(PDFS / f"{name}.pdf"), number, 200)
    lines = [(line, ground_of(page.grey, line.box)) for line in page.lines() if len(line.text) > 2]
    lines = [(line, ground) for line, ground in lines if ground]
    if not any(is_light for _, (is_light, _) in lines):
        return []
    found = read(page.grey, program, models)
    out = []
    for line, (is_light, shade) in lines:
        x0, x1, y0, y1 = line.box
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        here = [t for (a, b, c, d), t in found if a - 5 < x < c + 5 and b - 3 < y < d + 3]
        true, seen = (plain(t).replace(" ", "") for t in (line.text, " ".join(here)))
        errors = min(least_errors(true, seen), len(true))
        out.append((is_light, shade, errors, len(true), line.text, " ".join(here)))
    return out


def shaded(grey: np.ndarray, seed: int) -> np.ndarray:
    """The page with a shadow that falls evenly, faster and faster, with an edge or around a light."""
    r = np.random.default_rng(seed)
    h, w = grey.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    turn = r.uniform(0, 2 * np.pi)
    dark = (x / w - 0.5) * np.cos(turn) + (y / h - 0.5) * np.sin(turn)
    dark = (dark - dark.min()) / (dark.max() - dark.min())
    if seed % 4 == 1:
        dark = dark**2
    elif seed % 4 == 2:
        dark = cv2.GaussianBlur((dark > r.uniform(0.3, 0.7)).astype(np.float32), (0, 0), r.uniform(3, 40))
    elif seed % 4 == 3:
        dark = np.minimum(((x / w - r.uniform()) ** 2 + (y / h - r.uniform()) ** 2) * 1.6, 1)
    light = (1 - r.uniform(0.25, 0.65) * dark) * r.uniform(0.8, 1)
    return np.clip(grey * light + r.normal(0, r.uniform(1, 6), (h, w)), 0, 255).astype(np.uint8)


def shadow_changes(job):
    import pypdfium2

    from netra.pdftext import Page

    name, number, program, models = job
    page = Page(pypdfium2.PdfDocument(PDFS / f"{name}.pdf"), number, 200)
    seed = random.Random(f"{name} {number}").randrange(1 << 30)
    one, two = (
        plain(" ".join(text for _, text in read(grey, program, models)))
        for grey in (page.grey, shaded(page.grey, seed))
    )
    return name, number, len(one), distance(one, two)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--program", required=True, help="bench/page.rs, built")
    p.add_argument("--models", default="models")
    p.add_argument("--split", default="test")
    p.add_argument("--pages", type=int, default=2, help="of each document")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--show", type=int, default=0, help="also show so many of the wrong lines or pages")
    p.add_argument("--shadows", action="store_true")
    a = p.parse_args()

    import pypdfium2

    with open(LIST, encoding="utf-8") as file:
        names = [row["name"] for row in csv.DictReader(file, delimiter="\t") if row["split"] == a.split]
    jobs = []
    for name in names:
        if (PDFS / f"{name}.pdf").exists():
            count = len(pypdfium2.PdfDocument(PDFS / f"{name}.pdf"))
            for number in random.Random(name).sample(range(count), min(a.pages, count)):
                jobs.append((name, number, a.program, a.models))
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(shadow_changes if a.shadows else page_errors, jobs))

    if a.shadows:
        for name, number, size, changed in sorted(results, key=lambda r: -r[3])[: a.show]:
            print(f"{changed:5} of {size:5} changed: {name} {number}")
        size, changed = (sum(r[k] for r in results) for k in (2, 3))
        print(f"{len(results)} pages, {100 * changed / max(size, 1):.2f}% of {size} characters change")
        return

    lines = [line for page in results for line in page]
    for is_light, shade, errors, size, true, seen in lines:
        if is_light and errors and a.show > 0:
            a.show -= 1
            print(f"{shade:5.0f} {errors:3} of {size:3} | {true} | {seen}")
    print(f"{sum(map(bool, results))} of {len(jobs)} pages have light text")

    def report(name, some):
        errors, size = (sum(line[k] for line in some) for k in (2, 3))
        print(f"{name:26}{len(some):6} lines {size:8} characters {100 * errors / max(size, 1):6.2f}% wrong")

    report("dark text", [line for line in lines if not line[0]])
    light = [line for line in lines if line[0]]
    report("light text", light)
    for least, most in zip((0, *GROUNDS), GROUNDS):
        report(f"  on a shade of {least} to {most - 1}", [r for r in light if least <= r[1] < most])


if __name__ == "__main__":
    main()
