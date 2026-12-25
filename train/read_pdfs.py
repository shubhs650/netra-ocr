# SPDX-License-Identifier: Apache-2.0
"""Reads pages of born-digital PDFs as if they were scans, and compares them with the PDFs' text.

    python train/read_pdfs.py               two pages of each document, that we tune with
    python train/read_pdfs.py --first 2     two others, for reports

The documents in data_sources/pdfs.tsv are journal articles, issues of the Federal Register and of
a weekly health report, and geological reports: text in one to three columns, tables, maps and
charts. A PDF says where each of its characters is, so this finds what each line should read, and
which characters no line has. It leaves out text at an angle, spaces, and the lines of forms, which
are typed as underscores.

A break is a place where the text that the engine gives doesn't go on as in the PDF. Not every one
is a mistake, because a PDF's own order puts figures, notes and running titles anywhere. Nor is
every error: fonts of signs often say another character than they show, such as "p,0.05" for p<0.05.
"""

import argparse
import ctypes
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as raw

sys.path.insert(0, str(Path(__file__).parent))
from fetch_fonts import get  # noqa: E402
from netra.charset import plain  # noqa: E402
from netra.paths import DATA, SOURCES  # noqa: E402
from netra.score import distance  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PDFS = DATA / "pdfs"
DPI = 200
LARGEST = 1300  # points. Maps and posters aren't pages.


def true_chars(page) -> list[tuple[str, float, float]]:
    """The page's characters in the PDF's order, and their centers in the image."""
    text, high, scale = page.get_textpage(), page.get_height(), DPI / 72
    left, right, bottom, top = (ctypes.c_double() for _ in range(4))
    chars = []
    for i in range(text.count_chars()):
        code = raw.FPDFText_GetUnicode(text, i)
        # PDFium's sign for a hyphen that splits a word at a line's end.
        code = ord("-") if code in (2, 0xFFFE) else code
        # The last are halves of codes, for signs in formulas, and codes that only the PDF's own font knows.
        if code <= 32 or chr(code).isspace() or code == ord("_") or 0xD800 <= code < 0xF900:
            continue
        if raw.FPDFText_IsGenerated(text, i) == 1 or abs(raw.FPDFText_GetCharAngle(text, i)) > 0.01:
            continue
        raw.FPDFText_GetCharBox(text, i, left, right, bottom, top)
        x, y = (left.value + right.value) / 2, high - (bottom.value + top.value) / 2
        chars.append((chr(code), x * scale, y * scale))
    return chars


def tidy(text: str) -> str:
    """Without spaces, and without how many dots lead to a page number. Old PDFs type two single
    quotes for a double one."""
    text = re.sub(r"[.…·]{4,}", "...", re.sub(r"[ _]", "", plain(text)))
    return text.replace("''", '"')


def is_printed(grey: np.ndarray, x: float, y: float, far: int = 6) -> bool:
    """Whether there is ink. Some text in a PDF is only for its makers."""
    if not (0 <= x < grey.shape[1] and 0 <= y < grey.shape[0]):
        return False
    x, y = int(x), int(y)
    around = grey[max(y - far, 0) : y + far + 1, max(x - far, 0) : x + far + 1]
    return int(around.max()) - int(around.min()) > 40


def one(job):
    path, number, program, models = job
    page = pdfium.PdfDocument(path)[number]
    if max(page.get_size()) > LARGEST:
        return None
    grey = page.render(scale=DPI / 72, grayscale=True).to_numpy()
    grey = np.ascontiguousarray(grey.reshape(grey.shape[0], grey.shape[1], -1)[..., 0])
    chars = [c for c in true_chars(page) if is_printed(grey, *c[1:])]
    image = PDFS / "pages" / f"{path.stem}_{number}.pgm"
    image.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(image), grey)
    run = subprocess.run([program, models, image, str(DPI), "0"], capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"{image}: {run.stdout}{run.stderr}")

    lines = []
    for line in run.stdout.splitlines():
        _, _, bounds, text = line.split("\t", 3)
        lines.append(([int(v) for v in bounds.strip("[]").split(",")], text))
    # A character belongs to the line whose middle is nearest, if it is in the line's box.
    x, y = (np.array([c[axis] for c in chars]) for axis in (1, 2))
    owner, least = np.full(len(chars), -1), np.full(len(chars), np.inf)
    for k, ((x0, y0, x1, y1), _) in enumerate(lines):
        away = np.abs(y - (y0 + y1) / 2) / (y1 - y0 + 1)
        inside = (x > x0 - 3) & (x < x1 + 3) & (y > y0 - 2) & (y < y1 + 2) & (away < least)
        owner[inside], least[inside] = k, away[inside]

    count, wrong, sequence = Counter(chars=len(chars), missed=int((owner < 0).sum())), [], []
    for k, (_, text) in enumerate(lines):
        mine = np.flatnonzero(owner == k)
        mine = mine[np.argsort(x[mine], kind="stable")]
        if not mine.size:
            count["other"] += len(text)
            continue
        sequence += mine.tolist()
        true = tidy("".join(chars[i][0] for i in mine))
        errors = distance(true, tidy(text))
        count["errors"] += errors
        if errors:
            wrong.append((errors, true, text))
    # Accents and raised signs may come a little before or after their neighbors.
    rank = {i: r for r, i in enumerate(sorted(sequence))}
    count["breaks"] = sum(not -3 <= rank[b] - rank[a] <= 4 for a, b in zip(sequence, sequence[1:]))
    return image.stem, count, sorted(wrong, reverse=True)


def show(name: str, n: Counter):
    total = max(n["chars"], 1)
    print(f"{name:40}{n['chars']:8} characters, {100 * n['errors'] / total:6.3f}% errors, "
          f"{100 * n['missed'] / total:6.3f}% missed, {n['other']:5} other, {n['breaks']:5} breaks")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=str(ROOT / "models"))
    p.add_argument("--first", type=int, default=0, help="which of a document's random pages")
    p.add_argument("--pages", type=int, default=2, help="of each document")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--show", type=int, default=0, help="also show each page, and so many of its lines")
    p.add_argument("--program", help="a bench/page.rs built before, instead of building it")
    a = p.parse_args()
    program = a.program or str(ROOT / "build/bench-page")
    if not a.program:
        subprocess.run([ROOT / "tools/rattle-build.sh", program, "bench/page.rs", "-O3"],
                       cwd=ROOT, check=True, capture_output=True)
    PDFS.mkdir(parents=True, exist_ok=True)

    def fetch(row):
        source, _, url, _ = row.split("\t")
        name = re.sub(r"&.*|\.pdf$", "", url.split("/")[-1])
        path = PDFS / f"{source}_{name}.pdf"
        if not path.exists():
            try:
                part = path.with_suffix(".part")
                part.write_bytes(get(url))
                part.rename(path)
            except OSError as e:
                print(f"{url}: {e}")
                return None
        return path

    rows = (SOURCES / "pdfs.tsv").read_text().splitlines()[1:]
    with ThreadPoolExecutor(5) as pool:
        paths = [path for path in pool.map(fetch, rows) if path]
    jobs = []
    for path in paths:
        numbers = [*range(len(pdfium.PdfDocument(path)))]
        random.Random(path.stem).shuffle(numbers)
        jobs += [(path, n, program, a.models) for n in numbers[a.first : a.first + a.pages]]
    sums, pages = defaultdict(Counter), 0
    with ProcessPoolExecutor(a.workers) as pool:
        for found in filter(None, pool.map(one, jobs)):
            name, count, wrong = found
            pages += 1
            for key in (name.split("_")[0], "all"):
                sums[key].update(count)
            if a.show:
                show(name, count)
                for errors, true, read in wrong[: a.show]:
                    print(f"  {errors:3} true: {true}\n      read: {read}")
    for key in sorted(sums, key=lambda key: (key == "all", key)):
        show(key, sums[key])
    print(f"{pages} pages")


if __name__ == "__main__":
    main()
