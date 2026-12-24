# SPDX-License-Identifier: Apache-2.0
"""Makes pages to train the finder with from modern PDFs, which say where each letter stands.

    python train/make_pdf_pages.py --name pdf --workers 4
    python train/make_pdf_pages.py --name pdf-val --split test --each 1 --clean

The result is DATA/pages/NAME, as make_pages.py writes it. Pictures, turned text and most formulas
don't count when training, because the PDF doesn't say what is a line in them. Drawings may have
letters that the PDF doesn't know as such. Models that were trained before look for them, and what
they can read there doesn't count either.
"""

import argparse
import csv
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fetch_pdfs import LIST, PDFS  # noqa: E402
from make_pages import save  # noqa: E402
from netra.blocks import save as save_blocks  # noqa: E402
from netra.paths import DATA  # noqa: E402

LEAST_LINES = 4
MOST_PICTURE = 0.5  # of the page's area
SURE = 0.85  # of a reader's characters
_state = {}


def pictures(page):
    """The boxes of the page's images, which may show text that the PDF doesn't know."""
    import pypdfium2.raw as pdf

    left, _, _, top = page.page.get_bbox()
    out = []
    for o in page.page.get_objects(filter=(pdf.FPDF_PAGEOBJ_IMAGE,), max_depth=4):
        x0, y0, x1, y1 = o.get_bounds() if hasattr(o, "get_bounds") else o.get_pos()
        out.append(((x0 - left) * page.scale, (top - y1) * page.scale, (x1 - left) * page.scale, (top - y0) * page.scale))
    return out


def unknown(models, page, lines, known):
    """The boxes of lines that the models find and can read, but the PDF doesn't know."""
    from netra.pipeline import Page, Turn, on_page

    whole = Page(page.grey, 200)
    heights = [(line.box[3] - line.box[2]) / 2 for line in lines]
    fits, frame = models.lines(whole, Turn(0, 0, float(np.median(heights)), float(np.percentile(heights, 5))))
    known = np.array(known).reshape(-1, 4)
    out = []
    for place in (on_page(fit, frame) for fit in fits):
        x0, x1 = place.cx - place.length / 2, place.cx + place.length / 2
        y0, y1 = place.cy - place.height / 2, place.cy + place.height / 2
        across = np.minimum(known[:, 1], x1) - np.maximum(known[:, 0], x0)
        down = np.minimum(known[:, 3], y1) - np.maximum(known[:, 2], y0)
        if (np.maximum(across, 0) * np.maximum(down, 0)).sum() > 0.2 * place.length * place.height:
            continue
        reading = models.read_line(whole, place)
        # Dashed lines read as a row of dashes, and so aren't among them.
        if any(c.char.isalnum() for c in reading.chars) and reading.certainty > SURE * reading.count:
            out.append((x0 - 2, y0 - 2, x1 + 2, y1 + 2))
    return out


def is_printed(grey, box):
    x0, x1, top, bottom = (max(int(v), 0) for v in box)
    area = grey[top : bottom + 1, x0 : x1 + 1]
    return area.size and int(area.max()) - int(area.min()) > 60


def document(job):
    import cv2
    import pypdfium2
    import torch

    from netra.pagegen import Printed, scanned
    from netra.pdftext import Page
    from netra.pipeline import Models

    out, name, each, clean, folder, blocks, letters = job
    if not _state:
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        _state["models"] = Models(f"{folder}/finder.ntr", f"{folder}/reader.ntr")
    rng, made = random.Random(f"{out.name} {name}"), 0
    try:
        doc = pypdfium2.PdfDocument(PDFS / f"{name}.pdf")
        numbers = rng.sample(range(len(doc)), min(len(doc), 3 * each))
    except pypdfium2.PdfiumError:
        return 0
    for number in numbers:
        if made == each:
            break
        try:
            page = Page(doc, number, 200)
            if page.page.get_rotation() or max(page.grey.shape) > 3400:
                continue
            lines, others = page.layout()
            images = pictures(page)
        except (pypdfium2.PdfiumError, ValueError):
            continue
        h, w = page.grey.shape
        if len(lines) < LEAST_LINES or sum((min(c, w) - max(a, 0)) * (min(d, h) - max(b, 0)) for a, b, c, d in images) > MOST_PICTURE * h * w:
            continue
        printed, ignore = [], [(a - 3, c - 3, b + 3, d + 3) for a, b, c, d in others]
        for line in lines:
            x0, x1, top, bottom = line.box
            if is_printed(page.grey, line.box):
                printed.append(Printed(line.text, x0, x1, top, bottom))
            else:
                ignore.append((x0, top, x1, bottom))
        ignore += images
        if not letters:
            ignore += unknown(_state["models"], page, lines, [line.box for line in lines] + others + [(a, c, b, d) for a, b, c, d in images])
        made_page = scanned(255 - page.grey, printed, ignore, rng, 0.0 if clean or rng.random() < 0.3 else None, 0.0 if clean else None)
        path = out / f"{name}-{number}.npz"
        if blocks:
            save_blocks(path, made_page, rng, blocks, letters)
        else:
            save(path, made_page, rng)
        made += 1
    return made


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--source", help="only documents from there, such as zenodo")
    p.add_argument("--each", type=int, default=4, help="pages of a document")
    p.add_argument("--models", default="models", help="the folder of a finder and a reader")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--clean", action="store_true")
    p.add_argument("--blocks", type=int, default=0, help="so many small parts of each page alone, in DATA/blocks")
    p.add_argument("--letters", action="store_true", help="the small parts are single letters")
    a = p.parse_args()
    out = DATA / ("blocks" if a.blocks else "pages") / a.name
    out.mkdir(parents=True, exist_ok=True)
    with open(LIST) as f:
        names = [r["name"] for r in csv.DictReader(f, delimiter="\t") if r["split"] == a.split and a.source in (None, r["source"])]
    jobs = [(out, n, a.each, a.clean, a.models, a.blocks, a.letters) for n in names
            if (PDFS / f"{n}.pdf").exists() and not any(out.glob(f"{n}-*.npz"))]
    start, pages = time.time(), 0
    with ProcessPoolExecutor(a.workers) as pool:
        for i, made in enumerate(pool.map(document, jobs), 1):
            pages += made
            if i % 100 == 0 or i == len(jobs):
                print(f"{i} of {len(jobs)} documents, {pages} pages, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
