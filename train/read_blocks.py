# SPDX-License-Identifier: Apache-2.0
"""Reads single blocks of modern pages, such as a title, a caption or a paragraph, and counts errors.

    python train/read_blocks.py --models models --pages 40 --show 10

People often have only a part of a page as an image. The blocks come from the test documents of
`train/data_sources/pdfs_2026.tsv`, whose own text says what is right. `share` is the mean of the
blocks' own error rates, where a title weighs as much as a long paragraph.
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
from netra.charset import ENGLISH, plain  # noqa: E402
from netra.score import distance  # noqa: E402

BLOCKS = 4  # of one page
_state = {}


def is_printed(grey, box):
    x0, x1, top, bottom = (max(int(v), 0) for v in box)
    area = grey[top : bottom + 1, x0 : x1 + 1]
    return area.size and int(area.max()) - int(area.min()) > 60


def blocks(page, least):
    """The page's lines, with those together that stand right below each other in one size. Blocks
    with anything between their lines whose text isn't sure, such as a formula, are left out, and so
    are those with fewer than `least` characters."""
    lines, others = page.layout()
    sure = {id(line) for line in lines if all(c in ENGLISH for c in line.text) and is_printed(page.grey, line.box)}
    others = others + [line.box for line in lines if id(line) not in sure]
    out = []
    for b in sorted((line for line in lines if id(line) in sure), key=lambda line: line.box[2]):
        for block in reversed(out):
            a = block[-1]
            high = a.box[3] - a.box[2]
            shared = min(a.box[1], b.box[1]) - max(a.box[0], b.box[0])
            shortest = min(a.box[1] - a.box[0], b.box[1] - b.box[0])
            if -0.3 * high < b.box[2] - a.box[3] < 0.8 * high and shared > 0.5 * shortest and abs(a.size - b.size) < 1:
                block.append(b)
                break
        else:
            out.append([b])
    others += [line.box for block in out if len(block) == 1 for line in block]
    return [block for block in out if sum(len(line.text) for line in block) >= least and is_whole(block, others)]


def is_whole(block, others) -> bool:
    boxes = np.array([line.box for line in block])
    x0, x1, top, bottom = boxes[:, 0].min(), boxes[:, 1].max(), boxes[:, 2].min(), boxes[:, 3].max()
    return not any(a < x1 and b > x0 and c < bottom and d > top for a, b, c, d in others if (a, b, c, d) not in {line.box for line in block})


def document(job):
    """Reads a few blocks of one page: errors, characters, and what was wrong."""
    import cv2
    import pypdfium2
    import torch

    from netra.pdftext import Page
    from netra.pipeline import Models

    name, folder, turn, least = job
    if not _state:
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        _state["models"] = Models(f"{folder}/finder.ntr", f"{folder}/reader.ntr")
    rng = random.Random(f"{name} {turn}")
    doc = pypdfium2.PdfDocument(PDFS / f"{name}.pdf")
    number = rng.randrange(min(len(doc), 12))
    page = Page(doc, number, rng.choice((150, 200, 200, 250)))
    found, out = blocks(page, least), []
    for block in rng.sample(found, min(BLOCKS, len(found))):
        boxes = np.array([line.box for line in block])
        room = rng.randint(2, 6)
        (x0, y0), (x1, y1) = boxes[:, [0, 2]].min(0) - room, boxes[:, [1, 3]].max(0) + room
        grey = page.grey[max(0, int(y0)) : int(y1), max(0, int(x0)) : int(x1)]
        grey = np.pad(grey, 16, constant_values=int(np.median(grey)))
        truth = plain(" ".join(line.text for line in block))
        read = plain(" ".join(line.text for line in _state["models"].read(grey, 200)))
        out.append((distance(truth, read), truth, read, f"{name} page {number}, {len(block)} lines", grey))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="models", help="the folder of the finder, the readers and the language model")
    p.add_argument("--pages", type=int, default=100)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--source", help="only documents from there, such as zenodo")
    p.add_argument("--least", type=int, default=9, help="characters of a block")
    p.add_argument("--show", type=int, default=0, help="how many of the worst blocks to print")
    p.add_argument("--images", help="a folder for the images of those")
    a = p.parse_args()
    with open(LIST) as f:
        names = sorted(r["name"] for r in csv.DictReader(f, delimiter="\t") if r["split"] == "test" and a.source in (None, r["source"]))
    names = [n for n in names if (PDFS / f"{n}.pdf").exists()]
    random.Random(1).shuffle(names)
    start = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        found = [b for some in pool.map(document, [(names[i % len(names)], a.models, i // len(names), a.least) for i in range(a.pages)]) for b in some]
    errors, letters = sum(b[0] for b in found), sum(len(b[1]) for b in found)
    shares = [min(1, b[0] / len(b[1])) for b in found]
    print(f"{len(found)} blocks: {100 * errors / letters:.2f}% of the characters wrong, share {100 * np.mean(shares):.2f}%, "
          f"{sum(s > 0.1 for s in shares)} blocks over 10% wrong, {time.time() - start:.0f} s")
    for low, high in ((1, 4), (5, 8), (9, 20), (21, 60), (61, 100_000)):
        some = [share for b, share in zip(found, shares) if low <= len(b[1]) <= high]
        if some:
            print(f"  {len(some):4} of {low} to {high} characters: share {100 * np.mean(some):.2f}%")
    for i, (_, truth, read, where, grey) in enumerate(sorted(found, key=lambda b: -b[0] / len(b[1]))[: a.show]):
        print(f"{i}: {where}\n  {truth[:150]}\n  {read[:150]}")
        if a.images:
            import cv2

            Path(a.images).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(f"{a.images}/{i:03}.png", grey)


if __name__ == "__main__":
    main()
