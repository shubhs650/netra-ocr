# SPDX-License-Identifier: Apache-2.0
"""Finds the points by which `netra/heads.py` tells running heads, footers and page numbers, and
counts how well they do.

    python train/fit_heads.py --collect     reads the pages with the engine first, about 10 minutes
    python train/fit_heads.py               prints new points, for heads.py and src/heads.rs
    python train/fit_heads.py --test        counts right and wrong lines on pages kept aside

Nobody has labelled these pages. In the PDFs of `data_sources/pdfs_2026.tsv`, a line near the edge
is no part of the body if a page nearby has the same words in the same place, or a number that is
higher by as many pages. On the scans of `read_scans.py`, it is a line that the proofread book
doesn't have there. Both make a few mistakes: a page number that is there only once counts as body.
"""

import argparse
import csv
import difflib
import json
import os
import random
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import read_scans  # noqa: E402
from fetch_pdfs import LIST, PDFS  # noqa: E402
from netra import heads  # noqa: E402
from netra.paths import DATA  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = DATA / "heads"
DPI = 200
TOGETHER = 5  # pages of a document that are compared
SCANS = {"train": (0, 2, 3, 4), "test": (1,)}  # which random pages of each book
CAREFUL = 3  # points less for every row: leaving out text is worse than keeping a page number


def read(image: np.ndarray, program: str) -> list[dict]:
    path = OUT / f"{os.getpid()}.pgm"
    cv2.imwrite(str(path), image)
    run = subprocess.run([program, ROOT / "models", path, str(DPI), "0"], capture_output=True, text=True, check=True)
    path.unlink()
    rows = [line.split("\t", 3) for line in run.stdout.splitlines()]
    return [dict(box=json.loads(box), text=text) for _, _, box, text in rows]


def words_of(text: str) -> str:
    return re.sub(r"[\W\d_]+", " ", text.lower()).strip()


def is_repeated(text, box, height, others, steps: int) -> bool:
    """Whether a page that comes `steps` later has a line like this one in its place."""
    x0, x1, y0, y1 = box
    words, numbers = words_of(text), [int(n) for n in re.findall(r"\d{1,6}", text)]
    for text2, (a0, a1, b0, b1) in others:
        if abs((b0 + b1) - (y0 + y1)) > 1.2 * (y1 - y0):
            continue
        words2, numbers2 = words_of(text2), [int(n) for n in re.findall(r"\d{1,6}", text2)]
        is_placed = abs(x0 - a0) < 9 or abs(x1 - a1) < 9 or abs(steps) == 2 or len(words) > 8
        if len(words) >= 2 and words2 and is_placed and difflib.SequenceMatcher(None, words, words2).ratio() > 0.85:
            return True
        if not words and not words2 and any(b - a == steps for a in numbers for b in numbers2):
            return True
        if all(re.fullmatch(r"[ivxl]+", t.strip()) for t in (text, text2)):
            return True
    return False


def from_pdf(job) -> list[dict]:
    import pypdfium2

    from netra.pdftext import Page

    name, program = job
    rng = random.Random(name)
    document = pypdfium2.PdfDocument(PDFS / f"{name}.pdf")
    if len(document) < TOGETHER:
        return []
    first = min(rng.choice((0, 0, 3, 8)), len(document) - TOGETHER)
    pages = [Page(document, first + i, DPI) for i in range(TOGETHER)]
    lines = [[(line.text, line.box) for line in page.layout()[0]] for page in pages]
    out = []
    # A document's first page looks different, and has no other to compare it with.
    for i in rng.sample([i for i in range(TOGETHER) if first + i > 0], 2):
        h, w = pages[i].grey.shape
        near = [j for j in range(max(i - 2, 0), min(i + 3, TOGETHER)) if j != i and pages[j].grey.shape == (h, w)]
        marks = []
        for text, box in lines[i]:
            is_edge = not 0.17 * h <= (box[2] + box[3]) / 2 <= 0.83 * h
            marks.append((box, is_edge and any(is_repeated(text, box, h, lines[j], j - i) for j in near)))
        found = read(pages[i].grey, program)
        for line in found:
            x0, y0, x1, y1 = line["box"]
            hits = [mark for (a0, a1, b0, b1), mark in marks
                    if min(x1, a1) - max(x0, a0) > 0.5 * min(x1 - x0, a1 - a0) and b0 < (y0 + y1) / 2 < b1]
            line["is_head"] = any(hits) if hits else None
        out.append(dict(name=name, page=first + i, height=h, lines=found))
    return out


def from_scan(job) -> list[dict]:
    number, item, page, program = job
    path = read_scans.SCANS / item / f"{page}.png"
    if not path.exists():
        return []
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    found, h = read(image, program), image.shape[0]
    texts = [read_scans.tidy(re.sub(r"[\[\]{}]", "", line["text"])) for line in found]
    part = read_scans.find_page(texts, read_scans.book_text(number))
    if not part:
        return []
    for line, text in zip(found, texts):
        text = re.sub(r"(?<=\w)-$", "", text)
        y = (line["box"][1] + line["box"][3]) / 2
        if 0.2 * h <= y <= 0.8 * h:
            line["is_head"] = False
        elif not words_of(text) or re.fullmatch(r"[ivxl]+", text):
            line["is_head"] = True if len(text) <= 6 else None
        elif len(text) < 4:
            line["is_head"] = None
        elif read_scans.match(text, part)[0] <= read_scans.UNLIKE * len(text):
            # Titles are in the book too.
            is_title = y < 0.2 * h and text.upper() == text and re.search(r"\d", text)
            line["is_head"] = None if is_title else False
        else:
            # At the bottom, it may be a footnote.
            line["is_head"] = True if y < 0.2 * h else None
    return [dict(name=item, page=page, height=h, lines=found)]


def collect(workers: int):
    OUT.mkdir(parents=True, exist_ok=True)
    program = str(ROOT / "build/bench-page")
    subprocess.run([ROOT / "tools/rattle-build.sh", program, "bench/page.rs", "-O3"], cwd=ROOT, check=True, capture_output=True)
    with open(LIST) as f:
        rows = [row for row in csv.DictReader(f, delimiter="\t") if (PDFS / f"{row['name']}.pdf").exists()]
    for split, which in SCANS.items():
        pdfs = [(row["name"], program) for row in rows if row["split"] == split]
        scans = []
        for number, item, _, count, dpi, *_ in read_scans.test_books():
            inner = range(int(count) // 8, int(count) * 7 // 8)
            pages = random.Random(item).sample(inner, 8)
            scans += [(number, item, pages[i], int(dpi)) for i in which]
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(read_scans.fetch, [scan[1:] for scan in scans]))
        with ProcessPoolExecutor(workers) as pool:
            found = dict(pdfs=sum(pool.map(from_pdf, pdfs), []),
                         scans=sum(pool.map(from_scan, [(*scan[:3], program) for scan in scans]), []))
        (OUT / f"{split}.json").write_text(json.dumps(found))
        print(split, {kind: len(pages) for kind, pages in found.items()}, "pages")


def seen(page: dict) -> list[heads.Seen]:
    boxes = [(line["box"], line["text"]) for line in page["lines"]]
    return [heads.Seen(x0, x1, (y0 + y1) / 2, y1 - y0, text) for (x0, y0, x1, y1), text in boxes]


def examples(pages: list[dict], is_top: bool):
    """The rows from the edge to the first one of the body: what each has, and if it is a head."""
    for page in pages:
        edges = heads.Edges(seen(page), 0.0, page["height"])
        if not edges.is_page():
            continue
        for k in range(min(heads.DEEPEST, (len(edges.rows) - 1) // 2)):
            row = edges.rows[k if is_top else len(edges.rows) - 1 - k]
            marks = [page["lines"][i]["is_head"] for i in row]
            if True not in marks and None in marks:
                break
            yield list(edges.features(is_top, k).values()), True in marks
            if True not in marks:
                break


def fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Logistic regression. The first column is always 1."""
    keep = 3.0 * np.eye(x.shape[1])
    keep[0, 0] = 0
    w = np.zeros(x.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-x @ w))
        w -= np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + keep, x.T @ (p - y) + keep @ w)
    return w


def count(kind: str, pages: list[dict], show: int):
    found = heads_ = wrong = body = 0
    lines = []
    for page in pages:
        kinds = heads.find_kinds(seen(page), 0.0, page["height"])
        for line, kind_ in zip(page["lines"], kinds):
            is_taken = kind_ != heads.BODY
            if line["is_head"]:
                heads_ += 1
                found += is_taken
            elif line["is_head"] is False:
                body += len(line["text"])
                wrong += is_taken * len(line["text"])
            if line["is_head"] is not None and is_taken != line["is_head"]:
                lines.append(f"  {page['name'][:40]} {page['page']} {kind_}: {line['text'][:80]}")
    print(f"{kind}: {len(pages)} pages, {100 * found / heads_:.1f}% of {heads_} lines found, "
          f"{100 * wrong / body:.3f}% of the body's characters taken for one")
    random.Random(1).shuffle(lines)
    print("\n".join(lines[:show]), end="\n" if show else "")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--show", type=int, default=0, help="how many wrong lines to print")
    a = p.parse_args()
    if a.collect:
        collect(a.workers)
    pages = json.loads((OUT / ("test.json" if a.test else "train.json")).read_text())
    if not a.test:
        points = []
        for is_top in (True, False):
            # The scans count twice, as there are fewer of them.
            rows = list(examples(pages["pdfs"] + 2 * pages["scans"], is_top))
            x, y = np.array([row[0] for row in rows], float), np.array([row[1] for row in rows], float)
            points.append(np.round(10 * fit(x, y)).astype(int))
            points[-1][0] -= CAREFUL
        for name, top, bottom in zip(heads.Edges(seen(pages["pdfs"][0]), 0.0, 1.0).features(True, 0), *points):
            print(f'    ("{name}", {top}, {bottom}),')
    for kind in pages:
        count(kind, pages[kind], a.show)


if __name__ == "__main__":
    main()
