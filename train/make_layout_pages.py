# SPDX-License-Identifier: Apache-2.0
"""Makes pages for the page network from DocLayNet, whose regions people have drawn by hand.

    python train/make_layout_pages.py fetch                      8 GB, and goes on after a stop
    python train/make_layout_pages.py make --split train --workers 16
    python train/make_layout_pages.py make --split val --workers 16 --clean
    python train/make_layout_pages.py texts | python benchmark/overlap.py --documents train/data_sources/excluded_doclaynet.tsv

The result is DATA/regions/doclaynet-SPLIT, in the format of `netra/regions.py`. DocLayNet comes with the
PDF of each page, so we draw the pages ourselves, damage half of them, and clean them as the engine does.
Its licence is CDLA-Permissive-1.0. Documents that share text with a public benchmark stay out: they are in
train/data_sources/excluded_doclaynet.tsv, which `benchmark/overlap.py` wrote.
"""

import argparse
import collections
import io
import json
import random
import re
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from netra.paths import DATA, SOURCES  # noqa: E402

STORE = "https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/dax-doclaynet/1.0.0/"
FOLDER = DATA / "doclaynet"
EXCLUDED = SOURCES / "excluded_doclaynet.tsv"
SPLITS = ("train", "val", "test")
SIDE = 1025  # of the square that DocLayNet stretches its pages to
DPI = 200
KINDS = {
    "Caption": "caption", "Footnote": "note", "Formula": "formula", "List-item": "item", "Page-footer": "footer", "Page-header": "header",
    "Picture": "picture", "Section-header": "heading", "Table": "table", "Text": "text", "Title": "title",
}  # fmt: skip
KNOWN = (*KINDS.values(), "contents")
# DocLayNet doesn't label formulas inside lines. But its 44,700 pages of these for train and val have only 56 that stand
# alone. So the network learns from them that numbers and odd names aren't formulas.
NO_FORMULAS = ("financial_reports", "manuals", "government_tenders")
ENTRY = re.compile(r"(\. ?){4,}\s*(\d{1,4}|[ivxlc]{1,6}|[A-Z]{1,2}-?\d{1,3})\s*$")
_state = {}


class Remote(io.RawIOBase):
    """A file on a server, so that single parts of an archive can be read."""

    def __init__(self, url: str):
        self.url, self.at = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as answer:
            self.size = int(answer.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = (0, self.at, self.size)[whence] + offset
        return self.at

    def readinto(self, out):
        end = min(self.at + len(out), self.size)
        if end <= self.at:
            return 0
        ask = urllib.request.Request(self.url, headers={"Range": f"bytes={self.at}-{end - 1}"})
        with urllib.request.urlopen(ask) as answer:
            data = answer.read()
        out[: len(data)] = data
        self.at += len(data)
        return len(data)


def fetch():
    FOLDER.mkdir(parents=True, exist_ok=True)
    # The labels are the first files of an archive of 30 GB, whose images we don't need.
    if not all((FOLDER / f"{split}.json").exists() for split in SPLITS):
        with zipfile.ZipFile(io.BufferedReader(Remote(STORE + "DocLayNet_core.zip"), 8 << 20)) as archive:
            for split in SPLITS:
                part = FOLDER / f"{split}.part"
                part.write_bytes(archive.read(f"COCO/{split}.json"))
                part.rename(FOLDER / f"{split}.json")
    path = FOLDER / "extra.zip"
    size = Remote(STORE + "DocLayNet_extra.zip").size
    for attempt in range(20):
        have = path.stat().st_size if path.exists() else 0
        if have == size:
            print(f"{path}: {size:,} bytes")
            return
        ask = urllib.request.Request(STORE + "DocLayNet_extra.zip", headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(ask, timeout=60) as answer, open(path, "ab") as f:
                while data := answer.read(1 << 22):
                    f.write(data)
                    if f.tell() % (1 << 30) < len(data):  # a word now and then, or it looks as if it hangs
                        print(f"{path.name}: {f.tell() >> 30} of {size >> 30} GB", flush=True)
        except OSError as error:
            print(f"{error}; goes on", flush=True)
            time.sleep(5 * attempt)
    sys.exit("the download broke off too often; start again to go on")


def is_contents(box, cells) -> bool:
    """Whether what DocLayNet calls a table is one of contents: most of its rows are dots and a page's number."""
    x0, y0, x1, y1 = box
    rows: list[list] = []
    for a, b, w, h, text in cells:
        if x0 <= a + w / 2 <= x1 and y0 <= b + h / 2 <= y1:
            if rows and abs(rows[-1][0] - b) < 0.5 * h:
                rows[-1][1].append((a, text))
            else:
                rows.append([b, [(a, text)]])
    entries = sum(bool(ENTRY.search(" ".join(t for _, t in sorted(row)))) for _, row in rows)
    return entries >= 3 and entries >= 0.5 * len(rows)


def make(job) -> bool:
    import cv2
    import pypdfium2

    from netra.damage import damage
    from netra.fastpage import FastPage
    from netra.regions import page_input, save

    out, name, regions, has_none, is_clean = job
    path = out / f"{name}-0.npz"
    if path.exists():
        return True
    if not _state:
        cv2.setNumThreads(1)
        _state["archive"] = zipfile.ZipFile(FOLDER / "extra.zip")
    archive, r = _state["archive"], random.Random(name)
    try:
        page = pypdfium2.PdfDocument(archive.read(f"PDF/{name}.pdf"))[0]
    except (pypdfium2.PdfiumError, KeyError):
        return False
    scale = min(DPI / 72, 4000 / max(page.get_size()))
    grey = page.render(scale=scale, grayscale=True).to_numpy()
    grey = np.ascontiguousarray(grey[:, :, 0] if grey.ndim == 3 else grey)
    if not is_clean and r.random() < 0.5:
        grey = damage(255 - grey, r, r.random() * 0.8)
    image, frame = page_input(FastPage(grey, scale * 72))
    if not image.size:
        return False
    cells = [(*cell["bbox"], cell["text"]) for cell in json.loads(archive.read(f"JSON/{name}.json"))["cells"]]
    kinds, boxes = [], []
    h, w = grey.shape
    for kind, (x, y, wide, high) in regions:
        if kind == "table" and is_contents((x, y, x + wide, y + high), cells):
            kind = "contents"
        kinds.append(kind)
        across, down = w / SIDE / frame.ux, h / SIDE / frame.ux
        left, top = frame.ox / frame.ux, frame.oy / frame.ux
        boxes.append((x * across - left, y * down - top, (x + wide) * across - left, (y + high) * down - top))
    save(path, image, boxes, kinds, (*KNOWN, "inline") if has_none and "formula" not in kinds else KNOWN)
    return True


def text_of(job) -> str:
    name, page = job
    if not _state:
        _state["archive"] = zipfile.ZipFile(FOLDER / "extra.zip")
    cells = json.loads(_state["archive"].read(f"JSON/{page}.json"))["cells"]
    return name + "\t" + " ".join(" ".join(cell["text"].split()) for cell in cells) + "\t" + page


def texts(workers: int):
    """All text of all pages, a line for each, between the name of its document and its own."""
    jobs = []
    for split in SPLITS:
        images = json.loads((FOLDER / f"{split}.json").read_text())["images"]
        jobs += [(i["doc_name"], Path(i["file_name"]).stem) for i in images]
    with ProcessPoolExecutor(workers) as pool:
        for line in pool.map(text_of, jobs, chunksize=64):
            print(line)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["fetch", "make", "texts"])
    p.add_argument("--split", default="train", choices=SPLITS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--count", type=int, default=0, help="only so many pages, spread over all documents")
    p.add_argument("--clean", action="store_true", help="no damage, for checks")
    a = p.parse_args()
    if a.step == "fetch":
        return fetch()
    if a.step == "texts":
        return texts(a.workers)
    out = DATA / "regions" / f"doclaynet-{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    labels = json.loads((FOLDER / f"{a.split}.json").read_text())
    names = {c["id"]: c["name"] for c in labels["categories"]}
    regions = collections.defaultdict(list)
    for one in labels["annotations"]:
        regions[one["image_id"]].append((KINDS[names[one["category_id"]]], one["bbox"]))
    excluded = {line.split("\t")[0] for line in EXCLUDED.read_text().splitlines()[1:]} if EXCLUDED.exists() else set()
    images = [i for i in labels["images"] if i["doc_name"] not in excluded]
    random.Random(1).shuffle(images)
    jobs = [(out, Path(i["file_name"]).stem, regions[i["id"]], i["doc_category"] in NO_FORMULAS, a.clean)
            for i in images[: a.count or None]]
    start, made = time.time(), 0
    with ProcessPoolExecutor(a.workers) as pool:
        for i, good in enumerate(pool.map(make, jobs, chunksize=8), 1):
            made += good
            if i % 2000 == 0 or i == len(jobs):
                print(f"{i} of {len(jobs)} pages, {made} made, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
