# SPDX-License-Identifier: Apache-2.0
"""Makes tables for the table network from PubTables-1M and FinTabNet.c.

    python train/make_grids.py fetch pubtables         29 GB, and goes on after a stop
    python train/make_grids.py licences                asks PubMed Central for each article's licence
    python train/make_grids.py make pubtables --split train --workers 14
    python train/make_grids.py make fintabnet --split train --workers 14
    python train/make_grids.py texts pubtables | python benchmark/overlap.py --documents LIST.tsv

The result are shards in DATA/grids/NAME-SPLIT, in the format of `netra/grids.py`. Both sets come under
CDLA-Permissive-2.0. The pages of PubTables-1M are from articles in PubMed Central. We only use those under CC BY
or CC0, and train/data_sources/excluded_pubtables.tsv lists all others. The same file has the articles that share
text with a public benchmark, as `benchmark/overlap.py` found, and excluded_fintabnet.tsv has such reports.
"""

import argparse
import collections
import json
import random
import re
import sys
import tarfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ElementTree
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from netra.paths import DATA, SOURCES  # noqa: E402

HUB = "https://huggingface.co/datasets/bsmock/"
PUBTABLES = HUB + "pubtables-1m/resolve/main/PubTables-1M-Structure_"
FILES = {
    "pubtables": {f"{n}.tar.gz": f"{PUBTABLES}{n}.tar.gz" for n in (
        "Filelists", "Table_Words", "Annotations_Val", "Images_Val", "Annotations_Train", "Images_Train")},
    "fintabnet": {"structure.tar.gz": HUB + "FinTabNet.c/resolve/main/FinTabNet.c-Structure.tar.gz"},
}  # fmt: skip
METADATA = "https://pmc-oa-opendata.s3.amazonaws.com/metadata/{}.1.json"
FREE = ("CC BY", "CC0")
SHARD = 2000
LINE = 0.68  # the height of a line's box, as docs/PIPELINE.md measures it, for one of these words' boxes
LEAST_ROWS, LEAST_COLUMNS = 2, 2
MOST_CROSSED = 0.03  # of a table's words, over a border between two columns


def fetch(source: str):
    folder = DATA / source
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in FILES[source].items():
        path, part = folder / name, folder / f"{name}.part"
        for attempt in range(30):
            if path.exists():
                break
            have = part.stat().st_size if part.exists() else 0
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={have}-"}), timeout=60) as answer:
                    size = int(answer.headers["Content-Range"].rpartition("/")[2])
                    with open(part, "ab") as f:
                        while data := answer.read(1 << 22):
                            f.write(data)
                            if f.tell() % (1 << 30) < len(data):  # a word now and then, or it looks as if it hangs
                                print(f"{name}: {f.tell() >> 30} of {size >> 30} GB", flush=True)
                if part.stat().st_size == size:
                    part.rename(path)
            except OSError as error:
                print(f"{name}: {error}; goes on", flush=True)
                time.sleep(min(10 * (attempt + 1), 120))
        if not path.exists():
            sys.exit(f"{url} doesn't come; start again to go on")
        print(f"{path}: {path.stat().st_size:,} bytes", flush=True)


def excluded(source: str) -> dict[str, str]:
    path = SOURCES / f"excluded_{source}.tsv"
    return dict(line.split("\t")[:2] for line in path.read_text().splitlines()[1:]) if path.exists() else {}


def document_of(name: str) -> str:
    """The article or the report that a table is from."""
    return re.sub(r"_(table|page)_.*", "", name)


def licences(workers: int = 64):
    """Adds the articles whose licence isn't free to the list of those that stay out."""
    names = set()
    with tarfile.open(DATA / "pubtables/Filelists.tar.gz") as archive:
        for part in ("train", "val", "test"):
            rows = archive.extractfile(f"{part}_filelist.txt").read().decode().split()
            names |= {document_of(Path(row).name) for row in rows}

    def ask(name):
        for attempt in range(6):
            try:
                with urllib.request.urlopen(METADATA.format(name), timeout=60) as answer:
                    return name, json.load(answer).get("license_code") or "none"
            except urllib.error.HTTPError as error:
                if error.code in (403, 404):
                    return name, "not found"
            except OSError:
                pass
            time.sleep(2**attempt)
        raise SystemExit(f"no answer about {name}")

    start, found = time.time(), collections.Counter()
    out = {name: why for name, why in excluded("pubtables").items() if not why.startswith("licence")}
    with ThreadPoolExecutor(workers) as pool:
        for i, (name, licence) in enumerate(pool.map(ask, sorted(names)), 1):
            found[licence] += 1
            if licence not in FREE and name not in out:
                out[name] = f"licence: {licence}"
            if i % 20_000 == 0:
                print(f"{i} of {len(names)} articles, {time.time() - start:.0f} s, {dict(found.most_common())}", flush=True)
    path = SOURCES / "excluded_pubtables.tsv"
    path.write_text("document\twhy\n" + "".join(f"{name}\t{why}\n" for name, why in sorted(out.items())))
    print(dict(found.most_common()))


def table_of(name: str, picture: bytes, annotation: bytes, words: list):
    """A `Table`, or a word that says why it isn't used."""
    import cv2

    from netra.fastpage import FastPage
    from netra.grids import INSET, Table, bands_between

    boxes = collections.defaultdict(list)
    for one in ElementTree.fromstring(annotation).iter("object"):
        at = one.find("bndbox")
        boxes[one.find("name").text].append([float(at.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")])
    if len(boxes["table"]) != 1:
        return "no table"
    rows = np.array(sorted(boxes["table row"], key=lambda b: b[1]), np.float32).reshape(-1, 4)
    columns = np.array(sorted(boxes["table column"], key=lambda b: b[0]), np.float32).reshape(-1, 4)
    if len(rows) < LEAST_ROWS or len(columns) < LEAST_COLUMNS:
        return "too small"
    edges = [(a[1:, k] + a[:-1, k + 2]) / 2 for a, k in ((columns, 0), (rows, 1))]
    box = (columns[0, 0], rows[0, 1], columns[-1, 2], rows[-1, 3])

    def place(low, high, k):
        """The first and the last row or column whose middle lies between the two."""
        lines = columns if k == 0 else rows
        middles = (lines[:, k] + lines[:, k + 2]) / 2
        inside = np.flatnonzero((middles > low) & (middles < high))
        return (int(inside[0]), int(inside[-1])) if inside.size else None

    spans = set()
    for one in boxes["table spanning cell"] + boxes["table projected row header"]:
        across, down = place(one[0], one[2], 0), place(one[1], one[3], 1)
        if across and down and (across[0] < across[1] or down[0] < down[1]):
            spans.add((down[0], across[0], down[1], across[1]))
    owner = np.full((len(rows), len(columns)), -1)
    for i, (r0, c0, r1, c1) in enumerate(sorted(spans)):
        if (owner[r0 : r1 + 1, c0 : c1 + 1] >= 0).any():
            return "cells over each other"
        owner[r0 : r1 + 1, c0 : c1 + 1] = i
    spans = sorted(spans)
    heads = 0
    if boxes["table column header"]:
        top = min(b[1] for b in boxes["table column header"])
        found = place(top - 1, max(b[3] for b in boxes["table column header"]), 1)
        # A few tables have a second head further down, which the maps can't show.
        heads = found[1] + 1 if found and found[0] == 0 else -1
    across, down, places, crossed, heights = [], [], [], 0, []
    for word in words:
        x0, y0, x1, y1 = word["bbox"]
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        if not (box[0] <= x <= box[2] and box[1] <= y <= box[3]) or not word["text"].strip():
            continue
        r, c = int((edges[1] < y).sum()), int((edges[0] < x).sum())
        r0, c0, r1, c1 = spans[owner[r, c]] if owner[r, c] >= 0 else (r, c, r, c)
        heights.append(y1 - y0)
        across.append((x0, x1))
        down.append((y0, y1))
        places.append((r if r0 == r1 else -1, c if c0 == c1 else -1))
        if c0 == c1:
            crossed += (edges[0][c - 1] > x0 + 0.3 * (x1 - x0) if c else False) or (edges[0][c] < x1 - 0.3 * (x1 - x0) if c < len(edges[0]) else False)
    if len(places) < 4:
        return "few words"
    if crossed > MOST_CROSSED * len(places):
        return "words over borders"
    rows_of, columns_of = zip(*places)
    grey = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_GRAYSCALE)
    if grey is None:
        return "no picture"
    ink = FastPage(grey, 100, levels=1).levels[0]
    return Table(ink, LINE * float(np.median(heights)), box, bands_between(down, rows_of, len(rows), edges[1], INSET),
                 bands_between(across, columns_of, len(columns), edges[0], 0.0), spans, heads, name)


def shard_of(job):
    from netra.grids import write

    path, items = job
    made, lost = [], collections.Counter()
    for item in items:
        table = table_of(*item)
        if isinstance(table, str):
            lost[table] += 1
        else:
            made.append(table)
    if made:
        write(path, made)
    return len(made), lost


def pieces(source: str, split: str, count: int, share: float):
    """The picture, the labels and the words of each table that may be used, as they come in the archives.
    Labels and words are read first and stay in memory, packed."""
    folder, out = DATA / source, excluded(source)
    labels, words = {}, {}
    is_fintabnet = source == "fintabnet"
    archives = ["structure.tar.gz"] if is_fintabnet else [f"Annotations_{split.title()}.tar.gz", "Table_Words.tar.gz"]
    for archive in archives:
        with tarfile.open(folder / archive, "r|gz") as files:
            for one in files:
                name = Path(one.name).stem
                if one.name.endswith(".xml") and (not is_fintabnet or f"/{split}/" in one.name):
                    if document_of(name) not in out and random.Random(name).random() < share:
                        labels[name] = zlib.compress(files.extractfile(one).read(), 1)
                elif one.name.endswith("_words.json"):
                    # In PubTables-1M the labels come first, so words of other splits are left out here.
                    name = name.removesuffix("_words")
                    if is_fintabnet or name in labels:
                        words[name] = zlib.compress(files.extractfile(one).read(), 1)
                if not is_fintabnet and count and len(words) >= count:
                    break
    given = 0
    with tarfile.open(folder / ("structure.tar.gz" if is_fintabnet else f"Images_{split.title()}.tar.gz"), "r|gz") as files:
        for one in files:
            name = Path(one.name).stem
            if one.name.endswith(".jpg") and name in labels and name in words:
                yield name, files.extractfile(one).read(), zlib.decompress(labels.pop(name)), json.loads(zlib.decompress(words.pop(name)))
                given += 1
                if given == count:
                    return


def make(source: str, split: str, count: int, workers: int, share: float):
    out = DATA / "grids" / f"{source}-{split}"
    out.mkdir(parents=True, exist_ok=True)
    start, made, lost = time.time(), 0, collections.Counter()

    def jobs():
        items, number = [], 0
        for item in pieces(source, split, count, share):
            items.append(item)
            if len(items) == SHARD:
                yield out / f"{number:05}.npz", items
                items, number = [], number + 1
        if items:
            yield out / f"{number:05}.npz", items

    with ProcessPoolExecutor(workers) as pool:
        waiting = collections.deque()
        for job in jobs():
            waiting.append(pool.submit(shard_of, job))
            while len(waiting) > 2 * workers:
                good, bad = waiting.popleft().result()
                made, lost = made + good, lost + bad
                print(f"{made} tables, {time.time() - start:.0f} s", flush=True)
        for one in waiting:
            good, bad = one.result()
            made, lost = made + good, lost + bad
    print(f"{made} tables in {out}, {time.time() - start:.0f} s, not used: {dict(lost)}")
    (out / "done").touch()


def texts(source: str):
    """The words of each table, a line for each, between the name of its article or report and that of the page."""
    with tarfile.open(DATA / source / ("structure.tar.gz" if source == "fintabnet" else "Table_Words.tar.gz"), "r|gz") as files:
        for one in files:
            if one.name.endswith("_words.json"):
                words = json.loads(files.extractfile(one).read())
                page = re.sub(r"_table_.*", "", Path(one.name).name)
                print(document_of(page), " ".join(" ".join(w["text"] for w in words).split()), page, sep="\t")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["fetch", "licences", "make", "texts"])
    p.add_argument("source", nargs="?", choices=list(FILES), default="pubtables")
    p.add_argument("--split", default="train", choices=["train", "val"])
    p.add_argument("--count", type=int, default=0, help="only the first so many tables")
    p.add_argument("--share", type=float, default=1.0, help="of the tables, picked by their names")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.step == "fetch":
        fetch(a.source)
    elif a.step == "texts":
        texts(a.source)
    elif a.step == "licences":
        licences()
    elif (DATA / "grids" / f"{a.source}-{a.split}" / "done").exists():
        print("there already")
    else:
        make(a.source, a.split, a.count, a.workers, a.share)


if __name__ == "__main__":
    main()
