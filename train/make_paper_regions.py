# SPDX-License-Identifier: Apache-2.0
"""Makes pages and tables for the page network and the table network from papers in PubMed Central of 2026, whose XML
says what each piece of text is.

    python train/make_paper_regions.py --list pdfs_2026.tsv --workers 4            570 papers, as training and test pages
    python train/make_paper_regions.py --list pdfs_more.tsv --workers 14           6,500 more, for training

Each paper is downloaded, read by our engine (build/netra), and compared with its XML as `train_structure.py` does it.
Only the pages and tables stay: DATA/regions/papers-SPLIT and DATA/grids/papers-SPLIT, in the formats of
`netra/regions.py` and `netra/grids.py`. It goes on after a stop. A paper that a benchmark has, too, is left out, by
the numbers in DATA/benchmark-keys (`netra/known.py`).
"""

import argparse
import collections
import csv
import json
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from netra.paths import DATA, SOURCES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DPI = 200
KNOWN = ("text", "title", "heading", "item", "caption", "note", "table", "formula", "header", "footer")
MOST_PAGES = 14  # of one paper
FAR = 2.2  # heights of a line between the middles of two lines, from which on they are two regions
EDGE = 0.13  # of a page, for running heads and footers
LONG = 20  # words of a paragraph that says something
LEAST_KNOWN = 0.7  # of a page's lines have to be found in the XML
HEIGHT = 14.0  # pixels of a table's lines, as the largest that training uses
MARGIN = 45  # pixels of the page around a table
SHARD = 1000


def is_upright(lines) -> bool:
    """Whether the page is as the engine has read it. A page with a table on its side isn't."""
    times = np.array([(line["box"][2] - line["box"][0]) / max(line["place"][1] - line["place"][0], 1) for line in lines])
    return np.mean(np.abs(times - np.median(times)) < 0.05 * np.median(times)) > 0.8


def is_in_benchmark(article, keys: np.ndarray) -> bool:
    """Whether the benchmarks have at least half of two of its paragraphs. A single one can be a licence note, and
    papers share eight words here and there in their references and set phrases."""
    from netra import known

    count = 0
    for unit in article.units:
        runs = [run for run in known.runs(" ".join(unit.words)) if known.says_something(run)] if len(unit.words) >= LONG else []
        count += bool(runs) and known.in_benchmarks(runs, keys).mean() >= 0.5
    return count >= 2


def lines_apart(lines, own) -> list[list[int]]:
    """The lines of a paragraph in pieces that lie in one place each, as it can go on in the next column."""
    out: list[list[int]] = []
    for i in own:
        x0, x1, y, h = lines[i]["place"]

        def is_near(j):
            left, right, other, _ = lines[j]["place"]
            apart, gap = abs(other - y), max(left - x1, x0 - right)
            return apart < FAR * h and gap < 0 or apart < 0.5 * h and gap < h

        near = [piece for piece in out if any(map(is_near, piece))]
        out = [piece for piece in out if piece not in near] + [sum(near, []) + [i]]
    return out


def regions_of(look, labels, kinds, units) -> tuple[list, list]:
    """The kinds and the boxes of a page's regions, in pixels of the page. Unsure ones have None as their kind."""
    from netra.truth import KINDS

    lines, groups = look["lines"], collections.defaultdict(list)
    for i, line in enumerate(lines):
        if line["kind"] and (kinds[i] < 0 or KINDS[kinds[i]] == "loose"):
            # An axis of a chart can end in what looks like a page's number.
            at = (line["place"][2] - look["ends"][1]) / (look["ends"][3] - look["ends"][1])
            groups["header" if at < EDGE else "footer" if at > 1 - EDGE else None, -1 - i].append(i)
        elif kinds[i] < 0 or KINDS[kinds[i]] in ("loose", "contents"):
            groups[None, -1 - i].append(i)
        else:
            kind = KINDS[kinds[i]]
            is_title = kind == "heading" and labels[i] is not None and labels[i].level == 1 and look["page"] == 0
            groups["title" if is_title else kind, int(units[i]) if units[i] >= 0 else -1 - i].append(i)
    names, boxes = [], []
    for (kind, _), own in groups.items():
        for piece in [own] if kind == "table" else lines_apart(lines, own):
            b = np.array([lines[i]["box"] for i in piece], float)
            names.append(kind)
            boxes.append([b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()])
    return names, boxes


def grid_of(look, table, page):
    """The table for the table network, or None if its rows and columns aren't clear."""
    from netra.grids import INSET, Table, bands_between

    across, down, spots = [], [], []
    for (i, w), spot in table.words.items():
        line = look["lines"][i]
        x0, y0, x1, y1 = line["box"]
        left, right = line["place"][:2]
        scale = (x1 - x0) / max(right - left, 1e-6)
        a, b = line["words"][w][:2]
        across.append((x0 + (a - left) * scale, x0 + (b - left) * scale))
        down.append((y0, y1))
        spots.append(spot)
    first = min(s.row for s in spots), min(s.column for s in spots)
    count = [max(s.row + s.rows for s in spots) - first[0], max(s.column + s.columns for s in spots) - first[1]]
    if min(count) < 2:
        return None
    bands, boxes = [], []
    for k, ends in ((0, down), (1, across)):
        at = [(s.row, s.rows) if k == 0 else (s.column, s.columns) for s in spots]
        own = np.array([a - first[k] if n == 1 else -1 for a, n in at])
        ends = np.array(ends)
        low, high = (np.array([f(ends[own == i, j]) if (own == i).any() else np.nan for i in range(count[k])]) for f, j in ((np.min, 0), (np.max, 1)))
        # A row that only has cells over several rows, or rows that lie on each other, can't be cut.
        if np.isnan(low).any() or (low[1:] < high[:-1] - 0.35 * np.median(ends[:, 1] - ends[:, 0]) * (k == 0)).any():
            return None
        edges = (low[1:] + high[:-1]) / 2
        bands.append(bands_between(ends, own, count[k], edges, INSET if k == 0 else 0.0))
        boxes.append((ends[:, 0].min(), ends[:, 1].max()))
    spans = {(s.row - first[0], s.column - first[1], s.row + s.rows - 1 - first[0], s.column + s.columns - 1 - first[1])
             for s in spots if s.rows > 1 or s.columns > 1}  # fmt: skip
    is_head = collections.defaultdict(list)
    for s in spots:
        is_head[s.row - first[0]].append(s.is_head)
    heads = next((r for r in range(count[0]) if not all(is_head[r])), -1)
    (top, bottom), (left, right) = boxes
    height = float(np.median([look["lines"][i]["place"][3] for i, _ in table.words]))
    height *= np.median([(b[2] - b[0]) / max(p[1] - p[0], 1e-6) for b, p in ((line["box"], line["place"]) for line in look["lines"])])
    scale = height / HEIGHT
    h, w = page.levels[0].shape
    x0, y0, x1, y1 = max(left - MARGIN, 0), max(top - MARGIN, 0), min(right + MARGIN, w), min(bottom + MARGIN, h)
    ink = page.sample(x0, y0, scale, 0.0, int((y1 - y0) / scale), int((x1 - x0) / scale))
    most = page.contrast()
    image = np.round(np.minimum(ink, most) / most * 255).astype(np.uint8)
    to = lambda v, start: (v - start) / scale
    return Table(image, HEIGHT, (to(left, x0), to(top, y0), to(right, x0), to(bottom, y0)), to(bands[0], y0).astype(np.float32),
                 to(bands[1], x0).astype(np.float32), sorted(spans), heads)  # fmt: skip


def paper(job):
    """Saves the pages of a paper, and returns its tables."""
    import cv2
    import pypdfium2

    from fetch_fonts import get
    from netra import cells, jats, known
    from netra.damage import damage
    from netra.fastpage import FastPage
    from netra.regions import page_input, save
    from netra.truth import settle

    row, engine, out, is_checked = job
    cv2.setNumThreads(1)
    r, tables = random.Random(row["name"]), []
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        pdf, xml, seen = folder / "paper.pdf", folder / "paper.xml", folder / "look.jsonl"
        try:
            pdf.write_bytes(get(row["url"], tries=3))
            xml.write_bytes(get(row["url"].removesuffix(".pdf") + ".xml", tries=3))
            document = pypdfium2.PdfDocument(pdf)
            article = jats.Article(str(xml))
        except Exception as error:  # whatever is wrong with it, there are thousands of others
            return row["name"], 0, [], type(error).__name__
        if is_checked and (is_in_benchmark(article, keys := known.load()) or known.pdf_in_benchmarks(document, keys)):
            return row["name"], 0, [], "in a benchmark"
        pages = sorted(r.sample(range(1, len(document) + 1), min(MOST_PAGES, len(document))))
        source = [sys.executable, ROOT / "page-source/page_source.py", "--ocr-all", "--pages", ",".join(map(str, pages)), "--", pdf]
        stream = subprocess.run(source, capture_output=True).stdout
        command = [engine, "--models", ROOT / "models", "--cores", "1", "--format", "look"]
        run = subprocess.run(command, input=stream, capture_output=True)
        if run.returncode not in (0, 3):
            return row["name"], 0, [], "engine"
        seen.write_bytes(run.stdout)
        made = 0
        for has_drawn_tables, look, labels, words in jats.pages_with_labels(article, seen):
            lines = look["lines"]
            if not lines or not is_upright(lines):
                continue
            kinds, units = settle(look, labels, True, has_drawn_tables)
            try:
                grey = document[look["page"]].render(scale=DPI / 72, grayscale=True).to_numpy()
            except pypdfium2.PdfiumError:
                continue
            grey = np.ascontiguousarray(grey[:, :, 0] if grey.ndim == 3 else grey)
            clean = FastPage(grey, DPI)
            for table in cells.from_article(look, article.units, words):
                grid = grid_of(look, table, clean)
                if grid:
                    grid.name = f"{row['name']}-{look['page'] + 1}"
                    tables.append(grid)
            body = [i for i, line in enumerate(lines) if line["kind"] == 0]
            if not body or np.mean([kinds[i] >= 0 for i in body]) < LEAST_KNOWN:
                continue
            names, boxes = regions_of(look, labels, kinds, units)
            worn = FastPage(damage(255 - grey, r, r.random() * 0.8), DPI) if row["split"] == "train" and r.random() < 0.5 else clean
            image, frame = page_input(worn)
            boxes = (np.array(boxes) - [frame.ox, frame.oy] * 2) / frame.ux
            save(out / f"{row['name']}-{look['page'] + 1}.npz", image, boxes, names, KNOWN)
            made += 1
    return row["name"], made, tables, ""


def main():
    from netra import grids, known

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", default="pdfs_2026.tsv")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--count", type=int, default=0, help="only so many papers")
    p.add_argument("--engine", default=str(ROOT / "build/netra"))
    p.add_argument("--unchecked", action="store_true", help="don't compare with the benchmarks, for a rehearsal")
    a = p.parse_args()
    if not a.unchecked and known.load() is None:
        sys.exit(f"{known.FILE} isn't there; benchmark/overlap.py --keys writes it")
    if not Path(a.engine).exists():
        sys.exit("there is no engine; tools/setup.sh and tools/rattle-build.sh build/netra programs/netra.rs -O3 make it")
    with open(SOURCES / a.list, newline="") as f:
        rows = [row for row in csv.DictReader(f, delimiter="\t") if row["source"] == "pmc"]
    rows = rows[: a.count or None]
    folders = {split: DATA / "regions" / f"papers-{split}" for split in ("train", "test")}
    tables = {split: DATA / "grids" / f"papers-{split}" for split in ("train", "test")}
    for folder in (*folders.values(), *tables.values()):
        folder.mkdir(parents=True, exist_ok=True)
    # Papers count as done once their tables are on the disk, too.
    log = DATA / "regions" / "papers.done"
    done = set(log.read_text().split()) if log.exists() else set()
    jobs = [(row, a.engine, folders[row["split"]], not a.unchecked) for row in rows if row["name"] not in done]
    split_of = {row["name"]: row["split"] for row in rows}
    waiting, names = collections.defaultdict(list), collections.defaultdict(list)
    start, pages, lost = time.time(), 0, collections.Counter()

    def write(split):
        if waiting[split]:
            grids.write(tables[split] / f"{Path(a.list).stem}-{names[split][0]}.npz", waiting[split])
        with open(log, "a") as f:
            f.writelines(f"{name}\n" for name in names[split])
        waiting[split], names[split] = [], []

    count = 0
    with ProcessPoolExecutor(a.workers) as pool:
        for i, (name, made, found, problem) in enumerate(pool.map(paper, jobs), 1):
            split = split_of[name]
            waiting[split] += found
            names[split].append(name)
            pages, count = pages + made, count + len(found)
            lost[problem] += bool(problem)
            if len(waiting[split]) >= SHARD:
                write(split)
            if i % 20 == 0 or i == len(jobs):
                print(f"{i} of {len(jobs)} papers, {pages} pages, {count} tables, {time.time() - start:.0f} s", flush=True)
    for split in list(names):
        write(split)
    print(f"not used: {dict(+lost)}")


if __name__ == "__main__":
    main()
