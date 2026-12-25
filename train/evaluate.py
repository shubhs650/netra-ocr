# SPDX-License-Identifier: Apache-2.0
"""Measures the models on made lines and pages with unseen fonts and texts, next to Tesseract.

    python train/evaluate.py lines --finder models/finder.ntr --reader models/reader.ntr --count 2000
    python train/evaluate.py lines --finder models/finder.ntr --reader models/reader.ntr --sets clean --count 48000
    python train/evaluate.py pages --finder models/finder.ntr --reader models/reader.ntr --count 40

Both engines get the same pixels, at 200 dpi. Errors are in percent of the characters: `exact`
counts each character as it is, and `plain` has one form for quotes, dashes and raised digits.
Tesseract is run at 200 dpi and enlarged to 300 dpi, and the better of the two counts.
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from netra.charset import plain  # noqa: E402
from netra.pipeline import Models, load, run  # noqa: E402
from netra.score import best_path, error_rates  # noqa: E402

# Fonts of printed documents. Display fonts have their own line in the table.
TEXT_FONTS = {"Serif": 50, "Sans Serif": 40, "Monospace": 10}
SETS = {
    "clean": dict(level=0.0, categories=TEXT_FONTS, points=(8, 12)),
    "damaged": dict(level=(0.25, 0.9), categories=TEXT_FONTS, points=(8, 12)),
    "small, clean": dict(level=0.0, categories=TEXT_FONTS, points=(5.5, 7.5)),
    "display fonts, clean": dict(level=0.0, categories={"Display": 1}, points=(12, 24)),
}


def make_lines(job):
    from netra.render import LineMaker

    name, part, count = job
    cv2.setNumThreads(1)
    spec = SETS[name]
    maker = LineMaker("test", f"evaluate {name} {part}", spec["categories"])
    maker.size = lambda: maker.rng.uniform(*spec["points"]) * 200 / 72
    out = []
    while len(out) < count:
        level = spec["level"]
        if isinstance(level, tuple):
            level = maker.rng.uniform(*level)
        grey, box, text = maker.raw(level)
        x0, x1, top, bottom = box
        room = 0.125 * (bottom - top)
        rows = slice(max(0, round(top - room)), round(bottom + room))
        columns = slice(max(0, round(x0) - 8), round(x1) + 8)
        out.append((maker.crop(grey, box, jitter=0.0), grey[rows, columns], text, maker.style.font.family))
    return out


def read_lines(job):
    import torch

    torch.set_num_threads(1)
    reader, crops = job
    net, _ = load(reader)
    return [best_path(run(net, crop)[:, 0].T) for crop in crops]


class Cut:
    """Stands in for a page, for lines that are cut out already."""

    def __init__(self, crop):
        self.crop = crop

    def cut(self, _, rise=0):
        return self.crop


def read_lines_whole(job):
    """The same with the engine's other steps: the careful reader and the language model."""
    import torch

    torch.set_num_threads(1)
    reader, finder, crops = job
    models = Models(finder, reader)
    return ["".join(char.char for char in models.read_line(Cut(crop), None).chars) for crop in crops]


def tesseract(images: list[np.ndarray], mode: int, scale: float = 1.0) -> list[str]:
    """What Tesseract reads in each image, on one thread."""
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for i, image in enumerate(images):
            if scale != 1.0:
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            if mode == 7:  # it wants some paper around a line
                image = cv2.copyMakeBorder(image, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=int(np.percentile(image, 80)))
            paths.append(f"{folder}/{i}.png")
            cv2.imwrite(paths[-1], image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        Path(folder, "list.txt").write_text("\n".join(paths) + "\n")
        done = subprocess.run(
            ["tesseract", f"{folder}/list.txt", "stdout", "--psm", str(mode), "--dpi", str(round(200 * scale)), "-l", "eng"],
            capture_output=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"}, check=True)
        pages = done.stdout.decode().split("\f")
        # Form feeds stand between pages, and in some versions after the last one too.
        assert len(pages) in (len(images), len(images) + 1), (len(pages), len(images))
        return [" ".join(p.split()) for p in pages[: len(images)]]


def show(name, engine, pairs):
    rates = {k: round(v, 2) for k, v in error_rates(pairs).items()}
    print(json.dumps({"set": name, "engine": engine, "count": len(pairs), **rates}), flush=True)
    return rates


def show_fonts(name, engine, families, pairs):
    """A few fonts can hold most of the errors, and the mean over all lines doesn't say so."""
    groups = defaultdict(list)
    for family, pair in zip(families, pairs):
        groups[family].append(pair)
    rates = {family: error_rates(some)["plain"] for family, some in groups.items()}
    chars = {family: sum(len(plain(truth)) for truth, _ in some) for family, some in groups.items()}
    wrong = {family: rates[family] * chars[family] for family in groups}
    ranked = sorted(wrong, key=wrong.get, reverse=True)
    worst, others = ranked[:6], ranked[6:]
    print(json.dumps({
        "set": name, "engine": engine, "font families": len(groups),
        "median family": round(float(np.median([*rates.values()])), 2),
        "most errors": {f: {"plain": round(rates[f], 1), "share of errors": round(100 * wrong[f] / sum(wrong.values()))} for f in worst},
        "without these": round(sum(wrong[f] for f in others) / max(1, sum(chars[f] for f in others)), 2),
    }, ensure_ascii=False), flush=True)


def lines(a, pool):
    for name in a.sets or SETS:
        parts = max(8, a.count // 500)
        made = [x for p in pool.map(make_lines, [(name, i, a.count // parts) for i in range(parts)]) for x in p]
        cuts = [[m[0] for m in made[i :: a.workers]] for i in range(a.workers)]
        read = [None] * len(made)
        for i, some in enumerate(pool.map(read_lines, [(a.reader, c) for c in cuts])):
            read[i :: a.workers] = some
        pairs = [(m[2], text) for m, text in zip(made, read)]
        show(name, "the reader alone", pairs)
        if a.finder:
            for i, some in enumerate(pool.map(read_lines_whole, [(a.reader, a.finder, c) for c in cuts])):
                read[i :: a.workers] = some
            pairs = [(m[2], text) for m, text in zip(made, read)]
            show(name, "netra", pairs)
        show_fonts(name, "netra" if a.finder else "the reader alone", [m[3] for m in made], pairs)
        if a.worst:
            worst = [p for p in pairs if p[0] != p[1]]
            for truth, read in random.Random(0).sample(worst, min(a.worst, len(worst))):
                print("   ", repr(truth), "->", repr(read))
        if a.tesseract:
            greys, truths = [m[1] for m in made], [m[2] for m in made]
            cuts = [greys[i::16] for i in range(16)]
            for scale in (1.0, 1.5):
                jobs = [pool.submit(tesseract, c, 7, scale) for c in cuts]
                read = [None] * len(greys)
                for i, job in enumerate(jobs):
                    read[i::16] = job.result()
                show(name, f"tesseract at {200 * scale:.0f} dpi", list(zip(truths, read)))


_models = {}


def read_page(job):
    import torch

    from netra import pipeline
    from netra.fastpage import FastPage

    torch.set_num_threads(1)
    pipeline.Page = FastPage
    finder, reader, path = job
    if not _models:
        _models["it"] = Models(finder, reader)
    grey = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return "\n".join(line.text for line in _models["it"].read(grey, 200))


def pages(a, pool):
    """Whole pages of one column, so that the order of the lines is never in doubt."""
    from netra.paths import DATA

    for name, level in (("clean", 0.0), ("damaged", None)):
        folder = DATA / "page-images" / f"evaluate-{name}"
        # Pages of an earlier version of the generator would give other results.
        shutil.rmtree(folder, ignore_errors=True)
        make = [sys.executable, str(Path(__file__).parent / "make_pages.py"), "--name", folder.name, "--split", "test",
                "--images", "--kind", "plain", "--pages", str(a.count), "--workers", str(a.workers)]
        subprocess.run(make + (["--level", "0"] if level == 0.0 else []), check=True, capture_output=True)
        files = sorted(folder.glob("*.json"))[: a.count]
        truths = [" ".join(line["text"] for line in json.loads(f.read_text())["lines"]) for f in files]
        images = [str(f.with_suffix(".png")) for f in files]
        read = list(pool.map(read_page, [(a.finder, a.reader, i) for i in images]))
        show(f"pages, {name}", "netra", [(t, " ".join(r.split())) for t, r in zip(truths, read)])
        if a.tesseract:
            greys = [cv2.imread(i, cv2.IMREAD_GRAYSCALE) for i in images]
            for scale in (1.0, 1.5):
                jobs = [pool.submit(tesseract, [g], 3, scale) for g in greys]
                show(f"pages, {name}", f"tesseract at {200 * scale:.0f} dpi", [(t, j.result()[0]) for t, j in zip(truths, jobs)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["lines", "pages"])
    p.add_argument("--reader", required=True)
    p.add_argument("--finder", help="for lines, this adds the engine's result with all of its steps")
    p.add_argument("--count", type=int, default=2000)
    p.add_argument("--sets", nargs="*", choices=list(SETS))
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--tesseract", action="store_true", help="run Tesseract on the same images too")
    p.add_argument("--worst", type=int, default=0, help="show this many lines with errors")
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        (lines if a.what == "lines" else pages)(a, pool)


if __name__ == "__main__":
    main()
