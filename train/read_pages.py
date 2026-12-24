# SPDX-License-Identifier: Apache-2.0
"""Reads test pages with the engine and with the plain Python version, and compares both with the
true text.

    python train/make_pages.py --name test --split test --images --pages 100
    python train/read_pages.py --name test --models models

Each read line counts for the true line whose box holds its center. If it also covers the centers of
other true lines in its row, such as cells of a table, it counts for all of them together. Text of
true lines that nobody read, and of read lines where there is no true one, counts as errors too.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from netra import pipeline  # noqa: E402
from netra.fastpage import FastPage  # noqa: E402
from netra.paths import DATA  # noqa: E402
from netra.score import distance, error_rates  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
_models = {}


def with_engine(program: str, folder: str, image: str) -> list[tuple[float, float, float, str]]:
    """The center, the length and the text of each line."""
    run = subprocess.run([program, folder, image, "200", "0"], capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"{image}: {run.stdout}{run.stderr}")
    lines = []
    for line in run.stdout.splitlines():
        _, _, bounds, text = line.split("\t", 3)
        x0, y0, x1, y1 = json.loads(bounds)
        lines.append(((x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0), text))
    return lines


def with_python(folder: str, grey: np.ndarray) -> list[tuple[float, float, float, str]]:
    if folder not in _models:
        _models[folder] = pipeline.Models(f"{folder}/finder.ntr", f"{folder}/reader.ntr")
    lines = _models[folder].read(grey, 200)
    return [(line.place.cx, line.place.cy, line.place.length, line.text) for line in lines]


def shorten(text: str) -> str:
    """Nobody counts the dots between an entry and its page number."""
    return re.sub(r"[ .·…]{5,}", " ... ", text).strip()


def pairs(truth: list[dict], read: list[tuple[float, float, float, str]]) -> tuple[list, int]:
    """Pairs of true and read text, and how many read lines are in the reader's order."""
    parts: list[list[tuple[float, str]]] = [[] for _ in truth]
    group = list(range(len(truth)))  # the first true line of those that were read as one
    found, extra = [], []
    for x, y, length, text in read:
        best, covered = None, []
        for k, line in enumerate(truth):
            dx, dy = x - line["cx"], y - line["cy"]
            along = dx * line["ux"] + dy * line["uy"]
            across = abs(dy * line["ux"] - dx * line["uy"])
            if across >= line["height"] * 0.6:
                continue
            if abs(along) < length / 2:
                covered.append(k)
            if abs(along) < line["length"] / 2 and (best is None or across < best[0]):
                best = (across, k)
        if best is None and not covered:
            extra.append(("", text))
            continue
        all_of_them = covered + [best[1]] if best else covered
        first = min(group[k] for k in all_of_them)
        joined = {group[k] for k in all_of_them}
        group = [first if g in joined else g for g in group]
        found.append(best[1] if best else covered[0])
        line = truth[found[-1]]
        parts[found[-1]].append((x * line["ux"] + y * line["uy"], text))
    joined = []
    for first in sorted(set(group)):
        some = [k for k in range(len(truth)) if group[k] == first]
        some.sort(key=lambda k: truth[k]["cx"] * truth[k]["ux"] + truth[k]["cy"] * truth[k]["uy"])
        texts = [text for _, text in sorted(part for k in some for part in parts[k])]
        joined.append((" ".join(truth[k]["text"] for k in some), " ".join(texts)))
    joined = [(shorten(true), shorten(text)) for true, text in joined]
    breaks = sum(b not in (a, a + 1) for a, b in zip(found, found[1:]))
    return joined + extra, breaks


def one(job):
    path, folder, program = job
    # Each worker has one CPU. More threads than CPUs would wait for each other.
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    truth = json.loads(path.with_suffix(".json").read_text())["lines"]
    with tempfile.NamedTemporaryFile(suffix=".pgm") as file:
        cv2.imwrite(file.name, grey)
        engine = with_engine(program, folder, file.name)
    python = with_python(folder, grey)
    return path.stem, pairs(truth, engine), pairs(truth, python), engine, python


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--models", default=str(ROOT / "models"))
    p.add_argument("--pages", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--worst", type=int, default=0, help="also show this many of the worst lines")
    p.add_argument("--plain-program", help="a program built before, instead of building one")
    a = p.parse_args()
    program = a.plain_program or str(ROOT / "build/bench-page")
    if not a.plain_program:
        subprocess.run([ROOT / "tools/rattle-build.sh", program, "bench/page.rs", "-O3"],
                       cwd=ROOT, check=True, capture_output=True)
    pipeline.Page = FastPage  # the same bits, sooner
    pages = sorted((DATA / "page-images" / a.name).glob("*.png"))[: a.pages]
    totals = {"engine": [], "python": []}
    breaks = {"engine": 0, "python": 0}
    lines = same = 0
    per_page = []
    with ProcessPoolExecutor(a.workers) as pool:
        for name, engine, python, e, q in pool.map(one, [(p, a.models, program) for p in pages]):
            totals["engine"] += engine[0]
            totals["python"] += python[0]
            breaks["engine"] += engine[1]
            breaks["python"] += python[1]
            lines += max(len(e), len(q))
            same += sum(x[3] == y[3] for x, y in zip(e, q))
            per_page.append((error_rates(engine[0])["exact"], name))
    print(f"{len(pages)} pages, {len(totals['engine'])} lines")
    print(f"{same} of {lines} lines have the same text from the engine and from Python")
    for name, each in totals.items():
        rates = error_rates(each)
        missed = sum(read == "" for _, read in each)
        extra = sum(truth == "" for truth, _ in each)
        print(f"{name}: {rates['exact']:.3f}% character error, {rates['plain']:.3f}% plain, "
              f"{rates['lines_right']:.1f}% of lines right, {missed} missed, {extra} extra, "
              f"{breaks[name]} not after the line before")
    print("worst pages:", " ".join(f"{name}:{rate:.1f}%" for rate, name in sorted(per_page)[-8:]))
    wrong = sorted(totals["engine"], key=lambda pair: -distance(*pair))
    for truth, read in wrong[: a.worst]:
        print(f"  true: {truth}\n  read: {read}")


if __name__ == "__main__":
    main()
