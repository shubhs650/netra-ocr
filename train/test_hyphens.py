# SPDX-License-Identifier: Apache-2.0
"""Measures how often a word that a line's end splits is put together rightly, with its hyphen or
without.

    python train/test_hyphens.py --program build/page-proved --show 20

It reads pages of the documents in `train/data_sources/pdfs_2026.tsv`. What is right comes from
counting: a pair such as "long-" and "term" keeps its hyphen if "long-term" is more than twice as
frequent within the lines of those pages and of our texts as "longterm". Pairs that are rare both
ways don't count. The rule's four numbers come from the training documents.
"""

import argparse
import csv
import random
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fetch_pdfs import LIST, PDFS  # noqa: E402
from netra.heads import Seen, find_kinds  # noqa: E402
from netra.hyphens import Split, find_joints  # noqa: E402
from netra.language import Language  # noqa: E402
from read_light import read  # noqa: E402

ROOT = Path(__file__).parent.parent
TEXTS = PDFS.parent / "text"
WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_language = {}


def page_joints(job):
    """The page's words that stand within lines, and its pairs: two halves, and whether the rule
    keeps the hyphen, or None if it doesn't join them."""
    import pypdfium2

    from netra.pdftext import Page

    name, numbers, program, models = job
    if models not in _language:
        _language[models] = Language(f"{models}/language.nlm")
    words, pairs = Counter(), []
    document = pypdfium2.PdfDocument(PDFS / f"{name}.pdf")
    for number in numbers:
        grey: np.ndarray = Page(document, number, 200).grey
        found = [
            (x0, x1, (y0 + y1) / 2, max(y1 - y0, 1), text)
            for (x0, y0, x1, y1), text in read(grey, program, models)
        ]
        kinds = find_kinds([Seen(*line) for line in found], 0, grey.shape[0]) if found else []
        lines = [Split(*line, block=0, kind=kind) for line, kind in zip(found, kinds)]
        for line in lines:
            inner = WORD.findall(line.text)
            words.update(w.lower() for w in inner[1 : len(inner) - line.text.endswith("-")])
        joints = find_joints(lines, _language[models])
        for line, joint in zip(lines, joints):
            if joint:
                first = re.search(WORD.pattern + "-$", line.text)
                second = WORD.match(lines[joint.line].text)
                if first and second:
                    pairs.append((first[0][:-1], second[0], joint.keeps_hyphen))
    return words, pairs


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--program", required=True, help="bench/page.rs, built")
    p.add_argument("--models", default=str(ROOT / "models"))
    p.add_argument("--pages", type=int, default=4, help="of each document")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--show", type=int, default=0, help="also show so many mistakes")
    a = p.parse_args()

    import pypdfium2

    with open(LIST, encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file, delimiter="\t")]
    rows = [row for row in rows if (PDFS / f"{row['name']}.pdf").exists()]
    jobs = []
    for row in rows:
        count = len(pypdfium2.PdfDocument(PDFS / f"{row['name']}.pdf"))
        numbers = random.Random(row["name"]).sample(range(count), min(a.pages, count))
        jobs.append((row["name"], numbers, a.program, a.models))
    words = Counter()
    for path in TEXTS.glob("*.txt"):
        with open(path, encoding="utf-8", errors="ignore") as file:
            for line in file:
                words.update(w.lower() for w in WORD.findall(line))
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(page_joints, jobs))
    for more, _ in results:
        words.update(more)

    for split in ("train", "test"):
        total, wrong, kept, unknown = 0, [], 0, 0
        for row, (_, pairs) in zip(rows, results):
            for first, second, keeps in pairs if row["split"] == split else []:
                whole = words[(first + second).lower()]
                apart = words[f"{first}-{second}".lower()]
                if not (whole > 2 * apart + 1 or apart > 2 * whole + 1):
                    unknown += 1
                    continue
                total += 1
                kept += apart > whole
                if keeps != (apart > whole):
                    wrong.append(f"{first}-{'' if keeps else ' + '}{second}")
        print(f"{split}: {total} split words, {100 * len(wrong) / max(total, 1):.2f}% joined wrongly, "
              f"{100 * kept / max(total, 1):.2f}% if all lost their hyphens, {unknown} unknown")
        for text in random.Random(0).sample(wrong, min(a.show, len(wrong))):
            print("   ", text)


if __name__ == "__main__":
    main()
