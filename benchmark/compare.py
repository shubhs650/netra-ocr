# SPDX-License-Identifier: Apache-2.0
"""Compares two versions of our engine page by page, from the raw output that run.py kept.

usage: compare.py OLD_RESULTS [ENGINE]     (with $NETRA_BENCH_HOME/venv-score/bin/python)

OLD_RESULTS is a copy of the folder `results` from before a run with --again. For each score, this
prints the old and the new one, and the difference with its 95% interval over 1,000 random draws of the
pages. A difference whose interval includes 0 may be chance.
"""

import sys
from pathlib import Path

from score import PARTS, RESULTS, average, bhl_pages, olmocr_pages, omnidoc_pages, outputs, share, with_range


def show(name: str, old: dict, new: dict, statistic):
    """old and new hold one unit for each page."""
    pairs = [(old[page], new[page]) for page in old.keys() & new.keys()]
    pairs.sort()
    difference = with_range(pairs, lambda some: statistic([n for _, n in some]) - statistic([o for o, _ in some]))
    before, after = (statistic([pair[i] for pair in pairs]) for i in (0, 1))
    low, high = difference["low"], difference["high"]
    print(f"{name:>16} {before:8.4f} {after:8.4f}   {after - before:+.4f} ({low:+.4f} to {high:+.4f}), {len(pairs)} pages")


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    folders, engine = (Path(sys.argv[1]), RESULTS), (sys.argv[2:] or ["netra"])[0]
    for name in ("omnidoc", "omnidoc-margin"):
        both = [omnidoc_pages(outputs(name, engine, folder), name)[0] for folder in folders]
        show(name, *({page: share(blocks) for page, blocks in one.items()} for one in both), average)
    both = [bhl_pages(outputs("bhl", engine, folder)) for folder in folders]
    show("bhl", *({page: edits for page, (_, edits) in one.items()} for one in both), share)
    both = [outputs("olmocr", engine, folder) for folder in folders]
    for part in PARTS:
        show(part, *(olmocr_pages(found, part) for found in both), share)


if __name__ == "__main__":
    main()
