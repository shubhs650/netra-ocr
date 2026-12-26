# SPDX-License-Identifier: Apache-2.0
"""Looks for text that training lines share with the pages of the benchmark.

usage: overlap.py FOLDER ...

Each FOLDER holds lines that training reads, as shards of train/make_lines.py. This prints each run of
eight words that such a line shares with a page, so that a person can tell set phrases, such as licence
notes, from a document that is in both. It only reads, and nothing it prints may reach training. Needs
data.py's pages, and pdftotext for the text of the PDFs of olmOCR-bench and ParseBench. The full sets
count too if they are there.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("NETRA_BENCH_HOME", Path.home() / "netra-bench")) / "data"
WORDS = 8


def runs(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(words[i : i + WORDS]) for i in range(len(words) - WORDS + 1)}


def benchmark() -> dict[str, set[str]]:
    """Each run of words with the pages that have it."""
    pages: dict[str, set[str]] = {}

    def add(page: str, text: str):
        for one in runs(text):
            pages.setdefault(one, set()).add(page)

    for block, text in json.loads((DATA / "omnidoc/truth.json").read_text()).items():
        add("omnidoc/" + block.split("#")[0], text)
    whole = DATA / "bhl-full/truth.json"
    for page, truth in json.loads((whole if whole.exists() else DATA / "bhl/truth.json").read_text()).items():
        add("bhl/" + page, truth["text"])
    for name in ("olmocr", "parsebench"):
        for path in sorted((DATA / name).rglob("*.pdf")):
            text = subprocess.run(["pdftotext", "-q", path, "-"], capture_output=True).stdout
            add(f"{name}/{path.name}", text.decode(errors="replace"))
    # Scans have no text of their own, so take what the tests ask for.
    for path in sorted((DATA / "olmocr").glob("*.jsonl")):
        for test in map(json.loads, path.read_text().splitlines()):
            for key in ("text", "before", "after"):
                add("olmocr/" + str(test.get("pdf")), str(test.get(key) or ""))
    return pages


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    pages = benchmark()
    print(f"{len(pages)} runs of {WORDS} words in the benchmark")
    for folder in map(Path, sys.argv[1:]):
        count, shared = 0, {}
        for shard in sorted(folder.glob("*.npz")):
            with np.load(shard) as file:
                lines = file["texts"].tobytes().decode().split("\n")
            count += len(lines)
            for line in lines:
                for one in runs(line) & pages.keys():
                    shared[one] = shared.get(one, 0) + 1
        print(f"\n{folder}: {count} lines, {len(shared)} runs shared")
        for one, times in sorted(shared.items()):
            print(f"  {times:4}  {one}  ({len(pages[one])} pages, such as {min(pages[one])})")


if __name__ == "__main__":
    main()
