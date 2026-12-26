# SPDX-License-Identifier: Apache-2.0
"""Looks for text that training lines or documents share with the pages of the benchmark.

usage: overlap.py FOLDER ...
       overlap.py --documents LIST.tsv
       overlap.py --keys KEYS.npy

Each FOLDER holds lines that training reads, as shards of train/make_lines.py. This prints each run of
eight words that such a line shares with a page, so that a person can tell set phrases, such as licence
notes, from a document that is in both. It only reads, and nothing it prints may reach training. Needs
data.py's pages (`omnidoc`, `bhl` and `olmocr-full`), and pdftotext for the text of olmOCR-bench's PDFs. The
two versions of ParseBench count too if they are there, in folders called `parsebench*`. So do the full sets.

The second form is for sets that are older than the benchmarks, such as DocLayNet. It reads lines with a
document's name, some of its text and the name of the page, with tabs between, and writes the documents that
share too much with one page of a benchmark to LIST.tsv, or that have a page which a benchmark's file is named
after. Training then leaves these out. Too much are two runs, or ten with a page of ParseBench, as its
business reports are full of set phrases. But 30% of all runs of a page are always too much. A run that more
than 20 documents have, such as a licence note, doesn't count.

The third form writes a number for each run on a page. With these, `train/pack_lines.py` leaves out the lines
that a page has too, on a machine that has none of the pages. Run it again when a benchmark is added.
"""

import json
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "train"))
from netra.known import WORDS, keys, runs  # noqa: E402

DATA = Path(os.environ.get("NETRA_BENCH_HOME", Path.home() / "netra-bench")) / "data"
COMMON = 20  # documents that have a run which is a set phrase


def omnidoc_texts():
    """All text of OmniDocBench in any language, with that of its tables."""
    labels = DATA / "omnidoc/labels.json"
    for number, page in enumerate(json.loads(labels.read_text()) if labels.exists() else ()):
        for block in page["layout_dets"]:
            for text in (block.get("text"), re.sub(r"<[^>]*>", " ", block.get("html") or "")):
                if text:
                    yield f"omnidoc/{number}", text


def parsebench_texts():
    """The text of ParseBench's pages, in both versions, and what its answers say, as some pages are only images."""
    for folder in sorted(DATA.glob("parsebench*")):
        files = sorted(folder.rglob("*.pdf"))
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            for path, text in zip(files, pool.map(text_of, files)):
                yield f"{folder.name}/{path.name}", text
        for path in sorted(folder.glob("*.jsonl")):
            for line in path.read_text().splitlines():
                test = json.loads(line)
                page = f"{folder.name}/{Path(str(test.get('pdf') or test.get('document'))).name}"
                yield page, re.sub(r"<[^>]*>", " ", test.get("expected_markdown") or "")
                # The rest is mostly places of words. This is what single regions say.
                for text in re.findall(r'"text": "((?:[^"\\]|\\.)*)"', str(test.get("rule") or test.get("test_rules") or "")):
                    yield page, re.sub(r"\\.", " ", text)


def text_of(path: Path) -> str:
    return subprocess.run(["pdftotext", "-q", path, "-"], capture_output=True).stdout.decode(errors="replace")


def benchmark() -> dict[str, set[str]]:
    """Each run of words with the pages that have it."""
    pages: dict[str, set[str]] = {}

    def add(page: str, text: str):
        for one in runs(text):
            pages.setdefault(one, set()).add(page)

    for block, text in json.loads((DATA / "omnidoc/truth.json").read_text()).items():
        add("omnidoc/" + block.split("#")[0], text)
    for page, text in omnidoc_texts():
        add(page, text)
    whole, part = DATA / "bhl-full/truth.json", DATA / "bhl/truth.json"
    bhl = whole if whole.exists() else part
    for page, truth in json.loads(bhl.read_text()).items() if bhl.exists() else ():
        add("bhl/" + page, truth["text"])
    for path in sorted((DATA / "olmocr/pdfs").rglob("*.pdf")):
        add("olmocr/" + path.name, text_of(path))
    for page, text in parsebench_texts():
        add(page, text)
    # Scans have no text of their own, so take what the tests ask for.
    for path in sorted((DATA / "olmocr").glob("*.jsonl")):
        for test in map(json.loads, path.read_text().splitlines()):
            for key in ("text", "before", "after"):
                add("olmocr/" + str(test.get("pdf")), str(test.get(key) or ""))
    return pages


def as_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text)


def check_documents(out: Path):
    pages = benchmark()
    files = " ".join(sorted({as_name(path.stem) for path in DATA.rglob("*.*")}))
    print(f"{len(pages)} runs of {WORDS} words in the benchmark", flush=True)
    owners: dict[str, set[str]] = {}  # of each run that is shared
    names, named = set(), set()
    for line in sys.stdin:
        name, text, *page = line.rstrip("\n").split("\t")
        names.add(name)
        if page and page[0] and as_name(page[0]) in files:
            named.add(name)
        for one in runs(text) & pages.keys():
            owners.setdefault(one, set()).add(name)
    shared: dict[tuple[str, str], int] = {}
    for one, own in owners.items():
        if len(own) <= COMMON:
            for name in own:
                for page in pages[one]:
                    shared[name, page] = shared.get((name, page), 0) + 1
    sizes = Counter(page for own in pages.values() for page in own)
    most: dict[str, int] = {}
    concerned = set()
    for (name, page), count in shared.items():
        if count >= min(10 if page.startswith("parsebench") else 2, max(2, 0.3 * sizes[page])):
            most[name] = max(most.get(name, 0), count)
            concerned.add(page)
    why = {name: f"shares {count} runs of words with a benchmark page" for name, count in most.items()}
    why |= {name: "a benchmark names one of its pages" for name in named}
    out.write_text("document\twhy\n" + "".join(f"{name}\t{why[name]}\n" for name in sorted(why)))
    print(f"{len(names)} documents, {len({name for name, _ in shared})} share a run, {len(most)} share too much with one of {len(concerned)} pages, and {len(named)} are named")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--documents":
        return check_documents(Path(sys.argv[2]))
    pages = benchmark()
    print(f"{len(pages)} runs of {WORDS} words in the benchmark")
    if sys.argv[1] == "--keys":
        found = keys(pages)
        np.save(sys.argv[2], found)
        return print(f"{len(found)} of them in {sys.argv[2]}")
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
