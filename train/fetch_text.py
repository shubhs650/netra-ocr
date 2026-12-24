# SPDX-License-Identifier: Apache-2.0
"""Downloads the text that the generator prints: one paragraph a line, in DATA/text.

    python train/fetch_text.py            the sources that train/data_sources/books.tsv lists
    python train/fetch_text.py --update   chooses the books again from Project Gutenberg's catalog

- Books from Project Gutenberg that are in the public domain in the USA. Its header and footer
  are cut off, so its name isn't on the text.
- Two titles of the US Code of Federal Regulations, for technical and legal English. Works of the
  US government have no copyright.
- Abstracts from arXiv, whose metadata is CC0.
"""

import argparse
import csv
import hashlib
import html
import io
import re
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fetch_fonts import get  # noqa: E402
from netra.paths import DATA, SOURCES  # noqa: E402

LIST = SOURCES / "books.tsv"
TEXT = DATA / "text"
CATALOG = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
MIRROR = "https://gutenberg.pglaf.org/cache/epub/{0}/pg{0}.txt"
CFR = "https://www.govinfo.gov/bulkdata/ECFR/title-{0}/ECFR-title{0}.xml"
CFR_TITLES = {29: "Labor, with the safety rules for machines", 49: "Transportation"}
ARXIV = "https://export.arxiv.org/api/query?search_query=cat:{}&start=0&max_results=1500&sortBy=submittedDate&sortOrder=ascending"
ARXIV_KINDS = ["physics.ins-det", "physics.flu-dyn", "cond-mat.mtrl-sci", "q-bio.PE", "eess.SY"]

# How many books of each kind, by words in the catalog's subjects and shelves.
KINDS = {
    "nature": (45, r"Natural history|Zoology|Botany|Birds|Insects|Plants|Fishes|Mammals|Mollusks|Paleontology"),
    "technical": (45, r"Engineering|Machinery|Technology|Physics|Chemistry|Electric|Mechanics|Steam|Metal|Building|Railroad"),
    "general": (45, r"Fiction|History|Essays|Biography|Travel"),
    "reference": (15, r"Encyclopedias|Dictionaries|Catalogs|Cooking|Medicine|Mathematics|Law"),
}


def choose():
    books = [b for b in csv.DictReader(io.StringIO(get(CATALOG).decode()))
             if b["Type"] == "Text" and b["Language"] == "en"]
    # A fixed order that has nothing to do with the books.
    books.sort(key=lambda b: hashlib.sha256(b["Text#"].encode()).digest())
    rows, taken = [], set()
    for kind, (count, words) in KINDS.items():
        found = [b for b in books if re.search(words, b["Subjects"] + b["Bookshelves"])
                 and b["Text#"] not in taken][:count]
        for i, b in enumerate(found):
            taken.add(b["Text#"])
            title = re.sub(r"\s+", " ", b["Title"])[:80]
            rows.append([b["Text#"], kind, "test" if i % 10 == 9 else "train", title])
    LIST.write_text("\n".join("\t".join(r) for r in [["id", "kind", "split", "title"], *rows]) + "\n")


def clean(paragraph: str) -> str:
    p = re.sub(r"\[(Illustration|Footnote|Transcriber)[^\]]*\]?", " ", paragraph)
    p = p.replace("_", "").replace("=", "").replace("--", "—")
    return re.sub(r"\s+", " ", p).strip()


def book(row):
    number, kind, split, _ = row
    try:
        raw = get(MIRROR.format(number)).decode("utf-8-sig", errors="replace").replace("\r", "")
    except Exception as e:
        return split, kind, [], f"{number}: {e}"
    found = re.search(r"\*\*\* ?START OF.*?\*\*\*(.*)\*\*\* ?END OF", raw, re.S)
    if "in the public domain" not in raw.lower() and "no cost and with almost no restrictions" not in raw.lower():
        return split, kind, [], f"{number}: no public domain note"
    if "copyrighted project gutenberg" in raw.lower() or found is None:
        return split, kind, [], f"{number}: skipped"
    parts = [clean(p) for p in re.split(r"\n\s*\n", found.group(1))]
    parts = [p for p in parts if len(p) > 20 and "gutenberg" not in p.lower()]
    # No book may be more than a small part of the text.
    return split, kind, parts[20:1500], ""


def cfr(title):
    raw = get(CFR.format(title)).decode("utf-8", errors="replace")
    parts = [clean(html.unescape(re.sub(r"<[^>]+>", "", p)))
             for p in re.findall(r"<(?:P|HEAD|FP)>(.*?)</(?:P|HEAD|FP)>", raw, re.S)]
    return [p for p in parts if len(p) > 20]


def arxiv(kind):
    raw = get(ARXIV.format(urllib.parse.quote(kind))).decode()
    parts = [clean(html.unescape(p)) for p in re.findall(r"<(?:title|summary)>(.*?)</", raw, re.S)]
    # Formulas in TeX aren't what a printed page shows.
    return [p for p in parts if len(p) > 20 and not re.search(r"[$\\{}^]", p)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--update", action="store_true")
    if parser.parse_args().update:
        choose()
    TEXT.mkdir(parents=True, exist_ok=True)
    rows = [line.split("\t") for line in LIST.read_text().splitlines()[1:]]
    out = {}
    with ThreadPoolExecutor(4) as pool:
        for split, kind, parts, why in pool.map(book, rows):
            out.setdefault((split, kind), []).extend(parts)
            if why:
                print("  no book", why)
    for title in CFR_TITLES:
        parts = cfr(title)
        out.setdefault(("test", "rules"), []).extend(parts[::40])
        out.setdefault(("train", "rules"), []).extend(p for i, p in enumerate(parts) if i % 40)
    for kind in ARXIV_KINDS:
        parts = arxiv(kind)
        out.setdefault(("test", "science"), []).extend(parts[-100:])
        out.setdefault(("train", "science"), []).extend(parts[:-100])
        time.sleep(3)  # as arXiv asks
    for (split, kind), parts in sorted(out.items()):
        (TEXT / f"{split}-{kind}.txt").write_text("\n".join(parts) + "\n")
        print(f"{split}-{kind}: {len(parts)} paragraphs, {sum(map(len, parts)) / 1e6:.1f} M characters")


if __name__ == "__main__":
    main()
