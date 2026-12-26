# SPDX-License-Identifier: Apache-2.0
"""Downloads the text that the generator prints: one paragraph a line, in DATA/text.

    python train/fetch_text.py            the sources that train/data_sources/books.tsv lists
    python train/fetch_text.py --update   chooses the books again from Project Gutenberg's catalog

- Books from Project Gutenberg that are in the public domain in the USA. Its header and footer
  are cut off, so its name isn't on the text. Most are in English, and `books_languages.tsv` has some
  in other languages, for their accents and their pairs of letters.
- Two titles of the US Code of Federal Regulations, for technical and legal English. Works of the
  US government have no copyright.
- Abstracts from arXiv, whose metadata is CC0.
- Whole articles from PLOS journals that are CC BY or CC0, listed in
  train/data_sources/articles.tsv, and issues of the Federal Register, a work of the US government.
  They have the references, table rows and signs that books lack. All are first published in 2026,
  after the public benchmarks were made, and none is among our own test documents.
"""

import argparse
import csv
import datetime
import hashlib
import html
import io
import json
import re
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fetch_fonts import get  # noqa: E402
from netra.paths import DATA, SOURCES  # noqa: E402
from netra.textgen import LOWERED, RAISED  # noqa: E402

LIST = SOURCES / "books.tsv"
LANGUAGES = SOURCES / "books_languages.tsv"
ARTICLES = SOURCES / "articles.tsv"
TEXT = DATA / "text"
CATALOG = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
MIRROR = "https://gutenberg.pglaf.org/cache/epub/{0}/pg{0}.txt"
CFR = "https://www.govinfo.gov/bulkdata/ECFR/title-{0}/ECFR-title{0}.xml"
CFR_TITLES = {29: "Labor, with the safety rules for machines", 49: "Transportation"}
ARXIV = "https://export.arxiv.org/api/query?search_query=cat:{}&start=0&max_results=1500&sortBy=submittedDate&sortOrder=ascending"
ARXIV_KINDS = ["physics.ins-det", "physics.flu-dyn", "cond-mat.mtrl-sci", "q-bio.PE", "eess.SY"]
PLOS_LIST = "https://api.plos.org/search?q=publication_date:%5B2026-{0:02d}-01T00:00:00Z%20TO%202026-{0:02d}-28T23:59:59Z%5D%20AND%20doc_type:full%20AND%20article_type:%22Research%20Article%22&fl=id&sort=id%20asc&rows=40&start=200&wt=json"
PLOS = "https://journals.plos.org/plosone/article/file?id={}&type=manuscript"
REGISTER = "https://www.govinfo.gov/bulkdata/FR/{0:%Y}/{0:%m}/FR-{0:%Y-%m-%d}.xml"
REGISTER_DAYS = [datetime.date(2026, 1, 8) + datetime.timedelta(14 * i) for i in range(24)]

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


def choose_languages():
    """Books in the languages that English books and papers quote most."""
    scanned = {r.split("\t")[0] for path in SOURCES.glob("scans*.tsv") for r in path.read_text().splitlines()}
    books = [b for b in csv.DictReader(io.StringIO(get(CATALOG).decode())) if b["Type"] == "Text" and b["Text#"] not in scanned]
    books.sort(key=lambda b: hashlib.sha256(b["Text#"].encode()).digest())
    rows = [["id", "kind", "split", "title"]]
    for language, count in {"fr": 30, "de": 20, "la": 10, "it": 10, "es": 10, "pt": 5, "nl": 5}.items():
        for i, b in enumerate([b for b in books if b["Language"] == language][:count]):
            rows.append([b["Text#"], "languages", "test" if i % 5 == 4 else "train", re.sub(r"\s+", " ", b["Title"])[:80]])
    LANGUAGES.write_text("\n".join("\t".join(r) for r in rows) + "\n")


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


def printed(e: ET.Element, sides: dict[str, dict]) -> str:
    """The text of an XML element. `sides` names the tags of raised and lowered text."""
    text = "".join([e.text or "", *(printed(c, sides) + (c.tail or "") for c in e)])
    table = sides.get(e.tag)
    if table and all(ord(c) in table for c in text.strip()):
        return text.strip().translate(table)
    return text


def one_line(text: str) -> str:
    return " ".join(text.split())


def rows_of(root: ET.Element, row: str, cells: tuple, sides) -> list[str]:
    """The rows of the tables, each as one line."""
    return [one_line(" ".join(printed(c, sides) for c in r if c.tag in cells)) for r in root.iter(row)]


def article(name: str) -> tuple[str, list[str]]:
    """Its licence's address, and its paragraphs, headings, references and rows of tables."""
    root = ET.fromstring(get(PLOS.format(name)))
    licence = root.find(".//license")
    url = "" if licence is None else licence.get("{http://www.w3.org/1999/xlink}href", "")
    if not re.search(r"creativecommons\.org/(licenses/by/|publicdomain/zero)", url):
        return url, []
    # Formulas are pictures or MathML, and sub-articles are the letters of the reviewers.
    for child in list(root.iter()):
        if child.tag in ("disp-formula", "inline-formula", "permissions", "journal-meta", "sub-article"):
            after = child.tail
            child.clear()
            child.tail = after
    sides = {"sup": RAISED, "sub": LOWERED}
    parts = [one_line(printed(e, sides)) for tag in ("p", "title", "mixed-citation") for e in root.iter(tag)]
    parts += rows_of(root, "tr", ("td", "th"), sides)
    return url, [p for p in parts if len(p) > 8]


def articles() -> list[list[str]]:
    """The parts of each article that is listed. An article without an open licence leaves the list."""
    names = [line.split("\t")[0] for line in ARTICLES.read_text().splitlines()[1:]]
    found = []
    for i, name in enumerate(names):  # one at a time, as PLOS refuses more
        found.append(article(name))
        if i % 50 == 49:
            print(f"  {i + 1} of {len(names)} articles", flush=True)
    listed = "\n".join(["doi\tlicence", *(f"{n}\t{url}" for n, (url, parts) in zip(names, found) if parts)])
    ARTICLES.write_text(listed + "\n")
    return [parts for _, parts in found if parts]


def test_documents() -> str:
    """The addresses of the documents that `fetch_pdfs.py` keeps for tests."""
    rows = [line.split("\t") for line in (SOURCES / "pdfs_2026.tsv").read_text().splitlines()]
    return "\n".join("\t".join(row) for row in rows if row[2] == "test")


def choose_articles():
    names = [d["id"] for month in range(1, 13) for d in json.loads(get(PLOS_LIST.format(month)))["response"]["docs"]]
    tests = test_documents()
    names = [name for name in names if name not in tests]
    ARTICLES.write_text("\n".join(["doi\tlicence", *names]) + "\n")


def register(day: datetime.date) -> list[str]:
    try:
        root = ET.fromstring(get(REGISTER.format(day)))
    except Exception as e:
        print(f"  no Federal Register of {day}: {e}")
        return []
    sides = {"SU": RAISED, "E": LOWERED}
    parts = [one_line(printed(e, sides)) for tag in ("P", "HD", "FP", "TTITLE", "SUBJECT") for e in root.iter(tag)]
    parts += rows_of(root, "ROW", ("ENT",), sides)
    return [p for p in parts if len(p) > 8]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--update", action="store_true")
    if parser.parse_args().update:
        choose()
        choose_languages()
        choose_articles()
    TEXT.mkdir(parents=True, exist_ok=True)
    rows = [line.split("\t") for path in (LIST, LANGUAGES) for line in path.read_text().splitlines()[1:]]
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
    for i, parts in enumerate(articles()):
        out.setdefault(("test" if i % 10 == 9 else "train", "articles"), []).extend(parts)
    tests = test_documents()
    days = [day for day in REGISTER_DAYS if f"FR-{day}" not in tests]
    with ThreadPoolExecutor(4) as pool:
        for i, parts in enumerate(pool.map(register, days)):
            out.setdefault(("test" if i % 10 == 9 else "train", "register"), []).extend(parts)
    for (split, kind), parts in sorted(out.items()):
        (TEXT / f"{split}-{kind}.txt").write_text("\n".join(parts) + "\n")
        print(f"{split}-{kind}: {len(parts)} paragraphs, {sum(map(len, parts)) / 1e6:.1f} M characters")


if __name__ == "__main__":
    main()
