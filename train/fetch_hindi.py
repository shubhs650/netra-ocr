# SPDX-License-Identifier: Apache-2.0
"""Downloads what the reader of Hindi and Marathi learns from: PDFs into DATA/pdfs, and texts into
DATA/text/hindi or DATA/text/marathi, one paragraph a line.

    python train/fetch_hindi.py            what the lists name
    python train/fetch_hindi.py --marathi  the same for Marathi
    python train/fetch_hindi.py --update   looks for documents again

`train/data_sources/pdfs_hindi.tsv` and `pdfs_marathi.tsv` list the PDFs: papers from Zenodo under CC BY 4.0 that
were first published in 2026. The texts are what these say where their fonts name the right characters,
sentences from Tatoeba, and the proofread pages of books from Wikisource that were printed until 1930, which
`books_hindi.tsv` and `books_marathi.tsv` list. For some books, `scans_hindi.tsv` and `scans_marathi.tsv` name
the scan at the Internet Archive that Wikisource typed, or another print of the same book. Their pages go to
DATA/scans, for `make_scan_lines.py`.
"""

import argparse
import bz2
import csv
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fetch_fonts import get  # noqa: E402
from fetch_languages import FIELDS, SENTENCES, download, row  # noqa: E402
from fetch_pdfs import PDFS, YEAR, order  # noqa: E402
from fetch_scans import PAGE, SCANS  # noqa: E402
from netra.devanagari import LANGUAGES, cleaned, is_known, with_visarga  # noqa: E402
from netra.hindipdf import paragraphs  # noqa: E402
from netra.paths import DATA, SOURCES  # noqa: E402

HEIGHT = 2000  # of a scanned page; the Archive doesn't know how large these books were
WIKISOURCE = "https://dumps.wikimedia.org/{0}wikisource/latest/{0}wikisource-latest-pages-articles.xml.bz2"
NUMBERS = {"hi": (250, 252), "mr": (104, 106)}  # Wikisource's kinds for a book's pages and its description
THREE = {"hi": "hin", "mr": "mar"}
LAST_YEAR = 1930
# Their year is that of the original, and the translation is younger.
YOUNGER = ("यंग इण्डिया.djvu", "साम्राज्यवाद, पूंजीवाद की चरम अवस्था.djvu")
DICTIONARIES = (
    "A Dictionary of the Mahratta Language.djvu",
    "रानडे इंग्रजी-मराठी शब्दकोश खंड पहिला (The Twentieth century English-Marathi Dictionary Volume 1).pdf",
)
PAGES = 30  # of 25 records each
MOST = 480


def pdf_list(language: str) -> Path:
    return SOURCES / f"pdfs_{LANGUAGES[language]}.tsv"


def scan_list(language: str) -> Path:
    return SOURCES / f"scans_{LANGUAGES[language]}.tsv"


def zenodo(language: str) -> list[dict]:
    asked = (f"metadata.publication_date:[{YEAR}-01-01 TO {YEAR}-12-31] AND metadata.languages.id:{THREE[language]}"
             " AND metadata.rights.id:cc-by-4.0 AND files.types:pdf")
    found, authors = {}, Counter()
    for page in range(1, PAGES + 1):
        url = f"https://zenodo.org/api/records?size=25&page={page}&q=" + urllib.parse.quote(asked)
        hits = json.loads(get(url))["hits"]["hits"]
        time.sleep(3)
        for r in hits:
            files = [f for f in r["files"] if f["key"].lower().endswith(".pdf")]
            is_free = r["metadata"].get("license", {}).get("id") == "cc-by-4.0"
            if len(files) != 1 or files[0]["size"] > 8_000_000 or not is_free or not r["created"].startswith(str(YEAR)):
                continue
            author = r["metadata"]["creators"][0]["name"]
            authors[author] += 1
            if authors[author] <= 2:
                found[r["id"]] = row(f"zenodo-{r['id']}", "zenodo", language, "CC BY 4.0", f"https://doi.org/{r['doi']}", files[0]["links"]["self"])
    print(len(found), "documents", flush=True)
    return sorted(found.values(), key=lambda r: order(r["name"]))[:MOST]


def update(language: str):
    rows = zenodo(language)
    PDFS.mkdir(parents=True, exist_ok=True)
    results = download(rows)
    print(Counter(results.values()))
    with open(pdf_list(language), "w", newline="") as f:
        out = csv.DictWriter(f, FIELDS, delimiter="\t", lineterminator="\n")
        out.writeheader()
        out.writerows(sorted((r for r in rows if results[r["name"]] in ("new", "there")), key=lambda r: r["name"]))


# ---------------------------------------------------------------------------------------------
# Texts


def wiki_pages(language: str):
    """Whether it is a page of a book or else a book's description, the title and the text of each."""
    page, about = NUMBERS[language]
    kind, title, parts = 0, "", None
    with bz2.open(DATA / "cache" / f"{language}wikisource.xml.bz2", "rt") as dump:
        for line in dump:
            if parts is None and "<title>" in line:
                title = html.unescape(line.split("<title>")[1].split("</title>")[0])
            elif parts is None and "<ns>" in line:
                kind = int(line.split("<ns>")[1].split("</ns>")[0])
            elif kind in (page, about) and parts is None and "<text " in line and "/>" not in line:
                parts, line = [], line.split("<text ", 1)[1].split(">", 1)[1]
            if parts is not None:
                parts.append(line.split("</text>")[0])
                if "</text>" in line:
                    yield kind == page, title.split(":", 1)[1], html.unescape("".join(parts))
                    parts = None


def without_markup(text: str) -> list[str]:
    """The paragraphs of a proofread page, without its head and foot."""
    text = re.sub(r"(?s)<noinclude>.*?</noinclude>|<ref.*?(?:/>|</ref>)|<!--.*?-->|<math>.*?</math>|\{\|.*?\|\}", " ", text)
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)
    before, text = None, re.sub(r"\{\{[^{}|]*\}\}", " ", text)
    while before != text:  # the last part of a template is what it prints
        before, text = text, re.sub(r"\{\{(?:[^{}|]*\|)*([^{}|]*)\}\}", r"\1", text)
    text = re.sub(r"<[^>]*>|'{2,}|[{}\[\]]|^[:*#=]+", " ", text, flags=re.M)
    return [" ".join(part.split()) for part in re.split(r"\n\s*\n", text)]


def field(text: str, name: str) -> str:
    found = re.search(rf"\|[ ]*{name}[ ]*=(.*)", text)
    return re.sub(r"[\[\]\t]", "", found[1]).strip() if found else ""


def books(language: str) -> dict[str, list[str]]:
    """Paragraphs from the books of the list, which is made if it isn't there."""
    path, dump = SOURCES / f"books_{LANGUAGES[language]}.tsv", DATA / "cache" / f"{language}wikisource.xml.bz2"
    if not dump.exists():
        dump.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(urllib.request.Request(WIKISOURCE.format(language), headers={"User-Agent": "curl/8"}), timeout=120) as r:
            dump.write_bytes(r.read())
    pages, about = {}, {}
    for is_page, title, text in wiki_pages(language):
        if not is_page:
            about[title] = text
        elif re.search(r'quality level="[34]"', text) and "/" in title:
            pages.setdefault(title.rsplit("/", 1)[0], []).append(text)
    if not path.exists():
        rows = []
        for book, text in sorted(about.items()):
            year = re.search(r"1[5-9]\d\d", field(text, "Year"))
            if year and int(year[0]) <= LAST_YEAR and len(pages.get(book, [])) >= 20 and book not in YOUNGER + DICTIONARIES:
                split = "test" if order("split " + book)[0] < 26 else "train"
                rows.append([book, split, year[0], field(text, "Title") or book, field(text, "Author")])
        path.write_text("\n".join("\t".join(r) for r in [["file", "split", "year", "title", "author"], *rows]) + "\n")
    out = {"train": [], "test": []}
    for line in path.read_text().splitlines()[1:]:
        book, split, *_ = line.split("\t")
        for page in pages.get(book, []):
            out[split] += without_markup(page)
    return out


# People type a hyphen for the ऱ् of करणाऱ्या and ऱ्हास.
LASHES = re.compile(r"(?<=[\u0905-\u0939\u093e-\u094c])-(?=या|ये)|(?<!\S)-(?=हास|हस्व)")


def with_lashes(text: str, language: str) -> str:
    return LASHES.sub("ऱ्", text) if language == "mr" else text


def devanagari(parts: list[str], language: str) -> list[str]:
    """Those paragraphs that are in Devanagari, as Unicode wants them."""
    out = []
    for part in parts:
        part = with_visarga(cleaned(re.sub(r"\s*[|]\s*[|]", "॥", with_lashes(part, language)).replace("|", "।")))
        letters = sum("\u0900" <= c < "\u0980" for c in part)
        words = part.split()
        if letters > 12 and letters > 0.5 * len(part.replace(" ", "")) and sum(is_known(w) for w in words) > 0.95 * len(words):
            out.append(part)
    return list(dict.fromkeys(out))


def write(language: str, split: str, kind: str, parts: list[str]):
    (DATA / "text" / LANGUAGES[language] / f"{split}-{kind}.txt").write_text("\n".join(parts) + "\n")
    print(f"{split}-{kind}: {len(parts)} paragraphs, {sum(map(len, parts)) / 1e6:.1f} M characters", flush=True)


def texts(language: str):
    (DATA / "text" / LANGUAGES[language]).mkdir(parents=True, exist_ok=True)
    for split, parts in books(language).items():
        write(language, split, "books", devanagari(parts, language))
    raw = bz2.decompress(get(SENTENCES.format(THREE[language]))).decode()
    sentences = sorted({line.split("\t")[2] for line in raw.splitlines() if line.count("\t") >= 2}, key=order)
    for split in ("train", "test"):
        write(language, split, "sentences", [s for s in devanagari(sentences, language) if (order("split " + s)[0] < 13) == (split == "test")])


def documents(language: str):
    """The kind `pdfs`, which needs the other texts to tell which documents have the right characters."""
    with open(pdf_list(language)) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for split in ("train", "test"):
        with ProcessPoolExecutor(4) as pool:
            parts = list(pool.map(partial(paragraphs, language=language), [PDFS / f"{r['name']}.pdf" for r in rows if r["split"] == split]))
        print(f"{sum(map(bool, parts))} of {len(parts)} documents have the right characters")
        write(language, split, "pdfs", list(dict.fromkeys(p for some in parts for p in some)))


# ---------------------------------------------------------------------------------------------
# Scans


def fetch_scan(job) -> str:
    """One page in grey."""
    import cv2
    import numpy as np

    item, number = job
    path = SCANS / item / f"{number}.png"
    if path.exists():
        return ""
    try:
        image = cv2.imdecode(np.frombuffer(get(PAGE.format(item, number), tries=3), np.uint8), cv2.IMREAD_GRAYSCALE)
    except OSError as e:
        return f"{item} {number}: {e}"
    if image is None:
        return f"{item} {number}: not an image"
    if image.shape[0] > HEIGHT:
        image = cv2.resize(image, (round(image.shape[1] * HEIGHT / image.shape[0]), HEIGHT), interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path.with_suffix(".part.png")), image)
    path.with_suffix(".part.png").rename(path)
    return ""


def scans(language: str):
    """The proofread pages of the books in the list, and their text in DATA/scans/ITEM.txt and, for tests, ITEM/PAGE.txt."""
    with open(scan_list(language)) as f:
        rows = {r["file"]: r for r in csv.DictReader(f, delimiter="\t")}
    pages = {book: {} for book in rows}
    for is_page, title, text in wiki_pages(language):
        book, _, number = title.rpartition("/")
        if is_page and book in rows and number.isdecimal() and re.search(r'quality level="[34]"', text):
            pages[book][int(number)] = " ".join(without_markup(text))
    jobs = []
    for book, r in rows.items():
        numbers = sorted(pages[book], key=lambda n: order(f"{book} {n}"))[: int(r["pages"])]
        SCANS.mkdir(parents=True, exist_ok=True)
        printed = lambda text: " ".join(with_visarga(cleaned(with_lashes(text, language).replace("|", "।"))).replace("।।", "॥").split())
        # What is around the chosen pages helps to find those that are numbered in another way.
        (SCANS / f"{r['archive']}.txt").write_text(printed(" ".join(pages[book][n] for n in sorted(pages[book]))))
        if r["split"] == "test":
            (SCANS / r["archive"]).mkdir(exist_ok=True)
            for n in numbers:
                (SCANS / r["archive"] / f"{n - 1}.txt").write_text(printed(pages[book][n]))
        jobs += [(place, r["archive"], n - 1) for place, n in enumerate(numbers)]
    # All books' first pages come first, so a stopped run has some of every book.
    jobs, failed, start = [job[1:] for job in sorted(jobs)], 0, time.time()
    with ThreadPoolExecutor(5) as pool:
        for n, why in enumerate(pool.map(fetch_scan, jobs), 1):
            failed += why != ""
            if n % 100 == 0 or n == len(jobs):
                print(f"{n} of {len(jobs)} pages, {failed} failed, {time.time() - start:.0f} s {why}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--update", action="store_true")
    p.add_argument("--only", choices=("pdfs", "texts", "scans"))
    p.add_argument("--marathi", action="store_true")
    a = p.parse_args()
    language = "mr" if a.marathi else "hi"
    if a.update:
        update(language)
    elif a.only in (None, "pdfs"):
        with open(pdf_list(language)) as f:
            print(Counter(download(list(csv.DictReader(f, delimiter="\t"))).values()))
    if a.only in (None, "texts"):
        texts(language)
        documents(language)
    if a.only in (None, "scans"):
        scans(language)


if __name__ == "__main__":
    main()
