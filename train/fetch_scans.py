# SPDX-License-Identifier: Apache-2.0
"""Downloads pages of old books whose proofread text is known: DATA/scans/ID/NUMBER.png.

    python train/fetch_scans.py            the books that train/data_sources/scans.tsv lists
    python train/fetch_scans.py --update   looks for more such books, about 25 minutes
    python train/fetch_scans.py --list scans_languages.tsv [--update]   the same in other languages

Some texts of Project Gutenberg name the scan at the Internet Archive that they were typed from.
`make_scan_lines.py` then finds each printed line of a page in the text. Left out are:

- books that aren't in the public domain, or whose item doesn't say how fine its scan is
- scans by Google, which asks for non-commercial use
- anything from the Biodiversity Heritage Library, whose old print is one of our benchmarks
"""

import argparse
import csv
import hashlib
import io
import json
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fetch_fonts import get  # noqa: E402
from fetch_text import CATALOG, MIRROR  # noqa: E402
from netra.paths import DATA, SOURCES  # noqa: E402

LIST = SOURCES / "scans.tsv"
SCANS = DATA / "scans"
ITEM = "https://archive.org/metadata/{}/metadata"
PAGE = "https://archive.org/download/{}/page/n{}_w0.jpg"
NOT_ITEMS = {"americana", "toronto", "texts"}
LAST_YEAR = 1928
DPI = 200
LANGUAGES = ("fr", "de", "la", "it", "es", "pt", "nl")


def order(text: str) -> bytes:
    """A fixed order that has nothing to do with the books."""
    return hashlib.sha256(text.encode()).digest()


def named_scan(number: str) -> str | None:
    """The Internet Archive's item that a text names in its first lines."""
    request = urllib.request.Request(MIRROR.format(number), headers={"Range": "bytes=0-6000", "User-Agent": "curl/8"})
    try:
        with urllib.request.urlopen(request, timeout=30) as r:
            start = r.read(6000).decode("utf-8", errors="replace")
    except OSError:
        return None
    names = re.findall(r"archive\.org/(?:details|stream)/([\w.\-]+)", start)
    names = {n.rstrip(".") for n in names} - NOT_ITEMS
    # A text of several volumes names several scans.
    return names.pop() if len(names) == 1 else None


def describe(item: str) -> dict | None:
    """The item's number of pages and its dots per inch, if we may use it."""
    try:
        about = json.loads(get(ITEM.format(item), tries=2)).get("result", {})
    except (OSError, ValueError):
        return None
    everything = json.dumps(about).lower()
    year = re.search(r"1[5-9]\d\d", str(about.get("date", "")))
    pages, dpi = str(about.get("imagecount", "")), str(about.get("ppi", ""))
    if "google" in everything or item.endswith("goog") or "biodiversity" in everything:
        return None
    if year is None or int(year[0]) > LAST_YEAR or "licenseurl" in about:
        return None
    if not pages.isdigit() or not dpi.isdigit() or int(pages) < 60 or not 200 <= int(dpi) <= 800:
        return None
    return {"pages": int(pages), "dpi": int(dpi), "year": year[0]}


def update(count: int, path: Path, languages):
    books = [b for b in csv.DictReader(io.StringIO(get(CATALOG).decode()))
             if b["Type"] == "Text" and b["Language"] in languages]
    books.sort(key=lambda b: order(f"scan {b['Text#']}"))
    rows, seen, start = [], set(), time.time()
    with ThreadPoolExecutor(24) as many, ThreadPoolExecutor(4) as few:
        for first in range(0, len(books), 1000):
            some = books[first : first + 1000]
            found = [(b, item) for b, item in zip(some, many.map(lambda b: named_scan(b["Text#"]), some))
                     if item and item not in seen]
            seen.update(item for _, item in found)
            for (b, item), about in zip(found, few.map(lambda f: describe(f[1]), found)):
                if about:
                    title = re.sub(r"\s+", " ", b["Title"])[:80]
                    split = "test" if len(rows) % 10 == 9 else "train"
                    rows.append([b["Text#"], item, split, about["pages"], about["dpi"], about["year"], title])
            header = ["gutenberg", "archive", "split", "pages", "dpi", "year", "title"]
            path.write_text("\n".join("\t".join(map(str, r)) for r in [header, *rows[:count]]) + "\n")
            print(f"{first + len(some)} texts, {len(rows)} books, {time.time() - start:.0f} s", flush=True)
            if len(rows) >= count:
                break


def fetch(job) -> str:
    """One page in grey, at 200 dpi."""
    import cv2
    import numpy as np

    item, number, dpi = job
    path = SCANS / item / f"{number}.png"
    if path.exists():
        return ""
    try:
        raw = get(PAGE.format(item, number), tries=3)
    except OSError as e:
        return f"{item} {number}: {e}"
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return f"{item} {number}: not an image"
    size = (round(image.shape[1] * DPI / dpi), round(image.shape[0] * DPI / dpi))
    if dpi != DPI:
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.png")
    cv2.imwrite(str(part), image)
    part.rename(path)
    return ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--update", action="store_true")
    p.add_argument("--books", type=int, default=800)
    p.add_argument("--pages", type=int, default=8, help="of each book")
    p.add_argument("--list", default=LIST.name, help="which list in train/data_sources")
    a = p.parse_args()
    books = SOURCES / a.list
    if a.update:
        return update(a.books, books, ("en",) if books == LIST else LANGUAGES)
    jobs = []
    for _, item, _, pages, dpi, *_ in [r.split("\t") for r in books.read_text().splitlines()[1 : a.books + 1]]:
        # The first and last pages of a book have titles, lists and covers.
        inner = range(int(pages) // 8, int(pages) * 7 // 8)
        jobs += [(item, n, int(dpi)) for n in random.Random(item).sample(inner, min(a.pages, len(inner)))]
    # All books' first pages come first, so a stopped run has some of every book.
    jobs = [job for k in range(a.pages) for job in jobs[k :: a.pages]]
    start, failed = time.time(), 0
    with ThreadPoolExecutor(5) as pool:
        for n, why in enumerate(pool.map(fetch, jobs), 1):
            failed += why != ""
            if n % 200 == 0 or n == len(jobs):
                print(f"{n} of {len(jobs)} pages, {failed} failed, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
