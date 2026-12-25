# SPDX-License-Identifier: Apache-2.0
"""Reads pages of Hindi or Marathi PDFs as if they were scans, and compares them with what the PDFs print.

    python train/read_hindi.py                      four pages of each test document
    python train/read_hindi.py --split train        others, to tune with
    python train/read_hindi.py --tesseract          Tesseract on the same images, too
    python train/read_hindi.py --language mr        Marathi, and with --tesseract Tesseract's mar
    python train/read_hindi.py --scans              the scans of old books that are only for tests

The documents are those of `fetch_hindi.py` whose text is right, also after `krutidev.py` has turned that of
old fonts into Unicode. Half of the pages are damaged like prints that were scanned. What counts are the
characters without spaces, as in `read_languages.py`, on lines with Devanagari whose text is sure. A page where
more than a fifth is wrong for every engine doesn't count. Of a page from an old book the whole text is known,
but no places, so its words are compared in the order they were read, without what is above and below the text.
"""

import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numba
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fetch_hindi import SCAN_LIST  # noqa: E402
from fetch_pdfs import PDFS  # noqa: E402
from fetch_scans import SCANS  # noqa: E402
from netra.damage import damage  # noqa: E402
from netra.devanagari import LANGUAGES, cleaned, with_visarga  # noqa: E402
from netra.hindipdf import HindiPage, is_sound, old_fonts, text_of  # noqa: E402
from netra.kokila import opened  # noqa: E402
from netra.paths import SOURCES  # noqa: E402
from netra.score import distance  # noqa: E402
from read_languages import messages  # noqa: E402
from read_pdfs import DPI, LARGEST, tidy  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LEAST = 200  # characters on a page
MOST_WRONG = 0.2


def same(text: str) -> str:
    """One form for what looks the same. Tesseract gives a bar for the stroke at a sentence's end at times."""
    return tidy(with_visarga(cleaned(text.replace("|", "।").replace("।।", "॥"))))


def images(path: Path, count: int, language: str):
    """Some of a document's pages, every other one damaged, and their lines."""
    document = opened(path)
    numbers = [*range(len(document))]
    random.Random(path.stem).shuffle(numbers)
    numbers = [n for n in numbers[: 2 * count] if max(document[n].get_size()) <= LARGEST and not document[n].get_rotation()]
    letters = [a for n in numbers for a in HindiPage(document, n, 10).letters()]
    old = old_fonts(letters)
    if not is_sound(text_of(letters, old, language), language):
        return
    found = 0
    for n in numbers:
        page = HindiPage(document, n, DPI, old, language)
        lines = page.lines()
        if sum(len(line.text) for line in lines) < LEAST:
            continue
        grey = np.ascontiguousarray(page.grey)
        if found % 2:
            grey = damage(255 - grey, random.Random(f"{path.stem} {n}"), 0.5)
        yield n, grey, lines, bool(found % 2)
        found += 1
        if found == count:
            return


def match(lines, words) -> tuple[int, list]:
    """The errors in the words that were read at the lines' places, and the lines with errors."""
    x, y = (np.array([(b[i] + b[i + 2]) / 2 for b, _ in words] or [-1.0]) for i in (0, 1))
    errors, wrong = 0, []
    for line in lines:
        x0, x1, top, bottom = line.box
        room = 0.15 * (bottom - top)
        mine = np.flatnonzero((x > x0 - 3) & (x < x1 + 3) & (y > top + room) & (y < bottom - room))
        read = " ".join(words[i][1] for i in mine[np.argsort(x[mine], kind="stable")]) if words else ""
        count = distance(same(line.text), same(read))
        errors += count
        if count:
            wrong.append((count, line.text, read))
    return errors, wrong


@numba.njit(cache=True)
def _errors(a, b):
    """The changes that turn a part of `b` into `a`."""
    cost = np.zeros(len(b) + 1, np.int64)
    for i in range(len(a)):
        before, cost[0] = cost[0], i + 1
        for j in range(len(b)):
            here = min(before + (a[i] != b[j]), cost[j] + 1, cost[j + 1] + 1)
            before, cost[j + 1] = cost[j + 1], here
    return cost.min()


def match_page(true: str, words) -> tuple[int, list]:
    # People typed a dash with one, two or three strokes.
    codes = lambda text: np.array([ord(c) for c in re.sub("-+", "-", same(text))], np.int32)
    read = " ".join(text for _, text in words)
    return int(_errors(codes(true), codes(read))), []


def netra(program: str, models: str, pages, options=()) -> list[tuple[str, list]]:
    """The language of each page, and its words with their boxes."""
    run = subprocess.run([program, "--models", models, "--cores", "1", "--format", "json", *options], input=messages(pages), capture_output=True)
    if run.returncode:
        raise RuntimeError(run.stderr.decode())
    return [(page.get("language", ""), [(word["box"], word["text"]) for line in page["lines"] for word in line["words"]])
            for page in json.loads(run.stdout)["pages"]]


def tesseract(grey: np.ndarray, languages: str) -> list:
    with tempfile.TemporaryDirectory() as folder:
        cv2.imwrite(f"{folder}/page.pgm", grey)
        run = subprocess.run(["tesseract", f"{folder}/page.pgm", "stdout", "--psm", "3", "--dpi", str(DPI), "-l", languages, "tsv"],
                             capture_output=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"}, check=True)
    rows = [row.split("\t", 11) for row in run.stdout.decode().splitlines()[1:]]
    return [([int(r[6]), int(r[7]), int(r[6]) + int(r[8]), int(r[7]) + int(r[9])], r[11]) for r in rows if r[0] == "5" and r[11].strip()]


def engines_on(greys: list[np.ndarray], a) -> list[tuple[str, dict]]:
    """For each page its language, and each engine's words with the seconds they took."""
    start = time.time()
    read = netra(a.program, a.models, greys, a.options)
    seconds = (time.time() - start) / len(greys)
    out = []
    for grey, (guess, words) in zip(greys, read):
        engines = {"netra": (words, seconds)}
        for languages in a.tesseract or ():
            start = time.time()
            engines[f"tesseract {languages}"] = (tesseract(grey, languages), time.time() - start)
        out.append((guess, engines))
    return out


def document(job):
    name, a = job
    cv2.setNumThreads(1)
    found = [*images(PDFS / f"{name}.pdf", a.pages, a.language)]
    if not found:
        return []
    return [(name, n, is_damaged, sum(len(same(line.text)) for line in lines), guess,
             {e: (*match(lines, words), seconds) for e, (words, seconds) in engines.items()})
            for (n, _, lines, is_damaged), (guess, engines) in zip(found, engines_on([grey for _, grey, *_ in found], a))]


def book(job):
    """The pages of an old book."""
    name, a = job
    cv2.setNumThreads(1)
    paths = [p for p in sorted((SCANS / name).glob("*.txt")) if p.with_suffix(".png").exists() and len(same(p.read_text())) >= LEAST]
    if not paths:
        return []
    greys = [cv2.imread(str(p.with_suffix(".png")), cv2.IMREAD_GRAYSCALE) for p in paths]
    return [(name, int(p.stem), True, len(same(p.read_text())), guess,
             {e: (*match_page(p.read_text(), words), seconds) for e, (words, seconds) in engines.items()})
            for p, (guess, engines) in zip(paths, engines_on(greys, a))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default=str(ROOT / "models"))
    p.add_argument("--program", default=str(ROOT / "build/netra"))
    p.add_argument("--split", default="test", choices=["train", "test"])
    p.add_argument("--language", choices=LANGUAGES, default="hi")
    p.add_argument("--scans", action="store_true")
    p.add_argument("--documents", type=int, default=1000)
    p.add_argument("--pages", type=int, default=4, help="of each document")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--tesseract", nargs="*", help="which of its languages, such as hin or hin+eng")
    p.add_argument("--show", type=int, default=0, help="so many lines with errors")
    p.add_argument("--options", nargs="*", default=[], help="for the engine")
    a = p.parse_args()
    if a.tesseract == []:
        a.tesseract = [{"hi": "hin", "mr": "mar"}[a.language]]
    with open(SCAN_LIST if a.scans else SOURCES / f"pdfs_{LANGUAGES[a.language]}.tsv") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["split"] == a.split]
    names = [r["archive"] for r in rows] if a.scans else [r["name"] for r in rows if (PDFS / f"{r['name']}.pdf").exists()]
    sums, guesses, wrong, documents = Counter(), Counter(), [], set()
    with ProcessPoolExecutor(a.workers) as pool:
        for some in pool.map(book if a.scans else document, [(name, a) for name in names[: a.documents]]):
            for name, n, is_damaged, chars, guess, engines in some:
                if min(e[0] for e in engines.values()) > MOST_WRONG * chars:
                    sums["left out"] += 1
                    continue
                documents.add(name)
                guesses[guess] += 1
                kind = "damaged" if is_damaged else "clean"
                sums.update({"pages": 1, "chars": chars, kind: chars})
                for engine, (errors, _, seconds) in engines.items():
                    sums.update({engine: errors, f"{engine} {kind}": errors, f"{engine} seconds": seconds})
                wrong += [(*w, name, n) for w in engines["netra"][1]]
    print(f"{sums['pages']} pages of {len(documents)} documents, {sums['chars']} characters, {sums['left out']} pages left out, {dict(guesses)}")
    for e in ["netra", *(f"tesseract {languages}" for languages in a.tesseract or ())]:
        rate = lambda key, of: f"{100 * sums[key] / max(sums[of], 1):.2f}%"
        print(f"{e}: {rate(e, 'chars')} (clean {rate(e + ' clean', 'clean')}, damaged {rate(e + ' damaged', 'damaged')}), "
              f"{1000 * sums[e + ' seconds'] / max(sums['pages'], 1):.0f} ms a page")
    for count, true, read, name, n in random.Random(0).sample(wrong, min(a.show, len(wrong))):
        print(f"  {count:3} {name} {n}\n      {true}\n      {read}")


if __name__ == "__main__":
    main()
