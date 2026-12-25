# SPDX-License-Identifier: Apache-2.0
"""Reads pages of PDFs in many languages as if they were scans, and compares them with the PDFs' text.

    python train/read_languages.py                      four pages of each test document
    python train/read_languages.py --split train        others, to tune with
    python train/read_languages.py --tesseract          Tesseract on the same images, too

The documents are those of `fetch_languages.py`. As in `read_pdfs.py`, each of a PDF's characters
belongs to the line that has its place. Half of the pages are damaged like prints that were scanned. What
an engine reads beside the text isn't counted, since a picture may have words that the PDF doesn't
know. Some fonts name wrong characters, so a page where more than a fifth is wrong for the engine and for
Tesseract doesn't count (without --tesseract, these are also pages that only the engine can't read), and neither does one with many letters that its language doesn't have, or with
text that is clearly in another one than its source says.
"""

import argparse
import csv
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium

sys.path.insert(0, str(Path(__file__).parent))
from fetch_languages import LIST  # noqa: E402
from fetch_pdfs import PDFS  # noqa: E402
from make_pdf_lines import MOST_FOREIGN, folded, foreign_letters  # noqa: E402
from netra.charset import to_charset  # noqa: E402
from netra.damage import damage  # noqa: E402
from netra.langid import Languages  # noqa: E402
from netra.languages import LANGUAGES  # noqa: E402
from netra.score import distance  # noqa: E402
from read_pdfs import DPI, LARGEST, is_printed, tidy, true_chars  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LEAST = 200  # characters on a page
MOST_WRONG = 0.2
FAR = 14  # pixels from its center within which a character has ink, also a large O
SLACK = 96  # by how much a page may look likelier in another language than its own


def images(path: Path, count: int, first: int):
    """Some of a document's pages, every other one damaged, and what they say."""
    document = pdfium.PdfDocument(path)
    numbers = [*range(len(document))]
    random.Random(path.stem).shuffle(numbers)
    found = 0
    for n in numbers[first : first + 4 * count]:
        page = document[n]
        if max(page.get_size()) > LARGEST or page.get_rotation():
            continue
        grey = page.render(scale=DPI / 72, grayscale=True).to_numpy()
        grey = np.ascontiguousarray(grey.reshape(grey.shape[0], grey.shape[1], -1)[..., 0])
        chars = [c for c in true_chars(page) if is_printed(grey, *c[1:], FAR)]
        if len(chars) < LEAST:
            continue
        if found % 2:
            grey = damage(255 - grey, random.Random(f"{path.stem} {n}"), 0.5)
        yield n, grey, chars, page.get_textpage().get_text_bounded(), bool(found % 2)
        found += 1
        if found == count:
            return


def match(chars, lines) -> tuple[int, int, list]:
    """The characters that lines were read for, the errors in them, and the lines with errors."""
    x, y = (np.array([c[axis] for c in chars]) for axis in (1, 2))
    owner, least = np.full(len(chars), -1), np.full(len(chars), np.inf)
    for k, ((x0, y0, x1, y1), _) in enumerate(lines):
        away = np.abs(y - (y0 + y1) / 2) / (y1 - y0 + 1)
        inside = (x > x0 - 3) & (x < x1 + 3) & (y > y0 - 2) & (y < y1 + 2) & (away < least)
        owner[inside], least[inside] = k, away[inside]
    errors, marks, wrong = int((owner < 0).sum()), int((owner < 0).sum()), []
    for k, (_, text) in enumerate(lines):
        mine = np.flatnonzero(owner == k)
        if not mine.size:
            continue
        true, read = tidy("".join(chars[i][0] for i in mine[np.argsort(x[mine], kind="stable")])), tidy(text)
        count = distance(true, read)
        errors += count
        marks += distance(folded(true), folded(read)) if count else 0
        if count:
            wrong.append((count, true, text))
    return errors, marks, wrong


def messages(pages) -> bytes:
    """The pages as the engine takes them."""
    head = lambda kind, turn, w=0, h=0: struct.pack("<4sHHIIIIIIQ24x", b"NPG1", 1, kind, turn, turn, w, h, w, DPI if w else 0, w * h)
    parts = [head(1, i, grey.shape[1], grey.shape[0]) + grey.tobytes() for i, grey in enumerate(pages)]
    return b"".join(parts) + head(4, len(parts))


def netra(program: str, models: str, pages, options=()) -> list[tuple[str, list]]:
    """The language of each page, and its lines with their boxes."""
    out = []
    run = subprocess.run([program, "--models", models, "--cores", "1", "--format", "json", *options],
                         input=messages(pages), capture_output=True)
    if run.returncode:
        raise RuntimeError(run.stderr.decode())
    for page in json.loads(run.stdout)["pages"]:
        out.append((page.get("language", ""), [(line["box"], line["text"]) for line in page["lines"]]))
    return out


def tesseract(grey: np.ndarray, language: str) -> list:
    with tempfile.TemporaryDirectory() as folder:
        cv2.imwrite(f"{folder}/page.pgm", grey)
        run = subprocess.run(["tesseract", f"{folder}/page.pgm", "stdout", "--psm", "3", "--dpi", str(DPI), "-l", language, "tsv"],
                             capture_output=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"}, check=True)
    lines = {}
    for row in run.stdout.decode().splitlines()[1:]:
        level, _, block, par, line, _, left, top, width, height, _, text = row.split("\t", 11)
        if level == "5" and text.strip():
            x0, y0, x1, y1 = int(left), int(top), int(left) + int(width), int(top) + int(height)
            box, words = lines.setdefault((block, par, line), ([x0, y0, x1, y1], []))
            box[:] = min(box[0], x0), min(box[1], y0), max(box[2], x1), max(box[3], y1)
            words.append(text)
    return [(box, " ".join(words)) for box, words in lines.values()]


def document(job):
    name, language, a = job
    cv2.setNumThreads(1)
    found = [*images(PDFS / f"{name}.pdf", a.pages, a.first)]
    out = []
    if not found:
        return out
    table = Languages(Path(a.models, "latin/languages.nli"))
    start = time.time()
    read = netra(a.program, a.models, [grey for _, grey, *_ in found], a.options)
    seconds = (time.time() - start) / len(found)
    for (n, grey, chars, text, is_damaged), (guess, lines) in zip(found, read):
        sums = table.score(to_charset(text))
        is_other = sums.max() > sums[table.names.index(language)] + SLACK
        if is_other or language != "en" and foreign_letters(tidy(text), language) > MOST_FOREIGN * len(text):
            out.append((name, n, language, is_damaged, None))
            continue
        engines = {"netra": (*match(chars, lines), seconds)}
        if a.tesseract:
            start = time.time()
            lines = tesseract(grey, LANGUAGES[language].iso3.lower() if language != "en" else "eng")
            engines["tesseract"] = (*match(chars, lines), time.time() - start)
        out.append((name, n, language, is_damaged, (len(chars), guess, engines)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=str(ROOT / "models"))
    p.add_argument("--program", default=str(ROOT / "build/netra"))
    p.add_argument("--languages", nargs="*")
    p.add_argument("--split", default="test", choices=["train", "test"])
    p.add_argument("--documents", type=int, default=1000, help="of each language, at most")
    p.add_argument("--pages", type=int, default=4, help="of each document")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--tesseract", action="store_true")
    p.add_argument("--show", type=int, default=0, help="so many lines with errors of each language")
    p.add_argument("--out", type=Path, help="a file for the numbers of each page")
    p.add_argument("--options", nargs="*", default=[], help="for the engine")
    a = p.parse_args()
    with open(LIST) as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["split"] == a.split and (not a.languages or r["language"] in a.languages)]
    jobs, count = [], Counter()
    for r in rows:
        if (PDFS / f"{r['name']}.pdf").exists() and count[r["language"]] < a.documents:
            count[r["language"]] += 1
            jobs.append((r["name"], r["language"], a))
    sums, wrong, guesses, pages = defaultdict(Counter), defaultdict(list), defaultdict(Counter), []
    with ProcessPoolExecutor(a.workers) as pool:
        for some in pool.map(document, jobs):
            for name, n, language, is_damaged, found in some:
                if not found:
                    sums[language]["other language"] += 1
                    continue
                chars, guess, engines = found
                pages.append((name, n, language, is_damaged, chars, guess, {k: e[:2] + e[3:] for k, e in engines.items()}))
                if min(e[0] for e in engines.values()) > MOST_WRONG * chars:
                    sums[language]["wrong text"] += 1
                    continue
                guesses[language][guess] += 1
                for key in (language, "all"):
                    sums[key].update(pages=1, chars=chars)
                    for engine, (errors, marks, _, seconds) in engines.items():
                        sums[key].update({engine: errors, f"{engine} letters": marks, f"{engine} seconds": seconds,
                                          f"{engine} damaged" if is_damaged else f"{engine} clean": errors})
                    sums[key]["damaged" if is_damaged else "clean"] += chars
                wrong[language] += [(e, true, read, name, n) for e, true, read in engines["netra"][2]]
    if a.out:
        a.out.write_text("\n".join(json.dumps(page) for page in pages))
    names = ["netra"] + ["tesseract"] * a.tesseract
    for language in sorted(sums, key=lambda x: (x == "all", x)):
        s = sums[language]
        if not s["chars"]:
            print(f"{language:4} no page, {dict(s)}")
            continue
        rate = lambda key, of: f"{100 * s[key] / max(s[of], 1):6.2f}"
        text = [f"{language:4}{s['pages']:4} pages"]
        for e in names:
            text.append(f"{e} {rate(e, 'chars')}% (clean {rate(e + ' clean', 'clean')}, damaged {rate(e + ' damaged', 'damaged')}, "
                        f"without marks {rate(e + ' letters', 'chars')}), {1000 * s[e + ' seconds'] / s['pages']:.0f} ms a page")
        some = ", ".join(f"{k or 'none'} {v}" for k, v in guesses[language].most_common(4))
        print("; ".join(text), f"[{some}]" if some else "", f"left out: {s['other language']} + {s['wrong text']}" if s["other language"] + s["wrong text"] else "")
        for e, true, read, name, n in random.Random(0).sample(wrong[language], min(a.show, len(wrong[language]))):
            print(f"    {e:3} {name} {n}\n        {true}\n        {read}")


if __name__ == "__main__":
    main()
