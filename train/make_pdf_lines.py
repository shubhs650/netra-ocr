# SPDX-License-Identifier: Apache-2.0
"""Makes lines for the reader from modern PDFs, whose own text says what each line is.

    python train/make_pdf_lines.py --reader models/reader.ntr --workers 4

It prints the pages that fetch_pdfs.py got, cuts out their lines as the engine does, and damages
most of them as made lines are. The result is DATA/lines/pdf, in the shards that make_lines.py
describes, and DATA/lines/pdf-test from documents that training never sees. With --short, they are
pdf-short and pdf-short-test, which only have lines of up to 5 characters, such as the cells of tables.

The text of a PDF can be wrong: its fonts may name the wrong characters. So a reader that was
trained before reads each clean line first, and lines or fonts that it reads as something else
altogether are left out.

    python train/make_pdf_lines.py --more [--short]

makes DATA/lines/pdf-more for the larger readers, from the thousands of papers in pdfs_more.tsv and with all
of their characters. It gets each paper itself and doesn't keep it.

    python train/make_pdf_lines.py --languages --reader models/reader.ntr

makes DATA/lines/latin-pdf from the documents of fetch_languages.py, for the reader of all languages. The
reader that checks them may not know their accents, so those don't count. But some old fonts say that a
"ő" is an "õ", so lines with letters that the document's language doesn't have are left out.

    python train/make_pdf_lines.py --hindi [--reader RUN/reader.ntr]
    python train/make_pdf_lines.py --marathi [--reader RUN/reader.ntr]

make DATA/lines/hindi-pdf and marathi-pdf from the documents of fetch_hindi.py. As long as there is no reader
of these to check the lines, only the words can tell which ones are right.
"""

import argparse
import csv
import random
import sys
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fetch_hindi import pdf_list  # noqa: E402
from fetch_languages import LIST as LANGUAGE_LIST  # noqa: E402
from fetch_fonts import get  # noqa: E402
from fetch_pdfs import LIST, MORE, MOST_BYTES, PDFS  # noqa: E402
from make_lines import SHARD, write  # noqa: E402
from netra import known  # noqa: E402
from netra.charset import BROAD, CHARSET, ENGLISH, plain, to_charset  # noqa: E402
from netra.languages import LANGUAGES, RISE  # noqa: E402
from netra.paths import DATA  # noqa: E402

MOST_LINES = 260  # of one document
MOST_PAGES = 8
MOST_READ = 320  # of its lines are checked
MOST_WRONG = 0.25  # of a line's characters, or else its text may not be what is printed
MOST_WRONG_FONT = 0.12
SHORT = 5  # characters
LOOSE_MARKS = frozenset("´`¨ˆ˜¸ˇ˘˚˝˛˙¯^")  # some fonts print a letter and its mark one after the other
UNMARKED = {"ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ø": "o", "Ø": "O", "ı": "i", "ħ": "h", "Ħ": "H", "þ": "p", "Þ": "P", "ð": "d",
            "ß": "B", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "¿": "?", "¡": "!", "ª": "a"}
MOST_FOREIGN = 0.004  # of a document's characters, or else its fonts are wrong
_state = {}


def folded(text: str) -> str:
    """Without accents, for a reader that doesn't know them."""
    text = "".join(UNMARKED.get(c, c) for c in plain(text))
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


def foreign_letters(text: str, language: str) -> int:
    """How many letters it has with a mark that the language doesn't use."""
    own = LANGUAGES[language].letters
    own = to_charset(own + own.upper())
    return sum(c.isalpha() and "\u00c0" <= c <= "\u024f" and c not in own for c in text)


def cut(maker, page, line, level):
    """The line as uint8 (255 is ink), after `level` of damage, or `None` if it can't be read."""
    from netra.damage import damage
    from netra.render import UNREADABLE, likeness

    x0, x1, top, bottom = line.box
    high = bottom - top
    around, above = 40, int(max(high * 0.9, 24))
    a, b = max(int(top) - above, 0), int(bottom) + above
    c, d = max(int(x0) - around, 0), int(x1) + around
    grey = page.grey[a:b, c:d]
    box = (x0 - c, x1 - c, top - a, bottom - a)
    if level > 0:
        ink = 255 - grey
        grey = damage(np.ascontiguousarray(ink), maker.rng, level)
        if likeness(ink, grey, box) < UNREADABLE:
            return None
    crop = maker.crop(grey, box, 1.0 if level >= 0 else 0.0, line.text)
    if not maker.fits(line.text, crop.shape[1]) or crop.shape[1] > 2048:
        return None
    return np.round(crop * 255).astype(np.uint8)


def read_line(net, charset: str, crop, is_hindi: bool) -> str:
    from netra import devanagari
    from netra.pipeline import run
    from netra.score import best_path

    scores = run(net, crop.astype(np.float32) / 255)[:, 0].T
    if not is_hindi:
        return best_path(scores)
    return devanagari.spelled(best_path(scores.reshape(-1, len(charset) + 1), charset))


def document(job):
    """The lines of one document: what is printed, and its text."""
    import cv2
    import pypdfium2
    import torch

    from netra.pipeline import load
    from netra.devanagari import LANGUAGES
    from netra.hindipdf import HindiPage, is_sound, old_fonts, text_of
    from netra.hinditext import HindiLines
    from netra.kokila import opened
    from netra.pdftext import Page
    from netra.render import LineMaker
    from netra.score import distance

    name, reader, seed, clean, is_short, language, url = job
    if not _state:
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        _state.update(maker=(HindiLines if language in LANGUAGES else LineMaker)("train", 0), net=reader and load(reader), known=known.load())
    maker, net = _state["maker"], _state["net"]
    is_hindi = language in LANGUAGES
    maker.rise = RISE if (language or url) and not is_hindi else 0.0
    rng = maker.rng
    rng.seed(f"{name} {seed}")
    path = PDFS / f"{name}.pdf"
    try:
        source = path
        if url and not path.exists():
            source = get(url, tries=2)
            if len(source) > MOST_BYTES:
                return name, [], "too large"
        doc = opened(path) if is_hindi else pypdfium2.PdfDocument(source)
        count = len(doc)
    except (OSError, pypdfium2.PdfiumError):
        return name, [], "can't be opened"
    # A line alone has too few words to tell, so the whole document goes if one of its pages is a benchmark's.
    if not is_hindi and known.pdf_in_benchmarks(doc, _state["known"]):
        return name, [], "a page of it is a benchmark's"
    found = []
    # The first page has the title and the authors, so it always counts.
    numbers = [0, *rng.sample(range(1, count), min(count - 1, MOST_PAGES - 1))]
    if is_hindi:
        letters = [a for number in numbers for a in HindiPage(doc, number, 10).letters()]
        old = old_fonts(letters)
        if not is_sound(text_of(letters, old, language), language):
            return name, [], "its fonts have wrong characters"
    for number in numbers:
        if len(found) >= MOST_READ:
            break
        dpi = 200 if rng.random() < 0.5 else rng.uniform(130, 300)
        try:
            page = HindiPage(doc, number, dpi, old, language) if is_hindi else Page(doc, number, dpi)
            if page.page.get_rotation() or max(page.grey.shape) > 6000:
                continue
            lines = [line for line in page.lines(BROAD if url else CHARSET if language else ENGLISH) if line.size * 200 / dpi > 12 and line.size > 11]
        except (pypdfium2.PdfiumError, ValueError):
            continue
        rng.shuffle(lines)
        if is_short:
            # The others say which fonts have the right text.
            few = [line for line in lines if len(line.text) <= SHORT]
            lines = few[:40] + [line for line in lines if len(line.text) > SHORT][:20]
        short = 0
        for line in lines[:80]:
            short += len(line.text) < 4
            if len(line.text) < 4 and short > 12 and not is_short:
                continue
            crop = cut(maker, page, line, -1)
            if language and any(a.text in LOOSE_MARKS for a in line.letters):
                continue
            if crop is None or crop.max() < 100:
                continue
            read = read_line(net[0], net[1]["charset"], crop, is_hindi) if net else line.text
            wrong = distance(folded(read), folded(line.text)) if language and not is_hindi else distance(plain(read), plain(line.text))
            found.append((page, line, read, wrong))
    letters, errors = defaultdict(int), defaultdict(int)
    for _, line, _, wrong in found:
        letters[line.font] += len(line.text)
        errors[line.font] += wrong
    # A font with few letters is often one of signs, which its PDF calls letters.
    bad = {f for f in letters if errors[f] > (5 if letters[f] > 40 else 0) and errors[f] > MOST_WRONG_FONT * letters[f]}
    good = [f for f in found if f[1].font not in bad and f[3] <= max(1, MOST_WRONG * len(f[1].text))]
    if language and not is_hindi:
        foreign = sum(foreign_letters(f[1].text, language) > 0 for f in good)
        if foreign > max(3, MOST_FOREIGN * sum(len(f[1].text) for f in good)):
            return name, [], f"{foreign} lines with letters of other languages"
        good = [f for f in good if not foreign_letters(f[1].text, language)] if foreign > 3 else good
    if is_short:
        # A reader may be wrong about them, so only their fonts count.
        good = [f for f in found if len(f[1].text) <= SHORT and f[1].font not in bad and letters[f[1].font] > 40]
    rng.shuffle(good)
    out, seen = [], set()
    for page, line, read, _ in good:
        if len(out) >= MOST_LINES:
            break
        if line.text in seen and not is_short:  # the head of each page
            continue
        seen.add(line.text)
        level = 0.0 if clean or rng.random() < 0.35 else rng.random() ** 1.3
        crop = cut(maker, page, line, level)
        if crop is not None:
            out.append((crop, line.text, read))
            if is_short and sum(line.text == text for _, text, _ in out) > 4:
                out.pop()
    return name, out, f"{len(numbers)} pages, {len(found)} lines, {len(good)} good, {len(bad)} fonts left out"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reader")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--split", default="train")
    p.add_argument("--source", help="only documents from there, such as zenodo")
    p.add_argument("--name", default=None, help="the folder in DATA/lines")
    p.add_argument("--round", type=int, default=0, help="another one gives other pages and other damage")
    p.add_argument("--clean", action="store_true", help="no damage")
    p.add_argument("--short", action="store_true", help="only lines of a few characters")
    p.add_argument("--documents", type=int, default=None)
    p.add_argument("--languages", nargs="*", help="documents in these languages, or in all")
    p.add_argument("--hindi", action="store_true", help="documents in Hindi")
    p.add_argument("--marathi", action="store_true", help="documents in Marathi")
    p.add_argument("--more", action="store_true", help="the papers of pdfs_more.tsv, for the larger readers")
    p.add_argument("--show", action="store_true", help="print the lines that read differently")
    a = p.parse_args()
    ours = "hi" if a.hindi else "mr" if a.marathi else None
    kind = "hindi-pdf" if a.hindi else "marathi-pdf" if a.marathi else "pdf" if a.languages is None else "latin-pdf"
    kind = "pdf-more" if a.more else kind
    reader = a.reader or (None if ours else "models/reader.ntr")
    out = DATA / "lines" / (a.name or kind + "-short" * a.short + {"train": "", "test": "-test"}[a.split])
    out.mkdir(parents=True, exist_ok=True)
    with open(MORE if a.more else pdf_list(ours) if ours else LIST if a.languages is None else LANGUAGE_LIST) as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["split"] == a.split and a.source in (None, r["source"])]
    languages = {r["name"]: r.get("language") for r in rows if not a.languages or r["language"] in a.languages}
    urls = {r["name"]: r["url"] if a.more else None for r in rows}
    # arXiv asks for one download at a time, so its papers have to be there already.
    names = [n for n in languages if a.more and not n.startswith("arxiv") or (PDFS / f"{n}.pdf").exists()]
    rng = random.Random(a.round)
    rng.shuffle(names)
    jobs = [(n, reader, a.round, a.clean, a.short, languages[n], urls[n]) for n in names[: a.documents]]
    start, waiting, shard, total = time.time(), [], 0, 0

    def flush(count):
        nonlocal waiting, shard
        rng.shuffle(waiting)
        write(out / f"{a.round:02}{shard:03}.npz", waiting[:count], small=a.more)
        waiting, shard = waiting[count:], shard + 1

    with ProcessPoolExecutor(a.workers) as pool:
        for i, (name, lines, about) in enumerate(pool.map(document, jobs), 1):
            total += len(lines)
            waiting += [(crop, text) for crop, text, _ in lines]
            if a.show:
                for _, text, read in lines:
                    if read != text:
                        print(f"{name}\n  {text}\n  {read}")
            if i % 20 == 0 or not lines:
                print(f"{i} of {len(jobs)}, {total} lines, {time.time() - start:.0f} s; {name}: {about}", flush=True)
            if len(waiting) >= 5 * SHARD:
                flush(SHARD)
    while waiting and (len(waiting) > SHARD // 4 or not shard):
        flush(SHARD)


if __name__ == "__main__":
    main()
