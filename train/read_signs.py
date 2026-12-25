# SPDX-License-Identifier: Apache-2.0
"""Counts numbers that lose their minus sign, and numbers that get one that isn't there.

    python train/read_signs.py PROGRAM... [--split test] [--show 20]

A PROGRAM is a build of programs/netra.rs. The pages are those of the PDFs in data_sources/pdfs_2026.tsv
whose own text has at least three negative numbers, so most are tables. `--split train` is for tuning.

A sign counts as kept if there is a dash of any kind right before the number. Numbers with a dash that
may be no sign count nowhere, as in "10 - 20", "COVID-19", "a - 5" and small raised ones.
"""

import argparse
import csv
import ctypes
import json
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as raw

sys.path.insert(0, str(Path(__file__).parent))
from fetch_pdfs import LIST, PDFS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DASHES = "-‐‑‒–—−\ufffe\x02"
FEWEST = 3  # negative numbers on a page
SCALE = 200 / 72
OPEN = "([{<|"
ROW = 16  # pixels


def is_digit(char: str) -> bool:
    return char.isascii() and char.isdigit()


def printed(page) -> list[tuple[str, float, float, float, float]]:
    """The page's upright characters in the PDF's order: left, right, top and bottom in the image. Codes
    that only the PDF's own font knows are "?"."""
    text = page.get_textpage()
    start, _, _, high = page.get_bbox()
    left, right, bottom, top = (ctypes.c_double() for _ in range(4))
    chars = []
    for i in range(text.count_chars()):
        code = raw.FPDFText_GetUnicode(text, i)
        is_made = raw.FPDFText_IsGenerated(text, i) == 1
        if code == 32 or is_made or abs(raw.FPDFText_GetCharAngle(text, i)) > 0.01:
            continue
        raw.FPDFText_GetCharBox(text, i, left, right, bottom, top)
        if right.value <= left.value:
            continue
        is_known = chr(code) in DASHES or (code > 32 and not 0xE000 <= code < 0xF900 and code != 0xFFFD)
        place = (left.value - start, right.value - start, high - top.value, high - bottom.value)
        chars.append((chr(code) if is_known else "?", *(v * SCALE for v in place)))
    return chars


def numbers(chars) -> list[tuple[str, bool, float, float]]:
    """The page's numbers that stand alone: the text, whether it's negative, and its first digit's place."""
    rows = defaultdict(list)
    for char in chars:
        rows[int(char[3] + char[4]) // 2 // ROW].append(char)
    found, i = [], 0
    while i < len(chars):
        first, height = chars[i], chars[i][4] - chars[i][3]
        end, i = i, i + 1
        if not is_digit(first[0]):
            continue
        while end + 1 < len(chars) and (is_digit(chars[end + 1][0]) or chars[end + 1][0] in ".,"):
            if not -0.5 < (chars[end + 1][1] - chars[end][2]) / height < 0.5:
                break
            end += 1
        text, i = "".join(char[0] for char in chars[i - 1 : end + 1]), end + 1
        # A comma can also stand between two numbers.
        text = (re.match(r"\d{1,3}(,\d{3})+(?![\d,])(\.\d+)?|\d+(\.\d+)?", text) or [text])[0]
        y = (first[3] + first[4]) / 2

        def before(of, reach):
            """What stands left of it and near, whatever the PDF's order is."""
            near = []
            for char in (char for k in range(-3, 4) for char in rows[int(y) // ROW + k]):
                is_left = char[1] < of[1] and -0.2 * height < of[1] - char[2] < reach * height
                if is_left and char[3] - 0.6 * height < y < char[4] + 0.6 * height:
                    near.append(char)
            return max(near, key=lambda char: char[2], default=None)

        place = ((first[1] + first[2]) / 2, y)
        left = before(first, 0.45)
        if left is None or left[0] in OPEN:
            found.append((text, False, *place))
        elif left[0] in DASHES:
            is_spaced = first[1] - left[2] > 0.25 * height
            more = before(left, 1.5 if is_spaced else 0.45)
            if more is None or more[0] in OPEN + ",;:/":
                found.append((text, True, *place))
    return found


def judge(number, words) -> str:
    text, is_negative, x, y = number
    holds = (x0 - 2 <= x <= x1 + 2 and y0 <= y <= y1 for _, x0, y0, x1, y1 in words)
    at = next((i for i, is_here in enumerate(holds) if is_here), None)
    if at is None:
        return "not found"
    word, x0, _, x1, _ = words[at]
    places = [i for i in range(len(word)) if word.startswith(text, i)]
    if not places:
        return "other digits"
    # A word such as "1-1-1" has the number more than once.
    where = min(places, key=lambda i: abs(x0 + (i + 0.5) / len(word) * (x1 - x0) - x))
    sign = word[where - 1] if where else ""
    if not where and at:
        before, _, top, end, bottom = words[at - 1]
        if before[-1] in DASHES and top < y < bottom and 0 <= x0 - end < 2 * (bottom - top):
            sign = "-"
    has_sign = sign != "" and sign in DASHES + "~"
    if is_negative:
        return "kept" if has_sign else "lost"
    return "added" if has_sign else "right"


def one(job):
    name, count, programs, models = job
    document = pdfium.PdfDocument(PDFS / f"{name}.pdf")
    pages = []
    for n in range(min(len(document), 60)):
        if max(document[n].get_size()) < 1300:
            some = numbers(printed(document[n]))
            if sum(is_negative for _, is_negative, _, _ in some) >= FEWEST:
                pages.append((n, some))
    pages = sorted(random.Random(name).sample(pages, min(count, len(pages))))
    if not pages:
        return []
    source = [sys.executable, ROOT / "page-source/page_source.py", "--ocr-all"]
    wanted = ",".join(str(n + 1) for n, _ in pages)
    command = [*source, "--pages", wanted, "--", PDFS / f"{name}.pdf"]
    stream = subprocess.run(command, capture_output=True).stdout
    results = []
    for program in programs:
        command = [program, "--models", models, "--cores", "1", "--format", "json"]
        text = subprocess.run(command, input=stream, capture_output=True).stdout
        found = {page["page"]: page.get("lines", []) for page in json.loads(text)["pages"]} if text else {}
        some = []
        for n, true in pages:
            words = [(w["text"], *w["box"]) for line in found.get(n + 1, []) for w in line["words"]]
            some += [(n, number, judge(number, words)) for number in true]
        results.append(some)
    return [(name, *some) for some in results]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("programs", nargs="+")
    parser.add_argument("--models", default=str(ROOT / "models"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--pages", type=int, default=3, help="of each document")
    parser.add_argument("--show", type=int, default=0, help="this many of the lost and of the added signs")
    args = parser.parse_args()
    with open(LIST) as file:
        rows = [r for r in csv.DictReader(file, delimiter="\t") if r["split"] == args.split]
    names = [r["name"] for r in rows if (PDFS / f"{r['name']}.pdf").exists()]
    with ProcessPoolExecutor() as pool:
        jobs = [(name, args.pages, args.programs, args.models) for name in names]
        documents = [each for each in pool.map(one, jobs, chunksize=2) if each]
    print(f"{len(documents)} documents")
    for k, program in enumerate(args.programs):
        rows = [(each[k][0], *row) for each in documents for row in each[k][1:]]
        print(f"{program}: {len({row[:2] for row in rows})} pages")
        for sign, wrong in ((True, "lost"), (False, "added")):
            some = [row for row in rows if row[2][1] == sign]
            kinds = Counter(verdict for *_, verdict in some)
            read = kinds[wrong] + kinds["kept" if sign else "right"]
            share = f"{kinds[wrong]} of {read} ({100 * kinds[wrong] / max(read, 1):.2f}%)"
            rest = f"{kinds['other digits']} have other digits, {kinds['not found']} aren't found"
            print(f"    {len(some)} {'negative' if sign else 'other'} numbers: {share} {wrong} a sign, {rest}")
            bad = [row for row in some if row[3] == wrong]
            for name, n, (text, _, x, y), _ in random.Random(0).sample(bad, min(args.show, len(bad))):
                print(f"        {name} page {n + 1}: {text} at {x:.0f}, {y:.0f}")


if __name__ == "__main__":
    main()
