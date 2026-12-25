# SPDX-License-Identifier: Apache-2.0
"""Counts which letters follow each other in each language, for `netra/langid.py`.

    python train/make_languages.py models/latin/languages.nli

The texts are those that the lines of the readers are made from. Documents of today often have parts in
English or in other languages, so a first table from all other texts tells which of their paragraphs count. Half of the time, letters that the
reader of English doesn't know are replaced as it reads them, since its text has to tell, too.
"""

import argparse
import random
import sys
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from netra.charset import ENGLISH, to_charset  # noqa: E402
from netra.langid import ROWS, UNIT, Languages, rows_of, write  # noqa: E402
from netra.languages import LANGUAGES  # noqa: E402
from netra.paths import DATA  # noqa: E402

FOLDER = DATA / "text"
KINDS = ("acts", "sentences", "books")
MIXED = ("papers", "pdfs")
SLACK = 48  # by how much a paragraph may look likelier in another language
ENGLISH_KINDS = ("general", "nature", "technical", "science", "articles", "rules")
CHARACTERS = 3_000_000  # of each language, at most
SMOOTH = 0.5
LOOKS = {"đ": "d", "Đ": "D", "ı": "i", "ħ": "h", "Ħ": "H", "þ": "p", "Þ": "P", "ð": "d", "ş": "s", "Ş": "S"}


def as_english(text: str) -> str:
    """What the reader of English makes of it: letters without the marks that it doesn't know."""
    def one(c):
        if c in ENGLISH:
            return c
        return LOOKS.get(c) or unicodedata.normalize("NFD", c)[0]

    return "".join(map(one, text))


def texts(split: str, language: str, most: int, first: Languages | None = None) -> list[str]:
    if language == "en":
        paths = [FOLDER / f"{split}-{kind}.txt" for kind in ENGLISH_KINDS]
    else:
        paths = [FOLDER / "languages" / f"{split}-{kind}-{language}.txt" for kind in KINDS + MIXED * (first is not None)]
    some, rng = [], random.Random(f"{split} {language}")
    paths = [p for p in paths if p.exists()]
    for path in paths:
        lines = path.read_text().splitlines()
        rng.shuffle(lines)
        size = 0
        for line in lines:
            if size > most // len(paths):
                break
            if any(kind in path.name for kind in MIXED):
                sums = first.score(line)
                if sums.max() > sums[first.names.index(language)] + SLACK:
                    continue
            some.append(to_charset(line))
            size += len(line)
    rng.shuffle(some)
    return some


def pieces(some: list[str], length: int, count: int, rng: random.Random) -> list[str]:
    """Parts of the texts with whole words, of about this length."""
    out = []
    while len(out) < count:
        words = rng.choice(some).split()
        start = rng.randrange(max(1, len(words)))
        text = ""
        for word in words[start:]:
            if len(text) + len(word) > length:
                break
            text = f"{text} {word}".strip()
        if len(text) > length // 2:
            out.append(text)
    return out


def make(out: Path, names: list[str], first: Languages | None = None) -> Languages:
    counts = np.zeros((ROWS, len(names)))
    for k, name in enumerate(names):
        for i, line in enumerate(texts("train", name, CHARACTERS, first)):
            np.add.at(counts[:, k], rows_of(as_english(line) if i % 2 else line), 1)
    shares = (counts + SMOOTH) / (counts + SMOOTH).sum(0)
    logs = np.log(shares) * UNIT
    # Only differences between languages count.
    write(out, names, np.clip(np.round(logs - logs.mean(1, keepdims=True)), -127, 127))
    return Languages(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    a = p.parse_args()
    names = [x for x in LANGUAGES if texts("train", x, 1000)]
    first = make(a.out, names)
    found = make(a.out, names, first)
    print(f"{a.out}: {len(names)} languages, {a.out.stat().st_size / 1e3:.0f} kB")
    rng = random.Random(1)
    for length in (20, 40, 80, 200):
        right, english, wrong = [], [], {}
        for k, name in enumerate(names):
            some = [as_english(t) for t in pieces(texts("test", name, 400_000, first), length, 300, rng)]
            best = [int(found.score(t).argmax()) for t in some]
            right.append(np.mean([b == k for b in best]))
            english.append(np.mean([(b == names.index("en")) == (name == "en") for b in best]))
            for b in best:
                if b != k:
                    wrong[name, names[b]] = wrong.get((name, names[b]), 0) + 1
        worst = sorted(wrong, key=wrong.get, reverse=True)[:8]
        print(f"{length} characters: right {100 * np.mean(right):.1f}%, English or not {100 * np.mean(english):.2f}%,",
              "most mistakes:", ", ".join(f"{x} as {y} {wrong[x, y] / 3:.0f}%" for x, y in worst))


if __name__ == "__main__":
    main()
