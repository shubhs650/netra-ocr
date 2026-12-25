# SPDX-License-Identifier: Apache-2.0
"""Tells the language of a text from its words. The plain version of `src/langid.rs`.

    found = Languages("models/languages.nli")
    sums = found.score("Das ist ein Satz.")      # a number for each of found.names
    found.names[int(sums.argmax())]              # "de"

Each three letters that follow each other in a word, with its ends, have a number for each language: how
much likelier they are there than in the others, in sixteenths of a natural logarithm. A table has room
for 8,192 of them, and some share a row. `train/make_languages.py` makes it.
"""

import struct
import zlib
from pathlib import Path

import numpy as np

MAGIC = b"NETRALI1"
ROWS = 8192
UNIT = 16
END = 32  # stands for both ends of a word
BEYOND = "\u0250"  # letters from here on are no Latin ones, and tell nothing
FOREIGN = 256  # a text that another language makes likelier than English by more than this isn't English
FEWEST = 40  # threes that a page in English has to have for that to be known


def row_of(a: int, b: int, c: int) -> int:
    """Where three characters are in the table."""
    mixed = ((a * 0x1F1F1F1F) ^ (b * 0x9E3779B1) ^ (c * 0x85EBCA77)) & 0xFFFFFFFF
    mixed = ((mixed ^ (mixed >> 15)) * 0x2C1B3C6D) & 0xFFFFFFFF
    return (mixed >> 12) % ROWS


def rows_of(text: str) -> list[int]:
    """The rows of all threes in a text. Digits and signs end words, and count for nothing."""
    rows = []
    for word in "".join(c if c.isalpha() and c < BEYOND else " " for c in text).split():
        # A lone letter says little, and in formulas and tables there are many.
        if len(word) < 2:
            continue
        codes = [END, *(small(c) for c in word), END]
        rows += [row_of(*codes[i : i + 3]) for i in range(len(codes) - 2)]
    return rows


def small(c: str) -> int:
    low = c.lower()
    return ord(low) if len(low) == 1 else ord("i")  # "İ" becomes two


class Languages:
    def __init__(self, path: str | Path):
        data = Path(path).read_bytes()
        magic, check, rows, count = struct.unpack_from("<8sIII", data)
        if magic != MAGIC or zlib.crc32(data[20:]) != check or rows != ROWS:
            raise ValueError(f"{path} is not a table of languages")
        self.names = [data[20 + 4 * i : 24 + 4 * i].rstrip(b"\0").decode() for i in range(count)]
        self.table = np.frombuffer(data, np.int8, rows * count, 20 + 4 * count).reshape(rows, count)

        self.english = self.names.index("en")

    def score(self, text: str) -> np.ndarray:
        return self.table[rows_of(text)].sum(0, dtype=np.int64) if text else np.zeros(len(self.names), np.int64)

    def foreign(self, sums: np.ndarray) -> int:
        """How much likelier the likeliest other language is than English."""
        return int(np.delete(sums, self.english).max() - sums[self.english])

    def is_foreign(self, sums: np.ndarray) -> bool:
        return self.foreign(sums) > FOREIGN

    def name(self, sums: np.ndarray, rows: int) -> str:
        """The language of a page with so many threes, or nothing if there are too few to tell."""
        if self.is_foreign(sums):
            return self.names[int(sums.argmax())]
        return "en" if rows >= FEWEST else ""


def write(path: str | Path, names: list[str], table: np.ndarray):
    body = b"".join(n.encode().ljust(4, b"\0") for n in names) + table.astype(np.int8).tobytes()
    Path(path).write_bytes(struct.pack("<8sIII", MAGIC, zlib.crc32(body), ROWS, len(names)) + body)
