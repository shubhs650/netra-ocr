# SPDX-License-Identifier: Apache-2.0
"""Tells lists in columns, such as a book's index, from tables. Both have lines side by side, but a
list is read down each column. This is the plain version of `src/lists.rs`."""

import re
from dataclasses import dataclass

LETTERS = 3  # of an entry that count for the alphabet
FEWEST_ROWS = 5  # that make a column a list
MARKS = "*?†‡§"  # that can stand after an entry instead of a number
# Old books write IIII too.
ROMAN = re.compile("m{0,4}(cm)?d?(cd)?c{0,4}(xc)?l?(xl)?x{0,4}(ix)?v?(iv)?i{0,4}")


@dataclass
class Look:
    """What a line's text shows of a list."""

    key: str | None = None  # its first letters, if it starts with a capital
    starts: bool = False  # with a letter, and isn't just Roman numerals
    ends: bool = False  # with a number, or with a mark that can stand for one
    is_series: bool = False  # it has two numbers with a comma and a space between them

    @property
    def is_number(self) -> bool:
        """Only numbers and marks."""
        return self.ends and not self.starts


def is_roman(word: str) -> bool:
    """Whether it is a Roman numeral, all in capitals or all in small letters."""
    return word in (word.lower(), word.upper()) and ROMAN.fullmatch(word.lower()) is not None


def look(text: str) -> Look:
    ends_marked = text.rstrip().endswith(tuple(MARKS))
    words = re.findall(r"[A-Za-z0-9]+", text)
    if not words:
        return Look(ends=ends_marked)
    ends = words[-1][-1].isdigit() or is_roman(words[-1])
    starts = words[0][0].isalpha() and not all(is_roman(word) for word in words)
    key = None
    if starts and words[0][0].isupper():
        key = "".join(re.findall(r"[A-Za-z]", text))[:LETTERS].lower()
    is_series = re.search(r"[0-9], [0-9]", text) is not None
    return Look(key, starts, ends or ends_marked, is_series)


def are_numbers(looks: list[Look], some: list[int]) -> bool:
    """Whether most of these lines are only numbers and marks."""
    return 10 * sum(looks[i].is_number for i in some) >= 8 * len(some)


def find_lists(looks: list[Look], columns: list[list[int]], rows) -> list[list[int]] | None:
    """The lists that these columns are, from left to right, or none if they aren't lists. The lines
    of a list may stand in two columns: the entries, and the numbers of their pages. `rows` puts lines
    side by side into rows."""
    lists: list[list[int]] = []
    for column in columns:
        if lists and are_numbers(looks, column):
            lists[-1] += column
        else:
            lists.append(list(column))
    found, others, before = 0, 0, None
    for one in lists:
        ends = [(looks[row[0]], looks[row[-1]]) for row in rows(one)]
        entries = sum(last.ends and (first.starts or last.is_series) for first, last in ends)
        if len(ends) >= FEWEST_ROWS:
            found += 3 * entries >= len(ends)
            others += 3 * entries < len(ends)
        keys = [first.key for first, _ in ends if first.key]
        drops = sum(b < a for a, b in zip(keys, keys[1:]))
        is_sorted = len(keys) >= FEWEST_ROWS and 7 * drops <= len(keys) and keys[0] < keys[-1]
        if before and is_sorted and keys[0] >= before[-1]:
            return lists
        before = keys if is_sorted else None
    return lists if found >= 2 and not others else None
