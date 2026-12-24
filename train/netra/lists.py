# SPDX-License-Identifier: Apache-2.0
"""Tells lists in columns, such as a book's index, from tables. Both have lines side by side, but a
list is read down each column. This is the plain version of `src/lists.rs`."""

import re
from dataclasses import dataclass

LETTERS = 3  # of an entry that count for the alphabet
FEWEST_ROWS = 5  # that make a column a list


@dataclass
class Look:
    """What a line's text shows of a list."""

    key: str | None = None  # its first letters, if it starts with a capital
    starts: bool = False  # with a letter
    ends: bool = False  # with a digit
    is_series: bool = False  # it has two numbers with a comma and a space between them

    @property
    def is_number(self) -> bool:
        """Only digits and marks."""
        return self.ends and not self.starts


def look(text: str) -> Look:
    known = re.findall(r"[A-Za-z0-9]", text)
    if not known:
        return Look()
    key = None
    if known[0].isupper():
        key = "".join(char for char in known if char.isalpha())[:LETTERS].lower()
    is_series = re.search(r"[0-9], [0-9]", text) is not None
    return Look(key, known[0].isalpha(), known[-1].isdigit(), is_series)


def find_lists(looks: list[Look], columns: list[list[int]], rows) -> list[list[int]] | None:
    """The lists that these columns are, from left to right, or none if they aren't lists. The lines
    of a list may stand in two columns: the entries, and the numbers of their pages. `rows` puts lines
    side by side into rows."""
    lists: list[list[int]] = []
    for column in columns:
        numbers = sum(looks[i].is_number for i in column)
        if lists and 10 * numbers >= 8 * len(column):
            lists[-1] += column
        else:
            lists.append(list(column))
    found, before = 0, None
    for one in lists:
        ends = [(looks[row[0]], looks[row[-1]]) for row in rows(one)]
        entries = sum(last.ends and (first.starts or last.is_series) for first, last in ends)
        found += len(ends) >= FEWEST_ROWS and 2 * entries >= len(ends)
        keys = [first.key for first, _ in ends if first.key]
        drops = sum(b < a for a, b in zip(keys, keys[1:]))
        is_sorted = len(keys) >= FEWEST_ROWS and 7 * drops <= len(keys) and keys[0] < keys[-1]
        if before and is_sorted and keys[0] >= before[-1]:
            return lists
        before = keys if is_sorted else None
    return lists if found >= 2 else None
