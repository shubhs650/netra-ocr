# SPDX-License-Identifier: Apache-2.0
"""Which lines have words of a benchmark's page, so that training leaves them out.

The machine that trains fetches thousands of papers and books that nobody has compared with the benchmarks.
So `benchmark/overlap.py --keys` writes a number for each run of eight words on the benchmarks' pages. The file
has no text, and the only use of it is to leave out lines. Set phrases, such as a licence note, go too.
"""

import re
from hashlib import blake2b

import numpy as np

from .paths import DATA

FILE = DATA / "benchmark-keys/keys.npy"
WORDS = 8
# Of a page's runs, the share that a benchmark's page has too, from which on the page is that one. The same page has
# most of them. A licence note or a set phrase has a few in a hundred.
PAGE_SHARE = 0.2


def runs(text: str) -> set[str]:
    """Each eight words in a row, without capitals and signs."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(words[i : i + WORDS]) for i in range(len(words) - WORDS + 1)}


def says_something(run: str) -> bool:
    """Rows of numbers are alike in tables that have nothing to do with each other."""
    return sum(len(word) > 2 and word.isalpha() for word in run.split()) >= 4


def key(run: str) -> int:
    return int.from_bytes(blake2b(run.encode(), digest_size=8).digest(), "little")


def keys(all_runs) -> np.ndarray:
    return np.unique(np.fromiter((key(run) for run in all_runs if says_something(run)), np.uint64))


def in_benchmarks(texts: list[str], known: np.ndarray) -> np.ndarray:
    """For each text, whether it shares a run with a page. `known` is what `keys` gave."""
    found = [(i, key(run)) for i, text in enumerate(texts) for run in runs(text) if says_something(run)]
    shared = np.zeros(len(texts), bool)
    if found and len(known):
        places, values = (np.array(x, np.uint64) for x in zip(*found))
        at = np.minimum(np.searchsorted(known, values), len(known) - 1)
        shared[places[known[at] == values].astype(np.int64)] = True
    return shared


def page_in_benchmarks(texts: list[str], known: np.ndarray | None) -> bool:
    """Whether a page, given by the texts of its lines in their order, is a benchmark's page. A line alone can't tell,
    as most lines have fewer than eight words."""
    found = [run for run in runs(" ".join(texts)) if says_something(run)]
    if known is None or not found:
        return False
    shared = in_benchmarks(found, known)
    return shared.sum() >= 3 and shared.mean() >= PAGE_SHARE


def pdf_in_benchmarks(document, known: np.ndarray | None) -> bool:
    """Whether a page of a PDF that pypdfium2 has opened is a benchmark's page, by its text."""
    return any(page_in_benchmarks(document[i].get_textpage().get_text_range().splitlines(), known) for i in range(len(document)))


def load() -> np.ndarray | None:
    return np.load(FILE, mmap_mode="r") if FILE.exists() else None
