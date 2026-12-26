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


def load() -> np.ndarray | None:
    return np.load(FILE, mmap_mode="r") if FILE.exists() else None
