# SPDX-License-Identifier: Apache-2.0
"""Counts what follows what in the training texts, and writes the reader's language model.

    python train/make_language.py models/language.nlm
    python train/make_language.py models/latin/language.nlm --languages --nodes 1200000
    python train/make_language.py models/devanagari/language.nlm --hindi

The second is for the reader of all languages, and the third for that of Hindi, whose characters are the
shapes that devanagari.py describes. The second takes about a minute and 4 GB of memory. The texts
are those that the lines are made from, in the same mix, so data_sources and DATA_LICENSES.md list
them all.
"""

import argparse
import random
import struct
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from netra import devanagari  # noqa: E402
from netra.charset import CHARSET, ENGLISH, to_charset  # noqa: E402
from netra.language import MAGIC, MOST_COST, NO_BACKOFF, UNIT  # noqa: E402

BITS = 8  # for a symbol
OTHER = 0  # the symbol of rare characters
ALIKE = ("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹", "₀₁₂₃₄₅₆₇₈₉", "०१२३४५६७८९")  # those of one group share a symbol: 1, 2, ..
ENGLISH_SHARE = 0.12  # of the lines in the model of all languages
MARATHI = (1, 3)  # of each five parts of the text for Hindi and Marathi
WORST = 1e-4  # share of the probability that is left for what has no node


def make_texts(job) -> str:
    from netra.textgen import SOURCES, Text

    split, part, count, more, languages = job
    rng = random.Random(f"language {split} {part}")
    if languages == "hindi":
        from netra.hinditext import HindiText

        text = HindiText(split, rng, "mr" if part % 5 in MARATHI else "hi")
        some = (text.line(rng.randint(8, 130)) if rng.random() < 0.3 else text.prose(rng.randint(30, 400)) for _ in range(count))
        return "\n".join(devanagari.shown(devanagari.closed_up(line)) for line in some)
    text = Text(split, rng, SOURCES | more)
    others = None
    if languages:
        from netra.languagetext import LanguageText

        others = LanguageText(split, rng)

    def one():
        maker = others if others and rng.random() > ENGLISH_SHARE else text
        if rng.random() < 0.4:
            return maker.line(rng.randint(8, 130))
        if maker is others:
            others.choose()
        return maker.prose(rng.randint(30, 400))

    return "\n".join(to_charset(one()) for _ in range(count))


def choose_symbols(text: str, charset: str) -> dict[str, int]:
    """Digits share one symbol, since each is as likely as the others, and so do rare characters."""
    counts = Counter(text)
    groups = [group for group in ALIKE if group[0] in charset]
    symbols = {c: i for i, group in enumerate(groups, 1) for c in group}
    single = sorted((c for c in charset if c not in symbols), key=lambda c: -counts[c])
    first = len(groups) + 1
    symbols |= {c: i for i, c in enumerate(single[: (1 << BITS) - first], first)}
    return {c: symbols.get(c, OTHER) for c in charset}


class Counts:
    """Strings of 1 to `order` symbols: how often each occurs, and the probability of its last
    symbol after the others (Witten-Bell). A string is a number with 8 bits for each symbol."""

    def __init__(self, lines: str, symbols: dict[str, int], order: int):
        self.order = order
        table = np.zeros(1 << 16, np.int64)
        for c, s in symbols.items():
            table[ord(c)] = s
        codes = np.frombuffer(lines.encode("utf-32-le"), np.uint32)
        # Each line starts as if after spaces.
        ends = np.flatnonzero(codes == ord("\n"))
        is_start = np.zeros(len(codes) + (order - 2) * len(ends) + order - 1, bool)
        for k in range(order - 1):
            is_start[ends + np.arange(len(ends)) * (order - 2) + order - 1 + k] = True
        is_start[: order - 1] = True
        ids = np.full(len(is_start), symbols[" "], np.int64)
        ids[~is_start] = table[codes[codes != ord("\n")]]
        counted = ~is_start[order - 1 :]
        self.keys, self.counts, self.shares = [], [], []
        lower = None
        for n in range(1, order + 1):
            keys = np.zeros(len(counted), np.int64)
            for j in range(order - n, order):
                keys = keys << BITS | ids[j : len(ids) - order + 1 + j]
            keys = np.sort(keys[counted])
            first = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
            counts = np.diff(np.r_[first, len(keys)])
            keys = keys[first]
            starts = np.flatnonzero(np.r_[True, (keys[1:] ^ keys[:-1]) >> BITS != 0])
            kinds = np.diff(np.r_[starts, len(keys)])
            total = np.add.reduceat(counts, starts)
            of = np.repeat(np.arange(len(starts)), kinds)
            if lower is None:
                below = np.full(len(keys), 1 / (1 << BITS))
            else:
                below = lower[np.searchsorted(self.keys[-1], keys & self.mask(n - 1))]
            lower = (counts + kinds[of] * below) / (total + kinds)[of]
            self.keys.append(keys)
            self.counts.append(counts)
            self.shares.append(lower)

    @staticmethod
    def mask(n: int) -> int:
        return (1 << (BITS * n)) - 1


def find(keys: np.ndarray, wanted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where each wanted key is, and whether it is there at all."""
    at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
    return at, keys[at] == wanted


def choose_nodes(c: Counts, nodes: int, roots: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """The strings whose probability differs most from that of the shorter string, by how much
    they occur. Each of them needs the string before its last symbol too."""
    gains = [np.zeros(0)]
    for n in range(2, c.order + 1):
        at = np.searchsorted(c.keys[n - 2], c.keys[n - 1] & c.mask(n - 1))
        gains.append(c.counts[n - 1] * np.abs(np.log(c.shares[n - 1] / c.shares[n - 2][at])))
    every = np.concatenate(gains)
    least = np.partition(every, -min(nodes, len(every)))[-min(nodes, len(every))]
    kept = [(np.arange(roots, dtype=np.int64), np.full(roots, 1e-9))]
    at, _ = find(kept[0][0], c.keys[0])
    kept[0][1][at] = c.shares[0]
    needed = np.zeros(0, np.int64)
    longer = []
    for n in range(c.order, 1, -1):
        keys = np.union1d(c.keys[n - 1][gains[n - 1] >= least], needed)
        at, is_known = find(c.keys[n - 1], keys)
        # Only the spaces before a line were never counted.
        longer.append((keys, np.where(is_known, c.shares[n - 1][at], 1e-9)))
        needed = np.unique(keys >> BITS)
    return kept + longer[::-1]


def share_of(kept, backoffs, n: int, keys: np.ndarray) -> np.ndarray:
    """The probability that the model gives the last of n symbols."""
    result = np.ones(len(keys))
    left = np.arange(len(keys))
    for m in range(n, 0, -1):
        at, is_there = find(kept[m - 1][0], keys)
        result[left[is_there]] *= kept[m - 1][1][at[is_there]]
        left, keys = left[~is_there], keys[~is_there]
        if m == 1 or not len(keys):
            break
        at, is_there = find(kept[m - 2][0], keys >> BITS)
        result[left] *= np.where(is_there, backoffs[m - 2][at], 1.0)
        keys = keys & Counts.mask(m - 1)
    return result


def weigh_backoffs(kept) -> list[np.ndarray]:
    """By how much to scale the shorter string's probabilities, so that all add up to 1."""
    backoffs: list[np.ndarray] = []
    for n in range(1, len(kept)):
        keys, _ = kept[n - 1]
        longer, shares = kept[n]
        backoffs.append(np.ones(len(keys)))
        below = share_of(kept, backoffs, n, longer & Counts.mask(n))
        at, _ = find(keys, longer >> BITS)
        used = np.bincount(at, shares, len(keys))
        same = np.bincount(at, below, len(keys))
        backoffs[-1] = np.maximum(1 - used, WORST) / np.maximum(1 - same, WORST)
    return backoffs


def costs(shares: np.ndarray, least: int, most: int) -> np.ndarray:
    return np.clip(np.floor(-np.log(shares) * UNIT + 0.5), least, most).astype(np.int64)


def write(path: Path, symbols: dict[str, int], kept, backoffs):
    order = len(kept)
    sharing = Counter(symbols.values())
    parts = []
    for char, symbol in symbols.items():
        extra = int(costs(np.array([1 / sharing[symbol]]), 0, MOST_COST)[0])
        parts.append(struct.pack("<2I", ord(char), symbol | extra << 8))
    for n, (keys, shares) in enumerate(kept, 1):
        parts.append((keys & Counts.mask(1)).astype(np.uint8).tobytes())
        parts.append(costs(shares, 0, MOST_COST).astype(np.uint8).tobytes())
        if n < order:
            at, _ = find(keys, kept[n][0] >> BITS)
            children = np.bincount(at, minlength=len(keys))
            assert children.max() <= 255
            stored = costs(backoffs[n - 1], -NO_BACKOFF, 127) + NO_BACKOFF
            parts.append(stored.astype(np.uint8).tobytes())
            parts.append(children.astype(np.uint8).tobytes())
    body = b"".join(parts)
    sizes = [len(keys) for keys, _ in kept] + [0] * (8 - order)
    head = struct.pack("<8s4I8I", MAGIC, order, zlib.crc32(body), len(symbols), 0, *sizes)
    path.write_bytes(head.ljust(64, b"\0") + body)


def bits_per_character(text: str, path: Path) -> float:
    from netra.language import Language

    language = Language(path)
    total = count = 0
    for line in text.splitlines():
        state = language.start()
        for char in line:
            symbol, extra = language.symbol(char)
            cost, state = language.after(state, symbol)
            total += cost + extra
        count += len(line)
    return total / UNIT / np.log(2) / count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--order", type=int, default=6)
    p.add_argument("--nodes", type=int, default=300_000)
    p.add_argument("--lines", type=int, default=800_000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--articles", type=int, default=40)
    p.add_argument("--register", type=int, default=30)
    p.add_argument("--languages", action="store_true", help="for the reader of all languages")
    p.add_argument("--hindi", action="store_true", help="for the reader of Hindi")
    a = p.parse_args()
    more = {k: n for k, n in (("articles", a.articles), ("register", a.register)) if n}
    start = time.time()
    languages = "hindi" if a.hindi else a.languages
    jobs = [("train", part, a.lines // 16, more, languages) for part in range(16)]
    with ProcessPoolExecutor(a.workers) as pool:
        text = "\n".join(pool.map(make_texts, jobs))
    print(f"{len(text) / 1e6:.1f} M characters, {time.time() - start:.0f} s", flush=True)
    symbols = choose_symbols(text, devanagari.CHARSET if a.hindi else CHARSET if a.languages else ENGLISH)
    counts = Counts(text, symbols, a.order)
    kept = choose_nodes(counts, a.nodes, max(symbols.values()) + 1)
    write(a.out, symbols, kept, weigh_backoffs(kept))
    print(f"{a.out}: {a.out.stat().st_size / 1e6:.2f} MB, nodes of each length:",
          *(len(keys) for keys, _ in kept), flush=True)
    bits = bits_per_character("\n".join(make_texts(("test", part, 80, more, languages)) for part in range(5)), a.out)
    print(f"{bits:.3f} bits a character on unseen texts, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
