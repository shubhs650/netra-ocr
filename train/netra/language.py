# SPDX-License-Identifier: Apache-2.0
"""A small language model of characters, and the reading of a line with its help.

This is the plain version. `src/language.rs` and `src/beam.rs` do the same in the engine, and all
scores are integers, so both give the same text. docs/LANGUAGE.md explains the file.
"""

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"NETRALM1"
UNIT = 16  # costs are in sixteenths: 16 is a factor of e
MOST_COST = 255
NO_BACKOFF = 128  # backoffs are stored with this added
NONE = -1


class Language:
    """Knows how likely a character is after the ones before it.

    Nodes are strings of up to `order` symbols that were worth keeping. A node's children add one
    symbol at its end. If a string has no node, the string without its first symbol counts, plus
    the cost of leaving that symbol out (the backoff)."""

    def __init__(self, path: str | Path):
        data = Path(path).read_bytes()
        magic, self.order, crc, count, _ = struct.unpack_from("<8s4I", data)
        if magic != MAGIC or zlib.crc32(data[64:]) != crc:
            raise ValueError(f"{path} is damaged, or not a language model")
        sizes = struct.unpack_from("<8I", data, 24)[: self.order]
        table = np.frombuffer(data, "<u4", 2 * count, 64).reshape(count, 2)
        self.known = {chr(c): (int(s) & 255, int(s) >> 8) for c, s in table}
        at = 64 + 8 * count
        symbols, costs, backoffs, first = [], [], [], []
        end = sizes[0]  # of the nodes so far, and so the first child of the next one
        for n, size in enumerate(sizes, 1):
            parts = 4 if n < self.order else 2
            each = np.frombuffer(data, np.uint8, parts * size, at).reshape(parts, size)
            at += parts * size
            symbols += each[0].tolist()
            costs += each[1].tolist()
            if parts == 4:
                backoffs += (each[2].astype(int) - NO_BACKOFF).tolist()
                first += (end + np.cumsum(each[3]) - each[3]).tolist()
                end += int(each[3].sum())
        self.symbols, self.costs, self.backoffs = symbols, costs, backoffs
        self.first = first + [end]
        self.roots = sizes[0]

    def child(self, node: int, symbol: int) -> int:
        """The node of the string with one more symbol. The first nodes are those of one symbol."""
        if node == NONE or node >= len(self.backoffs):
            return NONE
        for i in range(self.first[node], self.first[node + 1]):
            if self.symbols[i] == symbol:
                return i
        return NONE

    def symbol(self, char: str) -> tuple[int, int]:
        """The symbol that stands for a character, and the cost of picking it among those that
        share the symbol."""
        return self.known.get(char, (0, MOST_COST))

    def start(self) -> list[int]:
        """The state at a line's start, which counts as one after spaces. A state holds the nodes
        of the last 1, 2, .. symbols."""
        state = [NONE] * (self.order - 1)
        for _ in state:
            _, state = self.after(state, self.symbol(" ")[0])
        return state

    def after(self, state: list[int], symbol: int) -> tuple[int, list[int]]:
        """Minus the logarithm of the symbol's probability, in sixteenths, and the next state."""
        found = [symbol] + [self.child(node, symbol) for node in state]
        cost = 0
        for node, child in zip(reversed(state), reversed(found[1:])):
            if child != NONE:
                return cost + self.costs[child], found[:-1]
            if node != NONE:
                cost += self.backoffs[node]
        return cost + self.costs[symbol], found[:-1]


# ---------------------------------------------------------------------------------------------
# Reading a line with the language model's help

STEP = 1024  # scores are in 1/1024
LEAST = -64 * STEP
MARGIN = 5 * STEP  # classes this far below the step's best don't count
KEPT = 16  # texts that are kept at each step, at most
FAR = 5 * STEP  # texts this far below the best one are not kept
WEIGHT = 26  # for each sixteenth of the language model's cost
BONUS = 1434  # for each character, since each one also costs something
IMPOSSIBLE = -(1 << 30)


def whole_scores(scores: np.ndarray) -> np.ndarray:
    """The scores as integers, with 0 for each step's best."""
    below = scores.astype(np.float32) - scores.max(1, keepdims=True).astype(np.float32)
    return np.maximum(np.floor(below * np.float32(STEP) + np.float32(0.5)), LEAST).astype(np.int64)


@dataclass
class Text:
    """One of the texts that a line could have, as its last character and the text before it."""

    before: "Text | None"
    class_: int
    born: int  # the step that first had this text
    state: list[int]

    def classes(self) -> list[int]:
        return [] if self.before is None else self.before.classes() + [self.class_]


def best_text(scores: np.ndarray, charset: str, language: Language) -> Text:
    """The likeliest text. `scores` come from `whole_scores`."""
    symbols = [(0, 0)] + [language.symbol(c) for c in charset]
    space = charset.find(" ") + 1
    # Each kept text, and its best scores with a blank at the end and with its last character.
    kept = [(Text(None, 0, 0, language.start()), 0, IMPOSSIBLE)]
    for t, step in enumerate(scores):
        likely = [int(c) for c in np.flatnonzero(step >= -MARGIN) if c != 0]
        blank = int(step[0])
        texts = [text for text, _, _ in kept]
        blanks = [max(b, c) + blank for _, b, c in kept]
        chars = [c + int(step[text.class_]) if text.class_ in likely and c > IMPOSSIBLE
                 else IMPOSSIBLE for text, _, c in kept]
        # What is below this now won't be kept.
        least = max(map(max, zip(blanks, chars))) - FAR
        for text, after_blank, after_char in kept:
            for class_ in likely:
                # The same character twice needs a blank between.
                is_repeat = class_ == text.class_
                score = after_blank if is_repeat else max(after_blank, after_char)
                is_second_space = class_ == space and text.class_ in (0, space)
                if score == IMPOSSIBLE or is_second_space:
                    continue
                score += int(step[class_]) + BONUS
                if score < least:
                    continue
                symbol, extra = symbols[class_]
                cost, state = language.after(text.state, symbol)
                score -= WEIGHT * (cost + extra)
                if score < least:
                    continue
                least = max(least, score - FAR)
                for i, other in enumerate(texts):
                    if other.before is text and other.class_ == class_:
                        chars[i] = max(chars[i], score)
                        break
                else:
                    texts.append(Text(text, class_, t, state))
                    blanks.append(IMPOSSIBLE)
                    chars.append(score)
        best = [max(pair) for pair in zip(blanks, chars)]
        ranks = sorted(range(len(texts)), key=lambda i: (-best[i], i))[:KEPT]
        kept = [(texts[i], blanks[i], chars[i]) for i in ranks if best[i] >= best[ranks[0]] - FAR]
    return kept[0][0]


def find_steps(scores: np.ndarray, text: Text) -> list[int]:
    """The step of each character: its best one, from when the text first had it until the text
    first had the next one."""
    steps, end = [], len(scores)
    while text.before is not None:
        steps.append(text.born + int(scores[text.born : end, text.class_].argmax()))
        text, end = text.before, text.born
    return steps[::-1]


# ---------------------------------------------------------------------------------------------
# Choosing between texts that two readers and the language model gave

CHOICE_WEIGHT = 16  # for each sixteenth of the language model's cost, and for each reading
CHOICE_BONUS = 819  # for each character and each reading, since each character also costs something


def likelihood(scores: np.ndarray, text: list[int]) -> int:
    """The score of the best path that gives the text. A path takes a class at each step, and its
    repeats and blanks don't count. `scores` come from `whole_scores`."""
    count = len(text) + 1
    # The best paths that have given the first 0, 1, .. characters, and end with a blank or with
    # the last of these.
    after_blank = np.full(count, IMPOSSIBLE)
    after_char = np.full(count, IMPOSSIBLE)
    after_blank[0] = 0
    text = np.array(text, int)
    # The same character twice needs a blank between.
    fresh = np.where(np.diff(text, prepend=0) == 0, IMPOSSIBLE, 0)
    for step in scores:
        new = np.maximum(after_blank[:-1], after_char[:-1] + fresh)
        new = np.maximum(new, after_char[1:]) + step[text]
        after_blank = np.maximum(np.maximum(after_blank, after_char) + step[0], IMPOSSIBLE)
        after_char[1:] = np.maximum(new, IMPOSSIBLE)
    return int(max(after_blank[-1], after_char[-1]))


def choose(
    texts: list[list[int]], readings: list[np.ndarray], charset: str, language: Language
) -> list[tuple[int, int]]:
    """The text that all readings and the language model together find likeliest. Then it takes over
    the parts of the others that make it likelier still. Each of its characters is given as the
    number of its text and its place there."""

    def total(chars: list[tuple[int, int]]) -> int:
        text = [texts[k][i] for k, i in chars]
        total = sum(likelihood(scores, text) for scores in readings)
        state = language.start()
        for class_ in text:
            symbol, extra = language.symbol(charset[class_ - 1])
            cost, state = language.after(state, symbol)
            total += len(readings) * (CHOICE_BONUS - CHOICE_WEIGHT * (cost + extra))
        return total

    first = [k for k, text in enumerate(texts) if text not in texts[:k]]
    rivals = [[(k, i) for i in range(len(texts[k]))] for k in first]
    best = max(rivals, key=total)
    most = total(best)
    for rival in rivals:
        for i, j, k, l in differences([texts[k][i] for k, i in best], [texts[k][i] for k, i in rival]):
            mix = best[:i] + rival[k:l] + best[j:]
            if (sum_ := total(mix)) > most:
                best, most = mix, sum_
    return best


MOST_CELLS = 1 << 18  # texts are not mixed if the lengths of what differs have a larger product


def differences(a: list[int], b: list[int]) -> list[tuple[int, int, int, int]]:
    """The parts a[i:j] and b[k:l] to swap so that as few characters as possible change, from the
    last to the first."""
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    a, b = a[start:], b[start:]
    while a and b and a[-1] == b[-1]:
        a, b = a[:-1], b[:-1]
    if len(a) * len(b) > MOST_CELLS:
        return []
    cells = [[*range(len(b) + 1)]]
    for i, ours in enumerate(a):
        row = [i + 1]
        for j, theirs in enumerate(b):
            row.append(min(row[-1] + 1, cells[i][j + 1] + 1, cells[i][j] + (ours != theirs)))
        cells.append(row)
    found, ends = [], None
    i, j = len(a), len(b)
    while i or j:
        is_pair = i > 0 and j > 0
        if is_pair and a[i - 1] == b[j - 1] and cells[i][j] == cells[i - 1][j - 1]:
            if ends:
                found.append((i, ends[0], j, ends[1]))
            ends = None
            i, j = i - 1, j - 1
            continue
        ends = ends or (i, j)
        if is_pair and cells[i][j] == cells[i - 1][j - 1] + 1:
            i, j = i - 1, j - 1
        elif i and cells[i][j] == cells[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    if ends:
        found.append((0, ends[0], 0, ends[1]))
    return [(start + i, start + j, start + k, start + l) for i, j, k, l in found]
