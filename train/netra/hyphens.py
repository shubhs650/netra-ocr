# SPDX-License-Identifier: Apache-2.0
"""Finds the words that a line's end splits, and whether their hyphen stays. The plain version of
`src/hyphens.rs`, which gives the same results.

"repre-" and "sentatives" are one word without the hyphen, "long-" and "term" keep it, and in
"pre- and post-war" nothing is split. What the language model expects tells them apart.
docs/PIPELINE.md explains the rule.
"""

from dataclasses import dataclass

from .heads import BODY
from .language import Language

# A hyphen goes if 4 * cost with it + 2 * cost with a space - 5 * cost without either is above
# this, in sixteenths. `train/test_hyphens.py` measures how often that is right.
LEAST_GAIN = 256
CONTEXT = 8  # characters of the line before that the language model sees
OPEN, CLOSED = "([", ")]°"  # signs beside a hyphen that joins, as in names of chemicals
# After "pre-", as in "pre- and post-war", in any language and in single ones.
NOT_SPLIT = ("and", "or", "to")
NOT_SPLIT_IN = {
    "de": ("und", "oder", "bzw.", "sowie"),
    "nl": ("en", "of"),
    "da": ("og", "eller"),
    "no": ("og", "eller"),
    "sv": ("och", "eller"),
    "is": ("og", "eða"),
    "fi": ("ja", "tai", "sekä"),
    "et": ("ja", "või", "ning"),
    "hu": ("és", "vagy"),
}


@dataclass
class Joint:
    line: int  # the number of the line whose first word goes on with the last one of this line
    keeps_hyphen: bool


@dataclass
class Split:
    """What is needed of a line: its box, upright, and what it says."""

    x0: float
    x1: float
    y: float
    height: float
    text: str
    block: int
    kind: str = BODY


def cost(language: Language, state: list[int], text: str) -> int:
    total = 0
    for char in text:
        symbol, own = language.symbol(char)
        more, state = language.after(state, symbol)
        total += more + own
    return total


def gain(first: str, second: str, language: Language) -> int:
    """How much better two halves are as one word than as two. The first one comes with what is
    before it, and the second one with the character after it."""
    state = language.start()
    for char in first[-CONTEXT:]:
        _, state = language.after(state, language.symbol(char)[0])
    without, hyphen, space = (cost(language, state, sign + second) for sign in ("", "-", " "))
    return 4 * hyphen + 2 * space - 5 * without


def drops_hyphen(first: str, second: str, language: Language | None) -> bool:
    return language is None or gain(first, second, language) > LEAST_GAIN


def joins(one: str, two: str, is_same_block: bool, language: Language | None, name: str = "") -> bool | None:
    """Whether a line that ends in a hyphen and the next one share a word: None if they don't, and
    otherwise whether its hyphen stays."""
    if len(one) < 2 or not (one[-2].isalnum() or one[-2] in CLOSED):
        return None
    if not (two[0].isalnum() or two[0] in OPEN):
        return None
    first = one[:-1]
    last_word, next_word = one.split(" ")[-1], two.split(" ")[0]
    if next_word in NOT_SPLIT or next_word in NOT_SPLIT_IN.get(name, ()) or "://" in next_word:
        return None
    letters = 0
    while letters < len(two) and two[letters].isalpha():
        letters += 1
    second = two[: letters + 1] if letters < len(two) else two + " "
    if two[0].islower():
        if not one[-2].isalpha() or "://" in last_word or "www." in last_word or "@" in last_word:
            return True
        return not drops_hyphen(first, second, language)
    # Numbers with dashes under each other are often marks on an axis.
    if not is_same_block or " " not in one:
        return None
    # "COVID-" and "19", "Smith-" and "Jones", but "REPRE-" and "SENTATIVES".
    is_capital = letters > 1 and two[:letters].isupper() and first[-2:].isupper() and first[-1].isalpha()
    if is_capital and not any(char.islower() for char in one):
        return not drops_hyphen(first.lower(), second.lower(), language)
    return True


def find_joints(lines: list[Split], language: Language | None, name: str = "") -> list[Joint | None]:
    """For each line of a page the one that has the other half of its last word. `name` is the
    language that the page is in, if that is known."""
    joints: list[Joint | None] = [None] * len(lines)
    taken = set()
    for i, one in enumerate(lines):
        if one.kind != BODY or not one.text.endswith("-"):
            continue
        # The next line of its block that is below it, or the first one of the next block.
        after = [j for j in range(i + 1, len(lines)) if lines[j].kind == BODY]
        below = [
            j
            for j in after
            if lines[j].block == one.block
            and lines[j].y > one.y + 0.5 * one.height
            and lines[j].x0 < one.x1
            and lines[j].x1 > one.x0
        ]
        others = [j for j in after if lines[j].block != one.block]
        found = (below or others)[:1]
        if not found or found[0] in taken or not lines[found[0]].text:
            continue
        keeps = joins(one.text, lines[found[0]].text, bool(below), language, name)
        if keeps is not None:
            joints[i] = Joint(found[0], keeps)
            taken.add(found[0])
    return joints


def body_lines(lines: list[Split], joints: list[Joint | None]) -> list[tuple[int, str]]:
    """The block and the text of each body line, where the first half of a split word gets the
    second one."""
    is_moved = [False] * len(lines)  # whether a line's first word went to the line before
    out = []
    for i, line in enumerate(lines):
        text, at = " ".join(line.text.split(" ")[is_moved[i] :]), i
        if line.kind != BODY or not text:
            continue
        while joints[at] is not None:
            joint = joints[at]
            rest = lines[joint.line].text.split(" ")
            text = (text if joint.keeps_hyphen else text[:-1]) + rest[0]
            is_moved[joint.line] = True
            if len(rest) > 1:
                break
            at = joint.line  # a line of one word may be split again
        out.append((line.block, text))
    return out
