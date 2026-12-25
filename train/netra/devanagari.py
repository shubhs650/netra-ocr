# SPDX-License-Identifier: Apache-2.0
"""How the reader of Hindi and Marathi writes: one class for each shape, from left to right.

Unicode writes Devanagari as it is spoken, and print orders and joins it in other ways: "कि" shows its vowel
first, and the र of "धर्म" is a hook over the म. A reader that goes along the line can't look that far
ahead, so it learns the order and the shapes of print:

- a consonant that joins the next one, or that shows its halant, is one class: क् in "क्या"
- ि comes before the consonants that it is spoken after
- the hook for a leading र् comes after all else but the dots of its syllable
- a consonant with a dot below, as in ड़, is one class
- before य and ह, Marathi has another shape for र्, which Unicode writes as ऱ्: करणाऱ्या isn't कार्या

The classes that Unicode has no single character for are private ones here. `shown` turns text into what the
reader gives, and `spelled` back. `src/devanagari.rs` does the latter in the engine."""

import re
import unicodedata

import numpy as np

from .charset import ENGLISH, short_leaders, to_charset

CONSONANTS = "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळ"
DOTTED = "".join(map(chr, range(0x958, 0x960)))  # क़ to य़, each one character here
VOWELS = "अआइईउऊऋऍएऐऑओऔ"
SIGNS = "ािीुूृॅेैॉोौ"
DOTS = "ँंः"
OTHERS = "ऽॐ।॥॰०१२३४५६७८९₹"
HALANT, NUKTA, SHORT_I, RA = "्", "़", "ि", "र"
FULL = CONSONANTS + DOTTED
LASH = "ऱ"  # only with a halant
JOINED = {c: chr(0xE900 + i) for i, c in enumerate(FULL)} | {LASH: "\ue941"}  # those with a halant
HOOK = "\ue940"
LANGUAGES = {"hi": "hindi", "mr": "marathi"}
SINGLE = {unicodedata.normalize("NFD", c): c for c in DOTTED}
MARATHI = "ॲ" + JOINED[LASH]
LETTERS = VOWELS + FULL + "".join(JOINED[c] for c in FULL) + SIGNS + DOTS + HOOK + OTHERS + MARATHI
CHARSET = ENGLISH + LETTERS
RAW = "".join(c for c in LETTERS if c not in DOTTED and not 0xE000 <= ord(c) < 0xF900) + LASH + HALANT + NUKTA  # as fonts have them
CLASS = {c: i + 1 for i, c in enumerate(CHARSET)}
TOP, BOTTOM = 1.39, 0.33  # how far the line finder's boxes reach from the baseline, in heights of the headline
_BACK = {v: k for k, v in JOINED.items()}

# What people type for the same shape, as it should be written.
_TYPED = {
    "अा": "आ", "अो": "ओ", "अौ": "औ", "अॉ": "ऑ", "आॅ": "ऑ", "आे": "ओ", "आै": "औ", "एे": "ऐ", "अॅ": "ॲ",
    "ाे": "ो", "ाै": "ौ", "ाॅ": "ॉ", "ेा": "ो", "ैा": "ौ", "ॅा": "ॉ", "ॊ": "ो", "ॆ": "े", "ऎ": "ए", "ऒ": "ओ", "ॅं": "ँ",
    "ॄ": "ृ", "ॠ": "ऋ", "ऩ": "न", "ऴ": "ळ", "\u200c": "", "\u200d": "", "\ufeff": "",
}
_TYPED_ANY = re.compile("|".join(sorted(_TYPED, key=len, reverse=True)))
_TWICE = re.compile(f"([{SIGNS}{DOTS}{HALANT}])\\1+")  # some PDFs have the signs of a syllable twice
_LASH = re.compile(f"{RA}{HALANT}\u200d(?=[यह])|{RA}\u200d{HALANT}|{LASH}{HALANT}")
_CONSONANT, _JOINING = f"[{FULL}]", f"[{FULL}{LASH}]"
SYLLABLE = re.compile(f"((?:{_JOINING}{HALANT})*)({_CONSONANT})(?!{HALANT})([{SIGNS}]*)([{DOTS}]*)")
ENDS = re.compile(f"({_JOINING}){HALANT}")
IS_SHOWN = re.compile(f"[{re.escape(CHARSET)}]*")


def cleaned(text: str) -> str:
    """Hindi or Marathi as Unicode wants it, with a dotted consonant as one character."""
    text = unicodedata.normalize("NFC", text)  # which splits the dotted ones
    text = re.sub(f"[{CONSONANTS}]{NUKTA}", lambda m: SINGLE.get(m[0], m[0][0]), text)
    text = _LASH.sub("\ue941", text).replace(LASH, RA).replace("\ue941", LASH + HALANT)
    before = None
    while before != text:
        before, text = text, _TYPED_ANY.sub(lambda m: _TYPED[m[0]], text)
    return _TWICE.sub(r"\1", text)


_VISARGA = re.compile(r"(?<=[\u0900-\u097f]):(?=[\u0900-\u097f])|(?:(?<=[\u0900-\u097f]त)|(?<=अत)|(?<=पुन)|(?<=प्राय)|(?<=\bछ)):")


def with_visarga(text: str) -> str:
    """People type a colon for the two dots of "अतः" and "दुःख", which look the same."""
    return _VISARGA.sub("ः", text)


def _syllable(found) -> str:
    joined, last, signs, dots = found.groups()
    hook = ""
    if joined.startswith(RA + HALANT):
        joined, hook = joined[2:], HOOK
    first = SHORT_I if SHORT_I in signs else ""
    shapes = "".join(JOINED[c] for c in joined[::2])
    return first + shapes + last + signs.replace(SHORT_I, "") + hook + dots


def shown(text: str) -> str:
    """The text as the reader gives it. What it doesn't know stays as it is."""
    text = SYLLABLE.sub(_syllable, cleaned(to_charset(text)))
    return ENDS.sub(lambda m: JOINED[m[1]], text)


# Words that say what a line is, and what they are in English.
NAMES = {"चित्र": "figure", "आकृति": "figure", "आकृती": "figure", "तालिका": "table", "सारणी": "table", "तक्ता": "table", "पृष्ठ": "page"}
NAME = re.compile(rf"(?<![^ ])({'|'.join(NAMES)})(?![\u0900-\u0963\u0971-\u097f])")
WORD = re.compile("[\u0900-\u0963\u0971-\u097f]+")
PLAIN = {c: "क" for c in range(0x900, 0x980) if not 0x964 <= c <= 0x970} | {0x964: ".", 0x965: "."} | {0x966 + i: str(i) for i in range(10)}


def plain(text: str) -> str:
    """The text for what only knows English: with a dot at the end of a sentence, our digits, and any letter for a
    letter or a sign. It tells headings, lists, tables and the numbers of pages from the rest."""
    return NAME.sub(lambda m: NAMES[m[1]], text).translate(PLAIN)


def closed_up(text: str) -> str:
    """Some print has a gap before the stroke that ends a sentence, and people type a space there or don't."""
    return re.sub(r"(?<=\S) +(?=[।॥])", "", text)


def encode(text: str) -> list[int]:
    return [CLASS[c] for c in shown(short_leaders(closed_up(text)))]


def fewest_steps(given: str) -> int:
    """CTC needs a step for each class, and a blank between two that are the same."""
    return len(given) + sum(a == b for a, b in zip(given, given[1:]))


def is_known(text: str) -> bool:
    """Whether the reader has a class for each shape. A sign without its consonant is a typing mistake."""
    given = shown(text)
    return bool(IS_SHOWN.fullmatch(given)) and spelled(given) == unicodedata.normalize("NFC", cleaned(to_charset(text)))


def places(given: str) -> list[int]:
    """The order in which Unicode writes what the reader gave. Doubtful words may have a hook or a ि
    without a consonant."""
    out, i, n = [], 0, len(given)
    while i < n:
        start = i
        first = given[i] == SHORT_I
        i += first
        a = i
        while i < n and given[i] in _BACK:
            i += 1
        if i == n or given[i] not in FULL:  # no syllable, or a word that ends in a halant
            out += [*range(a, i)] + [start] * first
            if i == a and not first:
                out.append(i)
                i += 1
            continue
        i += 1
        b = i
        while i < n and given[i] in SIGNS and given[i] != SHORT_I:
            i += 1
        hook = i < n and given[i] == HOOK
        out += [i] * hook + [*range(a, b)] + [start] * first + [*range(b, i)]
        i += hook
    return out


def spelling(c: str) -> str:
    """What one class stands for."""
    if c in _BACK:
        return unicodedata.normalize("NFC", _BACK[c]) + HALANT
    return RA + HALANT if c == HOOK else unicodedata.normalize("NFC", c)


def spelled(given: str) -> str:
    """What the reader gave, in Unicode's order."""
    return "".join(spelling(given[i]) for i in places(given))


HEADLINE = range(5, 15)  # rows of a line's crop that the headline can be in
FOOT = 28
LONG = 20  # columns; no letter of another script has a stroke as long as this
SPACED = 13  # with space between the letters, the headline has gaps; few letters of other scripts are so wide
HEADED = 4  # of ten columns with ink are below such strokes
SHORTEST = 50  # columns with ink; many marks in drawings look like one letter
# Where the letters hang, a row changes so often between ink and paper in 32 columns.
HANGING, FEWEST_CHANGES, MOST_CHANGES = range(9, 15), 4, 11
INKED = 0.35


def has_headline(crop: np.ndarray, least: int) -> bool:
    """Whether a line hangs from a headline whose parts have so many columns, as words in Devanagari do. In drawings,
    other marks do so at times, but few have as many strokes side by side."""
    inked = crop >= INKED
    count = int(inked[HEADLINE.start : FOOT].any(0).sum())
    longest, changes = 0, 0
    for y in HEADLINE:
        row = inked[y] | inked[y + 1]
        edges = np.flatnonzero(np.diff(np.concatenate([[False], row, [False]])))
        runs = [run for run in zip(edges[::2], edges[1::2]) if run[1] - run[0] >= least]
        total = int(sum(end - start for start, end in runs))
        if total > longest:
            longest = total
            hanging = inked[y + HANGING.start : y + HANGING.stop]
            changes = int(sum((hanging[:, start + 1 : end] != hanging[:, start : end - 1]).sum() for start, end in runs))
    area = longest * len(HANGING)
    has_letters = FEWEST_CHANGES * area <= 32 * changes <= MOST_CHANGES * area
    return count >= SHORTEST and 10 * longest >= HEADED * count and has_letters


# Frequent words of Hindi and of Marathi that the other language doesn't have, or rarely, and how many words of
# Marathi end. No word of Hindi has a ळ.
HINDI_WORDS = frozenset(
    "है हैं के में से और को कि भी यह वह पर नहीं था थे थी ने इस उस का की वे हम मैं एक ही तो कर कुछ कोई हो".split()
)
MARATHI_WORDS = frozenset(
    "आहे आहेत आणि मी मला त्या ती असे अशी अशा नाही होते होता होती काय पण आपण म्हणजे व हे हा हें तर नाहीं असें तें "
    "केला केली केले झाला झाली झाले".split()
)
MARATHI_ENDS = ("च्या", "ून", "चे", "ची", "चा", "ांना", "ामध्ये", "ांनी", "ात", "तील", "णे", "ला")


def language_of(text: str) -> str:
    """Which of its languages a text in Devanagari is in."""
    hindi = marathi = 0
    for word in WORD.findall(text):
        has_end = any(word.endswith(end) and len(word) > len(end) + 1 for end in MARATHI_ENDS)
        hindi += word in HINDI_WORDS
        marathi += word in MARATHI_WORDS or "ळ" in word or has_end
    return "mr" if marathi > hindi else "hi"


def is_devanagari(c: str) -> bool:
    return "\u0900" <= c < "\u0980"


def is_in_word(c: str) -> bool:
    """Whether it is a letter or a sign on one."""
    return is_devanagari(c) and not "\u0964" <= c <= "\u0970"


assert len(set(CHARSET)) == len(CHARSET)
