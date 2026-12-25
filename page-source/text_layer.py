# SPDX-License-Identifier: Apache-2.0
"""The text that a PDF's page has besides its picture."""

import ctypes
import itertools
import math
import re

from pdfium import IMAGE, PdfiumError, Rect

HYPHEN = 2  # PDFium's mark for a hyphen at the end of a line, in place of the line break
LEAST = 16  # characters in a text layer that can stand in for the page's image
PLAIN = "0123456789+-\u2212\u2013"
RAISED = dict(zip(PLAIN, "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁻"))
LOWERED = dict(zip(PLAIN[:10], "₀₁₂₃₄₅₆₇₈₉"))
# The Windows package has no `unicodedata`, which could take off the accents.
VOWELS = frozenset(
    "aeiouyæøœıàáâãäåèéêëìíîïòóôõöùúûüýÿāăąēĕėęěĩīĭįōŏőũūŭůűųŷơưǎǐǒǔǖǘǚǜǟǡǣǫǭǻǽǿȁȃȅȇȉȋȍȏȕȗȧȩȫȭȯȱȳ"
)

# Words in Devanagari, and what can't be in them: a sign without a letter, and a syllable with a short i as a
# word of its own. Many fonts give wrong characters for some shapes, or PDFium sees spaces after their signs.
HINDI = re.compile("[\u0900-\u0963\u0971-\u097f]+")
WRONG = re.compile(
    "(?<![\u0904-\u0939\u0958-\u0961\u0972-\u097f\u093c])[\u093c\u093e-\u094d]"
    "|(?<![\u0900-\u097f])[\u0916-\u0939]\u093f(?![\u0900-\u097f])"
)
MOST_WRONG = 0.02  # of the words
# If one of the commonest letters and signs is rarer than this among so many, a font calls it by another one.
COMMON, RARE, ENOUGH = "\u093e\u093f\u0947\u0915\u0924\u0928\u0930\u0938", 0.008, 300
SIGNS = "\u0901-\u0903\u093c\u093e-\u094d"
# Spaces before a sign, and a sign that comes twice, are in many PDFs. Neither can be meant.
EXCESS = re.compile(f"[ \xa0]+(?=[{SIGNS}])|([{SIGNS}])(?=\\1)")
# InDesign has fonts that say the letter after half a letter twice. Some words are like that by right.
TWICE = re.compile("(?<=\u094d)([\u0915-\u0939])(?=\\1)")
RIGHT = re.compile(
    "ध्ययन|प्रत्यय|व्यय|(?:विश्व|सर्व)व(?=[ि्])|(?:र्ववर्त|र्ववत|थर्ववे|र्ववै)|(?<!व)क्तता|प्तता|यत्तता|र्तता|न्तत[ःि]|र्रर"
)
MOST_TWICE = 0.01  # of the words
# Fonts like Kruti Dev print Devanagari for Latin letters. These are the commonest words of Hindi then.
OLD_WORDS = frozenset(("ds", "esa", "dh", "gS", "dk", "vkSj", "ls", "dks", "gSA", "gSa", "Hkh", "fd"))
MOST_OLD = 0.03


def sound_words(pdf, page, width, height):
    """The words of a sound text layer, or None: (block, line, left, top, right, bottom, text).
    The boxes are for a page of this size in pixels."""
    textpage = TextPage(pdf, page)
    turns, rotation = textpage.quarter_turns(), pdf.page_GetRotation(page)
    try:
        if turns:
            # PDFium puts only upright lines in their order, so it gets an upright page.
            textpage.close()
            pdf.page_SetRotation(page, (rotation - turns) % 4)
            textpage = TextPage(pdf, page)
        if not is_sound(pdf, page, textpage.codes):
            return None
        sides = (height, width) if turns % 2 else (width, height)
        words = words_of(pdf, page, textpage, *sides)
    finally:
        textpage.close()
        if turns:
            pdf.page_SetRotation(page, rotation)
    if sum(len(word[-1]) for word in words) < LEAST:
        return None
    if turns:
        for word in words:
            word[2:6] = turned_box(word[2:6], turns, width, height)
    return words


class TextPage:
    def __init__(self, pdf, page):
        self.pdf, self.page = pdf, page
        self.handle = pdf.text_LoadPage(page)
        if not self.handle:
            raise PdfiumError("PDFium can't load the page's text")
        get = pdf.text_GetUnicode
        self.codes = [get(self.handle, i) for i in range(pdf.text_CountChars(self.handle))]

    def close(self):
        if self.handle:
            self.pdf.text_ClosePage(self.handle)
        self.handle = None

    def size_and_base(self, i):
        """The height of a character's font and the end of the line that it stands on, in points along
        the way that the text of an upright page goes down."""
        rect, x, y = Rect(), ctypes.c_double(), ctypes.c_double()
        if not self.pdf.text_GetLooseCharBox(self.handle, i, rect):
            return None
        if not self.pdf.text_GetCharOrigin(self.handle, i, x, y):
            return None
        turn = self.pdf.page_GetRotation(self.page) % 4
        down = (-y.value, x.value, y.value, -x.value)[turn]
        size = abs(rect.right - rect.left if turn % 2 else rect.top - rect.bottom)
        return (size, down) if size > 0 else None

    def quarter_turns(self):
        """How far most of the text is turned clockwise on the page as it is shown, from 0 to 3."""
        counts = [0] * 4
        for i in range(0, len(self.codes), len(self.codes) // 32 + 1):
            if character(self.codes[i]).isalnum():
                angle = self.pdf.text_GetCharAngle(self.handle, i)
                counts[round(angle / (math.pi / 2)) % 4] += 1
        return (counts.index(max(counts)) + self.pdf.page_GetRotation(self.page)) % 4


def turned_box(box, turns, width, height):
    """A box from an upright page, on the page as it is shown, which has this size and the text
    turned clockwise."""
    left, top, right, bottom = box
    if turns == 1:
        return width - bottom, left, width - top, right
    if turns == 2:
        return width - right, height - bottom, width - left, height - top
    return top, height - right, bottom, height - left


def is_sound(pdf, page, codes):
    """Whether the text layer can stand in for reading the page's image."""
    shown = [c for c in map(character, filter(None, codes)) if not c.isspace()]
    if len(shown) < LEAST:
        return False
    is_bad = lambda c: c == "\ufffd" or "\ue000" <= c <= "\uf8ff" or (c < " " and c != "\x02")
    if sum(map(is_bad, shown)) > 0.01 * len(shown):
        return False
    letters = [c.lower() for c in shown if c.isalpha()]
    digits = sum(c.isdigit() for c in shown)
    if len(letters) + digits < 0.4 * len(shown):
        return False
    text = "".join(map(character, filter(None, codes)))
    if not are_words(letters) or not is_hindi_sound(text):
        return False
    # Text over a scan comes from some other OCR engine, or is only a stamp.
    box = Rect()
    pdf.GetPageBoundingBox(page, box)
    area = max((box.right - box.left) * (box.top - box.bottom), 1e-6)
    covered = 0.0
    sides = l, b, r, t = [ctypes.c_float() for _ in range(4)]
    for kind, item in pdf.objects(page):
        if kind != IMAGE or not pdf.pageobj_GetBounds(item, *sides):
            continue
        wide = min(r.value, box.right) - max(l.value, box.left)
        covered += max(0, wide) * max(0, min(t.value, box.top) - max(b.value, box.bottom))
    return covered < 0.5 * area


def are_words(letters):
    """Whether small letters can be those of words. A font with a wrong character map gives others. Scripts
    other than Latin may have fewer vowels, and nothing here can read them from the image."""
    latin = [c for c in letters if c < "\u0250"]
    if len(latin) <= 100:
        return True
    # Vietnamese has a mark on every third letter. More of them stand for another script.
    if sum(c > "\x7f" for c in latin) > 0.5 * len(latin):
        return False
    vowels = sum(c in VOWELS for c in latin)
    return 0.2 < vowels / len(latin) < 0.6


def excess_of(text):
    """The places of characters in Devanagari that are there without need, and of the spaces before signs."""
    found = {i for part in EXCESS.finditer(text) for i in range(*part.span())}
    right = {i for part in RIGHT.finditer(text) for i in range(*part.span())}
    twice = {part.start() for part in TWICE.finditer(text)} - right
    if len(twice) > MOST_TWICE * len(HINDI.findall(text)):
        found |= twice
    return found


def is_hindi_sound(text):
    """Whether the words in Devanagari can be right, if there are any, and those in Latin letters aren't Hindi
    in an old font."""
    excess = excess_of(text)
    text = "".join(c for i, c in enumerate(text) if i not in excess)
    words = HINDI.findall(text)
    if len(words) > 10 and len(WRONG.findall(text)) > MOST_WRONG * len(words):
        return False
    letters = "".join(words)
    if len(letters) >= ENOUGH and any(letters.count(c) < RARE * len(letters) for c in COMMON):
        return False
    words = text.split()
    old = sum(word in OLD_WORDS for word in words)
    return old < 3 or old < MOST_OLD * len(words)


def character(code):
    return chr(code) if code < 0x110000 and not 0xD800 <= code < 0xE000 else "\ufffd"


def raised(c, place, normal):
    """A small digit or sign as the raised or lowered one that it is beside a normal character, or None."""
    size, down = place
    rise = (normal[1] - down) / normal[0]
    if size >= 0.85 * normal[0]:
        return None
    # In 90 papers, raised digits are 0.2 to 0.5 higher, and lowered ones 0.15 to 0.25 lower.
    return (RAISED if 0.15 < rise < 0.6 else LOWERED if 0.08 < -rise < 0.4 else {}).get(c)


def texts_of(textpage, words):
    """The texts of a line's words, given as the numbers of their characters. Small digits that stand
    higher or lower than the text beside them become raised or lowered ones: 10² isn't 102."""
    codes = textpage.codes
    texts = [["-" if codes[i] == HYPHEN else character(codes[i]) for i in word] for word in words]
    if any(c in LOWERED for text in texts for c in text):
        # What stands before the first normal character of a word is compared with the line's letters.
        letters = [i for word, text in zip(words, texts) for i, c in zip(word, text) if c.isalpha()]
        some = letters[:: len(letters) // 9 + 1]
        places = sorted(filter(None, map(textpage.size_and_base, some)))
        usual = places[len(places) // 2] if places else None
        for word, text in zip(words, texts):
            if any(c in LOWERED for c in text):
                normal = usual
                for at, i in enumerate(word):
                    place = textpage.size_and_base(i)
                    if place and normal and place[0] < 0.85 * normal[0]:
                        text[at] = raised(text[at], place, normal) or text[at]
                    else:
                        normal = place or normal
    return ["".join(text) for text in texts]


def words_of(pdf, page, textpage, width, height):
    """The words with their places, as in `sound_words`, without those outside the page."""
    codes, layer, textpage = textpage.codes, textpage, textpage.handle
    sides = l, r, b, t = [ctypes.c_double() for _ in range(4)]
    refs = [ctypes.byref(side) for side in sides]
    get_box, to_device = pdf.text_GetCharBox, pdf.PageToDevice
    x, y = ctypes.c_int(), ctypes.c_int()
    words, chars, box = [], [], None
    block = line = start = 0
    last = None  # the pixel box of the line before

    def to_pixels(px, py):
        to_device(page, 0, 0, width, height, 0, px, py, x, y)
        return x.value, y.value

    def end_word():
        nonlocal chars, box
        if chars and box:
            (x0, y0), (x1, y1) = to_pixels(box[0], box[3]), to_pixels(box[2], box[1])
            left, right = max(min(x0, x1), 0), min(max(x0, x1), width)
            top, bottom = max(min(y0, y1), 0), min(max(y0, y1), height)
            if left <= right and top <= bottom:
                words.append([block, line, left, top, right, bottom, chars])
                if len(words) > start + 1 and goes_on(*words[-2:]):
                    join_last(len(words) - 1)
        chars, box = [], None

    def goes_on(one, two):
        """Whether a word is the raised or lowered end of the one before. PDFium puts some of them apart,
        or even into a line of their own."""
        tall = one[5] - one[3]
        c = character(codes[two[-1][0]])
        if c not in RAISED or not -0.5 * tall < two[2] - one[4] < 0.15 * tall:
            return False
        places = [layer.size_and_base(i) for i in (two[-1][0], one[-1][-1])]
        return all(places) and raised(c, *places) is not None

    def join_last(at):
        one, two = words[at - 1], words.pop(at)
        one[2:4] = map(min, one[2:4], two[2:4])
        one[4:6] = map(max, one[4:6], two[4:6])
        one[-1] += two[-1]

    def end_line():
        nonlocal line, block, last, start
        end_word()
        mine = words[start:]
        if not mine:
            return
        if start and goes_on(words[start - 1], mine[0]):
            for w in mine:
                w[:2] = words[start - 1][:2]
            join_last(start)
            start = len(words)
            return
        here = (min(w[2] for w in mine), min(w[3] for w in mine), max(w[5] for w in mine))
        if last is not None:
            tall = max(here[2] - here[1], 1)
            if here[1] - last[2] > 0.8 * tall or here[1] < last[1] - 0.5 * tall:
                block += 1
                for w in mine:
                    w[0] = block
        last = here
        line += 1
        start = len(words)

    text = "".join(map(character, codes))
    excess = excess_of(text)
    for i, c in enumerate(text):
        if i in excess:
            continue
        if c in "\r\n":
            if c == "\n":
                end_line()
            continue
        if c.isspace():
            end_word()
            continue
        chars.append(i)
        if get_box(textpage, i, *refs):
            if box is None:
                box = [l.value, b.value, r.value, t.value]
            else:
                box = [
                    min(box[0], l.value), min(box[1], b.value),
                    max(box[2], r.value), max(box[3], t.value),
                ]
        if codes[i] == HYPHEN:
            end_line()
    end_line()
    for _, own in itertools.groupby(words, key=lambda word: word[1]):
        own = list(own)
        for word, text in zip(own, texts_of(layer, [word[-1] for word in own])):
            word[-1] = text
    return words
