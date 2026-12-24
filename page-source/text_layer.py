# SPDX-License-Identifier: Apache-2.0
"""The text that a PDF's page has besides its picture."""

import ctypes
import math

from pdfium import IMAGE, PdfiumError, Rect

HYPHEN = 2  # PDFium's mark for a hyphen at the end of a line, in place of the line break
LEAST = 16  # characters in a text layer that can stand in for the page's image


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
    # A font with a wrong character map gives letters, but not words.
    if len(letters) > 100:
        vowels = sum(c in "aeiouy" for c in letters) / len(letters)
        if not 0.2 < vowels < 0.6:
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


def character(code):
    return chr(code) if code < 0x110000 and not 0xD800 <= code < 0xE000 else "\ufffd"


def words_of(pdf, page, textpage, width, height):
    """The words with their places, as in `sound_words`, without those outside the page."""
    codes, textpage = textpage.codes, textpage.handle
    sides = l, r, b, t = [ctypes.c_double() for _ in range(4)]
    refs = [ctypes.byref(side) for side in sides]
    get_box, to_device = pdf.text_GetCharBox, pdf.PageToDevice
    x, y = ctypes.c_int(), ctypes.c_int()
    words, chars, box = [], [], None
    block = line = 0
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
                words.append([block, line, left, top, right, bottom, "".join(chars)])
        chars, box = [], None

    def end_line():
        nonlocal line, block, last
        end_word()
        mine = [w for w in words[-512:] if w[1] == line]
        if not mine:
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

    for i, code in enumerate(codes):
        c = character(code)
        if c in "\r\n":
            if c == "\n":
                end_line()
            continue
        if c.isspace():
            end_word()
            continue
        chars.append("-" if code == HYPHEN else c)
        if get_box(textpage, i, *refs):
            if box is None:
                box = [l.value, b.value, r.value, t.value]
            else:
                box = [
                    min(box[0], l.value), min(box[1], b.value),
                    max(box[2], r.value), max(box[3], t.value),
                ]
        if code == HYPHEN:
            end_line()
    end_line()
    return words
