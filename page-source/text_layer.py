# SPDX-License-Identifier: Apache-2.0
"""The text that a PDF's page has besides its picture."""

import ctypes

from pdfium import IMAGE, Rect

HYPHEN = 2  # PDFium's mark for a hyphen at the end of a line, in place of the line break


def codes_of(pdf, textpage):
    get = pdf.text_GetUnicode
    return [get(textpage, i) for i in range(pdf.text_CountChars(textpage))]


def is_sound(pdf, page, codes):
    """Whether the text layer can stand in for reading the page's image."""
    shown = [c for c in map(character, filter(None, codes)) if not c.isspace()]
    if len(shown) < 16:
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


def words_of(pdf, page, textpage, codes, width, height):
    """The words of the text layer: (block, line, left, top, right, bottom, text), in pixels."""
    sides = l, r, b, t = [ctypes.c_double() for _ in range(4)]
    refs = [ctypes.byref(side) for side in sides]
    get_box, to_device = pdf.text_GetCharBox, pdf.PageToDevice
    x, y = ctypes.c_int(), ctypes.c_int()
    words, chars, box = [], [], None
    block = line = 0
    last = None  # the pixel box of the line before

    def to_pixels(px, py):
        to_device(page, 0, 0, width, height, 0, px, py, x, y)
        return min(max(x.value, 0), width), min(max(y.value, 0), height)

    def end_word():
        nonlocal chars, box
        if chars and box:
            (x0, y0), (x1, y1) = to_pixels(box[0], box[3]), to_pixels(box[2], box[1])
            bounds = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            words.append([block, line, *bounds, "".join(chars)])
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
