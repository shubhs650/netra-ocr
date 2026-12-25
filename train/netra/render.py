# SPDX-License-Identifier: Apache-2.0
"""Prints text on an image of ink, and makes single lines to train the reader with."""

import math
import random
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .charset import CLASS, short_leaders, to_charset
from .damage import damage, random_level
from .fastpage import FastPage
from .fonts import CATEGORIES, Font, Fonts
from .page import Line
from .textgen import LOWERED, RAISED, Text

RAISED_BACK = {v: chr(k) if isinstance(k, int) else k for k, v in RAISED.items()}
RAISED_BACK = {(chr(k) if isinstance(k, int) else k): v for k, v in RAISED_BACK.items()}
LOWERED_BACK = {chr(v) if isinstance(v, int) else v: chr(k) for k, v in LOWERED.items()}

FRACTION_PARTS = {"½": "12", "¼": "14", "¾": "34", "⅛": "18", "⅜": "38", "⅝": "58", "⅞": "78"}


@dataclass
class Style:
    font: Font
    size: float  # of the em, in pixels
    engine: int = 0  # 1 uses the font's kerning and ligatures
    tracking: float = 0.0  # pixels between letters
    space: float = 1.0  # width of a space, in the font's
    emphasis: Font | None = None  # some words are in this font
    raise_digits: bool = False  # draw raised digits from plain ones, as typesetters do
    shake: float = 0.0  # how far letters are off their place, in ems, as from a typewriter
    apart: float = 0.0  # ems of space around ; : ! ? and inside quotes, as in old books
    stop: float = 0.0  # more ems of space after a sentence, as in old books and from typewriters
    small: float = 0.78  # size of small capitals, in that of the capitals
    language: str | None = None  # some letters have another shape in some languages
    latin: Font | None = None  # English words are in this font, if the others are in another script

    @property
    def top(self):
        return self.font.top * self.size

    @property
    def height(self):
        return (self.font.top + self.font.bottom) * self.size


def random_style(fonts: Fonts, rng: random.Random, size: float, categories=CATEGORIES) -> Style:
    font = fonts.pick(rng, categories)
    style = Style(font, size, engine=int(rng.random() < 0.6))
    if rng.random() < 0.08:
        style.tracking = rng.uniform(-0.02, 0.12) * size
    if rng.random() < 0.45:
        style.space = rng.uniform(0.7, 1.35) if rng.random() < 0.7 else rng.uniform(1.3, 2.6)
    if rng.random() < 0.12:
        style.emphasis = fonts.sibling(rng, font)
    style.raise_digits = rng.random() < 0.6
    if rng.random() < {"Monospace": 0.45, "Serif": 0.08}.get(font.category, 0.02):
        style.shake = rng.uniform(0.01, 0.045)
    if font.category == "Serif" and rng.random() < 0.12:
        style.apart = rng.uniform(0.06, 0.28)
    style.small = rng.uniform(0.7, 0.86)
    return style


class Pen:
    """Draws lines of text on one image."""

    def __init__(self, fonts: Fonts, rng: random.Random, height: int, width: int):
        self.fonts, self.rng = fonts, rng
        self.image = Image.new("L", (width, height))
        self.draw = ImageDraw.Draw(self.image)

    def _run(self, x, y, text, font, size, style, tone):
        """One word or a part of it. Returns where the next one starts."""
        face = font.at(size, style.engine)
        if style.tracking or style.shake:
            r, off = self.rng, style.shake * size
            for c in text:
                at = (x + r.gauss(0, off), y + r.gauss(0, off)) if off else (x, y)
                shade = int(tone * r.uniform(1 - 8 * style.shake, 1)) if off else tone
                self.draw.text(at, c, font=face, fill=shade, anchor="ls")
                x += face.getlength(c) + style.tracking
            return x
        self.draw.text((x, y), text, font=face, fill=tone, anchor="ls", language=style.language)
        return x + face.getlength(text, language=style.language)

    def word(self, x, y, text, font: Font, style: Style, tone=255):
        size = style.size
        start = 0
        for i, c in enumerate(text):
            if style.apart and len(text) > 1 and (c in ";:!?”’" and i or c in "“‘"):
                # Old books set these marks apart, but nobody writes that as a space.
                gap = style.apart * size
                if i > start:
                    x = self._run(x, y, text[start:i], font, size, style, tone)
                    start = i
                if c in "“‘":
                    x = self._run(x, y, c, font, size, style, tone) + gap if c in font.chars else x
                    start = i + (c in font.chars)
                elif c != "’" or i + 1 == len(text):
                    x += gap
            if style.raise_digits and c in FRACTION_PARTS and font.chars.issuperset("0123456789"):
                if i > start:
                    x = self._run(x, y, text[start:i], font, size, style, tone)
                start = i + 1
                x = self.fraction(x, y, *FRACTION_PARTS[c], font, size, style, tone)
                continue
            raised, lowered = RAISED_BACK.get(c), LOWERED_BACK.get(c)
            small = raised or lowered
            if c in font.chars and not (small and style.raise_digits):
                continue
            if i > start:
                x = self._run(x, y, text[start:i], font, size, style, tone)
            start = i + 1
            if small and small in font.chars:
                up = 0.36 * size if raised else -0.16 * size
                x = self._run(x, y - up, small, font, size * 0.62, style, tone)
            else:  # as word processors do, take the character from another font
                others = self.fonts.having(c)
                other = others[self.rng.randrange(len(others))]
                x = self._run(x, y, c, other, size, style, tone)
        if start < len(text):
            x = self._run(x, y, text[start:], font, size, style, tone)
        return x

    def fraction(self, x, y, over, under, font, size, style, tone):
        """A small fraction with a level bar, as in old type."""
        part = 0.52 * size
        face = font.at(part, style.engine)
        wide = max(face.getlength(over), face.getlength(under))
        x += 0.04 * size
        bar = y - 0.27 * size
        self.draw.text((x + (wide - face.getlength(over)) / 2, bar - 0.07 * size), over, font=face, fill=tone, anchor="ls")
        self.draw.text((x + (wide - face.getlength(under)) / 2, bar + 0.09 * size), under, font=face, fill=tone, anchor="lt")
        self.draw.line((x, bar, x + wide, bar), fill=tone, width=max(1, round(0.04 * size)))
        return x + wide + 0.06 * size

    def small_capitals(self, x, y, word, font, style: Style, tone=255):
        """The word in capitals, with its small letters as small capitals."""
        for c in word:
            shown = c.upper()
            size = style.size * style.small if c.islower() and len(shown) == 1 else style.size
            if shown not in font.chars or len(shown) != 1:
                x = self.word(x, y, shown, font, style, tone)
            else:
                x = self._run(x, y, shown, font, size, style, tone) + 0.02 * style.size
        return x

    def line(self, x, y, text, style: Style, tone=255, gaps=None, capitals=None) -> float:
        """Draws text from x on, with its baseline at y, and returns its end. `capitals` has the
        words, by their place in the line, that are in small capitals."""
        gap = style.font.at(style.size, style.engine).getlength(" ") * style.space + style.tracking
        gap = max(gap, 0.12 * style.size)
        for i, word in enumerate(text.split(" ")):
            if i:
                x += gap if gaps is None else gaps[i - 1]
                if i == 1 and text[0] in "•■□✓–*" and len(text) > 2 and text[1] == " ":
                    x += self.rng.choice((0, self.rng.uniform(0.3, 3.0))) * style.size
            font = style.latin if style.latin and word.isascii() else style.font
            if style.emphasis is not None and self.rng.random() < 0.3:
                font = style.emphasis
            if capitals and i in capitals:
                x = self.small_capitals(x, y, capitals[i], font, style, tone)
            else:
                x = self.word(x, y, word, font, style, tone)
        return x

    def pixels(self) -> np.ndarray:
        return np.asarray(self.image)


def ink_span(ink: np.ndarray):
    """The first and the last column with ink."""
    on = np.flatnonzero(cv2.reduce(ink, 0, cv2.REDUCE_MAX)[0] > 60)
    return (int(on[0]), int(on[-1]) + 1) if on.size else None


MARGIN = 40  # bare paper around a line's strip


class LineMaker:
    """Makes lines for the reader: its input and the text that it should give."""

    def __init__(self, split: str, seed: int, categories=CATEGORIES, text=Text):
        self.rng = random.Random(seed)
        self.fonts = Fonts(split)
        self.text = text(split, self.rng)
        self.categories = categories
        self.short = 0.0  # the share of lines with only a number or the like
        self.rise = 0.0  # rows that the crop is moved up by, for the reader of all languages

    def size(self) -> float:
        """Of the em, at 200 dpi. Most text has 7 to 13 pt."""
        r = self.rng
        points = r.uniform(7, 13) if r.random() < 0.75 else r.uniform(5.5, 7) if r.random() < 0.45 else r.uniform(13, 26)
        return points * 200 / 72

    def length(self) -> int:
        r = self.rng
        return r.randint(1, 12) if r.random() < 0.2 else r.randint(10, 45) if r.random() < 0.55 else r.randint(45, 95)

    def strip(self, text: str, style: Style, neighbors=True, capitals=None):
        """The ink of one line with what is around it, and its box."""
        r = self.rng
        face = style.font.at(style.size, style.engine)
        width = int(face.getlength(text) * max(1, style.space) + len(text) * max(0, style.tracking) + 6 * style.size) + 2 * MARGIN
        # Rows above and below, so that the crop's 1.25 boxes always lie inside.
        above = int(max(style.height * 0.9, 24))
        height = int(style.height + 2 * above)
        pen = Pen(self.fonts, r, height, width)
        x = MARGIN + r.random()
        base = above + style.top + r.random()
        pen.line(x, base, text, style, capitals=capitals)
        span = ink_span(pen.pixels())
        if span is None:
            return None
        x0, x1 = span
        if neighbors and r.random() < 0.6:
            pitch = style.height * r.uniform(1.04, 1.5)
            for side in (-1, 1):
                if r.random() < 0.8:
                    other = self.text.prose(max(8, int(len(text) * r.uniform(0.5, 1.2))))
                    pen.line(x + r.choice((0, 0, r.uniform(-60, 60))), base + side * pitch, other, style)
        if r.random() < 0.13:
            self.rules(pen, x0, x1, base, style)
        ink = pen.pixels()[:, : int(max(x1 + MARGIN, 64))]
        return ink, (x0, x1, base - style.top, base + style.height - style.top)

    def rules(self, pen, x0, x1, base, style):
        """Underlines, and the lines of tables and forms."""
        r, d = self.rng, pen.draw
        thick = r.choice((1, 1, 2, 2, 3))
        top, bottom = base - style.top, base + style.height - style.top
        kind = r.randrange(6)
        if kind <= 1:
            y = base + r.uniform(0.06, 0.2) * style.size
            a, b = (x0, x1) if r.random() < 0.6 else sorted((r.uniform(x0, x1), r.uniform(x0, x1)))
            d.line((a, y, b, y), fill=255, width=thick)
        if kind in (2, 3, 4):
            gap = r.uniform(0.05, 0.3) * style.height
            for y in (top - gap, bottom + gap):
                if r.random() < 0.7:
                    d.line((x0 - 30, y, x1 + 30, y), fill=255, width=thick)
        if kind in (4, 5):
            gap = r.uniform(0.15, 0.6) * style.height + 2
            for x in (x0 - gap, x1 + gap):
                if r.random() < 0.7:
                    d.line((x, 0, x, bottom + 60), fill=255, width=thick)

    def crop(self, grey, box, jitter=1.0, text="") -> np.ndarray:
        """Cuts the line as the engine does, with the mistakes that the finder will make. It makes
        larger ones, and often boxes that are too high, if the line's text is short."""
        r = self.rng
        x0, x1, top, bottom = box
        high = bottom - top
        step = high * 1.25 / 32
        x0 -= r.uniform(-4, 8) * step * jitter
        x1 += r.uniform(-4, 8) * step * jitter
        more = max(0.0, 2.25 - 0.25 * len(text)) if text else 0.0  # 2 for one letter, and 0 from 9 on
        cy = (top + bottom) / 2 + r.gauss(0, 0.035 * (1 + more / 2)) * high * jitter
        cy -= self.rise * step
        off = r.gauss(0.01 + 0.06 * more, 0.055 * (1 + more))
        high *= 1 + max(-0.16 - 0.05 * more, min(0.2 + 0.35 * more, off)) * jitter
        # The slope that is left once the page is straight, but no more than a long line can take.
        slope = math.radians(r.gauss(0, 0.25)) * jitter
        slope = max(-0.1 * high / (x1 - x0), min(0.1 * high / (x1 - x0), slope))
        line = Line((x0 + x1) / 2, cy, math.cos(slope), math.sin(slope), x1 - x0, high)
        return FastPage(grey, levels=2 if step < 3 else 5).cut(line)

    def capitals(self, text):
        """Some words of a line in small capitals, which are written as capitals."""
        r, words = self.rng, text.split(" ")
        first = 0 if r.random() < 0.6 else r.randrange(len(words))
        count = len(words) if r.random() < 0.3 else r.randint(1, 3)
        chosen = {i: words[i] for i in range(first, min(first + count, len(words)))
                  if words[i].isascii() and any(c.islower() for c in words[i])}
        if r.random() < 0.3:
            chosen = {i: w.lower() for i, w in chosen.items()}
        return " ".join(w.upper() if i in chosen else w for i, w in enumerate(words)), chosen

    def style_for(self, text: str) -> Style:
        style = random_style(self.fonts, self.rng, self.size(), self.categories)
        for _ in range(20):  # a font without a language's letters isn't used for it
            if style.font.chars.issuperset(self.text.letters_of(text)):
                break
            style = random_style(self.fonts, self.rng, self.size(), self.categories)
        return style

    def fits(self, text: str, columns: int) -> bool:
        """Some fonts are so narrow that there is less than a column for each letter."""
        return columns // 4 >= fewest_columns(text)

    def raw(self, level: float | None = None):
        """One line before it is cut out: the scan, its box and its text."""
        r = self.rng
        while True:
            text = self.text.short() if self.short and r.random() < self.short else self.text.line(self.length())
            self.style = style = self.style_for(text)
            capitals = None
            if r.random() < 0.06:
                text, capitals = self.capitals(text)
            made = self.strip(text, style, capitals=capitals)
            if made is None:
                continue
            ink, box = made
            if r.random() < 0.12:  # condensed and wide print
                by = r.uniform(0.82, 1.2)
                ink = cv2.resize(ink, None, fx=by, fy=1, interpolation=cv2.INTER_AREA)
                box = (box[0] * by, box[1] * by, *box[2:])
            grey = damage(ink, r, random_level(r) if level is None else level)
            if likeness(ink, grey, box) < UNREADABLE:
                continue
            if r.random() < 0.03:
                grey = 255 - grey
            return grey, box, text

    def make(self, level: float | None = None, jitter: float = 1.0):
        """One line as uint8 (255 is ink) and its text."""
        while True:
            try:
                grey, box, text = self.raw(level)
            except OSError:  # FreeType gives up on a few glyphs with a "raster overflow"
                continue
            crop = self.crop(grey, box, jitter, text)
            if self.fits(text, crop.shape[1]) and crop.shape[1] <= 2048:
                return np.round(crop * 255).astype(np.uint8), text


UNREADABLE = 0.5  # nobody can read most lines that are less like their print than this


def likeness(ink, grey, box) -> float:
    """How much of the print is left after the damage: 1 is all, and 0 is nothing."""
    x0, x1, top, bottom = (int(v) for v in box)
    area = slice(max(top, 0), bottom), slice(x0, x1)
    a, b = (cv2.GaussianBlur(i[area], (0, 0), 1) for i in (ink, 255 - grey))
    return float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])


def fewest_columns(text: str) -> int:
    """CTC needs a column for each character, and a blank between two that are the same."""
    text = short_leaders(text)
    return len(text) + sum(a == b for a, b in zip(text, text[1:]))


def encode(text: str) -> list[int]:
    return [CLASS[c] for c in short_leaders(to_charset(text))]
