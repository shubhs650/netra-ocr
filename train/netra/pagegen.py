# SPDX-License-Identifier: Apache-2.0
"""Makes whole pages at 200 dpi, with the box and the text of every line.

    page = PageMaker("train", seed=1).make()
    page.grey, page.lines
"""

import math
import random
from dataclasses import dataclass, field

import cv2
import numpy as np

from .damage import damage, random_level
from .fonts import Fonts
from .page import Line
from .render import Pen, Style, random_style
from .textgen import Text

DPI = 200
PT = DPI / 72
SIZES = [(1654, 2339), (1700, 2200), (1165, 1654), (1200, 1800), (1100, 1700), (1700, 2800)]
WIDE_GAP = 1.5  # box heights between words that make two boxes


@dataclass
class Printed:
    """A line on the page before it is turned: its box as x0, x1, top, bottom."""

    text: str
    x0: float
    x1: float
    top: float
    bottom: float


@dataclass
class MadePage:
    grey: np.ndarray
    lines: list[Line]
    texts: list[str]
    ignore: list[np.ndarray] = field(default_factory=list)  # corners of areas with other marks


class PageMaker:
    def __init__(self, split: str, seed):
        self.rng = random.Random(seed)
        self.fonts = Fonts(split)
        self.text = Text(split, self.rng)

    # Lines and blocks. Each block starts at y and returns where the next can start.

    def put(self, x, base, text, style: Style, gaps=None, tone=255, light=False, whole=False):
        """Prints a line and notes its boxes: one for all of it if `whole`, or else a new one
        after each wide gap."""
        words = text.split(" ")
        if gaps is None:
            space = style.font.at(style.size, style.engine).getlength(" ") * style.space + style.tracking
            gaps = [max(space, 0.12 * style.size) + self.stop(word, style) for word in words[:-1]]
        part, start, end = [], x, x
        for i, word in enumerate(words):
            if i:
                if gaps[i - 1] >= WIDE_GAP * style.height and not whole:
                    self.note(part, start, end, base, style)
                    part, start = [], end + gaps[i - 1]
                x = end + gaps[i - 1]
            font = style.emphasis if style.emphasis and self.rng.random() < 0.1 else style.font
            end = self.pen.word(x, base, word, font, style, 0 if light else tone)
            part.append(word)
        self.note(part, start, end, base, style)
        return end

    def note(self, words, x0, x1, base, style):
        if words and x1 - x0 > 1:
            # The first and the last letter have a little room of their own at the sides.
            room = 0.04 * style.size
            top = base - style.top
            self.printed.append(Printed(" ".join(words), x0 + room, x1 - room, top, top + style.height))

    def width(self, text, style):
        return style.font.at(style.size, style.engine).getlength(text) + style.tracking * len(text)

    def stop(self, word, style):
        """The space after a word on top of the usual one."""
        return style.stop * style.size if word.rstrip("\"')]”’»").endswith((".", "!", "?", ":")) else 0.0

    def wrap(self, text, style, width, first=0.0):
        """Words in rows that fit the width, with the width of each word."""
        space = max(self.width(" ", style) * style.space, 0.12 * style.size)
        rows, row, used = [], [], first
        for word in text.split():
            w = self.width(word, style)
            if w > width:
                continue
            if row and used + space + w > width:
                rows.append(row)
                row, used = [], 0.0
            used += w + (space if row else 0) + self.stop(word, style)
            row.append((word, w))
        return rows + ([row] if row else []), space

    def paragraph(self, x, y, width, bottom, style, pitch, align, text=None, indent=0.0, initial=False):
        text = text or self.text.paragraph()
        if initial and len(text) > 200 and text[0].isalpha() and y + 5 * pitch < bottom:
            # The first letter is two or three rows high, and those rows start after it.
            deep = self.rng.choice((2, 2, 3))
            big = Style(style.font if self.rng.random() < 0.5 else self.fonts.pick(self.rng, {"Serif": 70, "Display": 30}), style.size)
            face = big.font.at(100, 0)
            high = -face.getbbox(text[0], anchor="ls")[1] / 100
            if text[0] in big.font.chars and high > 0.3:
                capital = -style.font.at(100, 0).getbbox("H", anchor="ls")[1] / 100 * style.size
                big.size = ((deep - 1) * pitch + capital) / high
                end = self.put(x, y + style.top + (deep - 1) * pitch, text[0], big)
                inset = end - x + 0.25 * style.size
                rows, _ = self.wrap(text[1:].lstrip(), style, width - inset)
                for row in rows[:deep]:
                    y = self.paragraph(x + inset, y, width - inset, bottom, style, pitch, "left", " ".join(w for w, _ in row))
                text = " ".join(w for row in rows[deep:] for w, _ in row)
                if not text:
                    return y
                indent = 0.0
        rows, space = self.wrap(text, style, width, indent)
        for i, row in enumerate(rows):
            if y + style.height > bottom:
                return y
            left = x + (indent if i == 0 else 0)
            room = width - (indent if i == 0 else 0) - sum(w for _, w in row)
            gaps = [space + self.stop(word, style) for word, _ in row[:-1]]
            more = (room - sum(gaps)) / max(1, len(gaps))
            # A typesetter doesn't leave holes in a row, but breaks a word or lets the row end early.
            if align == "justify" and i + 1 < len(rows) and more < 1.2 * style.size:
                gaps = [gap + more for gap in gaps]
            elif align == "center":
                left += (room - sum(gaps)) / 2
            elif align == "right":
                left += room - sum(gaps)
            self.put(left, y + style.top, " ".join(w for w, _ in row), style, gaps, whole=True)
            y += pitch
        return y

    def heading(self, x, y, width, bottom, body):
        r = self.rng
        style = random_style(self.fonts, r, body.size * r.choice((1.0, 1.15, 1.3, 1.6, 2.0, 2.6)), {"Serif": 45, "Sans Serif": 45, "Display": 10})
        if r.random() < 0.6:
            style.font = r.choice([f for f in self.fonts.fonts if f.family == body.font.family and "bold" in f.style] or [style.font])
        text = self.text.prose(r.randint(6, 50))
        text = r.choice((str, str.upper, str.title))(text) if all(ord(c) < 128 for c in text) else text
        if r.random() < 0.3:
            text = f"{r.randint(1, 12)}{r.choice(['.', '', '.' + str(r.randint(1, 9))])} {text}"
        y += body.size * r.uniform(0.2, 1)
        y = self.paragraph(x, y, width, bottom, style, style.height * r.uniform(1.15, 1.4), r.choice(("left", "left", "center")), text)
        return y + body.size * r.uniform(0.1, 0.8)

    def listing(self, x, y, width, bottom, style, pitch):
        """A list with marks or numbers, or short lines of technical text."""
        r = self.rng
        kind = r.randrange(4)
        inset = r.uniform(1.2, 2.5) * style.size
        for i in range(r.randint(3, 12)):
            if y + style.height > bottom:
                return y
            if kind == 0:
                self.put(x, y + style.top, self.text.technical(r.randint(10, 40))[:60], style)
                y += pitch
                continue
            mark = ("•", f"{i + 1}.", f"({'abcdefghijklmnop'[i]})")[kind - 1]
            text = self.text.prose(r.randint(15, 160))
            if self.width(mark + " ", style) > inset:
                inset = self.width(mark + "  ", style)
            gap = inset - self.width(mark, style)
            # A bullet alone is too narrow to be found, so it always goes with its text.
            if gap < WIDE_GAP * style.height or kind == 1:
                rows, space = self.wrap(text, style, width - inset)
                if not rows:
                    continue
                self.put(x, y + style.top, " ".join([mark, *(w for w, _ in rows[0])]), style, [gap] + [space] * (len(rows[0]) - 1), whole=True)
                y += pitch
                rest = " ".join(w for row in rows[1:] for w, _ in row)
                if rest:
                    y = self.paragraph(x + inset, y, width - inset, bottom, style, pitch, "left", rest)
            else:
                self.put(x, y + style.top, mark, style)
                y = self.paragraph(x + inset, y, width - inset, bottom, style, pitch, "left", text)
            y += r.uniform(0, 0.4) * style.size
        return y

    def contents(self, x, y, width, bottom, style, pitch):
        """A table of contents, with dots up to the page number."""
        r = self.rng
        dots = r.random() < 0.7
        for _ in range(r.randint(4, 20)):
            if y + style.height > bottom:
                break
            text = f"{r.randint(1, 20)}.{r.randint(1, 9)} " * (r.random() < 0.4) + self.text.prose(r.randint(8, 40))
            number = str(r.randint(1, 600))
            room = width - self.width(text, style) - self.width(number, style) - style.size
            if room > style.size * 2:
                if dots:
                    dot = r.choice((".", ". "))
                    n = int(room / max(self.width(dot, style), 1))
                    text += " " + (dot * n).strip()
                    self.put(x, y + style.top, text + " " + number, style)
                else:
                    self.put(x, y + style.top, text, style)
                    self.put(x + width - self.width(number, style), y + style.top, number, style)
            y += pitch
        return y

    def index(self, x, y, width, bottom, style, pitch):
        """Entries of an index or a price list, whose numbers come after a comma, or after dots or
        dashes up to the column's edge. What doesn't fit goes on in the next row, further in."""
        r = self.rng
        # Dashes are rare in books, and with many of them the finder takes the rules of charts for text.
        kind = r.choice("-—") if r.random() < 0.04 else r.choice((",", ",", ".", ".", ". ", " "))
        inset = r.uniform(0.8, 2) * style.size
        mark, number = r.choice(("Fig.", "No.", "Plate", "Art.")) if r.random() < 0.15 else "", r.randint(1, 80)
        for _ in range(r.randint(8, 40)):
            if y + style.height > bottom:
                break
            name = r.choice((self.text.person, lambda: self.text.prose(r.randint(4, 30)), lambda: self.text.prose(r.randint(20, 70))))()
            if mark:
                name, number = f"{mark} {number}. {name}", number + 1
            left = x + (inset if r.random() < 0.2 else 0)
            numbers = ", ".join(str(r.randint(1, 900)) for _ in range(r.choice((1, 1, 1, 2, 3, 5))))
            if kind == ",":
                name, numbers = f"{name}, {numbers}", ""
            rows, _ = self.wrap(name, style, x + width - left - inset)
            for i, row in enumerate(rows):
                if y + style.height > bottom:
                    return y
                at, text = left + (inset if i else 0), " ".join(w for w, _ in row)
                if i + 1 < len(rows) or not numbers:
                    self.put(at, y + style.top, text, style)
                else:
                    room = x + width - at - self.width(f"{text}  {numbers}", style)
                    n = int(room / max(self.width(kind, style), 1))
                    if kind != " " and n > 1:
                        self.put(at, y + style.top, f"{text} {(kind * n).strip()} {numbers}", style)
                    elif room > 0:
                        self.put(at, y + style.top, text, style)
                        self.put(x + width - self.width(numbers, style), y + style.top, numbers, style)
                    else:
                        self.put(at, y + style.top, text, style)
                y += pitch
        return y + r.choice((0, 0.5, 1)) * pitch

    def table(self, x, y, width, bottom, style, pitch):
        r = self.rng
        rows, cols = r.randint(3, 16), r.randint(2, max(2, min(8, int(width / (4.5 * style.size)))))
        cuts = sorted(r.uniform(0.1, 0.9) for _ in range(cols - 1))
        edges = [0.0]
        for i, c in enumerate(cuts):  # no column is too narrow
            least = edges[-1] + 0.6 / cols
            edges.append(max(least, min(c, 1 - 0.6 * (cols - i - 1) / cols)))
        edges = [x + e * width for e in edges] + [x + width]
        pad = r.uniform(0.25, 0.8) * style.size
        rise = pitch + r.uniform(0, 1.0) * style.size
        across, down = r.random() < 0.6, r.random() < 0.45
        thick = r.choice((1, 1, 2, 2, 3))
        makers = [r.choice([self.text.number, self.text.quantity, self.text.tag, self.text.date, self.text.dimension,
                            lambda: self.text.prose(r.randint(4, 24)), self.text.money, self.text.person]) for _ in range(cols)]
        aligns = [r.choice(("left", "center", "right")) for _ in range(cols)]
        top = y
        filled = r.random() < 0.15
        for i in range(rows):
            if y + rise > bottom:
                break
            head = i == 0 and r.random() < 0.8
            if head and filled:
                self.pen.draw.rectangle((edges[0], y, edges[-1], y + rise), fill=255)
            for a, b, maker, align in zip(edges, edges[1:], makers, aligns):
                if r.random() < 0.06:
                    continue
                text = (self.text.prose(r.randint(4, 16)) if head else maker())
                while text and self.width(text, style) > b - a - 2 * pad:
                    text = text.rsplit(" ", 1)[0] if " " in text else ""
                if not text:
                    continue
                w = self.width(text, style)
                left = {"left": a + pad, "right": b - pad - w, "center": (a + b - w) / 2}[align]
                self.put(left, y + (rise - style.height) / 2 + style.top, text, style, light=head and filled)
            if across or i == 0:
                self.pen.draw.line((edges[0], y, edges[-1], y), fill=255, width=thick)
            y += rise
        self.pen.draw.line((edges[0], y, edges[-1], y), fill=255, width=thick)
        if down:
            for e in edges:
                self.pen.draw.line((e, top, e, y), fill=255, width=thick)
        return y + style.size

    def figure(self, x, y, width, bottom, style):
        """A picture, a chart or a drawing with labels, none of which is a line of text."""
        r, d = self.rng, self.pen.draw
        high = min(r.uniform(0.2, 0.7) * width, bottom - y)
        if high < 60:
            return y
        x0, y0, x1, y1 = x + r.uniform(0, 0.1) * width, y, x + r.uniform(0.7, 1) * width, y + high
        kind = r.randrange(4)
        at = lambda: (r.uniform(x0, x1), r.uniform(y0, y1))
        if kind == 0:  # a photo
            h, w = int(y1 - y0), int(x1 - x0)
            small = np.random.default_rng(r.getrandbits(32)).random((r.randint(3, 30), r.randint(3, 30)), np.float32)
            photo = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
            if r.random() < 0.4:  # halftone
                gy, gx = np.mgrid[0:h, 0:w].astype(np.float32) * r.uniform(0.6, 1.5)
                photo = (photo > 0.5 + 0.35 * np.sin(gx) * np.sin(gy)).astype(np.float32)
            self.photos.append((int(x0), int(y0), np.clip(photo * r.uniform(150, 255), 0, 255).astype(np.uint8)))
        else:
            for _ in range(r.randint(5, 60)):
                (ax, ay), (bx, by) = at(), at()
                shape, thick = r.randrange(6), r.choice((1, 1, 2, 3, 5))
                if shape == 0:
                    d.line((ax, ay, bx, by), fill=255, width=thick)
                elif shape == 1:
                    d.line((ax, ay, ax, by), fill=255, width=thick)
                elif shape == 2:
                    d.line((ax, ay, bx, ay), fill=255, width=thick)
                elif shape == 3:
                    d.ellipse((min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)), outline=255, width=thick)
                elif shape == 4:
                    d.rectangle((min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)), outline=255, width=thick)
                else:
                    q = r.uniform(2, 25)
                    d.ellipse((ax - q, ay - q, ax + q, ay + q), fill=r.randint(100, 255))
        # Labels stand on clean ground, away from each other.
        small = Style(style.font, style.size * r.uniform(0.75, 1), style.engine)
        taken = []
        for _ in range(r.randint(0, 14)):
            text = r.choice((self.text.dimension, self.text.tag, self.text.quantity, self.text.number))()
            w, (lx, ly) = self.width(text, small), at()
            box = (lx - 6, ly - 5, lx + w + 6, ly + small.height + 5)
            if box[2] > x1 or box[3] > y1 or any(box[0] < b[2] + 30 and b[0] < box[2] + 30 and box[1] < b[3] + 6 and b[1] < box[3] + 6 for b in taken):
                continue
            taken.append(box)
            d.rectangle(box, fill=0)
            self.holes.append(box)
            self.put(lx, ly + small.top, text, small)
        y = y1 + style.size * r.uniform(0.3, 1)
        if r.random() < 0.7 and y + 3 * style.height < bottom:
            caption = f"{r.choice(['Fig.', 'Figure', 'FIG.', 'Plate'])} {r.randint(1, 40)}{r.choice('.:')} {self.text.prose(r.randint(10, 150))}"
            y = self.paragraph(x, y, width, bottom, small, small.height * 1.3, r.choice(("center", "left")), caption)
        return y + style.size * r.uniform(0.5, 1.5)

    def rule(self, x0, y0, x1, y1, thick, dash=0.0, tone=255):
        """A level or upright rule, in pieces of `dash` pixels if that isn't 0."""
        length, at = max(x1 - x0, y1 - y0), 0.0
        while at < length:
            end = min(length, at + dash) if dash else length
            piece = (x0 + at, y0, x0 + end, y0) if x1 - x0 > y1 - y0 else (x0, y0 + at, x0, y0 + end)
            self.pen.draw.line(piece, fill=tone, width=thick)
            at = end + dash * 0.7

    def separator(self, x, y, width, style):
        """One or two level rules between blocks, as wide as the column or short."""
        r = self.rng
        long = width if r.random() < 0.5 else width * r.uniform(0.03, 0.5)
        left = x + r.choice((0, 0.5)) * (width - long)
        dash = r.uniform(3, 25) if r.random() < 0.3 else 0.0
        y += r.uniform(0.2, 1) * style.size
        for _ in range(r.choice((1, 1, 1, 2))):
            self.rule(left, y, left + long, y, r.choice((1, 1, 2, 3, 5)), dash)
            y += r.uniform(3, 9)
        return y + r.uniform(0.3, 1) * style.size

    def charts(self, x, y, width, bottom, style):
        """Up to three charts side by side. Only their numbers, names and titles are text: the
        axes, ticks, grids, bars, dashed curves and the samples in the legend are not."""
        r = self.rng
        some = r.randint(1, max(1, min(3, int(width / (12 * style.size)))))
        high = min(r.uniform(0.35, 1) * width / some, bottom - y)
        if high < 8 * style.size:
            return y
        small = Style(style.font, style.size * r.uniform(0.6, 1), style.engine)
        for i in range(some):
            self.chart(x + i * width / some, y, width / some - style.size, y + high - 2 * small.height, small)
        return y + high + style.size

    def chart(self, x, y, width, bottom, style):
        r, d = self.rng, self.pen.draw
        em = style.size
        if r.random() < 0.5:
            title = self.text.prose(r.randint(5, 25))
            if self.width(title, style) < width:
                self.put(x + (width - self.width(title, style)) / 2, y + style.top, title, style)
            y += 1.4 * style.height
        x0, x1, y0, y1 = x + 3.5 * em, x + width, y + 0.5 * em, bottom
        thick, tick = r.choice((1, 1, 2, 3)), r.uniform(0, 0.6) * em
        rows, cols = r.randint(2, max(2, min(9, int((y1 - y0) / (1.6 * em))))), r.randint(2, max(2, min(10, int((x1 - x0) / (3 * em)))))
        across, down = r.random() < 0.5, r.random() < 0.3
        dash, tone = r.uniform(2, 14) if r.random() < 0.4 else 0.0, r.randint(90, 255)
        step, unit = r.choice((1, 2, 5, 10, 25, 100, 0.1, 0.5, 0.25)), r.choice(("", "", "", "%"))
        for i in range(rows + 1):
            at = y1 - (y1 - y0) * i / rows
            if across:
                self.rule(x0, at, x1, at, 1, dash, tone)
            if tick >= 1:
                self.rule(x0 - tick, at, x0, at, thick)
            text = f"{i * step:g}{unit}"
            if self.width(text, style) < 3 * em - tick:
                self.put(x0 - tick - 0.4 * em - self.width(text, style), at - style.height / 2 + style.top, text, style)
        names = r.choice((lambda i: str(1990 + i), lambda i: str(i * 5), lambda i: self.text.tag(), lambda i: "ABCDEFGHIJKL"[i]))
        for i in range(cols):
            at = x0 + (x1 - x0) * (i + 0.5) / cols
            if down:
                self.rule(at, y0, at, y1, 1, dash, tone)
            if tick >= 1:
                self.rule(at, y1, at, y1 + tick, thick)
            text = names(i)
            if self.width(text, style) < (x1 - x0) / cols - em:
                self.put(at - self.width(text, style) / 2, y1 + tick + 0.2 * em + style.top, text, style)
        if r.random() < 0.6:
            d.rectangle((x0, y0, x1, y1), outline=255, width=thick)
        else:
            self.rule(x0, y1, x1, y1, thick)
            self.rule(x0, y0, x0, y1, thick)
        kind, series = r.choice(("bars", "curves", "ranges", "levels", "points")), r.randint(1, 4)
        for k in range(series):
            shade, wide = r.randint(80, 255), r.choice((1, 2, 3))
            values = [y1 - (y1 - y0) * r.uniform(0.03, 0.95) for _ in range(cols)]
            middles = [x0 + (x1 - x0) * (i + (k + 1) / (series + 1)) / cols for i in range(cols)]
            half = 0.4 * (x1 - x0) / cols / (series + 1)
            for at, value in zip(middles, values):
                if kind == "bars":
                    d.rectangle((at - half, value, at + half, y1), fill=shade if r.random() < 0.8 else None, outline=255)
                elif kind == "ranges":  # a range has a short rule at each end
                    end = min(y1, value + r.uniform(0.05, 0.3) * (y1 - y0))
                    self.rule(at, value, at, end, wide)
                    self.rule(at - half, value, at + half, value, wide)
                    self.rule(at - half, end, at + half, end, wide)
                elif kind == "levels":
                    self.rule(at - half * r.uniform(1, 2.5), value, at + half * r.uniform(1, 2.5), value, wide, r.choice((0.0, 0.0, 5.0)))
                elif kind == "points":
                    d.ellipse((at - 2 * wide, value - 2 * wide, at + 2 * wide, value + 2 * wide), fill=shade)
            if kind == "curves":
                d.line(list(zip(middles, values)), fill=shade, width=wide)
        if r.random() < 0.6:  # the legend, on clean ground
            left, top = x0 + r.uniform(0.05, 0.4) * (x1 - x0), y0 + r.uniform(0.02, 0.3) * (y1 - y0)
            sample, rows = r.uniform(0.8, 3) * em, [self.text.prose(r.randint(3, 16)) for _ in range(series)]
            right = left + sample + 1.6 * em + max(self.width(t, style) for t in rows)
            if right < x1 and top + series * 1.3 * style.height < y1:
                box = (left - 0.5 * em, top - 0.3 * em, right, top + series * 1.3 * style.height)
                # What was printed there is gone, so no tick's number may stand there. They are all outside.
                d.rectangle(box, fill=0, outline=r.choice((0, 255)))
                for i, text in enumerate(rows):
                    at = top + i * 1.3 * style.height
                    self.rule(left, at + style.height / 2, left + sample, at + style.height / 2, r.choice((1, 2, 3, 5)), r.choice((0.0, 3.0, 6.0)))
                    self.put(left + sample + 0.6 * em, at + style.top, text, style)

    def form(self, x, y, width, bottom, style, pitch):
        """Names and values in boxes, as in a drawing's title block or an invoice."""
        r = self.rng
        cols, rise = r.randint(1, 3), pitch * r.uniform(1.2, 2)
        for _ in range(r.randint(2, 10)):
            if y + rise > bottom:
                break
            for c in range(cols):
                a, w = x + c * width / cols, width / cols
                self.pen.draw.rectangle((a, y, a + w, y + rise), outline=255, width=r.choice((1, 2)))
                text = self.text.field()
                if self.width(text, style) < w - 1.2 * style.size:
                    self.put(a + 0.6 * style.size, y + (rise - style.height) / 2 + style.top, text, style)
            y += rise
        return y + style.size

    def column(self, x, y, width, bottom, body, pitch, align, mix):
        r = self.rng
        indent = r.choice((0, 0, 1.5, 2)) * body.size
        after = r.choice((0, 0, 0.5, 1.0)) * body.size
        while y + pitch * 2 < bottom:
            kind = r.choices(list(mix), mix.values())[0]
            start = y
            if kind == "text":
                initial = r.random() < 0.06
                y = self.paragraph(x, y, width, bottom, body, pitch, align, indent=indent, initial=initial) + after
            elif kind == "heading":
                y = self.heading(x, y, width, bottom, body)
            elif kind == "list":
                y = self.listing(x, y, width, bottom, body, pitch) + after
            elif kind == "contents":
                y = self.contents(x, y, width, bottom, body, pitch) + after
            elif kind == "index":
                y = self.index(x, y, width, bottom, body, pitch)
            elif kind == "table":
                y = self.table(x, y + body.size, width, bottom, body, pitch)
            elif kind == "chart":
                y = self.charts(x, y + body.size, width, bottom, body)
            elif kind == "rule":
                y = self.separator(x, y, width, body)
            elif kind == "figure":
                y = self.figure(x, y + body.size, width, bottom, body)
            elif kind == "form":
                y = self.form(x, y + body.size, width, bottom, body, pitch)
            else:
                y += r.uniform(1, 8) * pitch
            if y <= start:
                y = start + pitch

    MIXES = {  # what kinds of page there are, and what is on them
        "book": (30, {"text": 80, "heading": 6, "figure": 4, "gap": 5, "rule": 3}),
        "paper": (28, {"text": 60, "heading": 14, "figure": 5, "chart": 7, "table": 7, "list": 6, "rule": 2}),
        "report": (22, {"text": 30, "heading": 16, "list": 16, "table": 18, "figure": 5, "chart": 8, "form": 5, "gap": 7, "rule": 4}),
        "charts": (6, {"chart": 45, "table": 15, "text": 20, "heading": 8, "rule": 6}),
        "form": (10, {"form": 35, "table": 30, "text": 10, "heading": 10, "list": 10, "gap": 10}),
        "contents": (5, {"contents": 70, "heading": 15, "gap": 10}),
        "index": (5, {"index": 85, "heading": 10, "rule": 5}),
        "lexicon": (5, {"text": 90, "heading": 5, "rule": 5}),  # narrow columns with little between them
        "spread": (4, {"text": 80, "heading": 8, "index": 12}),  # two pages of a book in one image
        "drawing": (5, {"figure": 65, "form": 15, "table": 10, "list": 5}),
        "plain": (0, {"text": 90, "heading": 10}),  # one column, for tests of the text alone
    }

    def make(self, level: float | None = None, skew: float | None = None, kind: str | None = None) -> MadePage:
        r = self.rng
        w, h = r.choices(SIZES, (45, 25, 8, 10, 7, 3))[0]
        kind = kind or r.choices(list(self.MIXES), [m[0] for m in self.MIXES.values()])[0]
        if r.random() < 0.06 or kind == "spread":
            w, h = h, w
        self.pen = Pen(self.fonts, r, h, w)
        self.printed: list[Printed] = []
        self.photos, self.holes, ignore = [], [], []
        points = r.uniform(8.5, 12.5) if r.random() < 0.8 else r.uniform(5.5, 8.5) if r.random() < 0.7 else r.uniform(12.5, 18)
        if kind in ("index", "lexicon", "spread"):
            points = r.uniform(6, 10.5)
        kinds = {"Serif": 60, "Sans Serif": 28, "Monospace": 9, "Display": 3 * (kind != "plain")}
        body = random_style(self.fonts, r, points * PT, {"Serif": 92, "Monospace": 8} if kind in ("book", "index", "lexicon", "spread") else kinds)
        body.space = min(body.space, 1.5)
        if r.random() < (0.5 if kind in ("book", "index", "lexicon", "spread") else 0.1):
            body.stop = r.uniform(0.2, 1.3)
        body.tracking = max(0.0, min(body.tracking, 0.05 * body.size))
        if "bold" in body.font.style or r.random() < 0.5 and "italic" in body.font.style:
            plain = [f for f in self.fonts.fonts if f.family == body.font.family and f.style == "regular"]
            body.font = r.choice(plain or [body.font])
        pitch = body.height * r.uniform(1.1, 1.75) if r.random() < 0.9 else body.height * r.uniform(1.75, 2.8)
        left, right = w * r.uniform(0.05, 0.15), w * r.uniform(0.05, 0.15)
        top, bottom = h * r.uniform(0.05, 0.12), h * (1 - r.uniform(0.05, 0.12))
        width = w - left - right
        if r.random() < 0.7:  # a running head and a page number
            small = Style(body.font, body.size * r.uniform(0.8, 1.05), body.engine)
            number = r.choice((str(r.randint(1, 900)), f"Page {r.randint(1, 60)} of {r.randint(60, 99)}", f"- {r.randint(1, 99)} -"))
            base = top - body.size * r.uniform(1.2, 2)
            if base - small.top > 4:
                self.put(left, base, self.text.prose(r.randint(6, 40)), small)
                self.put(w - right - self.width(number, small), base, number, small)
                if r.random() < 0.3:
                    self.pen.draw.line((left, base + small.size * 0.5, w - right, base + small.size * 0.5), fill=255, width=2)
            if r.random() < 0.5:
                self.put((w - self.width(number, small)) / 2, bottom + body.size * r.uniform(1.5, 2.5), number, small)
        y = top
        if r.random() < 0.3:
            title = Style(self.fonts.pick(r, {"Serif": 50, "Sans Serif": 40, "Display": 10}), body.size * r.uniform(1.6, 3.6), body.engine)
            y = self.paragraph(left, y, width, y + h * 0.2, title, title.height * r.uniform(1.15, 1.4), r.choice(("center", "left")), self.text.prose(r.randint(10, 90)))
            y += body.size * r.uniform(0.5, 2)
        most = width / (body.size * 13)
        columns = {"book": 2 if r.random() < 0.2 else 1, "paper": r.choice((1, 2, 2, 2, 3)), "report": r.choice((1, 1, 1, 2)), "charts": r.choice((1, 1, 2)),
                   "index": r.choice((2, 2, 3, 4)), "lexicon": r.choice((2, 2, 3)), "spread": 2}.get(kind, 1)
        columns = max(1, min(columns, int(most)))
        gutter = body.size * r.uniform(*{"index": (0.7, 2.5), "lexicon": (0.6, 1.6), "spread": (2, 10)}.get(kind, (1.1, 3))) if columns > 1 else 0
        each = (width - gutter * (columns - 1)) / columns
        align = "justify" if r.random() < 0.6 else "left"
        for c in range(columns):
            x = left + c * (each + gutter)
            self.column(x, y, each, bottom - (r.random() < 0.15) * r.uniform(0, 0.4) * h, body, pitch, align, self.MIXES[kind][1])
            if c and r.random() < (0.3 if kind in ("index", "lexicon") else 0.12):
                self.pen.draw.line((x - gutter / 2, y, x - gutter / 2, bottom), fill=255, width=r.choice((1, 2)))
        if r.random() < 0.07 and left > 60:  # text up the margin, which isn't to be read
            side = Pen(self.fonts, r, 60, 900)
            style = Style(body.font, r.uniform(16, 34))
            end = int(side.line(5, 40, self.text.prose(40), style))
            image = side.image.crop((0, 0, min(end + 5, 900), 60)).rotate(r.choice((90, -90)), expand=True)
            at = (int(left / 2 - 30), int(r.uniform(0.1, 0.5) * h))
            self.pen.image.paste(image, at)
            ignore.append((at[0], at[1], at[0] + image.width, at[1] + image.height))
        ink = self.pen.pixels().copy()
        for x0, y0, photo in self.photos:
            area = ink[y0 : y0 + photo.shape[0], x0 : x0 + photo.shape[1]]
            photo = photo[: area.shape[0], : area.shape[1]]
            keep = np.zeros(area.shape, bool)
            for a, b, c, d in self.holes:
                keep[max(0, int(b) - y0) : max(0, int(d) - y0), max(0, int(a) - x0) : max(0, int(c) - x0)] = True
            area[:] = np.where(keep, area, np.maximum(area, photo))
        if r.random() < 0.05:  # the scanner's black border
            edge = r.randint(5, 60)
            side = r.randrange(4)
            [ink[:edge], ink[-edge:], ink[:, :edge], ink[:, -edge:]][side][:] = r.randint(150, 255)

        return scanned(ink, self.printed, ignore, r, level, skew)


def scanned(ink: np.ndarray, printed: list[Printed], ignore, r: random.Random, level: float | None, skew: float | None) -> MadePage:
    """The page as a scanner sees it: turned by `skew` degrees, and damaged."""
    h, w = ink.shape
    if skew is None:
        skew = 0.0 if r.random() < 0.4 else r.gauss(0, 0.35) if r.random() < 0.8 else r.uniform(-2, 2)
    turn = cv2.getRotationMatrix2D((w / 2, h / 2), -skew, 1.0)
    if skew:
        ink = cv2.warpAffine(ink, turn, (w, h), flags=cv2.INTER_LINEAR)
    lines, texts = [], []
    ux, uy = math.cos(math.radians(skew)), math.sin(math.radians(skew))
    for p in printed:
        cx, cy = turn @ np.array([(p.x0 + p.x1) / 2, (p.top + p.bottom) / 2, 1.0])
        if 0 < cx < w and 0 < cy < h:
            lines.append(Line(float(cx), float(cy), ux, uy, p.x1 - p.x0, p.bottom - p.top))
            texts.append(p.text)
    corners = []
    for x0, y0, x1, y1 in ignore:
        q = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], np.float64)
        corners.append(q @ turn.T)
    if level is None:  # small print can't lose as much before nobody can read it
        usual = float(np.median([line.height for line in lines])) if lines else 24.0
        level = random_level(r) * 0.9 * min(1.0, usual / 24)
    grey = damage(ink, r, level)
    return MadePage(grey, lines, texts, corners)
