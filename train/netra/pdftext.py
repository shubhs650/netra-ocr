# SPDX-License-Identifier: Apache-2.0
"""The printed lines of a PDF page, with their exact text and boxes, from the PDF's own text.

    page = Page(document, number, dpi)
    page.grey       the page as an image
    page.lines()    its lines whose text is sure, in the terms of docs/PIPELINE.md
    page.layout()   all lines whose place is sure, and the boxes of all other marks that may be text

PDFs say where each letter stands, but not which letters make up a line, or which are raised. Turned
text and most formulas are among the other marks.
"""

import ctypes
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pypdfium2.raw as pdf

from .charset import ENGLISH, to_charset
from .textgen import LOWERED, RAISED

GAP = 1.5  # box heights between letters that end a line, as in docs/PIPELINE.md
QUOTES = {"‘‘": "“", "’’": "”", "``": "“", "''": "”"}  # some fonts have no double ones
D, X, P = "bdfhkl", "acemnorsuvwxz", "gpqy"


@dataclass
class Letter:
    text: str
    x: float  # where the letter's origin is
    y: float
    box: tuple[float, float, float, float]  # of its ink: left, right, top, bottom
    size: float  # of the em
    font: str
    end: float = 0.0  # where the next letter would be
    space: bool = False  # there is a space before it
    guessed: bool = False  # which the PDF doesn't have, but PDFium says so


@dataclass
class PdfLine:
    text: str
    box: tuple[float, float, float, float]  # left, right, top, bottom, in pixels
    size: float
    font: str
    letters: list[Letter] = field(repr=False)


class Page:
    def __init__(self, document, number: int, dpi: float):
        self.page = document[number]
        self.scale = dpi / 72
        self.grey = self.page.render(scale=self.scale, grayscale=True).to_numpy()
        if self.grey.ndim == 3:
            self.grey = self.grey[:, :, 0]
        self.others: list[tuple[float, float, float, float]] = []

    def letters(self) -> list[Letter]:
        """The page's upright letters in the order of the PDF."""
        text = pdf.FPDFText_LoadPage(self.page.raw)
        left, bottom, right, top = self.page.get_bbox()
        s, out, space = self.scale, [], False
        numbers = [ctypes.c_double() for _ in range(4)]
        refs = [ctypes.byref(n) for n in numbers]
        guessed, loose = False, pdf.FS_RECTF()
        matrix, name = pdf.FS_MATRIX(), ctypes.create_string_buffer(256)
        fonts = {}
        for i in range(pdf.FPDFText_CountChars(text)):
            code = pdf.FPDFText_GetUnicode(text, i)
            is_generated = pdf.FPDFText_IsGenerated(text, i) == 1
            if code in (32, 160, 13, 10, 9):
                space, guessed = True, is_generated if not space else guessed and is_generated
                continue
            if is_generated and code != 45:
                continue
            if code in (2, 0xFFFE) or pdf.FPDFText_IsHyphen(text, i) == 1:
                code = 45  # a hyphen at the end of a line
            wrong = pdf.FPDFText_HasUnicodeMapError(text, i) == 1 or code < 32
            if not pdf.FPDFText_GetCharBox(text, i, *refs):
                continue
            x0, x1, y0, y1 = (n.value for n in numbers)
            pdf.FPDFText_GetCharOrigin(text, i, refs[0], refs[1])
            x, y = numbers[0].value, numbers[1].value
            pdf.FPDFText_GetMatrix(text, i, matrix)
            pdf.FPDFText_GetLooseCharBox(text, i, loose)
            box = ((x0 - left) * s, (x1 - left) * s, (top - y1) * s, (top - y0) * s)
            object_ = pdf.FPDFText_GetTextObject(text, i)
            if object_ and pdf.FPDFTextObj_GetTextRenderMode(object_) == 3:
                continue  # it isn't printed, as under a scan
            if abs(matrix.b) > 0.01 * abs(matrix.a) or matrix.a <= 0 or matrix.d <= 0:
                space = True  # it is turned, slanted or mirrored
                self.others.append(box)
                continue
            size = pdf.FPDFText_GetFontSize(text, i) * matrix.d
            length = pdf.FPDFText_GetFontInfo(text, i, name, 256, None)
            font = name.raw[: max(length - 1, 0)].decode("utf-8", "replace")
            font = fonts.setdefault(font, font)
            out.append(Letter("\ufffd" if wrong else chr(code), (x - left) * s, (top - y) * s, box, size * s, font, (loose.right - left) * s, space, guessed))
            space = guessed = False
        pdf.FPDFText_ClosePage(text)
        return out

    def lines(self, known: str = ENGLISH) -> list[PdfLine]:
        """Those that have only known characters."""
        return [line for line in self.layout()[0] if all(c in known for c in line.text)]

    def layout(self):
        self.others = []
        letters = self.letters()
        shapes = Shapes(letters)
        runs = []
        for a in letters:
            if runs and self.follows(runs[-1][-1], a):
                runs[-1].append(a)
            else:
                a.space = False
                runs.append([a])
        lines = []
        for run in runs:
            line = self.line(run, shapes)
            if line and self.is_inside(line.box):
                lines.append(line)
            else:
                self.others += [a.box for a in run]
        lines, touching = self.apart(self.merged(lines, shapes))
        return lines, self.others + [line.box for line in touching]

    def is_inside(self, box) -> bool:
        h, w = self.grey.shape
        return box[0] >= 0 and box[1] <= w and box[2] >= 0 and box[3] <= h

    @staticmethod
    def follows(a: Letter, b: Letter) -> bool:
        """Whether `b` is the next letter of the line of `a`, or in one with it, as in "fi"."""
        if a.box == b.box:
            return True
        em = max(a.size, b.size)
        return abs(a.y - b.y) < 0.6 * em and -0.35 * em < b.box[0] - a.box[1] < GAP * 0.93 * em and b.x > a.x - 0.1 * em

    def line(self, run: list[Letter], shapes) -> PdfLine | None:
        sizes = defaultdict(int)
        for a in run:
            sizes[round(a.size, 1), a.font] += 1
        # The letters of the line's own size: the largest of which there are enough.
        most = max(sizes.values())
        size, font = max(k for k, n in sizes.items() if n >= 0.4 * most)
        if size < 5:
            return None
        base = float(np.median([a.y for a in run if abs(a.size - size) < 0.1 * size]))
        top, bottom = shapes.span(font)
        text = ""
        tracking = max(float(np.median([a.x - before.end for before, a in zip(run, run[1:])] or [0])), 0.0)
        for before, a in zip([None, *run], run):
            if before and self.is_apart(before, a, size, tracking):
                text += " "
            text += self.character(a, base, size, shapes)
        for typed, printed in QUOTES.items():
            text = text.replace(typed, printed)
        box = (min(a.box[0] for a in run), max(a.box[1] for a in run), base - top * size, base + bottom * size)
        return PdfLine(text, box, size, font, run)

    @staticmethod
    def is_apart(a: Letter, b: Letter, size: float, tracking: float) -> bool:
        """Whether a space is to be seen between two letters."""
        if b.space and not b.guessed:  # some are too narrow, as those after a raised digit
            return b.box[0] - a.box[1] > 0.1 * size
        extra = (b.x - a.end - tracking) / size
        return extra > 0.12 if b.space else extra > 0.15 and a.text.isalnum() and b.text.isalnum()

    @staticmethod
    def character(a: Letter, base: float, size: float, shapes) -> str:
        text = to_charset(a.text)
        up = (base - a.y) / size
        if a.size > 1.35 * size or abs(up) > 0.7:
            return "\ufffd"  # a large first letter, or a part of a formula
        if (up > 0.14 and a.size < 0.88 * size) or up > 0.25:
            return text.translate(RAISED)
        if (up < -0.06 and a.size < 0.88 * size) or up < -0.15:
            return text.translate(LOWERED)
        return text.upper() if a.font in shapes.capitals and text.islower() else text

    def merged(self, lines: list[PdfLine], shapes) -> list[PdfLine]:
        """Joins what the PDF wrote in several goes. Those are closer than two columns ever are."""
        lines = sorted(lines, key=lambda line: line.box[0])
        out: list[PdfLine] = []
        for b in lines:
            for i, a in enumerate(out):
                high = max(a.box[3] - a.box[2], b.box[3] - b.box[2])
                gap = b.box[0] - a.box[1]
                shared = min(a.box[3], b.box[3]) - max(a.box[2], b.box[2])
                if -0.1 * high < gap < 0.6 * high and shared > 0.5 * min(a.box[3] - a.box[2], b.box[3] - b.box[2]):
                    b.letters[0].space = gap > 0.2 * high
                    joined = self.line(a.letters + b.letters, shapes)
                    if joined:
                        out[i] = joined
                        break
            else:
                out.append(b)
        return out

    @staticmethod
    def apart(lines: list[PdfLine]) -> tuple[list[PdfLine], list[PdfLine]]:
        """The lines that touch no other one, and those that do, as in formulas."""
        if not lines:
            return [], []
        boxes = np.array([line.box for line in lines])
        high = boxes[:, 3] - boxes[:, 2]
        # Lines may be set so close that their boxes touch, but not much more.
        inner = np.stack([boxes[:, 0], boxes[:, 1], boxes[:, 2] + 0.2 * high, boxes[:, 3] - 0.2 * high], 1)
        out = [], []
        for i, line in enumerate(lines):
            hit = (inner[:, 0] < inner[i, 1]) & (inner[:, 1] > inner[i, 0]) & (inner[:, 2] < inner[i, 3]) & (inner[:, 3] > inner[i, 2])
            hit[i] = False
            out[int(hit.any())].append(line)
        return out


class Shapes:
    """How high the letters of each font are, in ems."""

    def __init__(self, letters: list[Letter]):
        heights = defaultdict(lambda: defaultdict(list))
        for a in letters:
            kind = "d" if a.text in D else "x" if a.text in X else "p" if a.text in P else "H" if "A" <= a.text <= "Z" else "1" if a.text.isdigit() else ""
            if kind and a.size > 0:
                up, down = (a.y - a.box[2]) / a.size, (a.box[3] - a.y) / a.size
                heights[a.font][kind].append(down if kind == "p" else up)
        self.fonts = {font: {k: float(np.median(v)) for k, v in kinds.items()} for font, kinds in heights.items()}
        # Small capitals say that they are small letters, but an "x" is nearly as high as a "d".
        self.capitals = {f for f, k in self.fonts.items() if "x" in k and "d" in k and k["x"] > 0.93 * k["d"]}

    def span(self, font: str) -> tuple[float, float]:
        k = self.fonts.get(font, {})
        top = k.get("d") if font not in self.capitals else None
        if top is None:
            top = k["H"] * 1.04 if "H" in k else k["1"] * 1.07 if "1" in k else k["x"] * 1.48 if "x" in k else 0.72
        bottom = k.get("p") or 0.3 * top
        return (top, bottom) if 0.4 < top < 1.2 and 0.05 < bottom < 0.5 else (0.72, 0.21)
