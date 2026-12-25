# SPDX-License-Identifier: Apache-2.0
"""Turns the pages of a PDF into messages for the engine, whose format is in docs/PIPE.md.

A page with a sound text layer becomes words, and any other grey pixels. page_source.py and spawn.py
have the processes that do this.
"""

import ctypes
import math
import mmap
import os
import struct
import sys

from pdfium import COLOR_BITMAP, GREY_BITMAP, WITH_ANNOTATIONS, Pdfium, PdfiumError
from scans import Scans
from text_layer import sound_words

GREY, WORDS, FAILED, END, JPEG, REFUSED, BOTH = 1, 2, 3, 4, 5, 6, 7
MAX_SIDE = 20_000
MAX_PIXELS = 100_000_000
# A page buffer up to this size is kept for the next page.
KEPT_BYTES = 32 << 20
MAX_COLOR_BYTES = 128 << 20


class Options:
    file = password = pages = list = None
    dpi, jobs, ocr_all, with_pixels, with_colors = 200, 1, False, False, False


def message(kind, turn, page=0, width=0, height=0, stride=0, dpi=0, length=0, has_colors=False):
    sizes = (turn, page, width, height, stride, dpi, length, has_colors)
    return struct.pack("<4sHHIIIIIIQB23x", b"NPG1", 1, kind, *sizes)


def fitting_dpi(width, height, dpi):
    """The most dots per inch, up to `dpi`, that keep a huge page within the engine's limits."""
    inches = (max(width, 1e-3) / 72, max(height, 1e-3) / 72)
    dpi = min(dpi, (MAX_SIDE - 1) / inches[0], (MAX_SIDE - 1) / inches[1])
    dpi = min(dpi, (MAX_PIXELS / (inches[0] * inches[1])) ** 0.5)
    return max(1, int(dpi))


class Refused(Exception):
    """Why no page of a file can come."""


class Pages:
    """The pages of one PDF at a time, which is `options.file`."""

    def __init__(self, pdf, options):
        self.pdf, self.options = pdf, options
        self.document = self.scans = None
        self.pixels = [None, None]  # grey, and in color

    def open(self):
        """Opens the file, instead of the one before, and returns how many pages it has."""
        pdf, file, wanted = self.pdf, self.options.file, self.options.pages
        if self.document:
            self.scans.close()
            pdf.CloseDocument(self.document)
            self.document = None
        self.scans = Scans(pdf, file)
        try:
            self.document = pdf.open(file, self.options.password)
        except PdfiumError as error:
            raise Refused(f"can't open {file}: {error}") from None
        total = pdf.GetPageCount(self.document)
        if not chosen(wanted, total):
            has = "1 page" if total == 1 else f"{total} pages"
            raise Refused(f"{file} has {has}, and none of them is in --pages {wanted}")
        return total

    def message(self, turn, index):
        """The parts of the message for one page, also if it can't be drawn."""
        try:
            return self.draw(turn, index)
        except (PdfiumError, ValueError, MemoryError, OSError) as error:
            if str(error).startswith("exception: "):
                raise  # On Windows, ctypes makes this of a crash in PDFium.
            return failure(turn, index, error)

    def draw(self, turn, index):
        """The message for one page."""
        pdf, options = self.pdf, self.options
        page = pdf.LoadPage(self.document, index)
        if not page:
            raise PdfiumError("PDFium can't load the page")
        try:
            size = pdf.GetPageWidthF(page), pdf.GetPageHeightF(page)
            dpi = fitting_dpi(*size, options.dpi)
            if not options.ocr_all:
                width, height = whole_size(size, dpi)
                payload = self.words(page, size, dpi)
                if payload is not None and options.with_pixels:
                    pixels = self.grey(page, width, height)
                    length = 4 + len(payload) + len(pixels)
                    colors = self.colors(page, width, height)
                    start = message(BOTH, turn, index, width, height, width, dpi, length, bool(colors))
                    return start, struct.pack("<I", len(payload)), payload, pixels, *colors
                if payload is not None:
                    return message(WORDS, turn, index, width, height, 0, dpi, len(payload)), payload
            scan = self.scans.find(page, size, dpi)
            if scan:
                data, *sides = scan
                (width, height), dpi = scan_size(sides, size, dpi)
                colors = self.colors(page, width, height)
                start = message(JPEG, turn, index, width, height, 0, dpi, len(data), bool(colors))
                return start, data, *colors
            width, height = drawn_size(size, dpi)
            pixels, colors = self.grey(page, width, height), self.colors(page, width, height)
            start = message(GREY, turn, index, width, height, width, dpi, len(pixels), bool(colors))
            return start, pixels, *colors
        finally:
            pdf.ClosePage(page)

    def words(self, page, size, dpi):
        """The page's text layer, or None if it isn't sound."""
        words = sound_words(self.pdf, page, *whole_size(size, dpi))
        if words is None:
            return None
        payload = bytearray()
        for *place, word in words:
            word = word.encode()
            payload += struct.pack("<7I", *place, len(word)) + word
        return payload

    def grey(self, page, width, height):
        # With FPDF_GRAYSCALE, PDFium would turn each color of an image to grey one by one, which
        # takes several times as long. Drawing into a grey image does the same.
        return self.drawn(page, width, height, 0)

    def colors(self, page, width, height):
        """The page in color at half its size, if pictures are wanted, for the end of a message."""
        width, height = (width + 1) // 2, (height + 1) // 2
        if not self.options.with_colors or 3 * width * height > MAX_COLOR_BYTES:
            return []
        return [self.drawn(page, width, height, 1)]

    def drawn(self, page, width, height, is_colored):
        """The page's image, in memory that the next page uses again."""
        row = width * (3 if is_colored else 1)
        pdf, size = self.pdf, row * height
        pixels = self.pixels[is_colored]
        if pixels is None or not size <= len(pixels) <= max(size, KEPT_BYTES):
            pixels = self.pixels[is_colored] = mmap.mmap(-1, max(size, 1))
        address = ctypes.addressof(ctypes.c_char.from_buffer(pixels))
        ctypes.memset(address, 255, size)
        form = COLOR_BITMAP if is_colored else GREY_BITMAP
        bitmap = pdf.bitmap_CreateEx(width, height, form, address, row)
        if not bitmap:
            raise PdfiumError("PDFium can't make an image of this size")
        pdf.RenderPageBitmap(bitmap, page, 0, 0, width, height, 0, WITH_ANNOTATIONS)
        pdf.bitmap_Destroy(bitmap)
        return memoryview(pixels)[:size]


def whole_size(size, dpi):
    return [min(MAX_SIDE, max(1, round(side * dpi / 72))) for side in size]


def drawn_size(size, dpi):
    return [math.ceil(side * dpi / 72) for side in size]


def scan_size(sides, size, dpi):
    """The width, height and dots per inch for a page that is an image with these sides. More than
    the image has would only be slower."""
    own = max(side / inches * 72 for side, inches in zip(sides, size))
    if own >= dpi:
        return drawn_size(size, dpi), dpi
    has_square_pixels = min(side / inches * 72 for side, inches in zip(sides, size)) > 0.98 * own
    dpi = max(1, round(own))
    return sides if has_square_pixels else drawn_size(size, own), dpi


def failure(turn, page, reason):
    reason = shortened(str(reason))
    return message(FAILED, turn, page, length=len(reason)), reason


def refusal(reason):
    """The last message if no more pages can come. The engine shows the reason to the user."""
    reason = shortened(str(reason))
    return message(REFUSED, 0, length=len(reason)), reason


def shortened(text):
    # The name of a file may have bytes that aren't UTF-8.
    return text.encode(errors="replace")[:4000].decode(errors="ignore").encode()


def chosen(text, total):
    """Page indices from text such as 1-3,7 or 5-, or all."""
    if not text:
        return range(total)
    pages = set()
    for part in text.split(","):
        first, dash, last = part.partition("-")
        end = int(last or first) if last or not dash else total
        pages.update(range(int(first) - 1, min(end, total)))
    return sorted(p for p in pages if 0 <= p < total)


def options_from(arguments):
    """Reads the command line. `argparse` would take longer to load than some pages to draw."""
    options, rest = Options(), iter(arguments)
    files = []
    for argument in rest:
        if argument == "--":
            files += rest
        elif argument == "--ocr-all":
            options.ocr_all = True
        elif argument == "--with-colors":
            options.with_colors = True
        elif argument == "--with-pixels":
            options.with_pixels = True
        elif argument in ("--dpi", "--jobs", "--password", "--pages", "--list"):
            value = next(rest, None)
            if value is None:
                raise ValueError(f"{argument} needs a value")
            if argument in ("--dpi", "--jobs"):
                value = int(value)
            setattr(options, argument[2:], value)
        elif argument.startswith("-"):
            raise ValueError(f"unknown option '{argument}'")
        else:
            files.append(argument)
    if len(files) != (options.list is None) or options.dpi < 1 or not 1 <= options.jobs <= 1024:
        raise ValueError("it takes one file, and a dpi and jobs of at least 1")
    chosen(options.pages, 0)
    options.file = files[0] if files else None
    return options


def check_file(name):
    if not os.path.isfile(name):
        reason = "it isn't a file" if os.path.exists(name) else "there is no such file"
        raise Refused(f"can't open {name}: {reason}")


def load_pdfium():
    try:
        return Pdfium()
    except (ImportError, OSError, AttributeError):
        how = f"Install it with: {sys.executable} -m pip install -U pypdfium2"
        raise Refused(f"PDFium is missing or too old. {how}") from None
