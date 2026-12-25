# SPDX-License-Identifier: Apache-2.0
"""Finds pages that are nothing but one JPEG image, as most scanners make them.

The engine reads such an image itself, in a fraction of the time that PDFium takes to draw it. A
page has to be drawn if anything else could be seen on it, or if the image isn't shown as it is.
"""

import ctypes
import mmap
import re

from pdfium import IMAGE, INVISIBLE, TEXT, ImageFacts, Matrix, Rect

# How far the image's edges may be from the page's, in pixels of the page.
LOOSE = 4
# Color spaces whose numbers are grey levels, or red, green and blue: PDFium's numbers for
# DeviceGray, CalGray and ICCBased, and for DeviceRGB, CalRGB and ICCBased.
PLAIN = {1: (1, 4, 7), 3: (2, 5, 7)}
# What changes how an image looks, or hides a part of it. A # could hide such a name.
CHANGES = re.compile(rb"/(SMask|Mask|ImageMask|Decode|Matte|ColorTransform|SMaskInData|OC)\b|#")


class Scans:
    def __init__(self, pdf, path):
        self.pdf, self.path = pdf, path
        self.file, self.near = None, 0

    def close(self):
        if self.file is not None:
            self.file.close()

    def find(self, page, size, dpi):
        """The page's JPEG file and its width and height, or None if the page has to be drawn."""
        pdf = self.pdf
        if pdf.page_GetRotation(page) != 0 or pdf.page_GetAnnotCount(page) > 0:
            return None
        image = self.last_image(page)
        if image is None or not self.is_whole(page, image, 72 / dpi * LOOSE):
            return None
        name = ctypes.create_string_buffer(16)
        if pdf.imageobj_GetImageFilterCount(image) != 1:
            return None
        pdf.imageobj_GetImageFilter(image, 0, name, 16)
        if name.value != b"DCTDecode":
            return None
        data = ctypes.create_string_buffer(pdf.imageobj_GetImageDataRaw(image, None, 0))
        pdf.imageobj_GetImageDataRaw(image, data, len(data))
        data = data.raw
        kind = jpeg_kind(data)
        if kind is None or self.is_changed(data):
            return None
        width, height, components = kind
        facts = ImageFacts()
        pdf.imageobj_GetImageMetadata(image, page, facts)
        return (data, width, height) if facts.colorspace in PLAIN[components] else None

    def last_image(self, page):
        """The image that is drawn over all else, except for the invisible text of a page that
        another engine has read."""
        pdf = self.pdf
        for i in reversed(range(pdf.page_CountObjects(page))):
            item = pdf.page_GetObject(page, i)
            kind = pdf.pageobj_GetType(item)
            if kind == IMAGE:
                return item
            if kind != TEXT or pdf.textobj_GetTextRenderMode(item) != INVISIBLE:
                return None
        return None

    def is_whole(self, page, image, loose):
        """Whether the image fills the page, upright and with nothing cut off or shining through."""
        pdf, box, place = self.pdf, Rect(), Matrix()
        if not pdf.GetPageBoundingBox(page, box) or not pdf.pageobj_GetMatrix(image, place):
            return False
        if place.b or place.c or place.a <= 0 or place.d <= 0:
            return False
        sides = (place.e, place.f, place.e + place.a, place.f + place.d)
        page_sides = (box.left, box.bottom, box.right, box.top)
        if any(abs(a - b) > loose for a, b in zip(sides, page_sides)):
            return False
        if pdf.pageobj_HasTransparency(image):
            return False
        clip = pdf.pageobj_GetClipPath(image)
        paths = pdf.clippath_CountPaths(clip) if clip else 0
        return all(self.is_frame(clip, i, page_sides, loose) for i in range(paths))

    def is_frame(self, clip, path, sides, loose):
        """Whether a path of a clip is a rectangle around the page."""
        pdf = self.pdf
        count = pdf.clippath_CountPathSegments(clip, path)
        if not 4 <= count <= 5:
            return False
        x, y = ctypes.c_float(), ctypes.c_float()
        corners = set()
        for i in range(count):
            if not pdf.pathsegment_GetPoint(pdf.clippath_GetPathSegment(clip, path, i), x, y):
                return False
            corners.add((x.value, y.value))
        xs, ys = sorted({x for x, _ in corners}), sorted({y for _, y in corners})
        if len(corners) != 4 or len(xs) != 2 or len(ys) != 2:
            return False
        left, bottom, right, top = sides
        return (
            xs[0] <= left + loose and ys[0] <= bottom + loose
            and xs[1] >= right - loose and ys[1] >= top - loose
        )

    def is_changed(self, data):
        """Whether the PDF asks for more than to show the image as it is. PDFium doesn't tell, so
        this looks at what stands before the image in the file. If the same image is there twice,
        that is only one of them."""
        if self.file is None:
            with open(self.path, "rb") as file:
                self.file = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        start = self.place_of(data)
        if start is None:
            return True  # It is encrypted, or in some other way not there as it is.
        self.near = start
        before = self.file[max(0, start - 4096) : start]
        begin = before.rfind(b"obj")
        return begin < 0 or CHANGES.search(before, begin) is not None


    def place_of(self, data):
        """Where the image is in the file, or None."""
        # Images from one scanner begin alike, and white paper repeats itself. So look for the part
        # with the most different bytes.
        places = range(len(data) // 32, len(data) - 64, max(len(data) // 16, 1))
        place = max(places, key=lambda at: len(set(data[at : at + 64])), default=0)
        part = data[place : place + 64]
        for begin in (self.near, 0):
            at = begin - 1
            for _ in range(8):
                at = self.file.find(part, at + 1)
                if at < 0:
                    break
                start = at - place
                if start >= 0 and self.file[start : start + len(data)] == data:
                    return start
        return None


def jpeg_kind(data):
    """The width, height and number of components of a JPEG file that src/jpeg.rs reads, or None.
    In one with three components, the first has to be the grey image."""
    if data[:2] != b"\xff\xd8":
        return None
    at, frame, is_rgb, tables = 2, None, False, set()
    while at + 4 <= len(data) and data[at] == 0xFF:
        mark = data[at + 1]
        if mark == 0xFF:
            at += 1
            continue
        end = at + 2 + int.from_bytes(data[at + 2 : at + 4], "big")
        part = data[at + 4 : end]
        if mark in (0xC0, 0xC1) and frame is None:
            if len(part) < 6 or part[0] != 8 or part[5] not in (1, 3):
                return None
            if len(part) != 6 + 3 * part[5]:
                return None
            frame = part
        elif mark == 0xEE and part[:5] == b"Adobe" and len(part) >= 12:
            is_rgb = part[11] == 0
        elif mark == 0xDA:
            is_whole = frame and len(tables) == 2 and part[:1] == frame[5:6]
            return kind_of(frame, is_rgb) if is_whole else None
        elif mark in (0xC4, 0xDB):
            tables.add(mark)
        elif mark < 0xDD or mark in (0xDE, 0xDF):
            return None
        at = end
    return None


def kind_of(frame, is_rgb):
    height, width, count = *(int.from_bytes(frame[i : i + 2], "big") for i in (1, 3)), frame[5]
    sizes = [(frame[i] >> 4, frame[i] & 15) for i in range(7, len(frame), 3)]
    if not width or not height or any(not 1 <= side <= 2 for size in sizes for side in size):
        return None
    if count == 3:
        ids = bytes(frame[6::3])
        is_first_largest = all(sizes[0][k] >= size[k] for size in sizes for k in (0, 1))
        if is_rgb or ids == b"RGB" or not is_first_largest:
            return None
    return width, height, count
