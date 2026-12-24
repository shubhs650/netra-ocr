# SPDX-License-Identifier: Apache-2.0
"""What the tags of a PDF page say about its structure.

Tagged PDFs, such as those that public bodies have to publish for blind readers, name the headings,
paragraphs, lists and tables, and link each to its text:

    page = read_tags(document, number, dpi)
    page.words      each with its box in the page's image and the number of its element, or -1
    page.elements   each with its kind, its parent's number and what the PDF says about a cell

Text without an element is decoration, such as a running head.
"""

import ctypes
from dataclasses import dataclass, field

import pypdfium2.raw as raw

DEEPEST = 40
# The private languages with which `make_documents.py` marks what Chromium has no tag for.
MARKS = {"x-note": "Note", "x-caption": "Caption", "x-contents": "TOCI", "x-formula": "Formula"}
MOST = 20_000  # elements of one page


@dataclass
class Element:
    kind: str
    parent: int
    row_span: int = 1
    column_span: int = 1


@dataclass
class TaggedWord:
    text: str
    box: list[float]  # left, top, right, bottom
    element: int
    size: float = 0.0
    font: str = ""


@dataclass
class TaggedPage:
    width: int
    height: int
    words: list[TaggedWord] = field(default_factory=list)
    elements: list[Element] = field(default_factory=list)

    def path(self, number: int) -> list[int]:
        """The element and all that it is in, from the inside."""
        found = []
        while number >= 0:
            found.append(number)
            number = self.elements[number].parent
        return found


def _text(function, *handles) -> str:
    size = function(*handles, None, 0)
    if size <= 2:
        return ""
    buffer = ctypes.create_string_buffer(size)
    function(*handles, buffer, size)
    return buffer.raw[: size - 2].decode("utf-16-le", "replace")


def _spans(element) -> tuple[int, int]:
    spans = {"RowSpan": 1, "ColSpan": 1}
    value = ctypes.c_float()
    for i in range(raw.FPDF_StructElement_GetAttributeCount(element)):
        attributes = raw.FPDF_StructElement_GetAttributeAtIndex(element, i)
        for name in spans:
            got = raw.FPDF_StructElement_Attr_GetValue(attributes, name.encode())
            if got and raw.FPDF_StructElement_Attr_GetNumberValue(got, value):
                spans[name] = max(1, min(int(value.value), 100))
    return spans["RowSpan"], spans["ColSpan"]


def _elements(page):
    """The elements in their order, and which one each marked piece of content belongs to."""
    elements, owner = [], {}
    tree = raw.FPDF_StructTree_GetForPage(page)
    if not tree:
        return elements, owner

    def visit(handle, parent, depth):
        if not handle or depth > DEEPEST or len(elements) >= MOST:
            return
        kind = _text(raw.FPDF_StructElement_GetType, handle)
        kind = MARKS.get(_text(raw.FPDF_StructElement_GetLang, handle), kind)
        me = len(elements)
        spans = _spans(handle) if kind in ("TD", "TH") else (1, 1)
        elements.append(Element(kind, parent, *spans))
        for i in range(raw.FPDF_StructElement_CountChildren(handle)):
            child = raw.FPDF_StructElement_GetChildAtIndex(handle, i)
            if child:
                visit(child, me, depth + 1)
            else:
                content = raw.FPDF_StructElement_GetChildMarkedContentID(handle, i)
                if content >= 0:
                    owner.setdefault(content, me)
        for i in range(max(0, raw.FPDF_StructElement_GetMarkedContentIdCount(handle))):
            content = raw.FPDF_StructElement_GetMarkedContentIdAtIndex(handle, i)
            if content >= 0:
                owner.setdefault(content, me)

    for i in range(raw.FPDF_StructTree_CountChildren(tree)):
        visit(raw.FPDF_StructTree_GetChildAtIndex(tree, i), -1, 0)
    raw.FPDF_StructTree_Close(tree)
    return elements, owner


def read_tags(document, number: int, dpi: float) -> TaggedPage:
    page = document[number]
    width, height = (round(side * dpi / 72) for side in page.get_size())
    out = TaggedPage(width, height)
    out.elements, owner = _elements(page.raw)
    text = raw.FPDFText_LoadPage(page.raw)
    left, right, bottom, top = sides = [ctypes.c_double() for _ in range(4)]
    refs = [ctypes.byref(side) for side in sides]
    x, y = ctypes.c_int(), ctypes.c_int()
    name = ctypes.create_string_buffer(256)
    objects = {}
    word = None
    for i in range(raw.FPDFText_CountChars(text)):
        code = raw.FPDFText_GetUnicode(text, i)
        code = 45 if code in (2, 0xFFFE) else code
        if code <= 32 or chr(code).isspace():
            word = None
            continue
        if raw.FPDFText_IsGenerated(text, i) == 1 and code != 45:
            continue
        if not raw.FPDFText_GetCharBox(text, i, *refs):
            continue
        item = raw.FPDFText_GetTextObject(text, i)
        key = ctypes.addressof(item.contents) if item else 0
        if key not in objects:
            content = raw.FPDFPageObj_GetMarkedContentID(item) if item else -1
            mode = raw.FPDFTextObj_GetTextRenderMode(item) if item else 0
            objects[key] = (owner.get(content, -1), mode == 3)
        element, is_hidden = objects[key]
        if is_hidden:
            continue
        corners = []
        for px, py in ((left.value, top.value), (right.value, bottom.value)):
            raw.FPDF_PageToDevice(page.raw, 0, 0, width * 8, height * 8, 0, px, py, x, y)
            corners.append((x.value / 8, y.value / 8))
        (x0, y0), (x1, y1) = corners
        box = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
        # A new line can start without a space, and PDFs also draw words in several goes.
        if word and (word.element != element or abs(box[1] - word.box[1]) > 40 or box[0] < word.box[2] - 20):
            word = None
        if word is None:
            length = raw.FPDFText_GetFontInfo(text, i, name, 256, None)
            font = name.raw[: max(length - 1, 0)].decode("utf-8", "replace")
            word = TaggedWord("", box, element, raw.FPDFText_GetFontSize(text, i), font)
            out.words.append(word)
        word.text += chr(code)
        a = word.box
        word.box = [min(a[0], box[0]), min(a[1], box[1]), max(a[2], box[2]), max(a[3], box[3])]
    raw.FPDFText_ClosePage(text)
    return out
