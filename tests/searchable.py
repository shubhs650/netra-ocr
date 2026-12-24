# SPDX-License-Identifier: Apache-2.0
"""Opens the PDFs that tests/pdf.rs has added text to, with PDFium: the new text has to be in its
place, and old invisible text gone if it was to be replaced.

    python tests/searchable.py FOLDER
"""

import ctypes
import sys
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as raw

NEW = ["New", "goes", "up", "µm"]
OLD = ["old", "older"]


def words(page):
    text = page.get_textpage().get_text_range()
    return [word.rstrip("?") for word in text.split()]


def place(page, text, width, height):
    """Where a text is on the page as it is shown, in pixels of an image of this size."""
    textpage = page.get_textpage()
    first = textpage.search(text).get_next()[0]
    x, y = ctypes.c_int(), ctypes.c_int()
    corners = []
    for i in range(first, first + len(text)):
        left, bottom, right, top = textpage.get_charbox(i, loose=True)
        for corner in ((left, top), (right, bottom)):
            raw.FPDF_PageToDevice(page.raw, 0, 0, width, height, 0, *corner, x, y)
            corners.append((x.value, y.value))
    xs, ys = zip(*corners)
    return min(xs), min(ys), max(xs), max(ys)


def check(page, number, is_replaced):
    found = words(page)
    # The last page had no content. The second had it twice, but PDFium leaves out the same text in
    # the same place.
    times = 0 if number == 3 else 1
    assert found.count("seen") == times, found
    for word in OLD:
        assert found.count(word) == (0 if is_replaced else times), found
    # A page that has invisible text stays as it is, unless that is to be replaced.
    has_new = is_replaced or times == 0
    assert sorted(set(found) & set(NEW)) == (NEW if has_new else []), found
    if has_new:
        size = (556, 556 if number == 0 else 834)
        for word, box in (("New", (100, 90, 160, 120)), ("goes", (100, 201, 160, 232))):
            own = place(page, word, *size)
            assert all(abs(a - b) <= 3 for a, b in zip(own, box)), (word, own)


def main():
    files = sorted(Path(sys.argv[1]).glob("*.pdf"))
    assert files
    for file in files:
        document = pdfium.PdfDocument(file)
        assert len(document) == 4, file
        for number, page in enumerate(document):
            try:
                check(page, number, file.stem.endswith("-replaced"))
            except AssertionError as error:
                sys.exit(f"FAILED: {file}, page {number + 1}: {error}")
    print(f"PDFium finds the text of {len(files)} searchable PDFs in its place")


if __name__ == "__main__":
    main()
