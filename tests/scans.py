# SPDX-License-Identifier: Apache-2.0
"""Checks which pages the page source sends as the JPEG file that they are made of. If anything else
could be seen on a page, PDFium has to draw it. Needs pypdfium2.

    python tests/scans.py
"""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "page-source"))
from pdfium import Pdfium  # noqa: E402
from scans import Scans  # noqa: E402

WIDTH, HEIGHT = 194, 150  # points
SHOW = b"q 194 0 0 150 0 0 cm /I Do Q\n"
TEXT = b"BT /F 20 Tf %d Tr 20 50 Td (Some text) Tj ET\n"

# Name: whether the image stands for the page, what the page shows, and what else its dictionary,
# its resources and the image's dictionary have.
CASES = {
    "only the image": (True, SHOW, b"", b"", b""),
    "text under it": (True, TEXT % 0 + SHOW, b"", b"", b""),
    "invisible text": (True, SHOW + TEXT % 3, b"", b"", b""),
    "text on it": (False, SHOW + TEXT % 0, b"", b"", b""),
    "a line on it": (False, SHOW + b"10 10 m 90 90 l S\n", b"", b"", b""),
    "no image": (False, TEXT % 3, b"", b"", b""),
    "clip around the page": (True, b"0 0 194 150 re W n\n" + SHOW, b"", b"", b""),
    "clip in the page": (False, b"0 0 194 90 re W n\n" + SHOW, b"", b"", b""),
    "clip that is no rectangle": (
        False, b"0 0 m 194 0 l 194 150 l 90 90 l h W n\n" + SHOW, b"", b"", b"",
    ),
    "too small": (False, b"q 150 0 0 150 0 0 cm /I Do Q\n", b"", b"", b""),
    "half a point smaller": (True, b"q 193.5 0 0 149.5 0 0 cm /I Do Q\n", b"", b"", b""),
    "upside down": (False, b"q 194 0 0 -150 0 150 cm /I Do Q\n", b"", b"", b""),
    "on its side": (False, b"q 0 150 -194 0 194 0 cm /I Do Q\n", b"", b"", b""),
    "a turned page": (False, SHOW, b"/Rotate 90", b"", b""),
    "a cropped page": (False, SHOW, b"/CropBox[20 20 150 120]", b"", b""),
    "a note on the page": (
        False, SHOW, b"/Annots[<</Type/Annot/Subtype/Square/Rect[9 9 50 50]>>]", b"", b"",
    ),
    "half transparent": (False, b"/G gs\n" + SHOW, b"", b"/ExtGState<</G<</ca .5>>>>", b""),
    "other levels": (False, SHOW, b"", b"", b"/Decode[1 0 1 0 1 0]"),
    "a hidden name": (False, SHOW, b"", b"", b"/#44ecode[1 0 1 0 1 0]"),
    "a mask": (False, SHOW, b"", b"", b"/Mask[0 9 0 9 0 9]"),
    "options that change nothing": (True, SHOW, b"", b"", b"/DecodeParms<<>>/Intent/Perceptual"),
}


def image_of(i):
    """The same image for each page, but with other bytes after its end."""
    return (ROOT / "tests/fixtures/jpeg/color.jpg").read_bytes() + b"%d" % i


def make_pdf(cases):
    """A PDF with a page for each case."""
    out, places = bytearray(b"%PDF-1.7\n"), []

    def add(body):
        places.append(len(out))
        out.extend(b"%d 0 obj\n%b\nendobj\n" % (len(places), body))

    def stream(dictionary, data):
        add(b"<<%b/Length %d>>stream\n%b\nendstream" % (dictionary, len(data), data))

    kids = b" ".join(b"%d 0 R" % (3 + 3 * i) for i in range(len(cases)))
    add(b"<</Type/Catalog/Pages 2 0 R>>")
    add(b"<</Type/Pages/Count %d/Kids[%b]>>" % (len(cases), kids))
    for i, (_, content, page, resources, image) in enumerate(cases):
        n = len(places) + 1
        font = b"/Font<</F<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>"
        resources = b"<</XObject<</I %d 0 R>>%b%b>>" % (n + 2, font, resources)
        add(
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Contents %d 0 R/Resources%b%b>>"
            % (WIDTH, HEIGHT, n + 1, resources, page)
        )
        stream(b"", content)
        kind = b"/Type/XObject/Subtype/Image/Width 97/Height 75/BitsPerComponent 8"
        stream(kind + b"/ColorSpace/DeviceRGB/Filter/DCTDecode" + image, image_of(i))
    start = len(out)
    table = b"".join(b"%010d 00000 n \n" % place for place in places)
    size = len(places) + 1
    out += b"xref\n0 %d\n0000000000 65535 f \n%b" % (size, table)
    out += b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (size, start)
    return bytes(out)


def main():
    pdf, is_good = Pdfium(), True
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder, "cases.pdf"))
        Path(path).write_bytes(make_pdf(CASES.values()))
        document, scans = pdf.open(path), Scans(pdf, path)
        for i, (name, (expected, *_)) in enumerate(CASES.items()):
            page = pdf.LoadPage(document, i)
            size = pdf.GetPageWidthF(page), pdf.GetPageHeightF(page)
            scan = scans.find(page, size, 200)
            if (scan is not None) != expected or scan and scan != (image_of(i), 97, 75):
                is_good = False
                print(f"FAILED: a page with {name}: {'found' if scan else 'not found'}")
            pdf.ClosePage(page)
    if is_good:
        print(f"{len(CASES)} pages are sent as they should be")
    sys.exit(not is_good)


if __name__ == "__main__":
    main()
