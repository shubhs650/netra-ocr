# SPDX-License-Identifier: Apache-2.0
"""Reads pages with a colored picture between two paragraphs with `ocr`. The picture has to come out
upright, in its place and in its colors, from pages that are turned or tilted too, and from those
with and without text of their own.

    python tests/pictures.py
"""

import base64
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from made_pdf import MadePdf  # noqa: E402

WIDTH, HEIGHT = 612, 792  # the page in points
LEFT, BOTTOM, ACROSS, UP = 150, 380, 300, 200  # the picture
# Red, green, blue and yellow, as its quarters from the top left on.
COLORS = [(200, 40, 40), (30, 150, 60), (40, 60, 190), (230, 200, 40)]
LINES = [
    b"The pump runs at full speed for as long as the valve stays open and",
    b"the water in the tank is above the lower mark. When it falls below",
    b"that mark, the pump stops at once and a red lamp lights up.",
]
# Name: quarters that the page is turned by, degrees that its content is tilted by.
PAGES = {"upright": (0, 0), "on its side": (1, 0), "upside down": (2, 0), "tilted": (0, 1.5)}
NEAR_POINTS = 9  # the finder sees tiles of 2 mm
NEAR_COLOR = 12


def make_pdf() -> bytes:
    made = MadePdf([5 + 2 * i for i in range(len(PAGES))])
    made.add(b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>")
    top, low = (bytes(a) * 30 + bytes(b) * 30 for a, b in (COLORS[:2], COLORS[2:]))
    kind = b"/Type/XObject/Subtype/Image/Width 60/Height 40/BitsPerComponent 8/ColorSpace/DeviceRGB"
    made.stream(kind, top * 20 + low * 20)
    for i, (turn, tilt) in enumerate(PAGES.values()):
        text = b"".join(b"(%b) Tj T* " % line for line in LINES)
        paragraphs = b"".join(b"BT /F 13 Tf 16 TL 90 %d Td %b ET " % (y, text) for y in (680, 320))
        c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
        around = (WIDTH / 2 * (1 - c) + HEIGHT / 2 * s, HEIGHT / 2 * (1 - c) - WIDTH / 2 * s)
        tilted = b"%f %f %f %f %f %f cm " % (c, s, -s, c, *around)
        image = b"q %d 0 0 %d %d %d cm /I Do Q" % (ACROSS, UP, LEFT, BOTTOM)
        made.add(
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Rotate %d/Contents %d 0 R"
            b"/Resources<</Font<</F 3 0 R>>/XObject<</I 4 0 R>>>>>>"
            % (WIDTH, HEIGHT, 90 * turn, 6 + 2 * i)
        )
        made.stream(b"", tilted + paragraphs + image)
    return made.finish()


def ocr(*arguments) -> bytes:
    environment = os.environ | {"NETRA_PYTHON": sys.executable}
    return subprocess.run([ROOT / "ocr", *arguments], check=True, capture_output=True, env=environment).stdout


def colors_of(jpeg: bytes, width: int, height: int) -> list[tuple]:
    """The colors in the middle of the picture's quarters, as PDFium shows them."""
    made = MadePdf([3])
    page = b"/MediaBox[0 0 %d %d]/Contents 4 0 R/Resources<</XObject<</I 5 0 R>>>>" % (width, height)
    made.add(b"<</Type/Page/Parent 2 0 R%b>>" % page)
    made.stream(b"", b"%d 0 0 %d 0 0 cm /I Do" % (width, height))
    kind = b"/Type/XObject/Subtype/Image/Width %d/Height %d/BitsPerComponent 8" % (width, height)
    made.stream(kind + b"/ColorSpace/DeviceRGB/Filter/DCTDecode", jpeg)
    shown = pdfium.PdfDocument(made.finish())[0].render(scale=1, rev_byteorder=True)
    channels = len(shown.buffer) // shown.stride and shown.n_channels
    places = [(x, y) for y in (height // 4, 3 * height // 4) for x in (width // 4, 3 * width // 4)]
    pixels = bytes(shown.buffer)
    return [tuple(pixels[y * shown.stride + x * channels :][:3]) for x, y in places]


def size_of(jpeg: bytes) -> tuple[int, int]:
    start = jpeg.index(b"\xff\xc0")
    return int.from_bytes(jpeg[start + 7 : start + 9]), int.from_bytes(jpeg[start + 5 : start + 7])


def check(pdf: Path, folder: Path, *options):
    page = ocr(pdf, "--format", "html", *options).decode()
    found = re.findall(r'<figure data-page="(\d+)"><img [^>]*base64,([^"]+)">', page)
    assert [int(number) for number, _ in found] == list(range(1, len(PAGES) + 1)), "a picture on each page"
    files = [base64.b64decode(file) for _, file in found]
    for name, file in zip(PAGES, files):
        width, height = size_of(file)
        points = 72 / 200
        assert abs(width * points - ACROSS) < 2 * NEAR_POINTS, (name, "is %d wide" % width)
        assert abs(height * points - UP) < 2 * NEAR_POINTS, (name, "is %d high" % height)
        for one, two in zip(colors_of(file, width, height), COLORS):
            assert max(abs(a - b) for a, b in zip(one, two)) <= NEAR_COLOR, (name, one, two)

    pages = json.loads(ocr(pdf, "--format", "json", *options))["pages"]
    box = next(block["box"] for block in pages[0]["blocks"] if block["role"] == "picture")
    expected = [LEFT, HEIGHT - BOTTOM - UP, LEFT + ACROSS, HEIGHT - BOTTOM]
    assert all(abs(v * 72 / 200 - w) < NEAR_POINTS for v, w in zip(box, expected)), box
    roles = [block["role"] for block in pages[0]["blocks"]]
    assert roles == ["text", "picture", "text"], roles

    ocr(pdf, "--output", folder / "new.docx", *options)  # the name tells the format
    with zipfile.ZipFile(folder / "new.docx") as file:
        assert file.testzip() is None
        assert [file.read(f"word/media/picture{i + 1}.jpg") for i in range(len(PAGES))] == files


def main():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        pdf = folder / "pictures.pdf"
        pdf.write_bytes(make_pdf())
        check(pdf, folder)
        check(pdf, folder, "--ocr-all")
        # A folder's files are read together.
        (folder / "new").mkdir()
        ocr(folder, "--output", folder / "new", "--format", "html")
        read = (folder / "new" / "pictures.html").read_text()
        assert read.count("<figure") == len(PAGES), "pictures from a folder"
    print(f"the pictures of {len(PAGES)} pages are in their place and colors")


if __name__ == "__main__":
    main()
