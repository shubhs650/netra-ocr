# SPDX-License-Identifier: Apache-2.0
"""Checks the words that the page source takes from a page's text layer, with text that is turned in
all ways, by itself or with its page. Needs pypdfium2.

    python tests/text_layers.py
"""

import struct
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "page-source"))
import pages  # noqa: E402
import text_layer  # noqa: E402
from made_pdf import MadePdf  # noqa: E402
from pdfium import Pdfium  # noqa: E402

LONG, SHORT = 220, 150  # the page's sides in points
LINES = ["The first line of all", "A second, with CO₂", "10⁻³ × 12.5 mm²", "And the last one"]
# How to place upright content on a page so that it is turned clockwise by 0 to 3 quarters.
TURNS = [b"1 0 0 1 0 0", b"0 -1 1 0 0 220", b"-1 0 0 -1 220 150", b"0 1 -1 0 150 0"]
NEAR = 3  # pixels that ink may be outside the boxes
INK = 128


def shown(line):
    """What prints a line, whose small digits are normal ones that stand higher or lower."""
    small = {c: (b"5", plain) for c, plain in zip("²³⁻", "23-")} | {"₂": (b"-2", "2")}
    parts = []
    for c in line:
        rise, plain = small.get(c, (b"0", c))
        size = 9 if c in small else 14
        parts.append(b"/F %d Tf %b Ts (%b) Tj" % (size, rise, plain.encode("cp1252")))
    return b" ".join(parts)


def show(lines, x, y):
    moves = b" ".join(b"%b T*" % shown(line) for line in lines)
    return b"BT /F 14 Tf 16 TL %d %d Td %b ET\n" % (x, y, moves)


OUTSIDE = show(["Text that is left", "of the page"], -200, 90) + show(["and below it"], 20, -40)
# Name: turns of the text, turns of the page, the page's content, and the lines that it has.
CASES = {
    f"text turned by {text} and page by {page}": (text, page, show(LINES, 20, 110), LINES)
    for text in range(4)
    for page in range(4)
}
CASES["text outside the page too"] = (0, 0, OUTSIDE + show(LINES, 20, 110), LINES)
CASES["only text outside the page"] = (0, 0, OUTSIDE, None)


def make_pdf(cases):
    made = MadePdf([3 + 2 * i for i in range(len(cases))])
    for i, (text, page, content, _) in enumerate(cases):
        sides = (SHORT, LONG) if text % 2 else (LONG, SHORT)
        made.add(
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Rotate %d/Contents %d 0 R"
            b"/Resources<</Font<</F<</Type/Font/Subtype/Type1/BaseFont/Helvetica/Encoding/WinAnsiEncoding>>>>>>>>"
            % (*sides, 90 * page, 4 + 2 * i)
        )
        made.stream(b"", b"%b cm\n%b" % (TURNS[text], content))
    return made.finish()


def words_in(payload):
    at, words = 0, []
    while at < len(payload):
        *place, length = struct.unpack_from("<7I", payload, at)
        words.append((*place, bytes(payload[at + 28 : at + 28 + length])))
        at += 28 + length
    return words


def fault(child, i, lines):
    """What is wrong with the page, or None."""
    header, payload = child.draw(0, i)
    kind = struct.unpack_from("<H", header, 6)[0]
    if lines is None:
        return None if kind == pages.GREY else "is not drawn"
    if kind != pages.WORDS:
        return "is not sound"
    words = words_in(payload)
    found = [b" ".join(w[-1] for w in words if w[1] == i) for i in range(words[-1][1] + 1)]
    found = [line.decode() for line in found]
    if found != lines:
        return f"has other lines: {found}"
    if any(w[0] != 0 for w in words):
        return "has more than one block"

    # The boxes have all the ink, and each has some.
    child.options.ocr_all = True
    header, pixels = child.draw(0, i)
    width, height = struct.unpack_from("<II", header, 16)  # up to one pixel more than before
    child.options.ocr_all = False
    page = bytearray(pixels[: width * height])
    for _, _, left, top, right, bottom, word in words:
        is_blank = True
        for y in range(max(top - NEAR, 0), min(bottom + NEAR, height)):
            row = slice(y * width + max(left - NEAR, 0), y * width + min(right + NEAR, width))
            is_blank = is_blank and min(page[row]) > INK
            page[row] = b"\xff" * (row.stop - row.start)
        if is_blank:
            return f"has nothing where {word} should be"
    return "has ink outside the boxes" if min(page) < INK else None


# Whether letters are taken for those of words.
LETTERS = {
    "Czech": (True, "Tato směrnice zajišťuje, že příslušné orgány členských států mohou účinně vymáhat požadavky. "),
    "Finnish": (True, "Tämä asetus tulee voimaan kahdentenakymmenentenä päivänä sen jälkeen, kun se on julkaistu. "),
    "Vietnamese": (True, "Tất cả mọi người sinh ra đều được tự do và bình đẳng về nhân phẩm và quyền lợi. "),
    "Russian": (True, "Все люди рождаются свободными и равными в своём достоинстве и правах. "),
    "Russian in an old font": (False, "Âñå ëþäè ðîæäàþòñÿ ñâîáîäíûìè è ðàâíûìè â ñâî¸ì äîñòîèíñòâå. "),
    "a shifted font": (False, "Cnn jwocp dgkpiu ctg dqtp htgg cpf gswcn kp fkipkva cpf tkijvu. "),
}
# Whether Hindi has the characters that it prints. PDFs have all of these.
HINDI = {
    "Hindi": (True, "भारत सरकार ने इस योजना के लिए राज्यों को दो हजार करोड़ रुपये दिए हैं और नियम भी बनाए हैं। "),
    "Hindi with signs apart or twice": (True, "भारत सरकार ने इस योजना के लिए राज्य ों को नहीीं, बल््कि किसान ों को दो हजार रुपये दिए हैैं। "),
    "Hindi with letters twice": (True, "भारतीय संस्ककृति और हिन्ददी साहित्यय का अध्ययन विश्वविद्यालय में किसान ों के लिए नहीं, बल्ककि सब के लिए है। "),
    "Hindi with one shape for another": (False, "भारत सरकार ने इस योजना के तलए राज्यों को दो हजार करोड़ रुपये तदए हैं और तनयम भी बनाए हैं। "),
    "Hindi without its signs": (False, "भरत सरकर न इस यजन क लए रज्य क द हजर करड़ रपय दए ह और नयम भ बनए ह। "),
    "Hindi in an old font": (False, "Hkkjr ljdkj us bl ;kstuk ds fy, jkT;ksa dks nks gtkj djksM+ #i;s fn, gSa vkSj fu;e Hkh cuk, gSaA "),
}


def main():
    pdf, is_good = Pdfium(), True
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder, "cases.pdf"))
        Path(path).write_bytes(make_pdf(CASES.values()))
        child = pages.Pages(pdf, pages.options_from([path]))
        child.open()
        for i, (name, (*_, lines)) in enumerate(CASES.items()):
            if reason := fault(child, i, lines):
                is_good = False
                print(f"FAILED: a page with {name} {reason}")
    for name, (are_words, text) in LETTERS.items():
        if text_layer.are_words([c for c in (3 * text).lower() if c.isalpha()]) != are_words:
            is_good = False
            print(f"FAILED: text in {name} is {'not ' if are_words else ''}taken for words")
    for name, (is_sound, text) in HINDI.items():
        if text_layer.is_hindi_sound(8 * text) != is_sound:
            is_good = False
            print(f"FAILED: {name} is {'not ' if is_sound else ''}taken for sound")
    if is_good:
        print(f"{len(CASES)} text layers have their words in order and in place")
    sys.exit(not is_good)


if __name__ == "__main__":
    main()
