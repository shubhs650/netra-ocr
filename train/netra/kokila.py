# SPDX-License-Identifier: Apache-2.0
"""What the glyphs of Kokila show, the font that most papers in Marathi and many in Hindi are printed in.

Word saves PDFs that call a glyph by what it stood for where it was first printed, which is often the letter
beside it: ि can be called व. But it keeps the numbers of the glyphs, which are the same in all of them. So
`opened` gives each glyph of the table a private character of its own, and `to_unicode` turns those into text.
The table was made by looking at the glyphs of 160 papers."""

import io
import logging
import re

from .devanagari import FULL, HALANT, HOOK, JOINED, LASH, RA, shown, spelled

FIRST = 0xE000  # the private character of glyph 0
BELOW = "\ue7ff"  # a र् that joins the letter before it from below


def _numbered(first: int, shapes: str) -> dict[int, str]:
    return {first + i: s for i, s in enumerate(shapes.split()) if s != "-"}


def _joined(first: int, letters: str) -> dict[int, str]:
    """Letters that join the next one."""
    return {first + i: shown(s + HALANT) for i, s in enumerate(letters.split()) if s != "-"}


GLYPHS = (
    _numbered(49, "ँ ं ः अ आ इ ई उ ऊ ऋ - ऍ - ए ऐ ऑ - ओ औ क ख ग घ ङ च छ ज झ ञ ट ठ ड ढ ण त थ द ध न - प फ ब भ म य र र ल ळ - व श ष स ह")
    | _numbered(107, "ा ि ी ु ू ृ - ॅ - े ै ॉ - ो ौ")
    | {122: HALANT}
    | {n: shown(c) for n, c in zip(range(131, 135), ("ज़", "ड़", "ढ़", "फ़"))}
    | _numbered(140, "। ॥ ० १ २ ३ ४ ५ ६ ७ ८ ९")
    | {164: "ें", 165: "े" + HOOK, 166: "े" + HOOK + "ं", 167: "ैं", 168: "ै" + HOOK, 169: "ै" + HOOK + "ं", 170: HOOK, 171: HOOK + "ं"}
    | {172: BELOW, 173: BELOW}
    | {n: shown(c) for n, c in zip(range(174, 179), ("श्र", "फ़्र", "त्त", "क्ष", "ज्ञ"))}
    | _joined(179, "क ख ग घ ङ च छ ज झ ञ ट ठ ड ढ ण त थ द ध न - प फ ब भ म य")
    | {206: "ि", 229: "ि", 246: JOINED[LASH]}
    | _joined(208, "ल ळ - व श ष स ह")
    | {n: shown(c + HALANT) for n, c in ((219, "ज़"), (220, "फ़"), (222, "त्र"), (223, "त्त"), (224, "क्ष"), (225, "ज्ञ"))}
    | {n: "ी" + s for n, s in zip(range(233, 240), ("ं", HOOK, HOOK + "ं", "", "ं", HOOK, HOOK + "ं"))}
    | {240: "ु", 241: "ू", 242: "ु", 243: "ू"}
    | {n: shown(c + HALANT + RA) for n, c in zip(range(248, 263), "क ख ग ज झ त द प फ ब भ म व स ह".split())}
    | {n: shown(c) for n, c in (
        (265, "क्त"), (273, "ङ्म"), (280, "ट्ट"), (281, "ट्ठ"), (284, "ठ्ठ"), (291, "द्ग"), (292, "द्घ"), (293, "द्द"), (294, "द्ध"),
        (295, "द्न"), (296, "द्ब"), (297, "द्भ"), (298, "द्म"), (299, "द्य"), (300, "द्व"), (302, "प्त"), (306, "श्च"), (307, "श्न"),
        (308, "श्ल"), (309, "श्व"), (310, "ष्ट"), (311, "ष्ठ"), (312, "ह्ण"), (313, "ह्न"), (314, "ह्म"), (315, "ह्य"), (316, "ह्ल"),
        (317, "ह्व"), (318, "स्त्र"), (320, "दृ"), (321, "रु"), (322, "रू"), (323, "हृ"), (325, "घ्र"), (326, "च्र"), (327, "थ्र"),
        (328, "ध्र"), (329, "न्र"), (330, "ल्र"), (339, "ण्र"), (340, "य्र"), (341, "ष्र"), (342, "क्ष्र"), (343, "ज्ञ्र"),
        (365, "ङ्र"), (366, "छ्र"), (367, "ट्र"), (368, "ठ्र"), (369, "ड्र"), (370, "ढ्र"), (371, "ळ्र"))}
    | {332: "ों", 333: "ो" + HOOK, 334: "ो" + HOOK + "ं", 335: "ौं", 336: "ौ" + HOOK, 337: "ौ" + HOOK + "ं"}
    | {n: shown(c + HALANT + RA + HALANT) for n, c in zip(range(431, 440), "क ख ग घ ङ च छ ज झ".split())}
    | {n: shown(c + HALANT + RA + HALANT) for n, c in ((441, "ट"), (443, "ड"), (444, "ण"), (446, "थ"), (447, "द"), (448, "ध"), (449, "न"),
                                                      (451, "प"), (452, "ब"), (453, "भ"), (454, "म"), (455, "य"), (458, "व"), (459, "श"), (460, "स"))}
    | {704: "ॲ", 721: "₹"}
)
OURS = re.compile(f"[{chr(FIRST)}-{chr(FIRST + 0x3FF)}]+")
_BEFORE = re.compile(f"([{FULL}])([ुूृ]*){BELOW}")
# They stand over or under the letter before them, and take no room.
MARKS = frozenset(chr(FIRST + n) for n in (49, 50, 110, 111, 112, 114, 116, 117, 122, *range(164, 174), *range(240, 244)))
DIGITS = frozenset(chr(FIRST + n) for n in range(142, 152))
_RANK = {BELOW: 0, HALANT: 0, HOOK: 2, "ं": 3, "ँ": 3}
_SIGNS = re.compile(f"[ुूृॅेै{''.join(_RANK)}]{{2,}}")
_EARLY = re.compile(f"([{''.join(JOINED.values())}]){HOOK}([{''.join(JOINED.values())}]*[{FULL}][ाीुूृॅेैॉोौ]*)")
_FONT = re.compile("Kokila(,?-?(Bold|Italic|BoldItalic))?")


def to_unicode(text: str) -> str:
    """The text of a PDF from `opened`."""
    def spell(found) -> str:
        shapes = "".join(GLYPHS[ord(c) - FIRST] for c in found[0])
        shapes = _SIGNS.sub(lambda m: "".join(sorted(m[0], key=lambda c: _RANK.get(c, 1))), shapes)
        shapes = _BEFORE.sub(lambda m: JOINED[m[1]] + RA + m[2], shapes).replace(BELOW, "")
        # A halant of its own makes the letter before it one that joins the next.
        shapes = re.sub(f"([{FULL}]){HALANT}", lambda m: JOINED[m[1]], shapes)
        # The hook of आर्ट्स is over the ट्, and Unicode has it before both consonants.
        shapes = _EARLY.sub(rf"\1\2{HOOK}", shapes)
        return spelled(shapes)

    return OURS.sub(spell, text)


def in_print(letters: list) -> list:
    """The letters of a page from left to right. Word writes some signs after the rest of their line."""
    if not any(a.text in MARKS for a in letters):
        return letters
    lines, space, y = [[]], False, 0.0
    for a in letters:
        is_mark = a.text in MARKS
        if abs(a.y - y) > 0.4 * a.size:
            lines.append([])
        if not is_mark:
            y = a.y
            a.space, a.guessed, space = a.space or space, a.guessed and not space, False
        elif a.space:
            space, a.space = space or not a.guessed, False
        lines[-1].append(a)
    out = []
    for line in lines:
        line.sort(key=lambda a: a.x - 0.15 * a.size * (a.text in MARKS))
        for before, a in zip(line, line[1:]):
            if a.text in MARKS:
                a.end = before.end
        out += line
    return out


def _names(font) -> dict[int, str]:
    """What a font's table calls its glyphs."""
    from pdfminer.cmapdb import CMapParser, FileUnicodeMap

    names = FileUnicodeMap()
    CMapParser(names, io.BytesIO(font.ToUnicode.read_bytes())).run()
    return names.cid2unichr


def _table(names: dict[int, str]) -> bytes:
    rows = [f"<{n:04x}> <{text.encode('utf-16-be').hex()}>" for n, text in sorted(names.items()) if text]
    parts = [rows[i : i + 100] for i in range(0, len(rows), 100)]
    body = "\n".join(f"{len(part)} beginbfchar\n" + "\n".join(part) + "\nendbfchar" for part in parts)
    return ("/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
            "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n1 begincodespacerange\n<0000> <ffff>\nendcodespacerange\n"
            f"{body}\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n").encode()


def opened(path):
    """The document, with a character of its own for each glyph of Kokila that the table has."""
    import pikepdf
    import pypdfium2

    logging.getLogger("pikepdf").setLevel(logging.ERROR)
    try:
        with pikepdf.open(path) as pdf:
            found = False
            for font in pdf.objects:
                if not isinstance(font, pikepdf.Dictionary) or font.get("/Subtype") != "/Type0" or "/ToUnicode" not in font:
                    continue
                if not _FONT.fullmatch(str(font.BaseFont).split("+")[-1].strip("/")) or font.get("/Encoding") != "/Identity-H":
                    continue
                names = _names(font)
                # Latin letters are called right.
                ours = {n: chr(FIRST + n) for n, text in names.items() if n in GLYPHS and not text.strip().isascii()}
                ours |= {n: chr(FIRST + n) for n, text in names.items() if n in GLYPHS and not text.strip()}
                font.ToUnicode = pdf.make_stream(_table(names | ours))
                found = True
            if found:
                out = io.BytesIO()
                pdf.save(out)
                return pypdfium2.PdfDocument(out.getvalue())
    except (pikepdf.PdfError, ValueError, KeyError, AttributeError):
        pass
    return pypdfium2.PdfDocument(path)
