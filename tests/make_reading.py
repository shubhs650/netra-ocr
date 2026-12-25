# SPDX-License-Identifier: Apache-2.0
"""Writes tests/fixtures/reading.txt: what each step of reading a page gives in the plain Python
version, for made-up pages, maps and scores. tests/reading.rs makes the same input and has to print
the same.

    cd train && python ../tests/make_reading.py
"""

import struct
import sys
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "train"))

from make_language import Counts, choose_nodes, choose_symbols, weigh_backoffs  # noqa: E402
from make_language import write as write_language  # noqa: E402
from netra import devanagari  # noqa: E402
from netra import pipeline as p  # noqa: E402
from netra.boxes import repaint  # noqa: E402
from netra.charset import ENGLISH  # noqa: E402
from netra.dashes import reach_dashes  # noqa: E402
from netra.heads import Seen, find_kinds  # noqa: E402
from netra.hyphens import Split, body_lines, find_joints, gain  # noqa: E402
from netra.langid import ROWS, Languages, rows_of, write as write_languages  # noqa: E402
from netra.language import Language, choose, whole_scores  # noqa: E402
from netra.page import Frame, Line, Page, widen  # noqa: E402
from netra.sideways import find_sideways  # noqa: E402


def mix(a, b):
    """The same made-up numbers as in tests/reading.rs."""
    a, b = np.asarray(a, np.uint64), np.asarray(b, np.uint64)
    x = (a * 73856093 ^ b * 19349663) & 0xFFFFFFFF
    return ((x * 83492791) & 0xFFFFFFFF) >> 13


def made_page(w, h, slope, is_turned, shade, noise, flip):
    if is_turned:
        w, h = h, w
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    down = y + 1000 - ((x * slope) >> 9)
    row, v = down // 34, down % 34
    along = x + (mix(row, 5) % 80).astype(np.int64)  # so that letters don't stand in columns
    col, u = along // 12, along % 12
    in_text = (x > 40) & (x < w - 40) & (y > 40) & (y < h - 40) & (col % 7 != 6)
    in_glyph = (v >= 6) & (v < 26) & (u >= 2) & (mix(row * 1000 + col, v // 4 * 8 + u // 3) % 4 != 0)
    grey = 235 - shade * x // w - 170 * (in_text & in_glyph) - (mix(x, y) % noise).astype(np.int64)
    grey = np.where((x > w - 30) & (y < h // 2), 20, grey)  # a black bar
    grey = grey.astype(np.uint8)
    grey = 255 - grey if flip else grey
    return grey.T if is_turned else grey


PAGES = [  # width, height, slope, is_turned, shade, noise, flip, dpi
    (700, 500, 0, False, 0, 8, False, 200),
    (1001, 703, 11, False, 90, 20, False, 200),
    (640, 901, -20, True, 60, 12, False, 200),
    (900, 640, 3, False, 40, 10, True, 300),
    (131, 67, 0, False, 10, 5, False, 200),
    (1, 1, 0, False, 0, 1, False, 200),
    (33, 500, 0, False, 0, 5, False, 72),
    (150, 125, 0, False, 0, 5, False, 200),
    (125, 700, 0, False, 0, 5, False, 200),
    (400, 220, 0, True, 0, 5, False, 200),
    (94, 96, 0, False, 0, 5, False, 200),
]
PLACES = [  # shares of the page's size, then the direction, and sizes in pixels
    (0.5, 0.5, 1.0, 0.0, 400.0, 25.0, 0.0),
    (0.5, 0.4, 0.9998, 0.02, 380.0, 21.5, 0.0),
    (0.4, 0.5, -1.0, 0.0, 300.0, 40.0, 0.0),
    (0.3, 0.6, 0.0, 1.0, 200.0, 80.0, 0.0),
    (0.5, 0.5, 0.9950, -0.1, 420.0, 30.0, 0.0003),
    (0.05, 0.02, 0.8, 0.6, 90.0, 17.0, 0.0),
    (0.5, 0.5, 1.0, 0.0, 420.0, 160.0, 0.0),
    (0.99, 0.99, 1.0, 0.0, 3.0, 9.0, 0.0),
]


# For each image the boxes on it: left, top, right, bottom, the shade, and the shade of the text.
BOXES = [
    [(0, 0, 700, 500, 130, 255)],
    [
        (60, 60, 500, 150, 40, 250),
        (60, 180, 150, 215, 90, 240),
        (300, 300, 330, 345, 60, 255),
        (400, 200, 660, 460, 100, 250),
        (450, 260, 600, 380, 235, 60),  # a panel on a box
    ],
    [(0, 0, 120, 500, 70, 250), (0, 0, 700, 90, 78, 250), (0, 420, 700, 500, 150, 20)],
    [(43, 45, 91, 77, 199, 255), (131, 45, 333, 270, 199, 252), (340, 50, 341, 400, 0, 0)],
    [],
]


def bits(*values):
    return " ".join(struct.pack(">d", value + 0.0).hex() for value in values)


def crc(array):
    return f"{zlib.crc32(np.ascontiguousarray(array).tobytes()):08x}"


def pages():
    for n, (w, h, slope, is_turned, shade, noise, flip, dpi) in enumerate(PAGES):
        grey = made_page(w, h, slope, is_turned, shade, noise, flip)
        page = Page(grey, dpi)
        yield f"page {n} grey {crc(grey)} ink {' '.join(crc(level) for level in page.levels)}"
        found = p.find_turns(page)
        shown = [f"turns {t.turns} slope {t.slope} height {bits(t.height, t.least)}" for t in found]
        yield f"contrast {page.contrast()} {' '.join(shown)}"
        own = p.finder_scale(page, found[0])
        for turns, slope, scale in ((0, 0.0, None), (1, 0.0, None), (2, 0.03, None), (3, -0.05, own)):
            image, frame = page.finder_input(turns, slope, scale)
            sizes = f"{image.shape[0]} {image.shape[1]} {crc(image)}"
            yield f"finder {sizes} {bits(frame.ox, frame.oy, frame.ux, frame.uy)}"
            image, frame = p.crop_to_ink(image, frame) or (np.zeros((0, 0), "f4"), frame)
            sizes = f"{image.shape[0]} {image.shape[1]} {crc(image)}"
            yield f"cropped {sizes} {bits(frame.ox, frame.oy)}"
        for x, y, ux, uy, length, height, bend in PLACES:
            crop = page.cut(Line(x * w, y * h, ux, uy, length, height, bend))
            wide = widen(crop)
            yield f"crop {crop.shape[1]} {crc(crop)} wider {wide.shape[1]} {crc(wide)}"


def boxes():
    for n, shapes in enumerate(BOXES):
        plain = made_page(701, 503, 0, False, 0, 8, False)
        grey = plain.copy()
        for left, top, right, bottom, shade, text in shapes:
            ink = 235 - plain[top:bottom, left:right].astype(np.int64)
            grey[top:bottom, left:right] = np.clip(shade + ink * (text - shade) // 170, 0, 255)
        yield f"boxes {n} {crc(grey)} {crc(repaint(grey))}"


def made_maps(n, h, w):
    """Lines of text cores with gaps, slopes and bends, some of which touch, and noise."""
    r, c = np.mgrid[0 : 2 * h, 0:w].astype(np.int64)
    away = np.full(r.shape, 1 << 20)
    for k in range(2 * h // 9):
        a = int(mix(k, n) % (w // 3))
        b = w - int(mix(k, n + 50) % (w // 2))
        hole = int(mix(k, n + 90) % w)
        x = c - w // 2
        middle = 32 * (9 * k + 5) + x * (int(mix(k, n + 7) % 5) - 2) + x * x * (n % 3) // 64
        inside = (c >= a) & (c < b) & (abs(c - hole) > k % 5)
        away = np.minimum(away, np.where(inside, abs(32 * r - middle), 1 << 20))
    core = np.maximum(80 - away, -90) + (mix(r + 17 * n, c) % 40).astype(np.int64) - 20
    core = core.astype(np.float32) / 16
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    heights = ((mix(y // 5, n) % 300).astype(np.int64) - 100 + (mix(y, x) % 9).astype(np.int64)) / 512
    return np.stack([core[0::2], core[1::2], heights.astype(np.float32)])


def show_order(blocks):
    return " | ".join(" / ".join(" ".join(map(str, row)) for row in block) for block in blocks)


def maps():
    frame = Frame(3.5, -7.25, 1.99, 0.13)
    for n, (h, w) in enumerate(((40, 60), (90, 130), (55, 200), (30, 30), (4, 4))):
        fits = p.find_lines(made_maps(n, h, w))
        yield f"maps {n} lines {len(fits)}"
        for f in fits:
            yield f"line {bits(f.x0, f.x1, f.y, f.slope, f.bend, f.height, f.thickness)} {f.weight}"
            q = p.on_page(f, frame)
            yield f"on page {bits(q.cx, q.cy, q.ux, q.uy, q.length, q.height, q.bend)}"
        boxes = [p.Box(f.x0, f.x1, f.y, f.height) for f in fits]
        yield f"order {show_order(p.order(boxes))}"


def dashes():
    """Lines with dashes of many sizes and shades at their ends, and other ink near some of them."""
    count = 90
    image = np.zeros((20 * count, 200), np.int64)

    def draw(x, y, w, h, shade):
        image[max(y, 0) : y + h, max(x, 0) : max(x + w, 0)] = shade

    fits = []
    for k in range(count):
        made = [int(mix(k, i)) for i in range(20)]
        y, height = 20 * k + 10, 10 + made[0] % 5
        x0, x1 = made[1] % 40 + made[2] % 4 / 4, 199 - made[3] % 40 - made[4] % 4 / 4
        slope, bend = (made[5] % 3 - 1) / 64, (made[6] % 3 - 1) / 4096
        fits.append(p.Fit(x0, x1, float(y), slope, bend, float(height), 0.0, 0))
        for i, edge in ((7, int(x0)), (13, int(x1))):
            way = -1 if i == 7 else 1
            length, near = 1 + made[i] % 13, edge + way * (made[i + 1] % 10 - 4)
            far = near + way * length
            shade = 5 + made[i + 2] % 40
            draw(min(near, far), y - 1 + made[i + 3] % 3, length, 1 + made[i + 4] % 2, shade)
            # A letter in the line, or one beyond the dash.
            at = [near - way * 2, far + way * 2, None, None][made[i + 5] % 4]
            if at is not None:
                draw(at, y - 4, 1, 8, 60)
    before = [replace(f) for f in fits]
    reach_dashes(fits, (image / 100).astype(np.float32))
    changed = sum((f.x0 != b.x0) + (f.x1 != b.x1) for f, b in zip(fits, before))
    yield f"dashes {changed}"
    for f in fits:
        yield f"line {bits(f.x0, f.x1, f.y, f.slope)}"


def joined_lines(boxes, n):
    """The same boxes, but some run on into the next one of their row. And where their words are."""
    joined, words = [], []
    for k, box in enumerate(boxes):
        some, x = [], box.x0
        for j in range(100):
            if x >= box.x1:
                break
            some.append((x, min(x + 10 + int(mix(k * 100 + j, n) % 40), box.x1)))
            x = some[-1][1] + 3 + int(mix(k * 100 + j, n + 1) % 3)
        last = joined[-1] if joined else box
        if box.x0 > last.x1 and abs(box.y - last.y) < 4 and mix(k, n + 7) % 6 == 0:
            joined[-1] = p.Box(last.x0, box.x1, last.y, last.height)
            words[-1] += some
        else:
            joined.append(box)
            words.append(some)
    # A line's box reaches a little further than its words.
    return [replace(box, x0=box.x0 - 1, x1=box.x1 + 1) for box in joined], words


def two_columns():
    """Pages whose columns were read straight across once."""
    left = [p.Box(0.0, 380.0, 15.0 * r, 12.0) for r in range(20)]
    right = [p.Box(400.0, 780.0, 15.0 * r, 12.0) for r in range(20)]
    # A mark in the margin.
    blocks = p.order([*left, *right, p.Box(-40.0, -28.0, 106.0, 12.0)])
    assert [i for block in blocks for row in block for i in row] == [*range(7), 40, *range(7, 40)]
    yield f"mark {show_order(blocks)}"
    # A narrow side column. The head over it hides the space beside it.
    side = [p.Box(0.0, 160.0, 15.0 * r, 12.0) for r in range(1, 9)]
    left = [p.Box(200.0, 480.0, 15.0 * r, 12.0) for r in range(1, 40)]
    right = [p.Box(500.0, 780.0, 15.0 * r, 12.0) for r in range(40)]
    blocks = p.order([p.Box(0.0, 300.0, 0.0, 12.0), *side, *left, *right])
    found = [i for block in blocks for row in block for i in row]
    assert found[-40:] == [*range(48, 88)], found
    yield f"side {show_order(blocks)}"
    # Two typed letters. The space between two paragraphs is at the same height in both.
    left = [p.Box(0.0, 380.0, 30.0 * r + 24 * (r > 8), 12.0) for r in range(16)]
    right = [p.Box(400.0, 780.0, 30.0 * r + 24 * (r > 8), 12.0) for r in range(16)]
    blocks = p.order([*left, *right])
    assert [i for block in blocks for row in block for i in row] == [*range(32)]
    yield f"letters {show_order(blocks)}"
    # Two whose lines stand at different heights, all of them.
    left = [p.Box(0.0, 380.0, 30.0 * r, 12.0) for r in range(16)]
    right = [p.Box(400.0, 780.0, 30.0 * r + 15, 12.0) for r in range(16)]
    blocks = p.order([*left, *right])
    assert [i for block in blocks for row in block for i in row] == [*range(32)]
    yield f"turns {show_order(blocks)}"
    # Lines that run across, with only such lines around some of them.
    halves = [[(0.0, 180.0), (186.0, 380.0)], [(400.0, 590.0), (596.0, 780.0)]]
    boxes, words = [], []
    for r in range(12):
        for some in [halves[0] + halves[1]] if 2 <= r < 11 else halves:
            boxes.append(p.Box(some[0][0] - 1, some[-1][1] + 1, 15.0 * r, 12.0))
            words.append(some)
    pieces = p.split_lines(boxes, words)
    assert len(pieces) == 24, pieces
    yield f"across {' '.join(f'{i},{a},{b}' for i, a, b in pieces)}"
    # All lines run across. Then the text to the right starts at another place in each.
    for moved in (0.0, 9.0):
        left = [(64.0 * k, 64.0 * k + 60) for k in range(6)]
        words = [[*left, (400.0 + moved * (r % 3), 780.0)] for r in range(9)]
        boxes = [p.Box(0.0, 780.0, 15.0 * r, 12.0) for r in range(9)]
        pieces = p.split_lines(boxes, words)
        assert len(pieces) == (9 if moved else 18), pieces
        yield f"aligned {' '.join(f'{i},{a},{b}' for i, a, b in pieces)}"
    # On a typewriter, all spaces are wide.
    words = [[(80.0 * k, 80.0 * k + 70.0) for k in range(10)] for _ in range(9)]
    pieces = p.split_lines([p.Box(0.0, 790.0, 15.0 * r, 12.0) for r in range(9)], words)
    assert len(pieces) == 9, pieces
    yield f"typed {' '.join(f'{i},{a},{b}' for i, a, b in pieces)}"


def made_entry(kind, m, place):
    """A line of an index, a list or a table. `place` goes up along the page, as the alphabet does."""
    word = "".join(chr(97 + d) for d in (place // 26 % 26, place % 26, m % 26))
    if kind == 0 and m % 4 == 0:
        return f"{m % 300}, {m % 90}."
    if kind == 2 or kind == 3 and m % 3 > 0:
        word = "".join(chr(97 + m // d % 26) for d in (1, 29, 31))
    return [f"“{word.capitalize()}, {m % 400}", f"{word} by, {m % 70}", word.capitalize(), f"{m % 50}"][
        kind if kind < 2 else 2 + m // 5 % 2
    ]


# Numerals and marks that can stand after an entry, and words that look like numerals.
ENDS = ("XLIX", "xii", "MIX", "CXXVIII", "Xii", "IIII", "vii?", "mild", "*", "iix", "D †", "V.")


def lists():
    """Two or three columns with an index, a list with numbers, a table, or something in between."""
    for n in range(80):
        kind, columns, rows = n % 4, 2 + n % 3 % 2, 4 + int(mix(n, 5)) % 20
        # In some lists, the numbers stand apart.
        is_apart = n % 5 == 4
        boxes, texts = [], []
        if n >= 40:
            boxes.append(p.Box(200.0, 400.0, -30.0, 12.0))
            texts.append("List of plates")
        for c in range(columns):
            for r in range(rows):
                m = int(mix(r * 10 + c, n))
                if m % 13 == 0:
                    continue
                x0, y = c * 300.0 + m // 7 % 2 * 12, 15.0 * r
                boxes.append(p.Box(x0, c * 300.0 + 120 + m // 11 % 100, y, 12.0))
                texts.append(made_entry(kind, m, 3 * (c * rows + r)))
                end = f"{m % 200}" if n < 40 else ENDS[m % 12]
                if n >= 40 and not is_apart:
                    texts[-1] += f" {end}"
                if is_apart:
                    boxes.append(p.Box(c * 300.0 + 250, c * 300.0 + 270, y, 12.0))
                    texts.append(end)
        blocks = p.order(boxes, [p.look(text) for text in texts])
        assert sorted(i for block in blocks for row in block for i in row) == [*range(len(boxes))]
        yield f"list {n} {show_order(blocks)}"


def layouts():
    """Zones of columns, tables, lists and running heads, with lines missing, short or moved."""
    for n in range(150):
        boxes, y = [], 0
        for zone in range(5):
            kind = int(mix(zone + 5, n) % 4)
            # Text in columns, a table, a list, or one line with a gap in it.
            columns = [1, 3, 1, 2][kind] + int(mix(zone, n)) % [4, 4, 2, 1][kind]
            wide = 800 // columns
            rows = 1 if kind == 3 else int(mix(zone + 9, n) % 9) + 1
            for r in range(rows):
                for c in range(columns):
                    m = int(mix(r * 10 + c, n * 10 + zone))
                    if m % 11 == 0:
                        continue
                    x0 = c * wide + m // 7 % 5
                    place = y + (m // 13 % 9) / 4 + (c * 2 if kind == 0 else 0)
                    height = 12.0 + m // 17 % 3 + 8 * (zone % 2) * (n % 2)
                    if kind == 2:
                        if m % 3 > 0:
                            boxes.append(p.Box(float(x0), x0 + 12.0, place, height))
                        x0 += 30
                    if kind % 2 == 1:
                        length = 20 + m // 11 % (wide * 6 // 10)
                    elif m % 3 == 0:
                        length = 20 + m // 11 % (wide - 80)
                    else:
                        length = wide - 60
                    boxes.append(p.Box(float(x0), float(x0 + length), place, height))
                y += 15 + 6 * (int(mix(r, n)) % 5 == 0) + 10 * (kind == 1 and n % 3 == 0)
            y += 10 * int(mix(zone, n + 3) % 4)
        blocks = p.order(boxes)
        assert sorted(i for block in blocks for row in block for i in row) == [*range(len(boxes))]
        yield f"layout {n} {show_order(blocks)}"
        joined, words = joined_lines(boxes, n)
        yield f"pieces {' '.join(f'{i},{a},{b}' for i, a, b in p.split_lines(joined, words))}"


CHARSET = " abcdefghij°µ"
LATIN = " abcdefghij°.şţđĐ"


MODELS = Path(__file__).parent / "fixtures" / "models"


def show_chars(chars):
    return " ".join(f"{ord(c.char)},{c.x0:.0f},{c.x1:.0f}" for c in chars)


def made_scores(steps, noise, n, extra):
    """Each step has a favorite, which often stays for the next step or is the blank."""
    classes = len(CHARSET) + 1
    t, c = np.mgrid[0:steps, 0:classes]
    favorite = mix(t // 2, n) % (2 * classes) % (classes + 3) % classes
    return ((mix(t, c + noise) % 64).astype(np.float32) / 16 + extra * (c == favorite)).astype(np.float32)


HEADS = (
    "12", "– 7 –", "(iv)", "Page 3 of 12", "3 of 12", "THE HISTORY OF PUMPS. 45", "46 A Short History",
    "Vol. 12, No. 3", "https://example.org/a", "© 2026 The Authors", "Journal of Pumps", "119",
    "chapter two", "and so it went on for a long while, until the water was gone.", "Fig. 2. A valve",
    "Table 4", "It was the best of pumps, and it was the worst of pumps in the whole of that town",
    "which", "2019.", "Émile ÉTÉ", "• 5 kg", "²³ Id.", "", "SEITE 7 von 12", "PÁGINA 3 de 12", "Tableau 4 : débits", "Abb. 3",
    "The valve is shut before the pump starts, or it",
)


def head_rows():
    """Pages of made-up lines with heads and feet of all kinds."""
    for n in range(60):
        seen, y = [], 20.0 + float(mix(n, 1) % 60)
        count = 4 + int(mix(n, 2) % 30)
        for r in range(count):
            is_edge = r < 3 or r + 3 >= count or mix(r, n) % 12 == 0
            x = 10.0 * float(mix(r, n + 3) % 20) if is_edge else 20.0
            for k in range(1 + int(mix(r, n + 5) % 3) // 2):
                text = HEADS[int(mix(9 * r + k, n + 7) % len(HEADS))] if is_edge else HEADS[-1]
                height = 14.0 + float(mix(r + k, n + 9) % 5)
                width = 0.45 * height * len(text)
                seen.append(Seen(x, x + width, y + float(k), height, text))
                x += width + 30.0
            y += 18.0 + (8.0 * float(mix(r, n + 11) % 6) if is_edge else 0.0)
        kinds = find_kinds(seen, 0.0, y + float(mix(n, 13) % 60))
        yield f"heads {len(seen)} {' '.join(kind[0] for kind in kinds)}"


def sideways():
    """Letters one below the other, some of them with ink beside them, and lines on every other one."""
    for n in range(40):
        ink, y, suspects = np.zeros((420, 300), np.uint8), 40, []
        slope, wide, spread = 0.02 * (int(mix(n, 1)) % 5 - 2), 20 + int(mix(n, 2)) % 20, 3 + 3 * (n % 4)
        c = 1.0 / np.sqrt(1.0 + slope * slope)
        for k in range(3 + int(mix(n, 3)) % 12):
            high = 8 + int(mix(k, n)) % 14
            ink[y : y + high, 130 : 130 + wide] = 40 + int(mix(k, n + 5)) % 200
            if k % 2 == 0:
                x = 130.0 + 0.5 * wide + float(mix(k, n + 9) % 5)
                suspects.append(Line(x, y + 0.5 * high, c, slope * c, 1.1 * wide, high + 6.0, 0.0))
            y += high + 1 + int(mix(k, n + 7)) % spread
        if n % 5 == 0:
            ink[40:90, 136 + wide : 156 + wide] = 255
        suspects.append(Line(40.0, 40.0, c, slope * c, 30.0, 20.0, 0.0))
        found = find_sideways(ink, suspects)
        yield f"sideways {''.join('01'[is_found] for is_found in found)}"


# Lines, whose ends split words or not: the block, the left and the right end, the row and the text.
SPLIT = [
    (0, 0, 500, 0, "they repre-"),
    (0, 0, 500, 1, "sentatives of long-"),
    (0, 0, 500, 2, "term plans, pre-"),
    (0, 0, 500, 3, "and post-war, and COVID-"),
    (0, 0, 500, 4, "19 in 2026-"),
    (0, 0, 500, 5, "based (R)-"),
    (0, 0, 500, 6, "[2-amino] https://a.b/c-"),
    (0, 0, 500, 7, "d-e and Smith-"),
    (0, 0, 500, 8, "Jones -"),
    (0, 0, 500, 9, "THE REPRE-"),
    (0, 0, 500, 10, "SENTATIVES' words are ma-"),
    (0, 0, 500, 11, "de-"),
    (0, 0, 500, 12, "up"),
    (1, 0, 200, 14, "left cor-"),
    (1, 250, 500, 14, "right bor-"),
    (1, 0, 200, 15, "ner"),
    (1, 250, 500, 15, "der of a col-"),
    (2, 600, 900, 0, "umn, which ends in Eu-"),
    (3, 600, 900, 2, "Rope or 10-"),
    (3, 600, 900, 3, "20 and x-"),
]
HALVES = [("ecii", "jg "), ("a gja", "beje "), ("cba iig dfj", "iµ."), ("f", "h")]
LEADERS = ["1 Words .... 7", "Words ....", ". . . .", "Words ... 7", "a . . . .", "b.·•. c .."]


def joints():
    language = Language(MODELS / "language.nlm")
    lines = [Split(x0, x1, 40.0 * row, 30.0, text, block) for block, x0, x1, row, text in SPLIT]
    lines[5].kind = "header"
    for some in (language, None):
        found = find_joints(lines, some)
        yield " ".join(f"{j.line}{'-' if j.keeps_hyphen else '+'}" if j else "." for j in found)
        for block, text in body_lines(lines, found):
            yield f"body {block} {text}"
    for first, second in HALVES:
        yield f"gain {gain(first, second, language)}"
    for text in LEADERS:
        yield f"leader {' '.join(str(int(x)) for x in p.leader(text))}"


TEXTS = [
    "a bad cab hid a big fig", "ÉTÉ d'été, l'Être İzmir IĞDIR", "3 x 5 = 15 a b c", "", "Straße 12", "Привет мир abc",
    "abcdefghij jihgfedcba", "cade bade fade jade hade", "gigi hihi jiji", "đi đa şi ţa Đa ß",
]
SPELLED = ["aş Ţaţ Ş.", "Đađ", "n.° 5, N.° 12, 1.° de 20.°C e 5.°", "° .° n° n.°a", "3.°"]


def languages():
    """The language of texts, by a made-up table, and what letters become in it."""
    found = Languages(MODELS / "latin" / "languages.nli")
    for text in TEXTS:
        sums, rows = found.score(text), len(rows_of(text))
        yield f"language {found.name(sums, rows)} {found.foreign(sums)} {rows} {' '.join(map(str, sums))}"
    for name in ("en", "ro", "is", "pt", ""):
        for text in SPELLED:
            chars = p.respell([p.Char(char, 1.0, 0.0, 0.0) for char in text], name)
            yield f"spelled {''.join(char.char for char in chars)}"
    lines = [Split(0, 500, 40.0 * k, 30.0, text, 0) for k, text in enumerate(["Vor-", "und Nach-", "of voor- en na-", "en"])]
    for name in ("", "de", "nl"):
        joints = find_joints(lines, None, name)
        yield " ".join(f"{j.line}{'-' if j.keeps_hyphen else '+'}" if j else "." for j in joints)


# Shapes of Devanagari: letters, some that join the next one, signs and a hook.
SHAPES = [0x915, 0x930, 0x95C, 0x905, 0xE900, 0xE91A, 0xE926, 0x93F, 0x93E, 0x940, 0x902, 0xE940, 0x20, 0x61, 0x967, 0xE941]
DEVANAGARI = [
    "यह एक है और वह भी है",
    "हे एक काम आहे, आणि ते झाले",
    "मुलांना शाळेच्या",
    "काला घोड़ा",
    "चा ची चे",
    "बात",
    "शाळा है",
    "Figure आकृती १",
]


def shapes():
    """The text of made-up shapes, the languages of some lines, and which lines have a headline."""
    for n in range(150):
        given = [chr(SHAPES[int(mix(k, n)) % len(SHAPES)]) for k in range(int(mix(n, 1)) % 14)]
        yield f"shapes {devanagari.spelled(''.join(given))}|"
    for text in DEVANAGARI:
        yield f"in {devanagari.language_of(text)} {devanagari.plain(text)}"
    found = ""
    for n in range(120):
        y, x = np.mgrid[0:32, 0 : 20 + int(mix(n, 1)) % 200].astype(np.int64)
        long, at = 8 + int(mix(n, 2)) % 40, 3 + int(mix(n, 3)) % 14
        crop = (x % long > 2) & (y == at) | (y > at) & (y < 26) & (mix(x // 3, n) % (2 + n % 5) == 0)
        found += "01"[devanagari.has_headline(crop.astype(np.float32), (devanagari.LONG, devanagari.SPACED)[n % 2])]
    yield f"headlines {found}"


def scores():
    language = Language(MODELS / "language.nlm")
    for n, (steps, per_column) in enumerate(((40, 1), (64, 2), (1, 1), (90, 1))):
        values = made_scores(steps * per_column, n, n, 5)
        crop = (mix(np.arange(4 * steps) // 3, n) % 4 == 0).astype(np.float32) * np.ones((32, 1), "f4")
        chars = p.decode(values, CHARSET, 4.0 / per_column)
        yield f"scores {n} {show_chars(chars)}"
        for word in p.split_words(chars, crop):
            yield f"word {word.text} {word.x0:.0f} {word.x1:.0f} {round(word.confidence * 1000)}"
        chars = p.improve(chars, values, CHARSET, 4.0 / per_column, language)
        yield f"improved {show_chars(chars)}"
        for word in p.split_words(chars, crop):
            yield f"word {word.text} {word.x0:.0f} {word.x1:.0f} {round(word.confidence * 1000)}"
    # Two or three readings that often disagree, and four texts to choose from.
    for n in range(150):
        steps, per_column = 1 + int(mix(n, 1)) % 40, 1 + n % 2
        noises = (n, n + 500, n + 900)[: 2 + n % 5 % 2]
        readings = [made_scores(steps * per_column, noise, n, 3) for noise in noises]
        a, b = ([CHARSET.index(c.char) + 1 for c in p.decode(s, CHARSET, 4.0)] for s in readings[:2])
        i, j = (int(mix(n, 2)) % max(len(text), 1) for text in (a, b))
        texts = [a, a[:i] + a[i + 1 :], b, b[: j + 1] + b[j:]]
        chosen = choose(texts, [whole_scores(s) for s in readings], CHARSET, language)
        yield f"chosen {n} {''.join(CHARSET[texts[k][i] - 1] for k, i in chosen)}|"


def made_up_reader(charset):
    from netra.graph import Graph, Net

    g = Graph()
    x = g.conv(0, 8, (4, 3), stride=(4, 2), pad=(0, 1), act="relu")
    x = g.conv(x, 16, (8, 1), pad=(0, 0), act="relu")
    x = g.depthwise(x, (1, 5), stride=(1, 2), act="relu")
    g.conv(x, len(charset) + 1)
    return Net(g, batch_norm=False)


def write_models(folder):
    """Tiny models with random weights, whose results are nonsense of all kinds."""
    import torch
    from netra.graph import Graph, Net

    torch.manual_seed(3)
    g = Graph()
    x = g.conv(0, 8, 3, stride=2, act="relu")
    x = g.conv(g.depthwise(x, 5, stride=2, act="relu"), 8, act="relu")
    g.conv(x, 3)
    finder = Net(g, batch_norm=False)
    reader = made_up_reader(CHARSET)
    # Scales each output so that it varies on a page of noise as a trained model's does.
    noise = torch.rand(1, 1, 160, 160)
    careful = made_up_reader(CHARSET)
    core, height, score = (-1.0, 4.0), (0.0, 0.3), (0.0, 8.0)
    readers = {"reader": reader, "careful": careful}
    wanted = [(finder, noise, [core, core, height])]
    wanted += [(net, noise[:, :, :32], [score] * 14) for net in readers.values()]
    with torch.no_grad():
        for net, image, outputs in wanted:
            last = net.convs[str(len(net.graph.nodes) - 1)]
            found = net(image)[0].flatten(1)
            for c, (mean, spread) in enumerate(outputs):
                scale = spread / float(found[c].std())
                last.weight[c] *= scale
                last.bias[c] = mean - scale * (float(found[c].mean()) - float(last.bias[c]))
    finder.eval().export({"model": "finder"}).write(folder / "finder.ntr")
    for name, net in readers.items():
        net.eval().export({"model": "reader", "charset": CHARSET}).write(folder / f"{name}.ntr")
    # The same for other languages, whose reader sees more of what is above the lines.
    (folder / "latin").mkdir(exist_ok=True)
    for name in readers:
        net = made_up_reader(LATIN)
        last = net.convs[str(len(net.graph.nodes) - 1)]
        with torch.no_grad():
            found = net(noise[:, :, :32])[0].flatten(1)
            for c in range(len(LATIN) + 1):
                scale = 8.0 / float(found[c].std())
                last.weight[c] *= scale
                last.bias[c] = -scale * (float(found[c].mean()) - float(last.bias[c]))
        texts = {"model": "reader", "charset": LATIN, "rise": "2"}
        net.eval().export(texts).write(folder / "latin" / f"{name}.ntr")
    names = ["en", "is", "ro"]
    row, language = np.mgrid[0:ROWS, 0 : len(names)]
    table = mix(row, language + 1).astype(np.int64) % 64 - 32
    write_languages(folder / "latin" / "languages.nli", names, table)


def write_made_up_language(path, charset):
    """A language model of lines of 40 made-up words."""
    letters = charset.strip()
    length = [int(n) for n in 1 + mix(np.arange(40), 7) % 6]
    words = ["".join(letters[int(mix(k, n) % 12)] for k in range(length[n])) for n in range(40)]
    lines = [" ".join(words[int(mix(n, k) % 40)] for k in range(12)) for n in range(500)]
    text = "\n".join(lines)
    symbols = choose_symbols(text, ENGLISH)
    kept = choose_nodes(Counts(text, symbols, 6), 600, max(symbols.values()) + 1)
    write_language(path, symbols, kept, weigh_backoffs(kept))


if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True)
    write_models(MODELS)
    write_made_up_language(MODELS / "language.nlm", CHARSET)
    write_made_up_language(MODELS / "latin" / "language.nlm", LATIN)
    lines = [line for part in (pages, boxes, maps, dashes, two_columns, lists, layouts, head_rows, sideways, joints, languages, shapes, scores) for line in part()]
    out = Path(__file__).parent / "fixtures" / "reading.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(len(lines), "lines")
