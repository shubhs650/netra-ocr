# SPDX-License-Identifier: Apache-2.0
"""Makes a page's parts from what the networks for regions and tables see on it.

`look` is a page as `ocr FILE.pdf --format look` gives it. The regions and the bands are in the units of its lines'
places. `src/sight.rs`, `src/regions.rs` and `src/grid.rs` are the fast version, and give the same.
"""

import math
from dataclasses import dataclass

import numpy as np

from . import grids, regions
from .page import Frame, Page
from .pictures import insert_picture
from .regions import KINDS, SAME, overlap
from .tables import Cell, Grid, bands_of

LEAST = 0.3  # a region has to be this sure
INSIDE = 0.8  # a region with this much of it in a table or a picture that is surer is a part of that
WHOLE = ("table", "contents", "picture")
LINE = 12.0  # pixels of a line's height in the table network's image
MOST_OF_TABLE = 1_600_000
LEAST_COVER = 0.5  # a line belongs to a region that has this much of it
ROLES = {
    "text": "text", "title": "heading", "heading": "heading", "item": "item", "caption": "caption", "note": "note",
    "table": "table", "contents": "contents", "formula": "formula", "picture": "loose",
}  # fmt: skip


@dataclass
class Region:
    kind: str
    score: float
    area: tuple[float, float, float, float]
    bands: "Bands | None" = None  # of a table


@dataclass
class Bands:
    rows: list[float]  # where each row but the last ends and the next one starts
    columns: list[float]
    spans: list[tuple[int, int, int, int]]
    heads: int


def settle(found) -> list[Region]:
    """Leaves only one region in each place. `found` is what `regions.detect` gives, the surest first."""
    kept: list[Region] = []
    for kind, score, area in found:
        if not any(overlap(area[None], np.array([other.area]))[0, 0] >= SAME for other in kept):
            kept.append(Region(KINDS[kind], score, tuple(area)))
    size = lambda a: (a[2] - a[0]) * (a[3] - a[1])

    def part_in(a, b):
        return max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0) / max(size(a), 1e-6)

    whole = [r for r in kept if r.kind in WHOLE]
    return [r for r in kept if not any(o.score > r.score and part_in(r.area, o.area) >= INSIDE for o in whole)]


def formulas_in(maps: np.ndarray, box) -> list[tuple[float, float]]:
    """Where a line of text has formulas: the start and the end of each, in pixels of the image."""
    x0, y0, x1, y1 = box
    _, h, w = maps.shape
    cell, half = regions.CELL, regions.CELL / 2
    at = lambda v, most: min(int(max(v, 0)), most)
    top, bottom = at(y0 / cell, h), at(math.ceil(y1 / cell), h)
    first, last = at(math.floor(x0 / half + 0.5), 2 * w), at(math.floor(x1 / half + 0.5), 2 * w)
    out, start = [], None
    for i in range(first, last + 1):
        is_on = i < last and maps[regions.INLINE + 5 + i % 2, top:bottom, i // 2].sum() > 0
        if is_on and start is None:
            start = i
        elif not is_on and start is not None:
            out.append((start * half, i * half))
            start = None
    return out


def from_one_to_other(one: Frame, other: Frame) -> tuple[float, float, float]:
    """The scale and the place of one frame's origin in the units of another. Both lie the same way."""
    size = other.ux**2 + other.uy**2
    dx, dy = one.ox - other.ox, one.oy - other.oy
    return ((one.ux * other.ux + one.uy * other.uy) / size,
            (dx * other.ux + dy * other.uy) / size, (dy * other.ux - dx * other.uy) / size)  # fmt: skip


def see(page: Page, view: Frame, turns: int, slope: float, lines, page_network, grid_network) -> list[Region]:
    """What the networks see. Each takes an image as uint8, and gives its maps. `view` is where the units of the
    lines' places lie on the page, and `lines` are these places."""
    image, frame = regions.page_input(page, turns, slope)
    if not image.size:
        return []
    maps = page_network(regions.padded(image))
    scale, x, y = from_one_to_other(frame, view)
    place = lambda a: (x + a[0] * scale, y + a[1] * scale, x + a[2] * scale, y + a[3] * scale)
    found = [Region(r.kind, r.score, place(r.area)) for r in settle(regions.detect(maps, LEAST))]
    for x0, x1, middle, height in lines:
        middle, half = (middle - y) / scale, height / 2 / scale
        for a, b in formulas_in(maps, ((x0 - x) / scale, middle - half, (x1 - x) / scale, middle + half)):
            found.append(Region("inline", 1.0, place((a, middle - half, b, middle + half))))
    for region in found:
        if region.kind == "table" and grid_network:
            region.bands = look_at_table(region.area, page, view, lines, grid_network)
    return found


def look_at_table(area, page: Page, view: Frame, lines, network) -> Bands | None:
    x0, y0, x1, y1 = area
    heights = sorted(h for a, b, y, h in lines if x0 <= (a + b) / 2 <= x1 and y0 <= y <= y1)
    if not heights:
        return None
    height = max(heights[len(heights) // 2], 1e-3)
    wide, high = x1 - x0 + 2 * height, y1 - y0 + 2 * height
    times = min(LINE / height, math.sqrt(MOST_OF_TABLE / max(wide * high, 1)))
    ox, oy = view.to_page(x0 - height, y0 - height)
    side = lambda v: max(math.ceil(v * times), 1)
    ink = page.sample(ox, oy, view.ux / times, view.uy / times, side(high), side(wide))
    most = page.contrast()
    image = regions.padded(np.round(np.minimum(ink, most) / most * 255).astype(np.uint8))
    box = [v * times for v in (height, height, height + x1 - x0, height + y1 - y0)]
    bands = bands_from(grids.decode(network(image), box))
    bands.rows = [y0 - height + v / times for v in bands.rows]
    bands.columns = [x0 - height + v / times for v in bands.columns]
    return bands


def bands_from(found: grids.Found) -> Bands:
    middles = lambda bands: [(a + b) / 2 for a, b in bands]
    return Bands(middles(found.rows), middles(found.columns), found.spans, found.heads)


def fill(look, inside, bands: Bands) -> Grid | None:
    """Puts the words of some lines into the cells. None if that leaves only one row or one column."""
    rows, columns = len(bands.rows) + 1, len(bands.columns) + 1
    owner = {(r, c): (r, c, r, c) for r in range(rows) for c in range(columns)}
    for span in bands.spans:
        for r in range(span[0], span[2] + 1):
            for c in range(span[1], span[3] + 1):
                owner[r, c] = span
    words: dict[tuple, list] = {}
    for band in bands_of(look, inside):
        for word in band.words:
            r = sum(cut < word.y for cut in bands.rows)
            c = sum(cut < (word.x0 + word.x1) / 2 for cut in bands.columns)
            words.setdefault(owner[r, c], []).append(word)
    # Rows and columns in which no text starts are none.
    has_row, has_column = ([any(span[k] == i for span in words) for i in range(n)] for k, n in ((0, rows), (1, columns)))
    if sum(has_row) < 2 or sum(has_column) < 2:
        return None
    cells = [
        Cell(sum(has_row[:r0]), sum(has_column[:c0]), sum(has_column[c0 : c1 + 1]), r0 < bands.heads < rows, own, sum(has_row[r0 : r1 + 1]))
        for (r0, c0, r1, c1), own in sorted(words.items(), key=lambda pair: pair[0])
    ]
    return Grid(sum(has_row), sum(has_column), cells)


def region_of(place, found: list[Region]) -> int | None:
    """The region that a line belongs to: the surest one that has most of it."""
    x0, x1, y, h = place
    best, most = None, 0.0
    for i, region in enumerate(found):
        left, top, right, bottom = region.area
        wide, high = max(min(right, x1) - max(left, x0), 0), max(min(bottom, y + h / 2) - max(top, y - h / 2), 0)
        cover = wide * high / max((x1 - x0) * h, 1e-6)
        if region.kind != "inline" and cover >= LEAST_COVER and cover * region.score > most:
            best, most = i, cover * region.score
    return best


def goes_on(lines, last, i: int) -> bool:
    """Whether a paragraph goes on at the top of the next column."""
    one, two = lines[last[1][-1]], lines[i]
    return last[0] == "text" and two["place"][2] < one["place"][2] and one["text"][-1] not in ".!?:;" and two["text"][0].islower()


def parts_of(look, found: list[Region], find_grid=None) -> list[tuple[str, list[int], Grid | None]]:
    """The parts of a page in reading order, without what repeats on each page. `find_grid` finds the cells of a table
    for which the network gives none."""
    lines, parts = look["lines"], []
    part_of, free_block = {}, None
    for i, line in enumerate(lines):
        own = region_of(line["place"], found)
        if own is None:
            if line["kind"] != 0:
                continue
            if free_block == line["block"] and parts:
                parts[-1][1].append(i)
            else:
                parts.append(["text", [i], None])
            free_block = line["block"]
            continue
        role = ROLES.get(found[own].kind)
        if role is None:
            continue
        free_block = None
        if own in part_of and role != "contents":  # each entry of a table of contents is a part
            parts[part_of[own]][1].append(i)
        elif role == "text" and parts and goes_on(lines, parts[-1], i):
            parts[-1][1].append(i)
            part_of[own] = len(parts) - 1
        else:
            part_of[own] = len(parts)
            parts.append([role, [i], None])
    for own, at in part_of.items():
        if parts[at][0] == "table":
            bands = found[own].bands
            parts[at][2] = bands and fill(look, parts[at][1], bands)
            if parts[at][2] is None and find_grid:
                parts[at][2] = find_grid(look, parts[at][1])
    return [tuple(part) for part in parts]


def with_pictures(look, found: list[Region], parts) -> list[tuple[str, list[int], tuple | None]]:
    """The kind and the lines of each part, and the box if it is a picture."""
    out = [(kind, list(own), None) for kind, own, _ in parts]
    for region in found:
        if region.kind == "picture":
            out = insert_picture(look, out, region.area)
    return out
