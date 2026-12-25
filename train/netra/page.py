# SPDX-License-Identifier: Apache-2.0
"""Cleans a page and cuts lines out of it. The plain version of `src/clean.rs` and `src/cut.rs`.

    page = Page(grey, dpi=200)                 # uint8, [height, width], 0 is black
    maps_input, frame = page.finder_input()    # float32, what the line finder reads
    crop = page.cut(Line(cx, cy, ux, uy, length, height))     # float32, what the reader reads

Training uses these functions too, so that the models learn from the pixels that they get later.
All arithmetic on pixels is on integers, and the engine has to give exactly the same numbers.
docs/PIPELINE.md explains the steps.

A position is in pixels of the page as it came, and pixel (0, 0) covers positions 0 to 1.
"""

import math
from dataclasses import dataclass

import numpy as np

from .boxes import repaint

TILE = 32  # side of a tile that has one paper level
DARKEST_PAPER = 64
LEVELS = 5  # the page at full size, half size and so on
LINE_HEIGHT = 32  # rows of the reader's input
LINE_ROOM = 1.25  # a crop's height, in heights of the line's box
END_ROOM = 8  # columns of page before and after a line
FINDER_DPI = 100
FINDER_MULTIPLE = 16
FINDER_LIMIT = 8192  # pixels along a side
LONGEST_LINE = 8192
MOST_REDUCED = 1.5  # past this many pixels a step, sampling goes to a smaller copy


@dataclass
class Line:
    """A line of text on the page: its center, its direction, and its size along and across it.

    The box goes from the first ink to the last, and from the top of a "d" to the bottom of a "p"
    of its font, whichever letters it has.
    """

    cx: float
    cy: float
    ux: float  # a unit vector from the line's start to its end
    uy: float
    length: float
    height: float
    bend: float = 0.0  # how far the line is below its center after t pixels along it, by t * t


@dataclass
class Frame:
    """Where the finder's image lies on the page: page = origin + x * (ux, uy) + y * (-uy, ux)."""

    ox: float
    oy: float
    ux: float  # page pixels for one of the finder's
    uy: float

    def to_page(self, x: float, y: float) -> tuple[float, float]:
        return self.ox + x * self.ux - y * self.uy, self.oy + x * self.uy + y * self.ux


def paper_levels(grey: np.ndarray) -> np.ndarray:
    """The brightness of the paper in each tile."""
    some = grey[::2, ::2].astype(np.int64)
    starts = [np.arange(0, n, TILE // 2) for n in some.shape]
    tile_y, tile_x = (np.arange(n) // (TILE // 2) for n in some.shape)

    def sums(values):
        return np.add.reduceat(np.add.reduceat(values, starts[0], 0), starts[1], 1)

    total, count = sums(some), sums(np.ones_like(some))
    # Text is darker than its tile's mean, so the pixels from the mean up are paper.
    is_paper = some * count[tile_y][:, tile_x] >= total[tile_y][:, tile_x]
    count = sums(is_paper.astype(np.int64))
    levels = (sums(some * is_paper) + count // 2) // count
    cols = levels.shape[1]

    # A tile far darker than the page's paper is a picture or a bar, and takes its neighbors' level.
    usual = np.sort(levels, axis=None)[levels.size * 4 // 5]
    least = max(DARKEST_PAPER, usual * 5 // 8)
    usual = max(usual, DARKEST_PAPER)
    for row in levels:
        good = np.flatnonzero(row >= least)
        if good.size == 0:
            row[:] = usual
            continue
        before = np.searchsorted(good, np.arange(cols), side="right") - 1
        after = np.searchsorted(good, np.arange(cols), side="left")
        left = row[good[np.maximum(before, 0)]]
        right = row[good[np.minimum(after, good.size - 1)]]
        row[:] = (left + right + 1) // 2

    for axis in (0, 1):
        levels = np.moveaxis(levels, axis, 0)
        up = levels[np.maximum(np.arange(len(levels)) - 1, 0)]
        down = levels[np.minimum(np.arange(len(levels)) + 1, len(levels) - 1)]
        levels = np.moveaxis((up + 2 * levels + down + 2) >> 2, 0, axis)
    return levels


def _between(n: int, tiles: int):
    """For each pixel, the tiles whose centers it is between, and how far it is past the first."""
    at = np.arange(n) - TILE // 2
    first = at // TILE
    return np.clip(first, 0, tiles - 1), np.clip(first + 1, 0, tiles - 1), at % TILE


def _mix(a, b, part):
    return (a * (TILE - part) + b * part + TILE // 2) // TILE


def ink_of(grey: np.ndarray) -> np.ndarray:
    """The page as ink: 0 is paper, and 255 is black, whatever the light was."""
    h, w = grey.shape
    levels = paper_levels(grey)
    top, bottom, down = _between(h, levels.shape[0])
    left, right, across = _between(w, levels.shape[1])
    rows = _mix(levels[top], levels[bottom], down[:, None])
    scales = (255 * 128 + rows // 2) // rows
    paper = _mix(rows[:, left], rows[:, right], across)
    scale = _mix(scales[:, left], scales[:, right], across)
    darker = np.maximum(paper - grey.astype(np.int64), 0)
    return np.minimum((darker * scale + 64) >> 7, 255).astype(np.uint8)


def halve(image: np.ndarray) -> np.ndarray:
    """Means of 2 by 2 pixels. An odd last row or column counts twice."""
    h, w = image.shape
    x = np.pad(image, ((0, h % 2), (0, w % 2)), mode="edge").astype(np.uint16)
    return ((x[0::2, 0::2] + x[0::2, 1::2] + x[1::2, 0::2] + x[1::2, 1::2] + 2) >> 2).astype(np.uint8)


def _fixed(x: float) -> int:
    return math.floor(x * 65536.0 + 0.5)


def sample(levels: list[np.ndarray], x, y, ux, uy, h: int, w: int, bend=0.0, middle=0.0):
    """An image of h by w pixels whose corner is at (x, y) on the page.

    (ux, uy) is the step from one column to the next, and (-uy, ux) from one row to the next.
    A column that is t to the right of `middle` starts bend * t * t rows further down.
    Outside the page there is no ink.
    """
    step = math.sqrt(ux * ux + uy * uy)
    level = 0
    while step > MOST_REDUCED and level + 1 < len(levels):
        step, level = step / 2, level + 1
        x, y, ux, uy = x / 2, y / 2, ux / 2, uy / 2
    image = levels[level].astype(np.int64)
    # The center of the first pixel, from the center of the image's.
    x0 = _fixed(x + (ux - uy) / 2 - 0.5)
    y0 = _fixed(y + (uy + ux) / 2 - 0.5)
    fx, fy = _fixed(ux), _fixed(uy)
    rows, cols = np.arange(h, dtype=np.int64)[:, None], np.arange(w, dtype=np.int64)
    xs = x0 + cols * fx - rows * fy
    ys = y0 + cols * fy + rows * fx
    if bend != 0.0:
        t = np.arange(w) + 0.5 - middle
        xs = xs - np.floor(bend * t * t * uy * 65536.0 + 0.5).astype(np.int64)
        ys = ys + np.floor(bend * t * t * ux * 65536.0 + 0.5).astype(np.int64)
    ix, iy = xs >> 16, ys >> 16
    px, py = (xs >> 8) & 255, (ys >> 8) & 255

    def at(iy, ix):
        inside = (ix >= 0) & (ix < image.shape[1]) & (iy >= 0) & (iy < image.shape[0])
        return np.where(inside, image[np.where(inside, iy, 0), np.where(inside, ix, 0)], 0)

    top = at(iy, ix) * (256 - px) + at(iy, ix + 1) * px
    bottom = at(iy + 1, ix) * (256 - px) + at(iy + 1, ix + 1) * px
    return ((top * (256 - py) + bottom * py + 32768) >> 16).astype(np.uint8)


def _rank(counts: np.ndarray, percent: int) -> int:
    """The smallest value that at least this share of the pixels doesn't exceed."""
    total = int(counts.sum())
    return int(np.flatnonzero(np.cumsum(counts) * 100 >= total * percent)[0])


def stretch(crop: np.ndarray) -> np.ndarray:
    """Gives a line full contrast, dark on light: 0 is paper and 1 is ink."""
    counts = np.bincount(crop.ravel(), minlength=256)
    if 2 * _rank(counts, 50) > _rank(counts, 2) + _rank(counts, 98):
        crop, counts = 255 - crop, counts[::-1]  # light text on a dark ground
    paper = _rank(counts, 40)
    span = max(_rank(counts, 99) - paper, 64)
    values = np.clip(np.arange(256) - paper, 0, span).astype(np.float32) / np.float32(span)
    return values[crop]


WIDER = 9 / 8  # what `widen` does to a line's width


def widen(crop: np.ndarray) -> np.ndarray:
    """The line an eighth wider. Each 8 columns become 9, whose centers lie 8/9 of a column apart, and
    a new column mixes the two old ones around its center."""
    h, w = crop.shape
    old = np.pad(crop, ((0, 0), (1, 1))).astype(np.float32)
    at = np.arange(w // 8 * 9)
    first, i = at // 9 * 8 + at % 9, at % 9  # the left one of the two, with the padding
    left, right = ((n / np.float32(18)).astype(np.float32) for n in (1 + 2 * i, 17 - 2 * i))
    return pad_width(old[:, first] * left + old[:, first + 1] * right)


class Page:
    def __init__(self, grey: np.ndarray, dpi: float = 200):
        if np.median(grey[::8, ::8]) < 96:
            grey = 255 - grey  # a page of light text on black
        self.dpi = float(dpi)
        self.levels = [ink_of(repaint(grey))]
        while len(self.levels) < LEVELS:
            self.levels.append(halve(self.levels[-1]))

    def sample(self, x, y, ux, uy, h: int, w: int, bend=0.0, middle=0.0) -> np.ndarray:
        return sample(self.levels, x, y, ux, uy, h, w, bend, middle)

    def cut(self, line: Line, rise: int = 0) -> np.ndarray:
        """The line as the reader's input: 32 rows, and a multiple of 8 columns. It starts `rise` rows
        further up than the line's middle asks for."""
        return pad_width(stretch(self.cut_ink(line, rise)))

    def cut_ink(self, line: Line, rise: int = 0) -> np.ndarray:
        step = line.height * LINE_ROOM / LINE_HEIGHT
        w = min(math.floor(line.length / step + 0.5) + 2 * END_ROOM, LONGEST_LINE)
        ux, uy = line.ux * step, line.uy * step
        # From the center back to the start, then back by the room before it, and half a line up.
        back, up = line.length / step / 2 + END_ROOM, LINE_HEIGHT / 2 + rise
        x = line.cx - back * ux + up * uy
        y = line.cy - back * uy - up * ux
        return self.sample(x, y, ux, uy, LINE_HEIGHT, w, line.bend * step, back)

    def finder_input(
        self, turns: int = 0, slope: float = 0.0, scale: float | None = None
    ) -> tuple[np.ndarray, Frame]:
        """The page at 100 dpi, or `scale` times smaller, for text that needs `turns` quarter turns
        to the left to be upright, and then falls by `slope` pixels for each pixel to the right."""
        h, w = self.levels[0].shape
        scale = scale or self.dpi / FINDER_DPI
        length = math.sqrt(1.0 + slope * slope)
        c, s = 1.0 / length, slope / length
        ux, uy = [(c, s), (-s, c), (-c, -s), (s, -c)][turns % 4]
        across, down = (w, h) if turns % 2 == 0 else (h, w)
        # Large enough for the whole page once it is turned.
        wide = (across * c + down * abs(s)) / scale
        high = (down * c + across * abs(s)) / scale
        out_w = -(-max(math.ceil(wide), 1) // FINDER_MULTIPLE) * FINDER_MULTIPLE
        out_h = -(-max(math.ceil(high), 1) // FINDER_MULTIPLE) * FINDER_MULTIPLE
        ux, uy = ux * scale, uy * scale
        # The two images share their center, but for the columns and rows that round up the size.
        frame = Frame(
            w / 2 - wide / 2 * ux + high / 2 * uy, h / 2 - wide / 2 * uy - high / 2 * ux, ux, uy
        )
        ink = self.sample(frame.ox, frame.oy, ux, uy, out_h, out_w)
        most = self.contrast()
        return np.minimum(ink, most).astype(np.float32) / np.float32(most), frame

    def contrast(self) -> int:
        """How dark the page's darkest thousandth is. A faded page is stretched to full contrast."""
        counts = np.bincount(self.levels[1].ravel(), minlength=256)[::-1]
        at_least = np.flatnonzero(np.cumsum(counts) * 1000 >= counts.sum())[0]
        return max(255 - int(at_least), 64)


def pad_width(crop: np.ndarray, multiple: int = 8) -> np.ndarray:
    return np.pad(crop, ((0, 0), (0, -crop.shape[1] % multiple)))
