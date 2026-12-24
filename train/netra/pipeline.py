# SPDX-License-Identifier: Apache-2.0
"""Reads a whole page with PyTorch, step by step as the engine does. docs/PIPELINE.md explains it.

    models = Models("models/finder.ntr", "models/reader.ntr")
    for line in models.read(grey, dpi=200).lines: print(line.text)

This is the plain version of `src/skew.rs`, `src/lines.rs`, `src/ctc.rs` and `src/order.rs`. Sums
are of integers and in the same order as there, so both give the same boxes for the same maps.
"""

import math
import struct
from dataclasses import dataclass, field, replace

import numpy as np

from .page import FINDER_DPI, FINDER_LIMIT, Frame, Line, Page

# ---------------------------------------------------------------------------------------------
# Which way is up, and how much the page is skewed

STRIP = 16  # pixels at half the page's size
WINDOW = 16  # strips
SLOPE_UNITS = 512
STEEPEST = 90  # units, about 10 degrees


def _slope_score(strips: np.ndarray, slope: int) -> int:
    """How sharply the sums along lines of this slope change from one line to the next.

    Each window has its own sums. With sums over the whole width, a wrong slope that puts the
    lines of one column on those of the next could win."""
    h, n = strips.shape
    score = 0
    for first in range(0, max(n - WINDOW // 2, 1), WINDOW // 2):
        sums = np.zeros(h, np.int64)
        for k in range(first, min(first + WINDOW, n)):
            shift = (slope * STRIP * (2 * (k - first) + 1 - WINDOW) + SLOPE_UNITS) >> 10
            a, b = max(0, -shift), min(h, h - shift)
            if a < b:
                sums[a:b] += strips[a + shift : b + shift, k]
        steps = np.diff(sums)
        score += int((steps * steps).sum())
    return score


def _best_slope(image: np.ndarray) -> tuple[int, int]:
    h, w = image.shape
    n = -(-w // STRIP)
    # Letters change along a line, and rules don't, so only changes count.
    changes = np.abs(np.diff(image.astype(np.int64), axis=1))
    strips = np.pad(changes, ((0, 0), (0, n * STRIP - w + 1))).reshape(h, n, STRIP).sum(2)
    best = max((_slope_score(strips, s), -abs(s), s) for s in range(-STEEPEST, STEEPEST + 1, 2))
    around = [(_slope_score(strips, s), -abs(s), s) for s in (best[2] - 1, best[2] + 1)]
    score, _, slope = max([best] + around)
    return score, slope


def find_turn(page: Page) -> tuple[int, int]:
    """Quarter turns to the left (0 or 1) that make the lines level, and the slope that they then
    have, in units.

    It can't tell a page from the same page upside down.
    """
    image = page.levels[1]
    score, slope = _best_slope(image)
    turned_score, turned_slope = _best_slope(image.T)
    if turned_score > score:
        return 1, -turned_slope
    return 0, slope


# ---------------------------------------------------------------------------------------------
# Leaving out the page's margins

TILE = 16  # a multiple of all of the finder's strides, so its maps stay the same
LEAST_INK = 0.15
LEAST_PIXELS = 3


def crop_to_ink(image: np.ndarray, frame: Frame) -> tuple[np.ndarray, Frame] | None:
    """The finder's image without its empty margins, but for one tile. None if it has no ink."""
    h, w = image.shape[0] // TILE, image.shape[1] // TILE
    is_ink = (image >= np.float32(LEAST_INK)).reshape(h, TILE, w, TILE).sum((1, 3)) >= LEAST_PIXELS
    rows, cols = np.flatnonzero(is_ink.any(1)), np.flatnonzero(is_ink.any(0))
    if rows.size == 0:
        return None
    y0, y1 = max(int(rows[0]) - 1, 0) * TILE, min(int(rows[-1]) + 2, h) * TILE
    x0, x1 = max(int(cols[0]) - 1, 0) * TILE, min(int(cols[-1]) + 2, w) * TILE
    ox, oy = frame.to_page(float(x0), float(y0))
    return image[y0:y1, x0:x1], replace(frame, ox=ox, oy=oy)


# ---------------------------------------------------------------------------------------------
# From the finder's maps to line boxes

CELL_W, CELL_H = 4, 2  # the finder's pixels for a cell of the core map
CORE_STEPS = 8  # steps for a logit of 1
CORE_MOST = 32
HEIGHT_STEPS = 256
THRESHOLDS = [1, 16, 32, 48]  # in steps; each later one splits what is too thick for a line
UNIT_HEIGHT = 12.0
MOST_LINES = 5000


def power_of_2(x: float) -> float:
    """Written out, so that every build gives the same bits."""
    whole = math.floor(x)
    y = (x - whole) * 0.6931471805599453
    sum = 1.0
    for n in range(9, 0, -1):
        sum = 1.0 + y / n * sum
    return math.ldexp(sum, whole)


@dataclass
class Fit:
    """A line in the finder's image: y = y_mid + slope * t + bend * t * t, t = x - x_mid."""

    x0: float
    x1: float
    y: float
    slope: float
    bend: float
    height: float
    thickness: float
    weight: int

    @property
    def x(self):
        return (self.x0 + self.x1) / 2


def runs_above(core: np.ndarray, threshold: int, inside=None) -> list[tuple[int, int, int]]:
    """Stretches (row, first column, column after the last) of cells at or above the threshold.
    `inside` limits them to these runs."""
    runs = []
    if inside is None:
        inside = [(r, 0, core.shape[1]) for r in range(core.shape[0])]
    for r, a, b in inside:
        is_in = np.concatenate([[False], core[r, a:b] >= threshold, [False]])
        edges = np.flatnonzero(is_in[1:] != is_in[:-1])
        runs += [(r, a + int(s), a + int(e)) for s, e in zip(edges[::2], edges[1::2])]
    return runs


def link(runs) -> list[list[tuple[int, int, int]]]:
    """Groups runs that touch from row to row. Runs are sorted by row and column, and so are the
    groups by their first run."""
    parent = list(range(len(runs)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    above, start = 0, 0
    for i, (r, a, b) in enumerate(runs):
        if i > 0 and runs[i - 1][0] != r:
            above, start = start, i
        j = above
        while j < start and runs[j][0] < r - 1:
            j += 1
        above = j
        while j < start and runs[j][1] < b:
            if runs[j][2] > a:
                x, y = root(i), root(j)
                parent[max(x, y)] = min(x, y)
            j += 1
    groups = {}
    for i, run in enumerate(runs):
        groups.setdefault(root(i), []).append(run)
    return [groups[k] for k in sorted(groups)]


def fit(core: np.ndarray, heights: np.ndarray, runs) -> Fit:
    x0, x1 = min(r[1] for r in runs), max(r[2] for r in runs)
    mid = (x0 + x1) // 2  # sums are about this column, which keeps them small
    n = sx = sy = sxx = sxy = syy = sxxx = sxxxx = sxxy = tall = 0
    for r, a, b in runs:
        w = np.minimum(core[r, a:b], CORE_MOST).astype(np.int64)
        x = np.arange(a, b) - mid
        wx = w * x
        n += int(w.sum())
        sx += int(wx.sum())
        sxx += int((wx * x).sum())
        sxxx += int((wx * x * x).sum())
        sxxxx += int((wx * x * x * x).sum())
        y = r - runs[0][0]
        sy += int(w.sum()) * y
        syy += int(w.sum()) * y * y
        sxy += int(wx.sum()) * y
        sxxy += int((wx * x).sum()) * y
        tall += int((w * heights[r // 2, a:b]).sum())

    height = UNIT_HEIGHT * power_of_2(float(tall) / float(n) / HEIGHT_STEPS)
    n, sx, sy, sxx, sxy, syy, sxxx, sxxxx, sxxy = map(
        float, (n, sx, sy, sxx, sxy, syy, sxxx, sxxxx, sxxy)
    )
    # Central moments, with x in columns and y in rows.
    mx, my = sx / n, sy / n
    vxx, vxy, vyy = sxx / n - mx * mx, sxy / n - mx * my, syy / n - my * my
    slope = vxy / vxx if vxx > 0.0 else 0.0
    rest = max(vyy - slope * vxy, 0.0)
    # The square of x, less its own line in x. What is left of y may follow it.
    q = sxxx / n - sxx / n * mx
    p = q / vxx if vxx > 0.0 else 0.0
    vqq = sxxxx / n - sxx / n * (sxx / n) - p * q
    vqy = sxxy / n - sxx / n * my - p * vxy
    bend = 0.0
    length = (x1 - x0) * CELL_W
    if length > 12.0 * height and vqq > 0.0:
        bend = vqy / vqq
        slope = slope - bend * p
        rest = max(rest - bend * vqy, 0.0)
    # y = my + slope * (x - mx) + bend * (x * x - sxx / n), at the box's middle.
    t = (x0 + x1) / 2 - mid
    y = my + slope * (t - mx) + bend * (t * t - sxx / n) + runs[0][0]
    slope = slope + 2.0 * bend * t
    return Fit(
        x0=float(x0 * CELL_W),
        x1=float(x1 * CELL_W),
        y=(y + 0.5) * CELL_H,
        slope=slope * CELL_H / CELL_W,
        bend=bend * CELL_H / (CELL_W * CELL_W),
        height=height,
        thickness=math.sqrt(12.0 * rest) * CELL_H,
        weight=int(n),
    )


def quantize(maps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[3, h, w] floats to the core in rows of half a cell, and the height, both as integers."""
    core = np.stack([maps[0], maps[1]], 1).reshape(-1, maps.shape[2])
    core = np.clip(np.floor(core * CORE_STEPS + 0.5), -100, 100).astype(np.int64)
    heights = np.clip(np.floor(maps[2] * HEIGHT_STEPS + 0.5), -1024, 1024).astype(np.int64)
    return core, heights


def find_lines(maps: np.ndarray) -> list[Fit]:
    core, heights = quantize(maps)
    found = []  # (fit, runs)
    work = [(group, 0) for group in reversed(link(runs_above(core, THRESHOLDS[0])))]
    while work:
        runs, level = work.pop()
        line = fit(core, heights, runs)
        is_thick = line.thickness > 0.8 * line.height + CELL_H
        if is_thick and level + 1 < len(THRESHOLDS):
            parts = link(runs_above(core, THRESHOLDS[level + 1], runs))
            if parts:
                work += [(part, level + 1) for part in reversed(parts)]
                continue
        # A core of a tenth of a height across is no letter.
        if line.weight * CELL_W * CELL_H >= 0.05 * CORE_MOST * line.height * line.height:
            found.append((line, runs))
            if len(found) == MOST_LINES:
                break
    found = join(core, heights, found)
    lines = [line for line, _ in found]

    # Short lines can't show their own slope, so they take the page's.
    long = sorted(line.slope for line in lines if line.x1 - line.x0 >= 8.0 * line.height)
    usual = long[len(long) // 2] if long else 0.0
    for line in lines:
        if line.x1 - line.x0 < 6.0 * line.height:
            line.slope = usual
        line.slope = min(max(line.slope, usual - 0.05), usual + 0.05)
        half = (line.x1 - line.x0) / 2
        if abs(line.bend) * half * half < 0.04 * line.height:
            line.bend = 0.0
        # Less than a quarter pixel up or down at the ends. A level line is faster to cut.
        if abs(line.slope) * half < 0.25:
            line.slope = 0.0
    return lines


def at(line: Fit, x: float) -> float:
    t = x - line.x
    return line.y + line.slope * t + line.bend * t * t


def join(core, heights, found):
    """Joins pieces of one line that the core map broke up."""
    order = sorted(range(len(found)), key=lambda i: (found[i][0].x0, i))
    found = [found[i] for i in order]
    done = []
    for line, runs in found:
        best = None
        for k, (left, _) in enumerate(done):
            small, large = sorted((left.height, line.height))
            gap = line.x0 - left.x1
            if large > 1.4 * small or gap > 0.9 * small or gap < -0.5 * small:
                continue
            joint = (line.x0 + left.x1) / 2
            # A short piece's slope means little, so its height at the joint is that of its middle.
            y0 = at(left, joint) if left.x1 - left.x0 >= 4.0 * left.height else left.y
            y1 = at(line, joint) if line.x1 - line.x0 >= 4.0 * line.height else line.y
            away = abs(y0 - y1)
            if away < 0.25 * small and (best is None or away < best[0]):
                best = (away, k)
        if best is None:
            done.append((line, runs))
        else:
            all_runs = sorted(done[best[1]][1] + runs)
            done[best[1]] = (fit(core, heights, all_runs), all_runs)
    return done


def on_page(line: Fit, frame: Frame) -> Line:
    scale = math.sqrt(frame.ux * frame.ux + frame.uy * frame.uy)
    stretch = math.sqrt(1.0 + line.slope * line.slope)
    c, s = 1.0 / stretch, line.slope / stretch
    cx, cy = frame.to_page(line.x, line.y)
    ux, uy = frame.ux / scale, frame.uy / scale
    return Line(
        cx=cx,
        cy=cy,
        ux=ux * c - uy * s,
        uy=uy * c + ux * s,
        length=(line.x1 - line.x0) * stretch * scale,
        height=line.height * scale,
        bend=line.bend / scale,
    )


# ---------------------------------------------------------------------------------------------
# From the reader's scores to text


@dataclass
class Char:
    char: str
    confidence: float
    x0: float  # columns of the crop
    x1: float


def decode(scores: np.ndarray, charset: str, step_width: float) -> list[Char]:
    """The best class of each step, without repeats and blanks. `scores` is [steps, classes]."""
    best = scores.argmax(1)
    chars = []
    for t, c in enumerate(best):
        if c == 0:
            continue
        s = scores[t] - scores[t, c]
        confidence = 1.0 / float(np.exp(np.maximum(s, -40.0)).sum())
        if t > 0 and best[t - 1] == c:
            chars[-1].confidence = max(chars[-1].confidence, confidence)
            chars[-1].x1 = (t + 1) * step_width
        else:
            chars.append(Char(charset[c - 1], confidence, t * step_width, (t + 1) * step_width))
    return chars


@dataclass
class Word:
    text: str
    confidence: float
    x0: float  # columns of the crop
    x1: float


INKED = 0.35


def split_words(chars: list[Char], crop: np.ndarray) -> list[Word]:
    """Cuts the text at spaces. A word's ends are its first and its last ink between two spaces."""
    is_inked = crop.max(0) >= INKED
    words, start = [], 0.0
    group: list[Char] = []
    for i, char in enumerate(chars + [None]):
        if char is not None and char.char != " ":
            group.append(char)
            continue
        end = float(crop.shape[1]) if char is None else (char.x0 + char.x1) / 2
        if group:
            a, b = min(int(start), int(group[0].x0)), max(int(end), math.ceil(group[-1].x1))
            columns = np.flatnonzero(is_inked[a:b])
            x0, x1 = group[0].x0, group[-1].x1
            if columns.size:
                x0, x1 = min(x0, float(a + columns[0])), max(x1, float(a + columns[-1] + 1))
            total = 0.0
            for c in group:
                total += c.confidence
            words.append(Word("".join(c.char for c in group), total / len(group), x0, x1))
        group = []
        start = end
    return words


# ---------------------------------------------------------------------------------------------
# Reading order

SMALLEST_GUTTER = 1.0  # in heights of the zone's lines
DEEPEST = 6


@dataclass
class Box:
    """A line's box in the finder's upright image."""

    x0: float
    x1: float
    y: float  # of its center
    height: float


def median(values):
    values = sorted(values)
    return values[len(values) // 2]


def _free(boxes: list[Box], least: float) -> list[tuple[float, float]]:
    """Gaps at least this wide that no box reaches into, between the first box and the last."""
    gaps, end = [], None
    for x0, x1 in sorted((b.x0, b.x1) for b in boxes):
        if end is not None and x0 - end >= least:
            gaps.append((end, x0))
        end = x1 if end is None else max(end, x1)
    return gaps


def _bands(boxes: list[Box], which: list[int]) -> list[list[int]]:
    """Groups of lines, from top to bottom, with a horizontal cut between each two."""
    bands, end = [], 0.0
    for i in sorted(which, key=lambda i: (boxes[i].y - 0.35 * boxes[i].height, i)):
        box = boxes[i]
        if bands and box.y - 0.35 * box.height < end:
            bands[-1].append(i)
            end = max(end, box.y + 0.35 * box.height)
        else:
            bands.append([i])
            end = box.y + 0.35 * box.height
    return bands


def _is_table(boxes: list[Box], columns: list[list[int]]) -> bool:
    """Cells are short and side by side, and text in columns is neither."""
    lengths = [median([(boxes[i].x1 - boxes[i].x0) / boxes[i].height for i in c]) for c in columns]
    if sorted(lengths)[-2] >= 7.0:
        return False
    aligned = total = 0
    for k, column in enumerate(columns):
        others = [i for j, c in enumerate(columns) if j != k for i in c]
        for i in column:
            total += 1
            near = 0.35 * boxes[i].height
            aligned += any(abs(boxes[j].y - boxes[i].y) < near for j in others)
    return aligned * 10 >= total * 7


def _rows(boxes: list[Box], which: list[int]) -> list[list[int]]:
    """Lines side by side make one row."""
    rows: list[list[int]] = []
    for i in sorted(which, key=lambda i: (boxes[i].y, i)):
        if rows:
            first = boxes[rows[-1][0]]
            if boxes[i].y - first.y < 0.5 * min(first.height, boxes[i].height):
                rows[-1].append(i)
                continue
        rows.append([i])
    return [sorted(row, key=lambda i: (boxes[i].x0, i)) for row in rows]


def order(boxes: list[Box], which: list[int] | None = None, depth: int = 0):
    """Blocks of rows of indices into `boxes`, in the order that a person reads them."""
    if which is None:
        which = list(range(len(boxes)))
    if not which:
        return []
    usual = median([boxes[i].height for i in which])
    least = SMALLEST_GUTTER * usual

    # Bands join into zones as long as they keep the zone's gutters.
    zones: list[list[list[int]]] = []

    def gaps(bands):
        return len(_free([boxes[i] for band in bands for i in band], least))

    def space(above, below):
        """From the bottom of one band to the top of the next."""
        end = max(boxes[i].y + 0.35 * boxes[i].height for i in above)
        return min(boxes[i].y - 0.35 * boxes[i].height for i in below) - end

    count = 0  # gutters of the last zone
    for band in _bands(boxes, which):
        own = gaps([band])
        if zones:
            zone = zones[-1]
            together = gaps(zone + [band])
            if (own == 0 and count == 0) or (
                0 < count <= together and space(zone[-1], band) < 2.0 * usual
            ):
                zone.append(band)
                count = together
                continue
        zone = [band]
        # Columns may start at different heights, so lines just above can belong to one of them.
        # Zones with gutters stay whole.
        while own > 0 and count == 0 and zones:
            above = zones[-1][-1]
            if space(above, zone[0]) >= usual or gaps([above] + zone) < own:
                break
            zone.insert(0, zones[-1].pop())
            if not zones[-1]:
                zones.pop()
                break
        zones.append(zone)
        count = own

    blocks = []
    for bands in zones:
        zone = [i for band in bands for i in band]
        gutters = _free([boxes[i] for i in zone], least)
        if not gutters or depth == DEEPEST:
            blocks += _paragraphs(boxes, zone)
            continue
        columns: list[list[int]] = [[] for _ in range(len(gutters) + 1)]
        for i in zone:
            columns[sum(boxes[i].x0 >= gutter[1] for gutter in gutters)].append(i)
        if _is_table(boxes, columns):
            blocks.append(_rows(boxes, zone))
            continue
        for column in columns:
            blocks += order(boxes, column, depth + 1)
    return blocks


def _paragraphs(boxes: list[Box], which: list[int]) -> list[list[list[int]]]:
    """Cuts one column where the space between rows or the size of the text changes."""
    rows = _rows(boxes, which)
    steps = [boxes[b[0]].y - boxes[a[0]].y for a, b in zip(rows, rows[1:])]
    blocks = [[rows[0]]]
    for k, (above, row) in enumerate(zip(rows, rows[1:])):
        a, b = boxes[above[0]].height, boxes[row[0]].height
        # The space that the rows around this one keep.
        near = min(steps[max(k - 1, 0) : k + 2])
        is_apart = steps[k] > 1.3 * near or steps[k] > 2.2 * max(a, b)
        if is_apart or max(a, b) > 1.25 * min(a, b):
            blocks.append([])
        blocks[-1].append(row)
    return blocks


# ---------------------------------------------------------------------------------------------
# The whole page


@dataclass
class TextLine:
    text: str
    confidence: float
    block: int
    place: Line
    words: list[Word] = field(default_factory=list)


PROBES = 6  # lines that tell whether the page is upside down
PROBE_LENGTH = 15.0  # in heights, if there is a choice
SURE = 0.9  # upright text reads with at least this mean confidence


def turn_over(place: Line) -> Line:
    return replace(place, ux=-place.ux, uy=-place.uy, bend=-place.bend)


def _confidence(readings) -> float:
    each = [char.confidence for chars, _ in readings for char in chars]
    return sum(each) / len(each) if each else 0.0


class Models:
    def __init__(self, finder: str, reader: str):
        self.finder, _ = load(finder)
        self.reader, texts = load(reader)
        self.charset = texts["charset"]

    def lines(self, page: Page) -> tuple[list[Fit], Frame]:
        turns, slope = find_turn(page)
        # A tenth of a degree isn't worth sampling the whole page at an angle.
        slope = 0.0 if abs(slope) < 2 else slope / SLOPE_UNITS
        image, frame = page.finder_input(turns, slope)
        cropped = crop_to_ink(image, frame)
        if cropped is None:
            return [], frame
        image, frame = cropped
        return find_lines(run(self.finder, image)), frame

    def read_line(self, page: Page, place: Line) -> tuple[list[Char], np.ndarray]:
        crop = page.cut(place)
        scores = run(self.reader, crop)[:, 0]
        classes = len(self.charset) + 1
        steps = scores.shape[0] // classes
        scores = scores.T.reshape(-1, classes)
        return decode(scores, self.charset, 4.0 / steps), crop

    def read(self, grey: np.ndarray, dpi: float = 200) -> list[TextLine]:
        """Reads a page whose sides are at most 16,000 pixels. The engine halves larger ones."""
        dpi = 200 if dpi < 50 else dpi
        page = Page(grey, max(dpi, max(grey.shape) * 1.2 / FINDER_LIMIT * FINDER_DPI))
        fits, frame = self.lines(page)
        places = [on_page(line, frame) for line in fits]

        # Lines of middling length tell whether the page is upside down.
        def far(i):
            return abs((fits[i].x1 - fits[i].x0) / fits[i].height - PROBE_LENGTH)

        probes = sorted(range(len(fits)), key=lambda i: (far(i), i))[:PROBES]
        read = {i: self.read_line(page, places[i]) for i in probes}
        is_flipped = False
        if probes and _confidence(read.values()) < SURE:
            turned = {i: self.read_line(page, turn_over(places[i])) for i in probes}
            if _confidence(turned.values()) > _confidence(read.values()):
                is_flipped, read = True, turned
                places = [turn_over(place) for place in places]
        for i in range(len(fits)):
            if i not in read:
                read[i] = self.read_line(page, places[i])

        words = [split_words(*read[i]) for i in range(len(fits))]
        kept = [i for i in range(len(fits)) if words[i]]
        boxes = [Box(fits[i].x0, fits[i].x1, fits[i].y, fits[i].height) for i in kept]
        if is_flipped:
            boxes = [Box(-box.x1, -box.x0, -box.y, box.height) for box in boxes]
        lines = []
        for number, block in enumerate(order(boxes)):
            for row in block:
                for k in row:
                    i = kept[k]
                    text = " ".join(word.text for word in words[i])
                    mean = sum(word.confidence for word in words[i]) / len(words[i])
                    lines.append(TextLine(text, mean, number, places[i], words[i]))
        return lines


def run(net, image: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        return net(torch.from_numpy(image)[None, None])[0].numpy()


def load(path: str):
    """The PyTorch module of a weights file, and the file's texts."""
    import torch

    from .format import ACTS, NONE, OPS, Node
    from .graph import Graph, Net

    with open(path, "rb") as f:
        raw = f.read()
    n_nodes, n_tensors, n_texts = struct.unpack_from("<IIQ", raw, 24)
    ops, acts = ({v: k for k, v in names.items()} for names in (OPS, ACTS))
    tensors = []
    for i in range(n_tensors):
        at = 64 * (1 + n_nodes + i)
        _, _, rank, *rest = struct.unpack_from("<24sII4IQQ", raw, at)
        values = np.frombuffer(raw, "<f4", rest[5] // 4, rest[4])
        tensors.append(torch.from_numpy(values.reshape(rest[:rank]).copy()))
    graph = Graph()
    weights = {}
    for i in range(n_nodes):
        v = struct.unpack_from("<16I", raw, 64 * (1 + i))
        in1 = None if v[3] == NONE else v[3]
        graph._push(Node(ops[v[0]], v[2], v[4], acts[v[1]], in1, v[5:7], v[7:9], v[9:13]))
        if v[13] != NONE:
            weights[i] = (tensors[v[13]], tensors[v[14]])
    net = Net(graph, batch_norm=False).eval()
    with torch.no_grad():
        for i, (weight, bias) in weights.items():
            is_depthwise = graph.nodes[i].op == "depthwise"
            weight = weight[:, None] if is_depthwise else weight.permute(0, 3, 1, 2)
            net.convs[str(i)].weight.copy_(weight)
            net.convs[str(i)].bias.copy_(bias)
    texts, at = {}, 64 * (1 + n_nodes + n_tensors)
    end = at + n_texts
    while at < end:
        a, b = struct.unpack_from("<II", raw, at)
        at += 8
        texts[raw[at : at + a].decode()] = raw[at + a : at + a + b].decode()
        at += a + b
    return net, texts
