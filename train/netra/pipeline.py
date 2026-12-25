# SPDX-License-Identifier: Apache-2.0
"""Reads a whole page with PyTorch, step by step as the engine does. docs/PIPELINE.md explains it.

    models = Models("models/finder.ntr", "models/reader.ntr")
    for line in models.read(grey, dpi=200): print(line.text)

This is the plain version of `src/skew.rs`, `src/lines.rs`, `src/ctc.rs` and `src/order.rs`, and
`heads.py` is that of `src/heads.rs`. Sums
are of integers and in the same order as there, so both give the same boxes for the same maps.
"""

import math
import struct
from dataclasses import dataclass, field, replace
from itertools import takewhile
from pathlib import Path

import numpy as np

from . import devanagari
from .dashes import reach_dashes
from .heads import BODY, Seen, find_kinds
from .hyphens import Joint, Split, find_joints
from .langid import Languages, rows_of
from .language import Language, best_text, choose, find_steps, whole_scores
from .lists import Look, are_numbers, find_lists, look
from .page import END_ROOM, FINDER_DPI, FINDER_LIMIT, LINE_HEIGHT, LINE_ROOM, WIDER, Frame, Line, Page, halve, widen
from .sideways import find_sideways, is_suspect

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


SHORTEST, LONGEST = 4, 100  # rows of letters
FEWEST = 2  # stretches of rows that tell the text's size; a single word can have as few
FULL_HEIGHT = 1.27  # of a line's box, in heights of what most strips see of it
LEAST_HEIGHT = 1.9  # the same, in heights of what they see of small letters and small text


@dataclass
class Turn:
    """What makes the lines level, and how large the text then is."""

    turns: int  # quarter turns to the left
    slope: int  # in units
    height: float  # of a line's box, in pixels at half the page's size, or 0 without text
    least: float  # the same if the page's small text is what counts, or 0 if there is too little


def _text_height(strips: np.ndarray, contrast: int) -> tuple[float, float]:
    """`height` and `least` of a `Turn`.

    A strip is about as wide as a letter or two. Its rows with much change are those with letters,
    so they come in stretches about as long as letters are high."""
    is_text = np.pad(strips >= contrast, ((1, 1), (0, 0)))
    steps = np.diff(is_text.astype(np.int8), axis=0).T
    lengths = np.nonzero(steps == -1)[1] - np.nonzero(steps == 1)[1]
    lengths = np.sort(lengths[(lengths >= SHORTEST) & (lengths < LONGEST)])
    n = len(lengths)
    if n < FEWEST:
        # From the first row with much change to the last. For a digit or a short word, that is how
        # high it is. On a page, it says that nothing is small.
        rows = np.nonzero(is_text.any(1))[0]
        return FULL_HEIGHT * float(rows[-1] - rows[0] + 1 if len(rows) else 0), 0.0
    # Letters like "d" and "p" and capitals are the longer ones. The longest are pictures.
    usual, small = (lengths[i * n // 10 : max((i + 1) * n // 10, i * n // 10 + 1)] for i in (7, 2))
    return (
        FULL_HEIGHT * float(usual.sum()) / float(len(usual)),
        LEAST_HEIGHT * float(small.sum()) / float(len(small)),
    )


def _best_slope(image: np.ndarray) -> tuple[int, int, np.ndarray]:
    h, w = image.shape
    n = -(-w // STRIP)
    # Letters change along a line, and rules don't, so only changes count.
    changes = np.abs(np.diff(image.astype(np.int64), axis=1))
    strips = np.pad(changes, ((0, 0), (0, n * STRIP - w + 1))).reshape(h, n, STRIP).sum(2)
    best = max((_slope_score(strips, s), -abs(s), s) for s in range(-STEEPEST, STEEPEST + 1, 2))
    around = [(_slope_score(strips, s), -abs(s), s) for s in (best[2] - 1, best[2] + 1)]
    score, _, slope = max([best] + around)
    return score, slope, strips


CLEAR = 3  # a quarter turn that scores this many times as much as the other one is right
SMALL = 120_000  # but not on a page of fewer pixels at half its size, an eighth of a usual one


def find_turns(page: Page) -> list[Turn]:
    """The turn, which is 0 or 1 quarter turns to the left. If the other one is not much worse,
    that comes second. A small image is first tried as it is.

    This can't tell a page from the same page upside down.
    """
    image = page.levels[1]
    score, slope, strips = _best_slope(image)
    turned_score, turned_slope, turned_strips = _best_slope(image.T)
    turns = [
        Turn(0, slope, *_text_height(strips, page.contrast())),
        Turn(1, -turned_slope, *_text_height(turned_strips, page.contrast())),
    ]
    if turned_score > score:
        # A narrow column of numbers or a single digit looks turned, too.
        if image.size < SMALL:
            return turns
        turns.reverse()
    is_clear = CLEAR * min(score, turned_score) <= max(score, turned_score)
    return turns[:1] if is_clear else turns


# ---------------------------------------------------------------------------------------------
# The finder's image: its scale, and leaving out the page's margins

BEST_HEIGHT = 14.0  # of a line in the finder's image
GOOD_HEIGHTS = 13.0, 20.0  # lines that are fine at 100 dpi
MOST_FINE, MOST_COARSE = 2.5, 0.25  # times 100 dpi


def finder_scale(page: Page, turn: Turn) -> float:
    """How many of the page's pixels one of the finder's covers."""
    usual = page.dpi / FINDER_DPI
    times = 1.0
    height = turn.height * 2.0 / usual  # at 100 dpi
    if 0.0 < height < GOOD_HEIGHTS[0]:
        times = min(BEST_HEIGHT / height, MOST_FINE)
    # On a smaller image the finder would miss small text, so there must not be any.
    height = min(turn.height, turn.least) * 2.0 / usual
    if height > GOOD_HEIGHTS[1]:
        times = max(BEST_HEIGHT / height, MOST_COARSE)
    return max(usual / times, max(page.levels[0].shape) * 1.2 / FINDER_LIMIT)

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
            if large > 1.4 * small or gap > 0.4 * small or gap < -0.5 * small:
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


DOUBTFUL = 0.7  # a line with a character below this is read again with the language model


def improve(
    chars: list[Char], scores: np.ndarray, charset: str, step_width: float, language: Language
) -> list[Char]:
    """Reads the line again with the language model's help, if a character is doubtful."""
    if all(char.confidence >= DOUBTFUL for char in chars):
        return chars
    whole = whole_scores(scores)
    text = best_text(whole, charset, language)
    if [charset[c - 1] for c in text.classes()] == [char.char for char in chars]:
        return chars
    improved = []
    for c, t in zip(text.classes(), find_steps(whole, text)):
        shares = np.exp(np.maximum(scores[t] - scores[t].max(), -40.0))
        confidence = float(shares[c] / shares.sum())
        improved.append(Char(charset[c - 1], confidence, t * step_width, (t + 1) * step_width))
    return improved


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

SMALLEST_GUTTER = 0.5  # that cuts a line, in heights of the lines around it
SMALLEST_GAP = 0.2  # between the lines of two columns, in heights of the zone's lines
LARGEST_SPACE = 2.5  # between lines of one column, in heights
# From one line of a column to the next, in usual steps. Typed letters have a lot of space between
# their lines, and more between paragraphs.
LARGEST_STEP = 2.0
EVEN = 0.15  # steps differ from the usual one by less than this share of it
EVEN_STEPS = 4  # that a typed letter has at least
REACH = 0.35  # lines side by side overlap by this share of their height, to each side
# From one row of a paragraph to the next, in heights, if the rows around keep the same step.
LARGEST_EVEN_STEP = 3.5
LARGEST_LONE_STEP = 2.2  # the same if there are only two rows
MOST_HEADS = 4  # lines that stand alone above or below columns and can hide their gutters
DEEPEST = 6
LONGEST_LABEL = 3.0  # of numbers and marks beside a column, in heights
FILL = 0.7  # of its column's width that a row of running text covers
SPLIT_ROWS = 4  # above and below a line, that can show a gutter in it
ALIGNED_ROWS = 4  # show a gutter if the text goes on at the same place in all of them, as a column does
ALIGNED = 0.3  # how far from that place, in heights
ALIGNED_GUTTER = 0.8  # how wide such a gutter has to be in the line itself, in heights
# The same, in usual spaces of the line. Typewriters make all spaces wide, and some line up by chance.
ALIGNED_SPACES = 2.0
SHORTEST_PART = 8.0  # of the line's parts on both sides of such a gutter, in heights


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
    for i in sorted(which, key=lambda i: (boxes[i].y - REACH * boxes[i].height, i)):
        box = boxes[i]
        if bands and box.y - REACH * box.height < end:
            bands[-1].append(i)
            end = max(end, box.y + REACH * box.height)
        else:
            bands.append([i])
            end = box.y + REACH * box.height
    return bands


def _spans(boxes: list[Box], which: list[int]) -> list[float]:
    """The width of each row, in heights. Wide spaces cut some lines into several boxes."""
    spans = []
    for row in _rows(boxes, which):
        wide = max(boxes[i].x1 for i in row) - boxes[row[0]].x0
        spans.append(wide / boxes[row[0]].height)
    return spans


def _are_prose(boxes: list[Box], columns: list[list[int]]) -> list[bool]:
    """Which columns could be running text: most rows reach about as far as the next column."""
    left = [min(boxes[i].x0 for i in column) for column in columns]
    right = [max(boxes[i].x1 for i in column) for column in columns]
    are_prose = []
    for k, column in enumerate(columns):
        end = left[k + 1] if k + 1 < len(columns) else right[k]
        inked, heights, starts = [], [], []
        for row in _rows(boxes, column):
            inked.append(sum(boxes[i].x1 - boxes[i].x0 for i in row))
            heights.append(boxes[row[0]].height)
            starts.append(boxes[row[0]].x0)
        # A few lines can start further left, such as those of a side column under one wide head.
        width = end - median(starts)
        are_prose.append(median(inked) >= max(7.0 * median(heights), FILL * width))
    return are_prose


def _count_aligned(boxes: list[Box], some: list[int], others: list[int]) -> int:
    """How many lines have one of the others beside them."""
    count = 0
    for i in some:
        near = REACH * boxes[i].height
        count += any(abs(boxes[j].y - boxes[i].y) < near for j in others)
    return count


def _count_paired(boxes: list[Box], some: list[int]) -> int:
    """How many lines have another of them beside them."""
    count = 0
    for i in some:
        near = REACH * boxes[i].height
        count += any(abs(boxes[j].y - boxes[i].y) < near for j in some if j != i)
    return count


def _is_table(boxes: list[Box], columns: list[list[int]]) -> bool:
    """Cells stand side by side, and at most one column could be running text."""
    prose = sum(_are_prose(boxes, columns))
    if prose >= 2:
        return False
    total = sum(len(column) for column in columns)
    aligned = []
    for k, column in enumerate(columns):
        others = [i for j, c in enumerate(columns) if j != k for i in c]
        aligned.append(_count_aligned(boxes, column, others))
    if 10 * sum(aligned) >= (7 if prose == 0 else 9) * total:
        return True
    # A wide head can hide the gutters between some columns. Then their cells stand side by side in
    # what looks like one column, and the others have only some of its rows.
    rest = [column for column, n in zip(columns, aligned) if 10 * n < 9 * len(column)]
    return prose == 0 and len(rest) == 1 and 10 * _count_paired(boxes, rest[0]) >= 9 * len(rest[0])


def _find_labels(
    boxes: list[Box], looks: list[Look], columns: list[list[int]]
) -> list[tuple[list[int], list[int]]]:
    """The columns, each with the numbers and marks that stand beside its lines."""
    found: list[tuple[list[int], list[int]]] = []
    labels: list[int] = []
    for k, column in enumerate(columns):

        def belong_to(other, column=column):
            return 5 * _count_aligned(boxes, column, other) >= 4 * len(column)

        is_narrow = median(_spans(boxes, column)) < LONGEST_LABEL
        if is_narrow and k + 1 < len(columns) and belong_to(columns[k + 1]):
            labels += column
            continue
        # Numbers after the entries of an index can be long, such as LXXXVIII.
        if (is_narrow or are_numbers(looks, column)) and found and belong_to(found[-1][0]):
            found[-1][1].extend(labels + column)
            labels = []
            continue
        found.append((column, labels))
        labels = []
    return found


def _put_labels(boxes: list[Box], blocks: list[list[list[int]]], labels: list[int]) -> None:
    """Puts each label into the row beside it, or else into the nearest one."""
    for i in labels:
        label, best = boxes[i], None
        for row in (row for block in blocks for row in block):
            for other in (boxes[j] for j in row):
                up = abs(other.y - label.y)
                aside = max(other.x0 - label.x1, label.x0 - other.x1)
                away = (0.0, aside) if up < REACH * label.height else (up, 0.0)
                if best is None or away < best[0]:
                    best = (away, row)
        best[1].append(i)
        best[1].sort(key=lambda j: (boxes[j].x0, j))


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


def _free_part(gap: tuple[float, float], spans: list[tuple[float, float]]) -> tuple[float, float]:
    """The widest part of the gap that no span reaches into, or the first of them."""
    best, end = (gap[0], gap[0]), gap[0]
    for x0, x1 in [*sorted(spans), (gap[1], gap[1])]:
        x0 = min(x0, gap[1])
        if x0 - end > best[1] - best[0]:
            best = (end, x0)
        end = max(end, x1)
    return best


def split_lines(boxes: list[Box], words: list[list[tuple[float, float]]]) -> list[tuple[int, int, int]]:
    """Cuts lines that run on into the next column, or into the next cell of a table. `words` has
    where each line's words start and end. Gives pieces: (line, first word, last + 1).

    Pieces of one line can show the gutter to the lines around it, so this goes on until no line
    has to be cut."""
    pieces = [(i, 0, len(spans)) for i, spans in enumerate(words)]
    while True:
        spans = [words[i][a:b] for i, a, b in pieces]
        parts = [
            boxes[i] if b - a == len(words[i]) else replace(boxes[i], x0=some[0][0], x1=some[-1][1])
            for (i, a, b), some in zip(pieces, spans)
        ]
        cut = _split_once(parts, spans)
        if len(cut) == len(pieces):
            return pieces
        pieces = [(pieces[k][0], pieces[k][1] + a, pieces[k][1] + b) for k, a, b in cut]


def _split_once(boxes: list[Box], words: list[list[tuple[float, float]]]) -> list[tuple[int, int, int]]:
    """A wide space in a line is a gutter if two of the rows around it have lines on both sides of
    it, and those to the right start about where the line goes on. Or if it has much text on both
    sides, and four rows leave the space free and have a word that starts right after it."""
    rows = _rows(boxes, list(range(len(boxes))))
    row_of = {i: r for r, row in enumerate(rows) for i in row}

    def count_shown(i: int, gap: tuple[float, float], step: int) -> tuple[int, int]:
        """How many of the rows above or below line i have lines on both sides of the gutter, and
        how many a word that starts right after it."""
        line, r, y, count, aligned, seen = boxes[i], row_of[i] + step, boxes[i].y, 0, 0, 0
        free = gap
        while 0 <= r < len(rows) and seen < SPLIT_ROWS:
            row = rows[r]
            r += step
            near = [k for k in row if boxes[k].x1 > line.x0 and boxes[k].x0 < line.x1]
            if not near:
                continue
            if abs(boxes[near[0]].y - y) > LARGEST_SPACE * line.height:
                break
            y = boxes[near[0]].y
            seen += 1
            spans = [span for k in near for span in words[k]]
            free = _free_part(free, spans)
            if free[1] - free[0] < SMALLEST_GUTTER * line.height:
                break
            middle = (free[0] + free[1]) / 2
            starts = [boxes[k].x0 for k in row if boxes[k].x0 >= middle]
            has_left = any(boxes[k].x1 <= middle for k in row)
            count += has_left and bool(starts) and abs(min(starts) - gap[1]) < line.height
            starts = [x0 for x0, _ in spans if x0 >= middle]
            aligned += bool(starts) and abs(min(starts) - gap[1]) < ALIGNED * line.height
        return count, aligned

    pieces = []
    for i, line in enumerate(boxes):
        first = 0
        spaces = [b[0] - a[1] for a, b in zip(words[i], words[i][1:])]
        usual_space = median(spaces) if spaces else 0.0
        for k in range(1, len(words[i])):
            gap = (words[i][k - 1][1], words[i][k][0])
            if gap[1] - gap[0] < SMALLEST_GUTTER * line.height:
                continue
            above, below = count_shown(i, gap, -1), count_shown(i, gap, 1)
            shortest = min(gap[0] - line.x0, line.x1 - gap[1])
            is_aligned = (
                gap[1] - gap[0] > max(ALIGNED_GUTTER * line.height, ALIGNED_SPACES * usual_space)
                and shortest > SHORTEST_PART * line.height
                and above[1] + below[1] >= ALIGNED_ROWS
            )
            if above[0] + below[0] >= 2 or is_aligned:
                pieces.append((i, first, k))
                first = k
        pieces.append((i, first, len(words[i])))
    return pieces


def _steps(boxes, which):
    """The way down from each line to the next one below it, if there is one."""
    steps = []
    for i in which:
        line = boxes[i]
        below = [
            boxes[j].y - line.y
            for j in which
            if boxes[j].y - line.y >= 0.5 * line.height and boxes[j].x0 < line.x1 and boxes[j].x1 > line.x0
        ]
        if below:
            steps.append(min(below))
    return steps


def _usual_step(boxes, which):
    """The usual one of them, or 0 if no line is below another."""
    steps = _steps(boxes, which)
    return median(steps) if steps else 0.0


class _Bands:
    """Bands of lines, from top to bottom, and the space above each."""

    def __init__(self, boxes: list[Box], which: list[int]):
        self.boxes = boxes
        self.bands = _bands(boxes, which)
        self.usual = median([boxes[i].height for i in which])
        self.least = SMALLEST_GAP * self.usual
        self.step = _usual_step(boxes, which)
        self.tops = [min(boxes[i].y - REACH * boxes[i].height for i in b) for b in self.bands]
        self.bottoms = [max(boxes[i].y + REACH * boxes[i].height for i in b) for b in self.bands]

    def lines(self, a, b):
        return [i for band in self.bands[a:b] for i in band]

    def space(self, k):
        """Between band k and the one before it."""
        return self.tops[k] - self.bottoms[k - 1]

    def gutters(self, a, b):
        return _free([self.boxes[i] for i in self.lines(a, b)], self.least)

    def columns(self, a, b):
        ends = [end for _, end in self.gutters(a, b)]
        columns: list[list[int]] = [[] for _ in range(len(ends) + 1)]
        for i in self.lines(a, b):
            columns[sum(self.boxes[i].x0 >= end for end in ends)].append(i)
        return columns

    def rows(self, a, b):
        return _rows(self.boxes, self.lines(a, b))

    def is_table(self, a, b):
        return _is_table(self.boxes, self.columns(a, b))

    def is_running(self, k, space, inner):
        """Whether band k is a running head or foot: one row with a gap in it, away from the text.
        Its gap says nothing about columns."""
        is_away = space >= self.usual and space >= 1.5 * inner
        return is_away and len(self.rows(k, k + 1)) == 1 and bool(self.gutters(k, k + 1))

    def is_inside(self, k, a, b):
        """Whether the space above band k may be one within columns, of which the bands a to b are a
        part."""
        if self.space(k) < LARGEST_SPACE * self.usual:
            return True
        columns = self.columns(a, b)
        step = max(self.even_step(columns) or 0.0, self.step)
        largest = LARGEST_STEP * step - 2 * REACH * self.usual
        return self.space(k) < largest and sum(_are_prose(self.boxes, columns)) >= 2

    def even_step(self, columns):
        """The largest of the columns' usual steps, if all of them could be typed letters: running
        text with mostly even steps. Those of a table can be of any size."""
        largest = 0.0
        for column in columns:
            usual = _usual_step(self.boxes, column)
            even = sum(abs(step - usual) < EVEN * usual for step in _steps(self.boxes, column))
            if even < EVEN_STEPS or 2 * even < len(column):
                return None
            largest = max(largest, usual)
        return largest if all(_are_prose(self.boxes, columns)) else None

    def tallest(self, a, b):
        """The tallest stretch of the bands a to b with a gutter through all of it."""
        best = None
        for seed in range(a, b):
            c, d = seed, seed + 1
            # The lines of two typed letters can stand at different heights, all of them. If only some
            # do, the search from the others finds the columns.
            is_in_turn = not self.gutters(c, d)
            if is_in_turn:
                if d == b or self.space(d) >= LARGEST_SPACE * self.usual or not self.gutters(c, d + 1):
                    continue
                d += 1
            while d < b and self.is_inside(d, c, d) and self.gutters(c, d + 1):
                d += 1
            while c > a and self.is_inside(c, c, d) and self.gutters(c - 1, d):
                c -= 1
            if d - c >= 3 and self.is_running(c, self.space(c + 1), self.space(c + 2)):
                c += 1
            if d - c >= 3 and self.is_running(d - 1, self.space(d - 1), self.space(d - 2)):
                d -= 1
            if not self.gutters(c, d) or len(self.rows(c, d)) < 3:
                continue
            if is_in_turn and any(self.gutters(k, k + 1) for k in range(c, d)):
                continue
            if is_in_turn and self.even_step(self.columns(c, d)) is None:
                continue
            height = self.bottoms[d - 1] - self.tops[c]
            if best is None or height > best[0]:
                best = (height, c, d)
        return best and best[1:]

    def without_heads(self, a, b):
        """Leaves out lines that stand alone above or below a stretch and hide one of its gutters,
        such as the title of a list that has four columns."""

        def lone_lines(bands):
            return len(list(takewhile(lambda band: len(band) == 1, bands[:MOST_HEADS])))

        def count(c, d):
            return len(self.gutters(c, d)) if c < d and len(self.rows(c, d)) >= 3 else -1

        above, below = lone_lines(self.bands[a:b]), lone_lines(self.bands[a:b][::-1])
        c = max(range(a, a + above + 1), key=lambda k: (count(k, b), -k))
        d = max(range(b - below, b + 1), key=lambda k: (count(c, k), k))
        return c, d

    def is_cut(self, a, b, k):
        """Whether there is more space above band k than the bands around it keep."""
        near = min(self.space(j) for j in range(max(k - 1, a + 1), min(k + 2, b)))
        return self.space(k) >= 1.2 * self.usual and self.space(k) > 1.3 * near

    def without_tables(self, a, b):
        """Cuts a stretch with gutters into tables and columns: (first, last + 1, is table)."""
        cuts = [a] + [k for k in range(a + 1, b) if self.is_cut(a, b, k)] + [b]
        parts = []
        for c, d in zip(cuts, cuts[1:]):
            has_cells = bool(self.gutters(c, d)) and len(self.rows(c, d)) >= 3
            is_table = has_cells and self.is_table(c, d)
            if parts and not is_table and not parts[-1][2]:
                c = parts.pop()[0]
            parts.append((c, d, is_table))
        return parts if any(part[2] for part in parts) else [(a, b, self.is_table(a, b))]


def order(boxes: list[Box], looks: list[Look] | None = None, which: list[int] | None = None, depth: int = 0):
    """Blocks of rows of indices into `boxes`, in the order that a person reads them."""
    looks = looks or [Look()] * len(boxes)
    if which is None:
        which = list(range(len(boxes)))
    if not which:
        return []
    blocks = []
    page = _Bands(boxes, which)
    # Stretches of bands from top to bottom, of which the last is next.
    waiting = [(0, len(page.bands))]
    while waiting:
        a, b = waiting.pop()
        if a == b:
            continue
        found = None if depth == DEEPEST else page.tallest(a, b)
        if found is None:
            blocks += _paragraphs(boxes, page.lines(a, b))
            continue
        c, d = found
        if a < c:
            waiting += [(d, b), (c, d), (a, c)]
            continue
        waiting.append((d, b))
        e, f = page.without_heads(c, d)
        lists = find_lists(looks, page.columns(e, f), lambda some: _rows(boxes, some))
        if lists:
            if c < e:
                blocks += _paragraphs(boxes, page.lines(c, e))
            for one in lists:
                blocks += order(boxes, looks, one, depth + 1)
            waiting.append((f, d))
            continue
        for c, d, is_table in page.without_tables(c, d):
            if is_table:
                blocks.append(page.rows(c, d))
                continue
            for column, labels in _find_labels(boxes, looks, page.columns(c, d)):
                some = order(boxes, looks, column, depth + 1)
                _put_labels(boxes, some, labels)
                blocks += some
    return blocks


def _paragraphs(boxes: list[Box], which: list[int]) -> list[list[list[int]]]:
    """Cuts one column where the space between rows or the size of the text changes."""
    rows = _rows(boxes, which)
    steps = [boxes[b[0]].y - boxes[a[0]].y for a, b in zip(rows, rows[1:])]
    blocks = [[rows[0]]]
    for k, (above, row) in enumerate(zip(rows, rows[1:])):
        a, b = boxes[above[0]].height, boxes[row[0]].height
        # The space that the rows around this one keep.
        around = steps[max(k - 1, 0) : k + 2]
        # Typed letters have a lot of space between all their lines.
        largest = LARGEST_EVEN_STEP if len(around) > 1 else LARGEST_LONE_STEP
        is_apart = steps[k] > 1.3 * min(around) or steps[k] > largest * max(a, b)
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
    words: list[Word] = field(default_factory=list)  # their columns are those of the whole line's crop
    kind: str = BODY
    joint: Joint | None = None  # if the line's end splits its last word


LEADER = 4  # dots that lead to what is right of them
PROBES = 6  # lines that tell whether the page is turned right
PROBE_LENGTH = 15.0  # in heights, if there is a choice
SURE = 0.9  # upright text reads with at least this mean confidence
LIKELY = 0.75  # single lines in Devanagari with this, and with the readers of English a page in another language
FLIPPED = 1.0  # a page is upside down if the probes read better so, by more than this sum
PLAIN = 5.0  # if the sums differ by less, more lines have to tell
# A page that may have large letters is tried again at a quarter of its size, unless that is too
# small to have text.
SMALLER = 4
LEAST_SIDE = 16
LARGE = 80.0  # the height of large letters' lines, at 200 dpi
FEW = 10  # characters in the first lines that are read
MANY = 20  # lines of a page of usual text
LEAST_CERTAIN = 0.6  # lines with less than this are mostly specks, pictures or the page behind


def turn_over(place: Line) -> Line:
    return replace(place, ux=-place.ux, uy=-place.uy, bend=-place.bend)


def larger(place: Line, times: int) -> Line:
    """The same line on a page that is `times` larger."""
    cx, cy, length, height = (times * v for v in (place.cx, place.cy, place.length, place.height))
    return Line(cx, cy, place.ux, place.uy, length, height, place.bend / times)


def page_ends(frame: Frame, shape: tuple[int, int], is_flipped: bool) -> tuple[float, float]:
    """Where the page starts and ends from top to bottom, after it is turned upright."""
    h, w = shape
    size = frame.ux * frame.ux + frame.uy * frame.uy
    corners = [
        ((y - frame.oy) * frame.ux - (x - frame.ox) * frame.uy) / size
        for x, y in ((0.0, 0.0), (w, 0.0), (0.0, h), (w, h))
    ]
    return (-max(corners), -min(corners)) if is_flipped else (min(corners), max(corners))


def upright_box(fit: Fit, is_flipped: bool) -> Box:
    if is_flipped:
        return Box(-fit.x1, -fit.x0, -fit.y, fit.height)
    return Box(fit.x0, fit.x1, fit.y, fit.height)


def part_of_box(fit: Fit, is_flipped: bool, span: tuple[float, float]) -> Box:
    """The part of the line's box from one place in it to another."""
    x0, x1 = span
    y = -at(fit, (-x1 + -x0) / 2) if is_flipped else at(fit, (x0 + x1) / 2)
    return Box(x0, x1, y, fit.height)


def word_spans(words: list[Word], box: Box, place: Line) -> list[tuple[float, float]]:
    """Where the words start and end in the line's box."""
    step = place.height * LINE_ROOM / LINE_HEIGHT
    middle = place.length / step / 2.0 + END_ROOM
    step = step * (box.x1 - box.x0) / place.length
    x = (box.x0 + box.x1) / 2.0
    return [(x + (word.x0 - middle) * step, x + (word.x1 - middle) * step) for word in words]


def leader(text: str) -> tuple[bool, bool]:
    """Whether the text has a row of dots, as in a table of contents before a page's number, and
    whether it ends in one. Dots alone are an empty cell of a table."""
    dots = 0
    has_text = has_row = False
    for char in text:
        if char in ".·•":
            dots += 1
            has_row |= has_text and dots >= LEADER
        elif char != " ":
            has_text, dots = True, 0
    return has_row, has_text and dots >= LEADER


def joined(a: TextLine, b: TextLine) -> TextLine:
    """One line of two that stand side by side. The words' columns stay those of their own crops."""
    one, two = a.place, b.place
    x, y = one.cx - one.ux * one.length / 2, one.cy - one.uy * one.length / 2
    dx = two.cx + two.ux * two.length / 2 - x
    dy = two.cy + two.uy * two.length / 2 - y
    length = max(math.sqrt(dx * dx + dy * dy), 1.0)
    place = Line(x + dx / 2, y + dy / 2, dx / length, dy / length, length, one.height)
    words = a.words + b.words
    mean = (a.confidence * len(a.words) + b.confidence * len(b.words)) / len(words)
    return TextLine(f"{a.text} {b.text}", mean, a.block, place, words, a.kind)


def without_rules(is_rule: list[bool], line: int, a: int, b: int) -> tuple[int, int, int] | None:
    """A piece of a line without the marks at its ends that are rules."""
    while a < b and is_rule[a]:
        a += 1
    while a < b and is_rule[b - 1]:
        b -= 1
    return (line, a, b) if a < b else None


def part_of(place: Line, words: list[Word]) -> Line:
    """The place of some of the line's words."""
    step = place.height * LINE_ROOM / LINE_HEIGHT
    middle = place.length / step / 2.0 + END_ROOM
    start, end = (words[0].x0 - middle) * step, (words[-1].x1 - middle) * step
    t = (start + end) / 2
    down, slope = place.bend * t * t, 2 * place.bend * t
    c = 1.0 / math.sqrt(1.0 + slope * slope)
    return replace(
        place,
        cx=place.cx + t * place.ux - down * place.uy,
        cy=place.cy + t * place.uy + down * place.ux,
        ux=(place.ux - slope * place.uy) * c,
        uy=(place.uy + slope * place.ux) * c,
        length=end - start,
    )


@dataclass
class Reading:
    chars: list[Char]
    crop: np.ndarray
    # The sum of the characters' confidences before the language model's help, and how many.
    certainty: float
    count: int
    has_headline: bool
    is_headed: bool  # also with gaps between the letters

    def text(self) -> str:
        return "".join(char.char for char in self.chars)

    def is_hindi(self) -> bool:
        """Whether it has letters in Devanagari."""
        return any(devanagari.is_in_word(char.char) for char in self.chars)

    def is_plain(self) -> bool:
        """Whether it has letters, and none of them are in Devanagari."""
        return not self.is_hindi() and any(char.char.isalpha() for char in self.chars)

    def is_text(self) -> bool:
        return self.certainty >= LEAST_CERTAIN * self.count

    def signs(self) -> str:
        """All that is no letter and no space."""
        return "".join(char for char in self.text() if not char.isalpha() and not char.isspace())

    def has_letters(self) -> bool:
        """Whether it can tell which way is up. A rule in a chart reads as a sure row of dashes, and also
        upside down."""
        return any(char.char.isalnum() for char in self.chars)

    def has_only_dashes(self) -> bool:
        """Then it is a rule on the page, or a part of one. Text rarely has dashes alone."""
        return all(char.char in "-–—_" for char in self.chars)


def count_telling(readings: list[Reading]) -> int:
    """The characters in lines with letters."""
    return sum(reading.count for reading in readings if reading.has_letters())


def sum_up(readings: list[Reading]) -> tuple[float, float]:
    """How far the confidences of characters in lines with letters are above those of junk, summed up,
    and their mean."""
    total = sum(reading.certainty for reading in readings if reading.has_letters())
    count = count_telling(readings)
    return total - LEAST_CERTAIN * count, total / max(count, 1)


@dataclass
class Attempt:
    """The page's lines after one of the turns, of which only a few are read."""

    fits: list[Fit]
    places: list[Line]
    readings: dict[int, Reading]
    is_flipped: bool
    certainty: float
    is_sure: bool
    ends: tuple[float, float]  # the top and the bottom of the upright page, in the units of `fits`
    read: int  # characters in the first lines that were read
    readers: "Readers"  # those of the page's language

    def may_be_large(self, dpi: float) -> bool:
        """Whether the letters may be too large for the finder, as in the title of a poster. It
        then gives large lines, or a few pieces of them, or nothing."""
        height = median([place.height for place in self.places] or [0.0])
        is_large = height * 200 > LARGE * max(dpi, 200)
        return is_large or self.read < FEW or not self.is_sure and len(self.places) < MANY


# A line with a character of less confidence than this goes to the careful reader too.
UNSURE = 0.9
# Where the careful reader's mean confidence is less than this, and the first reader disagrees, it
# also reads the line a little wider.
HARD = 0.95


class Readers:
    """The reader, and what may lie next to it: the careful reader and their language model."""

    def __init__(self, reader: str, language: str | None = None):
        self.reader, texts = load(reader)
        self.charset = texts["charset"]
        # Accents on capitals stand above a line's box, so some readers see a little more there.
        self.rise = int(texts.get("rise", 0))
        self.is_shaped = devanagari.HOOK in self.charset
        careful = Path(reader).parent / "careful.ntr"
        self.careful = load(careful)[0] if careful.exists() else None
        beside = Path(reader).parent / "language.nlm"
        path = language or (beside if beside.exists() else None)
        self.language = Language(path) if path else None

    def read_line(self, page: Page, place: Line, has_help: bool = True) -> Reading:
        """Reads a line, by default with the language model's help."""
        crop = page.cut(place, self.rise) if self.rise else page.cut(place)
        found = [self.decoded(self.reader, crop)]
        is_doubtful = any(char.confidence < UNSURE for char in found[0][0])
        if self.careful and is_doubtful:
            found.insert(0, self.decoded(self.careful, crop))
        chars = found[0][0]
        certainty, count = sum(char.confidence for char in chars), len(chars)
        # What is no text stays out anyway.
        if self.language and has_help and certainty >= LEAST_CERTAIN * count:
            texts = []
            # The careful reader is as good at a wider line, but makes other mistakes.
            differ = len({"".join(char.char for char in each) for each, _, _ in found}) > 1
            if differ and certainty < HARD * count:
                found.insert(1, self.decoded(self.careful, widen(crop), 1 / WIDER))
            for each, scores, width in found:
                texts += [each, improve(each, scores, self.charset, width, self.language)]
            chars = texts[1]
            if len(found) > 1:
                numbers = [[self.charset.index(char.char) + 1 for char in text] for text in texts]
                scores = [whole_scores(scores) for _, scores, _ in found]
                chars = [texts[k][i] for k, i in choose(numbers, scores, self.charset, self.language)]
        if self.is_shaped:
            shapes = "".join(char.char for char in chars)
            chars = [replace(chars[i], char=c) for i in devanagari.places(shapes) for c in devanagari.spelling(shapes[i])]
        # What reads well is in the right script.
        is_unsure = certainty < SURE * count
        has_headline, is_headed = (is_unsure and devanagari.has_headline(crop, n) for n in (devanagari.LONG, devanagari.SPACED))
        return Reading(chars, crop, certainty, count, has_headline, is_headed)

    def decoded(self, reader, crop: np.ndarray, scale=1.0) -> tuple[list[Char], np.ndarray, float]:
        """What a reader alone says, its scores as [steps, classes], and how many of the line's
        columns belong to a step. The line is `scale` times as wide as the crop."""
        scores = run(reader, crop)[:, 0]
        classes = len(self.charset) + 1
        width = 4.0 * classes / scores.shape[0] * scale
        scores = scores.T.reshape(-1, classes)
        return decode(scores, self.charset, width), scores, width


@dataclass
class Probed:
    """A page's first lines, and whether they read better upside down."""

    readings: dict[int, Reading]
    mean: float
    is_flipped: bool
    certainty: float


def are_many(lines) -> bool:
    """Whether what is asked holds for so many of the lines that the whole page may be in Devanagari."""
    lines = [*lines]
    return 0 < len(lines) <= 3 * sum(lines)


class Models:
    """All models. `wanted` is the language of all pages, or "auto". `found` is that of the last page."""

    def __init__(self, finder: str, reader: str, language: str | None = None, wanted: str = "auto"):
        """Takes the careful reader next to the reader, if there is one. Also the language model,
        if none is given, and the folders `latin`, with the readers of other languages in that script, and
        `devanagari`, with those of Hindi."""
        self.finder, _ = load(finder)
        self.english = Readers(reader, language)
        folder = Path(reader).parent / "devanagari"
        is_there = (folder / "reader.ntr").exists() and wanted in ("auto", *devanagari.LANGUAGES)
        self.hindi = Readers(folder / "reader.ntr") if is_there else None
        folder = Path(reader).parent / "latin"
        is_there = (folder / "reader.ntr").exists() and wanted not in ("en", *devanagari.LANGUAGES)
        self.latin = Readers(folder / "reader.ntr") if is_there else None
        self.languages = Languages(folder / "languages.nli") if is_there else None
        self.wanted, self.found = wanted, ""

    def read_line(self, page: Page, place: Line) -> Reading:
        return self.english.read_line(page, place)

    def evidence(self, readings: list[Reading]) -> np.ndarray:
        """The scores of each language in Latin letters for all that is text."""
        return sum((self.languages.score(reading.text()) for reading in readings if reading.is_text()),
                   np.zeros(len(self.languages.names), np.int64))

    def is_foreign(self, readings: list[Reading]) -> bool:
        return self.languages.is_foreign(self.evidence(readings))

    def is_odd(self, reading: Reading) -> bool:
        """Whether a single line is in another language, or has names from one. Formulas can look
        like that too, but have fewer letters."""
        seen = sum(not char.char.isspace() for char in reading.chars)
        letters = seen - len(reading.signs())
        return 10 * letters >= 7 * seen and self.is_foreign([reading])

    def lines(self, page: Page, turn: Turn) -> tuple[list[Fit], Frame]:
        # A tenth of a degree isn't worth sampling the whole page at an angle.
        slope = 0.0 if abs(turn.slope) < 2 else turn.slope / SLOPE_UNITS
        image, frame = page.finder_input(turn.turns, slope, finder_scale(page, turn))
        cropped = crop_to_ink(image, frame)
        if cropped is None:
            return [], frame
        image, frame = cropped
        fits = find_lines(run(self.finder, image))
        reach_dashes(fits, image)
        return fits, frame

    def try_turn(self, page: Page, turn: Turn) -> Attempt:
        """Finds the lines after a turn, and reads a few of them, also upside down if need be."""
        fits, frame = self.lines(page, turn)
        places = [on_page(line, frame) for line in fits]

        # Lines of middling length tell whether the page is upside down.
        def far(i):
            return abs((fits[i].x1 - fits[i].x0) / fits[i].height - PROBE_LENGTH)

        sequence = sorted(range(len(fits)), key=lambda i: (far(i), i))
        first = {"auto": self.english, "en": self.english, "hi": self.hindi, "mr": self.hindi}.get(self.wanted, self.latin) or self.english
        found = self.probe(page, places, sequence, first, self.hindi is not None and self.wanted == "auto")
        if found is None:
            hindi = self.probe(page, places, sequence, self.hindi, False)
            # Marks in drawings can look as if they had a headline.
            is_hindi = are_many(reading.is_hindi() for reading in hindi.readings.values())
            other = None if is_hindi and hindi.mean >= SURE else self.probe(page, places, sequence, first, False)
            if other and (not is_hindi or other.certainty >= hindi.certainty):
                found = other
            else:
                found, first = hindi, self.hindi
        readings, mean, is_flipped = found.readings, found.mean, found.is_flipped
        if is_flipped:
            places = [turn_over(place) for place in places]
        readers = first
        # Which way is up shows in any language, and now also in which one.
        if self.latin and readers is self.english and mean >= LIKELY and self.is_foreign(list(readings.values())):
            readers = self.latin
            readings = {i: readers.read_line(page, places[i]) for i in readings}
            _, mean = sum_up(list(readings.values()))
        # The other turn may have read fewer lines.
        certainty, _ = sum_up([readings[i] for i in sequence[:PROBES]])
        ends = page_ends(frame, page.levels[0].shape, is_flipped)
        read = count_telling(list(readings.values()))
        return Attempt(fits, places, readings, is_flipped, certainty, mean >= SURE, ends, read, readers)

    def probe(self, page: Page, places: list[Line], sequence: list[int], readers: Readers, looks: bool) -> Probed | None:
        """Reads the first lines of a sequence, and also upside down if need be. If it `looks`, it gives up
        when lines have headlines."""
        readings, turned, is_flipped = {}, {}, False
        while True:
            some = sequence[len(readings) :][:PROBES]
            readings |= {i: readers.read_line(page, places[i]) for i in some}
            certainty, mean = sum_up(list(readings.values()))
            if looks and are_many(reading.is_headed for reading in readings.values()):
                return None
            if not readings or not turned and mean >= SURE:
                break
            turned |= {i: readers.read_line(page, turn_over(places[i])) for i in some}
            if looks and are_many(reading.is_headed for reading in turned.values()):
                return None
            other_certainty, other_mean = sum_up(list(turned.values()))
            # Pictures can give many lines that are no text either way.
            if abs(other_certainty - certainty) < PLAIN and len(readings) < len(places):
                continue
            if other_mean > mean and other_certainty > certainty + FLIPPED:
                mean, readings, is_flipped = other_mean, turned, True
            break
        # The other turn may have read fewer lines.
        certainty, _ = sum_up([readings[i] for i in sequence[:PROBES] if i in readings])
        return Probed(readings, mean, is_flipped, certainty)

    def settle_script(self, page: Page, attempt: Attempt):
        """Reads lines again that seem to be in another script than most of the page."""
        readings, is_hindi = attempt.readings, attempt.readers is self.hindi
        for is_second in (False, True):
            # The headlines of worn print have gaps. So if some lines are in Hindi, all doubtful ones may be.
            if is_second and (is_hindi or not any(reading.is_hindi() for reading in readings.values())):
                return
            for i in sorted(readings):
                old = readings[i]
                is_doubtful = not old.is_hindi() and old.certainty < SURE * old.count
                if not (old.is_plain() if is_hindi else is_doubtful if is_second else old.has_headline):
                    continue
                new = (self.english if is_hindi else self.hindi).read_line(page, attempt.places[i])
                # In drawings, rows of marks can look like Hindi.
                is_likely = is_hindi or new.is_hindi() and new.certainty >= LIKELY * new.count
                if is_likely and new.certainty * old.count >= old.certainty * new.count:
                    readings[i] = new

    def settle_language(self, page: Page, attempt: Attempt):
        """Now that all lines tell the page's language, reads those again that the readers of another
        have read: the whole page if its first lines misled, or single lines."""
        readings, was_foreign = attempt.readings, attempt.readers is self.latin
        is_hindi = attempt.readers is self.hindi
        if is_hindi or self.hindi and self.wanted == "auto":
            self.settle_script(page, attempt)
        if is_hindi or not self.latin or self.wanted != "auto":
            return
        if not was_foreign and sum_up(list(readings.values()))[1] < LIKELY:
            return
        is_foreign = self.is_foreign(list(readings.values()))
        lines = [i for i in sorted(readings) if not readings[i].is_hindi()]
        chosen = [i for i in lines if (is_foreign or self.is_odd(readings[i])) != was_foreign]
        # The language model of the others isn't worth its memory for a few names.
        count = sum(reading.is_text() and bool(reading.text().strip()) for reading in readings.values())
        is_alone = not is_foreign and not was_foreign and 4 * len(chosen) < count
        for i in chosen:
            old = readings[i]
            readers = self.english if was_foreign else self.latin
            new = readers.read_line(page, attempt.places[i], not is_alone)
            # An English line of names can look like Italian, but it reads better as English. The
            # other readers know more accents, but are worse at raised digits and marks.
            is_better = new.certainty * old.count >= old.certainty * new.count
            is_better = is_better and (not is_alone or new.signs() == old.signs())
            if is_foreign or was_foreign or is_better:
                readings[i] = new

    def language_of(self, readings: list[Reading]) -> str:
        text = "\n".join(reading.text() for reading in readings if reading.is_text())
        hindi = sum(map(devanagari.is_devanagari, text))
        if self.wanted == "auto" and hindi > sum(c.isascii() and c.isalpha() for c in text):
            return devanagari.language_of(text)
        if self.wanted != "auto" or not self.languages:
            return "" if self.wanted == "auto" else self.wanted
        rows = sum(len(rows_of(reading.text())) for reading in readings if reading.is_text())
        return self.languages.name(self.evidence(readings), rows)

    def try_page(self, page: Page) -> Attempt:
        """Finds the page's lines after the turn that reads best."""
        turn, *others = find_turns(page)
        first = self.try_turn(page, turn)
        # A single O that reads well may be a letter of a line that is turned.
        if not others or first.is_sure and first.read >= FEW:
            return first
        second = self.try_turn(page, others[0])
        more = FLIPPED if first.is_sure else 0.0
        return second if second.certainty > first.certainty + more else first

    def read(self, grey: np.ndarray, dpi: float = 200) -> list[TextLine]:
        """Reads a page whose sides are at most 16,000 pixels. The engine halves larger ones."""
        page = Page(grey, 200 if dpi < 50 else dpi)
        attempt, times = self.try_page(page), 1
        while attempt.may_be_large(page.dpi) and min(grey.shape) >= SMALLER * LEAST_SIDE:
            grey = halve(halve(grey))
            small = Page(grey, 200)
            second = self.try_page(small)
            if second.certainty <= attempt.certainty:
                break
            page, attempt, times = small, second, times * SMALLER
        fits, places, readings = attempt.fits, attempt.places, attempt.readings
        for i in range(len(fits)):
            if i not in readings:
                readings[i] = attempt.readers.read_line(page, places[i])
        self.settle_language(page, attempt)
        self.found = self.language_of(list(readings.values()))
        for reading in readings.values():
            reading.chars = respell(reading.chars, self.found)

        words = [split_words(readings[i].chars, readings[i].crop) for i in range(len(fits))]
        kept = [i for i in range(len(fits)) if words[i] and readings[i].is_text() and not readings[i].has_only_dashes()]
        text = ["".join(char.char for char in reading.chars) for reading in (readings[i] for i in kept)]
        suspects = [
            i for i, chars in zip(kept, text) if is_suspect(chars, readings[i].certainty / max(readings[i].count, 1))
        ]
        found = find_sideways(page.levels[0], [places[i] for i in suspects])
        sideways = {i for i, is_found in zip(suspects, found) if is_found}
        kept = [i for i in kept if i not in sideways]
        whole = [upright_box(fits[i], attempt.is_flipped) for i in kept]
        spans = [word_spans(words[i], box, places[i]) for i, box in zip(kept, whole)]

        def part(k: int, a: int, b: int) -> Box:
            """From the first word to the last. The finder's box may reach into the space between
            columns, so it doesn't count for the order."""
            return part_of_box(fits[kept[k]], attempt.is_flipped, (spans[k][a][0], spans[k][b - 1][1]))

        # The rule between two columns can be read as a mark. Then it's part of the space around it.
        rules = [[word.text == "|" for word in words[i]] for i in kept]
        spaced = [list(some) for some in spans]
        for some, is_rule in zip(spaced, rules):
            for j in range(1, len(some)):
                if is_rule[j]:
                    some[j] = (some[j - 1][1], some[j - 1][1])
        pieces = split_lines([part(k, 0, len(spans[k])) for k in range(len(kept))], spaced)
        pieces = [piece for piece in (without_rules(rules[k], k, a, b) for k, a, b in pieces) if piece]
        tight = [part(*piece) for piece in pieces]
        boxes = [whole[k] if b - a == len(spans[k]) else box for (k, a, b), box in zip(pieces, tight)]
        texts = [" ".join(word.text for word in words[kept[k]][a:b]) for k, a, b in pieces]
        seen = [Seen(b.x0, b.x1, b.y, b.height, text) for b, text in zip(boxes, texts)]
        kinds = find_kinds(seen, *attempt.ends)
        lines, uprights = [], []
        for number, block in enumerate(order(tight, [look(text) for text in texts])):
            for row in block:
                for at, piece in enumerate(row):
                    k, a, b = pieces[piece]
                    some, place = words[kept[k]][a:b], places[kept[k]]
                    mean = sum(word.confidence for word in some) / len(some)
                    if b - a < len(spans[k]):
                        place = part_of(place, some)
                    line = TextLine(texts[piece], mean, number, place, some, kinds[piece])
                    # An entry of a contents table is one line, from its number to the page's.
                    label = boxes[row[at - 1]]
                    is_label = label.x1 - label.x0 < LONGEST_LABEL * label.height
                    is_entry = at > 0 and (
                        leader(lines[-1].text)[1] or is_label and leader(line.text)[0]
                    )
                    if is_entry and lines[-1].kind == line.kind:
                        lines[-1] = joined(lines[-1], line)
                        uprights[-1].x1 = boxes[piece].x1
                    else:
                        lines.append(line)
                        uprights.append(replace(boxes[piece]))
        readers = self.latin if self.latin and self.found not in ("", "en") else self.english
        splits = [
            Split(b.x0, b.x1, b.y, b.height, line.text, line.block, line.kind)
            for b, line in zip(uprights, lines)
        ]
        for line, joint in zip(lines, find_joints(splits, readers.language, self.found)):
            line.joint = joint
            line.place = larger(line.place, times)
        return lines


# Letters that look alike are one for the reader. The page's language tells which one it is.
SPELLED = {"ro": {"ş": "ș", "Ş": "Ș", "ţ": "ț", "Ţ": "Ț"}, "is": {"Đ": "Ð"}}
ORDINALS = "es", "it", "pt"  # "1.º" and "n.º" have a raised letter, and "20 °C" has a degree


def respell(chars: list[Char], language: str) -> list[Char]:
    letters = SPELLED.get(language, {})
    out = [replace(char, char=letters.get(char.char, char.char)) for char in chars]
    if language in ORDINALS:
        for i, char in enumerate(out):
            before = "".join(c.char for c in out[max(i - 2, 0) : i])
            after = out[i + 1].char if i + 1 < len(out) else " "
            is_first = len(before) == 2 and before[1] == "." and before[0] in "0123456789nN"
            if char.char == "°" and is_first and not after.isalnum():
                char.char = "º"
    return out


def run(net, image: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        return net(torch.from_numpy(image)[None, None])[0].numpy()


def load(path: str):
    """The PyTorch module of a weights file, and the file's texts."""
    import torch

    from .format import ACTS, NONE, OPS, Node
    from .graph import Graph, Net
    from .quant import QuantConv

    with open(path, "rb") as f:
        raw = f.read()
    n_nodes, n_tensors, n_texts = struct.unpack_from("<IIQ", raw, 24)
    ops, acts = ({v: k for k, v in names.items()} for names in (OPS, ACTS))
    tensors = []
    for i in range(n_tensors):
        at = 64 * (1 + n_nodes + i)
        _, form, rank, *rest = struct.unpack_from("<24sII4IQQ", raw, at)
        form = np.dtype("i1" if form else "<f4")
        values = np.frombuffer(raw, form, rest[5] // form.itemsize, rest[4])
        tensors.append(torch.from_numpy(values.reshape(rest[:rank]).copy()))
    graph = Graph()
    weights = {}
    for i in range(n_nodes):
        v = struct.unpack_from("<16I", raw, 64 * (1 + i))
        in1 = None if v[3] == NONE else v[3]
        graph._push(Node(ops[v[0]], v[2], v[4], acts[v[1]], in1, v[5:7], v[7:9], v[9:13]))
        if v[13] != NONE:
            weights[i] = (tensors[v[13]], tensors[v[14]], tensors[v[15]])
    net = Net(graph, batch_norm=False).eval()
    with torch.no_grad():
        for i, (weight, bias, scales) in weights.items():
            is_depthwise = graph.nodes[i].op == "depthwise"
            weight = weight[:, None] if is_depthwise else weight.permute(0, 3, 1, 2)
            if weight.dtype == torch.int8:
                net.convs[str(i)] = QuantConv.of(weight, bias, scales, graph.nodes[i].stride)
                continue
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
