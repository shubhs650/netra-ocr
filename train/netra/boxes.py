# SPDX-License-Identifier: Apache-2.0
"""Finds light text on dark boxes, and paints it as dark text on paper. The plain version of
`src/boxes.rs`, which gives the same bytes.

    grey = repaint(grey)                       # uint8, [height, width], 0 is black

A box is an area of one dark shade with something light in it, such as the head of a table. All
that is on it turns into ink, by how far it is from the box's shade, and the shade turns into paper.
docs/PIPELINE.md explains the steps.
"""

import cv2
import numpy as np

CELL = 16  # side of a square that has one shade
NEAR = 16  # how far pixels of a box may be from its shade
FLAT = 45  # percent of a cell's pixels that have to be that near
DARK = 200  # a box's shade is below this
STEP = 12  # how far the shades of neighboring cells of a box may be apart
SEED = 64  # pixels of a box in its cells, or they aren't part of it
LIGHT = 50  # text is lighter than the box by at least this
LEAST_LIGHT = 200  # one in so many of the box's pixels has to be that light
REACH = 4  # an end of the box's shade is sharp if it gets that light within so many pixels,
SHARP = 60  # and this many percent of them have to be sharp
PANEL = 32  # a light area on the box with both sides at least this long may be a panel,
FULL = 94  # if it fills this many percent of its bounds,
LONG = 3  # or is so many times longer than high, or higher than long
SMALL = 60  # a box of fewer cells might also be thick letters,
BOX = 80  # unless it fills this many percent of its bounds


def cell_shades(grey: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean of the brighter or of the darker pixels in each cell, whichever are more, and
    whether enough pixels are near it."""
    some = grey[::2, ::2].astype(np.int64)
    starts = [np.arange(0, n, CELL // 2) for n in some.shape]
    y, x = (np.arange(n) // (CELL // 2) for n in some.shape)

    def sums(values):
        return np.add.reduceat(np.add.reduceat(values.astype(np.int64), starts[0], 0), starts[1], 1)

    total, count = sums(some), sums(np.ones_like(some))
    is_bright = some * count[y][:, x] >= total[y][:, x]
    bright, bright_sum = sums(is_bright), sums(some * is_bright)
    dark, dark_sum = count - bright, total - bright_sum
    shades = np.where(2 * bright >= count, bright_sum // bright, dark_sum // np.maximum(dark, 1))
    near = sums(abs(some - shades[y][:, x]) <= NEAR)
    return shades, near * 100 >= count * FLAT


def find_areas(grey: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """The cells' shades, the number of each one's area, and the areas' cells, as rows and columns.
    An area has at least one block of 2 by 2 cells."""
    shades, is_flat = cell_shades(grey)
    is_dark = is_flat & (shades < DARK)
    rows, cols = shades.shape
    numbers = np.full(shades.shape, -1)
    areas = []
    for start in zip(*np.nonzero(is_dark)):
        if numbers[start] >= 0:
            continue
        numbers[start] = len(areas)
        cells, waiting = [], [start]
        while waiting:
            r, c = waiting.pop()
            cells.append((r, c))
            for v, u in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if not (0 <= v < rows and 0 <= u < cols) or not is_dark[v, u] or numbers[v, u] >= 0:
                    continue
                if abs(shades[v, u] - shades[r, c]) <= STEP:
                    numbers[v, u] = len(areas)
                    waiting.append((v, u))
        areas.append(np.array(cells))
    mine = np.pad(numbers, ((0, 1), (0, 1)), constant_values=-1)
    same = (mine[:-1, :-1] == mine[1:, :-1]) & (mine[:-1, :-1] == mine[:-1, 1:])
    blocks = set(numbers[same & (mine[:-1, :-1] == mine[1:, 1:])])
    return shades, numbers, [cells if k in blocks else cells[:0] for k, cells in enumerate(areas)]


def has_edges(part: np.ndarray, ground: np.ndarray, shade: int) -> bool:
    """Whether most ends of the ground's rows toward something lighter are sharp. Where a page only
    gets lighter bit by bit, the ground is paper in a shadow."""
    ends = sharp = 0
    for pixels, mask in ((part, ground), (part[:, ::-1], ground[:, ::-1])):
        y, x = np.nonzero(mask[:, :-1] & ~mask[:, 1:])
        x = x[None] + np.arange(1, REACH + 1)[:, None]
        after = pixels[y, np.minimum(x, pixels.shape[1] - 1)]
        is_lighter = after[0] > shade
        ends += int(is_lighter.sum())
        sharp += int((is_lighter & (after.max(0) >= shade + LIGHT)).sum())
    return sharp * 100 >= ends * SHARP


def find_box(grey: np.ndarray, numbers: np.ndarray, number: int, cells: np.ndarray, shade: int):
    """The slices around an area, and which pixels in them are the box or something on it. None
    if this isn't a box with light text."""
    h, w = grey.shape
    # One cell more on each side.
    (top, left), (bottom, right) = cells.min(0) - 1, cells.max(0) + 2
    top, left = max(top, 0), max(left, 0)
    y0, x0, y1, x1 = top * CELL, left * CELL, min(bottom * CELL, h), min(right * CELL, w)
    part = grey[y0:y1, x0:x1].astype(np.int64)

    # The pixels of the shade that hang together and start in the area's cells.
    is_near = (abs(part - shade) <= NEAR).astype(np.uint8)
    count, labels = cv2.connectedComponents(is_near, connectivity=4)
    y, x = np.arange(y0, y1) // CELL, np.arange(x0, x1) // CELL
    in_cells = numbers[y][:, x] == number
    is_box = np.bincount(labels[in_cells], minlength=count) >= SEED
    is_box[0] = False
    ground = is_box[labels]

    # What lies between them is on the box, unless it goes on outside, or is a panel.
    count, labels, bounds, _ = cv2.connectedComponentsWithStats(
        (~ground).astype(np.uint8), connectivity=8
    )
    is_on = np.ones(count, bool)
    is_on[0] = False
    # At the page's edge there is no outside.
    for is_open, side in (
        (y0 > 0, labels[0]), (y1 < h, labels[-1]), (x0 > 0, labels[:, 0]), (x1 < w, labels[:, -1])
    ):
        if is_open:
            is_on[side] = False
    for k in range(1, count):
        _, _, wide, high, size = (int(v) for v in bounds[k])
        is_full = size * 100 >= wide * high * FULL
        if min(wide, high) >= PANEL and (is_full or max(wide, high) >= LONG * min(wide, high)):
            is_on[k] = False
    on = is_on[labels]

    if ((part >= shade + LIGHT) & on).sum() * LEAST_LIGHT < ground.sum() or not ground.any():
        return None
    if not has_edges(part, ground, shade):
        return None
    whole = ground | on
    if len(cells) < SMALL:
        rows, cols = np.flatnonzero(whole.any(1)), np.flatnonzero(whole.any(0))
        size = int(rows[-1] - rows[0] + 1) * int(cols[-1] - cols[0] + 1)
        if whole.sum() * 100 < size * BOX:
            return None
    return (slice(y0, y1), slice(x0, x1)), whole


def repaint(grey: np.ndarray) -> np.ndarray:
    out = grey
    shades, numbers, areas = find_areas(grey)
    for number, cells in enumerate(areas):
        if len(cells) == 0:
            continue
        shade = int(np.sort(shades[cells[:, 0], cells[:, 1]])[len(cells) // 2])
        found = find_box(grey, numbers, number, cells, shade)
        if found is None:
            continue
        if out is grey:
            out = grey.copy()
        where, whole = found
        away = abs(np.arange(256) - shade) * 255 // (255 - shade)
        table = (255 - np.minimum(away, 255)).astype(np.uint8)
        out[where][whole] = table[grey[where][whole]]
    return out
