# SPDX-License-Identifier: Apache-2.0
"""The regions of a page, such as a paragraph, a table or a picture, and how training stores them.

Each page of training is a file DATA/regions/NAME/DOCUMENT-PAGE.npz with

    image     ink at 100 dpi, upright, as `page_input` gives it: uint8 [h, w], packed as a PNG file
    boxes     float32 [n, 4]: left, top, right and bottom of each region, in pixels of the image
    kinds     int8 [n]: a place in KINDS, or UNSURE where nobody knows what is there
    known     int8 [k]: the kinds that this source tells wherever they are

A page whose source doesn't tell of formulas may have some. So a kind that isn't in `known` counts neither for
nor against the network where no box is.
"""

import math
from pathlib import Path

import cv2
import numpy as np

from .page import FINDER_DPI, FINDER_MULTIPLE, Frame, Page

KINDS = (
    "text", "title", "heading", "item", "caption", "note", "table", "contents", "formula", "picture", "header", "footer",
    "inline",  # a formula inside a line of text. It lies on a region of another kind, and has a map of its own
)  # fmt: skip
UNSURE = -1
INLINE = KINDS.index("inline")
MULTIPLE = 32  # the sides of the network's image are multiples of this
LEAST_INK, LEAST_PIXELS = 15, 3  # a tile with so many pixels of this darkness, in percent, isn't empty
MOST_PIXELS = 1_250_000  # a larger page, such as a poster, gets smaller


def numbers(names) -> np.ndarray:
    return np.array([KINDS.index(name) for name in names], np.int8)


def save(path: Path, image: np.ndarray, boxes, kinds, known) -> None:
    """`kinds` and `known` are names. A box without a kind has None."""
    kinds = np.array([UNSURE if kind is None else KINDS.index(kind) for kind in kinds], np.int8)
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    if image.dtype != np.uint8 or len(boxes) != len(kinds):
        raise ValueError(f"{path}: the image isn't uint8, or a box has no kind")
    _, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    part = path.with_suffix(".part")
    with open(part, "wb") as f:
        np.savez(f, image=png.ravel(), boxes=boxes, kinds=kinds, known=numbers(known))
    part.rename(path)


def load(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as f:
        return cv2.imdecode(f["image"], cv2.IMREAD_GRAYSCALE), f["boxes"], f["kinds"], f["known"]


def page_input(page: Page, turns: int = 0, slope: float = 0.0) -> tuple[np.ndarray, Frame]:
    """What the page network reads, as uint8, and where that lies on the page. It is the finder's image, but
    always at 100 dpi, and smaller if the page is very large. Empty margins are left out, but for a tile."""
    h, w = page.levels[0].shape
    scale = page.dpi / FINDER_DPI
    scale *= max(1.0, math.sqrt(h * w / (scale * scale) / MOST_PIXELS))
    image, frame = page.finder_input(turns, slope, scale)
    most, n = page.contrast(), FINDER_MULTIPLE
    has_ink = np.round(image * most) >= -(-most * LEAST_INK // 100)
    tiles = has_ink.reshape(image.shape[0] // n, n, image.shape[1] // n, n).sum((1, 3)) >= LEAST_PIXELS
    image = np.round(image * 255).astype(np.uint8)
    rows, columns = (np.flatnonzero(tiles.any(axis)) for axis in (1, 0))
    if not rows.size:
        return image[:0, :0], frame
    top, left = (max(int(at[0]) - 1, 0) * n for at in (rows, columns))
    bottom, right = (min(int(at[-1]) + 2, size) * n for at, size in zip((rows, columns), tiles.shape))
    ox, oy = frame.to_page(left, top)
    return image[top:bottom, left:right], Frame(ox, oy, frame.ux, frame.uy)


def padded(image: np.ndarray) -> np.ndarray:
    h, w = image.shape
    return np.pad(image, ((0, -h % MULTIPLE), (0, -w % MULTIPLE)))


# What the network should give for a page, and what the engine does with it. src/regions.rs has the same steps.

CELL = 8  # pixels of the image for one cell of the maps
NOTHING, DOUBTFUL = -1, -2  # kinds of a cell
UNCLEAR = 2  # half a cell of which nobody knows whether a formula inside a line is there


def targets(boxes: np.ndarray, kinds: np.ndarray, h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For an image of h x w pixels: the kind of each cell's region as int8, that region's box in pixels as [4, ..],
    a weight, and the formulas inside lines as uint8 [2, ..], with UNCLEAR where a box has no kind. Where regions lie on
    each other, the smallest counts."""
    rows, columns = h // CELL, w // CELL
    kind, box = np.full((rows, columns), NOTHING, np.int8), np.zeros((4, rows, columns), np.float32)
    weight, inline = np.full((rows, columns), 0.5, np.float32), np.zeros((2, rows, columns), np.uint8)

    def cells(low, high, count, step):
        """The cells whose middles lie between the two, but one at least."""
        a, b = math.ceil(low / step - 0.5), math.ceil(high / step - 0.5)
        if a >= b:
            a = math.floor((low + high) / 2 / step)
            b = a + 1
        return max(a, 0), min(b, count)

    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for i in np.argsort(-area, kind="stable"):
        x0, y0, x1, y1 = boxes[i]
        a, b = cells(y0, y1, rows, CELL)
        if kinds[i] in (INLINE, UNSURE):
            c, d = cells(x0, x1, 2 * columns, CELL / 2)
            for half in range(c, d):
                own = inline[half % 2, a:b, half // 2]
                own[own != 1] = 1 if kinds[i] == INLINE else UNCLEAR
        if kinds[i] == INLINE:
            continue
        c, d = cells(x0, x1, columns, CELL)
        if a >= b or c >= d:
            continue
        kind[a:b, c:d] = kinds[i] if kinds[i] != UNSURE else DOUBTFUL
        box[:, a:b, c:d] = boxes[i][:, None, None]
        # Else a table with thousands of cells would count for more than all headings.
        weight[a:b, c:d] = min(max(math.sqrt(64 / ((b - a) * (d - c))), 0.25), 4.0)
    return kind, box, weight, inline


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The area that each of the boxes a [n, 4] shares with each of b [m, 4], as a part of both together."""
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(2)
    size = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return shared / np.maximum(size(a)[:, None] + size(b)[None] - shared, 1e-6)


SAME = 0.6  # boxes that overlap by this much are of one region
MOST_REGIONS = 300  # of one kind on a page


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def cell_boxes(maps: np.ndarray) -> np.ndarray:
    """The box [h, w, 4] that each cell gives. The network's four numbers are the roots of the distances in cells."""
    _, h, w = maps.shape
    y, x = np.mgrid[:h, :w].astype(np.float32) + 0.5
    left, top, right, bottom = maps[INLINE : INLINE + 4] ** 2
    return np.stack([x - left, y - top, x + right, y + bottom], 2) * CELL


def detect(maps: np.ndarray, least: float = 0.05) -> list[tuple[int, float, np.ndarray]]:
    """The regions as (kind, score, box), the surest ones first. Each cell votes for a box with its score."""
    boxes = cell_boxes(maps).reshape(-1, 4)
    scores = sigmoid(maps[:INLINE]) * np.sqrt(sigmoid(maps[INLINE + 4]))
    out = []
    for kind, score in enumerate(scores.reshape(INLINE, -1)):
        found = np.flatnonzero(score >= least)
        found = found[np.argsort(-score[found], kind="stable")]
        for _ in range(MOST_REGIONS):
            if not found.size:
                break
            same = overlap(boxes[found[:1]], boxes[found])[0] >= SAME
            same[0] = True
            some = found[same]
            votes = score[some, None] ** 2
            out.append((kind, float(score[found[0]]), (boxes[some] * votes).sum(0) / votes.sum()))
            found = found[~same]
    return sorted(out, key=lambda one: -one[1])


def average_precision(pages: list[tuple[list, np.ndarray, np.ndarray]]) -> dict[str, float]:
    """The measure of COCO and DocLayNet for (result of `detect`, true boxes, true kinds) of each page: for each kind the
    mean over ten overlaps from 0.5 to 0.95, in percent."""
    levels, result = np.arange(0.5, 0.96, 0.05), {}
    for kind in range(INLINE):
        count, scores, hits = 0, [], []
        for found, boxes, kinds in pages:
            true = boxes[kinds == kind]
            count += len(true)
            mine = [(score, box) for k, score, box in found if k == kind][:100]
            if not mine:
                continue
            shared = overlap(np.array([box for _, box in mine]), true) if len(true) else np.zeros((len(mine), 0))
            hit = np.zeros((len(mine), len(levels)), bool)
            for j, level in enumerate(levels):
                free = np.ones(len(true), bool)
                for i in range(len(mine)):
                    if free.any():
                        best = int(np.argmax(np.where(free, shared[i], -1)))
                        if shared[i, best] >= level:
                            hit[i, j], free[best] = True, False
            scores += [score for score, _ in mine]
            hits.append(hit)
        if count == 0:
            continue
        if not hits:
            result[KINDS[kind]] = 0.0
            continue
        hits = np.concatenate(hits)[np.argsort(-np.array(scores), kind="stable")]
        right = hits.cumsum(0)
        precision = right / np.arange(1, len(hits) + 1)[:, None]
        precision = np.maximum.accumulate(precision[::-1])[::-1]
        recall, total = right / count, 0.0
        for j in range(len(levels)):
            at = np.searchsorted(recall[:, j], np.linspace(0, 1, 101), side="left")
            total += np.where(at < len(hits), precision[np.minimum(at, len(hits) - 1), j], 0).mean()
        result[KINDS[kind]] = 100 * total / len(levels)
    return result
