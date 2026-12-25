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
