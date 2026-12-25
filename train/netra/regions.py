# SPDX-License-Identifier: Apache-2.0
"""The regions of a page, such as a paragraph, a table or a picture, and how training stores them.

Each page of training is a file DATA/regions/NAME/DOCUMENT-PAGE.npz with

    image     uint8 [h, w]: ink at 100 dpi, upright, as `Page.finder_input` gives it times 255
    boxes     float32 [n, 4]: left, top, right and bottom of each region, in pixels of the image
    kinds     int8 [n]: a place in KINDS, or UNSURE where nobody knows what is there
    known     int8 [k]: the kinds that this source tells wherever they are

A page whose source doesn't tell of formulas may have some. So a kind that isn't in `known` counts neither for
nor against the network where no box is.
"""

from pathlib import Path

import numpy as np

KINDS = (
    "text", "title", "heading", "item", "caption", "note", "table", "contents", "formula", "picture", "header", "footer",
    "inline",  # a formula inside a line of text. It lies on a region of another kind, and has a map of its own
)  # fmt: skip
UNSURE = -1
INLINE = KINDS.index("inline")
MULTIPLE = 32  # the sides of the network's image are multiples of this
MOST_PIXELS = 1_250_000  # a larger page, such as a poster, gets smaller


def numbers(names) -> np.ndarray:
    return np.array([KINDS.index(name) for name in names], np.int8)


def save(path: Path, image: np.ndarray, boxes, kinds, known) -> None:
    """`kinds` and `known` are names. A box without a kind has None."""
    kinds = np.array([UNSURE if kind is None else KINDS.index(kind) for kind in kinds], np.int8)
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    if image.dtype != np.uint8 or len(boxes) != len(kinds):
        raise ValueError(f"{path}: the image isn't uint8, or a box has no kind")
    part = path.with_suffix(".part")
    with open(part, "wb") as f:
        np.savez_compressed(f, image=image, boxes=boxes, kinds=kinds, known=numbers(known))
    part.rename(path)


def load(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as f:
        return f["image"], f["boxes"], f["kinds"], f["known"]
