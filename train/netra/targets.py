# SPDX-License-Identifier: Apache-2.0
"""What the finder should give for a page: see "Finder" in docs/PIPELINE.md."""

import cv2
import numpy as np

from .page import Frame, Line

CELL = 4  # pixels of the finder's input for one cell of its maps
CORE = 0.5  # share of a box's height that is its core
HEIGHT_UNIT = 12.0


def _to_finder(frame: Frame, points: np.ndarray) -> np.ndarray:
    """Positions on the page as positions in the finder's image."""
    p = points - [frame.ox, frame.oy]
    size = frame.ux**2 + frame.uy**2
    return np.stack([(p @ [frame.ux, frame.uy]) / size, (p @ [-frame.uy, frame.ux]) / size], -1)


def corners(line: Line, height_share: float = 1.0, least: float = 0.0) -> np.ndarray:
    along = np.array([line.ux, line.uy]) * max(line.length, least) / 2
    down = np.array([-line.uy, line.ux]) * line.height / 2 * height_share
    c = np.array([line.cx, line.cy])
    return np.stack([c - along - down, c + along - down, c + along + down, c - along + down])


def _fill(image, points, value):
    # Pixel centers are at whole numbers for OpenCV, and here at halves. 4 more bits for parts.
    cv2.fillPoly(image, [np.round((points - 0.5) * 16).astype(np.int32)], value, shift=4)


def targets(shape, frame: Frame, lines: list[Line], ignore=()):
    """For a finder's image of this shape: the core [2, h/4, w/4] as the share of each half cell
    that it covers, log2(height / 12) [h/4, w/4], and where the loss counts [h/4, w/4]."""
    h, w = shape
    fine = 2  # the core is drawn at twice the size, for soft edges
    core = np.zeros((h * fine, w * fine), np.uint8)
    size = np.zeros((h // CELL, w // CELL), np.float32)
    counts = np.ones((h // CELL, w // CELL), np.uint8)
    scale = float(np.hypot(frame.ux, frame.uy))
    least = 1.5 * CELL * scale  # a single "l" is as wide as a cell and a half, or it would vanish
    for line in lines:
        _fill(core, _to_finder(frame, corners(line, CORE, least)) * fine, 255)
        # A cell more on each side, so that every cell with some core has a height.
        area = _to_finder(frame, corners(line, 0.8, least)) / CELL
        _fill(size, area, float(np.log2(line.height / scale / HEIGHT_UNIT)))
    for q in ignore:
        _fill(counts, _to_finder(frame, np.asarray(q)) / CELL, 0)
    half = CELL // 2 * fine
    core = cv2.resize(core, (w // CELL, h // (CELL // 2)), interpolation=cv2.INTER_AREA)
    assert half == h * fine // core.shape[0]
    return np.stack([core[0::2], core[1::2]]), size, counts
