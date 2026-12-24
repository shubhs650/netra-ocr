# SPDX-License-Identifier: Apache-2.0
"""`page.Page`, compiled by Numba. It gives exactly the same numbers, as `train/tests.py` checks."""

import math

import numba
import numpy as np

from . import page
from .boxes import repaint
from .page import LEVELS, MOST_REDUCED, TILE, _between, _fixed


@numba.njit(cache=True, nogil=True)
def _ink(grey, levels, top, bottom, down, left, right, across):
    h, w = grey.shape
    cols = levels.shape[1]
    out = np.empty((h, w), np.uint8)
    row, scale = np.empty(cols, np.int64), np.empty(cols, np.int64)
    for y in range(h):
        d = down[y]
        for i in range(cols):
            a, b = levels[top[y], i], levels[bottom[y], i]
            row[i] = (a * (TILE - d) + b * d + TILE // 2) // TILE
            scale[i] = (255 * 128 + row[i] // 2) // row[i]
        for x in range(w):
            i, j, p = left[x], right[x], across[x]
            paper = (row[i] * (TILE - p) + row[j] * p + TILE // 2) // TILE
            by = (scale[i] * (TILE - p) + scale[j] * p + TILE // 2) // TILE
            darker = max(paper - np.int64(grey[y, x]), 0)
            out[y, x] = min((darker * by + 64) >> 7, 255)
    return out


def ink_of(grey: np.ndarray) -> np.ndarray:
    h, w = grey.shape
    levels = page.paper_levels(grey)
    top, bottom, down = _between(h, levels.shape[0])
    left, right, across = _between(w, levels.shape[1])
    return _ink(grey, levels, top, bottom, down, left, right, across)


@numba.njit(cache=True, nogil=True)
def halve(image):
    h, w = image.shape
    out = np.empty(((h + 1) // 2, (w + 1) // 2), np.uint8)
    for y in range(out.shape[0]):
        y0, y1 = 2 * y, min(2 * y + 1, h - 1)
        for x in range(out.shape[1]):
            x0, x1 = 2 * x, min(2 * x + 1, w - 1)
            total = np.int64(image[y0, x0]) + image[y0, x1] + image[y1, x0] + image[y1, x1]
            out[y, x] = (total + 2) >> 2
    return out


@numba.njit(cache=True, nogil=True)
def _sample(image, x0, y0, fx, fy, h, w, down, back):
    ih, iw = image.shape
    out = np.empty((h, w), np.uint8)

    def at(y, x):
        return np.int64(image[y, x]) if 0 <= x < iw and 0 <= y < ih else np.int64(0)

    for r in range(h):
        for c in range(w):
            xs, ys = x0 + c * fx - r * fy - back[c], y0 + c * fy + r * fx + down[c]
            ix, iy, px, py = xs >> 16, ys >> 16, (xs >> 8) & 255, (ys >> 8) & 255
            top = at(iy, ix) * (256 - px) + at(iy, ix + 1) * px
            bottom = at(iy + 1, ix) * (256 - px) + at(iy + 1, ix + 1) * px
            out[r, c] = (top * (256 - py) + bottom * py + 32768) >> 16
    return out


class FastPage(page.Page):
    def __init__(self, grey: np.ndarray, dpi: float = 200, levels: int = LEVELS):
        if np.median(grey[::8, ::8]) < 96:
            grey = 255 - grey
        self.dpi = float(dpi)
        self.levels = [ink_of(np.ascontiguousarray(repaint(grey)))]
        while len(self.levels) < levels:
            self.levels.append(halve(self.levels[-1]))

    def sample(self, x, y, ux, uy, h, w, bend=0.0, middle=0.0):
        step = math.sqrt(ux * ux + uy * uy)
        level = 0
        while step > MOST_REDUCED and level + 1 < len(self.levels):
            step, level = step / 2, level + 1
            x, y, ux, uy = x / 2, y / 2, ux / 2, uy / 2
        x0, y0 = _fixed(x + (ux - uy) / 2 - 0.5), _fixed(y + (uy + ux) / 2 - 0.5)
        t = np.arange(w) + 0.5 - middle
        down = np.floor(bend * t * t * ux * 65536.0 + 0.5).astype(np.int64)
        back = np.floor(bend * t * t * uy * 65536.0 + 0.5).astype(np.int64)
        return _sample(self.levels[level], x0, y0, _fixed(ux), _fixed(uy), h, w, down, back)

