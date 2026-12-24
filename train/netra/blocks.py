# SPDX-License-Identifier: Apache-2.0
"""Parts of a page alone, such as a title, the cell of a table or a page number, as the finder sees
them. People often have only that as an image, and it has little around it that tells its size."""

import numpy as np

from .fastpage import FastPage
from .page import Line
from .pagegen import MadePage
from .pipeline import SLOPE_UNITS, Turn, crop_to_ink, find_turns, finder_scale
from .targets import corners, targets

LARGEST = 900  # pixels of a block's side
LINES_OF_BLOCK = (1, 1, 1, 1, 1, 2, 2, 3, 5, 9)


def boxes_of(shapes) -> np.ndarray:
    return np.array([(*q.min(0), *q.max(0)) for q in map(np.asarray, shapes)]).reshape(-1, 4)


def crossing(boxes, area) -> np.ndarray:
    x0, y0, x1, y1 = area
    return (boxes[:, 0] < x1) & (boxes[:, 2] > x0) & (boxes[:, 1] < y1) & (boxes[:, 3] > y0)


def blocks(page: MadePage, rng, count: int):
    """Up to `count` parts of the page with one line or a few, most of them short."""
    if not page.lines:
        return
    h, w = page.grey.shape
    boxes, others = boxes_of(corners(line) for line in page.lines), boxes_of(page.ignore)
    weights = [1 / (1 + line.length / line.height) for line in page.lines]
    for first in rng.choices(range(len(page.lines)), weights, k=count):
        area, chosen = boxes[first].copy(), {first}
        for _ in range(rng.choice(LINES_OF_BLOCK) - 1):
            high = page.lines[first].height
            below = [i for i in np.flatnonzero(crossing(boxes, (area[0], area[3] - 0.2 * high, area[2], area[3] + 0.8 * high))) if i not in chosen]
            if not below:
                break
            chosen |= set(below)
            some = boxes[[*chosen]]
            area = np.concatenate([some[:, :2].min(0), some[:, 2:].max(0)])
        chosen |= set(np.flatnonzero(crossing(boxes, area)))
        some = boxes[[*chosen]]
        area = np.concatenate([some[:, :2].min(0), some[:, 2:].max(0)])
        if max(area[2] - area[0], area[3] - area[1]) > LARGEST:
            continue
        # Little room around it, and as little as there is before the next line.
        for most in (40, 15, 4):
            room = [2 + most * rng.random() ** 2 for _ in range(4)]
            wide = area + [-room[0], -room[1], room[2], room[3]]
            if crossing(boxes, wide).sum() == len(chosen):
                break
        x0, y0 = max(int(wide[0]), 0), max(int(wide[1]), 0)
        x1, y1 = min(int(wide[2]) + 1, w), min(int(wide[3]) + 1, h)
        grey = page.grey[y0:y1, x0:x1]
        if grey.size == 0:
            continue
        ignore = [np.asarray(page.ignore[i]) for i in np.flatnonzero(crossing(others, wide))]
        ignore += [corners(page.lines[i], 1.2) for i in np.flatnonzero(crossing(boxes, wide)) if i not in chosen]
        pad = rng.randint(4, 60) if rng.random() < 0.6 else 0
        grey = np.pad(grey, pad, constant_values=255 if rng.random() < 0.3 else int(np.median(grey)))
        by = np.array([pad - x0, pad - y0])
        lines = [page.lines[i] for i in chosen]
        lines = [Line(a.cx + by[0], a.cy + by[1], a.ux, a.uy, a.length, a.height) for a in lines]
        yield grey, lines, [q + by for q in ignore]


def seen(grey, lines, ignore, rng):
    """The finder's image of a block, by the engine's own steps, and what it should give for it."""
    page = FastPage(np.ascontiguousarray(grey))
    turn = next((t for t in find_turns(page) if t.turns == 0), Turn(0, 0, 0.0, 0.0))
    scale = finder_scale(page, turn) * (rng.uniform(0.7, 1.4) if rng.random() < 0.4 else 1.0)
    image, frame = page.finder_input(0, turn.slope / SLOPE_UNITS if abs(turn.slope) >= 2 else 0.0, scale)
    cropped = crop_to_ink(image, frame)
    if cropped is None:
        return None
    image, frame = cropped
    return (np.round(image * 255).astype(np.uint8), *targets(image.shape, frame, lines, ignore))


def write(path, made):
    """All arrays of some blocks in one file, one after the other."""
    part = path.with_suffix(".part")
    names = ("image", "core", "size", "counts")
    with open(part, "wb") as f:
        np.savez_compressed(f, shapes=np.array([m[0].shape for m in made], np.int32), **{
            name: np.concatenate([m[k].astype(np.float16 if name == "size" else np.uint8).ravel() for m in made])
            for k, name in enumerate(names)})
    part.rename(path)


def read(path):
    with np.load(path) as f:
        shapes, arrays = f["shapes"], [f[name] for name in ("image", "core", "size", "counts")]
    at = 0
    for h, w in shapes:
        cells = h * w // 16
        yield (arrays[0][at * 16 : (at + cells) * 16].reshape(h, w), arrays[1][at * 2 : (at + cells) * 2].reshape(2, h // 4, w // 4),
               arrays[2][at : at + cells].reshape(h // 4, w // 4).astype(np.float32), arrays[3][at : at + cells].reshape(h // 4, w // 4))
        at += cells


def save(path, page: MadePage, rng, count: int):
    made = [seen(*block, rng) for block in blocks(page, rng, count)]
    made = [m for m in made if m is not None and m[1].any()]
    if made:
        write(path, made)
