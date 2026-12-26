# SPDX-License-Identifier: Apache-2.0
"""Finds the photos, charts and drawings on a page: dark tiles that neither its text nor its tables
explain.

`src/pictures.rs` is the fast version, and finds the same.
"""

import math

import numpy as np

from .structure import TILE, is_caption

# In tiles, which are 2 mm wide. How far apart two of a picture's tiles may be, and two of its parts,
# such as the panels of a figure, if both are large or not.
REACH = 3
FAR, NEAR = 10, 4
LARGE = 100
BETWEEN = 0.01  # of both together that may have text, as a letter for each panel
# The least size of a picture, and of what may be a part of one.
SHORTEST, SMALLEST = 6, 100
LEAST_PART = 6
MOST_PARTS = 400
# Of its tiles that have ink, and that may have text.
LEAST_INK, MOST_TEXT = 0.04, 0.3
# A colored field below text has more text than this, and less ink in its other tiles.
FIELD_TEXT, FIELD_INK = 0.1, 0.3
# Stains, shadows and the print of the page behind are paler than this on average. At the edges of a page,
# only few pictures are paler than the second.
PALEST, PALEST_AT_EDGE = 1.5, 2.5
# How much longer than a part of a picture a line may be that belongs to it, such as an axis.
LONGER = 1.6


class Tiles:
    """What stands in each tile of a page."""

    def __init__(self, look, parts):
        self.left, self.top, across, levels = look["tiles"]
        self.levels = np.array([int(c, 16) for c in levels], np.uint8).reshape(-1, across)
        self.down, self.across = self.levels.shape
        self.text, self.loose, self.ruled = (np.zeros(self.levels.shape, bool) for _ in range(3))
        kinds = {i: kind for kind, lines in parts for i in lines}
        for i, line in enumerate(look["lines"]):
            x0, x1, y, h = line["place"]
            to = self.loose if kinds.get(i) in ("loose", "formula") else self.text
            to[self.span(x0 - 2, y - 0.75 * h - 2, x1 + 2, y + 0.75 * h + 2)] = True
        for kind, lines in parts:
            if kind == "table":
                self.text[self.span(*frame_of(look, lines))] = True
        for is_level, (a, b, at) in look["rules"]:
            self.ruled[self.span(a - 1.5, at - 1.5, b + 1.5, at + 1.5) if is_level else self.span(at - 1.5, a - 1.5, at + 1.5, b + 1.5)] = True

    def span(self, x0, y0, x1, y1) -> tuple[slice, slice]:
        """The tiles that a box touches."""

        def along(start, end, zero, most):
            first, last = (math.floor((v - zero) / TILE) for v in (start, end))
            return slice(min(max(first, 0), most), min(max(last + 1, 0), most))

        return along(y0, y1, self.top, self.down), along(x0, x1, self.left, self.across)


def frame_of(look, lines) -> list[float]:
    """The box of a table, up to the lines around it."""
    places = [look["lines"][i]["place"] for i in lines]
    h = max(p[3] for p in places)
    x0, x1 = min(p[0] for p in places), max(p[1] for p in places)
    y0, y1 = min(p[2] for p in places) - h, max(p[2] for p in places) + h
    for is_level, (a, b, at) in look["rules"]:
        if is_level and a < x1 and x0 < b and y0 - 2 * h < at < y1 + 2 * h:
            x0, x1, y0, y1 = min(x0, a), max(x1, b), min(y0, at), max(y1, at)
    return [x0 - 4, y0 - 4, x1 + 4, y1 + 4]


def parts_of(seeds: np.ndarray) -> list[list[int]]:
    """The boxes around tiles that are near each other, as left, top, right and bottom."""
    left, out = seeds.copy(), []
    for y, x in zip(*np.nonzero(seeds)):
        if not left[y, x]:
            continue
        left[y, x] = False
        stack, box = [(y, x)], [x, y, x + 1, y + 1]
        while stack:
            y, x = stack.pop()
            box = union(box, [x, y, x + 1, y + 1])
            top, start = max(y - REACH, 0), max(x - REACH, 0)
            near = left[top : y + REACH + 1, start : x + REACH + 1]
            stack += [(a + top, b + start) for a, b in zip(*np.nonzero(near))]
            near[:] = False
        out.append([int(v) for v in box])
    return out


def union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def area(box) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


def is_large(box) -> bool:
    return min(box[2] - box[0], box[3] - box[1]) >= SHORTEST and area(box) >= SMALLEST


def is_near(a, b, gap: int) -> bool:
    return min(a[2], b[2]) - max(a[0], b[0]) > -gap and min(a[3], b[3]) - max(a[1], b[1]) > -gap


def tiles_in(mask, box) -> int:
    return int(mask[box[1] : box[3], box[0] : box[2]].sum())


def joined(boxes, text) -> list[list[int]]:
    """Puts parts together that overlap, or that are near each other with hardly any text between them."""
    out = []
    for box in boxes:
        i = 0
        while i < len(out):
            other, both = out[i], union(out[i], box)
            gap = FAR if min(area(box), area(other)) >= LARGE else NEAR
            if is_near(box, other, 0) or is_near(box, other, gap) and tiles_in(text, both) <= BETWEEN * area(both):
                box = both
                del out[i]
                i = 0  # It may reach others now.
            else:
                i += 1
        out.append(box)
    return out


def find_pictures(look, parts) -> list[list[float]]:
    """The left, top, right and bottom of each picture. `parts` has the page's headings, paragraphs
    and so on, each as its kind and its lines."""
    if not look["tiles"][2]:
        return []
    tiles = Tiles(look, parts)
    ink = tiles.levels > 0
    free = ink & ~tiles.text

    def is_around_text(box):  # as a frame, or the shadow at the edges of a scan
        return tiles_in(tiles.text, box) > MOST_TEXT * area(box)

    boxes = [box for box in parts_of(free & ~tiles.ruled) if area(box) >= LEAST_PART and not is_around_text(box)]
    boxes = sorted(boxes, key=lambda box: -area(box))[:MOST_PARTS]
    rules = []
    for is_level, (a, b, at) in look["rules"]:
        rows, columns = tiles.span(a, at, b, at) if is_level else tiles.span(at, a, at, b)
        rule = [columns.start, rows.start, columns.stop, rows.stop]
        if tiles_in(tiles.text, rule) <= MOST_TEXT * area(rule):
            rules.append(rule)
    for i, box in enumerate(boxes):
        for rule in rules:
            fits = all(rule[k + 2] - rule[k] <= LONGER * (box[k + 2] - box[k]) + NEAR for k in (0, 1))
            if fits and is_near(box, rule, 1):
                box = union(box, rule)
        boxes[i] = box

    out = []
    for box in joined(boxes, tiles.text):
        size, inked, text = area(box), tiles_in(free, box), tiles_in(tiles.text, box)
        if not is_large(box) or inked < LEAST_INK * size or is_around_text(box):
            continue
        inside = np.s_[box[1] : box[3], box[0] : box[2]]
        is_at_edge = box[0] == 0 or box[1] == 0 or box[2] == tiles.across or box[3] == tiles.down
        if tiles.levels[inside][free[inside]].sum() < (PALEST_AT_EDGE if is_at_edge else PALEST) * inked:
            continue
        # Words that aren't in a sentence, as on an axis, are no picture on their own.
        rows, columns = np.nonzero((free & ~tiles.loose)[box[1] : box[3], box[0] : box[2]])
        if not rows.size or not is_large([columns.min(), rows.min(), columns.max() + 1, rows.max() + 1]):
            continue
        if text > FIELD_TEXT * size and inked < FIELD_INK * (size - text):
            continue
        out.append([tiles.left + box[0] * TILE, tiles.top + box[1] * TILE, tiles.left + box[2] * TILE, tiles.top + box[3] * TILE])
    return sorted(out, key=lambda box: (box[1], box[0]))


def with_pictures(look, parts) -> list[tuple[str, list[int], list[float] | None]]:
    """The parts of a page with its pictures among them: kind, lines, and the box of a picture."""
    out = [(kind, list(own), None) for kind, own in parts]
    for area in find_pictures(look, parts):
        out = insert_picture(look, out, area)
    return out


def insert_picture(look, parts, box) -> list[tuple[str, list[int], list[float] | None]]:
    """Puts a picture among the parts. Labels in it are its lines, and no longer parts of their own."""
    lines, (x0, y0, x1, y1) = look["lines"], box

    def is_label(part):
        kind, own, _ = part
        is_free = kind in ("loose", "formula") or kind == "caption" and not is_caption(lines[own[0]]["text"].split(" ")[0])
        return is_free and all(x0 < (lines[i]["place"][0] + lines[i]["place"][1]) / 2 < x1 and y0 < lines[i]["place"][2] < y1 for i in own)

    def is_beside(own):
        return any(min(lines[i]["place"][1], x1) > max(lines[i]["place"][0], x0) for i in own)

    labels = [k for k, part in enumerate(parts) if is_label(part)]
    # It stands where its labels do, or before what comes next below it.
    below = [(lines[own[0]]["place"][2], k) for k, (_, own, _) in enumerate(parts) if own and lines[own[0]]["place"][2] >= y1 and is_beside(own)]
    at = min(labels) if labels else min(below)[1] if below else len(parts)
    picture = ("picture", [i for k in labels for i in parts[k][1]], box)
    return [part for k, part in enumerate(parts) if k < at] + [picture] + [part for k, part in enumerate(parts) if k >= at and k not in labels]
