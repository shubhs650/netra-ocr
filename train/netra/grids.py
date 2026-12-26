# SPDX-License-Identifier: Apache-2.0
"""Tables as pictures with their true rows, columns and merged cells, and what the table network should give.

    write(path, tables)        a shard of some thousand tables
    for table in read(path): ..
    targets(table, h, w)       the maps of `layoutnets.grid_network` for an image of this size

The bands say where a table can be cut: from the lowest ink of one row to the highest ink of the next, and the
same for columns. Where rows touch, a band is a thin line in their middle.
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

CELL = 4  # pixels of the network's image for one of its maps
THINNEST = 2.0  # pixels, at least, for a band
INSET = 0.18  # of a word's box: above its small letters and below them, there is no ink


@dataclass
class Table:
    image: np.ndarray  # uint8 ink, with some of the page around the table
    height: float  # of its usual line of text, as docs/PIPELINE.md measures boxes
    box: tuple[float, float, float, float]
    rows: np.ndarray  # float32 [rows - 1, 2]: where each band between two rows starts and ends
    columns: np.ndarray
    spans: list[tuple[int, int, int, int]] = field(default_factory=list)  # first row and column, last row and column
    heads: int = -1  # rows at the top that are heads, or -1 if nobody knows
    name: str = ""

    def scaled(self, x: float, y: float) -> "Table":
        h, w = self.image.shape
        size = max(1, round(w * x)), max(1, round(h * y))
        way = cv2.INTER_AREA if x * y < 1 else cv2.INTER_LINEAR
        left, top, right, bottom = self.box
        return Table(cv2.resize(self.image, size, interpolation=way), self.height * y, (left * x, top * y, right * x, bottom * y),
                     self.rows * y, self.columns * x, self.spans, self.heads, self.name)  # fmt: skip


def bands_between(boxes, owners, count: int, edges, inset: float) -> np.ndarray:
    """The bands between `count` rows. `boxes` are the start and end of words, and `owners` the row of each, or
    -1 if it is in several. `edges` are where the source says that one row ends and the next starts."""
    ends, starts = np.full(count, -np.inf), np.full(count, np.inf)
    for (a, b), own in zip(boxes, owners):
        if own >= 0:
            room = inset * (b - a)
            starts[own], ends[own] = min(starts[own], a + room), max(ends[own], b - room)
    out = np.empty((count - 1, 2), np.float32)
    middles = np.concatenate([[-np.inf], edges, [np.inf]])
    for i in range(count - 1):
        a, b, edge = ends[i], starts[i + 1], edges[i]
        # A row without words, or one whose words reach far into the next, says nothing.
        a = a if middles[i] < a < middles[i + 2] else edge - THINNEST / 2
        b = b if middles[i] < b < middles[i + 2] else edge + THINNEST / 2
        if b - a < THINNEST:
            a, b = (a + b - THINNEST) / 2, (a + b + THINNEST) / 2
        out[i] = a, b
    return out


def _cover(starts, ends, size: int, step: float) -> np.ndarray:
    """How much of each of `size` steps the bands cover, from 0 to 1."""
    at = np.arange(size) * step
    out = np.zeros(size, np.float32)
    for a, b in zip(starts, ends):
        out += np.clip(np.minimum(at + step, b) - np.maximum(at, a), 0, step) / step
    return np.minimum(out, 1)


def targets(table: Table, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """The maps [10, h / 4, w / 4] in the order of `layoutnets`, and which of them count [10]."""
    rows, columns = h // CELL, w // CELL
    out = np.zeros((10, rows, columns), np.float32)
    half = CELL / 2
    left, top, right, bottom = table.box
    down = _cover([top], [bottom], rows, CELL) > 0.5
    across = _cover([left], [right], columns, CELL) > 0.5
    inside = down[:, None] & across[None]
    bands = _cover(*table.rows.T, 2 * rows, half).reshape(rows, 2).T if len(table.rows) else np.zeros((2, rows), np.float32)
    out[0:2] = bands[:, :, None] * across
    bands = _cover(*table.columns.T, 2 * columns, half).reshape(columns, 2).T if len(table.columns) else np.zeros((2, columns), np.float32)
    out[2:4] = bands[:, None, :] * down[None, :, None]
    out[4:8] = out[0:4]
    # From the middle of the band before to the middle of the band after.
    y = np.concatenate([[top], table.rows.mean(1), [bottom]])
    x = np.concatenate([[left], table.columns.mean(1), [right]])
    for r0, c0, r1, c1 in table.spans:
        a, b = (int(round(v / CELL)) for v in (y[r0], y[r1 + 1]))
        c, d = (int(round(v / CELL)) for v in (x[c0], x[c1 + 1]))
        for r in range(r0, r1):  # no border between the rows that the cell joins
            e, f = int(table.rows[r, 0] // CELL), int(-(-table.rows[r, 1] // CELL))
            out[4:6, e:f, c:d] = 0
        for k in range(c0, c1):
            e, f = int(table.columns[k, 0] // CELL), int(-(-table.columns[k, 1] // CELL))
            out[6:8, a:b, e:f] = 0
    out[8] = inside
    counts = np.ones(10, np.float32)
    if table.heads < 0:
        counts[9] = 0
    else:
        out[9] = inside & (np.arange(rows)[:, None] * CELL + half < y[table.heads])
    return out, counts


def write(path: Path, tables: list[Table]) -> None:
    pictures, about = [], []
    for t in tables:
        pictures.append(cv2.imencode(".png", t.image, [cv2.IMWRITE_PNG_COMPRESSION, 6])[1].ravel())
        about.append(json.dumps({
            "name": t.name, "height": round(float(t.height), 2), "box": [round(float(v), 1) for v in t.box], "heads": t.heads,
            "rows": np.round(t.rows, 1).tolist(), "columns": np.round(t.columns, 1).tolist(), "spans": [list(map(int, s)) for s in t.spans],
        }))  # fmt: skip
    part = path.with_suffix(".part")
    with open(part, "wb") as f:
        np.savez(f, pictures=np.concatenate(pictures), ends=np.cumsum([len(p) for p in pictures]),
                 about=np.frombuffer("\n".join(about).encode(), np.uint8))
    part.rename(path)


class Shard:
    """The tables of a file, each unpacked when it is asked for."""

    def __init__(self, path: Path):
        with np.load(path) as f:
            self.pictures, self.ends = f["pictures"], f["ends"]
            self.about = f["about"].tobytes().decode().split("\n")

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, i: int) -> Table:
        start = self.ends[i - 1] if i else 0
        about = json.loads(self.about[i])
        rows, columns = (np.array(about[k], np.float32).reshape(-1, 2) for k in ("rows", "columns"))
        image = cv2.imdecode(self.pictures[start : self.ends[i]], cv2.IMREAD_GRAYSCALE)
        return Table(image, about["height"], tuple(about["box"]), rows, columns, [tuple(s) for s in about["spans"]], about["heads"], about["name"])


def read(path: Path):
    shard = Shard(path)
    for i in range(len(shard)):
        yield shard[i]


# What the engine does with the maps. src/grid.rs has the same steps.


@dataclass
class Found:
    rows: list[tuple[float, float]]  # the bands, in pixels of the image
    columns: list[tuple[float, float]]
    spans: list[tuple[int, int, int, int]]
    heads: int


LIMIT = 8.0  # one cell of the maps can't say more than this
NEARLY = 0.01  # of a cell doesn't count
MULTIPLE = 32


def runs(profile: np.ndarray, first: int, last: int) -> list[tuple[int, int]]:
    """Where the numbers from `first` to `last` are above 0. A run at either end isn't between two rows."""
    out, start = [], None
    for i in range(first, last + 1):
        on = i < last and profile[i] > 0
        if on and start is None:
            start = i
        elif not on and start is not None:
            if start > first and i < last:
                out.append((start, i))
            start = None
    return out


def _joined(border: np.ndarray, bands, crossing, edge: int, size: int) -> np.ndarray:
    """For each band and each strip between two bands of the other kind: whether a cell reaches over the band
    there. `border` is [along the band's normal, along the band], in half cells and whole cells."""
    edges = [edge, *[(a + b) // 4 for a, b in crossing], size]
    out = np.zeros((len(bands), len(edges) - 1), bool)
    for i, (a, b) in enumerate(bands):
        for k, (c, d) in enumerate(zip(edges, edges[1:])):
            part = border[a:b, c : max(d, c + 1)]
            out[i, k] = part.size > 0 and part.sum() < 0
    return out


def rectangles(over_rows: np.ndarray, over_columns: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Merged cells from the borders that are missing. `over_rows` is [rows - 1, columns] and says that a cell goes
    on in the next row. A cell has four sides, so what hangs together grows until it does."""
    rows, columns = over_columns.shape[0], over_rows.shape[1]
    boxes = {}
    owner = [[(r, c) for c in range(columns)] for r in range(rows)]
    for r in range(rows):
        for c in range(columns):
            boxes[r, c] = (r, c, r, c)

    def join(a, b):
        """Makes one box of two, and of all others that this box then touches."""
        waiting = [(a, b)]
        while waiting:
            a, b = waiting.pop()
            a, b = owner[a[0]][a[1]], owner[b[0]][b[1]]
            if a == b:
                continue
            p, q = boxes[a], boxes.pop(b)
            box = min(p[0], q[0]), min(p[1], q[1]), max(p[2], q[2]), max(p[3], q[3])
            boxes[a] = box
            for r in range(q[0], q[2] + 1):
                for c in range(q[1], q[3] + 1):
                    owner[r][c] = a
            for r in range(box[0], box[2] + 1):
                for c in range(box[1], box[3] + 1):
                    if owner[r][c] != a:
                        waiting.append((a, (r, c)))

    for r in range(rows):
        for c in range(columns):
            if r + 1 < rows and over_rows[r, c]:
                join((r, c), (r + 1, c))
            if c + 1 < columns and over_columns[r, c]:
                join((r, c), (r, c + 1))
    return sorted(box for box in boxes.values() if box[:2] != box[2:])


def decode(maps: np.ndarray, box) -> Found:
    """`box` is where the table is, in pixels of the image."""
    _, h, w = maps.shape
    maps = np.clip(maps, -LIMIT, LIMIT)
    left, right = max(math.floor(box[0] / CELL + NEARLY), 0), min(math.ceil(box[2] / CELL - NEARLY), w)
    top, bottom = max(math.floor(box[1] / CELL + NEARLY), 0), min(math.ceil(box[3] / CELL - NEARLY), h)
    # In half cells along the way that the bands divide.
    upright = lambda k: maps[k : k + 2].transpose(1, 0, 2).reshape(2 * h, w)
    lying = lambda k: maps[k : k + 2].transpose(2, 0, 1).reshape(2 * w, h)
    rows = runs(upright(0)[:, left:right].sum(1), 2 * top, 2 * bottom)
    columns = runs(lying(2)[:, top:bottom].sum(1), 2 * left, 2 * right)
    over_rows = _joined(upright(4), rows, columns, left, right)
    over_columns = _joined(lying(6), columns, rows, top, bottom).T
    spans = rectangles(over_rows, over_columns.reshape(len(rows) + 1, len(columns)))
    edges = [top, *[(a + b) // 4 for a, b in rows], bottom]
    heads = 0
    for a, b in zip(edges, edges[1:]):
        if maps[9, a : max(b, a + 1), left:right].sum() <= 0:
            break
        heads += 1
    half = CELL / 2
    return Found([(a * half, b * half) for a, b in rows], [(a * half, b * half) for a, b in columns], spans, heads)


def compare(table: Table, found: Found) -> np.ndarray:
    """1 for each of these that is right: rows, columns, merged cells, all three of them, and the rows of heads.
    A cut in the middle of what was found has to lie in the true band, or two pixels beside it."""

    def fits(true, bands):
        middles = [(a + b) / 2 for a, b in bands]
        return len(true) == len(middles) and all(a - 2 <= m <= b + 2 for (a, b), m in zip(true, middles))

    rows, columns = fits(table.rows, found.rows), fits(table.columns, found.columns)
    cells = rows and columns and sorted(table.spans) == found.spans
    return np.array([rows, columns, sorted(table.spans) == found.spans, cells, table.heads in (-1, found.heads)], float)
