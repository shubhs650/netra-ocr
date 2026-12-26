# SPDX-License-Identifier: Apache-2.0
"""Writes tests/fixtures/sight/: two small networks with made-up weights, a made-up page for them, and what the plain
Python version makes of it. Then a page with true regions and tables, and its parts and cells. tests/sight.rs has to find
the same.

    python tests/make_sight.py
"""

import sys
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "tests"))

from make_structure import write_page  # noqa: E402
from netra import grids, regions, sight  # noqa: E402
from netra.graph import Graph, Net  # noqa: E402
from netra.page import Page  # noqa: E402
from netra.regions import INLINE, KINDS  # noqa: E402

FOLDER = ROOT / "tests/fixtures/sight"
H, W = 1100, 850


def small_network(maps: int, strides, seed: int) -> Net:
    torch.manual_seed(seed)
    g, x = Graph(), 0
    for stride in strides:
        x = g.conv(x, 8, 5, stride=stride, act="relu")
    g.conv(x, maps)
    return Net(g).eval().requires_grad_(False)


def spread(net: Net, image: np.ndarray, means, stds):
    """Changes the last layer so that each map has this mean and this spread on an image."""
    maps = net(torch.from_numpy(image[None, None].astype(np.float32) / 255))[0].flatten(1)
    last = net.convs[str(len(net.graph.nodes) - 1)]
    times = torch.tensor(stds) / maps.std(1)
    last.bias[:] = (last.bias - maps.mean(1)) * times + torch.tensor(means)
    last.weight *= times[:, None, None, None]


def picture_of(page: list[tuple]) -> np.ndarray:
    """Grey boxes with a pattern, which tests/sight.rs draws in the same way."""
    y, x = np.mgrid[:H, :W]
    grey = np.full((H, W), 250, np.int64)
    for x0, y0, x1, y1 in page:
        inside = (x0 <= x) & (x < x1) & (y0 <= y) & (y < y1)
        grey[inside] = ((x * x + 3 * y) % 7 * 30)[inside]
    # The darkest ink counts as 255 then, and the engine's image has the same steps as the plain version's.
    grey[940:1000, 300:420] = 0
    return grey.astype(np.uint8)


def networks_on_a_page(out: list[str]):
    random = np.random.default_rng(5)
    boxes = []
    for y in range(120, 900, 28):
        x = 90
        while x < 700:
            wide = int(random.integers(30, 160))
            boxes.append((x, y, min(x + wide, 740), y + 16))
            x += wide + int(random.integers(10, 60))
    out += [f"box {a} {b} {c} {d}" for a, b, c, d in boxes]
    grey = picture_of(boxes)
    page = Page(grey, 200)
    first = regions.padded(regions.page_input(page)[0])
    nets = small_network(INLINE + 7, (2, 2, 2), 4), small_network(10, (2, 2), 7)
    # Kinds, sides, quality and formulas inside lines, and then bands, borders, the inside and heads.
    spread(nets[0], first, [-3.0] * 6 + [-2.2] + [-3.0] * 5 + [2.5, 1.5, 3.0, 2.0, 1.0, -3.0, -3.0], [0.8] * 12 + [0.3] * 4 + [0.5] + [1.0] * 2)
    spread(nets[1], first, [-0.5] * 4 + [-0.4] * 4 + [0.0, 0.2], [2.0] * 10)
    run = [lambda image, net=net: net(torch.from_numpy(image[None, None].astype(np.float32) / 255))[0].numpy() for net in nets]
    for name, net in zip(("regions", "grid"), nets):
        net.export({"model": name}).write(FOLDER / f"{name}.ntr")
    for turns, slope in ((0, 0.0), (2, 0.01), (1, -0.004)):
        image, frame = regions.page_input(page, turns, slope)
        out.append(f"pose {turns} {slope!r}")
        padded = regions.padded(image)
        out.append(f"image {padded.shape[0]} {padded.shape[1]} {zlib.crc32(padded.tobytes())}")
        # The lines are where the boxes are, at 80 dpi, so that the units aren't those of the image.
        _, view = page.finder_input(turns, slope, 2.5)
        size = view.ux**2 + view.uy**2
        lines = []
        for x0, y0, x1, y1 in boxes[::3]:
            dx, dy = (x0 + x1) / 2 - view.ox, (y0 + y1) / 2 - view.oy
            x, y = (dx * view.ux + dy * view.uy) / size, (dy * view.ux - dx * view.uy) / size
            lines.append((x - (x1 - x0) / 5, x + (x1 - x0) / 5, y, 6.0))
        out.append("view " + " ".join(map(repr, (view.ox, view.oy, view.ux, view.uy))))
        out += ["at " + " ".join(map(repr, line)) for line in lines]
        found = sight.see(page, view, turns, slope, lines, *run)
        for r in found:
            out.append(f"region {r.kind} {r.score:.6f} " + " ".join(f"{v:.4f}" for v in r.area))
            if r.bands:
                out += bands_as_text(r.bands)
        tables = [r.bands for r in found if r.bands]
        print(f"{turns} turns: {len(found)} regions,", [(len(b.rows), len(b.columns), len(b.spans), b.heads) for b in tables])


def bands_as_text(bands) -> list[str]:
    return [
        "rows " + " ".join(f"{v:.4f}" for v in bands.rows), "columns " + " ".join(f"{v:.4f}" for v in bands.columns),
        "spans " + " ".join(",".join(map(str, span)) for span in bands.spans), f"heads {bands.heads}",
    ]  # fmt: skip


def true_page(out: list[str]):
    """A page of two columns with one of everything. Its regions are known, and its table's bands come from maps."""
    lines, block = [], 0

    def line(x, y, text, kind=0, height=10.0, step=6.0):
        words, at = [], x
        for word in text.split(" "):
            words.append([float(at), float(at + step * len(word)), 1.0, 0.0, 0.9])
            at += step * (len(word) + 1)
        lines.append({"block": block, "kind": kind, "place": [float(x), words[-1][1], float(y), height], "words": words, "text": text})

    found = []
    see = lambda kind, score, *area: found.append(sight.Region(kind, score, tuple(map(float, area))))
    line(50, 20, "Journal of Things 12", 1)
    see("header", 0.9, 45, 12, 200, 28)
    block += 1
    line(50, 50, "Of tables and their cells", height=20.0, step=12.0)
    see("title", 0.8, 45, 38, 400, 62)
    block += 1
    for y, text in ((80, "The first line of a text that goes on"), (92, "in a second one and then ends at the"), (104, "foot of its column with")):
        line(50, y, text)
    see("text", 0.95, 48, 73, 290, 111)
    see("text", 0.4, 48, 75, 280, 100)  # the same again
    block += 1
    line(350, 80, "more words at the top. There it ends.")
    see("text", 0.9, 345, 73, 600, 87)
    see("formula", 0.7, 350, 95, 600, 115)
    line(360, 105, "a + b = c")
    block += 1
    line(50, 140, "Table 1: Numbers")
    see("caption", 0.8, 45, 133, 160, 147)
    block += 1
    table = [["", "First part", "", "Second"], ["Name", "one", "two", "three"], ["alpha", "1.0", "2.5", "3"], ["beta and more", "4", "5", "6"],
             ["Both", "", "", ""], ["gamma", "7", "", "9"]]  # fmt: skip
    for r, row in enumerate(table):
        for c, text in enumerate(row):
            if text:
                line((50, 180, 260, 340)[c], 160 + 14 * r, text)
    line(50, 160 + 14 * 3 + 7, "in two lines")
    see("table", 0.9, 45, 150, 400, 240)
    see("text", 0.5, 45, 225, 120, 240)  # a part of the table
    truth = grids.Table(
        np.zeros((96, 356), np.uint8), 10.0, (0.0, 0.0, 355.0, 90.0), np.float32([[14, 19], [28, 33], [42, 47], [62, 66], [71, 75]]),
        np.float32([[100, 125], [180, 205], [235, 285]]), [(0, 1, 0, 2), (4, 0, 4, 3)], 2)  # fmt: skip
    truth = truth.scaled(1.2, 1.2)
    h, w = 128, 448
    maps, _ = grids.targets(truth, h, w)
    maps = np.round((maps - 0.5) * 8 * 16 + np.random.default_rng(2).normal(0, 20, maps.shape)).astype(int)
    box = [v * 1.2 for v in (0.0, 0.0, 355.0, 90.0)]
    out.append(f"maps {h // 4} {w // 4} " + " ".join(map(repr, box)))
    out += ["map " + " ".join(map(str, rows)) for rows in maps.reshape(-1, w // 4)]
    bands = sight.bands_from(grids.decode(maps / np.float32(16), box))
    out += bands_as_text(bands)
    assert (len(bands.rows), len(bands.columns), bands.spans, bands.heads) == (5, 3, truth.spans, 2)
    bands.rows, bands.columns = [150 + v / 1.2 for v in bands.rows], [45 + v / 1.2 for v in bands.columns]
    found[-2].bands = bands
    block += 1
    see("picture", 0.85, 60, 260, 300, 380)
    line(100, 300, "x axis")
    line(400, 300, "nobody knows what this is")
    line(400, 312, "or this")
    block += 1
    for y, text in ((400, "1 Introduction ..... 3"), (412, "2 Methods ..... 7")):
        line(50, y, text)
    see("contents", 0.6, 45, 393, 300, 420)
    line(50, 440, "• an item")
    see("item", 0.7, 45, 432, 300, 448)
    line(300, 500, "12", 3)
    see("footer", 0.9, 290, 490, 320, 510)
    look = {"ends": [0.0, 0.0, 650.0, 520.0], "tiles": [0.0, 0.0, 0, ""], "rules": [], "lines": lines}
    out += write_page(look).splitlines()
    kept = sight.settle([(KINDS.index(r.kind), r.score, np.float32(r.area)) for r in sorted(found, key=lambda r: -r.score)])
    for r in sorted(found, key=lambda r: -r.score):
        out.append(f"seen {r.kind} {r.score!r} " + " ".join(map(repr, r.area)))
    for r in kept:
        if r.kind == "table":
            r.bands = bands
    parts = sight.parts_of(look, kept)
    for kind, own, area in sight.with_pictures(look, kept, parts):
        out.append(f"part {kind} " + " ".join(map(str, own)))
        if area is not None:
            out.append("area " + " ".join(f"{v:.3f}" for v in area))
        for grid in (grid for k, lines_, grid in parts if grid and k == kind and lines_ == own):
            out.append(f"grid {grid.rows} {grid.columns}")
            for c in grid.cells:
                words = " ".join(f"{w.line}.{w.at}" for w in c.words)
                out.append(f"cell {c.row} {c.column} {c.rows} {c.columns} {int(c.is_head)} {words}")
    print(sum(row.startswith("part ") for row in out), "parts")


def main():
    FOLDER.mkdir(exist_ok=True)
    out: list[str] = []
    networks_on_a_page(out)
    true_page(out)
    (FOLDER / "page.z").write_bytes(zlib.compress(("\n".join(out) + "\n").encode(), 9))
    for path in sorted(FOLDER.iterdir()):
        print(path.name, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
