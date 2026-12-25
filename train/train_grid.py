# SPDX-License-Identifier: Apache-2.0
"""Trains the network that finds the rows, columns and merged cells of a table.

    python train/train_grid.py --run NAME --arch grid-m --hours 8 --mix pubtables-train=4 fintabnet-train=1

`--mix` names folders in DATA/grids, which make_grids.py and others wrote, and how often to draw from each.
"""

import math
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
from netra import grids  # noqa: E402
from netra.graph import Net  # noqa: E402
from netra.layoutnets import COLUMN_BAND, COLUMN_BORDER, GRID_NETWORKS, HEAD, INSIDE, ROW_BAND, ROW_BORDER  # noqa: E402
from netra.longrun import LongRun  # noqa: E402
from netra.paths import DATA  # noqa: E402
from netra.picturebatches import PageWear, batches, size_above  # noqa: E402

LOW, HIGH = 8.5, 15.0  # pixels: how high a line of text gets in training
MOST_PIXELS = 1_600_000
SHARDS = 3  # that a process has open, to mix their tables


def example_of(table: grids.Table, random: np.random.Generator) -> list[np.ndarray]:
    """A table at a random size, with a random part of what stands around it."""
    h, w = table.image.shape
    tall = math.exp(random.uniform(math.log(LOW), math.log(HIGH))) / table.height
    wide = tall * math.exp(random.uniform(-0.1, 0.1))
    left, top, right, bottom = table.box
    # Of the margins, all stay in a third of the cases, and otherwise less.
    rooms = [max(left, 0), max(top, 0), max(w - right, 0), max(h - bottom, 0)]
    cut = [int(room * random.random()) if random.random() < 0.67 else 0 for room in rooms]
    cut = [min(c, max(int(room) - 3, 0)) for c, room in zip(cut, rooms)]
    x0, y0, x1, y1 = cut[0], cut[1], w - cut[2], h - cut[3]
    shrink = math.sqrt(MOST_PIXELS / max(MOST_PIXELS, (x1 - x0) * wide * (y1 - y0) * tall))
    wide, tall = wide * shrink, tall * shrink
    t = grids.Table(table.image[y0:y1, x0:x1], table.height, (left - x0, top - y0, right - x0, bottom - y0),
                    table.rows - y0, table.columns - x0, table.spans, table.heads).scaled(wide, tall)  # fmt: skip
    size = [size_above(v + 4) for v in t.image.shape]
    at = [int(random.integers(0, room - v + 1)) for room, v in zip(size, t.image.shape)]
    image = np.zeros(size, np.uint8)
    image[at[0] : at[0] + t.image.shape[0], at[1] : at[1] + t.image.shape[1]] = t.image
    left, top, right, bottom = t.box
    t.box = left + at[1], top + at[0], right + at[1], bottom + at[0]
    t.rows, t.columns = t.rows + at[0], t.columns + at[1]
    maps, counts = grids.targets(t, *size)
    return [image, np.round(maps * 255).astype(np.uint8), counts]


def source(shares: dict[str, float], seed: int):
    random = np.random.default_rng(seed)
    names = list(shares)
    parts = np.array([shares[name] for name in names]) / sum(shares.values())
    files = {name: sorted((DATA / "grids" / name).glob("*.npz")) for name in names}
    if empty := [name for name, found in files.items() if not found]:
        raise SystemExit(f"nothing in {empty}")
    open_shards = {name: [] for name in names}  # each with the order of the tables that are left
    while True:
        name = names[random.choice(len(names), p=parts)]
        mine = open_shards[name]
        while len(mine) < min(SHARDS, len(files[name])):
            shard = grids.Shard(files[name][random.integers(len(files[name]))])
            mine.append((shard, list(random.permutation(len(shard)))))
        k = int(random.integers(len(mine)))
        shard, left = mine[k]
        table = shard[int(left.pop())]
        if not left:
            mine.pop(k)
        yield example_of(table, random)


def losses(scores: torch.Tensor, wanted: torch.Tensor, counts: torch.Tensor) -> dict[str, torch.Tensor]:
    """`scores` and `wanted` are [n, 10, h, w], and `counts` [n, 10] says which maps count."""
    n, _, h, w = scores.shape
    each = F.binary_cross_entropy_with_logits(scores, wanted, reduction="none") * counts[:, :, None, None]
    area = wanted[:, INSIDE].sum().clamp_min(1)
    bands = each[:, ROW_BAND:ROW_BORDER].sum() / area
    # A border says something where a band is, so these cells count more.
    borders = (each[:, ROW_BORDER:INSIDE] * (0.5 + 2 * wanted[:, ROW_BAND:ROW_BORDER])).sum() / area
    # What the engine reads: the mean over the table's width, or over its height.
    inside = (wanted[:, INSIDE] > 0.5).float()
    across, down = inside.amax(1, keepdim=True), inside.amax(2, keepdim=True)  # [n, 1, w] and [n, h, 1]
    lines = 0
    for first, over, size, axis in ((ROW_BAND, across[:, None], w, 3), (COLUMN_BAND, down[:, None], h, 2)):
        share = over / over.sum(axis, keepdim=True).clamp_min(1)
        mean = (scores[:, first : first + 2] * share).sum(axis)
        want = wanted[:, first : first + 2].amax(axis)
        along = (down if axis == 3 else across).flatten(1)
        some = 0.1 + along[:, None]
        lines = lines + (F.binary_cross_entropy_with_logits(mean, want, reduction="none") * some).sum() / (2 * along.sum()).clamp_min(1)
    return {"lines": lines, "bands": bands, "borders": borders,
            "inside": each[:, INSIDE].mean(), "head": each[:, HEAD].sum() / area}  # fmt: skip


WEIGHTS = {"lines": 2.0, "bands": 0.25, "borders": 0.5, "inside": 0.5, "head": 0.5}


class GridRun(LongRun):
    def __init__(self, a):
        torch.manual_seed(a.seed)
        super().__init__(a, Net(GRID_NETWORKS[a.arch]()))
        self.wear = PageWear(self.device, a.seed)

    def batches(self):
        shares = {name: float(share) for name, share in (part.split("=") for part in self.a.mix)}
        return batches(partial(source, shares), self.a.pixels, self.a.seed * 1000 + self.step, self.a.loaders)

    def loss(self, batch):
        images, wanted, counts = (x.to(self.device, non_blocking=True) for x in batch)
        n = len(images)
        x = images[:, None].float().div_(255)
        # A third of the tables stay as they are, since most tables come from PDFs.
        level = torch.rand(n, device=self.device) ** 1.5 * self.a.wear * (torch.rand(n, device=self.device) > 0.33)
        x = self.wear(x, level, torch.full((n,), x.shape[3], device=self.device))
        with self.precision():
            scores = self.net(x.contiguous(memory_format=torch.channels_last))
        named = losses(scores.float(), wanted.float().div_(255), counts)
        return sum(WEIGHTS[k] * v for k, v in named.items()), n, named

    @torch.no_grad()
    def check(self) -> dict:
        result = {}
        for name in self.a.check:
            right, count = np.zeros(5), 0
            for path in sorted((DATA / "grids" / name).glob("*.npz")):
                for table in grids.read(path):
                    if count == self.a.check_tables:
                        break
                    right += self.right(table)
                    count += 1
            for what, value in zip(("rows", "columns", "cells", "whole", "heads"), 100 * right / max(count, 1)):
                result[f"{name} {what}"] = round(float(value), 2)
        # All sets count the same.
        result["score"] = 100 - float(np.mean([v for k, v in result.items() if k.endswith("whole")]))
        return result

    def right(self, table: grids.Table) -> np.ndarray:
        """Which parts of a table the network gets right: rows, columns, merged cells, all three, and heads."""
        scale = self.a.height / table.height
        scale *= math.sqrt(MOST_PIXELS / max(MOST_PIXELS, table.image.size * scale * scale))
        t = table.scaled(scale, scale)
        image = np.pad(t.image, [(0, -v % grids.MULTIPLE) for v in t.image.shape])
        x = torch.from_numpy(image[None, None].astype(np.float32) / 255).to(self.device, memory_format=torch.channels_last)
        with self.precision():
            maps = self.net(x)
        return grids.compare(t, grids.decode(maps[0].float().cpu().numpy(), t.box))

    def export(self):
        self.net.export({"model": "grid", "arch": self.a.arch, "steps": str(self.step)}).write(self.folder / "grid.ntr")


def main():
    p = LongRun.arguments(hours=8, rate=2e-3)
    p.add_argument("--arch", default="grid-m", choices=list(GRID_NETWORKS))
    p.add_argument("--mix", nargs="+", required=True, metavar="NAME=SHARE")
    p.add_argument("--check", nargs="+", default=["pubtables-val"], help="folders to measure on")
    p.add_argument("--check-tables", type=int, default=500, help="of each folder")
    p.add_argument("--height", type=float, default=12.0, help="of a line of text in the checks, in pixels")
    p.add_argument("--pixels", type=int, default=6_000_000, help="of a batch")
    p.add_argument("--wear", type=float, default=0.8, help="the most damage, up to 1")
    p.add_argument("--loaders", type=int, default=4, help="processes that make batches")
    GridRun(p.parse_args()).run()


if __name__ == "__main__":
    main()
