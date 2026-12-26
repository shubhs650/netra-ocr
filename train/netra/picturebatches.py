# SPDX-License-Identifier: Apache-2.0
"""Batches of pages or tables for a GPU, made by several processes.

Pictures come in all sizes, and a batch needs one. So each picture is placed at random in the next larger of some
sizes, and a batch is ready once enough of one size have come. An example is what `make(random)` gives: a list of
arrays, whose first is the picture [h, w] in its final size.
"""

import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .wear import Wear


def shares_of(names: list[str], parent: Path) -> dict[str, float]:
    """The folders in `parent` that have files, of NAME=SHARE or NAME, with their shares."""
    given = {name: float(share or 1) for name, _, share in (one.partition("=") for one in names)}
    there = {name: share for name, share in given.items() if next((parent / name).glob("*.npz"), None)}
    if missing := given.keys() - there.keys():
        print(f"{parent} has nothing in {', '.join(sorted(missing))}", flush=True)
    if not there:
        raise SystemExit("there is nothing to learn from")
    return there


def size_above(n: int) -> int:
    """The side of the batch for a picture's side. Steps of 64 pixels, and of 128 from 768 on."""
    step = 64 if n <= 768 else 128
    return -(-n // step) * step


class Stream(IterableDataset):
    """`open_source(seed)` gives an endless iterator over examples, and runs in each process on its own."""

    def __init__(self, open_source, pixels: int, seed: int, most: int = 64):
        self.open_source, self.pixels, self.seed, self.most = open_source, pixels, seed, most

    def __iter__(self):
        info = get_worker_info()
        torch.set_num_threads(1)
        buckets: dict[tuple, list] = {}
        for example in self.open_source(self.seed * 1000 + (info.id if info else 0)):
            shape = example[0].shape
            bucket = buckets.setdefault(shape, [])
            bucket.append(example)
            if len(bucket) >= max(1, min(self.most, self.pixels // (shape[0] * shape[1]))):
                yield [torch.from_numpy(np.stack(part)) for part in zip(*buckets.pop(shape))]


def batches(open_source, pixels: int, seed: int, workers: int, most: int = 64):
    stream = Stream(open_source, pixels, seed, most)
    more = {"prefetch_factor": 4, "persistent_workers": True} if workers else {}
    return DataLoader(stream, batch_size=None, num_workers=workers, pin_memory=torch.cuda.is_available(), **more)


class PageWear(Wear):
    """Wear for pages and tables. Their labels don't move with them, so nothing moves by more than some pixels."""

    def moved(self, x, level, widths):
        n, _, h, w = x.shape
        flat = lambda t: t.view(n, 1, 1)
        rows = (torch.arange(h, device=self.device) + 0.5).view(1, h, 1)
        columns = (torch.arange(w, device=self.device) + 0.5).view(1, 1, w)
        much = flat(level)
        lean, slope = (flat(self.number(n, -1.5, 1.5)) * much for _ in range(2))  # pixels, over the whole picture
        bend = flat(self.number(n, 0, 1.2)) * much * flat(self.some(0.3 * level))
        period, start = flat(self.number(n, 300, 2000)), flat(self.number(n, 0, 2 * math.pi))
        across = columns + lean * (rows / h - 0.5)
        down = rows + slope * (columns / w - 0.5) + bend * torch.sin(columns * 2 * math.pi / period + start)
        grid = torch.stack([(across.expand(n, h, w)) * 2 / w - 1, down.expand(n, h, w) * 2 / h - 1], -1)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
