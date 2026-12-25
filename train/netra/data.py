# SPDX-License-Identifier: Apache-2.0
"""Batches of lines from the shards that make_lines.py writes."""

import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_lines import read  # noqa: E402

from .render import encode  # noqa: E402

BUCKET = 32  # widths are rounded up to this
NARROW = 160  # most lines up to this wide get no empty columns, as in the engine
MOST_LINES = 256


def lower(lines, rows: int):
    """The lines as if they had been cut so many rows further up, where there was only paper."""
    if not rows:
        return lines
    return [(np.pad(pixels, ((rows, 0), (0, 0)))[:-rows], text) for pixels, text in lines]


class Lines:
    """Endless batches of about the same number of pixels, each of lines of about one width.

    `counts` says how many shards of each folder are in use at once, and so how the lines mix. The lines
    of the folders in `lowered` are moved down by that many rows."""

    def __init__(self, counts: dict[Path, int], seed: int, columns: int, lowered: dict[Path, int] = {}, encode=encode):
        self.counts, self.columns, self.lowered = counts, columns, lowered
        self.encode = encode
        self.rng = random.Random(seed)
        self.uses: dict[Path, int] = {}

    def shards(self):
        """The shards that were used least, so new ones come first while they are being made."""
        chosen = []
        for folder, count in self.counts.items():
            paths = sorted(folder.glob("*.npz"))
            self.rng.shuffle(paths)
            paths.sort(key=lambda p: self.uses.get(p, 0))
            chosen += paths[:count]
        for p in chosen:
            self.uses[p] = self.uses.get(p, 0) + 1
        return chosen

    def __iter__(self):
        while True:
            lines = [line for p in self.shards() for line in lower(read(p), self.lowered.get(p.parent, 0))]
            buckets: dict[int, list] = {}
            batches = []
            self.rng.shuffle(lines)
            for line in lines:
                width = line[0].shape[1]
                if width > NARROW or self.rng.random() < 0.4:
                    width = -(-(width + 8) // BUCKET) * BUCKET
                bucket = buckets.setdefault(width, [])
                bucket.append(line)
                if len(bucket) >= min(MOST_LINES, max(4, self.columns // width)):
                    batches.append((width, bucket))
                    buckets[width] = []
            # What is left goes into batches of mixed widths.
            rest = sorted((line for b in buckets.values() for line in b), key=lambda x: x[0].shape[1])
            while rest:
                width = -(-(rest[-1][0].shape[1] + 8) // BUCKET) * BUCKET
                n = min(MOST_LINES, max(4, self.columns // width))
                batches.append((width, rest[-n:]))
                rest = rest[:-n]
            self.rng.shuffle(batches)
            for width, batch in batches:
                yield self.collate(width, batch)

    def collate(self, width, batch):
        images = np.zeros((len(batch), 1, 32, width), np.uint8)
        for image, (pixels, _) in zip(images, batch):
            # A line may start at any column, so strides see each letter at every phase.
            at = self.rng.randrange(0, max(1, min(8, width - pixels.shape[1] + 1)))
            image[0, :, at : at + pixels.shape[1]] = pixels[:, : width - at]
        texts = [self.encode(t) for _, t in batch]
        return (
            torch.from_numpy(images),
            torch.tensor([c for t in texts for c in t], dtype=torch.long),
            torch.tensor([len(t) for t in texts], dtype=torch.long),
        )
