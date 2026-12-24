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
MOST_LINES = 256


class Lines:
    """Endless batches of about the same number of pixels, each of lines of about one width."""

    def __init__(self, folder: Path, seed: int, columns: int, shards_at_once: int = 6):
        self.folder, self.columns, self.at_once = folder, columns, shards_at_once
        self.rng = random.Random(seed)
        self.uses: dict[str, int] = {}

    def shards(self):
        """The shards that were used least, so new ones come first while they are being made."""
        paths = sorted(self.folder.glob("*.npz"))
        self.rng.shuffle(paths)
        paths.sort(key=lambda p: self.uses.get(p.name, 0))
        chosen = paths[: self.at_once]
        for p in chosen:
            self.uses[p.name] = self.uses.get(p.name, 0) + 1
        return chosen

    def __iter__(self):
        while True:
            lines = [line for p in self.shards() for line in read(p)]
            buckets: dict[int, list] = {}
            batches = []
            self.rng.shuffle(lines)
            for line in lines:
                width = -(-(line[0].shape[1] + 8) // BUCKET) * BUCKET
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
            at = self.rng.randrange(0, 8)
            image[0, :, at : at + pixels.shape[1]] = pixels[:, : width - at]
        texts = [encode(t) for _, t in batch]
        return (
            torch.from_numpy(images),
            torch.tensor([c for t in texts for c in t], dtype=torch.long),
            torch.tensor([len(t) for t in texts], dtype=torch.long),
        )
