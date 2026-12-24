# SPDX-License-Identifier: Apache-2.0
"""Trains the line finder on the pages that make_pages.py made.

    python train/train_finder.py --run NAME --steps 8000

A run that was stopped goes on from its last checkpoint with the same command. It uses a GPU if
there is one.
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
from netra import models  # noqa: E402
from netra.blocks import read as read_blocks  # noqa: E402
from netra.paths import DATA  # noqa: E402
from netra.training import Training, ahead  # noqa: E402

GAP = 2, 12  # cells of 4 pixels at 100 dpi


def load(path):
    with np.load(path) as f:
        return f["image"], f["core"], f["size"].astype(np.float32), f["counts"]


def crops(folders: list[Path], seed: int, batch: int, height: int, width: int):
    """Endless batches of random parts of pages. Each page gives a few of them. The folders give
    the same number of pages, so those of a small one are used more often."""
    rng = random.Random(seed)
    pool = []
    while True:
        each = [rng.sample(paths, len(paths)) for paths in (sorted(f.glob("*.npz")) for f in folders)]
        for path in [p for some in zip(*each) for p in some]:
            page = load(path)
            h, w = page[0].shape
            for _ in range(max(1, round(h * w / (height * width)))):
                y = 16 * rng.randint(0, max(0, h - height) // 16)
                x = 16 * rng.randint(0, max(0, w - width) // 16)
                pool.append([cut(page[0], y, x, height, width)]
                            + [cut(a, y // 4, x // 4, height // 4, width // 4) for a in page[1:]])
            if len(pool) >= 12 * batch:
                rng.shuffle(pool)
                while len(pool) > 6 * batch:
                    some, pool = pool[:batch], pool[batch:]
                    yield tuple(torch.from_numpy(np.stack(a)) for a in zip(*some))


def rounded(h, w):
    """Wide and high images get some empty paper, or few would be of the same size."""
    return (h if h <= 128 else -(-h // 32) * 32), (w if w <= 192 else -(-w // 64) * 64)


def block_batches(folders: list[Path], seed: int, pixels: int, most: int = 64):
    """Endless batches of small images, each of one size, because the empty paper around an image
    isn't the same to the finder as its edge."""
    rng, sizes, waiting = random.Random(seed), {}, 0
    while True:
        paths = [p for f in folders for p in sorted(f.glob("*.npz"))]
        for path in rng.sample(paths, len(paths)):
            for block in read_blocks(path):
                h, w = rounded(*block[0].shape)
                same = sizes.setdefault((h, w), [])
                same.append([cut(block[0], 0, 0, h, w)] + [cut(a, 0, 0, h // 4, w // 4) for a in block[1:]])
                waiting += 1
            while waiting > 4000:
                # The size with the most to spare, so that rare ones wait for more of their kind.
                (h, w), same = max(sizes.items(), key=lambda s: len(s[1]) * s[0][0] * s[0][1])
                rng.shuffle(same)
                n = min(most, max(4, pixels // (h * w)))
                some, sizes[h, w] = same[:n], same[n:]
                waiting -= len(some)
                yield tuple(torch.from_numpy(np.stack(a)) for a in zip(*some))


def mixed(pages, blocks, share: float, seed: int):
    rng = random.Random(seed)
    while True:
        yield next(blocks if rng.random() < share else pages)


def cut(a, y, x, height, width):
    out = np.zeros((*a.shape[:-2], height, width), a.dtype)
    part = a[..., y : y + height, x : x + width]
    out[..., : part.shape[-2], : part.shape[-1]] = part
    return np.ascontiguousarray(out)


def count_gaps(truth, found, counts):
    """The gaps between two pieces of text in a row that are as wide as those between columns, and
    how many of them the finder closes."""
    gaps = closed = 0
    for row, seen, known in zip(truth, found, counts):
        edges = np.flatnonzero(np.diff(np.pad(row.astype(np.int8), 1)))
        for end, start in zip(edges[1:-1:2], edges[2::2]):
            if GAP[0] <= start - end <= GAP[1] and known[end:start].all():
                gaps += 1
                closed += bool(seen[end:start].all())
    return gaps, closed


def count_tears(truth, found, counts):
    """The pieces of text in a row, and how many of them the finder tears into several."""
    pieces = torn = 0
    for row, seen, known in zip(truth, found, counts):
        edges = np.flatnonzero(np.diff(np.pad(row.astype(np.int8), 1)))
        for start, end in zip(edges[::2], edges[1::2]):
            if end - start >= 10 and known[start:end].all():
                on = np.flatnonzero(seen[start:end])
                pieces += 1
                torn += bool(len(on) and np.diff(on).max(initial=1) > GAP[0])
    return pieces, torn


def count_strays(truth, found, counts):
    """The pieces that the finder takes for text where there is none, such as the rules of a chart."""
    some, labels, boxes, _ = cv2.connectedComponentsWithStats(found.astype(np.uint8), connectivity=8)
    real = np.zeros(some, bool)
    real[np.unique(labels[truth | ~counts])] = True
    return int(((boxes[:, cv2.CC_STAT_WIDTH] >= 4) & ~real)[1:].sum())


def losses(maps, core, size, counts, image):
    """The score's loss, the overlap's, and the height's."""
    truth = core.float() / 255
    counts = counts.float()[:, None]
    # Bare cells close to text keep lines apart, so they weigh more than those of empty paper.
    near = F.max_pool2d(truth.amax(1, keepdim=True), (5, 5), 1, 2)
    # So do the spaces between a line's words, which hold its pieces together.
    bare = F.max_pool2d(image, (12, 4), 4, (4, 0)) < 0.3
    text = truth.amax(1, keepdim=True) > 0.5
    # And as much the space between two columns, or the finder takes one for the other.
    before = F.max_pool2d(F.pad(text.float(), (GAP[1], 0)), (1, GAP[1] + 1), 1) > 0
    after = F.max_pool2d(F.pad(text.float(), (0, GAP[1])), (1, GAP[1] + 1), 1) > 0
    between = before & after & ~text
    weight = counts * (0.25 + 1.5 * near) * (1 + 2 * (bare & text | between))
    score = F.binary_cross_entropy_with_logits(maps[:, :2], truth, reduction="none")
    score = (score * weight).sum() / weight.sum() / 2
    p = maps[:, :2].sigmoid() * counts
    overlap = 1 - 2 * (p * truth * counts).sum() / ((p * p).sum() + (truth * truth * counts).sum() + 1)
    inside = (truth.amax(1) > 0.5).float() * counts[:, 0]
    off = (maps[:, 2] - size).abs()
    height = (off * inside).sum() / (inside.sum() + 1)
    return score, overlap, height


class FinderTraining(Training):
    def batches(self):
        a = self.a
        made = crops([DATA / "pages" / d for d in a.data.split(",")], self.step + a.seed, a.batch, a.height, a.width)
        if a.blocks:
            small = block_batches([DATA / "blocks" / d for d in a.blocks.split(",")], self.step + a.seed, a.batch * a.height * a.width // 3)
            made = mixed(made, small, a.blocks_share, self.step + a.seed)
        return ahead(made)

    def loss(self, batch):
        image, core, size, counts = (t.to(self.device, non_blocking=True) for t in batch)
        x = image[:, None].float().div_(255)
        if random.random() < 0.3:  # faint and strong print
            x = x ** float(np.exp(random.uniform(-0.4, 0.4)))
        with self.precision():
            maps = self.net(x.contiguous(memory_format=torch.channels_last))
        score, overlap, height = losses(maps.float(), core, size, counts, x)
        return score + 0.5 * overlap + 0.5 * height, len(image)

    @torch.no_grad()
    def check(self):
        """On whole pages with unseen fonts: how well the core's cells and the heights fit."""
        found = {name: self.measure(map(load, self.some("pages", name))) for name in self.a.check}
        for name in self.a.check_blocks:
            found[f"blocks {name}"] = self.measure(b for path in self.some("blocks", name) for b in read_blocks(path))
        return found

    def some(self, kind, name):
        return sorted((DATA / kind / name).glob("*.npz"))[: self.a.check_pages]

    def measure(self, images):
        both = either = inside = off = 0.0
        gaps = closed = pieces = torn = strays = pages = 0
        for image, core, size, counts in images:
            x = torch.from_numpy(image)[None, None].to(self.device).float() / 255
            maps = self.net(x)[0].float().cpu().numpy()
            truth, found = core > 127, maps[:2] > 0
            truth, found = truth & (counts > 0), found & (counts > 0)
            both, either = both + (truth & found).sum(), either + (truth | found).sum()
            cells = truth.any(0)
            some, joined = count_gaps(cells, found.any(0), counts > 0)
            gaps, closed = gaps + some, closed + joined
            some, apart = count_tears(cells, found.any(0), counts > 0)
            pieces, torn = pieces + some, torn + apart
            strays, pages = strays + count_strays(cells, (maps[:2] > 0).any(0), counts > 0), pages + 1
            inside, off = inside + cells.sum(), off + np.abs(maps[2] - size)[cells].sum()
        # Plain numbers, because a checkpoint with NumPy's doesn't load again.
        return {"core_iou": round(float(100 * both / either), 3),
                "height_off_percent": round(float(100 * (2 ** (off / inside) - 1)), 3),
                "gaps_closed_percent": round(100 * closed / max(1, gaps), 1),
                "lines_torn_percent": round(100 * torn / max(1, pieces), 2),
                "strays_per_page": round(strays / max(1, pages), 2)}

    texts = {"model": "finder"}


def main():
    p = Training.arguments(models.FINDERS)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--height", type=int, default=640)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--check", nargs="*", default=["val"])
    p.add_argument("--check-pages", type=int, default=60)
    p.add_argument("--blocks", help="also learn from these small images")
    p.add_argument("--blocks-share", type=float, default=0.2, help="of the batches")
    p.add_argument("--check-blocks", nargs="*", default=[])
    p.set_defaults(data="train", steps=8000, rate=4e-3, every=1000)
    a = p.parse_args()
    FinderTraining(a, models.FINDERS[a.arch]()).run()


if __name__ == "__main__":
    main()
