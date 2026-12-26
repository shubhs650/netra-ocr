# SPDX-License-Identifier: Apache-2.0
"""Trains the network that finds the regions of a page.

    python train/train_layout.py --run NAME --arch page-m --hours 6 --mix doclaynet-train=4 papers-train=4 arxiv-math=2

`--mix` names folders in DATA/regions, which make_layout_pages.py and others wrote, and how often to draw from each.
Folders that aren't there, or are empty, are left out.
"""

import math
import os
import sys
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
from netra import regions  # noqa: E402
from netra.graph import Net  # noqa: E402
from netra.layoutnets import IN_LINE, PAGE_NETWORKS, QUALITY, SIDES  # noqa: E402
from netra.longrun import LongRun  # noqa: E402
from netra.paths import DATA  # noqa: E402
from netra.picturebatches import PageWear, batches, shares_of, size_above  # noqa: E402

SMALLEST, LARGEST = 0.7, 1.15  # how much a page shrinks or grows in training


def example_of(path: Path, random: np.random.Generator) -> list[np.ndarray]:
    image, boxes, kinds, known = regions.load(path)
    h, w = image.shape
    tall = math.exp(random.uniform(math.log(SMALLEST), math.log(LARGEST)))
    wide = tall * math.exp(random.uniform(-0.08, 0.08))
    size = max(8, round(h * tall)), max(8, round(w * wide))
    image = cv2.resize(image, size[::-1], interpolation=cv2.INTER_AREA if tall < 1 else cv2.INTER_LINEAR)
    room = [size_above(v) for v in size]
    at = [int(random.integers(0, r - v + 1)) for r, v in zip(room, size)]
    page = np.zeros(room, np.uint8)
    page[at[0] : at[0] + size[0], at[1] : at[1] + size[1]] = image
    boxes = boxes * np.float32([size[1] / w, size[0] / h] * 2) + np.float32([at[1], at[0]] * 2)
    kind, box, weight, inline = regions.targets(boxes, kinds, *room)
    told = np.zeros(len(regions.KINDS), np.float32)
    told[known] = 1
    return [page, kind, box, weight, inline, told]


def source(shares: dict[str, float], seed: int):
    random = np.random.default_rng(seed)
    names = list(shares)
    parts = np.array([shares[name] for name in names]) / sum(shares.values())
    files = {name: sorted(e.path for e in os.scandir(DATA / "regions" / name) if e.name.endswith(".npz")) for name in names}
    orders = {name: [] for name in names}
    while True:
        name = names[random.choice(len(names), p=parts)]
        if not orders[name]:
            orders[name] = list(random.permutation(len(files[name])))
        yield example_of(Path(files[name][orders[name].pop()]), random)


LEAST_AMOUNT = 500  # a page's weight of cells with a region: 95% of the pages in DocLayNet have more


def losses(maps: torch.Tensor, kind, box, weight, inline, told) -> dict[str, torch.Tensor]:
    n, _, h, w = maps.shape
    kinds = regions.INLINE
    has = (kind >= 0).float()
    wanted = F.one_hot(kind.clamp_min(0).long(), kinds).permute(0, 3, 1, 2) * has[:, None]
    # A cell with a region is no other kind. Without one, only the kinds count that this source always tells.
    counts = torch.where(kind[:, None] >= 0, 1.0, told[:, :kinds, None, None]) * (kind != regions.DOUBTFUL)[:, None]
    scores = maps[:, :kinds]
    p = scores.sigmoid()
    # Cells that the network already gets right count little ("focal loss").
    focus = (wanted - p).abs().detach() ** 1.5
    each = F.binary_cross_entropy_with_logits(scores, wanted, reduction="none") * focus * counts
    # Half of the pages from arXiv have no region with a kind, so a small batch may have none at all.
    amount = (weight * has).sum().clamp_min(LEAST_AMOUNT * n)
    named = {"kinds": 4 * (each.sum(1) * weight).sum() / amount}
    y = (torch.arange(h, device=maps.device) + 0.5).view(1, h, 1)
    x = (torch.arange(w, device=maps.device) + 0.5).view(1, 1, w)
    left, top, right, bottom = (maps[:, SIDES : SIDES + 4].clamp(-14, 14) ** 2).unbind(1)
    true = box / regions.CELL
    # In a thin region a cell's middle can lie outside, and its distances are never below 0.
    tl, tt, tr, tb = (v.clamp_min(0.05) for v in (x - true[:, 0], y - true[:, 1], true[:, 2] - x, true[:, 3] - y))
    shared = (torch.minimum(left, tl) + torch.minimum(right, tr)) * (torch.minimum(top, tt) + torch.minimum(bottom, tb))
    both = (left + right) * (top + bottom) + (tl + tr) * (tt + tb) - shared
    hull = (torch.maximum(left, tl) + torch.maximum(right, tr)) * (torch.maximum(top, tt) + torch.maximum(bottom, tb))
    iou = shared / both.clamp_min(1e-4)
    apart = (hull - both) / hull.clamp_min(1e-4)
    named["boxes"] = ((1 - iou + apart) * weight * has).sum() / amount
    good = F.binary_cross_entropy_with_logits(maps[:, QUALITY], iou.detach().clamp(0, 1), reduction="none")
    named["quality"] = (good * weight * has).sum() / amount
    lines = F.binary_cross_entropy_with_logits(maps[:, IN_LINE:], (inline == 1).float(), reduction="none")
    tells = told[:, regions.INLINE, None, None, None]
    named["inline"] = (lines * tells * (inline != regions.UNCLEAR)).sum() / (2 * h * w * tells.sum()).clamp_min(1)
    return named


WEIGHTS = {"kinds": 1.0, "quality": 0.5, "inline": 10.0}  # --boxes has the other one


def measure(look, names: list[str], count: int) -> dict:
    """How well `look`, which gives the maps for an image, finds the regions of the first `count` pages of each folder."""
    result = {}
    for name in shares_of(names, DATA / "regions"):
        pages, right = [], np.zeros((regions.INLINE, 2))
        hits = found = true = told = 0  # half cells with a formula inside a line, and pages that tell of them
        for path in sorted((DATA / "regions" / name).glob("*.npz"))[:count]:
            image, boxes, kinds, known = regions.load(path)
            image = regions.padded(image)
            maps = look(image)
            pages.append((regions.detect(maps), boxes, kinds))
            # The kind of a region whose place is known: what most of its cells say.
            cells, corner, _, inline = regions.targets(boxes, kinds, *image.shape)
            scores = regions.sigmoid(maps[: regions.INLINE])
            for box, kind in zip(boxes, kinds):
                mine = (cells == kind) & (corner == box[:, None, None]).all(0)
                if 0 <= kind < regions.INLINE and mine.any():
                    right[kind] += scores[:, mine].mean(1).argmax() == kind, 1
            if regions.INLINE in known:
                seen, there = (maps[IN_LINE:] > 0) & (inline != regions.UNCLEAR), inline == 1
                hits, found = hits + int((seen & there).sum()), found + int(seen.sum())
                true, told = true + int(there.sum()), told + 1
        precision = regions.average_precision(pages)
        result[f"{name} mAP"] = round(float(np.mean(list(precision.values()))), 2)
        result[f"{name} kinds"] = round(float(np.mean([100 * a / b for a, b in right if b])), 2)
        if true:
            result[f"{name} inline F1"] = round(200 * hits / (found + true), 2)
        elif told:
            result[f"{name} inline by mistake"] = round(found / told, 2)  # half cells on a page that has none
        result[f"{name} each"] = {k: round(v, 1) for k, v in precision.items()}
    result["score"] = 100 - float(np.mean([v for k, v in result.items() if k.endswith(("mAP", "F1"))]))
    return result


class LayoutRun(LongRun):
    def __init__(self, a):
        torch.manual_seed(a.seed)
        graph = PAGE_NETWORKS[a.arch]()
        net = Net(graph)
        with torch.no_grad():  # most cells have no region of a given kind, and a side is some cells away
            last = net.convs[str(len(graph.nodes) - 1)]
            last.bias[:SIDES] = -3.0
            last.bias[SIDES:QUALITY] = 2.5
            last.bias[IN_LINE:] = -3.0
        super().__init__(a, net)
        torch.backends.cudnn.benchmark = False  # pages come in a hundred sizes, and each would be tried out
        self.wear = PageWear(self.device, a.seed)

    def batches(self):
        shares = shares_of(self.a.mix, DATA / "regions")
        return batches(partial(source, shares), self.a.pixels, self.a.seed * 1000 + self.step, self.a.loaders)

    def loss(self, batch):
        images, *rest = (x.to(self.device, non_blocking=True) for x in batch)
        n = len(images)
        x = images[:, None].float().div_(255)
        level = torch.rand(n, device=self.device) ** 1.5 * self.a.wear * (torch.rand(n, device=self.device) > 0.33)
        x = self.wear(x, level, torch.full((n,), x.shape[3], device=self.device))
        with self.precision():
            maps = self.net(x.contiguous(memory_format=torch.channels_last))
        named = losses(maps.float(), *rest)
        weights = WEIGHTS | {"boxes": self.a.boxes}
        return sum(weights[k] * v for k, v in named.items()), n, named

    def check(self) -> dict:
        return measure(self.look, self.a.check, self.a.check_count)

    def export(self):
        texts = {"model": "regions", "kinds": " ".join(regions.KINDS), "arch": self.a.arch, "steps": str(self.step)}
        self.net.export(texts).write(self.folder / "regions.ntr")


def main():
    p = LongRun.arguments(hours=6, rate=2e-3)
    p.add_argument("--arch", default="page-m", choices=list(PAGE_NETWORKS))
    p.add_argument("--mix", nargs="+", required=True, metavar="NAME=SHARE")
    p.add_argument("--check", nargs="+", default=["doclaynet-val"], help="folders to measure on")
    p.add_argument("--check-count", type=int, default=400, help="of each folder")
    p.add_argument("--pixels", type=int, default=8_000_000, help="of a batch")
    p.add_argument("--wear", type=float, default=0.8, help="the most damage, up to 1")
    p.add_argument("--boxes", type=float, default=1.0, help="how much the places of regions count against their kinds")
    p.add_argument("--loaders", type=int, default=4, help="processes that make batches")
    LayoutRun(p.parse_args()).run()


if __name__ == "__main__":
    main()
