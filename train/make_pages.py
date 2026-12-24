# SPDX-License-Identifier: Apache-2.0
"""Makes pages: to train the finder with, or as images to look at and to test with.

    python train/make_pages.py --name train --pages 6000 --workers 4        for train_finder.py
    python train/make_pages.py --name test --split test --images --pages 50   PNG and JSON files
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from netra.paths import DATA  # noqa: E402

_maker = {}


def finder_scale(page, rng) -> float:
    """About what `pipeline.finder_scale` finds: small print is enlarged, and large print reduced.
    Here it comes from the true heights, and is as far off as an estimate may be. A fifth of the
    pages are further off, as when an image has too few lines for an estimate."""
    from netra.pipeline import BEST_HEIGHT, GOOD_HEIGHTS, MOST_COARSE, MOST_FINE

    times = 1.0
    if page.lines:
        heights = np.array([line.height for line in page.lines]) / 2  # at 100 dpi
        usual, least = np.median(heights), np.percentile(heights, 5)
        if usual < GOOD_HEIGHTS[0]:
            times = min(BEST_HEIGHT / usual, MOST_FINE)
        elif least > GOOD_HEIGHTS[1]:
            times = max(BEST_HEIGHT / least, MOST_COARSE)
    if rng.random() < 0.2:
        times *= rng.uniform(0.5, 0.8) if rng.random() < 0.7 else rng.uniform(1.25, 1.7)
    return 2 / (times * rng.uniform(0.8, 1.25))


def save(path: Path, page, rng):
    """What the finder sees of a page, and what it should give for it."""
    from netra.fastpage import FastPage
    from netra.targets import targets

    image, frame = FastPage(page.grey).finder_input(scale=finder_scale(page, rng))
    core, size, counts = targets(image.shape, frame, page.lines, page.ignore)
    part = path.with_suffix(".part")
    with open(part, "wb") as f:
        np.savez_compressed(f, image=np.round(image * 255).astype(np.uint8), core=core,
                            size=size.astype(np.float16), counts=counts)
    part.rename(path)


def one(job):
    import cv2

    from netra.pagegen import PageMaker

    cv2.setNumThreads(1)
    out, name, split, i, level, skew, kind, images, blocks, letters = job
    if split not in _maker:
        _maker[split] = PageMaker(split, 0)
    maker = _maker[split]
    maker.rng.seed(f"{name} {i}")
    page = maker.make(level, skew, kind)
    if images:
        cv2.imwrite(str(out / f"{i:05d}.png"), page.grey)
        lines = [{"text": t, **asdict(line)} for t, line in zip(page.texts, page.lines)]
        (out / f"{i:05d}.json").write_text(json.dumps({"dpi": 200, "lines": lines}, ensure_ascii=False))
        return i
    if blocks:
        from netra.blocks import save as save_blocks

        save_blocks(out / f"{i:05d}.npz", page, maker.rng, blocks, letters)
    else:
        save(out / f"{i:05d}.npz", page, maker.rng)
    return i


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--pages", type=int, default=100)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--level", type=float, default=None, help="damage, from 0 to 1; mixed if left out")
    p.add_argument("--skew", type=float, default=None, help="degrees; mixed if left out")
    p.add_argument("--kind", help="one of PageMaker.MIXES, such as plain; mixed if left out")
    p.add_argument("--images", action="store_true")
    p.add_argument("--blocks", type=int, default=0, help="so many small parts of each page alone, in DATA/blocks")
    p.add_argument("--letters", action="store_true", help="the small parts are single letters")
    a = p.parse_args()
    out = DATA / ("page-images" if a.images else "blocks" if a.blocks else "pages") / a.name
    out.mkdir(parents=True, exist_ok=True)
    suffix = ".json" if a.images else ".npz"
    jobs = [(out, a.name, a.split, i, a.level, a.skew, a.kind, a.images, a.blocks, a.letters) for i in range(a.first, a.first + a.pages)
            if not (out / f"{i:05d}{suffix}").exists()]
    start = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for n, _ in enumerate(pool.map(one, jobs, chunksize=4), 1):
            if n % 100 == 0 or n == len(jobs):
                print(f"{n} of {len(jobs)} pages, {n / (time.time() - start):.1f} a second", flush=True)


if __name__ == "__main__":
    main()
