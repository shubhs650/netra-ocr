# SPDX-License-Identifier: Apache-2.0
"""Makes training lines and keeps them in DATA/lines, for the reader.

    python train/make_lines.py --workers 4 --shards 200 [--name train] [--split train]

Each shard is a file with 4,096 lines. A shard's name decides what is in it, so a run that was
stopped goes on where it was, and several machines can make different shards with --first.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from netra.languages import RISE  # noqa: E402
from netra.paths import DATA  # noqa: E402

SHARD = 4096
_maker = {}


def write(path: Path, lines, small: bool = False):
    """Lines side by side in one image, with their widths, and the texts under each other. A `small` file
    takes a quarter of the space and longer to write."""
    images, texts = zip(*lines)
    part = path.with_suffix(".part")
    with open(part, "wb") as f:
        (np.savez_compressed if small else np.savez)(f, pixels=np.hstack(images), widths=np.array([i.shape[1] for i in images], np.int32),
                 texts=np.frombuffer("\n".join(texts).encode(), np.uint8))
    part.rename(path)


def read(path: Path):
    with np.load(path) as f:
        pixels, widths = f["pixels"], f["widths"]
        texts = f["texts"].tobytes().decode().split("\n")
    ends = np.cumsum(widths)
    return [(pixels[:, e - w : e], t) for e, w, t in zip(ends, widths, texts)]


def shard(job):
    import cv2

    from netra.render import LineMaker

    cv2.setNumThreads(1)

    path, split, seed, level, short, languages = job
    if split not in _maker:
        if languages == "broad":
            from netra.broadtext import BroadText

            _maker[split] = LineMaker(split, 0, text=BroadText)
            _maker[split].rise = RISE
        elif isinstance(languages, str):
            from netra.hinditext import HindiLines

            _maker[split] = HindiLines(split, 0, languages)
        elif languages is None:
            _maker[split] = LineMaker(split, 0)
        else:
            from netra.languagetext import LanguageText

            _maker[split] = LineMaker(split, 0, text=lambda split, rng: LanguageText(split, rng, tuple(languages)))
            _maker[split].rise = RISE
    maker = _maker[split]
    maker.rng.seed(seed)
    maker.short = short
    write(path, [maker.make(level) for _ in range(SHARD)], small=languages == "broad")  # these travel to another machine
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--shards", type=int, default=100)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--name", default="train")
    p.add_argument("--split", default="train")
    p.add_argument("--level", type=float, default=None)
    p.add_argument("--short", type=float, default=0.0, help="the share of lines with only a number or the like")
    p.add_argument("--languages", nargs="*", help="lines for the reader of all languages, in these or in all")
    p.add_argument("--broad", action="store_true", help="lines for the larger readers, in all languages and with formulas")
    p.add_argument("--hindi", action="store_true", help="lines for the reader of Hindi")
    p.add_argument("--marathi", action="store_true", help="lines in Marathi for the same reader")
    a = p.parse_args()
    out = DATA / "lines" / a.name
    out.mkdir(parents=True, exist_ok=True)
    kind = "broad" if a.broad else "hi" if a.hindi else "mr" if a.marathi else a.languages
    jobs = [(out / f"{i:05d}.npz", a.split, f"{a.name} {i}", a.level, a.short, kind) for i in range(a.first, a.first + a.shards)]
    jobs = [j for j in jobs if not j[0].exists()]
    start = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for i, path in enumerate(pool.map(shard, jobs), 1):
            rate = i * SHARD / (time.time() - start)
            print(f"{path.name}: {i} of {len(jobs)}, {rate:.0f} lines/s", flush=True)


if __name__ == "__main__":
    main()
