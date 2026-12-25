# SPDX-License-Identifier: Apache-2.0
"""Turns the trained models into 8-bit ones, which are smaller and faster.

    python train/quantize.py --finder FLOATS.ntr --reader FLOATS.ntr --careful FLOATS.ntr --out models

It reads new pages of the training split with the float models, to see how large the numbers in
each layer get. No test page is used. `netra/quant.py` says what 8 bits means here.

    python train/quantize.py --lines latin latin-pdf real --reader .. --careful .. --out models/latin

The readers of other languages read lines of these folders in DATA/lines instead.
"""

import argparse
import contextlib
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from netra.paths import DATA  # noqa: E402

# The few pixels above this share are cut off. It keeps the steps between numbers small.
SHARE = 0.9999
# In smaller layers, going to 8 bits and back takes as long as the kernel saves.
LEAST_INPUTS, LEAST_OUTPUTS = 32, 9
LINES = 60  # of a shard
_state = {}


def limits_of(job) -> list[dict]:
    """The largest inputs of each model's layers, on one page."""
    import cv2
    import torch

    from netra.pagegen import PageMaker
    from netra.pipeline import Models, load
    from netra.quant import candidates, watch

    paths, i = job
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if not _state:
        models = Models(paths["finder"], paths["reader"], wanted="en")
        models.english.careful = load(paths["careful"])[0] if "careful" in paths else None
        _state.update(models=models, maker=PageMaker("train", 0))
    models, maker = _state["models"], _state["maker"]
    maker.rng.seed(f"quantize {i}")
    with contextlib.ExitStack() as stack:
        found = []
        for name in paths:
            net = models.finder if name == "finder" else getattr(models.english, name)
            layers = candidates(net, LEAST_INPUTS, LEAST_OUTPUTS)
            found.append(stack.enter_context(watch(net, layers, SHARE)))
        models.read(maker.make().grey)
    return found


def limits_of_lines(job) -> list[dict]:
    """The same on some lines of one shard."""
    import numpy as np
    import torch

    from make_lines import read
    from netra.data import lower
    from netra.pipeline import load, run
    from netra.quant import candidates, watch

    paths, i, folders = job
    torch.set_num_threads(1)
    if not _state:
        _state.update({name: load(path) for name, path in paths.items()})
    rng = random.Random(f"quantize {i}")
    folder = folders[i % len(folders)]
    lines = read(rng.choice(sorted((DATA / "lines" / folder).glob("*.npz"))))
    lines = rng.sample(lines, min(LINES, len(lines)))
    with contextlib.ExitStack() as stack:
        found = []
        for net, _ in _state.values():
            layers = candidates(net, LEAST_INPUTS, LEAST_OUTPUTS)
            found.append(stack.enter_context(watch(net, layers, SHARE)))
        for net, texts in _state.values():
            rise = 0 if folder.startswith("latin") else int(texts.get("rise", 0))
            for pixels, _ in lower(lines, rise):
                run(net, pixels.astype(np.float32) / 255)
    return found


def main():
    from netra.pipeline import load
    from netra.quant import quantize

    p = argparse.ArgumentParser()
    p.add_argument("--finder")
    p.add_argument("--reader", required=True)
    p.add_argument("--careful", help="the larger reader for doubtful lines")
    p.add_argument("--out", type=Path, default=Path("models"))
    p.add_argument("--pages", type=int, default=48)
    p.add_argument("--lines", nargs="*", help="folders with lines to read in place of pages")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    paths = {"finder": a.finder, "reader": a.reader, "careful": a.careful}
    paths = {name: path for name, path in paths.items() if path}
    start = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        if a.lines:
            pages = list(pool.map(limits_of_lines, [(paths, i, a.lines) for i in range(a.pages)]))
        else:
            pages = list(pool.map(limits_of, [(paths, i) for i in range(a.pages)]))
    a.out.mkdir(parents=True, exist_ok=True)
    for k, (name, path) in enumerate(paths.items()):
        net, texts = load(path)
        limits = {}
        for page in pages:
            for i, x in page[k].items():
                limits[i] = x.maximum(limits[i]) if i in limits else x
        if not limits:
            raise SystemExit(f"{path} has no layer to turn into 8 bits. Is it an 8-bit model already?")
        quantize(net, limits)
        net.export(texts).write(a.out / f"{name}.ntr")
        size = (a.out / f"{name}.ntr").stat().st_size
        print(f"{name}: {len(limits)} layers in 8 bits, {size:,} bytes")
    print(f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
