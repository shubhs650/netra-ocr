# SPDX-License-Identifier: Apache-2.0
"""Turns both trained models into 8-bit ones, which are smaller and faster.

    python train/quantize.py --finder FLOATS.ntr --reader FLOATS.ntr --out models

It reads new pages of the training split with the float models, to see how large the numbers in
each layer get. No test page is used. `netra/quant.py` says what 8 bits means here.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# The few pixels above this share are cut off. It keeps the steps between numbers small.
SHARE = 0.9999
# In smaller layers, going to 8 bits and back takes as long as the kernel saves.
LEAST_INPUTS, LEAST_OUTPUTS = 32, 9
_state = {}


def limits_of(job) -> list[dict]:
    """The largest inputs of the finder's and of the reader's layers, on one page."""
    import cv2
    import torch

    from netra.pagegen import PageMaker
    from netra.pipeline import Models
    from netra.quant import candidates, watch

    finder, reader, i = job
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if not _state:
        _state.update(models=Models(finder, reader), maker=PageMaker("train", 0))
    models, maker = _state["models"], _state["maker"]
    maker.rng.seed(f"quantize {i}")
    layers = [candidates(net, LEAST_INPUTS, LEAST_OUTPUTS) for net in (models.finder, models.reader)]
    with watch(models.finder, layers[0], SHARE) as first, watch(models.reader, layers[1], SHARE) as second:
        models.read(maker.make().grey)
    return [first, second]


def main():
    from netra.pipeline import load
    from netra.quant import quantize

    p = argparse.ArgumentParser()
    p.add_argument("--finder", required=True)
    p.add_argument("--reader", required=True)
    p.add_argument("--out", type=Path, default=Path("models"))
    p.add_argument("--pages", type=int, default=48)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    start = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        pages = list(pool.map(limits_of, [(a.finder, a.reader, i) for i in range(a.pages)]))
    a.out.mkdir(parents=True, exist_ok=True)
    for k, (name, path) in enumerate((("finder", a.finder), ("reader", a.reader))):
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
