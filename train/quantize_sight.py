# SPDX-License-Identifier: Apache-2.0
"""Turns the trained page network or table network into one of 8 bits, and says what that costs.

    python train/quantize_sight.py RUN/regions.ntr --learn doclaynet-train papers-train --check doclaynet-val --out models/regions.ntr
    python train/quantize_sight.py RUN/grid.ntr --learn pubtables-train fintabnet-train --check pubtables-val --out models/grid.ntr

It runs the network on some examples of the folders that it learned from, to see how large the numbers in each layer
get. `netra/quant.py` says what 8 bits means here. Then it measures both on the first examples of the folders to check.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import train_grid  # noqa: E402
import train_layout  # noqa: E402
from netra.paths import DATA  # noqa: E402
from netra.pipeline import load  # noqa: E402
from netra.quant import candidates, quantize, watch  # noqa: E402
from quantize import LEAST_INPUTS, LEAST_OUTPUTS, SHARE  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="with numbers of 32 bits")
    p.add_argument("--learn", nargs="+", required=True, help="folders of the training")
    p.add_argument("--check", nargs="+", required=True, help="folders to measure on")
    p.add_argument("--examples", type=int, default=200, help="to look at the layers with")
    p.add_argument("--check-count", type=int, default=200, help="of each folder")
    p.add_argument("--height", type=float, default=12.0, help="of a table's lines in the checks, in pixels")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    net, texts = load(a.model)
    is_grid = texts["model"] == "grid"
    own, kind = (train_grid, "grids") if is_grid else (train_layout, "regions")

    @torch.no_grad()
    def look(image: np.ndarray) -> np.ndarray:
        return net(torch.from_numpy(image[None, None].astype(np.float32) / 255))[0].numpy()

    def measure() -> dict:
        return own.measure(look, a.check, a.check_count, *([a.height] if is_grid else []))

    before = measure()
    layers = candidates(net, LEAST_INPUTS, LEAST_OUTPUTS)
    examples = own.source(own.shares_of(a.learn, DATA / kind), seed=1)
    with watch(net, layers, SHARE) as limits:
        for image, *_ in itertools.islice(examples, a.examples):
            look(image)
    quantize(net, limits)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    net.export(texts).write(a.out)
    after = measure()
    print(f"{len(limits)} layers in 8 bits, {a.out.stat().st_size:,} bytes")
    for name in before:
        print(f"{name}: {json.dumps(before[name])} -> {json.dumps(after[name])}")


if __name__ == "__main__":
    main()
