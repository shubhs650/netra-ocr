# SPDX-License-Identifier: Apache-2.0
"""Writes formula readers of each size with random weights, in floats and in 8 bits, for bench/formula.rs.

    python bench/formula.py build/formula

Their END never wins, so that each reading takes as many steps as the benchmark asks for. 600 tokens
are about as many as the trained readers know.
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from netra.formulas import SIZES, FormulaNet, limits_of, load, pad_to, quantize  # noqa: E402

VOCABULARY = 600


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for arch in ("xs", "s", "m"):
        torch.manual_seed(0)
        vocabulary = ["<end>", "<start>", *[f"t{i}" for i in range(VOCABULARY - 2)]]
        net = FormulaNet(SIZES[arch], vocabulary, arch).eval()
        with torch.no_grad():
            net.bias[0] = -1e4
        net.export({"name": f"random {arch}"}).write(out / f"{arch}.ntr")
        net = load(out / f"{arch}.ntr")
        images = [(rng.random((48, 400)) ** 4).astype(np.float32) for _ in range(4)]
        x, sizes = pad_to(images)
        labels = torch.from_numpy(rng.integers(2, VOCABULARY, (4, 16)))
        batch = (torch.from_numpy(x), torch.from_numpy(sizes), labels, torch.full((4,), 15))
        quantize(net, limits_of(net, [batch]))
        net.export({"name": f"random {arch}, 8 bits"}).write(out / f"{arch}-8.ntr")
        print(arch, f"{sum(p.numel() for p in FormulaNet(SIZES[arch], vocabulary).parameters()) / 1e6:.2f} M weights")


if __name__ == "__main__":
    main()
