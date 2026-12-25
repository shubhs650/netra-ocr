# SPDX-License-Identifier: Apache-2.0
"""Writes small formula readers with random weights, random pictures, and what PyTorch reads in them.

    python tests/make_formula.py tests/fixtures/formula

tests/formula.rs reads the same pictures with the engine and compares the tokens and the scores of every
step. Run this again only when the reader or its file changes.
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from netra.formulas import START, FormulaNet, Size, pad_to  # noqa: E402

TINY = Size(32, 4, 2, 64, (8, 16, 16, 32), (0, 1, 1, 1), rows=8, columns=16, longest=48)
STEPS = 24
SIZES = ((40, 150), (23, 61), (90, 200))


def scores_of(net, image: np.ndarray, steps: int) -> tuple[list[int], np.ndarray]:
    """Greedy reading of one picture, with the scores of each step, as the engine reads it."""
    x, sizes = pad_to([image])
    x = torch.from_numpy(x).float()
    sizes = torch.from_numpy(sizes)
    with torch.no_grad():
        memory, empty = net.memory(x, sizes)
        keys = net.keys(memory)
        given, out, all_scores = torch.tensor([[START]]), [], []
        for _ in range(steps):
            scores = net.decode(given, keys, empty)[0, -1]
            all_scores.append(scores.numpy())
            best = int(scores.argmax())
            # Two scores this close could swap between two programs that add in another order.
            top = scores.topk(2).values
            if float(top[0] - top[1]) < 1e-3 * float(scores.abs().max()):
                raise ValueError("too close")
            if best == 0:
                break
            out.append(best)
            given = torch.cat([given, torch.tensor([[best]])], 1)
    return out, np.stack(all_scores)


def make(seed: int, end_bias: float):
    torch.manual_seed(seed)
    vocabulary = ["<end>", "<start>", *[f"t{i}" for i in range(47)]]
    net = FormulaNet(TINY, vocabulary, "tiny")
    with torch.no_grad():
        for p in net.parameters():
            if p.ndim >= 1:
                p.add_(torch.randn_like(p) * 0.05)
        net.bias[0] = end_bias
    # A few steps in training mode give the encoder's norms statistics, and then they are folded.
    net.train()
    for _ in range(3):
        net.encoder(torch.rand(4, 1, 48, 160))
    net.eval()
    rng = np.random.default_rng(seed)
    images = [(rng.random(size) ** 3).astype(np.float32) for size in SIZES]
    results = [scores_of(net, image, STEPS) for image in images]
    return net, images, results


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, end_bias in (("long", -8.0), ("ends", 1.5)):
        for seed in range(100):
            try:
                net, images, results = make(seed, end_bias)
                break
            except ValueError:
                continue
        file = net.export({"name": name})
        for i, (image, (tokens, scores)) in enumerate(zip(images, results)):
            file.tensors[f"test.input{i}"] = image
            file.tensors[f"test.tokens{i}"] = np.array(tokens + [0], np.float32)
            file.tensors[f"test.scores{i}"] = scores
        file.write(out / f"{name}.ntr")
        print(name, [len(t) for t, _ in results])


if __name__ == "__main__":
    main()
