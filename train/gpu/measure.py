# SPDX-License-Identifier: Apache-2.0
"""How many lines a second each reader trains with on this machine, and how much of the GPU's memory it takes.

    python train/gpu/measure.py [--columns 400000] [--seconds 20]

The plan's hours rest on guesses, and this takes three minutes to check them.
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_broad  # noqa: E402
from netra.charset import BROAD  # noqa: E402

WIDTHS = (256, 512, 1024)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--columns", type=int, default=400_000)
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--readers", nargs="+", default=["tall", "broad-s", "broad-m", "broad-l"])
    own = p.parse_args()
    for arch in own.readers:
        sys.argv = ["", "--run", f"speed-{arch}", "--arch", arch, "--mix", "none=1", "--columns", str(own.columns)]
        options = train_broad.arguments().parse_args()
        options.check, options.watch = [], []  # this runs before the lines to check with are there
        reader = train_broad.BroadReader(options)
        reader.worn = torch.tensor([0.8], device=reader.device)
        reader.parts.train()
        is_gpu = reader.device.type == "cuda"
        if is_gpu:
            torch.cuda.reset_peak_memory_stats()
        batches = []
        for width in WIDTHS:
            n = max(8, own.columns // width)
            letters = width // 12
            images = torch.randint(0, 255, (n, 1, 32, width), dtype=torch.uint8)
            labels = torch.randint(1, len(BROAD), (n * letters,))
            batches.append((images, torch.full((n,), width), labels, torch.full((n,), letters), torch.zeros(n, dtype=torch.long)))
        lines, start = 0, None
        for step in range(100_000):
            if step == 6:  # the first ones find the fastest way for each size
                if is_gpu:
                    torch.cuda.synchronize()
                lines, start = 0, time.time()
            loss, n, _ = reader.loss(batches[step % len(batches)])
            reader.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            reader.optimizer.step()
            lines += n * WIDTHS[step % len(batches)] / 512
            if start and time.time() - start > own.seconds and step % 3 == 2:
                break
        if is_gpu:
            torch.cuda.synchronize()
        memory = torch.cuda.max_memory_allocated() / 1e9 if is_gpu else 0
        print(f"{arch}: {lines / (time.time() - start):,.0f} lines of 512 px a second, {memory:.1f} GB", flush=True)
        del reader, loss


if __name__ == "__main__":
    main()
