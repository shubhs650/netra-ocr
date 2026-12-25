# SPDX-License-Identifier: Apache-2.0
"""The draft line finder and line reader. Milestone M2 trains and improves them.

    python -m netra.models build/      writes both with random weights, to measure their speed
"""

import sys
from pathlib import Path

import torch

from .graph import Graph, Net


def separable(g, x, cout, kernel, stride=1, act="relu"):
    return g.conv(g.depthwise(x, kernel, stride, act=act), cout, act=act)


def residual(g, x, kernel, act="relu"):
    return g.add(x, separable(g, x, g.channels[x], kernel, act=act))


def finder(outputs: int = 3) -> Graph:
    """Reads a page at about 100 dpi and gives maps at a quarter of its size."""
    g = Graph()
    x = g.conv(0, 16, 3, stride=2, act="relu")
    s4 = residual(g, separable(g, x, 32, 3, stride=2), 3)
    s8 = residual(g, separable(g, s4, 64, 3, stride=2), 3)
    s8 = residual(g, s8, 3)
    s16 = residual(g, separable(g, s8, 96, 3, stride=2), 5)
    s16 = residual(g, s16, 5)
    # The coarse maps go back up, and each adds what the finer one knows.
    x = g.add(g.upsample(g.conv(s16, 48), 2), g.conv(s8, 48), act="relu")
    x = separable(g, x, 32, 3)
    x = g.add(g.upsample(x, 2), g.conv(s4, 32), act="relu")
    x = separable(g, x, 32, 3)
    g.conv(x, outputs)
    return g


def reader(classes: int, width: int = 256, depth: int = 5, steps: int = 1) -> Graph:
    """Reads a line of 32 px and gives a column of scores for every 4 px."""
    g = Graph()
    x = g.conv(0, 24, 3, stride=2, act="relu")
    x = separable(g, x, 48, 3, stride=2)
    x = separable(g, x, 64, 3, stride=(2, 1))
    skip = g.conv(x, 128, (4, 1), pad=(0, 0), act="relu")
    x = separable(g, skip, width, (1, 5), stride=(1, 2))
    for _ in range(depth):
        x = residual(g, x, (1, 7))
    x = g.add(g.upsample(g.conv(x, 128), (1, 2)), skip, act="relu")
    x = residual(g, x, (1, 5))
    g.conv(x, steps * classes)
    return g



def tall_reader(classes: int, width: int = 256, kernels=(7, 11, 15, 11), steps: int = 1) -> Graph:
    """As many multiply-adds as `reader`, but with more of them while the line still has height,
    and with a longer reach along the line. It can give several columns of scores for every 4 px."""
    g = Graph()
    x = g.conv(0, 24, 3, stride=2, act="relu")
    x = residual(g, separable(g, x, 48, 3, stride=2), 3)
    x = residual(g, separable(g, x, 64, 3, stride=(2, 1)), 3)
    skip = g.conv(x, 128, (4, 1), pad=(0, 0), act="relu")
    x = separable(g, skip, width, (1, 5), stride=(1, 2))
    for k in kernels:
        x = residual(g, x, (1, k))
    x = g.add(g.upsample(g.conv(x, 128), (1, 2)), skip, act="relu")
    x = residual(g, x, (1, 5))
    g.conv(x, steps * classes)
    return g


def large_reader(classes: int, width: int = 256, kernels=(7, 11, 15, 11), steps: int = 1) -> Graph:
    """The tall reader with about twice the multiply-adds. Most of what it adds is where the line
    still has height."""
    g = Graph()
    x = g.conv(0, 32, 3, stride=2, act="relu")
    x = separable(g, x, 64, 3, stride=2)
    for _ in range(2):
        x = residual(g, x, 3)
    x = separable(g, x, 128, 3, stride=(2, 1))
    for _ in range(3):
        x = residual(g, x, 3)
    skip = g.conv(x, 160, (4, 1), pad=(0, 0), act="relu")
    x = separable(g, skip, width, (1, 5), stride=(1, 2))
    for k in kernels:
        x = residual(g, x, (1, k))
    x = g.add(g.upsample(g.conv(x, 160), (1, 2)), skip, act="relu")
    x = residual(g, x, (1, 5))
    g.conv(x, steps * classes)
    return g


# The designs that were tried, by name. docs/MODELS.md has what each one reached.
READERS = {
    "base": reader,
    "tall": tall_reader,
    "large": large_reader,
}
FINDERS = {
    "base": finder,
}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    for name, graph in {"finder": finder(), "reader": reader(128)}.items():
        net = Net(graph).eval()
        path = out / f"draft-{name}.ntr"
        net.export({"model": name, "trained": "no"}).write(path)
        print(f"{path}: {net.parameters_count() / 1e6:.3f} M parameters")


if __name__ == "__main__":
    main()
