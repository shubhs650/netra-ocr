# SPDX-License-Identifier: Apache-2.0
"""The networks that find a page's regions, and the rows and columns of a table.

    python -m netra.layoutnets build/      writes all sizes with random weights, to measure their speed

docs/LAYOUT.md says what goes in and what comes out.
"""

import sys
from pathlib import Path

import torch

from .graph import Graph, Net
from .models import bottleneck, residual, separable
from .regions import INLINE

# What the page network gives for each cell of 8 px: a score for each kind but `inline`, then how far the
# region's left, top, right and bottom are, as roots of numbers of cells, how good that box is, and the
# scores of `inline` for the cell's left and right half.
SIDES = INLINE
QUALITY = SIDES + 4
IN_LINE = QUALITY + 1
PAGE_MAPS = IN_LINE + 2

# What the table network gives for each cell of 4 px. The bands between two rows have a score for the upper
# and the lower half of the cell, and those between two columns for the left and the right half. A band
# runs through the whole table, but a border stops where a cell reaches over it.
GRID_MAPS = 10
ROW_BAND, COLUMN_BAND, ROW_BORDER, COLUMN_BORDER, INSIDE, HEAD = 0, 2, 4, 6, 8, 9


def crossed(g: Graph, x: int) -> int:
    """Adds to each pixel what its whole row and its whole column look like."""
    c = g.channels[x]
    both = g.concat(g.mean_across(x), g.mean_down(x))
    return g.add(x, g.conv(both, c, act="relu"))


def page_network(stem=24, widths=(48, 96, 192, 256), depths=(1, 2, 3, 3), wider=2, neck=80, ends=1) -> Graph:
    """Reads a page at 100 dpi, and gives PAGE_MAPS maps at an eighth of its size."""
    g = Graph()
    x = g.conv(0, stem, 3, stride=2, act="relu")
    x = separable(g, x, widths[0], 3, stride=2)
    for _ in range(depths[0]):
        x = residual(g, x, 3)
    kept = []
    for width, depth, kernel in zip(widths[1:], depths[1:], (5, 5, 7)):
        x = separable(g, x, width, 3, stride=2)
        for _ in range(depth):
            x = bottleneck(g, x, kernel, wider)
        kept.append(x)
    # The coarse maps, which see the whole page, go back up to where a line of text is a cell high.
    x = g.conv(crossed(g, kept[2]), neck, act="relu")
    for finer in (kept[1], kept[0]):
        x = g.add(g.upsample(x, 2), g.conv(finer, neck), act="relu")
        x = residual(g, x, 5)
    for _ in range(ends):
        x = bottleneck(g, x, 5, wider)
    x = g.depthwise(x, 5, act="relu")
    g.conv(g.conv(x, 2 * neck, act="relu"), PAGE_MAPS)
    return g


def grid_network(stem=24, widths=(48, 96, 160), depths=(1, 2, 4), wider=2, neck=64) -> Graph:
    """Reads a table whose lines are about 14 px high, and gives GRID_MAPS maps at a quarter of its size."""
    g = Graph()
    x = g.conv(0, stem, 3, stride=2, act="relu")
    x = separable(g, x, widths[0], 3, stride=2)
    for _ in range(depths[0]):
        x = residual(g, x, 3)
    s4 = x
    x = separable(g, x, widths[1], 3, stride=2)
    for _ in range(depths[1]):
        x = bottleneck(g, x, 5, wider)
    s8 = x
    x = separable(g, x, widths[2], 3, stride=2)
    for _ in range(depths[2]):
        # Along the rows, down the columns, and then what whole rows and columns have in common.
        x = bottleneck(g, x, (1, 11), wider)
        x = bottleneck(g, x, (11, 1), wider)
        x = crossed(g, g.depthwise(x, 3, act="relu"))
    x = g.add(g.upsample(g.conv(x, widths[1]), 2), g.conv(s8, widths[1]), act="relu")
    x = crossed(g, residual(g, x, 5))
    x = g.add(g.upsample(g.conv(x, neck), 2), g.conv(s4, neck), act="relu")
    x = crossed(g, residual(g, x, 3))
    x = residual(g, x, 3)
    g.conv(x, GRID_MAPS)
    return g


PAGE_NETWORKS = {
    "page-s": lambda: page_network(stem=16, widths=(32, 64, 128, 192), depths=(1, 1, 2, 2), neck=64, ends=1),
    "page-m": page_network,
    "page-l": lambda: page_network(stem=32, widths=(64, 128, 256, 384), depths=(1, 3, 5, 4), neck=128, ends=3),
}
GRID_NETWORKS = {
    "grid-s": lambda: grid_network(stem=16, widths=(32, 64, 128), depths=(1, 1, 2), neck=48),
    "grid-m": grid_network,
    "grid-l": lambda: grid_network(stem=32, widths=(64, 128, 224), depths=(2, 3, 6), neck=96),
}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    for name, build in (PAGE_NETWORKS | GRID_NETWORKS).items():
        net = Net(build()).eval()
        net.export({"model": name.split("-")[0], "trained": "no"}).write(out / f"{name}.ntr")
        print(f"{out / name}.ntr: {net.parameters_count() / 1e6:.2f} M parameters")


if __name__ == "__main__":
    main()
