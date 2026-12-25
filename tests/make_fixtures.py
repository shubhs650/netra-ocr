# SPDX-License-Identifier: Apache-2.0
"""Writes a small network for each kind of layer, with a random input and PyTorch's result.

    python tests/make_fixtures.py tests/fixtures

The files are in the repository, so the tests don't need PyTorch. Run this again only when a
layer or the file format changes.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from netra.graph import Graph, Net  # noqa: E402
from netra.pipeline import load  # noqa: E402
from netra.quant import quantize, ranges  # noqa: E402

CASES = {}


def case(h, w):
    def register(build):
        CASES[build.__name__] = (h, w, build)
        return build

    return register


def features(g, channels):
    """A layer that turns the grey input into this many channels."""
    return g.conv(0, channels, 3)


@case(13, 29)
def stem_stride_2(g):
    g.conv(0, 24, 3, stride=2, act="relu")


@case(16, 23)
def stem_4x4(g):
    g.conv(0, 20, 4, stride=(4, 2), pad=(0, 1, 2, 0))


@case(9, 31)
def pointwise(g):
    g.conv(features(g, 24), 40, act="relu")


@case(5, 27)
def pointwise_wide(g):
    g.conv(features(g, 128), 96, act="hardswish")


@case(7, 19)
def pointwise_odd_channels(g):
    g.conv(features(g, 13), 21)


@case(12, 17)
def conv_3x3(g):
    g.conv(features(g, 16), 24, 3, act="relu6")


@case(12, 25)
def conv_strided_odd_channels(g):
    g.conv(features(g, 11), 18, (3, 5), stride=(2, 3))


@case(8, 21)
def conv_collapses_height(g):
    g.conv(features(g, 16), 32, (8, 1), pad=(0, 0))


@case(11, 23)
def depthwise_3x3(g):
    g.depthwise(features(g, 40), 3, act="relu")


@case(14, 27)
def depthwise_strided(g):
    g.depthwise(features(g, 24), 3, stride=2)


@case(13, 22)
def depthwise_5x5(g):
    g.depthwise(features(g, 12), 5, stride=(2, 1), act="hardswish")


@case(1, 47)
def depthwise_1x7(g):
    g.depthwise(features(g, 64), (1, 7), act="relu")


@case(1, 40)
def depthwise_1x15(g):
    g.depthwise(features(g, 16), (1, 15))


@case(6, 10)
def add(g):
    x = features(g, 20)
    g.add(x, g.depthwise(x, 3), act="relu")


@case(6, 13)
def squeeze_excite(g):
    x = features(g, 24)
    s = g.conv(g.global_mean(x), 8, act="relu")
    g.mul(x, g.conv(s, 24, act="hardsigmoid"))


@case(6, 13)
def mul_same_size(g):
    x = features(g, 24)
    g.mul(x, g.depthwise(x, 3, act="hardsigmoid"))


@case(5, 9)
def concat_aligned(g):
    x = features(g, 16)
    g.concat(x, g.conv(x, 13))


@case(5, 9)
def concat_unaligned(g):
    x = features(g, 13)
    g.concat(x, g.conv(x, 10), act="relu")


@case(5, 7)
def nearest(g):
    g.upsample(features(g, 10), (2, 3))


@case(5, 7)
def bilinear(g):
    g.upsample(features(g, 10), 2, mode="bilinear")


@case(1, 11)
def bilinear_across(g):
    g.upsample(features(g, 16), (1, 4), mode="bilinear")


@case(8, 12)
def mean_pool(g):
    g.mean_pool(features(g, 10), (2, 3))


@case(9, 13)
def max_pool(g):
    g.max_pool(features(g, 10), 3, stride=2)


@case(48, 64)
def small_pyramid(g):
    """Uses most layers at once, with values that stay alive across others."""
    a = g.conv(0, 16, 3, stride=2, act="relu")
    b = g.conv(g.depthwise(a, 3, stride=2, act="relu"), 32, act="relu")
    b = g.add(b, g.conv(g.depthwise(b, 5, act="hardswish"), 32))
    c = g.conv(g.depthwise(b, 3, stride=2, act="relu"), 48, act="relu")
    s = g.conv(g.conv(g.global_mean(c), 16, act="relu"), 48, act="hardsigmoid")
    c = g.conv(g.mul(c, s), 16)
    x = g.add(g.conv(b, 16), g.upsample(c, 2), act="relu")
    x = g.concat(g.upsample(x, 2, mode="bilinear"), a)
    g.conv(g.conv(x, 16, 3, act="relu"), 3)


@case(32, 200)
def small_reader(g):
    """The shape of a line reader: the height goes first, then filters along the line."""
    x = g.conv(0, 16, 3, stride=2, act="relu")
    x = g.conv(g.depthwise(x, 3, stride=(2, 2), act="relu"), 32, act="relu")
    skip = g.conv(x, 64, (8, 1), pad=(0, 0), act="relu")
    x = g.conv(g.depthwise(skip, (1, 5), stride=(1, 2), act="relu"), 96, act="relu")
    for _ in range(2):
        x = g.add(x, g.conv(g.depthwise(x, (1, 7), act="relu"), 96, act="relu"))
    x = g.add(g.conv(g.upsample(x, (1, 2)), 64), skip, act="relu")
    g.conv(x, 50)


@case(9, 31)
def small_weights_pointwise(g):
    x = g.conv(0, 64, 3, act="relu")
    g.conv(x, 40, act="relu")


@case(9, 31)
def small_weights_odd_channels(g):
    x = g.conv(0, 13, 3, act="relu")
    g.conv(x, 21)


@case(12, 17)
def small_weights_3x3(g):
    x = g.conv(0, 24, 3, act="relu")
    g.conv(x, 33, 3, stride=(1, 2), act="hardswish")


@case(32, 128)
def small_weights_reader(g):
    small_reader(g)


@case(4, 41)
def small_weights_long_windows(g):
    x = g.conv(g.conv(0, 32, 3, act="relu"), 40, (4, 1), pad=(0, 0), act="relu")
    for k in (11, 15):
        x = g.add(x, g.conv(g.depthwise(x, (1, k), act="relu"), 40, act="relu"))
    g.conv(x, 33)


@case(7, 21)
def mean_across(g):
    x = features(g, 20)
    g.add(x, g.mean_across(x), act="relu")


@case(23, 9)
def mean_down(g):
    x = features(g, 20)
    g.add(x, g.mean_down(x), act="relu")


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for seed, (name, (h, w, build)) in enumerate(CASES.items()):
        torch.manual_seed(seed)
        graph = Graph()
        build(graph)
        net = Net(graph, batch_norm=True)
        # A few steps in training mode give the norms statistics that are worth folding.
        for _ in range(3):
            net(torch.randn(4, 1, h, w) * 0.5 + 0.2)
        net.eval()
        image = torch.randn(h, w) * 0.5 + 0.2
        if name.startswith("small_weights"):
            # The layers that can be are turned into 8-bit ones, from ranges that this image exceeds.
            net.export().write(out / f"{name}.ntr")
            net, _ = load(out / f"{name}.ntr")
            quantize(net, ranges(net, [torch.randn(h, w) * 0.4 + 0.2 for _ in range(3)]))
        with torch.no_grad():
            result = net(image[None, None])[0].permute(1, 2, 0)
        file = net.export({"name": name})
        file.tensors["test.input"] = image.numpy()
        file.tensors["test.output"] = result.numpy()
        file.write(out / f"{name}.ntr")
    print(f"{len(CASES)} fixtures in {out}")


if __name__ == "__main__":
    main()
