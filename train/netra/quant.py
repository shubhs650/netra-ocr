# SPDX-License-Identifier: Apache-2.0
"""Turns a trained network's matrix layers into 8-bit ones, as `src/quant.rs` runs them.

    net, texts = load("reader.ntr")
    quantize(net, ranges(net, images))
    net.export(texts).write("reader8.ntr")

A layer's input x becomes a whole number, `x * step` rounded and from 0 to 255, with a step for each
channel. Weights are whole numbers from -64 to 64, with a scale for each output. Their sums
of products are exact, and an output is `sum * scale + bias`. Everything between these layers
stays in floats, and so do depthwise layers and the first one, which cost little.
"""

import math
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

LARGEST = 64
LEVELS = 255
NOT_NEGATIVE = ("relu", "relu6", "hardsigmoid")


class QuantConv(nn.Module):
    """Takes the place of a `Conv2d`, and gives the same results as the engine."""

    def __init__(self, weight, bias, steps, scales, stride):
        super().__init__()
        self.stride = tuple(stride)
        # Doubles hold the sums exactly.
        self.register_buffer("weight", weight.double())
        self.register_buffer("bias", bias.float())
        self.register_buffer("steps", steps.float())
        self.register_buffer("scales", scales.float())

    @staticmethod
    def of(weight, bias, scales, stride) -> "QuantConv":
        """From a weights file, where the steps come before the scales."""
        inputs = weight.shape[1]
        return QuantConv(weight, bias, scales[:inputs], scales[inputs:], stride)

    @staticmethod
    def from_floats(conv: nn.Conv2d, limits: torch.Tensor) -> "QuantConv":
        """`limits` is the input that becomes 255, for each channel."""
        weight = conv.weight.detach().double()
        limits = limits.double()
        scaled = weight * (limits / LEVELS)[None, :, None, None]
        scales = scaled.abs().amax((1, 2, 3)).clamp(min=1e-30) / LARGEST
        whole = (scaled / scales[:, None, None, None]).round()
        return QuantConv(whole, conv.bias.detach(), LEVELS / limits, scales, conv.stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x.double() * self.steps.double()[None, :, None, None]).round().clamp(0, LEVELS)
        sums = F.conv2d(x, self.weight, stride=self.stride).float()
        return sums * self.scales[None, :, None, None] + self.bias[None, :, None, None]


def candidates(net, least_inputs: int = 1, least_outputs: int = 1) -> list[int]:
    """The layers to turn into 8-bit ones: those that mix channels and never read a negative
    number, so that a relu comes before them. Leaves out those of fewer inputs or outputs."""
    is_positive, found = [False], []
    for i, node in enumerate(net.graph.nodes):
        a = is_positive[node.in0]
        b = a if node.in1 is None else is_positive[node.in1]
        keeps_sign = node.op not in ("conv", "depthwise") and a and b
        is_positive.append(node.act in NOT_NEGATIVE or (keeps_sign and node.act == "none"))
        if node.op == "conv" and a:
            outputs, *taps = net.convs[str(i)].weight.shape
            if math.prod(taps) >= least_inputs and outputs >= least_outputs:
                found.append(i)
    return found


@contextmanager
def watch(net, layers: list[int], share: float = 1.0):
    """Gives, once the network has run on some images, the largest input to each of the `layers` and
    each of its channels. With a `share` below 1, that share of an image's pixels lies below what
    counts as its largest."""
    limits = {}

    def hook_of(i):
        def hook(_, inputs):
            x = inputs[0].detach().transpose(0, 1).flatten(1)
            most = x.topk(1 + int((1 - share) * x.shape[1]), dim=1).values[:, -1]
            limits[i] = torch.maximum(limits[i], most) if i in limits else most

        return hook

    hooks = [net.convs[str(i)].register_forward_pre_hook(hook_of(i)) for i in layers]
    yield limits
    for hook in hooks:
        hook.remove()


def ranges(net, images) -> dict[int, torch.Tensor]:
    with watch(net, candidates(net)) as limits, torch.no_grad():
        for image in images:
            net(torch.as_tensor(image)[None, None])
    return limits


def quantize(net, limits: dict[int, torch.Tensor]) -> None:
    """Replaces the layers that `limits` names. The network has to have its norms folded in, as
    `pipeline.load` gives it."""
    for i, x in limits.items():
        # A channel that was never seen to be active still needs a range.
        x = x.clamp(min=float(x.max()) / 64 + 1e-6)
        net.convs[str(i)] = QuantConv.from_floats(net.convs[str(i)], x)
