# SPDX-License-Identifier: Apache-2.0
"""Turns a trained network's matrix layers into 8-bit ones, as `src/quant.rs` runs them.

    net, texts = load("reader.ntr")
    quantize(net, ranges(net, images))
    net.export(texts).write("reader8.ntr")

A layer's input x becomes the whole number `floor(x * step + 0.5)` from 0 to 255, with a step for
each channel. Weights are whole numbers from -64 to 64, with a scale for each output. Their sums
of products are exact, and an output is `sum * scale + bias`. Everything between these layers
stays in floats, and so do depthwise layers and the first one, which cost little.
"""

import numpy as np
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
        x = torch.floor(x * self.steps[None, :, None, None] + 0.5).clamp(0, LEVELS)
        sums = F.conv2d(x.double(), self.weight, stride=self.stride).float()
        return sums * self.scales[None, :, None, None] + self.bias[None, :, None, None]


def candidates(net) -> list[int]:
    """The layers to turn into 8-bit ones: those that mix channels and never read a negative
    number, so that a relu comes before them."""
    is_positive, found = [False], []
    for i, node in enumerate(net.graph.nodes):
        a = is_positive[node.in0]
        b = a if node.in1 is None else is_positive[node.in1]
        keeps_sign = node.op not in ("conv", "depthwise") and a and b
        is_positive.append(node.act in NOT_NEGATIVE or (keeps_sign and node.act == "none"))
        if node.op == "conv" and a:
            found.append(i)
    return found


@torch.no_grad()
def ranges(net, images, share: float = 1.0) -> dict[int, torch.Tensor]:
    """For each of these layers and each of its input channels, the largest input over all images.
    With a `share` below 1, that share of an image's pixels lies below what counts as its largest."""
    limits = {}

    def watch(i):
        def hook(_, inputs):
            x = inputs[0].transpose(0, 1).flatten(1)
            most = x.amax(1) if share == 1.0 else torch.quantile(x, share, dim=1)
            limits[i] = torch.maximum(limits[i], most) if i in limits else most

        return hook

    hooks = [net.convs[str(i)].register_forward_pre_hook(watch(i)) for i in candidates(net)]
    for image in images:
        net(torch.as_tensor(np.asarray(image))[None, None])
    for hook in hooks:
        hook.remove()
    # A channel that was never seen to be active still needs a range.
    return {i: x.clamp(min=float(x.max()) / 64 + 1e-6) for i, x in limits.items()}


def quantize(net, limits: dict[int, torch.Tensor]) -> None:
    """Replaces the layers that `limits` names. The network has to have its norms folded in, as
    `pipeline.load` gives it."""
    for i, x in limits.items():
        net.convs[str(i)] = QuantConv.from_floats(net.convs[str(i)], x)
