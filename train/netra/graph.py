# SPDX-License-Identifier: Apache-2.0
"""Describes a network once, and gives both its PyTorch module and its weights file.

    g = Graph()
    x = g.conv(0, 16, 3, stride=2, act="relu")
    x = g.depthwise(x, 3, act="relu")
    x = g.conv(x, 32, act="relu")
    net = Net(g, batch_norm=True)      # train this
    net.export().write("model.ntr")    # batch norms are folded into the weights

A value is a number: 0 is the grey input, and each layer returns a new one.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .format import ModelFile, Node
from .quant import QuantConv


def _pair(x):
    return (x, x) if isinstance(x, int) else tuple(x)


class Graph:
    def __init__(self):
        self.nodes: list[Node] = []
        self.channels = [1]

    def _push(self, node: Node) -> int:
        self.nodes.append(node)
        self.channels.append(node.cout)
        return len(self.nodes)

    def _window(self, op, x, cout, kernel, stride, pad, act):
        kernel, stride = _pair(kernel), _pair(stride)
        if pad is None:  # the image keeps its size, divided by the stride
            pad = ((kernel[0] - 1) // 2, kernel[0] // 2, (kernel[1] - 1) // 2, kernel[1] // 2)
        elif len(_pair(pad)) == 2:
            pad = (_pair(pad)[0],) * 2 + (_pair(pad)[1],) * 2
        return self._push(Node(op, x, cout, act, None, kernel, stride, tuple(pad)))

    def conv(self, x, cout, kernel=1, stride=1, pad=None, act="none"):
        return self._window("conv", x, cout, kernel, stride, pad, act)

    def depthwise(self, x, kernel, stride=1, pad=None, act="none"):
        return self._window("depthwise", x, self.channels[x], kernel, stride, pad, act)

    def add(self, a, b, act="none"):
        return self._push(Node("add", a, self.channels[a], act, b))

    def mul(self, a, b, act="none"):
        """b has the size of a, or is one pixel."""
        return self._push(Node("mul", a, self.channels[a], act, b))

    def concat(self, a, b, act="none"):
        return self._push(Node("concat", a, self.channels[a] + self.channels[b], act, b))

    def upsample(self, x, factor, mode="nearest", act="none"):
        return self._push(Node(mode, x, self.channels[x], act, None, _pair(factor)))

    def mean_pool(self, x, kernel, stride=None, act="none"):
        stride = kernel if stride is None else stride
        return self._window("mean_pool", x, self.channels[x], kernel, stride, (0, 0), act)

    def max_pool(self, x, kernel, stride=None, act="none"):
        stride = kernel if stride is None else stride
        return self._window("max_pool", x, self.channels[x], kernel, stride, (0, 0), act)

    def global_mean(self, x, act="none"):
        return self._push(Node("global_mean", x, self.channels[x], act))

    def mean_across(self, x, act="none"):
        """Each pixel gets the mean of its row."""
        return self._push(Node("mean_across", x, self.channels[x], act))

    def mean_down(self, x, act="none"):
        """Each pixel gets the mean of its column."""
        return self._push(Node("mean_down", x, self.channels[x], act))


ACTIVATIONS = {
    "none": lambda x: x,
    "relu": F.relu,
    "relu6": F.relu6,
    "hardswish": F.hardswish,
    "hardsigmoid": F.hardsigmoid,
}


class Net(nn.Module):
    """The PyTorch module of a graph. It takes and gives images as [batch, channels, h, w]."""

    def __init__(self, graph: Graph, batch_norm: bool = True):
        super().__init__()
        self.graph = graph
        self.last_use = {}
        for i, node in enumerate(graph.nodes):
            for value in (node.in0, node.in1):
                if value is not None:
                    self.last_use[value] = i
        self.convs = nn.ModuleDict()
        self.norms = nn.ModuleDict()
        for i, node in enumerate(graph.nodes):
            if node.op not in ("conv", "depthwise"):
                continue
            # The last layer keeps its raw sums, so it has a bias and no norm.
            has_norm = batch_norm and i + 1 < len(graph.nodes)
            cin = graph.channels[node.in0]
            self.convs[str(i)] = nn.Conv2d(
                cin,
                node.cout,
                node.kernel,
                node.stride,
                groups=cin if node.op == "depthwise" else 1,
                bias=not has_norm,
            )
            if has_norm:
                self.norms[str(i)] = nn.BatchNorm2d(node.cout)

    @staticmethod
    def _conv(node, conv, x):
        top, bottom, left, right = node.pad
        if isinstance(conv, nn.Conv2d) and (top, left) == (bottom, right):
            conv.padding = (top, left)  # it does this without a copy of the image
        elif any(node.pad):
            x = F.pad(x, (left, right, top, bottom))
        if node.op == "depthwise" and x.device.type == "cpu" and torch.is_autocast_enabled("cpu"):
            # PyTorch's 16-bit depthwise layers take up to 5 times as long to train on a CPU.
            with torch.autocast("cpu", enabled=False):
                return conv(x.float())
        return conv(x)

    def forward(self, image: torch.Tensor, also: int | None = None):
        """The last layer's result, and with `also` that value's image too."""
        values, wanted = {0: image}, None
        for i, node in enumerate(self.graph.nodes):
            x = values[node.in0]
            if node.op in ("conv", "depthwise"):
                x = self._conv(node, self.convs[str(i)], x)
                if str(i) in self.norms:
                    x = self.norms[str(i)](x)
            elif node.op == "add":
                x = x + values[node.in1]
            elif node.op == "mul":
                x = x * values[node.in1]
            elif node.op == "concat":
                x = torch.cat([x, values[node.in1]], 1)
            elif node.op == "nearest":
                x = F.interpolate(x, scale_factor=node.kernel, mode="nearest")
            elif node.op == "bilinear":
                x = F.interpolate(
                    x, scale_factor=node.kernel, mode="bilinear", align_corners=False
                )
            elif node.op == "mean_pool":
                x = F.avg_pool2d(x, node.kernel, node.stride)
            elif node.op == "max_pool":
                x = F.max_pool2d(x, node.kernel, node.stride)
            elif node.op == "global_mean":
                x = x.mean((2, 3), keepdim=True)
            elif node.op == "mean_across":
                x = x.mean(3, keepdim=True).expand_as(x)
            elif node.op == "mean_down":
                x = x.mean(2, keepdim=True).expand_as(x)
            else:
                raise ValueError(node.op)
            values[i + 1] = ACTIVATIONS[node.act](x)
            if also == i + 1:
                wanted = values[also]
            for value in (node.in0, node.in1):
                if self.last_use.get(value) == i:
                    values.pop(value, None)
        result = values[len(self.graph.nodes)]
        return result if also is None else (result, wanted)

    @torch.no_grad()
    def export(self, texts: dict[str, str] | None = None) -> ModelFile:
        file = ModelFile(nodes=list(self.graph.nodes), texts=dict(texts or {}))
        for i in range(len(self.graph.nodes)):
            if str(i) not in self.convs:
                continue
            conv = self.convs[str(i)]
            if isinstance(conv, QuantConv):
                file.tensors[f"{i}.weight"] = conv.weight.permute(0, 2, 3, 1).cpu().numpy().astype("i1")
                file.tensors[f"{i}.bias"] = conv.bias.cpu().numpy()
                file.tensors[f"{i}.scales"] = torch.cat([conv.steps, conv.scales]).cpu().numpy()
                file.weights[i] = (f"{i}.weight", f"{i}.bias", f"{i}.scales")
                continue
            weight = conv.weight.double()
            if str(i) in self.norms:
                norm = self.norms[str(i)]
                scale = norm.weight.double() / (norm.running_var.double() + norm.eps).sqrt()
                bias = norm.bias.double() - norm.running_mean.double() * scale
                weight = weight * scale[:, None, None, None]
            else:
                bias = conv.bias.double()
            if self.graph.nodes[i].op == "depthwise":
                weight = weight[:, 0]  # [channels, kh, kw]
            else:
                weight = weight.permute(0, 2, 3, 1)  # [cout, kh, kw, cin]
            file.tensors[f"{i}.weight"] = weight.float().cpu().numpy()
            file.tensors[f"{i}.bias"] = bias.float().cpu().numpy()
            file.weights[i] = (f"{i}.weight", f"{i}.bias")
        return file

    def parameters_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
