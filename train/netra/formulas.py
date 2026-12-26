# SPDX-License-Identifier: Apache-2.0
"""The formula reader: a picture of a formula in, LaTeX out, token by token.

    net = FormulaNet(SIZES["s"], vocabulary)
    tokens = net.read(images, sizes)          greedy, as the engine reads
    net.export().write("formula.ntr")         the layers that src/formula.rs runs

The encoder is a network of convolutions as all others here (graph.py), and gives a map at 1/16 of the
picture's size. Each place of it gets a vector for its row and one for its column. The decoder is a
transformer with its layer norm first: attention to the tokens so far, attention to the map, and two layers
with a ReLU between. Its tokens' vectors also give their scores at the end.

All matrices of the decoder are linear layers, so that they can have 8-bit weights as the convolutions do.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .format import ModelFile
from .graph import Graph, Net

END, START = 0, 1  # the first two tokens: the end, and what the decoder starts with
STRIDE = 16


@dataclass(frozen=True)
class Size:
    dim: int  # of the decoder's vectors
    heads: int
    layers: int
    hidden: int  # between the two linear layers of each decoder layer
    channels: tuple[int, int, int, int]  # of the encoder at 1/2, 1/4, 1/8 and 1/16
    blocks: tuple[int, int, int, int]
    rows: int = 48  # the most rows of the map, at 1/16
    columns: int = 160  # and its most columns
    longest: int = 640  # tokens


SIZES = {
    "xs": Size(128, 4, 2, 512, (16, 32, 48, 96), (0, 1, 1, 2)),
    "s": Size(256, 8, 4, 1024, (16, 32, 64, 192), (0, 1, 2, 4)),
    "m": Size(384, 8, 6, 1024, (24, 48, 96, 256), (1, 1, 3, 5)),
}


def encoder(size: Size) -> Graph:
    """Ink in, a map of `size.dim` channels at 1/16 out."""
    g = Graph()
    c2, c4, c8, c16 = size.channels
    x = g.conv(0, c2, 3, stride=2, act="relu")
    for _ in range(size.blocks[0]):
        x = g.add(x, g.conv(g.depthwise(x, 3, act="relu"), c2))
    for channels, blocks, kernel in ((c4, size.blocks[1], 3), (c8, size.blocks[2], 3), (c16, size.blocks[3], 5)):
        x = g.conv(g.depthwise(x, 3, stride=2, act="relu"), channels, act="relu")
        for _ in range(blocks):
            # Wider in the middle, as in MobileNet v2.
            y = g.conv(x, 2 * channels, act="relu")
            y = g.depthwise(y, kernel, act="relu")
            x = g.add(x, g.conv(y, channels))
    g.conv(x, size.dim)
    return g


class Layer(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.sq, self.sk, self.sv, self.so = (nn.Linear(dim, dim) for _ in range(4))
        self.cq, self.ck, self.cv, self.co = (nn.Linear(dim, dim) for _ in range(4))
        self.up, self.down = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def split(self, x):
        n, t, d = x.shape
        return x.view(n, t, self.heads, d // self.heads).transpose(1, 2)

    def join(self, x):
        n, h, t, k = x.shape
        return x.transpose(1, 2).reshape(n, t, h * k)

    def forward(self, x, memory_k, memory_v, empty):
        """`memory_k` and `memory_v` are split already. `empty` is [n, 1, 1, places], True where there is no map."""
        y = self.norm1(x)
        q, k, v = self.split(self.sq(y)), self.split(self.sk(y)), self.split(self.sv(y))
        x = x + self.so(self.join(F.scaled_dot_product_attention(q, k, v, is_causal=True)))
        y = self.norm2(x)
        q = self.split(self.cq(y))
        x = x + self.co(self.join(F.scaled_dot_product_attention(q, memory_k, memory_v, attn_mask=~empty)))
        return x + self.down(F.relu(self.up(self.norm3(x))))


class FormulaNet(nn.Module):
    def __init__(self, size: Size, vocabulary: list[str], arch: str = ""):
        super().__init__()
        self.size, self.vocabulary, self.arch = size, list(vocabulary), arch
        self.graph = encoder(size)
        self.encoder = Net(self.graph)
        d = size.dim
        self.rows = nn.Parameter(torch.randn(size.rows, d) * 0.02)
        self.columns = nn.Parameter(torch.randn(size.columns, d) * 0.02)
        self.memory_norm = nn.LayerNorm(d)
        self.tokens = nn.Embedding(len(vocabulary), d)
        nn.init.normal_(self.tokens.weight, std=0.02)
        self.places = nn.Parameter(torch.randn(size.longest, d) * 0.02)
        self.layers = nn.ModuleList(Layer(d, size.heads, size.hidden) for _ in range(size.layers))
        self.norm = nn.LayerNorm(d)
        self.bias = nn.Parameter(torch.zeros(len(vocabulary)))

    def memory(self, images: torch.Tensor, sizes: torch.Tensor):
        """The map as [n, places, dim], and which places are past the picture's own size."""
        m = self.encoder(images)  # [n, dim, h, w]
        n, d, h, w = m.shape
        if h > self.size.rows or w > self.size.columns:
            raise ValueError(f"a picture of {h * STRIDE} x {w * STRIDE} is too large")
        m = m + self.rows[:h].T[None, :, :, None] + self.columns[:w].T[None, :, None, :]
        m = self.memory_norm(m.flatten(2).transpose(1, 2))
        rows = (sizes[:, 0] + STRIDE - 1) // STRIDE
        columns = (sizes[:, 1] + STRIDE - 1) // STRIDE
        r = torch.arange(h, device=m.device).view(1, h, 1)
        c = torch.arange(w, device=m.device).view(1, 1, w)
        empty = (r >= rows.view(n, 1, 1)) | (c >= columns.view(n, 1, 1))
        return m, empty.view(n, 1, 1, h * w)

    def keys(self, memory):
        return [(layer.split(layer.ck(memory)), layer.split(layer.cv(memory))) for layer in self.layers]

    def decode(self, given: torch.Tensor, keys, empty) -> torch.Tensor:
        """Scores of the next token after each of `given` [n, t]."""
        t = given.shape[1]
        x = self.tokens(given) + self.places[:t]
        for layer, (k, v) in zip(self.layers, keys):
            x = layer(x, k, v, empty)
        return self.norm(x) @ self.tokens.weight.T + self.bias

    def forward(self, images, sizes, labels, lengths):
        """The mean loss of a token. `labels` is [n, t], with END after each and anything after that."""
        memory, empty = self.memory(images, sizes)
        n = len(labels)
        given = torch.cat([torch.full((n, 1), START, device=labels.device), labels[:, :-1]], 1)
        scores = self.decode(given, self.keys(memory), empty)
        steps = torch.arange(labels.shape[1], device=labels.device)[None]
        wanted = labels.masked_fill(steps > lengths[:, None], -1)  # each one up to its END
        return F.cross_entropy(scores.float().flatten(0, 1), wanted.flatten(), ignore_index=-1, label_smoothing=0.05)

    @torch.no_grad()
    def read(self, images, sizes, most: int | None = None) -> list[list[int]]:
        """The tokens of each picture, greedily, without the END. All decoders go on until each has ended."""
        memory, empty = self.memory(images, sizes)
        keys = self.keys(memory)
        n = len(images)
        given = torch.full((n, 1), START, device=images.device)
        done = torch.zeros(n, dtype=torch.bool, device=images.device)
        for _ in range(most or self.size.longest - 1):
            best = self.decode(given, keys, empty)[:, -1].argmax(-1)
            best = best.masked_fill(done, END)
            given = torch.cat([given, best[:, None]], 1)
            done |= best == END
            if done.all():
                break
        out = []
        for row in given[:, 1:].tolist():
            out.append(row[: row.index(END)] if END in row else row)
        return out

    def parameters_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def export(self, texts: dict[str, str] | None = None) -> ModelFile:
        """The encoder's layers as any network's, and the decoder's tensors by name, all in f32."""
        file = self.encoder.export()
        s = self.size
        file.texts |= {"model": "formula", "arch": self.arch, "vocabulary": "\n".join(self.vocabulary),
                       "dim": str(s.dim), "heads": str(s.heads), "layers": str(s.layers), "hidden": str(s.hidden),
                       "stride": str(STRIDE), **(texts or {})}
        t = file.tensors
        put = lambda name, value: t.__setitem__(name, value.detach().float().cpu().numpy())
        put("rows", self.rows)
        put("columns", self.columns)
        put("memory.norm.w", self.memory_norm.weight)
        put("memory.norm.b", self.memory_norm.bias)
        put("tokens", self.tokens.weight)
        put("places", self.places)
        put("norm.w", self.norm.weight)
        put("norm.b", self.norm.bias)
        put("bias", self.bias)
        for i, layer in enumerate(self.layers):
            for name in ("norm1", "norm2", "norm3"):
                put(f"{i}.{name}.w", getattr(layer, name).weight)
                put(f"{i}.{name}.b", getattr(layer, name).bias)
            for name in ("sq", "sk", "sv", "so", "cq", "ck", "cv", "co", "up", "down"):
                put(f"{i}.{name}.w", getattr(layer, name).weight)
                put(f"{i}.{name}.b", getattr(layer, name).bias)
        return file


def vocabulary_of(counts: dict[str, int], least: int) -> list[str]:
    """The tokens seen at least `least` times, after END and START, the most common first."""
    kept = sorted((t for t, n in counts.items() if n >= least), key=lambda t: (-counts[t], t))
    return ["<end>", "<start>", *kept]


def pad_to(images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pictures of ink [n, 1, H, W] with H and W multiples of the stride, and the size of each."""
    h = -(-max(i.shape[0] for i in images) // STRIDE) * STRIDE
    w = -(-max(i.shape[1] for i in images) // STRIDE) * STRIDE
    out = np.zeros((len(images), 1, h, w), images[0].dtype)
    for row, i in zip(out, images):
        row[0, : i.shape[0], : i.shape[1]] = i
    return out, np.array([i.shape for i in images], np.int64)


def multiply_adds(size: Size, h: int, w: int, tokens: int, vocabulary: int = 1000) -> dict[str, float]:
    """About how many multiply-adds reading one picture of `h` x `w` into `tokens` takes, in millions."""
    graph = encoder(size)
    shapes, total = {0: (h, w)}, 0.0
    for i, node in enumerate(graph.nodes):
        hh, ww = shapes[node.in0]
        if node.op in ("conv", "depthwise"):
            hh, ww = -(-hh // node.stride[0]), -(-ww // node.stride[1])
            per = node.kernel[0] * node.kernel[1] * (graph.channels[node.in0] if node.op == "conv" else 1)
            total += per * node.cout * hh * ww
        shapes[i + 1] = (hh, ww)
    rows, columns = shapes[len(graph.nodes)]
    places, d = rows * columns, size.dim
    per_token = size.layers * (6 * d * d + 2 * d * size.hidden + 2 * d * places) + d * vocabulary
    per_token += size.layers * d * tokens  # attention to the tokens so far, on average
    return {"encoder": total / 1e6, "keys": size.layers * 2 * d * d * places / 1e6, "decoder": tokens * per_token / 1e6}
