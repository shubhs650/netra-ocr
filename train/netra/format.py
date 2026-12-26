# SPDX-License-Identifier: Apache-2.0
"""Writes the weights file that `src/weights.rs` reads. See docs/WEIGHTS_FORMAT.md."""

import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

MAGIC = b"NETRAWT1"
VERSION = 1
NONE = 0xFFFFFFFF
ALIGN = 64

OPS = {
    "conv": 1,
    "depthwise": 2,
    "add": 3,
    "mul": 4,
    "concat": 5,
    "nearest": 6,
    "bilinear": 7,
    "mean_pool": 8,
    "max_pool": 9,
    "global_mean": 10,
    "mean_across": 11,
    "mean_down": 12,
}
ACTS = {"none": 0, "relu": 1, "relu6": 2, "hardswish": 3, "hardsigmoid": 4}


@dataclass
class Node:
    """One layer. Value 0 is the network's input, and value i + 1 is what node i returns."""

    op: str
    in0: int
    cout: int
    act: str = "none"
    in1: int | None = None
    kernel: tuple[int, int] = (1, 1)
    stride: tuple[int, int] = (1, 1)
    pad: tuple[int, int, int, int] = (0, 0, 0, 0)  # top, bottom, left, right


@dataclass
class ModelFile:
    nodes: list[Node] = field(default_factory=list)
    # For each node with weights, the names of its weight and its bias, and for an 8-bit weight also
    # the name of its scales.
    weights: dict[int, tuple[str, ...]] = field(default_factory=dict)
    tensors: dict[str, np.ndarray] = field(default_factory=dict)
    texts: dict[str, str] = field(default_factory=dict)

    def to_bytes(self) -> bytes:
        index = {name: i for i, name in enumerate(self.tensors)}
        nodes = b"".join(self._node(i, node, index) for i, node in enumerate(self.nodes))
        texts = b""
        for key, value in self.texts.items():
            key, value = key.encode(), value.encode()
            texts += struct.pack("<II", len(key), len(value)) + key + value

        data_at = _align(64 + len(nodes) + 64 * len(self.tensors) + len(texts))
        records, data = b"", b""
        for name, tensor in self.tensors.items():
            is_small = tensor.dtype == np.int8
            tensor = np.ascontiguousarray(tensor, dtype="i1" if is_small else "<f4")
            if not np.isfinite(tensor).all():
                raise ValueError(f"{name} has a value that isn't finite")
            if tensor.ndim > 4 or len(name.encode()) > 24:
                raise ValueError(f"{name}: too many dimensions, or a name over 24 bytes")
            data += bytes(_align(len(data)) - len(data))
            dims = list(tensor.shape) + [0] * (4 - tensor.ndim)
            offset = data_at + len(data)
            raw = tensor.tobytes()
            records += struct.pack(
                "<24sII4IQQ", name.encode(), int(is_small), tensor.ndim, *dims, offset, len(raw)
            )
            data += raw

        body = nodes + records + texts
        body += bytes(data_at - 64 - len(body)) + data
        header = MAGIC + struct.pack(
            "<IIQIIQQIIQ",
            VERSION,
            zlib.crc32(body),
            64 + len(body),
            len(self.nodes),
            len(self.tensors),
            len(texts),
            data_at,
            0,
            0,
            0,
        )
        return header + body

    def _node(self, i: int, node: Node, index: dict[str, int]) -> bytes:
        weight, bias, scales = (*self.weights.get(i, (None, None)), None)[:3]
        return struct.pack(
            "<16I",
            OPS[node.op],
            ACTS[node.act],
            node.in0,
            NONE if node.in1 is None else node.in1,
            node.cout,
            *node.kernel,
            *node.stride,
            *node.pad,
            NONE if weight is None else index[weight],
            NONE if bias is None else index[bias],
            0 if scales is None else index[scales],
        )

    def write(self, path) -> None:
        with open(path, "wb") as f:
            f.write(self.to_bytes())


def _align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def read_tensors(path) -> dict[str, np.ndarray]:
    """The tensors of a weights file that `ModelFile` wrote."""
    data = open(path, "rb").read()
    if data[:8] != MAGIC or zlib.crc32(data[64:]) != struct.unpack_from("<I", data, 12)[0]:
        raise ValueError(f"{path} is damaged")
    nodes, count = struct.unpack_from("<II", data, 24)
    tensors = {}
    for i in range(count):
        name, is_small, _, *dims, offset, size = struct.unpack_from("<24sII4IQQ", data, 64 + 64 * (nodes + i))
        values = np.frombuffer(data[offset : offset + size], "i1" if is_small else "<f4")
        tensors[name.rstrip(b"\0").decode()] = values.reshape([d for d in dims if d])
    return tensors
