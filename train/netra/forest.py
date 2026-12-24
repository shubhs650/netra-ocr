# SPDX-License-Identifier: Apache-2.0
"""Decision trees as `src/forest.rs` has them: whole numbers, so that all builds agree.

Each tree is a list of nodes with three bytes each. A node with a question has the number of a
feature, that of a limit, and how many nodes further the other answer goes on; if the feature is at
most the limit, the next node goes on. A leaf has the feature 255 and a value of 16 bits. The score
of a class is the sum of its trees' values.
"""

from dataclasses import dataclass

import numpy as np

LEAF = 255
UNIT = 1024  # one, in the leaves' values
FLOOR = -8 * UNIT  # the least that `relative` gives


@dataclass
class Forest:
    limits: list[np.ndarray]  # for each feature
    trees: list[np.ndarray]  # nodes x 3 bytes, class by class in turns
    classes: int

    @staticmethod
    def of(booster, classes: int) -> "Forest":
        """From a LightGBM model."""
        dump = booster.dump_model()
        found = [set() for _ in range(dump["max_feature_idx"] + 1)]

        def collect(node):
            if "split_feature" in node:
                found[node["split_feature"]].add(np.float32(node["threshold"]))
                collect(node["left_child"])
                collect(node["right_child"])

        roots = [info["tree_structure"] for info in dump["tree_info"]]
        for root in roots:
            collect(root)
        limits = [np.array(sorted(f), np.float32) for f in found]

        def write(node, out):
            if "split_feature" not in node:
                value = int(np.clip(round(node["leaf_value"] * UNIT), -32768, 32767)) & 0xFFFF
                out.append([LEAF, value & 0xFF, value >> 8])
                return
            feature = node["split_feature"]
            at = len(out)
            out.append([feature, int(np.searchsorted(limits[feature], np.float32(node["threshold"]))), 0])
            write(node["left_child"], out)
            out[at][2] = len(out) - at
            write(node["right_child"], out)

        trees = []
        for root in roots:
            out = []
            write(root, out)
            trees.append(np.array(out, np.uint8))
        assert len(limits) < LEAF and max(map(len, limits)) < 256 and max(map(len, trees)) < 256
        return Forest(limits, trees, classes)

    def scores(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        out = np.zeros((len(x), self.classes), np.int64)
        rows = np.arange(len(x))
        bins = np.stack([np.searchsorted(limits, x[:, f], "left") for f, limits in enumerate(self.limits)], 1)
        for t, tree in enumerate(self.trees):
            tree = tree.astype(np.int64)
            at = np.zeros(len(x), np.int64)
            while True:
                node = tree[at]
                asks = node[:, 0] != LEAF
                if not asks.any():
                    break
                feature = np.where(asks, node[:, 0], 0)
                step = np.where(bins[rows, feature] <= node[:, 1], 1, node[:, 2])
                at = np.where(asks, at + step, at)
            value = tree[at, 1] | tree[at, 2] << 8
            out[:, t % self.classes] += np.where(value > 32767, value - 65536, value)
        return out

    def tensors(self, name: str) -> dict[str, np.ndarray]:
        """For the weights file."""
        starts = np.cumsum([0] + [len(tree) for tree in self.trees])
        return {
            f"{name}.counts": np.array([len(f) for f in self.limits], np.float32),
            f"{name}.limits": np.concatenate(self.limits),
            f"{name}.starts": starts.astype(np.float32),
            f"{name}.nodes": np.concatenate(self.trees).reshape(-1).view(np.int8),
        }

    @staticmethod
    def read(tensors: dict[str, np.ndarray], name: str, classes: int) -> "Forest":
        counts, limits, starts, nodes = (tensors[f"{name}.{part}"] for part in ("counts", "limits", "starts", "nodes"))
        ends = np.cumsum(counts).astype(int)
        limits = [limits[end - int(count) : end] for end, count in zip(ends, counts)]
        nodes = nodes.view(np.uint8).reshape(-1, 3)
        trees = [nodes[int(a) : int(b)] for a, b in zip(starts, starts[1:])]
        return Forest(limits, trees, classes)


def relative(scores: np.ndarray) -> np.ndarray:
    """How far each class is behind the best one."""
    return np.maximum(scores - scores.max(1, keepdims=True), FLOOR)
