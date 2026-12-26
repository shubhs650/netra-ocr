# SPDX-License-Identifier: Apache-2.0
"""Turns a formula reader in floats into one with 8-bit weights, and tells what that costs.

    python train/quantize_formula.py runs/NAME/formula.ntr models/formula.ntr [--count 512] [--check 1000]

It reads drawn formulas of the training part, to see how large the inputs of each layer get, and then
reads those of the test part with both readers, greedily as the engine does. `netra/formulas.py` says
what 8 bits means for the decoder, and `netra/quant.py` for the encoder.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from netra.formulas import END, limits_of, load, pad_to, quantize  # noqa: E402
from train_formula import FORMULAS, MARGIN, load as load_formulas, token_distance  # noqa: E402

# The few pixels of the encoder above this share are cut off, as for the line readers.
SHARE = 0.9999


def known(items, vocabulary, longest):
    index = {t: i for i, t in enumerate(vocabulary)}
    out = []
    for ink, ts in items:
        ids = [index.get(t, -1) for t in ts]
        if -1 not in ids and len(ids) < longest:
            out.append((ink, ts, ids))
    return out


def batches(items, size: int = 32):
    """Batches of formulas of about one size, as training has them, with a margin of 4 pixels."""
    items = sorted(items, key=lambda item: item[0].shape)
    for start in range(0, len(items), size):
        some = items[start : start + size]
        cut = MARGIN - 4
        x, sizes = pad_to([ink[cut : ink.shape[0] - cut, cut : ink.shape[1] - cut] for ink, _, _ in some])
        longest = max(len(ids) for _, _, ids in some) + 1
        labels = np.zeros((len(some), longest), np.int64)
        for row, (_, _, ids) in zip(labels, some):
            row[: len(ids)] = ids
            row[len(ids)] = END
        lengths = np.array([len(ids) for _, _, ids in some], np.int64)
        yield torch.from_numpy(x).float().div_(255), torch.from_numpy(sizes), torch.from_numpy(labels), torch.from_numpy(lengths)


def score(net, items, vocabulary, readings: list | None = None) -> dict:
    """How well `net` reads `items`. `readings` gets what it read, or has what another reader read, to
    tell how many it reads the same."""
    right = wrong = total = 0
    found_all = []
    for x, sizes, labels, lengths in batches(items):
        found = net.read(x, sizes, most=int(lengths.max()) + 20)
        found_all += found
        for ids, row, n in zip(found, labels.tolist(), lengths.tolist()):
            want, got = [vocabulary[i] for i in row[:n]], [vocabulary[i] for i in ids]
            right += got == want
            wrong += token_distance(want, got)
            total += len(want)
    out = {"exact": round(100 * right / max(len(items), 1), 2), "token_error": round(100 * wrong / max(total, 1), 3)}
    if readings is not None and readings:
        out["same_as_floats"] = round(100 * sum(a == b for a, b in zip(readings, found_all)) / len(items), 2)
    elif readings is not None:
        readings += found_all
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("floats", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=512, help="training formulas that give the ranges")
    p.add_argument("--check", type=int, default=1000, help="test formulas to compare the two on, 0 for none")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    net = load(a.floats)
    vocabulary = net.vocabulary
    # Formulas from all over the training part, not only its first shard.
    train = load_formulas(FORMULAS / "drawn" / "train", a.count * 8)
    random.Random(0).shuffle(train)
    train = known(train, vocabulary, net.size.longest)[: a.count]
    started = time.time()
    with torch.no_grad():
        limits = limits_of(net, batches(train), SHARE)
    report = {"floats": str(a.floats), "ranges_from": len(train)}
    tests = known(load_formulas(FORMULAS / "drawn" / "test", a.check), vocabulary, net.size.longest) if a.check else []
    readings = []
    if tests:
        report["float"] = score(net, tests, vocabulary, readings)
    quantize(net, limits)
    if tests:
        report["8-bit"] = score(net, tests, vocabulary, readings)
        report["tests"] = len(tests)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    texts = {"quantized_from": a.floats.name}
    net.export(texts).write(a.out)
    report["seconds"] = round(time.time() - started, 1)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
