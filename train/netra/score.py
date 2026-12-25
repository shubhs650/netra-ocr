# SPDX-License-Identifier: Apache-2.0
"""Best-path CTC decoding and character error."""

import numba
import numpy as np

from .charset import CHARSET, plain, short_leaders


def best_path(scores: np.ndarray, charset: str = CHARSET) -> str:
    """The text for one line's scores, [columns, classes]."""
    best = scores.argmax(1)
    keep = (best != 0) & (best != np.concatenate([[0], best[:-1]]))
    return "".join(charset[i - 1] for i in best[keep]).strip()


@numba.njit(cache=True)
def _distance(a, b):
    row = np.arange(len(b) + 1)
    for i in range(len(a)):
        diagonal, row[0] = row[0], i + 1
        for j in range(len(b)):
            new = min(row[j + 1] + 1, row[j] + 1, diagonal + (a[i] != b[j]))
            diagonal, row[j + 1] = row[j + 1], new
    return row[-1]


def distance(a: str, b: str) -> int:
    """Characters to insert, delete or replace to get from one text to the other."""
    code = lambda s: np.frombuffer(s.encode("utf-32-le"), np.uint32).astype(np.int64)
    return int(_distance(code(a), code(b)))


def error_rates(pairs) -> dict[str, float]:
    """In percent, over pairs of the true text and what was read. `exact` counts every character
    as it is, but for rows of dots; `plain` has one form for quotes, dashes and raised digits, as
    benchmarks do."""
    exact = plain_ = length = plain_length = right = 0
    for truth, read in pairs:
        truth, read = short_leaders(truth), short_leaders(read)
        exact += distance(truth, read)
        length += len(truth)
        a, b = plain(truth), plain(read)
        plain_ += distance(a, b)
        plain_length += len(a)
        right += a == b
    return {
        "exact": 100 * exact / max(length, 1),
        "plain": 100 * plain_ / max(plain_length, 1),
        "lines_right": 100 * right / max(len(pairs), 1),
    }
