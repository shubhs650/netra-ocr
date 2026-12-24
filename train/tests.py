# SPDX-License-Identifier: Apache-2.0
"""Tests of the training code that need no downloads:  python train/tests.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from netra.charset import CHARSET, plain, to_charset  # noqa: E402
from netra.fastpage import FastPage  # noqa: E402
from netra.page import Frame, Line, Page  # noqa: E402
from netra.score import best_path, distance  # noqa: E402
from netra.targets import targets  # noqa: E402


def test_fast_page_is_page():
    """The compiled cleaning and cutting give the same bits as the plain ones."""
    r = np.random.default_rng(0)
    for i in range(24):
        h, w = int(r.integers(40, 400)), int(r.integers(60, 1200))
        grey = r.normal(230, 8, (h, w))
        for _ in range(w // 4):
            y, x = r.integers(0, h - 6), r.integers(0, w - 6)
            grey[y : y + 5, x : x + 3] = r.integers(0, 120)
        grey = np.clip(grey, 0, 255).astype(np.uint8)
        a, bend = r.normal(0, 0.01), float(r.normal(0, 1e-4)) * (i % 2)
        line = Line(w / 2 + r.normal(), h / 2 + r.normal(), float(np.cos(a)), float(np.sin(a)),
                    w * 0.8, float(r.uniform(15, h * 0.8)), bend)
        plain_page, fast = Page(grey), FastPage(grey)
        assert (plain_page.cut(line) == fast.cut(line)).all()
        assert all((x == y).all() for x, y in zip(plain_page.levels, fast.levels))
        one, two = plain_page.finder_input(i % 4, a), fast.finder_input(i % 4, a)
        assert (one[0] == two[0]).all() and one[1] == two[1]


def test_targets():
    """A line's core covers the middle half of its box."""
    line = Line(cx=200, cy=96, ux=1, uy=0, length=160, height=32)
    core, size, counts = targets((96, 208), Frame(0, 0, 2, 0), [line])
    rows = np.stack([core[0], core[1]], 1).reshape(-1, core.shape[2])  # a row covers 4 px of page
    assert (np.flatnonzero(rows.max(1) > 127) == [20 + 2, 23, 24, 25]).all()
    columns = np.flatnonzero(rows[23] > 127)
    assert columns[0] == 120 // 8 and columns[-1] == 280 // 8 - 1
    assert abs(size[12, 20] - np.log2(16 / 12)) < 1e-3 and counts.all()


def test_scoring():
    assert distance("kitten", "sitting") == 3 and distance("", "ab") == 2
    assert plain("“Ø 5 mm” — 10⁻³") == '"Ø 5 mm" - 10-3'
    assert to_charset("ﬁt −5 μm") == "fit -5 µm"
    scores = np.zeros((7, len(CHARSET) + 1))
    for t, c in enumerate([0, 5, 5, 0, 5, 7, 0]):
        scores[t, c] = 1
    assert best_path(scores) == (CHARSET[4] * 2 + CHARSET[6]).strip()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
