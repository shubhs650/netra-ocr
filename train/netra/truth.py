# SPDX-License-Identifier: Apache-2.0
"""Brings the labels of both sources, `labels.py` and `jats.py`, to what the engine should say."""

import re

import numpy as np

KINDS = ("text", "heading", "item", "caption", "note", "table", "contents", "formula", "loose")
UNSURE = -1
TABLES = 1_000_000  # added to the number of a table, which is the unit of all lines in it


def drop_strays(lines, labels):
    """Forgets the labels of single words that stand in a longer text, unless a neighbor does, too."""
    out = list(labels)
    for i, label in enumerate(labels):
        count = len(lines[i]["text"].split(" "))
        if label is None or label.unit < 0 or label.cell or count > 5 or count >= 0.7 * label.size:
            continue
        x0, x1, y, h = lines[i]["place"]

        def is_beside(j):
            a, b, other, _ = lines[j]["place"]
            return labels[j] is not None and labels[j].unit == label.unit and abs(other - y) < 2.5 * h and a < x1 and b > x0

        if not any(is_beside(j) for j in range(max(0, i - 3), min(len(labels), i + 4)) if j != i):
            out[i] = None
    return out


def settle(look, labels, is_article: bool, has_drawn_tables: bool = False):
    """For each line of a page its kind, or UNSURE, and the number of its unit, or -1."""
    lines = look["lines"]
    n = len(lines)
    if is_article:
        labels = drop_strays(lines, labels)
    kinds, units = np.full(n, UNSURE), np.full(n, -1)
    x0, x1, y, h = np.array([line["place"] for line in lines], float).reshape(n, 4).T
    found = [label.kind if label else "-" for label in labels]
    has_figure = "caption" in found or "figure" in found
    counts = [len(line["text"].split(" ")) for line in lines]
    tables = {}
    for i, label in enumerate(labels):
        if label is not None and label.cell is not None and label.share > 0.5:
            tables.setdefault(label.cell.table, []).append(i)
    frames = {
        k: (x0[t].min(), y[t].min(), x1[t].max(), y[t].max()) for k, t in tables.items() if len(t) >= 6
    }  # fmt: skip
    for i, label in enumerate(labels):
        kind = found[i]
        if kind in ("-", "none"):
            around = [t for t, (a, b, c, d) in frames.items() if a - 2 < (x0[i] + x1[i]) / 2 < c + 2 and b - 2 < y[i] < d + 2]
            if around:
                kinds[i], units[i] = KINDS.index("table"), TABLES + around[0]
            elif any(a < x1[i] and x0[i] < c and b - 4 * h[i] < y[i] < d + 4 * h[i] for a, b, c, d in frames.values()):
                continue  # maybe a head of the table that was read wrong
            elif is_article:
                before, after = (labels[j] if 0 <= j < n else None for j in (i - 1, i + 1))
                if before and after and before.unit == after.unit >= 0:
                    kinds[i], units[i] = KINDS.index(before.kind) if before.kind in KINDS else UNSURE, before.unit
                elif before and before.kind == "item" and re.search(r"doi|http|CrossRef|PubMed", lines[i]["text"]):
                    kinds[i], units[i] = KINDS.index("item"), before.unit
                elif has_drawn_tables or counts[i] >= 8:
                    continue  # a table that is a picture, or text with signs that XML writes in another way
                elif kind == "none" or has_figure and not any(b and b.kind in ("table", "formula") for b in (before, after)):
                    kinds[i] = KINDS.index("loose")
            elif kind == "none":
                kinds[i] = KINDS.index("loose")
        elif label.share < 0.5:
            continue
        elif kind == "figure":
            kinds[i] = KINDS.index("loose")
        else:
            kinds[i], units[i] = KINDS.index(kind), label.unit
            if label.cell is not None:
                kinds[i], units[i] = KINDS.index("table"), TABLES + label.cell.table
    return kinds, units
