# SPDX-License-Identifier: Apache-2.0
"""True structure for the lines that the engine finds on pages of tagged PDFs.

The engine writes what it sees of each page with `ocr FILE --ocr-all --format look`. This gives each
of those lines a kind and the unit that it belongs to, such as one paragraph or one item of a list,
from the words of the PDF that stand in the line's box.
"""

import json
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .tags import read_tags

DPI = 200
KINDS = ("text", "heading", "item", "caption", "note", "table", "contents", "formula", "figure", "none")
HEADINGS = {"H": 1, "Title": 1, **{f"H{i}": i for i in range(1, 7)}}
# What a line is by the innermost of these elements that it is in.
INNER = {
    "Caption": "caption", "LI": "item", "TOCI": "contents", "TOC": "contents", "Note": "note", "Formula": "formula",
    "Figure": "figure", "TD": "table", "TH": "table", "FENote": "note", "Footnote": "note", "Endnote": "note",
}  # fmt: skip


@dataclass
class Cell:
    table: int
    row: int  # the number of its element
    cell: int
    row_span: int
    column_span: int
    is_head: bool


@dataclass
class Label:
    kind: str
    unit: int  # the element that is one paragraph, heading, item or cell
    level: int  # of a heading, or how deep a list is in others
    share: float  # of the line's words that say so
    cell: Cell | None = None
    size: int = 0  # words in the whole unit, where that is known


def label_of(page, number: int) -> Label:
    """The label for text that belongs to this element."""
    if number < 0:
        return Label("none", -1, 0, 1.0)
    path = page.path(number)
    kinds = [page.elements[i].kind for i in path]
    cell = None
    for at, kind in enumerate(kinds):
        if kind in ("TD", "TH"):
            row = next((path[i] for i in range(at, len(path)) if kinds[i] == "TR"), -1)
            table = next((path[i] for i in range(at, len(path)) if kinds[i] == "Table"), -1)
            one = page.elements[path[at]]
            cell = Cell(table, row, path[at], one.row_span, one.column_span, kind == "TH")
            break
    lists = kinds.count("L")
    for at, kind in enumerate(kinds):
        if kind in HEADINGS:
            return Label("heading", path[at], HEADINGS[kind], 1.0, cell)
        if kind in INNER:
            return Label(INNER[kind], path[at], lists if kind == "LI" else 0, 1.0, cell)
    # The outermost element that holds only text is the paragraph.
    unit = path[0]
    for i, kind in zip(path, kinds):
        if kind in ("P", "BlockQuote", "Quote", "BibEntry", "Code"):
            unit = i
            break
    return Label("text", unit, 0, 1.0, cell)


def pages_with_labels(document, look_file):
    """For each page of the look file: what the engine saw, a label for each line and the element of
    each of its words, or -2 for a word that the PDF doesn't have."""
    with open(look_file) as f:
        looks = [json.loads(line) for line in f]
    for look in looks:
        page = read_tags(document, look["page"], DPI)
        if not page.elements:
            continue
        boxes = np.array([w.box for w in page.words] or [[0, 0, 0, 0]], np.float64)
        x, y = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        owners = np.array([w.element for w in page.words] or [-2])
        labels, words = [], []
        for line in look["lines"]:
            x0, y0, x1, y1 = line["box"]
            inside = np.flatnonzero((x > x0 - 2) & (x < x1 + 2) & (y > y0) & (y < y1))
            if not inside.size:
                labels.append(None)
                words.append([-2] * len(line["words"]))
                continue
            some = [label_of(page, int(k)) for k in owners[inside]]
            votes = Counter((s.kind, s.unit) for s in some)
            (kind, unit), count = votes.most_common(1)[0]
            label = next(s for s in some if (s.kind, s.unit) == (kind, unit))
            label.share = count / len(some)
            labels.append(label)
            # The words of the line by their places along it.
            left, right = line["place"][:2]
            scale = (x1 - x0) / max(right - left, 1e-6)
            of_words = []
            for word in line["words"]:
                a, b = x0 + (word[0] - left) * scale, x0 + (word[1] - left) * scale
                near = inside[(x[inside] > a - 2) & (x[inside] < b + 2)]
                of_words.append(int(owners[near[0]]) if near.size else -2)
            words.append(of_words)
        yield page, look, labels, words
