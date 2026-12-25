# SPDX-License-Identifier: Apache-2.0
"""Finds the rows, columns and cells of a table from the places of its words.

1. Lines at the same height make a band.
2. A rule, learned from true tables, says for each gap between two words of a band whether a column
   ends there.
3. The columns are the fewest that part all these gaps.
4. More rules say whether a band goes on with the row above, as where a cell has several lines. They
   look twice: the second time they see what was said of the bands around.
5. The last rule says whether a row is a head.

`src/tables.rs` is the fast version, and gives the same cells.
"""

import math
import re
from dataclasses import dataclass, field, replace

import numpy as np

from . import spans
from .devanagari import plain
from .structure import NOTHING, is_caption


@dataclass
class Word:
    line: int
    at: int  # its number in the line
    x0: float
    x1: float
    text: str
    weight: float
    y: float


@dataclass
class Band:
    y: float
    height: float
    words: list[Word] = field(default_factory=list)


def is_drawn(word: Word, y: float, height: float, rules) -> bool:
    """Whether a bar that was read as text is a line of the table."""
    near = 0.35 * height
    return word.text == "|" and any(not is_level and word.x0 - near < at < word.x1 + near and a < y < b for is_level, (a, b, at) in rules)


def bands_of(look, inside) -> list[Band]:
    lines = look["lines"]
    bands: list[Band] = []
    for i in sorted(inside, key=lambda i: (lines[i]["place"][2], i)):
        _, _, y, h = lines[i]["place"]
        words = [
            Word(i, w, word[0], word[1], text, word[2], y)
            for w, (word, text) in enumerate(zip(lines[i]["words"], plain(lines[i]["text"]).split(" ")))
        ]
        words = [word for word in words if not is_drawn(word, y, h, look["rules"])]
        if not words:
            continue
        last = bands[-1] if bands else None
        # On the same height, and in a free place.
        if last and y - last.y < 0.5 * min(h, last.height) and not any(
            words[0].x0 < o.x1 - 0.3 * h and o.x0 < words[-1].x1 - 0.3 * h for o in last.words
        ):
            last.words += words
            last.words.sort(key=lambda w: w.x0)
        else:
            bands.append(Band(y, h, words))
    return bands


@dataclass
class Gap:
    band: int
    after: int  # the number of the word before it, in the band
    x0: float
    x1: float


def gaps_of(bands: list[Band]) -> list[Gap]:
    return [
        Gap(b, w, one.x1, max(two.x0, one.x1))
        for b, band in enumerate(bands)
        for w, (one, two) in enumerate(zip(band.words, band.words[1:]))
    ]


def has_digits(text: str) -> bool:
    return any("0" <= c <= "9" for c in text)


def is_plain(words: list[Word]) -> bool:
    """Whether a piece is a whole number and nothing else. No cell has two of them below each other."""
    text = words[0].text
    is_number = has_digits(text) and all("0" <= c <= "9" or c in ".,<>=+-−%*" for c in text)
    return is_number and len(words) == 1 and text[-1] not in ".,-−"  # "2002-" goes on in the next line.


GAP_NAMES = [
    "width", "usual", "largest", "free", "crossed", "alike", "left edges", "right edges", "middles", "rule", "same line", "digits before",
    "digits after", "words before", "words after", "bands", "place", "band", "open", "small", "rank", "starts",
]  # fmt: skip


def gap_features(bands, gaps, rules) -> np.ndarray:
    n = len(bands)
    height = float(np.median([b.height for b in bands]))
    left, right = min(b.words[0].x0 for b in bands), max(b.words[-1].x1 for b in bands)
    widths = [[max(two.x0 - one.x1, 0) for one, two in zip(b.words, b.words[1:])] for b in bands]
    starts = np.array([w.x0 for b in bands for w in b.words])
    ends = np.array([w.x1 for b in bands for w in b.words])
    owner = np.array([k for k, b in enumerate(bands) for _ in b.words])
    out = np.zeros((len(gaps), len(GAP_NAMES)))
    for i, gap in enumerate(gaps):
        band = bands[gap.band]
        one, two = band.words[gap.after], band.words[gap.after + 1]
        own = sorted(widths[gap.band])
        middle = (gap.x0 + gap.x1) / 2
        # In how many other bands no word crosses the gap's best place, among those that go past it.
        best_free, best_past, best_crossed = -1.0, 0, 0
        for x in (gap.x0 + 0.15 * height, middle, gap.x1 - 0.15 * height):
            crossed = np.zeros(n, bool)
            crossed[owner[(starts < x) & (ends > x)]] = True
            before, after = np.zeros(n, bool), np.zeros(n, bool)
            before[owner[ends <= x]] = True
            after[owner[starts >= x]] = True
            past = (before & after) | crossed
            past[gap.band] = crossed[gap.band] = False
            free = (past & ~crossed).sum() / max(past.sum(), 1)
            if free > best_free:
                best_free, best_past, best_crossed = free, past.sum(), crossed.sum()
        # How many other bands have a gap that is as wide as this one and shares a place with it.
        alike = {g.band for g in gaps if g.band != gap.band and min(g.x1, gap.x1) - max(g.x0, gap.x0) > 0.1 * height and g.x1 - g.x0 > 0.7 * height}
        near = 0.35 * height
        f = {
            "width": (gap.x1 - gap.x0) / height,
            "usual": (gap.x1 - gap.x0) / max(own[(len(own) - 1) // 2], 0.1 * height),
            "largest": (gap.x1 - gap.x0) / max(own[-1], 0.1 * height),
            "free": best_free,
            "crossed": best_crossed / n,
            "alike": len(alike) / n,
            "left edges": len(set(owner[np.abs(starts - two.x0) < near])) / n,
            "right edges": len(set(owner[np.abs(ends - one.x1) < near])) / n,
            "middles": len(set(owner[np.abs((starts + ends) - (two.x0 + two.x1)) < 2 * near])) / n,
            "rule": any(not is_level and gap.x0 - near < at < gap.x1 + near and a < band.y < b for is_level, (a, b, at) in rules),
            "same line": one.line == two.line,
            "digits before": has_digits(one.text),
            "digits after": has_digits(two.text),
            "words before": gap.after,
            "words after": len(band.words) - gap.after - 2,
            "bands": n,
            "place": (middle - left) / max(right - left, 1e-3),
            "band": gap.band / n,
            "open": one.text[-1] in "([±-–,;:" or two.text[0] in ")]±%–",
            "small": "a" <= two.text[0] <= "z",
            "rank": sum(w > gap.x1 - gap.x0 for w in own),
            "starts": best_past / n,
        }
        out[i] = [f[name] for name in GAP_NAMES]
    return out


def valleys(cuts: list[float], pieces: list[tuple[float, float]], height: float) -> list[float]:
    """More places to cut: free ones inside a column, where no band has words on both sides. That is
    so if the cells of a row stand at different heights."""
    out = []
    for left, right in zip([-np.inf, *cuts], [*cuts, np.inf]):
        own = sorted((a, b) for a, b in pieces if a > left - 0.3 * height and b < right + 0.3 * height)
        end = -np.inf
        for i, (a, b) in enumerate(own):
            if min(i, len(own) - i) >= 2 and a - end > 0.6 * height:
                out.append((a + end) / 2)
            end = max(end, b)
    return sorted(cuts + out)


def cuts_of(gaps: list[Gap], is_border: list[bool], bands: list[Band]) -> list[float]:
    """The fewest places that part all gaps where a column ends, from left to right."""
    height = float(np.median([b.height for b in bands]))
    open_gaps = sorted(((g.x1, g.x0) for g, is_ in zip(gaps, is_border) if is_))
    cuts: list[float] = []
    groups: list[list[float]] = []  # the place that all gaps of a group share
    for x1, x0 in open_gaps:
        for group in reversed(groups):
            # Boxes of words may reach a little further than their letters.
            if min(group[1], x1) - max(group[0], x0) > -0.1 * height:
                group[0], group[1] = max(group[0], x0), min(group[1], x1)
                break
        else:
            groups.append([x0, x1])
    words = [w for b in bands for w in b.words]
    for a, b in sorted(groups):
        places = [a + (b - a) * k / 8 for k in range(9)]
        crossed = [sum(w.x0 < x < w.x1 for w in words) for x in places]
        least = min(crossed)
        good = [x for x, c in zip(places, crossed) if c == least]
        cuts.append(good[len(good) // 2])
    borders = {(g.band, g.after) for g, is_ in zip(gaps, is_border) if is_}
    pieces = []
    for b, band in enumerate(bands):
        first = 0
        for w in range(len(band.words)):
            if w + 1 == len(band.words) or (b, w) in borders:
                pieces.append((band.words[first].x0, band.words[w].x1))
                first = w + 1
    return valleys(cuts, pieces, height)


@dataclass
class Piece:
    """Words of a band that are in one cell."""

    first: int
    last: int
    column: int
    columns: int


def pieces_of(band: Band, border_after: list[bool], cuts: list[float]) -> list[Piece]:
    pieces, first = [], 0
    for w in range(len(band.words)):
        if w + 1 < len(band.words) and not border_after[w]:
            continue
        x0, x1 = band.words[first].x0, band.words[w].x1
        slack = min(0.4 * band.height, 0.3 * (x1 - x0))
        column = sum(cut < x0 + slack for cut in cuts)
        end = sum(cut < x1 - slack for cut in cuts)
        if pieces:  # Never in a column that is taken.
            column = max(column, pieces[-1].column + pieces[-1].columns)
        if column > len(cuts):  # No column is left, as where words overlap or are as thin as a dot.
            pieces[-1].last, first = w, w + 1
            continue
        pieces.append(Piece(first, w, column, max(end - column + 1, 1)))
        first = w + 1
    return pieces


ROW_NAMES = [
    "step", "usual step", "rule", "shared", "only above", "only below", "first above", "first below", "small starts", "digits", "digits above",
    "ends open", "share", "height", "weight", "weight above", "band", "bands", "columns", "step below", "wide", "capital first", "whole rule", "bracket",
    "least step", "indent", "room", "wraps", "numbers", "with first", "filled", "rank", "step before", "step after",
    "far step", "far least", "far numbers", "far plain", "far bands",
]  # fmt: skip


def row_features(bands, pieces, columns: int, rules) -> np.ndarray:
    """For each band but the first what tells whether it goes on with the row above."""
    n = len(bands)
    out = np.zeros((max(n - 1, 0), len(ROW_NAMES)))
    if n < 2:
        return out
    steps = [b.y - a.y for a, b in zip(bands, bands[1:])]
    usual = sorted(steps)[(len(steps) - 1) // 2]
    least = sorted(steps)[len(steps) // 10]
    height = float(np.median([b.height for b in bands]))
    left, right = min(b.words[0].x0 for b in bands), max(b.words[-1].x1 for b in bands)
    weights = [sum(w.weight for w in b.words) / len(b.words) for b in bands]
    usual_weight = max(float(np.median(weights)), 1e-3)
    places = [{p.column + k: p for p in own for k in range(p.columns)} for own in pieces]
    ranks = {i: rank for rank, i in enumerate(sorted(range(n - 1), key=lambda i: steps[i]))}
    ends = [[math.inf, -math.inf] for _ in range(columns)]
    for band, own in zip(bands, pieces):
        for p in own:
            if p.columns == 1:
                x0, x1 = ends[p.column]
                ends[p.column] = [min(x0, band.words[p.first].x0), max(x1, band.words[p.last].x1)]
    for i in range(1, n):
        one, two = bands[i - 1], bands[i]
        a, b = places[i - 1], places[i]
        # A text goes on in the next line only if that line's first word had no room in this one.
        rooms, numbers = [], 0
        for k in b:
            if k in a and a[k].columns == b[k].columns == 1:
                start, next_ = one.words[a[k].first], two.words[b[k].first]
                wanted = one.words[a[k].last].x1 - start.x0 + 0.3 * height + next_.x1 - next_.x0
                rooms.append((ends[k][1] - ends[k][0] - wanted) / height)
                numbers += has_digits(start.text) and has_digits(next_.text)
        shared = [k for k in b if k in a]
        between = [end - start for is_level, (start, end, at) in rules if is_level and one.y < at < two.y]
        starts = [two.words[p.first].text for p in pieces[i]]
        # The next band above with something in the same columns. Between them may stand the second line of
        # a label, which says nothing about the numbers beside it.
        far = next((j for j in range(i - 1, max(i - 10, -1), -1) if any(k in b for k in places[j])), None)
        far_step = far_numbers = far_plain = -1.0
        if far is not None:
            c, other = places[far], bands[far]
            far_step, both = two.y - other.y, [k for k in b if k in c]
            far_numbers = sum(has_digits(other.words[c[k].first].text) and has_digits(two.words[b[k].first].text) for k in both) / len(both)
            texts = [(other.words[c[k].first : c[k].last + 1], two.words[b[k].first : b[k].last + 1]) for k in both]
            far_plain = sum(is_plain(above) and is_plain(below) for above, below in texts) / len(both)
        f = {
            "step": steps[i - 1] / height,
            "usual step": steps[i - 1] / max(usual, 1e-3),
            "least step": steps[i - 1] / max(least, 1e-3),
            "rule": max(between, default=0) > 0,
            "whole rule": max(between, default=0) / max(right - left, 1e-3),
            "shared": len(shared) / columns,
            "only above": len([k for k in a if k not in b]) / columns,
            "only below": len([k for k in b if k not in a]) / columns,
            "first above": 0 in a,
            "first below": 0 in b,
            "small starts": sum("a" <= t[0] <= "z" for t in starts) / len(starts),
            "bracket": sum(t[0] in "(±)" for t in starts) / len(starts),
            "capital first": 0 in b and "A" <= two.words[0].text[0] <= "Z",
            "digits": sum(has_digits(t) for t in starts) / len(starts),
            "digits above": sum(has_digits(one.words[p.first].text) for p in pieces[i - 1]) / len(pieces[i - 1]),
            "ends open": sum(one.words[a[k].last].text[-1] in "-,(/&" for k in shared) / max(len(shared), 1),
            "share": len(two.words) / len(one.words),
            "height": two.height / one.height,
            "weight": weights[i] / usual_weight,
            "weight above": weights[i - 1] / usual_weight,
            "band": i,
            "bands": n,
            "columns": columns,
            "step below": steps[i] / height if i < n - 1 else 9.0,
            "wide": max((two.words[p.last].x1 - two.words[p.first].x0) for p in pieces[i]) / max(right - left, 1e-3),
            "indent": (two.words[0].x0 - one.words[0].x0) / height,
            "room": min(rooms, default=-9.0),
            "wraps": sum(room > 0.5 for room in rooms) / len(rooms) if rooms else -1.0,
            "numbers": numbers / max(len(rooms), 1),
            "with first": sum(0 in own for own in places) / n,
            "filled": sum(len(own) for own in places) / (n * columns),
            "rank": ranks[i - 1] / max(n - 2, 1),
            "step before": steps[i - 1] / max(steps[i - 2], 1e-3) if i > 1 else -1.0,
            "step after": steps[i - 1] / max(steps[i], 1e-3) if i < n - 1 else -1.0,
            "far step": far_step / height if far is not None else -1.0,
            "far least": far_step / max(least, 1e-3) if far is not None else -1.0,
            "far numbers": far_numbers,
            "far plain": far_plain,
            "far bands": i - far if far is not None else 0,
        }
        out[i - 1] = [f[name] for name in ROW_NAMES]
    return out


def again_features(features, scores) -> np.ndarray:
    """The same bands with what the first trees say of them, of the two before and after, and of all."""
    n = len(scores)
    padded = np.concatenate([[NOTHING] * 2, scores, [NOTHING] * 2]).astype(float)
    near = np.stack([padded[k : n + k] for k in range(5)], axis=1)
    whole = [np.mean(scores > 0), np.max(scores), np.min(scores)] if n else [0.0] * 3
    return np.hstack([features, near, np.tile(whole, (n, 1))])


def keep_apart(features, scores) -> list[bool]:
    """Which bands but the first go on with the row above. Between two numbers that stand below each other
    a row ends, and that is where it's most likely."""
    plain, back = ROW_NAMES.index("far plain"), ROW_NAMES.index("far bands")
    goes_on = [bool(score > 0) for score in scores]
    for i, look in enumerate(features):
        between = range(i + 1 - int(look[back]), i + 1)
        if look[plain] >= 0.5 and all(goes_on[k] for k in between):
            goes_on[min(between, key=lambda k: scores[k])] = False
    return goes_on


HEAD_NAMES = [
    "row", "rows", "weight", "digits", "filled", "first", "rule below", "rule above", "rules", "spans", "digits below", "weight below",
    "columns", "small", "lines",
]  # fmt: skip


def head_features(bands, pieces, rows: list[list[int]], columns: int, rules) -> np.ndarray:
    """For each row, given as its bands, what tells whether it is a head."""
    left, right = min(b.words[0].x0 for b in bands), max(b.words[-1].x1 for b in bands)
    whole = [at for is_level, (a, b, at) in rules if is_level and b - a > 0.6 * (right - left)]
    weights = [np.mean([w.weight for k in row for w in bands[k].words]) for row in rows]
    usual = max(float(np.median(weights)), 1e-3)

    def digits(row):
        cells = [bands[k].words[p.first].text for k in row for p in pieces[k]]
        return sum(has_digits(t) for t in cells) / len(cells)

    out = np.zeros((len(rows), len(HEAD_NAMES)))
    for i, row in enumerate(rows):
        top, bottom = bands[row[0]].y, bands[row[-1]].y
        before = bands[row[0] - 1].y if row[0] else top - 3 * bands[0].height
        after = bands[row[-1] + 1].y if row[-1] + 1 < len(bands) else bottom + 3 * bands[-1].height
        filled = {p.column + k for b in row for p in pieces[b] for k in range(p.columns)}
        cells = [bands[k].words[p.first].text for k in row for p in pieces[k]]
        later = range(i + 1, len(rows))
        f = {
            "row": i, "rows": len(rows), "weight": weights[i] / usual, "digits": digits(row), "filled": len(filled) / columns, "first": 0 in filled,
            "rule below": any(bottom < at < after for at in whole), "rule above": any(before < at < top for at in whole), "rules": min(len(whole), 20),
            "spans": sum(p.columns > 1 for b in row for p in pieces[b]), "digits below": np.mean([digits(rows[k]) for k in later]) if i + 1 < len(rows) else 0,
            "weight below": np.mean([weights[k] for k in later]) / usual if i + 1 < len(rows) else 0, "columns": columns,
            "small": sum("a" <= t[0] <= "z" for t in cells) / len(cells), "lines": len(row),
        }  # fmt: skip
        out[i] = [f[name] for name in HEAD_NAMES]
    return out


@dataclass
class Cell:
    row: int
    column: int
    columns: int
    is_head: bool
    words: list[Word]
    rows: int = 1


@dataclass
class Grid:
    rows: int
    columns: int
    cells: list[Cell]


def pieces_by(bands: list[Band], gaps: list[Gap], is_border) -> tuple[list[float], list[list[Piece]]]:
    cuts = cuts_of(gaps, is_border, bands)
    after = [[False] * len(band.words) for band in bands]
    for gap, is_ in zip(gaps, is_border):
        after[gap.band][gap.after] = bool(is_)
    return cuts, [pieces_of(band, own, cuts) for band, own in zip(bands, after)]


def rows_by(goes_on) -> list[list[int]]:
    rows = [[0]]
    for i, is_same in enumerate(goes_on):
        if is_same:
            rows[-1].append(i + 1)
        else:
            rows.append([i + 1])
    return rows


def grid_of(bands, pieces, rows, heads, cuts, rules) -> Grid:
    cells, columns = [], len(cuts) + 1
    for r, row in enumerate(rows):
        own: dict[int, Cell] = {}
        for band in row:
            for piece in pieces[band]:
                words = bands[band].words[piece.first : piece.last + 1]
                if piece.column in own:
                    own[piece.column].words += words
                    own[piece.column].columns = max(own[piece.column].columns, piece.columns)
                else:
                    own[piece.column] = Cell(r, piece.column, piece.columns, bool(heads[r]), words)
        if len(own) == 1 and 0 in own and own[0].columns > 1:  # The title of a part of the table.
            own[0].columns = columns
        last = columns
        for column in sorted(own, reverse=True):  # No two cells in one place.
            own[column].columns = min(own[column].columns, last - column)
            last = column
        cells += [own[column] for column in sorted(own)]
    grid = Grid(len(rows), columns, cells)
    spans.stretch(grid, bands, rows, cuts, rules)
    return grid


def find_grid(look, inside, forests) -> Grid | None:
    """The cells of a table from the numbers of its lines, or None if it has only one column."""
    bands = bands_of(look, inside)
    gaps, rules = gaps_of(bands), look["rules"]
    if not gaps:
        return None
    is_border = forests["gaps"].scores(gap_features(bands, gaps, rules))[:, 0] > 0
    cuts, pieces = pieces_by(bands, gaps, is_border)
    columns = len(cuts) + 1
    if columns == 1:
        return None
    goes_on = []
    if len(bands) > 1:
        features = row_features(bands, pieces, columns, rules)
        again = again_features(features, forests["rows"].scores(features)[:, 0])
        goes_on = keep_apart(features, forests["again"].scores(again)[:, 0])
    rows = rows_by(goes_on)
    heads = forests["heads"].scores(head_features(bands, pieces, rows, columns, rules))[:, 0] > 0
    # Heads are on top, and there is something below them.
    count = next((i for i, is_ in enumerate(heads) if not is_), 0)
    return grid_of(bands, pieces, rows, [i < count for i in range(len(rows))], cuts, rules)


def split_title(look, inside, grid: Grid) -> tuple[list[int], list[int]]:
    """Takes the rows with a table's title out of its grid, if they are at its top. Gives the numbers
    of the title's lines and of all others."""
    start = plain(look["lines"][grid.cells[0].words[0].line]["text"]).split(" ")
    is_title = is_caption(start[0]) and len(start) > 1 and re.search("[0-9]", start[1])
    narrow = [c.row for c in grid.cells if c.columns < grid.columns]
    count = min(narrow, default=0) if is_title else 0
    title = {w.line for c in grid.cells if c.row < count for w in c.words}
    grid.cells = [replace(c, row=c.row - count) for c in grid.cells if c.row >= count]
    grid.rows -= count
    return [i for i in inside if i in title], [i for i in inside if i not in title]


def neighbors_in(cells: dict[tuple[int, int], tuple[str, int, int]]):
    """Which texts stand beside and below each other, as (text, text, direction). Empty cells are
    passed over. `cells` has the text, the rows and the columns of each."""
    from collections import Counter

    found, at = Counter(), {}
    for (r, c), (_, rows, columns) in cells.items():
        at |= {(r + a, c + b): (r, c) for a in range(rows) for b in range(columns)}
    last_row, last_column = (max((k[i] for k in at), default=0) for i in (0, 1))
    for (r, c), (text, rows, columns) in cells.items():
        beside = {next(((r + a, k) for k in range(c + columns, last_column + 1) if (r + a, k) in at), None) for a in range(rows)}
        below = {next(((k, c + b) for k in range(r + rows, last_row + 1) if (k, c + b) in at), None) for b in range(columns)}
        for direction, places in enumerate((beside, below)):
            for other in {at[p] for p in places if p}:
                found[text, cells[other][0], direction] += 1
    return found
