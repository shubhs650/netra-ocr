# SPDX-License-Identifier: Apache-2.0
"""True rows and columns of tables, for the words that the engine reads in them."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .jats import plain_words


@dataclass(frozen=True)
class Spot:
    row: int
    column: int
    rows: int = 1
    columns: int = 1
    is_head: bool = False


@dataclass
class TrueTable:
    words: dict[tuple[int, int], Spot]  # by line and word
    lines: list[int]  # all lines inside, some of which may have no true cell


def _finish(look, words) -> TrueTable | None:
    lines = look["lines"]
    own = sorted({i for i, _ in words})
    if len(own) < 4 or len({s.row for s in words.values()}) < 2 or len({s.column for s in words.values()}) < 2:
        return None
    place = [lines[i]["place"] for i in own]
    h = sorted(p[3] for p in place)[len(place) // 2]
    x0, x1 = min(p[0] for p in place) - h, max(p[1] for p in place) + h
    y0, y1 = min(p[2] for p in place) - 0.4 * h, max(p[2] for p in place) + 0.4 * h
    inside = [
        i for i, line in enumerate(lines)
        if x0 <= line["place"][0] and line["place"][1] <= x1 and y0 <= line["place"][2] <= y1
    ]  # fmt: skip
    count = sum(len(lines[i]["words"]) for i in inside)
    # Words that aren't in the file are often in another table, or the file's table is another one.
    return TrueTable(words, inside) if len(words) >= 0.85 * count else None


def is_whole(look, units, words) -> bool:
    """Whether nearly all cells have all their words, and rows and columns are where they should be."""
    found, rows, columns = defaultdict(int), defaultdict(list), defaultdict(list)
    for line, word, u in words:
        found[u] += len(plain_words(look["lines"][line]["text"].split(" ")[word]))
        cell = units[u].cell
        if cell.row_span == 1:
            rows[cell.row].append(look["lines"][line]["place"][2])
        if cell.column_span == 1:
            columns[cell.cell].append(sum(look["lines"][line]["words"][word][:2]))
    if not rows or not columns:
        return False
    table = units[words[0][2]].cell.table
    cells = [
        u for u, unit in enumerate(units)
        if unit.cell and unit.cell.table == table and unit.words and min(rows) <= unit.cell.row <= max(rows)
    ]  # fmt: skip
    good = sum(abs(found[u] - len(units[u].words)) <= 0.1 * len(units[u].words) for u in cells)
    middles = [[sorted(v)[len(v) // 2] for _, v in sorted(x.items())] for x in (rows, columns)]
    return good >= 0.85 * len(cells) and all(m == sorted(m) for m in middles)


ROUNDS = 3
FAR = 20  # in heights of a line; more is no worse
MOST_PLACES = 200
SPACE = 0.6  # between words of a cell, at most
NEXT = 2.2  # as far as a cell's next line, as `settled` measures it


def settled(look, units, words):
    """Gives words that stand in several cells of a table to the nearest ones, and those that stand alone
    in the middle of another cell to that one. The file's words were found on the page by their order,
    which goes wrong where cells have several lines, or where a word was misread as another one."""
    lines = look["lines"]
    spots = [(*lines[i]["words"][w][:2], lines[i]["place"][2], lines[i]["place"][3]) for i, w, _ in words]
    owners = [u for *_, u in words]
    same = defaultdict(list)
    for k, (i, w, _) in enumerate(words):
        same[tuple(plain_words(lines[i]["text"].split(" ")[w]))].append(k)
    # Each cell takes a word as often as it has it.
    table, slots = units[owners[0]].cell.table, defaultdict(list)
    for u, unit in enumerate(units):
        if unit.cell and unit.cell.table == table:
            for word in unit.words:
                slots[word].append(u)
    same = [(own, slots[text[0]]) for text, own in same.items() if len(text) == 1]
    same = [(own, places) for own, places in same if len(set(places)) > 1 and len(own) <= len(places) <= MOST_PLACES]
    height = np.median([spot[3] for spot in spots])

    def apart(a, b):
        return min((max(a[0] - b[1], b[0] - a[1], 0) + 1.5 * abs(a[2] - b[2])) / height, FAR)

    for _ in range(ROUNDS):
        members, rows, columns = defaultdict(list), defaultdict(list), defaultdict(list)
        for k, u in enumerate(owners):
            members[u].append(k)
            cell = units[u].cell
            if cell.row_span == 1:
                rows[cell.row].append(spots[k][2])
            if cell.column_span == 1:
                columns[cell.cell].append((spots[k][0] + spots[k][1]) / 2)
        rows, columns = ({at: np.median(v) for at, v in x.items()} for x in (rows, columns))

        def cost(k, u, group):
            others = [spots[q] for q in members[u] if q not in group]
            if others:
                return min(apart(spots[k], other) for other in others)
            cell, (x0, x1, y, _) = units[u].cell, spots[k]
            x, y = columns.get(cell.cell, (x0 + x1) / 2) - (x0 + x1) / 2, rows.get(cell.row, y) - y
            return min((abs(x) + 1.5 * abs(y)) / height, FAR)

        changed = False
        for group, places in same:
            inside = set(group)
            each = {u: [cost(k, u, inside) for k in group] for u in {*places, *(owners[k] for k in group)}}
            costs = np.array([each[u] for u in places]).T
            order = linear_sum_assignment(costs)[1]
            if costs[range(len(group)), order].sum() < sum(each[owners[k]][n] for n, k in enumerate(group)) - 1:
                changed = True
                for k, j in zip(group, order):
                    owners[k] = places[j]
        if not changed:
            break
    for _ in range(ROUNDS):
        changed = False
        for k, spot in enumerate(spots):
            near = [q for q, other in enumerate(spots) if q != k and apart(spot, other) < NEXT]
            if any(owners[q] == owners[k] for q in near):
                continue
            beside = {owners[q] for q in near if abs(spots[q][2] - spot[2]) < 0.4 * height and apart(spot, spots[q]) < SPACE + 0.6}
            beside = {u for u in beside if min(max(spots[q][0] - spot[1], spot[0] - spots[q][1]) for q in near if owners[q] == u) < SPACE * height}
            if len(beside) == 1:
                owners[k], changed = beside.pop(), True
        if not changed:
            break
    return [(i, w, u) for (i, w, _), u in zip(words, owners)]


def from_article(look, units, table_words) -> list[TrueTable]:
    out = []
    for words in table_words.values():
        words = settled(look, units, words)
        if not is_whole(look, units, words):
            continue
        spots = {}
        for line, word, u in words:
            c = units[u].cell
            spots[line, word] = Spot(c.row, c.cell, c.row_span, c.column_span, c.is_head)
        table = _finish(look, spots)
        if table:
            out.append(table)
    return out


def from_tags(look, page, word_elements) -> list[TrueTable]:
    """The tables of a tagged page. `word_elements` has the element of each word of each line."""
    rows = defaultdict(list)  # table: its rows
    cells = defaultdict(list)  # row: its cells
    for i, element in enumerate(page.elements):
        if element.kind not in ("TR", "TD", "TH"):
            continue
        path = page.path(i)[1:]
        want = "Table" if element.kind == "TR" else "TR"
        over = next((p for p in path if page.elements[p].kind == want), None)
        if over is not None:
            (rows if want == "Table" else cells)[over].append(i)
    spots = {}  # cell: its table and its spot
    for table, own in rows.items():
        taken, widths = set(), set()
        for r, row in enumerate(own):
            c = 0
            for cell in cells[row]:
                e = page.elements[cell]
                while (r, c) in taken:
                    c += 1
                taken |= {(r + a, c + b) for a in range(e.row_span) for b in range(e.column_span)}
                spots[cell] = (table, Spot(r, c, e.row_span, e.column_span, e.kind == "TH"))
                c += e.column_span
            widths.add(max((b for a, b in taken if a == r), default=-1))
        if len(widths) > 1:  # Some empty cells aren't in the file.
            for row in own:
                for cell in cells[row]:
                    spots.pop(cell, None)
    words = defaultdict(dict)
    for line, elements in enumerate(word_elements):
        for w, element in enumerate(elements):
            cell = next((p for p in page.path(element) if p in spots), None) if element >= 0 else None
            if cell is not None:
                table, spot = spots[cell]
                words[table][line, w] = spot
    return [t for t in (_finish(look, w) for w in words.values()) if t]
