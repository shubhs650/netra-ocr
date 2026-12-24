# SPDX-License-Identifier: Apache-2.0
"""Lets the cells of a table reach over several rows and columns, where the lines that are drawn in it
say so. Without lines, only titles in the head reach over several columns.

`src/spans.rs` is the fast version, and gives the same cells.
"""

import numpy as np


def stretch(grid, bands, rows, cuts, rules):
    """Lets cells reach over several columns and rows, where the lines of the table say so."""
    left, right = min(b.words[0].x0 for b in bands), max(b.words[-1].x1 for b in bands)
    sides = [left, *cuts, right]
    middles = [(a + b) / 2 for a, b in zip(sides, sides[1:])]
    height = float(np.median([b.height for b in bands]))
    at = {}  # the cell in each place
    for cell in grid.cells:
        at |= {(cell.row, cell.column + k): cell for k in range(cell.columns)}
    levels = levels_of(grid, bands, rows, rules, at)
    widen(grid, bands, rows, rules, sides, middles, at, levels)
    group(grid, at, height)
    is_open = []  # for each row whether each column goes on from the row above
    for r in range(1, grid.rows):
        own = [not any(a < x < b for a, b in levels[r]) for x in middles]
        beside = [at[r, c].words[0].y for c in range(grid.columns) if not own[c] and (r, c) in at]
        for c in range(grid.columns):
            # A text at the height of the others is in a cell of its own, and its line was missed.
            if (r - 1, c) in at and (r, c) in at and any(abs(at[r, c].words[0].y - y) < 0.2 * height for y in beside):
                own[c] = False
        is_open.append(own if not all(own) else [False] * grid.columns)
    is_ruled = sum(any(own) or bool(levels[r + 1]) for r, own in enumerate(is_open)) >= 0.7 * (grid.rows - 1)
    heads = {c.row for c in grid.cells if c.is_head}

    def takes(cell, r):
        """Whether the cell may go on in the row `r`, which is the one after its last or its own."""
        columns = range(cell.column, cell.column + cell.columns)
        return (is_ruled or r in heads) and all(is_open[r - 1][k] for k in columns)

    def is_free(cell, r):
        return all((r, k) not in at for k in range(cell.column, cell.column + cell.columns))

    for cell in list(grid.cells):
        above = at.get((cell.row - 1, cell.column))
        if is_ruled and above and above.columns == cell.columns == 1 and takes(cell, cell.row):
            above.words = above.words + cell.words
            above.rows = cell.row + 1 - above.row
            at[cell.row, cell.column] = above
            grid.cells.remove(cell)
            cell = above
        while (r := cell.row + cell.rows) < grid.rows and takes(cell, r) and is_free(cell, r):
            at |= {(r, cell.column + k): cell for k in range(cell.columns)}
            cell.rows += 1
    for cell in grid.cells:
        while cell.row and takes(cell, cell.row) and is_free(cell, cell.row - 1):
            cell.row, cell.rows = cell.row - 1, cell.rows + 1
            at |= {(cell.row, cell.column + k): cell for k in range(cell.columns)}
    grid.cells.sort(key=lambda x: (x.row, x.column))


def levels_of(grid, bands, rows, rules, at) -> list[list[tuple[float, float]]]:
    """The lines above each row: between the texts of the columns that have some in both rows."""
    levels = [[]]
    for r in range(1, grid.rows):
        both = [(at[r - 1, c].words[-1].y, at[r, c].words[0].y) for c in range(grid.columns) if (r - 1, c) in at and (r, c) in at]
        top = max((a for a, _ in both), default=bands[rows[r - 1][-1]].y)
        bottom = min((b for _, b in both), default=bands[rows[r][0]].y)
        levels.append([(a, b) for is_level, (a, b, y) in rules if is_level and top < y < bottom])
    return levels


def widen(grid, bands, rows, rules, sides, middles, at, levels):
    """Lets cells reach over columns: where an upright line is missing in their row only, or where a
    line below them covers several columns."""
    n = grid.columns
    has_line = np.zeros((grid.rows, n + 1), bool)  # on the left of each column
    has_line[:, 0] = has_line[:, n] = True
    for r, row in enumerate(rows):
        y = (bands[row[0]].y + bands[row[-1]].y) / 2
        for is_level, (a, b, x) in rules:
            if not is_level and a < y < b:
                k = sum(m < x for m in middles)
                if 0 < k < n:
                    has_line[r, k] = True
    is_usual = has_line.mean(axis=0) >= 0.5
    for cell in grid.cells:
        r = cell.row

        def take(k):
            at[r, k] = cell

        while (k := cell.column + cell.columns) < n and is_usual[k] and not has_line[r, k] and (r, k) not in at:
            take(k)
            cell.columns += 1
        first = cell.column
        while first and is_usual[first] and not has_line[r, first] and (r, first - 1) not in at:
            first -= 1
        # Only a text in the middle of its cell has free places on its left.
        text = (min(w.x0 for w in cell.words) + max(w.x1 for w in cell.words)) / 2
        last = cell.column + cell.columns
        if first < cell.column and abs(text - (sides[first] + sides[last]) / 2) < 0.1 * (sides[last] - sides[first]):
            for k in range(first, cell.column):
                take(k)
            cell.column, cell.columns = first, last - first
        if r + 1 == grid.rows:
            continue
        for a, b in levels[r + 1]:
            own = [k for k in range(n) if a < middles[k] < b]
            if not own or len(own) == n or not set(range(cell.column, cell.column + cell.columns)) < set(own):
                continue
            if all(any(x < m < y for x, y in levels[r + 1]) for m in middles):
                continue  # Pieces of one line.
            is_free = all(at.get((r, k), cell) is cell for k in own) and not has_line[r, own[1:]].any()
            if is_free and len({id(at[r + 1, k]) for k in own if (r + 1, k) in at}) > 1:
                for k in own:
                    take(k)
                cell.column, cell.columns = own[0], len(own)


def edges_of(cell) -> tuple[float, float]:
    return min(w.x0 for w in cell.words), max(w.x1 for w in cell.words)


def group(grid, at, height):
    """Lets a title in a head reach over the free columns beside it, if it stands in the middle of the
    texts below them all. The first column names the rows, so it is never one of them."""
    for r in sorted({c.row for c in grid.cells if c.is_head}):
        below = [[edges_of(c) for c in grid.cells if c.row > r and c.column == k and c.columns == 1] for k in range(grid.columns)]
        usual = {k: np.median(edges, axis=0) for k, edges in enumerate(below) if edges}
        for cell in [cell for cell in grid.cells if cell.row == r]:
            first, last = cell.column, cell.column + cell.columns
            low, high = first, last
            while low > 1 and (r, low - 1) not in at and low - 1 in usual:
                low -= 1
            while high < grid.columns and (r, high) not in at and high in usual:
                high += 1
            if high - low == cell.columns or first not in usual or last - 1 not in usual:
                continue
            x0, x1 = edges_of(cell)

            def off(a, b):
                return abs((x0 + x1) / 2 - (usual[a][0] + usual[b - 1][1]) / 2)

            best, new = min(height, off(first, last) - height), None
            for a in range(low, first + 1):
                for b in range(last, high + 1):
                    if b - a > last - first and off(a, b) < best:
                        best, new = off(a, b), (a, b)
            if new:
                cell.column, cell.columns = new[0], new[1] - new[0]
                at |= {(r, c): cell for c in range(*new)}
