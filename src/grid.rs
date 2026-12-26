// SPDX-License-Identifier: Apache-2.0

//! What the table network says: where a table's rows and columns end, which cells are merged, and
//! which rows are heads.
//!
//! The network gives ten maps, where a cell is 4 by 4 pixels of a table whose lines are 12 pixels
//! high: twice two for the bands between rows and between columns, twice two for the borders, which
//! stop where a merged cell reaches over them, one for the table's inside and one for its heads. Of
//! two maps, one is for the first half of the 4 pixels and one for the second.
//!
//! `train/netra/grids.py` is the plain version. docs/LAYOUT.md has the whole picture.

use crate::document::{Cell, Grid};
use crate::page::PageText;
use crate::tables;
use crate::tensor::Tensor;
use std::ops::Range;

const ROW_BAND: usize = 0;
const COLUMN_BAND: usize = 2;
const ROW_BORDER: usize = 4;
const COLUMN_BORDER: usize = 6;
const HEAD: usize = 9;
pub const MAPS: usize = 10;
/// Pixels of the image for one cell of the maps.
const CELL: usize = 4;
/// One cell of the maps can't say more than this.
const LIMIT: f32 = 8.0;
/// This part of a cell doesn't count.
const NEARLY: f64 = 0.01;
/// A table with more rows or columns than this isn't one.
const MOST: usize = 1000;

/// The cells of a table before any text is in them.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Bands {
    /// Where each row but the last ends and the next one starts, and the same for columns.
    pub rows: Vec<f64>,
    pub columns: Vec<f64>,
    /// The first row, the first column, the last row and the last column of each merged cell.
    pub spans: Vec<[usize; 4]>,
    /// Rows at the top that are heads.
    pub heads: usize,
}

/// The maps with rows and columns swapped, if it is for the bands between columns.
struct View<'a> {
    maps: &'a Tensor,
    is_turned: bool,
}

impl View<'_> {
    /// The score of a map in half a cell `along` the way that the bands divide, at `across`.
    fn at(&self, map: usize, along: usize, across: usize) -> f32 {
        let (y, x) = if self.is_turned { (across, along / 2) } else { (along / 2, across) };
        self.maps.get(y, x, map + along % 2).clamp(-LIMIT, LIMIT)
    }

    /// The bands as half cells, from the mean over the table. One at either end isn't between two rows.
    fn bands(&self, map: usize, along: Range<usize>, across: Range<usize>) -> Vec<Range<usize>> {
        let mut bands = Vec::new();
        let mut start = None;
        for i in along.start..along.end + 1 {
            let is_on = i < along.end && {
                let mut sum = 0.0f32;
                for k in across.clone() {
                    sum += self.at(map, i, k);
                }
                sum > 0.0
            };
            match start {
                None if is_on => start = Some(i),
                Some(first) if !is_on => {
                    if first > along.start && i < along.end {
                        bands.push(first..i);
                    }
                    start = None;
                }
                _ => {}
            }
        }
        bands
    }

    /// For each band and each strip between two bands of the other kind, whether a cell reaches over
    /// the band there.
    fn joined(&self, map: usize, bands: &[Range<usize>], edges: &[usize]) -> Vec<Vec<bool>> {
        let mut joined = Vec::with_capacity(bands.len());
        for band in bands {
            let mut own = Vec::with_capacity(edges.len());
            for pair in edges.windows(2) {
                let mut sum = 0.0f32;
                for along in band.clone() {
                    for across in pair[0]..pair[1].max(pair[0] + 1) {
                        sum += self.at(map, along, across);
                    }
                }
                own.push(sum < 0.0);
            }
            joined.push(own);
        }
        joined
    }
}

/// The middles of bands with the table's two ends, in whole cells.
fn edges(first: usize, bands: &[Range<usize>], last: usize) -> Vec<usize> {
    let mut edges = vec![first];
    edges.extend(bands.iter().map(|band| (band.start + band.end) / 4));
    edges.push(last);
    edges
}

/// `area` is where the table is, in pixels of the image, and so are the results.
pub fn decode(maps: &Tensor, [x0, y0, x1, y1]: [f64; 4]) -> Option<Bands> {
    let cell = CELL as f64;
    let span = |from: f64, to: f64, most: usize| {
        let end = ((to / cell - NEARLY).ceil().max(0.0) as usize).min(most);
        ((from / cell + NEARLY).max(0.0) as usize).min(end)..end
    };
    if maps.c != MAPS {
        return None;
    }
    let (across, down) = (span(x0, x1, maps.w), span(y0, y1, maps.h));
    if across.is_empty() || down.is_empty() {
        return None;
    }
    let (level, turned) = (View { maps, is_turned: false }, View { maps, is_turned: true });
    let rows = level.bands(ROW_BAND, 2 * down.start..2 * down.end, across.clone());
    let columns = turned.bands(COLUMN_BAND, 2 * across.start..2 * across.end, down.clone());
    if rows.len() > MOST || columns.len() > MOST {
        return None;
    }
    let row_edges = edges(down.start, &rows, down.end);
    let column_edges = edges(across.start, &columns, across.end);
    let over_rows = level.joined(ROW_BORDER, &rows, &column_edges);
    let over_columns = turned.joined(COLUMN_BORDER, &columns, &row_edges);
    let mut heads = 0;
    for pair in row_edges.windows(2) {
        let mut sum = 0.0f32;
        for y in pair[0]..pair[1].max(pair[0] + 1) {
            for x in across.clone() {
                sum += maps.get(y.min(maps.h - 1), x, HEAD).clamp(-LIMIT, LIMIT);
            }
        }
        if sum <= 0.0 {
            break;
        }
        heads += 1;
    }
    let middle = |band: &Range<usize>| (band.start + band.end) as f64 * cell / 4.0;
    Some(Bands {
        rows: rows.iter().map(middle).collect(),
        columns: columns.iter().map(middle).collect(),
        spans: rectangles(rows.len() + 1, columns.len() + 1, &over_rows, &over_columns),
        heads,
    })
}

/// Merged cells from the borders that are missing. A cell has four sides, so what hangs together grows
/// until it does. `over_columns` has a list of rows for each border between two columns.
fn rectangles(
    rows: usize,
    columns: usize,
    over_rows: &[Vec<bool>],
    over_columns: &[Vec<bool>],
) -> Vec<[usize; 4]> {
    let mut boxes: Vec<[usize; 4]> = Vec::with_capacity(rows * columns);
    for r in 0..rows {
        for c in 0..columns {
            boxes.push([r, c, r, c]);
        }
    }
    let mut owner: Vec<usize> = (0..rows * columns).collect();
    let mut waiting: Vec<(usize, usize)> = Vec::new();
    for r in 0..rows {
        for c in 0..columns {
            let own = r * columns + c;
            if r + 1 < rows && over_rows[r][c] {
                waiting.push((own, own + columns));
                join(&mut boxes, &mut owner, &mut waiting, columns);
            }
            if c + 1 < columns && over_columns[c][r] {
                waiting.push((own, own + 1));
                join(&mut boxes, &mut owner, &mut waiting, columns);
            }
        }
    }
    let mut spans: Vec<[usize; 4]> = Vec::new();
    for (i, own) in owner.iter().enumerate() {
        let [r0, c0, r1, c1] = boxes[*own];
        if i == r0 * columns + c0 && (r0 < r1 || c0 < c1) {
            spans.push([r0, c0, r1, c1]);
        }
    }
    spans
}

/// Makes one box of each two that wait, and of all others that this box then touches.
fn join(
    boxes: &mut [[usize; 4]],
    owner: &mut [usize],
    waiting: &mut Vec<(usize, usize)>,
    columns: usize,
) {
    while let Some((a, b)) = waiting.pop() {
        let (a, b) = (owner[a], owner[b]);
        if a == b {
            continue;
        }
        let (p, q) = (boxes[a], boxes[b]);
        let all = [p[0].min(q[0]), p[1].min(q[1]), p[2].max(q[2]), p[3].max(q[3])];
        boxes[a] = all;
        for r in q[0]..q[2] + 1 {
            for c in q[1]..q[3] + 1 {
                owner[r * columns + c] = a;
            }
        }
        for r in all[0]..all[2] + 1 {
            for c in all[1]..all[3] + 1 {
                if owner[r * columns + c] != a {
                    waiting.push((a, r * columns + c));
                }
            }
        }
    }
}

/// Puts the words of some lines into the cells. `None` if that leaves only one row or one column.
pub fn fill(page: &PageText, lines: &[usize], bands: &Bands) -> Option<Grid> {
    let (rows, columns) = (bands.rows.len() + 1, bands.columns.len() + 1);
    let mut owner: Vec<usize> = (0..rows * columns).collect();
    let mut ends: Vec<(usize, usize)> =
        (0..rows * columns).map(|i| (i / columns, i % columns)).collect();
    for &[r0, c0, r1, c1] in &bands.spans {
        for r in r0..r1 + 1 {
            for c in c0..c1 + 1 {
                owner[r * columns + c] = r0 * columns + c0;
            }
        }
        ends[r0 * columns + c0] = (r1, c1);
    }
    let mut words: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); rows * columns];
    for (line, at, x, y) in tables::words_by_band(page, lines) {
        let r = bands.rows.iter().filter(|&&cut| cut < y).count();
        let c = bands.columns.iter().filter(|&&cut| cut < x).count();
        let own = &mut words[owner[r * columns + c]];
        match own.last_mut() {
            Some(last) if (last.0, last.2) == (line, at) => last.2 += 1,
            _ => own.push((line, at, at + 1)),
        }
    }
    // Rows and columns in which no text starts are none.
    let mut has_row = vec![false; rows];
    let mut has_column = vec![false; columns];
    for (i, own) in words.iter().enumerate() {
        has_row[i / columns] |= !own.is_empty();
        has_column[i % columns] |= !own.is_empty();
    }
    let count = |has: &[bool]| has.iter().filter(|&&is| is).count();
    let (all_rows, all_columns) = (count(&has_row), count(&has_column));
    if all_rows < 2 || all_columns < 2 {
        return None;
    }
    let mut cells = Vec::new();
    for (i, own) in words.into_iter().enumerate() {
        if own.is_empty() {
            continue;
        }
        let ((r, c), (last_r, last_c)) = ((i / columns, i % columns), ends[i]);
        cells.push(Cell {
            row: count(&has_row[..r]),
            column: count(&has_column[..c]),
            rows: count(&has_row[r..last_r + 1]),
            columns: count(&has_column[c..last_c + 1]),
            is_head: r < bands.heads && bands.heads < rows,
            words: own,
        });
    }
    Some(Grid { rows: all_rows, columns: all_columns, cells })
}
