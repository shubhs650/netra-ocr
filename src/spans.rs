// SPDX-License-Identifier: Apache-2.0

//! Lets the cells of a table reach over several rows and columns, where the lines that are drawn in
//! it say so. Tables without lines stay as they are.
//!
//! `train/netra/spans.py` is the plain version, and gives the same cells.

use crate::document::{Cell, Grid};
use crate::look::Rule;
use crate::page::PageText;

/// What is known of a table besides its cells.
pub struct Frame<'a> {
    pub page: &'a PageText,
    pub left: f64,
    pub right: f64,
    /// Between the columns.
    pub cuts: &'a [f64],
    /// The usual height of a line of text.
    pub height: f64,
    /// Where the first and the last line of text of each row stand.
    pub rows: &'a [(f64, f64)],
}

struct Spans<'a> {
    page: &'a PageText,
    height: f64,
    rows: &'a [(f64, f64)],
    /// The left side of each column, and the right one of the last.
    sides: Vec<f64>,
    /// The middle of each column.
    middles: Vec<f64>,
    cells: Vec<Cell>,
    /// The number of the cell in each place, row by row.
    at: Vec<Option<usize>>,
    /// For each row the lines above it, from left to right.
    levels: Vec<Vec<(f64, f64)>>,
}

pub fn stretch(grid: &mut Grid, frame: &Frame) {
    let mut sides = vec![frame.left];
    sides.extend_from_slice(frame.cuts);
    sides.push(frame.right);
    let middles: Vec<f64> = sides.windows(2).map(|pair| (pair[0] + pair[1]) / 2.0).collect();
    let mut spans = Spans {
        page: frame.page,
        height: frame.height,
        rows: frame.rows,
        sides,
        at: vec![None; grid.rows * middles.len()],
        middles,
        cells: std::mem::take(&mut grid.cells),
        levels: Vec::new(),
    };
    for i in 0..spans.cells.len() {
        spans.take(i);
    }
    spans.find_levels();
    spans.widen();
    spans.lengthen();
    grid.cells = spans.cells;
    grid.cells.retain(|cell| !cell.words.is_empty());
    grid.cells.sort_by(|a, b| (a.row, a.column).cmp(&(b.row, b.column)));
}

impl Spans<'_> {
    fn cell(&self, row: usize, column: usize) -> Option<usize> {
        self.at[row * self.middles.len() + column]
    }

    /// Notes that a cell is in all its places.
    fn take(&mut self, i: usize) {
        let cell = &self.cells[i];
        for row in cell.row..cell.row + cell.rows {
            let start = row * self.middles.len() + cell.column;
            self.at[start..start + cell.columns].fill(Some(i));
        }
    }

    /// The height of a cell's first line.
    fn top(&self, i: usize) -> f64 {
        self.cells[i].words.first().map_or(0.0, |word| self.page.lines[word.0].place.y)
    }

    fn bottom(&self, i: usize) -> f64 {
        self.cells[i].words.last().map_or(0.0, |word| self.page.lines[word.0].place.y)
    }

    /// The lines above each row: between the texts of the columns that have some in both rows.
    fn find_levels(&mut self) {
        self.levels.push(Vec::new());
        for r in 1..self.rows.len() {
            let (mut top, mut bottom) = (f64::NEG_INFINITY, f64::INFINITY);
            for c in 0..self.middles.len() {
                if let (Some(above), Some(below)) = (self.cell(r - 1, c), self.cell(r, c)) {
                    top = top.max(self.bottom(above));
                    bottom = bottom.min(self.top(below));
                }
            }
            if top == f64::NEG_INFINITY {
                (top, bottom) = (self.rows[r - 1].1, self.rows[r].0);
            }
            let is_between = |rule: &&Rule| rule.is_level && top < rule.at && rule.at < bottom;
            let lines = self.page.rules.iter().filter(is_between);
            self.levels.push(lines.map(|rule| (rule.from, rule.to)).collect());
        }
    }

    fn has_level(&self, row: usize, column: usize) -> bool {
        let x = self.middles[column];
        self.levels[row].iter().any(|&(from, to)| from < x && x < to)
    }

    /// For each row whether an upright line stands on the left of each column.
    fn uprights(&self) -> Vec<Vec<bool>> {
        let n = self.middles.len();
        let mut out = Vec::new();
        for &(first, last) in self.rows {
            let y = (first + last) / 2.0;
            let mut own = vec![false; n + 1];
            for rule in &self.page.rules {
                if !rule.is_level && rule.from < y && y < rule.to {
                    let k = self.middles.iter().filter(|&&middle| middle < rule.at).count();
                    own[k] = true;
                }
            }
            (own[0], own[n]) = (true, true);
            out.push(own);
        }
        out
    }

    /// Lets cells reach over columns: where an upright line is missing in their row only, or where
    /// a line below them covers several columns.
    fn widen(&mut self) {
        let n = self.middles.len();
        let uprights = self.uprights();
        let is_usual: Vec<bool> = (0..=n)
            .map(|k| 2 * uprights.iter().filter(|own| own[k]).count() >= uprights.len())
            .collect();
        for i in 0..self.cells.len() {
            let row = self.cells[i].row;
            let is_open = |k: usize| is_usual[k] && !uprights[row][k];
            let Cell { column: old_first, columns, .. } = self.cells[i];
            let mut last = old_first + columns;
            while last < n && is_open(last) && self.cell(row, last).is_none() {
                last += 1;
            }
            let mut first = old_first;
            while first > 0 && is_open(first) && self.cell(row, first - 1).is_none() {
                first -= 1;
            }
            // Only a text in the middle of its cell has free places on its left.
            let (left, right) = (self.sides[first], self.sides[last]);
            if (self.middle_of(i) - (left + right) / 2.0).abs() >= 0.1 * (right - left) {
                first = old_first;
            }
            self.set_columns(i, first, last);
            if row + 1 < self.rows.len() {
                self.widen_to_line(i, &uprights[row]);
            }
        }
    }

    fn set_columns(&mut self, i: usize, first: usize, last: usize) {
        (self.cells[i].column, self.cells[i].columns) = (first, last - first);
        self.take(i);
    }

    /// The middle of a cell's text.
    fn middle_of(&self, i: usize) -> f64 {
        let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
        for &(line, from, to) in &self.cells[i].words {
            for word in &self.page.lines[line].words[from..to] {
                left = left.min(word.extent.0);
                right = right.max(word.extent.1);
            }
        }
        (left + right) / 2.0
    }

    /// Lets a cell reach as far as a line below it that covers some columns, but not all.
    fn widen_to_line(&mut self, i: usize, uprights: &[bool]) {
        let (n, row) = (self.middles.len(), self.cells[i].row);
        if (0..n).all(|k| self.has_level(row + 1, k)) {
            return; // Pieces of one line.
        }
        for line in 0..self.levels[row + 1].len() {
            let (from, to) = self.levels[row + 1][line];
            let first = self.middles.iter().filter(|&&x| x <= from).count();
            let last = self.middles.iter().filter(|&&x| x < to).count();
            let cell = &self.cells[i];
            let (old_first, old_last) = (cell.column, cell.column + cell.columns);
            let is_wider = first <= old_first && old_last <= last && last - first > cell.columns;
            if !is_wider || last - first == n || uprights[first + 1..last].contains(&true) {
                continue;
            }
            let is_free = (first..last).all(|k| self.cell(row, k).is_none_or(|other| other == i));
            let mut below = (first..last).filter_map(|k| self.cell(row + 1, k));
            let one = below.next();
            if is_free && below.any(|other| Some(other) != one) {
                self.set_columns(i, first, last);
            }
        }
    }

    /// For each row whether each column goes on from the row above, because the line between them
    /// is missing there only.
    fn open_columns(&self) -> Vec<Vec<bool>> {
        let n = self.middles.len();
        let mut out = vec![vec![false; n]];
        for r in 1..self.rows.len() {
            let mut own: Vec<bool> = (0..n).map(|c| !self.has_level(r, c)).collect();
            let beside: Vec<f64> = (0..n)
                .filter(|&c| !own[c])
                .filter_map(|c| self.cell(r, c))
                .map(|cell| self.top(cell))
                .collect();
            for (c, is_open) in own.iter_mut().enumerate() {
                // A text at the height of the others is in a cell of its own, and its line was missed.
                if let (Some(_), Some(cell)) = (self.cell(r - 1, c), self.cell(r, c)) {
                    let y = self.top(cell);
                    *is_open &= !beside.iter().any(|&other| (y - other).abs() < 0.2 * self.height);
                }
            }
            if own.iter().all(|&is_open| is_open) {
                own.fill(false);
            }
            out.push(own);
        }
        out
    }

    /// Lets cells reach over rows.
    fn lengthen(&mut self) {
        let is_open = self.open_columns();
        let count = self.rows.len();
        let ruled = (1..count)
            .filter(|&r| is_open[r].contains(&true) || !self.levels[r].is_empty())
            .count();
        let is_ruled = ruled as f64 >= 0.7 * (count - 1) as f64;
        let heads = self.cells.iter().filter(|cell| cell.is_head).map(|cell| cell.row + 1).max();
        let heads = heads.unwrap_or(0);
        // Whether a cell may go on in a row, which is the one after its last or its own.
        let takes = |cell: &Cell, r: usize| {
            let own = &is_open[r][cell.column..cell.column + cell.columns];
            (is_ruled || r < heads) && !own.contains(&false)
        };
        for number in 0..self.cells.len() {
            let mut i = number;
            let (row, column) = (self.cells[i].row, self.cells[i].column);
            let above = if row > 0 { self.cell(row - 1, column) } else { None };
            if let Some(above) = above.filter(|_| is_ruled && takes(&self.cells[i], row)) {
                if self.cells[above].columns == 1 && self.cells[i].columns == 1 {
                    let words = std::mem::take(&mut self.cells[i].words);
                    self.cells[above].words.extend(words);
                    self.cells[above].rows = row + 1 - self.cells[above].row;
                    i = above;
                    self.take(i);
                }
            }
            loop {
                let next = self.cells[i].row + self.cells[i].rows;
                if next >= count || !takes(&self.cells[i], next) || !self.is_free(i, next) {
                    break;
                }
                self.cells[i].rows += 1;
                self.take(i);
            }
        }
        for i in 0..self.cells.len() {
            loop {
                let row = self.cells[i].row;
                let is_gone = self.cells[i].words.is_empty();
                if is_gone || row == 0 || !takes(&self.cells[i], row) || !self.is_free(i, row - 1) {
                    break;
                }
                self.cells[i].row -= 1;
                self.cells[i].rows += 1;
                self.take(i);
            }
        }
    }

    fn is_free(&self, i: usize, row: usize) -> bool {
        let cell = &self.cells[i];
        (cell.column..cell.column + cell.columns).all(|column| self.cell(row, column).is_none())
    }
}
