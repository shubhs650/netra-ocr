// SPDX-License-Identifier: Apache-2.0

//! Reading order: finds the stretches of the page that have columns or tables, and cuts them
//! into columns, and columns into blocks. Before that, it cuts lines that run on into the next
//! column. `train/netra/pipeline.py` is the plain version.

use crate::lists::{Look, are_numbers, find_lists};

/// From one row of a paragraph to the next, in heights, if the rows around keep the same step.
const LARGEST_EVEN_STEP: f64 = 3.5;
/// The same if there are only two rows.
const LARGEST_LONE_STEP: f64 = 2.2;
/// The narrowest gap that cuts a line, in heights of the lines around it.
const SMALLEST_GUTTER: f64 = 0.5;
/// The narrowest gap between the lines of two columns, in heights.
const SMALLEST_GAP: f64 = 0.2;
/// Between lines of one column, in heights.
const LARGEST_SPACE: f64 = 2.5;
/// From one line of a column to the next, in usual steps. Typed letters have a lot of space
/// between their lines, and more between paragraphs.
const LARGEST_STEP: f64 = 2.0;
/// Steps are even if they differ from the usual one by less than this share of it.
const EVEN: f64 = 0.15;
/// The even steps that a typed letter has at least.
const EVEN_STEPS: usize = 4;
/// Lines overlap up and down if they do so within this share of their height, to each side.
const REACH: f64 = 0.35;
const DEEPEST: usize = 6;
/// Lines that stand alone above or below columns and can hide their gutters.
const MOST_HEADS: usize = 4;
/// Of numbers and marks beside a column, in heights.
pub const LONGEST_LABEL: f64 = 3.0;
/// Of its column's width that a row of running text covers.
const FILL: f64 = 0.7;
/// Above and below a line, that can show a gutter in it.
const SPLIT_ROWS: usize = 4;
/// Rows that show a gutter if the text goes on at the same place in all of them, as a column does.
const ALIGNED_ROWS: usize = 4;
/// How far from that place, in heights.
const ALIGNED: f64 = 0.3;
/// How wide such a gutter has to be in the line itself, in heights.
const ALIGNED_GUTTER: f64 = 0.8;
/// The same, in usual spaces of the line. Typewriters make all spaces wide, and some line up by chance.
const ALIGNED_SPACES: f64 = 2.0;
/// Of the line's parts on both sides of such a gutter, in heights.
const SHORTEST_PART: f64 = 8.0;

/// A line's box in the upright page.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Box {
    pub x0: f64,
    pub x1: f64,
    /// Of its center.
    pub y: f64,
    pub height: f64,
}

impl Box {
    fn top(&self) -> f64 {
        self.y - REACH * self.height
    }

    fn bottom(&self) -> f64 {
        self.y + REACH * self.height
    }
}

/// Lines from left to right.
pub type Row = Vec<usize>;
/// Rows from top to bottom.
pub type Block = Vec<Row>;

/// Where a word starts and ends, along its line's box.
pub type Extent = (f64, f64);

/// The words `from..to` of a line.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Piece {
    pub line: usize,
    pub from: usize,
    pub to: usize,
}

/// Cuts lines that run on into the next column, or into the next cell of a table.
///
/// Pieces of one line can show the gutter to the lines around it, so this goes on until no line
/// has to be cut.
pub fn split_lines(boxes: &[Box], words: &[Vec<Extent>]) -> Vec<Piece> {
    let whole = |(line, words): (usize, &Vec<Extent>)| Piece { line, from: 0, to: words.len() };
    let mut pieces: Vec<Piece> = words.iter().enumerate().map(whole).collect();
    let mut parts = boxes.to_vec();
    loop {
        let spans: Vec<&[Extent]> =
            pieces.iter().map(|piece| &words[piece.line][piece.from..piece.to]).collect();
        let cut = split_once(&parts, &spans);
        if cut.len() == pieces.len() {
            return pieces;
        }
        let (mut next, mut next_parts) = (Vec::new(), Vec::new());
        for part in cut {
            let (piece, some) = (pieces[part.line], &spans[part.line][part.from..part.to]);
            let mut place = parts[part.line];
            if some.len() < spans[part.line].len() {
                (place.x0, place.x1) = (some[0].0, some[some.len() - 1].1);
            }
            let (from, to) = (piece.from + part.from, piece.from + part.to);
            next.push(Piece { line: piece.line, from, to });
            next_parts.push(place);
        }
        (pieces, parts) = (next, next_parts);
    }
}

/// A wide space in a line is a gutter if two of the rows around it have lines on both sides of
/// it, and those to the right start about where the line goes on. Or if it has much text on both
/// sides, and four rows leave the space free and have a word that starts right after it.
fn split_once(boxes: &[Box], words: &[&[Extent]]) -> Vec<Piece> {
    let all: Vec<usize> = (0..boxes.len()).collect();
    let rows = rows(boxes, &all);
    let mut row_of = vec![0; boxes.len()];
    for (r, row) in rows.iter().enumerate() {
        for &i in row {
            row_of[i] = r;
        }
    }
    let mut pieces = Vec::new();
    for (i, line) in boxes.iter().enumerate() {
        let mut from = 0;
        let spaces: Vec<f64> = words[i].windows(2).map(|pair| pair[1].0 - pair[0].1).collect();
        let usual_space = if spaces.is_empty() { 0.0 } else { median(spaces) };
        for k in 1..words[i].len() {
            let gap = (words[i][k - 1].1, words[i][k].0);
            if gap.1 - gap.0 < SMALLEST_GUTTER * line.height {
                continue;
            }
            let above = rows[..row_of[i]].iter().rev();
            let below = rows[row_of[i] + 1..].iter();
            let above = count_shown(boxes, words, line, gap, above);
            let below = count_shown(boxes, words, line, gap, below);
            let shortest = (gap.0 - line.x0).min(line.x1 - gap.1);
            let is_aligned = gap.1 - gap.0 > ALIGNED_GUTTER * line.height
                && gap.1 - gap.0 > ALIGNED_SPACES * usual_space
                && shortest > SHORTEST_PART * line.height
                && above.1 + below.1 >= ALIGNED_ROWS;
            if above.0 + below.0 >= 2 || is_aligned {
                pieces.push(Piece { line: i, from, to: k });
                from = k;
            }
        }
        pieces.push(Piece { line: i, from, to: words[i].len() });
    }
    pieces
}

/// How many of the rows above or below a line have lines on both sides of the gutter, and how many
/// a word that starts right after it. The nearest row comes first.
fn count_shown<'a>(
    boxes: &[Box],
    words: &[&[Extent]],
    line: &Box,
    gap: Extent,
    rows: impl Iterator<Item = &'a Row>,
) -> (usize, usize) {
    let (mut y, mut free) = (line.y, gap);
    let (mut count, mut aligned, mut seen) = (0, 0, 0);
    let mut spans: Vec<Extent> = Vec::new();
    for row in rows {
        let is_near = |i: usize| boxes[i].x1 > line.x0 && boxes[i].x0 < line.x1;
        let Some(&first) = row.iter().find(|&&i| is_near(i)) else { continue };
        if seen == SPLIT_ROWS || (boxes[first].y - y).abs() > LARGEST_SPACE * line.height {
            break;
        }
        y = boxes[first].y;
        seen += 1;
        spans.clear();
        for &i in row {
            if is_near(i) {
                spans.extend_from_slice(words[i]);
            }
        }
        free = free_part(free, &mut spans);
        if free.1 - free.0 < SMALLEST_GUTTER * line.height {
            break;
        }
        let middle = (free.0 + free.1) / 2.0;
        let away = |starts: &mut dyn Iterator<Item = f64>| {
            let after = starts.filter(|&x0| x0 >= middle);
            (after.fold(f64::INFINITY, |least, x0| least.min(x0)) - gap.1).abs()
        };
        let has_left = row.iter().any(|&i| boxes[i].x1 <= middle);
        let line_away = away(&mut row.iter().map(|&i| boxes[i].x0));
        count += (has_left && line_away < line.height) as usize;
        aligned += (away(&mut spans.iter().map(|span| span.0)) < ALIGNED * line.height) as usize;
    }
    (count, aligned)
}

/// The widest part of the gap that no span reaches into, or the first of them.
fn free_part(gap: Extent, spans: &mut [Extent]) -> Extent {
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut best, mut end) = ((gap.0, gap.0), gap.0);
    for &(x0, x1) in spans.iter().chain([&(gap.1, gap.1)]) {
        let x0 = x0.min(gap.1);
        if x0 - end > best.1 - best.0 {
            best = (end, x0);
        }
        end = end.max(x1);
    }
    best
}

/// Blocks of rows of indices into `boxes`, in the order that a person reads them.
pub fn order(boxes: &[Box], looks: &[Look]) -> Vec<Block> {
    let mut blocks = Vec::new();
    let all: Vec<usize> = (0..boxes.len()).collect();
    order_some(boxes, looks, &all, 0, &mut blocks);
    blocks
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

/// Groups of lines, from top to bottom, with a horizontal cut between each two.
fn bands(boxes: &[Box], which: &[usize]) -> Vec<Vec<usize>> {
    let mut sorted = which.to_vec();
    sorted.sort_by(|&a, &b| boxes[a].top().total_cmp(&boxes[b].top()).then(a.cmp(&b)));
    let mut bands: Vec<Vec<usize>> = Vec::new();
    let mut end = f64::NEG_INFINITY;
    for i in sorted {
        match bands.last_mut() {
            Some(band) if boxes[i].top() < end => {
                band.push(i);
                end = end.max(boxes[i].bottom());
            }
            _ => {
                bands.push(vec![i]);
                end = boxes[i].bottom();
            }
        }
    }
    bands
}

/// The way down from each line to the next one below it, if there is one.
fn steps(boxes: &[Box], which: &[usize]) -> Vec<f64> {
    let mut sorted = which.to_vec();
    sorted.sort_by(|&a, &b| boxes[a].y.total_cmp(&boxes[b].y).then(a.cmp(&b)));
    let mut steps = Vec::new();
    for (k, &i) in sorted.iter().enumerate() {
        let line = &boxes[i];
        let is_below = |other: &&Box| {
            other.y - line.y >= 0.5 * line.height && other.x0 < line.x1 && other.x1 > line.x0
        };
        if let Some(next) = sorted[k + 1..].iter().map(|&j| &boxes[j]).find(is_below) {
            steps.push(next.y - line.y);
        }
    }
    steps
}

/// The usual one of them, or 0 if no line is below another.
fn usual_step(boxes: &[Box], which: &[usize]) -> f64 {
    let steps = steps(boxes, which);
    if steps.is_empty() { 0.0 } else { median(steps) }
}

/// Parts of the page's width that lines reach into, from left to right.
type Cover = Vec<(f64, f64)>;

/// Joins parts with less than `least` between them.
fn joined(parts: impl Iterator<Item = (f64, f64)>, least: f64) -> Cover {
    let mut cover: Cover = Vec::new();
    for (x0, x1) in parts {
        match cover.last_mut() {
            Some(last) if x0 - last.1 < least => last.1 = last.1.max(x1),
            _ => cover.push((x0, x1)),
        }
    }
    cover
}

fn merged(a: &[(f64, f64)], b: &[(f64, f64)], least: f64) -> Cover {
    let (mut i, mut j) = (0, 0);
    let parts = std::iter::from_fn(|| {
        let from_a = i < a.len() && (j == b.len() || a[i].0 <= b[j].0);
        if from_a {
            i += 1;
            Some(a[i - 1])
        } else if j < b.len() {
            j += 1;
            Some(b[j - 1])
        } else {
            None
        }
    });
    joined(parts, least)
}

/// Bands of lines, from top to bottom.
struct Bands<'a> {
    boxes: &'a [Box],
    bands: Vec<Vec<usize>>,
    /// Between each band and the one before it.
    spaces: Vec<f64>,
    tops: Vec<f64>,
    bottoms: Vec<f64>,
    covers: Vec<Cover>,
    /// The usual height of a line.
    usual: f64,
    /// The narrowest gap between columns.
    least: f64,
    /// The usual step from line to line.
    step: f64,
}

impl<'a> Bands<'a> {
    fn new(boxes: &'a [Box], which: &[usize]) -> Self {
        let usual = median(which.iter().map(|&i| boxes[i].height).collect());
        let least = SMALLEST_GAP * usual;
        let step = usual_step(boxes, which);
        let bands = bands(boxes, which);
        let (mut tops, mut bottoms, mut covers) = (Vec::new(), Vec::new(), Vec::new());
        for band in &bands {
            tops.push(band.iter().fold(f64::INFINITY, |top, &i| top.min(boxes[i].top())));
            bottoms.push(band.iter().fold(f64::NEG_INFINITY, |end, &i| end.max(boxes[i].bottom())));
            let mut parts: Cover = band.iter().map(|&i| (boxes[i].x0, boxes[i].x1)).collect();
            parts.sort_by(|a, b| a.0.total_cmp(&b.0));
            covers.push(joined(parts.into_iter(), least));
        }
        let mut spaces = vec![0.0; bands.len()];
        for k in 1..bands.len() {
            spaces[k] = tops[k] - bottoms[k - 1];
        }
        Bands { boxes, bands, spaces, tops, bottoms, covers, usual, least, step }
    }

    fn lines(&self, a: usize, b: usize) -> Vec<usize> {
        self.bands[a..b].iter().flatten().copied().collect()
    }

    fn rows(&self, a: usize, b: usize) -> Block {
        rows(self.boxes, &self.lines(a, b))
    }

    /// Of the bands a to b. There are gutters between its parts.
    fn cover(&self, a: usize, b: usize) -> Cover {
        let first = self.covers[a].clone();
        self.covers[a + 1..b].iter().fold(first, |all, next| merged(&all, next, self.least))
    }

    fn columns(&self, a: usize, b: usize) -> Vec<Vec<usize>> {
        let cover = self.cover(a, b);
        let mut columns = vec![Vec::new(); cover.len()];
        for i in self.lines(a, b) {
            let k = cover[1..].iter().filter(|part| self.boxes[i].x0 >= part.0).count();
            columns[k].push(i);
        }
        columns
    }

    /// Whether band k is a running head or foot: one row with a gap in it, away from the text.
    /// Its gap says nothing about columns. The spaces are to the text and between the text's
    /// first two bands.
    fn is_running(&self, k: usize, space: f64, inner: f64) -> bool {
        space >= self.usual
            && space >= 1.5 * inner
            && self.covers[k].len() > 1
            && self.rows(k, k + 1).len() == 1
    }

    /// Whether the space above band k may be one within columns, of which the bands a to b are a part.
    fn is_inside(&self, k: usize, a: usize, b: usize) -> bool {
        if self.spaces[k] < LARGEST_SPACE * self.usual {
            return true;
        }
        let columns = self.columns(a, b);
        if count_prose(self.boxes, &columns) < 2 {
            return false;
        }
        let step = self.even_step(&columns).unwrap_or(0.0).max(self.step);
        self.spaces[k] < LARGEST_STEP * step - 2.0 * REACH * self.usual
    }

    /// The largest of the columns' usual steps, if all of them could be typed letters: running text
    /// with mostly even steps. Those of a table can be of any size.
    fn even_step(&self, columns: &[Vec<usize>]) -> Option<f64> {
        let mut largest = 0.0f64;
        for column in columns {
            let usual = usual_step(self.boxes, column);
            let is_even = |step: &&f64| (**step - usual).abs() < EVEN * usual;
            let even = steps(self.boxes, column).iter().filter(is_even).count();
            if even < EVEN_STEPS || 2 * even < column.len() {
                return None;
            }
            largest = largest.max(usual);
        }
        (count_prose(self.boxes, columns) == columns.len()).then_some(largest)
    }

    /// The tallest stretch of the bands a to b with a gutter through all of it.
    fn tallest(&self, a: usize, b: usize) -> Option<(usize, usize)> {
        let mut best = None;
        for seed in a..b {
            let (mut c, mut d) = (seed, seed + 1);
            let mut cover = self.covers[seed].clone();
            // The lines of two typed letters can stand at different heights, all of them. If only
            // some do, the search from the others finds the columns.
            let is_in_turn = cover.len() < 2;
            if is_in_turn {
                if d == b || self.spaces[d] >= LARGEST_SPACE * self.usual {
                    continue;
                }
                cover = merged(&cover, &self.covers[d], self.least);
                d += 1;
                if cover.len() < 2 {
                    continue;
                }
            }
            while d < b && self.is_inside(d, c, d) {
                let more = merged(&cover, &self.covers[d], self.least);
                if more.len() < 2 {
                    break;
                }
                cover = more;
                d += 1;
            }
            while c > a && self.is_inside(c, c, d) {
                let more = merged(&cover, &self.covers[c - 1], self.least);
                if more.len() < 2 {
                    break;
                }
                cover = more;
                c -= 1;
            }
            if d - c >= 3 && self.is_running(c, self.spaces[c + 1], self.spaces[c + 2]) {
                c += 1;
            }
            if d - c >= 3 && self.is_running(d - 1, self.spaces[d - 1], self.spaces[d - 2]) {
                d -= 1;
            }
            let is_found_twice = || self.covers[c..d].iter().any(|cover| cover.len() > 1);
            let is_typed = || self.even_step(&self.columns(c, d)).is_some();
            if is_in_turn && (is_found_twice() || !is_typed()) {
                continue;
            }
            let height = self.bottoms[d - 1] - self.tops[c];
            if best.is_none_or(|(most, _, _)| height > most) && self.rows(c, d).len() >= 3 {
                best = Some((height, c, d));
            }
        }
        best.map(|(_, c, d)| (c, d))
    }

    /// Leaves out lines that stand alone above or below a stretch and hide one of its gutters,
    /// such as the title of a list that has four columns.
    fn without_heads(&self, a: usize, b: usize) -> (usize, usize) {
        let is_line = |k: &usize| self.bands[*k].len() == 1;
        let above = (a..b).take_while(is_line).take(MOST_HEADS).count();
        let below = (a..b).rev().take_while(is_line).take(MOST_HEADS).count();
        let (mut c, mut d) = (a, b);
        let count = |c: usize, d: usize| {
            if c < d && self.rows(c, d).len() >= 3 { self.cover(c, d).len() } else { 0 }
        };
        let mut most = count(a, b);
        for k in a + 1..=a + above {
            if count(k, d) > most {
                (c, most) = (k, count(k, d));
            }
        }
        for k in (b - below..b).rev() {
            if count(c, k) > most {
                (d, most) = (k, count(c, k));
            }
        }
        (c, d)
    }

    /// Whether there is more space above band k than the bands a to b around it keep.
    fn is_cut(&self, a: usize, b: usize, k: usize) -> bool {
        let around = &self.spaces[(k - 1).max(a + 1)..(k + 2).min(b)];
        let near = around.iter().fold(f64::INFINITY, |least, &space| least.min(space));
        self.spaces[k] >= 1.2 * self.usual && self.spaces[k] > 1.3 * near
    }

    /// Cuts a stretch with gutters into tables and columns: (first, last + 1, is table).
    fn without_tables(&self, a: usize, b: usize) -> Vec<(usize, usize, bool)> {
        let mut parts: Vec<(usize, usize, bool)> = Vec::new();
        let mut c = a;
        for d in a + 1..=b {
            if d < b && !self.is_cut(a, b, d) {
                continue;
            }
            let has_cells = self.cover(c, d).len() > 1 && self.rows(c, d).len() >= 3;
            let is_table = has_cells && is_table(self.boxes, &self.columns(c, d));
            match parts.last_mut() {
                Some(last) if !is_table && !last.2 => last.1 = d,
                _ => parts.push((c, d, is_table)),
            }
            c = d;
        }
        if !parts.iter().any(|part| part.2) {
            return vec![(a, b, is_table(self.boxes, &self.columns(a, b)))];
        }
        parts
    }
}

fn order_some(
    boxes: &[Box],
    looks: &[Look],
    which: &[usize],
    depth: usize,
    blocks: &mut Vec<Block>,
) {
    if which.is_empty() {
        return;
    }
    let page = Bands::new(boxes, which);
    // Stretches of bands from top to bottom, of which the last is next.
    let mut waiting = vec![(0, page.bands.len())];
    while let Some((a, b)) = waiting.pop() {
        if a == b {
            continue;
        }
        let found = if depth == DEEPEST { None } else { page.tallest(a, b) };
        let Some((c, d)) = found else {
            paragraphs(boxes, &page.lines(a, b), blocks);
            continue;
        };
        if a < c {
            waiting.extend([(d, b), (c, d), (a, c)]);
            continue;
        }
        waiting.push((d, b));
        let (e, f) = page.without_heads(c, d);
        if let Some(lists) = find_lists(looks, &page.columns(e, f), |some| rows(boxes, some)) {
            if c < e {
                paragraphs(boxes, &page.lines(c, e), blocks);
            }
            for list in lists {
                order_some(boxes, looks, &list, depth + 1, blocks);
            }
            waiting.push((f, d));
            continue;
        }
        for (c, d, is_table) in page.without_tables(c, d) {
            if is_table {
                blocks.push(page.rows(c, d));
                continue;
            }
            for (column, labels) in find_labels(boxes, looks, page.columns(c, d)) {
                let first = blocks.len();
                order_some(boxes, looks, &column, depth + 1, blocks);
                put_labels(boxes, &mut blocks[first..], &labels);
            }
        }
    }
}

/// How many columns could be running text: most rows reach about as far as the next column.
fn count_prose(boxes: &[Box], columns: &[Vec<usize>]) -> usize {
    let left = |column: &Vec<usize>| column.iter().fold(f64::INFINITY, |x, &i| x.min(boxes[i].x0));
    let mut count = 0;
    for (k, column) in columns.iter().enumerate() {
        let end = match columns.get(k + 1) {
            Some(next) => left(next),
            None => column.iter().fold(f64::NEG_INFINITY, |x, &i| x.max(boxes[i].x1)),
        };
        let (mut inked, mut heights, mut starts) = (Vec::new(), Vec::new(), Vec::new());
        for row in rows(boxes, column) {
            inked.push(row.iter().fold(0.0, |sum, &i| sum + (boxes[i].x1 - boxes[i].x0)));
            heights.push(boxes[row[0]].height);
            starts.push(boxes[row[0]].x0);
        }
        // A few lines can start further left, such as those of a side column under one wide head.
        let least = (7.0 * median(heights)).max(FILL * (end - median(starts)));
        count += (median(inked) >= least) as usize;
    }
    count
}

/// How many lines have one of the others beside them.
fn count_aligned(boxes: &[Box], some: &[usize], others: impl Iterator<Item = usize>) -> usize {
    let mut centers: Vec<f64> = others.map(|i| boxes[i].y).collect();
    centers.sort_by(|a, b| a.total_cmp(b));
    let has_other = |&&i: &&usize| {
        let (y, near) = (boxes[i].y, REACH * boxes[i].height);
        let k = centers.partition_point(|&center| center - y <= -near);
        k < centers.len() && centers[k] - y < near
    };
    some.iter().filter(has_other).count()
}

/// How many lines have another of them beside them.
fn count_paired(boxes: &[Box], some: &[usize]) -> usize {
    let mut centers: Vec<f64> = some.iter().map(|&i| boxes[i].y).collect();
    centers.sort_by(|a, b| a.total_cmp(b));
    let has_other = |&&i: &&usize| {
        let (y, near) = (boxes[i].y, REACH * boxes[i].height);
        let k = centers.partition_point(|&center| center - y <= -near);
        // One of them is the line itself.
        k + 1 < centers.len() && centers[k + 1] - y < near
    };
    some.iter().filter(has_other).count()
}

/// Cells stand side by side, and at most one column could be running text.
fn is_table(boxes: &[Box], columns: &[Vec<usize>]) -> bool {
    let prose = count_prose(boxes, columns);
    if prose >= 2 {
        return false;
    }
    let (mut aligned, mut total) = (0, 0);
    let mut rest = Vec::new();
    for (k, column) in columns.iter().enumerate() {
        let others = columns.iter().enumerate().filter(|other| other.0 != k);
        let count = count_aligned(boxes, column, others.flat_map(|other| other.1.iter().copied()));
        aligned += count;
        total += column.len();
        if 10 * count < 9 * column.len() {
            rest.push(column);
        }
    }
    if 10 * aligned >= if prose == 0 { 7 } else { 9 } * total {
        return true;
    }
    // A wide head can hide the gutters between some columns. Then their cells stand side by side
    // in what looks like one column, and the others have only some of its rows.
    prose == 0 && rest.len() == 1 && 10 * count_paired(boxes, rest[0]) >= 9 * rest[0].len()
}

/// The width of each row, in heights. Wide spaces cut some lines into several boxes.
fn spans(boxes: &[Box], which: &[usize]) -> Vec<f64> {
    let mut spans = Vec::new();
    for row in rows(boxes, which) {
        let end = row.iter().fold(f64::NEG_INFINITY, |x, &i| x.max(boxes[i].x1));
        spans.push((end - boxes[row[0]].x0) / boxes[row[0]].height);
    }
    spans
}

/// The columns, each with the numbers and marks that stand beside its lines.
fn find_labels(
    boxes: &[Box],
    looks: &[Look],
    columns: Vec<Vec<usize>>,
) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut found: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    let mut labels: Vec<usize> = Vec::new();
    for (k, column) in columns.iter().enumerate() {
        let belong_to = |other: &[usize]| {
            5 * count_aligned(boxes, column, other.iter().copied()) >= 4 * column.len()
        };
        let is_narrow = median(spans(boxes, column)) < LONGEST_LABEL;
        if is_narrow && columns.get(k + 1).is_some_and(|next| belong_to(next)) {
            labels.extend(column);
            continue;
        }
        // Numbers after the entries of an index can be long, such as LXXXVIII.
        if is_narrow || are_numbers(looks, column) {
            if let Some(last) = found.last_mut() {
                if belong_to(&last.0) {
                    last.1.append(&mut labels);
                    last.1.extend(column);
                    continue;
                }
            }
        }
        found.push((column.clone(), std::mem::take(&mut labels)));
    }
    found
}

/// Puts each label into the row beside it, or else into the nearest one.
fn put_labels(boxes: &[Box], blocks: &mut [Block], labels: &[usize]) {
    for &i in labels {
        let label = &boxes[i];
        let mut best = (f64::INFINITY, f64::INFINITY);
        let mut place = (0, 0);
        for (b, block) in blocks.iter().enumerate() {
            for (r, row) in block.iter().enumerate() {
                for &j in row {
                    let other = &boxes[j];
                    let up = (other.y - label.y).abs();
                    let aside = (other.x0 - label.x1).max(label.x0 - other.x1);
                    let is_beside = up < REACH * label.height;
                    let away = if is_beside { (0.0, aside) } else { (up, 0.0) };
                    if away.0 < best.0 || away.0 == best.0 && away.1 < best.1 {
                        best = away;
                        place = (b, r);
                    }
                }
            }
        }
        let row = &mut blocks[place.0][place.1];
        row.push(i);
        sort_row(boxes, row);
    }
}

/// From left to right.
fn sort_row(boxes: &[Box], row: &mut Row) {
    row.sort_by(|&a, &b| boxes[a].x0.total_cmp(&boxes[b].x0).then(a.cmp(&b)));
}

/// Lines side by side make one row.
fn rows(boxes: &[Box], which: &[usize]) -> Block {
    let mut sorted = which.to_vec();
    sorted.sort_by(|&a, &b| boxes[a].y.total_cmp(&boxes[b].y).then(a.cmp(&b)));
    let mut rows: Vec<Row> = Vec::new();
    for i in sorted {
        if let Some(row) = rows.last_mut() {
            let first = &boxes[row[0]];
            if boxes[i].y - first.y < 0.5 * first.height.min(boxes[i].height) {
                row.push(i);
                continue;
            }
        }
        rows.push(vec![i]);
    }
    for row in &mut rows {
        sort_row(boxes, row);
    }
    rows
}

/// Cuts one column where the space between rows or the size of the text changes.
fn paragraphs(boxes: &[Box], which: &[usize], blocks: &mut Vec<Block>) {
    let rows = rows(boxes, which);
    let firsts: Vec<Box> = rows.iter().map(|row| boxes[row[0]]).collect();
    let steps: Vec<f64> = firsts.windows(2).map(|pair| pair[1].y - pair[0].y).collect();
    let mut block: Block = Vec::new();
    for (k, row) in rows.into_iter().enumerate() {
        if k > 0 {
            let (a, b) = (firsts[k - 1].height, firsts[k].height);
            // The space that the rows around this one keep.
            let around = &steps[k.max(2) - 2..(k + 1).min(steps.len())];
            let near = around.iter().fold(f64::INFINITY, |least, &step| least.min(step));
            let step = steps[k - 1];
            // Typed letters have a lot of space between all their lines.
            let largest = if around.len() > 1 { LARGEST_EVEN_STEP } else { LARGEST_LONE_STEP };
            let is_apart = step > 1.3 * near || step > largest * a.max(b);
            if is_apart || a.max(b) > 1.25 * a.min(b) {
                blocks.push(std::mem::take(&mut block));
            }
        }
        block.push(row);
    }
    blocks.push(block);
}
