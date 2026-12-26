// SPDX-License-Identifier: Apache-2.0

//! Finds the rows, columns and cells of a table from the places of its words.
//!
//! 1. Lines at the same height make a band.
//! 2. Learned trees say for each gap between two words of a band whether a column ends there.
//! 3. The columns are the fewest that part all these gaps.
//! 4. More trees say whether a band goes on with the row above, as where a cell has several lines.
//!    They look twice: the second time they see what was said of the bands around.
//! 5. The last trees say whether a row is a head.
//!
//! `train/netra/tables.py` is the plain version, and gives the same cells.

use crate::document::{Cell, Grid};
use crate::forest::Forest;
use crate::look::Rule;
use crate::order::Box;
use crate::page::PageText;
use crate::spans::{self, Frame};
use crate::structure::NOTHING;
use crate::weights::{Error, File};

const GAP: usize = 22;
const ROW: usize = 39;
/// What tells of a row is told again with eight scores.
const AGAIN: usize = ROW + 8;
const HEAD: usize = 15;
/// A table with more gaps between words isn't one.
const MOST_GAPS: usize = 20_000;

pub struct Tables {
    gaps: Forest,
    rows: Forest,
    again: Forest,
    heads: Forest,
}

#[derive(Clone, Copy)]
struct Word<'a> {
    line: usize,
    /// Its number in the line.
    at: usize,
    x0: f64,
    x1: f64,
    text: &'a str,
    weight: f64,
}

/// Words at the same height, from left to right.
struct Band<'a> {
    y: f64,
    height: f64,
    words: Vec<Word<'a>>,
}

/// The space after a word of a band.
struct Gap {
    band: usize,
    after: usize,
    x0: f64,
    x1: f64,
}

/// Words of a band that are in one cell, and the columns that it covers.
#[derive(Clone, Copy)]
struct Piece {
    first: usize,
    last: usize,
    column: usize,
    columns: usize,
}

impl Tables {
    pub fn new(file: &File) -> Result<Tables, Error> {
        Ok(Tables {
            gaps: Forest::new(file, "gaps", GAP, 1)?,
            rows: Forest::new(file, "rows", ROW, 1)?,
            again: Forest::new(file, "again", AGAIN, 1)?,
            heads: Forest::new(file, "heads", HEAD, 1)?,
        })
    }

    /// The cells of a table that has these lines, or `None` if it has only one column.
    pub fn grid(&self, page: &PageText, lines: &[usize]) -> Option<Grid> {
        let bands = bands(page, lines);
        let gaps = gaps(&bands);
        if gaps.is_empty() || gaps.len() > MOST_GAPS {
            return None;
        }
        let sheet = Sheet::new(page, &bands);
        let is_border: Vec<bool> =
            gaps.iter().map(|gap| self.gaps.says(&sheet.gap(gap, &gaps))).collect();
        let mut ends: Vec<Vec<bool>> =
            bands.iter().map(|band| vec![false; band.words.len()]).collect();
        for (gap, &is_border) in gaps.iter().zip(&is_border) {
            ends[gap.band][gap.after] = is_border;
        }
        let cuts = sheet.cuts(&gaps, &is_border, &ends);
        let columns = cuts.len() + 1;
        if columns == 1 {
            return None;
        }
        let pieces: Vec<Vec<Piece>> =
            bands.iter().zip(&ends).map(|(band, ends)| self::pieces(band, ends, &cuts)).collect();

        let mut rows: Vec<Vec<usize>> = vec![vec![0]];
        for (i, goes_on) in (1..bands.len()).zip(self.go_on(&sheet, &pieces, columns)) {
            let last = rows.len() - 1;
            if goes_on {
                rows[last].push(i);
            } else {
                rows.push(vec![i]);
            }
        }
        // Heads are on top, and there is something below them.
        let looks = sheet.row_looks(&pieces, &rows);
        let heads = (0..rows.len())
            .position(|i| !self.heads.says(&sheet.head(i, &rows, &pieces, &looks, columns)))
            .unwrap_or(0);
        let mut cells = Vec::new();
        for (r, row) in rows.iter().enumerate() {
            cells.extend(row_cells(r, row, r < heads, &bands, &pieces, columns));
        }
        let mut grid = Grid { rows: rows.len(), columns, cells };
        let places: Vec<(f64, f64)> =
            rows.iter().map(|row| (bands[row[0]].y, bands[row[row.len() - 1]].y)).collect();
        let frame = Frame {
            page,
            left: sheet.left,
            right: sheet.right,
            cuts: &cuts,
            height: sheet.height,
            rows: &places,
        };
        spans::stretch(&mut grid, &frame);
        Some(grid)
    }

    /// Whether each band but the first goes on with the row above. The second trees also see what
    /// the first ones say of the two bands before and after, and of all.
    fn go_on(&self, sheet: &Sheet, pieces: &[Vec<Piece>], columns: usize) -> Vec<bool> {
        let layout = Layout::new(sheet, pieces, columns);
        let looks: Vec<[f32; ROW]> =
            (1..pieces.len()).map(|i| sheet.row(i, pieces, &layout)).collect();
        let mut scores = vec![NOTHING; looks.len() + 4];
        let (mut ones, mut most, mut least) = (0usize, f32::NEG_INFINITY, f32::INFINITY);
        for (look, score) in looks.iter().zip(&mut scores[2..]) {
            *score = self.rows.scores(look)[0] as f32;
            ones += (*score > 0.0) as usize;
            most = most.max(*score);
            least = least.min(*score);
        }
        let share = (ones as f64 / looks.len() as f64) as f32;
        let mut all = [0.0; AGAIN];
        let mut again = Vec::with_capacity(looks.len());
        for (i, look) in looks.iter().enumerate() {
            all[..ROW].copy_from_slice(look);
            all[ROW..ROW + 5].copy_from_slice(&scores[i..i + 5]);
            all[ROW + 5..].copy_from_slice(&[share, most, least]);
            again.push(self.again.scores(&all)[0]);
        }
        keep_apart(&looks, &again)
    }
}

/// Between two numbers that stand below each other a row ends, and that is where it's most likely.
fn keep_apart(looks: &[[f32; ROW]], scores: &[i32]) -> Vec<bool> {
    let mut goes_on: Vec<bool> = scores.iter().map(|&score| score > 0).collect();
    for (i, look) in looks.iter().enumerate() {
        let (plain, back) = (look[ROW - 2], look[ROW - 1] as usize);
        let first = (i + 1).saturating_sub(back);
        if plain >= 0.5 && goes_on[first..i + 1].iter().all(|&is| is) {
            let mut least = first;
            for k in first..i + 1 {
                if scores[k] < scores[least] {
                    least = k;
                }
            }
            goes_on[least] = false;
        }
    }
    goes_on
}

fn row_cells(
    number: usize,
    row: &[usize],
    is_head: bool,
    bands: &[Band],
    pieces: &[Vec<Piece>],
    columns: usize,
) -> Vec<Cell> {
    let mut own: Vec<Option<Cell>> = vec![None; columns];
    for &band in row {
        for piece in &pieces[band] {
            let words = &bands[band].words[piece.first..piece.last + 1];
            let cell = own[piece.column].get_or_insert_with(|| Cell {
                row: number,
                column: piece.column,
                rows: 1,
                columns: piece.columns,
                is_head,
                words: Vec::new(),
            });
            cell.columns = cell.columns.max(piece.columns);
            for word in words {
                match cell.words.last_mut() {
                    Some(last) if (last.0, last.2) == (word.line, word.at) => last.2 += 1,
                    _ => cell.words.push((word.line, word.at, word.at + 1)),
                }
            }
        }
    }
    // The title of a part of the table.
    if own.iter().flatten().count() == 1 {
        if let Some(first) = own[0].as_mut().filter(|cell| cell.columns > 1) {
            first.columns = columns;
        }
    }
    // No two cells in one place.
    let mut end = columns;
    for cell in own.iter_mut().rev().flatten() {
        cell.columns = cell.columns.min(end - cell.column);
        end = cell.column;
    }
    own.into_iter().flatten().collect()
}

/// Whether a bar that was read as text is a line of the table.
fn is_drawn(page: &PageText, word: &Word, y: f64, height: f64) -> bool {
    let near = 0.35 * height;
    let is_here = |rule: &Rule| {
        !rule.is_level
            && word.x0 - near < rule.at
            && rule.at < word.x1 + near
            && rule.from < y
            && y < rule.to
    };
    word.text == "|" && page.rules.iter().any(is_here)
}

fn bands<'a>(page: &'a PageText, inside: &[usize]) -> Vec<Band<'a>> {
    let place = |i: usize| page.lines[i].place;
    let mut order = inside.to_vec();
    order.sort_by(|&a, &b| place(a).y.total_cmp(&place(b).y).then(a.cmp(&b)));
    let mut bands: Vec<Band> = Vec::new();
    for line in order {
        let Box { y, height: h, .. } = place(line);
        let words: Vec<Word> = page.lines[line]
            .words
            .iter()
            .enumerate()
            .map(|(at, word)| Word {
                line,
                at,
                x0: word.extent.0,
                x1: word.extent.1,
                text: &word.text,
                weight: word.style.weight as f64,
            })
            .filter(|word| !is_drawn(page, word, y, h))
            .collect();
        let (Some(first), Some(last)) = (words.first(), words.last()) else { continue };
        let (from, to) = (first.x0, last.x1 - 0.3 * h);
        // On the same height, and in a free place.
        let is_same = |band: &&mut Band| {
            y - band.y < 0.5 * h.min(band.height)
                && !band.words.iter().any(|o| from < o.x1 - 0.3 * h && o.x0 < to)
        };
        match bands.last_mut().filter(is_same) {
            Some(band) => {
                band.words.extend(words);
                band.words.sort_by(|a, b| a.x0.total_cmp(&b.x0));
            }
            None => bands.push(Band { y, height: h, words }),
        }
    }
    bands
}

/// The words of some lines from the top down and from left to right: the line, the word's number in it, and
/// where its middle is.
pub fn words_by_band(page: &PageText, inside: &[usize]) -> Vec<(usize, usize, f64, f64)> {
    let mut words = Vec::new();
    for band in bands(page, inside) {
        for word in &band.words {
            let y = page.lines[word.line].place.y;
            words.push((word.line, word.at, (word.x0 + word.x1) / 2.0, y));
        }
    }
    words
}

fn gaps(bands: &[Band]) -> Vec<Gap> {
    let mut gaps = Vec::new();
    for (band, own) in bands.iter().enumerate() {
        for (after, pair) in own.words.windows(2).enumerate() {
            gaps.push(Gap { band, after, x0: pair[0].x1, x1: pair[1].x0.max(pair[0].x1) });
        }
    }
    gaps
}

fn pieces(band: &Band, ends: &[bool], cuts: &[f64]) -> Vec<Piece> {
    let mut pieces: Vec<Piece> = Vec::new();
    let mut first = 0;
    for w in 0..band.words.len() {
        if w + 1 < band.words.len() && !ends[w] {
            continue;
        }
        let (x0, x1) = (band.words[first].x0, band.words[w].x1);
        let slack = (0.4 * band.height).min(0.3 * (x1 - x0));
        let mut column = cuts.iter().filter(|&&cut| cut < x0 + slack).count();
        let end = cuts.iter().filter(|&&cut| cut < x1 - slack).count();
        // Never in a column that is taken.
        if let Some(last) = pieces.last() {
            column = column.max(last.column + last.columns);
        }
        let columns = (end + 1).saturating_sub(column).max(1);
        // There is a cut in each gap where a column ends, so this holds for all sound tables.
        if column <= cuts.len() {
            pieces.push(Piece { first, last: w, column, columns });
        } else if let Some(last) = pieces.last_mut() {
            last.last = w;
        }
        first = w + 1;
    }
    pieces
}

/// A row's mean weight, and how many of its cells start with a digit.
struct RowLook {
    weight: f64,
    digits: f64,
}

/// Which columns the bands fill, and how far the texts of a column reach.
struct Layout {
    columns: usize,
    /// For each band the piece in each column.
    places: Vec<Vec<Option<Piece>>>,
    /// Where the texts of each column start and end, without those over several columns.
    ends: Vec<(f64, f64)>,
    /// The share of bands with something in the first column, and of places that are filled.
    with_first: f64,
    filled: f64,
    /// For each step between two bands how many are smaller.
    ranks: Vec<usize>,
}

impl Layout {
    fn new(sheet: &Sheet, pieces: &[Vec<Piece>], columns: usize) -> Layout {
        let n = pieces.len();
        let mut places = vec![vec![None; columns]; n];
        let mut ends = vec![(f64::INFINITY, f64::NEG_INFINITY); columns];
        let (mut firsts, mut count) = (0usize, 0usize);
        for ((band, own), places) in sheet.bands.iter().zip(pieces).zip(&mut places) {
            for piece in own {
                for place in places.iter_mut().skip(piece.column).take(piece.columns) {
                    *place = Some(*piece);
                }
                if piece.columns == 1 {
                    let (from, to) = &mut ends[piece.column];
                    *from = from.min(band.words[piece.first].x0);
                    *to = to.max(band.words[piece.last].x1);
                }
            }
            firsts += places[0].is_some() as usize;
            count += places.iter().flatten().count();
        }
        let mut order: Vec<usize> = (0..sheet.steps.len()).collect();
        order.sort_by(|&a, &b| sheet.steps[a].total_cmp(&sheet.steps[b]));
        let mut ranks = vec![0; order.len()];
        for (rank, &i) in order.iter().enumerate() {
            ranks[i] = rank;
        }
        let with_first = firsts as f64 / n as f64;
        let filled = count as f64 / (n * columns) as f64;
        Layout { columns, places, ends, with_first, filled, ranks }
    }
}

/// The bands of a table with what they are compared with.
struct Sheet<'a, 'b> {
    page: &'a PageText,
    bands: &'b [Band<'a>],
    /// Usual heights of a band.
    height: f64,
    left: f64,
    right: f64,
    /// All words as their start, their end and their band.
    words: Vec<(f64, f64, usize)>,
    /// The spaces of each band, from small to large.
    spaces: Vec<Vec<f64>>,
    /// Between each band and the next, and what is usual and what is close.
    steps: Vec<f64>,
    usual_step: f64,
    least_step: f64,
    /// The mean weight of each band's words, and the usual one.
    weights: Vec<f64>,
    weight: f64,
}

impl<'a, 'b> Sheet<'a, 'b> {
    fn new(page: &'a PageText, bands: &'b [Band<'a>]) -> Sheet<'a, 'b> {
        let height = median(bands.iter().map(|band| band.height).collect());
        let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut words, mut spaces, mut weights) = (Vec::new(), Vec::new(), Vec::new());
        for (i, band) in bands.iter().enumerate() {
            left = left.min(band.words[0].x0);
            right = right.max(band.words[band.words.len() - 1].x1);
            words.extend(band.words.iter().map(|word| (word.x0, word.x1, i)));
            let mut own: Vec<f64> =
                band.words.windows(2).map(|pair| (pair[1].x0 - pair[0].x1).max(0.0)).collect();
            own.sort_by(|a, b| a.total_cmp(b));
            spaces.push(own);
            let sum = band.words.iter().fold(0.0, |sum, word| sum + word.weight);
            weights.push(sum / band.words.len() as f64);
        }
        let steps: Vec<f64> = bands.windows(2).map(|pair| pair[1].y - pair[0].y).collect();
        let mut order = steps.clone();
        order.sort_by(|a, b| a.total_cmp(b));
        let step = |at: usize| order.get(at).copied().unwrap_or(0.0);
        let usual_step = step(order.len().saturating_sub(1) / 2);
        let least_step = step(order.len() / 10);
        let weight = median(weights.clone()).max(1e-3);
        Sheet {
            page,
            bands,
            height,
            left,
            right,
            words,
            spaces,
            steps,
            usual_step,
            least_step,
            weights,
            weight,
        }
    }

    /// What tells whether a column ends in a gap.
    fn gap(&self, gap: &Gap, gaps: &[Gap]) -> [f32; GAP] {
        let n = self.bands.len();
        let height = self.height;
        let band = &self.bands[gap.band];
        let (one, two) = (&band.words[gap.after], &band.words[gap.after + 1]);
        let own = &self.spaces[gap.band];
        let (center, width) = ((gap.x0 + gap.x1) / 2.0, gap.x1 - gap.x0);
        // In how many other bands no word crosses the gap's best place, of those that go past it.
        let (mut best, mut best_past, mut best_crossed) = (-1.0, 0, 0);
        let mut sides = vec![0u8; n];
        for x in [gap.x0 + 0.15 * height, center, gap.x1 - 0.15 * height] {
            sides.fill(0);
            for &(start, end, band) in &self.words {
                sides[band] |= if end <= x {
                    1
                } else if start >= x {
                    2
                } else {
                    4
                };
            }
            sides[gap.band] = 0;
            let crossed = sides.iter().filter(|&&side| side & 4 != 0).count();
            let past = crossed + sides.iter().filter(|&&side| side == 3).count();
            let free = (past - crossed) as f64 / past.max(1) as f64;
            if free > best {
                (best, best_past, best_crossed) = (free, past, crossed);
            }
        }
        let share = |count: usize| count as f64 / n as f64;
        let near = 0.35 * height;
        let mut has = vec![[false; 4]; n];
        // Whether the other bands have a gap that is as wide as this one and shares a place with it.
        for other in gaps {
            let shared = other.x1.min(gap.x1) - other.x0.max(gap.x0);
            if other.band != gap.band && shared > 0.1 * height && other.x1 - other.x0 > 0.7 * height
            {
                has[other.band][0] = true;
            }
        }
        for &(start, end, band) in &self.words {
            has[band][1] |= (start - two.x0).abs() < near;
            has[band][2] |= (end - one.x1).abs() < near;
            has[band][3] |= ((start + end) - (two.x0 + two.x1)).abs() < 2.0 * near;
        }
        let count = |k: usize| share(has.iter().filter(|has| has[k]).count());
        let has_rule = self.page.rules.iter().any(|rule| {
            !rule.is_level
                && gap.x0 - near < rule.at
                && rule.at < gap.x1 + near
                && rule.from < band.y
                && band.y < rule.to
        });
        let last = |text: &str| text.chars().next_back().unwrap_or(' ');
        let first = |text: &str| text.chars().next().unwrap_or(' ');
        let is_open = "([±-–,;:".contains(last(one.text)) || ")]±%–".contains(first(two.text));
        let all: [f64; GAP] = [
            width / height,
            width / own[(own.len() - 1) / 2].max(0.1 * height),
            width / own[own.len() - 1].max(0.1 * height),
            best,
            share(best_crossed),
            count(0),
            count(1),
            count(2),
            count(3),
            flag(has_rule),
            flag(one.line == two.line),
            flag(has_digits(one.text)),
            flag(has_digits(two.text)),
            gap.after as f64,
            (band.words.len() - gap.after - 2) as f64,
            n as f64,
            (center - self.left) / (self.right - self.left).max(1e-3),
            share(gap.band),
            flag(is_open),
            flag(first(two.text).is_ascii_lowercase()),
            own.iter().filter(|&&space| space > width).count() as f64,
            share(best_past),
        ];
        all.map(|value| value as f32)
    }

    /// The fewest places that part all gaps where a column ends, from left to right.
    fn cuts(&self, gaps: &[Gap], is_border: &[bool], ends: &[Vec<bool>]) -> Vec<f64> {
        let borders = gaps.iter().zip(is_border).filter(|pair| *pair.1);
        let mut open: Vec<(f64, f64)> = borders.map(|(gap, _)| (gap.x1, gap.x0)).collect();
        open.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        // The place that all gaps of a group share. Boxes of words may reach a little further than
        // their letters.
        let mut groups: Vec<(f64, f64)> = Vec::new();
        for (x1, x0) in open {
            let shares =
                |group: &&mut (f64, f64)| group.1.min(x1) - group.0.max(x0) > -0.1 * self.height;
            match groups.iter_mut().rev().find(shares) {
                Some(group) => *group = (group.0.max(x0), group.1.min(x1)),
                None => groups.push((x0, x1)),
            }
        }
        groups.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let mut cuts: Vec<f64> = groups
            .iter()
            .map(|&(a, b)| {
                let place = |k: usize| a + (b - a) * k as f64 / 8.0;
                let crossed = |x: f64| self.words.iter().filter(|w| w.0 < x && x < w.1).count();
                let counts: Vec<usize> = (0..9).map(|k| crossed(place(k))).collect();
                let least = counts.iter().copied().min().unwrap_or(0);
                let good: Vec<usize> = (0..9).filter(|&k| counts[k] == least).collect();
                place(good[good.len() / 2])
            })
            .collect();
        self.add_valleys(&mut cuts, ends);
        cuts
    }

    /// Adds free places inside a column, where no band has words on both sides. That is so if the
    /// cells of a row stand at different heights.
    fn add_valleys(&self, cuts: &mut Vec<f64>, ends: &[Vec<bool>]) {
        let mut pieces: Vec<(f64, f64)> = Vec::new();
        for (band, ends) in self.bands.iter().zip(ends) {
            let mut first = 0;
            for w in 0..band.words.len() {
                if w + 1 == band.words.len() || ends[w] {
                    pieces.push((band.words[first].x0, band.words[w].x1));
                    first = w + 1;
                }
            }
        }
        pieces.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let slack = 0.3 * self.height;
        let mut found = Vec::new();
        for i in 0..=cuts.len() {
            let left = if i > 0 { cuts[i - 1] } else { f64::NEG_INFINITY };
            let right = if i < cuts.len() { cuts[i] } else { f64::INFINITY };
            let own: Vec<(f64, f64)> = pieces
                .iter()
                .copied()
                .filter(|&(a, b)| a > left - slack && b < right + slack)
                .collect();
            let mut end = f64::NEG_INFINITY;
            for (k, &(a, b)) in own.iter().enumerate() {
                if k.min(own.len() - k) >= 2 && a - end > 0.6 * self.height {
                    found.push((a + end) / 2.0);
                }
                end = end.max(b);
            }
        }
        cuts.extend(found);
        cuts.sort_by(|a, b| a.total_cmp(b));
    }

    /// What tells whether band `i` goes on with the row of the one above.
    fn row(&self, i: usize, pieces: &[Vec<Piece>], layout: &Layout) -> [f32; ROW] {
        let (one, two) = (&self.bands[i - 1], &self.bands[i]);
        let columns = layout.columns;
        let (above, below) = (&layout.places[i - 1], &layout.places[i]);
        let shared: Vec<usize> =
            (0..columns).filter(|&k| above[k].is_some() && below[k].is_some()).collect();
        let only_above = (0..columns).filter(|&k| above[k].is_some() && below[k].is_none()).count();
        let only_below = (0..columns).filter(|&k| above[k].is_none() && below[k].is_some()).count();
        let mut longest = 0.0f64;
        for rule in &self.page.rules {
            if rule.is_level && one.y < rule.at && rule.at < two.y {
                longest = longest.max(rule.to - rule.from);
            }
        }
        let starts: Vec<&str> = pieces[i].iter().map(|p| two.words[p.first].text).collect();
        let starts_above: Vec<&str> =
            pieces[i - 1].iter().map(|p| one.words[p.first].text).collect();
        let first = |text: &str| text.chars().next().unwrap_or(' ');
        let share = |texts: &[&str], is: &dyn Fn(&str) -> bool| {
            texts.iter().filter(|text| is(text)).count() as f64 / texts.len() as f64
        };
        let ends_open = shared
            .iter()
            .filter(|&&k| {
                let end = above[k].map_or("", |piece| one.words[piece.last].text);
                end.chars().next_back().is_some_and(|c| "-,(/&".contains(c))
            })
            .count();
        let widest = pieces[i]
            .iter()
            .map(|p| two.words[p.last].x1 - two.words[p.first].x0)
            .fold(f64::NEG_INFINITY, |a, b| a.max(b));
        // A text goes on in the next line only if that line's first word had no room in this one.
        let (mut least_room, mut rooms, mut wraps, mut numbers) = (f64::INFINITY, 0, 0, 0);
        for ((above, below), ends) in above.iter().zip(below).zip(&layout.ends) {
            let (Some(above), Some(below)) = (above, below) else { continue };
            if above.columns > 1 || below.columns > 1 {
                continue;
            }
            let (start, next) = (&one.words[above.first], &two.words[below.first]);
            let own = one.words[above.last].x1 - start.x0;
            let wanted = own + 0.3 * self.height + next.x1 - next.x0;
            let room = (ends.1 - ends.0 - wanted) / self.height;
            least_room = least_room.min(room);
            rooms += 1;
            wraps += (room > 0.5) as usize;
            numbers += (has_digits(start.text) && has_digits(next.text)) as usize;
        }
        let far = self.far(i, layout);
        let step = self.steps[i - 1];
        let against = |other: Option<&f64>| other.map_or(-1.0, |other| step / other.max(1e-3));
        let width = (self.right - self.left).max(1e-3);
        let (first_above, first_below) = (above[0].is_some(), below[0].is_some());
        let all: [f64; ROW] = [
            step / self.height,
            step / self.usual_step.max(1e-3),
            flag(longest > 0.0),
            shared.len() as f64 / columns as f64,
            only_above as f64 / columns as f64,
            only_below as f64 / columns as f64,
            flag(first_above),
            flag(first_below),
            share(&starts, &|text| first(text).is_ascii_lowercase()),
            share(&starts, &has_digits),
            share(&starts_above, &has_digits),
            ends_open as f64 / shared.len().max(1) as f64,
            two.words.len() as f64 / one.words.len() as f64,
            two.height / one.height,
            self.weights[i] / self.weight,
            self.weights[i - 1] / self.weight,
            i as f64,
            self.bands.len() as f64,
            columns as f64,
            self.steps.get(i).map_or(9.0, |step| step / self.height),
            widest / width,
            flag(first_below && first(two.words[0].text).is_ascii_uppercase()),
            longest / width,
            share(&starts, &|text| "(±)".contains(first(text))),
            step / self.least_step.max(1e-3),
            (two.words[0].x0 - one.words[0].x0) / self.height,
            if rooms > 0 { least_room } else { -9.0 },
            if rooms > 0 { wraps as f64 / rooms as f64 } else { -1.0 },
            numbers as f64 / rooms.max(1) as f64,
            layout.with_first,
            layout.filled,
            layout.ranks[i - 1] as f64 / (self.steps.len() - 1).max(1) as f64,
            against(if i > 1 { self.steps.get(i - 2) } else { None }),
            against(self.steps.get(i)),
            far[0],
            far[1],
            far[2],
            far[3],
            far[4],
        ];
        all.map(|value| value as f32)
    }

    /// The next band above band `i` with something in the same columns: how far away it is, against
    /// the usual height and the least step, in how many of these columns both have numbers or are
    /// nothing but numbers, and how many bands away it is. Between them may stand the second line of a label, which says nothing
    /// about the numbers beside it.
    fn far(&self, i: usize, layout: &Layout) -> [f64; 5] {
        const MOST: usize = 9;
        let two = &self.bands[i];
        for back in 1..i.min(MOST) + 1 {
            let one = &self.bands[i - back];
            let (mut shared, mut numbers, mut plain) = (0usize, 0usize, 0usize);
            for (above, below) in layout.places[i - back].iter().zip(&layout.places[i]) {
                if let (Some(above), Some(below)) = (above, below) {
                    let has_numbers = has_digits(one.words[above.first].text)
                        && has_digits(two.words[below.first].text);
                    shared += 1;
                    numbers += has_numbers as usize;
                    plain += (is_plain(one, above) && is_plain(two, below)) as usize;
                }
            }
            if shared > 0 {
                let step = two.y - one.y;
                let share = |count: usize| count as f64 / shared as f64;
                return [
                    step / self.height,
                    step / self.least_step.max(1e-3),
                    share(numbers),
                    share(plain),
                    back as f64,
                ];
            }
        }
        [-1.0, -1.0, -1.0, -1.0, 0.0]
    }

    fn row_looks(&self, pieces: &[Vec<Piece>], rows: &[Vec<usize>]) -> Vec<RowLook> {
        rows.iter()
            .map(|row| {
                let (mut weight, mut count) = (0.0, 0usize);
                let (mut digits, mut cells) = (0usize, 0usize);
                for &band in row {
                    for word in &self.bands[band].words {
                        weight += word.weight;
                        count += 1;
                    }
                    for piece in &pieces[band] {
                        digits += has_digits(self.bands[band].words[piece.first].text) as usize;
                        cells += 1;
                    }
                }
                RowLook { weight: weight / count as f64, digits: digits as f64 / cells as f64 }
            })
            .collect()
    }

    /// What tells whether a row is a head.
    fn head(
        &self,
        i: usize,
        rows: &[Vec<usize>],
        pieces: &[Vec<Piece>],
        looks: &[RowLook],
        columns: usize,
    ) -> [f32; HEAD] {
        let bands = self.bands;
        let (first, last) = (rows[i][0], rows[i][rows[i].len() - 1]);
        let (top, bottom) = (bands[first].y, bands[last].y);
        let before = if first > 0 { bands[first - 1].y } else { top - 3.0 * bands[0].height };
        let after = match bands.get(last + 1) {
            Some(next) => next.y,
            None => bottom + 3.0 * bands[bands.len() - 1].height,
        };
        let whole: Vec<f64> = self
            .page
            .rules
            .iter()
            .filter(|rule| rule.is_level && rule.to - rule.from > 0.6 * (self.right - self.left))
            .map(|rule| rule.at)
            .collect();
        let usual = median(looks.iter().map(|look| look.weight).collect()).max(1e-3);
        let own: Vec<&Piece> = rows[i].iter().flat_map(|&band| &pieces[band]).collect();
        let mut filled = vec![false; columns];
        for piece in &own {
            filled.iter_mut().skip(piece.column).take(piece.columns).for_each(|is| *is = true);
        }
        let mut small = 0;
        for &band in &rows[i] {
            for piece in &pieces[band] {
                let text = bands[band].words[piece.first].text;
                small += text.starts_with(|c: char| c.is_ascii_lowercase()) as usize;
            }
        }
        let later = &looks[i + 1..];
        let mean = |value: &dyn Fn(&RowLook) -> f64| {
            if later.is_empty() {
                return 0.0;
            }
            later.iter().fold(0.0, |sum, look| sum + value(look)) / later.len() as f64
        };
        let all: [f64; HEAD] = [
            i as f64,
            rows.len() as f64,
            looks[i].weight / usual,
            looks[i].digits,
            filled.iter().filter(|&&is| is).count() as f64 / columns as f64,
            flag(filled[0]),
            flag(whole.iter().any(|&at| bottom < at && at < after)),
            flag(whole.iter().any(|&at| before < at && at < top)),
            whole.len().min(20) as f64,
            own.iter().filter(|piece| piece.columns > 1).count() as f64,
            mean(&|look| look.digits),
            mean(&|look| look.weight) / usual,
            columns as f64,
            small as f64 / own.len() as f64,
            rows[i].len() as f64,
        ];
        all.map(|value| value as f32)
    }
}

/// The value in the middle, or the mean of the two there.
pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let half = values.len() / 2;
    match values.len() {
        0 => 0.0,
        n if n % 2 == 1 => values[half],
        _ => (values[half - 1] + values[half]) / 2.0,
    }
}

fn has_digits(text: &str) -> bool {
    text.bytes().any(|byte| byte.is_ascii_digit())
}

/// Whether a piece is a whole number and nothing else. No cell has two of them below each other.
fn is_plain(band: &Band, piece: &Piece) -> bool {
    let text = band.words[piece.first].text;
    // "2002-" goes on in the next line.
    let is_whole = !text.ends_with(['.', ',', '-', '−']);
    let is_number =
        has_digits(text) && text.chars().all(|c| c.is_ascii_digit() || ".,<>=+-−%*".contains(c));
    is_number && is_whole && piece.first == piece.last
}

fn flag(is: bool) -> f64 {
    is as usize as f64
}
