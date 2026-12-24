// SPDX-License-Identifier: Apache-2.0

//! Finds light text on dark boxes, and paints it as dark text on paper.
//!
//! A box is an area of one dark shade with something light in it, such as the head of a table.
//! All that is on it turns into ink, by how far it is from the box's shade, and the shade turns
//! into paper. Most pages have no box, and for those only the shades of small cells are found.
//!
//! `train/netra/boxes.py` is the plain version, and gives the same bytes.

use crate::lines::root;
use crate::page::GreyPage;
use std::ops::Range;
use std::simd::cmp::{SimdOrd, SimdPartialOrd};
use std::simd::num::SimdUint;
use std::simd::{Select, u8x16, u8x32, u16x16, u16x32};

/// Side of a square that has one shade. Every second pixel of every second row counts.
const CELL: usize = 16;
/// How far pixels of a box may be from its shade.
const NEAR: usize = 16;
/// Percent of a cell's pixels that have to be that near.
const FLAT: usize = 45;
/// A box's shade is below this.
const DARK: usize = 200;
/// How far the shades of neighboring cells of a box may be apart.
const STEP: usize = 12;
/// Pixels of a box in its cells, or they aren't part of it.
const SEED: usize = 64;
/// Text is lighter than the box by at least this.
const LIGHT: usize = 50;
/// One in so many of the box's pixels has to be that light.
const LEAST_LIGHT: usize = 200;
/// An end of the box's shade is sharp if it gets that light within so many pixels,
const REACH: usize = 4;
/// and this many percent of them have to be sharp.
const SHARP: usize = 60;
/// A light area on the box with both sides at least this long may be a panel,
const PANEL: usize = 32;
/// if it fills this many percent of its bounds,
const FULL: usize = 94;
/// or is so many times longer than high, or higher than long.
const LONG: usize = 3;
/// A box of fewer cells might also be thick letters,
const SMALL: usize = 60;
/// unless it fills this many percent of its bounds.
const BOX: usize = 80;

/// The mean of a flat cell is at most this: 45% of it is below 216, and the rest at most 255.
const BRIGHTEST: usize = 237;
/// The shade of a cell that can't be part of a box.
const NO_SHADE: u8 = 255;

/// Pixels next to each other in one row.
#[derive(Clone, Copy, Default)]
struct Run {
    from: u32,
    to: u32,
}

/// Runs by row, of which those that touch from row to row belong to one group.
#[derive(Default)]
struct Runs {
    runs: Vec<Run>,
    /// Where each row's runs start, and where the last row's end.
    starts: Vec<usize>,
    /// The run that leads to the group's first run, which leads to itself.
    parents: Vec<u32>,
}

/// What is known of a group of runs, at the place of its first run.
#[derive(Clone, Copy)]
struct Group {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
    size: usize,
    is_outside: bool,
}

const NO_GROUP: Group =
    Group { left: usize::MAX, top: usize::MAX, right: 0, bottom: 0, size: 0, is_outside: false };

/// The part of the page with one area's cells, and one cell more on each side.
#[derive(Clone, Copy)]
struct Part {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    shade: usize,
    number: u32,
    cells: usize,
}

/// The page with its boxes painted over, and the memory that this takes.
#[derive(Default)]
pub struct Boxes {
    /// By cell: its shade, and the number of its area, from 1.
    shades: Vec<u8>,
    numbers: Vec<u32>,
    cols: usize,
    sums: Vec<u16>,
    /// The cells of one area, and their shades.
    cells: Vec<usize>,
    sorted: Vec<u8>,
    /// Pixels of the box's shade, and all others.
    near: Runs,
    rest: Runs,
    seeds: Vec<u32>,
    groups: Vec<Group>,
    painted: GreyPage,
}

impl Boxes {
    pub fn bytes(&self) -> usize {
        let runs = |r: &Runs| {
            r.runs.capacity() * size_of::<Run>()
                + r.starts.capacity() * size_of::<usize>()
                + r.parents.capacity() * size_of::<u32>()
        };
        self.shades.capacity()
            + self.numbers.capacity() * size_of::<u32>()
            + self.cells.capacity() * size_of::<usize>()
            + runs(&self.near)
            + runs(&self.rest)
            + self.seeds.capacity() * size_of::<u32>()
            + self.groups.capacity() * size_of::<Group>()
            + self.painted.pixels.capacity()
    }

    /// The page with light text on dark boxes turned into dark text on paper, or `None` if it has
    /// none. `flip` is 255 for a page whose light and dark change places first, and otherwise 0.
    pub fn repaint(&mut self, page: &GreyPage, flip: u8) -> Option<&GreyPage> {
        self.find_shades(page, flip);
        self.numbers.clear();
        self.numbers.resize(self.shades.len(), 0);
        let mut number = 0;
        let mut is_painted = false;
        for first in 0..self.shades.len() {
            if self.shades[first] == NO_SHADE || self.numbers[first] != 0 {
                continue;
            }
            number += 1;
            let Some(part) = self.grow(first, number, page) else {
                continue;
            };
            if !self.find_box(page, flip, &part) {
                continue;
            }
            if !is_painted {
                is_painted = true;
                self.copy(page, flip);
            }
            self.paint(page, flip, &part);
        }
        if is_painted { Some(&self.painted) } else { None }
    }

    fn find_shades(&mut self, page: &GreyPage, flip: u8) {
        self.cols = page.width.div_ceil(CELL);
        self.shades.clear();
        for y in (0..page.height).step_by(CELL) {
            let h = (page.height - y).min(CELL);
            self.sums.clear();
            self.sums.resize(page.width, 0);
            for r in (0..h).step_by(2) {
                add(&mut self.sums, page.row(y + r), flip);
            }
            for x in (0..page.width).step_by(CELL) {
                let w = (page.width - x).min(CELL);
                let mut sum = 0;
                for &v in self.sums[x..x + w].iter().step_by(2) {
                    sum += v as usize;
                }
                let count = h.div_ceil(2) * w.div_ceil(2);
                let shade = if sum > BRIGHTEST * count {
                    NO_SHADE
                } else if w == CELL && h == CELL {
                    full_cell_shade(page, y, x, flip, sum)
                } else {
                    cell_shade(page, (y, x), (h, w), flip, sum)
                };
                self.shades.push(shade);
            }
        }
    }

    /// Gives all cells that hang together with the first one its number. The part of the page
    /// around them, if at least 2 by 2 of them form a block.
    fn grow(&mut self, first: usize, number: u32, page: &GreyPage) -> Option<Part> {
        let (cols, rows) = (self.cols, self.shades.len() / self.cols);
        self.cells.clear();
        self.cells.push(first);
        self.numbers[first] = number;
        let mut next = 0;
        while next < self.cells.len() {
            let at = self.cells[next];
            next += 1;
            let (r, c) = (at / cols, at % cols);
            let neighbors = [
                (r > 0, at.wrapping_sub(cols)),
                (r + 1 < rows, at + cols),
                (c > 0, at.wrapping_sub(1)),
                (c + 1 < cols, at + 1),
            ];
            for (is_there, to) in neighbors {
                if is_there
                    && self.shades[to] != NO_SHADE
                    && self.numbers[to] == 0
                    && self.shades[to].abs_diff(self.shades[at]) as usize <= STEP
                {
                    self.numbers[to] = number;
                    self.cells.push(to);
                }
            }
        }

        let is_mine = |at: usize| self.numbers[at] == number;
        let is_block = |&at: &usize| {
            at % cols + 1 < cols
                && at / cols + 1 < rows
                && is_mine(at + 1)
                && is_mine(at + cols)
                && is_mine(at + cols + 1)
        };
        if !self.cells.iter().any(is_block) {
            return None;
        }
        self.sorted.clear();
        let (mut left, mut top, mut right, mut bottom) = (cols, rows, 0, 0);
        for &at in &self.cells {
            self.sorted.push(self.shades[at]);
            (left, right) = (left.min(at % cols), right.max(at % cols));
            (top, bottom) = (top.min(at / cols), bottom.max(at / cols));
        }
        self.sorted.sort_unstable();
        Some(Part {
            x0: left.max(1) * CELL - CELL,
            y0: top.max(1) * CELL - CELL,
            x1: ((right + 2) * CELL).min(page.width),
            y1: ((bottom + 2) * CELL).min(page.height),
            shade: self.sorted[self.sorted.len() / 2] as usize,
            number,
            cells: self.cells.len(),
        })
    }

    /// Whether this is a box with light text. Then `near` has the runs of its shade, and `rest`
    /// those of what is on it.
    fn find_box(&mut self, page: &GreyPage, flip: u8, part: &Part) -> bool {
        let (h, w) = (part.y1 - part.y0, part.x1 - part.x0);
        // The pixels of the shade that hang together and start in the area's cells.
        let range = (part.shade.max(NEAR) - NEAR, (part.shade + NEAR).min(255));
        self.near.clear();
        for y in part.y0..part.y1 {
            self.near.add_row(&page.row(y)[part.x0..part.x1], flip, range);
        }
        self.near.link(0);
        self.seeds.clear();
        self.seeds.resize(self.near.runs.len(), 0);
        for y in 0..h {
            let first = (part.y0 + y) / CELL * self.cols;
            for i in self.near.row(y) {
                let root = root(&mut self.near.parents, i);
                let run = self.near.runs[i];
                let (from, to) = (part.x0 + run.from as usize, part.x0 + run.to as usize);
                let mut x = from;
                while x < to && (self.seeds[root] as usize) < SEED {
                    let end = (x / CELL * CELL + CELL).min(to);
                    if self.numbers[first + x / CELL] == part.number {
                        self.seeds[root] += (end - x) as u32;
                    }
                    x = end;
                }
            }
        }
        let (near, seeds) = (&mut self.near, &self.seeds);
        near.keep(|root| seeds[root] as usize >= SEED);
        if near.runs.is_empty() {
            return false;
        }

        // What lies between them is on the box, unless it goes on outside, or is a panel.
        self.rest.fill_gaps(near, w as u32);
        self.rest.link(1);
        self.groups.clear();
        self.groups.resize(self.rest.runs.len(), NO_GROUP);
        // At the page's edge there is no outside.
        let is_open_side = [part.x0 > 0, part.x1 < page.width];
        for y in 0..h {
            let is_open_row = y == 0 && part.y0 > 0 || y + 1 == h && part.y1 < page.height;
            for i in self.rest.row(y) {
                let root = root(&mut self.rest.parents, i);
                let (from, to) = (self.rest.runs[i].from as usize, self.rest.runs[i].to as usize);
                let group = &mut self.groups[root];
                (group.left, group.right) = (group.left.min(from), group.right.max(to));
                (group.top, group.bottom) = (group.top.min(y), y + 1);
                group.size += to - from;
                group.is_outside |=
                    is_open_row || is_open_side[0] && from == 0 || is_open_side[1] && to == w;
            }
        }
        let groups = &self.groups;
        self.rest.keep(|root| !groups[root].is_outside && !groups[root].is_panel());

        let ground = self.near.size();
        let least = (part.shade + LIGHT) as u8;
        let mut light = 0;
        for y in 0..h {
            let row = &page.row(part.y0 + y)[part.x0..part.x1];
            for i in self.rest.row(y) {
                let run = self.rest.runs[i];
                let pixels = &row[run.from as usize..run.to as usize];
                light += pixels.iter().filter(|&&v| v ^ flip >= least).count();
            }
        }
        if light * LEAST_LIGHT < ground || !self.has_edges(page, flip, part) {
            return false;
        }
        if part.cells >= SMALL {
            return true;
        }
        let (mut left, mut top, mut right, mut bottom) = (w, h, 0, 0);
        for runs in [&self.near, &self.rest] {
            for y in 0..h {
                for i in runs.row(y) {
                    left = left.min(runs.runs[i].from as usize);
                    right = right.max(runs.runs[i].to as usize);
                    (top, bottom) = (top.min(y), bottom.max(y + 1));
                }
            }
        }
        (ground + self.rest.size()) * 100 >= (right - left) * (bottom - top) * BOX
    }

    /// Whether most ends of the ground's rows toward something lighter are sharp. Where a page only
    /// gets lighter bit by bit, the ground is paper in a shadow.
    fn has_edges(&self, page: &GreyPage, flip: u8, part: &Part) -> bool {
        let least = part.shade + LIGHT;
        let (mut ends, mut sharp) = (0, 0);
        for y in part.y0..part.y1 {
            let row = &page.row(y)[part.x0..part.x1];
            for i in self.near.row(y - part.y0) {
                let (from, to) = (self.near.runs[i].from as usize, self.near.runs[i].to as usize);
                let before = &row[from.max(REACH) - REACH..from];
                let after = &row[to..(to + REACH).min(row.len())];
                for (nearest, all) in [(before.last(), before), (after.first(), after)] {
                    if nearest.is_some_and(|&v| (v ^ flip) as usize > part.shade) {
                        ends += 1;
                        sharp += all.iter().any(|&v| (v ^ flip) as usize >= least) as usize;
                    }
                }
            }
        }
        sharp * 100 >= ends * SHARP
    }

    fn copy(&mut self, page: &GreyPage, flip: u8) {
        let to = &mut self.painted;
        (to.width, to.height, to.stride, to.dpi) = (page.width, page.height, page.width, page.dpi);
        to.pixels.clear();
        for y in 0..page.height {
            to.pixels.extend(page.row(y).iter().map(|&v| v ^ flip));
        }
    }

    fn paint(&mut self, page: &GreyPage, flip: u8, part: &Part) {
        let mut table = [0u8; 256];
        for (v, to) in table.iter_mut().enumerate() {
            *to = 255 - (v.abs_diff(part.shade) * 255 / (255 - part.shade)).min(255) as u8;
        }
        for runs in [&self.near, &self.rest] {
            for y in 0..part.y1 - part.y0 {
                let from = &page.row(part.y0 + y)[part.x0..part.x1];
                let at = (part.y0 + y) * page.width + part.x0;
                let to = &mut self.painted.pixels[at..at + from.len()];
                for i in runs.row(y) {
                    let (a, b) = (runs.runs[i].from as usize, runs.runs[i].to as usize);
                    for (to, &v) in to[a..b].iter_mut().zip(&from[a..b]) {
                        *to = table[(v ^ flip) as usize];
                    }
                }
            }
        }
    }
}

impl Group {
    fn is_panel(&self) -> bool {
        let (wide, high) = (self.right - self.left, self.bottom - self.top);
        let (long, short) = (wide.max(high), wide.min(high));
        short >= PANEL && (self.size * 100 >= wide * high * FULL || long >= LONG * short)
    }
}

impl Runs {
    fn clear(&mut self) {
        self.runs.clear();
        self.starts.clear();
        self.starts.push(0);
    }

    /// The numbers of the runs of row `y`.
    fn row(&self, y: usize) -> Range<usize> {
        self.starts[y]..self.starts[y + 1]
    }

    fn size(&self) -> usize {
        self.runs.iter().map(|run| (run.to - run.from) as usize).sum()
    }

    /// Adds the runs of a row's pixels that are in the range, with both its ends.
    fn add_row(&mut self, row: &[u8], flip: u8, (least, most): (usize, usize)) {
        let mut open = None;
        let mut put = |x: usize| match open.take() {
            None => open = Some(x as u32),
            Some(from) => self.runs.push(Run { from, to: x as u32 }),
        };
        let mut before = 0; // whether the pixel before is in the range
        let (first, span) = (least as u8, (most - least) as u8);
        let mut blocks = row.chunks_exact(32);
        let mut x = 0;
        for block in &mut blocks {
            let away = (u8x32::from_slice(block) ^ u8x32::splat(flip)) - u8x32::splat(first);
            let is_in = away.simd_le(u8x32::splat(span)).to_bitmask() as u32;
            let mut changes = is_in ^ (is_in << 1 | before);
            before = is_in >> 31;
            while changes != 0 {
                put(x + changes.trailing_zeros() as usize);
                changes &= changes - 1;
            }
            x += 32;
        }
        for &v in blocks.remainder() {
            let is_in = ((v ^ flip).wrapping_sub(first) <= span) as u32;
            if is_in != before {
                put(x);
            }
            before = is_in;
            x += 1;
        }
        if before == 1 {
            put(x);
        }
        self.starts.push(self.runs.len());
    }

    /// Joins runs of neighboring rows that share a column, or with a reach of 1 also a corner.
    fn link(&mut self, reach: u32) {
        self.parents.clear();
        self.parents.extend(0..self.runs.len() as u32);
        for y in 1..self.starts.len() - 1 {
            let (mut i, mut j) = (self.starts[y - 1], self.starts[y]);
            let ends = (self.starts[y], self.starts[y + 1]);
            while i < ends.0 && j < ends.1 {
                let (a, b) = (self.runs[i], self.runs[j]);
                if a.from < b.to + reach && b.from < a.to + reach {
                    let (a, b) = (root(&mut self.parents, i), root(&mut self.parents, j));
                    self.parents[a.max(b)] = a.min(b) as u32;
                }
                if a.to < b.to {
                    i += 1;
                } else {
                    j += 1;
                }
            }
        }
    }

    /// Leaves only the groups whose first run passes. Their parents are then no longer known.
    fn keep(&mut self, passes: impl Fn(usize) -> bool) {
        let mut kept = 0;
        let mut i = 0;
        for y in 1..self.starts.len() {
            while i < self.starts[y] {
                if passes(root(&mut self.parents, i)) {
                    self.runs[kept] = self.runs[i];
                    kept += 1;
                }
                i += 1;
            }
            self.starts[y] = kept;
        }
        self.runs.truncate(kept);
    }

    /// Takes all pixels that the other runs leave out, in rows of `w` pixels.
    fn fill_gaps(&mut self, others: &Runs, w: u32) {
        self.clear();
        for y in 0..others.starts.len() - 1 {
            let mut from = 0;
            for i in others.row(y) {
                let run = others.runs[i];
                if run.from > from {
                    self.runs.push(Run { from, to: run.from });
                }
                from = run.to;
            }
            if from < w {
                self.runs.push(Run { from, to: w });
            }
            self.starts.push(self.runs.len());
        }
    }
}

fn add(sums: &mut [u16], row: &[u8], flip: u8) {
    let mut to = sums.chunks_exact_mut(32);
    let mut from = row.chunks_exact(32);
    for (sums, row) in (&mut to).zip(&mut from) {
        let row = u8x32::from_slice(row) ^ u8x32::splat(flip);
        (u16x32::from_slice(sums) + row.cast::<u16>()).copy_to_slice(sums);
    }
    for (sum, &v) in to.into_remainder().iter_mut().zip(from.remainder()) {
        *sum += (v ^ flip) as u16;
    }
}

/// The mean of a cell's brighter or of its darker pixels, whichever are more, or `NO_SHADE` if it
/// can't be part of a box. `total` is the sum of the pixels.
fn cell_shade(
    page: &GreyPage,
    (y, x): (usize, usize),
    (h, w): (usize, usize),
    flip: u8,
    total: usize,
) -> u8 {
    let count = h.div_ceil(2) * w.div_ceil(2);
    let least = total.div_ceil(count);
    let sum_up = |passes: &dyn Fn(usize) -> bool| {
        let (mut sum, mut some) = (0, 0);
        for r in (0..h).step_by(2) {
            for &v in page.row(y + r)[x..x + w].iter().step_by(2) {
                let v = (v ^ flip) as usize;
                if passes(v) {
                    (sum, some) = (sum + v, some + 1);
                }
            }
        }
        (sum, some)
    };
    let (sum, some) = sum_up(&|v| v >= least);
    let shade = shade(sum, some, total, count);
    let (_, near) = sum_up(&|v| v.abs_diff(shade) <= NEAR);
    checked(shade, near, count)
}

fn shade(bright_sum: usize, bright: usize, total: usize, count: usize) -> usize {
    if 2 * bright >= count { bright_sum / bright } else { (total - bright_sum) / (count - bright) }
}

fn checked(shade: usize, near: usize, count: usize) -> u8 {
    if shade < DARK && near * 100 >= count * FLAT { shade as u8 } else { NO_SHADE }
}

/// Ones in the even lanes.
const EVEN: [u16; 16] = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0];

fn full_cell_shade(page: &GreyPage, y: usize, x: usize, flip: u8, total: usize) -> u8 {
    const COUNT: usize = CELL * CELL / 4;
    let (even, zero) = (u16x16::from_array(EVEN), u16x16::splat(0));
    let mut rows = [zero; CELL / 2];
    for (r, row) in rows.iter_mut().enumerate() {
        let pixels = u8x16::from_slice(&page.row(y + 2 * r)[x..x + CELL]) ^ u8x16::splat(flip);
        *row = pixels.cast::<u16>();
    }
    let least = u16x16::splat(total.div_ceil(COUNT) as u16);
    let (mut sums, mut counts) = (zero, zero);
    for row in rows {
        let is_bright = row.simd_ge(least);
        sums += is_bright.select(row * even, zero);
        counts += is_bright.select(even, zero);
    }
    let (sum, some) = (sums.reduce_sum() as usize, counts.reduce_sum() as usize);
    let shade = shade(sum, some, total, COUNT);
    let middle = u16x16::splat(shade as u16);
    let mut near = zero;
    for row in rows {
        let away = row.simd_max(middle) - row.simd_min(middle);
        near += away.simd_le(u16x16::splat(NEAR as u16)).select(even, zero);
    }
    checked(shade, near.reduce_sum() as usize, COUNT)
}
