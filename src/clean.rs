// SPDX-License-Identifier: Apache-2.0

//! Turns a grey page into ink: 0 is paper and 255 is black, whatever the light was.
//!
//! `train/netra/page.py` is the plain version. Both work on integers and give the same bytes.

use crate::boxes::Boxes;
use crate::page::GreyPage;
use std::simd::cmp::{SimdOrd, SimdPartialOrd};
use std::simd::num::SimdUint;
use std::simd::{Select, Simd, u8x32, u16x32};

/// Side of a tile that has one paper level.
pub const TILE: usize = 32;
const DARKEST_PAPER: usize = 64;
/// The page at full size, half size and so on.
pub const LEVELS: usize = 5;
/// A page whose median is darker than this has light text on black.
const DARK_PAGE: usize = 96;

/// An 8-bit image without gaps between its rows.
#[derive(Clone, Default)]
pub struct Image {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl Image {
    /// Takes a new size and keeps the memory. The pixels hold old values.
    pub fn reshape(&mut self, h: usize, w: usize) {
        (self.h, self.w) = (h, w);
        if self.data.len() < h * w {
            self.data.resize(h * w, 0);
        }
    }

    #[inline]
    pub fn row(&self, y: usize) -> &[u8] {
        &self.data[y * self.w..(y + 1) * self.w]
    }

    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [u8] {
        &mut self.data[y * self.w..(y + 1) * self.w]
    }
}

/// The ink of a page, and the memory that finding it takes.
#[derive(Default)]
pub struct Ink {
    pub levels: [Image; LEVELS],
    boxes: Boxes,
    /// Paper levels by tile, and a copy of them while they are smoothed.
    paper: Vec<usize>,
    before: Vec<usize>,
    /// For one row of pixels, each tile's paper level and what it scales ink by.
    papers: Vec<u16>,
    scales: Vec<u16>,
    contrast: u8,
}

impl Ink {
    /// The page has to have at least one pixel.
    pub fn read(&mut self, page: &GreyPage) {
        let flip = if is_dark(page) { 255 } else { 0 };
        let mut boxes = std::mem::take(&mut self.boxes);
        let (page, flip) = match boxes.repaint(page, flip) {
            Some(painted) => (painted, 0),
            None => (page, flip),
        };
        self.find_paper(page, flip);
        self.remove_paper(page, flip);
        self.boxes = boxes;
        for i in 1..LEVELS {
            let (fine, coarse) = self.levels.split_at_mut(i);
            halve(&fine[i - 1], &mut coarse[0]);
        }
        self.contrast = self.find_contrast();
    }

    pub fn bytes(&self) -> usize {
        self.levels.iter().map(|level| level.data.capacity()).sum::<usize>()
            + self.boxes.bytes()
            + (self.paper.capacity() + self.before.capacity()) * size_of::<usize>()
    }

    /// How dark the page's darkest thousandth is, but at least 64.
    pub fn contrast(&self) -> u8 {
        self.contrast
    }

    fn find_contrast(&self) -> u8 {
        let image = &self.levels[1];
        let counts = histogram(&image.data[..image.w * image.h]);
        let mut count = 0;
        for v in (64..256usize).rev() {
            count += counts[v] as usize;
            if count * 1000 >= image.w * image.h {
                return v as u8;
            }
        }
        64
    }

    fn find_paper(&mut self, page: &GreyPage, flip: u8) {
        let (rows, cols) = (page.height.div_ceil(TILE), page.width.div_ceil(TILE));
        self.paper.clear();
        for r in 0..rows {
            for c in 0..cols {
                self.paper.push(tile_paper(page, r * TILE, c * TILE, flip));
            }
        }

        // A tile far darker than the page's paper is a picture or a bar.
        self.before.clear();
        self.before.extend_from_slice(&self.paper);
        self.before.sort_unstable();
        let usual = self.before[self.before.len() * 4 / 5];
        let least = DARKEST_PAPER.max(usual * 5 / 8);
        let usual = usual.max(DARKEST_PAPER);
        for row in self.paper.chunks_exact_mut(cols) {
            fill_dark(row, least, usual);
        }

        smooth(&mut self.paper, &mut self.before, rows, cols, cols);
        smooth(&mut self.paper, &mut self.before, cols, rows, 1);
    }

    fn remove_paper(&mut self, page: &GreyPage, flip: u8) {
        let (rows, cols) = (page.height.div_ceil(TILE), page.width.div_ceil(TILE));
        let out = &mut self.levels[0];
        out.reshape(page.height, page.width);
        self.papers.resize(cols, 0);
        self.scales.resize(cols, 0);
        for y in 0..page.height {
            // The row is `down` past the middle of the tiles `top`, on the way to `bottom`.
            let (at, down) = ((y + TILE / 2) / TILE, (y + TILE / 2) % TILE);
            let (top, bottom) = (at.max(1) - 1, at.min(rows - 1));
            for c in 0..cols {
                let (a, b) = (self.paper[top * cols + c], self.paper[bottom * cols + c]);
                let paper = (a * (TILE - down) + b * down + TILE / 2) / TILE;
                self.papers[c] = paper as u16;
                self.scales[c] = ((255 * 128 + paper / 2) / paper) as u16;
            }
            remove_from_row(page.row(y), &self.papers, &self.scales, flip, out.row_mut(y));
        }
    }
}

/// Whether the median of every eighth pixel of every eighth row is nearly black. With an even
/// count, it is the mean of the two in the middle.
fn is_dark(page: &GreyPage) -> bool {
    let mut counts = [0usize; 256];
    let mut total = 0;
    for y in (0..page.height).step_by(8) {
        for &v in page.row(y).iter().step_by(8) {
            counts[v as usize] += 1;
            total += 1;
        }
    }
    let ranked = |rank: usize| {
        let mut seen = 0;
        for v in 0..256 {
            seen += counts[v];
            if seen > rank {
                return v;
            }
        }
        255
    };
    ranked((total - 1) / 2) + ranked(total / 2) < 2 * DARK_PAGE
}

/// The mean of the pixels that are at least as bright as the tile's mean, over every second pixel
/// of every second row. Text is darker than the mean, so these are paper.
fn tile_paper(page: &GreyPage, y: usize, x: usize, flip: u8) -> usize {
    let (h, w) = ((page.height - y).min(TILE), (page.width - x).min(TILE));
    if h == TILE && w == TILE {
        return full_tile_paper(page, y, x, flip);
    }
    let (mut sum, mut count) = (0, 0);
    for r in (0..h).step_by(2) {
        for &v in page.row(y + r)[x..x + w].iter().step_by(2) {
            sum += (v ^ flip) as usize;
            count += 1;
        }
    }
    let (mut above, mut paper) = (0, 0);
    for r in (0..h).step_by(2) {
        for &v in page.row(y + r)[x..x + w].iter().step_by(2) {
            let v = (v ^ flip) as usize;
            if v * count >= sum {
                above += 1;
                paper += v;
            }
        }
    }
    (paper + above / 2) / above
}

/// Ones in the even lanes.
const EVEN: [u16; 32] = [
    1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
];

fn full_tile_paper(page: &GreyPage, y: usize, x: usize, flip: u8) -> usize {
    let (flip, even) = (u8x32::splat(flip), u16x32::from_array(EVEN));
    let mut rows = [u16x32::splat(0); TILE / 2];
    // 16 rows of 8 bits fit in each lane, and all 256 pixels in one lane.
    let mut sums = u16x32::splat(0);
    for (r, row) in rows.iter_mut().enumerate() {
        let pixels = u8x32::from_slice(&page.row(y + 2 * r)[x..x + TILE]) ^ flip;
        *row = pixels.cast::<u16>() * even;
        sums += *row;
    }
    let least = u16x32::splat(sums.reduce_sum().div_ceil(256));
    let zero = u16x32::splat(0);
    let (mut paper, mut above) = (zero, zero);
    for row in rows {
        let is_paper = row.simd_ge(least);
        paper += is_paper.select(row, zero);
        above += is_paper.select(even, zero);
    }
    let above = above.reduce_sum() as usize;
    (paper.reduce_sum() as usize + above / 2) / above
}

/// Gives each tile below `least` the mean of the nearest others to its left and right.
fn fill_dark(row: &mut [usize], least: usize, usual: usize) {
    let Some(first) = row.iter().position(|&v| v >= least) else {
        row.fill(usual);
        return;
    };
    let mut left = row[first];
    let mut c = 0;
    while c < row.len() {
        if row[c] >= least {
            left = row[c];
            c += 1;
            continue;
        }
        let next = row[c..].iter().position(|&v| v >= least);
        let (end, right) = match next {
            Some(n) => (c + n, row[c + n]),
            None => (row.len(), left),
        };
        row[c..end].fill((left + right + 1) / 2);
        c = end;
    }
}

/// Weighs each level with its two neighbors, 1 2 1, along `n` levels that are `step` apart.
fn smooth(levels: &mut [usize], before: &mut [usize], n: usize, others: usize, step: usize) {
    before.copy_from_slice(levels);
    let across = if step == 1 { n } else { 1 };
    for k in 0..others {
        for i in 0..n {
            let at = |i: usize| before[k * across + i * step];
            let (up, down) = (at(i.max(1) - 1), at((i + 1).min(n - 1)));
            levels[k * across + i * step] = (up + 2 * at(i) + down + 2) >> 2;
        }
    }
}

/// How far each pixel of 32 is on the way from one tile's middle to the next.
const RAMP: [u16; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
];

/// The ink of 32 pixels between the middles of two tiles.
#[inline(always)]
fn ink(grey: u8x32, paper: [u16; 2], scale: [u16; 2]) -> u8x32 {
    let between = |ends: [u16; 2]| {
        let ramp = u16x32::from_array(RAMP);
        let back = u16x32::splat(TILE as u16) - ramp;
        let mix = u16x32::splat(ends[0]) * back + u16x32::splat(ends[1]) * ramp;
        (mix + u16x32::splat(TILE as u16 / 2)) >> u16x32::splat(5)
    };
    let darker = between(paper).saturating_sub(grey.cast::<u16>());
    let ink = (darker * between(scale) + u16x32::splat(64)) >> u16x32::splat(7);
    ink.simd_min(u16x32::splat(255)).cast::<u8>()
}

fn remove_from_row(grey: &[u8], papers: &[u16], scales: &[u16], flip: u8, out: &mut [u8]) {
    let (w, last) = (grey.len(), papers.len() - 1);
    let flip = u8x32::splat(flip);
    // Stretch `s` starts at pixel 32 s - 16, so the first and the last lie partly outside.
    for s in 0..=papers.len() {
        let (a, b) = (s.max(1) - 1, s.min(last));
        let (paper, scale) = ([papers[a], papers[b]], [scales[a], scales[b]]);
        let start = s * TILE;
        if start >= TILE / 2 && start + TILE / 2 <= w {
            let at = start - TILE / 2;
            let pixels = u8x32::from_slice(&grey[at..at + TILE]) ^ flip;
            ink(pixels, paper, scale).copy_to_slice(&mut out[at..at + TILE]);
            continue;
        }
        let from = start.max(TILE / 2) - TILE / 2;
        let to = (start + TILE / 2).min(w);
        if from >= to {
            continue;
        }
        let skip = from + TILE / 2 - start;
        let mut some = [0u8; TILE];
        some[skip..skip + to - from].copy_from_slice(&grey[from..to]);
        let some = ink(u8x32::from_array(some) ^ flip, paper, scale).to_array();
        out[from..to].copy_from_slice(&some[skip..skip + to - from]);
    }
}

/// Means of 2 by 2 pixels. An odd last row or column counts twice.
pub fn halve(from: &Image, to: &mut Image) {
    to.reshape(from.h.div_ceil(2), from.w.div_ceil(2));
    for y in 0..to.h {
        let (above, below) = (from.row(2 * y), from.row((2 * y + 1).min(from.h - 1)));
        halve_rows(above, below, to.row_mut(y));
    }
}

fn halve_rows(above: &[u8], below: &[u8], out: &mut [u8]) {
    let w = above.len();
    let mut x = 0;
    while 2 * x + 64 <= w {
        let pairs = |row: &[u8]| {
            let low = u8x32::from_slice(&row[2 * x..2 * x + 32]);
            let high = u8x32::from_slice(&row[2 * x + 32..2 * x + 64]);
            let (even, odd) = low.deinterleave(high);
            even.cast::<u16>() + odd.cast::<u16>()
        };
        let mean: Simd<u16, 32> =
            (pairs(above) + pairs(below) + u16x32::splat(2)) >> u16x32::splat(2);
        mean.cast::<u8>().copy_to_slice(&mut out[x..x + 32]);
        x += 32;
    }
    while x < out.len() {
        let (a, b) = (2 * x, (2 * x + 1).min(w - 1));
        let sum = above[a] as u32 + above[b] as u32 + below[a] as u32 + below[b] as u32;
        out[x] = ((sum + 2) >> 2) as u8;
        x += 1;
    }
}

/// How often each value occurs. Four tables keep equal neighbors from waiting for each other.
pub fn histogram(values: &[u8]) -> [u32; 256] {
    let mut counts = [[0u32; 256]; 4];
    let mut fours = values.chunks_exact(4);
    for v in &mut fours {
        counts[0][v[0] as usize] += 1;
        counts[1][v[1] as usize] += 1;
        counts[2][v[2] as usize] += 1;
        counts[3][v[3] as usize] += 1;
    }
    for &v in fours.remainder() {
        counts[0][v as usize] += 1;
    }
    let mut total = [0; 256];
    for i in 0..256 {
        total[i] = counts[0][i] + counts[1][i] + counts[2][i] + counts[3][i];
    }
    total
}
