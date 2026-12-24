// SPDX-License-Identifier: Apache-2.0

//! Which way is up on a page, and how much it is skewed.
//!
//! With the right slope, sums along the lines of text change sharply from line to line. So each
//! slope gets a score, for the page as it is and for the page after a quarter turn.
//! `train/netra/pipeline.py` is the plain version.

use crate::clean::Image;
use std::simd::cmp::SimdOrd;
use std::simd::num::SimdUint;
use std::simd::{u8x16, u16x16, u16x32, u32x16, u64x8};

/// Pixels at half the page's size.
const STRIP: usize = 16;
/// Strips that are summed together. With all of them, a wrong slope that puts the lines of one
/// column on those of the next could win.
const WINDOW: usize = 16;
pub const SLOPE_UNITS: f64 = 512.0;
/// In units, about 10 degrees.
const STEEPEST: i32 = 90;
/// A quarter turn that scores this many times as much as the other one is right.
const CLEAR: u64 = 3;
/// But not on a page of fewer pixels at half its size, an eighth of a usual one.
const SMALL: usize = 120_000;
/// Rows of letters.
const SHORTEST: usize = 4;
const LONGEST: usize = 100;
/// Stretches of rows that tell the text's size. A single word can have as few.
const FEWEST: usize = 2;
/// Of a line's box, in heights of what most strips see of it.
const FULL_HEIGHT: f64 = 1.27;
/// The same, in heights of what they see of small letters and small text.
const LEAST_HEIGHT: f64 = 1.9;
/// Pixels at half the page's size. Strips see only parts of letters in taller boxes.
const LARGE: f64 = 40.0;

/// Memory for finding the slope.
#[derive(Default)]
pub struct Skew {
    /// How much the ink changes along each strip, for each row. A strip's rows are contiguous.
    strips: Vec<u16>,
    sums: Vec<u16>,
}

/// What makes the lines level, and how large the text then is.
#[derive(Clone, Copy, Debug)]
pub struct Turn {
    /// Quarter turns to the left.
    pub turns: usize,
    /// In units.
    pub slope: i32,
    /// The usual height of a line's box, in pixels at half the page's size, or 0.
    pub height: f64,
    /// The same if the page's small text is what counts.
    pub least: f64,
}

/// Finds the turn, which is 0 or 1 quarter turns to the left. If the other one is not much worse,
/// that comes second. This can't tell a page from the same page upside down.
///
/// `page` is at half its size, and `contrast` is the ink of its darkest pixels.
pub fn find_turn(page: &Image, contrast: u8, work: &mut Skew) -> (Turn, Option<Turn>) {
    let count = work.changes_across(page);
    let level = work.best_slope(page.h, count);
    let level_heights = text_heights(&work.stretches(page.h, contrast));
    let count = work.changes_down(page);
    let turned = work.best_slope(page.w, count);
    let turned_heights = text_heights(&work.stretches(page.w, contrast));
    let turned_is_best = turned.0 > level.0;
    // A narrow column of numbers looks turned, too.
    let is_small = page.w * page.h < SMALL;
    let is_clear = CLEAR * level.0.min(turned.0) <= level.0.max(turned.0);
    let is_clear = is_clear && !(is_small && turned_is_best);
    let (height, least) = level_heights;
    let level = Turn { turns: 0, slope: level.1, height, least };
    let (height, least) = turned_heights;
    let turned = Turn { turns: 1, slope: -turned.1, height, least };
    let (best, other) = if turned_is_best { (turned, level) } else { (level, turned) };
    (best, if is_clear { None } else { Some(other) })
}

/// The same turn if the page's letters are much wider than a strip, or nothing if they can't be.
///
/// `images` are the page at half its size, at a quarter and so on. In the smaller ones a strip sees
/// more of a letter. The smallest one counts in which the stretches still cover nearly as much of
/// the page as in any other.
pub fn in_large_print(images: &[Image], contrast: u8, turn: &Turn, work: &mut Skew) -> Option<Turn> {
    let mut found = Vec::new();
    for (level, image) in images.iter().enumerate() {
        let is_turned = turn.turns % 2 == 1;
        let _ = if is_turned { work.changes_down(image) } else { work.changes_across(image) };
        let counts = work.stretches(if is_turned { image.w } else { image.h }, contrast);
        let (height, least) = text_heights(&counts);
        let area: usize = good(&counts).iter().zip(SHORTEST..).map(|(&n, length)| n * length).sum();
        found.push((area << (2 * level), height.min(least) * (1 << level) as f64));
    }
    let most = found.iter().map(|&(area, _)| area).max()?;
    let is_enough = |&&(area, height): &&(usize, f64)| height > 0.0 && 5 * area >= 4 * most;
    let &(_, height) = found.iter().rev().find(is_enough)?;
    (height > LARGE).then_some(Turn { height, least: height, ..*turn })
}

/// How many stretches there are of each length from `SHORTEST` on. Those that count as letters.
fn good(counts: &[usize; LONGEST]) -> &[usize] {
    &counts[SHORTEST - 1..LONGEST - 1]
}

/// The two heights of a `Turn`.
fn text_heights(counts: &[usize; LONGEST]) -> (f64, f64) {
    let good = good(counts);
    let n: usize = good.iter().sum();
    if n < FEWEST {
        return (0.0, 0.0);
    }
    // Letters like "d" and "p" and capitals are the longer ones. The longest are pictures.
    let times_mean = |by: f64, tenth: usize| {
        let (from, to) = (tenth * n / 10, ((tenth + 1) * n / 10).max(tenth * n / 10 + 1));
        let (mut seen, mut sum) = (0, 0);
        for (i, &count) in good.iter().enumerate() {
            let next = seen + count;
            sum += (next.min(to).max(from) - seen.max(from).min(to)) * (i + SHORTEST);
            seen = next;
        }
        by * sum as f64 / (to - from) as f64
    };
    (times_mean(FULL_HEIGHT, 7), times_mean(LEAST_HEIGHT, 2))
}

impl Skew {
    pub fn bytes(&self) -> usize {
        (self.strips.capacity() + self.sums.capacity()) * size_of::<u16>()
    }

    /// Letters change along a line, and rules don't, so only changes count.
    fn changes_across(&mut self, page: &Image) -> usize {
        let count = page.w.div_ceil(STRIP);
        self.strips.clear();
        self.strips.resize(count * page.h, 0);
        for y in 0..page.h {
            let row = page.row(y);
            for k in 0..count {
                let x = k * STRIP;
                let change = if x + STRIP + 1 <= page.w {
                    let a = u8x16::from_slice(&row[x..x + STRIP]);
                    let b = u8x16::from_slice(&row[x + 1..x + 1 + STRIP]);
                    (a.simd_max(b) - a.simd_min(b)).cast::<u16>().reduce_sum()
                } else {
                    row[x..].windows(2).map(|pair| pair[0].abs_diff(pair[1]) as u16).sum::<u16>()
                };
                self.strips[k * page.h + y] = change;
            }
        }
        count
    }

    /// The same for the page after a quarter turn, whose rows are the page's columns.
    fn changes_down(&mut self, page: &Image) -> usize {
        let (w, count) = (page.w, page.h.div_ceil(STRIP));
        self.strips.clear();
        self.strips.resize(count * w, 0);
        for y in 0..page.h - 1 {
            let (a, b) = (page.row(y), page.row(y + 1));
            let to = &mut self.strips[y / STRIP * w..(y / STRIP + 1) * w];
            let n = w / 16 * 16;
            for x in (0..n).step_by(16) {
                let a = u8x16::from_slice(&a[x..x + 16]);
                let b = u8x16::from_slice(&b[x..x + 16]);
                let sum = u16x16::from_slice(&to[x..x + 16]);
                let change = (a.simd_max(b) - a.simd_min(b)).cast::<u16>();
                (sum + change).copy_to_slice(&mut to[x..x + 16]);
            }
            for x in n..w {
                to[x] += a[x].abs_diff(b[x]) as u16;
            }
        }
        count
    }

    /// How many stretches of rows with letters there are of each length.
    ///
    /// A strip is about as wide as a letter or two. Its rows with much change are those with
    /// letters, so they come in stretches about as long as letters are high. `[i]` is of those
    /// `i + 1` long, and the last one also of all that are longer.
    fn stretches(&self, h: usize, contrast: u8) -> [usize; LONGEST] {
        let mut counts = [0usize; LONGEST];
        for strip in self.strips.chunks_exact(h.max(1)) {
            let mut length = 0;
            for &change in strip {
                if change >= contrast as u16 {
                    length += 1;
                } else if length > 0 {
                    counts[length.min(LONGEST) - 1] += 1;
                    length = 0;
                }
            }
            if length > 0 {
                counts[length.min(LONGEST) - 1] += 1;
            }
        }
        counts
    }

    /// The best score and its slope. Among equal scores, the flattest slope wins.
    fn best_slope(&mut self, h: usize, count: usize) -> (u64, i32) {
        let mut best = (self.score(h, count, 0), 0);
        let mut steps = 2;
        while steps <= STEEPEST {
            for slope in [steps, -steps] {
                let score = self.score(h, count, slope);
                if score > best.0 {
                    best = (score, slope);
                }
            }
            steps += 2;
        }
        let middle = best.1;
        for slope in [middle - 1, middle + 1] {
            let score = self.score(h, count, slope);
            let is_flatter =
                slope.abs() < best.1.abs() || (slope.abs() == best.1.abs() && slope > best.1);
            if score > best.0 || (score == best.0 && is_flatter) {
                best = (score, slope);
            }
        }
        best
    }

    /// How sharply the sums along lines of this slope change from one line to the next.
    fn score(&mut self, h: usize, count: usize, slope: i32) -> u64 {
        let mut score = 0;
        let mut first = 0;
        loop {
            self.sums.clear();
            self.sums.resize(h, 0);
            for k in first..(first + WINDOW).min(count) {
                let middle = 2 * (k - first) as i32 + 1 - WINDOW as i32;
                let shift = (slope * STRIP as i32 * middle + 512) >> 10;
                add_shifted(&self.strips[k * h..(k + 1) * h], shift, &mut self.sums);
            }
            score += sum_of_squared_steps(&self.sums);
            first += WINDOW / 2;
            if first + WINDOW / 2 >= count {
                return score;
            }
        }
    }
}

/// Adds `strip[y + shift]` to `sums[y]`. A window's sums fit 16 bits: 16 * 16 * 255 < 65,536.
fn add_shifted(strip: &[u16], shift: i32, sums: &mut [u16]) {
    let n = sums.len();
    let by = shift.unsigned_abs() as usize;
    if by >= n {
        return;
    }
    let (from, to) = if shift >= 0 {
        (&strip[by..], &mut sums[..n - by])
    } else {
        (&strip[..n - by], &mut sums[by..])
    };
    let mut a = from.chunks_exact(32);
    let mut b = to.chunks_exact_mut(32);
    for (a, b) in (&mut a).zip(&mut b) {
        (u16x32::from_slice(a) + u16x32::from_slice(b)).copy_to_slice(b);
    }
    for (&a, b) in a.remainder().iter().zip(b.into_remainder()) {
        *b += a;
    }
}

fn sum_of_squared_steps(sums: &[u16]) -> u64 {
    let n = sums.len().max(1) - 1;
    let mut total = u64x8::splat(0);
    let mut i = 0;
    while i + 16 <= n {
        let a = u16x16::from_slice(&sums[i..i + 16]);
        let b = u16x16::from_slice(&sums[i + 1..i + 17]);
        let step = (a.simd_max(b) - a.simd_min(b)).cast::<u32>();
        let squares: u32x16 = step * step;
        // Pairs of 32-bit lanes, added as 64 bits.
        let (even, odd) = squares.deinterleave(squares);
        total += even.resize::<8>(0).cast::<u64>() + odd.resize::<8>(0).cast::<u64>();
        i += 16;
    }
    let mut sum = total.reduce_sum();
    while i < n {
        let step = sums[i].abs_diff(sums[i + 1]) as u64;
        sum += step * step;
        i += 1;
    }
    sum
}
