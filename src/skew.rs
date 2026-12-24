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

/// Memory for finding the slope.
#[derive(Default)]
pub struct Skew {
    /// How much the ink changes along each strip, for each row. A strip's rows are contiguous.
    strips: Vec<u16>,
    sums: Vec<u16>,
}

/// Quarter turns to the left, and a slope.
pub type Turn = (usize, i32);

/// Quarter turns to the left (0 or 1) that make the lines level, and the slope that they then
/// have, in units. If the other turn is not much worse, that comes second. This can't tell a page
/// from the same page upside down.
pub fn find_turn(page: &Image, work: &mut Skew) -> (Turn, Option<Turn>) {
    let count = work.changes_across(page);
    let level = work.best_slope(page.h, count);
    let count = work.changes_down(page);
    let turned = work.best_slope(page.w, count);
    let turned_is_best = turned.0 > level.0;
    let (least, most) = (level.0.min(turned.0), level.0.max(turned.0));
    let (level, turned) = ((0, level.1), (1, -turned.1));
    let (best, other) = if turned_is_best { (turned, level) } else { (level, turned) };
    (best, if CLEAR * least > most { Some(other) } else { None })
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
