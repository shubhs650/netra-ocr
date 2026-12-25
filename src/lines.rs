// SPDX-License-Identifier: Apache-2.0

//! From the finder's maps to line boxes: cells that touch become a region, and a line is fitted
//! to each region.
//!
//! `train/netra/pipeline.py` is the plain version. All sums are of integers, so both give the same
//! boxes for the same maps.

use crate::cut::{Frame, Place};
use crate::tensor::Tensor;
use std::ops::Range;

/// The finder's pixels for one cell of the core map.
const CELL_W: f64 = 4.0;
const CELL_H: f64 = 2.0;
/// Steps for a logit of 1.
const CORE_STEPS: f32 = 8.0;
const CORE_MOST: i64 = 32;
const HEIGHT_STEPS: f32 = 256.0;
/// In steps. Each later one splits what is too thick for a line.
const THRESHOLDS: [i8; 4] = [1, 16, 32, 48];
const UNIT_HEIGHT: f64 = 12.0;
/// More than any page has. It bounds the time that noise can cost.
const MOST_LINES: usize = 5000;

/// Cells of one row from `start` to before `end`.
#[derive(Clone, Copy)]
struct Run {
    row: u32,
    start: u32,
    end: u32,
}

/// A line in the finder's image: y = y_mid + slope * t + bend * t * t, for t = x - x_mid.
#[derive(Clone, Copy, Debug)]
pub struct Fit {
    pub x0: f64,
    pub x1: f64,
    pub y: f64,
    pub slope: f64,
    pub bend: f64,
    pub height: f64,
    pub thickness: f64,
    pub weight: i64,
}

impl Fit {
    pub fn x(&self) -> f64 {
        (self.x0 + self.x1) / 2.0
    }

    pub fn length(&self) -> f64 {
        self.x1 - self.x0
    }

    pub fn at(&self, x: f64) -> f64 {
        let t = x - self.x();
        self.y + self.slope * t + self.bend * t * t
    }

    pub fn on_page(&self, frame: &Frame) -> Place {
        let scale = (frame.ux * frame.ux + frame.uy * frame.uy).sqrt();
        let stretch = (1.0 + self.slope * self.slope).sqrt();
        let (c, s) = (1.0 / stretch, self.slope / stretch);
        let (cx, cy) = frame.to_page(self.x(), self.y);
        let (ux, uy) = (frame.ux / scale, frame.uy / scale);
        Place {
            cx,
            cy,
            ux: ux * c - uy * s,
            uy: uy * c + ux * s,
            length: self.length() * stretch * scale,
            height: self.height * scale,
            bend: self.bend / scale,
        }
    }
}

/// A region: runs `from..to` of the list, sorted by row and column.
#[derive(Clone, Copy)]
struct Region {
    from: usize,
    to: usize,
    fit: Fit,
    /// Which threshold made it.
    level: usize,
}

/// Memory for finding lines, and the lines found last.
#[derive(Default)]
pub struct Lines {
    pub found: Vec<Fit>,
    /// Columns of both maps.
    w: usize,
    /// The core map, with two rows for each of the finder's.
    core: Vec<i8>,
    /// log2(height / 12) in steps.
    heights: Vec<i16>,
    /// The runs of all regions. Splitting and joining regions adds new ones at the end.
    runs: Vec<Run>,
    parents: Vec<u32>,
    counts: Vec<u32>,
    regions: Vec<Region>,
    waiting: Vec<Region>,
    done: Vec<Region>,
    slopes: Vec<f64>,
}

impl Lines {
    pub fn bytes(&self) -> usize {
        self.core.capacity()
            + self.heights.capacity() * size_of::<i16>()
            + self.runs.capacity() * size_of::<Run>()
            + (self.parents.capacity() + self.counts.capacity()) * size_of::<u32>()
            + (self.regions.capacity() + self.waiting.capacity() + self.done.capacity())
                * size_of::<Region>()
    }

    /// Makes room for new maps.
    pub fn clear(&mut self) {
        self.w = 0;
        self.core.clear();
        self.heights.clear();
        self.found.clear();
    }

    /// Finds the lines in the finder's three maps, all of whose rows have been added.
    pub fn find(&mut self) {
        self.runs.clear();
        self.waiting.clear();
        self.regions.clear();
        for r in 0..self.core.len() / self.w.max(1) {
            self.push_runs(r, 0, self.w, THRESHOLDS[0]);
        }
        self.link(0, 0);

        while let Some(mut region) = self.waiting.pop() {
            region.fit = self.fit(&self.runs[region.from..region.to]);
            let line = &region.fit;
            let is_thick = line.thickness > 0.8 * line.height + CELL_H;
            if is_thick && region.level + 1 < THRESHOLDS.len() {
                let from = self.runs.len();
                for i in region.from..region.to {
                    let run = self.runs[i];
                    let threshold = THRESHOLDS[region.level + 1];
                    self.push_runs(
                        run.row as usize,
                        run.start as usize,
                        run.end as usize,
                        threshold,
                    );
                }
                if self.runs.len() > from {
                    self.link(from, region.level + 1);
                    continue;
                }
            }
            // A core of a tenth of a height across is no letter.
            let area = line.weight as f64 * CELL_W * CELL_H;
            if area >= 0.05 * CORE_MOST as f64 * line.height * line.height {
                self.regions.push(region);
                if self.regions.len() == MOST_LINES {
                    break;
                }
            }
        }
        self.join();
        self.found.clear();
        self.found.extend(self.done.iter().map(|region| region.fit));
        self.straighten();
    }

    /// Adds the next rows of the maps.
    pub fn add(&mut self, maps: &Tensor, rows: Range<usize>) {
        self.w = maps.w;
        for y in rows {
            let run = maps.run(y, 0);
            for half in 0..2 {
                for v in run {
                    let v = (v.as_array()[half] * CORE_STEPS + 0.5).floor();
                    self.core.push(v.max(-100.0).min(100.0) as i8);
                }
            }
            for v in run {
                let v = (v.as_array()[2] * HEIGHT_STEPS + 0.5).floor();
                self.heights.push(v.max(-1024.0).min(1024.0) as i16);
            }
        }
    }

    /// Adds the stretches of a row from `start` to `end` that are at or above the threshold.
    fn push_runs(&mut self, row: usize, start: usize, end: usize, threshold: i8) {
        let cells = &self.core[row * self.w..(row + 1) * self.w];
        let mut x = start;
        while x < end {
            if cells[x] < threshold {
                x += 1;
                continue;
            }
            let from = x;
            while x < end && cells[x] >= threshold {
                x += 1;
            }
            self.runs.push(Run { row: row as u32, start: from as u32, end: x as u32 });
        }
    }

    /// Groups the runs past `first` that touch from row to row, and adds the groups to the
    /// waiting regions, so that the first group is taken next.
    fn link(&mut self, first: usize, level: usize) {
        let n = self.runs.len() - first;
        let runs = &self.runs[first..];
        self.parents.clear();
        self.parents.extend(0..n as u32);
        // Runs `above..start` are those of the row before that can still touch one of this row.
        let (mut above, mut start) = (0, 0);
        for i in 0..n {
            let run = runs[i];
            if i > 0 && runs[i - 1].row != run.row {
                (above, start) = (start, i);
            }
            while above < start && (runs[above].row + 1 < run.row || runs[above].end <= run.start) {
                above += 1;
            }
            let mut j = above;
            while j < start && runs[j].start < run.end {
                let (a, b) = (root(&mut self.parents, i), root(&mut self.parents, j));
                self.parents[a.max(b)] = a.min(b) as u32;
                j += 1;
            }
        }

        // A group's root is its first run, so groups in the order of their roots are in the order
        // in which the page has them.
        self.counts.clear();
        self.counts.resize(n, 0);
        for i in 0..n {
            let root = root(&mut self.parents, i);
            self.counts[root] += 1;
        }
        let from = self.runs.len();
        let mut at = from;
        let already = self.waiting.len();
        for i in 0..n {
            let count = self.counts[i] as usize;
            if count > 0 {
                self.waiting.push(Region { from: at, to: at + count, fit: NOTHING, level });
                self.counts[i] = (at - from) as u32;
                at += count;
            }
        }
        self.waiting[already..].reverse();
        self.runs.resize(at, Run { row: 0, start: 0, end: 0 });
        for i in 0..n {
            let root = root(&mut self.parents, i);
            let to = from + self.counts[root] as usize;
            self.runs[to] = self.runs[first + i];
            self.counts[root] += 1;
        }
    }

    /// Fits a line to a region by least squares, with a bend if the region is long.
    fn fit(&self, runs: &[Run]) -> Fit {
        let (mut x0, mut x1) = (u32::MAX, 0);
        for run in runs {
            x0 = x0.min(run.start);
            x1 = x1.max(run.end);
        }
        // Sums are about this column, which keeps them small.
        let mid = ((x0 + x1) / 2) as i64;
        let first = runs[0].row as i64;
        let (mut n, mut sx, mut sy, mut sxx, mut sxy, mut syy) =
            (0i64, 0i64, 0i64, 0i64, 0i64, 0i64);
        let (mut sxxx, mut sxxxx, mut sxxy, mut tall) = (0i64, 0i64, 0i64, 0i64);
        for run in runs {
            let (a, b) = (run.start as usize, run.end as usize);
            let core = &self.core[run.row as usize * self.w..][a..b];
            let heights = &self.heights[run.row as usize / 2 * self.w..][a..b];
            let (mut rn, mut rx, mut rxx, mut rxxx, mut rxxxx) = (0i64, 0i64, 0i64, 0i64, 0i64);
            for (i, (&w, &height)) in core.iter().zip(heights).enumerate() {
                let w = (w as i64).min(CORE_MOST);
                let x = (a + i) as i64 - mid;
                let wx = w * x;
                let wxx = wx * x;
                rn += w;
                rx += wx;
                rxx += wxx;
                rxxx += wxx * x;
                rxxxx += wxx * x * x;
                tall += w * height as i64;
            }
            let y = run.row as i64 - first;
            n += rn;
            sx += rx;
            sxx += rxx;
            sxxx += rxxx;
            sxxxx += rxxxx;
            sy += rn * y;
            syy += rn * y * y;
            sxy += rx * y;
            sxxy += rxx * y;
        }

        let weight = n;
        let n = n as f64;
        let height = UNIT_HEIGHT * power_of_2(tall as f64 / n / HEIGHT_STEPS as f64);
        let mean = |sum: i64| sum as f64 / n;
        // Central moments, with x in columns and y in rows.
        let (mx, my) = (mean(sx), mean(sy));
        let vxx = mean(sxx) - mx * mx;
        let vxy = mean(sxy) - mx * my;
        let vyy = mean(syy) - my * my;
        let mut slope = if vxx > 0.0 { vxy / vxx } else { 0.0 };
        let mut rest = (vyy - slope * vxy).max(0.0);
        // The square of x, less its own line in x. What is left of y may follow it.
        let q = mean(sxxx) - mean(sxx) * mx;
        let p = if vxx > 0.0 { q / vxx } else { 0.0 };
        let vqq = mean(sxxxx) - mean(sxx) * mean(sxx) - p * q;
        let vqy = mean(sxxy) - mean(sxx) * my - p * vxy;
        let mut bend = 0.0;
        let length = (x1 - x0) as f64 * CELL_W;
        if length > 12.0 * height && vqq > 0.0 {
            bend = vqy / vqq;
            slope = slope - bend * p;
            rest = (rest - bend * vqy).max(0.0);
        }
        // y = my + slope * (x - mx) + bend * (x * x - sxx / n), at the box's middle.
        let t = (x0 + x1) as f64 / 2.0 - mid as f64;
        let y = my + slope * (t - mx) + bend * (t * t - mean(sxx)) + first as f64;
        slope = slope + 2.0 * bend * t;
        Fit {
            x0: x0 as f64 * CELL_W,
            x1: x1 as f64 * CELL_W,
            y: (y + 0.5) * CELL_H,
            slope: slope * CELL_H / CELL_W,
            bend: bend * CELL_H / (CELL_W * CELL_W),
            height,
            thickness: (12.0 * rest).sqrt() * CELL_H,
            weight,
        }
    }

    /// Joins pieces of one line that the core map broke up.
    fn join(&mut self) {
        // The sort keeps the order of regions that start at the same column.
        self.regions.sort_by(|a, b| a.fit.x0.total_cmp(&b.fit.x0));
        self.done.clear();
        for i in 0..self.regions.len() {
            let region = self.regions[i];
            let line = &region.fit;
            let mut best: Option<(f64, usize)> = None;
            for (k, left) in self.done.iter().enumerate() {
                let left = &left.fit;
                let (small, large) = (left.height.min(line.height), left.height.max(line.height));
                let gap = line.x0 - left.x1;
                if large > 1.4 * small || gap > 0.4 * small || gap < -0.5 * small {
                    continue;
                }
                let joint = (line.x0 + left.x1) / 2.0;
                let away = (end_height(left, joint) - end_height(line, joint)).abs();
                if away < 0.25 * small && best.is_none_or(|(least, _)| away < least) {
                    best = Some((away, k));
                }
            }
            let Some((_, k)) = best else {
                self.done.push(region);
                continue;
            };
            let from = self.runs.len();
            let left = self.done[k];
            self.runs.extend_from_within(left.from..left.to);
            self.runs.extend_from_within(region.from..region.to);
            self.runs[from..].sort_unstable_by_key(|run| (run.row, run.start));
            let to = self.runs.len();
            let fit = self.fit(&self.runs[from..to]);
            self.done[k] = Region { from, to, fit, level: 0 };
        }
    }

    fn straighten(&mut self) {
        self.slopes.clear();
        for line in &self.found {
            if line.length() >= 8.0 * line.height {
                self.slopes.push(line.slope);
            }
        }
        self.slopes.sort_by(|a, b| a.total_cmp(b));
        let usual = if self.slopes.is_empty() { 0.0 } else { self.slopes[self.slopes.len() / 2] };
        for line in &mut self.found {
            // Short lines can't show their own slope, so they take the page's.
            if line.length() < 6.0 * line.height {
                line.slope = usual;
            }
            line.slope = line.slope.max(usual - 0.05).min(usual + 0.05);
            let half = line.length() / 2.0;
            if line.bend.abs() * half * half < 0.04 * line.height {
                line.bend = 0.0;
            }
            // Less than a quarter pixel up or down at the ends. A level line is faster to cut.
            if line.slope.abs() * half < 0.25 {
                line.slope = 0.0;
            }
        }
    }
}

const NOTHING: Fit =
    Fit { x0: 0.0, x1: 0.0, y: 0.0, slope: 0.0, bend: 0.0, height: 0.0, thickness: 0.0, weight: 0 };

/// A short piece's slope means little, so its height at the joint is that of its middle.
fn end_height(line: &Fit, joint: f64) -> f64 {
    if line.length() >= 4.0 * line.height { line.at(joint) } else { line.y }
}

/// The first member of the group of `i`, which is its own parent.
pub fn root(parents: &mut [u32], mut i: usize) -> usize {
    while parents[i] as usize != i {
        parents[i] = parents[parents[i] as usize];
        i = parents[i] as usize;
    }
    i
}

/// Written out, so that every build gives the same bits. `x` is between -8 and 8.
fn power_of_2(x: f64) -> f64 {
    let whole = x.floor();
    let y = (x - whole) * std::f64::consts::LN_2;
    let mut sum = 1.0;
    let mut n = 9.0;
    while n > 0.0 {
        sum = 1.0 + y / n * sum;
        n -= 1.0;
    }
    let scale = f64::from_bits(((1023 + whole as i64) as u64) << 52);
    sum * scale
}
