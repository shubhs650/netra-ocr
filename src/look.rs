// SPDX-License-Identifier: Apache-2.0

//! What can be seen on a page besides its letters: ruled lines, and how thick and how slanted the
//! strokes of each word are.

use crate::ctc::Span;
use crate::tensor::{Picture, Plane, Shades};

/// A straight line that somebody drew, as between the rows of a table.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Rule {
    /// From left to right, and not from top to bottom.
    pub is_level: bool,
    pub from: f64,
    pub to: f64,
    /// Its place in the other direction.
    pub at: f64,
}

/// Ink of a rule, and how much more that is than beside it.
const LEAST_INK: f32 = 0.12;
const CONTRAST: f32 = 2.5;
/// Pixels from the middle of a rule to where there is paper again.
const BESIDE: usize = 3;
/// Pixels that may be missing in a rule.
const LARGEST_GAP: usize = 3;
/// In pixels. Strokes of letters are shorter.
const SHORTEST: usize = 20;
/// Of its length that a rule covers.
const FILL: f64 = 0.75;

/// Pixels in a row that may be a part of a rule.
#[derive(Clone, Copy)]
struct Run {
    from: usize,
    to: usize,
    count: usize,
}

/// Runs next to each other that make one rule.
struct Group {
    from: usize,
    to: usize,
    /// The last line of pixels that has a run of it.
    last: usize,
    /// Pixels, and the sum of their places.
    count: usize,
    sum: usize,
}

/// Finds the ruled lines on an upright image of a page. Places are in its pixels.
pub fn find_rules(image: &Shades) -> Vec<Rule> {
    let (h, w) = (image.h, image.w);
    if h <= 2 * BESIDE || w <= 2 * BESIDE {
        return Vec::new();
    }
    let mut level: Vec<Group> = Vec::new();
    let mut upright: Vec<Vec<Run>> = vec![Vec::new(); w];
    let mut open: Vec<Run> = vec![Run { from: 0, to: 0, count: 0 }; w];
    let mut is_inked = vec![false; w];
    let mut runs: Vec<Run> = Vec::new();
    // The last rows of the image, each in the place of the oldest.
    const KEPT: usize = 2 * BESIDE + 1;
    let mut rows: [Vec<f32>; KEPT] = std::array::from_fn(|_| vec![0.0; w]);
    for y in 0..KEPT - 1 {
        image.copy_row(y, &mut rows[y]);
    }
    for y in BESIDE..h - BESIDE {
        image.copy_row(y + BESIDE, &mut rows[(y + BESIDE) % KEPT]);
        let row = &rows[y % KEPT];
        let (above, below) = (&rows[(y - BESIDE) % KEPT], &rows[(y + BESIDE) % KEPT]);
        for (((is, &v), &a), &b) in is_inked.iter_mut().zip(row).zip(above).zip(below) {
            *is = (v >= LEAST_INK) & (v > CONTRAST * a) & (v > CONTRAST * b);
        }
        find_runs(&is_inked, &mut runs);
        for run in &runs {
            add_run(&mut level, y, run);
        }

        let (left, right) = (&row[..w - 2 * BESIDE], &row[2 * BESIDE..]);
        let inner = &mut is_inked[BESIDE..w - BESIDE];
        for (((is, &v), &a), &b) in inner.iter_mut().zip(&row[BESIDE..]).zip(left).zip(right) {
            *is = (v >= LEAST_INK) & (v > CONTRAST * a) & (v > CONTRAST * b);
        }
        for x in BESIDE..w - BESIDE {
            if !is_inked[x] {
                continue;
            }
            let run = &mut open[x];
            if run.count > 0 && y - run.to <= LARGEST_GAP {
                (run.to, run.count) = (y + 1, run.count + 1);
                continue;
            }
            if is_long(run) {
                upright[x].push(*run);
            }
            *run = Run { from: y, to: y + 1, count: 1 };
        }
    }
    let mut groups: Vec<Group> = Vec::new();
    for (x, runs) in upright.iter_mut().enumerate() {
        if is_long(&open[x]) {
            runs.push(open[x]);
        }
        for run in runs.iter() {
            add_run(&mut groups, x, run);
        }
    }
    let rule = |group: &Group, is_level: bool| Rule {
        is_level,
        from: group.from as f64,
        to: group.to as f64,
        at: group.sum as f64 / group.count as f64 + 0.5,
    };
    let mut rules: Vec<Rule> = level.iter().map(|group| rule(group, true)).collect();
    rules.extend(groups.iter().map(|group| rule(group, false)));
    rules
}

fn is_long(run: &Run) -> bool {
    let length = run.to - run.from;
    length >= SHORTEST && run.count as f64 >= FILL * length as f64
}

fn find_runs(is_inked: &[bool], runs: &mut Vec<Run>) {
    runs.clear();
    let mut run = Run { from: 0, to: 0, count: 0 };
    for (x, &is) in is_inked.iter().enumerate() {
        if !is {
            continue;
        }
        if run.count > 0 && x - run.to <= LARGEST_GAP {
            (run.to, run.count) = (x + 1, run.count + 1);
            continue;
        }
        if is_long(&run) {
            runs.push(run);
        }
        run = Run { from: x, to: x + 1, count: 1 };
    }
    if is_long(&run) {
        runs.push(run);
    }
}

/// Adds a run to the rule that it touches, or starts one.
fn add_run(groups: &mut Vec<Group>, at: usize, run: &Run) {
    let touches = |group: &&mut Group| {
        at - group.last <= 2
            && run.from <= group.to + LARGEST_GAP
            && group.from <= run.to + LARGEST_GAP
    };
    match groups.iter_mut().rev().find(touches) {
        Some(group) => {
            (group.from, group.to) = (group.from.min(run.from), group.to.max(run.to));
            group.last = at;
            group.count += run.count;
            group.sum += at * run.count;
        }
        None => groups.push(Group {
            from: run.from,
            to: run.to,
            last: at,
            count: run.count,
            sum: at * run.count,
        }),
    }
}

/// Pixels on each side of a tile.
pub const TILE: usize = 8;
/// Steps of darkness: this many for a tile that is all ink, of which the last ones count as one.
const STEPS: f32 = 32.0;
const DARKEST: f32 = 15.0;

/// How dark a page is, in tiles from 0 for paper to 15. Pictures show in it as large dark areas.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Tiles {
    /// The place of the first tile, in the pixels of the upright page.
    pub left: f64,
    pub top: f64,
    pub across: usize,
    pub down: usize,
    pub levels: Vec<u8>,
}

impl Tiles {
    pub fn new(image: &Shades) -> Tiles {
        let (across, down) = (image.w.div_ceil(TILE), image.h.div_ceil(TILE));
        let mut levels = Vec::with_capacity(across * down);
        let mut sums = vec![0.0f32; across];
        let mut pixels = vec![0.0f32; image.w];
        for y in 0..down {
            sums.fill(0.0);
            for row in y * TILE..((y + 1) * TILE).min(image.h) {
                image.copy_row(row, &mut pixels);
                for (sum, pixels) in sums.iter_mut().zip(pixels.chunks(TILE)) {
                    *sum += pixels.iter().sum::<f32>();
                }
            }
            let share = STEPS / (TILE * TILE) as f32;
            levels.extend(sums.iter().map(|&sum| (sum * share).clamp(0.0, DARKEST) as u8));
        }
        Tiles { left: 0.0, top: 0.0, across, down, levels }
    }

    /// Turns the page upside down.
    pub fn turn(&mut self) {
        self.levels.reverse();
        self.left = -self.left - (self.across * TILE) as f64;
        self.top = -self.top - (self.down * TILE) as f64;
    }
}

/// Rows and columns between two places on a slanted stroke. Letters slant by a fifth or so.
const RISE: usize = 8;
const SHIFT: usize = 2;

/// How thick the strokes of a word are, in the reader's pixels, and how much they lean to the
/// right: above 0 for italics and below for upright letters.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Style {
    pub weight: f32,
    pub slant: f32,
}

/// Memory for `styles`: four sums for each column of a line.
#[derive(Default)]
pub struct Looker {
    sums: Vec<[f32; 4]>,
}

impl Looker {
    pub fn bytes(&self) -> usize {
        self.sums.capacity() * size_of::<[f32; 4]>()
    }

    /// The style of each word in a line, whose image is the reader's.
    pub fn styles(&mut self, line: &Plane, words: &[Span]) -> Vec<Style> {
        let (h, w) = (line.h, line.w);
        self.sums.clear();
        self.sums.resize(w, [0.0; 4]);
        if w <= SHIFT || h <= RISE {
            return vec![Style::default(); words.len()];
        }
        for y in 0..h {
            let row = line.row(y);
            for (sum, pair) in self.sums.iter_mut().zip(row.windows(2)) {
                sum[0] += pair[0];
                sum[1] += (pair[1] - pair[0]).abs();
            }
            if y + RISE < h {
                let below = line.row(y + RISE);
                for ((sum, pair), &b) in self.sums.iter_mut().zip(row.windows(3)).zip(below) {
                    sum[2] += (pair[0] - b).abs();
                    sum[3] += (pair[2] - b).abs();
                }
            }
        }
        words
            .iter()
            .map(|word| {
                let end = (word.x1.ceil().max(0.0) as usize).min(w);
                let start = (word.x0.max(0.0) as usize).min(end);
                let mut all = [0.0f32; 4];
                for sums in &self.sums[start..end] {
                    for (all, sum) in all.iter_mut().zip(sums) {
                        *all += sum;
                    }
                }
                let [ink, edges, upright, slanted] = all;
                Style {
                    weight: 2.0 * ink / edges.max(1.0),
                    slant: (upright - slanted) / (upright + slanted).max(1.0),
                }
            })
            .collect()
    }
}
