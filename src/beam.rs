// SPDX-License-Identifier: Apache-2.0

//! Reads a line from the reader's scores with the language model's help. It keeps a few texts,
//! and at each step extends them by each character that is likely there. All scores are integers.
//! `train/netra/language.py` is the plain version.

use crate::language::{Classes, Language, State};
use crate::tensor::{LANES, Tensor};
use std::ops::Range;
use std::simd::cmp::SimdPartialOrd;
use std::simd::num::SimdFloat;
use std::simd::{StdFloat, f32x8, i32x8};

/// Scores are in 1/1024.
const STEP: f32 = 1024.0;
const LEAST: f32 = -64.0 * STEP;
/// Classes this far below the step's best don't count.
const MARGIN: i32 = 5 * 1024;
/// Texts that are kept at each step, at most.
const KEPT: usize = 16;
/// Texts this far below the best one are not kept.
const FAR: i32 = 6 * 1024;
/// For each sixteenth of the language model's cost.
const WEIGHT: i32 = 26;
/// For each character, since each one also costs something.
const BONUS: i32 = 1434;
const IMPOSSIBLE: i32 = -(1 << 30);
/// For what is already kept, below everything else.
const TAKEN: i32 = i32::MIN;
/// Instead of a text's index: there is none, or none yet.
const NONE: u32 = u32::MAX;

/// A text, as its last character and the text before it.
#[derive(Clone, Copy)]
struct Text {
    before: u32,
    class: u16,
}

/// A text at one step, with its best scores with a blank at the end and with its last character.
#[derive(Clone, Copy)]
struct Entry {
    text: u32,
    before: u32,
    class: u16,
    after_blank: i32,
    after_char: i32,
    /// Of the language model after this text.
    state: State,
}

impl Entry {
    fn score(&self) -> i32 {
        self.after_blank.max(self.after_char)
    }
}

/// Memory for reading lines, and the last line's result.
#[derive(Default)]
pub struct Beam {
    /// For each step, each class's score, with 0 for the best one.
    scores: Vec<i32>,
    classes: usize,
    /// The likely classes of all steps, and where each step's end.
    likely: Vec<u16>,
    ends: Vec<usize>,
    row: Vec<f32>,
    texts: Vec<Text>,
    kept: Vec<Entry>,
    entries: Vec<Entry>,
    /// The classes of the likeliest text.
    pub text: Vec<u16>,
    /// The first and the last step of each of its characters.
    pub steps: Vec<(u32, u32)>,
    places: Vec<i32>,
    came: Vec<u8>,
}

impl Beam {
    pub fn bytes(&self) -> usize {
        self.scores.capacity() * size_of::<i32>()
            + self.likely.capacity() * size_of::<u16>()
            + self.ends.capacity() * size_of::<usize>()
            + self.texts.capacity() * size_of::<Text>()
            + self.came.capacity()
    }

    /// Finds the likeliest text. Each column of `scores` holds one or more steps.
    pub fn read(&mut self, scores: &Tensor, classes: &Classes, language: &Language) {
        self.classes = classes.symbols.len();
        self.take(scores);
        self.texts.clear();
        self.texts.push(Text { before: NONE, class: 0 });
        let start = Entry {
            text: 0,
            before: NONE,
            class: 0,
            after_blank: 0,
            after_char: IMPOSSIBLE,
            state: language.start(),
        };
        self.kept.clear();
        self.kept.push(start);
        let mut from = 0;
        for t in 0..self.ends.len() {
            let to = self.ends[t];
            self.step(t, from..to, classes, language);
            from = to;
        }
        self.text.clear();
        let mut at = self.kept[0].text as usize;
        while self.texts[at].before != NONE {
            self.text.push(self.texts[at].class);
            at = self.texts[at].before as usize;
        }
        self.text.reverse();
    }

    /// Turns the scores into integers, and finds each step's likely classes.
    fn take(&mut self, scores: &Tensor) {
        let n = self.classes;
        let steps = scores.c / n;
        let count = if scores.h == 0 { 0 } else { scores.w * steps };
        self.scores.clear();
        self.scores.resize(count * n, 0);
        self.likely.clear();
        self.ends.clear();
        self.row.resize(scores.nb * LANES, 0.0);
        for t in 0..count {
            let (x, k) = (t / steps, t % steps);
            if k == 0 {
                for (block, to) in self.row.chunks_exact_mut(LANES).enumerate() {
                    scores.run(0, block)[x].copy_to_slice(to);
                }
            }
            let from = &self.row[k * n..(k + 1) * n];
            whole_scores(from, &mut self.scores[t * n..(t + 1) * n]);
            find_likely(&self.scores[t * n..(t + 1) * n], &mut self.likely);
            self.ends.push(self.likely.len());
        }
    }

    fn step(&mut self, t: usize, likely: Range<usize>, classes: &Classes, language: &Language) {
        let row = &self.scores[t * self.classes..(t + 1) * self.classes];
        let likely = &self.likely[likely];
        if likely.is_empty() {
            // All texts take the blank, so they keep their ranks.
            for entry in &mut self.kept {
                (entry.after_blank, entry.after_char) = (entry.score() + row[0], IMPOSSIBLE);
            }
            return;
        }
        self.entries.clear();
        for entry in &self.kept {
            let stays = entry.after_char > IMPOSSIBLE && likely.contains(&entry.class);
            self.entries.push(Entry {
                after_blank: entry.score() + row[0],
                after_char: if stays {
                    entry.after_char + row[entry.class as usize]
                } else {
                    IMPOSSIBLE
                },
                ..*entry
            });
        }
        // What is below this now won't be kept.
        let mut least = self.entries.iter().fold(TAKEN, |best, e| best.max(e.score())) - FAR;
        for entry in &self.kept {
            for &class in likely {
                // The same character twice needs a blank between.
                let is_repeat = class == entry.class;
                let score = if is_repeat { entry.after_blank } else { entry.score() };
                let is_space = class as usize == classes.space;
                if score == IMPOSSIBLE || is_space && (entry.class == 0 || is_repeat) {
                    continue;
                }
                let score = score + row[class as usize] + BONUS;
                if score < least {
                    continue;
                }
                let (symbol, extra) = classes.symbols[class as usize];
                let (cost, state) = language.after(&entry.state, symbol);
                let score = score - WEIGHT * (cost + extra as i32);
                if score < least {
                    continue;
                }
                least = least.max(score - FAR);
                let is_same =
                    |other: &&mut Entry| other.before == entry.text && other.class == class;
                match self.entries.iter_mut().find(is_same) {
                    Some(other) => other.after_char = other.after_char.max(score),
                    None => self.entries.push(Entry {
                        text: NONE,
                        before: entry.text,
                        class,
                        after_blank: IMPOSSIBLE,
                        after_char: score,
                        state,
                    }),
                }
            }
        }
        // The best ones stay. Of two that are as good, the first one is better.
        self.kept.clear();
        while self.kept.len() < KEPT.min(self.entries.len()) {
            let mut best = 0;
            for (i, entry) in self.entries.iter().enumerate() {
                if entry.score() > self.entries[best].score() {
                    best = i;
                }
            }
            let mut entry = self.entries[best];
            if entry.score() < least {
                break;
            }
            (self.entries[best].after_blank, self.entries[best].after_char) = (TAKEN, TAKEN);
            if entry.text == NONE {
                entry.text = self.texts.len() as u32;
                self.texts.push(Text { before: entry.before, class: entry.class });
            }
            self.kept.push(entry);
        }
    }

    /// Finds each character's steps, on the best path that reads the text.
    pub fn align(&mut self) {
        // Places 0, 2, .. are the blanks before, between and after the characters 1, 3, ..
        let n = 2 * self.text.len() + 1;
        let class = |i: usize| if i % 2 == 0 { 0 } else { self.text[i / 2] as usize };
        self.places.clear();
        self.places.resize(n, IMPOSSIBLE);
        self.places[0] = 0;
        self.came.clear();
        self.came.resize(self.ends.len() * n, 0);
        for (t, came) in self.came.chunks_exact_mut(n).enumerate() {
            let row = &self.scores[t * self.classes..(t + 1) * self.classes];
            // From the last place, since each depends on those before it.
            for i in (0..n).rev() {
                let mut best = self.places[i];
                // Stay, take one place more, or skip a blank between two different characters.
                if i >= 1 && self.places[i - 1] > best {
                    (best, came[i]) = (self.places[i - 1], 1);
                }
                let can_skip = i >= 3 && i % 2 == 1 && class(i) != class(i - 2);
                if can_skip && self.places[i - 2] > best {
                    (best, came[i]) = (self.places[i - 2], 2);
                }
                self.places[i] = if best > IMPOSSIBLE { best + row[class(i)] } else { IMPOSSIBLE };
            }
        }
        self.steps.clear();
        self.steps.resize(self.text.len(), (0, 0));
        let ends_in_char = n > 1 && self.places[n - 2] > self.places[n - 1];
        let mut i = if ends_in_char { n - 2 } else { n - 1 };
        let mut later = usize::MAX;
        for (t, came) in self.came.chunks_exact(n).enumerate().rev() {
            if i % 2 == 1 {
                let steps = &mut self.steps[i / 2];
                if later != i {
                    steps.1 = t as u32;
                }
                steps.0 = t as u32;
            }
            later = i;
            i -= came[i] as usize;
        }
    }
}

/// Each score below the best one, as an integer.
fn whole_scores(from: &[f32], to: &mut [i32]) {
    let mut best = f32x8::splat(f32::NEG_INFINITY);
    let eights = from.chunks_exact(8);
    for eight in eights.clone() {
        best = best.simd_max(f32x8::from_slice(eight));
    }
    let best =
        best.as_array().iter().chain(eights.remainder()).fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let whole = |scores: f32x8| {
        let below = (scores - f32x8::splat(best)) * f32x8::splat(STEP) + f32x8::splat(0.5);
        below.floor().simd_max(f32x8::splat(LEAST)).cast::<i32>()
    };
    let done = from.len() / 8 * 8;
    let mut last = [f32::NEG_INFINITY; 8];
    last[..from.len() - done].copy_from_slice(&from[done..]);
    for (eight, to) in eights.zip(to.chunks_exact_mut(8)) {
        whole(f32x8::from_slice(eight)).copy_to_slice(to);
    }
    to[done..].copy_from_slice(&whole(f32x8::from_array(last)).as_array()[..from.len() - done]);
}

/// Adds the classes within the margin, but not the blank.
fn find_likely(row: &[i32], likely: &mut Vec<u16>) {
    let least = i32x8::splat(-MARGIN);
    let eights = row.chunks_exact(8);
    let done = row.len() / 8 * 8;
    for (i, eight) in eights.enumerate() {
        if i32x8::from_slice(eight).simd_ge(least).any() {
            likely.extend(
                (8 * i..8 * i + 8).filter(|&c| c > 0 && row[c] >= -MARGIN).map(|c| c as u16),
            );
        }
    }
    likely.extend((done..row.len()).filter(|&c| c > 0 && row[c] >= -MARGIN).map(|c| c as u16));
}
