// SPDX-License-Identifier: Apache-2.0

//! Reads a line from the reader's scores with the language model's help. It keeps a few texts,
//! and at each step extends them by each character that is likely there. All scores are integers.
//! `train/netra/language.py` is the plain version.

use crate::ctc::{Top, step_scores};
use crate::language::{Classes, Language, State};
use crate::tensor::{LANES, Tensor};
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
const FAR: i32 = 5 * 1024;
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
    /// The step that first had this text.
    born: u32,
    /// Of the language model after it.
    state: State,
}

/// A text at one step, with its best scores with a blank at the end and with its last character.
#[derive(Clone, Copy)]
struct Entry {
    text: u32,
    before: u32,
    class: u16,
    after_blank: i32,
    after_char: i32,
    /// What the language model takes off for the last character.
    cost: i32,
}

impl Entry {
    fn score(&self) -> i32 {
        self.after_blank.max(self.after_char)
    }
}

/// Memory for reading lines, and the last line's result.
#[derive(Default)]
pub struct Beam {
    memory: Vec<f32>,
    /// The blank's score at one step, and the likely classes with theirs. The best class has 0.
    blank: i32,
    likely: Vec<(u16, i32)>,
    texts: Vec<Text>,
    kept: Vec<Entry>,
    entries: Vec<Entry>,
    /// The classes of the likeliest text.
    pub text: Vec<u16>,
    /// The step of each of its characters.
    pub steps: Vec<usize>,
}

impl Beam {
    pub fn bytes(&self) -> usize {
        self.texts.capacity() * size_of::<Text>()
            + (self.kept.capacity() + self.entries.capacity()) * size_of::<Entry>()
    }

    /// Finds the likeliest text. Each column of `scores` holds one or more steps.
    pub fn read(&mut self, scores: &Tensor, tops: &[Top], classes: &Classes, language: &Language) {
        self.texts.clear();
        self.texts.push(Text { before: NONE, class: 0, born: 0, state: language.start() });
        let start = Entry {
            text: 0,
            before: NONE,
            class: 0,
            after_blank: 0,
            after_char: IMPOSSIBLE,
            cost: 0,
        };
        self.kept.clear();
        self.kept.push(start);
        for (t, top) in tops.iter().enumerate() {
            let best = top.best();
            if whole_scores(f32x8::splat(top.other), best).as_array()[0] < -MARGIN {
                // All texts take the blank, whose score is 0, so they keep their ranks.
                for entry in &mut self.kept {
                    (entry.after_blank, entry.after_char) = (entry.score(), IMPOSSIBLE);
                }
                continue;
            }
            let mut memory = std::mem::take(&mut self.memory);
            self.take(step_scores(scores, t, classes.symbols.len(), &mut memory), best);
            self.memory = memory;
            self.step(t, classes, language);
        }
        self.text.clear();
        let mut at = self.kept[0].text as usize;
        while self.texts[at].before != NONE {
            self.text.push(self.texts[at].class);
            at = self.texts[at].before as usize;
        }
        self.text.reverse();
    }

    /// Finds one step's likely classes, and turns their scores and the blank's into integers.
    fn take(&mut self, scores: &[f32], best: f32) {
        self.blank = whole_scores(f32x8::splat(scores[0]), best).as_array()[0];
        self.likely.clear();
        let mut add = |k: usize, eight: f32x8| {
            // The same as comparing the integers, but sooner.
            let below = (eight - f32x8::splat(best)) * f32x8::splat(STEP) + f32x8::splat(0.5);
            if below.simd_ge(f32x8::splat(-MARGIN as f32)).any() {
                for (lane, &score) in whole_scores(eight, best).as_array().iter().enumerate() {
                    if score >= -MARGIN && 8 * k + lane > 0 {
                        self.likely.push(((8 * k + lane) as u16, score));
                    }
                }
            }
        };
        let eights = scores.chunks_exact(8);
        let mut last = [f32::NEG_INFINITY; 8];
        last[..eights.remainder().len()].copy_from_slice(eights.remainder());
        for (k, eight) in eights.enumerate() {
            add(k, f32x8::from_slice(eight));
        }
        add(scores.len() / 8, f32x8::from_array(last));
    }

    /// Goes on with every kept text by each of the likely classes.
    fn step(&mut self, t: usize, classes: &Classes, language: &Language) {
        self.entries.clear();
        for entry in &self.kept {
            let repeated = self.likely.iter().find(|likely| likely.0 == entry.class);
            self.entries.push(Entry {
                after_blank: entry.score() + self.blank,
                after_char: match repeated {
                    Some(&(_, score)) if entry.after_char > IMPOSSIBLE => entry.after_char + score,
                    _ => IMPOSSIBLE,
                },
                ..*entry
            });
        }
        // What is below this now won't be kept.
        let mut least = self.entries.iter().fold(TAKEN, |best, e| best.max(e.score())) - FAR;
        for entry in &self.kept {
            for &(class, step_score) in &self.likely {
                // The same character twice needs a blank between.
                let is_repeat = class == entry.class;
                let score = if is_repeat { entry.after_blank } else { entry.score() };
                let is_space = class as usize == classes.space;
                if score == IMPOSSIBLE || is_space && (entry.class == 0 || is_repeat) {
                    continue;
                }
                let score = score + step_score + BONUS;
                if score < least {
                    continue;
                }
                // If this text is there already, so is what its last character costs.
                let is_same = |other: &Entry| other.before == entry.text && other.class == class;
                let place = self.entries.iter().position(is_same);
                let cost = match place {
                    Some(place) => self.entries[place].cost,
                    None => {
                        let (symbol, extra) = classes.symbols[class as usize];
                        let state = &self.texts[entry.text as usize].state;
                        WEIGHT * (language.cost(state, symbol) + extra as i32)
                    }
                };
                let score = score - cost;
                if score < least {
                    continue;
                }
                least = least.max(score - FAR);
                if let Some(place) = place {
                    let other = &mut self.entries[place];
                    other.after_char = other.after_char.max(score);
                    continue;
                }
                self.entries.push(Entry {
                    text: NONE,
                    before: entry.text,
                    class,
                    after_blank: IMPOSSIBLE,
                    after_char: score,
                    cost,
                });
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
                let (symbol, _) = classes.symbols[entry.class as usize];
                let state = language.after(&self.texts[entry.before as usize].state, symbol);
                let (before, class) = (entry.before, entry.class);
                self.texts.push(Text { before, class, born: t as u32, state });
            }
            self.kept.push(entry);
        }
    }

    /// Finds the step of each character: its best one, from when the text first had it until the
    /// text first had the next one.
    pub fn find_steps(&mut self, scores: &Tensor, tops: &[Top], classes: usize) {
        self.steps.clear();
        let steps = tops.len() / scores.w.max(1);
        let (mut at, mut end) = (self.kept[0].text as usize, tops.len());
        while self.texts[at].before != NONE {
            let text = &self.texts[at];
            let born = text.born as usize;
            let mut best = (i32::MIN, born);
            for t in born..end {
                let channel = t % steps * classes + text.class as usize;
                let score = scores.run(0, channel / LANES)[t / steps].as_array()[channel % LANES];
                let whole = whole_scores(f32x8::splat(score), tops[t].best()).as_array()[0];
                if whole > best.0 {
                    best = (whole, t);
                }
            }
            self.steps.push(best.1);
            (at, end) = (text.before as usize, born);
        }
        self.steps.reverse();
    }
}

/// Scores below the step's best one, as integers.
fn whole_scores(scores: f32x8, best: f32) -> i32x8 {
    let below = (scores - f32x8::splat(best)) * f32x8::splat(STEP) + f32x8::splat(0.5);
    below.floor().simd_max(f32x8::splat(LEAST)).cast::<i32>()
}
