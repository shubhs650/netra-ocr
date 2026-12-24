// SPDX-License-Identifier: Apache-2.0

//! Reads a line from the reader's scores with the language model's help. It keeps a few texts,
//! and at each step extends them by each character that is likely there. All scores are integers.
//! `train/netra/language.py` is the plain version.

use crate::ctc::{Top, step_scores};
use crate::language::{Classes, Language, State};
use crate::tensor::{LANES, Tensor};
use std::ops::Range;
use std::simd::cmp::SimdPartialOrd;
use std::simd::f32x8;

/// Scores are in 1/1024.
pub const STEP: f32 = 1024.0;
pub const LEAST: f32 = -64.0 * STEP;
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
pub const IMPOSSIBLE: i32 = -(1 << 30);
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

/// A class that is likely at a step. The step's best class has a score of 0.
#[derive(Clone, Copy)]
struct Likely {
    step: u32,
    class: u16,
    score: i32,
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
    /// The steps where a class other than the blank is likely, and the score of the best class.
    open: Vec<(u32, f32)>,
    /// Those classes with their scores, as they were found.
    found: Vec<Likely>,
    /// The same by step, and where each step's start. The last one's end comes after them.
    likely: Vec<Likely>,
    first: Vec<u32>,
    texts: Vec<Text>,
    kept: Vec<Entry>,
    entries: Vec<Entry>,
    /// The scores of `entries`.
    scores: Vec<i32>,
    /// The classes of the likeliest text.
    pub text: Vec<u16>,
    /// The step of each of its characters.
    pub steps: Vec<usize>,
}

impl Beam {
    pub fn bytes(&self) -> usize {
        self.texts.capacity() * size_of::<Text>()
            + (self.kept.capacity() + self.entries.capacity()) * size_of::<Entry>()
            + (self.found.capacity() + self.likely.capacity()) * size_of::<Likely>()
            + self.open.capacity() * size_of::<(u32, f32)>()
            + self.first.capacity() * size_of::<u32>()
            + self.scores.capacity() * size_of::<i32>()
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
        self.find_likely(scores, tops, classes.symbols.len());
        for (t, top) in tops.iter().enumerate() {
            let likely = self.first[t] as usize..self.first[t + 1] as usize;
            if likely.is_empty() {
                // All texts take the blank, whose score is 0, so they keep their ranks.
                for entry in &mut self.kept {
                    (entry.after_blank, entry.after_char) = (entry.score(), IMPOSSIBLE);
                }
                continue;
            }
            self.step(t, whole_score(top.blank, top.best()), likely, classes, language);
        }
        self.text.clear();
        let mut at = self.kept[0].text as usize;
        while self.texts[at].before != NONE {
            self.text.push(self.texts[at].class);
            at = self.texts[at].before as usize;
        }
        self.text.reverse();
    }

    /// Finds the likely classes of all steps, in the order of the classes for each step.
    fn find_likely(&mut self, scores: &Tensor, tops: &[Top], classes: usize) {
        self.open.clear();
        for (t, top) in tops.iter().enumerate() {
            if whole_score(top.other, top.best()) >= -MARGIN {
                self.open.push((t as u32, top.best()));
            }
        }
        self.found.clear();
        if scores.c == classes {
            // Block by block, since that is how the scores lie in memory.
            for block in 0..scores.nb {
                let count = (classes - block * LANES).min(LANES);
                let run = scores.run(0, block);
                for &(step, best) in &self.open {
                    add_likely(run[step as usize], block, count, step, best, &mut self.found);
                }
            }
        } else {
            for &(step, best) in &self.open {
                let scores = step_scores(scores, step as usize, classes, &mut self.memory);
                for (block, part) in scores.chunks(LANES).enumerate() {
                    let mut eight = [f32::NEG_INFINITY; LANES];
                    eight[..part.len()].copy_from_slice(part);
                    let eight = f32x8::from_array(eight);
                    add_likely(eight, block, part.len(), step, best, &mut self.found);
                }
            }
        }
        // Sorts them by step.
        self.first.clear();
        self.first.resize(tops.len() + 1, 0);
        for likely in &self.found {
            self.first[likely.step as usize + 1] += 1;
        }
        for t in 0..tops.len() {
            self.first[t + 1] += self.first[t];
        }
        self.likely.clear();
        self.likely.resize(self.found.len(), Likely { step: 0, class: 0, score: 0 });
        for &likely in &self.found {
            let place = &mut self.first[likely.step as usize];
            self.likely[*place as usize] = likely;
            *place += 1;
        }
        // Each step's start is now the next one's.
        self.first.copy_within(..tops.len(), 1);
        self.first[0] = 0;
    }

    /// Goes on with every kept text by each of the likely classes.
    fn step(
        &mut self,
        t: usize,
        blank: i32,
        likely: Range<usize>,
        classes: &Classes,
        language: &Language,
    ) {
        let likely = &self.likely[likely];
        self.entries.clear();
        for entry in &self.kept {
            let repeated = likely.iter().find(|likely| likely.class == entry.class);
            self.entries.push(Entry {
                after_blank: entry.score() + blank,
                after_char: match repeated {
                    Some(l) if entry.after_char > IMPOSSIBLE => entry.after_char + l.score,
                    _ => IMPOSSIBLE,
                },
                ..*entry
            });
        }
        // What is below this now won't be kept.
        let mut least = self.entries.iter().fold(TAKEN, |best, e| best.max(e.score())) - FAR;
        for entry in &self.kept {
            for &Likely { class, score: step_score, .. } in likely {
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
                // If this text is there already, so is what its last character costs. It is then
                // one of those that were kept, since each new text comes up only once.
                let is_same = |other: &Entry| other.before == entry.text && other.class == class;
                let place = self.kept.iter().position(is_same);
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
        self.scores.clear();
        self.scores.extend(self.entries.iter().map(|entry| entry.score()));
        while self.kept.len() < KEPT.min(self.entries.len()) {
            let (mut best, mut most) = (0, TAKEN);
            for (i, &score) in self.scores.iter().enumerate() {
                best = if score > most { i } else { best };
                most = most.max(score);
            }
            if most < least {
                break;
            }
            self.scores[best] = TAKEN;
            let mut entry = self.entries[best];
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
                let whole = whole_score(score, tops[t].best());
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

/// A score below the step's best one, as an integer.
pub fn whole_score(score: f32, best: f32) -> i32 {
    ((score - best) * STEP + 0.5).floor().max(LEAST) as i32
}

/// Adds the likely ones of the first `count` classes of a block.
#[inline(always)]
fn add_likely(
    scores: f32x8,
    block: usize,
    count: usize,
    step: u32,
    best: f32,
    found: &mut Vec<Likely>,
) {
    let below = (scores - f32x8::splat(best)) * f32x8::splat(STEP) + f32x8::splat(0.5);
    // The same as comparing the integers, but sooner.
    if !below.simd_ge(f32x8::splat(-MARGIN as f32)).any() {
        return;
    }
    for (lane, &score) in scores.as_array()[..count].iter().enumerate() {
        let (class, score) = (block * LANES + lane, whole_score(score, best));
        if score >= -MARGIN && class > 0 {
            found.push(Likely { step, class: class as u16, score });
        }
    }
}
