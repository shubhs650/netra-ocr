// SPDX-License-Identifier: Apache-2.0

//! From the reader's scores to characters and words.
//! `train/netra/pipeline.py` is the plain version.

use crate::beam::Beam;
use crate::language::{Classes, Language};
use crate::tensor::{LANES, Plane, Tensor};
use std::simd::cmp::SimdPartialEq;
use std::simd::num::SimdFloat;
use std::simd::{Select, StdFloat, f32x8, i32x8};

/// The page's columns for each of the reader's.
const COLUMN: f32 = 4.0;
/// A column of the crop with a pixel this dark holds ink.
const INKED: f32 = 0.35;
/// A line with a character below this confidence is read again with the language model.
const DOUBTFUL: f32 = 0.7;

#[derive(Clone, Copy, Debug)]
pub struct Char {
    pub char: char,
    pub confidence: f32,
    /// Columns of the crop.
    pub x0: f32,
    pub x1: f32,
}

/// A word: characters `from..to`, and its place in the crop.
#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub from: usize,
    pub to: usize,
    pub confidence: f32,
    pub x0: f32,
    pub x1: f32,
}

/// Memory for decoding, and the last line's result.
#[derive(Default)]
pub struct Decoder {
    pub chars: Vec<Char>,
    pub words: Vec<Span>,
    scores: Vec<f32>,
    tops: Vec<Top>,
    eights: Vec<f32x8>,
    is_inked: Vec<bool>,
    beam: Beam,
}

/// The scores of a step's blank and of its best other class.
#[derive(Clone, Copy)]
pub struct Top {
    pub blank: f32,
    pub other: f32,
}

impl Top {
    pub fn best(self) -> f32 {
        self.blank.max(self.other)
    }
}

/// Gathers the scores of all classes at one step. Each column holds one or more steps.
pub fn step_scores<'a>(
    scores: &Tensor,
    step: usize,
    classes: usize,
    memory: &'a mut Vec<f32>,
) -> &'a [f32] {
    let (steps, room) = (scores.c / classes, scores.nb * LANES);
    if memory.len() != room {
        memory.resize(room, 0.0);
    }
    // Pixel `x` of each block, which are `stride` apart.
    let column = scores.margin + step / steps;
    let blocks = scores.row(0).chunks(scores.stride);
    for (block, to) in blocks.zip(memory.chunks_exact_mut(LANES)) {
        block[column].copy_to_slice(to);
    }
    let from = step % steps * classes;
    &memory[from..from + classes]
}

impl Decoder {
    pub fn bytes(&self) -> usize {
        self.chars.capacity() * size_of::<Char>()
            + self.words.capacity() * size_of::<Span>()
            + self.scores.capacity() * size_of::<f32>()
            + self.tops.capacity() * size_of::<Top>()
            + self.eights.capacity() * size_of::<f32x8>()
            + self.is_inked.capacity()
            + self.beam.bytes()
    }

    /// Takes the best class of each step, without repeats and blanks. Class 0 is the blank, and
    /// class `i` is character `i - 1` of the set.
    pub fn decode(&mut self, scores: &Tensor, charset: &[char]) {
        self.chars.clear();
        let classes = charset.len() + 1;
        let steps = scores.c / classes;
        self.tops.clear();
        if scores.h == 0 || steps == 0 {
            return;
        }
        self.find_tops(scores, classes, steps);
        let step = COLUMN / steps as f32;
        let mut last = 0;
        for t in 0..self.tops.len() {
            if self.tops[t].blank >= self.tops[t].other {
                last = 0;
                continue;
            }
            let scores = step_scores(scores, t, classes, &mut self.scores);
            let (class, best) = largest(scores);
            let is_repeat = class == last;
            last = class;
            if class == 0 {
                continue;
            }
            let confidence = 1.0 / sum_of_exps(scores, best);
            let start = t as f32 * step;
            match self.chars.last_mut() {
                Some(char) if is_repeat => {
                    char.confidence = char.confidence.max(confidence);
                    char.x1 = start + step;
                }
                _ => self.chars.push(Char {
                    char: charset[class - 1],
                    confidence,
                    x0: start,
                    x1: start + step,
                }),
            }
        }
    }

    /// The confidence of the last line's most doubtful character.
    pub fn least_confidence(&self) -> f32 {
        self.chars.iter().fold(1.0, |least, char| least.min(char.confidence))
    }

    /// The scores of each step's blank and of its best other class.
    fn find_tops(&mut self, scores: &Tensor, classes: usize, steps: usize) {
        if steps > 1 {
            for t in 0..scores.w * steps {
                let scores = step_scores(scores, t, classes, &mut self.scores);
                let (_, other) = largest(&scores[1..]);
                self.tops.push(Top { blank: scores[0], other });
            }
            return;
        }
        // Block by block, since that is how the scores lie in memory.
        self.eights.clear();
        self.eights.resize(scores.w, f32x8::splat(f32::NEG_INFINITY));
        for block in 0..scores.nb {
            let from = scores.run(0, block);
            // The blank, and lanes after the last class, don't count.
            let counts: [i32; LANES] =
                std::array::from_fn(|lane| (1..classes).contains(&(block * LANES + lane)) as i32);
            if counts == [1; LANES] {
                for (best, &from) in self.eights.iter_mut().zip(from) {
                    *best = best.simd_max(from);
                }
                continue;
            }
            let counts = i32x8::from_array(counts).simd_eq(i32x8::splat(1));
            let least = f32x8::splat(f32::NEG_INFINITY);
            for (best, &from) in self.eights.iter_mut().zip(from) {
                *best = best.simd_max(counts.select(from, least));
            }
        }
        for (eight, blank) in self.eights.iter().zip(scores.run(0, 0)) {
            let other = eight.as_array().iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            self.tops.push(Top { blank: blank.as_array()[0], other });
        }
    }

    /// Reads the last line again with the language model's help, if a character is doubtful.
    pub fn improve(
        &mut self,
        scores: &Tensor,
        charset: &[char],
        classes: &Classes,
        language: &Language,
    ) {
        if self.least_confidence() >= DOUBTFUL {
            return;
        }
        self.beam.read(scores, &self.tops, classes, language);
        let text = self.beam.text.iter().map(|&class| charset[class as usize - 1]);
        if text.clone().eq(self.chars.iter().map(|char| char.char)) {
            return;
        }
        self.chars.clear();
        self.chars.extend(text.map(|char| Char { char, confidence: 0.0, x0: 0.0, x1: 0.0 }));
        let count = charset.len() + 1;
        self.beam.find_steps(scores, &self.tops, count);
        let step = COLUMN / (scores.c / count) as f32;
        for (i, char) in self.chars.iter_mut().enumerate() {
            let (t, class) = (self.beam.steps[i], self.beam.text[i] as usize);
            let scores = step_scores(scores, t, count, &mut self.scores);
            let best = self.tops[t].best();
            let share = exp(f32x8::splat(scores[class] - best)).to_array()[0];
            char.confidence = share / sum_of_exps(scores, best);
            (char.x0, char.x1) = (t as f32 * step, (t + 1) as f32 * step);
        }
    }

    /// Cuts the text at spaces. A word's ends are its first and its last ink between two spaces.
    pub fn split_words(&mut self, crop: &Plane) {
        self.words.clear();
        self.find_ink(crop);
        let mut from = 0;
        let mut start = 0.0;
        for i in 0..=self.chars.len() {
            let end = match self.chars.get(i) {
                Some(char) if char.char != ' ' => continue,
                Some(char) => (char.x0 + char.x1) / 2.0,
                None => crop.w as f32,
            };
            if i > from {
                let word = self.word(from, i, start, end);
                self.words.push(word);
            }
            from = i + 1;
            start = end;
        }
    }

    fn word(&self, from: usize, to: usize, start: f32, end: f32) -> Span {
        let chars = &self.chars[from..to];
        let (mut x0, mut x1) = (chars[0].x0, chars[chars.len() - 1].x1);
        let a = (start as usize).min(x0 as usize);
        let b = (end as usize).max(x1.ceil() as usize).min(self.is_inked.len());
        let columns = &self.is_inked[a.min(b)..b];
        if let Some(first) = columns.iter().position(|&is| is) {
            let last = columns.iter().rposition(|&is| is).unwrap_or(first);
            x0 = x0.min((a + first) as f32);
            x1 = x1.max((a + last + 1) as f32);
        }
        let total: f32 = chars.iter().map(|char| char.confidence).sum();
        Span { from, to, confidence: total / chars.len() as f32, x0, x1 }
    }

    fn find_ink(&mut self, crop: &Plane) {
        self.is_inked.clear();
        self.is_inked.resize(crop.w, false);
        for y in 0..crop.h {
            for (is, &v) in self.is_inked.iter_mut().zip(crop.row(y)) {
                *is |= v >= INKED;
            }
        }
    }
}

/// The first of the largest scores, and its value.
fn largest(scores: &[f32]) -> (usize, f32) {
    let mut best = f32x8::splat(f32::NEG_INFINITY);
    let eights = scores.chunks_exact(8);
    let rest = eights.remainder();
    for eight in eights.clone() {
        best = best.simd_max(f32x8::from_slice(eight));
    }
    let best = best.as_array().iter().chain(rest).fold(f32::NEG_INFINITY, |best, &v| best.max(v));
    let wanted = f32x8::splat(best);
    for (i, eight) in eights.enumerate() {
        let is_best = f32x8::from_slice(eight).simd_eq(wanted);
        if let Some(lane) = is_best.first_set() {
            return (8 * i + lane, best);
        }
    }
    match rest.iter().position(|&v| v == best) {
        Some(i) => (scores.len() - rest.len() + i, best),
        // Only a NaN gets here, and it reads as a blank.
        None => (0, best),
    }
}

/// The sum of exp(score - best), which is 1 over the best score's share.
fn sum_of_exps(scores: &[f32], best: f32) -> f32 {
    let mut sum = f32x8::splat(0.0);
    let best = f32x8::splat(best);
    let eights = scores.chunks_exact(8);
    let mut last = [f32::NEG_INFINITY; 8];
    last[..eights.remainder().len()].copy_from_slice(eights.remainder());
    for eight in eights {
        sum += exp(f32x8::from_slice(eight) - best);
    }
    let last = exp(f32x8::from_array(last) - best);
    (sum + last).reduce_sum()
}

/// exp(x) for x up to 0, within 1e-6. Written out, so that every build gives the same bits.
/// Below -40 it is no more than exp(-40).
fn exp(x: f32x8) -> f32x8 {
    let x = x.simd_max(f32x8::splat(-40.0)) * f32x8::splat(std::f32::consts::LOG2_E);
    let whole = x.floor();
    let y = (x - whole) * f32x8::splat(std::f32::consts::LN_2);
    let mut sum = f32x8::splat(1.0);
    for part in [1.0 / 7.0, 1.0 / 6.0, 1.0 / 5.0, 1.0 / 4.0, 1.0 / 3.0, 1.0 / 2.0, 1.0] {
        sum = f32x8::splat(1.0) + y * f32x8::splat(part) * sum;
    }
    let power = (whole.cast::<i32>() + i32x8::splat(127)) << i32x8::splat(23);
    sum * f32x8::from_array(power.to_array().map(|bits| f32::from_bits(bits as u32)))
}
