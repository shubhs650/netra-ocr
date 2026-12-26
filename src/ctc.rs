// SPDX-License-Identifier: Apache-2.0

//! From the reader's scores to characters and words.
//! `train/netra/pipeline.py` is the plain version.

use crate::beam::Beam;
use crate::language::{Classes, Language};
use crate::tensor::{LANES, Plane, Tensor};
use std::simd::cmp::SimdPartialEq;
use std::simd::num::SimdFloat;
use std::simd::{Select, StdFloat, f32x8, i32x8, simd_swizzle};

/// The page's columns for each of the reader's.
const COLUMN: f32 = 4.0;
/// A column of the crop with a pixel this dark holds ink.
const INKED: f32 = 0.35;
/// A line with a character below this confidence is read again with the language model.
const DOUBTFUL: f32 = 0.7;

#[derive(Clone, Copy, Debug)]
pub struct Char {
    pub char: char,
    /// The reader's class for it.
    pub class: u16,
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
    /// Of each of the last line's steps.
    pub tops: Vec<Top>,
    peaks: Vec<Peak>,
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

/// A step whose best class isn't the blank.
#[derive(Clone, Copy)]
struct Peak {
    step: usize,
    /// The first class with the best score. It is 0 if there is none yet.
    class: usize,
    best: f32,
    /// The sum of exp(score - best), which is 1 over the best score's share.
    sum: f32,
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
            + self.peaks.capacity() * size_of::<Peak>()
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
        self.find_peaks(scores, classes, steps);
        let step = COLUMN / steps as f32;
        // The last peak's step and class.
        let mut last = (0, 0);
        for &Peak { step: t, class, sum, .. } in &self.peaks {
            let is_repeat = (t, class) == (last.0 + 1, last.1);
            last = (t, class);
            // This is a NaN, which reads as a blank.
            if class == 0 {
                continue;
            }
            let confidence = 1.0 / sum;
            let start = t as f32 * step;
            match self.chars.last_mut() {
                Some(char) if is_repeat => {
                    char.confidence = char.confidence.max(confidence);
                    char.x1 = start + step;
                }
                _ => self.chars.push(Char {
                    char: charset[class - 1],
                    class: class as u16,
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
        // The blank, and lanes after the last class, don't count.
        let mixed = [0, classes / LANES];
        for block in mixed {
            let least = f32x8::splat(f32::NEG_INFINITY);
            let counts: [i32; LANES] =
                std::array::from_fn(|lane| (1..classes).contains(&(block * LANES + lane)) as i32);
            let counts = i32x8::from_array(counts).simd_eq(i32x8::splat(1));
            if block < scores.nb {
                for (best, &from) in self.eights.iter_mut().zip(scores.run(0, block)) {
                    *best = best.simd_max(counts.select(from, least));
                }
            }
        }
        let run = |block: usize| scores.run(0, block);
        let mut block = 1;
        while block + 4 <= mixed[1] {
            let runs = run(block).iter().zip(run(block + 1));
            let others = run(block + 2).iter().zip(run(block + 3));
            for (best, ((&a, &b), (&c, &d))) in self.eights.iter_mut().zip(runs.zip(others)) {
                *best = best.simd_max(a).simd_max(b).simd_max(c).simd_max(d);
            }
            block += 4;
        }
        for block in block..mixed[1] {
            for (best, &from) in self.eights.iter_mut().zip(run(block)) {
                *best = best.simd_max(from);
            }
        }
        for (eight, blank) in self.eights.iter().zip(run(0)) {
            let fours = eight.simd_max(simd_swizzle!(*eight, [4, 5, 6, 7, 0, 1, 2, 3]));
            let twos = fours.simd_max(simd_swizzle!(fours, [2, 3, 0, 1, 6, 7, 4, 5]));
            let two = twos.to_array();
            self.tops.push(Top { blank: blank.as_array()[0], other: two[0].max(two[1]) });
        }
    }

    /// The best class of each step where that isn't the blank.
    fn find_peaks(&mut self, scores: &Tensor, classes: usize, steps: usize) {
        self.peaks.clear();
        for (t, top) in self.tops.iter().enumerate() {
            if top.blank >= top.other {
                continue;
            }
            let mut peak = Peak { step: t, class: 0, best: top.other, sum: 0.0 };
            if steps > 1 {
                let scores = step_scores(scores, t, classes, &mut self.scores);
                let (class, best) = largest(scores);
                (peak.class, peak.sum) = (class, sum_of_exps(scores, best));
            }
            self.peaks.push(peak);
        }
        if steps > 1 {
            return;
        }
        // Block by block again. The sums add up in the same order as in `sum_of_exps`.
        self.eights.clear();
        self.eights.resize(self.peaks.len(), f32x8::splat(0.0));
        let whole = classes / LANES;
        for block in 0..whole {
            add_block(scores.run(0, block), block, &mut self.peaks, &mut self.eights);
        }
        // Lanes after the last class don't count.
        let count = classes % LANES;
        for (peak, sum) in self.peaks.iter_mut().zip(&mut self.eights) {
            let mut last = [f32::NEG_INFINITY; LANES];
            if count > 0 {
                last[..count].copy_from_slice(&scores.run(0, whole)[peak.step].as_array()[..count]);
            }
            let mut one = [Peak { step: 0, ..*peak }];
            add_block(&[f32x8::from_array(last)], whole, &mut one, std::array::from_mut(sum));
            peak.class = one[0].class;
        }
        for (peak, sum) in self.peaks.iter_mut().zip(&self.eights) {
            peak.sum = sum.reduce_sum();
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
        if self.beam.text.iter().copied().eq(self.chars.iter().map(|char| char.class)) {
            return;
        }
        self.chars.clear();
        self.chars.extend(self.beam.text.iter().map(|&class| {
            let char = charset[class as usize - 1];
            Char { char, class, confidence: 0.0, x0: 0.0, x1: 0.0 }
        }));
        let count = charset.len() + 1;
        self.beam.find_steps(scores, &self.tops, count);
        let step = COLUMN / (scores.c / count) as f32;
        for (i, char) in self.chars.iter_mut().enumerate() {
            let (t, class) = (self.beam.steps[i], self.beam.text[i] as usize);
            let best = self.tops[t].best();
            let scores = step_scores(scores, t, count, &mut self.scores);
            let share = exp(f32x8::splat(scores[class] - best)).to_array()[0];
            // The sum is there already if the blank isn't the best.
            let sum = match self.peaks.binary_search_by_key(&t, |peak| peak.step) {
                Ok(i) => self.peaks[i].sum,
                Err(_) => sum_of_exps(scores, best),
            };
            char.confidence = share / sum;
            (char.x0, char.x1) = (t as f32 * step, (t + 1) as f32 * step);
        }
    }

    /// Whether another reader gave the same text.
    pub fn agrees_with(&self, other: &Decoder) -> bool {
        self.chars.iter().map(|char| char.class).eq(other.chars.iter().map(|char| char.class))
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

/// Adds one block of classes to the sum of each peak, and looks there for its best class.
fn add_block(scores: &[f32x8], block: usize, peaks: &mut [Peak], sums: &mut [f32x8]) {
    for (peak, sum) in peaks.iter_mut().zip(sums) {
        let best = f32x8::splat(peak.best);
        let eight = scores[peak.step];
        *sum += exp(eight - best);
        if let Some(lane) = eight.simd_eq(best).first_set()
            && peak.class == 0
        {
            peak.class = block * LANES + lane;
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

/// The probability that a score stands for.
pub fn chance(score: f32) -> f32 {
    let small = exp(f32x8::splat(-score.abs())).to_array()[0];
    if score > 0.0 { 1.0 / (1.0 + small) } else { small / (1.0 + small) }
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
    // A float from 2^23 to 2^24 has its whole number in its lowest bits. This one's go where a
    // float has its exponent.
    let power = (whole + f32x8::splat(8_388_608.0 + 127.0)).to_array().map(|x| x.to_bits() << 23);
    sum * f32x8::from_array(power.map(f32::from_bits))
}
