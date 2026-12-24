// SPDX-License-Identifier: Apache-2.0

//! Chooses between texts for a doubtful line. It was read two or three times, and the text wins that
//! all readings and the language model together find likeliest. Then it takes over the parts of the
//! other texts that make it likelier still. All scores are integers.
//! `train/netra/language.py` is the plain version.

use crate::beam::{IMPOSSIBLE, whole_score};
use crate::ctc::{Char, Top, step_scores};
use crate::language::{Classes, Language};
use crate::tensor::{LANES, Tensor};
use std::ops::Range;
use std::simd::cmp::SimdOrd;
use std::simd::num::SimdFloat;
use std::simd::{StdFloat, f32x8, i32x8};

/// For each sixteenth of the language model's cost, and for each reading.
const WEIGHT: i32 = 16;
/// For each character and each reading, since each character also costs something.
const BONUS: i32 = 819;

/// Texts are not mixed if they differ over parts whose lengths have a larger product.
const MOST_CELLS: usize = 1 << 18;

/// Memory for choosing, and the texts to choose from.
#[derive(Default)]
pub struct Chooser {
    /// Only the first `count` are the last line's.
    rivals: Vec<Rival>,
    count: usize,
    best: Rival,
    mix: Rival,
    differences: Differences,
    memory: Vec<f32>,
}

/// One reading's scores for the line, and each step's best ones.
pub type Scores<'a> = (&'a Tensor, &'a [Top]);

/// Where two texts differ, and memory to find out.
#[derive(Default)]
struct Differences {
    /// From the last to the first: the part of the one text, and the part of the other.
    found: Vec<(Range<usize>, Range<usize>)>,
    /// How many characters have to change to turn the start of the one into that of the other.
    cells: Vec<u16>,
}

/// A text, and what it takes to find the best path that gives it.
#[derive(Default)]
struct Rival {
    chars: Vec<Char>,
    /// 0 for each character that can follow the one before it without a blank between.
    fresh: Vec<i32>,
    /// The best scores so far of paths that have given the first `i` characters, and end with a
    /// blank or with the last of these.
    after_blank: Vec<i32>,
    after_char: Vec<i32>,
    total: i64,
}

impl Chooser {
    pub fn bytes(&self) -> usize {
        self.rivals.iter().map(Rival::bytes).sum::<usize>()
            + self.best.bytes()
            + self.mix.bytes()
            + self.differences.found.capacity() * size_of::<(Range<usize>, Range<usize>)>()
            + self.differences.cells.capacity() * 2
            + self.memory.capacity() * 4
    }

    /// Starts with a new line.
    pub fn clear(&mut self) {
        self.count = 0;
    }

    /// Adds a text, unless it is there already. The line is `scale` times as wide as the crop that
    /// the characters' places are for.
    pub fn offer(&mut self, chars: &[Char], scale: f32) {
        let is_same = |rival: &Rival| {
            let mut pairs = rival.chars.iter().zip(chars);
            rival.chars.len() == chars.len() && pairs.all(|(a, b)| a.class == b.class)
        };
        if self.rivals[..self.count].iter().any(is_same) {
            return;
        }
        if self.count == self.rivals.len() {
            self.rivals.push(Rival::default());
        }
        let rival = &mut self.rivals[self.count];
        rival.chars.clear();
        let places = |char: &Char| Char { x0: char.x0 * scale, x1: char.x1 * scale, ..*char };
        rival.chars.extend(chars.iter().map(places));
        self.count += 1;
    }

    /// The likeliest text, with the best parts of the others. If two are as likely, the one that
    /// came first.
    pub fn choose(
        &mut self,
        readings: &[Scores],
        classes: &Classes,
        language: &Language,
    ) -> &[Char] {
        let Chooser { rivals, count, best, mix, differences, memory } = self;
        let rivals = &mut rivals[..*count];
        best.chars.clear();
        if rivals.len() > 1 {
            score(rivals, readings, classes, language, memory);
        }
        let mut likeliest = 0;
        for (i, rival) in rivals.iter().enumerate() {
            likeliest = if rival.total > rivals[likeliest].total { i } else { likeliest };
        }
        if let Some(rival) = rivals.get(likeliest) {
            best.chars.extend_from_slice(&rival.chars);
            best.total = rival.total;
        }
        if rivals.len() > 1 {
            for rival in rivals.iter() {
                differences.find(&best.chars, &rival.chars);
                for (ours, theirs) in &differences.found {
                    mix.chars.clear();
                    mix.chars.extend_from_slice(&best.chars[..ours.start]);
                    mix.chars.extend_from_slice(&rival.chars[theirs.clone()]);
                    mix.chars.extend_from_slice(&best.chars[ours.end..]);
                    score(std::slice::from_mut(mix), readings, classes, language, memory);
                    // What comes further left stays in its place.
                    if mix.total > best.total {
                        std::mem::swap(mix, best);
                    }
                }
            }
        }
        &best.chars
    }
}

/// Gives each text its total over all readings and the language model.
fn score(
    rivals: &mut [Rival],
    readings: &[Scores],
    classes: &Classes,
    language: &Language,
    memory: &mut Vec<f32>,
) {
    for rival in rivals.iter_mut() {
        rival.weigh(classes, language, readings.len() as i32);
    }
    for &(scores, tops) in readings {
        rivals.iter_mut().for_each(Rival::start);
        for (t, top) in tops.iter().enumerate() {
            let scores = step_scores(scores, t, classes.symbols.len(), memory);
            rivals.iter_mut().for_each(|rival| rival.step(t, scores, top));
        }
        rivals.iter_mut().for_each(Rival::finish);
    }
}

impl Differences {
    /// Finds the parts to change so that as few characters as possible change.
    fn find(&mut self, ours: &[Char], theirs: &[Char]) {
        self.found.clear();
        let is_same = |(a, b): &(&Char, &Char)| a.class == b.class;
        let start = ours.iter().zip(theirs).take_while(is_same).count();
        let (a, b) = (&ours[start..], &theirs[start..]);
        let end = a.iter().rev().zip(b.iter().rev()).take_while(is_same).count();
        let (a, b) = (&a[..a.len() - end], &b[..b.len() - end]);
        let w = b.len() + 1;
        if a.is_empty() && b.is_empty() || a.len() * b.len() > MOST_CELLS {
            return;
        }
        self.cells.clear();
        self.cells.extend(0..w as u16);
        for (i, ours) in a.iter().enumerate() {
            let mut left = i as u16 + 1;
            self.cells.push(left);
            for (j, theirs) in b.iter().enumerate() {
                let above = &self.cells[i * w + j..i * w + j + 2];
                let change = (ours.class != theirs.class) as u16;
                left = (left + 1).min(above[1] + 1).min(above[0] + change);
                self.cells.push(left);
            }
        }
        let (mut i, mut j) = (a.len(), b.len());
        let mut ends = None;
        while i > 0 || j > 0 {
            let cost = self.cells[i * w + j];
            let across = if i > 0 && j > 0 { self.cells[(i - 1) * w + j - 1] } else { u16::MAX - 1 };
            if cost == across && a[i - 1].class == b[j - 1].class {
                self.add(start, (i, j), &mut ends);
                (i, j) = (i - 1, j - 1);
                continue;
            }
            ends = ends.or(Some((i, j)));
            if cost == across + 1 {
                (i, j) = (i - 1, j - 1);
            } else if i > 0 && cost == self.cells[(i - 1) * w + j] + 1 {
                i -= 1;
            } else {
                j -= 1;
            }
        }
        self.add(start, (0, 0), &mut ends);
    }

    /// Ends a difference at its left, if there is one.
    fn add(&mut self, start: usize, (i, j): (usize, usize), ends: &mut Option<(usize, usize)>) {
        if let Some((k, l)) = ends.take() {
            self.found.push((start + i..start + k, start + j..start + l));
        }
    }
}

impl Rival {
    fn bytes(&self) -> usize {
        self.chars.capacity() * size_of::<Char>()
            + (self.fresh.capacity() + self.after_blank.capacity() + self.after_char.capacity()) * 4
    }

    /// Starts the total with what the language model says, as strong as so many readings need it.
    fn weigh(&mut self, classes: &Classes, language: &Language, readings: i32) {
        self.total = 0;
        let mut state = language.start();
        for char in &self.chars {
            let (symbol, extra) = classes.symbols[char.class as usize];
            let cost = language.cost(&state, symbol) + extra as i32;
            self.total += (readings * (BONUS - WEIGHT * cost)) as i64;
            state = language.after(&state, symbol);
        }
        self.fresh.clear();
        let mut last = 0;
        for char in &self.chars {
            self.fresh.push(if char.class == last { IMPOSSIBLE } else { 0 });
            last = char.class;
        }
        self.fresh.resize((self.chars.len() / LANES + 1) * LANES, IMPOSSIBLE);
    }

    fn start(&mut self) {
        for states in [&mut self.after_blank, &mut self.after_char] {
            states.clear();
            // One more than there are blocks for, since a step writes to the next character.
            states.resize(self.fresh.len() + 1, IMPOSSIBLE);
        }
        self.after_blank[0] = 0;
    }

    /// Goes on by one step, for all numbers of characters at once.
    fn step(&mut self, t: usize, scores: &[f32], top: &Top) {
        let best = top.best();
        let blank = i32x8::splat(whole_score(top.blank, best));
        let least = i32x8::splat(IMPOSSIBLE);
        // No path can have given more characters than there were steps.
        let blocks = self.chars.len().min(t) / LANES + 1;
        // From the end, since a block needs the old scores of the one before it.
        for block in (0..blocks).rev() {
            let from = block * LANES;
            let mut next = [best; LANES];
            for (score, char) in next.iter_mut().zip(self.chars.iter().skip(from)) {
                *score = scores[char.class as usize];
            }
            let next = whole_scores(next, best);
            let fresh = i32x8::from_slice(&self.fresh[from..from + LANES]);
            let after_blank = i32x8::from_slice(&self.after_blank[from..from + LANES]);
            let after_char = i32x8::from_slice(&self.after_char[from..from + LANES]);
            let same_char = i32x8::from_slice(&self.after_char[from + 1..from + 1 + LANES]);
            let new_char = after_blank.simd_max(after_char + fresh).simd_max(same_char) + next;
            let new_blank = after_blank.simd_max(after_char) + blank;
            let to = &mut self.after_char[from + 1..from + 1 + LANES];
            new_char.simd_max(least).copy_to_slice(to);
            let to = &mut self.after_blank[from..from + LANES];
            new_blank.simd_max(least).copy_to_slice(to);
        }
    }

    /// Adds the score of the best path that has given all characters.
    fn finish(&mut self) {
        let last = self.chars.len();
        self.total += self.after_blank[last].max(self.after_char[last]) as i64;
    }
}

/// Eight times `whole_score`, but without turning each lane into an integer on its own.
fn whole_scores(scores: [f32; LANES], best: f32) -> i32x8 {
    // A whole number of up to 22 bits stands in the last bits of its sum with this.
    const SHIFT: f32 = 12_582_912.0;
    let below = (f32x8::from_array(scores) - f32x8::splat(best)) * f32x8::splat(crate::beam::STEP);
    let whole = (below + f32x8::splat(0.5)).floor().simd_max(f32x8::splat(crate::beam::LEAST));
    let bits = (whole + f32x8::splat(SHIFT)).to_array().map(|x| x.to_bits() as i32);
    i32x8::from_array(bits) - i32x8::splat(SHIFT.to_bits() as i32)
}
