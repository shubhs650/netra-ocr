// SPDX-License-Identifier: Apache-2.0

//! Chooses between texts for a doubtful line. Two readers have scored the line, and the text wins
//! that both and the language model together find likeliest. All scores are integers.
//! `train/netra/language.py` is the plain version.

use crate::beam::{IMPOSSIBLE, whole_score};
use crate::ctc::{Char, Top, step_scores};
use crate::language::{Classes, Language};
use crate::tensor::{LANES, Tensor};
use std::simd::cmp::SimdOrd;
use std::simd::num::SimdFloat;
use std::simd::{StdFloat, f32x8, i32x8};

/// For each sixteenth of the language model's cost, when two readers' scores are added.
const WEIGHT: i32 = 32;
/// For each character, since each one also costs something.
const BONUS: i32 = 1638;

/// Memory for choosing, and the texts to choose from.
#[derive(Default)]
pub struct Chooser {
    /// Only the first `count` are the last line's.
    rivals: Vec<Rival>,
    count: usize,
    memory: Vec<f32>,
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
        let of_rival = |r: &Rival| {
            r.chars.capacity() * size_of::<Char>()
                + (r.fresh.capacity() + r.after_blank.capacity() + r.after_char.capacity()) * 4
        };
        self.rivals.iter().map(of_rival).sum::<usize>() + self.memory.capacity() * 4
    }

    /// Starts with a new line.
    pub fn clear(&mut self) {
        self.count = 0;
    }

    /// Adds a text, unless it is there already.
    pub fn offer(&mut self, chars: &[Char]) {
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
        rival.chars.extend_from_slice(chars);
        self.count += 1;
    }

    /// The likeliest text. If two are as likely, the one that came first. Each reader comes with
    /// its scores for the line, and each step's best ones.
    pub fn choose(
        &mut self,
        readers: [(&Tensor, &[Top]); 2],
        classes: &Classes,
        language: &Language,
    ) -> &[Char] {
        if self.count == 0 {
            return &[];
        }
        let rivals = &mut self.rivals[..self.count];
        if rivals.len() > 1 {
            for rival in rivals.iter_mut() {
                rival.weigh(classes, language);
            }
            for (scores, tops) in readers {
                rivals.iter_mut().for_each(Rival::start);
                for (t, top) in tops.iter().enumerate() {
                    let scores = step_scores(scores, t, classes.symbols.len(), &mut self.memory);
                    rivals.iter_mut().for_each(|rival| rival.step(t, scores, top));
                }
                rivals.iter_mut().for_each(Rival::finish);
            }
        }
        let mut best = 0;
        for (i, rival) in rivals.iter().enumerate() {
            best = if rival.total > rivals[best].total { i } else { best };
        }
        &rivals[best].chars
    }
}

impl Rival {
    /// Starts the total with what the language model says.
    fn weigh(&mut self, classes: &Classes, language: &Language) {
        self.total = 0;
        let mut state = language.start();
        for char in &self.chars {
            let (symbol, extra) = classes.symbols[char.class as usize];
            let cost = language.cost(&state, symbol) + extra as i32;
            self.total += (BONUS - WEIGHT * cost) as i64;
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
