// SPDX-License-Identifier: Apache-2.0

//! Depthwise convolutions, where each channel has its own filter.
//!
//! The window's taps are split into groups of at most 9, whose weights fit in registers. Each
//! group makes one pass over a row's block and adds to what the passes before it left there.

use crate::act::Act;
use crate::conv::{Scratch, padded_row};
use crate::shape::Window;
use crate::tensor::{LANES, Tensor, V, blocks, zero};
use std::ops::Range;
use std::simd::StdFloat;

const TAPS: usize = 9;
/// Pixels that the kernel handles at once. Their sums and 9 weights fill 13 of 16 registers.
const PIXELS: usize = 4;

pub struct Depthwise {
    window: Window,
    bias: Vec<V>,
    /// For each group of taps, the weights of each block of channels.
    groups: Vec<Vec<[V; TAPS]>>,
}

impl Depthwise {
    /// `weights` holds `[channels][kh][kw]`.
    pub fn new(window: Window, channels: usize, weights: &[f32], bias: &[f32]) -> Depthwise {
        let nb = blocks(channels);
        let taps = window.kh * window.kw;
        let mut groups = vec![vec![[zero(); TAPS]; nb]; taps.div_ceil(TAPS)];
        let mut biases = vec![zero(); nb];
        for c in 0..channels {
            for t in 0..taps {
                groups[t / TAPS][c / LANES][t % TAPS].as_mut_array()[c % LANES] =
                    weights[c * taps + t];
            }
            biases[c / LANES].as_mut_array()[c % LANES] = bias[c];
        }
        Depthwise { window, bias: biases, groups }
    }

    pub fn run(
        &self,
        x: &Tensor,
        act: Act,
        rows: Range<usize>,
        out: &mut Tensor,
        scratch: &mut Scratch,
    ) {
        let w = &self.window;
        scratch.grow_zeros(x.nb * x.stride);
        let taps = w.kh * w.kw;
        // What a tap reads: a vector for each output, `sw` apart.
        let reach = (out.w - 1) * w.sw + 1;
        for y in rows {
            for b in 0..x.nb {
                let to = out.run_mut(y, b);
                for g in 0..self.groups.len() {
                    let count = (taps - g * TAPS).min(TAPS);
                    let mut rows: [&[V]; TAPS] = [&[]; TAPS];
                    for t in 0..count {
                        let tap = g * TAPS + t;
                        let (ky, kx) = (tap / w.kw, tap % w.kw);
                        let row = padded_row(x, scratch.zeros(), y * w.sh + ky, w.top);
                        let start = b * x.stride + x.margin + kx - w.left;
                        rows[t] = &row[start..start + reach];
                    }
                    let is_last = g + 1 == self.groups.len();
                    let group = Group {
                        rows,
                        weights: self.groups[g][b],
                        step: w.sw,
                        bias: if g == 0 { Some(self.bias[b]) } else { None },
                        act: if is_last { act } else { Act::None },
                    };
                    match count {
                        1 => group.add::<1>(to),
                        2 => group.add::<2>(to),
                        3 => group.add::<3>(to),
                        4 => group.add::<4>(to),
                        5 => group.add::<5>(to),
                        6 => group.add::<6>(to),
                        7 => group.add::<7>(to),
                        8 => group.add::<8>(to),
                        _ => group.add::<9>(to),
                    }
                }
            }
        }
    }
}

struct Group<'a> {
    rows: [&'a [V]; TAPS],
    weights: [V; TAPS],
    /// Vectors between the inputs of neighboring outputs.
    step: usize,
    /// What the first group starts from, in place of what is in the output.
    bias: Option<V>,
    act: Act,
}

impl Group<'_> {
    /// Adds the first `T` taps to `out`.
    fn add<const T: usize>(&self, out: &mut [V]) {
        // The steps that have a loop of their own read a whole chunk with one bounds check.
        let done = match (self.step, self.bias) {
            (1, Some(bias)) => self.chunks::<T, PIXELS, 1, true>(bias, out),
            (1, None) => self.chunks::<T, PIXELS, 1, false>(zero(), out),
            (2, Some(bias)) => self.chunks::<T, { 2 * PIXELS }, 2, true>(bias, out),
            (2, None) => self.chunks::<T, { 2 * PIXELS }, 2, false>(zero(), out),
            _ => 0,
        };
        for i in done..out.len() {
            let mut s = self.bias.unwrap_or(out[i]);
            for t in 0..T {
                s = self.rows[t][i * self.step].mul_add(self.weights[t], s);
            }
            out[i] = self.act.apply(s);
        }
    }

    /// Handles 4 outputs at a time, which read `CHUNK` inputs of each tap, and returns how many
    /// outputs are done.
    #[inline(never)]
    fn chunks<const T: usize, const CHUNK: usize, const STEP: usize, const FIRST: bool>(
        &self,
        bias: V,
        out: &mut [V],
    ) -> usize {
        let (w, act) = (self.weights, self.act);
        // The last chunk of inputs may be cut short, so its outputs are left.
        let count = self.rows[0].len() / CHUNK;
        let mut chunks: [&[[V; CHUNK]]; T] = [&[]; T];
        for t in 0..T {
            chunks[t] = &self.rows[t].as_chunks().0[..count];
        }
        for (i, o) in out.as_chunks_mut::<PIXELS>().0[..count].iter_mut().enumerate() {
            let mut s = if FIRST { [bias; PIXELS] } else { *o };
            let mut t = 0;
            while t < T {
                let x = &chunks[t][i];
                s[0] = x[0].mul_add(w[t], s[0]);
                s[1] = x[STEP].mul_add(w[t], s[1]);
                s[2] = x[2 * STEP].mul_add(w[t], s[2]);
                s[3] = x[3 * STEP].mul_add(w[t], s[3]);
                t += 1;
            }
            *o = [act.apply(s[0]), act.apply(s[1]), act.apply(s[2]), act.apply(s[3])];
        }
        count * PIXELS
    }
}
