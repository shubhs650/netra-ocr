// SPDX-License-Identifier: Apache-2.0

//! The first layer, whose input is a grey image with one float per pixel.
//!
//! It sees more pixels than any other layer but has few multiply-adds for each, so gathering
//! windows for the matrix kernel would take most of its time. Its own kernels read the image
//! where it is. They keep 10 vectors of sums in registers: 5 pixels by 16 outputs, or 10 pixels by
//! the last 8 outputs.

use crate::act::Act;
use crate::conv::Scratch;
use crate::shape::Window;
use crate::tensor::{LANES, Picture, Tensor, V, blocks, zero};
use std::ops::Range;
use std::simd::StdFloat;

pub struct Stem {
    window: Window,
    /// For each block of 8 outputs, the weights of each tap.
    weights: Vec<Vec<V>>,
    bias: Vec<V>,
}

impl Stem {
    /// `weights` holds `[cout][kh][kw]`.
    pub fn new(window: Window, cout: usize, weights: &[f32], bias: &[f32]) -> Stem {
        let taps = window.kh * window.kw;
        let mut packed = vec![vec![zero(); taps]; blocks(cout)];
        let mut biases = vec![zero(); blocks(cout)];
        for o in 0..cout {
            for t in 0..taps {
                packed[o / LANES][t].as_mut_array()[o % LANES] = weights[o * taps + t];
            }
            biases[o / LANES].as_mut_array()[o % LANES] = bias[o];
        }
        Stem { window, weights: packed, bias: biases }
    }

    pub fn run(
        &self,
        x: &dyn Picture,
        act: Act,
        rows: Range<usize>,
        out: &mut Tensor,
        scratch: &mut Scratch,
    ) {
        let w = &self.window;
        let Some((high, wide)) = x.size() else { return };
        let padded = w.left + wide + w.right;
        if scratch.lines.len() < w.kh * padded {
            scratch.lines.resize(w.kh * padded, 0.0);
        }
        for y in rows {
            for ky in 0..w.kh {
                let line = &mut scratch.lines[ky * padded..(ky + 1) * padded];
                let from = y * w.sh + ky;
                if from >= w.top && from - w.top < high {
                    line[..w.left].fill(0.0);
                    x.copy_row(from - w.top, &mut line[w.left..w.left + wide]);
                    line[w.left + wide..].fill(0.0);
                } else {
                    line.fill(0.0);
                }
            }
            let row = Row { lines: &scratch.lines[..w.kh * padded], padded, act };
            // Windows of 9 taps, as in the models, have kernels of their own. The last two numbers
            // are how far 5 and 10 neighboring pixels reach in a line.
            match (w.kh * w.kw, w.sw) {
                (9, 1) if out.w >= 10 => self.fast::<9, 1, 5, 10>(&row, y, out),
                (9, 2) if out.w >= 10 => self.fast::<9, 2, 9, 19>(&row, y, out),
                _ => self.one_by_one(&row, y, out),
            }
        }
    }

    fn fast<const TAPS: usize, const STEP: usize, const FIVE: usize, const TEN: usize>(
        &self,
        row: &Row,
        y: usize,
        out: &mut Tensor,
    ) {
        let w = &self.window;
        let mut taps: [&[f32]; TAPS] = [&[]; TAPS];
        for (t, tap) in taps.iter_mut().enumerate() {
            let line = &row.lines[t / w.kw * row.padded..][..row.padded];
            *tap = &line[t % w.kw..];
        }
        let weights = |b: usize| -> &[V; TAPS] { self.weights[b].first_chunk().unwrap() };
        let (margin, width, stride) = (out.margin, out.w, out.stride);
        for (p, pair) in out.row_mut(y).chunks_mut(2 * stride).enumerate() {
            let b = 2 * p;
            let (low, high) = pair.split_at_mut(stride);
            let low = &mut low[margin..margin + width];
            if high.is_empty() {
                let (w, bias) = (weights(b), self.bias[b]);
                match row.act {
                    Act::Relu => {
                        make_8::<TAPS, STEP, TEN>(&taps, w, bias, |x| Act::Relu.apply(x), low)
                    }
                    act => make_8::<TAPS, STEP, TEN>(&taps, w, bias, |x| act.apply(x), low),
                }
            } else {
                let high = &mut high[margin..margin + width];
                let (w, bias) = ([weights(b), weights(b + 1)], [self.bias[b], self.bias[b + 1]]);
                let out = [low, high];
                match row.act {
                    Act::Relu => {
                        make_16::<TAPS, STEP, FIVE>(&taps, w, bias, |x| Act::Relu.apply(x), out)
                    }
                    act => make_16::<TAPS, STEP, FIVE>(&taps, w, bias, |x| act.apply(x), out),
                }
            }
        }
    }

    fn one_by_one(&self, row: &Row, y: usize, out: &mut Tensor) {
        let w = &self.window;
        for b in 0..out.nb {
            for (i, out) in out.run_mut(y, b).iter_mut().enumerate() {
                let mut sum = self.bias[b];
                for ky in 0..w.kh {
                    let x = &row.lines[ky * row.padded + i * w.sw..][..w.kw];
                    for (&x, &w) in x.iter().zip(&self.weights[b][ky * w.kw..]) {
                        sum = V::splat(x).mul_add(w, sum);
                    }
                }
                *out = row.act.apply(sum);
            }
        }
    }
}

/// The lines of the image that one row of windows sees, with zeros on both sides.
struct Row<'a> {
    lines: &'a [f32],
    /// Pixels in a line.
    padded: usize,
    act: Act,
}

/// Makes 16 outputs of a row, 5 pixels at a time. `taps[t]` is the line of tap `t`, from the first
/// pixel that the tap sees.
///
/// A sixth pixel would fit in the registers, but not beside the zero of the activation.
#[inline(never)]
fn make_16<const TAPS: usize, const STEP: usize, const REACH: usize>(
    taps: &[&[f32]; TAPS],
    weights: [&[V; TAPS]; 2],
    bias: [V; 2],
    act: impl Fn(V) -> V,
    out: [&mut [V]; 2],
) {
    let [low, high] = out;
    let n = low.len();
    let mut first = 0;
    while first < n {
        // The last 5 may have some that are done.
        let at = first.min(n - 5);
        let mut s = [bias[0]; 5];
        let mut t = [bias[1]; 5];
        let mut tap = 0;
        while tap < TAPS {
            let x: &[f32; REACH] = taps[tap][at * STEP..].first_chunk().unwrap();
            let (w0, w1) = (weights[0][tap], weights[1][tap]);
            let x0 = V::splat(x[0]);
            s[0] = x0.mul_add(w0, s[0]);
            t[0] = x0.mul_add(w1, t[0]);
            let x1 = V::splat(x[STEP]);
            s[1] = x1.mul_add(w0, s[1]);
            t[1] = x1.mul_add(w1, t[1]);
            let x2 = V::splat(x[2 * STEP]);
            s[2] = x2.mul_add(w0, s[2]);
            t[2] = x2.mul_add(w1, t[2]);
            let x3 = V::splat(x[3 * STEP]);
            s[3] = x3.mul_add(w0, s[3]);
            t[3] = x3.mul_add(w1, t[3]);
            let x4 = V::splat(x[4 * STEP]);
            s[4] = x4.mul_add(w0, s[4]);
            t[4] = x4.mul_add(w1, t[4]);
            tap += 1;
        }
        let low: &mut [V; 5] = low[at..].first_chunk_mut().unwrap();
        *low = [act(s[0]), act(s[1]), act(s[2]), act(s[3]), act(s[4])];
        let high: &mut [V; 5] = high[at..].first_chunk_mut().unwrap();
        *high = [act(t[0]), act(t[1]), act(t[2]), act(t[3]), act(t[4])];
        first += 5;
    }
}

/// Makes 8 outputs of a row, 10 pixels at a time.
#[inline(never)]
fn make_8<const TAPS: usize, const STEP: usize, const REACH: usize>(
    taps: &[&[f32]; TAPS],
    weights: &[V; TAPS],
    bias: V,
    act: impl Fn(V) -> V,
    out: &mut [V],
) {
    let n = out.len();
    let mut first = 0;
    while first < n {
        let at = first.min(n - 10);
        let mut s = [bias; 10];
        let mut tap = 0;
        while tap < TAPS {
            let x: &[f32; REACH] = taps[tap][at * STEP..].first_chunk().unwrap();
            let w = weights[tap];
            s[0] = V::splat(x[0]).mul_add(w, s[0]);
            s[1] = V::splat(x[STEP]).mul_add(w, s[1]);
            s[2] = V::splat(x[2 * STEP]).mul_add(w, s[2]);
            s[3] = V::splat(x[3 * STEP]).mul_add(w, s[3]);
            s[4] = V::splat(x[4 * STEP]).mul_add(w, s[4]);
            s[5] = V::splat(x[5 * STEP]).mul_add(w, s[5]);
            s[6] = V::splat(x[6 * STEP]).mul_add(w, s[6]);
            s[7] = V::splat(x[7 * STEP]).mul_add(w, s[7]);
            s[8] = V::splat(x[8 * STEP]).mul_add(w, s[8]);
            s[9] = V::splat(x[9 * STEP]).mul_add(w, s[9]);
            tap += 1;
        }
        let out: &mut [V; 10] = out[at..].first_chunk_mut().unwrap();
        *out = [
            act(s[0]),
            act(s[1]),
            act(s[2]),
            act(s[3]),
            act(s[4]),
            act(s[5]),
            act(s[6]),
            act(s[7]),
            act(s[8]),
            act(s[9]),
        ];
        first += 10;
    }
}
