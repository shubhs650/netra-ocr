// SPDX-License-Identifier: Apache-2.0

//! Depthwise convolutions, where each channel has its own filter.
//!
//! The kernel makes 8 neighboring pixels of one block at a time. It goes over the window's taps,
//! and adds the products of each to the 8 sums, which stay in registers.
//!
//! Most of these layers are part of the `Conv` that takes their result, which asks for a few pixels
//! at a time. So those are still in the first-level cache when it takes them.

use crate::act::Act;
use crate::conv::{Scratch, padded_row};
use crate::shape::Window;
use crate::tensor::{LANES, Tensor, V, blocks, zero};
use std::ops::Range;
use std::simd::StdFloat;

/// Pixels that the kernel handles at once.
const PIXELS: usize = 8;
/// The most rows that a window has.
const HEIGHT: usize = 64;

pub struct Depthwise {
    window: Window,
    bias: Vec<V>,
    /// The weights of each block of channels, one vector for each tap.
    weights: Vec<V>,
}

/// The rows of an image that the windows of one row of the result see.
pub struct Rows<'a> {
    rows: [&'a [V]; HEIGHT],
    /// Vectors from one block to the next, and where the first window starts.
    stride: usize,
    start: usize,
}

impl Depthwise {
    /// `weights` holds `[channels][kh][kw]`.
    pub fn new(window: Window, channels: usize, weights: &[f32], bias: &[f32]) -> Depthwise {
        let nb = blocks(channels);
        let taps = window.kh * window.kw;
        let (mut packed, mut biases) = (vec![zero(); nb * taps], vec![zero(); nb]);
        for c in 0..channels {
            for t in 0..taps {
                packed[c / LANES * taps + t].as_mut_array()[c % LANES] = weights[c * taps + t];
            }
            biases[c / LANES].as_mut_array()[c % LANES] = bias[c];
        }
        Depthwise { window, bias: biases, weights: packed }
    }

    pub fn run(
        &self,
        x: &Tensor,
        act: Act,
        rows: Range<usize>,
        out: &mut Tensor,
        scratch: &mut Scratch,
    ) {
        scratch.grow_zeros(x.nb * x.stride);
        for y in rows {
            let rows = self.rows(x, scratch.zeros(), y);
            for b in 0..x.nb {
                self.make(&rows, b, 0, act, out.run_mut(y, b));
            }
        }
    }

    /// What `make` needs for row `y`.
    pub fn rows<'a>(&self, x: &'a Tensor, zeros: &'a [V], y: usize) -> Rows<'a> {
        let w = &self.window;
        let mut rows: [&[V]; HEIGHT] = [&[]; HEIGHT];
        for (ky, row) in rows[..w.kh].iter_mut().enumerate() {
            *row = padded_row(x, zeros, y * w.sh + ky, w.top);
        }
        Rows { rows, stride: x.stride, start: x.margin - w.left }
    }

    /// Makes block `b` of the pixels from `first`, as many as `out` has.
    pub fn make(&self, rows: &Rows, b: usize, first: usize, act: Act, out: &mut [V]) {
        let w = &self.window;
        let taps = w.kh * w.kw;
        let block = Block {
            rows: &rows.rows[..w.kh],
            start: b * rows.stride + rows.start + first * w.sw,
            kw: w.kw,
            step: w.sw,
            weights: &self.weights[b * taps..(b + 1) * taps],
            bias: self.bias[b],
        };
        // Those in the models have code of their own, with a window's 8 pixels in `REACH` vectors.
        match (w.kh, w.kw, w.sw) {
            (3, 3, 1) => block.run::<3, 3, 1, 10>(act, out),
            (3, 3, 2) => block.run::<3, 3, 2, 17>(act, out),
            (5, 5, 1) => block.run::<5, 5, 1, 12>(act, out),
            (1, 5, 1) => block.run::<1, 5, 1, 12>(act, out),
            (1, 5, 2) => block.run::<1, 5, 2, 19>(act, out),
            (1, 7, 1) => block.run::<1, 7, 1, 14>(act, out),
            (1, 11, 1) => block.run::<1, 11, 1, 18>(act, out),
            // As three windows side by side, since a loop of 15 taps isn't unrolled.
            (1, 15, 1) => block.run::<3, 5, 1, 12>(act, out),
            _ => block.one_by_one(act, out),
        }
    }
}

/// One block of a row.
struct Block<'a> {
    rows: &'a [&'a [V]],
    /// Where the first window starts in its rows.
    start: usize,
    kw: usize,
    step: usize,
    weights: &'a [V],
    bias: V,
}

impl Block<'_> {
    fn run<const KH: usize, const KW: usize, const STEP: usize, const REACH: usize>(
        &self,
        act: Act,
        out: &mut [V],
    ) {
        match act {
            _ if out.len() < PIXELS => self.one_by_one(act, out),
            Act::None => self.eight::<KH, KW, STEP, REACH>(|x| x, out),
            Act::Relu => self.eight::<KH, KW, STEP, REACH>(|x| Act::Relu.apply(x), out),
            _ => self.eight::<KH, KW, STEP, REACH>(|x| act.apply(x), out),
        }
    }

    /// Makes 8 pixels at a time. `KW` is the window's width, or a part of it.
    #[inline(never)]
    fn eight<const KH: usize, const KW: usize, const STEP: usize, const REACH: usize>(
        &self,
        act: impl Fn(V) -> V,
        out: &mut [V],
    ) {
        let n = out.len();
        let weights: &[[V; KW]; KH] = self.weights.as_chunks().0.try_into().unwrap();
        let mut rows: [&[V]; KH] = [&[]; KH];
        for (i, row) in rows.iter_mut().enumerate() {
            let tap = i * KW;
            *row = &self.rows[tap / self.kw][self.start + tap % self.kw..];
        }
        let mut first = 0;
        while first < n {
            // The last 8 may have some that are done.
            let at = first.min(n - PIXELS);
            let mut s = [self.bias; PIXELS];
            let mut ky = 0;
            while ky < KH {
                let x: &[V; REACH] = rows[ky][at * STEP..].first_chunk().unwrap();
                let mut kx = 0;
                while kx < KW {
                    // The compiler can load `x` as it multiplies only if it comes second.
                    let w = weights[ky][kx];
                    s[0] = w.mul_add(x[kx], s[0]);
                    s[1] = w.mul_add(x[kx + STEP], s[1]);
                    s[2] = w.mul_add(x[kx + 2 * STEP], s[2]);
                    s[3] = w.mul_add(x[kx + 3 * STEP], s[3]);
                    s[4] = w.mul_add(x[kx + 4 * STEP], s[4]);
                    s[5] = w.mul_add(x[kx + 5 * STEP], s[5]);
                    s[6] = w.mul_add(x[kx + 6 * STEP], s[6]);
                    s[7] = w.mul_add(x[kx + 7 * STEP], s[7]);
                    kx += 1;
                }
                ky += 1;
            }
            let out: &mut [V; PIXELS] = out[at..].first_chunk_mut().unwrap();
            *out = [
                act(s[0]),
                act(s[1]),
                act(s[2]),
                act(s[3]),
                act(s[4]),
                act(s[5]),
                act(s[6]),
                act(s[7]),
            ];
            first += PIXELS;
        }
    }

    fn one_by_one(&self, act: Act, out: &mut [V]) {
        for (i, out) in out.iter_mut().enumerate() {
            let mut s = self.bias;
            for (ky, row) in self.rows.iter().enumerate() {
                let row = &row[self.start + i * self.step..][..self.kw];
                for (&x, &w) in row.iter().zip(&self.weights[ky * self.kw..]) {
                    s = w.mul_add(x, s);
                }
            }
            *out = act.apply(s);
        }
    }
}
