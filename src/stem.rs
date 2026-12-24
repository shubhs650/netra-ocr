// SPDX-License-Identifier: Apache-2.0

//! The first layer, whose input is a grey image with one float per pixel.
//!
//! It sees more pixels than any other layer but has few multiply-adds for each, so gathering
//! windows for the matrix kernel would take most of its time. Its own kernel reads the image
//! where it is, and like the matrix kernel handles 6 pixels by 16 outputs.

use crate::act::Act;
use crate::conv::Scratch;
use crate::gemm::ROWS;
use crate::shape::Window;
use crate::tensor::{LANES, Plane, Tensor, V, zero};
use std::ops::Range;
use std::simd::StdFloat;

const PANEL: usize = 2 * LANES;

pub struct Stem {
    window: Window,
    /// For each panel of 16 outputs, the weights of each tap.
    panels: Vec<Vec<[V; 2]>>,
    bias: Vec<[V; 2]>,
}

impl Stem {
    /// `weights` holds `[cout][kh][kw]`.
    pub fn new(window: Window, cout: usize, weights: &[f32], bias: &[f32]) -> Stem {
        let taps = window.kh * window.kw;
        let count = cout.div_ceil(PANEL);
        let mut panels = vec![vec![[zero(); 2]; taps]; count];
        let mut biases = vec![[zero(); 2]; count];
        for o in 0..cout {
            let (panel, half, lane) = (o / PANEL, o % PANEL / LANES, o % LANES);
            for t in 0..taps {
                panels[panel][t][half].as_mut_array()[lane] = weights[o * taps + t];
            }
            biases[panel][half].as_mut_array()[lane] = bias[o];
        }
        Stem { window, panels, bias: biases }
    }

    pub fn run(
        &self,
        x: &Plane,
        act: Act,
        rows: Range<usize>,
        out: &mut Tensor,
        scratch: &mut Scratch,
    ) {
        let w = &self.window;
        let padded = w.left + x.w + w.right;
        if scratch.lines.len() < w.kh * padded {
            scratch.lines.resize(w.kh * padded, 0.0);
        }
        for y in rows {
            for ky in 0..w.kh {
                let line = &mut scratch.lines[ky * padded..(ky + 1) * padded];
                let from = y * w.sh + ky;
                line.fill(0.0);
                if from >= w.top && from - w.top < x.h {
                    line[w.left..w.left + x.w].copy_from_slice(x.row(from - w.top));
                }
            }
            let lines = &scratch.lines[..w.kh * padded];
            let (first, width, stride) = (out.margin, out.w, out.stride);
            for (panel, pair) in out.row_mut(y).chunks_mut(2 * stride).enumerate() {
                let (weights, bias) = (&self.panels[panel], &self.bias[panel]);
                let (low, high) = pair.split_at_mut(stride);
                let low = &mut low[first..first + width];
                let mut high =
                    if high.is_empty() { None } else { Some(&mut high[first..first + width]) };
                let mut i = 0;
                while i < width {
                    let m = (width - i).min(ROWS);
                    let sums = if m < ROWS {
                        few(lines, padded, w, i, m, weights, bias)
                    } else if w.sw == 1 {
                        six::<1>(lines, padded, w.kw, i, weights, bias)
                    } else if w.sw == 2 {
                        six::<2>(lines, padded, w.kw, i, weights, bias)
                    } else {
                        few(lines, padded, w, i, m, weights, bias)
                    };
                    for (o, sum) in low[i..i + m].iter_mut().zip(&sums) {
                        *o = act.apply(sum[0]);
                    }
                    if let Some(high) = &mut high {
                        for (o, sum) in high[i..i + m].iter_mut().zip(&sums) {
                            *o = act.apply(sum[1]);
                        }
                    }
                    i += m;
                }
            }
        }
    }
}

type Sums = [[V; 2]; ROWS];

/// Six neighboring outputs, whose windows are `STEP` pixels apart.
#[inline(never)]
fn six<const STEP: usize>(
    lines: &[f32],
    padded: usize,
    kw: usize,
    first: usize,
    weights: &[[V; 2]],
    bias: &[V; 2],
) -> Sums {
    let mut sums = [*bias; ROWS];
    for (line, weights) in lines.chunks_exact(padded).zip(weights.chunks_exact(kw)) {
        for (kx, w) in weights.iter().enumerate() {
            let start = first * STEP + kx;
            let x = &line[start..start + 5 * STEP + 1];
            let (w0, w1) = (w[0], w[1]);
            add_product(&mut sums[0], x[0], w0, w1);
            add_product(&mut sums[1], x[STEP], w0, w1);
            add_product(&mut sums[2], x[2 * STEP], w0, w1);
            add_product(&mut sums[3], x[3 * STEP], w0, w1);
            add_product(&mut sums[4], x[4 * STEP], w0, w1);
            add_product(&mut sums[5], x[5 * STEP], w0, w1);
        }
    }
    sums
}

/// The first `m` of six outputs, with any step.
fn few(
    lines: &[f32],
    padded: usize,
    window: &Window,
    first: usize,
    m: usize,
    weights: &[[V; 2]],
    bias: &[V; 2],
) -> Sums {
    let mut sums = [*bias; ROWS];
    for (line, weights) in lines.chunks_exact(padded).zip(weights.chunks_exact(window.kw)) {
        for (kx, w) in weights.iter().enumerate() {
            for i in 0..m {
                let x = line[(first + i) * window.sw + kx];
                add_product(&mut sums[i], x, w[0], w[1]);
            }
        }
    }
    sums
}

#[inline(always)]
fn add_product(sum: &mut [V; 2], x: f32, w0: V, w1: V) {
    let x = V::splat(x);
    sum[0] = x.mul_add(w0, sum[0]);
    sum[1] = x.mul_add(w1, sum[1]);
}
