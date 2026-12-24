// SPDX-License-Identifier: Apache-2.0

//! The matrix kernel: rows of `k` inputs times a packed matrix gives rows of outputs.
//!
//! A 1x1 convolution is exactly this, with one row per pixel. Weights are packed in panels of 16
//! outputs. The inner loop handles 6 rows by 16 outputs, which fills 12 of the 16 registers with
//! sums, and takes 8 inputs of all its rows at a time, so that it has two bounds checks for 768
//! multiply-adds. Where only 8 outputs are left, it is 12 rows by 8 outputs.

use crate::act::Act;
use crate::tensor::{LANES, V, blocks, zero};
use std::simd::StdFloat;

/// Outputs in a panel.
pub const PANEL: usize = 2 * LANES;
/// Rows that the kernel handles at once.
pub const ROWS: usize = 6;
/// The inputs of one tile fill at most this many bytes, so that they stay in the first-level
/// cache beside one panel.
const TILE_BYTES: usize = 16 * 1024;

type Weights = [[V; 2]; LANES];
type Sums = [[V; 2]; ROWS];

pub struct Packed {
    /// Inputs per row.
    k: usize,
    /// Vectors per input row.
    kb: usize,
    /// Vectors per output row.
    nbo: usize,
    panels: Vec<Weights>,
    bias: Vec<[V; 2]>,
    /// Rows in a tile.
    tile: usize,
}

impl Packed {
    /// `weight(o, i)` is what output `o` takes of input `i`.
    pub fn new(
        k: usize,
        cout: usize,
        weight: impl Fn(usize, usize) -> f32,
        bias: &[f32],
    ) -> Packed {
        let kb = blocks(k);
        let count = cout.div_ceil(PANEL);
        let mut panels = vec![[[zero(); 2]; LANES]; count * kb];
        let mut biases = vec![[zero(); 2]; count];
        for o in 0..cout {
            let (panel, half, lane) = (o / PANEL, o % PANEL / LANES, o % LANES);
            for i in 0..k {
                panels[panel * kb + i / LANES][i % LANES][half].as_mut_array()[lane] = weight(o, i);
            }
            biases[panel][half].as_mut_array()[lane] = bias[o];
        }
        let row_bytes = kb * size_of::<V>();
        let tile = (TILE_BYTES / row_bytes / ROWS).max(1) * ROWS;
        Packed { k, kb, nbo: blocks(cout), panels, bias: biases, tile }
    }

    pub fn tile_rows(&self) -> usize {
        self.tile
    }

    pub fn input_blocks(&self) -> usize {
        self.kb
    }

    /// Multiplies `n` rows and stores them in `out`.
    pub fn run(&self, x: Runs, n: usize, act: Act, out: &mut RunsMut) {
        assert!(x.data.len() >= self.kb * x.stride && x.first + n <= x.stride, "gemm: input");
        assert!(out.data.len() == self.nbo * out.stride, "gemm: output");
        let mut first = 0;
        while first < n {
            let len = self.tile.min(n - first);
            for (panel, pair) in out.data.chunks_mut(2 * out.stride).enumerate() {
                let weights = &self.panels[panel * self.kb..(panel + 1) * self.kb];
                let bias = &self.bias[panel];
                let start = out.first + first;
                let x = Runs { data: x.data, stride: x.stride, first: x.first + first };
                if pair.len() == 2 * out.stride {
                    let (low, high) = pair.split_at_mut(out.stride);
                    let (low, high) = (&mut low[start..start + len], &mut high[start..start + len]);
                    self.panel(x, weights, bias, act, low, Some(high));
                } else {
                    self.panel(x, weights, bias, act, &mut pair[start..start + len], None);
                }
            }
            first += len;
        }
    }

    /// One tile of rows and one panel, whose second half may not be wanted.
    fn panel(
        &self,
        x: Runs,
        weights: &[Weights],
        bias: &[V; 2],
        act: Act,
        low: &mut [V],
        mut high: Option<&mut [V]>,
    ) {
        let n = low.len();
        let (full, tail) = (self.k / LANES, self.k % LANES);
        let mut i = 0;
        if high.is_none() {
            while i + 2 * ROWS <= n {
                let at = Runs { data: x.data, stride: x.stride, first: x.first + i };
                let sums = narrow(at, full, tail, weights, bias[0]);
                act.fill(&mut low[i..i + 2 * ROWS], |r| sums[r]);
                i += 2 * ROWS;
            }
        }
        while i < n {
            let m = (n - i).min(ROWS);
            let at = Runs { data: x.data, stride: x.stride, first: x.first + i };
            let mut sums: Sums = [[zero(); 2]; ROWS];
            match m {
                6 => kernel6(at, full, tail, weights, bias, &mut sums),
                5 => kernel5(at, full, tail, weights, bias, &mut sums),
                4 => kernel4(at, full, tail, weights, bias, &mut sums),
                3 => kernel3(at, full, tail, weights, bias, &mut sums),
                2 => kernel2(at, full, tail, weights, bias, &mut sums),
                _ => kernel1(at, full, tail, weights, bias, &mut sums),
            }
            act.fill(&mut low[i..i + m], |r| sums[r][0]);
            if let Some(high) = &mut high {
                act.fill(&mut high[i..i + m], |r| sums[r][1]);
            }
            i += m;
        }
    }
}

/// Where the kernel finds its rows: input `8 b + i` of row `r` is lane `i` of vector
/// `b * stride + first + r`. A row of a `Tensor` has this form, with its pixels as rows.
#[derive(Clone, Copy)]
pub struct Runs<'a> {
    pub data: &'a [V],
    pub stride: usize,
    pub first: usize,
}

/// The same for the results.
pub struct RunsMut<'a> {
    pub data: &'a mut [V],
    pub stride: usize,
    pub first: usize,
}

#[inline(always)]
fn add_product(sum: &mut [V; 2], x: f32, w0: V, w1: V) {
    let x = V::splat(x);
    sum[0] = x.mul_add(w0, sum[0]);
    sum[1] = x.mul_add(w1, sum[1]);
}

macro_rules! kernel {
    ($name:ident, $step:ident, $rows:literal, $($r:literal)*) => {
        #[inline(always)]
        fn $step(sums: &mut [[V; 2]; $rows], x: &[&[f32; LANES]; $rows], w: &Weights, i: usize) {
            let w0 = w[i][0];
            let w1 = w[i][1];
            $( add_product(&mut sums[$r], x[$r][i], w0, w1); )*
        }

        #[inline(never)]
        fn $name(
            x: Runs,
            full: usize,
            tail: usize,
            weights: &[Weights],
            bias: &[V; 2],
            out: &mut Sums,
        ) {
            let mut sums = [*bias; $rows];
            let stride = x.stride;
            let (mut b, mut at) = (0, x.first);
            while b < full {
                let w = &weights[b];
                let run = &x.data[at..at + $rows];
                let x = [ $( run[$r].as_array() ),* ];
                $step(&mut sums, &x, w, 0);
                $step(&mut sums, &x, w, 1);
                $step(&mut sums, &x, w, 2);
                $step(&mut sums, &x, w, 3);
                $step(&mut sums, &x, w, 4);
                $step(&mut sums, &x, w, 5);
                $step(&mut sums, &x, w, 6);
                $step(&mut sums, &x, w, 7);
                b += 1;
                at += stride;
            }
            if tail > 0 {
                let w = &weights[full];
                let run = &x.data[at..at + $rows];
                let x = [ $( run[$r].as_array() ),* ];
                let mut i = 0;
                while i < tail {
                    $step(&mut sums, &x, w, i);
                    i += 1;
                }
            }
            $( out[$r] = sums[$r]; )*
        }
    };
}

kernel!(kernel6, step6, 6, 0 1 2 3 4 5);
kernel!(kernel5, step5, 5, 0 1 2 3 4);
kernel!(kernel4, step4, 4, 0 1 2 3);
kernel!(kernel3, step3, 3, 0 1 2);
kernel!(kernel2, step2, 2, 0 1);
kernel!(kernel1, step1, 1, 0);

/// The first 8 outputs of 12 rows.
#[inline(never)]
fn narrow(x: Runs, full: usize, tail: usize, weights: &[Weights], bias: V) -> [V; 2 * ROWS] {
    let mut sums = [bias; 2 * ROWS];
    for b in 0..full {
        let x: &[V; 2 * ROWS] = x.data[b * x.stride + x.first..].first_chunk().unwrap();
        let w = &weights[b];
        let mut i = 0;
        while i < LANES {
            narrow_step(&mut sums, x, w[i][0], i);
            i += 1;
        }
    }
    if tail > 0 {
        let x: &[V; 2 * ROWS] = x.data[full * x.stride + x.first..].first_chunk().unwrap();
        for i in 0..tail {
            narrow_step(&mut sums, x, weights[full][i][0], i);
        }
    }
    sums
}

#[inline(always)]
fn narrow_step(s: &mut [V; 2 * ROWS], x: &[V; 2 * ROWS], w: V, i: usize) {
    s[0] = V::splat(x[0].as_array()[i]).mul_add(w, s[0]);
    s[1] = V::splat(x[1].as_array()[i]).mul_add(w, s[1]);
    s[2] = V::splat(x[2].as_array()[i]).mul_add(w, s[2]);
    s[3] = V::splat(x[3].as_array()[i]).mul_add(w, s[3]);
    s[4] = V::splat(x[4].as_array()[i]).mul_add(w, s[4]);
    s[5] = V::splat(x[5].as_array()[i]).mul_add(w, s[5]);
    s[6] = V::splat(x[6].as_array()[i]).mul_add(w, s[6]);
    s[7] = V::splat(x[7].as_array()[i]).mul_add(w, s[7]);
    s[8] = V::splat(x[8].as_array()[i]).mul_add(w, s[8]);
    s[9] = V::splat(x[9].as_array()[i]).mul_add(w, s[9]);
    s[10] = V::splat(x[10].as_array()[i]).mul_add(w, s[10]);
    s[11] = V::splat(x[11].as_array()[i]).mul_add(w, s[11]);
}
