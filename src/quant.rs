// SPDX-License-Identifier: Apache-2.0

//! The matrix kernel for 8-bit weights, which stands in for `gemm`.
//!
//! Images stay in `f32`. Each tile of rows is turned into numbers from 0 to 255 just before the
//! product, whose sums are exact integers, and these are scaled back as they are stored. So other
//! layers needn't know about it, and rounding happens in one place only.
//!
//! An input's number is `x * step` rounded, halves to the even neighbor, and an output is
//! `sum * scale + bias`. Weights are from -64 to 64, so that a kernel for `vpmaddubsw` can add two
//! products in 16 bits. A build with proofs uses that one, from the crate `int8`. It runs only in
//! such a build, so others use the one in `pairs.rs`, which gives the same sums at two thirds of
//! the speed.

use crate::act::Act;
use crate::gemm::{ROWS, Runs, RunsMut};
#[cfg(not(feature = "int8"))]
pub use crate::pairs::Number;
#[cfg(not(feature = "int8"))]
use crate::pairs::{OUTPUTS, Panel};
use crate::tensor::{LANES, V, blocks, zero};
#[cfg(feature = "wide")]
use int8::wide::{OUTPUTS, Panel};
#[cfg(all(feature = "int8", not(feature = "wide")))]
use int8::{OUTPUTS, Panel};
use std::simd::num::SimdFloat;
use std::simd::{Simd, StdFloat, ToBytes, simd_swizzle, u32x8};

/// An input as the kernel takes it.
#[cfg(feature = "int8")]
pub type Number = u8;

/// The inputs of one tile fill at most this many bytes, as in `gemm`.
const TILE_BYTES: usize = 16 * 1024;
/// Sums that one call of the kernel gives.
const SUMS: usize = ROWS * OUTPUTS;
/// Vectors for the outputs of one row that the kernel gives.
const VECTORS: usize = OUTPUTS / LANES;
/// Floats from 2^23 to 2^24 are whole numbers. So adding this one rounds, and the number is then in
/// the float's lowest bits.
const ZERO: f32 = 8_388_608.0;
const MOST: f32 = ZERO + 255.0;

/// The kernel for AVX-512 is faster if it stores whole cache lines.
#[repr(align(64))]
struct Sums([i32; SUMS]);

/// As many outputs as the kernel gives at once.
struct Outputs {
    kernel: Panel,
    scale: [V; VECTORS],
    bias: [V; VECTORS],
}

pub struct Quantized {
    /// What each input is multiplied by to get its number.
    steps: Vec<V>,
    /// Vectors per output row.
    nbo: usize,
    panels: Vec<Outputs>,
    /// Rows in a tile, a multiple of `ROWS`.
    tile: usize,
}

impl Quantized {
    /// `weight(o, i)` is what output `o` takes of input `i`. It gives `None` if one is too large,
    /// or if there are too many inputs.
    pub fn new(
        k: usize,
        cout: usize,
        weight: impl Fn(usize, usize) -> i8,
        step: impl Fn(usize) -> f32,
        scale: &[f32],
        bias: &[f32],
    ) -> Option<Quantized> {
        let kb = blocks(k);
        let mut steps = vec![zero(); kb];
        for i in 0..k {
            steps[i / LANES].as_mut_array()[i % LANES] = step(i);
        }
        let mut panels = Vec::with_capacity(cout.div_ceil(OUTPUTS));
        for first in (0..cout).step_by(OUTPUTS) {
            let mut weights = vec![0; kb * LANES * OUTPUTS];
            let (mut scales, mut biases) = ([zero(); VECTORS], [zero(); VECTORS]);
            for o in first..cout.min(first + OUTPUTS) {
                let at = o - first;
                for i in 0..k {
                    weights[4 * OUTPUTS * (i / 4) + 4 * at + i % 4] = weight(o, i);
                }
                scales[at / LANES].as_mut_array()[at % LANES] = scale[o];
                biases[at / LANES].as_mut_array()[at % LANES] = bias[o];
            }
            let kernel = Panel::new(weights)?;
            panels.push(Outputs { kernel, scale: scales, bias: biases });
        }
        let tile = (TILE_BYTES / (kb * LANES * size_of::<Number>()) / ROWS).max(1) * ROWS;
        Some(Quantized { steps, nbo: blocks(cout), panels, tile })
    }

    pub fn tile_rows(&self) -> usize {
        self.tile
    }

    pub fn input_blocks(&self) -> usize {
        self.steps.len()
    }

    /// Whether a negative input has the same number as 0.
    pub fn drops_negatives(&self) -> bool {
        self.steps.iter().all(|step| step.to_array().iter().all(|&step| step >= 0.0))
    }

    /// Turns block `b` of the inputs of one tile into numbers. `x` has a vector for each row.
    pub fn quantize(&self, b: usize, x: &[V], inputs: &mut Vec<Number>) {
        let run = stride(x.len());
        if inputs.len() < run * self.steps.len() {
            inputs.resize(run * self.steps.len(), 0);
        }
        let (step, inputs) = (self.steps[b], &mut inputs[b * run..][..x.len() * LANES]);
        for (out, x) in inputs.as_chunks_mut().0.iter_mut().zip(x.as_chunks().0) {
            store_numbers(out, x, step);
        }
        if x.len() % 4 == 0 {
            return;
        }
        // The last four again, which is faster than fewer.
        if let (Some(out), Some(x)) = (inputs.last_chunk_mut(), x.last_chunk()) {
            store_numbers(out, x, step);
        } else {
            let mut last = [V::splat(0.0); 4];
            last[..x.len()].copy_from_slice(x);
            let mut numbers = [0; 4 * LANES];
            store_numbers(&mut numbers, &last, step);
            inputs.copy_from_slice(&numbers[..x.len() * LANES]);
        }
    }

    /// Multiplies the `n` rows of one tile, and adds `other` if there is one.
    pub fn run(
        &self,
        inputs: &[Number],
        n: usize,
        act: Act,
        other: Option<Addend>,
        out: &mut RunsMut,
    ) {
        assert!(out.data.len() == self.nbo * out.stride, "quant: output");
        let tile = Tile { inputs, n };
        // Each kind of result has a loop of its own.
        let Some(other) = other else {
            match act {
                Act::None => self.tile(tile, None, out, |x, _| x),
                Act::Relu => self.tile(tile, None, out, |x, _| Act::Relu.apply(x)),
                _ => self.tile(tile, None, out, |x, _| act.apply(x)),
            }
            return;
        };
        let (image, after) = (Some(other.image), other.act);
        match (act, after) {
            (Act::Relu, Act::None) => self.tile(tile, image, out, |x, y| Act::Relu.apply(x) + y),
            (Act::None, Act::Relu) => self.tile(tile, image, out, |x, y| Act::Relu.apply(x + y)),
            _ => self.tile(tile, image, out, |x, y| after.apply(act.apply(x) + y)),
        }
    }

    #[inline(always)]
    fn tile(&self, tile: Tile, other: Option<Runs>, out: &mut RunsMut, finish: impl Fn(V, V) -> V) {
        let (mut sums, mut floats) = (Sums([0; SUMS]), [0.0; SUMS]);
        let (stride, none) = (stride(tile.n), [V::splat(0.0); ROWS]);
        for (p, panel) in self.panels.iter().enumerate() {
            let runs = p * VECTORS..self.nbo.min((p + 1) * VECTORS);
            let mut first = 0;
            while first < tile.n {
                panel.kernel.multiply(&tile.inputs[first * LANES..], stride, &mut sums.0);
                // As one loop over all of them, this becomes vector instructions.
                for (float, &sum) in floats.iter_mut().zip(&sums.0) {
                    *float = sum as f32;
                }
                let rows: &[[[f32; LANES]; VECTORS]; ROWS] =
                    floats.as_chunks().0.as_chunks().0.try_into().unwrap();
                let len = (tile.n - first).min(ROWS);
                for (k, run) in runs.clone().enumerate() {
                    let (scale, bias) = (panel.scale[k], panel.bias[k]);
                    let value = |r: usize| V::from_array(rows[r][k]).mul_add(scale, bias);
                    let to = &mut out.data[run * out.stride + out.first + first..][..len];
                    let from = match other {
                        Some(x) => &x.data[run * x.stride + x.first + first..][..len],
                        None => &none[..len],
                    };
                    let whole = (to.as_mut_array::<ROWS>(), from.as_array::<ROWS>());
                    if let (Some(to), Some(from)) = whole {
                        let mut r = 0;
                        while r < ROWS {
                            to[r] = finish(value(r), from[r]);
                            r += 1;
                        }
                    } else {
                        for r in 0..len {
                            to[r] = finish(value(r), from[r]);
                        }
                    }
                }
                first += ROWS;
            }
        }
    }
}

/// The inputs of a tile with `n` rows.
#[derive(Clone, Copy)]
struct Tile<'a> {
    inputs: &'a [Number],
    n: usize,
}

/// An image that is added to a result, and the activation of the sum.
#[derive(Clone, Copy)]
pub struct Addend<'a> {
    pub image: Runs<'a>,
    pub act: Act,
}

/// Numbers in one block of a tile with `n` rows. The kernel always takes 6 rows, so there is room
/// for that many. Sums of rows past the last are not used.
fn stride(n: usize) -> usize {
    n.next_multiple_of(ROWS) * LANES
}

/// The numbers of 4 rows and 8 channels.
#[inline(always)]
fn store_numbers(out: &mut [Number; 4 * LANES], x: &[V; 4], step: V) {
    // Four floats have their numbers in the lowest bytes. Those move into one vector, whose bytes
    // then are in the order of the rows for each channel. They have to be the other way around.
    let mixed = number(x[0], step) & u32x8::splat(255)
        | number(x[1], step) << u32x8::splat(8)
        | number(x[2], step) << u32x8::splat(16)
        | number(x[3], step) << u32x8::splat(24);
    #[rustfmt::skip]
    let rows = simd_swizzle!(mixed.to_le_bytes(), [
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        16, 20, 24, 28, 17, 21, 25, 29, 18, 22, 26, 30, 19, 23, 27, 31,
    ]);
    let halves = u32x8::from_le_bytes(rows);
    let rows = simd_swizzle!(halves, [0, 4, 1, 5, 2, 6, 3, 7]).to_le_bytes().to_array();
    for (o, number) in out.iter_mut().zip(rows) {
        *o = number as Number;
    }
}

/// The bits of a float whose lowest byte is the number.
#[inline(always)]
fn number(x: V, step: V) -> u32x8 {
    let zero = V::splat(ZERO);
    let x = x.mul_add(step, zero).simd_max(zero).simd_min(V::splat(MOST));
    Simd::from_array(x.to_array().map(|x| x.to_bits()))
}
