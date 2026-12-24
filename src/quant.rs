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
use crate::gemm::{PANEL, ROWS, Runs, RunsMut};
#[cfg(not(feature = "int8"))]
pub use crate::pairs::Number;
#[cfg(not(feature = "int8"))]
use crate::pairs::Panel;
use crate::tensor::{LANES, V, blocks, zero};
#[cfg(feature = "int8")]
use int8::Panel;
use std::simd::num::SimdFloat;
use std::simd::{Simd, StdFloat, ToBytes, simd_swizzle, u32x8};

/// An input as the kernel takes it.
#[cfg(feature = "int8")]
pub type Number = u8;

/// The inputs of one tile fill at most this many bytes, as in `gemm`.
const TILE_BYTES: usize = 16 * 1024;
/// Sums that one call of the kernel gives.
const SUMS: usize = ROWS * PANEL;
/// Floats from 2^23 to 2^24 are whole numbers. So adding this one rounds, and the number is then in
/// the float's lowest bits.
const ZERO: f32 = 8_388_608.0;
const MOST: f32 = ZERO + 255.0;

/// Sixteen outputs.
struct Outputs {
    kernel: Panel,
    scale: [V; 2],
    bias: [V; 2],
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
    /// `weight(o, i)` is what output `o` takes of input `i`. It gives `None` if one is too large, or
    /// if there are too many inputs.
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
        let mut panels = Vec::with_capacity(cout.div_ceil(PANEL));
        for first in (0..cout).step_by(PANEL) {
            let mut weights = vec![0; kb * LANES * PANEL];
            let (mut scales, mut biases) = ([zero(); 2], [zero(); 2]);
            for o in first..cout.min(first + PANEL) {
                let at = o - first;
                for i in 0..k {
                    weights[4 * PANEL * (i / 4) + 4 * at + i % 4] = weight(o, i);
                }
                scales[at / LANES].as_mut_array()[at % LANES] = scale[o];
                biases[at / LANES].as_mut_array()[at % LANES] = bias[o];
            }
            let kernel = Panel::new(weights, &[0; PANEL])?;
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

    /// Multiplies `n` rows and stores them in `out`.
    pub fn run(&self, x: Runs, n: usize, act: Act, out: &mut RunsMut, inputs: &mut Vec<Number>) {
        assert!(
            x.data.len() >= self.steps.len() * x.stride && x.first + n <= x.stride,
            "quant: input"
        );
        assert!(out.data.len() == self.nbo * out.stride, "quant: output");
        let mut first = 0;
        while first < n {
            let len = self.tile.min(n - first);
            // The kernel always takes 6 rows. Sums of those past the last are not used.
            let rows = len.next_multiple_of(ROWS);
            self.quantize(x, first, len, rows, inputs);
            for (panel, pair) in self.panels.iter().zip(out.data.chunks_mut(2 * out.stride)) {
                let start = out.first + first;
                let (low, high) = pair.split_at_mut(out.stride);
                let low = &mut low[start..start + len];
                let high = if high.is_empty() { high } else { &mut high[start..start + len] };
                panel.run(inputs, rows * LANES, act, low, high);
            }
            first += len;
        }
    }

    /// Fills `inputs` with the numbers of `len` rows, as if they were `rows`.
    fn quantize(&self, x: Runs, first: usize, len: usize, rows: usize, inputs: &mut Vec<Number>) {
        let count = rows * self.steps.len() * LANES;
        if inputs.len() < count {
            inputs.resize(count, 0);
        }
        for (b, &step) in self.steps.iter().enumerate() {
            let start = b * x.stride + x.first + first;
            let x = &x.data[start..start + len];
            let inputs = &mut inputs[b * rows * LANES..][..len * LANES];
            let (fours, rest) = x.as_chunks::<4>();
            let (outs, out) = inputs.as_chunks_mut::<{ 4 * LANES }>();
            for (out, x) in outs.iter_mut().zip(fours) {
                store_numbers(out, x, step);
            }
            if !rest.is_empty() {
                let mut last = [V::splat(0.0); 4];
                last[..rest.len()].copy_from_slice(rest);
                let mut numbers = [0; 4 * LANES];
                store_numbers(&mut numbers, &last, step);
                out.copy_from_slice(&numbers[..rest.len() * LANES]);
            }
        }
    }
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

impl Outputs {
    /// Multiplies the rows of one tile. `high` is empty if there are at most 8 outputs.
    fn run(&self, inputs: &[Number], stride: usize, act: Act, low: &mut [V], high: &mut [V]) {
        let (mut sums, mut floats) = ([0; SUMS], [0.0; SUMS]);
        for (i, low) in low.chunks_mut(ROWS).enumerate() {
            self.kernel.multiply(&inputs[i * ROWS * LANES..], stride, &mut sums);
            // As one loop over all of them, this becomes vector instructions.
            for (float, &sum) in floats.iter_mut().zip(&sums) {
                *float = sum as f32;
            }
            store(&floats, 0, self, act, low);
            if !high.is_empty() {
                store(&floats, 1, self, act, &mut high[i * ROWS..][..low.len()]);
            }
        }
    }
}

/// Turns sums into outputs. `half` says which 8 of the 16.
#[inline(always)]
fn store(sums: &[f32; SUMS], half: usize, panel: &Outputs, act: Act, out: &mut [V]) {
    let (scale, bias) = (panel.scale[half], panel.bias[half]);
    let rows: &[[[f32; LANES]; 2]; ROWS] = sums.as_chunks().0.as_chunks().0.try_into().unwrap();
    act.fill(out, |i| V::from_array(rows[i][half]).mul_add(scale, bias));
}
