// SPDX-License-Identifier: Apache-2.0

//! The matrix kernel for 8-bit weights, which stands in for `gemm`.
//!
//! Images stay in `f32`. Each tile of rows is turned into numbers from 0 to 255 just before the
//! product, whose sums are exact integers, and the kernel scales these back as it stores them. So
//! other layers needn't know about it, and rounding happens in one place only.
//!
//! An input's number is `x * step` rounded, halves to the even neighbor, and an output is
//! `sum * scale + bias`. The kernel can also apply a ReLU to that, add an image, and apply another
//! ReLU. Weights are from -64 to 64, so that a kernel for `vpmaddubsw` can add two
//! products in 16 bits. A build with proofs uses that one, from the crate `int8`. It runs only in
//! such a build, so others use the one in `pairs.rs`, which gives the same results at two
//! thirds of the speed.

use crate::act::Act;
use crate::gemm::{ROWS, Runs, RunsMut};
#[cfg(not(feature = "int8"))]
pub use crate::pairs::Number;
#[cfg(not(feature = "int8"))]
use crate::pairs::{OUTPUTS, Panel};
use crate::tensor::{LANES, V, blocks, zero};
#[cfg(feature = "wide")]
use int8::numbers::Rounder;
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
/// Vectors for the outputs of one row that the kernel gives.
const VECTORS: usize = OUTPUTS / LANES;
/// Vectors of 512 bits slow down those of 256 around them. So `Rounder` pays off only for this many
/// rows if the code before it has the shorter ones.
#[cfg(feature = "wide")]
const LONG: usize = 128;
/// Floats from 2^23 to 2^24 are whole numbers. So adding this one rounds, and the number is then in
/// the float's lowest bits.
const ZERO: f32 = 8_388_608.0;
const MOST: f32 = ZERO + 255.0;

/// As many outputs as the kernel gives at once.
struct Outputs {
    kernel: Panel,
    /// A scale for each output, and then the biases.
    scales: [f32; 2 * OUTPUTS],
}

pub struct Quantized {
    #[cfg(feature = "wide")]
    rounder: Rounder,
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
            let mut scales = [0.0; 2 * OUTPUTS];
            for o in first..cout.min(first + OUTPUTS) {
                let at = o - first;
                for i in 0..k {
                    weights[4 * OUTPUTS * (i / 4) + 4 * at + i % 4] = weight(o, i);
                }
                scales[at] = scale[o];
                scales[OUTPUTS + at] = bias[o];
            }
            let kernel = Panel::new(weights)?;
            panels.push(Outputs { kernel, scales });
        }
        let tile = (TILE_BYTES / (kb * LANES * size_of::<Number>()) / ROWS).max(1) * ROWS;
        Some(Quantized {
            #[cfg(feature = "wide")]
            rounder: Rounder::new(),
            steps,
            nbo: blocks(cout),
            panels,
            tile,
        })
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
    /// `is_fresh` says that another layer has just made it.
    pub fn quantize(&self, b: usize, x: &[V], is_fresh: bool, inputs: &mut Vec<Number>) {
        let run = stride(x.len());
        if inputs.len() < run * self.steps.len() {
            inputs.resize(run * self.steps.len(), 0);
        }
        let out = &mut inputs[b * run..][..x.len() * LANES];
        #[cfg(feature = "wide")]
        if !is_fresh || x.len() >= LONG {
            let (rounder, step, whole) = (&self.rounder, &self.steps[b], x.len() - x.len() % 8);
            rounder.round(&mut out[..whole * LANES], &x[..whole], step);
            round_last::<8, 64>(out, x, |out, x| rounder.round(out, x, step));
            return;
        }
        let _ = is_fresh;
        let step = self.steps[b];
        for (out, x) in out.as_chunks_mut().0.iter_mut().zip(x.as_chunks().0) {
            store_numbers(out, x, step);
        }
        // Without the `move`, `step` would have an address, and each turn would load it again.
        round_last::<4, 32>(out, x, move |out, x| store_numbers(out, x, step));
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
        let (image, after) = match other {
            Some(other) => (Some(other.image), other.act),
            None => (None, Act::None),
        };
        if let (Some(first), Some(last)) = (act.least(), after.least()) {
            self.tile(inputs, n, [first, last], image, out);
            return;
        }
        // The kernel doesn't know this activation.
        self.tile(inputs, n, [f32::NEG_INFINITY; 2], None, out);
        for b in 0..self.nbo {
            let to = &mut out.data[b * out.stride + out.first..][..n];
            for (r, to) in to.iter_mut().enumerate() {
                let x = act.apply(*to);
                *to = match image {
                    Some(y) => after.apply(x + y.data[b * y.stride + y.first + r]),
                    None => x,
                };
            }
        }
    }

    fn tile(
        &self,
        inputs: &[Number],
        n: usize,
        least: [f32; 2],
        other: Option<Runs>,
        out: &mut RunsMut,
    ) {
        for (p, panel) in self.panels.iter().enumerate() {
            let first = p * VECTORS;
            let count = VECTORS.min(self.nbo - first);
            // These stand in for blocks that aren't there.
            let nothing = [V::splat(-0.0); ROWS];
            let mut spare = [[zero(); ROWS]; VECTORS];
            let mut from = [&nothing[..]; VECTORS];
            if let Some(x) = other {
                for (k, from) in from.iter_mut().enumerate().take(count) {
                    *from = &x.data[(first + k) * x.stride + x.first..][..n];
                }
            }
            let mut to = spare.each_mut().map(|rows| &mut rows[..]);
            let blocks = out.data[first * out.stride..].chunks_mut(out.stride);
            for (to, block) in to.iter_mut().zip(blocks) {
                *to = &mut block[out.first..][..n];
            }
            if n >= ROWS {
                panel.fill(inputs, n, &least, from, to);
                continue;
            }
            let (mut more, mut made) = ([nothing; VECTORS], [[zero(); ROWS]; VECTORS]);
            for (more, from) in more.iter_mut().zip(from) {
                let len = from.len().min(n);
                more[..len].copy_from_slice(&from[..len]);
            }
            let (from, rows) = (more.each_ref(), made.each_mut());
            panel.fill(inputs, ROWS, &least, from.map(|x| &x[..]), rows.map(|x| &mut x[..]));
            for (to, made) in to.into_iter().zip(&made) {
                to[..n].copy_from_slice(&made[..n]);
            }
        }
    }
}

impl Outputs {
    /// Makes `n` rows, at least 6. Of the blocks to add and to fill, some may have 6 rows only,
    /// which then stand in for all.
    fn fill(
        &self,
        inputs: &[Number],
        n: usize,
        least: &[f32; 2],
        other: [&[V]; VECTORS],
        mut out: [&mut [V]; VECTORS],
    ) {
        let stride = stride(n);
        for i in 0..n.div_ceil(ROWS) {
            // The last six again, if fewer are left.
            let first = (i * ROWS).min(n - ROWS);
            let other =
                other.map(|rows| rows[first.min(rows.len() - ROWS)..].first_chunk().unwrap());
            let out = out.each_mut().map(|rows| {
                let first = first.min(rows.len() - ROWS);
                rows[first..].first_chunk_mut().unwrap()
            });
            self.kernel.fill(&inputs[first * LANES..], stride, &self.scales, least, other, out);
        }
    }
}

/// An image that is added to a result, and the activation of the sum.
#[derive(Clone, Copy)]
pub struct Addend<'a> {
    pub image: Runs<'a>,
    pub act: Act,
}

/// Numbers in one block of a tile with `n` rows. The kernel always takes 6 rows, so there is room
/// for that many.
fn stride(n: usize) -> usize {
    n.next_multiple_of(ROWS) * LANES
}

/// Calls `round` for the rows that are left over after each `AT_ONCE`, which have `NUMBERS`
/// numbers. It gets those before them once more, which is faster than fewer.
#[inline(always)]
fn round_last<const AT_ONCE: usize, const NUMBERS: usize>(
    out: &mut [Number],
    x: &[V],
    round: impl Fn(&mut [Number; NUMBERS], &[V; AT_ONCE]),
) {
    if x.len() % AT_ONCE == 0 {
        return;
    }
    if let (Some(out), Some(x)) = (out.last_chunk_mut(), x.last_chunk()) {
        round(out, x);
    } else {
        let mut last = [zero(); AT_ONCE];
        last[..x.len()].copy_from_slice(x);
        let mut numbers = [0; NUMBERS];
        round(&mut numbers, &last);
        out.copy_from_slice(&numbers[..x.len() * LANES]);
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
    *out = rows.map(Number::from);
}

/// The bits of a float whose lowest byte is the number.
#[inline(always)]
fn number(x: V, step: V) -> u32x8 {
    let zero = V::splat(ZERO);
    let x = x.mul_add(step, zero).simd_max(zero).simd_min(V::splat(MOST));
    Simd::from_array(x.to_array().map(|x| x.to_bits()))
}
