// SPDX-License-Identifier: Apache-2.0

//! The matrix kernel for 8-bit weights, which stands in for `gemm`.
//!
//! Images stay in `f32`. Each tile of rows is turned into numbers from 0 to 255 just before the
//! product, whose sums are exact integers, and these are scaled back as they are stored. So other
//! layers needn't know about it, and rounding happens in one place only.
//!
//! An input's number is `x * step + 0.5` without its fraction, and an output is
//! `sum * scale + bias`. Weights are from -64 to 64, so that a kernel for `vpmaddubsw` can add two
//! products in 16 bits. A build with proofs uses that one, from the crate `int8`. It runs only in
//! such a build, so others use the one in `pairs.rs`, which gives the same sums at two thirds of
//! the speed.

use crate::act::Act;
use crate::gemm::{PANEL, ROWS, Runs, RunsMut};
#[cfg(not(feature = "int8"))]
use crate::pairs::{Number, Panel};
use crate::tensor::{LANES, V, blocks, zero};
#[cfg(feature = "int8")]
use int8::Panel;
use std::simd::StdFloat;
use std::simd::num::SimdFloat;

/// An input as the kernel takes it.
#[cfg(feature = "int8")]
type Number = u8;

/// The inputs of one tile fill at most this many bytes, as in `gemm`.
const TILE_BYTES: usize = 16 * 1024;
/// Sums that one call of the kernel gives.
const SUMS: usize = ROWS * PANEL;

/// Sixteen outputs.
struct Outputs {
    kernel: Panel,
    scale: [V; 2],
    bias: [V; 2],
}

/// Memory that the kernel reuses from call to call.
#[derive(Default)]
pub struct Buffers {
    floats: Vec<[f32; LANES]>,
    inputs: Vec<Number>,
    sums: Vec<i32>,
}

impl Buffers {
    pub fn bytes(&self) -> usize {
        self.floats.capacity() * size_of::<V>()
            + self.inputs.capacity() * size_of::<Number>()
            + self.sums.capacity() * size_of::<i32>()
    }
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
    pub fn run(&self, x: Runs, n: usize, act: Act, out: &mut RunsMut, buffers: &mut Buffers) {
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
            self.quantize(x, first, len, rows, buffers);
            let Buffers { floats, inputs, sums } = buffers;
            if sums.len() < rows * PANEL {
                sums.resize(rows * PANEL, 0);
            }
            let (sums, floats) = (&mut sums[..rows * PANEL], &mut floats[..2 * rows]);
            for (panel, pair) in self.panels.iter().zip(out.data.chunks_mut(2 * out.stride)) {
                for (i, sums) in sums.as_chunks_mut::<SUMS>().0.iter_mut().enumerate() {
                    panel.kernel.multiply(&inputs[i * ROWS * LANES..], rows * LANES, sums);
                }
                for (float, &sum) in floats.as_flattened_mut().iter_mut().zip(sums.iter()) {
                    *float = sum as f32;
                }
                let start = out.first + first;
                let (low, high) = pair.split_at_mut(out.stride);
                store(floats, 0, panel, act, &mut low[start..start + len]);
                if !high.is_empty() {
                    store(floats, 1, panel, act, &mut high[start..start + len]);
                }
            }
            first += len;
        }
    }

    /// Fills `inputs` with the numbers of `len` rows, as if they were `rows`.
    fn quantize(&self, x: Runs, first: usize, len: usize, rows: usize, buffers: &mut Buffers) {
        let (kb, half) = (self.steps.len(), V::splat(0.5));
        let most = V::splat(255.0);
        let Buffers { floats, inputs, .. } = buffers;
        let count = rows * kb.max(2);
        if floats.len() < count {
            floats.resize(count, [0.0; LANES]);
            inputs.resize(count * LANES, 0);
        }
        for (b, &step) in self.steps.iter().enumerate() {
            let start = b * x.stride + x.first + first;
            let floats = &mut floats[..len];
            for (o, &x) in floats.iter_mut().zip(&x.data[start..start + len]) {
                *o = x.mul_add(step, half).simd_min(most).to_array();
            }
            let inputs = &mut inputs[b * rows * LANES..][..len * LANES];
            for (o, &x) in inputs.iter_mut().zip(floats.as_flattened()) {
                *o = x as u8 as Number;
            }
        }
    }
}

/// Turns sums into outputs. `half` says which 8 of the panel's.
#[inline(always)]
fn store(sums: &[[f32; LANES]], half: usize, panel: &Outputs, act: Act, out: &mut [V]) {
    let (scale, bias) = (panel.scale[half], panel.bias[half]);
    for (o, sum) in out.iter_mut().zip(sums.as_chunks::<2>().0) {
        *o = act.apply(V::from_array(sum[half]).mul_add(scale, bias));
    }
}
