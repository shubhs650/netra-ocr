// SPDX-License-Identifier: Apache-2.0

//! Convolutions that mix channels. The window of each output pixel is copied to be one row of the
//! matrix kernel, which does the rest. A 1x1 window needs no copy.

use crate::act::Act;
use crate::gemm::{Packed, Runs, RunsMut};
use crate::quant::{Number, Quantized};
use crate::shape::Window;
use crate::tensor::{LANES, Tensor, V, blocks, spread, zero};
use std::ops::Range;

/// Memory that the kernels reuse from call to call.
#[derive(Default)]
pub struct Scratch {
    windows: Vec<V>,
    pub(crate) lines: Vec<f32>,
    zeros: Vec<V>,
    /// The inputs of a tile, for 8-bit weights.
    numbers: Vec<Number>,
}

impl Scratch {
    /// At least `len` vectors of zeros, for the rows above and below an image.
    pub fn grow_zeros(&mut self, len: usize) {
        if self.zeros.len() < len {
            self.zeros.resize(len, zero());
        }
    }

    /// Makes room for `blocks` runs of `tile` windows, and returns how far apart they are.
    fn grow_windows(&mut self, blocks: usize, tile: usize) -> usize {
        let stride = spread(tile);
        if self.windows.len() < blocks * stride {
            self.windows.resize(blocks * stride, zero());
        }
        stride
    }

    pub fn zeros(&self) -> &[V] {
        &self.zeros
    }

    pub fn bytes(&self) -> usize {
        (self.windows.capacity() + self.zeros.capacity()) * size_of::<V>()
            + self.lines.capacity() * size_of::<f32>()
            + self.numbers.capacity() * size_of::<Number>()
    }
}

/// Row `y` of the image with `top` rows of zeros above it, and any number below.
#[inline]
pub fn padded_row<'a>(x: &'a Tensor, zeros: &'a [V], y: usize, top: usize) -> &'a [V] {
    if y >= top && y - top < x.h { x.row(y - top) } else { &zeros[..x.nb * x.stride] }
}

/// The place of a tensor's row where the kernel puts pixel `first` and those after it.
#[inline]
fn output(out: &mut Tensor, y: usize, first: usize) -> RunsMut<'_> {
    let (stride, first) = (out.stride, out.margin + first);
    RunsMut { data: out.row_mut(y), stride, first }
}

enum Kernel {
    Float(Packed),
    Small(Quantized),
}

impl Kernel {
    fn tile_rows(&self) -> usize {
        match self {
            Kernel::Float(kernel) => kernel.tile_rows(),
            Kernel::Small(kernel) => kernel.tile_rows(),
        }
    }

    fn input_blocks(&self) -> usize {
        match self {
            Kernel::Float(kernel) => kernel.input_blocks(),
            Kernel::Small(kernel) => kernel.input_blocks(),
        }
    }

    fn run(&self, x: Runs, n: usize, act: Act, out: &mut RunsMut, numbers: &mut Vec<Number>) {
        match self {
            Kernel::Float(kernel) => kernel.run(x, n, act, out),
            Kernel::Small(kernel) => kernel.run(x, n, act, out, numbers),
        }
    }
}

/// How an 8-bit layer's integers relate to real numbers.
pub struct Scales<'a> {
    /// What each input channel is multiplied by.
    pub steps: &'a [f32],
    /// What each output's sum is multiplied by.
    pub scales: &'a [f32],
}

pub struct Conv {
    window: Window,
    kernel: Kernel,
}

impl Conv {
    /// `weights` holds `[cout][kh][kw][cin]`.
    pub fn new(window: Window, cin: usize, cout: usize, weights: &[f32], bias: &[f32]) -> Conv {
        let lanes = blocks(cin) * LANES;
        let taps = window.kh * window.kw;
        // The unused lanes of all taps but the last become inputs with a weight of 0.
        let k = (taps - 1) * lanes + cin;
        let weight = |o: usize, i: usize| {
            let (tap, channel) = (i / lanes, i % lanes);
            if channel < cin { weights[(o * taps + tap) * cin + channel] } else { 0.0 }
        };
        Conv { window, kernel: Kernel::Float(Packed::new(k, cout, weight, bias)) }
    }

    /// The same for 8-bit weights. It gives `None` if one isn't from -64 to 64, or if there are more
    /// than 32,768 inputs.
    pub fn quantized(
        window: Window,
        cin: usize,
        cout: usize,
        weights: &[i8],
        scales: Scales,
        bias: &[f32],
    ) -> Option<Conv> {
        let lanes = blocks(cin) * LANES;
        let taps = window.kh * window.kw;
        let k = (taps - 1) * lanes + cin;
        let weight = |o: usize, i: usize| {
            let (tap, channel) = (i / lanes, i % lanes);
            if channel < cin { weights[(o * taps + tap) * cin + channel] } else { 0 }
        };
        let step = |i: usize| if i % lanes < cin { scales.steps[i % lanes] } else { 0.0 };
        let kernel = Quantized::new(k, cout, weight, step, scales.scales, bias)?;
        Some(Conv { window, kernel: Kernel::Small(kernel) })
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
        if w.is_one_by_one() {
            for y in rows {
                let runs = Runs { data: x.row(y), stride: x.stride, first: x.margin };
                self.kernel.run(runs, x.w, act, &mut output(out, y, 0), &mut scratch.numbers);
            }
            return;
        }

        scratch.grow_zeros(x.nb * x.stride);
        let tile = self.kernel.tile_rows();
        let stride = scratch.grow_windows(self.kernel.input_blocks(), tile);
        for y in rows {
            let mut first = 0;
            while first < out.w {
                let n = tile.min(out.w - first);
                let mut to = 0;
                for ky in 0..w.kh {
                    let row = padded_row(x, &scratch.zeros, y * w.sh + ky, w.top);
                    for kx in 0..w.kw {
                        let start = first * w.sw + kx + x.margin - w.left;
                        for from in row.chunks_exact(x.stride) {
                            let window = &mut scratch.windows[to..to + n];
                            if w.sw == 1 {
                                window.copy_from_slice(&from[start..start + n]);
                            } else {
                                for (o, &v) in
                                    window.iter_mut().zip(from[start..].iter().step_by(w.sw))
                                {
                                    *o = v;
                                }
                            }
                            to += stride;
                        }
                    }
                }
                let runs = Runs { data: &scratch.windows, stride, first: 0 };
                self.kernel.run(runs, n, act, &mut output(out, y, first), &mut scratch.numbers);
                first += n;
            }
        }
    }
}
