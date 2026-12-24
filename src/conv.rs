// SPDX-License-Identifier: Apache-2.0

//! Convolutions that mix channels. The window of each output pixel becomes one row of the matrix
//! kernel, which does the rest.
//!
//! The kernel takes a tile of pixels at a time. A depthwise layer that makes the input can be a
//! part of this layer, and so can the addition of another image to the result. Their images then
//! exist for one tile only, in the first-level cache, which is much faster than a pass over memory
//! for each layer.

use crate::act::Act;
use crate::dwconv::{Depthwise, Rows};
use crate::gemm::{Packed, Runs, RunsMut};
use crate::quant::{Addend, Number, Quantized};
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

    pub fn zeros(&self) -> &[V] {
        &self.zeros
    }

    pub fn bytes(&self) -> usize {
        (self.windows.capacity() + self.zeros.capacity()) * size_of::<V>()
            + self.lines.capacity() * size_of::<f32>()
            + self.numbers.capacity() * size_of::<Number>()
    }
}

/// Makes room for `blocks` runs of `tile` windows, and returns how far apart they are.
fn grow_windows(windows: &mut Vec<V>, blocks: usize, tile: usize) -> usize {
    let stride = spread(tile);
    if windows.len() < blocks * stride {
        windows.resize(blocks * stride, zero());
    }
    stride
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
    /// The depthwise layer that makes the input, and its activation.
    before: Option<(Depthwise, Act)>,
    /// The activation of the sum, if another image is added to the result.
    after: Option<Act>,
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
        Conv::of(window, Kernel::Float(Packed::new(k, cout, weight, bias)))
    }

    /// The same for 8-bit weights. It gives `None` if one isn't from -64 to 64, or if there are
    /// more than 32,768 inputs.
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
        Some(Conv::of(window, Kernel::Small(kernel)))
    }

    fn of(window: Window, kernel: Kernel) -> Conv {
        Conv { window, kernel, before: None, after: None }
    }

    /// Makes `layer` a part of this one, which then takes what `layer` takes. Its window has to be
    /// one pixel.
    pub fn join_input(&mut self, layer: Depthwise, act: Act) {
        // Turning inputs into bytes makes 0 of what is below, so it needs no ReLU before it.
        let is_needed = match &self.kernel {
            Kernel::Small(kernel) => act != Act::Relu || !kernel.drops_negatives(),
            Kernel::Float(_) => true,
        };
        self.before = Some((layer, if is_needed { act } else { Act::None }));
    }

    /// Makes an addition a part of this layer, if its kernel can add. Then `run` needs the image.
    pub fn join_sum(&mut self, act: Act) -> bool {
        let can_add = matches!(self.kernel, Kernel::Small(_)) && self.after.is_none();
        if can_add {
            self.after = Some(act);
        }
        can_add
    }

    pub fn has_joined(&self) -> (bool, bool) {
        (self.before.is_some(), self.after.is_some())
    }

    /// Makes some rows of `out`. `other` is the image to add, or anything if there is none.
    pub fn run(
        &self,
        x: &Tensor,
        other: &Tensor,
        act: Act,
        rows: Range<usize>,
        out: &mut Tensor,
        scratch: &mut Scratch,
    ) {
        scratch.grow_zeros(x.nb * x.stride);
        let tile = self.kernel.tile_rows();
        let blocks = self.kernel.input_blocks();
        let w = &self.window;
        for y in rows {
            let source = match &self.before {
                Some((layer, act)) => Source::Layer(layer, layer.rows(x, &scratch.zeros, y), *act),
                None => Source::Windows(x, &scratch.zeros, w, y),
            };
            let mut first = 0;
            while first < out.w {
                let n = tile.min(out.w - first);
                match &self.kernel {
                    Kernel::Float(kernel) => {
                        let runs = if self.before.is_none() && w.is_one_by_one() {
                            Runs { data: x.row(y), stride: x.stride, first: x.margin + first }
                        } else {
                            let stride = grow_windows(&mut scratch.windows, blocks, tile);
                            for b in 0..blocks {
                                source.gather(b, first, &mut scratch.windows[b * stride..][..n]);
                            }
                            Runs { data: &scratch.windows, stride, first: 0 }
                        };
                        kernel.run(runs, n, act, &mut output(out, y, first));
                    }
                    Kernel::Small(kernel) => {
                        grow_windows(&mut scratch.windows, 1, tile);
                        for b in 0..blocks {
                            let run = source.get(b, first, &mut scratch.windows[..n]);
                            kernel.quantize(b, run, self.before.is_some(), &mut scratch.numbers);
                        }
                        let other = self.after.map(|act| {
                            let first = other.margin + first;
                            let image = Runs { data: other.row(y), stride: other.stride, first };
                            Addend { image, act }
                        });
                        kernel.run(&scratch.numbers, n, act, other, &mut output(out, y, first));
                    }
                }
                first += n;
            }
        }
    }
}

/// Where the inputs for one row of the result come from.
enum Source<'a> {
    Layer(&'a Depthwise, Rows<'a>, Act),
    /// The windows of an image, with zeros for rows outside of it, and the row of the result.
    Windows(&'a Tensor, &'a [V], &'a Window, usize),
}

impl Source<'_> {
    /// Block `b` of the inputs of the pixels from `first`, as many as `run` has. That is `run`,
    /// unless they lie side by side in the image.
    #[inline]
    fn get<'a>(&'a self, b: usize, first: usize, run: &'a mut [V]) -> &'a [V] {
        match self {
            Source::Windows(x, zeros, w, y) if w.sw == 1 => {
                let (row, start) = place(x, zeros, w, *y, b, first);
                &row[start..start + run.len()]
            }
            _ => {
                self.gather(b, first, run);
                run
            }
        }
    }

    /// The same, always in `run`.
    #[inline]
    fn gather(&self, b: usize, first: usize, run: &mut [V]) {
        match self {
            Source::Layer(layer, rows, act) => layer.make(rows, b, first, *act, run),
            Source::Windows(x, zeros, w, y) => {
                let (row, start) = place(x, zeros, w, *y, b, first);
                if w.sw == 1 {
                    run.copy_from_slice(&row[start..start + run.len()]);
                } else {
                    for (o, &v) in run.iter_mut().zip(row[start..].iter().step_by(w.sw)) {
                        *o = v;
                    }
                }
            }
        }
    }
}

/// The row of `x` where block `b` of the inputs of row `y` lies, and where those of pixel `first`
/// are in it.
#[inline]
fn place<'a>(
    x: &'a Tensor,
    zeros: &'a [V],
    w: &Window,
    y: usize,
    b: usize,
    first: usize,
) -> (&'a [V], usize) {
    let (tap, block) = (b / x.nb, b % x.nb);
    let row = padded_row(x, zeros, y * w.sh + tap / w.kw, w.top);
    (row, block * x.stride + first * w.sw + tap % w.kw + x.margin - w.left)
}
