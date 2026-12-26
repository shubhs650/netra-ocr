// SPDX-License-Identifier: Apache-2.0

//! Images of feature channels.
//!
//! Channels come in blocks of 8, one vector for each pixel, and lanes past the last channel hold
//! zeros. A row holds its first block for all pixels, then its second, and so on. So a filter
//! runs along contiguous memory, and the matrix kernel finds neighboring pixels side by side.
//!
//! Each block's run has `margin` pixels of zeros on both sides, so a filter that hangs over the
//! edge reads zeros without a test in its inner loop.

use std::simd::cmp::SimdOrd;
use std::simd::num::SimdUint;
use std::simd::{f32x8, u8x8};

pub const LANES: usize = 8;
pub type V = f32x8;

#[inline(always)]
pub fn zero() -> V {
    V::splat(0.0)
}

/// How many vectors hold this many channels.
#[inline(always)]
pub fn blocks(channels: usize) -> usize {
    channels.div_ceil(LANES)
}

/// A grey page or line, one float per pixel.
#[derive(Clone, Default)]
pub struct Plane {
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

impl Plane {
    pub fn new(h: usize, w: usize) -> Plane {
        Plane { h, w, data: vec![0.0; h * w] }
    }

    #[inline]
    pub fn row(&self, y: usize) -> &[f32] {
        &self.data[y * self.w..(y + 1) * self.w]
    }
}

/// What a network reads: one value for each pixel, from 0 for paper to 1 for ink.
pub trait Picture {
    /// Height and width, if all pixels are there.
    fn size(&self) -> Option<(usize, usize)>;

    fn copy_row(&self, y: usize, to: &mut [f32]);
}

impl Picture for Plane {
    fn size(&self) -> Option<(usize, usize)> {
        if self.data.len() == self.h * self.w { Some((self.h, self.w)) } else { None }
    }

    fn copy_row(&self, y: usize, to: &mut [f32]) {
        to.copy_from_slice(self.row(y));
    }
}

/// A page for a network, with one byte per pixel.
#[derive(Clone, Default)]
pub struct Shades {
    pub h: usize,
    pub w: usize,
    pub data: Vec<u8>,
    /// This much ink and more counts as 1.
    pub most: u8,
}

impl Shades {
    #[inline]
    pub fn at(&self, y: usize, x: usize) -> f32 {
        scaled(self.data[y * self.w + x], 0, 0, self.most)
    }

    /// Adds empty rows and columns at the end, until both sides are multiples of `multiple`.
    pub fn pad(&mut self, multiple: usize) {
        let (h, w) = (self.h.next_multiple_of(multiple), self.w.next_multiple_of(multiple));
        if self.data.len() < h * w {
            self.data.resize(h * w, 0);
        }
        // From the last row on, so that none is overwritten before it has moved.
        for y in (0..self.h).rev() {
            self.data.copy_within(y * self.w..(y + 1) * self.w, y * w);
            self.data[y * w + self.w..(y + 1) * w].fill(0);
        }
        self.data[self.h * w..h * w].fill(0);
        (self.h, self.w) = (h, w);
    }
}

impl Picture for Shades {
    fn size(&self) -> Option<(usize, usize)> {
        if self.data.len() >= self.h * self.w { Some((self.h, self.w)) } else { None }
    }

    fn copy_row(&self, y: usize, to: &mut [f32]) {
        scale_values(&self.data[y * self.w..(y + 1) * self.w], 0, 0, self.most, to);
    }
}

#[inline]
fn scaled(v: u8, flip: u8, paper: u8, span: u8) -> f32 {
    (v ^ flip).saturating_sub(paper).min(span) as f32 / span as f32
}

/// Puts `paper` at 0, and `span` above it at 1, after inverting the pixels if `flip` is 255.
pub fn scale_values(from: &[u8], flip: u8, paper: u8, span: u8, out: &mut [f32]) {
    let n = from.len() / 8 * 8;
    for (v, o) in from[..n].chunks_exact(8).zip(out[..n].chunks_exact_mut(8)) {
        let v = u8x8::from_slice(v) ^ u8x8::splat(flip);
        let v = v.saturating_sub(u8x8::splat(paper)).simd_min(u8x8::splat(span));
        (v.cast::<f32>() / f32x8::splat(span as f32)).copy_to_slice(o);
    }
    for (&v, o) in from[n..].iter().zip(&mut out[n..]) {
        *o = scaled(v, flip, paper, span);
    }
}

#[derive(Clone, Default)]
pub struct Tensor {
    pub h: usize,
    pub w: usize,
    pub c: usize,
    /// Blocks of channels.
    pub nb: usize,
    pub margin: usize,
    /// Vectors from one block of a row to the next.
    pub stride: usize,
    /// Rows in memory. If they are fewer than `h`, each new row takes the place of the oldest.
    kept: usize,
    data: Vec<V>,
}

/// Vectors in 4 KiB, after which addresses share a set of the first-level cache.
const PAGE: usize = 128;
/// Neighboring blocks are at least this far from sharing sets.
const APART: usize = 6;

/// A stride of at least `len` whose multiples spread over the cache. Without this, a width such
/// as 256 would put all blocks of a pixel into the same few sets.
pub fn spread(len: usize) -> usize {
    let past = len % PAGE;
    if past < APART {
        len + APART - past
    } else if past > PAGE - APART {
        len + PAGE - past + APART
    } else {
        len
    }
}

impl Tensor {
    /// Takes a new shape and keeps the memory. The pixels then hold old values, which the caller
    /// has to overwrite, but the margins are zeros.
    pub fn reshape(&mut self, h: usize, w: usize, c: usize, margin: usize) {
        self.reshape_ring(h, w, c, margin, h);
    }

    /// The same with memory for only `kept` rows. Row `y` is then valid until row `y + kept` is
    /// written.
    pub fn reshape_ring(&mut self, h: usize, w: usize, c: usize, margin: usize, kept: usize) {
        let (nb, stride) = (blocks(c), spread(w + 2 * margin));
        (self.h, self.w, self.c, self.nb) = (h, w, c, nb);
        (self.margin, self.stride, self.kept) = (margin, stride, kept);
        let needed = kept * nb * stride;
        if self.data.len() < needed {
            self.data.resize(needed, zero());
        }
        if margin > 0 {
            for run in self.data[..needed].chunks_exact_mut(stride) {
                run[..margin].fill(zero());
                run[margin + w..].fill(zero());
            }
        }
    }

    /// Where row `y` starts.
    #[inline]
    fn start(&self, y: usize) -> usize {
        let place = if self.kept == self.h { y } else { y % self.kept };
        place * self.nb * self.stride
    }

    /// All blocks of a row, `stride` apart. Pixel `x` of a block is at `margin + x`.
    #[inline]
    pub fn row(&self, y: usize) -> &[V] {
        let start = self.start(y);
        &self.data[start..start + self.nb * self.stride]
    }

    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [V] {
        let (start, len) = (self.start(y), self.nb * self.stride);
        &mut self.data[start..start + len]
    }

    /// The pixels of one block of a row, without margins.
    #[inline]
    pub fn run(&self, y: usize, block: usize) -> &[V] {
        let start = self.start(y) + block * self.stride + self.margin;
        &self.data[start..start + self.w]
    }

    #[inline]
    pub fn run_mut(&mut self, y: usize, block: usize) -> &mut [V] {
        let start = self.start(y) + block * self.stride + self.margin;
        &mut self.data[start..start + self.w]
    }

    pub fn get(&self, y: usize, x: usize, c: usize) -> f32 {
        self.run(y, c / LANES)[x].to_array()[c % LANES]
    }

    /// The channels of all pixels in reading order, without margins or unused lanes.
    pub fn to_vec(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.h * self.w * self.c);
        for y in 0..self.h {
            for x in 0..self.w {
                for c in 0..self.c {
                    out.push(self.get(y, x, c));
                }
            }
        }
        out
    }

    /// Becomes the same as another tensor, and keeps its memory.
    pub fn copy_from(&mut self, from: &Tensor) {
        let Tensor { h, w, c, nb, margin, stride, kept, .. } = *from;
        (self.h, self.w, self.c, self.nb) = (h, w, c, nb);
        (self.margin, self.stride, self.kept) = (margin, stride, kept);
        self.data.clear();
        self.data.extend_from_slice(&from.data[..kept * nb * stride]);
    }

    /// Bytes that this tensor keeps.
    pub fn bytes(&self) -> usize {
        self.data.capacity() * size_of::<V>()
    }
}
