// SPDX-License-Identifier: Apache-2.0

//! Images of feature channels.
//!
//! Channels come in blocks of 8, one vector for each pixel, and lanes past the last channel hold
//! zeros. A row holds its first block for all pixels, then its second, and so on. So a filter
//! runs along contiguous memory, and the matrix kernel finds neighboring pixels side by side.
//!
//! Each block's run has `margin` pixels of zeros on both sides, so a filter that hangs over the
//! edge reads zeros without a test in its inner loop.

use std::simd::f32x8;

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
