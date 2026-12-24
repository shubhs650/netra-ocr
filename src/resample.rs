// SPDX-License-Identifier: Apache-2.0

//! Layers that change an image's size without weights.

use crate::act::Act;
use crate::shape::Window;
use crate::tensor::{Tensor, V, zero};
use std::ops::Range;
use std::simd::num::SimdFloat;

/// Repeats each pixel `fh` times down and `fw` times across.
pub fn upsample_nearest(
    a: &Tensor,
    fh: usize,
    fw: usize,
    act: Act,
    rows: Range<usize>,
    out: &mut Tensor,
) {
    for y in rows {
        for block in 0..out.nb {
            let from = a.run(y / fh, block);
            let to = out.run_mut(y, block);
            for (copies, &v) in to.chunks_exact_mut(fw).zip(from) {
                copies.fill(act.apply(v));
            }
        }
    }
}

/// Where an output pixel lies between two input pixels, as in PyTorch with `align_corners=False`.
pub fn between(i: usize, factor: usize, len: usize) -> (usize, usize, f32) {
    let at = (((i as f32 + 0.5) / factor as f32) - 0.5).max(0.0);
    let low = (at as usize).min(len - 1);
    (low, (low + 1).min(len - 1), at - low as f32)
}

pub fn upsample_bilinear(
    a: &Tensor,
    fh: usize,
    fw: usize,
    act: Act,
    rows: Range<usize>,
    out: &mut Tensor,
) {
    let one = V::splat(1.0);
    for y in rows {
        let (y0, y1, down) = between(y, fh, a.h);
        let down = V::splat(down);
        let up = one - down;
        for block in 0..out.nb {
            let (above, below) = (a.run(y0, block), a.run(y1, block));
            for (x, o) in out.run_mut(y, block).iter_mut().enumerate() {
                let (x0, x1, right) = between(x, fw, a.w);
                let right = V::splat(right);
                let left = one - right;
                let top = above[x0] * left + above[x1] * right;
                let bottom = below[x0] * left + below[x1] * right;
                *o = act.apply(top * up + bottom * down);
            }
        }
    }
}

/// The mean or the maximum of each window, which has no padding.
pub fn pool(a: &Tensor, w: &Window, is_max: bool, act: Act, rows: Range<usize>, out: &mut Tensor) {
    let scale = V::splat(1.0 / (w.kh * w.kw) as f32);
    for y in rows {
        for block in 0..out.nb {
            let to = out.run_mut(y, block);
            to.fill(if is_max { V::splat(f32::NEG_INFINITY) } else { zero() });
            for ky in 0..w.kh {
                let from = a.run(y * w.sh + ky, block);
                for (x, o) in to.iter_mut().enumerate() {
                    for &v in &from[x * w.sw..x * w.sw + w.kw] {
                        *o = if is_max { o.simd_max(v) } else { *o + v };
                    }
                }
            }
            for o in to.iter_mut() {
                *o = act.apply(if is_max { *o } else { *o * scale });
            }
        }
    }
}
