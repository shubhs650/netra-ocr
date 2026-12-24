// SPDX-License-Identifier: Apache-2.0

//! Layers that join two images, and the mean over a whole image.

use crate::act::Act;
use crate::tensor::{LANES, Tensor, V, zero};
use std::ops::Range;

pub fn add(a: &Tensor, b: &Tensor, act: Act, rows: Range<usize>, out: &mut Tensor) {
    for y in rows {
        for block in 0..out.nb {
            let (a, b) = (a.run(y, block), b.run(y, block));
            for ((o, &a), &b) in out.run_mut(y, block).iter_mut().zip(a).zip(b) {
                *o = act.apply(a + b);
            }
        }
    }
}

/// Multiplies each pixel of `a` by the pixel of `b` in the same place, or by its only pixel.
pub fn mul(a: &Tensor, b: &Tensor, act: Act, rows: Range<usize>, out: &mut Tensor) {
    let is_single = b.h == 1 && b.w == 1;
    for y in rows {
        for block in 0..out.nb {
            let a = a.run(y, block);
            let to = out.run_mut(y, block);
            if is_single {
                let scale = b.run(0, block)[0];
                for (o, &a) in to.iter_mut().zip(a) {
                    *o = act.apply(a * scale);
                }
            } else {
                for ((o, &a), &b) in to.iter_mut().zip(a).zip(b.run(y, block)) {
                    *o = act.apply(a * b);
                }
            }
        }
    }
}

/// Puts the channels of `b` after those of `a`.
pub fn concat(a: &Tensor, b: &Tensor, act: Act, rows: Range<usize>, out: &mut Tensor) {
    for y in rows {
        for block in 0..out.nb {
            let to = out.run_mut(y, block);
            if block < a.nb {
                for (o, &v) in to.iter_mut().zip(a.run(y, block)) {
                    *o = act.apply(v);
                }
            } else {
                to.fill(zero());
            }
        }
        if a.c % LANES == 0 {
            for block in 0..b.nb {
                let to = out.run_mut(y, a.nb + block);
                for (o, &v) in to.iter_mut().zip(b.run(y, block)) {
                    *o = act.apply(v);
                }
            }
            continue;
        }
        for c in 0..b.c {
            let (from, lane) = (b.run(y, c / LANES), (a.c + c) % LANES);
            let to = out.run_mut(y, (a.c + c) / LANES);
            for (o, &v) in to.iter_mut().zip(from) {
                o.as_mut_array()[lane] = act.apply(v).to_array()[c % LANES];
            }
        }
    }
}

/// The mean of each channel, as an image of one pixel.
pub fn global_mean(a: &Tensor, act: Act, out: &mut Tensor) {
    let scale = V::splat(1.0 / (a.h * a.w) as f32);
    for block in 0..a.nb {
        let mut total = zero();
        for y in 0..a.h {
            // Each row has its own sum, so that a large image loses little precision.
            let mut sum = zero();
            for &v in a.run(y, block) {
                sum += v;
            }
            total += sum;
        }
        out.run_mut(0, block)[0] = act.apply(total * scale);
    }
}
