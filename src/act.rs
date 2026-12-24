// SPDX-License-Identifier: Apache-2.0

//! Activations, applied as a kernel stores its results.

use crate::tensor::V;
use std::simd::num::SimdFloat;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Act {
    None,
    Relu,
    Relu6,
    HardSwish,
    HardSigmoid,
}

impl Act {
    pub fn from_code(code: u32) -> Option<Act> {
        match code {
            0 => Some(Act::None),
            1 => Some(Act::Relu),
            2 => Some(Act::Relu6),
            3 => Some(Act::HardSwish),
            4 => Some(Act::HardSigmoid),
            _ => None,
        }
    }

    #[inline(always)]
    pub fn apply(self, x: V) -> V {
        match self {
            Act::None => x,
            Act::Relu => x.simd_max(V::splat(0.0)),
            Act::Relu6 => x.simd_max(V::splat(0.0)).simd_min(V::splat(6.0)),
            Act::HardSwish => x * gate(x),
            Act::HardSigmoid => gate(x),
        }
    }

    /// The lower bound, if that is all there is to it.
    pub fn least(self) -> Option<f32> {
        match self {
            Act::None => Some(f32::NEG_INFINITY),
            Act::Relu => Some(0.0),
            _ => None,
        }
    }

    /// Puts the activation of `value(i)` in each place `i` of `out`. It chooses the function once,
    /// and not for each vector.
    #[inline(always)]
    pub fn fill(self, out: &mut [V], value: impl Fn(usize) -> V) {
        match self {
            Act::None => fill(out, value),
            Act::Relu => fill(out, |i| Act::Relu.apply(value(i))),
            Act::Relu6 => fill(out, |i| Act::Relu6.apply(value(i))),
            Act::HardSwish => fill(out, |i| Act::HardSwish.apply(value(i))),
            Act::HardSigmoid => fill(out, |i| Act::HardSigmoid.apply(value(i))),
        }
    }

    /// The same for one number, for the reference.
    pub fn apply_one(self, x: f32) -> f32 {
        let gate = ((x + 3.0) / 6.0).max(0.0).min(1.0);
        match self {
            Act::None => x,
            Act::Relu => x.max(0.0),
            Act::Relu6 => x.max(0.0).min(6.0),
            Act::HardSwish => x * gate,
            Act::HardSigmoid => gate,
        }
    }
}

#[inline(always)]
fn fill(out: &mut [V], value: impl Fn(usize) -> V) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = value(i);
    }
}

#[inline(always)]
fn gate(x: V) -> V {
    let sixth = V::splat(1.0 / 6.0);
    ((x + V::splat(3.0)) * sixth).simd_max(V::splat(0.0)).simd_min(V::splat(1.0))
}
