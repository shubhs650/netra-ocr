// SPDX-License-Identifier: Apache-2.0

//! A matrix kernel for 8-bit weights that needs no assembly. It has the interface of the crate
//! `int8` and gives the same sums, but multiplies numbers of 16 bits.

use crate::gemm::ROWS;
use crate::tensor::LANES;
use std::simd::num::SimdInt;
use std::simd::{ToBytes, i16x16, i32x8, i32x16, simd_swizzle};

/// Outputs that the kernel gives at once for each row.
pub const OUTPUTS: usize = 16;

/// An input: from 0 to 255, in as many bits as the kernel multiplies.
pub type Number = i16;

const LARGEST: i8 = 64;
/// Sums of this many products stay below 2^31.
const MOST_INPUTS: usize = 1 << 15;
const PAIRS: usize = LANES / 2;
const SUMS: usize = ROWS * OUTPUTS;

/// The weights of 16 outputs for 8 inputs: for each two inputs, those of 8 outputs side by side.
type Weights = [[i16x16; 2]; PAIRS];

/// The weights and biases of 16 outputs.
pub struct Panel {
    weights: Vec<Weights>,
    /// `None` if they are all 0.
    biases: Option<[i32; OUTPUTS]>,
}

impl Panel {
    /// Weight `i` of output `o` is at `64 * (i / 4) + 4 * o + i % 4`. It gives `None` unless there
    /// is a multiple of 8 inputs, at most 32,768, and no weight is beyond 64 either way.
    pub fn new(weights: Vec<i8>, biases: &[i32; OUTPUTS]) -> Option<Panel> {
        let inputs = weights.len() / OUTPUTS;
        let is_whole = weights.len() % (LANES * OUTPUTS) == 0 && inputs <= MOST_INPUTS;
        if !is_whole || weights.iter().any(|w| !(-LARGEST..=LARGEST).contains(w)) {
            return None;
        }
        let mut panel = vec![[[i16x16::splat(0); 2]; PAIRS]; inputs / LANES];
        for i in 0..inputs {
            for o in 0..OUTPUTS {
                let pair = &mut panel[i / LANES][i % LANES / 2][o / LANES];
                let weight = weights[4 * OUTPUTS * (i / 4) + 4 * o + i % 4];
                pair.as_mut_array()[2 * (o % LANES) + i % 2] = weight as i16;
            }
        }
        let has_biases = biases.iter().any(|&b| b != 0);
        Some(Panel { weights: panel, biases: has_biases.then_some(*biases) })
    }

    /// The sums of 6 rows and 16 outputs, each from its bias: that of row `r` and output `o` is
    /// number `16 r + o`. Input `8 b + i` of row `r` is `x[b * stride + 8 r + i]`.
    pub fn multiply(&self, x: &[Number], stride: usize, sums: &mut [i32; SUMS]) {
        multiply(x, stride, &self.weights, sums);
        if let Some(biases) = &self.biases {
            for (i, sum) in sums.iter_mut().enumerate() {
                *sum += biases[i % OUTPUTS];
            }
        }
    }
}

/// Adds the products of each two neighbors. Both compilers make one instruction of it.
#[inline(always)]
fn add_pairs(a: i16x16, b: i16x16) -> i32x8 {
    let products: i32x16 = a.cast::<i32>() * b.cast::<i32>();
    let even = simd_swizzle!(products, [0, 2, 4, 6, 8, 10, 12, 14]);
    let odd = simd_swizzle!(products, [1, 3, 5, 7, 9, 11, 13, 15]);
    even + odd
}

#[inline(always)]
fn add_product(sum: &mut [i32x8; 2], x: [Number; 2], w0: i16x16, w1: i16x16) {
    let both = x[0] as u16 as u32 | (x[1] as u16 as u32) << 16;
    let x = i16x16::from_le_bytes(i32x8::splat(both as i32).to_le_bytes());
    sum[0] += add_pairs(x, w0);
    sum[1] += add_pairs(x, w1);
}

macro_rules! step {
    ($sums:ident, $x:ident, $w:ident, $pair:literal, $($r:literal)*) => {
        let (w0, w1) = ($w[$pair][0], $w[$pair][1]);
        $( add_product(&mut $sums[$r], [$x[$r][2 * $pair], $x[$r][2 * $pair + 1]], w0, w1); )*
    };
}

macro_rules! store_sums {
    ($out:ident, $sums:ident, $($r:literal)*) => {
        $( $out[2 * $r] = $sums[$r][0].to_array(); )*
        $( $out[2 * $r + 1] = $sums[$r][1].to_array(); )*
    };
}

#[inline(never)]
fn multiply(x: &[Number], stride: usize, weights: &[Weights], out: &mut [i32; SUMS]) {
    let mut sums = [[i32x8::splat(0); 2]; ROWS];
    let mut at = 0;
    for w in weights {
        let x: &[[Number; LANES]; ROWS] =
            x[at..at + ROWS * LANES].as_chunks().0.try_into().unwrap();
        step!(sums, x, w, 0, 0 1 2 3 4 5);
        step!(sums, x, w, 1, 0 1 2 3 4 5);
        step!(sums, x, w, 2, 0 1 2 3 4 5);
        step!(sums, x, w, 3, 0 1 2 3 4 5);
        at += stride;
    }
    let out: &mut [[i32; LANES]; 2 * ROWS] = out.as_chunks_mut().0.try_into().unwrap();
    // Written out like this, the sums stay in registers.
    store_sums!(out, sums, 0 1 2 3 4 5);
}
