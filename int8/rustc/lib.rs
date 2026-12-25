// SPDX-License-Identifier: Apache-2.0

//! The crate `int8` for programs that `rustc` builds, such as those for Windows.
//!
//! It has the interface of `src/lib.rt`, and the same instructions as the machine code there, but no
//! proof. `check/src/main.rs` compares both with the plain formula, and has to pass for each.

use std::arch::x86_64::*;
use std::simd::f32x8;

#[cfg(target_feature = "avx512vnni")]
pub mod numbers;
#[cfg(target_feature = "avx512vnni")]
pub mod wide;

/// Rows that the kernel takes at once.
pub const ROWS: usize = 6;
/// Outputs that the kernel gives for each row.
pub const OUTPUTS: usize = 16;

/// Eight channels of 6 pixels.
pub type Rows = [f32x8; ROWS];

/// The most inputs whose sums can't overflow.
const MOST_INPUTS: usize = 1 << 15;
/// The numbers of 6 rows in one block of eight inputs.
const BLOCK: usize = 8 * ROWS;

/// The weights of 16 outputs, checked once, so that `fill` can't overflow.
pub struct Panel {
    weights: Vec<i8>,
}

impl Panel {
    /// Weight `i` of output `o` is at `64 * (i / 4) + 4 * o + i % 4`. It gives `None` unless there
    /// are 16 for each input, a multiple of 8 inputs and at most 32,768, and no weight beyond 64
    /// either way.
    pub fn new(weights: Vec<i8>) -> Option<Panel> {
        are_right(&weights, OUTPUTS).then_some(Panel { weights })
    }

    /// Six rows of 16 outputs, in blocks of 8. Input `8 * b + i` of row `r` is at
    /// `stride * b + 8 * r + i`. It panics if `x` is too short.
    pub fn fill(
        &self,
        x: &[u8],
        stride: usize,
        scales: &[f32; 32],
        least: &[f32; 2],
        other: [&Rows; 2],
        out: [&mut Rows; 2],
    ) {
        assert!(is_in_reach(stride, self.weights.len() / (8 * OUTPUTS), x.len()));
        // SAFETY: the inputs hold every block that has weights, as was just checked. This crate is
        // only built for processors with AVX2.
        unsafe { fill(x.as_ptr(), stride, &self.weights, scales, least, other, out) }
    }
}

fn are_right(weights: &[i8], outputs: usize) -> bool {
    weights.len() % (8 * outputs) == 0
        && weights.len() <= outputs * MOST_INPUTS
        && weights.iter().all(|weight| (-64..=64).contains(weight))
}

/// Whether the inputs hold this many blocks.
fn is_in_reach(stride: usize, blocks: usize, inputs: usize) -> bool {
    if blocks == 0 {
        return true;
    }
    match stride.checked_mul(blocks - 1) {
        Some(last) => inputs >= BLOCK && last <= inputs - BLOCK,
        None => false,
    }
}

#[inline(never)]
unsafe fn fill(
    mut x: *const u8,
    stride: usize,
    weights: &[i8],
    scales: &[f32; 32],
    least: &[f32; 2],
    other: [&Rows; 2],
    out: [&mut Rows; 2],
) {
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut sums = [[_mm256_setzero_si256(); 2]; ROWS];
        // Four inputs of a row times four weights of eight outputs. `maddubs` adds two products in
        // 16 bits, and `madd` two of those sums in 32.
        macro_rules! rows {
            ($q:literal, $h:literal, $w:ident, $($r:literal)*) => {
                let weights = _mm256_loadu_si256($w.add(64 * $q + 32 * $h).cast());
                $(
                    let four = _mm256_set1_epi32(x.add(8 * $r + 4 * $q).cast::<i32>().read_unaligned());
                    let sum = _mm256_madd_epi16(_mm256_maddubs_epi16(four, weights), ones);
                    sums[$r][$h] = _mm256_add_epi32(sums[$r][$h], sum);
                )*
            };
        }
        for block in weights.as_chunks::<{ 8 * OUTPUTS }>().0 {
            let w = block.as_ptr();
            rows!(0, 0, w, 0 1 2 3 4 5);
            rows!(0, 1, w, 0 1 2 3 4 5);
            rows!(1, 0, w, 0 1 2 3 4 5);
            rows!(1, 1, w, 0 1 2 3 4 5);
            x = x.wrapping_add(stride);
        }
        let least = least.map(|least| _mm256_set1_ps(least));
        for (h, (out, other)) in out.into_iter().zip(other).enumerate() {
            let scale = _mm256_loadu_ps(scales.as_ptr().add(8 * h));
            let bias = _mm256_loadu_ps(scales.as_ptr().add(OUTPUTS + 8 * h));
            for r in 0..ROWS {
                let sum = _mm256_cvtepi32_ps(sums[r][h]);
                // `max` gives its second argument if the first isn't a number.
                let scaled = _mm256_max_ps(_mm256_fmadd_ps(sum, scale, bias), least[0]);
                let total = _mm256_add_ps(scaled, other[r].into());
                out[r] = _mm256_max_ps(total, least[1]).into();
            }
        }
    }
}
