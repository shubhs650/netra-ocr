// SPDX-License-Identifier: Apache-2.0

//! The same for processors with AVX-512 VNNI, with twice as many outputs at once.

use crate::{ROWS, Rows, are_right, is_in_reach};
use std::arch::x86_64::*;

/// Outputs that the kernel gives for each row.
pub const OUTPUTS: usize = 32;

/// The weights of 32 outputs, checked once, so that `fill` can't overflow.
pub struct Panel {
    weights: Vec<i8>,
}

impl Panel {
    /// Weight `i` of output `o` is at `128 * (i / 4) + 4 * o + i % 4`. It gives `None` unless there
    /// are 32 for each input, a multiple of 8 inputs and at most 32,768, and no weight beyond 64
    /// either way.
    pub fn new(weights: Vec<i8>) -> Option<Panel> {
        are_right(&weights, OUTPUTS).then_some(Panel { weights })
    }

    /// Six rows of 32 outputs, in blocks of 8. Input `8 * b + i` of row `r` is at
    /// `stride * b + 8 * r + i`. It panics if `x` is too short.
    pub fn fill(
        &self,
        x: &[u8],
        stride: usize,
        scales: &[f32; 64],
        least: &[f32; 2],
        other: [&Rows; 4],
        out: [&mut Rows; 4],
    ) {
        assert!(is_in_reach(stride, self.weights.len() / (8 * OUTPUTS), x.len()));
        // SAFETY: the inputs hold every block that has weights, as was just checked. This module is
        // only built for processors with AVX-512 VNNI.
        unsafe { fill(x.as_ptr(), stride, &self.weights, scales, least, other, out) }
    }
}

#[inline(never)]
unsafe fn fill(
    mut x: *const u8,
    stride: usize,
    weights: &[i8],
    scales: &[f32; 64],
    least: &[f32; 2],
    other: [&Rows; 4],
    out: [&mut Rows; 4],
) {
    unsafe {
        let mut sums = [[_mm512_setzero_si512(); 2]; ROWS];
        // Four inputs of a row times four weights of each output. `dpbusd` adds the four products.
        macro_rules! rows {
            ($q:literal, $w:ident, $($r:literal)*) => {
                let low = _mm512_loadu_si512($w.add(128 * $q).cast());
                let high = _mm512_loadu_si512($w.add(128 * $q + 64).cast());
                $(
                    let four = _mm512_set1_epi32(x.add(8 * $r + 4 * $q).cast::<i32>().read_unaligned());
                    sums[$r][0] = _mm512_dpbusd_epi32(sums[$r][0], four, low);
                    sums[$r][1] = _mm512_dpbusd_epi32(sums[$r][1], four, high);
                )*
            };
        }
        for block in weights.as_chunks::<{ 8 * OUTPUTS }>().0 {
            let w = block.as_ptr();
            rows!(0, w, 0 1 2 3 4 5);
            rows!(1, w, 0 1 2 3 4 5);
            x = x.wrapping_add(stride);
        }
        let least = least.map(|least| _mm512_set1_ps(least));
        let [out0, out1, out2, out3] = out;
        for (h, (out, other)) in
            [([out0, out1], [other[0], other[1]]), ([out2, out3], [other[2], other[3]])]
                .into_iter()
                .enumerate()
        {
            let scale = _mm512_loadu_ps(scales.as_ptr().add(16 * h));
            let bias = _mm512_loadu_ps(scales.as_ptr().add(OUTPUTS + 16 * h));
            for r in 0..ROWS {
                let sum = _mm512_cvtepi32_ps(sums[r][h]);
                // `max` gives its second argument if the first isn't a number.
                let scaled = _mm512_max_ps(_mm512_fmadd_ps(sum, scale, bias), least[0]);
                let low = _mm512_castps256_ps512(other[0][r].into());
                let total = _mm512_add_ps(scaled, _mm512_insertf32x8::<1>(low, other[1][r].into()));
                let result = _mm512_max_ps(total, least[1]);
                out[0][r] = _mm512_castps512_ps256(result).into();
                out[1][r] = _mm512_extractf32x8_ps::<1>(result).into();
            }
        }
    }
}
