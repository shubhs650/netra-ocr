// SPDX-License-Identifier: Apache-2.0

//! Turns floats into the numbers from 0 to 255 that `wide::Panel` takes, in AVX-512.

use std::arch::x86_64::*;
use std::simd::f32x8;

/// Floats from 2^23 to 2^24 are whole numbers. So adding this one rounds, and the number is then in
/// the float's lowest bits.
const ZERO: f32 = 8_388_608.0;
const MOST: f32 = 8_388_863.0;

/// It has what the instructions need besides their arguments.
pub struct Rounder {
    /// The places of the lowest bytes of 32 floats.
    places: [u8; 64],
}

impl Rounder {
    pub fn new() -> Rounder {
        Rounder { places: std::array::from_fn(|i| (4 * i % 128) as u8) }
    }

    /// The numbers of `x * step`, halves rounded to the even neighbor. It panics unless there is a
    /// multiple of 8 vectors, and `out` has as many places as they have lanes.
    pub fn round(&self, out: &mut [u8], x: &[f32x8], step: &f32x8) {
        let ((out, []), (x, [])) = (out.as_chunks_mut(), x.as_chunks()) else {
            panic!("numbers: a part of 8 rows")
        };
        assert!(out.len() == x.len(), "numbers: room");
        // SAFETY: this module is only built for processors with AVX-512 VBMI.
        unsafe { round(out, x, step, &self.places) }
    }
}

#[inline(never)]
unsafe fn round(out: &mut [[u8; 64]], x: &[[f32x8; 8]], step: &f32x8, places: &[u8; 64]) {
    unsafe {
        let step = _mm512_broadcast_f32x8((*step).into());
        let (zero, most) = (_mm512_set1_ps(ZERO), _mm512_set1_ps(MOST));
        let places = _mm512_loadu_si512(places.as_ptr().cast());
        for (out, x) in out.iter_mut().zip(x) {
            // Two rows, each number in the lowest byte of its float.
            let two = |i: usize| {
                let x = _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr().add(2 * i).cast()), step, zero);
                _mm512_castps_si512(_mm512_min_ps(_mm512_max_ps(x, zero), most))
            };
            let low = _mm512_permutex2var_epi8(two(0), places, two(1));
            let high = _mm512_permutex2var_epi8(two(2), places, two(3));
            let to = out.as_mut_ptr();
            _mm256_storeu_si256(to.cast(), _mm512_castsi512_si256(low));
            _mm256_storeu_si256(to.add(32).cast(), _mm512_castsi512_si256(high));
        }
    }
}
