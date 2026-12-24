// SPDX-License-Identifier: Apache-2.0

//! Compresses data of many kinds and gets it back, and reads damaged streams.
//!
//!     deflate [FOLDER]     also writes streams there, for another decoder to read

use netra::deflate::{deflate, inflate, unzlib, zlib};

struct Random(u64);

impl Random {
    fn below(&mut self, end: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % end as u64) as usize
    }
}

/// Bytes of a few kinds in a row, with repeats from near and far.
fn sample(random: &mut Random, len: usize) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    while out.len() < len {
        let some = 1 + random.below(len / 3 + 1);
        match random.below(5) {
            0 => out.resize(out.len() + some, random.below(256) as u8),
            1 => (0..some).for_each(|_| out.push(random.below(256) as u8)),
            2 => (0..some).for_each(|_| out.push(b"etaoin shrdlu"[random.below(13)])),
            // Counts that grow like this make the longest codes.
            3 => {
                for _ in 0..some {
                    let mut k = 0;
                    while k < 40 && random.below(2) == 0 {
                        k += 1;
                    }
                    out.push(k);
                }
            }
            _ if !out.is_empty() => {
                let back = 1 + random.below(out.len().min(70_000));
                let start = out.len() - back;
                (0..some.min(back)).for_each(|i| out.push(out[start + i]));
            }
            _ => {}
        }
    }
    out.truncate(len);
    out
}

fn main() {
    let folder = std::env::args().nth(1);
    let mut random = Random(77);
    let (mut before, mut after) = (0, 0);
    for k in 0..300usize {
        let len = if k < 40 { k } else { random.below(200_000) };
        let data = sample(&mut random, len);
        let packed = zlib(&data);
        assert!(unzlib(&packed, usize::MAX) == data, "sample {} comes back wrong", k);
        assert!(inflate(&deflate(&data), len) == data, "sample {} comes back wrong", k);
        assert!(inflate(&deflate(&data), len / 2).len() <= len / 2);
        (before, after) = (before + len, after + packed.len());
        if let Some(folder) = &folder {
            std::fs::write(format!("{}/{}.zlib", folder, k), &packed).unwrap();
            std::fs::write(format!("{}/{}.data", folder, k), &data).unwrap();
        }
    }
    println!("300 samples come back as they were, {} bytes in {}", before, after);

    let mut kept = 0;
    for _ in 0..20_000 {
        let len = random.below(600);
        let data = sample(&mut random, len);
        let mut packed = zlib(&data);
        for _ in 0..1 + random.below(3) {
            let at = random.below(packed.len());
            packed[at] = random.below(256) as u8;
        }
        packed.truncate(1 + random.below(packed.len() * 4));
        let out = unzlib(&packed, 100_000);
        assert!(out.len() <= 100_000);
        kept += out.len();
    }
    println!("20000 damaged streams, {} bytes out of them", kept);
}
