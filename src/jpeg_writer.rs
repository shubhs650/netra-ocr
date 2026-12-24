// SPDX-License-Identifier: Apache-2.0

//! Writes pictures as JPEG files: grey ones, or colored ones that have a quarter of their colors.
//! `jpeg.rs` reads such files.

use crate::deflate::code_lengths;
use std::simd::Simd;

/// Brightness, and blue and red against it if the picture has colors. Those have a place for each
/// two by two pixels, and stand at 128 where there is no color.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub grey: Vec<u8>,
    pub colors: Option<[Vec<u8>; 2]>,
}

/// Steps for the waves of a block at quality 50, as the standard advises, for brightness and colors.
const STEPS: [[u8; 64]; 2] = [
    [
        16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69,
        56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81,
        104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
    ],
    [
        17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99,
        99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    ],
];

/// Half the cosine of this many sixteenths of a half turn, in 8192nds. The first is for the mean.
const COSINES: [i32; 8] = [2896, 4017, 3784, 3406, 2896, 2276, 1567, 799];
/// What stays of the 13 bits after the first pass, and what the second one leaves.
const FIRST_SHIFT: u32 = 8;
const LAST_BITS: u32 = 18;

/// Symbols of a Huffman table, and one more that keeps the code of all ones free.
const SYMBOLS: usize = 256;
const MOST_BITS: usize = 16;

/// The order in which a block's waves are sent, as places in it.
fn zigzag() -> [usize; 64] {
    let mut order = [0; 64];
    let mut k = 0;
    for sum in 0..15usize {
        for step in 0..=sum {
            let (row, column) = if sum % 2 == 0 { (sum - step, step) } else { (step, sum - step) };
            if row < 8 && column < 8 {
                order[k] = 8 * row + column;
                k += 1;
            }
        }
    }
    order
}

/// The factor of each pixel in each wave of eight pixels.
fn waves() -> [[i32; 8]; 8] {
    let mut out = [[0; 8]; 8];
    for (wave, row) in out.iter_mut().enumerate() {
        for (x, value) in row.iter_mut().enumerate() {
            // The angle in 32nds of a turn. The cosine is the same on both sides of a half turn.
            let angle = (2 * x + 1) * wave % 32;
            let angle = angle.min(32 - angle);
            let size = |k: usize| if k == 8 { 0 } else { COSINES[k] };
            *value = if angle <= 8 { size(angle) } else { -size(16 - angle) };
        }
    }
    out
}

struct Plane<'a> {
    pixels: &'a [u8],
    width: usize,
    height: usize,
    /// Of its table of steps and its codes.
    kind: usize,
    /// Blocks that it has in each unit, across and down.
    share: usize,
}

/// One block's waves, divided by their steps, in the order in which they are sent.
type Block = [i16; 64];
type V = Simd<i32, 8>;

/// With this many bits, a factor in place of a division is exact for numbers below 4,096 and steps
/// up to 255. A wave is at most 1,024 large.
const FACTOR_BITS: u32 = 20;

struct Encoder {
    waves: [[i32; 8]; 8],
    order: [usize; 64],
    steps: [[i32; 64]; 2],
}

/// The same, as the kernel needs it: what each of eight pixels adds to all waves, and half of each
/// step and the factor that divides by it.
struct Kernel {
    parts: [V; 8],
    halves: [[V; 8]; 2],
    factors: [[V; 8]; 2],
}

impl Encoder {
    fn kernel(&self) -> Kernel {
        let part = |x: usize| V::from_array(std::array::from_fn(|wave| self.waves[wave][x]));
        let rows = |of: &dyn Fn(i32) -> i32| {
            let row = |kind: usize, y: usize| {
                V::from_array(std::array::from_fn(|x| of(self.steps[kind][8 * y + x])))
            };
            [std::array::from_fn(|y| row(0, y)), std::array::from_fn(|y| row(1, y))]
        };
        Kernel {
            parts: std::array::from_fn(part),
            halves: rows(&|step| step << (LAST_BITS - 1)),
            factors: rows(&|step| ((1 << FACTOR_BITS) + step - 1) / step),
        }
    }

    fn block(&self, kernel: &Kernel, plane: &Plane, across: usize, down: usize) -> Block {
        let mut rows = [V::splat(0); 8];
        for (y, row) in rows.iter_mut().enumerate() {
            // Past its end a picture goes on as it ends.
            let start = (8 * down + y).min(plane.height - 1) * plane.width;
            let left = start + 8 * across;
            let mut pixels = [0u8; 8];
            if 8 * across + 8 <= plane.width {
                pixels.copy_from_slice(&plane.pixels[left..left + 8]);
            } else {
                for (x, pixel) in pixels.iter_mut().enumerate() {
                    *pixel = plane.pixels[start + (8 * across + x).min(plane.width - 1)];
                }
            }
            let mut sum = V::splat(1 << (FIRST_SHIFT - 1));
            for (&part, &pixel) in kernel.parts.iter().zip(&pixels) {
                sum += part * V::splat(pixel as i32 - 128);
            }
            *row = sum >> V::splat(FIRST_SHIFT as i32);
        }
        let mut all = [0i32; 64];
        let (halves, factors) = (&kernel.halves[plane.kind], &kernel.factors[plane.kind]);
        for (y, out) in all.chunks_exact_mut(8).enumerate() {
            let mut sum = V::splat(0);
            for (&row, &factor) in rows.iter().zip(&self.waves[y]) {
                sum += row * V::splat(factor);
            }
            // The sign is all ones or zeros, which turns a number into its opposite or not.
            let sign = sum >> V::splat(31);
            let size = ((sum ^ sign) - sign + halves[y]) >> V::splat(LAST_BITS as i32);
            let size = (size * factors[y]) >> V::splat(FACTOR_BITS as i32);
            out.copy_from_slice(&((size ^ sign) - sign).to_array());
        }
        std::array::from_fn(|k| all[self.order[k]] as i16)
    }
}

/// How many bits a number takes.
fn size_of(value: i32) -> u32 {
    32 - value.unsigned_abs().leading_zeros()
}

/// Calls `put` with each symbol of a block, the bits after it and how many these are. The first
/// symbol is for the mean, as its difference from the last one.
fn symbols(block: &Block, last: i16, put: &mut impl FnMut(bool, u8, u32, u32)) {
    // Numbers below 0 are sent as one less, without their sign.
    let bits = |value: i32, size: u32| (value - (value < 0) as i32) as u32 & ((1u32 << size) - 1);
    let mean = block[0] as i32 - last as i32;
    put(true, size_of(mean) as u8, bits(mean, size_of(mean)), size_of(mean));
    let mut zeros = 0;
    for value in block[1..].iter().map(|&value| value as i32) {
        if value == 0 {
            zeros += 1;
            continue;
        }
        while zeros > 15 {
            put(false, 0xf0, 0, 0);
            zeros -= 16;
        }
        let size = size_of(value);
        put(false, (zeros << 4) as u8 | size as u8, bits(value, size), size);
        zeros = 0;
    }
    if zeros > 0 {
        put(false, 0, 0, 0);
    }
}

/// A Huffman table: how many codes each length has, the symbols from short to long codes, and the
/// code and the length of each symbol.
struct Codes {
    counts: [u8; MOST_BITS],
    symbols: Vec<u8>,
    codes: Vec<(u32, u32)>,
}

impl Codes {
    fn new(counts: &[u32]) -> Codes {
        // The last symbol is the rarest, so it gets the last of the longest codes, which is all ones
        // and may not be used.
        let mut counts: Vec<u32> = counts.iter().map(|&count| 2 * count).collect();
        counts.push(1);
        let lengths = code_lengths(&counts, MOST_BITS);
        let mut codes =
            Codes { counts: [0; MOST_BITS], symbols: Vec::new(), codes: vec![(0, 0); SYMBOLS] };
        let mut next = 0u32;
        for length in 1..=MOST_BITS {
            next <<= 1;
            for (symbol, &own) in lengths[..SYMBOLS].iter().enumerate() {
                if own as usize == length {
                    codes.counts[length - 1] += 1;
                    codes.symbols.push(symbol as u8);
                    codes.codes[symbol] = (next, length as u32);
                    next += 1;
                }
            }
        }
        codes
    }
}

#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    bits: u64,
    count: u32,
}

impl Bits {
    fn put(&mut self, value: u32, count: u32) {
        self.bits = self.bits << count | value as u64;
        self.count += count;
        while self.count >= 8 {
            self.count -= 8;
            let byte = (self.bits >> self.count) as u8;
            self.bytes.push(byte);
            if byte == 0xff {
                self.bytes.push(0); // Else it would start a new part of the file.
            }
        }
    }
}

fn part(out: &mut Vec<u8>, mark: u8, content: &[u8]) {
    out.extend([0xff, mark]);
    out.extend((content.len() as u16 + 2).to_be_bytes());
    out.extend(content);
}

/// The picture as a file. `quality` is from 1 to 100, or `None` comes back if it can't be one.
pub fn write(picture: &Picture, quality: i32) -> Option<Vec<u8>> {
    let (w, h) = (picture.width, picture.height);
    let half = (w.div_ceil(2), h.div_ceil(2));
    let fits = |plane: &Vec<u8>| plane.len() == half.0 * half.1;
    let is_right = picture.grey.len() == w * h
        && picture.colors.as_ref().is_none_or(|colors| colors.iter().all(fits));
    if w == 0 || h == 0 || w > 0xffff || h > 0xffff || !is_right {
        return None;
    }
    let share = if picture.colors.is_some() { 2 } else { 1 };
    let mut planes = vec![Plane { pixels: &picture.grey, width: w, height: h, kind: 0, share }];
    for pixels in picture.colors.iter().flatten() {
        planes.push(Plane { pixels, width: half.0, height: half.1, kind: 1, share: 1 });
    }
    let quality = quality.clamp(1, 100);
    let scale = if quality < 50 { 5000 / quality } else { 200 - 2 * quality };
    let mut encoder = Encoder { waves: waves(), order: zigzag(), steps: [[0; 64]; 2] };
    for (steps, usual) in encoder.steps.iter_mut().zip(&STEPS) {
        for (step, &usual) in steps.iter_mut().zip(usual) {
            *step = ((usual as i32 * scale + 50) / 100).clamp(1, 255);
        }
    }

    let kernel = encoder.kernel();
    // Blocks in the order in which they are sent, with the plane of each.
    let mut blocks: Vec<(usize, Block)> = Vec::new();
    for down in 0..h.div_ceil(8 * share) {
        for across in 0..w.div_ceil(8 * share) {
            for (p, plane) in planes.iter().enumerate() {
                for k in 0..plane.share * plane.share {
                    let x = across * plane.share + k % plane.share;
                    let y = down * plane.share + k / plane.share;
                    blocks.push((p, encoder.block(&kernel, plane, x, y)));
                }
            }
        }
    }
    let kinds = if share == 2 { 2 } else { 1 };
    let mut counts = vec![[vec![0u32; SYMBOLS], vec![0u32; SYMBOLS]]; kinds];
    let mut last = [0; 3];
    for (p, block) in &blocks {
        let own = &mut counts[planes[*p].kind];
        symbols(block, last[*p], &mut |is_mean, symbol, _, _| {
            own[!is_mean as usize][symbol as usize] += 1;
        });
        last[*p] = block[0];
    }
    let codes: Vec<[Codes; 2]> =
        counts.iter().map(|[means, waves]| [Codes::new(means), Codes::new(waves)]).collect();

    let mut out = vec![0xff, 0xd8];
    part(&mut out, 0xe0, b"JFIF\0\x01\x01\x01\0\xc8\0\xc8\0\0");
    for (kind, steps) in encoder.steps.iter().enumerate().take(kinds) {
        let mut content = vec![kind as u8];
        content.extend(encoder.order.iter().map(|&place| steps[place] as u8));
        part(&mut out, 0xdb, &content);
    }
    let mut frame = vec![8];
    frame.extend((h as u16).to_be_bytes());
    frame.extend((w as u16).to_be_bytes());
    let mut scan = vec![planes.len() as u8];
    frame.push(planes.len() as u8);
    for (p, plane) in planes.iter().enumerate() {
        let (name, kind) = (p as u8 + 1, plane.kind as u8);
        frame.extend([name, (plane.share as u8) << 4 | plane.share as u8, kind]);
        scan.extend([name, kind << 4 | kind]);
    }
    part(&mut out, 0xc0, &frame);
    for (kind, pair) in codes.iter().enumerate() {
        for (class, codes) in pair.iter().enumerate() {
            let mut content = vec![(class << 4 | kind) as u8];
            content.extend(codes.counts);
            content.extend(&codes.symbols);
            part(&mut out, 0xc4, &content);
        }
    }
    scan.extend([0, 63, 0]);
    part(&mut out, 0xda, &scan);
    let mut bits = Bits { bytes: out, ..Bits::default() };
    let mut last = [0; 3];
    for (p, block) in &blocks {
        let own = &codes[planes[*p].kind];
        symbols(block, last[*p], &mut |is_mean, symbol, more, count| {
            let (code, length) = own[!is_mean as usize].codes[symbol as usize];
            bits.put(code, length);
            bits.put(more, count);
        });
        last[*p] = block[0];
    }
    bits.put(0x7f, 7);
    let mut out = bits.bytes;
    out.extend([0xff, 0xd9]);
    Some(out)
}
