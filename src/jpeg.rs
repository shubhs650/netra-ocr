// SPDX-License-Identifier: Apache-2.0

//! Turns a scan's JPEG file into a grey page of the size that is asked for.
//!
//! PDFium can do this too, but it also decodes the colors, makes red, green and blue of them,
//! scales those, and only then makes grey. The grey image is in the file as it is, as the first of
//! the three components. So this skips the others, and scales with vectors.
//!
//! It reads what scanners write: 8 bits, Huffman codes, and all components in one scan. The page
//! source looks for the same things before it sends a file (`page-source/scans.py`). A file may be
//! damaged all the same. Then the rest of the part that is damaged is flat, as with other decoders.
//!
//! Vectors hold 8 pixels of one column until the page has its width, and 8 of one row after that.

use crate::tensor::{LANES, V, blocks, zero};
use std::simd::cmp::SimdPartialEq;
use std::simd::num::SimdFloat;
use std::simd::{Simd, StdFloat, ToBytes, u8x32, u32x8};

const MOST_SIDE: usize = 20_000;
const MOST_PIXELS: usize = 200_000_000;

/// Where each coefficient of a block belongs: 8 times its row, and its column.
#[rustfmt::skip]
const PLACES: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Half the cosine of k/16 of a half turn.
const COSINES: [f32; 8] = [
    0.5,
    0.490_392_64,
    0.461_939_77,
    0.415_734_8,
    0.353_553_39,
    0.277_785_12,
    0.191_341_72,
    0.097_545_161,
];

// --- The file's header ---

#[derive(Clone, Copy, Default)]
struct Component {
    id: u8,
    across: usize,
    down: usize,
    quant: usize,
    dc: usize,
    ac: usize,
}

struct Header {
    width: usize,
    height: usize,
    components: Vec<Component>,
    /// The components in the order of the scan.
    order: Vec<usize>,
    quants: [[f32; 64]; 4],
    /// Four for the first coefficients, and four for the others.
    codes: Vec<Option<Huffman>>,
    /// Blocks of components between two restarts, or 0.
    restart: usize,
    /// Where the scan's data begin.
    data: usize,
}

fn pair(bytes: &[u8], at: usize) -> usize {
    (bytes[at] as usize) << 8 | bytes[at + 1] as usize
}

fn parse(file: &[u8]) -> Result<Header, &'static str> {
    const CUT: &str = "the image is cut off";
    const UNKNOWN: &str = "the image is of an unknown kind";
    if file.len() < 4 || file[..2] != [0xFF, 0xD8] {
        return Err("the image isn't a JPEG file");
    }
    let mut header = Header {
        width: 0,
        height: 0,
        components: Vec::new(),
        order: Vec::new(),
        quants: [[0.0; 64]; 4],
        codes: (0..8).map(|_| None).collect(),
        restart: 0,
        data: 0,
    };
    let mut has_quant = [false; 4];
    let mut at = 2;
    loop {
        if at + 4 > file.len() {
            return Err(CUT);
        }
        if file[at] != 0xFF {
            return Err(UNKNOWN);
        }
        let mark = file[at + 1];
        if mark == 0xFF {
            at += 1;
            continue;
        }
        let len = pair(file, at + 2);
        let end = at + 2 + len;
        if len < 2 || end > file.len() {
            return Err(CUT);
        }
        let part = &file[at + 4..end];
        match mark {
            0xDB => read_quants(part, &mut header.quants, &mut has_quant)?,
            0xC4 => read_codes(part, &mut header.codes)?,
            0xC0 | 0xC1 => {
                if part.len() < 6 || !header.components.is_empty() {
                    return Err(UNKNOWN);
                }
                let count = part[5] as usize;
                if part[0] != 8 || !(count == 1 || count == 3) || part.len() != 6 + 3 * count {
                    return Err(UNKNOWN);
                }
                (header.height, header.width) = (pair(part, 1), pair(part, 3));
                for c in part[6..].chunks_exact(3) {
                    let (across, down) = ((c[1] >> 4) as usize, (c[1] & 15) as usize);
                    if !(1..=2).contains(&across) || !(1..=2).contains(&down) || c[2] > 3 {
                        return Err(UNKNOWN);
                    }
                    let quant = c[2] as usize;
                    header.components.push(Component {
                        id: c[0],
                        across,
                        down,
                        quant,
                        dc: 0,
                        ac: 0,
                    });
                }
            }
            0xDD => {
                if part.len() != 2 {
                    return Err(UNKNOWN);
                }
                header.restart = pair(part, 0);
            }
            0xDA => {
                let count = header.components.len();
                if count == 0 || part.len() != 4 + 2 * count || part[0] as usize != count {
                    return Err(UNKNOWN);
                }
                for c in part[1..1 + 2 * count].chunks_exact(2) {
                    let found = header.components.iter().position(|known| known.id == c[0]);
                    let Some(i) = found.filter(|i| !header.order.contains(i)) else {
                        return Err(UNKNOWN);
                    };
                    let (dc, ac) = ((c[1] >> 4) as usize, (c[1] & 15) as usize);
                    if dc > 3
                        || ac > 3
                        || header.codes[dc].is_none()
                        || header.codes[4 + ac].is_none()
                    {
                        return Err(UNKNOWN);
                    }
                    (header.components[i].dc, header.components[i].ac) = (dc, 4 + ac);
                    header.order.push(i);
                }
                if part[1 + 2 * count..] != [0, 63, 0] {
                    return Err(UNKNOWN);
                }
                header.data = end;
                break;
            }
            // What belongs to other ways to compress, and marks that can't be here.
            0xC2..=0xCF | 0xD0..=0xD9 | 0xDC | 0xDE | 0xDF | 0x00..=0xBF => return Err(UNKNOWN),
            _ => {}
        }
        at = end;
    }
    let (width, height) = (header.width, header.height);
    if width == 0 || height == 0 || width.max(height) > MOST_SIDE || width * height > MOST_PIXELS {
        return Err("the image has a size that isn't possible");
    }
    if header.components.len() == 1 {
        // A single component has one block at a time, whatever the file says.
        (header.components[0].across, header.components[0].down) = (1, 1);
    }
    let first = header.components[0];
    let is_largest =
        header.components.iter().all(|c| c.across <= first.across && c.down <= first.down);
    if !is_largest || !has_quant[first.quant] {
        return Err(UNKNOWN);
    }
    Ok(header)
}

fn read_quants(
    mut part: &[u8],
    quants: &mut [[f32; 64]; 4],
    has_quant: &mut [bool; 4],
) -> Result<(), &'static str> {
    while !part.is_empty() {
        let (is_wide, which) = (part[0] >> 4, (part[0] & 15) as usize);
        let size = if is_wide == 1 { 128 } else { 64 };
        if is_wide > 1 || which > 3 || part.len() < 1 + size {
            return Err("the image's quantization is damaged");
        }
        for (k, quant) in quants[which].iter_mut().enumerate() {
            let value = if is_wide == 1 { pair(part, 1 + 2 * k) } else { part[1 + k] as usize };
            *quant = value as f32;
        }
        has_quant[which] = true;
        part = &part[1 + size..];
    }
    Ok(())
}

fn read_codes(mut part: &[u8], codes: &mut [Option<Huffman>]) -> Result<(), &'static str> {
    const DAMAGED: &str = "the image's codes are damaged";
    while !part.is_empty() {
        let (kind, which) = ((part[0] >> 4) as usize, (part[0] & 15) as usize);
        if kind > 1 || which > 3 || part.len() < 17 {
            return Err(DAMAGED);
        }
        let mut total = 0;
        for &count in &part[1..17] {
            total += count as usize;
        }
        if total > 256 || part.len() < 17 + total {
            return Err(DAMAGED);
        }
        let Some(made) = Huffman::new(&part[1..17], &part[17..17 + total], kind == 0) else {
            return Err(DAMAGED);
        };
        codes[4 * kind + which] = Some(made);
        part = &part[17 + total..];
    }
    Ok(())
}

// --- Codes ---

/// Codes up to this length are looked up at once, with the number after them if it fits too.
const LOOK: usize = 10;

/// What the next bits mean, in one number: how many bits they are (6 bits), whether the number has
/// still to be read (1 bit), how far to go on in the block (from bit 8), and the number (from bit
/// 16), or its length if it has still to be read.
type Entry = u32;
const HAS_MORE: Entry = 1 << 6;
/// Goes on past the end of any block.
const TO_END: Entry = 64 << 8;

struct Huffman {
    /// By the next `LOOK` bits. 0 is for longer codes, and for bits that aren't a code.
    fast: Vec<Entry>,
    /// The first 16 bits that are too high for a code of this length.
    ends: [u32; 17],
    /// From a code to its place in `entries`.
    offsets: [i32; 17],
    /// For each code, without the length of the code.
    entries: Vec<Entry>,
}

impl Huffman {
    /// `counts` says how many codes there are of each length. `is_first` is for the first
    /// coefficient of each block, whose symbols are only a length.
    fn new(counts: &[u8], symbols: &[u8], is_first: bool) -> Option<Huffman> {
        let entry = |symbol: u8| {
            let (run, size) = ((symbol >> 4) as u32, (symbol & 15) as u32);
            match (is_first, run, size) {
                (true, _, 0) => 0,
                (true, _, _) => HAS_MORE | size << 16,
                (false, 15, 0) => 16 << 8,
                (false, _, 0) => TO_END,
                (false, _, _) => HAS_MORE | (run + 1) << 8 | size << 16,
            }
        };
        let mut made = Huffman {
            fast: vec![0; 1 << LOOK],
            ends: [0; 17],
            offsets: [0; 17],
            entries: symbols.iter().map(|&symbol| entry(symbol)).collect(),
        };
        let (mut code, mut place) = (0usize, 0usize);
        for len in 1..=16 {
            made.offsets[len] = place as i32 - code as i32;
            for _ in 0..counts[len - 1] {
                if code >= 1 << len {
                    return None;
                }
                if len <= LOOK {
                    let spare = LOOK - len;
                    let from = code << spare;
                    let entry = made.entries[place];
                    for (after, to) in made.fast[from..from + (1 << spare)].iter_mut().enumerate() {
                        *to = with_number(entry, len, after, spare);
                    }
                }
                code += 1;
                place += 1;
            }
            made.ends[len] = (code << (16 - len)) as u32;
            code <<= 1;
        }
        Some(made)
    }

    /// What the next bits mean if `fast` has only a part of it, or nothing, as `entry` says. It is
    /// `TO_END` without any bits if they mean nothing.
    #[inline(never)]
    fn long(&self, bits: u64, entry: Entry) -> Entry {
        let mut entry = entry;
        if entry == 0 {
            let next = (bits >> 48) as u32;
            let Some(len) = (LOOK + 1..=16).find(|&len| next < self.ends[len]) else {
                return TO_END;
            };
            let place = (next >> (16 - len)) as i32 + self.offsets[len];
            let Some(found) = self.entries.get(place as usize) else {
                return TO_END;
            };
            entry = found | len as u32;
        }
        if entry & HAS_MORE == 0 {
            return entry;
        }
        let (len, size) = (entry & 63, entry >> 16);
        let number = signed((bits << len >> (64 - size)) as u32, size);
        (entry & 0xFF00) | (len + size) | (number as u32) << 16
    }
}

/// Adds a code's length to its entry, and its number too if that is in the `spare` bits after it.
fn with_number(entry: Entry, len: usize, after: usize, spare: usize) -> Entry {
    let size = (entry >> 16) as usize;
    if entry & HAS_MORE == 0 || size > spare {
        return entry | len as u32;
    }
    let number = signed((after >> (spare - size)) as u32, size as u32);
    (entry & 0xFF00) | (len + size) as u32 | (number as u32) << 16
}

/// The number that `size` bits stand for. Those that begin with 0 are negative.
#[inline(always)]
fn signed(bits: u32, size: u32) -> i32 {
    let is_negative = bits >> (size - 1) == 0;
    bits as i32 - if is_negative { (1 << size) - 1 } else { 0 }
}

/// The bits of one part of the scan. The functions that read many of them work on a copy, since
/// only a local that nothing refers to stays in registers.
#[derive(Clone, Copy)]
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    /// Where the part ends. 8 zeros follow.
    end: usize,
    /// The next bits, from the highest on, and how many of them are there.
    bits: u64,
    count: u32,
    is_damaged: bool,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8], (start, end): (usize, usize)) -> Bits<'a> {
        Bits { data, at: start, end, bits: 0, count: 0, is_damaged: false }
    }

    /// How far to go on in the block, and the number that is there.
    #[inline(always)]
    fn next(&mut self, codes: &Huffman) -> (usize, i32) {
        // No code with its number has more than 31 bits.
        if self.count < 31 {
            let from = self.at.min(self.end);
            let word = u64::from_be_bytes(*self.data[from..].first_chunk().unwrap());
            self.bits |= word >> self.count;
            self.at += ((63 - self.count) >> 3) as usize;
            self.count |= 56;
        }

        let mut entry = codes.fast[(self.bits >> (64 - LOOK)) as usize];
        if entry == 0 || entry & HAS_MORE != 0 {
            entry = codes.long(self.bits, entry);
            self.is_damaged |= entry == TO_END;
        }
        self.bits <<= entry & 63;
        self.count -= entry & 63;
        ((entry >> 8 & 127) as usize, entry as i32 >> 16)
    }

    /// Whether the data went on past their end, or had bits that mean nothing.
    fn is_bad(&self) -> bool {
        self.is_damaged || self.at * 8 > self.end * 8 + self.count as usize
    }
}

/// Copies a scan's data without the zero after each byte of 255. Restarts divide them into parts,
/// whose starts and ends go to `parts`, and 8 zeros follow each.
fn unstuff(from: &[u8], data: &mut Vec<u8>, parts: &mut Vec<(usize, usize)>) {
    data.clear();
    parts.clear();
    let (mut at, mut start) = (0, 0);
    loop {
        // Most stretches of 32 bytes have no 255.
        while let Some(chunk) = from.get(at..at + 32) {
            let bytes = u8x32::from_slice(chunk);
            if bytes.simd_eq(u8x32::splat(255)).any() {
                break;
            }
            data.extend_from_slice(chunk);
            at += 32;
        }
        let stop = (at + 32).min(from.len());
        while at < stop && from[at] != 255 {
            data.push(from[at]);
            at += 1;
        }
        if at == stop && stop < from.len() {
            continue;
        }
        let next = from.get(at + 1).copied();
        if next == Some(0) {
            data.push(255);
            at += 2;
            continue;
        }
        if next == Some(255) {
            at += 1;
            continue;
        }
        parts.push((start, data.len()));
        data.extend_from_slice(&[0; 8]);
        start = data.len();
        if !matches!(next, Some(0xD0..=0xD7)) {
            return;
        }
        at += 2;
    }
}

// --- Blocks ---

/// What turns the coefficients of a block into pixels.
struct Waves {
    /// For each coefficient, in the file's order, what it adds to the pixels across.
    across: [V; 64],
    /// What each row of coefficients adds to the pixels down.
    down: [V; 8],
    /// The grey of a block without any other coefficient, for a first one of 1.
    flat: f32,
}

impl Waves {
    fn new(quant: &[f32; 64]) -> Waves {
        let mut down = [zero(); 8];
        for (u, wave) in down.iter_mut().enumerate() {
            for x in 0..8 {
                // A full turn has 32 steps, and the cosine's other quarters mirror the first.
                let step = (2 * x + 1) * u % 32;
                let step = step.min(32 - step);
                let value = if step <= 8 { cosine(step) } else { -cosine(16 - step) };
                wave.as_mut_array()[x] = if u == 0 { COSINES[4] } else { value };
            }
        }
        let mut across = [zero(); 64];
        for (k, wave) in across.iter_mut().enumerate() {
            *wave = down[PLACES[k] as usize % 8] * V::splat(quant[k]);
        }
        Waves { across, down, flat: quant[0] / 8.0 }
    }
}

fn cosine(step: usize) -> f32 {
    COSINES.get(step).copied().unwrap_or(0.0)
}

/// Reads a block of the grey component. `level` is the first coefficient of the block before it.
/// Gives 8 vectors with one column of pixels each.
#[inline(never)]
fn read_block(
    bits: &mut Bits,
    codes: (&Huffman, &Huffman),
    waves: &Waves,
    level: &mut i32,
    out: &mut [V; 8],
) {
    let mut local = *bits;
    if !local.is_damaged {
        *level = (*level + local.next(codes.0).1).clamp(-32768, 32767);
    }
    let mut sums = [zero(); 8];
    let mut last = 0;
    let mut k = if local.is_damaged { 64 } else { 0 };
    let is_flat = loop {
        // Damage goes to the end as well.
        let before = k;
        if k < 63 {
            let (step, number) = local.next(codes.1);
            k += step;
            if k < 64 {
                let row = PLACES[k] as usize / 8;
                sums[row] = waves.across[k].mul_add(V::splat(number as f32), sums[row]);
                last = last.max(row);
                continue;
            }
        }
        break before == 0 || before == 64;
    };
    *bits = local;
    let (low, high) = (zero(), V::splat(255.0));
    let grey = *level as f32 * waves.flat + 128.0;
    if is_flat {
        *out = [V::splat(grey).simd_max(low).simd_min(high); 8];
        return;
    }
    let mut columns = [V::splat(grey); 8];
    for row in 0..=last {
        let (wave, sums) = (waves.down[row], sums[row].to_array());
        for x in 0..8 {
            columns[x] = wave.mul_add(V::splat(sums[x]), columns[x]);
        }
    }
    for x in 0..8 {
        out[x] = columns[x].simd_max(low).simd_min(high);
    }
}

/// Reads past a block of a color.
#[inline(never)]
fn skip_block(bits: &mut Bits, codes: (&Huffman, &Huffman)) {
    if bits.is_damaged {
        return;
    }
    let mut local = *bits;
    local.next(codes.0);
    let mut k = 0;
    while k < 63 {
        k += local.next(codes.1).0;
    }
    *bits = local;
}

// --- Scaling ---

/// Which pixels make each pixel of an image that is scaled in one direction.
#[derive(Default)]
struct Taps {
    is_same_size: bool,
    count: usize,
    first: Vec<usize>,
    /// `count` for each pixel.
    weights: Vec<f32>,
}

impl Taps {
    /// A smaller image has the average of the area that each pixel covers. A larger one is
    /// interpolated.
    fn set(&mut self, from: usize, to: usize) {
        self.first.clear();
        self.weights.clear();
        self.is_same_size = from == to;
        let ratio = from as f64 / to as f64;
        let most = if from == to { 1 } else { (ratio.ceil() as usize).max(1) + 1 };
        self.count = most.min(from);
        for o in 0..to {
            let (start, end) = if ratio >= 1.0 {
                (o as f64 * ratio, (o + 1) as f64 * ratio)
            } else {
                let center = (o as f64 + 0.5) * ratio;
                (center - 0.5, center + 0.5)
            };
            let first = (start.max(0.0) as usize).min(from - self.count);
            self.first.push(first);
            for k in 0..self.count {
                // Beyond the edge the image goes on with its last pixel.
                let left = if first + k == 0 { start } else { (first + k) as f64 };
                let right = if first + k + 1 == from { end } else { (first + k + 1) as f64 };
                let part = right.min(end) - left.max(start);
                self.weights.push((part.max(0.0) / (end - start)) as f32);
            }
        }
    }
}

/// Scales columns to the page's width: each output is a mix of `N` or, if that is 0, any number.
#[inline(never)]
fn scale_across<const N: usize>(from: &[V], taps: &Taps, out: &mut [V]) {
    let count = if N == 0 { taps.count } else { N };
    let weights = taps.weights.chunks_exact(count);
    for ((to, &first), weights) in out.iter_mut().zip(&taps.first).zip(weights) {
        let from = &from[first..first + count];
        let mut sum = zero();
        for k in 0..count {
            sum = from[k].mul_add(V::splat(weights[k]), sum);
        }
        *to = sum;
    }
}

/// Mixes rows of the page's width to one row of bytes.
#[inline(never)]
fn scale_down<const N: usize>(rows: &[&[V]], weights: &[f32], out: &mut [u8]) {
    let count = if N == 0 { rows.len() } else { N };
    let (rows, weights) = (&rows[..count], &weights[..count]);
    let mix = |at: usize| {
        let mut sum = zero();
        for k in 0..count {
            sum = rows[k][at].mul_add(V::splat(weights[k]), sum);
        }
        sum
    };
    let mut at = 0;
    let (chunks, rest) = out.as_chunks_mut::<{ 4 * LANES }>();
    for chunk in chunks {
        *chunk = to_bytes([mix(at), mix(at + 1), mix(at + 2), mix(at + 3)]);
        at += 4;
    }
    for part in rest.chunks_mut(LANES) {
        let bytes = to_bytes([mix(at), zero(), zero(), zero()]);
        part.copy_from_slice(&bytes[..part.len()]);
        at += 1;
    }
}

/// Rounds 32 numbers from 0 to 255.
#[inline(always)]
fn to_bytes(x: [V; 4]) -> [u8; 4 * LANES] {
    // Adding 2^23 rounds, and leaves the number in the float's lowest byte.
    let number = |x: V| -> u32x8 {
        let x = x + V::splat(8_388_608.0);
        Simd::from_array(x.to_array().map(|x| x.to_bits())) & u32x8::splat(255)
    };
    let mixed = number(x[0])
        | number(x[1]) << u32x8::splat(8)
        | number(x[2]) << u32x8::splat(16)
        | number(x[3]) << u32x8::splat(24);
    #[rustfmt::skip]
    let rows = std::simd::simd_swizzle!(mixed.to_le_bytes(), [
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        16, 20, 24, 28, 17, 21, 25, 29, 18, 22, 26, 30, 19, 23, 27, 31,
    ]);
    let halves = u32x8::from_le_bytes(rows);
    std::simd::simd_swizzle!(halves, [0, 4, 1, 5, 2, 6, 3, 7]).to_le_bytes().to_array()
}

/// Swaps the rows and columns of 8 by 8 pixels.
#[inline(always)]
fn turn(x: &[V; 8]) -> [V; 8] {
    let x = x.map(|x| x.to_array());
    std::array::from_fn(|r| V::from_array(std::array::from_fn(|c| x[c][r])))
}

/// Takes the image's rows, 8 at a time, and makes the page of them.
#[derive(Default)]
struct Scaler {
    width: usize,
    height: usize,
    across: Taps,
    down: Taps,
    /// 8 rows at the page's width, as columns.
    narrow: Vec<V>,
    /// The last rows at the page's width. There is room for `kept` of them: as many as one row of
    /// the page needs, and 8 new ones.
    rows: Vec<V>,
    kept: usize,
    /// Rows of the image that were there, and rows of the page that are done.
    have: usize,
    done: usize,
}

impl Scaler {
    fn start(&mut self, from: (usize, usize), (width, height): (usize, usize)) {
        (self.width, self.height) = (width, height);
        self.across.set(from.0, width);
        self.down.set(from.1, height);
        self.kept = (self.down.count + 8).next_multiple_of(8);
        self.narrow.resize(blocks(width) * LANES, zero());
        self.rows.resize(self.kept * blocks(width), zero());
        (self.have, self.done) = (0, 0);
    }

    /// Takes 8 rows, as columns, of which the first `count` are in the image.
    fn add(&mut self, columns: &[V], count: usize, out: &mut [u8]) {
        let narrow = &mut self.narrow[..self.width];
        match self.across.count {
            _ if self.across.is_same_size => narrow.copy_from_slice(&columns[..self.width]),
            2 => scale_across::<2>(columns, &self.across, narrow),
            3 => scale_across::<3>(columns, &self.across, narrow),
            4 => scale_across::<4>(columns, &self.across, narrow),
            _ => scale_across::<0>(columns, &self.across, narrow),
        }
        let stride = blocks(self.width);
        // `kept` is a multiple of 8, so the 8 rows are next to each other.
        let at = self.have % self.kept * stride;
        let rows = &mut self.rows[at..at + 8 * stride];
        for (b, columns) in self.narrow.as_chunks().0.iter().enumerate() {
            for (r, row) in turn(columns).into_iter().enumerate() {
                rows[r * stride + b] = row;
            }
        }
        self.have += count;
        self.finish(out);
    }

    /// Makes the rows of the page for which everything is there.
    fn finish(&mut self, out: &mut [u8]) {
        let (stride, count) = (blocks(self.width), self.down.count);
        while self.done < self.height && self.down.first[self.done] + count <= self.have {
            let y = self.done;
            let first = self.down.first[y];
            let weights = &self.down.weights[y * count..][..count];
            let row = |k: usize| &self.rows[(first + k) % self.kept * stride..][..stride];
            let out = &mut out[y * self.width..][..self.width];
            match count {
                1 => scale_down::<1>(&[row(0)], weights, out),
                2 => scale_down::<2>(&[row(0), row(1)], weights, out),
                3 => scale_down::<3>(&[row(0), row(1), row(2)], weights, out),
                4 => scale_down::<4>(&[row(0), row(1), row(2), row(3)], weights, out),
                _ => {
                    let rows: Vec<&[V]> = (0..count).map(row).collect();
                    scale_down::<0>(&rows, weights, out);
                }
            }
            self.done += 1;
        }
    }
}

// --- The whole image ---

/// Decodes images one after the other, and keeps its memory for the next.
#[derive(Default)]
pub struct Decoder {
    data: Vec<u8>,
    parts: Vec<(usize, usize)>,
    /// One or two rows of blocks at the image's size, as columns.
    wide: [Vec<V>; 2],
    scaler: Scaler,
}

impl Decoder {
    pub fn new() -> Decoder {
        Decoder::default()
    }

    /// Fills `out` with a grey page of `width` by `height` pixels.
    pub fn decode(
        &mut self,
        file: &[u8],
        (width, height): (usize, usize),
        out: &mut Vec<u8>,
    ) -> Result<(), &'static str> {
        let header = parse(file)?;
        if width == 0 || height == 0 || width.max(height) > MOST_SIDE {
            return Err("the page has a size that isn't possible");
        }
        out.resize(width * height, 0);
        unstuff(&file[header.data..], &mut self.data, &mut self.parts);
        self.scaler.start((header.width, header.height), (width, height));

        let mut codes = Vec::new();
        for &i in &header.order {
            let c = header.components[i];
            let (Some(dc), Some(ac)) = (&header.codes[c.dc], &header.codes[c.ac]) else {
                return Err("the image has no codes");
            };
            codes.push((i == 0, c.across * c.down, (dc, ac)));
        }
        let grey = header.components[0];
        let waves = Waves::new(&header.quants[grey.quant]);
        let columns = header.width.div_ceil(8 * grey.across);
        let lines = header.height.div_ceil(8 * grey.down);
        for wide in &mut self.wide {
            wide.resize(columns * grey.across * 8, zero());
        }

        // Without restarts, all is one part.
        let restart = if header.restart == 0 { columns * lines } else { header.restart };
        let mut parts = self.parts.iter().copied();
        let mut bits = Bits::new(&self.data, (0, 0));
        let (mut left, mut level) = (0, 0);
        for line in 0..lines {
            for column in 0..columns {
                if left == 0 {
                    left = restart;
                    level = 0;
                    let part = parts.next();
                    bits = Bits::new(&self.data, part.unwrap_or((0, 0)));
                    bits.is_damaged = part.is_none();
                }
                left -= 1;
                for &(is_grey, count, codes) in &codes {
                    if !is_grey {
                        for _ in 0..count {
                            skip_block(&mut bits, codes);
                        }
                        continue;
                    }
                    for wide in &mut self.wide[..grey.down] {
                        let wide = &mut wide[column * grey.across * 8..][..grey.across * 8];
                        for out in wide.as_chunks_mut().0 {
                            read_block(&mut bits, codes, &waves, &mut level, out);
                        }
                    }
                }
                bits.is_damaged = bits.is_bad();
            }
            for (i, wide) in self.wide[..grey.down].iter().enumerate() {
                let row = 8 * (line * grey.down + i);
                if row < header.height {
                    self.scaler.add(wide, 8.min(header.height - row), out);
                }
            }
        }
        Ok(())
    }
}
