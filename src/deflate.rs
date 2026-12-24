// SPDX-License-Identifier: Apache-2.0

//! The compression of PDF and Word files: DEFLATE (RFC 1951) and its zlib wrapper (RFC 1950).

/// How far back a repeat can be, and how long.
const WINDOW: usize = 32 * 1024;
const LONGEST: usize = 258;
const SHORTEST: usize = 3;
/// Earlier places with the same three bytes that the search for a repeat looks at.
const TRIES: usize = 48;
/// Symbols in one block of the output.
const BLOCK: usize = 32 * 1024;

const LENGTHS: usize = 286;
const DISTANCES: usize = 30;
const END: usize = 256;
/// The first length of each code from 257 on, and how many bits follow it.
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_BITS: [u8; 29] =
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049,
    3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_BITS: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
];
/// In which order the lengths of the codes for code lengths are sent.
const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// --- Reading ---

struct BitReader<'a> {
    bytes: &'a [u8],
    at: usize,
    bits: u64,
    count: u32,
}

impl BitReader<'_> {
    /// Makes sure that there are at least 32 bits, with zeros after the end.
    fn fill(&mut self) {
        while self.count <= 56 {
            if let Some(&byte) = self.bytes.get(self.at) {
                self.bits |= (byte as u64) << self.count;
            }
            self.at += 1;
            self.count += 8;
        }
    }

    fn take(&mut self, count: u32) -> usize {
        self.fill();
        let value = self.bits & ((1u64 << count) - 1);
        self.bits >>= count;
        self.count -= count;
        value as usize
    }

    /// Whether bits were taken that the input doesn't have.
    fn is_over(&self) -> bool {
        self.at.saturating_sub(self.count as usize / 8) > self.bytes.len()
    }
}

/// Codes in the order of their lengths, so that decoding goes bit by bit.
struct Codes {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Codes {
    fn new(lengths: &[u8]) -> Codes {
        let mut counts = [0u16; 16];
        for &length in lengths {
            counts[length as usize] += 1;
        }
        counts[0] = 0;
        let mut symbols = Vec::new();
        for length in 1..16u8 {
            for (symbol, &own) in lengths.iter().enumerate() {
                if own == length {
                    symbols.push(symbol as u16);
                }
            }
        }
        Codes { counts, symbols }
    }

    fn next(&self, input: &mut BitReader) -> Option<usize> {
        input.fill();
        let (mut code, mut first, mut index) = (0usize, 0usize, 0usize);
        for length in 1..16usize {
            code |= (input.bits & 1) as usize;
            input.bits >>= 1;
            input.count -= 1;
            let count = self.counts[length] as usize;
            if code < first + count {
                return Some(self.symbols[index + code - first] as usize);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        None
    }
}

/// What a zlib stream holds. If it is damaged or longer than `most`, that is the part before.
pub fn unzlib(input: &[u8], most: usize) -> Vec<u8> {
    // Some writers leave the header out.
    let has_header = input.len() >= 2
        && input[0] & 15 == 8
        && (input[0] as usize * 256 + input[1] as usize) % 31 == 0;
    inflate(if has_header { &input[2..] } else { input }, most)
}

pub fn inflate(input: &[u8], most: usize) -> Vec<u8> {
    let mut input = BitReader { bytes: input, at: 0, bits: 0, count: 0 };
    let mut out = Vec::new();
    loop {
        let is_last = input.take(1) == 1;
        let is_whole = match input.take(2) {
            0 => stored(&mut input, &mut out, most),
            1 => {
                let mut lengths = [8u8; 288];
                lengths[144..256].fill(9);
                lengths[256..280].fill(7);
                block(&mut input, &mut out, most, &Codes::new(&lengths), &Codes::new(&[5; 30]))
            }
            2 => match codes(&mut input) {
                Some((lengths, distances)) => {
                    block(&mut input, &mut out, most, &lengths, &distances)
                }
                None => None,
            },
            _ => None,
        };
        if is_last || is_whole.is_none() || input.is_over() {
            return out;
        }
    }
}

fn stored(input: &mut BitReader, out: &mut Vec<u8>, most: usize) -> Option<()> {
    let rest = input.count % 8;
    input.take(rest);
    let (len, check) = (input.take(16), input.take(16));
    if len ^ check != 0xFFFF {
        return None;
    }
    let start = input.at - input.count as usize / 8;
    let part = input.bytes.get(start..start + len)?;
    if out.len() + len > most {
        return None;
    }
    out.extend_from_slice(part);
    (input.at, input.bits, input.count) = (start + len, 0, 0);
    Some(())
}

/// The codes of a block that brings its own.
fn codes(input: &mut BitReader) -> Option<(Codes, Codes)> {
    let (lengths, distances) = (input.take(5) + 257, input.take(5) + 1);
    let count = input.take(4) + 4;
    let mut own = [0u8; 19];
    for &symbol in &ORDER[..count] {
        own[symbol] = input.take(3) as u8;
    }
    let own = Codes::new(&own);
    let mut all: Vec<u8> = Vec::new();
    while all.len() < lengths + distances {
        let (value, times) = match own.next(input)? {
            16 => (*all.last()?, 3 + input.take(2)),
            17 => (0, 3 + input.take(3)),
            18 => (0, 11 + input.take(7)),
            length => (length as u8, 1),
        };
        all.resize(all.len() + times, value);
    }
    if all.len() > lengths + distances {
        return None;
    }
    Some((Codes::new(&all[..lengths]), Codes::new(&all[lengths..])))
}

fn block(
    input: &mut BitReader,
    out: &mut Vec<u8>,
    most: usize,
    lengths: &Codes,
    distances: &Codes,
) -> Option<()> {
    loop {
        let symbol = lengths.next(input)?;
        if input.is_over() {
            return None;
        }
        if symbol < END {
            if out.len() == most {
                return None;
            }
            out.push(symbol as u8);
            continue;
        }
        if symbol == END {
            return Some(());
        }
        let k = symbol - END - 1;
        let length = *LENGTH_BASE.get(k)? as usize + input.take(LENGTH_BITS[k] as u32);
        let k = distances.next(input)?;
        let distance = *DISTANCE_BASE.get(k)? as usize + input.take(DISTANCE_BITS[k] as u32);
        if distance > out.len() || out.len() + length > most {
            return None;
        }
        let start = out.len() - distance;
        for i in start..start + length {
            out.push(out[i]);
        }
    }
}

// --- Writing ---

#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    bits: u64,
    count: u32,
}

impl BitWriter {
    fn put(&mut self, value: usize, count: u32) {
        self.bits |= (value as u64) << self.count;
        self.count += count;
        while self.count >= 8 {
            self.bytes.push(self.bits as u8);
            self.bits >>= 8;
            self.count -= 8;
        }
    }

    fn end(mut self) -> Vec<u8> {
        if self.count > 0 {
            self.bytes.push(self.bits as u8);
        }
        self.bytes
    }
}

/// A byte, or a repeat of what came `distance` bytes before.
#[derive(Clone, Copy)]
enum Symbol {
    Byte(u8),
    Repeat { length: u16, distance: u16 },
}

/// The input as a zlib stream.
pub fn zlib(input: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x9C];
    out.extend_from_slice(&deflate(input));
    let (mut a, mut b) = (1u32, 0u32);
    for part in input.chunks(5000) {
        for &byte in part {
            a += byte as u32;
            b += a;
        }
        (a, b) = (a % 65521, b % 65521);
    }
    out.extend_from_slice(&(b << 16 | a).to_be_bytes());
    out
}

pub fn deflate(input: &[u8]) -> Vec<u8> {
    let symbols = symbols(input);
    let mut out = BitWriter::default();
    let mut rest = &symbols[..];
    loop {
        let (some, more) = rest.split_at(rest.len().min(BLOCK));
        put_block(&mut out, some, more.is_empty());
        rest = more;
        if rest.is_empty() {
            return out.end();
        }
    }
}

const HASHES: usize = 1 << 15;
const NONE: u32 = u32::MAX;

/// The last places with each hash of three bytes, from the newest to the oldest.
struct Places {
    newest: Vec<u32>,
    older: Vec<u32>,
}

impl Places {
    fn hash(input: &[u8], i: usize) -> usize {
        let key = (input[i] as u32) << 16 | (input[i + 1] as u32) << 8 | input[i + 2] as u32;
        (key.wrapping_mul(0x9E37_79B1) >> 17) as usize
    }

    fn add(&mut self, input: &[u8], i: usize) {
        if i + SHORTEST <= input.len() {
            let hash = Places::hash(input, i);
            self.older[i % WINDOW] = self.newest[hash];
            self.newest[hash] = i as u32;
        }
    }

    /// The longest repeat that starts at `i`: its length and its distance.
    fn longest(&self, input: &[u8], i: usize) -> (usize, usize) {
        let mut best = (0, 0);
        if i + SHORTEST > input.len() {
            return best;
        }
        let here = &input[i..input.len().min(i + LONGEST)];
        let mut place = self.newest[Places::hash(input, i)];
        for _ in 0..TRIES {
            let from = place as usize;
            if place == NONE || i - from >= WINDOW {
                break;
            }
            let there = &input[from..from + here.len()];
            // Only a longer one counts, so its last byte shows most of the others quickly.
            if best.0 == 0 || there[best.0] == here[best.0] {
                let length = here.iter().zip(there).take_while(|(a, b)| a == b).count();
                if length > best.0 {
                    best = (length, i - from);
                    if length == here.len() {
                        break;
                    }
                }
            }
            place = self.older[from % WINDOW];
        }
        best
    }
}

fn symbols(input: &[u8]) -> Vec<Symbol> {
    let mut places = Places { newest: vec![NONE; HASHES], older: vec![NONE; WINDOW] };
    let mut symbols = Vec::new();
    let mut i = 0;
    let mut found = places.longest(input, 0);
    while i < input.len() {
        places.add(input, i);
        let next = places.longest(input, i + 1);
        // A byte on its own is worth it if a longer repeat starts after it.
        if found.0 < SHORTEST || next.0 > found.0 {
            symbols.push(Symbol::Byte(input[i]));
            i += 1;
            found = next;
            continue;
        }
        symbols.push(Symbol::Repeat { length: found.0 as u16, distance: found.1 as u16 });
        for j in i + 1..i + found.0 {
            places.add(input, j);
        }
        i += found.0;
        found = places.longest(input, i);
    }
    symbols
}

/// The number of the last base that is at most `value`.
fn code_of(bases: &[u16], value: u16) -> usize {
    bases.partition_point(|&base| base <= value) - 1
}

fn put_block(out: &mut BitWriter, symbols: &[Symbol], is_last: bool) {
    let (mut lengths, mut distances) = ([0u32; LENGTHS], [0u32; DISTANCES]);
    lengths[END] = 1;
    for symbol in symbols {
        match *symbol {
            Symbol::Byte(byte) => lengths[byte as usize] += 1,
            Symbol::Repeat { length, distance } => {
                lengths[END + 1 + code_of(&LENGTH_BASE, length)] += 1;
                distances[code_of(&DISTANCE_BASE, distance)] += 1;
            }
        }
    }
    let (lengths, distances) = (code_lengths(&lengths, 15), code_lengths(&distances, 15));
    put_codes(out, &lengths, &distances, is_last);
    let (length_codes, distance_codes) = (codes_for(&lengths), codes_for(&distances));
    let put = |out: &mut BitWriter, codes: &[u16], lengths: &[u8], k: usize| {
        out.put(codes[k] as usize, lengths[k] as u32);
    };
    for symbol in symbols {
        match *symbol {
            Symbol::Byte(byte) => put(out, &length_codes, &lengths, byte as usize),
            Symbol::Repeat { length, distance } => {
                let k = code_of(&LENGTH_BASE, length);
                put(out, &length_codes, &lengths, END + 1 + k);
                out.put((length - LENGTH_BASE[k]) as usize, LENGTH_BITS[k] as u32);
                let k = code_of(&DISTANCE_BASE, distance);
                put(out, &distance_codes, &distances, k);
                out.put((distance - DISTANCE_BASE[k]) as usize, DISTANCE_BITS[k] as u32);
            }
        }
    }
    put(out, &length_codes, &lengths, END);
}

/// Writes the start of a block: the lengths of its codes, which are in a code themselves.
fn put_codes(out: &mut BitWriter, lengths: &[u8], distances: &[u8], is_last: bool) {
    let used = |lengths: &[u8], least: usize| {
        lengths.iter().rposition(|&length| length > 0).map_or(least, |last| least.max(last + 1))
    };
    let (many, few) = (used(lengths, 257), used(distances, 1));
    let all: Vec<u8> = lengths[..many].iter().chain(&distances[..few]).copied().collect();
    // Symbols, and the bits after each: 16 repeats a length, 17 and 18 are zeros.
    let mut runs: Vec<(usize, usize, u32)> = Vec::new();
    let mut i = 0;
    while i < all.len() {
        let same = all[i..].iter().take_while(|&&length| length == all[i]).count();
        if all[i] == 0 && same >= 3 {
            let same = same.min(138);
            runs.push(if same < 11 { (17, same - 3, 3) } else { (18, same - 11, 7) });
            i += same;
        } else if i > 0 && all[i] == all[i - 1] && same >= 3 {
            let same = same.min(6);
            runs.push((16, same - 3, 2));
            i += same;
        } else {
            runs.push((all[i] as usize, 0, 0));
            i += 1;
        }
    }
    let mut counts = [0u32; 19];
    for run in &runs {
        counts[run.0] += 1;
    }
    let own = code_lengths(&counts, 7);
    let codes = codes_for(&own);
    let sent = ORDER.iter().rposition(|&symbol| own[symbol] > 0).map_or(4, |last| 4.max(last + 1));
    out.put(is_last as usize, 1);
    out.put(2, 2);
    out.put(many - 257, 5);
    out.put(few - 1, 5);
    out.put(sent - 4, 4);
    for &symbol in &ORDER[..sent] {
        out.put(own[symbol] as usize, 3);
    }
    for (symbol, more, bits) in runs {
        out.put(codes[symbol] as usize, own[symbol] as u32);
        out.put(more, bits);
    }
}

/// How long the code of each symbol is, by Huffman's method, and at most `most`.
pub fn code_lengths(counts: &[u32], most: usize) -> Vec<u8> {
    let mut lengths = vec![0u8; counts.len()];
    let mut leaves: Vec<(u32, usize)> =
        counts.iter().enumerate().filter(|(_, count)| **count > 0).map(|(i, &c)| (c, i)).collect();
    leaves.sort_unstable();
    if leaves.len() < 2 {
        // A decoder may want a whole code even for one symbol.
        let other = if leaves.first().is_some_and(|leaf| leaf.1 == 0) { 1 } else { 0 };
        lengths[other] = 1;
        for (_, symbol) in leaves {
            lengths[symbol] = 1;
        }
        return lengths;
    }
    // Nodes come out in the order of their counts, so two queues do in place of a heap. Each node
    // has a count and its parent.
    let count = leaves.len();
    let mut nodes: Vec<(u32, usize)> = leaves.iter().map(|leaf| (leaf.0, 0)).collect();
    let (mut leaf, mut inner) = (0, count);
    while nodes.len() < 2 * count - 1 {
        let parent = nodes.len();
        let mut sum = 0;
        for _ in 0..2 {
            let is_leaf = leaf < count && (inner == parent || nodes[leaf].0 <= nodes[inner].0);
            let next = if is_leaf { &mut leaf } else { &mut inner };
            sum += nodes[*next].0;
            nodes[*next].1 = parent;
            *next += 1;
        }
        nodes.push((sum, 0));
    }
    let mut depths = vec![0usize; nodes.len()];
    let mut per_length = vec![0usize; most + 1];
    for k in (0..nodes.len() - 1).rev() {
        depths[k] = depths[nodes[k].1] + 1;
        if k < count {
            per_length[depths[k].min(most)] += 1;
        }
    }
    // Codes that were cut to `most` take more room than there is, so others get longer.
    let mut room: usize = (1..=most).map(|length| per_length[length] << (most - length)).sum();
    while room > 1 << most {
        let Some(length) = (1..most).rev().find(|&length| per_length[length] > 0) else { break };
        per_length[length] -= 1;
        per_length[length + 1] += 1;
        room -= 1 << (most - length - 1);
    }
    // Decoders refuse a code that leaves room, and a step from the longest codes takes the least.
    while room < 1 << most && per_length[most] > 0 {
        per_length[most] -= 1;
        per_length[most - 1] += 1;
        room += 1;
    }
    let mut next = leaves.iter();
    for length in (1..=most).rev() {
        for (_, symbol) in next.by_ref().take(per_length[length]) {
            lengths[*symbol] = length as u8;
        }
    }
    lengths
}

/// The codes for these lengths, with their bits in the order in which they are written.
fn codes_for(lengths: &[u8]) -> Vec<u16> {
    let mut next = 0u16;
    let mut codes = vec![0u16; lengths.len()];
    for length in 1..16u8 {
        next <<= 1;
        for (symbol, &own) in lengths.iter().enumerate() {
            if own == length {
                codes[symbol] = next.reverse_bits() >> (16 - length as u32);
                next = next.wrapping_add(1);
            }
        }
    }
    codes
}
