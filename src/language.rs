// SPDX-License-Identifier: Apache-2.0

//! A small language model of characters: how likely each is after the ones before it.
//! `train/netra/language.py` is the plain version, and docs/LANGUAGE.md describes the file.
//! Nothing in the file is trusted.

use crate::crc::Crc;
use crate::weights::Error;
use std::fs::File;
use std::io::Read;
use std::ops::Range;
use std::simd::cmp::{SimdPartialEq, SimdPartialOrd};
use std::simd::num::SimdUint;
use std::simd::{Select, u8x16};

const MAGIC: [u8; 8] = *b"NETRALM1";
const HEADER: usize = 64;
pub const MOST_ORDER: usize = 8;
const MOST_COST: u8 = 255;
/// Backoffs are stored with this added.
const NO_BACKOFF: i32 = 128;
const NONE: u32 = u32::MAX;
/// Nodes in a row whose children's places come from one number.
const GROUP: usize = 16;

/// Nodes are strings of up to `order` symbols that were worth keeping. A node's children add one
/// symbol at its end, and stand next to each other. The first nodes are those of one symbol.
pub struct Language {
    order: usize,
    symbols: Vec<u8>,
    costs: Vec<u8>,
    /// Of the nodes that can have children, which come first.
    backoffs: Vec<u8>,
    /// How many children each of these has, with zeros up to a whole group.
    children: Vec<u8>,
    /// Where the children of each group's first node start.
    starts: Vec<u32>,
    /// The symbol that stands for a character, and the cost of picking it among those that share
    /// the symbol.
    known: Vec<(u32, u8, u8)>,
}

/// The nodes of the last 1, 2, .. symbols.
pub type State = [u32; MOST_ORDER - 1];

/// What the language model knows of each of the reader's classes.
#[derive(Default)]
pub struct Classes {
    /// The symbol and its extra cost. Class 0 is the blank, and its entry is not used.
    pub symbols: Vec<(u8, u8)>,
    /// The class of the space, or 0.
    pub space: usize,
}

fn check(holds: bool, message: &'static str) -> Result<(), Error> {
    if holds { Ok(()) } else { Err(Error(message)) }
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

impl Language {
    pub fn read(path: &str) -> Result<Language, Error> {
        let file = File::open(path).and_then(|file| Ok((file.metadata()?.len(), file)));
        let Ok((length, file)) = file else {
            return Err(Error("can't read the language model"));
        };
        Language::from_input(file, length)
    }

    pub fn parse(bytes: &[u8]) -> Result<Language, Error> {
        Language::from_input(bytes, bytes.len() as u64)
    }

    /// Reads a file of `length` bytes part by part, so that it's never in memory twice.
    fn from_input(mut input: impl Read, length: u64) -> Result<Language, Error> {
        let mut header = [0; HEADER];
        let is_ours = input.read_exact(&mut header).is_ok() && header[..8] == MAGIC;
        check(is_ours, "language: not a Netra language model")?;
        let order = word(&header, 8) as usize;
        check((2..=MOST_ORDER).contains(&order), "language: unknown order")?;
        let count = word(&header, 16) as usize;
        let sizes: Vec<usize> = (0..order).map(|n| word(&header, 24 + 4 * n) as usize).collect();
        // None of these sums can overflow, since each number has 32 bits.
        let inner: usize = sizes[..order - 1].iter().sum();
        let nodes = inner + sizes[order - 1];
        let wanted = HEADER + 8 * count + 2 * inner + 2 * nodes;
        check(wanted as u64 == length, "language: the file has the wrong length")?;
        let roots = sizes[0];
        check((1..=256).contains(&roots), "language: wrong number of symbols")?;

        let (crc, mut checksum) = (Crc::new(), 0);
        let mut append = |to: &mut Vec<u8>, size: usize| {
            let from = to.len();
            to.resize(from + size, 0);
            let is_whole = input.read_exact(&mut to[from..]).is_ok();
            checksum = crc.of_more(checksum, &to[from..]);
            check(is_whole, "language: the file ends too early")
        };
        let mut part = Vec::new();
        append(&mut part, 8 * count)?;
        let mut known = Vec::with_capacity(count);
        for entry in part.chunks_exact(8) {
            let symbol = word(entry, 4);
            check(((symbol & 255) as usize) < roots, "language: unknown symbol")?;
            known.push((word(entry, 0), symbol as u8, (symbol >> 8) as u8));
        }
        let (mut symbols, mut costs) = (Vec::with_capacity(nodes), Vec::with_capacity(nodes));
        let mut backoffs = Vec::with_capacity(inner);
        let mut children = Vec::with_capacity(inner.next_multiple_of(GROUP));
        let mut starts = Vec::with_capacity(inner.div_ceil(GROUP));
        // Of the nodes so far, which is where the next node's children start.
        let mut end = roots;
        for (n, &size) in sizes.iter().enumerate() {
            append(&mut symbols, size)?;
            append(&mut costs, size)?;
            if n + 1 == order {
                break;
            }
            append(&mut backoffs, size)?;
            let (from, before) = (children.len(), end);
            append(&mut children, size)?;
            for (node, &count) in children.iter().enumerate().skip(from) {
                if node % GROUP == 0 {
                    starts.push(end as u32);
                }
                end += count as usize;
            }
            check(end - before == sizes[n + 1], "language: wrong number of children")?;
        }
        children.resize(inner.next_multiple_of(GROUP), 0);
        check(checksum == word(&header, 12), "language: wrong checksum")?;
        let in_order = symbols[..roots].iter().enumerate().all(|(i, &symbol)| symbol as usize == i);
        check(in_order, "language: symbols are missing")?;
        Ok(Language { order, symbols, costs, backoffs, children, starts, known })
    }

    pub fn classes(&self, charset: &[char]) -> Classes {
        let mut classes = Classes { symbols: vec![(0, 0)], space: 0 };
        for (i, &char) in charset.iter().enumerate() {
            classes.symbols.push(self.symbol(char));
            if char == ' ' {
                classes.space = i + 1;
            }
        }
        classes
    }

    /// The symbol that stands for a character, and the cost of picking it among those that share
    /// the symbol.
    pub fn symbol(&self, char: char) -> (u8, u8) {
        let found = self.known.iter().find(|known| known.0 == char as u32);
        found.map_or((0, MOST_COST), |known| (known.1, known.2))
    }

    /// The children of a node that can have some.
    #[inline]
    fn children(&self, node: usize) -> Range<usize> {
        const PLACES: [u8; GROUP] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let (group, place) = (node / GROUP, node % GROUP);
        let counts = u8x16::from_slice(&self.children[group * GROUP..(group + 1) * GROUP]);
        let is_before = u8x16::from_array(PLACES).simd_lt(u8x16::splat(place as u8));
        let before = is_before.select(counts, u8x16::splat(0)).cast::<u16>().reduce_sum();
        let from = self.starts[group] as usize + before as usize;
        from..from + counts.to_array()[place] as usize
    }

    fn child(&self, node: u32, symbol: u8) -> u32 {
        // This is also true for NONE.
        if node as usize >= self.backoffs.len() {
            return NONE;
        }
        let children = self.children(node as usize);
        let from = children.start;
        let children = &self.symbols[children];
        let sixteens = children.chunks_exact(16);
        let rest = sixteens.remainder();
        let wanted = u8x16::splat(symbol);
        for (i, sixteen) in sixteens.enumerate() {
            if let Some(lane) = u8x16::from_slice(sixteen).simd_eq(wanted).first_set() {
                return (from + 16 * i + lane) as u32;
            }
        }
        match rest.iter().position(|&s| s == symbol) {
            Some(i) => (from + children.len() - rest.len() + i) as u32,
            None => NONE,
        }
    }

    /// The state at a line's start, which counts as one after spaces.
    pub fn start(&self) -> State {
        let space = self.symbol(' ').0;
        let mut state = [NONE; MOST_ORDER - 1];
        for _ in 1..self.order {
            state = self.after(&state, space);
        }
        state
    }

    /// The state after one more symbol.
    pub fn after(&self, state: &State, symbol: u8) -> State {
        let mut next = [NONE; MOST_ORDER - 1];
        next[0] = symbol as u32;
        for k in 1..self.order - 1 {
            next[k] = self.child(state[k - 1], symbol);
        }
        next
    }

    /// Minus the logarithm of the symbol's probability, in sixteenths.
    pub fn cost(&self, state: &State, symbol: u8) -> i32 {
        let mut cost = 0;
        for &node in state[..self.order - 1].iter().rev() {
            if node == NONE {
                continue;
            }
            let found = self.child(node, symbol);
            if found != NONE {
                return cost + self.costs[found as usize] as i32;
            }
            // Nodes of the last length are not in a state, so this one has a backoff.
            cost += self.backoffs[node as usize] as i32 - NO_BACKOFF;
        }
        cost + self.costs[symbol as usize] as i32
    }
}
