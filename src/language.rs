// SPDX-License-Identifier: Apache-2.0

//! A small language model of characters: how likely each is after the ones before it.
//! `train/netra/language.py` is the plain version, and docs/LANGUAGE.md describes the file.
//! Nothing in the file is trusted.

use crate::crc::Crc;
use crate::weights::Error;
use std::simd::cmp::SimdPartialEq;
use std::simd::u8x16;

const MAGIC: [u8; 8] = *b"NETRALM1";
const HEADER: usize = 64;
pub const MOST_ORDER: usize = 8;
const MOST_COST: u8 = 255;
/// Backoffs are stored with this added.
const NO_BACKOFF: i32 = 128;
const NONE: u32 = u32::MAX;

/// Nodes are strings of up to `order` symbols that were worth keeping. A node's children add one
/// symbol at its end, and stand next to each other. The first nodes are those of one symbol.
pub struct Language {
    order: usize,
    symbols: Vec<u8>,
    costs: Vec<u8>,
    /// Of the nodes that can have children, which come first.
    backoffs: Vec<i32>,
    /// Where each node's children start, and in the end where the last one's end.
    first: Vec<u32>,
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
        let Ok(bytes) = std::fs::read(path) else {
            return Err(Error("can't read the language model"));
        };
        Language::parse(&bytes)
    }

    pub fn parse(bytes: &[u8]) -> Result<Language, Error> {
        let is_ours = bytes.len() >= HEADER && bytes[..8] == MAGIC;
        check(is_ours, "language: not a Netra language model")?;
        let order = word(bytes, 8) as usize;
        check((2..=MOST_ORDER).contains(&order), "language: unknown order")?;
        let is_whole = Crc::new().of(&bytes[HEADER..]) == word(bytes, 12);
        check(is_whole, "language: wrong checksum")?;
        let count = word(bytes, 16) as usize;
        let sizes: Vec<usize> = (0..order).map(|n| word(bytes, 24 + 4 * n) as usize).collect();
        // None of these sums can overflow, since each number has 32 bits.
        let inner: usize = sizes[..order - 1].iter().sum();
        let length = HEADER + 8 * count + 4 * inner + 2 * sizes[order - 1];
        check(length == bytes.len(), "language: the file has the wrong length")?;
        let roots = sizes[0];
        check((1..=256).contains(&roots), "language: wrong number of symbols")?;

        let mut known = Vec::with_capacity(count);
        for i in 0..count {
            let at = HEADER + 8 * i;
            let symbol = word(bytes, at + 4);
            check(((symbol & 255) as usize) < roots, "language: unknown symbol")?;
            known.push((word(bytes, at), symbol as u8, (symbol >> 8) as u8));
        }
        let (mut symbols, mut costs) = (Vec::new(), Vec::new());
        let (mut backoffs, mut first) = (Vec::new(), Vec::new());
        let mut at = HEADER + 8 * count;
        // Of the nodes so far, which is where the next node's children start.
        let mut end = roots;
        for (n, &size) in sizes.iter().enumerate() {
            let part = |k: usize| &bytes[at + k * size..at + (k + 1) * size];
            symbols.extend_from_slice(part(0));
            costs.extend_from_slice(part(1));
            if n + 1 == order {
                break;
            }
            backoffs.extend(part(2).iter().map(|&b| b as i32 - NO_BACKOFF));
            let before = end;
            for &children in part(3) {
                first.push(end as u32);
                end += children as usize;
            }
            check(end - before == sizes[n + 1], "language: wrong number of children")?;
            at += 4 * size;
        }
        first.push(end as u32);
        let in_order = symbols[..roots].iter().enumerate().all(|(i, &symbol)| symbol as usize == i);
        check(in_order, "language: symbols are missing")?;
        Ok(Language { order, symbols, costs, backoffs, first, known })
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

    fn child(&self, node: u32, symbol: u8) -> u32 {
        // This is also true for NONE.
        if node as usize >= self.backoffs.len() {
            return NONE;
        }
        let from = self.first[node as usize] as usize;
        let children = &self.symbols[from..self.first[node as usize + 1] as usize];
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
            cost += self.backoffs[node as usize];
        }
        cost + self.costs[symbol as usize] as i32
    }
}
