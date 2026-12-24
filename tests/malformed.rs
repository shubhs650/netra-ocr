// SPDX-License-Identifier: Apache-2.0

//! Damages the fixtures in many ways. The loader has to refuse each damaged file, or accept it
//! and run it, but never panic, since a panic ends the process.

use netra::crc::Crc;
use netra::net::{Net, Order, Workspace};
use netra::tensor::Plane;
use netra::weights::File;

const ROUNDS: usize = 400;
const HEADER: usize = 64;

struct Random(u64);

impl Random {
    fn below(&mut self, end: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % end as u64) as usize
    }
}

#[derive(Default)]
struct Counts {
    refused: usize,
    loaded: usize,
    ran: usize,
}

fn main() {
    let crc = Crc::new();
    // The value that zlib gives for this text.
    assert!(crc.of(b"The quick brown fox jumps over the lazy dog") == 0x414F_A339);

    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let mut counts = Counts::default();
    let mut work = Workspace::new();
    let mut files = 0;
    for path in std::env::args().skip(1) {
        let Ok(good) = std::fs::read(&path) else {
            println!("FAILED can't read {}", path);
            std::process::exit(1);
        };
        files += 1;
        assert!(File::parse(&good).is_ok(), "a good file is refused");

        // Without a new checksum, any changed bit is found.
        let mut flipped = good.clone();
        let at = HEADER + random.below(good.len() - HEADER);
        flipped[at] ^= 1 << random.below(8);
        assert!(File::parse(&flipped).is_err(), "a flipped bit is accepted");
        for _ in 0..16 {
            let cut = random.below(good.len());
            assert!(File::parse(&good[..cut]).is_err(), "a cut file is accepted");
        }

        for _ in 0..ROUNDS {
            let mut bad = good.clone();
            damage(&mut bad, &mut random);
            // With a new checksum and length, only the checks on each number are left.
            let len = (bad.len() as u64).to_le_bytes();
            bad[16..24].copy_from_slice(&len);
            let sum = crc.of(&bad[HEADER..]).to_le_bytes();
            bad[12..16].copy_from_slice(&sum);
            attempt(&bad, &mut work, &mut counts);
        }
    }
    println!(
        "{} files, {} damaged copies refused, {} loaded, {} ran",
        files, counts.refused, counts.loaded, counts.ran
    );
    if files == 0 || counts.refused == 0 || counts.loaded == 0 {
        std::process::exit(1);
    }
}

/// Changes a few words in the header or the tables, and sometimes cuts the end off.
fn damage(bytes: &mut Vec<u8>, random: &mut Random) {
    let nodes = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]) as usize;
    let tensors = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as usize;
    let tables = HEADER + (nodes + tensors) * 64;
    for _ in 0..1 + random.below(3) {
        let at = 24 + random.below((tables - 24) / 4) * 4;
        let old = u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        let new = match random.below(6) {
            0 => 0,
            1 => u32::MAX,
            2 => old.wrapping_add(1),
            3 => old.wrapping_sub(1),
            4 => old ^ (1 << random.below(32)),
            _ => random.below(20) as u32,
        };
        bytes[at..at + 4].copy_from_slice(&new.to_le_bytes());
    }
    if random.below(8) == 0 {
        let len = HEADER + random.below(bytes.len() - HEADER);
        bytes.truncate(len);
    }
}

fn attempt(bytes: &[u8], work: &mut Workspace, counts: &mut Counts) {
    let Ok(file) = File::parse(bytes) else {
        counts.refused += 1;
        return;
    };
    let Ok(net) = Net::new(&file) else {
        counts.refused += 1;
        return;
    };
    counts.loaded += 1;
    let (h, w) = (20, 28);
    let cost = net.costs(h, w).map(|costs| costs.iter().sum::<u64>());
    // Some damage makes a valid network that is only slow.
    if !matches!(cost, Ok(cost) if cost < 100_000_000) {
        return;
    }
    for order in [Order::Layers, Order::Strips] {
        work.order = order;
        if net.run(&Plane::new(h, w), work).is_ok() {
            counts.ran += 1;
        }
    }
}
