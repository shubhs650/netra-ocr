// SPDX-License-Identifier: Apache-2.0

//! Tests the int8 kernel against the plain formula, and then measures its speed.
//!
//!     tools/prove.sh kernel [THREADS]
//!
//! The proof covers the kernel already. This checks what the proof has to take on trust, such as
//! the processor and the compiler's front end, and that the contract says what we mean.

use int8::{OUTPUTS, Panel, ROWS};
use std::hint::black_box;
use std::sync::Barrier;
use std::time::Instant;

/// Bytes from one row's block of eight inputs to its next, if the rows lie packed.
const PACKED: usize = 8 * ROWS;

fn main() {
    let threads = match std::env::args().nth(1) {
        Some(text) => text.parse::<usize>().unwrap_or(1).max(1),
        None => 1,
    };
    let mut random = Random { state: 1 };
    let mut cases = 0;
    for blocks in [0, 1, 2, 3, 7, 16, 33, 128] {
        for stride in [PACKED, PACKED + 1, 100, 0] {
            for kind in 0..5 {
                check(blocks, stride, kind, &mut random);
                cases += 1;
            }
        }
    }
    check(4096, PACKED, 3, &mut random);
    check(4096, PACKED, 4, &mut random);
    check_refusals();
    println!("{} cases equal the plain formula", cases + 2);

    println!("threads: {}", threads);
    for k in [64, 128, 256, 512] {
        measure(&format!("int8 matrix {}x16, 6 rows", k), threads, || one_tile(k));
    }
    for (k, outputs, rows) in [(64, 64, 396), (128, 128, 396), (256, 256, 126)] {
        let name = format!("int8 matrix {}x{}, {} rows", k, outputs, rows);
        measure(&name, threads, || layer(k, outputs, rows));
    }
}

struct Random {
    state: u64,
}

impl Random {
    fn next(&mut self) -> usize {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.state >> 33) as usize
    }

    fn weight(&mut self) -> i8 {
        ((self.next() % 129) as i32 - 64) as i8
    }
}

/// Random inputs, or those that come closest to an overflow.
fn check(blocks: usize, stride: usize, kind: usize, random: &mut Random) {
    let last = if blocks == 0 { 0 } else { stride * (blocks - 1) };
    let mut x = vec![0u8; last + PACKED];
    for it in x.iter_mut() {
        *it = if kind < 2 { (random.next() % 256) as u8 } else { 255 };
    }
    let mut w = vec![0i8; 128 * blocks];
    for it in w.iter_mut() {
        *it = match kind {
            0 | 2 => random.weight(),
            1 => [-64, 64, 0, 1][random.next() % 4],
            3 => 64,
            _ => -64,
        };
    }
    let mut biases = [0i32; OUTPUTS];
    for (o, it) in biases.iter_mut().enumerate() {
        *it = match kind {
            3 => 1 << 30,
            4 => -(1 << 30),
            _ => (random.next() % 1000) as i32 - 500 + o as i32,
        };
    }

    let panel = Panel::new(w.clone(), &biases).expect("these weights are in range");
    let mut sums = [7i32; ROWS * OUTPUTS];
    panel.multiply(&x, stride, &mut sums);
    for row in 0..ROWS {
        for output in 0..OUTPUTS {
            let mut sum = biases[output] as i64;
            for i in 0..8 * blocks {
                let input = x[stride * (i / 8) + 8 * row + i % 8] as i64;
                sum += input * w[64 * (i / 4) + 4 * output + i % 4] as i64;
            }
            let got = sums[OUTPUTS * row + output] as i64;
            assert!(got == sum, "row {}, output {}: {} is not {}", row, output, got, sum);
        }
    }
}

fn check_refusals() {
    let biases = [0i32; OUTPUTS];
    assert!(Panel::new(vec![0; 64], &biases).is_none());
    assert!(Panel::new(vec![65; 128], &biases).is_none());
    assert!(Panel::new(vec![-65; 128], &biases).is_none());
    assert!(Panel::new(vec![0; 128 * 4097], &biases).is_none());
    assert!(Panel::new(vec![0; 128], &[(1 << 30) + 1; OUTPUTS]).is_none());
}

const RUNS: usize = 40;
/// Multiply-adds in one run: a few milliseconds.
const RUN: usize = 400_000_000;

/// A kernel with its data, and the multiply-adds of one call.
type Job = (Box<dyn FnMut()>, usize);

/// Prints the best of many short runs. With several threads, the line has the sum of theirs.
fn measure(name: &str, threads: usize, make: impl Fn() -> Job + Sync) {
    let barrier = Barrier::new(threads);
    let rates: Vec<f64> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..threads {
            handles.push(scope.spawn(|| {
                let (mut call, cost) = make();
                let calls = RUN / cost + 1;
                call();
                let mut best = f64::INFINITY;
                barrier.wait();
                for _ in 0..RUNS {
                    let start = Instant::now();
                    for _ in 0..calls {
                        call();
                    }
                    best = best.min(start.elapsed().as_secs_f64());
                }
                (calls * cost) as f64 / best / 1e9
            }));
        }
        handles.into_iter().map(|handle| handle.join().unwrap()).collect()
    });
    println!("{:<34} {:>6.1} G/s", name, rates.iter().sum::<f64>());
}

fn some_panel(k: usize, random: &mut Random) -> Panel {
    let mut w = vec![0i8; 16 * k];
    for it in w.iter_mut() {
        *it = random.weight();
    }
    Panel::new(w, &[0; OUTPUTS]).expect("these weights are in range")
}

/// One call of the kernel, with all its data in the first-level cache.
fn one_tile(k: usize) -> Job {
    let mut random = Random { state: 2 };
    let panel = some_panel(k, &mut random);
    let x = vec![3u8; ROWS * k];
    let mut sums = [0i32; ROWS * OUTPUTS];
    let call = move || {
        panel.multiply(black_box(&x), PACKED, &mut sums);
        black_box(&sums);
    };
    (Box::new(call), ROWS * k * OUTPUTS)
}

/// A whole 1x1 layer without its last step, which would scale the sums back to 8 bits.
fn layer(k: usize, outputs: usize, rows: usize) -> Job {
    let mut random = Random { state: 3 };
    let panels: Vec<Panel> =
        (0..outputs / OUTPUTS).map(|_| some_panel(k, &mut random)).collect();
    let x = vec![3u8; rows * k];
    let mut out = vec![[0i32; ROWS * OUTPUTS]; panels.len() * (rows / ROWS)];
    let tiles = rows / ROWS;
    let call = move || {
        for (panel, out) in panels.iter().zip(out.chunks_mut(tiles)) {
            for (tile, sums) in out.iter_mut().enumerate() {
                panel.multiply(&x[PACKED * tile..], 8 * rows, sums);
            }
        }
        black_box(&out);
    };
    (Box::new(call), rows * k * outputs)
}
