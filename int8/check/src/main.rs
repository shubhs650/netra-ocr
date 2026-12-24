// SPDX-License-Identifier: Apache-2.0

//! Tests an int8 kernel against the plain formula, and then measures its speed. It is the one in
//! `int8::wide` if the feature `wide` is on.
//!
//!     tools/prove.sh kernel [THREADS]
//!
//! The proof covers the kernel already. This checks what the proof has to take on trust, such as
//! the processor and the compiler's front end, and that the contract says what we mean.

#[cfg(feature = "wide")]
use int8::numbers::Rounder;
#[cfg(feature = "wide")]
use int8::wide::{OUTPUTS, Panel};
#[cfg(not(feature = "wide"))]
use int8::{OUTPUTS, Panel};
use int8::{ROWS, Rows};
use std::hint::black_box;
use std::simd::f32x8;
use std::sync::Barrier;
use std::time::Instant;

/// Bytes from one row's block of eight inputs to its next, if the rows lie packed.
const PACKED: usize = 8 * ROWS;
/// Blocks of 8 outputs.
const BLOCKS: usize = OUTPUTS / 8;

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
    #[cfg(feature = "wide")]
    check_numbers(&mut random);

    println!("threads: {}", threads);
    for k in [64, 128, 256, 512] {
        measure(&format!("int8 matrix {}x{}, 6 rows", k, OUTPUTS), threads, || one_tile(k));
    }
    #[cfg(feature = "wide")]
    measure("numbers of 64 rows", threads, numbers);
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

    /// Mostly an ordinary number, and at times one that rules make an exception for.
    fn float(&mut self) -> f32 {
        let ordinary = (self.next() % 2_000_001) as f32 * 1e-4 - 100.0;
        match self.next() % 16 {
            0 => 0.0,
            1 => -0.0,
            2 => f32::INFINITY,
            3 => f32::NEG_INFINITY,
            4 => f32::NAN,
            5 => ordinary * 1e-40,
            6 => ordinary * 1e30,
            _ => ordinary,
        }
    }
}

/// Random inputs, or those that come closest to an overflow.
fn check(blocks: usize, stride: usize, kind: usize, random: &mut Random) {
    let last = if blocks == 0 { 0 } else { stride * (blocks - 1) };
    let mut x = vec![0u8; last + PACKED];
    for it in x.iter_mut() {
        *it = if kind < 2 { (random.next() % 256) as u8 } else { 255 };
    }
    let mut w = vec![0i8; 8 * OUTPUTS * blocks];
    for it in w.iter_mut() {
        *it = match kind {
            0 | 2 => random.weight(),
            1 => [-64, 64, 0, 1][random.next() % 4],
            3 => 64,
            _ => -64,
        };
    }

    let panel = Panel::new(w.clone()).expect("these weights are in range");
    let mut scales = [0.0; 2 * OUTPUTS];
    for it in scales.iter_mut() {
        *it = random.float();
    }
    let least = [random.float(), random.float()];
    let mut other = [[f32x8::splat(0.0); ROWS]; BLOCKS];
    for rows in other.iter_mut() {
        for row in rows.iter_mut() {
            for it in row.as_mut_array() {
                *it = random.float();
            }
        }
    }
    let mut out = [[f32x8::splat(7.0); ROWS]; BLOCKS];
    panel.fill(&x, stride, &scales, &least, other.each_ref(), out.each_mut());
    for row in 0..ROWS {
        for output in 0..OUTPUTS {
            let mut sum = 0;
            for i in 0..8 * blocks {
                let input = x[stride * (i / 8) + 8 * row + i % 8] as i64;
                sum += input * w[4 * OUTPUTS * (i / 4) + 4 * output + i % 4] as i64;
            }
            assert!(sum == sum as i32 as i64);
            let scaled = (sum as i32 as f32).mul_add(scales[output], scales[OUTPUTS + output]);
            let added = at_least(least[0], scaled) + other[output / 8][row].to_array()[output % 8];
            let wanted = at_least(least[1], added);
            let got = out[output / 8][row].to_array()[output % 8];
            let is_same = got.to_bits() == wanted.to_bits();
            assert!(is_same, "row {}, output {}: {} is not {}", row, output, got, wanted);
        }
    }
}

/// `x`, or `least` if `x` isn't greater.
fn at_least(least: f32, x: f32) -> f32 {
    if x > least { x } else { least }
}

/// The numbers of random floats, halves, and floats that rules make an exception for.
#[cfg(feature = "wide")]
fn check_numbers(random: &mut Random) {
    let rounder = Rounder::new();
    let mut count = 0;
    for rows in [0, 8, 16, 64, 1000] {
        for kind in 0..20 {
            let step = f32x8::from_array([0; 8].map(|_| match kind % 3 {
                0 => random.float(),
                1 => 0.5,
                _ => 1.7,
            }));
            let mut x = vec![f32x8::splat(0.0); rows];
            for x in x.iter_mut() {
                *x = f32x8::from_array([0; 8].map(|_| match kind % 2 {
                    0 => random.float(),
                    _ => (random.next() % 640) as f32 - 64.0,
                }));
            }
            let mut out = vec![7u8; 8 * rows];
            rounder.round(&mut out, &x, &step);
            for (i, &got) in out.iter().enumerate() {
                let (x, step) = (x[i / 8].to_array()[i % 8], step.to_array()[i % 8]);
                let wanted = number(x, step);
                assert!(got == wanted, "{} * {}: {} is not {}", x, step, got, wanted);
                count += 1;
            }
        }
    }
    println!("{} numbers equal the plain formula", count);
}

/// `x * step` rounded once, halves to the even neighbor, and at least 0 and at most 255.
#[cfg(feature = "wide")]
fn number(x: f32, step: f32) -> u8 {
    // A double has the whole product. So half of a step from one number to the next is exact, too.
    let product = x as f64 * step as f64;
    if !(product > 0.0) {
        return 0;
    }
    if product >= 255.0 {
        return 255;
    }
    let (whole, rest) = (product as u8, product - product as u8 as f64);
    let is_up = rest > 0.5 || rest == 0.5 && whole % 2 == 1;
    whole + is_up as u8
}

fn check_refusals() {
    assert!(Panel::new(vec![0; 4 * OUTPUTS]).is_none());
    assert!(Panel::new(vec![65; 8 * OUTPUTS]).is_none());
    assert!(Panel::new(vec![-65; 8 * OUTPUTS]).is_none());
    assert!(Panel::new(vec![0; 8 * OUTPUTS * 4097]).is_none());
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
    let mut w = vec![0i8; OUTPUTS * k];
    for it in w.iter_mut() {
        *it = random.weight();
    }
    Panel::new(w).expect("these weights are in range")
}

/// One call of the kernel, with all its data in the first-level cache.
fn one_tile(k: usize) -> Job {
    let mut random = Random { state: 2 };
    let panel = some_panel(k, &mut random);
    let x = vec![3u8; ROWS * k];
    let end = Ending::new();
    let mut out = [[f32x8::splat(0.0); ROWS]; BLOCKS];
    let call = move || {
        panel.fill(black_box(&x), PACKED, &end.scales, &end.least, end.other(), out.each_mut());
        black_box(&out);
    };
    (Box::new(call), ROWS * k * OUTPUTS)
}

/// The numbers of 64 rows. Each counts as a multiply-add.
#[cfg(feature = "wide")]
fn numbers() -> Job {
    let (rounder, x) = (Rounder::new(), vec![f32x8::splat(3.0); 64]);
    let (step, mut out) = (f32x8::splat(1.0), vec![0; 512]);
    let call = move || {
        rounder.round(&mut out, black_box(&x), &step);
        black_box(&out);
    };
    (Box::new(call), 512)
}

/// What the kernel needs for its last step, with an image to add.
struct Ending {
    scales: [f32; 2 * OUTPUTS],
    least: [f32; 2],
    other: [Rows; BLOCKS],
}

impl Ending {
    fn new() -> Ending {
        let other = [[f32x8::splat(1.0); ROWS]; BLOCKS];
        Ending { scales: [0.001; 2 * OUTPUTS], least: [f32::NEG_INFINITY, 0.0], other }
    }

    fn other(&self) -> [&Rows; BLOCKS] {
        self.other.each_ref()
    }
}

/// A whole 1x1 layer. Its inputs are numbers already.
fn layer(k: usize, outputs: usize, rows: usize) -> Job {
    let mut random = Random { state: 3 };
    let panels: Vec<Panel> = (0..outputs / OUTPUTS).map(|_| some_panel(k, &mut random)).collect();
    let x = vec![3u8; rows * k];
    let end = Ending::new();
    let tiles = rows / ROWS;
    let mut out = vec![[[f32x8::splat(0.0); ROWS]; BLOCKS]; panels.len() * tiles];
    let call = move || {
        for (panel, out) in panels.iter().zip(out.chunks_mut(tiles)) {
            for (tile, out) in out.iter_mut().enumerate() {
                let x = &x[PACKED * tile..];
                panel.fill(x, 8 * rows, &end.scales, &end.least, end.other(), out.each_mut());
            }
        }
        black_box(&out);
    };
    (Box::new(call), rows * k * outputs)
}
