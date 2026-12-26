// SPDX-License-Identifier: Apache-2.0

//! Time of the formula reader, in milliseconds, for pictures of the sizes that formulas have at 200 dpi.
//!
//!     python bench/formula.py build/formula     readers with random weights
//!     bench/run.sh formula build/formula/s.ntr build/formula/s-8.ntr ..
//!
//! Each case reads some pictures of one size together, as a page's formulas are read, for a number of
//! tokens each. One step alone is the encoder, the keys of the map and one token. Each line is the best
//! of several runs. An unproved build runs 8-bit layers with the slower kernel of `pairs.rs`.

use netra::formula::{Formula, FormulaWork};
use netra::tensor::{Picture, Plane};
use netra::weights::File;
use std::time::Instant;

const RUNS: usize = 7;

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        println!("usage: formula FILE.ntr ..");
        std::process::exit(2);
    }
    for path in &paths {
        if let Err(message) = bench(path) {
            println!("{}: {}", path, message);
            std::process::exit(1);
        }
    }
}

fn bench(path: &str) -> Result<(), &'static str> {
    let file = File::read(path).map_err(|e| e.0)?;
    let reader = Formula::new(&file).map_err(|e| e.0)?;
    let mut work = FormulaWork::default();
    println!("{}", path);
    // (what, height, width, pictures, tokens)
    for (what, h, w, n, tokens) in [
        ("inline", 48, 400, 1, 15),
        ("inline, 20 together", 48, 400, 20, 15),
        ("display", 96, 800, 1, 60),
        ("display, 3 together", 96, 800, 3, 60),
    ] {
        let planes: Vec<Plane> = (0..n).map(|i| picture(h, w, i)).collect();
        let pictures: Vec<&dyn Picture> = planes.iter().map(|p| p as &dyn Picture).collect();
        let first = best(&reader, &pictures, 1, &mut work)?;
        let all = best(&reader, &pictures, tokens, &mut work)?;
        let each = all / n as f64;
        let per_token = (all - first) / ((tokens - 1) * n) as f64;
        println!(
            "  {what:<20} {h}x{w}, {tokens} tokens: {each:7.2} ms a picture, of which the first step {:6.2}, then {:5.3} a token",
            first / n as f64,
            per_token
        );
    }
    Ok(())
}

fn best(
    reader: &Formula,
    pictures: &[&dyn Picture],
    most: usize,
    work: &mut FormulaWork,
) -> Result<f64, &'static str> {
    let mut least = f64::INFINITY;
    for _ in 0..RUNS {
        let start = Instant::now();
        let found = reader.read(pictures, most, work, &mut |_, _| {}).map_err(|e| e.0)?;
        least = least.min(start.elapsed().as_secs_f64() * 1e3);
        if found.iter().any(|tokens| tokens.len() != most) {
            return Err("a reading ended early; the file's END has to be held down");
        }
    }
    Ok(least)
}

/// Strokes of ink on paper, different for each `seed`.
fn picture(h: usize, w: usize, seed: usize) -> Plane {
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ seed as u64;
    let mut data = vec![0.0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let is_ink = (x / 6 + y / 9 + (state >> 60) as usize) % 5 == 0;
            data[y * w + x] = if is_ink { 1.0 } else { 0.0 };
        }
    }
    Plane { h, w, data }
}
