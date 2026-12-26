// SPDX-License-Identifier: Apache-2.0

//! Reads one page many times on one thread, and shows the time of each step.
//!
//!     bench/run.sh page MODELS IMAGE.pgm [DPI] [RUNS]
//!
//! If the folder has the networks for regions and tables, they look at the page too. With 0 runs, it prints the page's text instead: for each line its block, its confidence, its
//! box and what it says.

use netra::page::GreyPage;
use netra::read::{Models, PageWork, STAGES, read_page};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize, usual: usize| args.get(i).map_or(Some(usual), |arg| arg.parse().ok());
    let (Some(folder), Some(image), Some(dpi), Some(runs)) =
        (args.first(), args.get(1), number(2, 200), number(3, 20))
    else {
        println!("usage: page MODELS IMAGE.pgm [DPI] [RUNS]");
        std::process::exit(2);
    };
    if let Err(message) = bench(folder, image, dpi, runs) {
        println!("{}", message);
        std::process::exit(1);
    }
}

fn bench(folder: &str, image: &str, dpi: usize, runs: usize) -> Result<(), &'static str> {
    let mut models = Models::load(folder).map_err(|e| e.0)?;
    // The networks for regions and tables only look at a page whose structure somebody wants.
    models.sees_look = std::fs::metadata(format!("{}/regions.ntr", folder)).is_ok();
    let page = read_pgm(image, dpi)?;
    let mut work = PageWork::new();
    let text = read_page(&models, page.clone(), &mut work);
    if runs == 0 {
        for line in &text.lines {
            println!("{}\t{:.3}\t{:?}\t{}", line.block, line.confidence, line.bounds, line.text);
        }
        return Ok(());
    }

    let mut best = [u64::MAX; STAGES.len()];
    let mut whole = f64::INFINITY;
    for _ in 0..runs {
        work.nanos = [0; STAGES.len()];
        let copy = page.clone();
        let start = Instant::now();
        let again = read_page(&models, copy, &mut work);
        whole = whole.min(start.elapsed().as_secs_f64());
        if again != text {
            return Err("FAILED: two runs differ");
        }
        for (best, &nanos) in best.iter_mut().zip(&work.nanos) {
            *best = (*best).min(nanos);
        }
    }
    for (name, nanos) in STAGES.iter().zip(best) {
        println!("{:<12} {:>8.2} ms", name, nanos as f64 / 1e6);
    }
    println!(
        "whole page   {:>8.2} ms, {} lines, {:.1} MB of memory",
        whole * 1e3,
        text.lines.len(),
        work.bytes() as f64 / 1e6
    );
    Ok(())
}

/// Reads a binary PGM image of 8 bits. Its header is three numbers after "P5".
fn read_pgm(path: &str, dpi: usize) -> Result<GreyPage, &'static str> {
    let bytes = std::fs::read(path).map_err(|_| "can't read the image")?;
    let mut numbers = Vec::new();
    let mut at = 2;
    while numbers.len() < 3 {
        while bytes.get(at).is_some_and(|b| b.is_ascii_whitespace()) {
            at += 1;
        }
        let mut number = 0usize;
        while let Some(b) = bytes.get(at).filter(|b| b.is_ascii_digit()) {
            number = number.saturating_mul(10).saturating_add((b - b'0') as usize);
            at += 1;
        }
        numbers.push(number);
        if at >= bytes.len() {
            return Err("the image's header is cut off");
        }
    }
    let (width, height) = (numbers[0], numbers[1]);
    let pixels = bytes[at + 1..].to_vec();
    let is_whole = width.checked_mul(height) == Some(pixels.len());
    if !bytes.starts_with(b"P5") || numbers[2] != 255 || !is_whole {
        return Err("not a binary PGM image of 8 bits");
    }
    Ok(GreyPage { width, height, stride: width, dpi, pixels, ..GreyPage::default() })
}
