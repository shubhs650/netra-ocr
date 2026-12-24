// SPDX-License-Identifier: Apache-2.0

//! The engine: reads pages from standard input, as `page-source` writes them, and writes their
//! text to standard output. `ocr` starts both.

use netra::output::Format;
use netra::page::{GreyPage, PageText};
use netra::serve::serve;
use std::time::Instant;

const USAGE: &str = "usage: netra [--format text|json|hocr] [--cores N] [--stats]";

struct Options {
    format: Format,
    cores: usize,
    has_stats: bool,
}

fn main() {
    let options = match options() {
        Ok(options) => options,
        Err(message) => {
            eprintln!("netra: {}\n{}", message, USAGE);
            std::process::exit(2);
        }
    };
    let start = Instant::now();
    let (mut input, mut output) = (std::io::stdin().lock(), std::io::stdout());
    let result = serve(&mut input, &mut output, options.format, options.cores, || (), read_page);
    match result {
        Ok(totals) => {
            if options.has_stats {
                let seconds = start.elapsed().as_secs_f64();
                eprintln!(
                    "netra: {} pages, {} read from images, {} failed, {:.3} s, {:.1} pages/s",
                    totals.pages,
                    totals.read,
                    totals.failed,
                    seconds,
                    totals.pages as f64 / seconds
                );
            }
            if totals.failed > 0 {
                eprintln!("netra: {} of {} pages failed", totals.failed, totals.pages);
                std::process::exit(3);
            }
        }
        Err(message) => {
            eprintln!("netra: {}", message);
            std::process::exit(1);
        }
    }
}

/// Milestone M3 replaces this with the page pipeline.
fn read_page(_: &GreyPage, _: &mut ()) -> Result<PageText, String> {
    Err(String::from("the page is an image, and there are no trained models yet"))
}

fn options() -> Result<Options, String> {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut options = Options { format: Format::Text, cores, has_stats: false };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--format" => {
                let name = args.next().unwrap_or_default();
                let Some(format) = Format::from_name(&name) else {
                    return Err(format!("unknown format '{}'", name));
                };
                options.format = format;
            }
            "--cores" => match args.next().unwrap_or_default().parse::<usize>() {
                Ok(cores) if (1..=1024).contains(&cores) => options.cores = cores,
                _ => return Err(String::from("--cores needs a number from 1 to 1024")),
            },
            "--stats" => options.has_stats = true,
            _ => return Err(format!("unknown option '{}'", arg)),
        }
    }
    Ok(options)
}
