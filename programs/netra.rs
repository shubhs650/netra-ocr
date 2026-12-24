// SPDX-License-Identifier: Apache-2.0

//! The engine: reads pages from standard input, as `page-source` writes them, and writes their
//! text to standard output. `ocr` starts both.

use netra::output::Format;
use netra::page::{GreyPage, PageText};
use netra::read::{Models, PageWork, Share, complete, help, read_shared_page};
use netra::serve::{Reader, Stop, serve};
use std::time::Instant;

const USAGE: &str =
    "usage: netra [--models FOLDER] [--format text|body|json|hocr] [--cores N] [--stats]";

struct Options {
    models: String,
    format: Format,
    cores: usize,
    has_stats: bool,
}

/// Pages with a sound text layer need no models, so a missing one only fails the others.
struct PageReader {
    models: Result<Models, String>,
}

impl Reader for PageReader {
    type Memory = PageWork;
    type Share = Share;

    fn new_memory(&self) -> PageWork {
        PageWork::new()
    }

    fn read(
        &self,
        page: &GreyPage,
        memory: &mut PageWork,
        call: &impl Fn(&Share),
    ) -> Result<PageText, String> {
        let models = self.models.as_ref().map_err(|message| message.clone())?;
        Ok(read_shared_page(models, page, memory, call))
    }

    fn complete(&self, page: &mut PageText) {
        complete(self.models.as_ref().ok(), page);
    }

    fn help(&self, share: &Share, memory: &mut PageWork) {
        if let Ok(models) = &self.models {
            help(models, share, memory);
        }
    }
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
    let folder = &options.models;
    let models = Models::load(folder)
        .map_err(|error| format!("the models in {} don't load: {}", folder, error.0));
    let reader = PageReader { models };
    let (mut input, mut output) = (std::io::stdin().lock(), std::io::stdout());
    let result = serve(&mut input, &mut output, options.format, options.cores, &reader);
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
            if let Some((page, reason)) = &totals.first_failed {
                eprintln!("netra: {} of {} pages failed", totals.failed, totals.pages);
                eprintln!("netra: page {}: {}", page + 1, reason);
                std::process::exit(3);
            }
        }
        Err(Stop::NobodyReads) => std::process::exit(1),
        Err(Stop::Broken(reason)) => {
            eprintln!("netra: {}", reason);
            std::process::exit(1);
        }
    }
}

fn options() -> Result<Options, String> {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut options =
        Options { models: String::from("models"), format: Format::Text, cores, has_stats: false };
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
            "--models" => match args.next() {
                Some(folder) => options.models = folder,
                None => return Err(String::from("--models needs a folder")),
            },
            "--stats" => options.has_stats = true,
            _ => return Err(format!("unknown option '{}'", arg)),
        }
    }
    Ok(options)
}
