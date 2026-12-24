// SPDX-License-Identifier: Apache-2.0

//! The engine: reads pages from standard input, as `page-source` writes them, and writes their
//! text to standard output. `ocr` starts both.

use netra::output::{DocumentFormat, Format, Output};
use netra::overlay::Overlay;
use netra::page::{GreyPage, PageText};
use netra::quality::report;
use netra::read::{Models, PageWork, Share, complete, help, place_words, read_shared_page};
use netra::serve::{Reader, Stop, serve};
use netra::structure::Structure;
use std::time::Instant;

const USAGE: &str = "usage: netra [--models FOLDER] [--cores N] [--stats] \
     [--format text|body|json|hocr|markdown|html|word]\n       \
     netra --format pdf --original FILE [--replace-text] ..\n       \
     netra --report FILE [--name NAME] ..";

struct Options {
    models: String,
    format: Target,
    /// The PDF that the pages come from.
    original: Option<String>,
    replaces_text: bool,
    cores: usize,
    has_stats: bool,
    /// Where to write a table of all pages, and what it calls the document.
    report: Option<String>,
    name: String,
}

#[derive(Clone, Copy, PartialEq)]
enum Target {
    Text(Format),
    Document(DocumentFormat),
    /// The PDF itself with its text.
    Pdf,
}

impl Target {
    fn from_name(name: &str) -> Option<Target> {
        let document = || DocumentFormat::from_name(name).map(Target::Document);
        let pdf = || if name == "pdf" { Some(Target::Pdf) } else { None };
        Format::from_name(name).map(Target::Text).or_else(document).or_else(pdf)
    }

    /// Whether it says what is a heading, a paragraph or a table.
    fn has_structure(self) -> bool {
        matches!(self, Target::Document(_) | Target::Text(Format::Json))
    }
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

    fn place(
        &self,
        page: &GreyPage,
        words: PageText,
        memory: &mut PageWork,
    ) -> Result<PageText, String> {
        let models = self.models.as_ref().map_err(|message| message.clone())?;
        Ok(place_words(models, page, &words, memory))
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
    let form = match form(&options) {
        Ok(form) => form,
        Err(message) => {
            eprintln!("netra: {}", message);
            std::process::exit(1);
        }
    };
    let folder = &options.models;
    let mut models = Models::load(folder)
        .map_err(|error| format!("the models in {} don't load: {}", folder, error.0));
    if let Ok(models) = &mut models {
        models.sees_look =
            options.format.has_structure() || options.format == Target::Text(Format::Look);
    }
    let reader = PageReader { models };
    let (mut input, mut output) = (std::io::stdin().lock(), std::io::stdout());
    let result = serve(&mut input, &mut output, &form, options.cores, &reader);
    match result {
        Ok(mut totals) => {
            if let Some(file) = &options.report {
                let table = report(&options.name, &mut totals.sheets);
                if let Err(error) = std::fs::write(file, table) {
                    eprintln!("netra: can't write {}: {}", file, error);
                    std::process::exit(1);
                }
            }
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

fn form(options: &Options) -> Result<Output, String> {
    let structure = || {
        let file = format!("{}/structure.ntr", options.models);
        Structure::read(&file).map_err(|error| format!("{} doesn't load: {}", file, error.0))
    };
    match options.format {
        Target::Text(Format::Json) => Ok(Output::Text(Format::Json, Some(structure()?))),
        Target::Text(format) => Ok(Output::Text(format, None)),
        Target::Document(format) => Ok(Output::Document(format, structure()?)),
        Target::Pdf => {
            let file = options.original.as_deref().unwrap_or("");
            let bytes =
                std::fs::read(file).map_err(|error| format!("can't open {}: {}", file, error))?;
            let overlay = Overlay::new(bytes, options.replaces_text);
            overlay
                .map(Output::Pdf)
                .map_err(|reason| format!("can't add text to {}: {}", file, reason))
        }
    }
}

fn options() -> Result<Options, String> {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut options = Options {
        models: String::from("models"),
        format: Target::Text(Format::Text),
        original: None,
        replaces_text: false,
        cores,
        has_stats: false,
        report: None,
        name: String::new(),
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--format" => {
                let name = args.next().unwrap_or_default();
                options.format =
                    Target::from_name(&name).ok_or_else(|| format!("unknown format '{}'", name))?;
            }
            "--cores" => match args.next().unwrap_or_default().parse::<usize>() {
                Ok(cores) if (1..=1024).contains(&cores) => options.cores = cores,
                _ => return Err(String::from("--cores needs a number from 1 to 1024")),
            },
            "--models" => match args.next() {
                Some(folder) => options.models = folder,
                None => return Err(String::from("--models needs a folder")),
            },
            "--original" => match args.next() {
                Some(file) => options.original = Some(file),
                None => return Err(String::from("--original needs a file")),
            },
            "--report" => match args.next() {
                Some(file) => options.report = Some(file),
                None => return Err(String::from("--report needs a file")),
            },
            "--name" => options.name = args.next().unwrap_or_default(),
            "--replace-text" => options.replaces_text = true,
            "--stats" => options.has_stats = true,
            _ => return Err(format!("unknown option '{}'", arg)),
        }
    }
    if options.format == Target::Pdf && options.original.is_none() {
        return Err(String::from("--format pdf needs --original"));
    }
    Ok(options)
}
