// SPDX-License-Identifier: Apache-2.0

//! The engine: reads pages from standard input, as `page-source` writes them, and writes their
//! text to standard output. `ocr` starts both.

use netra::formula::Formulas;
use netra::output::{DocumentFormat, Format, Output};
use netra::overlay::Overlay;
use netra::page::{GreyPage, PageText};
use netra::quality::{refusal, report};
use netra::read::{Models, PageWork, Share, complete, help, place_words, read_shared_page};
use netra::serve::{Reader, Stop, serve, skip};
use netra::structure::Structure;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

const USAGE: &str = "usage: netra [--models FOLDER] [--language auto|en|de|..] [--cores N] \
     [--stats] [--format text|body|json|hocr|markdown|html|word|excel]\n       \
     netra --format pdf --original FILE [--replace-text] ..\n       \
     netra --report FILE [--name NAME] ..\n       \
     netra --list FILE ..";

struct Options {
    models: String,
    /// Of all pages, such as "de", or empty if each page has to tell.
    language: String,
    format: Target,
    /// The PDF that the pages come from.
    original: Option<String>,
    replaces_text: bool,
    cores: usize,
    has_stats: bool,
    /// Where to write a table of all pages, and what it calls the document.
    report: Option<String>,
    name: String,
    /// The file with the list for `read_all`.
    list: Option<String>,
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
    /// Of workers that are done with an earlier document.
    memories: Mutex<Vec<PageWork>>,
}

impl PageReader {
    fn memories(&self) -> MutexGuard<'_, Vec<PageWork>> {
        self.memories.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Reader for PageReader {
    type Memory = PageWork;
    type Share = Share;

    fn new_memory(&self) -> PageWork {
        self.memories().pop().unwrap_or_else(PageWork::new)
    }

    fn keep_memory(&self, memory: PageWork) {
        self.memories().push(memory);
    }

    fn read(
        &self,
        page: GreyPage,
        memory: &mut PageWork,
        call: &impl Fn(&Share),
        give_back: &mut dyn FnMut(GreyPage),
    ) -> Result<PageText, String> {
        let models = match &self.models {
            Ok(models) => models,
            Err(message) => {
                give_back(page);
                return Err(message.clone());
            }
        };
        let text = read_shared_page(models, page, memory, call, give_back);
        match models.failure() {
            Some(error) if !["", "en"].contains(&text.language.as_str()) => {
                Err(format!("the models of other languages don't load: {}", error.0))
            }
            _ => Ok(text),
        }
    }

    fn place(
        &self,
        page: GreyPage,
        words: PageText,
        memory: &mut PageWork,
        give_back: &mut dyn FnMut(GreyPage),
    ) -> Result<PageText, String> {
        match &self.models {
            Ok(models) => Ok(place_words(models, page, &words, memory, give_back)),
            Err(message) => {
                give_back(page);
                Err(message.clone())
            }
        }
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
    let mut models = Models::load_for(folder, &options.language)
        .map_err(|error| format!("the models in {} don't load: {}", folder, error.0));
    if let Err(message) = models.as_ref()
        && !options.language.is_empty()
    {
        quit(message);
    }
    if let Ok(models) = &mut models {
        models.sees_look =
            options.format.has_structure() || options.format == Target::Text(Format::Look);
    }
    let reader = PageReader { models, memories: Mutex::new(Vec::new()) };
    if let Some(list) = &options.list {
        // `ocr` then reads the documents that are left one by one, and says what is wrong.
        std::process::exit(read_all(list, &options, &reader).is_err() as i32);
    }
    let form = form(&options).unwrap_or_else(|message| quit(&message));
    let (mut input, mut output) = (std::io::stdin().lock(), std::io::stdout());
    let result = serve(&mut input, &mut output, &form, options.cores, &reader);
    match result {
        Ok(mut totals) => {
            if let Some(file) = &options.report {
                let table = report(&options.name, &mut totals.sheets);
                write(file, &table).unwrap_or_else(|message| quit(&message));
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
        Err(Stop::Refused(reason) | Stop::Broken(reason)) => quit(&reason),
    }
}

fn quit(message: &str) -> ! {
    eprintln!("netra: {}", message);
    std::process::exit(1);
}

fn write(file: &str, text: &str) -> Result<(), String> {
    std::fs::write(file, text).map_err(|error| format!("can't write {}: {}", file, error))
}

/// Reads documents that come one after another. The list has four texts for each, with a zero byte
/// after each: the PDF, where its output and its report go, and what the report calls it. A report
/// appears before its output, and an output only once it is complete.
fn read_all(list: &str, options: &Options, reader: &PageReader) -> Result<(), String> {
    let texts =
        std::fs::read_to_string(list).map_err(|error| format!("can't read {}: {}", list, error))?;
    let texts: Vec<&str> = texts.split_terminator('\0').collect();
    let mut input = std::io::stdin().lock();
    let mut shared = None;
    if options.format != Target::Pdf {
        shared = Some(form(options)?);
    }
    for item in texts.chunks_exact(4) {
        let (original, output, table, name) = (item[0], item[1], item[2], item[3]);
        let own = match shared {
            Some(_) => Ok(None),
            None => pdf_form(original, options).map(Some),
        };
        let part = format!("{}.0.part", output);
        let result = match own {
            Ok(own) => {
                let Some(form) = own.as_ref().or(shared.as_ref()) else { continue };
                let mut file = std::fs::File::create(&part)
                    .map_err(|error| format!("can't write {}: {}", part, error))?;
                serve(&mut input, &mut file, form, options.cores, reader)
            }
            Err(reason) => skip(&mut input).map_err(Stop::Broken).and(Err(Stop::Refused(reason))),
        };
        match result {
            Ok(mut totals) => {
                write(table, &report(name, &mut totals.sheets))?;
                std::fs::rename(&part, output)
                    .map_err(|error| format!("can't write {}: {}", output, error))?;
            }
            Err(Stop::Refused(reason)) => {
                let _ = std::fs::remove_file(&part);
                let _ = std::fs::remove_file(output);
                write(table, &refusal(name, &reason))?;
                eprintln!("ocr: {}: {}", name, reason);
            }
            Err(Stop::NobodyReads) => return Err(format!("can't write {}", part)),
            Err(Stop::Broken(reason)) => {
                let _ = std::fs::remove_file(&part);
                return Err(reason);
            }
        }
    }
    Ok(())
}

fn form(options: &Options) -> Result<Output, String> {
    let structure = || {
        let file = format!("{}/structure.ntr", options.models);
        Structure::read(&file).map_err(|error| format!("{} doesn't load: {}", file, error.0))
    };
    match options.format {
        Target::Text(Format::Json) => Ok(Output::Text(Format::Json, Some(structure()?))),
        Target::Text(format) => Ok(Output::Text(format, None)),
        Target::Document(format) => {
            // Only Markdown and HTML have a place for LaTeX. Without the file, formulas stay text.
            let file = format!("{}/formula.ntr", options.models);
            let has_latex = matches!(format, DocumentFormat::Markdown | DocumentFormat::Html);
            let formulas = if has_latex && std::fs::metadata(&file).is_ok() {
                let formulas = Formulas::read(&file);
                Some(formulas.map_err(|error| format!("{} doesn't load: {}", file, error.0))?)
            } else {
                None
            };
            Ok(Output::Document(format, structure()?, formulas))
        }
        Target::Pdf => pdf_form(options.original.as_deref().unwrap_or(""), options),
    }
}

fn pdf_form(file: &str, options: &Options) -> Result<Output, String> {
    let bytes = std::fs::read(file).map_err(|error| format!("can't open {}: {}", file, error))?;
    let overlay = Overlay::new(bytes, options.replaces_text);
    overlay.map(Output::Pdf).map_err(|reason| format!("can't add text to {}: {}", file, reason))
}

fn options() -> Result<Options, String> {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut options = Options {
        models: String::from("models"),
        language: String::new(),
        format: Target::Text(Format::Text),
        original: None,
        replaces_text: false,
        cores,
        has_stats: false,
        report: None,
        name: String::new(),
        list: None,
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
            "--language" => match args.next().as_deref() {
                Some("auto") => options.language = String::new(),
                Some(name) => options.language = String::from(name),
                None => return Err(String::from("--language needs a name such as de, or auto")),
            },
            "--original" => match args.next() {
                Some(file) => options.original = Some(file),
                None => return Err(String::from("--original needs a file")),
            },
            "--report" => match args.next() {
                Some(file) => options.report = Some(file),
                None => return Err(String::from("--report needs a file")),
            },
            "--list" => match args.next() {
                Some(file) => options.list = Some(file),
                None => return Err(String::from("--list needs a file")),
            },
            "--name" => options.name = args.next().unwrap_or_default(),
            "--replace-text" => options.replaces_text = true,
            "--stats" => options.has_stats = true,
            _ => return Err(format!("unknown option '{}'", arg)),
        }
    }
    if options.format == Target::Pdf && options.original.is_none() && options.list.is_none() {
        return Err(String::from("--format pdf needs --original or --list"));
    }
    Ok(options)
}
