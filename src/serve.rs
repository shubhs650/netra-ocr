// SPDX-License-Identifier: Apache-2.0

//! Reads pages from the page source, hands each to a worker, and writes the results in order.
//!
//! The calling thread receives pages, and each worker takes a whole one. If there are more workers
//! than pages, as at the end of a document, those without a page help with the others' pages. The
//! results have their place in the output, which is therefore the same for any number of threads.
//! There are only a few page buffers, so when all workers are busy the page source has to wait.

use crate::crew::{Crew, Task};
use crate::jpeg::Decoder;
use crate::message::{MAX_PAGES, Message, receive};
use crate::output::{Finished, Made, Output, Progress, Source};
use crate::page::{GreyPage, PageText};
use crate::quality::{Sheet, quality};
use crate::queue::Queue;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// What the system says when nobody reads a pipe any more.
#[cfg(not(windows))]
const BROKEN_PIPE: &[i32] = &[32];
#[cfg(windows)]
const BROKEN_PIPE: &[i32] = &[109, 232];

struct Job {
    turn: usize,
    page: usize,
    dpi: usize,
    work: Work,
}

enum Work {
    Image(GreyPage),
    /// A page whose pixels are still a JPEG file.
    Jpeg(GreyPage),
    /// A page with its text layer.
    Both(GreyPage, PageText),
    Done(Result<PageText, String>),
}

/// Reads the pages for `serve`, whose threads share it.
pub trait Reader: Sync {
    /// What each worker keeps from one page to the next.
    type Memory;
    /// Gives other workers access to a page that is being read.
    type Share: Send + Clone;

    fn new_memory(&self) -> Self::Memory;

    /// Takes a worker's memory back, for the next document.
    fn keep_memory(&self, memory: Self::Memory);

    /// Reads one page. `call` hands the share to workers that have nothing else to do. It costs
    /// little, so call it often.
    fn read(
        &self,
        page: &GreyPage,
        memory: &mut Self::Memory,
        call: &impl Fn(&Self::Share),
    ) -> Result<PageText, String>;

    /// Finds the places of a page's words, which its text layer has.
    fn place(
        &self,
        page: &GreyPage,
        words: PageText,
        memory: &mut Self::Memory,
    ) -> Result<PageText, String>;

    /// Finds out about a page from a text layer what `read` finds out about an image, too: what
    /// kind of line each one is, and which words the lines' ends split.
    fn complete(&self, page: &mut PageText);

    /// Does a part of another worker's page, or nothing if no part is left.
    fn help(&self, share: &Self::Share, memory: &mut Self::Memory);
}

#[derive(Clone, Default, Debug)]
pub struct Totals {
    pub pages: usize,
    /// Pages that were read from their image.
    pub read: usize,
    pub failed: usize,
    /// The first page in the output that failed: its place in the document, from 0, and why.
    pub first_failed: Option<(usize, String)>,
    pub sheets: Vec<Sheet>,
}

/// Why `serve` stopped before the last page.
#[derive(Debug)]
pub enum Stop {
    /// Nobody reads the output any more, as with `| head`.
    NobodyReads,
    /// The page source says that this document has no more pages. Another one may follow.
    Refused(String),
    /// Nothing that follows makes sense.
    Broken(String),
}

/// Results that wait for an earlier page, and the output.
struct Sink<'a, W> {
    output: &'a mut W,
    form: &'a Output,
    progress: Progress,
    waiting: BTreeMap<usize, Made>,
    next: usize,
    totals: Totals,
    /// The place in the output of `first_failed`.
    failed_turn: usize,
    error: Option<Stop>,
}

impl<W: Write> Sink<'_, W> {
    fn write(&mut self, bytes: &[u8]) {
        if self.error.is_none() {
            let result = self.output.write_all(bytes);
            self.note(result);
        }
    }

    fn flush(&mut self) {
        if self.error.is_none() {
            let result = self.output.flush();
            self.note(result);
        }
    }

    fn note(&mut self, result: std::io::Result<()>) {
        if let Err(error) = result {
            self.error = Some(match error.raw_os_error() {
                Some(code) if BROKEN_PIPE.contains(&code) => Stop::NobodyReads,
                _ => Stop::Broken(format!("can't write the output: {}", error)),
            });
        }
    }

    fn add(&mut self, turn: usize, made: Made) {
        self.waiting.insert(turn, made);
        while let Some(made) = self.waiting.remove(&self.next) {
            self.write_page(made);
            self.next += 1;
        }
        // A page that is done shouldn't wait for the next one.
        self.flush();
    }

    fn write_page(&mut self, made: Made) {
        let mut bytes = Vec::new();
        self.form.add(&mut self.progress, made, &mut bytes);
        self.write(&bytes);
    }

    fn count(&mut self, turn: usize, finished: &Finished, is_read: bool) {
        self.totals.pages += 1;
        self.totals.read += is_read as usize;
        let text = finished.result.as_ref().ok().map(|(page, _)| page);
        self.totals.sheets.push(Sheet {
            turn,
            page: finished.page,
            is_read,
            words: text.map_or(0, |page| page.lines.iter().map(|line| line.words.len()).sum()),
            quality: text.filter(|_| is_read).and_then(quality),
            error: finished.result.as_ref().err().cloned(),
        });
        if let Err(reason) = &finished.result {
            self.totals.failed += 1;
            if self.totals.failed == 1 || turn < self.failed_turn {
                self.failed_turn = turn;
                self.totals.first_failed = Some((finished.page, reason.clone()));
            }
        }
    }
}

/// Reads every page of `input` with `threads` workers.
///
/// If `input` is damaged, the pages before the damage are still written, and the output is
/// complete in its format.
pub fn serve<I: Read, W: Write + Send, R: Reader>(
    input: &mut I,
    output: &mut W,
    form: &Output,
    threads: usize,
    reader: &R,
) -> Result<Totals, Stop> {
    let threads = threads.max(1);
    // One page for each worker, and one that waits or is on its way.
    let buffers = threads + 1;
    let empty: Queue<GreyPage> = Queue::new(buffers);
    for _ in 0..buffers {
        empty.push(GreyPage::default());
    }
    let crew: Crew<Job, R::Share> = Crew::new(threads, buffers);
    let (first, progress) = form.start();
    let sink = Mutex::new(Sink {
        output,
        form,
        progress,
        waiting: BTreeMap::new(),
        next: 0,
        totals: Totals::default(),
        failed_turn: 0,
        error: None,
    });
    lock(&sink).write(first);

    let received = std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut memory = reader.new_memory();
                let (mut decoder, mut decoded) = (Decoder::new(), GreyPage::default());
                while let Some(task) = crew.next() {
                    let job = match task {
                        Task::Page(job) => job,
                        Task::Help(share) => {
                            reader.help(&share, &mut memory);
                            continue;
                        }
                    };
                    let is_read = matches!(job.work, Work::Image(_) | Work::Jpeg(_));
                    let (mut used, mut is_decoded) = (None, false);
                    let result = match job.work {
                        Work::Image(image) => {
                            let text = reader.read(&image, &mut memory, &|share| crew.call(share));
                            used = Some(image);
                            text.map(|text| (text, Source::Image))
                        }
                        Work::Jpeg(mut file) => {
                            let result = decode(&mut decoder, &mut file, &mut decoded);
                            empty.push(file);
                            is_decoded = true;
                            result
                                .and_then(|()| {
                                    reader.read(&decoded, &mut memory, &|share| crew.call(share))
                                })
                                .map(|text| (text, Source::Image))
                        }
                        Work::Both(image, words) => {
                            let text = reader.place(&image, words, &mut memory);
                            used = Some(image);
                            text.map(|text| (text, Source::TextLayer))
                        }
                        Work::Done(result) => result.map(|mut text| {
                            reader.complete(&mut text);
                            (text, Source::TextLayer)
                        }),
                    };
                    let mut finished = Finished { page: job.page, dpi: job.dpi, result };
                    let image = if is_decoded { Some(&decoded) } else { used.as_ref() };
                    let made = form.page(job.turn, &mut finished, image);
                    if let Some(image) = used {
                        empty.push(image);
                    }
                    let mut sink = lock(&sink);
                    sink.count(job.turn, &finished, is_read);
                    sink.add(job.turn, made);
                    if sink.error.is_some() {
                        // Nobody reads the output, so stop the receiver too.
                        empty.close();
                        crew.close();
                    }
                }
                reader.keep_memory(memory);
            });
        }
        let received = receive_all(input, &empty, &crew);
        crew.close();
        received
    });

    let mut sink = lock(&sink);
    // After an error, pages may be missing. Those behind them still go out.
    let waiting = std::mem::take(&mut sink.waiting);
    for (_, made) in waiting {
        sink.write_page(made);
    }
    let mut bytes = Vec::new();
    form.end(&mut sink.progress, &mut bytes);
    sink.write(&bytes);
    sink.flush();
    if let Some(error) = sink.error.take() {
        return Err(error);
    }
    received.map(|()| std::mem::take(&mut sink.totals))
}

/// Leaves a document out.
pub fn skip<I: Read>(input: &mut I) -> Result<(), String> {
    let mut page = GreyPage::default();
    loop {
        if matches!(receive(input, &mut page)?.message, Message::End | Message::Refused(_)) {
            return Ok(());
        }
    }
}

/// Turns a page whose pixels are a JPEG file into one with pixels.
fn decode(decoder: &mut Decoder, file: &mut GreyPage, page: &mut GreyPage) -> Result<(), String> {
    decoder
        .decode(&file.pixels, (file.width, file.height), &mut page.pixels)
        .map_err(String::from)?;
    (page.width, page.height, page.stride) = (file.width, file.height, file.width);
    page.dpi = file.dpi;
    std::mem::swap(&mut page.colors, &mut file.colors);
    Ok(())
}

fn receive_all<I: Read, H>(
    input: &mut I,
    empty: &Queue<GreyPage>,
    crew: &Crew<Job, H>,
) -> Result<(), Stop> {
    let mut seen: Vec<bool> = Vec::new();
    let mut count = 0;
    let mut buffer = None;
    loop {
        // Text pages leave the buffer for the next image.
        let Some(mut page) = buffer.take().or_else(|| empty.pop()) else {
            return Ok(());
        };
        let received = receive(input, &mut page).map_err(|reason| Stop::Broken(reason.into()))?;
        let turn = received.turn;
        let work = match received.message {
            Message::End => {
                let is_whole = count == turn && seen.len() == turn;
                if !is_whole {
                    return Err(Stop::Broken(String::from("the page source left pages out")));
                }
                return Ok(());
            }
            Message::Grey => Work::Image(page),
            Message::Jpeg => Work::Jpeg(page),
            Message::Both(words) => Work::Both(page, words),
            Message::Words(text) => {
                buffer = Some(page);
                Work::Done(Ok(text))
            }
            Message::Refused(reason) => return Err(Stop::Refused(reason)),
            Message::Failed(reason) => {
                buffer = Some(page);
                Work::Done(Err(reason))
            }
        };
        if turn >= MAX_PAGES || matches!(seen.get(turn), Some(true)) {
            return Err(Stop::Broken(String::from("the page source sent a page twice")));
        }
        if seen.len() <= turn {
            seen.resize(turn + 1, false);
        }
        seen[turn] = true;
        count += 1;
        crew.add(Job { turn, page: received.page, dpi: received.dpi, work });
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
