// SPDX-License-Identifier: Apache-2.0

//! Reads pages from the page source, hands each to a worker, and writes the results in order.
//!
//! The calling thread receives pages. Each worker takes a whole page and shares nothing with the
//! others but the models, so the output is the same for any number of threads. There are only a
//! few page buffers, so when all workers are busy the page source has to wait.

use crate::message::{MAX_PAGES, Message, receive};
use crate::output::{Finished, Format, Source};
use crate::page::{GreyPage, PageText};
use crate::queue::Queue;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::sync::{Mutex, MutexGuard, PoisonError};

struct Job {
    turn: usize,
    page: usize,
    dpi: usize,
    work: Work,
}

enum Work {
    Image(GreyPage),
    Done(Result<PageText, String>),
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Totals {
    pub pages: usize,
    /// Pages that were read from their image.
    pub read: usize,
    pub failed: usize,
}

/// Results that wait for an earlier page, and the output.
struct Sink<'a, W> {
    output: &'a mut W,
    waiting: BTreeMap<usize, String>,
    next: usize,
    totals: Totals,
    is_broken: bool,
}

impl<W: Write> Sink<'_, W> {
    fn write(&mut self, text: &str) {
        if !self.is_broken && self.output.write_all(text.as_bytes()).is_err() {
            self.is_broken = true;
        }
    }

    fn add(&mut self, turn: usize, text: String) {
        self.waiting.insert(turn, text);
        while let Some(text) = self.waiting.remove(&self.next) {
            self.write(&text);
            self.next += 1;
        }
    }
}

/// Reads every page of `input`. `new` makes a worker's memory, and `read` reads one image with it.
///
/// If `input` is damaged, the pages before the damage are still written, and the output is
/// complete in its format.
pub fn serve<R: Read, W: Write + Send, S>(
    input: &mut R,
    output: &mut W,
    format: Format,
    threads: usize,
    new: impl Fn() -> S + Sync,
    read: impl Fn(&GreyPage, &mut S) -> Result<PageText, String> + Sync,
) -> Result<Totals, &'static str> {
    let threads = threads.max(1);
    // One page for each worker, one that waits, and one that is on its way.
    let buffers = threads + 2;
    let empty: Queue<GreyPage> = Queue::new(buffers);
    for _ in 0..buffers {
        empty.push(GreyPage::default());
    }
    let jobs: Queue<Job> = Queue::new(buffers);
    let sink = Mutex::new(Sink {
        output,
        waiting: BTreeMap::new(),
        next: 0,
        totals: Totals::default(),
        is_broken: false,
    });
    lock(&sink).write(format.start());

    let received = std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut state = new();
                while let Some(job) = jobs.pop() {
                    let is_read = matches!(job.work, Work::Image(_));
                    let result = match job.work {
                        Work::Image(image) => {
                            let text = read(&image, &mut state);
                            empty.push(image);
                            text.map(|text| (text, Source::Image))
                        }
                        Work::Done(result) => result.map(|text| (text, Source::TextLayer)),
                    };
                    let is_failed = result.is_err();
                    let finished = Finished { page: job.page, dpi: job.dpi, result };
                    let text = format.page(job.turn, &finished);
                    let mut sink = lock(&sink);
                    sink.totals.pages += 1;
                    sink.totals.read += is_read as usize;
                    sink.totals.failed += is_failed as usize;
                    sink.add(job.turn, text);
                    if sink.is_broken {
                        // Nobody reads the output, so stop the receiver too.
                        empty.close();
                        jobs.close();
                    }
                }
            });
        }
        let received = receive_all(input, &empty, &jobs);
        jobs.close();
        received
    });

    let mut sink = lock(&sink);
    // After an error, pages may be missing. Those behind them still go out.
    let waiting = std::mem::take(&mut sink.waiting);
    for (_, text) in waiting {
        sink.write(&text);
    }
    sink.write(format.end());
    if !sink.is_broken && sink.output.flush().is_err() {
        sink.is_broken = true;
    }
    if sink.is_broken {
        return Err("can't write the output");
    }
    received.map(|()| sink.totals)
}

fn receive_all<R: Read>(
    input: &mut R,
    empty: &Queue<GreyPage>,
    jobs: &Queue<Job>,
) -> Result<(), &'static str> {
    let mut seen: Vec<bool> = Vec::new();
    let mut count = 0;
    let mut buffer = None;
    loop {
        // Text pages leave the buffer for the next image.
        let Some(mut page) = buffer.take().or_else(|| empty.pop()) else {
            return Ok(());
        };
        let received = receive(input, &mut page)?;
        let turn = received.turn;
        let work = match received.message {
            Message::End => {
                let is_whole = count == turn && seen.len() == turn;
                return if is_whole { Ok(()) } else { Err("the page source left pages out") };
            }
            Message::Grey => Work::Image(page),
            Message::Words(text) => {
                buffer = Some(page);
                Work::Done(Ok(text))
            }
            Message::Failed(reason) => {
                buffer = Some(page);
                Work::Done(Err(reason))
            }
        };
        if turn >= MAX_PAGES || matches!(seen.get(turn), Some(true)) {
            return Err("the page source sent a page twice");
        }
        if seen.len() <= turn {
            seen.resize(turn + 1, false);
        }
        seen[turn] = true;
        count += 1;
        jobs.push(Job { turn, page: received.page, dpi: received.dpi, work });
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
