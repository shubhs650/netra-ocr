// SPDX-License-Identifier: Apache-2.0

//! Sends streams of pages through the workers. The output has to be the same for any number of
//! threads, and no damaged stream may cause a panic or leave the output incomplete. Workers without
//! a page have to help with the last one.
//!
//!     pipe [FOLDER]     also writes one sample in each format into the folder

use netra::output::{Format, Output};
use netra::page::{GreyPage, Line, PageText, Word};
use netra::quality::report;
use netra::read::complete;
use netra::serve::{Reader, Stop, Totals, serve};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const PAGES: usize = 40;
const DAMAGED: usize = 3000;
const FORMATS: [(Format, &str); 4] = [
    (Format::Text, "text"),
    (Format::BodyText, "body"),
    (Format::Json, "json"),
    (Format::Hocr, "hocr"),
];

struct Random(u64);

impl Random {
    fn below(&mut self, end: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % end as u64) as usize
    }
}

/// A message's fields after the kind: turn, page, width, height, stride and dpi.
fn message(kind: u16, fields: [usize; 6], payload: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"NPG1");
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&kind.to_le_bytes());
    for field in fields {
        bytes.extend_from_slice(&(field as u32).to_le_bytes());
    }
    bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    bytes.resize(64, 0);
    bytes.extend_from_slice(payload);
    bytes
}

/// Adds the page in color to a message with pixels, at half the page's size.
fn with_colors(mut message: Vec<u8>, width: usize, height: usize, random: &mut Random) -> Vec<u8> {
    message[40] = 1;
    let size = 3 * width.div_ceil(2) * height.div_ceil(2);
    message.extend((0..size).map(|_| random.below(256) as u8));
    message
}

/// A JPEG file with nothing but codes for "the same as before", so all of its page is grey.
fn grey_jpeg(width: usize, height: usize) -> Vec<u8> {
    let mut file = vec![0xFF, 0xD8, 0xFF, 0xDB, 0, 67, 0];
    file.resize(file.len() + 64, 1);
    let (high, wide) = ((height as u16).to_be_bytes(), (width as u16).to_be_bytes());
    file.extend_from_slice(&[0xFF, 0xC0, 0, 11, 8, high[0], high[1], wide[0], wide[1]]);
    file.extend_from_slice(&[1, 1, 0x11, 0]);
    for kind in [0, 0x10] {
        file.extend_from_slice(&[0xFF, 0xC4, 0, 20, kind, 1]);
        file.resize(file.len() + 16, 0);
    }
    file.extend_from_slice(&[0xFF, 0xDA, 0, 8, 1, 1, 0, 0, 63, 0]);
    file.resize(file.len() + width.div_ceil(8) * height.div_ceil(8) / 4 + 1, 0);
    file.extend_from_slice(&[0xFF, 0xD9]);
    file
}

/// What a text layer with four words sends.
fn some_words() -> Vec<u8> {
    let mut payload = Vec::new();
    for (i, word) in ["A", "text", "layer", "\u{b1}5 \u{b5}m & <b>"].iter().enumerate() {
        for field in [i / 3, i / 2, i, 2, i + 3, 9, word.len()] {
            payload.extend_from_slice(&(field as u32).to_le_bytes());
        }
        payload.extend_from_slice(word.as_bytes());
    }
    payload
}

/// Pages of all kinds, in an order of their own, as several processes may send them.
fn stream(random: &mut Random, pages: usize) -> Vec<Vec<u8>> {
    let mut messages = Vec::new();
    for turn in 0..pages {
        let (page, width, height) = (turn * 2, 20 + random.below(90), 10 + random.below(70));
        let kind = random.below(10);
        let message = match kind {
            0 => message(3, [turn, page, 0, 0, 0, 0], "it's <broken> -- \"badly\"".as_bytes()),
            1 | 2 => message(2, [turn, page, width, height, 0, 200], &some_words()),
            4 => {
                let words = some_words();
                let mut payload = (words.len() as u32).to_le_bytes().to_vec();
                payload.extend_from_slice(&words);
                payload.extend((0..width * height).map(|_| random.below(256) as u8));
                message(7, [turn, page, width, height, width, 200], &payload)
            }
            3 => message(5, [turn, page, width, height, 0, 200], &grey_jpeg(2 * width, height)),
            _ => {
                let stride = width + random.below(5);
                let pixels: Vec<u8> =
                    (0..stride * height).map(|_| random.below(256) as u8).collect();
                message(1, [turn, page, width, height, stride, 200], &pixels)
            }
        };
        let has_colors = kind > 2 && random.below(2) == 0;
        messages.push(if has_colors {
            with_colors(message, width, height, random)
        } else {
            message
        });
    }
    for i in 0..messages.len() {
        let j = (i + random.below(6)).min(messages.len() - 1);
        messages.swap(i, j);
    }
    messages.push(message(4, [pages, 0, 0, 0, 0, 0], &[]));
    messages
}

/// Stands in for reading a page: its words are made of the pixels, so any mix-up shows. Some
/// pages take much longer than others.
struct Hasher {
    /// Lets a page's worker do nothing until another one has helped.
    is_lazy: bool,
}

struct Rows {
    rows: Vec<Vec<u8>>,
    times: usize,
    next: AtomicUsize,
    hashes: Mutex<Vec<(usize, u32)>>,
}

impl Rows {
    fn hash_all(&self) {
        while let Some(row) = self.rows.get(self.next.fetch_add(1, Ordering::Relaxed)) {
            self.hash(row);
        }
    }

    fn hash(&self, row: &[u8]) {
        let mut hash = 7u32;
        for _ in 0..self.times {
            for &pixel in &row[1..] {
                hash = hash.wrapping_mul(31).wrapping_add(pixel as u32);
            }
        }
        self.hashes.lock().unwrap().push((row[0] as usize, hash));
    }

    fn done(&self) -> usize {
        self.hashes.lock().unwrap().len()
    }
}

impl Reader for Hasher {
    type Memory = usize;
    type Share = Arc<Rows>;

    fn new_memory(&self) -> usize {
        0
    }

    fn keep_memory(&self, _memory: usize) {}

    fn read(
        &self,
        page: GreyPage,
        memory: &mut usize,
        call: &impl Fn(&Arc<Rows>),
        give_back: &mut dyn FnMut(GreyPage),
    ) -> Result<PageText, String> {
        *memory += 1;
        let colors = |y: usize| if y == 0 { &page.colors[..] } else { &[] };
        let numbered = |y: usize| [&[y as u8], page.row(y), colors(y)].concat();
        let share = Arc::new(Rows {
            rows: (0..page.height.min(4)).map(numbered).collect(),
            times: if page.width % 3 == 0 { 2000 } else { 1 },
            next: AtomicUsize::new(0),
            hashes: Mutex::new(Vec::new()),
        });
        let start = Instant::now();
        while self.is_lazy && share.done() < share.rows.len() {
            call(&share);
            if start.elapsed() > Duration::from_secs(20) {
                fail("nobody helps with the last page");
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        call(&share);
        share.hash_all();
        while share.done() < share.rows.len() {
            std::thread::yield_now();
        }

        let mut hashes = std::mem::take(&mut *share.hashes.lock().unwrap());
        hashes.sort_unstable();
        let mut text = PageText { width: page.width, height: page.height, ..PageText::default() };
        for (y, hash) in hashes {
            let bounds = [0, y as i32, page.width as i32, y as i32 + 1];
            let is_grey = page.row(y).iter().all(|&pixel| pixel == 128);
            let word = if is_grey { String::from("only grey") } else { format!("{:08x}", hash) };
            let words =
                vec![Word { text: word.clone(), confidence: 0.5, bounds, ..Word::default() }];
            text.lines.push(Line {
                text: word,
                confidence: 0.5,
                bounds,
                direction: [1.0, 0.0],
                block: y / 2,
                words,
                ..Line::default()
            });
        }
        give_back(page);
        Ok(text)
    }

    fn place(
        &self,
        page: GreyPage,
        mut words: PageText,
        memory: &mut usize,
        give_back: &mut dyn FnMut(GreyPage),
    ) -> Result<PageText, String> {
        let hashed = self.read(page, memory, &|_| (), give_back)?;
        words.lines.extend(hashed.lines);
        Ok(words)
    }

    fn complete(&self, page: &mut PageText) {
        complete(None, page);
    }

    fn help(&self, share: &Arc<Rows>, memory: &mut usize) {
        *memory += 1;
        share.hash_all();
    }
}

/// The system's number for a pipe that nobody reads any more.
#[cfg(not(windows))]
const CLOSED_PIPE: i32 = 32;
#[cfg(windows)]
const CLOSED_PIPE: i32 = 232;

/// An output that takes no more than a number of bytes, and then gives an error of the system.
struct Limited {
    left: usize,
    error: i32,
}

impl std::io::Write for Limited {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if self.left == 0 {
            return Err(std::io::Error::from_raw_os_error(self.error));
        }
        let count = bytes.len().min(self.left);
        self.left -= count;
        Ok(count)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn run(input: &[u8], format: Format, threads: usize) -> (Result<Totals, Stop>, String) {
    run_with(&Hasher { is_lazy: false }, input, format, threads)
}

fn run_with(
    reader: &Hasher,
    input: &[u8],
    format: Format,
    threads: usize,
) -> (Result<Totals, Stop>, String) {
    let mut output = Vec::new();
    let mut input = input;
    let result = serve(&mut input, &mut output, &Output::Text(format, None), threads, reader);
    (result, String::from_utf8(output).unwrap_or_default())
}

fn main() {
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let good = stream(&mut random, PAGES).concat();
    for (format, name) in FORMATS {
        let (result, expected) = run(&good, format, 1);
        let Ok(mut totals) = result else { fail("a good stream is refused") };
        if !expected.contains("only grey") {
            fail("no page came from a JPEG file");
        }
        if totals.pages != PAGES || totals.read == 0 || totals.failed == 0 {
            fail("the totals are wrong");
        }
        let (Ok(mut again), _) = run(&good, format, 7) else { fail("a good stream is refused") };
        let table = report("a, \"b\".pdf", &mut totals.sheets);
        let rows: Vec<&str> = table.lines().collect();
        if rows.len() != PAGES + 1
            || rows[1..].iter().any(|row| !row.starts_with("\"a, \"\"b\"\".pdf\","))
            || rows.iter().filter(|row| row.contains("<broken>")).count() == 0
            || table != report("a, \"b\".pdf", &mut again.sheets)
        {
            fail("the report is wrong, or depends on the number of threads");
        }
        if !matches!(&totals.first_failed, Some((_, reason)) if reason.contains("<broken>"))
            || again.first_failed != totals.first_failed
        {
            fail("the first page that failed is wrong");
        }
        for threads in [2, 3, 4, 9] {
            for _ in 0..5 {
                let (result, output) = run(&good, format, threads);
                if result.is_err() || output != expected {
                    fail("the output depends on the number of threads");
                }
            }
        }
        println!("ok {} has {} bytes with any number of threads", name, expected.len());
        if let Some(folder) = std::env::args().nth(1) {
            if std::fs::write(format!("{}/sample.{}", folder, name), &expected).is_err() {
                fail("can't write the sample");
            }
        }
    }

    let pixels: Vec<u8> = (0..50 * 40).map(|_| random.below(256) as u8).collect();
    let page = message(1, [0, 0, 50, 40, 50, 200], &pixels);
    let one = [page, message(4, [1, 0, 0, 0, 0, 0], &[])].concat();
    let (_, expected) = run(&one, Format::Json, 1);
    for threads in [2, 5] {
        let (_, output) = run_with(&Hasher { is_lazy: true }, &one, Format::Json, threads);
        if output != expected {
            fail("a page is not the same with help");
        }
    }
    println!("ok other workers help with the last page");

    let mut pages = stream(&mut random, 5);
    pages.pop();
    pages.push(message(6, [0; 6], "it is damaged".as_bytes()));
    let (result, output) = run(&pages.concat(), Format::Json, 2);
    if !matches!(&result, Err(Stop::Refused(reason)) if reason == "it is damaged") {
        fail("a refused document has no reason");
    }
    if output.matches("{\"page\":").count() != 5 {
        fail("the pages before a refusal are missing");
    }
    println!("ok a refused document gives its reason");

    // Each way for the output to end, at the start, between pages and at the last byte.
    let whole = run(&good, Format::Text, 1).1.len();
    for left in [0, 1, whole / 2, whole - 1] {
        for (error, is_reader) in [(CLOSED_PIPE, false), (28, true)] {
            let mut input = &good[..];
            let mut output = Limited { left, error };
            let reader = Hasher { is_lazy: false };
            let result =
                serve(&mut input, &mut output, &Output::Text(Format::Text, None), 3, &reader);
            let is_right = match result {
                Err(Stop::NobodyReads) => !is_reader,
                Err(Stop::Broken(reason)) => {
                    is_reader && reason.starts_with("can't write the output: ")
                }
                Ok(_) | Err(Stop::Refused(_)) => false,
            };
            if !is_right {
                fail("an output that takes no more bytes gives the wrong error");
            }
        }
    }
    println!("ok a full disk is an error, and a closed pipe the end");

    let (mut refused, mut accepted) = (0, 0);
    for i in 0..DAMAGED {
        let mut messages = stream(&mut random, 5);
        damage(&mut messages, &mut random);
        let (format, _) = FORMATS[i % FORMATS.len()];
        let (result, output) = run(&messages.concat(), format, 1 + i % 3);
        if !output.ends_with(format.end()) || !output.starts_with(format.start()) {
            fail("a damaged stream leaves the output incomplete");
        }
        if result.is_ok() { accepted += 1 } else { refused += 1 }
    }
    println!("{} damaged streams, {} refused, {} accepted", DAMAGED, refused, accepted);
    if refused == 0 || accepted == 0 {
        fail("the damage is not varied enough");
    }
}

fn fail(message: &str) -> ! {
    println!("FAILED {}", message);
    std::process::exit(1)
}

fn damage(messages: &mut Vec<Vec<u8>>, random: &mut Random) {
    let at = random.below(messages.len());
    match random.below(8) {
        0 => {
            let len = random.below(messages[at].len());
            messages[at].truncate(len);
        }
        1 => {
            messages.remove(at);
        }
        2 => {
            let copy = messages[at].clone();
            messages.insert(at, copy);
        }
        3 => {
            let byte = random.below(messages[at].len());
            messages[at][byte] ^= 1 << random.below(8);
        }
        _ => {
            // A header's fields, or those of a word right after it.
            let len = messages[at].len();
            let field = 4 * random.below(len.min(92) / 4);
            let value = match random.below(5) {
                0 => 0,
                1 => u32::MAX,
                2 => 1 << random.below(32),
                3 => random.below(300) as u32,
                _ => messages[at][field] as u32 + 1,
            };
            messages[at][field..field + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
}
