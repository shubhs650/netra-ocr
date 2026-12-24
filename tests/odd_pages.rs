// SPDX-License-Identifier: Apache-2.0

//! Reads pages of all sizes and contents with two tiny models that see text everywhere. Nothing
//! may panic, boxes have to lie on the page, and a second run has to give the same text.

use netra::crc::Crc;
use netra::language::Language;
use netra::page::{GreyPage, PageText};
use netra::read::{Models, PageWork, read_page};

const PAGES: usize = 400;
const COPIES: usize = 2000;

struct Random(u64);

impl Random {
    fn below(&mut self, end: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % end as u64) as usize
    }
}

fn main() {
    let folder = std::env::args().nth(1).unwrap_or_default();
    let models = Models::load(&folder);
    let models = match models {
        Ok(models) => models,
        Err(error) => {
            println!("FAILED {}", error.0);
            std::process::exit(1);
        }
    };
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let mut work = PageWork::new();
    let (mut lines, mut words, mut hash) = (0, 0, 0xcbf2_9ce4_8422_2325u64);
    for n in 0..PAGES {
        let page = made(n, &mut random);
        let text = read_page(&models, &page, &mut work);
        check(&page, &text);
        // Every tenth page also with new memory, in which no earlier page left anything.
        if n % 10 == 0 {
            assert!(read_page(&models, &page, &mut PageWork::new()) == text, "two runs differ");
        }
        for line in &text.lines {
            lines += 1;
            words += line.words.len();
            for byte in line.text.bytes().chain(line.bounds.iter().flat_map(|b| b.to_le_bytes())) {
                hash = (hash ^ byte as u64).wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    broken_pages(&models, &mut work);
    damaged_languages(&folder, &mut random);
    println!("{} pages, {} lines, {} words, hash {:016x}", PAGES, lines, words, hash);
    if lines < PAGES {
        println!("FAILED the models found too little for this to test anything");
        std::process::exit(1);
    }
}

/// Changes bytes of the language model, with a checksum that fits. It has to load without a panic
/// or not at all, and to work if it does.
fn damaged_languages(folder: &str, random: &mut Random) {
    let bytes = std::fs::read(&format!("{}/language.nlm", folder)).unwrap_or_default();
    let (mut loaded, crc) = (0, Crc::new());
    for n in 0..COPIES {
        let mut bytes = bytes.clone();
        for _ in 0..random.below(3) {
            // Half of the changes are in the header, or in what it counts.
            let end = if n % 2 == 0 { 64 } else { bytes.len() };
            let at = 8 + random.below(end - 8);
            bytes[at] = random.below(256) as u8;
        }
        if n % 7 == 0 {
            bytes.truncate(random.below(bytes.len()));
        }
        if bytes.len() >= 64 {
            let sum = crc.of(&bytes[64..]);
            bytes[12..16].copy_from_slice(&sum.to_le_bytes());
        }
        let Ok(language) = Language::parse(&bytes) else { continue };
        loaded += 1;
        let classes = language.classes(&[' ', 'a', 'b', 'c', '\u{1F600}']);
        let mut state = language.start();
        for _ in 0..100 {
            let (symbol, _) = classes.symbols[1 + random.below(5)];
            language.cost(&state, symbol);
            state = language.after(&state, symbol);
        }
    }
    println!("{} damaged language models, {} of them loaded", COPIES, loaded);
}

fn made(n: usize, random: &mut Random) -> GreyPage {
    let side = |random: &mut Random| match random.below(4) {
        0 => 1 + random.below(40),
        _ => 1 + random.below(700),
    };
    let (width, height) = (side(random), side(random));
    let stride = width + random.below(3) * random.below(20);
    let dpi = [200, 200, 200, 300, 72, 0, 1, 1200][random.below(8)];
    let (low, high) = (random.below(256), random.below(256));
    let (period, across) = (2 + random.below(60), 2 + random.below(60));
    let mut pixels = vec![0u8; stride * height];
    for y in 0..height {
        for x in 0..width {
            pixels[y * stride + x] = match n % 5 {
                0 => low,
                1 => random.below(256),
                2 => [low, high][(y / period + x / across) % 2],
                3 => (low * x / width + high * y / height) / 2,
                // Something like text, on paper with noise.
                _ if y % period < period / 2 && random.below(2) == 0 => 40,
                _ => 230 - random.below(20),
            } as u8;
        }
    }
    GreyPage { width, height, stride, dpi, pixels }
}

fn check(page: &GreyPage, text: &PageText) {
    assert!((text.width, text.height) == (page.width, page.height));
    let mut block = 0;
    for line in &text.lines {
        assert!(line.block == block || line.block == block + 1, "a block's number is wrong");
        block = line.block;
        let words: Vec<&str> = line.words.iter().map(|word| word.text.as_str()).collect();
        assert!(!words.is_empty() && words.join(" ") == line.text, "words and text differ");
        for bounds in line.words.iter().map(|word| word.bounds).chain([line.bounds]) {
            let [left, top, right, bottom] = bounds;
            assert!(0 <= left && left <= right && right <= page.width as i32, "off the page");
            assert!(0 <= top && top <= bottom && bottom <= page.height as i32, "off the page");
        }
        for confidence in line.words.iter().map(|word| word.confidence).chain([line.confidence]) {
            assert!((0.0..=1.0).contains(&confidence), "a confidence is out of range");
        }
    }
}

/// Pages whose sizes don't fit their pixels, and one that is too large to read at full size.
fn broken_pages(models: &Models, work: &mut PageWork) {
    let sizes = [(0, 0, 0), (0, 5, 0), (5, 0, 5), (10, 10, 9), (10, 11, 10), (5, usize::MAX, 5)];
    for (width, height, stride) in sizes {
        let page = GreyPage { width, height, stride, dpi: 200, pixels: vec![200; 100] };
        assert!(read_page(models, &page, work).lines.is_empty(), "a broken page has text");
    }
    let (width, height) = (16_500, 40);
    let mut pixels = vec![230; width * height];
    for (i, pixel) in pixels.iter_mut().enumerate() {
        if (10..26).contains(&(i / width)) && i % 7 < 3 {
            *pixel = 20;
        }
    }
    let page = GreyPage { width, height, stride: width, dpi: 200, pixels };
    check(&page, &read_page(models, &page, work));
}
