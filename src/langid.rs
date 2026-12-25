// SPDX-License-Identifier: Apache-2.0

//! Tells the language of a text from its words. `train/netra/langid.py` is the plain version, and
//! describes the table. Nothing in the file is trusted.

use crate::crc::Crc;
use crate::weights::Error;

const MAGIC: [u8; 8] = *b"NETRALI1";
/// Magic, checksum, rows, and the number of languages.
const HEADER: usize = 20;
const ROWS: usize = 8192;
const NAME: usize = 4;
const MOST: usize = 64;
/// Stands for both ends of a word.
const END: u32 = 32;
/// Letters from here on are no Latin ones, and tell nothing.
const BEYOND: char = '\u{250}';
/// A text that another language makes likelier than English by more than this isn't English. It is
/// in sixteenths of a natural logarithm.
const FOREIGN: i64 = 256;
/// Threes of letters that a page in English has to have for that to be known.
const FEWEST: usize = 40;
const ENGLISH: &str = "en";

/// The languages where "1.º" and "n.º" have a raised letter, and no degree.
const ORDINALS: [&str; 3] = ["es", "it", "pt"];

/// For each three letters that follow each other in a word, how much likelier they are in each
/// language than in the others.
pub struct Languages {
    names: Vec<String>,
    english: usize,
    table: Vec<i8>,
}

/// The sums of a text for each language, and how many threes it has.
#[derive(Clone, Default)]
pub struct Evidence {
    pub sums: Vec<i64>,
    pub count: usize,
}

fn check(holds: bool, message: &'static str) -> Result<(), Error> {
    if holds { Ok(()) } else { Err(Error(message)) }
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Where three characters are in the table.
fn row_of(a: u32, b: u32, c: u32) -> usize {
    let (a, b) = (a.wrapping_mul(0x1F1F_1F1F), b.wrapping_mul(0x9E37_79B1));
    let mixed = a ^ b ^ c.wrapping_mul(0x85EB_CA77);
    let mixed = (mixed ^ (mixed >> 15)).wrapping_mul(0x2C1B_3C6D);
    (mixed >> 12) as usize % ROWS
}

/// "İ" becomes two characters, which count as an "i".
fn small(char: char) -> u32 {
    let mut low = char.to_lowercase();
    match (low.next(), low.next()) {
        (Some(one), None) => one as u32,
        _ => 'i' as u32,
    }
}

/// Letters that look alike are one for the reader. The page's language, the two characters before one
/// and the next one tell which it is.
pub fn respelled(language: &str, before: [char; 2], char: char, next: char) -> char {
    match (language, char) {
        ("ro", 'ş') => 'ș',
        ("ro", 'Ş') => 'Ș',
        ("ro", 'ţ') => 'ț',
        ("ro", 'Ţ') => 'Ț',
        ("is", 'Đ') => 'Ð',
        // "20 °C" has a degree.
        (_, '°')
            if ORDINALS.contains(&language)
                && matches!(before, ['0'..='9' | 'n' | 'N', '.'])
                && !next.is_alphanumeric() =>
        {
            'º'
        }
        _ => char,
    }
}

impl Languages {
    pub fn read(path: &str) -> Result<Languages, Error> {
        let Ok(bytes) = std::fs::read(path) else {
            return Err(Error("can't read the table of languages"));
        };
        Languages::parse(&bytes)
    }

    pub fn parse(bytes: &[u8]) -> Result<Languages, Error> {
        let is_ours = bytes.len() >= HEADER && bytes[..8] == MAGIC;
        check(is_ours, "languages: not a Netra table of languages")?;
        check(word(bytes, 12) as usize == ROWS, "languages: wrong number of rows")?;
        let count = word(bytes, 16) as usize;
        check((2..=MOST).contains(&count), "languages: wrong number of languages")?;
        let length = HEADER + count * (NAME + ROWS);
        check(bytes.len() == length, "languages: the file has the wrong length")?;
        let is_whole = Crc::new().of(&bytes[HEADER..]) == word(bytes, 8);
        check(is_whole, "languages: wrong checksum")?;
        let (names, table) = bytes[HEADER..].split_at(count * NAME);
        let names: Vec<String> = names
            .chunks_exact(NAME)
            .map(|name| name.iter().filter(|&&b| b != 0).map(|&b| b as char).collect())
            .collect();
        let is_plain = |name: &String| name.bytes().all(|b| b.is_ascii_lowercase());
        check(names.iter().all(is_plain), "languages: a name has other signs than letters")?;
        let Some(english) = names.iter().position(|name| name == ENGLISH) else {
            return Err(Error("languages: English is missing"));
        };
        Ok(Languages { names, english, table: table.iter().map(|&b| b as i8).collect() })
    }

    pub fn has(&self, name: &str) -> bool {
        self.names.iter().any(|known| known == name)
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Adds a text to the evidence. Digits and signs end words, and count for nothing, and so do
    /// lone letters: in formulas and tables there are many.
    pub fn add(&self, text: impl Iterator<Item = char>, evidence: &mut Evidence) {
        let count = self.names.len();
        evidence.sums.resize(count, 0);
        // The last letters of the word so far, and how many it has. The first three with an end is
        // only counted once the word has a second letter.
        let (mut before, mut last, mut letters) = (END, END, 0);
        for char in text.chain(std::iter::once(' ')) {
            let is_latin = char < BEYOND && char.is_alphabetic();
            let code = if is_latin { small(char) } else { END };
            if code == END && letters < 2 {
                (before, last, letters) = (END, END, 0);
                continue;
            }
            if letters > 0 {
                let from = row_of(before, last, code) * count;
                let row = &self.table[from..from + count];
                for (sum, &more) in evidence.sums.iter_mut().zip(row) {
                    *sum += more as i64;
                }
                evidence.count += 1;
            }
            (before, last, letters) =
                if code == END { (END, END, 0) } else { (last, code, letters + 1) };
        }
    }

    /// How much likelier the likeliest other language is than English.
    pub fn foreign(&self, evidence: &Evidence) -> i64 {
        let others = evidence.sums.iter().enumerate().filter(|&(i, _)| i != self.english);
        let most = others.map(|(_, &sum)| sum).max().unwrap_or(0);
        most - evidence.sums.get(self.english).copied().unwrap_or(0)
    }

    pub fn is_foreign(&self, evidence: &Evidence) -> bool {
        self.foreign(evidence) > FOREIGN
    }

    /// The language of a page, or nothing if it has too few letters to tell.
    pub fn name(&self, evidence: &Evidence) -> &str {
        if !self.is_foreign(evidence) {
            return if evidence.count >= FEWEST { ENGLISH } else { "" };
        }
        let mut best = 0;
        for (i, &sum) in evidence.sums.iter().enumerate() {
            if sum > evidence.sums[best] {
                best = i;
            }
        }
        &self.names[best]
    }
}
