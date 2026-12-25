// SPDX-License-Identifier: Apache-2.0

//! How the reader of Hindi and Marathi writes. It gives one class for each printed shape, from left to right, and
//! `spell` puts these into the order of Unicode. `train/netra/devanagari.py` is the plain version, and
//! says which shapes there are.

use crate::ctc::Char;
use crate::page::PageText;
use crate::tensor::Plane;

/// All consonants. The last ones have a dot below.
const FULL: [char; 42] = [
    'क', 'ख', 'ग', 'घ', 'ङ', 'च', 'छ', 'ज', 'झ', 'ञ', 'ट', 'ठ', 'ड', 'ढ', 'ण', 'त', 'थ', 'द', 'ध',
    'न', 'प', 'फ', 'ब', 'भ', 'म', 'य', 'र', 'ल', 'व', 'श', 'ष', 'स', 'ह', 'ळ', '\u{958}',
    '\u{959}', '\u{95A}', '\u{95B}', '\u{95C}', '\u{95D}', '\u{95E}', '\u{95F}',
];
/// The last ones without their dot, as Unicode wants them.
const UNDOTTED: [char; 8] = ['क', 'ख', 'ग', 'ज', 'ड', 'ढ', 'फ', 'य'];
/// Those that join the next one are private characters from here on, in the same order.
const JOINED: u32 = 0xE900;
/// The hook over a syllable that starts with र्.
pub const HOOK: char = '\u{E940}';
/// The shape of र् before य and ह in Marathi, which Unicode writes as ऱ्.
const LASH: char = '\u{E941}';
const SHORT_I: char = '\u{93F}';
const HALANT: char = '\u{94D}';
const NUKTA: char = '\u{93C}';
/// The signs of vowels that follow their consonant in print, too.
const SIGNS: [char; 11] = [
    '\u{93E}', '\u{940}', '\u{941}', '\u{942}', '\u{943}', '\u{945}', '\u{947}', '\u{948}',
    '\u{949}', '\u{94B}', '\u{94C}',
];

/// Rows of a line's crop that the headline can be in, and the end of those with letters.
const HEADLINE: std::ops::Range<usize> = 5..15;
const FOOT: usize = 28;
/// Columns. No letter of another script has a stroke as long as this.
pub const LONG: usize = 20;
/// With space between the letters, the headline has gaps. Few letters of other scripts are so wide.
pub const SPACED: usize = 13;
/// So many of ten columns with ink are below such strokes.
const HEADED: usize = 4;
/// Columns with ink. Many marks in drawings look like one letter.
const SHORTEST: usize = 50;
/// Where the letters hang below the headline, and how often a row changes there between ink and paper in
/// 32 columns.
const HANGING: std::ops::Range<usize> = 9..15;
const FEWEST_CHANGES: usize = 4;
const MOST_CHANGES: usize = 11;
const INKED: f32 = 0.35;

/// Words that say what a line is, and what they are in English.
const NAMES: [(&str, &str); 7] = [
    ("\u{91A}\u{93F}\u{924}\u{94D}\u{930}", "figure"),
    ("\u{906}\u{915}\u{943}\u{924}\u{93F}", "figure"),
    ("\u{906}\u{915}\u{943}\u{924}\u{940}", "figure"),
    ("\u{924}\u{93E}\u{932}\u{93F}\u{915}\u{93E}", "table"),
    ("\u{938}\u{93E}\u{930}\u{923}\u{940}", "table"),
    ("\u{924}\u{915}\u{94D}\u{924}\u{93E}", "table"),
    ("\u{92A}\u{943}\u{937}\u{94D}\u{920}", "page"),
];

/// The languages that the reader knows.
pub const LANGUAGES: [&str; 2] = ["hi", "mr"];
/// Frequent words of Hindi and of Marathi that the other language doesn't have, or rarely, and how many
/// words of Marathi end. No word of Hindi has a ळ.
const HINDI_WORDS: [&str; 31] = [
    "है", "हैं", "के", "में", "से", "और", "को", "कि", "भी", "यह", "वह", "पर", "नहीं", "था", "थे", "थी", "ने", "इस", "उस", "का", "की", "वे", "हम", "मैं", "एक", "ही", "तो", "कर", "कुछ", "कोई", "हो",
];
const MARATHI_WORDS: [&str; 32] = [
    "आहे", "आहेत", "आणि", "मी", "मला", "त्या", "ती", "असे", "अशी", "अशा", "नाही", "होते", "होता", "होती", "काय", "पण", "आपण", "म्हणजे", "व", "हे", "हा", "हें", "तर", "नाहीं", "असें", "तें", "केला", "केली", "केले", "झाला", "झाली", "झाले",
];
const MARATHI_ENDS: [&str; 12] = [
    "च्या", "ून", "चे", "ची", "चा", "ांना", "ामध्ये", "ांनी", "ात", "तील", "णे", "ला",
];

/// Which of its languages a text in Devanagari is in.
pub fn language_of<L: Iterator<Item = char>>(lines: Vec<L>) -> &'static str {
    let (mut hindi, mut marathi) = (0, 0);
    let mut word = String::new();
    for line in lines {
        for char in line.chain(std::iter::once(' ')) {
            if is_in_word(char) {
                word.push(char);
                continue;
            }
            // Each character has three bytes, and an end follows at least two.
            let ends = |end: &&str| word.len() > end.len() + 3 && word.ends_with(*end);
            hindi += HINDI_WORDS.contains(&word.as_str()) as usize;
            let is_marathi = MARATHI_WORDS.contains(&word.as_str())
                || word.contains('ळ')
                || MARATHI_ENDS.iter().any(ends);
            marathi += is_marathi as usize;
            word.clear();
        }
    }
    LANGUAGES[(marathi > hindi) as usize]
}

pub fn is_devanagari(char: char) -> bool {
    ('\u{900}'..'\u{980}').contains(&char)
}

/// Whether it is a letter or a sign on one.
pub fn is_in_word(char: char) -> bool {
    is_devanagari(char) && !matches!(char, '\u{964}'..='\u{970}')
}

fn plain_char(char: char) -> char {
    match char {
        '\u{964}' | '\u{965}' => '.',
        '\u{966}'..='\u{96F}' => (b'0' + (char as u32 - 0x966) as u8) as char,
        _ if is_in_word(char) => FULL[0],
        _ => char,
    }
}

/// The text for what only knows English: with a dot at the end of a sentence, our digits, and any letter
/// for a letter or a sign. It tells headings, lists, tables and the numbers of pages from the rest.
pub fn plain(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (i, word) in text.split(' ').enumerate() {
        out.push_str(if i > 0 { " " } else { "" });
        let rest =
            |name: &str| word.strip_prefix(name).filter(|rest| !rest.starts_with(is_in_word));
        let found = NAMES.iter().find_map(|(name, english)| Some((*english, rest(name)?)));
        let (start, rest) = found.unwrap_or(("", word));
        out.push_str(start);
        out.extend(rest.chars().map(plain_char));
    }
    out
}

/// A page with Devanagari with such texts.
pub fn plain_page(page: &PageText) -> Option<PageText> {
    if !page.lines.iter().any(|line| line.text.chars().any(is_devanagari)) {
        return None;
    }
    let mut page = page.clone();
    for line in &mut page.lines {
        line.text = plain(&line.text);
        line.words.iter_mut().for_each(|word| word.text = plain(&word.text));
    }
    Some(page)
}

/// The consonant that joins the next one as this shape.
fn joined(shape: char) -> Option<char> {
    if shape == LASH {
        return Some('\u{931}');
    }
    FULL.get((shape as u32).checked_sub(JOINED)? as usize).copied()
}

/// Adds what a shape stands for. All its characters have the shape's place.
fn add(shape: Char, out: &mut Vec<Char>) {
    let mut put = |char: char| out.push(Char { char, ..shape });
    if shape.char == HOOK {
        put('र');
        put(HALANT);
        return;
    }
    let half = joined(shape.char);
    let char = half.unwrap_or(shape.char);
    match (char as u32).checked_sub(0x958).and_then(|dotted| UNDOTTED.get(dotted as usize)) {
        Some(&undotted) => {
            put(undotted);
            put(NUKTA);
        }
        None => put(char),
    }
    if half.is_some() {
        put(HALANT);
    }
}

/// Turns the shapes of a line into its text. Doubtful words may have a hook or a ि without a
/// consonant.
pub fn spell(chars: &mut Vec<Char>) {
    let given = std::mem::take(chars);
    let is =
        |i: usize, test: &dyn Fn(char) -> bool| given.get(i).is_some_and(|shape| test(shape.char));
    let mut i = 0;
    while i < given.len() {
        let start = i;
        let has_first = given[i].char == SHORT_I;
        i += has_first as usize;
        let from = i;
        while is(i, &|char| joined(char).is_some()) {
            i += 1;
        }
        let first = &given[start..from];
        if !is(i, &|char| FULL.contains(&char)) {
            // This is no syllable, or a word that ends in a halant.
            if i == start {
                i += 1;
            }
            given[from..i].iter().chain(first).for_each(|&shape| add(shape, chars));
            continue;
        }
        i += 1;
        let signs = i;
        while is(i, &|char| SIGNS.contains(&char)) {
            i += 1;
        }
        let end = i;
        i += is(i, &|char| char == HOOK) as usize;
        let parts = [&given[end..i], &given[from..signs], first, &given[signs..end]];
        parts.into_iter().flatten().for_each(|&shape| add(shape, chars));
    }
}

/// Whether a line hangs from a headline whose parts have so many columns, as words in Devanagari do. In
/// drawings, other marks do so at times, but few have as many strokes side by side.
pub fn has_headline(crop: &Plane, least: usize) -> bool {
    if crop.h < HEADLINE.end + HANGING.end {
        return false;
    }
    let is_inked = |y: usize, x: usize| crop.row(y)[x] >= INKED;
    let count = (0..crop.w).filter(|&x| (HEADLINE.start..FOOT).any(|y| is_inked(y, x))).count();
    let (mut longest, mut changes) = (0, 0);
    let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
    for y in HEADLINE {
        runs.clear();
        let mut start = 0;
        for x in 0..=crop.w {
            if x < crop.w && (is_inked(y, x) || is_inked(y + 1, x)) {
                continue;
            }
            if x - start >= least {
                runs.push(start..x);
            }
            start = x + 1;
        }
        let total: usize = runs.iter().map(|run| run.len()).sum();
        if total <= longest {
            continue;
        }
        longest = total;
        changes = 0;
        for run in &runs {
            for below in y + HANGING.start..y + HANGING.end {
                let is_change = |x: &usize| is_inked(below, *x) != is_inked(below, x - 1);
                changes += (run.start + 1..run.end).filter(is_change).count();
            }
        }
    }
    let area = longest * HANGING.len();
    let has_letters = FEWEST_CHANGES * area <= 32 * changes && 32 * changes <= MOST_CHANGES * area;
    count >= SHORTEST && 10 * longest >= HEADED * count && has_letters
}
