// SPDX-License-Identifier: Apache-2.0

//! How the reader of Hindi writes. It gives one class for each printed shape, from left to right, and
//! `spell` puts these into the order of Unicode. `train/netra/devanagari.py` is the plain version, and
//! says which shapes there are.

use crate::ctc::Char;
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
const LONG: usize = 20;
/// So many of ten columns with ink are below such strokes.
const HEADED: usize = 4;
const INKED: f32 = 0.35;

pub fn is_devanagari(char: char) -> bool {
    ('\u{900}'..'\u{980}').contains(&char)
}

/// The consonant that joins the next one as this shape.
fn joined(shape: char) -> Option<char> {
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

/// Whether a line hangs from a headline, as words in Devanagari do. Other scripts and rules do so at
/// times.
pub fn has_headline(crop: &Plane) -> bool {
    if crop.h < FOOT {
        return false;
    }
    let is_inked = |y: usize, x: usize| crop.row(y)[x] >= INKED;
    let count = (0..crop.w).filter(|&x| (HEADLINE.start..FOOT).any(|y| is_inked(y, x))).count();
    let mut longest = 0;
    for y in HEADLINE {
        let (mut run, mut sum) = (0, 0);
        for x in 0..=crop.w {
            if x < crop.w && (is_inked(y, x) || is_inked(y + 1, x)) {
                run += 1;
                continue;
            }
            if run >= LONG {
                sum += run;
            }
            run = 0;
        }
        longest = longest.max(sum);
    }
    longest > 0 && 10 * longest >= HEADED * count
}
