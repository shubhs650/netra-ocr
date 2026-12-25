// SPDX-License-Identifier: Apache-2.0

//! Finds the words that a line's end splits, and whether their hyphen stays.
//!
//! "repre-" and "sentatives" are one word without the hyphen, "long-" and "term" keep it, and in
//! "pre- and post-war" nothing is split. What the language model expects tells them apart.
//!
//! `train/netra/hyphens.py` is the plain version, and gives the same results.

use crate::language::{Language, State};
use crate::order::Box;
use crate::page::{Joint, Kind, Line};

/// A hyphen goes if 4 * cost with it + 2 * cost with a space - 5 * cost without either is above
/// this, in sixteenths.
const LEAST_GAIN: i32 = 256;
/// Characters of the line before that the language model sees.
const CONTEXT: usize = 8;
/// Signs before and after a hyphen that joins, as in names of chemicals.
const CLOSED: &str = ")]°";
const OPEN: &str = "([";
/// After "pre-", as in "pre- and post-war", in any language.
const NOT_SPLIT: [&str; 3] = ["and", "or", "to"];

/// The same in single languages.
fn not_split_in(name: &str) -> &'static [&'static str] {
    match name {
        "de" => &["und", "oder", "bzw.", "sowie"],
        "nl" => &["en", "of"],
        "da" | "no" => &["og", "eller"],
        "sv" => &["och", "eller"],
        "is" => &["og", "eða"],
        "fi" => &["ja", "tai", "sekä"],
        "et" => &["ja", "või", "ning"],
        "hu" => &["és", "vagy"],
        _ => &[],
    }
}

/// Finds for each body line the one that has the other half of its last word. The boxes are those
/// of the lines on the upright page, and `name` is that of its language, if it is known.
pub fn mark_joints(lines: &mut [Line], boxes: &[Box], language: Option<&Language>, name: &str) {
    let mut taken = vec![false; lines.len()];
    for i in 0..lines.len() {
        let (line, place) = (&lines[i], &boxes[i]);
        if line.kind != Kind::Body || !line.text.ends_with('-') {
            continue;
        }
        // The next line of its block that is below it, or the first one of the next block.
        let after = |&j: &usize| lines[j].kind == Kind::Body;
        let is_below = |&j: &usize| {
            let other = &boxes[j];
            lines[j].block == line.block
                && other.y > place.y + 0.5 * place.height
                && other.x0 < place.x1
                && other.x1 > place.x0
        };
        let below = (i + 1..lines.len()).filter(after).find(is_below);
        let is_other = |&j: &usize| lines[j].block != line.block;
        let found = below.or_else(|| (i + 1..lines.len()).filter(after).find(is_other));
        let Some(j) = found.filter(|&j| !taken[j]) else {
            continue;
        };
        let is_near = below.is_some();
        if let Some(keeps_hyphen) = joins(&line.text, &lines[j].text, is_near, language, name) {
            taken[j] = true;
            lines[i].joint = Some(Joint { line: j, keeps_hyphen });
        }
    }
}

/// Whether a line that ends in a hyphen and the next one share a word: `None` if they don't, and
/// otherwise whether its hyphen stays.
fn joins(
    one: &str,
    two: &str,
    is_same_block: bool,
    language: Option<&Language>,
    name: &str,
) -> Option<bool> {
    let first = &one[..one.len() - 1];
    let end = first.chars().next_back()?;
    let start = two.chars().next()?;
    if !end.is_alphanumeric() && !CLOSED.contains(end)
        || !start.is_alphanumeric() && !OPEN.contains(start)
    {
        return None;
    }
    let last_word = one.rsplit(' ').next().unwrap_or("");
    let next_word = two.split(' ').next().unwrap_or("");
    let is_single = NOT_SPLIT.contains(&next_word) || not_split_in(name).contains(&next_word);
    if is_single || next_word.contains("://") {
        return None;
    }
    // The letters that it starts with, and what comes after them.
    let letters: String = two.chars().take_while(|c| c.is_alphabetic()).collect();
    let mut second = letters.clone();
    second.push(two[letters.len()..].chars().next().unwrap_or(' '));
    if start.is_lowercase() {
        let is_address = ["://", "www.", "@"].iter().any(|sign| last_word.contains(sign));
        return Some(!end.is_alphabetic() || is_address || !drops_hyphen(first, &second, language));
    }
    // Numbers with dashes under each other are often marks on an axis.
    if !is_same_block || !one.contains(' ') {
        return None;
    }
    // "COVID-" and "19", "Smith-" and "Jones", but "REPRE-" and "SENTATIVES".
    let is_upper = |text: &str| {
        text.chars().any(|c| c.is_uppercase()) && !text.chars().any(|c| c.is_lowercase())
    };
    let is_capital = letters.chars().count() > 1
        && is_upper(&letters)
        && is_upper(&first.chars().rev().take(2).collect::<String>())
        && end.is_alphabetic();
    if is_capital && !one.chars().any(|c| c.is_lowercase()) {
        return Some(!drops_hyphen(&first.to_lowercase(), &second.to_lowercase(), language));
    }
    Some(true)
}

fn drops_hyphen(first: &str, second: &str, language: Option<&Language>) -> bool {
    language.is_none_or(|language| gain(first, second, language) > LEAST_GAIN)
}

/// How much better two halves are as one word than as two. The first one comes with what is
/// before it, and the second one with the character after it.
pub fn gain(first: &str, second: &str, language: &Language) -> i32 {
    let count = first.chars().count();
    let mut state = language.start();
    for char in first.chars().skip(count.max(CONTEXT) - CONTEXT) {
        state = language.after(&state, language.symbol(char).0);
    }
    let cost = |sign: &str| cost(language, state, sign.chars().chain(second.chars()));
    4 * cost("-") + 2 * cost(" ") - 5 * cost("")
}

fn cost(language: &Language, mut state: State, text: impl Iterator<Item = char>) -> i32 {
    let mut total = 0;
    for char in text {
        let (symbol, own) = language.symbol(char);
        total += language.cost(&state, symbol) + own as i32;
        state = language.after(&state, symbol);
    }
    total
}

/// The block and the text of each body line, where the first half of a split word gets the second
/// one.
pub fn body_lines(lines: &[Line]) -> Vec<(usize, String)> {
    // The first word of a line may have gone to the line before.
    let mut is_moved = vec![false; lines.len()];
    let mut out = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let words = line.text.split(' ').skip(is_moved[i] as usize);
        let mut text = words.collect::<Vec<&str>>().join(" ");
        if line.kind != Kind::Body || text.is_empty() {
            continue;
        }
        let mut joint = line.joint;
        while let Some(Joint { line: next, keeps_hyphen }) = joint {
            if !keeps_hyphen {
                text.pop();
            }
            let mut rest = lines[next].text.split(' ');
            text.push_str(rest.next().unwrap_or(""));
            is_moved[next] = true;
            // A line of one word may be split again.
            joint = if rest.next().is_none() { lines[next].joint } else { None };
        }
        out.push((line.block, text));
    }
    out
}
