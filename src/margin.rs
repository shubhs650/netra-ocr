// SPDX-License-Identifier: Apache-2.0

//! The numbers that laws in draft, court papers and manuscripts have before every line, or before
//! every fifth. They are no part of the text, and would cut each sentence at each line.

use crate::hyphens::mark_joints;
use crate::language::Language;
use crate::order::Box;
use crate::page::{Kind, Line, PageText, join};

/// So many lines have to have a number.
const LEAST: usize = 10;
/// This share of the numbers has to go up in steps of the same size.
const IN_STEP: f64 = 0.8;
/// So many of the numbered lines have to go on with a small letter. Those of a list or a table with
/// numbers start with a capital, or with a number.
const SMALL: f64 = 0.3;
/// How far the numbers may be from being aligned, in heights of a line.
const ALIGNED: f64 = 0.7;

struct Mark {
    line: usize,
    number: usize,
    x0: f64,
    x1: f64,
}

/// The page without the numbers of its lines, if it has any. No line gets another place in the list,
/// and one that is only a number counts as a page number.
pub fn without_line_numbers(page: &PageText, language: Option<&Language>) -> Option<PageText> {
    let marks = marks(&page.lines);
    if marks.len() < LEAST {
        return None;
    }
    let step = |pair: &[Mark]| pair[1].number.wrapping_sub(pair[0].number);
    let is_in_step = |size: usize| {
        let count = marks.windows(2).filter(|&pair| step(pair) == size).count();
        count as f64 >= IN_STEP * (marks.len() - 1) as f64
    };
    if !is_in_step(1) && !is_in_step(5) {
        return None;
    }
    let small = marks.iter().filter(|mark| goes_on_small(&page.lines, mark)).count();
    if (small as f64) < SMALL * marks.len() as f64 {
        return None;
    }

    let mut page = page.clone();
    for mark in &marks {
        let line = &mut page.lines[mark.line];
        if line.words.len() == 1 {
            line.kind = Kind::PageNumber;
            continue;
        }
        line.words.remove(0);
        let words: Vec<&str> = line.words.iter().map(|word| word.text.as_str()).collect();
        line.text = words.join(" ");
        line.place.x0 = line.words[0].extent.0;
        line.bounds = line.words.iter().map(|word| word.bounds).reduce(join).unwrap_or_default();
    }
    for line in &mut page.lines {
        line.joint = None;
    }
    let boxes: Vec<Box> = page.lines.iter().map(|line| line.place).collect();
    mark_joints(&mut page.lines, &boxes, language, &page.language);
    Some(page)
}

/// The numbers at the left end of the text, from top to bottom.
fn marks(lines: &[Line]) -> Vec<Mark> {
    let mut marks: Vec<Mark> = Vec::new();
    for (line, own) in lines.iter().enumerate().filter(|(_, line)| line.kind == Kind::Body) {
        let Some(word) = own.words.first() else { continue };
        let is_number = word.text.len() <= 4 && word.text.bytes().all(|byte| byte.is_ascii_digit());
        if let Some(number) = word.text.parse().ok().filter(|_| is_number) {
            marks.push(Mark { line, number, x0: word.extent.0, x1: word.extent.1 });
        }
    }
    if marks.is_empty() {
        return marks;
    }
    let middle = |mut values: Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    let left = middle(marks.iter().map(|mark| mark.x0).collect());
    let right = middle(marks.iter().map(|mark| mark.x1).collect());
    marks.retain(|mark| {
        let room = ALIGNED * lines[mark.line].place.height;
        (mark.x0 - left).abs() < room || (mark.x1 - right).abs() < room
    });
    marks.sort_by(|a, b| lines[a.line].place.y.total_cmp(&lines[b.line].place.y));
    marks
}

/// Whether the text after a number starts with a small letter. It may be a line of its own.
fn goes_on_small(lines: &[Line], mark: &Mark) -> bool {
    let own = &lines[mark.line];
    let is_small = |text: &str| text.starts_with(char::is_lowercase);
    if let Some(word) = own.words.get(1) {
        return is_small(&word.text);
    }
    let beside = lines.iter().filter(|line| {
        (line.place.y - own.place.y).abs() < 0.5 * own.place.height && line.place.x0 > mark.x1
    });
    let next = beside.min_by(|a, b| a.place.x0.total_cmp(&b.place.x0));
    next.is_some_and(|line| is_small(&line.text))
}
