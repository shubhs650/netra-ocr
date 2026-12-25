// SPDX-License-Identifier: Apache-2.0

//! Tells running heads, footers and page numbers from the body of a page. It goes by the place,
//! the spacing and the look of the rows at the top and the bottom. `train/netra/heads.py` is the
//! plain version, and `train/fit_heads.py` finds the points.

use crate::devanagari::{is_devanagari, plain};
use crate::order::Box;
use crate::page::{Kind, Line, PageText};
use std::borrow::Cow;

/// A smaller image is only a part of a page. In rows, and in heights of its lines.
const FEWEST_ROWS: usize = 5;
const LEAST_HEIGHT: f64 = 25.0;
/// Rows at an edge that can be a running head or a footer.
const DEEPEST: usize = 4;
/// Characters of a line that shows how wide the text is.
const LONG: usize = 12;
/// Between the centers of lines in one row, in heights.
const SAME_ROW: f64 = 0.6;

const FEATURES: usize = 27;
/// What a row gets for each of its features as the outermost row at the top, and at the bottom,
/// that isn't taken yet. It needs more than 0 in all. The gap is the distance to the next row
/// towards the body in heights, and the pitch is the usual distance between lines.
const POINTS: [(i32, i32); FEATURES] = [
    (-35, -45), // always
    (7, 7),     // gap over 1.5
    (-2, 9),    // gap over 2
    (3, 6),     // gap over 3.5
    (16, -2),   // gap over 1.2 pitches
    (4, 5),     // gap over 1.5 pitches
    (8, 9),     // a later gap over 2
    (8, 3),     // a later gap over 3
    (27, 21),   // only a number
    (13, 12),   // a number in the middle
    (9, 1),     // a number at an end
    (12, 7),    // several lines
    (2, 5),     // under 0.3 wide
    (-4, 9),    // under 0.6 wide
    (-1, -6),   // over 0.9 wide
    (13, 1),    // capitals
    (15, 9),    // small
    (-8, -3),   // large
    (-2, -12),  // starts small
    (-3, -11),  // ends in a mark
    (10, 14),   // within 0.08
    (10, 8),    // within 0.13
    (-23, -16), // beyond 0.2
    (-10, -10), // second or later
    (-11, -5),  // over 9 words
    (-9, 0),    // a caption
    (11, 17),   // signs
];
const SIGNS: [&str; 11] = [
    "©",
    "doi",
    "www.",
    "http",
    ".org",
    "vol.",
    "page",
    "et al",
    "journal",
    "copyright",
    "manuscript",
];
const CAPTIONS: &str = "\
    fig table chart plate scheme abb. tabelle tableau tabla tabela tabella tabell tablica tabulka \
    obr. rys.";
/// What stands beside a page's number in some languages, as in "Page 3 of 12".
const PAGE_WORDS: &str = "\
    page of p seite von s sur página pagina pág pag pàgina de di van blz strona str z strana oldal \
    din stranica stran od sida side av af sivu lk lpp psl sayfa leathanach";

/// The kinds of the lines with these boxes and texts, on an upright page that reaches from `top`
/// to `bottom`.
pub fn find_kinds(boxes: &[Box], texts: &[&str], top: f64, bottom: f64) -> Vec<Kind> {
    let mut kinds = vec![Kind::Body; boxes.len()];
    if boxes.len() < FEWEST_ROWS || texts.len() != boxes.len() {
        return kinds;
    }
    let texts: Vec<Cow<str>> = texts.iter().map(|text| in_latin(text)).collect();
    let edges = Edges::new(boxes, &texts, top, bottom);
    let count = edges.rows.len();
    if count < FEWEST_ROWS || bottom - top < LEAST_HEIGHT * edges.height {
        return kinds;
    }
    // At least one row is left for the body.
    let most = DEEPEST.min((count - 1) / 2);
    for is_top in [true, false] {
        for k in 0..most {
            if edges.points(is_top, k) <= 0 {
                break;
            }
            for &i in &edges.rows[if is_top { k } else { count - 1 - k }] {
                kinds[i] = if is_page_number(&texts[i]) {
                    Kind::PageNumber
                } else if is_top {
                    Kind::Header
                } else {
                    Kind::Footer
                };
            }
        }
    }
    kinds
}

fn in_latin(text: &str) -> Cow<'_, str> {
    if text.chars().any(is_devanagari) { Cow::Owned(plain(text)) } else { Cow::Borrowed(text) }
}

/// The boxes of a page's lines, if they are upright.
pub fn upright_boxes(page: &PageText) -> Vec<Box> {
    let upright = |line: &Line| {
        let [x0, y0, x1, y1] = line.bounds.map(|v| v as f64);
        Box { x0, x1, y: (y0 + y1) / 2.0, height: (y1 - y0).max(1.0) }
    };
    page.lines.iter().map(upright).collect()
}

/// Does this for a page whose lines have these boxes.
pub fn mark_heads(page: &mut PageText, boxes: &[Box]) {
    let texts: Vec<&str> = page.lines.iter().map(|line| line.text.as_str()).collect();
    let kinds = find_kinds(boxes, &texts, 0.0, page.height as f64);
    for (line, kind) in page.lines.iter_mut().zip(kinds) {
        line.kind = kind;
    }
}

/// What all rows of a page are compared with.
struct Edges<'a> {
    boxes: &'a [Box],
    texts: &'a [Cow<'a, str>],
    top: f64,
    bottom: f64,
    /// The lines side by side, from the top.
    rows: Vec<Vec<usize>>,
    centers: Vec<f64>,
    height: f64,
    width: f64,
    /// Twice the middle of the text.
    middle: f64,
    pitch: f64,
}

impl<'a> Edges<'a> {
    fn new(boxes: &'a [Box], texts: &'a [Cow<'a, str>], top: f64, bottom: f64) -> Edges<'a> {
        let mut downwards: Vec<usize> = (0..boxes.len()).collect();
        downwards.sort_by(|&a, &b| boxes[a].y.total_cmp(&boxes[b].y).then(a.cmp(&b)));
        let rows = rows(boxes, &downwards);
        let center =
            |row: &Vec<usize>| row.iter().map(|&i| boxes[i].y).sum::<f64>() / row.len() as f64;
        let centers = rows.iter().map(center).collect();
        let lengths: Vec<usize> = texts.iter().map(|text| text.chars().count()).collect();
        let heights = boxes.iter().zip(&lengths).map(|(b, n)| (b.height, (n / 10).max(1)));
        let height = middle(heights.collect());
        let has_long = lengths.iter().any(|&n| n > LONG);
        let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
        for (line, &n) in boxes.iter().zip(&lengths) {
            if n > LONG || !has_long {
                (x0, x1) = (x0.min(line.x0), x1.max(line.x1));
            }
        }
        let pitch = pitch(boxes, &downwards, height);
        let (width, middle) = ((x1 - x0).max(1.0), x0 + x1);
        Edges { boxes, texts, top, bottom, rows, centers, height, width, middle, pitch }
    }

    /// Of the row that is number `k` from an edge.
    fn points(&self, is_top: bool, k: usize) -> i32 {
        let has = self.features(is_top, k);
        let points = has.iter().zip(&POINTS).filter(|(has, _)| **has);
        points.map(|(_, &(top, bottom))| if is_top { top } else { bottom }).sum()
    }

    fn features(&self, is_top: bool, k: usize) -> [bool; FEATURES] {
        let n = self.rows.len();
        let nth = |k: usize| if is_top { k } else { n - 1 - k };
        let row = &self.rows[nth(k)];
        // The distances from this row to the next ones towards the body.
        let center = |j: usize| self.centers[nth(k + j)];
        let gap_after = |j: usize| (center(j + 1) - center(j)).abs() / self.height;
        let count = 3.min(n - 1 - k);
        let gap = if count > 0 { gap_after(0) } else { 0.0 };
        let later = (1..count).map(gap_after).fold(0.0, f64::max);
        let pitch = self.pitch / self.height;
        let heights = row.iter().map(|&i| (self.boxes[i].height, 1)).collect();
        let height = middle(heights) / self.height;
        let widths = row.iter().map(|&i| self.boxes[i].x1 - self.boxes[i].x0);
        let width = widths.sum::<f64>() / self.width;
        let away = if is_top { center(0) - self.top } else { self.bottom - center(0) };
        let away = away / (self.bottom - self.top);
        let texts: Vec<&str> = row.iter().map(|&i| &*self.texts[i]).collect();
        let text = texts.join(" ");
        let words: Vec<&str> = text.split_whitespace().collect();
        let small: String = text.chars().flat_map(|c| c.to_lowercase()).collect();
        let only = is_only_number(&words);
        let (first, last) = (self.boxes[row[0]].x0, self.boxes[row[row.len() - 1]].x1);
        let is_end = |word: Option<&&str>| {
            word.is_some_and(|word| is_digits(bare(word)) && bare(word).len() <= 5)
        };
        let letters = text.chars().filter(|c| c.is_alphabetic()).count();
        let capitals = text.chars().filter(|c| c.is_uppercase()).count();
        let end = text.chars().next_back().unwrap_or(' ');
        let has_later = |least: f64| gap <= 2.0 && later > least && later > 1.4 * pitch;
        [
            true,
            gap > 1.5,
            gap > 2.0,
            gap > 3.5,
            gap > 1.2 * pitch,
            gap > 1.5 * pitch,
            has_later(2.0),
            has_later(3.0),
            only,
            only && (first + last - self.middle).abs() < 0.2 * self.width,
            !only && (is_end(words.first()) || is_end(words.last())),
            row.len() > 1,
            width < 0.3,
            width < 0.6,
            width > 0.9,
            letters > 3 && capitals as f64 > 0.8 * letters as f64,
            height < 0.88,
            height > 1.2,
            text.chars().next().is_some_and(|c| c.is_lowercase()),
            matches!(end, '.' | ',' | ';' | ':') || !only && end == '-',
            away < 0.08,
            away < 0.13,
            away > 0.2,
            k > 0,
            words.len() > 9,
            CAPTIONS.split(' ').any(|start| small.starts_with(start)),
            SIGNS.iter().any(|sign| small.contains(sign)) || words.iter().any(|word| is_year(word)),
        ]
    }
}

fn rows(boxes: &[Box], downwards: &[usize]) -> Vec<Vec<usize>> {
    let mut rows: Vec<Vec<usize>> = Vec::new();
    for &i in downwards {
        if let Some(row) = rows.last_mut() {
            let first = &boxes[row[0]];
            if boxes[i].y - first.y < SAME_ROW * first.height {
                row.push(i);
                continue;
            }
        }
        rows.push(vec![i]);
    }
    for row in &mut rows {
        row.sort_by(|&a, &b| boxes[a].x0.total_cmp(&boxes[b].x0).then(a.cmp(&b)));
    }
    rows
}

/// From a line to the next one below it, in the usual case.
fn pitch(boxes: &[Box], downwards: &[usize], height: f64) -> f64 {
    let mut steps = Vec::new();
    for (n, &i) in downwards.iter().enumerate() {
        let a = &boxes[i];
        let is_below = |b: &Box| {
            let shared = a.x1.min(b.x1) - a.x0.max(b.x0);
            b.y - a.y > 0.5 * height && shared > 0.5 * (a.x1 - a.x0).min(b.x1 - b.x0)
        };
        if let Some(&j) = downwards[n + 1..].iter().find(|&&j| is_below(&boxes[j])) {
            steps.push((boxes[j].y - a.y, 1));
        }
    }
    middle(steps)
}

/// The median of values that count several times each: the lower one of two.
fn middle(mut values: Vec<(f64, usize)>) -> f64 {
    values.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = values.iter().map(|value| value.1).sum::<usize>().div_ceil(2);
    let mut seen = 0;
    for (value, count) in values {
        seen += count;
        if seen >= half {
            return value;
        }
    }
    0.0
}

/// The word without the marks around it.
fn bare(word: &str) -> &str {
    word.trim_matches(|c: char| !c.is_alphanumeric())
}

fn is_digits(word: &str) -> bool {
    !word.is_empty() && word.bytes().all(|b| b.is_ascii_digit())
}

fn is_year(word: &str) -> bool {
    let word = bare(word);
    word.len() == 4 && is_digits(word) && (word.starts_with("19") || word.starts_with("20"))
}

/// Such as 12, (iv) or 7.
fn is_number(word: &str) -> bool {
    let word = bare(word);
    let is_roman = || word.chars().all(|c| "ivxlcIVXLC".contains(c));
    !word.is_empty() && word.len() <= 6 && (is_digits(word) || is_roman())
}

/// A number, maybe with marks beside it.
fn is_only_number(words: &[&str]) -> bool {
    words.len() <= 3
        && words.iter().any(|word| is_number(word))
        && words.iter().all(|word| is_number(word) || bare(word).is_empty())
}

/// Also "Page 3" and "3 of 12".
fn is_page_number(text: &str) -> bool {
    let is_name = |word: &str| {
        let word = bare(word).to_lowercase();
        PAGE_WORDS.split(' ').any(|name| name == word)
    };
    let words: Vec<&str> = text.split_whitespace().filter(|word| !is_name(word)).collect();
    is_only_number(&words)
}
