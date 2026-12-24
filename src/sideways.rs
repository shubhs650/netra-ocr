// SPDX-License-Identifier: Apache-2.0

//! Text that runs up or down an upright page, such as the stamp in the margin of an arXiv paper. The
//! finder takes a few of its letters for lines, and the readers then see an O or a bracket. The ink
//! above and below gives them away: it goes on in letters as wide as this one, close to each other.

use crate::clean::Image;
use crate::ctc::Char;
use crate::cut::Place;

/// A line may be a part of sideways text if it has at most so many characters, none of them a digit ...
const MOST_CHARS: usize = 3;
/// ... and a mean confidence below this. Short numbers often stand in a narrow column of a table.
const SURE: f32 = 0.99;
/// The line is shorter than this, in heights. A logo with three letters is longer.
const LONGEST: f64 = 2.5;
/// Of 255. Paper is 0.
const INKED: u8 = 64;
/// The widest space that the text goes on after. This and the other lengths are shares of the line's
/// length, which is about the height of the sideways letters.
const WIDEST_SPACE: f64 = 0.45;
/// Half of the spaces are smaller than this. Numbers in a column are further apart.
const USUAL_SPACE: f64 = 0.15;
const SHORTEST: f64 = 2.5;
/// The search goes no further than this, to each side.
const FURTHEST: f64 = 12.0;
const FEWEST_LETTERS: usize = 4;
/// How far from the line's ends the paper beside the text has to be empty, and in which share of the
/// rows there may be ink all the same.
const BESIDE: (f64, f64) = (0.15, 0.6);
const MOST_BESIDE: f64 = 0.2;
/// Lines belong to sideways text further up or down if so much of their length is in its strip.
const IN_STRIP: f64 = 0.8;

/// Whether a line with these characters and this mean confidence may be a part of sideways text.
pub fn is_suspect(chars: &[Char], confidence: f32) -> bool {
    let has_digit = chars.iter().any(|char| char.char.is_ascii_digit());
    chars.len() <= MOST_CHARS && confidence < SURE && !has_digit
}

/// Which of these lines are parts of sideways text.
pub fn find_sideways(ink: &Image, suspects: &[Place]) -> Vec<bool> {
    let seen: Vec<bool> = suspects.iter().map(|place| goes_on(ink, place)).collect();
    let is_near = |place: &Place| {
        suspects.iter().zip(&seen).any(|(other, &is_seen)| is_seen && is_in_strip(place, other))
    };
    seen.iter().zip(suspects).map(|(&is_seen, place)| is_seen || is_near(place)).collect()
}

fn is_in_strip(place: &Place, other: &Place) -> bool {
    let along = (place.cx - other.cx) * other.ux + (place.cy - other.cy) * other.uy;
    let (half, other_half) = (place.length / 2.0, other.length / 2.0);
    let inside = (along + half).min(other_half) - (along - half).max(-other_half);
    inside > IN_STRIP * place.length
}

/// Whether the line is a letter or two of a longer text that runs up or down.
fn goes_on(ink: &Image, place: &Place) -> bool {
    let (length, half) = (place.length, place.length / 2.0);
    if length >= LONGEST * place.height {
        return false;
    }
    // Whether there is ink in a row, which is so far below the line's center.
    let has_ink = |row: i64, from: f64, to: f64| {
        let steps = (to - from).max(0.0) as usize;
        (0..=steps).any(|step| {
            let (along, down) = (from + step as f64, row as f64);
            let x = (place.cx + along * place.ux - down * place.uy).floor();
            let y = (place.cy + along * place.uy + down * place.ux).floor();
            let is_inside = x >= 0.0 && y >= 0.0 && x < ink.w as f64 && y < ink.h as f64;
            is_inside && ink.row(y as usize)[x as usize] >= INKED
        })
    };
    let near = (place.height / 2.0) as i64;
    let Some(first) = (-near..=near).find(|&row| has_ink(row, -half, half)) else { return false };
    let (widest, furthest) = ((WIDEST_SPACE * length) as i64, (FURTHEST * length) as i64);
    // The rows without ink between two letters.
    let mut spaces = Vec::new();
    let mut ends = [first, first];
    for (end, way) in ends.iter_mut().zip([-1, 1]) {
        loop {
            let next = (1..=widest + 1).find(|step| has_ink(*end + way * step, -half, half));
            let Some(step) = next.filter(|step| (*end + way * step).abs() <= furthest) else { break };
            *end += way * step;
            if step > 1 {
                spaces.push(step - 1);
            }
        }
    }
    let rows = ends[1] - ends[0] + 1;
    if (rows as f64) < SHORTEST * length || spaces.len() + 1 < FEWEST_LETTERS {
        return false;
    }
    spaces.sort_unstable();
    if spaces[spaces.len() / 2] as f64 >= USUAL_SPACE * length {
        return false;
    }
    let (from, to) = (half + BESIDE.0 * length, half + BESIDE.1 * length);
    [(-to, -from), (from, to)].iter().all(|&(from, to)| {
        let inked = (ends[0]..=ends[1]).filter(|&row| has_ink(row, from, to)).count();
        (inked as f64) < MOST_BESIDE * rows as f64
    })
}
