// SPDX-License-Identifier: Apache-2.0

//! Short dashes right beside a line that the finder has missed, such as the minus sign of a number in
//! a table or the hyphen of a broken word. Its box then ends after the dash or in it, and the readers
//! take ink at the very edge of a line for a neighbour's. So the line gets longer by the dash.
//!
//! `train/netra/dashes.py` is the plain version.

use crate::lines::Fit;
use crate::tensor::Plane;

/// Lengths are in heights of the line's box. A dash lies so close to the line's middle, up or down ...
const MIDDLE: f64 = 0.18;
/// ... and there is nothing else from there to this far from it.
const AROUND: f64 = 0.5;
/// How dark a dash is at least, from 0 for paper to 1. In the finder's image it is a pixel thick or
/// less, so it can be pale.
const DASH: f32 = 0.1;
/// How dark the paper around it is at most.
const PAPER: f32 = 0.12;
/// How far from the line's end a dash can start.
const FURTHEST: f64 = 0.5;
/// So much of the first or last letter can stick out of the box.
const OUTSIDE: f64 = 0.4;
const SHORTEST: f64 = 0.15;
const LONGEST: f64 = 0.9;

/// Makes lines longer by the dashes beside them. `image` is the finder's, with the lines in its pixels.
pub fn reach_dashes(lines: &mut [Fit], image: &Plane) {
    for line in lines {
        if let Some(start) = find_dash(line, image, -1) {
            stretch(line, start, line.x1);
        }
        if let Some(end) = find_dash(line, image, 1) {
            stretch(line, line.x0, end);
        }
    }
}

/// Gives the line other ends on the same curve.
fn stretch(line: &mut Fit, x0: f64, x1: f64) {
    let middle = (x0 + x1) / 2.0;
    let (y, moved) = (line.at(middle), middle - line.x());
    line.slope += 2.0 * line.bend * moved;
    (line.x0, line.x1, line.y) = (x0, x1, y);
}

#[derive(Clone, Copy, PartialEq)]
enum Seen {
    Paper,
    Dash,
    Other,
}

/// The far end of a dash that sticks out of the line's start (`way` is -1) or its end (1).
fn find_dash(line: &Fit, image: &Plane, way: i64) -> Option<f64> {
    let see = |x: i64| look(line, image, x);
    let edge = if way < 0 { line.x0.floor() as i64 } else { line.x1.ceil() as i64 - 1 };
    let mut x = edge;
    while see(x) != Seen::Dash {
        let far = ((x - edge) * way) as f64;
        if far >= FURTHEST * line.height || far >= OUTSIDE * line.height && see(x) == Seen::Other {
            return None;
        }
        x += way;
    }
    // The line can also end inside the dash.
    let longest = (LONGEST * line.height) as i64;
    let mut start = x;
    while see(start - way) == Seen::Dash && (x - start) * way <= longest {
        start -= way;
    }
    while see(x) == Seen::Dash && (x - start) * way <= longest {
        x += way;
    }
    let length = (x - start) * way;
    let is_dash = length as f64 >= SHORTEST * line.height && length <= longest;
    let is_alone = see(x) == Seen::Paper && see(x + way) == Seen::Paper;
    let end = if way < 0 { (x + 1) as f64 } else { x as f64 };
    let sticks_out = if way < 0 { end < line.x0 } else { end > line.x1 };
    if is_dash && is_alone && sticks_out { Some(end) } else { None }
}

/// What a column of the image shows at the height of the line.
fn look(line: &Fit, image: &Plane, x: i64) -> Seen {
    if x < 0 || x >= image.w as i64 {
        return Seen::Paper;
    }
    let y = line.at(x as f64 + 0.5);
    let row = |by: f64| ((y + by * line.height).floor().max(0.0) as usize).min(image.h);
    let darkest = |from: usize, to: usize| {
        let rows = from..to.min(image.h);
        rows.map(|r| image.data[r * image.w + x as usize]).fold(0.0f32, f32::max)
    };
    let (high, low) = (row(-MIDDLE), row(MIDDLE) + 1);
    if darkest(row(-AROUND), high).max(darkest(low, row(AROUND) + 1)) > PAPER {
        Seen::Other
    } else if darkest(high, low) > DASH {
        Seen::Dash
    } else {
        Seen::Paper
    }
}
