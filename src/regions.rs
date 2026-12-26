// SPDX-License-Identifier: Apache-2.0

//! What the page network says: which regions a page has, such as a paragraph, a table or a picture.
//!
//! The network gives 19 maps, where a cell is 8 by 8 pixels of a page at 100 dpi: a score for each
//! kind of region, how far that region reaches to each side, how good these distances are, and
//! whether the left and the right half of the cell are part of a formula inside a line. Each cell
//! votes for a box, and boxes that nearly agree are one region.
//!
//! `train/netra/regions.py` is the plain version. docs/LAYOUT.md has the whole picture.

use crate::ctc::chance;
use crate::tensor::Tensor;

/// What a region is. The first twelve have a map each, in this order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Seen {
    Text,
    Title,
    Heading,
    Item,
    Caption,
    Note,
    Table,
    Contents,
    Formula,
    Picture,
    Header,
    Footer,
    /// A formula inside a line of text.
    Inline,
}

pub const KINDS: [(Seen, &str); 13] = [
    (Seen::Text, "text"),
    (Seen::Title, "title"),
    (Seen::Heading, "heading"),
    (Seen::Item, "item"),
    (Seen::Caption, "caption"),
    (Seen::Note, "note"),
    (Seen::Table, "table"),
    (Seen::Contents, "contents"),
    (Seen::Formula, "formula"),
    (Seen::Picture, "picture"),
    (Seen::Header, "header"),
    (Seen::Footer, "footer"),
    (Seen::Inline, "inline"),
];
const SIDES: usize = 12;
const QUALITY: usize = 16;
pub const IN_LINE: usize = 17;
pub const MAPS: usize = 19;
/// Pixels of the image for one cell.
pub const CELL: usize = 8;
/// Boxes that overlap by this much are of one region.
const SAME: f32 = 0.6;
/// Regions of one kind on a page.
const MOST: usize = 300;
/// A region has to be this sure.
const LEAST: f32 = 0.3;
/// A region with this much of it in a table or in a picture that is surer is a part of that.
const INSIDE: f32 = 0.8;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Region {
    pub kind: Seen,
    /// From 0 to 1.
    pub score: f32,
    /// Left, top, right and bottom.
    pub area: [f32; 4],
}

fn size([x0, y0, x1, y1]: [f32; 4]) -> f32 {
    (x1 - x0) * (y1 - y0)
}

fn shared(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let wide = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let high = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    wide * high
}

/// What two boxes share, as a part of both together.
pub fn overlap(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let both = shared(a, b);
    both / (size(*a) + size(*b) - both).max(1e-6)
}

/// The part of a box that is in another.
fn part_in(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    shared(a, b) / size(*a).max(1e-6)
}

/// The regions in pixels of the image, the surest first.
pub fn detect(maps: &Tensor) -> Vec<Region> {
    if maps.c != MAPS {
        return Vec::new();
    }
    let mut regions = Vec::new();
    let mut found: Vec<(f32, [f32; 4])> = Vec::new();
    for (k, &(kind, _)) in KINDS[..SIDES].iter().enumerate() {
        found.clear();
        for y in 0..maps.h {
            for x in 0..maps.w {
                let score = maps.get(y, x, k);
                // Most cells are of another kind, and the root below never makes a score larger.
                if score < -1.0 {
                    continue;
                }
                let score = chance(score) * chance(maps.get(y, x, QUALITY)).sqrt();
                if score >= LEAST {
                    found.push((score, cell_box(maps, y, x)));
                }
            }
        }
        // Equal ones stay in the order of the cells.
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        for _ in 0..MOST {
            let Some(&(score, best)) = found.first() else { break };
            let (mut area, mut total) = ([0.0f32; 4], 0.0f32);
            for (i, (vote, own)) in found.iter().enumerate() {
                if i == 0 || overlap(&best, own) >= SAME {
                    let vote = vote * vote;
                    total += vote;
                    for (side, value) in area.iter_mut().zip(own) {
                        *side += vote * value;
                    }
                }
            }
            regions.push(Region { kind, score, area: area.map(|side| side / total) });
            let mut i = 0;
            found.retain(|(_, own)| {
                i += 1;
                i > 1 && overlap(&best, own) < SAME
            });
        }
    }
    regions.sort_by(|a, b| b.score.total_cmp(&a.score));
    regions
}

/// The box that a cell votes for. The network gives the roots of the distances, in cells.
fn cell_box(maps: &Tensor, y: usize, x: usize) -> [f32; 4] {
    let side = |k: usize| {
        let root = maps.get(y, x, SIDES + k);
        root * root
    };
    let (x, y, cell) = (x as f32 + 0.5, y as f32 + 0.5, CELL as f32);
    [(x - side(0)) * cell, (y - side(1)) * cell, (x + side(2)) * cell, (y + side(3)) * cell]
}

/// Leaves only one region in each place. `regions` start with the surest one.
pub fn settle(regions: &[Region]) -> Vec<Region> {
    let mut kept: Vec<Region> = Vec::new();
    for region in regions {
        if !kept.iter().any(|other| overlap(&region.area, &other.area) >= SAME) {
            kept.push(*region);
        }
    }
    let whole: Vec<Region> = kept
        .iter()
        .filter(|region| matches!(region.kind, Seen::Table | Seen::Contents | Seen::Picture))
        .copied()
        .collect();
    kept.retain(|region| {
        let is_around = |other: &Region| {
            other.score > region.score && part_in(&region.area, &other.area) >= INSIDE
        };
        !whole.iter().any(is_around)
    });
    kept
}

/// Where a line of text has formulas: the start and the end of each, in pixels of the image. The line
/// is a box in them.
pub fn formulas_in(maps: &Tensor, [x0, y0, x1, y1]: [f64; 4]) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    if maps.c != MAPS {
        return out;
    }
    let cell = CELL as f64;
    let at = |v: f64, most: usize| (v.max(0.0) as usize).min(most);
    let (top, bottom) = (at(y0 / cell, maps.h), at((y1 / cell).ceil(), maps.h));
    let half = cell / 2.0;
    let (from, to) = (at((x0 / half).round(), 2 * maps.w), at((x1 / half).round(), 2 * maps.w));
    let mut start = None;
    for i in from..to + 1 {
        let mut sum = 0.0f32;
        if i < to {
            for y in top..bottom {
                sum += maps.get(y, i / 2, IN_LINE + i % 2);
            }
        }
        match start {
            None if sum > 0.0 => start = Some(i),
            Some(first) if sum <= 0.0 => {
                out.push((first as f64 * half, i as f64 * half));
                start = None;
            }
            _ => {}
        }
    }
    out
}
