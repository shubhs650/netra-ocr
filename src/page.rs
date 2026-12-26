// SPDX-License-Identifier: Apache-2.0

//! A page's image, and the text that was read from it. The page source, the page pipeline and the
//! output writers all meet here.

use crate::cut::Frame;
use crate::look::{Rule, Style, Tiles};
use crate::order::Box;
use crate::sight::Sight;
use std::sync::Arc;

/// A page as 8-bit grey pixels, where 0 is black. Rows are `stride` bytes apart.
#[derive(Clone, Default)]
pub struct GreyPage {
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub dpi: usize,
    pub pixels: Vec<u8>,
    /// The page in color at half its size, as blue, green and red, or nothing.
    pub colors: Vec<u8>,
}

impl GreyPage {
    pub fn row(&self, y: usize) -> &[u8] {
        &self.pixels[y * self.stride..y * self.stride + self.width]
    }
}

/// Left, top, right and bottom, in pixels of the page's image. The right and the bottom are the
/// first that lie outside.
pub type Bounds = [i32; 4];

#[derive(Clone, Default, PartialEq, Debug)]
pub struct Word {
    pub text: String,
    /// From 0 to 1.
    pub confidence: f32,
    pub bounds: Bounds,
    /// Where it starts and ends in the upright page of `Line::place`.
    pub extent: (f64, f64),
    pub style: Style,
}

/// What a line is on its page.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum Kind {
    #[default]
    Body,
    Header,
    Footer,
    PageNumber,
}

/// Where a word goes on that a line's end splits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Joint {
    /// The number of the line on its page whose first word is the other half.
    pub line: usize,
    /// "long-" and "term" keep it, and "repre-" and "sentatives" don't.
    pub keeps_hyphen: bool,
}

#[derive(Clone, Default, PartialEq, Debug)]
pub struct Line {
    /// The words, with one space between each two.
    pub text: String,
    pub confidence: f32,
    pub bounds: Bounds,
    /// Which way the text runs on the page's image: across and down, one pixel long.
    pub direction: [f32; 2],
    /// Its box after the page is turned upright, in units that are the same for the whole page.
    pub place: Box,
    /// The paragraph or column that the line belongs to. Numbers never go down along a page.
    pub block: usize,
    pub kind: Kind,
    pub words: Vec<Word>,
    /// If the line's end splits its last word.
    pub joint: Option<Joint>,
}

/// Dots that lead to what is right of them.
const LEADER: usize = 4;

impl Line {
    /// Whether the text has a row of dots, as in a table of contents before a page's number, and
    /// whether it ends in one. Dots alone are an empty cell of a table.
    pub fn leader(&self) -> (bool, bool) {
        let (mut dots, mut has_text, mut has_row) = (0, false, false);
        for char in self.text.chars() {
            if matches!(char, '.' | '·' | '•') {
                dots += 1;
                has_row |= has_text && dots >= LEADER;
            } else if char != ' ' {
                (has_text, dots) = (true, 0);
            }
        }
        (has_row, has_text && dots >= LEADER)
    }

    /// Adds a line that stands right of this one.
    pub fn append(&mut self, other: Line) {
        let (a, b) = (self.words.len() as f32, other.words.len() as f32);
        self.confidence = (self.confidence * a + other.confidence * b) / (a + b);
        self.text.push(' ');
        self.text.push_str(&other.text);
        self.bounds = join(self.bounds, other.bounds);
        self.place.x1 = other.place.x1;
        self.words.extend(other.words);
    }
}

#[derive(Clone, Default, PartialEq, Debug)]
pub struct PageText {
    pub width: usize,
    pub height: usize,
    /// Its short name, such as "de", or nothing if that isn't known.
    pub language: String,
    /// In reading order.
    pub lines: Vec<Line>,
    /// Ruled lines, in the units of `Line::place`, if somebody wants to know.
    pub rules: Vec<Rule>,
    /// How dark the page is in each place, likewise.
    pub tiles: Tiles,
    /// Where the upright page lies on the image, in its pixels.
    pub view: Frame,
    /// The left, top, right and bottom of the upright page.
    pub ends: [f64; 4],
    /// What the networks for regions and tables see, if they are there and somebody wants to know.
    pub sight: Option<Arc<Sight>>,
    /// The page without the numbers of its lines, if it has any and somebody wants to know.
    pub without_numbers: Option<Arc<PageText>>,
}

impl PageText {
    /// The page without the numbers of its lines.
    pub fn bare(&self) -> &PageText {
        self.without_numbers.as_deref().unwrap_or(self)
    }
}

/// The smallest box that holds both.
pub fn join(a: Bounds, b: Bounds) -> Bounds {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}
