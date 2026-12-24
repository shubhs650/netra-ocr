// SPDX-License-Identifier: Apache-2.0

//! A page's image, and the text that was read from it. The page source, the page pipeline and the
//! output writers all meet here.

/// A page as 8-bit grey pixels, where 0 is black. Rows are `stride` bytes apart.
#[derive(Clone, Default)]
pub struct GreyPage {
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub dpi: usize,
    pub pixels: Vec<u8>,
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

#[derive(Clone, Default, PartialEq, Debug)]
pub struct Line {
    /// The words, with one space between each two.
    pub text: String,
    pub confidence: f32,
    pub bounds: Bounds,
    /// The paragraph or column that the line belongs to. Numbers never go down along a page.
    pub block: usize,
    pub kind: Kind,
    pub words: Vec<Word>,
}

#[derive(Clone, Default, PartialEq, Debug)]
pub struct PageText {
    pub width: usize,
    pub height: usize,
    /// In reading order.
    pub lines: Vec<Line>,
}

/// The smallest box that holds both.
pub fn join(a: Bounds, b: Bounds) -> Bounds {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}
