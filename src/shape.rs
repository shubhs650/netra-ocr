// SPDX-License-Identifier: Apache-2.0

//! How a window slides over an image.

/// The window of a convolution or a pool: its size, its steps, and the zeros around the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub kh: usize,
    pub kw: usize,
    pub sh: usize,
    pub sw: usize,
    pub top: usize,
    pub bottom: usize,
    pub left: usize,
    pub right: usize,
}

impl Window {
    /// How many places the window has in an image of `h` by `w`, or `None` if it has none.
    pub fn output(&self, h: usize, w: usize) -> Option<(usize, usize)> {
        let (h, w) = (h + self.top + self.bottom, w + self.left + self.right);
        if h < self.kh || w < self.kw || self.sh == 0 || self.sw == 0 {
            return None;
        }
        Some(((h - self.kh) / self.sh + 1, (w - self.kw) / self.sw + 1))
    }

    pub fn is_one_by_one(&self) -> bool {
        *self == Window { kh: 1, kw: 1, sh: 1, sw: 1, top: 0, bottom: 0, left: 0, right: 0 }
    }

    /// Zeros that a row needs on both sides.
    pub fn margin(&self) -> usize {
        self.left.max(self.right)
    }
}
