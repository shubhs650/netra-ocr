// SPDX-License-Identifier: Apache-2.0

//! Samples the finder's image and the text lines from the page's ink.
//!
//! `train/netra/page.py` is the plain version, and gives the same bits.

use crate::clean::{Image, Ink, LEVELS, histogram};
use crate::skew::Turn;
use crate::tensor::{Plane, Shades, scale_values};
use std::simd::cmp::{SimdOrd, SimdPartialEq, SimdPartialOrd};
use std::simd::num::{SimdInt, SimdUint};
use std::simd::{Select, i32x8, i32x16, u8x8, u8x16, u16x8, u16x16, u32x8};

/// Rows of the reader's input.
pub const LINE_HEIGHT: usize = 32;
/// A crop's height, in heights of the line's box.
pub const LINE_ROOM: f64 = 1.25;
/// Columns of page before and after a line.
pub const END_ROOM: usize = 8;
/// The reader's columns are a multiple of this.
const LINE_MULTIPLE: usize = 8;
const LONGEST_LINE: f64 = 8192.0;
pub const FINDER_DPI: f64 = 100.0;
/// The best height of a line in the finder's image, and which ones are fine at 100 dpi.
const BEST_HEIGHT: f64 = 14.0;
const GOOD_HEIGHTS: [f64; 2] = [13.0, 20.0];
/// Times 100 dpi.
const MOST_FINE: f64 = 2.5;
const MOST_COARSE: f64 = 0.25;
/// Both the finder's sides and what its margins are cut by. All of its strides divide this.
const FINDER_MULTIPLE: usize = 16;
/// A tile of the finder's image is empty if fewer than 3 pixels have 15% ink or more.
const LEAST_INK: usize = 15;
const LEAST_PIXELS: usize = 3;
/// Past this many pixels a step, sampling goes to a smaller copy of the page.
const MOST_REDUCED: f64 = 1.5;
/// The most pixels along a side of the finder's image. Sums over its maps then fit 64 bits.
const FINDER_LIMIT: f64 = 8192.0;

/// A line of text on the page: its center, its direction, and its size along and across it.
///
/// The box goes from the first ink to the last, and from the top of a "d" to the bottom of a "p"
/// of its font, whichever letters it has.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub cx: f64,
    pub cy: f64,
    /// A unit vector from the line's start to its end.
    pub ux: f64,
    pub uy: f64,
    pub length: f64,
    pub height: f64,
    /// How far the line is below its center after `t` pixels along it, by `t * t`.
    pub bend: f64,
}

/// Where an image lies on the page: page = origin + x * (ux, uy) + y * (-uy, ux).
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Frame {
    pub ox: f64,
    pub oy: f64,
    pub ux: f64,
    pub uy: f64,
}

impl Frame {
    pub fn to_page(&self, x: f64, y: f64) -> (f64, f64) {
        (self.ox + x * self.ux - y * self.uy, self.oy + x * self.uy + y * self.ux)
    }
}

/// The parabola that the middle of an image follows: a column that is `t` to the right of
/// `middle` starts `by * t * t` rows further down.
#[derive(Clone, Copy)]
struct Bend {
    by: f64,
    middle: f64,
}

/// Memory for sampling, and the last crop.
#[derive(Default)]
pub struct Cutter {
    crop: Image,
    /// Where each column's first pixel is, in 65,536ths of a pixel.
    xs: Vec<i32>,
    ys: Vec<i32>,
    steps: Vec<Step>,
    eights: Vec<Eight>,
    /// Two rows of the page, already sampled across, and which rows they are.
    across: [Vec<u16>; 2],
    held: [i64; 2],
}

/// How to sample eight pixels across one row of the page, of which all are among 16 neighbors.
#[derive(Clone, Copy)]
struct Step {
    /// The first of the 16, or `usize::MAX` if the pixels aren't all in the row.
    from: usize,
    /// Which of them are left of the eight pixels, and which are right of them.
    pairs: u8x16,
    /// What each of those counts, in 256ths.
    shares: u16x16,
}

/// How many pixels of a page one of the finder's covers. The page's longer side has `side` pixels.
pub fn finder_scale(dpi: f64, side: f64, turn: &Turn) -> f64 {
    let usual = dpi / FINDER_DPI;
    let mut times = 1.0;
    let height = turn.height * 2.0 / usual; // at 100 dpi
    if height > 0.0 && height < GOOD_HEIGHTS[0] {
        times = (BEST_HEIGHT / height).min(MOST_FINE);
    }
    // On a smaller image the finder would miss small text, so there must not be any.
    let height = turn.height.min(turn.least) * 2.0 / usual;
    if height > GOOD_HEIGHTS[1] {
        times = (BEST_HEIGHT / height).max(MOST_COARSE);
    }
    (usual / times).max(side * 1.2 / FINDER_LIMIT)
}

fn fixed(x: f64) -> i64 {
    (x * 65536.0 + 0.5).floor() as i64
}

impl Cutter {
    pub fn bytes(&self) -> usize {
        self.crop.data.capacity()
            + (self.xs.capacity() + self.ys.capacity()) * size_of::<i32>()
            + self.steps.capacity() * size_of::<Step>()
            + self.eights.capacity() * size_of::<Eight>()
            + (self.across[0].capacity() + self.across[1].capacity()) * size_of::<u16>()
    }

    /// The page `scale` times smaller, for text that needs `turns` quarter turns to the left to be
    /// upright, and then falls by `slope` pixels for each pixel to the right. Returns where it
    /// lies.
    ///
    /// Unless it has to be whole, empty margins are left out, but for one tile. Without any ink,
    /// the image is then empty.
    pub fn finder_input(
        &mut self,
        ink: &Ink,
        scale: f64,
        turns: usize,
        slope: f64,
        is_whole: bool,
        out: &mut Shades,
    ) -> Frame {
        let (w, h) = (ink.levels[0].w as f64, ink.levels[0].h as f64);
        let length = (1.0 + slope * slope).sqrt();
        let (c, s) = (1.0 / length, slope / length);
        let (ux, uy) = match turns % 4 {
            0 => (c, s),
            1 => (-s, c),
            2 => (-c, -s),
            _ => (s, -c),
        };
        let (across, down) = if turns % 2 == 0 { (w, h) } else { (h, w) };
        // Large enough for the whole page once it is turned.
        let wide = (across * c + down * s.abs()) / scale;
        let high = (down * c + across * s.abs()) / scale;
        let round_up = |x: f64| (x.ceil().max(1.0) as usize).next_multiple_of(FINDER_MULTIPLE);
        let (out_w, out_h) = (round_up(wide), round_up(high));
        let (ux, uy) = (ux * scale, uy * scale);
        // The two images share their center, but for what rounds up the size.
        let frame = Frame {
            ox: w / 2.0 - wide / 2.0 * ux + high / 2.0 * uy,
            oy: h / 2.0 - wide / 2.0 * uy - high / 2.0 * ux,
            ux,
            uy,
        };
        // The image is made in the memory of `out`, so that there is only one of this size.
        std::mem::swap(&mut self.crop.data, &mut out.data);
        self.sample(ink, frame, out_h, out_w, None);
        let most = ink.contrast();
        let [x0, y0, x1, y1] = if is_whole {
            [0, 0, out_w, out_h]
        } else {
            inked_part(&self.crop, (most as usize * LEAST_INK).div_ceil(100) as u8)
        };
        std::mem::swap(&mut self.crop.data, &mut out.data);
        (out.h, out.w, out.most) = (y1 - y0, x1 - x0, most);
        if out.w < out_w {
            for y in 0..out.h {
                let from = (y0 + y) * out_w + x0;
                out.data.copy_within(from..from + out.w, y * out.w);
            }
        } else {
            out.data.copy_within(y0 * out_w..y1 * out_w, 0);
        }
        if out.h == 0 {
            return frame;
        }
        let (ox, oy) = frame.to_page(x0 as f64, y0 as f64);
        Frame { ox, oy, ..frame }
    }

    /// A part of the page as an image of this size.
    pub fn part(&mut self, ink: &Ink, frame: Frame, h: usize, w: usize, out: &mut Shades) {
        std::mem::swap(&mut self.crop.data, &mut out.data);
        self.sample(ink, frame, h, w, None);
        std::mem::swap(&mut self.crop.data, &mut out.data);
        (out.h, out.w, out.most) = (h, w, ink.contrast());
    }

    /// The line as the reader's input: 32 rows of dark text on light ground, at full contrast.
    pub fn line(&mut self, ink: &Ink, place: &Place, rise: usize, out: &mut Plane) {
        let step = place.height * LINE_ROOM / LINE_HEIGHT as f64;
        let columns = (place.length / step + 0.5).floor() + 2.0 * END_ROOM as f64;
        let w = columns.min(LONGEST_LINE) as usize;
        let (ux, uy) = (place.ux * step, place.uy * step);
        // From the center back to the start, then by the room before it, and half a line up.
        let back = place.length / step / 2.0 + END_ROOM as f64;
        let up = LINE_HEIGHT as f64 / 2.0 + rise as f64;
        let frame = Frame {
            ox: place.cx - back * ux + up * uy,
            oy: place.cy - back * uy - up * ux,
            ux,
            uy,
        };
        let bend = Bend { by: place.bend * step, middle: back };
        let bend = if bend.by == 0.0 { None } else { Some(bend) };
        self.sample(ink, frame, LINE_HEIGHT, w, bend);
        stretch(&self.crop, out);
    }

    /// The crop as the last call left it, for tests.
    pub fn last(&self) -> &Image {
        &self.crop
    }

    /// Fills the crop with `h` by `w` pixels of the page. Outside the page there is no ink.
    fn sample(&mut self, ink: &Ink, frame: Frame, h: usize, w: usize, bend: Option<Bend>) {
        let Frame { ox: mut x, oy: mut y, mut ux, mut uy } = frame;
        let mut step = (ux * ux + uy * uy).sqrt();
        let mut level = 0;
        while step > MOST_REDUCED && level + 1 < LEVELS {
            level += 1;
            step /= 2.0;
            (x, y, ux, uy) = (x / 2.0, y / 2.0, ux / 2.0, uy / 2.0);
        }
        let from = &ink.levels[level];
        self.crop.reshape(h, w);
        // The center of the first pixel, from the center of the image's.
        let x0 = fixed(x + (ux - uy) / 2.0 - 0.5);
        let y0 = fixed(y + (uy + ux) / 2.0 - 0.5);
        let (fx, fy) = (fixed(ux), fixed(uy));
        self.xs.clear();
        self.ys.clear();
        for u in 0..w {
            let (mut x, mut y) = (x0 + u as i64 * fx, y0 + u as i64 * fy);
            if let Some(bend) = bend {
                let t = u as f64 + 0.5 - bend.middle;
                x -= (bend.by * t * t * uy * 65536.0 + 0.5).floor() as i64;
                y += (bend.by * t * t * ux * 65536.0 + 0.5).floor() as i64;
            }
            self.xs.push(x as i32);
            self.ys.push(y as i32);
        }
        if bend.is_none() && fy == 0 {
            self.sample_level(from, y0, fx, h, w);
            return;
        }
        let starts = self.xs.chunks_exact(8).zip(self.ys.chunks_exact(8));
        self.eights.clear();
        self.eights.extend(starts.map(|(xs, ys)| find_eight(xs, ys)));
        for r in 0..h {
            let by = (-(r as i64 * fy) as i32, (r as i64 * fx) as i32);
            let out = &mut self.crop.data[r * w..(r + 1) * w];
            sample_row(from, (&self.xs, &self.ys), &self.eights, by, out);
        }
    }

    /// For an image whose rows are along the page's: samples each row of the page across, and
    /// then blends pairs of those.
    fn sample_level(&mut self, from: &Image, y0: i64, fx: i64, h: usize, w: usize) {
        self.held = [i64::MIN; 2];
        self.across[0].resize(w, 0);
        self.across[1].resize(w, 0);
        let is_plain = fx == 65536 && self.xs.first() == Some(&0);
        self.steps.clear();
        if !is_plain {
            self.steps.extend(self.xs.chunks_exact(8).map(|xs| find_step(xs, from.w)));
        }
        for r in 0..h {
            let y = y0 + r as i64 * fx;
            let (iy, part) = (y >> 16, ((y >> 8) & 255) as u32);
            if self.held[0] != iy {
                self.across.swap(0, 1);
                self.held.swap(0, 1);
            }
            for k in 0..2 {
                let wanted = iy + k as i64;
                if self.held[k] == wanted {
                    continue;
                }
                self.held[k] = wanted;
                if wanted < 0 || wanted >= from.h as i64 {
                    self.across[k].fill(0);
                } else if is_plain {
                    // The finder's image, when the page is upright.
                    let row = from.row(wanted as usize);
                    let n = row.len().min(w);
                    for (to, &v) in self.across[k][..n].iter_mut().zip(&row[..n]) {
                        *to = v as u16 * 256;
                    }
                    self.across[k][n..].fill(0);
                } else {
                    let row = from.row(wanted as usize);
                    sample_across(row, &self.xs, &self.steps, &mut self.across[k]);
                }
            }
            let out = &mut self.crop.data[r * w..(r + 1) * w];
            blend(&self.across[0], &self.across[1], part, out);
        }
    }
}

/// The part of the finder's image with ink, and one tile around it: left, top, right, bottom.
fn inked_part(image: &Image, least: u8) -> [usize; 4] {
    const TILE: usize = FINDER_MULTIPLE;
    let (rows, cols) = (image.h / TILE, image.w / TILE);
    let (mut left, mut right) = (cols, 0);
    let (mut top, mut bottom) = (rows, 0);
    let (least, one) = (u8x16::splat(least), u8x16::splat(1));
    for r in 0..rows {
        for c in 0..cols {
            // This row is already known to have ink, and so is a column on each side.
            if bottom == r + 1 && c >= left && c < right {
                continue;
            }
            let mut counts = u8x16::splat(0);
            for y in r * TILE..(r + 1) * TILE {
                let pixels = u8x16::from_slice(&image.row(y)[c * TILE..(c + 1) * TILE]);
                counts += pixels.simd_ge(least).select(one, u8x16::splat(0));
            }
            if counts.cast::<u16>().reduce_sum() as usize >= LEAST_PIXELS {
                (left, right) = (left.min(c), right.max(c + 1));
                (top, bottom) = (top.min(r), r + 1);
            }
        }
    }
    if bottom == 0 {
        return [0; 4];
    }
    let end = |at: usize, most: usize| (at + 1).min(most) * TILE;
    [(left.max(1) - 1) * TILE, (top.max(1) - 1) * TILE, end(right, cols), end(bottom, rows)]
}

fn find_step(xs: &[i32], w: usize) -> Step {
    let xs = i32x8::from_slice(xs);
    let ix = xs >> i32x8::splat(16);
    let (first, last) = (ix.reduce_min(), ix.reduce_max());
    // Near the right edge, the 16 start further left.
    let from = first.min(w as i32 - 16);
    if from < 0 || last + 1 >= w as i32 || last + 1 - from >= 16 {
        return Step { from: usize::MAX, pairs: u8x16::splat(0), shares: u16x16::splat(0) };
    }
    let (ix, xs) = (ix.to_array(), xs.to_array());
    let (mut pairs, mut shares) = ([0; 16], [0; 16]);
    for k in 0..8 {
        let part = ((xs[k] >> 8) & 255) as u16;
        (pairs[k], pairs[k + 8]) = ((ix[k] - from) as u8, (ix[k] - from) as u8 + 1);
        (shares[k], shares[k + 8]) = (256 - part, part);
    }
    Step {
        from: from as usize,
        pairs: u8x16::from_array(pairs),
        shares: u16x16::from_array(shares),
    }
}

/// One row of the page at the given positions, times 256.
fn sample_across(row: &[u8], xs: &[i32], steps: &[Step], out: &mut [u16]) {
    let slow = |xs: &[i32], out: &mut [u16]| {
        for (o, &x) in out.iter_mut().zip(xs) {
            let (ix, part) = (x >> 16, ((x >> 8) & 255) as u32);
            let at = |i: i32| if i >= 0 { row.get(i as usize).map_or(0, |&v| v as u32) } else { 0 };
            *o = (at(ix) * (256 - part) + at(ix + 1) * part) as u16;
        }
    };
    let done = steps.len() * 8;
    for ((step, xs), out) in steps.iter().zip(xs.chunks_exact(8)).zip(out.chunks_exact_mut(8)) {
        if step.from == usize::MAX {
            slow(xs, out);
            continue;
        }
        let near = u8x16::from_slice(&row[step.from..step.from + 16]);
        sum_pairs(near.swizzle_dyn(step.pairs), step.shares).copy_to_slice(out);
    }
    slow(&xs[done..], &mut out[done..]);
}

/// Adds the first eight pixels, by their shares, to the other eight.
#[inline(always)]
fn sum_pairs(pixels: u8x16, shares: u16x16) -> u16x8 {
    let parts = (pixels.cast::<u16>() * shares).to_array();
    u16x8::from_slice(&parts[..8]) + u16x8::from_slice(&parts[8..])
}

fn blend(top: &[u16], bottom: &[u16], part: u32, out: &mut [u8]) {
    let mut x = 0;
    while x + 8 <= out.len() {
        let (a, b) = (u16x8::from_slice(&top[x..x + 8]), u16x8::from_slice(&bottom[x..x + 8]));
        mix(a, b, u32x8::splat(part)).copy_to_slice(&mut out[x..x + 8]);
        x += 8;
    }
    while x < out.len() {
        let mix = top[x] as u32 * (256 - part) + bottom[x] as u32 * part;
        out[x] = ((mix + 32768) >> 16) as u8;
        x += 1;
    }
}

/// Where eight neighbors in a row start, in 65,536ths of a pixel. The second half has the pixels
/// to the right of those in the first.
#[derive(Clone, Copy)]
struct Eight {
    xs: i32x16,
    ys: i32x16,
}

fn find_eight(xs: &[i32], ys: &[i32]) -> Eight {
    let (mut x, mut y) = ([0; 16], [0; 16]);
    for k in 0..8 {
        (x[k], x[k + 8]) = (xs[k], xs[k].wrapping_add(65536));
        (y[k], y[k + 8]) = (ys[k], ys[k]);
    }
    Eight { xs: i32x16::from_array(x), ys: i32x16::from_array(y) }
}

/// One row of an image that is at an angle to the page.
fn sample_row(
    from: &Image,
    (xs, ys): (&[i32], &[i32]),
    eights: &[Eight],
    (dx, dy): (i32, i32),
    out: &mut [u8],
) {
    let (w, h) = (from.w as i32, from.h as i32);
    let done = eights.len() * 8;
    let starts = xs.chunks_exact(8).zip(ys.chunks_exact(8));
    for ((both, (xs, ys)), out) in eights.iter().zip(starts).zip(out.chunks_exact_mut(8)) {
        let (x0, x7) = (xs[0].wrapping_add(dx) >> 16, xs[7].wrapping_add(dx) >> 16);
        let (y0, y7) = (ys[0].wrapping_add(dy) >> 16, ys[7].wrapping_add(dy) >> 16);
        // One pixel more than needed, since a bent row's ends aren't its extremes.
        let inside = |x: i32, y: i32| x >= 1 && x + 2 < w && y >= 1 && y + 2 < h;
        if inside(x0, y0) && inside(x7, y7) {
            let at = (x0.min(x7) - 1, y0.min(y7));
            let pixels = if (x0 - x7).abs() <= 12 { near(from, both, (dx, dy), at) } else { None };
            let pixels = match pixels {
                Some(pixels) => pixels,
                None => {
                    let x = i32x8::from_slice(xs) + i32x8::splat(dx);
                    eight(from, x, i32x8::from_slice(ys) + i32x8::splat(dy))
                }
            };
            pixels.copy_to_slice(out);
            continue;
        }
        for ((o, x), y) in out.iter_mut().zip(xs).zip(ys) {
            *o = one(from, x.wrapping_add(dx), y.wrapping_add(dy));
        }
    }
    for ((o, x), y) in out[done..].iter_mut().zip(&xs[done..]).zip(&ys[done..]) {
        *o = one(from, x.wrapping_add(dx), y.wrapping_add(dy));
    }
}

/// Eight pixels, if they lie in 16 columns from `left` on, and in row `top` and the next one.
#[inline(always)]
fn near(from: &Image, both: &Eight, (dx, dy): (i32, i32), (left, top): (i32, i32)) -> Option<u8x8> {
    let start = top as usize * from.w + left as usize;
    let rows = from.data.get(start..start + 2 * from.w + 16)?;
    let row = |k: usize| u8x16::from_slice(&rows[k * from.w..k * from.w + 16]);
    let (sixteen, eighth, byte) = (i32x16::splat(16), i32x16::splat(8), i32x16::splat(255));
    let (x, y) = (both.xs + i32x16::splat(dx), both.ys + i32x16::splat(dy));
    let down = (y >> sixteen) - i32x16::splat(top);
    if (down & i32x16::splat(!1)).simd_ne(i32x16::splat(0)).any() {
        return None;
    }
    // Past 15, an index gives 0. So each pixel comes from the one or the other row.
    let down = down.cast::<u16>().cast::<u8>();
    let across = ((x >> sixteen) - i32x16::splat(left)).cast::<u16>().cast::<u8>();
    let upper = across | (u8x16::splat(0) - down);
    let lower = across | (down - u8x16::splat(1));
    let middle = row(1);
    let tops = row(0).swizzle_dyn(upper) | middle.swizzle_dyn(lower);
    let bottoms = middle.swizzle_dyn(upper) | row(2).swizzle_dyn(lower);
    let part = ((x >> eighth) & byte).cast::<u16>();
    let (flip, one) = halves();
    let shares = (part ^ flip) + one;
    let (a, b) = (sum_pairs(tops, shares), sum_pairs(bottoms, shares));
    let part = ((y >> eighth) & byte).cast::<u32>().to_array();
    let part = u32x8::from_slice(&part[..8]);
    Some(mix(a, b, part))
}

/// What turns a share of the right pixels into one of the left ones, for the first half.
#[inline(always)]
fn halves() -> (u16x16, u16x16) {
    const FLIP: [u16; 16] = [255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0];
    const ONE: [u16; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0];
    (u16x16::from_array(FLIP), u16x16::from_array(ONE))
}

/// Pixels between two rows whose values are times 256, `part` 256ths below the upper one.
#[inline(always)]
fn mix(top: u16x8, bottom: u16x8, part: u32x8) -> u8x8 {
    let sum = top.cast::<u32>() * (u32x8::splat(256) - part) + bottom.cast::<u32>() * part;
    ((sum + u32x8::splat(32768)) >> u32x8::splat(16)).cast::<u16>().cast::<u8>()
}

#[inline(always)]
fn eight(from: &Image, x: i32x8, y: i32x8) -> u8x8 {
    let (sixteen, zero) = (i32x8::splat(16), i32x8::splat(0));
    // The limits change nothing for pixels inside the image.
    let ix = (x >> sixteen).simd_max(zero).simd_min(i32x8::splat(from.w as i32 - 2));
    let iy = (y >> sixteen).simd_max(zero).simd_min(i32x8::splat(from.h as i32 - 2));
    let at = (iy * i32x8::splat(from.w as i32) + ix).to_array();
    // Each pixel's four neighbors, a byte each.
    let mut corners = [0; 8];
    for k in 0..8 {
        let at = at[k] as usize;
        let top = &from.data[at..at + 2];
        let bottom = &from.data[at + from.w..at + from.w + 2];
        corners[k] = u32::from_le_bytes([top[0], top[1], bottom[0], bottom[1]]);
    }
    let corners = u32x8::from_array(corners);
    let corner = |k: u32| ((corners >> u32x8::splat(8 * k)) & u32x8::splat(255)).cast::<i32>();
    let (eighth, byte) = (i32x8::splat(8), i32x8::splat(255));
    let (px, py) = ((x >> eighth) & byte, (y >> eighth) & byte);
    let (qx, qy) = (i32x8::splat(256) - px, i32x8::splat(256) - py);
    let top = corner(0) * qx + corner(1) * px;
    let bottom = corner(2) * qx + corner(3) * px;
    ((top * qy + bottom * py + i32x8::splat(32768)) >> sixteen).cast::<u16>().cast::<u8>()
}

fn one(from: &Image, x: i32, y: i32) -> u8 {
    let (ix, iy) = (x >> 16, y >> 16);
    let (px, py) = (((x >> 8) & 255) as u32, ((y >> 8) & 255) as u32);
    let at = |ix: i32, iy: i32| {
        if ix >= 0 && (ix as usize) < from.w && iy >= 0 && (iy as usize) < from.h {
            from.data[iy as usize * from.w + ix as usize] as u32
        } else {
            0
        }
    };
    let top = at(ix, iy) * (256 - px) + at(ix + 1, iy) * px;
    let bottom = at(ix, iy + 1) * (256 - px) + at(ix + 1, iy + 1) * px;
    ((top * (256 - py) + bottom * py + 32768) >> 16) as u8
}

/// The smallest value that at least this share of the pixels doesn't exceed.
fn rank(counts: &[u32; 256], total: usize, percent: usize) -> usize {
    let mut seen = 0;
    for v in 0..256 {
        seen += counts[v] as usize;
        if seen * 100 >= total * percent {
            return v;
        }
    }
    255
}

/// Gives a line full contrast, dark on light: 0 is paper and 1 is ink. Then adds columns of
/// zeros up to a multiple of 8.
fn stretch(crop: &Image, out: &mut Plane) {
    let total = crop.h * crop.w;
    let mut counts = histogram(&crop.data[..total]);
    let mut flip = 0;
    if 2 * rank(&counts, total, 50) > rank(&counts, total, 2) + rank(&counts, total, 98) {
        flip = 255; // light text on a dark ground
        counts.reverse();
    }
    let paper = rank(&counts, total, 40);
    let span = (rank(&counts, total, 99) - paper).max(64);
    (out.h, out.w) = (crop.h, crop.w.next_multiple_of(LINE_MULTIPLE));
    out.data.resize(out.h * out.w, 0.0);
    for y in 0..crop.h {
        let row = &mut out.data[y * out.w..(y + 1) * out.w];
        scale_values(crop.row(y), flip, paper as u8, span as u8, &mut row[..crop.w]);
        row[crop.w..].fill(0.0);
    }
}

/// Makes a line an eighth wider. Each 8 columns become 9, whose centers lie 8/9 of a column apart,
/// and a new column mixes the two old ones around its center.
pub fn widen(from: &Plane, out: &mut Plane) {
    const EACH: usize = LINE_MULTIPLE;
    let w = from.w / EACH * (EACH + 1);
    (out.h, out.w) = (from.h, w.next_multiple_of(LINE_MULTIPLE));
    out.data.resize(out.h * out.w, 0.0);
    // Shares of the old columns at the left and at the right.
    let left: [f32; EACH + 1] = std::array::from_fn(|i| (1 + 2 * i) as f32 / 18.0);
    let right: [f32; EACH + 1] = std::array::from_fn(|i| (17 - 2 * i) as f32 / 18.0);
    for y in 0..from.h {
        let row = from.row(y);
        let to = &mut out.data[y * out.w..(y + 1) * out.w];
        // With a column of paper before the first one and after the last one.
        let mut old = [0.0; EACH + 2];
        for (k, new) in to[..w].chunks_exact_mut(EACH + 1).enumerate() {
            let at = k * EACH;
            old[0] = old[EACH];
            old[1..=EACH].copy_from_slice(&row[at..at + EACH]);
            old[EACH + 1] = row.get(at + EACH).copied().unwrap_or(0.0);
            for (i, v) in new.iter_mut().enumerate() {
                *v = old[i] * left[i] + old[i + 1] * right[i];
            }
        }
        to[w..].fill(0.0);
    }
}
