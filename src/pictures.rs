// SPDX-License-Identifier: Apache-2.0

//! Finds the photos, charts and drawings on a page: dark tiles that neither its text nor its tables
//! explain. It also cuts them out.
//!
//! `train/netra/pictures.py` is the plain version, and finds the same.

use crate::document::{Part, Role};
use crate::jpeg_writer::Picture;
use crate::look::{TILE, Tiles};
use crate::order::Box as Place;
use crate::page::{Bounds, GreyPage, PageText};
use crate::sight;
use crate::structure::is_caption;

/// In tiles, which are 2 mm wide. How far apart two of a picture's tiles may be, and two of its
/// parts, such as the panels of a figure, if both are large or not.
const REACH: usize = 3;
const FAR: i64 = 10;
const NEAR: i64 = 4;
const LARGE: i64 = 100;
/// Of both together that may have text, as a letter for each panel.
const BETWEEN: f64 = 0.01;
/// The least size of a picture, and of what may be a part of one.
const SHORTEST: i64 = 6;
const SMALLEST: i64 = 100;
const LEAST_PART: i64 = 6;
const MOST_PARTS: usize = 400;
/// Of its tiles that have ink, and that may have text.
const LEAST_INK: f64 = 0.04;
const MOST_TEXT: f64 = 0.3;
/// A colored field below text has more text than this, and less ink in its other tiles.
const FIELD_TEXT: f64 = 0.1;
const FIELD_INK: f64 = 0.3;
/// Stains, shadows and the print of the page behind are paler than this on average, in levels of
/// `Tiles`. At the edges of a page, only few pictures are paler than the second.
const PALEST: f64 = 1.5;
const PALEST_AT_EDGE: f64 = 2.5;
/// How much longer than a part of a picture a line may be that belongs to it, such as an axis.
const LONGER: f64 = 1.6;

/// In pixels. No page is larger.
const MOST_SIDE: usize = 20_000;

/// What stands in a tile.
const INK: u8 = 1;
const TEXT: u8 = 2;
const LOOSE: u8 = 4;
const RULED: u8 = 8;

/// Left, top, right and bottom, in tiles.
#[derive(Clone, Copy, PartialEq)]
struct Area([i64; 4]);

impl Area {
    fn sides(self) -> (i64, i64) {
        let [x0, y0, x1, y1] = self.0;
        (x1 - x0, y1 - y0)
    }

    fn size(self) -> i64 {
        let (w, h) = self.sides();
        w * h
    }

    fn is_large(self) -> bool {
        let (w, h) = self.sides();
        w.min(h) >= SHORTEST && self.size() >= SMALLEST
    }

    fn join(self, other: Area) -> Area {
        let ([a, b, c, d], [e, f, g, h]) = (self.0, other.0);
        Area([a.min(e), b.min(f), c.max(g), d.max(h)])
    }

    fn is_near(self, other: Area, gap: i64) -> bool {
        let ([a, b, c, d], [e, f, g, h]) = (self.0, other.0);
        c.min(g) - a.max(e) > -gap && d.min(h) - b.max(f) > -gap
    }
}

struct Grid<'a> {
    tiles: &'a Tiles,
    marks: Vec<u8>,
}

impl Grid<'_> {
    fn new<'a>(page: &'a PageText, parts: &[Part]) -> Grid<'a> {
        let tiles = &page.tiles;
        let mut grid =
            Grid { tiles, marks: tiles.levels.iter().map(|&level| (level > 0) as u8).collect() };
        let mut is_loose = vec![false; page.lines.len()];
        for part in parts {
            if matches!(part.role, Role::Loose | Role::Formula) {
                part.lines.iter().for_each(|&i| is_loose[i] = true);
            }
        }
        for (line, is_loose) in page.lines.iter().zip(is_loose) {
            let Place { x0, x1, y, height: h } = line.place;
            let area = [x0 - 2.0, y - 0.75 * h - 2.0, x1 + 2.0, y + 0.75 * h + 2.0];
            grid.mark(area, if is_loose { LOOSE } else { TEXT });
        }
        for part in parts.iter().filter(|part| part.role == Role::Table) {
            grid.mark(frame_of(page, &part.lines), TEXT);
        }
        for rule in &page.rules {
            let (from, to) = (rule.from - 1.5, rule.to + 1.5);
            let (above, below) = (rule.at - 1.5, rule.at + 1.5);
            let area =
                if rule.is_level { [from, above, to, below] } else { [above, from, below, to] };
            grid.mark(area, RULED);
        }
        grid
    }

    /// The tiles that a box touches.
    fn area(&self, [x0, y0, x1, y1]: [f64; 4]) -> Area {
        let size = TILE as f64;
        let along = |start: f64, end: f64, zero: f64, most: usize| {
            let first = ((start - zero) / size).floor() as i64;
            let last = ((end - zero) / size).floor() as i64;
            (first.clamp(0, most as i64), (last + 1).clamp(0, most as i64))
        };
        let (left, right) = along(x0, x1, self.tiles.left, self.tiles.across);
        let (top, bottom) = along(y0, y1, self.tiles.top, self.tiles.down);
        Area([left, top, right, bottom])
    }

    fn rows(&self, area: Area) -> impl Iterator<Item = std::ops::Range<usize>> + use<> {
        let across = self.tiles.across;
        let [x0, y0, x1, y1] = area.0.map(|v| v.max(0) as usize);
        (y0..y1.max(y0)).map(move |y| y * across + x0..y * across + x1.max(x0))
    }

    fn mark(&mut self, area: [f64; 4], mark: u8) {
        for row in self.rows(self.area(area)) {
            self.marks[row].iter_mut().for_each(|marks| *marks |= mark);
        }
    }

    /// How many tiles of an area have these marks, and none of the others.
    fn count(&self, area: Area, with: u8, without: u8) -> i64 {
        let is = |marks: &&u8| **marks & with == with && **marks & without == 0;
        self.rows(area).map(|row| self.marks[row].iter().filter(is).count() as i64).sum()
    }

    /// Whether it is a frame around text, or the shadow at the edges of a scan.
    fn is_around_text(&self, area: Area) -> bool {
        self.count(area, TEXT, 0) as f64 > MOST_TEXT * area.size() as f64
    }

    /// The areas around tiles that are near each other.
    fn parts(&self) -> Vec<Area> {
        let (across, down) = (self.tiles.across, self.tiles.down);
        let mut left: Vec<bool> =
            self.marks.iter().map(|marks| marks & (INK | TEXT | RULED) == INK).collect();
        let (mut out, mut stack) = (Vec::new(), Vec::new());
        for first in 0..left.len() {
            if !left[first] {
                continue;
            }
            left[first] = false;
            stack.push(first);
            let mut area = Area([i64::MAX, i64::MAX, 0, 0]);
            while let Some(at) = stack.pop() {
                let (x, y) = (at % across, at / across);
                area = area.join(Area([x as i64, y as i64, x as i64 + 1, y as i64 + 1]));
                for near_y in y.saturating_sub(REACH)..(y + REACH + 1).min(down) {
                    for near_x in x.saturating_sub(REACH)..(x + REACH + 1).min(across) {
                        let near = near_y * across + near_x;
                        if left[near] {
                            left[near] = false;
                            stack.push(near);
                        }
                    }
                }
            }
            out.push(area);
        }
        out
    }

    /// Puts parts together that overlap, or that are near each other with hardly any text between them.
    fn joined(&self, areas: Vec<Area>) -> Vec<Area> {
        let mut out: Vec<Area> = Vec::new();
        for mut area in areas {
            let mut i = 0;
            while i < out.len() {
                let (other, both) = (out[i], area.join(out[i]));
                let gap = if area.size().min(other.size()) >= LARGE { FAR } else { NEAR };
                if area.is_near(other, 0)
                    || area.is_near(other, gap)
                        && self.count(both, TEXT, 0) as f64 <= BETWEEN * both.size() as f64
                {
                    area = both;
                    out.remove(i);
                    i = 0; // It may reach others now.
                } else {
                    i += 1;
                }
            }
            out.push(area);
        }
        out
    }

    /// Whether its ink is as pale as dirt on a scan.
    fn is_pale(&self, area: Area) -> bool {
        let (mut sum, mut count) = (0, 0);
        for at in self.rows(area).flatten() {
            if self.marks[at] & (INK | TEXT) == INK {
                sum += self.tiles.levels[at] as i64;
                count += 1;
            }
        }
        let [x0, y0, x1, y1] = area.0;
        let (across, down) = (self.tiles.across as i64, self.tiles.down as i64);
        let is_at_edge = x0 == 0 || y0 == 0 || x1 == across || y1 == down;
        (sum as f64) < if is_at_edge { PALEST_AT_EDGE } else { PALEST } * count as f64
    }

    fn is_picture(&self, area: Area) -> bool {
        let size = area.size() as f64;
        let inked = self.count(area, INK, TEXT) as f64;
        let text = self.count(area, TEXT, 0) as f64;
        if !area.is_large() || inked < LEAST_INK * size || self.is_around_text(area) {
            return false;
        }
        if self.is_pale(area) {
            return false;
        }
        // Words that aren't in a sentence, as on an axis, are no picture on their own.
        let mut other = Area([i64::MAX, i64::MAX, 0, 0]);
        for row in self.rows(area) {
            for at in row {
                if self.marks[at] & (INK | TEXT | LOOSE) == INK {
                    let (x, y) = ((at % self.tiles.across) as i64, (at / self.tiles.across) as i64);
                    other = other.join(Area([x, y, x + 1, y + 1]));
                }
            }
        }
        let is_field = text > FIELD_TEXT * size && inked < FIELD_INK * (size - text);
        other.0[2] > 0 && other.is_large() && !is_field
    }
}

/// The box of a table, up to the lines around it.
fn frame_of(page: &PageText, lines: &[usize]) -> [f64; 4] {
    let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut y0, mut y1, mut h) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64);
    for &i in lines {
        let place = &page.lines[i].place;
        (x0, x1) = (x0.min(place.x0), x1.max(place.x1));
        (y0, y1, h) = (y0.min(place.y), y1.max(place.y), h.max(place.height));
    }
    (y0, y1) = (y0 - h, y1 + h);
    for rule in &page.rules {
        let is_beside = rule.from < x1 && x0 < rule.to;
        if rule.is_level && is_beside && y0 - 2.0 * h < rule.at && rule.at < y1 + 2.0 * h {
            (x0, x1) = (x0.min(rule.from), x1.max(rule.to));
            (y0, y1) = (y0.min(rule.at), y1.max(rule.at));
        }
    }
    [x0 - 4.0, y0 - 4.0, x1 + 4.0, y1 + 4.0]
}

/// The left, top, right and bottom of each picture, in the units of `Line::place`.
pub fn find_pictures(page: &PageText, parts: &[Part]) -> Vec<[f64; 4]> {
    let tiles = &page.tiles;
    if tiles.across == 0 || tiles.levels.len() != tiles.across * tiles.down {
        return Vec::new();
    }
    let grid = Grid::new(page, parts);
    let mut areas = grid.parts();
    areas.retain(|&area| area.size() >= LEAST_PART && !grid.is_around_text(area));
    areas.sort_by_key(|area| -area.size());
    areas.truncate(MOST_PARTS);

    let mut rules = Vec::new();
    for rule in &page.rules {
        let rule = if rule.is_level {
            grid.area([rule.from, rule.at, rule.to, rule.at])
        } else {
            grid.area([rule.at, rule.from, rule.at, rule.to])
        };
        if !grid.is_around_text(rule) {
            rules.push(rule);
        }
    }
    for area in &mut areas {
        for &rule in &rules {
            let fits = |rule: i64, own: i64| rule as f64 <= LONGER * own as f64 + NEAR as f64;
            let ((w, h), (own_w, own_h)) = (rule.sides(), area.sides());
            if fits(w, own_w) && fits(h, own_h) && area.is_near(rule, 1) {
                *area = area.join(rule);
            }
        }
    }
    let mut found = grid.joined(areas);
    found.retain(|&area| grid.is_picture(area));
    found.sort_by_key(|area| (area.0[1], area.0[0]));
    let place = |zero: f64, tile: i64| zero + (tile * TILE as i64) as f64;
    let box_of = |Area([x0, y0, x1, y1]): Area| {
        [place(tiles.left, x0), place(tiles.top, y0), place(tiles.left, x1), place(tiles.top, y1)]
    };
    found.into_iter().map(box_of).collect()
}

/// Puts a page's pictures among its parts.
pub fn add_pictures(page: &PageText, parts: &mut Vec<Part>) {
    if let Some(sight) = &page.sight {
        return sight::add_pictures(page, sight, parts);
    }
    for area in find_pictures(page, parts) {
        insert_picture(page, parts, area);
    }
}

/// Puts a picture among a page's parts. Labels in it are its lines, and no longer parts of their own.
pub fn insert_picture(page: &PageText, parts: &mut Vec<Part>, area: [f64; 4]) {
    let [x0, y0, x1, y1] = area;
    let place = |i: usize| &page.lines[i].place;
    let is_inside = |&i: &usize| {
        let middle = (place(i).x0 + place(i).x1) / 2.0;
        x0 < middle && middle < x1 && y0 < place(i).y && place(i).y < y1
    };
    let is_label = |part: &Part| {
        let is_free = match part.role {
            Role::Loose | Role::Formula => true,
            Role::Caption => {
                part.lines.first().is_some_and(|&i| !is_caption(first_word(page, i)))
            }
            _ => false,
        };
        is_free && part.lines.iter().all(is_inside)
    };
    // It stands where its labels do, or before what comes next below it.
    let mut next = (f64::INFINITY, parts.len());
    for (k, part) in parts.iter().enumerate() {
        let is_beside = |&i: &usize| place(i).x1.min(x1) > place(i).x0.max(x0);
        if let Some(&first) = part.lines.first() {
            let y = place(first).y;
            if y >= y1 && y < next.0 && part.lines.iter().any(is_beside) {
                next = (y, k);
            }
        }
    }
    let mut at = parts.iter().position(is_label).unwrap_or(next.1);
    let mut lines = Vec::new();
    let mut k = 0;
    parts.retain(|part| {
        let is_label = is_label(part);
        if is_label {
            lines.extend(&part.lines);
        }
        at -= (is_label && k < at) as usize;
        k += 1;
        !is_label
    });
    parts.insert(at, Part { role: Role::Picture, lines, area: Some(area), ..Part::default() });
}

fn first_word(page: &PageText, line: usize) -> &str {
    page.lines[line].text.split(' ').next().unwrap_or("")
}

/// A place in an image counts these parts of a pixel. A color between pixels is mixed from 256.
const PIXEL: i64 = 1 << PIXEL_BITS;
const PIXEL_BITS: u32 = 32;
const MIXED: i32 = 1 << MIXED_BITS;
const MIXED_BITS: u32 = 8;
/// How far a color is from grey at least, if it isn't the paper's.
const LEAST_COLOR: u8 = 10;

/// The smallest box in the page's image that holds an area of the upright page.
pub fn bounds(page: &PageText, [x0, y0, x1, y1]: [f64; 4]) -> Bounds {
    let corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)].map(|(x, y)| page.view.to_page(x, y));
    let least = |values: [f64; 4]| values.into_iter().fold(f64::INFINITY, f64::min);
    let most = |values: [f64; 4]| values.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let (xs, ys) = (corners.map(|corner| corner.0), corners.map(|corner| corner.1));
    let within = |v: f64, side: usize| (v.round() as i32).clamp(0, side as i32);
    [
        within(least(xs), page.width),
        within(least(ys), page.height),
        within(most(xs), page.width),
        within(most(ys), page.height),
    ]
}

/// Cuts an area out of the page's image, and turns it upright.
pub fn cut(image: &GreyPage, page: &PageText, area: [f64; 4]) -> Option<Picture> {
    let view = &page.view;
    let scale = (view.ux * view.ux + view.uy * view.uy).sqrt();
    let [x0, y0, x1, y1] = area;
    let side = |length: f64| (length * scale).round().max(1.0) as usize;
    let (width, height) = (side(x1 - x0), side(y1 - y0));
    if image.width == 0 || image.height == 0 || !scale.is_finite() || width.max(height) > MOST_SIDE
    {
        return None;
    }
    // One pixel of the page for each pixel of the picture. Where the page isn't tilted, they are the
    // page's own pixels and no mixed ones.
    let (across, down) = (view.ux / scale, view.uy / scale);
    let start = |shrink: f64| {
        let (x, y) = view.to_page(x0, y0);
        let (x, y) =
            (x / shrink + (across - down - 1.0) / 2.0, y / shrink + (across + down - 1.0) / 2.0);
        if across == 0.0 || down == 0.0 { (x.round(), y.round()) } else { (x, y) }
    };
    let own = Source { pixels: &image.pixels, stride: image.stride, step: 1 };
    let grey = own.sample((width, height), (image.width, image.height), start(1.0), (across, down));
    let (w, h) = (image.width.div_ceil(2), image.height.div_ceil(2));
    let mut picture = Picture { width, height, grey: grey?, colors: None };
    if image.colors.len() == 3 * w * h {
        let own = [0, 1, 2].map(|at| {
            let source = Source { pixels: &image.colors[at..], stride: 3 * w, step: 3 };
            let size = (width.div_ceil(2), height.div_ceil(2));
            source.sample(size, (w, h), start(2.0), (across, down))
        });
        if let [Some(blue), Some(green), Some(red)] = own {
            picture.colors = Some(against_grey(&blue, &green, &red)).filter(has_color);
        }
    }
    Some(picture)
}

/// Blue and red against the brightness, as JPEG files have them.
fn against_grey(blue: &[u8], green: &[u8], red: &[u8]) -> [Vec<u8>; 2] {
    let mix = |[r, g, b]: [i32; 3]| {
        let share = move |((&blue, &green), &red): ((&u8, &u8), &u8)| {
            let sum = r * red as i32 + g * green as i32 + b * blue as i32;
            (128 + ((sum + (1 << 15)) >> 16)).clamp(0, 255) as u8
        };
        blue.iter().zip(green).zip(red).map(share).collect::<Vec<u8>>()
    };
    [mix([-11059, -21709, 32768]), mix([32768, -27439, -5329])]
}

/// Whether more than single pixels have a color.
fn has_color(colors: &[Vec<u8>; 2]) -> bool {
    let is_colored = |value: &&u8| value.abs_diff(128) >= LEAST_COLOR;
    colors.iter().any(|plane| 500 * plane.iter().filter(is_colored).count() > plane.len())
}

/// One of the colors of an image, whose values are `step` bytes apart.
struct Source<'a> {
    pixels: &'a [u8],
    stride: usize,
    step: usize,
}

impl Source<'_> {
    /// A picture of a size from an image with these sides. Its first pixel is at `start`, and the
    /// next one to the right a step of `across` and `down` further.
    fn sample(
        &self,
        (width, height): (usize, usize),
        (w, h): (usize, usize),
        start: (f64, f64),
        (across, down): (f64, f64),
    ) -> Option<Vec<u8>> {
        if self.pixels.len() < (h - 1) * self.stride + (w - 1) * self.step + 1 {
            return None;
        }
        let fixed = |v: f64| (v.clamp(-1e6, 1e6) * PIXEL as f64).round() as i64;
        // The two pixels beside a place, and how far it is from the first.
        let split = |v: i64, side: usize| {
            let v = v.clamp(0, (side as i64 - 1) * PIXEL);
            let first = (v >> PIXEL_BITS) as usize;
            let part = (v >> (PIXEL_BITS - MIXED_BITS)) as i32 & (MIXED - 1);
            (first, (first + 1).min(side - 1), part)
        };
        let step = (fixed(across), fixed(down));
        let mut out = Vec::with_capacity(width * height);
        for y in 0..height {
            let mut x = fixed(start.0 - y as f64 * down);
            let mut y = fixed(start.1 + y as f64 * across);
            let is_whole = step == (PIXEL, 0) && x % PIXEL == 0 && y % PIXEL == 0;
            if is_whole && x >= 0 && (x / PIXEL) as usize + width <= w {
                let row = (y / PIXEL).clamp(0, h as i64 - 1) as usize * self.stride;
                let from = row + (x / PIXEL) as usize * self.step;
                let own = &self.pixels[from..from + (width - 1) * self.step + 1];
                if self.step == 1 {
                    out.extend_from_slice(own);
                } else {
                    out.extend(own.chunks(self.step).map(|pixel| pixel[0]));
                }
                continue;
            }
            for _ in 0..width {
                let ((left, right, dx), (top, bottom, dy)) = (split(x, w), split(y, h));
                let at = |x: usize, y: usize| self.pixels[y * self.stride + x * self.step] as i32;
                let above = at(left, top) * (MIXED - dx) + at(right, top) * dx;
                let below = at(left, bottom) * (MIXED - dx) + at(right, bottom) * dx;
                let sum = above * (MIXED - dy) + below * dy;
                out.push(((sum + MIXED * MIXED / 2) >> (2 * MIXED_BITS)) as u8);
                (x, y) = (x + step.0, y + step.1);
            }
        }
        Some(out)
    }
}
