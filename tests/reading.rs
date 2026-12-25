// SPDX-License-Identifier: Apache-2.0

//! Runs each step of reading a page on made-up pages, maps and scores, and compares the results
//! with those of the plain Python version, which `tests/make_reading.py` wrote to a file.

use netra::boxes::Boxes;
use netra::choose::Chooser;
use netra::clean::{Image, Ink};
use netra::crc::Crc;
use netra::ctc::{Char, Decoder};
use netra::cut::{Cutter, Frame, Place, finder_scale, widen};
use netra::dashes::reach_dashes;
use netra::devanagari::{LONG, SPACED, has_headline, language_of, plain, spell};
use netra::heads::find_kinds;
use netra::hyphens::{body_lines, gain, mark_joints};
use netra::langid::{Evidence, Languages, respelled};
use netra::language::Language;
use netra::lines::{Fit, Lines};
use netra::lists::Look;
use netra::order::{Block, Box, Extent, order, split_lines};
use netra::page::{GreyPage, Kind, Line};
use netra::sideways::find_sideways;
use netra::skew::{SLOPE_UNITS, Skew, find_turn};
use netra::tensor::{Picture, Plane, Shades, Tensor};
use std::fmt::Write;

fn main() {
    let path = std::env::args().nth(1).unwrap_or_default();
    let Ok(expected) = std::fs::read_to_string(&path) else {
        println!("FAILED can't read {}", path);
        std::process::exit(1);
    };
    let folder = path.trim_end_matches("reading.txt");
    let language = match Language::read(&format!("{}models/language.nlm", folder)) {
        Ok(language) => language,
        Err(error) => {
            println!("FAILED {}", error.0);
            std::process::exit(1);
        }
    };
    let mut out = String::new();
    pages(&mut out);
    boxes(&mut out);
    maps(&mut out);
    dashes(&mut out);
    two_columns(&mut out);
    lists(&mut out);
    layouts(&mut out);
    head_rows(&mut out);
    sideways(&mut out);
    joints(&mut out, &language);
    languages(&mut out, folder);
    shapes(&mut out);
    scores(&mut out, &language);

    let (mut failures, mut count) = (0, 0);
    let mut wanted = expected.lines();
    for line in out.lines() {
        count += 1;
        let wanted = wanted.next().unwrap_or("");
        if line.trim_end() != wanted.trim_end() {
            failures += 1;
            if failures <= 10 {
                println!("FAILED line {}: {}\n    Python: {}", count, line, wanted);
            }
        }
    }
    failures += wanted.count();
    println!("{} results, {} differ from Python", count, failures);
    if count == 0 || failures > 0 {
        std::process::exit(1);
    }
}

/// Made-up numbers, the same as in the Python version.
fn mix(a: i64, b: i64) -> i64 {
    let x = (a as u32).wrapping_mul(73_856_093) ^ (b as u32).wrapping_mul(19_349_663);
    (x.wrapping_mul(83_492_791) >> 13) as i64
}

struct Made {
    w: i64,
    h: i64,
    slope: i64,
    is_turned: bool,
    shade: i64,
    noise: i64,
    flip: bool,
    dpi: usize,
}

impl Made {
    fn page(&self) -> GreyPage {
        let (width, height) = (self.w as usize, self.h as usize);
        // Rows with a gap between them, whose bytes nothing may read.
        let stride = width + 3;
        let mut pixels = vec![77; stride * height];
        for y in 0..self.h {
            for x in 0..self.w {
                let v = if self.is_turned {
                    self.pixel(self.h, self.w, y, x)
                } else {
                    self.pixel(self.w, self.h, x, y)
                };
                pixels[y as usize * stride + x as usize] = v;
            }
        }
        GreyPage { width, height, stride, dpi: self.dpi, pixels, ..GreyPage::default() }
    }

    fn pixel(&self, w: i64, h: i64, x: i64, y: i64) -> u8 {
        let down = y + 1000 - ((x * self.slope) >> 9);
        let (row, v) = (down / 34, down % 34);
        let along = x + mix(row, 5) % 80;
        let (col, u) = (along / 12, along % 12);
        let in_text = x > 40 && x < w - 40 && y > 40 && y < h - 40 && col % 7 != 6;
        let in_glyph =
            (6..26).contains(&v) && u >= 2 && mix(row * 1000 + col, v / 4 * 8 + u / 3) % 4 != 0;
        let ink = if in_text && in_glyph { 170 } else { 0 };
        let mut grey = 235 - self.shade * x / w - ink - mix(x, y) % self.noise;
        if x > w - 30 && y < h / 2 {
            grey = 20;
        }
        if self.flip { 255 - grey as u8 } else { grey as u8 }
    }
}

const PAGES: [(i64, i64, i64, bool, i64, i64, bool, usize); 11] = [
    (700, 500, 0, false, 0, 8, false, 200),
    (1001, 703, 11, false, 90, 20, false, 200),
    (640, 901, -20, true, 60, 12, false, 200),
    (900, 640, 3, false, 40, 10, true, 300),
    (131, 67, 0, false, 10, 5, false, 200),
    (1, 1, 0, false, 0, 1, false, 200),
    (33, 500, 0, false, 0, 5, false, 72),
    (150, 125, 0, false, 0, 5, false, 200),
    (125, 700, 0, false, 0, 5, false, 200),
    (400, 220, 0, true, 0, 5, false, 200),
    (94, 96, 0, false, 0, 5, false, 200),
];
/// For each image the boxes on it: left, top, right, bottom, the shade, and that of the text.
const BOXES: [&[[i64; 6]]; 5] = [
    &[[0, 0, 700, 500, 130, 255]],
    &[
        [60, 60, 500, 150, 40, 250],
        [60, 180, 150, 215, 90, 240],
        [300, 300, 330, 345, 60, 255],
        [400, 200, 660, 460, 100, 250],
        [450, 260, 600, 380, 235, 60], // a panel on a box
    ],
    &[[0, 0, 120, 500, 70, 250], [0, 0, 700, 90, 78, 250], [0, 420, 700, 500, 150, 20]],
    &[[43, 45, 91, 77, 199, 255], [131, 45, 333, 270, 199, 252], [340, 50, 341, 400, 0, 0]],
    &[],
];
const PLACES: [[f64; 7]; 8] = [
    [0.5, 0.5, 1.0, 0.0, 400.0, 25.0, 0.0],
    [0.5, 0.4, 0.9998, 0.02, 380.0, 21.5, 0.0],
    [0.4, 0.5, -1.0, 0.0, 300.0, 40.0, 0.0],
    [0.3, 0.6, 0.0, 1.0, 200.0, 80.0, 0.0],
    [0.5, 0.5, 0.9950, -0.1, 420.0, 30.0, 0.0003],
    [0.05, 0.02, 0.8, 0.6, 90.0, 17.0, 0.0],
    [0.5, 0.5, 1.0, 0.0, 420.0, 160.0, 0.0],
    [0.99, 0.99, 1.0, 0.0, 3.0, 9.0, 0.0],
];

/// Adding 0 turns -0 into 0, whose sign the compilers may choose differently.
fn show_bits(out: &mut String, values: &[f64]) {
    for (i, &value) in values.iter().enumerate() {
        let gap = if i == 0 { "" } else { " " };
        let _ = write!(out, "{}{:016x}", gap, (value + 0.0).to_bits());
    }
}

fn crc_of_plane(crc: &Crc, plane: &Plane) -> u32 {
    let bytes: Vec<u8> = plane.data.iter().flat_map(|v| (v + 0.0).to_le_bytes()).collect();
    crc.of(&bytes)
}

fn pages(out: &mut String) {
    let crc = Crc::new();
    // All pages use the same memory, as they do in the engine.
    let (mut ink, mut skew, mut cutter) = (Ink::default(), Skew::default(), Cutter::default());
    let (mut image, mut plane) = (Shades::default(), Plane::default());
    let mut wide = Plane::default();
    for (n, &(w, h, slope, is_turned, shade, noise, flip, dpi)) in PAGES.iter().enumerate() {
        let page = Made { w, h, slope, is_turned, shade, noise, flip, dpi }.page();
        ink.read(&page);
        let rows: Vec<u8> = (0..page.height).flat_map(|y| page.row(y).to_vec()).collect();
        let _ = write!(out, "page {} grey {:08x} ink", n, crc.of(&rows));
        for level in &ink.levels {
            let _ = write!(out, " {:08x}", crc.of(&level.data[..level.w * level.h]));
        }
        let (best, other) = find_turn(&ink.levels[1], ink.contrast(), &mut skew);
        let _ = write!(out, "\ncontrast {}", ink.contrast());
        for turn in [Some(best), other].into_iter().flatten() {
            let _ = write!(out, " turns {} slope {} height ", turn.turns, turn.slope);
            show_bits(out, &[turn.height, turn.least]);
        }
        out.push('\n');
        let own = finder_scale(dpi as f64, w.max(h) as f64, &best);
        let usual = dpi as f64 / 100.0;
        for (turns, slope, scale) in
            [(0, 0.0, usual), (1, 0.0, usual), (2, 0.03, usual), (3, -0.05, own)]
        {
            for (name, is_whole) in [("finder", true), ("cropped", false)] {
                let frame = cutter.finder_input(&ink, scale, turns, slope, is_whole, &mut image);
                let mut seen = Plane::new(image.h, image.w);
                for y in 0..image.h {
                    image.copy_row(y, &mut seen.data[y * image.w..(y + 1) * image.w]);
                }
                let _ = write!(out, "{} {} {} ", name, image.h, image.w);
                let _ = write!(out, "{:08x} ", crc_of_plane(&crc, &seen));
                show_bits(out, &[frame.ox, frame.oy]);
                if is_whole {
                    out.push(' ');
                    show_bits(out, &[frame.ux, frame.uy]);
                }
                out.push('\n');
            }
        }
        for [x, y, ux, uy, length, height, bend] in PLACES {
            let (cx, cy) = (x * w as f64, y * h as f64);
            cutter.line(&ink, &Place { cx, cy, ux, uy, length, height, bend }, 0, &mut plane);
            let _ = write!(out, "crop {} {:08x} ", plane.w, crc_of_plane(&crc, &plane));
            widen(&plane, &mut wide);
            let _ = writeln!(out, "wider {} {:08x}", wide.w, crc_of_plane(&crc, &wide));
        }
    }
    assert!(SLOPE_UNITS == 512.0);
}

fn boxes(out: &mut String) {
    let crc = Crc::new();
    let crc_of_page = |page: &GreyPage| {
        let rows: Vec<u8> = (0..page.height).flat_map(|y| page.row(y).to_vec()).collect();
        crc.of(&rows)
    };
    let mut boxes = Boxes::default();
    let made = Made {
        w: 701,
        h: 503,
        slope: 0,
        is_turned: false,
        shade: 0,
        noise: 8,
        flip: false,
        dpi: 200,
    };
    let plain = made.page();
    for (n, shapes) in BOXES.iter().enumerate() {
        let mut page = plain.clone();
        for &[left, top, right, bottom, shade, text] in *shapes {
            for y in top..bottom {
                for at in y as usize * page.stride + left as usize
                    ..y as usize * page.stride + right as usize
                {
                    let ink = 235 - plain.pixels[at] as i64;
                    let grey = shade + (ink * (text - shade)).div_euclid(170);
                    page.pixels[at] = grey.clamp(0, 255) as u8;
                }
            }
        }
        let mut other = page.clone();
        other.pixels.iter_mut().for_each(|v| *v ^= 255);
        let is_painted = !shapes.is_empty();
        for (page, flip) in [(&page, 0), (&other, 255)] {
            let painted = boxes.repaint(page, flip);
            assert!(painted.is_some() == is_painted);
            let result = painted.map_or(crc_of_page(&plain), &crc_of_page);
            if flip == 0 {
                let _ = write!(out, "boxes {} {:08x} {:08x}", n, crc_of_page(page), result);
            } else {
                assert!(out.ends_with(&format!("{:08x}", result)));
            }
        }
        out.push('\n');
    }
}

/// Lines of text cores with gaps, slopes and bends, some of which touch, and noise.
fn made_maps(n: i64, h: i64, w: i64) -> Tensor {
    let mut maps = Tensor::default();
    maps.reshape(h as usize, w as usize, 3, 0);
    let core = |r: i64, c: i64| {
        let mut away = 1 << 20;
        for k in 0..2 * h / 9 {
            let (a, b) = (mix(k, n) % (w / 3), w - mix(k, n + 50) % (w / 2));
            let hole = mix(k, n + 90) % w;
            let x = c - w / 2;
            let middle =
                32 * (9 * k + 5) + x * (mix(k, n + 7) % 5 - 2) + (x * x * (n % 3)).div_euclid(64);
            if c >= a && c < b && (c - hole).abs() > k % 5 {
                away = away.min((32 * r - middle).abs());
            }
        }
        ((80 - away).max(-90) + mix(r + 17 * n, c) % 40 - 20) as f32 / 16.0
    };
    for y in 0..h {
        for x in 0..w {
            let height = (mix(y / 5, n) % 300 - 100 + mix(y, x) % 9) as f32 / 512.0;
            let lanes = [core(2 * y, x), core(2 * y + 1, x), height, 0.0, 0.0, 0.0, 0.0, 0.0];
            maps.run_mut(y as usize, 0)[x as usize] = lanes.into();
        }
    }
    maps
}

fn show_order(out: &mut String, blocks: &[Block]) {
    for (i, block) in blocks.iter().enumerate() {
        out.push_str(if i == 0 { "" } else { " | " });
        for (j, row) in block.iter().enumerate() {
            out.push_str(if j == 0 { "" } else { " / " });
            for (k, line) in row.iter().enumerate() {
                let _ = write!(out, "{}{}", if k == 0 { "" } else { " " }, line);
            }
        }
    }
    out.push('\n');
}

fn maps(out: &mut String) {
    let frame = Frame { ox: 3.5, oy: -7.25, ux: 1.99, uy: 0.13 };
    let mut lines = Lines::default();
    for (n, (h, w)) in [(40, 60), (90, 130), (55, 200), (30, 30), (4, 4)].into_iter().enumerate() {
        // In parts, as the finder makes them.
        let maps = made_maps(n as i64, h, w);
        lines.clear();
        for y in (0..maps.h).step_by(7) {
            lines.add(&maps, y..(y + 7).min(maps.h));
        }
        lines.find();
        let _ = writeln!(out, "maps {} lines {}", n, lines.found.len());
        for f in &lines.found {
            out.push_str("line ");
            show_bits(out, &[f.x0, f.x1, f.y, f.slope, f.bend, f.height, f.thickness]);
            let _ = write!(out, " {}\non page ", f.weight);
            let q = f.on_page(&frame);
            show_bits(out, &[q.cx, q.cy, q.ux, q.uy, q.length, q.height, q.bend]);
            out.push('\n');
        }
        let boxes: Vec<Box> = lines
            .found
            .iter()
            .map(|f| Box { x0: f.x0, x1: f.x1, y: f.y, height: f.height })
            .collect();
        out.push_str("order ");
        show_order(out, &order(&boxes, &vec![Look::default(); boxes.len()]));
    }
}

/// Lines with dashes of many sizes and shades at their ends, and other ink near some of them.
fn dashes(out: &mut String) {
    let count = 90;
    let (h, w) = (20 * count as usize, 200);
    let mut image = Shades { h, w, data: vec![0; h * w], most: 100 };
    let mut draw = |x: i64, y: i64, w: i64, h: i64, shade: i64| {
        for r in y.max(0)..(y + h).min(20 * count) {
            for c in x.max(0)..(x + w).min(200) {
                image.data[(r * 200 + c) as usize] = shade as u8;
            }
        }
    };
    let mut fits = Vec::new();
    for k in 0..count {
        let made = |i: i64, n: i64| mix(k, i) % n;
        let y = 20 * k + 10;
        let (x0, x1) = (
            made(1, 40) as f64 + made(2, 4) as f64 / 4.0,
            199.0 - made(3, 40) as f64 - made(4, 4) as f64 / 4.0,
        );
        fits.push(Fit {
            x0,
            x1,
            y: y as f64,
            slope: (made(5, 3) - 1) as f64 / 64.0,
            bend: (made(6, 3) - 1) as f64 / 4096.0,
            height: (10 + made(0, 5)) as f64,
            thickness: 0.0,
            weight: 0,
        });
        for (i, edge, way) in [(7, x0 as i64, -1), (13, x1 as i64, 1)] {
            let (length, near) = (1 + made(i, 13), edge + way * (made(i + 1, 10) - 4));
            let far = near + way * length;
            let shade = 5 + made(i + 2, 40);
            draw(near.min(far), y - 1 + made(i + 3, 3), length, 1 + made(i + 4, 2), shade);
            // A letter in the line, or one beyond the dash.
            match made(i + 5, 4) {
                0 => draw(near - way * 2, y - 4, 1, 8, 60),
                1 => draw(far + way * 2, y - 4, 1, 8, 60),
                _ => {}
            }
        }
    }
    let before = fits.clone();
    reach_dashes(&mut fits, &image);
    let changed = |(f, b): (&Fit, &Fit)| (f.x0 != b.x0) as usize + (f.x1 != b.x1) as usize;
    let _ = writeln!(out, "dashes {}", fits.iter().zip(&before).map(changed).sum::<usize>());
    for f in &fits {
        out.push_str("line ");
        show_bits(out, &[f.x0, f.x1, f.y, f.slope]);
        out.push('\n');
    }
}

/// The same boxes, but some run on into the next one of their row. And where their words are.
fn joined_lines(boxes: &[Box], n: i64) -> (Vec<Box>, Vec<Vec<Extent>>) {
    let (mut joined, mut words): (Vec<Box>, Vec<Vec<Extent>>) = (Vec::new(), Vec::new());
    for (k, b) in boxes.iter().enumerate() {
        let k = k as i64;
        let (mut some, mut x, mut j) = (Vec::new(), b.x0, 0);
        while x < b.x1 {
            let end = (x + (10 + mix(k * 100 + j, n) % 40) as f64).min(b.x1);
            some.push((x, end));
            x = end + (3 + mix(k * 100 + j, n + 1) % 3) as f64;
            j += 1;
        }
        if let (Some(last), Some(before)) = (joined.last_mut(), words.last_mut()) {
            if b.x0 > last.x1 && (b.y - last.y).abs() < 4.0 && mix(k, n + 7) % 6 == 0 {
                last.x1 = b.x1;
                before.extend(some);
                continue;
            }
        }
        joined.push(*b);
        words.push(some);
    }
    // A line's box reaches a little further than its words.
    for b in &mut joined {
        (b.x0, b.x1) = (b.x0 - 1.0, b.x1 + 1.0);
    }
    (joined, words)
}

fn show_pieces(out: &mut String, boxes: &[Box], words: &[Vec<Extent>]) {
    for piece in split_lines(boxes, words) {
        let _ = write!(out, " {},{},{}", piece.line, piece.from, piece.to);
    }
    out.push('\n');
}

/// Pages whose columns were read straight across once.
fn two_columns(out: &mut String) {
    let column = |x0: f64, x1: f64, rows: std::ops::Range<usize>| -> Vec<Box> {
        rows.map(|r| Box { x0, x1, y: 15.0 * r as f64, height: 12.0 }).collect()
    };
    let mut boxes = [column(0.0, 380.0, 0..20), column(400.0, 780.0, 0..20)].concat();
    boxes.push(Box { x0: -40.0, x1: -28.0, y: 106.0, height: 12.0 });
    out.push_str("mark ");
    show_order(out, &order(&boxes, &vec![Look::default(); boxes.len()]));

    let side = [column(0.0, 300.0, 0..1), column(0.0, 160.0, 1..9)].concat();
    let boxes = [side, column(200.0, 480.0, 1..40), column(500.0, 780.0, 0..40)].concat();
    out.push_str("side ");
    show_order(out, &order(&boxes, &vec![Look::default(); boxes.len()]));

    let spaced = |x0: f64, x1: f64| -> Vec<Box> {
        let y = |r: usize| 30.0 * r as f64 + if r > 8 { 24.0 } else { 0.0 };
        (0..16).map(|r| Box { x0, x1, y: y(r), height: 12.0 }).collect()
    };
    out.push_str("letters ");
    let boxes = [spaced(0.0, 380.0), spaced(400.0, 780.0)].concat();
    show_order(out, &order(&boxes, &vec![Look::default(); boxes.len()]));

    out.push_str("turns ");
    let every_other = |x0: f64, x1: f64, y: f64| {
        (0..16).map(move |r| Box { x0, x1, y: y + 30.0 * r as f64, height: 12.0 })
    };
    let boxes: Vec<Box> =
        every_other(0.0, 380.0, 0.0).chain(every_other(400.0, 780.0, 15.0)).collect();
    show_order(out, &order(&boxes, &vec![Look::default(); boxes.len()]));

    let halves = [vec![(0.0, 180.0), (186.0, 380.0)], vec![(400.0, 590.0), (596.0, 780.0)]];
    let (mut boxes, mut words) = (Vec::new(), Vec::new());
    for r in 0..12 {
        let some = if (2..11).contains(&r) { vec![halves.concat()] } else { halves.to_vec() };
        for some in some {
            let (x0, x1) = (some[0].0 - 1.0, some[some.len() - 1].1 + 1.0);
            boxes.push(Box { x0, x1, y: 15.0 * r as f64, height: 12.0 });
            words.push(some);
        }
    }
    out.push_str("across");
    show_pieces(out, &boxes, &words);

    for moved in [0.0, 9.0] {
        let words_of = |r: usize| -> Vec<Extent> {
            let left = (0..6).map(|k| (64.0 * k as f64, 64.0 * k as f64 + 60.0));
            left.chain([(400.0 + moved * (r % 3) as f64, 780.0)]).collect()
        };
        let words: Vec<Vec<Extent>> = (0..9).map(words_of).collect();
        out.push_str("aligned");
        show_pieces(out, &column(0.0, 780.0, 0..9), &words);
    }
    let line: Vec<Extent> = (0..10).map(|k| (80.0 * k as f64, 80.0 * k as f64 + 70.0)).collect();
    out.push_str("typed");
    show_pieces(out, &column(0.0, 790.0, 0..9), &vec![line; 9]);
}

/// A line of an index, a list or a table. `place` goes up along the page, as the alphabet does.
fn made_entry(kind: i64, m: i64, place: i64) -> String {
    let letter = |k: i64| ('a' as u8 + (k % 26) as u8) as char;
    let mut word = [letter(place / 26), letter(place), letter(m)];
    if kind == 0 && m % 4 == 0 {
        return format!("{}, {}.", m % 300, m % 90);
    }
    if kind == 2 || kind == 3 && m % 3 > 0 {
        word = [letter(m), letter(m / 29), letter(m / 31)];
    }
    let [a, b, c] = word;
    let large = a.to_ascii_uppercase();
    match (kind, m / 5 % 2) {
        (0, _) => format!("“{}{}{}, {}", large, b, c, m % 400),
        (1, _) => format!("{}{}{} by, {}", a, b, c, m % 70),
        (_, 0) => format!("{}{}{}", large, b, c),
        _ => format!("{}", m % 50),
    }
}

/// Numerals and marks that can stand after an entry, and words that look like numerals.
const ENDS: [&str; 12] =
    ["XLIX", "xii", "MIX", "CXXVIII", "Xii", "IIII", "vii?", "mild", "*", "iix", "D †", "V."];

/// Two or three columns with an index, a list with numbers, a table, or something in between.
fn lists(out: &mut String) {
    for n in 0..80 {
        let (kind, columns, rows) = (n % 4, 2 + n % 3 % 2, 4 + mix(n, 5) % 20);
        let (mut boxes, mut looks) = (Vec::new(), Vec::new());
        if n >= 40 {
            boxes.push(Box { x0: 200.0, x1: 400.0, y: -30.0, height: 12.0 });
            looks.push(Look::new("List of plates"));
        }
        for c in 0..columns {
            for r in 0..rows {
                let m = mix(r * 10 + c, n);
                if m % 13 == 0 {
                    continue;
                }
                let (left, y) = (300.0 * c as f64, 15.0 * r as f64);
                let x0 = left + (m / 7 % 2 * 12) as f64;
                boxes.push(Box { x0, x1: left + (120 + m / 11 % 100) as f64, y, height: 12.0 });
                let mut entry = made_entry(kind, m, 3 * (c * rows + r));
                let end =
                    if n < 40 { format!("{}", m % 200) } else { ENDS[m as usize % 12].into() };
                // In some lists, the numbers stand apart.
                let is_apart = n % 5 == 4;
                if n >= 40 && !is_apart {
                    entry = format!("{entry} {end}");
                }
                looks.push(Look::new(&entry));
                if is_apart {
                    boxes.push(Box { x0: left + 250.0, x1: left + 270.0, y, height: 12.0 });
                    looks.push(Look::new(&end));
                }
            }
        }
        let _ = write!(out, "list {} ", n);
        show_order(out, &order(&boxes, &looks));
    }
}

/// Zones of one to four columns, with lines missing, short or moved.
fn layouts(out: &mut String) {
    for n in 0..150 {
        let (mut boxes, mut y) = (Vec::new(), 0);
        for zone in 0..5 {
            // Text in columns, a table, a list, or one line with a gap in it.
            let kind = mix(zone + 5, n) % 4;
            let (least, choices) = [(1, 4), (3, 4), (1, 2), (2, 1)][kind as usize];
            let columns = least + mix(zone, n) % choices;
            let wide = 800 / columns;
            let rows = if kind == 3 { 1 } else { mix(zone + 9, n) % 9 + 1 };
            for r in 0..rows {
                for c in 0..columns {
                    let m = mix(r * 10 + c, n * 10 + zone);
                    if m % 11 == 0 {
                        continue;
                    }
                    let mut x0 = c * wide + m / 7 % 5;
                    let moved = if kind == 0 { c * 2 } else { 0 };
                    let place = y as f64 + (m / 13 % 9) as f64 / 4.0 + moved as f64;
                    let height = (12 + m / 17 % 3 + 8 * (zone % 2) * (n % 2)) as f64;
                    if kind == 2 {
                        if m % 3 > 0 {
                            boxes.push(Box {
                                x0: x0 as f64,
                                x1: x0 as f64 + 12.0,
                                y: place,
                                height,
                            });
                        }
                        x0 += 30;
                    }
                    let length = if kind % 2 == 1 {
                        20 + m / 11 % (wide * 6 / 10)
                    } else if m % 3 == 0 {
                        20 + m / 11 % (wide - 80)
                    } else {
                        wide - 60
                    };
                    boxes.push(Box { x0: x0 as f64, x1: (x0 + length) as f64, y: place, height });
                }
                y += if mix(r, n) % 5 == 0 { 21 } else { 15 };
                y += if kind == 1 && n % 3 == 0 { 10 } else { 0 };
            }
            y += 10 * (mix(zone, n + 3) % 4);
        }
        let _ = write!(out, "layout {} ", n);
        show_order(out, &order(&boxes, &vec![Look::default(); boxes.len()]));
        let (joined, words) = joined_lines(&boxes, n);
        out.push_str("pieces");
        show_pieces(out, &joined, &words);
    }
}

const CHARSET: &str = " abcdefghij°µ";

/// Lines, whose ends split words or not: the block, the left and the right end, the row and the
/// text.
const SPLIT: [(usize, f64, f64, f64, &str); 20] = [
    (0, 0.0, 500.0, 0.0, "they repre-"),
    (0, 0.0, 500.0, 1.0, "sentatives of long-"),
    (0, 0.0, 500.0, 2.0, "term plans, pre-"),
    (0, 0.0, 500.0, 3.0, "and post-war, and COVID-"),
    (0, 0.0, 500.0, 4.0, "19 in 2026-"),
    (0, 0.0, 500.0, 5.0, "based (R)-"),
    (0, 0.0, 500.0, 6.0, "[2-amino] https://a.b/c-"),
    (0, 0.0, 500.0, 7.0, "d-e and Smith-"),
    (0, 0.0, 500.0, 8.0, "Jones -"),
    (0, 0.0, 500.0, 9.0, "THE REPRE-"),
    (0, 0.0, 500.0, 10.0, "SENTATIVES' words are ma-"),
    (0, 0.0, 500.0, 11.0, "de-"),
    (0, 0.0, 500.0, 12.0, "up"),
    (1, 0.0, 200.0, 14.0, "left cor-"),
    (1, 250.0, 500.0, 14.0, "right bor-"),
    (1, 0.0, 200.0, 15.0, "ner"),
    (1, 250.0, 500.0, 15.0, "der of a col-"),
    (2, 600.0, 900.0, 0.0, "umn, which ends in Eu-"),
    (3, 600.0, 900.0, 2.0, "Rope or 10-"),
    (3, 600.0, 900.0, 3.0, "20 and x-"),
];
const HALVES: [(&str, &str); 4] =
    [("ecii", "jg "), ("a gja", "beje "), ("cba iig dfj", "iµ."), ("f", "h")];
const TEXTS: [&str; 10] = [
    "a bad cab hid a big fig",
    "ÉTÉ d'été, l'Être İzmir IĞDIR",
    "3 x 5 = 15 a b c",
    "",
    "Straße 12",
    "Привет мир abc",
    "abcdefghij jihgfedcba",
    "cade bade fade jade hade",
    "gigi hihi jiji",
    "đi đa şi ţa Đa ß",
];
const SPELLED: [&str; 5] =
    ["aş Ţaţ Ş.", "Đađ", "n.° 5, N.° 12, 1.° de 20.°C e 5.°", "° .° n° n.°a", "3.°"];

fn languages(out: &mut String, folder: &str) {
    let languages = match Languages::read(&format!("{}models/latin/languages.nli", folder)) {
        Ok(languages) => languages,
        Err(error) => {
            println!("FAILED {}", error.0);
            std::process::exit(1);
        }
    };
    for text in TEXTS {
        let mut evidence = Evidence::default();
        languages.add(text.chars(), &mut evidence);
        let (name, foreign) = (languages.name(&evidence), languages.foreign(&evidence));
        let _ = write!(out, "language {} {} {}", name, foreign, evidence.count);
        for sum in &evidence.sums {
            let _ = write!(out, " {}", sum);
        }
        out.push('\n');
    }
    for name in ["en", "ro", "is", "pt", ""] {
        for text in SPELLED {
            let mut chars: Vec<char> = text.chars().collect();
            for i in 0..chars.len() {
                let at = |i: usize| chars.get(i).copied().unwrap_or(' ');
                let before = [at(i.wrapping_sub(2)), at(i.wrapping_sub(1))];
                chars[i] = respelled(name, before, at(i), at(i + 1));
            }
            let _ = writeln!(out, "spelled {}", chars.iter().collect::<String>());
        }
    }
    let (mut lines, mut boxes) = (Vec::new(), Vec::new());
    for (k, text) in ["Vor-", "und Nach-", "of voor- en na-", "en"].into_iter().enumerate() {
        lines.push(Line { text: String::from(text), ..Line::default() });
        boxes.push(Box { x0: 0.0, x1: 500.0, y: 40.0 * k as f64, height: 30.0 });
    }
    for name in ["", "de", "nl"] {
        let mut lines = lines.clone();
        mark_joints(&mut lines, &boxes, None, name);
        let _ =
            writeln!(out, "{}", lines.iter().map(show_joint).collect::<Vec<String>>().join(" "));
    }
}

/// Shapes of Devanagari: letters, some that join the next one, signs and a hook.
const SHAPES: [u32; 16] = [
    0x915, 0x930, 0x95C, 0x905, 0xE900, 0xE91A, 0xE926, 0x93F, 0x93E, 0x940, 0x902, 0xE940, 0x20,
    0x61, 0x967, 0xE941,
];
const DEVANAGARI: [&str; 8] = [
    "यह एक है और वह भी है",
    "हे एक काम आहे, आणि ते झाले",
    "मुलांना शाळेच्या",
    "काला घोड़ा",
    "चा ची चे",
    "बात",
    "शाळा है",
    "Figure आकृती १",
];

fn shapes(out: &mut String) {
    for n in 0..150 {
        let shape = |k: i64| {
            let char = char::from_u32(SHAPES[(mix(k, n) % 16) as usize]).unwrap_or(' ');
            Char { char, class: 0, confidence: 1.0, x0: 0.0, x1: 0.0 }
        };
        let mut chars: Vec<Char> = (0..mix(n, 1) % 14).map(shape).collect();
        spell(&mut chars);
        let _ = writeln!(out, "shapes {}|", chars.iter().map(|char| char.char).collect::<String>());
    }
    for text in DEVANAGARI {
        let _ = writeln!(out, "in {} {}", language_of(vec![text.chars()]), plain(text));
    }
    out.push_str("headlines ");
    for n in 0..120 {
        let least = if n % 2 == 0 { LONG } else { SPACED };
        let (long, at) = (8 + mix(n, 2) % 40, 3 + mix(n, 3) % 14);
        let mut crop = Plane::new(32, 20 + mix(n, 1) as usize % 200);
        for (i, value) in crop.data.iter_mut().enumerate() {
            let (x, y) = ((i % crop.w) as i64, (i / crop.w) as i64);
            let is_letter = y > at && y < 26 && mix(x / 3, n) % (2 + n % 5) == 0;
            *value = (x % long > 2 && y == at || is_letter) as u8 as f32;
        }
        out.push(if has_headline(&crop, least) { '1' } else { '0' });
    }
    out.push('\n');
}

fn show_joint(line: &Line) -> String {
    match line.joint {
        Some(joint) => format!("{}{}", joint.line, if joint.keeps_hyphen { '-' } else { '+' }),
        None => String::from("."),
    }
}

const LEADERS: [&str; 6] =
    ["1 Words .... 7", "Words ....", ". . . .", "Words ... 7", "a . . . .", "b.·•. c .."];

fn joints(out: &mut String, language: &Language) {
    let mut lines = Vec::new();
    let mut boxes = Vec::new();
    for (i, (block, x0, x1, row, text)) in SPLIT.into_iter().enumerate() {
        let kind = if i == 5 { Kind::Header } else { Kind::Body };
        lines.push(Line { text: String::from(text), block, kind, ..Line::default() });
        boxes.push(Box { x0, x1, y: 40.0 * row, height: 30.0 });
    }
    for language in [Some(language), None] {
        let mut lines = lines.clone();
        mark_joints(&mut lines, &boxes, language, "");
        let _ =
            writeln!(out, "{}", lines.iter().map(show_joint).collect::<Vec<String>>().join(" "));
        for (block, text) in body_lines(&lines) {
            let _ = writeln!(out, "body {} {}", block, text);
        }
    }
    for (first, second) in HALVES {
        let _ = writeln!(out, "gain {}", gain(first, second, language));
    }
    for text in LEADERS {
        let line = Line { text: String::from(text), ..Line::default() };
        let (has_row, is_open) = line.leader();
        let _ = writeln!(out, "leader {} {}", has_row as u8, is_open as u8);
    }
}

fn scores(out: &mut String, language: &Language) {
    let charset: Vec<char> = CHARSET.chars().collect();
    let known = language.classes(&charset);
    let classes = charset.len() as i64 + 1;
    let mut decoder = Decoder::default();
    for (n, (steps, per_column)) in [(40, 1), (64, 2), (1, 1), (90, 1)].into_iter().enumerate() {
        let n = n as i64;
        let scores = made_scores(steps, per_column, classes, n, n, 5.0);
        let mut crop = Plane::new(32, 4 * steps as usize);
        for (i, pixel) in crop.data.iter_mut().enumerate() {
            let x = i as i64 % (4 * steps);
            *pixel = if mix(x / 3, n) % 4 == 0 { 1.0 } else { 0.0 };
        }
        decoder.decode(&scores, &charset);
        let _ = write!(out, "scores {} ", n);
        show_chars(out, &mut decoder, &crop);
        decoder.improve(&scores, &charset, &known, language);
        out.push_str("improved ");
        show_chars(out, &mut decoder, &crop);
    }

    // Two or three readings that often disagree, and four texts to choose from.
    let mut second = Decoder::default();
    let mut third = Decoder::default();
    let mut chooser = Chooser::default();
    for n in 0..150 {
        let (steps, per_column) = (1 + mix(n, 1) % 40, 1 + n % 2);
        let a = made_scores(steps, per_column, classes, n, n, 3.0);
        let b = made_scores(steps, per_column, classes, n + 500, n, 3.0);
        decoder.decode(&a, &charset);
        second.decode(&b, &charset);
        let c = made_scores(steps, per_column, classes, n + 900, n, 3.0);
        third.decode(&c, &charset);
        let mut texts = [&decoder, &decoder, &second, &second].map(|d| d.chars.clone());
        let at = |chars: &[Char]| mix(n, 2) as usize % chars.len().max(1);
        if !texts[1].is_empty() {
            let i = at(&texts[1]);
            texts[1].remove(i);
        }
        if !texts[3].is_empty() {
            let i = at(&texts[3]);
            let char = texts[3][i];
            texts[3].insert(i, char);
        }
        chooser.clear();
        texts.iter().for_each(|text| chooser.offer(text, 1.0));
        let readings = [(&a, &decoder.tops[..]), (&b, &second.tops[..]), (&c, &third.tops[..])];
        let count = 2 + n as usize % 5 % 2;
        let chosen = chooser.choose(&readings[..count], &known, language);
        let text: String = chosen.iter().map(|c| c.char).collect();
        let _ = writeln!(out, "chosen {} {}|", n, text);
    }
}

/// Each step has a favorite, which often stays for the next step or is the blank.
fn made_scores(
    steps: i64,
    per_column: i64,
    classes: i64,
    noise: i64,
    n: i64,
    extra: f32,
) -> Tensor {
    let mut scores = Tensor::default();
    scores.reshape(1, steps as usize, (classes * per_column) as usize, 0);
    for t in 0..steps * per_column {
        let favorite = mix(t / 2, n) % (2 * classes) % (classes + 3) % classes;
        for c in 0..classes {
            let extra = if c == favorite { extra } else { 0.0 };
            let value = (mix(t, c + noise) % 64) as f32 / 16.0 + extra;
            let channel = (t % per_column * classes + c) as usize;
            let run = scores.run_mut(0, channel / 8);
            run[(t / per_column) as usize].as_mut_array()[channel % 8] = value;
        }
    }
    scores
}

fn show_chars(out: &mut String, decoder: &mut Decoder, crop: &Plane) {
    decoder.split_words(crop);
    for (i, c) in decoder.chars.iter().enumerate() {
        let gap = if i == 0 { "" } else { " " };
        let _ = write!(out, "{}{},{},{}", gap, c.char as u32, c.x0, c.x1);
    }
    out.push('\n');
    for word in &decoder.words {
        let text: String = decoder.chars[word.from..word.to].iter().map(|c| c.char).collect();
        let thousandths = (word.confidence * 1000.0).round();
        let _ = writeln!(out, "word {} {} {} {}", text, word.x0, word.x1, thousandths);
    }
}

const HEADS: [&str; 28] = [
    "12",
    "– 7 –",
    "(iv)",
    "Page 3 of 12",
    "3 of 12",
    "THE HISTORY OF PUMPS. 45",
    "46 A Short History",
    "Vol. 12, No. 3",
    "https://example.org/a",
    "© 2026 The Authors",
    "Journal of Pumps",
    "119",
    "chapter two",
    "and so it went on for a long while, until the water was gone.",
    "Fig. 2. A valve",
    "Table 4",
    "It was the best of pumps, and it was the worst of pumps in the whole of that town",
    "which",
    "2019.",
    "Émile ÉTÉ",
    "• 5 kg",
    "²³ Id.",
    "",
    "SEITE 7 von 12",
    "PÁGINA 3 de 12",
    "Tableau 4 : débits",
    "Abb. 3",
    "The valve is shut before the pump starts, or it",
];

/// Letters one below the other, some of them with ink beside them, and lines on every other one.
fn sideways(out: &mut String) {
    let paint = |ink: &mut Image, rows: std::ops::Range<i64>, from: i64, to: i64, level: i64| {
        for y in rows {
            ink.row_mut(y as usize)[from as usize..to as usize].fill(level as u8);
        }
    };
    for n in 0..40 {
        let (mut ink, mut y, mut suspects) = (Image::default(), 40, Vec::new());
        ink.reshape(420, 300);
        let (slope, wide) = (0.02 * (mix(n, 1) % 5 - 2) as f64, 20 + mix(n, 2) % 20);
        let ux = 1.0 / (1.0 + slope * slope).sqrt();
        for k in 0..3 + mix(n, 3) % 12 {
            let high = 8 + mix(k, n) % 14;
            paint(&mut ink, y..y + high, 130, 130 + wide, 40 + mix(k, n + 5) % 200);
            if k % 2 == 0 {
                let cx = 130.0 + 0.5 * wide as f64 + (mix(k, n + 9) % 5) as f64;
                let (cy, length) = (y as f64 + 0.5 * high as f64, 1.1 * wide as f64);
                let height = high as f64 + 6.0;
                suspects.push(Place { cx, cy, ux, uy: slope * ux, length, height, bend: 0.0 });
            }
            y += high + 1 + mix(k, n + 7) % (3 + 3 * (n % 4));
        }
        if n % 5 == 0 {
            paint(&mut ink, 40..90, 136 + wide, 156 + wide, 255);
        }
        let (ux, uy) = (ux, slope * ux);
        suspects.push(Place { cx: 40.0, cy: 40.0, ux, uy, length: 30.0, height: 20.0, bend: 0.0 });
        out.push_str("sideways ");
        for is_found in find_sideways(&ink, &suspects) {
            out.push(if is_found { '1' } else { '0' });
        }
        out.push('\n');
    }
}

/// Pages of made-up lines with heads and feet of all kinds.
fn head_rows(out: &mut String) {
    for n in 0..60 {
        let (mut boxes, mut texts) = (Vec::new(), Vec::new());
        let mut y = 20.0 + (mix(n, 1) % 60) as f64;
        let count = 4 + mix(n, 2) % 30;
        for r in 0..count {
            let is_edge = r < 3 || r + 3 >= count || mix(r, n) % 12 == 0;
            let mut x = if is_edge { 10.0 * (mix(r, n + 3) % 20) as f64 } else { 20.0 };
            for k in 0..1 + mix(r, n + 5) % 3 / 2 {
                let which = if is_edge { mix(9 * r + k, n + 7) as usize % HEADS.len() } else { 27 };
                let text = HEADS[which];
                let height = 14.0 + (mix(r + k, n + 9) % 5) as f64;
                let width = 0.45 * height * text.chars().count() as f64;
                boxes.push(Box { x0: x, x1: x + width, y: y + k as f64, height });
                texts.push(text);
                x += width + 30.0;
            }
            y += 18.0 + if is_edge { 8.0 * (mix(r, n + 11) % 6) as f64 } else { 0.0 };
        }
        let kinds = find_kinds(&boxes, &texts, 0.0, y + (mix(n, 13) % 60) as f64);
        let _ = write!(out, "heads {}", boxes.len());
        for kind in kinds {
            out.push_str(match kind {
                Kind::Body => " b",
                Kind::Header => " h",
                Kind::Footer => " f",
                Kind::PageNumber => " p",
            });
        }
        out.push('\n');
    }
}
