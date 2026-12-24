// SPDX-License-Identifier: Apache-2.0

//! Decodes the JPEG files in the fixtures. At their own size they have to look as libjpeg decodes
//! them, and at others as a plain way to scale that. Then it damages them in many ways. The decoder
//! may refuse those or make what it can of them, but may never panic, since that ends the engine.
//! Images that the engine writes itself have to look the same when they are read again.
//!
//!     jpeg FOLDER

use netra::jpeg::Decoder;
use netra::jpeg_writer::{Picture, write};

const NAMES: [&str; 10] = [
    "grey",
    "grey_fine",
    "color",
    "color_full",
    "color_across",
    "restarts",
    "restarts_grey",
    "coarse",
    "one_pixel",
    "narrow",
];
/// The decoder rounds once, and libjpeg and the plain way round on the way too.
const NEAR: i32 = 2;
const DAMAGED: usize = 2000;
/// At a quality, the mean square of the difference to the image that was written. libjpeg's files
/// of six such images have up to 0.34 and 19.5.
const WRITTEN: [(i32, f64); 2] = [(95, 0.6), (60, 20.0)];
/// The hash of the files as the first, plain version of the writer made them (PR 67). The fast one has
/// to give the same bytes.
const PLAIN: u32 = 0xda1b_c66b;

struct Random(u64);

impl Random {
    fn below(&mut self, end: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % end as u64) as usize
    }
}

struct Image {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

fn main() {
    let folder = std::env::args().nth(1).unwrap_or_default();
    let mut decoder = Decoder::new();
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let (mut refused, mut decoded, mut hash) = (0, 0, 7u32);
    for name in NAMES {
        let good = read(&format!("{}/{}.jpg", folder, name));
        let expected = parse_pgm(&read(&format!("{}/{}.pgm", folder, name)));
        let (w, h) = (expected.width, expected.height);
        let mut out = Vec::new();
        let sizes = [
            (w, h),
            (w * 2 / 3 + 1, h * 2 / 3 + 1),
            (w / 3 + 1, h / 5 + 1),
            (w * 3 / 2, h * 2),
            (w, 1),
        ];
        for (width, height) in sizes {
            if decoder.decode(&good, (width, height), &mut out).is_err() {
                fail(name, "is refused");
            }
            if out.len() != width * height
                || most_apart(&out, &scale(&expected, width, height)) > NEAR
            {
                fail(name, &format!("looks wrong with {} by {} pixels", width, height));
            }
            hash = hash_of(&out, hash);
        }

        for round in 0..DAMAGED {
            let mut bad = good.clone();
            damage(&mut bad, round, &mut random);
            let size = (1 + random.below(120), 1 + random.below(120));
            match decoder.decode(&bad, size, &mut out) {
                Ok(()) => {
                    decoded += 1;
                    hash = hash_of(&out, hash);
                }
                Err(_) => refused += 1,
            }
        }
        // Nothing of the damage may be left for the next image.
        if decoder.decode(&good, (w, h), &mut out).is_err()
            || most_apart(&out, &expected.pixels) > NEAR
        {
            fail(name, "looks wrong after damaged images");
        }
    }
    println!("{} images look as they should at all sizes", NAMES.len());
    println!("{} damaged images, {} refused, {} decoded", refused + decoded, refused, decoded);
    check_written(&mut decoder);
    println!("hash {:08x}", hash);
    if refused == 0 || decoded == 0 {
        fail("the damage", "is not varied enough");
    }
}

/// Writes images of many sizes, with colors and without, and reads them again.
fn check_written(decoder: &mut Decoder) {
    let (mut out, mut hash, mut random) = (Vec::new(), 7, Random(0x9E37_79B9_7F4A_7C15));
    let sizes = [(1, 1), (8, 8), (9, 7), (16, 17), (33, 5), (100, 75), (200, 131)];
    for (width, height) in sizes {
        for (quality, most) in WRITTEN {
            // Slopes in both directions, and a dark box with sharp edges.
            let (a, b) = (random.below(200), random.below(200));
            let pixel = |i: usize| {
                let (x, y) = (i % width, i / width);
                let is_dark = (20..60).contains(&x) && (30..50).contains(&y);
                if is_dark { 10 } else { (30 + (x * a + y * b) / 200 % 200) as u8 }
            };
            let grey: Vec<u8> = (0..width * height).map(pixel).collect();
            let size = width.div_ceil(2) * height.div_ceil(2);
            let plane = |shift: usize| (0..size).map(|i| (i / 40 + shift) as u8).collect();
            for colors in [None, Some([plane(60), plane(140)])] {
                let picture = Picture { width, height, grey: grey.clone(), colors };
                let Some(file) = write(&picture, quality) else {
                    fail("an image", "isn't written")
                };
                if decoder.decode(&file, (width, height), &mut out).is_err() {
                    fail("a written image", "is refused");
                }
                let square = |(&a, &b): (&u8, &u8)| (a as f64 - b as f64) * (a as f64 - b as f64);
                let apart = out.iter().zip(&grey).map(square).sum::<f64>() / grey.len() as f64;
                if apart > most {
                    let size = format!("{} by {} at quality {}", width, height, quality);
                    fail("a written image", &format!("of {} is {:.2} apart", size, apart));
                }
                hash = hash_of(&file, hash);
            }
        }
    }
    if write(&Picture { width: 9, height: 9, ..Picture::default() }, 85).is_some() {
        fail("an image without pixels", "is written");
    }
    if hash != PLAIN {
        fail("the written images", &format!("aren't those of the plain version, but {:08x}", hash));
    }
    println!("{} written images look the same", 4 * sizes.len());
}

fn damage(bytes: &mut Vec<u8>, round: usize, random: &mut Random) {
    let len = bytes.len();
    match round % 5 {
        0 => bytes.truncate(random.below(len)),
        1 => {
            // In the header, where sizes and tables are.
            let at = random.below(len.min(640));
            bytes[at] = random.below(256) as u8;
        }
        2 => {
            for _ in 0..1 + random.below(20) {
                let at = random.below(len);
                bytes[at] = random.below(256) as u8;
            }
        }
        3 => {
            let at = random.below(len);
            let end = (at + 1 + random.below(100)).min(len);
            bytes.drain(at..end);
        }
        _ => {
            // A mark where none should be.
            let at = random.below(len - 1);
            (bytes[at], bytes[at + 1]) = (255, random.below(256) as u8);
        }
    }
}

/// The same as the decoder's scaling, pixel by pixel.
fn scale(image: &Image, width: usize, height: usize) -> Vec<u8> {
    let across = shares(image.width, width);
    let down = shares(image.height, height);
    let mut out = Vec::new();
    for rows in &down {
        for columns in &across {
            let mut sum = 0.0;
            for &(y, a) in rows {
                for &(x, b) in columns {
                    sum += image.pixels[y * image.width + x] as f64 * a * b;
                }
            }
            out.push((sum + 0.5) as u8);
        }
    }
    out
}

/// For each pixel of the scaled image, the pixels that it is made of, and how much of each.
fn shares(from: usize, to: usize) -> Vec<Vec<(usize, f64)>> {
    let ratio = from as f64 / to as f64;
    let mut all = Vec::new();
    for o in 0..to {
        let mut mine = Vec::new();
        if ratio >= 1.0 {
            let (start, end) = (o as f64 * ratio, (o + 1) as f64 * ratio);
            for i in 0..from {
                let part = end.min((i + 1) as f64) - start.max(i as f64);
                if part > 0.0 {
                    mine.push((i, part / ratio));
                }
            }
        } else {
            let place = ((o as f64 + 0.5) * ratio - 0.5).max(0.0).min((from - 1) as f64);
            let first = place as usize;
            let part = place - first as f64;
            mine.push((first, 1.0 - part));
            mine.push(((first + 1).min(from - 1), part));
        }
        all.push(mine);
    }
    all
}

fn most_apart(a: &[u8], b: &[u8]) -> i32 {
    let mut most = if a.len() == b.len() { 0 } else { 256 };
    for (&a, &b) in a.iter().zip(b) {
        most = most.max((a as i32 - b as i32).abs());
    }
    most
}

fn hash_of(bytes: &[u8], start: u32) -> u32 {
    let mut hash = start;
    for &byte in bytes {
        hash = hash.wrapping_mul(31).wrapping_add(byte as u32);
    }
    hash
}

fn parse_pgm(bytes: &[u8]) -> Image {
    let (mut numbers, mut at) = ([0usize; 3], 2);
    for number in &mut numbers {
        at += 1;
        while bytes[at].is_ascii_digit() {
            *number = *number * 10 + (bytes[at] - b'0') as usize;
            at += 1;
        }
    }
    Image { width: numbers[0], height: numbers[1], pixels: bytes[at + 1..].to_vec() }
}

fn read(path: &str) -> Vec<u8> {
    let Ok(bytes) = std::fs::read(path) else { fail(path, "can't be read") };
    bytes
}

fn fail(what: &str, why: &str) -> ! {
    println!("FAILED: {} {}", what, why);
    std::process::exit(1)
}
