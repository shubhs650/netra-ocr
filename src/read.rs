// SPDX-License-Identifier: Apache-2.0

//! Reads a page: from grey pixels to text in reading order. docs/PIPELINE.md explains the steps.

use crate::clean::{Image, Ink, halve};
use crate::ctc::{Char, Decoder, Span};
use crate::cut::{Cutter, FINDER_LIMIT, LINE_HEIGHT, Place};
use crate::lines::{Fit, Lines};
use crate::net::{Net, Workspace};
use crate::order::{Box, order};
use crate::page::{Bounds, GreyPage, Line, PageText, Word, join};
use crate::skew::{SLOPE_UNITS, Skew, find_turn};
use crate::tensor::Plane;
use crate::weights::{Error, File};
use std::time::Instant;

/// Positions on a page up to this size fit 16 bits before the point and 16 after it.
const LARGEST_SIDE: usize = 16_000;
const USUAL_DPI: usize = 200;
/// Nobody can read text at less than this, so a page that claims it is wrong.
const LEAST_DPI: usize = 50;
/// Lines that tell whether the page is upside down.
const PROBES: usize = 6;
/// The probes' length, in heights, if there is a choice.
const PROBE_LENGTH: f64 = 15.0;
/// Upright text reads with at least this mean confidence. Below it, the reader also tries the
/// lines upside down.
const SURE: f32 = 0.9;

/// Both models. All threads share them.
pub struct Models {
    finder: Net,
    reader: Net,
    charset: Vec<char>,
}

fn check(holds: bool, message: &'static str) -> Result<(), Error> {
    if holds { Ok(()) } else { Err(Error(message)) }
}

impl Models {
    pub fn load(finder: &str, reader: &str) -> Result<Models, Error> {
        Models::new(&File::read(finder)?, &File::read(reader)?)
    }

    pub fn new(finder: &File, reader: &File) -> Result<Models, Error> {
        let Some(charset) = reader.text("charset") else {
            return Err(Error("reader: the weights file has no charset"));
        };
        let charset: Vec<char> = charset.chars().collect();
        let (finder, reader) = (Net::new(finder)?, Net::new(reader)?);
        check(finder.output_channels() == 3, "finder: it should give 3 maps")?;
        let classes = charset.len() + 1;
        let is_whole = reader.output_channels() % classes == 0;
        check(is_whole, "reader: its scores don't match its charset")?;
        Ok(Models { finder, reader, charset })
    }
}

/// The steps that `PageWork` counts the time of.
pub const STAGES: [&str; 9] =
    ["clean", "turn", "scale", "find lines", "fit boxes", "cut", "read lines", "decode", "order"];

/// One worker's memory. It grows to what the largest page needs, and is then reused.
#[derive(Default)]
pub struct PageWork {
    ink: Ink,
    skew: Skew,
    cutter: Cutter,
    plane: Plane,
    finder: Workspace,
    lines: Lines,
    reader: Workspace,
    decoder: Decoder,
    /// Nanoseconds in each of `STAGES`, over all pages.
    pub nanos: [u64; STAGES.len()],
}

impl PageWork {
    pub fn new() -> PageWork {
        PageWork::default()
    }

    pub fn bytes(&self) -> usize {
        self.ink.bytes()
            + self.skew.bytes()
            + self.cutter.bytes()
            + self.plane.data.capacity() * size_of::<f32>()
            + self.finder.bytes()
            + self.lines.bytes()
            + self.reader.bytes()
            + self.decoder.bytes()
    }
}

/// Counts the time between laps.
struct Watch(Instant);

impl Watch {
    fn lap(&mut self, nanos: &mut [u64; STAGES.len()], stage: usize) {
        let now = Instant::now();
        nanos[stage] += (now - self.0).as_nanos() as u64;
        self.0 = now;
    }
}

/// What the reader found in one line.
#[derive(Default)]
struct Reading {
    chars: Vec<Char>,
    words: Vec<Span>,
}

impl Reading {
    /// The sum of the characters' confidences.
    fn confidence(&self) -> f32 {
        self.chars.iter().map(|char| char.confidence).sum()
    }
}

/// Reads a page of any size. A page without pixels, or whose rows aren't all there, has no text.
pub fn read_page(models: &Models, page: &GreyPage, work: &mut PageWork) -> PageText {
    let (w, h) = (page.width, page.height);
    let mut text = PageText { width: w, height: h, lines: Vec::new() };
    let is_whole = w > 0
        && h > 0
        && page.stride >= w
        && (h - 1)
            .checked_mul(page.stride)
            .and_then(|n| n.checked_add(w))
            .is_some_and(|n| n <= page.pixels.len());
    if !is_whole {
        return text;
    }
    if w.max(h) <= LARGEST_SIDE {
        read_whole(models, page, 1, work, &mut text);
        return text;
    }
    let (small, times) = shrink(page);
    read_whole(models, &small, times, work, &mut text);
    text
}

/// Halves the page until its sides are short enough. Also returns by how much it is smaller.
fn shrink(page: &GreyPage) -> (GreyPage, usize) {
    let mut image = Image::default();
    image.reshape(page.height, page.width);
    for y in 0..page.height {
        image.row_mut(y).copy_from_slice(page.row(y));
    }
    let mut times = 1;
    while image.w.max(image.h) > LARGEST_SIDE {
        let mut half = Image::default();
        halve(&image, &mut half);
        image = half;
        times *= 2;
    }
    let dpi = if page.dpi < LEAST_DPI { USUAL_DPI } else { page.dpi };
    let dpi = (dpi / times).max(LEAST_DPI);
    let (width, height) = (image.w, image.h);
    (GreyPage { width, height, stride: width, dpi, pixels: image.data }, times)
}

/// Reads a page whose sides are `times` smaller than those of the page that `text` is for.
fn read_whole(
    models: &Models,
    page: &GreyPage,
    times: usize,
    work: &mut PageWork,
    text: &mut PageText,
) {
    let mut watch = Watch(Instant::now());
    work.ink.read(page);
    watch.lap(&mut work.nanos, 0);

    let (turns, slope) = find_turn(&work.ink.levels[1], &mut work.skew);
    // A tenth of a degree isn't worth sampling the whole page at an angle.
    let slope = if slope.abs() < 2 { 0.0 } else { slope as f64 / SLOPE_UNITS };
    watch.lap(&mut work.nanos, 1);

    let dpi = if page.dpi < LEAST_DPI { USUAL_DPI } else { page.dpi } as f64;
    let least = page.width.max(page.height) as f64 * 1.2 / FINDER_LIMIT * 100.0;
    let dpi = dpi.max(least);
    let frame = work.cutter.finder_input(&work.ink, dpi, turns, slope, false, &mut work.plane);
    watch.lap(&mut work.nanos, 2);
    if work.plane.h == 0 {
        return;
    }
    let Ok(maps) = models.finder.run(&work.plane, &mut work.finder) else { return };
    watch.lap(&mut work.nanos, 3);
    if maps.h == 0 || maps.w == 0 {
        return;
    }
    work.lines.find(maps);
    let fits = std::mem::take(&mut work.lines.found);
    let mut places: Vec<Place> = fits.iter().map(|fit| fit.on_page(&frame)).collect();
    watch.lap(&mut work.nanos, 4);

    // The probes come first, and then all other lines, from top to bottom.
    let mut sequence: Vec<usize> = (0..fits.len()).collect();
    let far = |i: usize| (fits[i].length() / fits[i].height - PROBE_LENGTH).abs();
    sequence.sort_by(|&a, &b| far(a).total_cmp(&far(b)).then(a.cmp(&b)));
    let probes = PROBES.min(fits.len());
    sequence[probes..].sort_unstable();
    let mut readings: Vec<Reading> = Vec::new();
    readings.resize_with(fits.len(), Reading::default);
    for &i in &sequence[..probes] {
        readings[i] = read_line(models, &places[i], work, &mut watch);
    }
    let is_flipped = probes > 0
        && is_upside_down(models, &sequence[..probes], &places, &mut readings, work, &mut watch);
    if is_flipped {
        places.iter_mut().for_each(turn_over);
    }
    for &i in &sequence[probes..] {
        readings[i] = read_line(models, &places[i], work, &mut watch);
    }

    let kept: Vec<usize> = (0..fits.len()).filter(|&i| !readings[i].words.is_empty()).collect();
    let boxes: Vec<Box> = kept.iter().map(|&i| upright_box(&fits[i], is_flipped)).collect();
    let limits = [text.width as i32, text.height as i32];
    for (number, block) in order(&boxes).iter().enumerate() {
        for &k in block.iter().flatten() {
            let i = kept[k];
            text.lines.push(line(&readings[i], &places[i], number, times, limits));
        }
    }
    work.lines.found = fits;
    watch.lap(&mut work.nanos, 8);
}

fn read_line(models: &Models, place: &Place, work: &mut PageWork, watch: &mut Watch) -> Reading {
    work.cutter.line(&work.ink, place, &mut work.plane);
    watch.lap(&mut work.nanos, 5);
    let scores = models.reader.run(&work.plane, &mut work.reader);
    watch.lap(&mut work.nanos, 6);
    let Ok(scores) = scores else { return Reading::default() };
    work.decoder.decode(scores, &models.charset);
    work.decoder.split_words(&work.plane);
    let reading = Reading { chars: work.decoder.chars.clone(), words: work.decoder.words.clone() };
    watch.lap(&mut work.nanos, 7);
    reading
}

/// Whether the probes read better upside down. If so, their new readings replace the old ones.
fn is_upside_down(
    models: &Models,
    probes: &[usize],
    places: &[Place],
    readings: &mut [Reading],
    work: &mut PageWork,
    watch: &mut Watch,
) -> bool {
    let mean = |readings: &mut dyn Iterator<Item = &Reading>| {
        let (mut sum, mut count) = (0.0, 0);
        for reading in readings {
            sum += reading.confidence();
            count += reading.chars.len();
        }
        if count == 0 { 0.0 } else { sum / count as f32 }
    };
    let upright = mean(&mut probes.iter().map(|&i| &readings[i]));
    if upright >= SURE {
        return false;
    }
    let mut turned = Vec::with_capacity(probes.len());
    for &i in probes {
        let mut place = places[i];
        turn_over(&mut place);
        turned.push(read_line(models, &place, work, watch));
    }
    if mean(&mut turned.iter()) <= upright {
        return false;
    }
    for (&i, reading) in probes.iter().zip(turned) {
        readings[i] = reading;
    }
    true
}

fn turn_over(place: &mut Place) {
    (place.ux, place.uy, place.bend) = (-place.ux, -place.uy, -place.bend);
}

fn upright_box(fit: &Fit, is_flipped: bool) -> Box {
    if is_flipped {
        Box { x0: -fit.x1, x1: -fit.x0, y: -fit.y, height: fit.height }
    } else {
        Box { x0: fit.x0, x1: fit.x1, y: fit.y, height: fit.height }
    }
}

fn line(reading: &Reading, place: &Place, block: usize, times: usize, limits: [i32; 2]) -> Line {
    let mut line = Line { block, ..Line::default() };
    let mut sum = 0.0;
    for span in &reading.words {
        let text: String = reading.chars[span.from..span.to].iter().map(|char| char.char).collect();
        let bounds = bounds(place, span, times, limits);
        if line.words.is_empty() {
            line.bounds = bounds;
        } else {
            line.text.push(' ');
            line.bounds = join(line.bounds, bounds);
        }
        line.text.push_str(&text);
        sum += span.confidence;
        line.words.push(Word { text, confidence: span.confidence.min(1.0), bounds });
    }
    line.confidence = (sum / line.words.len().max(1) as f32).min(1.0);
    line
}

/// The upright box on the page around a word, whose own box may be at an angle.
fn bounds(place: &Place, span: &Span, times: usize, limits: [i32; 2]) -> Bounds {
    let step = place.height * crate::cut::LINE_ROOM / LINE_HEIGHT as f64;
    let middle = place.length / step / 2.0 + crate::cut::END_ROOM as f64;
    let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for column in [span.x0, span.x1] {
        let along = (column as f64 - middle) * step;
        for side in [-0.5, 0.5] {
            let down = place.bend * along * along + side * place.height;
            let x = place.cx + along * place.ux - down * place.uy;
            let y = place.cy + along * place.uy + down * place.ux;
            for (axis, at) in [x, y].into_iter().enumerate() {
                low[axis] = low[axis].min(at * times as f64);
                high[axis] = high[axis].max(at * times as f64);
            }
        }
    }
    let first = |axis: usize| (low[axis].floor() as i32).max(0).min(limits[axis]);
    let end = |axis: usize| (high[axis].ceil() as i32).max(0).min(limits[axis]);
    [first(0), first(1), end(0), end(1)]
}
