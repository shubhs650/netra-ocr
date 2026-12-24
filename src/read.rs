// SPDX-License-Identifier: Apache-2.0

//! Reads a page: from grey pixels to text in reading order. docs/PIPELINE.md explains the steps.

use crate::clean::{Image, Ink, halve};
use crate::ctc::{Char, Decoder, Span};
use crate::cut::{Cutter, FINDER_LIMIT, LINE_HEIGHT, Place};
use crate::language::{Classes, Language};
use crate::lines::{Fit, Lines};
use crate::net::{Net, Workspace};
use crate::order::{Box, order};
use crate::page::{Bounds, GreyPage, Line, PageText, Word, join};
use crate::skew::{SLOPE_UNITS, Skew, Turn, find_turn};
use crate::tensor::Plane;
use crate::weights::{Error, File};
use std::time::Instant;

/// Positions on a page up to this size fit 16 bits before the point and 16 after it.
const LARGEST_SIDE: usize = 16_000;
const USUAL_DPI: usize = 200;
/// Nobody can read text at less than this, so a page that claims it is wrong.
const LEAST_DPI: usize = 50;
/// Lines that tell whether the page is turned right.
const PROBES: usize = 6;
/// The probes' length, in heights, if there is a choice.
const PROBE_LENGTH: f64 = 15.0;
/// Upright text reads with at least this mean confidence. Below it, the reader also tries the
/// page upside down, and maybe after a quarter turn.
const SURE: f32 = 0.9;
/// Lines with less than this mean confidence are mostly specks, pictures or the page behind.
const LEAST_CERTAIN: f32 = 0.6;

/// All models. The threads share them.
pub struct Models {
    finder: Net,
    reader: Net,
    charset: Vec<char>,
    /// It helps with doubtful lines, if there is one.
    language: Option<Language>,
    classes: Classes,
}

fn check(holds: bool, message: &'static str) -> Result<(), Error> {
    if holds { Ok(()) } else { Err(Error(message)) }
}

impl Models {
    /// Loads `finder.ntr`, `reader.ntr` and, if it is there, `language.nlm`.
    pub fn load(folder: &str) -> Result<Models, Error> {
        let finder = File::read(&format!("{}/finder.ntr", folder))?;
        let reader = File::read(&format!("{}/reader.ntr", folder))?;
        let language = format!("{}/language.nlm", folder);
        let language = match std::fs::metadata(&language) {
            Ok(_) => Some(Language::read(&language)?),
            Err(_) => None,
        };
        Models::new(&finder, &reader, language)
    }

    pub fn new(finder: &File, reader: &File, language: Option<Language>) -> Result<Models, Error> {
        let Some(charset) = reader.text("charset") else {
            return Err(Error("reader: the weights file has no charset"));
        };
        let charset: Vec<char> = charset.chars().collect();
        let (finder, reader) = (Net::new(finder)?, Net::new(reader)?);
        check(finder.output_channels() == 3, "finder: it should give 3 maps")?;
        let classes = charset.len() + 1;
        let is_whole = reader.output_channels() % classes == 0;
        check(is_whole, "reader: its scores don't match its charset")?;
        let known = language.as_ref().map(|language| language.classes(&charset));
        Ok(Models { finder, reader, charset, language, classes: known.unwrap_or_default() })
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
    /// The sum of the characters' confidences before the language model's help, and how many.
    certainty: f32,
    count: usize,
}

impl Reading {
    fn is_text(&self) -> bool {
        !self.words.is_empty() && self.certainty >= LEAST_CERTAIN * self.count as f32
    }
}

/// The page's lines after one of the turns, of which only the probes are read.
struct Attempt {
    fits: Vec<Fit>,
    places: Vec<Place>,
    readings: Vec<Reading>,
    /// Lines, of which the first are the probes.
    sequence: Vec<usize>,
    is_flipped: bool,
    certainty: f32,
    is_sure: bool,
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

    let (turn, other) = find_turn(&work.ink.levels[1], &mut work.skew);
    watch.lap(&mut work.nanos, 1);
    let dpi = if page.dpi < LEAST_DPI { USUAL_DPI } else { page.dpi } as f64;
    let least = page.width.max(page.height) as f64 * 1.2 / FINDER_LIMIT * 100.0;
    let dpi = dpi.max(least);
    let mut attempt = try_turn(models, turn, dpi, work, &mut watch);
    if let Some(other) = other.filter(|_| !attempt.is_sure) {
        let second = try_turn(models, other, dpi, work, &mut watch);
        if second.certainty > attempt.certainty {
            attempt = second;
        }
    }

    let Attempt { fits, places, mut readings, sequence, is_flipped, .. } = attempt;
    for &i in sequence.iter().skip(PROBES) {
        readings[i] = read_line(models, &places[i], work, &mut watch);
    }
    let kept: Vec<usize> = (0..fits.len()).filter(|&i| readings[i].is_text()).collect();
    let boxes: Vec<Box> = kept.iter().map(|&i| upright_box(&fits[i], is_flipped)).collect();
    let limits = [text.width as i32, text.height as i32];
    for (number, block) in order(&boxes).iter().enumerate() {
        for &k in block.iter().flatten() {
            let i = kept[k];
            text.lines.push(line(&readings[i], &places[i], number, times, limits));
        }
    }
    watch.lap(&mut work.nanos, 8);
}

/// Finds the page's lines after a turn, and reads a few of them, also upside down if need be.
fn try_turn(
    models: &Models,
    (turns, slope): Turn,
    dpi: f64,
    work: &mut PageWork,
    watch: &mut Watch,
) -> Attempt {
    // A tenth of a degree isn't worth sampling the whole page at an angle.
    let slope = if slope.abs() < 2 { 0.0 } else { slope as f64 / SLOPE_UNITS };
    let frame = work.cutter.finder_input(&work.ink, dpi, turns, slope, false, &mut work.plane);
    watch.lap(&mut work.nanos, 2);
    let mut fits = Vec::new();
    if work.plane.h > 0 {
        let maps = models.finder.run(&work.plane, &mut work.finder);
        watch.lap(&mut work.nanos, 3);
        if let Some(maps) = maps.ok().filter(|maps| maps.h > 0 && maps.w > 0) {
            work.lines.find(maps);
            fits.extend_from_slice(&work.lines.found);
        }
    }
    let mut places: Vec<Place> = fits.iter().map(|fit| fit.on_page(&frame)).collect();
    watch.lap(&mut work.nanos, 4);

    // The probes come first, and then all other lines, from top to bottom.
    let mut sequence: Vec<usize> = (0..fits.len()).collect();
    let far = |i: usize| (fits[i].length() / fits[i].height - PROBE_LENGTH).abs();
    sequence.sort_by(|&a, &b| far(a).total_cmp(&far(b)).then(a.cmp(&b)));
    let probes = PROBES.min(fits.len());
    sequence[probes..].sort_unstable();
    let mut read = Vec::with_capacity(probes);
    for &i in &sequence[..probes] {
        read.push(read_line(models, &places[i], work, watch));
    }
    let (mut certainty, mut mean) = sum_up(&read);
    let mut is_flipped = false;
    if probes > 0 && mean < SURE {
        let mut turned = Vec::with_capacity(probes);
        for &i in &sequence[..probes] {
            let mut place = places[i];
            turn_over(&mut place);
            turned.push(read_line(models, &place, work, watch));
        }
        let (other_certainty, other_mean) = sum_up(&turned);
        if other_mean > mean {
            (certainty, mean, read, is_flipped) = (other_certainty, other_mean, turned, true);
            places.iter_mut().for_each(turn_over);
        }
    }
    let mut readings: Vec<Reading> = Vec::new();
    readings.resize_with(fits.len(), Reading::default);
    for (&i, reading) in sequence.iter().zip(read) {
        readings[i] = reading;
    }
    let is_sure = mean >= SURE;
    Attempt { fits, places, readings, sequence, is_flipped, certainty, is_sure }
}

/// The sum of the characters' confidences, and their mean.
fn sum_up(readings: &[Reading]) -> (f32, f32) {
    let sum: f32 = readings.iter().map(|reading| reading.certainty).sum();
    let count: usize = readings.iter().map(|reading| reading.count).sum();
    (sum, if count == 0 { 0.0 } else { sum / count as f32 })
}

fn read_line(models: &Models, place: &Place, work: &mut PageWork, watch: &mut Watch) -> Reading {
    work.cutter.line(&work.ink, place, &mut work.plane);
    watch.lap(&mut work.nanos, 5);
    let scores = models.reader.run(&work.plane, &mut work.reader);
    watch.lap(&mut work.nanos, 6);
    let Ok(scores) = scores else { return Reading::default() };
    let decoder = &mut work.decoder;
    decoder.decode(scores, &models.charset);
    let certainty = decoder.chars.iter().map(|char| char.confidence).sum();
    let count = decoder.chars.len();
    if let Some(language) = &models.language {
        decoder.improve(scores, &models.charset, &models.classes, language);
    }
    decoder.split_words(&work.plane);
    let (chars, words) = (decoder.chars.clone(), decoder.words.clone());
    let reading = Reading { chars, words, certainty, count };
    watch.lap(&mut work.nanos, 7);
    reading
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
