// SPDX-License-Identifier: Apache-2.0

//! The formula reader: pictures of formulas in, LaTeX out. `train/netra/formulas.py` is its twin and
//! trains it.
//!
//! The encoder is a network as all others (`net.rs`), and gives a map at 1/16 of the picture. Each
//! place gets the vectors of its row and its column, and a layer norm. The decoder is a transformer
//! with its norms first, whose matrices are all `Linear` layers. It reads all pictures of a page at
//! once, so that each step reads the weights once for all of them, and each picture drops out when it
//! has ended.

use crate::act::Act;
use crate::attention::{Attend, Keys, Linear, Norm, Rows, Scratch};
use crate::document::{Math, Part, Role};
use crate::net::{Net, Workspace};
use crate::page::{GreyPage, Line, PageText, Word};
use crate::pictures::cut;
use crate::regions::Seen;
use crate::tensor::{LANES, Picture, Plane};
use crate::weights::{Error, File};
use std::sync::{Mutex, MutexGuard};

/// The token that ends a formula, and the one that the decoder starts from.
pub const END: usize = 0;
pub const START: usize = 1;
/// A space inside text, as a token.
pub const SPACE: &str = "\u{2423}";
const MOST_TOKENS: usize = 4096;

struct Layer {
    norm1: Norm,
    norm2: Norm,
    norm3: Norm,
    sq: Linear,
    sk: Linear,
    sv: Linear,
    so: Linear,
    cq: Linear,
    ck: Linear,
    cv: Linear,
    co: Linear,
    up: Linear,
    down: Linear,
}

pub struct Formula {
    encoder: Net,
    stride: usize,
    dim: usize,
    heads: usize,
    layers: Vec<Layer>,
    /// The vectors of the map's rows and columns, `[rows][dim]` and `[columns][dim]`.
    rows: Vec<f32>,
    columns: Vec<f32>,
    memory_norm: Norm,
    tokens: Vec<f32>,
    places: Vec<f32>,
    norm: Norm,
    scores: Linear,
    pub vocabulary: Vec<String>,
}

/// What one picture keeps while it is read.
#[derive(Default)]
struct Reading {
    self_keys: Vec<Rows>,
    self_values: Vec<Rows>,
    keys: Vec<Keys>,
    values: Vec<Rows>,
    tokens: Vec<usize>,
    is_done: bool,
}

/// What one worker needs to read formulas. It keeps its memory from run to run.
#[derive(Default)]
pub struct FormulaWork {
    net: Workspace,
    scratch: Scratch,
    attend: Attend,
    picture: Plane,
    readings: Vec<Reading>,
    x: Rows,
    h: Rows,
    q: Rows,
    k: Rows,
    v: Rows,
    a: Rows,
    t: Rows,
    u: Rows,
    s: Rows,
    row: Vec<f32>,
}

fn number(file: &File, key: &str) -> Result<usize, Error> {
    match file.text(key).and_then(|v| v.parse::<usize>().ok()) {
        Some(v) if v > 0 && v <= 1 << 16 => Ok(v),
        _ => Err(Error("formula: a size is missing from the file")),
    }
}

fn table(file: &File, name: &str, width: usize) -> Result<Vec<f32>, Error> {
    let Some(i) = file.find(name) else {
        return Err(Error("formula: a table of vectors is missing"));
    };
    let values = file.values(i);
    let dims = &file.tensors[i].dims;
    if dims.len() != 2 || dims[1] != width || values.is_empty() {
        return Err(Error("formula: a table of vectors has the wrong shape"));
    }
    Ok(values.to_vec())
}

impl Formula {
    pub fn new(file: &File) -> Result<Formula, Error> {
        if file.text("model") != Some("formula") {
            return Err(Error("formula: not a formula reader"));
        }
        let encoder = Net::new(file)?;
        let (dim, heads, count, hidden) = (
            number(file, "dim")?,
            number(file, "heads")?,
            number(file, "layers")?,
            number(file, "hidden")?,
        );
        let stride = number(file, "stride")?;
        if dim % (heads * LANES) != 0 || encoder.output_channels() != dim || count > 64 {
            return Err(Error("formula: sizes that don't fit together"));
        }
        let vocabulary: Vec<String> =
            file.text("vocabulary").unwrap_or("").split('\n').map(String::from).collect();
        let mut layers = Vec::new();
        for i in 0..count {
            let linear = |name: &str, k: usize, cout: usize| -> Result<Linear, Error> {
                let layer = Linear::of(file, &format!("{i}.{name}"))?;
                if layer.k != k || layer.cout != cout {
                    return Err(Error("formula: a linear layer has the wrong size"));
                }
                Ok(layer)
            };
            let norm = |name: &str| Norm::of(file, &format!("{i}.{name}"), dim);
            layers.push(Layer {
                norm1: norm("norm1")?,
                norm2: norm("norm2")?,
                norm3: norm("norm3")?,
                sq: linear("sq", dim, dim)?,
                sk: linear("sk", dim, dim)?,
                sv: linear("sv", dim, dim)?,
                so: linear("so", dim, dim)?,
                cq: linear("cq", dim, dim)?,
                ck: linear("ck", dim, dim)?,
                cv: linear("cv", dim, dim)?,
                co: linear("co", dim, dim)?,
                up: linear("up", dim, hidden)?,
                down: linear("down", hidden, dim)?,
            });
        }
        let tokens = table(file, "tokens", dim)?;
        if tokens.len() != vocabulary.len() * dim || vocabulary.len() <= START {
            return Err(Error("formula: the vocabulary and the tokens differ"));
        }
        let bias = file.find("bias").map(|i| file.values(i)).unwrap_or(&[]);
        if bias.len() != vocabulary.len() {
            return Err(Error("formula: the scores have no bias"));
        }
        // The tokens' vectors give the scores, in 8 bits if the file has a copy of them so.
        let scores = match file.find("scores.w") {
            Some(_) => Linear::of(file, "scores")?,
            None => Linear::float(dim, vocabulary.len(), &tokens, bias),
        };
        if scores.k != dim || scores.cout != vocabulary.len() {
            return Err(Error("formula: the scores have the wrong size"));
        }
        Ok(Formula {
            encoder,
            stride,
            dim,
            heads,
            layers,
            rows: table(file, "rows", dim)?,
            columns: table(file, "columns", dim)?,
            memory_norm: Norm::of(file, "memory.norm", dim)?,
            places: table(file, "places", dim)?,
            norm: Norm::of(file, "norm", dim)?,
            tokens,
            scores,
            vocabulary,
        })
    }

    /// The most tokens of one formula.
    pub fn longest(&self) -> usize {
        self.places.len() / self.dim
    }

    /// The largest picture, in pixels down and across.
    pub fn largest(&self) -> (usize, usize) {
        (self.rows.len() / self.dim * self.stride, self.columns.len() / self.dim * self.stride)
    }

    /// Reads pictures of formulas, 0 for paper and 1 for ink, at most `most` tokens each. Gives their
    /// tokens without END. `keep` sees the scores of each step of each picture, for tests.
    pub fn read(
        &self,
        pictures: &[&dyn Picture],
        most: usize,
        work: &mut FormulaWork,
        keep: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<Vec<Vec<usize>>, Error> {
        let most = most.min(self.longest()).min(MOST_TOKENS);
        work.readings.resize_with(pictures.len(), Reading::default);
        for (i, picture) in pictures.iter().enumerate() {
            self.prepare(*picture, i, work)?;
        }
        let d = self.dim;
        let mut active: Vec<usize> = (0..pictures.len()).collect();
        for step in 0..most {
            if active.is_empty() {
                break;
            }
            let n = active.len();
            let room = n.max(work.x.stride);
            work.x.reshape(n, d, room);
            for (r, &i) in active.iter().enumerate() {
                let token = work.readings[i].tokens.last().copied().unwrap_or(START);
                work.row.clear();
                let (vector, place) =
                    (&self.tokens[token * d..][..d], &self.places[step * d..][..d]);
                work.row.extend(vector.iter().zip(place).map(|(a, b)| a + b));
                work.x.set_row(r, &work.row);
            }
            for (l, layer) in self.layers.iter().enumerate() {
                self.layer(l, layer, &active, work);
            }
            self.norm.run(&work.x, &mut work.h);
            self.scores.run(&work.h, Act::None, &mut work.s, &mut work.scratch);
            for (r, &i) in active.iter().enumerate() {
                work.s.row(r, &mut work.row);
                keep(i, &work.row);
                let mut best = 0;
                for (k, &score) in work.row.iter().enumerate() {
                    if score > work.row[best] {
                        best = k;
                    }
                }
                let reading = &mut work.readings[i];
                if best == END {
                    reading.is_done = true;
                } else {
                    reading.tokens.push(best);
                }
            }
            active.retain(|&i| !work.readings[i].is_done);
        }
        Ok(work.readings[..pictures.len()].iter().map(|r| r.tokens.clone()).collect())
    }

    /// Runs the encoder on picture `i`, and readies its keys and values for every layer.
    fn prepare(
        &self,
        picture: &dyn Picture,
        i: usize,
        work: &mut FormulaWork,
    ) -> Result<(), Error> {
        let Some((h, w)) = picture.size() else {
            return Err(Error("formula: a picture without its pixels"));
        };
        let (most_h, most_w) = self.largest();
        if h == 0 || w == 0 || h > most_h || w > most_w {
            return Err(Error("formula: a picture that is too large"));
        }
        // The encoder sees the picture with paper up to a multiple of its stride, as in training.
        let (ph, pw) =
            (h.div_ceil(self.stride) * self.stride, w.div_ceil(self.stride) * self.stride);
        work.picture.h = ph;
        work.picture.w = pw;
        work.picture.data.clear();
        work.picture.data.resize(ph * pw, 0.0);
        for y in 0..h {
            picture.copy_row(y, &mut work.picture.data[y * pw..y * pw + w]);
        }
        let map = self.encoder.run(&work.picture, &mut work.net)?;
        let (mh, mw, d) = (map.h, map.w, self.dim);
        if mh * self.dim > self.rows.len() || mw * self.dim > self.columns.len() {
            return Err(Error("formula: a picture that is too large"));
        }
        // The map's places in reading order, each with the vectors of its row and column.
        let room = (mh * mw).max(work.a.stride);
        work.a.reshape(mh * mw, d, room);
        for y in 0..mh {
            for x in 0..mw {
                work.row.clear();
                let (row, column) = (&self.rows[y * d..][..d], &self.columns[x * d..][..d]);
                for c in 0..d {
                    work.row.push(map.get(y, x, c) + row[c] + column[c]);
                }
                work.a.set_row(y * mw + x, &work.row);
            }
        }
        self.memory_norm.run(&work.a, &mut work.h);
        let reading = &mut work.readings[i];
        reading.tokens.clear();
        reading.is_done = false;
        let count = self.layers.len();
        reading.keys.resize_with(count, Keys::default);
        reading.values.resize_with(count, Rows::default);
        reading.self_keys.resize_with(count, Rows::default);
        reading.self_values.resize_with(count, Rows::default);
        for (l, layer) in self.layers.iter().enumerate() {
            layer.ck.run(&work.h, Act::None, &mut work.k, &mut work.scratch);
            reading.keys[l].set(&work.k);
            layer.cv.run(&work.h, Act::None, &mut reading.values[l], &mut work.scratch);
            let room = reading.self_keys[l].stride.max(16);
            reading.self_keys[l].reshape(0, d, room);
            reading.self_values[l].reshape(0, d, room);
        }
        Ok(())
    }

    /// One layer of the decoder, for the rows of `x`, which are the pictures in `active`.
    fn layer(&self, l: usize, layer: &Layer, active: &[usize], work: &mut FormulaWork) {
        let (n, d) = (active.len(), self.dim);
        layer.norm1.run(&work.x, &mut work.h);
        layer.sq.run(&work.h, Act::None, &mut work.q, &mut work.scratch);
        layer.sk.run(&work.h, Act::None, &mut work.k, &mut work.scratch);
        layer.sv.run(&work.h, Act::None, &mut work.v, &mut work.scratch);
        let room = n.max(work.a.stride);
        work.a.reshape(n, d, room);
        for (r, &i) in active.iter().enumerate() {
            let reading = &mut work.readings[i];
            let j = reading.self_keys[l].grow();
            reading.self_keys[l].copy_row(j, &work.k, r);
            let j = reading.self_values[l].grow();
            reading.self_values[l].copy_row(j, &work.v, r);
            let reading = &work.readings[i];
            work.attend.few(
                &work.q,
                r,
                &reading.self_keys[l],
                &reading.self_values[l],
                self.heads,
                &mut work.a,
                r,
            );
        }
        layer.so.run(&work.a, Act::None, &mut work.t, &mut work.scratch);
        work.x.add(&work.t);
        layer.norm2.run(&work.x, &mut work.h);
        layer.cq.run(&work.h, Act::None, &mut work.q, &mut work.scratch);
        for (r, &i) in active.iter().enumerate() {
            let reading = &work.readings[i];
            work.attend.many(
                &work.q,
                r,
                &reading.keys[l],
                &reading.values[l],
                self.heads,
                &mut work.a,
                r,
            );
        }
        layer.co.run(&work.a, Act::None, &mut work.t, &mut work.scratch);
        work.x.add(&work.t);
        layer.norm3.run(&work.x, &mut work.h);
        layer.up.run(&work.h, Act::Relu, &mut work.u, &mut work.scratch);
        layer.down.run(&work.u, Act::None, &mut work.t, &mut work.scratch);
        work.x.add(&work.t);
    }

    /// The LaTeX of some tokens, as `latex.joined` in Python writes it.
    pub fn latex(&self, tokens: &[usize]) -> String {
        let mut out = String::new();
        let mut last: &str = "";
        for &t in tokens {
            let Some(token) = self.vocabulary.get(t) else {
                continue;
            };
            if token.as_str() == SPACE {
                out.push(' ');
            } else {
                if is_command(last)
                    && token.chars().next().is_some_and(|c| c.is_alphabetic() || c == '*')
                {
                    out.push(' ');
                }
                out.push_str(token);
            }
            last = token;
        }
        out
    }
}

/// Whether a token is a backslash and letters, maybe with a star.
fn is_command(token: &str) -> bool {
    let name = token.strip_suffix('*').unwrap_or(token);
    name.len() > 1 && name.starts_with('\\') && name[1..].bytes().all(|b| b.is_ascii_alphabetic())
}

/// The formula reader as the workers of a document use it. Each page's formulas are read together.
pub struct Formulas {
    reader: Formula,
    /// Work for each worker, which takes one for a page and gives it back.
    works: Mutex<Vec<FormulaWork>>,
}

/// The resolution that the reader learned at: a line of text about 32 pixels from the next.
const DPI: usize = 200;
/// Around the lines of a formula, in the height of a line, up and down and to the sides.
const ABOVE: f64 = 0.65;
const BESIDE: f64 = 0.4;
/// To the sides of a formula inside a line, which has words close by.
const BESIDE_INLINE: f64 = 0.15;
/// Pixels of paper around the ink of a formula at `DPI`, as the pictures that the reader learned from have.
const MARGIN: usize = 12;
/// From this on a pixel is ink, to tell which ink belongs to a formula.
const INKED: f32 = 0.3;
/// Fewer pixels of ink than this, away from the formula's words, are dust.
const DUST: usize = 3;

/// Where the LaTeX of a picture goes: to a part that is a formula, or into a part's line.
enum Place {
    Part(usize),
    Inline(usize, Math),
}

impl Formulas {
    pub fn read(path: &str) -> Result<Formulas, Error> {
        let file = File::read(path)?;
        Ok(Formulas { reader: Formula::new(&file)?, works: Mutex::new(Vec::new()) })
    }

    /// Reads the formulas among `parts` from the page's image and gives each its LaTeX, and so the
    /// formulas inside lines that the page network found. A formula that doesn't fit or doesn't end
    /// keeps its words. Gives how many pictures it read.
    pub fn add_latex(&self, image: &GreyPage, page: &PageText, parts: &mut [Part]) -> usize {
        let mut planes = Vec::new();
        let mut places = Vec::new();
        for (k, part) in parts.iter().enumerate() {
            if part.role != Role::Formula || part.grid.is_some() || part.area.is_some() {
                continue;
            }
            let lines: Vec<&Line> = part.lines.iter().filter_map(|&i| page.lines.get(i)).collect();
            let Some((area, cores)) = area_of(&lines) else { continue };
            if let Some(plane) = self.picture(image, page, area, &cores) {
                planes.push(plane);
                places.push(Place::Part(k));
            }
        }
        for (math, area, core) in inline_formulas(page) {
            // Only in parts of running text. Formulas and tables are read otherwise.
            let Some(k) = parts.iter().position(|part| {
                part.lines.contains(&math.line)
                    && part.grid.is_none()
                    && part.area.is_none()
                    && !matches!(part.role, Role::Formula | Role::Table)
            }) else {
                continue;
            };
            if let Some(plane) = self.picture(image, page, area, &[core]) {
                planes.push(plane);
                places.push(Place::Inline(k, math));
            }
        }
        if planes.is_empty() {
            return 0;
        }
        let pictures: Vec<&dyn Picture> = planes.iter().map(|p| p as &dyn Picture).collect();
        let mut work = lock(&self.works).pop().unwrap_or_default();
        let most = self.reader.longest();
        if let Ok(found) = self.reader.read(&pictures, most, &mut work, &mut |_, _| {}) {
            for (tokens, place) in found.iter().zip(places) {
                if tokens.is_empty() || tokens.len() >= most {
                    continue;
                }
                let latex = self.reader.latex(tokens);
                match place {
                    Place::Part(k) => parts[k].latex = Some(latex),
                    Place::Inline(k, math) => parts[k].math.push(Math { latex, ..math }),
                }
            }
        }
        lock(&self.works).push(work);
        planes.len()
    }

    /// The picture of a formula as the reader takes it, from an area of the page with some paper around:
    /// the ink that meets the formula's own boxes, or that lies wholly inside the area, with `MARGIN`
    /// around it. Ink at the area's edge that meets none of them is a neighbour's. All in the units of
    /// `Line::place`.
    fn picture(
        &self,
        image: &GreyPage,
        page: &PageText,
        area: [f64; 4],
        cores: &[[f64; 4]],
    ) -> Option<Plane> {
        let picture = cut(image, page, area)?;
        if picture.width == 0
            || picture.height == 0
            || picture.grey.len() != picture.width * picture.height
        {
            return None;
        }
        let plane = ink(&picture.grey, picture.width, picture.height, image.dpi);
        // From the units of the page to the plane's pixels.
        let (across, down) =
            (plane.w as f64 / (area[2] - area[0]), plane.h as f64 / (area[3] - area[1]));
        let x = |v: f64| (((v - area[0]) * across).round().max(0.0) as usize).min(plane.w);
        let y = |v: f64| (((v - area[1]) * down).round().max(0.0) as usize).min(plane.h);
        let mut boxes = Vec::new();
        for c in cores {
            boxes.push([x(c[0]), y(c[1]), x(c[2]), y(c[3])]);
        }
        let plane = own_ink(plane, &boxes)?;
        let (most_h, most_w) = self.reader.largest();
        (plane.h <= most_h && plane.w <= most_w).then_some(plane)
    }
}

/// The formulas inside lines that the page network found, each with the area to cut and the box of its
/// words, in the units of `Line::place`.
fn inline_formulas(page: &PageText) -> Vec<(Math, [f64; 4], [f64; 4])> {
    let mut out = Vec::new();
    let Some(sight) = &page.sight else { return out };
    for region in sight.regions.iter().filter(|r| r.kind == Seen::Inline) {
        let [x0, y0, x1, y1] = region.area.map(|v| v as f64);
        let middle = (y0 + y1) / 2.0;
        // The line that the network looked at for it.
        let mut best = None;
        for (i, line) in page.lines.iter().enumerate() {
            let off = (line.place.y - middle).abs();
            let meets = line.place.x0 < x1 && x0 < line.place.x1;
            let is_nearer = match best {
                Some((_, o)) => off < o,
                None => true,
            };
            if meets && off < 0.25 * line.place.height && is_nearer {
                best = Some((i, off));
            }
        }
        let Some((i, _)) = best else { continue };
        let line = &page.lines[i];
        let inside = |w: &Word| {
            let middle = (w.extent.0 + w.extent.1) / 2.0;
            x0 <= middle && middle <= x1
        };
        let Some(from) = line.words.iter().position(|w| inside(w)) else { continue };
        let to = from + line.words[from..].iter().take_while(|w| inside(w)).count();
        let (left, right) =
            (x0.min(line.words[from].extent.0), x1.max(line.words[to - 1].extent.1));
        let height = line.place.height;
        if !(right > left && height > 0.0) {
            continue;
        }
        let core = [left, line.place.y - height / 2.0, right, line.place.y + height / 2.0];
        let area = [
            left - BESIDE_INLINE * height,
            line.place.y - ABOVE * height,
            right + BESIDE_INLINE * height,
            line.place.y + ABOVE * height,
        ];
        out.push((Math { line: i, from, to, latex: String::new() }, area, core));
    }
    out
}

/// The ink of a plane that belongs to a formula, with `MARGIN` of paper around: each piece of ink that
/// meets one of `boxes`, or doesn't reach the plane's edge, and isn't dust.
pub fn own_ink(plane: Plane, boxes: &[[usize; 4]]) -> Option<Plane> {
    let (h, w) = (plane.h, plane.w);
    let is_ink = |i: usize| plane.data[i] >= INKED;
    let in_box =
        |x: usize, y: usize| boxes.iter().any(|b| b[0] <= x && x < b[2] && b[1] <= y && y < b[3]);
    // 0 is paper or not looked at yet, 1 is dropped ink, 2 is kept ink.
    let mut state = vec![0u8; h * w];
    let mut stack = Vec::new();
    let mut piece = Vec::new();
    let (mut left, mut top, mut right, mut bottom) = (w, h, 0, 0);
    for start in 0..h * w {
        if state[start] != 0 || !is_ink(start) {
            continue;
        }
        piece.clear();
        stack.push(start);
        state[start] = 1;
        let (mut meets, mut at_edge) = (false, false);
        while let Some(i) = stack.pop() {
            piece.push(i);
            let (x, y) = (i % w, i / w);
            meets |= in_box(x, y);
            at_edge |= x == 0 || y == 0 || x + 1 == w || y + 1 == h;
            for (dx, dy) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                let (nx, ny) = (x as isize + dx, y as isize + dy);
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let n = ny as usize * w + nx as usize;
                if state[n] == 0 && is_ink(n) {
                    state[n] = 1;
                    stack.push(n);
                }
            }
        }
        if meets || (!at_edge && piece.len() >= DUST) {
            for &i in &piece {
                state[i] = 2;
                let (x, y) = (i % w, i / w);
                (left, top, right, bottom) =
                    (left.min(x), top.min(y), right.max(x + 1), bottom.max(y + 1));
            }
        }
    }
    if right <= left || bottom <= top {
        return None;
    }
    // The smooth edges of kept ink stay, those of dropped ink go with it.
    let (left, top) = (left.saturating_sub(1), top.saturating_sub(1));
    let (right, bottom) = ((right + 1).min(w), (bottom + 1).min(h));
    let (oh, ow) = (bottom - top + 2 * MARGIN, right - left + 2 * MARGIN);
    let mut data = vec![0.0f32; oh * ow];
    for y in top..bottom {
        for x in left..right {
            let i = y * w + x;
            let near_dropped = || {
                (y.saturating_sub(1)..(y + 2).min(h)).any(|ny| {
                    (x.saturating_sub(1)..(x + 2).min(w)).any(|nx| state[ny * w + nx] == 1)
                })
            };
            let keep = state[i] == 2 || (state[i] == 0 && !near_dropped());
            if keep {
                data[(y - top + MARGIN) * ow + x - left + MARGIN] = plane.data[i];
            }
        }
    }
    Some(Plane { h: oh, w: ow, data })
}

/// What the lines of a formula cover, with some paper around, and the box of each line's words, but
/// without a number at the end of a line such as "(12)" or "(2.3a)", which isn't part of the formula.
fn area_of(lines: &[&Line]) -> Option<([f64; 4], Vec<[f64; 4]>)> {
    let (mut x0, mut y0, mut x1, mut y1) =
        (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let height = lines.iter().map(|line| line.place.height).fold(0.0, f64::max);
    let mut cores = Vec::new();
    for line in lines {
        let mut words = &line.words[..];
        if let Some((last, rest)) = words.split_last()
            && !rest.is_empty()
            && is_number(&last.text)
        {
            words = rest;
        }
        let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
        for word in words {
            left = left.min(word.extent.0);
            right = right.max(word.extent.1);
        }
        let half = line.place.height / 2.0;
        if right > left {
            cores.push([left, line.place.y - half, right, line.place.y + half]);
        }
        (x0, x1) = (x0.min(left), x1.max(right));
        y0 = y0.min(line.place.y - ABOVE * line.place.height);
        y1 = y1.max(line.place.y + ABOVE * line.place.height);
    }
    let is_sound = x1 > x0 && y1 > y0 && height > 0.0;
    is_sound.then(|| ([x0 - BESIDE * height, y0, x1 + BESIDE * height, y1], cores))
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Whether a word is the number of an equation.
fn is_number(word: &str) -> bool {
    let Some(inner) = word.strip_prefix('(').and_then(|w| w.strip_suffix(')')) else {
        return false;
    };
    let mut chars = inner.chars();
    chars.next().is_some_and(|c| c.is_ascii_digit())
        && inner.len() <= 8
        && inner.chars().all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
}

/// A picture as the reader takes it: 0 for paper and 1 for ink, at `DPI`. The paper is the
/// brightest that a tenth of the pixels reach, and the darkest pixel is full ink. `grey` has
/// `width` times `height` pixels, and neither is 0.
fn ink(grey: &[u8], width: usize, height: usize, dpi: usize) -> Plane {
    let mut counts = [0usize; 256];
    grey.iter().for_each(|&g| counts[g as usize] += 1);
    let (mut seen, mut paper) = (0, 255);
    for level in (0..256).rev() {
        seen += counts[level];
        if seen * 10 >= grey.len() {
            paper = level;
            break;
        }
    }
    let darkest = (0..256).find(|&level| counts[level] > 0).unwrap_or(0);
    let range = (paper as f32 - darkest as f32).max(32.0);
    let at =
        |x: usize, y: usize| ((paper as f32 - grey[y * width + x] as f32) / range).clamp(0.0, 1.0);
    let scale = DPI as f64 / dpi.max(1) as f64;
    if (0.9..=1.1).contains(&scale) {
        let data = (0..height * width).map(|i| at(i % width, i / width)).collect();
        return Plane { h: height, w: width, data };
    }
    // Other resolutions are sampled between pixels.
    let (h, w) = (
        ((height as f64 * scale).round() as usize).max(1),
        ((width as f64 * scale).round() as usize).max(1),
    );
    let mut data = Vec::with_capacity(h * w);
    for y in 0..h {
        let fy = ((y as f64 + 0.5) / scale - 0.5).clamp(0.0, (height - 1) as f64);
        let (y0, dy) = (fy as usize, (fy - fy.floor()) as f32);
        let y1 = (y0 + 1).min(height - 1);
        for x in 0..w {
            let fx = ((x as f64 + 0.5) / scale - 0.5).clamp(0.0, (width - 1) as f64);
            let (x0, dx) = (fx as usize, (fx - fx.floor()) as f32);
            let x1 = (x0 + 1).min(width - 1);
            let top = at(x0, y0) * (1.0 - dx) + at(x1, y0) * dx;
            let bottom = at(x0, y1) * (1.0 - dx) + at(x1, y1) * dx;
            data.push(top * (1.0 - dy) + bottom * dy);
        }
    }
    Plane { h, w, data }
}
