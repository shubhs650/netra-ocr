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
use crate::net::{Net, Workspace};
use crate::tensor::{LANES, Picture, Plane};
use crate::weights::{Error, File};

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
        let (dim, heads, count, hidden) =
            (number(file, "dim")?, number(file, "heads")?, number(file, "layers")?, number(file, "hidden")?);
        let stride = number(file, "stride")?;
        if dim % (heads * LANES) != 0 || encoder.output_channels() != dim || count > 64 {
            return Err(Error("formula: sizes that don't fit together"));
        }
        let vocabulary: Vec<String> = file.text("vocabulary").unwrap_or("").split('\n').map(String::from).collect();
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
                let (vector, place) = (&self.tokens[token * d..][..d], &self.places[step * d..][..d]);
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
    fn prepare(&self, picture: &dyn Picture, i: usize, work: &mut FormulaWork) -> Result<(), Error> {
        let Some((h, w)) = picture.size() else {
            return Err(Error("formula: a picture without its pixels"));
        };
        let (most_h, most_w) = self.largest();
        if h == 0 || w == 0 || h > most_h || w > most_w {
            return Err(Error("formula: a picture that is too large"));
        }
        // The encoder sees the picture with paper up to a multiple of its stride, as in training.
        let (ph, pw) = (h.div_ceil(self.stride) * self.stride, w.div_ceil(self.stride) * self.stride);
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
            work.attend.few(&work.q, r, &reading.self_keys[l], &reading.self_values[l], self.heads, &mut work.a, r);
        }
        layer.so.run(&work.a, Act::None, &mut work.t, &mut work.scratch);
        work.x.add(&work.t);
        layer.norm2.run(&work.x, &mut work.h);
        layer.cq.run(&work.h, Act::None, &mut work.q, &mut work.scratch);
        for (r, &i) in active.iter().enumerate() {
            let reading = &work.readings[i];
            work.attend.many(&work.q, r, &reading.keys[l], &reading.values[l], self.heads, &mut work.a, r);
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
                if is_command(last) && token.chars().next().is_some_and(|c| c.is_alphabetic() || c == '*') {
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
