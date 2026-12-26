// SPDX-License-Identifier: Apache-2.0

//! The parts of a transformer: rows of vectors, linear layers, layer norms and attention.
//!
//! A matrix of rows is laid out as the matrix kernels take it, which is a tensor's row with its rows
//! as pixels: value `c` of row `r` is lane `c % 8` of vector `(c / 8) * stride + r`. So a linear layer is
//! one call of `gemm` or `quant`, whatever the number of rows, and its weights are read once for all.

use crate::act::Act;
use crate::gemm::{Packed, Runs, RunsMut};
use crate::quant::{Number, Quantized};
use crate::tensor::{LANES, V, blocks, zero};
use crate::weights::{Error, File, Format};
use std::simd::num::SimdFloat;
use std::simd::{StdFloat, f32x8};

/// Rows of values, `stride` apart in each block of 8 values.
#[derive(Clone, Default)]
pub struct Rows {
    pub n: usize,
    pub c: usize,
    pub stride: usize,
    data: Vec<V>,
}

impl Rows {
    /// Room for `room` rows of `c` values, of which `n` are in use. Old values stay where they fit.
    pub fn reshape(&mut self, n: usize, c: usize, room: usize) {
        let room = room.max(n).max(1);
        if c != self.c || room != self.stride {
            // Each block moves to its new place, from the last one on, so that none is overwritten.
            let (old_stride, kept) = (self.stride, self.n.min(n).min(room));
            let nb = blocks(c);
            let old_nb = blocks(self.c).min(nb);
            let mut data = vec![zero(); nb * room];
            for b in 0..old_nb {
                data[b * room..b * room + kept]
                    .copy_from_slice(&self.data[b * old_stride..b * old_stride + kept]);
            }
            self.data = data;
        }
        (self.n, self.c, self.stride) = (n, c, room);
    }

    /// One more row, with room for more if there is none.
    pub fn grow(&mut self) -> usize {
        if self.n == self.stride {
            let (n, c) = (self.n, self.c);
            self.reshape(n, c, 2 * self.stride);
        }
        self.n += 1;
        self.n - 1
    }

    pub fn blocks(&self) -> usize {
        blocks(self.c)
    }

    /// Block `b` of all rows in use.
    #[inline]
    pub fn block(&self, b: usize) -> &[V] {
        &self.data[b * self.stride..b * self.stride + self.n]
    }

    #[inline]
    pub fn block_mut(&mut self, b: usize) -> &mut [V] {
        &mut self.data[b * self.stride..b * self.stride + self.n]
    }

    #[inline]
    pub fn at(&self, r: usize, b: usize) -> V {
        self.data[b * self.stride + r]
    }

    #[inline]
    pub fn put(&mut self, r: usize, b: usize, v: V) {
        self.data[b * self.stride + r] = v;
    }

    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.at(r, c / LANES).to_array()[c % LANES]
    }

    /// Row `r` as plain values.
    pub fn row(&self, r: usize, out: &mut Vec<f32>) {
        out.clear();
        for b in 0..self.blocks() {
            out.extend_from_slice(self.at(r, b).as_array());
        }
        out.truncate(self.c);
    }

    /// Sets row `r` to `values`, of which there are `c`.
    pub fn set_row(&mut self, r: usize, values: &[f32]) {
        for b in 0..self.blocks() {
            let mut lanes = [0.0; LANES];
            for (lane, value) in lanes.iter_mut().zip(values.iter().skip(b * LANES)) {
                *lane = *value;
            }
            self.put(r, b, V::from_array(lanes));
        }
    }

    /// Copies row `from` of `other` to row `to` of this one, which has as many values.
    pub fn copy_row(&mut self, to: usize, other: &Rows, from: usize) {
        for b in 0..self.blocks() {
            self.put(to, b, other.at(from, b));
        }
    }

    /// Adds another one of the same shape.
    pub fn add(&mut self, other: &Rows) {
        for b in 0..self.blocks() {
            let (to, from) = (b * self.stride, b * other.stride);
            for (x, y) in
                self.data[to..to + self.n].iter_mut().zip(&other.data[from..from + self.n])
            {
                *x += *y;
            }
        }
    }

    fn runs(&self) -> Runs<'_> {
        Runs { data: &self.data, stride: self.stride, first: 0 }
    }

    fn runs_mut(&mut self, first: usize) -> RunsMut<'_> {
        RunsMut { data: &mut self.data, stride: self.stride, first }
    }
}

/// What a worker needs for linear layers with 8-bit weights.
#[derive(Default)]
pub struct Scratch {
    numbers: Vec<Number>,
    shifted: Vec<V>,
}

enum Kernel {
    Float(Packed),
    /// With what to add to each block of inputs before they become bytes, for inputs that can be negative.
    Small(Quantized, Vec<V>),
}

/// `x` times a matrix, plus a bias, for each row.
pub struct Linear {
    pub k: usize,
    pub cout: usize,
    kernel: Kernel,
}

impl Linear {
    /// `weight` holds `[cout][k]`.
    pub fn float(k: usize, cout: usize, weight: &[f32], bias: &[f32]) -> Linear {
        let kernel = Packed::new(k, cout, |o, i| weight[o * k + i], bias);
        Linear { k, cout, kernel: Kernel::Float(kernel) }
    }

    /// The same with 8-bit weights, as WEIGHTS_FORMAT.md has them, and inputs that are first moved
    /// up by `zero / step`, so that those below 0 have numbers too. Then the bias takes back what that
    /// adds: `scale * zero` times the sum of the output's weights.
    pub fn small(
        k: usize,
        cout: usize,
        weight: &[i8],
        scales: &[f32],
        bias: &[f32],
        zero: f32,
    ) -> Option<Linear> {
        let steps = &scales[..k];
        let mut moved = bias.to_vec();
        for (o, b) in moved.iter_mut().enumerate() {
            let sum: i32 = weight[o * k..][..k].iter().map(|&w| w as i32).sum();
            *b -= scales[k + o] * zero * sum as f32;
        }
        let kernel =
            Quantized::new(k, cout, |o, i| weight[o * k + i], |i| steps[i], &scales[k..], &moved)?;
        let mut shift = vec![V::splat(0.0); blocks(k)];
        for (i, step) in steps.iter().enumerate() {
            let value = if *step > 0.0 { zero / step } else { 0.0 };
            shift[i / LANES].as_mut_array()[i % LANES] = value;
        }
        Some(Linear { k, cout, kernel: Kernel::Small(kernel, shift) })
    }

    /// The layer `NAME` of a file: `NAME.w` [cout, k] and `NAME.b`, and for 8-bit weights also
    /// `NAME.s` with steps and scales and maybe `NAME.z`, the number that 0 becomes.
    pub fn of(file: &File, name: &str) -> Result<Linear, Error> {
        let find = |part: &str| file.find(&format!("{name}.{part}"));
        let (Some(w), Some(b)) = (find("w"), find("b")) else {
            return Err(Error("formula: a linear layer is missing"));
        };
        let dims = &file.tensors[w].dims;
        let bias = file.values(b);
        if dims.len() != 2
            || dims[0] == 0
            || dims[1] == 0
            || bias.len() != dims[0]
            || dims[1] > 1 << 15
        {
            return Err(Error("formula: a linear layer has the wrong shape"));
        }
        let (cout, k) = (dims[0], dims[1]);
        match file.tensors[w].format {
            Format::Float => Ok(Linear::float(k, cout, file.values(w), bias)),
            Format::Byte => {
                let scales = find("s").map(|s| file.values(s)).unwrap_or(&[]);
                let zero = find("z").map(|z| file.values(z)).unwrap_or(&[0.0]);
                if scales.len() != k + cout || zero.len() != 1 || !(0.0..=255.0).contains(&zero[0])
                {
                    return Err(Error("formula: an 8-bit layer has wrong scales"));
                }
                Linear::small(k, cout, file.bytes(w), scales, bias, zero[0])
                    .ok_or(Error("formula: an 8-bit weight is too large"))
            }
        }
    }

    /// Multiplies all rows of `x`, whose rows `out` then has.
    pub fn run(&self, x: &Rows, act: Act, out: &mut Rows, scratch: &mut Scratch) {
        assert!(x.c == self.k, "linear: input");
        let n = x.n;
        let room = n.max(out.stride);
        out.reshape(n, self.cout, room);
        if n == 0 {
            return;
        }
        match &self.kernel {
            Kernel::Float(kernel) => kernel.run(x.runs(), n, act, &mut out.runs_mut(0)),
            Kernel::Small(kernel, shift) => {
                let tile = kernel.tile_rows();
                let mut first = 0;
                while first < n {
                    let len = tile.min(n - first);
                    scratch.shifted.resize(len, zero());
                    for (b, add) in shift.iter().enumerate() {
                        let run = &x.data[b * x.stride + first..][..len];
                        for (to, from) in scratch.shifted.iter_mut().zip(run) {
                            *to = *from + *add;
                        }
                        kernel.quantize(b, &scratch.shifted, false, &mut scratch.numbers);
                    }
                    kernel.run(&scratch.numbers, len, act, None, &mut out.runs_mut(first));
                    first += len;
                }
            }
        }
    }
}

/// A layer norm over the values of each row, which are a multiple of 8.
pub struct Norm {
    weight: Vec<V>,
    bias: Vec<V>,
}

const EPSILON: f32 = 1e-5;

impl Norm {
    pub fn of(file: &File, name: &str, c: usize) -> Result<Norm, Error> {
        let find = |part: &str| file.find(&format!("{name}.{part}"));
        let (Some(w), Some(b)) = (find("w"), find("b")) else {
            return Err(Error("formula: a layer norm is missing"));
        };
        let (w, b) = (file.values(w), file.values(b));
        if c % LANES != 0 || w.len() != c || b.len() != c {
            return Err(Error("formula: a layer norm has the wrong size"));
        }
        let vectors = |x: &[f32]| x.chunks_exact(LANES).map(V::from_slice).collect();
        Ok(Norm { weight: vectors(w), bias: vectors(b) })
    }

    pub fn run(&self, x: &Rows, out: &mut Rows) {
        let nb = self.weight.len();
        assert!(x.c == nb * LANES, "norm: input");
        let room = x.n.max(out.stride);
        out.reshape(x.n, x.c, room);
        let count = V::splat(x.c as f32);
        for r in 0..x.n {
            let mut sum = zero();
            for b in 0..nb {
                sum += x.at(r, b);
            }
            let mean = V::splat(sum.reduce_sum()) / count;
            let mut squares = zero();
            for b in 0..nb {
                let d = x.at(r, b) - mean;
                squares = d.mul_add(d, squares);
            }
            let scale =
                V::splat(1.0) / (V::splat(squares.reduce_sum()) / count + V::splat(EPSILON)).sqrt();
            for b in 0..nb {
                let y = (x.at(r, b) - mean) * scale;
                out.put(r, b, y.mul_add(self.weight[b], self.bias[b]));
            }
        }
    }
}

/// Keys with the keys along the lanes: value `c` of key `j` is lane `j % 8` of vector
/// `c * kb + j / 8`. Attention then scores 8 keys with each multiply-add.
#[derive(Clone, Default)]
pub struct Keys {
    pub n: usize,
    pub c: usize,
    kb: usize,
    data: Vec<V>,
}

impl Keys {
    pub fn set(&mut self, rows: &Rows) {
        let (n, c) = (rows.n, rows.c);
        let kb = blocks(n);
        (self.n, self.c, self.kb) = (n, c, kb);
        self.data.clear();
        self.data.resize(c * kb, zero());
        let mut row = Vec::new();
        for j in 0..n {
            rows.row(j, &mut row);
            for (ch, value) in row.iter().enumerate() {
                self.data[ch * kb + j / LANES].as_mut_array()[j % LANES] = *value;
            }
        }
    }
}

/// Scores and weights of one head, kept from call to call.
#[derive(Default)]
pub struct Attend {
    scores: Vec<V>,
    query: Vec<f32>,
}

/// Softmax of `scores`, of which the first `n` are real, in place. The rest become 0.
fn softmax(scores: &mut [V], n: usize) {
    let mut most = V::splat(f32::NEG_INFINITY);
    for (jb, s) in scores.iter_mut().enumerate() {
        if (jb + 1) * LANES > n {
            let mut lanes = s.to_array();
            for (lane, value) in lanes.iter_mut().enumerate() {
                if jb * LANES + lane >= n {
                    *value = f32::NEG_INFINITY;
                }
            }
            *s = V::from_array(lanes);
        }
        most = most.simd_max(*s);
    }
    let most = V::splat(most.to_array().into_iter().fold(f32::NEG_INFINITY, f32::max));
    let mut sum = zero();
    for s in scores.iter_mut() {
        *s = exp(*s - most);
        sum += *s;
    }
    let scale = V::splat(1.0 / sum.reduce_sum());
    for s in scores.iter_mut() {
        *s *= scale;
    }
}

/// exp(x) for x up to 0, as `ctc.rs` has it: written out, so that every build gives the same bits.
fn exp(x: f32x8) -> f32x8 {
    let x = x.simd_max(f32x8::splat(-80.0)) * f32x8::splat(std::f32::consts::LOG2_E);
    let whole = x.floor();
    let y = (x - whole) * f32x8::splat(std::f32::consts::LN_2);
    let mut sum = f32x8::splat(1.0);
    for part in [1.0 / 7.0, 1.0 / 6.0, 1.0 / 5.0, 1.0 / 4.0, 1.0 / 3.0, 1.0 / 2.0, 1.0] {
        sum = f32x8::splat(1.0) + y * f32x8::splat(part) * sum;
    }
    let power = (whole + f32x8::splat(8_388_608.0 + 127.0)).to_array().map(|x| x.to_bits() << 23);
    sum * f32x8::from_array(power.map(f32::from_bits))
}

impl Attend {
    /// Row `r` of `out` becomes, for each of `heads` heads, the mean of the rows of `values`, weighted
    /// by the softmax of their keys' products with row `q` of `queries`. Keys are in the layout of
    /// `Keys`.
    pub fn many(
        &mut self,
        queries: &Rows,
        q: usize,
        keys: &Keys,
        values: &Rows,
        heads: usize,
        out: &mut Rows,
        r: usize,
    ) {
        let (c, n) = (queries.c, keys.n);
        let per = c / heads;
        assert!(
            keys.c == c && values.c == c && values.n == n && per % LANES == 0 && n > 0,
            "attend: shapes"
        );
        queries.row(q, &mut self.query);
        let scale = 1.0 / (per as f32).sqrt();
        self.scores.resize(keys.kb, zero());
        for h in 0..heads {
            for (jb, s) in self.scores.iter_mut().enumerate() {
                let mut sum = zero();
                for ch in h * per..(h + 1) * per {
                    sum = keys.data[ch * keys.kb + jb].mul_add(V::splat(self.query[ch]), sum);
                }
                *s = sum * V::splat(scale);
            }
            softmax(&mut self.scores, n);
            self.weigh(values, h * per / LANES, per / LANES, out, r);
        }
    }

    /// The same with keys in the layout of `Rows`, which suits the few keys of the tokens so far.
    pub fn few(
        &mut self,
        queries: &Rows,
        q: usize,
        keys: &Rows,
        values: &Rows,
        heads: usize,
        out: &mut Rows,
        r: usize,
    ) {
        let (c, n) = (queries.c, keys.n);
        let per = c / heads;
        assert!(
            keys.c == c && values.c == c && values.n == n && per % LANES == 0 && n > 0,
            "attend: shapes"
        );
        let scale = 1.0 / (per as f32).sqrt();
        self.scores.resize(blocks(n), zero());
        for h in 0..heads {
            let (first, count) = (h * per / LANES, per / LANES);
            for (jb, s) in self.scores.iter_mut().enumerate() {
                let mut lanes = [0.0; LANES];
                for (lane, value) in lanes.iter_mut().enumerate() {
                    let j = jb * LANES + lane;
                    if j < n {
                        let mut sum = zero();
                        for b in first..first + count {
                            sum = keys.at(j, b).mul_add(queries.at(q, b), sum);
                        }
                        *value = sum.reduce_sum() * scale;
                    }
                }
                *s = V::from_array(lanes);
            }
            softmax(&mut self.scores, n);
            self.weigh(values, first, count, out, r);
        }
    }

    fn weigh(&self, values: &Rows, first: usize, count: usize, out: &mut Rows, r: usize) {
        for b in first..first + count {
            let column = values.block(b);
            let mut sum = zero();
            for (jb, weights) in self.scores.iter().enumerate() {
                let start = jb * LANES;
                let end = (start + LANES).min(column.len());
                for (lane, v) in column[start..end].iter().enumerate() {
                    sum = v.mul_add(V::splat(weights.as_array()[lane]), sum);
                }
            }
            out.put(r, b, sum);
        }
    }
}
