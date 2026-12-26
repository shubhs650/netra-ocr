// SPDX-License-Identifier: Apache-2.0

//! A network: the layers of a weights file, checked and packed once, and then run on any image.
//!
//! `Net` never changes after loading, so all workers share one. Each worker has a `Workspace`,
//! whose images are reused from layer to layer and from run to run.
//!
//! There are two orders, which give the same bits. One finishes each layer before the next, and
//! suits small images. The other takes a large image a strip at a time: each layer makes the rows
//! that it can from those it has, and keeps only the rows that a later layer still needs. Then
//! the data stays in the second-level cache from layer to layer.

use crate::act::Act;
use crate::conv::{Conv, Scales, Scratch};
use crate::dwconv::Depthwise;
use crate::shape::Window;
use crate::stem::Stem;
use crate::tensor::{Picture, Tensor, V, blocks, spread};
use crate::weights::{Error, File, Format, NONE, Node};
use crate::{elementwise, resample};
use std::ops::Range;
use std::time::Instant;

/// The numbers of the layers in a weights file.
pub mod op {
    pub const CONV: u32 = 1;
    pub const DEPTHWISE: u32 = 2;
    pub const ADD: u32 = 3;
    pub const MUL: u32 = 4;
    pub const CONCAT: u32 = 5;
    pub const NEAREST: u32 = 6;
    pub const BILINEAR: u32 = 7;
    pub const MEAN_POOL: u32 = 8;
    pub const MAX_POOL: u32 = 9;
    pub const GLOBAL_MEAN: u32 = 10;
    pub const MEAN_ACROSS: u32 = 11;
    pub const MEAN_DOWN: u32 = 12;
}

const MAX_KERNEL: u32 = 64;
const MAX_STEP: u32 = 16;
const MAX_FACTOR: usize = 8;
const MAX_CHANNELS: u32 = 4096;
/// The most vectors that one image may take: 2 GiB.
const MAX_VECTORS: usize = 1 << 26;
/// Rows that the first layer makes for each strip.
const STRIP: usize = 8;
/// Images that take fewer bytes than this fit in the cache, layer by layer.
const SMALL: usize = 1 << 20;

enum Layer {
    Stem(Stem),
    Conv(Conv),
    Depthwise(Depthwise),
    Add,
    Mul,
    Concat,
    Nearest,
    Bilinear,
    Pool { is_max: bool },
    GlobalMean,
    MeanAcross,
    MeanDown,
}

/// One layer, or several that run as one: see `join`.
struct Step {
    layer: Layer,
    act: Act,
    /// For an upsampling layer, `kh` and `kw` are its factors.
    window: Window,
    /// Multiply-adds for each pixel of the result.
    cost: usize,
    /// Values: 0 is the network's input, and `i + 1` is what step `i` returns.
    in0: usize,
    in1: Option<usize>,
    cout: usize,
    /// Which of the workspace's images holds the result.
    slot: usize,
    /// Zeros that the layers after it need at each side of a row.
    margin: usize,
    /// The steps that read the result.
    readers: Vec<usize>,
}

pub struct Net {
    steps: Vec<Step>,
    slots: usize,
}

/// Which order to run a network's layers in.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum Order {
    /// Whichever suits the image's size.
    #[default]
    Auto,
    Layers,
    Strips,
}

/// What one worker needs to run networks.
#[derive(Default)]
pub struct Workspace {
    images: Vec<Tensor>,
    scratch: Scratch,
    shapes: Vec<(usize, usize)>,
    /// For each step, the rows that it has made so far, and how many it has to keep.
    done: Vec<usize>,
    kept: Vec<usize>,
    pub order: Order,
    /// Set this to have `nanos` count the time of each step, over all runs.
    pub is_timed: bool,
    pub nanos: Vec<u64>,
}

impl Workspace {
    pub fn new() -> Workspace {
        Workspace::default()
    }

    pub fn bytes(&self) -> usize {
        self.images.iter().map(|image| image.bytes()).sum::<usize>() + self.scratch.bytes()
    }
}

fn check(holds: bool, message: &'static str) -> Result<(), Error> {
    if holds { Ok(()) } else { Err(Error(message)) }
}

impl Net {
    pub fn new(file: &File) -> Result<Net, Error> {
        check(!file.nodes.is_empty(), "net: no layers")?;
        let mut steps: Vec<Step> = Vec::with_capacity(file.nodes.len());
        for (i, node) in file.nodes.iter().enumerate() {
            let step = step(file, node, i, &steps)?;
            steps.push(step);
        }
        let mut steps = join(steps);
        let slots = plan(&mut steps);
        Ok(Net { steps, slots })
    }

    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Channels of the result.
    pub fn output_channels(&self) -> usize {
        self.steps[self.steps.len() - 1].cout
    }

    /// Finds the height and width of every value.
    fn shapes(&self, h: usize, w: usize, shapes: &mut Vec<(usize, usize)>) -> Result<(), Error> {
        check(h > 0 && w > 0 && h <= 1 << 16 && w <= 1 << 16, "net: bad image size")?;
        shapes.clear();
        shapes.push((h, w));
        for step in &self.steps {
            let a = shapes[step.in0];
            let b = step.in1.map(|value| shapes[value]);
            let shape = match step.layer {
                Layer::Stem(_) | Layer::Conv(_) | Layer::Depthwise(_) | Layer::Pool { .. } => {
                    let Some(shape) = step.window.output(a.0, a.1) else {
                        return Err(Error("net: the image is smaller than a layer's window"));
                    };
                    let fits = b.is_none() || b == Some(shape);
                    check(fits, "net: a layer joins images of different sizes")?;
                    shape
                }
                Layer::Add | Layer::Concat => {
                    check(b == Some(a), "net: a layer joins images of different sizes")?;
                    a
                }
                Layer::Mul => {
                    let fits = b == Some(a) || b == Some((1, 1));
                    check(fits, "net: a layer joins images of different sizes")?;
                    a
                }
                Layer::Nearest | Layer::Bilinear => (a.0 * step.window.kh, a.1 * step.window.kw),
                Layer::GlobalMean => (1, 1),
                Layer::MeanAcross | Layer::MeanDown => a,
            };
            let vectors = shape.0 * spread(shape.1 + 2 * step.margin) * blocks(step.cout);
            check(vectors <= MAX_VECTORS, "net: an image is too large")?;
            shapes.push(shape);
        }
        Ok(())
    }

    /// The size of the result for an image of `h` by `w`.
    pub fn output_shape(&self, h: usize, w: usize) -> Result<(usize, usize), Error> {
        let mut shapes = Vec::new();
        self.shapes(h, w, &mut shapes)?;
        Ok(shapes[shapes.len() - 1])
    }

    /// The multiply-adds of each step, for an image of `h` by `w`.
    pub fn costs(&self, h: usize, w: usize) -> Result<Vec<u64>, Error> {
        let mut shapes = Vec::new();
        self.shapes(h, w, &mut shapes)?;
        let mut costs = Vec::new();
        for (step, &(h, w)) in self.steps.iter().zip(&shapes[1..]) {
            costs.push((step.cost * h * w) as u64);
        }
        Ok(costs)
    }

    pub fn step_name(&self, i: usize) -> &'static str {
        match &self.steps[i].layer {
            Layer::Stem(_) => "stem",
            Layer::Conv(conv) => match conv.has_joined() {
                (true, true) => "depthwise, pointwise, add",
                (true, false) => "depthwise, pointwise",
                (false, true) => "conv, add",
                (false, false) if self.steps[i].window.is_one_by_one() => "pointwise",
                (false, false) => "conv",
            },
            Layer::Depthwise(_) => "depthwise",
            Layer::Add => "add",
            Layer::Mul => "mul",
            Layer::Concat => "concat",
            Layer::Nearest => "nearest",
            Layer::Bilinear => "bilinear",
            Layer::Pool { .. } => "pool",
            Layer::GlobalMean => "global mean",
            Layer::MeanAcross => "mean across",
            Layer::MeanDown => "mean down",
        }
    }

    /// Runs the network. The result stays in the workspace until its next run.
    pub fn run<'a>(
        &self,
        input: &dyn Picture,
        work: &'a mut Workspace,
    ) -> Result<&'a Tensor, Error> {
        self.prepare(input, work)?;
        let last = self.steps.len() - 1;
        if self.wants_strips(true, work) {
            self.run_strips(input, work, &mut |_, _| ());
            Ok(&work.images[last])
        } else {
            self.run_layers(input, work);
            Ok(&work.images[self.steps[last].slot])
        }
    }

    /// Runs the network and hands its result to `take`, a few rows after the other. That takes less
    /// memory than the whole of it.
    pub fn run_by_rows(
        &self,
        input: &dyn Picture,
        work: &mut Workspace,
        take: &mut dyn FnMut(&Tensor, Range<usize>),
    ) -> Result<(), Error> {
        self.prepare(input, work)?;
        if self.wants_strips(false, work) {
            self.run_strips(input, work, take);
        } else {
            self.run_layers(input, work);
            let image = &work.images[self.steps[self.steps.len() - 1].slot];
            take(image, 0..image.h);
        }
        Ok(())
    }

    fn prepare(&self, input: &dyn Picture, work: &mut Workspace) -> Result<(), Error> {
        let Some((h, w)) = input.size() else {
            return Err(Error("net: the image has the wrong length"));
        };
        self.shapes(h, w, &mut work.shapes)?;
        if work.is_timed && work.nanos.len() != self.steps.len() {
            work.nanos = vec![0; self.steps.len()];
        }
        Ok(())
    }

    fn run_layers(&self, input: &dyn Picture, work: &mut Workspace) {
        if work.images.len() < self.slots {
            work.images.resize_with(self.slots, Tensor::default);
        }
        for (i, step) in self.steps.iter().enumerate() {
            let (h, w) = work.shapes[i + 1];
            work.images[step.slot].reshape(h, w, step.cout, step.margin);
            self.make(i, 0..h, input, work, |i| self.steps[i].slot);
        }
    }

    fn run_strips(
        &self,
        input: &dyn Picture,
        work: &mut Workspace,
        take: &mut dyn FnMut(&Tensor, Range<usize>),
    ) {
        let count = self.steps.len();
        if work.images.len() < count {
            work.images.resize_with(count, Tensor::default);
        }
        for (i, step) in self.steps.iter().enumerate() {
            let (h, w) = work.shapes[i + 1];
            work.images[i].reshape_ring(h, w, step.cout, step.margin, work.kept[i]);
        }
        work.done.fill(0);
        while work.done[count - 1] < work.shapes[count].0 {
            for i in 0..count {
                let rows = work.done[i]..self.reach(i, &work.shapes, &work.done);
                if !rows.is_empty() {
                    work.done[i] = rows.end;
                    self.make(i, rows.clone(), input, work, |i| i);
                    if i + 1 == count {
                        take(&work.images[i], rows);
                    }
                }
            }
        }
    }

    /// Makes some rows of a step's result. `place` says which image holds the result of a step.
    fn make(
        &self,
        i: usize,
        rows: Range<usize>,
        input: &dyn Picture,
        work: &mut Workspace,
        place: impl Fn(usize) -> usize,
    ) {
        let start = if work.is_timed { Some(Instant::now()) } else { None };
        let step = &self.steps[i];
        // No step shares an image with its inputs, so taking this one out leaves them in place.
        let mut out = std::mem::take(&mut work.images[place(i)]);
        if let Layer::Stem(stem) = &step.layer {
            stem.run(input, step.act, rows, &mut out, &mut work.scratch);
        } else {
            let a = &work.images[place(step.in0 - 1)];
            let b = match step.in1 {
                Some(value) => &work.images[place(value - 1)],
                None => a,
            };
            step.apply(a, b, rows, &mut out, &mut work.scratch);
        }
        work.images[place(i)] = out;
        if let Some(start) = start {
            work.nanos[i] += start.elapsed().as_nanos() as u64;
        }
    }

    /// How many rows step `i` can have, given how many the steps before it have.
    fn reach(&self, i: usize, shapes: &[(usize, usize)], done: &[usize]) -> usize {
        let step = &self.steps[i];
        let h = shapes[i + 1].0;
        if step.in0 == 0 {
            return (done[i] + STRIP).min(h);
        }
        let is_ready =
            |value: usize, y: usize| step.reads(value, y, shapes[value].0).end <= done[value - 1];
        let mut y = done[i];
        while y < h && is_ready(step.in0, y) && step.in1.is_none_or(|value| is_ready(value, y)) {
            y += 1;
        }
        y
    }

    /// Goes through the strips without computing anything, to find how many rows of each result
    /// have to be kept. The network's own result may have to be there as a whole.
    fn plan_strips(&self, is_whole: bool, work: &mut Workspace) {
        let count = self.steps.len();
        let (shapes, done, kept) = (&work.shapes, &mut work.done, &mut work.kept);
        done.clear();
        done.resize(count, 0);
        kept.clear();
        kept.resize(count, 1);
        while done[count - 1] < shapes[count].0 {
            for i in 0..count {
                let before = done[i];
                done[i] = self.reach(i, shapes, done);
                let mut oldest = match i + 1 == count {
                    false => done[i],
                    true if is_whole => 0,
                    // Only the new rows, for whoever takes them.
                    true => before,
                };
                for &reader in &self.steps[i].readers {
                    if done[reader] < shapes[reader + 1].0 {
                        let reads = self.steps[reader].reads(i + 1, done[reader], shapes[i + 1].0);
                        oldest = oldest.min(reads.start);
                    }
                }
                kept[i] = kept[i].max(done[i] - oldest);
            }
        }
    }

    fn wants_strips(&self, is_whole: bool, work: &mut Workspace) -> bool {
        if work.order == Order::Layers {
            return false;
        }
        if work.order == Order::Auto {
            let mut whole = 0;
            for slot in 0..self.slots {
                let sharers = (0..self.steps.len()).filter(|&i| self.steps[i].slot == slot);
                let sizes = sharers.map(|i| self.bytes(i, work.shapes[i + 1].0, &work.shapes));
                whole += sizes.max().unwrap_or(0);
            }
            if whole < SMALL {
                return false;
            }
            self.plan_strips(is_whole, work);
            let sizes = work.kept.iter().enumerate().map(|(i, &h)| self.bytes(i, h, &work.shapes));
            return 2 * sizes.sum::<usize>() < whole;
        }
        self.plan_strips(is_whole, work);
        true
    }

    /// The size of `h` rows of a step's result.
    fn bytes(&self, i: usize, h: usize, shapes: &[(usize, usize)]) -> usize {
        let step = &self.steps[i];
        h * spread(shapes[i + 1].1 + 2 * step.margin) * blocks(step.cout) * size_of::<V>()
    }
}

impl Step {
    /// The rows of `value`, which has `h` rows, that row `y` of the result needs. A later row never
    /// needs an earlier row than this one does.
    fn reads(&self, value: usize, y: usize, h: usize) -> Range<usize> {
        let w = &self.window;
        match self.layer {
            Layer::Stem(_) | Layer::Conv(_) | Layer::Depthwise(_) | Layer::Pool { .. } => {
                let end = (y * w.sh + w.kh).saturating_sub(w.top).min(h);
                let window = (y * w.sh).saturating_sub(w.top).min(end)..end;
                // The image that a conv adds to its result has the result's rows.
                let row = y.min(h - 1)..(y + 1).min(h);
                match (self.in0 == value, self.in1 == Some(value)) {
                    (true, true) => window.start.min(row.start)..window.end.max(row.end),
                    (false, true) => row,
                    _ => window,
                }
            }
            Layer::Nearest => y / w.kh..y / w.kh + 1,
            Layer::Bilinear => {
                let (y0, y1, _) = resample::between(y, w.kh, h);
                y0..y1 + 1
            }
            Layer::GlobalMean | Layer::MeanDown => 0..h,
            Layer::MeanAcross => y..y + 1,
            // The second input may be a single pixel.
            Layer::Add | Layer::Mul | Layer::Concat => y.min(h - 1)..(y + 1).min(h),
        }
    }

    /// Makes some rows of the result. `b` is `a` again if the layer has one input.
    fn apply(
        &self,
        a: &Tensor,
        b: &Tensor,
        rows: Range<usize>,
        out: &mut Tensor,
        scratch: &mut Scratch,
    ) {
        let (w, act) = (&self.window, self.act);
        match &self.layer {
            // `Net::make` runs this one, since its input isn't a tensor.
            Layer::Stem(_) => {}
            Layer::Conv(conv) => conv.run(a, b, act, rows, out, scratch),
            Layer::Depthwise(conv) => conv.run(a, act, rows, out, scratch),
            Layer::Add => elementwise::add(a, b, act, rows, out),
            Layer::Mul => elementwise::mul(a, b, act, rows, out),
            Layer::Concat => elementwise::concat(a, b, act, rows, out),
            Layer::Nearest => resample::upsample_nearest(a, w.kh, w.kw, act, rows, out),
            Layer::Bilinear => resample::upsample_bilinear(a, w.kh, w.kw, act, rows, out),
            Layer::Pool { is_max } => resample::pool(a, w, *is_max, act, rows, out),
            Layer::GlobalMean => elementwise::global_mean(a, act, out),
            Layer::MeanAcross => elementwise::mean_across(a, act, rows, out),
            Layer::MeanDown => elementwise::mean_down(a, act, rows, out),
        }
    }
}

/// Reads a node's window. Its padding is always smaller than its kernel.
pub fn window(node: &Node) -> Result<Window, Error> {
    let is_size = |k: u32| (1..=MAX_KERNEL).contains(&k);
    let is_step = |s: u32| (1..=MAX_STEP).contains(&s);
    check(is_size(node.kh) && is_size(node.kw), "net: bad window size")?;
    check(is_step(node.sh) && is_step(node.sw), "net: bad window step")?;
    let fits = node.top < node.kh && node.bottom < node.kh && node.left < node.kw;
    check(fits && node.right < node.kw, "net: bad padding")?;
    Ok(Window {
        kh: node.kh as usize,
        kw: node.kw as usize,
        sh: node.sh as usize,
        sw: node.sw as usize,
        top: node.top as usize,
        bottom: node.bottom as usize,
        left: node.left as usize,
        right: node.right as usize,
    })
}

fn weights<'a>(file: &'a File, index: u32, dims: &[usize]) -> Result<&'a [f32], Error> {
    let index = index as usize;
    check(index < file.tensors.len(), "net: a layer names a tensor that isn't there")?;
    check(file.tensors[index].dims.as_slice() == dims, "net: a tensor has the wrong shape")?;
    check(file.tensors[index].format == Format::Float, "net: a tensor has the wrong format")?;
    Ok(file.values(index))
}

/// A conv layer with 8-bit weights, or `None` if its weights are floats.
fn quantized(file: &File, node: &Node, window: Window, cin: usize) -> Result<Option<Conv>, Error> {
    let index = node.weight as usize;
    if index >= file.tensors.len() || file.tensors[index].format == Format::Float {
        return Ok(None);
    }
    let cout = node.cout as usize;
    let dims = [cout, window.kh, window.kw, cin];
    check(file.tensors[index].dims.as_slice() == &dims[..], "net: a tensor has the wrong shape")?;
    let scales = self::weights(file, node.scales, &[cin + cout])?;
    let (steps, scales) = scales.split_at(cin);
    let bias = self::weights(file, node.bias, &[cout])?;
    let scales = Scales { steps, scales };
    match Conv::quantized(window, cin, cout, file.bytes(index), scales, bias) {
        Some(conv) => Ok(Some(conv)),
        None => Err(Error("net: 8-bit weights that are too large, or too many")),
    }
}

fn step(file: &File, node: &Node, i: usize, before: &[Step]) -> Result<Step, Error> {
    let Some(act) = Act::from_code(node.act) else {
        return Err(Error("net: unknown activation"));
    };
    let channels = |value: u32| -> Result<usize, Error> {
        check(value as usize <= i, "net: a layer reads a value that comes later")?;
        // Only a convolution can read the grey input.
        check(value > 0, "net: this layer can't read the network's input")?;
        Ok(before[value as usize - 1].cout)
    };
    check((1..=MAX_CHANNELS).contains(&node.cout), "net: bad channel count")?;
    let cout = node.cout as usize;
    let takes_two = matches!(node.op, op::ADD | op::MUL | op::CONCAT);
    check(takes_two == (node.in1 != NONE), "net: wrong number of inputs")?;

    let is_stem = node.op == op::CONV && node.in0 == 0;
    let cin = if is_stem { 1 } else { channels(node.in0)? };
    let window = window(node)?;
    let layer = match node.op {
        op::CONV if !is_stem && let Some(conv) = quantized(file, node, window, cin)? => {
            Layer::Conv(conv)
        }
        op::CONV => {
            let dims = [cout, window.kh, window.kw, cin];
            let (weight, bias) =
                (weights(file, node.weight, &dims)?, weights(file, node.bias, &[cout])?);
            if is_stem {
                Layer::Stem(Stem::new(window, cout, weight, bias))
            } else {
                Layer::Conv(Conv::new(window, cin, cout, weight, bias))
            }
        }
        op::DEPTHWISE => {
            check(cin == cout, "net: a layer changes its channel count")?;
            let weight = weights(file, node.weight, &[cout, window.kh, window.kw])?;
            let bias = weights(file, node.bias, &[cout])?;
            Layer::Depthwise(Depthwise::new(window, cout, weight, bias))
        }
        op::ADD | op::MUL => {
            let other = channels(node.in1)?;
            check(cin == cout && other == cout, "net: a layer joins different channel counts")?;
            if node.op == op::ADD { Layer::Add } else { Layer::Mul }
        }
        op::CONCAT => {
            let other = channels(node.in1)?;
            check(cin + other == cout, "net: a layer joins different channel counts")?;
            Layer::Concat
        }
        op::NEAREST | op::BILINEAR | op::MEAN_POOL | op::MAX_POOL | op::GLOBAL_MEAN
        | op::MEAN_ACROSS | op::MEAN_DOWN => {
            check(cin == cout, "net: a layer changes its channel count")?;
            check(window.margin() == 0 && window.top + window.bottom == 0, "net: bad padding")?;
            if matches!(node.op, op::NEAREST | op::BILINEAR) {
                let fits = window.kh <= MAX_FACTOR && window.kw <= MAX_FACTOR;
                check(fits, "net: bad upsampling factor")?;
            }
            match node.op {
                op::NEAREST => Layer::Nearest,
                op::BILINEAR => Layer::Bilinear,
                op::GLOBAL_MEAN => Layer::GlobalMean,
                op::MEAN_ACROSS => Layer::MeanAcross,
                op::MEAN_DOWN => Layer::MeanDown,
                _ => Layer::Pool { is_max: node.op == op::MAX_POOL },
            }
        }
        _ => return Err(Error("net: unknown layer")),
    };
    let taps = window.kh * window.kw;
    let cost = match layer {
        Layer::Stem(_) | Layer::Conv(_) => taps * cin * cout,
        Layer::Depthwise(_) => taps * cout,
        _ => 0,
    };
    Ok(Step {
        layer,
        act,
        window,
        cost,
        in0: node.in0 as usize,
        in1: if takes_two { Some(node.in1 as usize) } else { None },
        cout,
        slot: 0,
        margin: 0,
        readers: Vec::new(),
    })
}

/// Joins steps whose result only one other step reads, where a `Conv` can do both. That is a
/// depthwise layer before a 1x1 convolution, and an addition after any convolution with 8-bit
/// weights. The joined step has the place of its last layer, so all its inputs come before it.
fn join(steps: Vec<Step>) -> Vec<Step> {
    let count = steps.len();
    let mut uses = vec![0; count + 1];
    for step in &steps {
        uses[step.in0] += 1;
        if let Some(value) = step.in1 {
            uses[value] += 1;
        }
    }
    // A step that a later one has joined leaves a gap.
    let mut joined: Vec<Option<Step>> = Vec::with_capacity(count);
    for mut step in steps {
        let from = step.in0;
        if let Layer::Conv(conv) = &mut step.layer
            && step.window.is_one_by_one()
            && uses[from] == 1
            && let Some(before) =
                joined[from - 1].take_if(|step| matches!(step.layer, Layer::Depthwise(_)))
            && let Layer::Depthwise(layer) = before.layer
        {
            conv.join_input(layer, before.act);
            (step.in0, step.window) = (before.in0, before.window);
            step.cost += before.cost;
        }
        if let (Layer::Add, Some(second)) = (&step.layer, step.in1) {
            // The conv that comes last, so that the other image is there when it runs.
            let (other, last) = (step.in0.min(second), step.in0.max(second));
            let after = step.act;
            if uses[last] == 1
                && let Some(sum) = joined[last - 1].take_if(|s| match &mut s.layer {
                    Layer::Conv(conv) => conv.join_sum(after),
                    _ => false,
                })
            {
                step = Step { in1: Some(other), ..sum };
            }
        }
        joined.push(Some(step));
    }

    let mut values = vec![0; count + 1];
    let mut steps: Vec<Step> = Vec::with_capacity(count);
    for (i, step) in joined.into_iter().enumerate() {
        let Some(mut step) = step else { continue };
        step.in0 = values[step.in0];
        step.in1 = step.in1.map(|value| values[value]);
        steps.push(step);
        values[i + 1] = steps.len();
    }
    steps
}

/// Gives each step the margins that its readers need, and a slot that no live value is in.
/// Returns how many slots there are.
fn plan(steps: &mut [Step]) -> usize {
    let count = steps.len();
    // The step that reads each value last. The network's result is never freed.
    let mut last_use = vec![0; count + 1];
    last_use[count] = count;
    for i in 0..count {
        let reads_margin = matches!(steps[i].layer, Layer::Conv(_) | Layer::Depthwise(_));
        let margin = if reads_margin { steps[i].window.margin() } else { 0 };
        let (in0, in1) = (steps[i].in0, steps[i].in1);
        if in0 > 0 {
            steps[in0 - 1].margin = steps[in0 - 1].margin.max(margin);
        }
        for value in [Some(in0), in1.filter(|&value| value != in0)] {
            let Some(value) = value else { continue };
            last_use[value] = last_use[value].max(i);
            if value > 0 {
                steps[value - 1].readers.push(i);
            }
        }
    }

    let mut free: Vec<usize> = Vec::new();
    let mut slots = 0;
    for i in 0..count {
        let slot = match free.pop() {
            Some(slot) => slot,
            None => {
                slots += 1;
                slots - 1
            }
        };
        steps[i].slot = slot;
        let (in0, in1) = (steps[i].in0, steps[i].in1);
        for value in [Some(in0), in1.filter(|&value| value != in0)] {
            let Some(value) = value else { continue };
            if value > 0 && last_use[value] == i {
                free.push(steps[value - 1].slot);
            }
        }
        // Nothing reads this result, unless it is the network's.
        if last_use[i + 1] == 0 {
            free.push(slot);
        }
    }
    slots
}
