// SPDX-License-Identifier: Apache-2.0

//! A network: the layers of a weights file, checked and packed once, and then run on any image.
//!
//! `Net` never changes after loading, so all workers share one. Each worker has a `Workspace`,
//! whose images are reused from layer to layer and from run to run.

use crate::act::Act;
use crate::conv::{Conv, Scratch};
use crate::dwconv::Depthwise;
use crate::shape::Window;
use crate::stem::Stem;
use crate::tensor::{Plane, Tensor, blocks, spread};
use crate::weights::{Error, File, NONE, Node};
use crate::{elementwise, resample};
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
}

const MAX_KERNEL: u32 = 64;
const MAX_STEP: u32 = 16;
const MAX_FACTOR: usize = 8;
const MAX_CHANNELS: u32 = 4096;
/// The most vectors that one image may take: 2 GiB.
const MAX_VECTORS: usize = 1 << 26;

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
}

struct Step {
    layer: Layer,
    act: Act,
    /// For an upsampling layer, `kh` and `kw` are its factors.
    window: Window,
    /// Values: 0 is the network's input, and `i + 1` is what step `i` returns.
    in0: usize,
    in1: Option<usize>,
    cin: usize,
    cout: usize,
    /// Which of the workspace's images holds the result.
    slot: usize,
    /// Zeros that the layers after it need at each side of a row.
    margin: usize,
}

pub struct Net {
    steps: Vec<Step>,
    slots: usize,
}

/// What one worker needs to run networks.
#[derive(Default)]
pub struct Workspace {
    images: Vec<Tensor>,
    scratch: Scratch,
    shapes: Vec<(usize, usize)>,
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
        for (i, step) in self.steps.iter().enumerate() {
            let (h, w) = shapes[i + 1];
            let taps = step.window.kh * step.window.kw;
            let each = match step.layer {
                Layer::Stem(_) | Layer::Conv(_) => taps * step.cin * step.cout,
                Layer::Depthwise(_) => taps * step.cout,
                _ => 0,
            };
            costs.push((each * h * w) as u64);
        }
        Ok(costs)
    }

    pub fn step_name(&self, i: usize) -> &'static str {
        match self.steps[i].layer {
            Layer::Stem(_) => "stem",
            Layer::Conv(_) if self.steps[i].window.is_one_by_one() => "pointwise",
            Layer::Conv(_) => "conv",
            Layer::Depthwise(_) => "depthwise",
            Layer::Add => "add",
            Layer::Mul => "mul",
            Layer::Concat => "concat",
            Layer::Nearest => "nearest",
            Layer::Bilinear => "bilinear",
            Layer::Pool { .. } => "pool",
            Layer::GlobalMean => "global mean",
        }
    }

    /// Runs the network. The result stays in the workspace until its next run.
    pub fn run<'a>(&self, input: &Plane, work: &'a mut Workspace) -> Result<&'a Tensor, Error> {
        check(input.data.len() == input.h * input.w, "net: the image has the wrong length")?;
        self.shapes(input.h, input.w, &mut work.shapes)?;
        if work.images.len() < self.slots {
            work.images.resize_with(self.slots, Tensor::default);
        }
        if work.is_timed && work.nanos.len() != self.steps.len() {
            work.nanos = vec![0; self.steps.len()];
        }
        for (i, step) in self.steps.iter().enumerate() {
            let start = if work.is_timed { Some(Instant::now()) } else { None };
            // The planner gives no step the slot of one of its inputs, so taking this one out
            // leaves them in place.
            let mut out = std::mem::take(&mut work.images[step.slot]);
            let (h, w) = work.shapes[i + 1];
            out.reshape(h, w, step.cout, step.margin);
            self.apply(step, input, &work.images, &mut out, &mut work.scratch);
            work.images[step.slot] = out;
            if let Some(start) = start {
                work.nanos[i] += start.elapsed().as_nanos() as u64;
            }
        }
        Ok(&work.images[self.steps[self.steps.len() - 1].slot])
    }

    fn apply(
        &self,
        step: &Step,
        input: &Plane,
        images: &[Tensor],
        out: &mut Tensor,
        scratch: &mut Scratch,
    ) {
        let act = step.act;
        if let Layer::Stem(stem) = &step.layer {
            stem.run(input, act, out, scratch);
            return;
        }
        let a = &images[self.steps[step.in0 - 1].slot];
        let b = match step.in1 {
            Some(value) => &images[self.steps[value - 1].slot],
            None => a,
        };
        let w = &step.window;
        match &step.layer {
            Layer::Stem(_) => {}
            Layer::Conv(conv) => conv.run(a, act, out, scratch),
            Layer::Depthwise(conv) => conv.run(a, act, out, scratch),
            Layer::Add => elementwise::add(a, b, act, out),
            Layer::Mul => elementwise::mul(a, b, act, out),
            Layer::Concat => elementwise::concat(a, b, act, out),
            Layer::Nearest => resample::upsample_nearest(a, w.kh, w.kw, act, out),
            Layer::Bilinear => resample::upsample_bilinear(a, w.kh, w.kw, act, out),
            Layer::Pool { is_max } => resample::pool(a, w, *is_max, act, out),
            Layer::GlobalMean => elementwise::global_mean(a, act, out),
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
    Ok(file.values(index))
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
        op::NEAREST | op::BILINEAR | op::MEAN_POOL | op::MAX_POOL | op::GLOBAL_MEAN => {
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
                _ => Layer::Pool { is_max: node.op == op::MAX_POOL },
            }
        }
        _ => return Err(Error("net: unknown layer")),
    };
    Ok(Step {
        layer,
        act,
        window,
        in0: node.in0 as usize,
        in1: if takes_two { Some(node.in1 as usize) } else { None },
        cin,
        cout,
        slot: 0,
        margin: 0,
    })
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
        for value in [Some(in0), in1] {
            let Some(value) = value else { continue };
            last_use[value] = last_use[value].max(i);
            if value > 0 {
                steps[value - 1].margin = steps[value - 1].margin.max(margin);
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
