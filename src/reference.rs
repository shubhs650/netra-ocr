// SPDX-License-Identifier: Apache-2.0

//! The plain, slow version of every layer. It shares no kernel with `net`, reads the layers
//! straight from the weights file, and stays here for good as the check on the fast code.

use crate::act::Act;
use crate::net::{op, window};
use crate::shape::Window;
use crate::tensor::Plane;
use crate::weights::{Error, File, Node};

#[derive(Clone, Default)]
pub struct Image {
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub data: Vec<f32>,
}

impl Image {
    pub fn new(h: usize, w: usize, c: usize) -> Image {
        Image { h, w, c, data: vec![0.0; h * w * c] }
    }

    pub fn at(&self, y: usize, x: usize, c: usize) -> f32 {
        self.data[(y * self.w + x) * self.c + c]
    }

    fn set(&mut self, y: usize, x: usize, c: usize, value: f32) {
        self.data[(y * self.w + x) * self.c + c] = value;
    }

    /// The pixel, or 0 outside the image.
    fn padded(&self, y: isize, x: isize, c: usize) -> f32 {
        if y < 0 || x < 0 || y >= self.h as isize || x >= self.w as isize {
            return 0.0;
        }
        self.at(y as usize, x as usize, c)
    }
}

/// Runs a file that `Net::new` accepts, and returns its last value.
pub fn run(file: &File, input: &Plane) -> Result<Image, Error> {
    let mut values = vec![Image { h: input.h, w: input.w, c: 1, data: input.data.clone() }];
    for node in &file.nodes {
        let value = apply(file, node, &values)?;
        values.push(value);
    }
    Ok(values.pop().unwrap_or_default())
}

fn apply(file: &File, node: &Node, values: &[Image]) -> Result<Image, Error> {
    let a = &values[node.in0 as usize];
    let w = window(node)?;
    let cout = node.cout as usize;
    let Some(act) = Act::from_code(node.act) else {
        return Err(Error("net: unknown activation"));
    };
    let out = match node.op {
        op::CONV if !file.bytes(node.weight as usize).is_empty() => quantized(file, node, &w, a)?,
        op::CONV | op::DEPTHWISE | op::MEAN_POOL | op::MAX_POOL => {
            let Some((h, width)) = w.output(a.h, a.w) else {
                return Err(Error("net: the image is smaller than a layer's window"));
            };
            let (weight, bias): (&[f32], &[f32]) = if node.op <= op::DEPTHWISE {
                (file.values(node.weight as usize), file.values(node.bias as usize))
            } else {
                (&[], &[])
            };
            let mut out = Image::new(h, width, cout);
            for y in 0..h {
                for x in 0..width {
                    for c in 0..cout {
                        let mut sum = 0.0;
                        let mut most = f32::NEG_INFINITY;
                        for ky in 0..w.kh {
                            for kx in 0..w.kw {
                                let from_y = (y * w.sh + ky) as isize - w.top as isize;
                                let from_x = (x * w.sw + kx) as isize - w.left as isize;
                                let tap = ky * w.kw + kx;
                                if node.op == op::CONV {
                                    for i in 0..a.c {
                                        let v = a.padded(from_y, from_x, i);
                                        sum += v * weight[(c * w.kh * w.kw + tap) * a.c + i];
                                    }
                                } else {
                                    let v = a.padded(from_y, from_x, c);
                                    most = most.max(v);
                                    sum += if node.op == op::DEPTHWISE {
                                        v * weight[c * w.kh * w.kw + tap]
                                    } else {
                                        v
                                    };
                                }
                            }
                        }
                        let value = match node.op {
                            op::MAX_POOL => most,
                            op::MEAN_POOL => sum / (w.kh * w.kw) as f32,
                            _ => sum + bias[c],
                        };
                        out.set(y, x, c, value);
                    }
                }
            }
            out
        }
        op::ADD | op::MUL => {
            let b = &values[node.in1 as usize];
            let mut out = Image::new(a.h, a.w, cout);
            for y in 0..a.h {
                for x in 0..a.w {
                    for c in 0..cout {
                        let other =
                            if b.h == 1 && b.w == 1 { b.at(0, 0, c) } else { b.at(y, x, c) };
                        let value = a.at(y, x, c);
                        out.set(
                            y,
                            x,
                            c,
                            if node.op == op::ADD { value + other } else { value * other },
                        );
                    }
                }
            }
            out
        }
        op::CONCAT => {
            let b = &values[node.in1 as usize];
            let mut out = Image::new(a.h, a.w, cout);
            for y in 0..a.h {
                for x in 0..a.w {
                    for c in 0..cout {
                        let v = if c < a.c { a.at(y, x, c) } else { b.at(y, x, c - a.c) };
                        out.set(y, x, c, v);
                    }
                }
            }
            out
        }
        op::NEAREST | op::BILINEAR => {
            let mut out = Image::new(a.h * w.kh, a.w * w.kw, cout);
            for y in 0..out.h {
                for x in 0..out.w {
                    for c in 0..cout {
                        let value = if node.op == op::NEAREST {
                            a.at(y / w.kh, x / w.kw, c)
                        } else {
                            bilinear(a, y, x, c, w.kh, w.kw)
                        };
                        out.set(y, x, c, value);
                    }
                }
            }
            out
        }
        op::GLOBAL_MEAN => {
            let mut out = Image::new(1, 1, cout);
            for c in 0..cout {
                let mut sum = 0.0f64;
                for y in 0..a.h {
                    for x in 0..a.w {
                        sum += a.at(y, x, c) as f64;
                    }
                }
                out.set(0, 0, c, (sum / (a.h * a.w) as f64) as f32);
            }
            out
        }
        op::MEAN_ACROSS | op::MEAN_DOWN => {
            let is_across = node.op == op::MEAN_ACROSS;
            let count = if is_across { a.w } else { a.h };
            let mut out = Image::new(a.h, a.w, cout);
            for y in 0..a.h {
                for x in 0..a.w {
                    for c in 0..cout {
                        let sum: f64 = (0..count)
                            .map(|i| if is_across { a.at(y, i, c) } else { a.at(i, x, c) } as f64)
                            .sum();
                        out.set(y, x, c, (sum / count as f64) as f32);
                    }
                }
            }
            out
        }
        _ => return Err(Error("net: unknown layer")),
    };
    let mut out = out;
    for value in out.data.iter_mut() {
        *value = act.apply_one(*value);
    }
    Ok(out)
}

/// A conv layer with 8-bit weights. `quant.rs` has the formulas.
fn quantized(file: &File, node: &Node, w: &Window, a: &Image) -> Result<Image, Error> {
    let Some((h, width)) = w.output(a.h, a.w) else {
        return Err(Error("net: the image is smaller than a layer's window"));
    };
    let weights = file.bytes(node.weight as usize);
    let (steps, scales) = file.values(node.scales as usize).split_at(a.c);
    let bias = file.values(node.bias as usize);
    let mut out = Image::new(h, width, node.cout as usize);
    for y in 0..h {
        for x in 0..width {
            for c in 0..out.c {
                let mut sum = 0i32;
                for tap in 0..w.kh * w.kw {
                    let from_y = (y * w.sh + tap / w.kw) as isize - w.top as isize;
                    let from_x = (x * w.sw + tap % w.kw) as isize - w.left as isize;
                    for i in 0..a.c {
                        let x = a.padded(from_y, from_x, i) as f64 * steps[i] as f64;
                        let number = x.round_ties_even() as u8;
                        sum += number as i32 * weights[(c * w.kh * w.kw + tap) * a.c + i] as i32;
                    }
                }
                out.set(y, x, c, (sum as f32).mul_add(scales[c], bias[c]));
            }
        }
    }
    Ok(out)
}

fn bilinear(a: &Image, y: usize, x: usize, c: usize, fh: usize, fw: usize) -> f32 {
    let at_y = ((y as f32 + 0.5) / fh as f32 - 0.5).max(0.0);
    let at_x = ((x as f32 + 0.5) / fw as f32 - 0.5).max(0.0);
    let (y0, x0) = (at_y as usize, at_x as usize);
    let (y1, x1) = ((y0 + 1).min(a.h - 1), (x0 + 1).min(a.w - 1));
    let (dy, dx) = (at_y - y0 as f32, at_x - x0 as f32);
    let top = a.at(y0, x0, c) * (1.0 - dx) + a.at(y0, x1, c) * dx;
    let bottom = a.at(y1, x0, c) * (1.0 - dx) + a.at(y1, x1, c) * dx;
    top * (1.0 - dy) + bottom * dy
}
