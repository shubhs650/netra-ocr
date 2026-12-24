// SPDX-License-Identifier: Apache-2.0

//! Speed of each kernel, in billion multiply-adds per second.
//!
//!     bench/run.sh kernels [THREADS]
//!
//! Each line is the best of many short runs, since other tenants of a cloud machine slow some of
//! them down. With several threads, all start together and the line has their sum.

use netra::act::Act;
use netra::conv::{Conv, Scratch};
use netra::dwconv::Depthwise;
use netra::gemm::{Packed, Runs, RunsMut};
use netra::shape::Window;
use netra::stem::Stem;
use netra::tensor::{Plane, Tensor, V, blocks, spread, zero};
use std::sync::Barrier;
use std::time::Instant;

const RUNS: usize = 40;
/// Multiply-adds in one run: about 5 ms.
const RUN: usize = 200_000_000;

fn main() {
    let threads = match std::env::args().nth(1) {
        Some(text) => text.parse::<usize>().unwrap_or(1).max(1),
        None => 1,
    };
    println!("threads: {}", threads);
    for (k, cout, n) in
        [(128, 16, 6), (128, 32, 24), (64, 64, 400), (128, 128, 400), (256, 256, 128), (32, 8, 300)]
    {
        let name = format!("matrix {}x{}, {} rows", k, cout, n);
        measure(&name, threads, || matrix(k, cout, n));
    }
    measure("conv 3x3, 16 to 32, 24x400", threads, || conv(3, 3, 16, 32, 24, 400));
    measure("stem 3x3 step 2, 16 outputs, 32x416", threads, || stem(16, 32, 416));
    measure("stem 3x3 step 2, 24 outputs, 16x560", threads, || stem(24, 16, 560));
    measure("depthwise 3x3, 32 channels, 24x400", threads, || depthwise(3, 3, 32, 24, 400));
    measure("depthwise 3x3, 128 channels, 24x100", threads, || depthwise(3, 3, 128, 24, 100));
    measure("depthwise 5x5, 64 channels, 24x100", threads, || depthwise(5, 5, 64, 24, 100));
    measure("depthwise 1x7, 192 channels, 1x256", threads, || depthwise(1, 7, 192, 1, 256));
    measure("depthwise 1x11, 256 channels, 1x140", threads, || depthwise(1, 11, 256, 1, 140));
    measure("depthwise 1x15, 256 channels, 1x140", threads, || depthwise(1, 15, 256, 1, 140));
}

/// A kernel with its data, and the multiply-adds of one call.
type Job = (Box<dyn FnMut()>, usize);

fn measure(name: &str, threads: usize, make: impl Fn() -> Job + Sync) {
    let barrier = Barrier::new(threads);
    let rates: Vec<f64> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..threads {
            handles.push(scope.spawn(|| {
                let (mut call, cost) = make();
                let calls = RUN / cost + 1;
                call();
                let mut best = f64::INFINITY;
                barrier.wait();
                for _ in 0..RUNS {
                    let start = Instant::now();
                    for _ in 0..calls {
                        call();
                    }
                    best = best.min(start.elapsed().as_secs_f64());
                }
                (calls * cost) as f64 / best / 1e9
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap_or(0.0)).collect()
    });
    println!("{:<40} {:>7.1}", name, rates.iter().sum::<f64>());
}

fn numbers(len: usize) -> Vec<f32> {
    (0..len).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01).collect()
}

fn image(h: usize, w: usize, c: usize, margin: usize) -> Tensor {
    let mut image = Tensor::default();
    image.reshape(h, w, c, margin);
    for y in 0..h {
        for b in 0..c / 8 {
            for (i, v) in image.run_mut(y, b).iter_mut().enumerate() {
                *v = V::splat((i % 17) as f32 * 0.1);
            }
        }
    }
    image
}

fn matrix(k: usize, cout: usize, n: usize) -> Job {
    let weights = numbers(k * cout);
    let packed = Packed::new(k, cout, |o, i| weights[o * k + i], &numbers(cout));
    let stride = spread(n);
    let x = vec![V::splat(0.3); stride * blocks(k)];
    let mut out = vec![zero(); stride * blocks(cout)];
    let call = move || {
        let x = Runs { data: &x, stride, first: 0 };
        packed.run(x, n, Act::Relu, &mut RunsMut { data: &mut out, stride, first: 0 });
    };
    (Box::new(call), k * cout * n)
}

fn same(kh: usize, kw: usize) -> Window {
    let (top, left) = (kh / 2, kw / 2);
    Window { kh, kw, sh: 1, sw: 1, top, bottom: top, left, right: left }
}

fn conv(kh: usize, kw: usize, cin: usize, cout: usize, h: usize, w: usize) -> Job {
    let window = same(kh, kw);
    let conv = Conv::new(window, cin, cout, &numbers(kh * kw * cin * cout), &numbers(cout));
    let (x, mut out) = (image(h, w, cin, window.margin()), image(h, w, cout, 0));
    let mut scratch = Scratch::default();
    let cost = kh * kw * cin * cout * h * w;
    (Box::new(move || conv.run(&x, &x, Act::Relu, 0..h, &mut out, &mut scratch)), cost)
}

fn stem(cout: usize, h: usize, w: usize) -> Job {
    let window = Window { sh: 2, sw: 2, ..same(3, 3) };
    let stem = Stem::new(window, cout, &numbers(9 * cout), &numbers(cout));
    let x = Plane { h: 2 * h, w: 2 * w, data: numbers(4 * h * w) };
    let mut out = image(h, w, cout, 0);
    let mut scratch = Scratch::default();
    (Box::new(move || stem.run(&x, Act::Relu, 0..h, &mut out, &mut scratch)), 9 * cout * h * w)
}

fn depthwise(kh: usize, kw: usize, c: usize, h: usize, w: usize) -> Job {
    let window = same(kh, kw);
    let conv = Depthwise::new(window, c, &numbers(kh * kw * c), &numbers(c));
    let (x, mut out) = (image(h, w, c, window.margin()), image(h, w, c, 0));
    let mut scratch = Scratch::default();
    (Box::new(move || conv.run(&x, Act::Relu, 0..h, &mut out, &mut scratch)), kh * kw * c * h * w)
}
