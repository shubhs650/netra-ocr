// SPDX-License-Identifier: Apache-2.0

//! Images per second for more and more threads, each with a copy of the image, in both orders.
//!
//!     bench/run.sh scaling MODEL HEIGHT WIDTH

use netra::net::{Net, Order, Workspace};
use netra::tensor::Plane;
use netra::weights::File;
use std::sync::Barrier;
use std::time::{Duration, Instant};

/// Each measurement runs this long, and the best of several counts.
const TIME: Duration = Duration::from_millis(400);
const ROUNDS: usize = 5;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(path), Some(h), Some(w)) = (args.first(), number(&args, 1), number(&args, 2)) else {
        println!("usage: scaling MODEL HEIGHT WIDTH");
        std::process::exit(2);
    };
    let net = match File::read(path).and_then(|file| Net::new(&file)) {
        Ok(net) => net,
        Err(e) => {
            println!("{}", e.0);
            std::process::exit(1);
        }
    };
    if let Err(e) = net.output_shape(h, w) {
        println!("{}", e.0);
        std::process::exit(1);
    }
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    println!("{:<8} {:>7} {:>10} {:>11}", "order", "threads", "images/s", "efficiency");
    for order in [Order::Layers, Order::Strips] {
        let mut alone = 0.0;
        let mut threads = 1;
        while threads <= cores {
            let rate = (0..ROUNDS).map(|_| measure(&net, h, w, order, threads)).fold(0.0, f64::max);
            if threads == 1 {
                alone = rate;
            }
            let efficiency = 100.0 * rate / alone / threads as f64;
            println!(
                "{:<8} {:>7} {:>10.1} {:>10.0}%",
                format!("{:?}", order),
                threads,
                rate,
                efficiency
            );
            threads *= 2;
        }
    }
}

fn number(args: &[String], i: usize) -> Option<usize> {
    args.get(i)?.parse::<usize>().ok()
}

fn measure(net: &Net, h: usize, w: usize, order: Order, threads: usize) -> f64 {
    let barrier = Barrier::new(threads);
    let rates: Vec<f64> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..threads {
            handles.push(scope.spawn(|| {
                let image = Plane::new(h, w);
                let mut work = Workspace::new();
                work.order = order;
                let _ = net.run(&image, &mut work);
                barrier.wait();
                let start = Instant::now();
                let mut count = 0;
                while start.elapsed() < TIME {
                    let _ = net.run(&image, &mut work);
                    count += 1;
                }
                count as f64 / start.elapsed().as_secs_f64()
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap_or(0.0)).collect()
    });
    rates.iter().sum()
}
