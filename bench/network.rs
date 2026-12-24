// SPDX-License-Identifier: Apache-2.0

//! Time of each layer of a network, on a made-up image.
//!
//!     bench/run.sh network MODEL HEIGHT WIDTH [layers|strips]

use netra::net::{Net, Order, Workspace};
use netra::tensor::Plane;
use netra::weights::File;
use std::time::Instant;

const RUNS: usize = 50;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 3 && args.len() != 4 {
        println!("usage: network MODEL HEIGHT WIDTH [layers|strips]");
        std::process::exit(2);
    }
    let (Ok(h), Ok(w)) = (args[1].parse::<usize>(), args[2].parse::<usize>()) else {
        println!("the height and the width have to be numbers");
        std::process::exit(2);
    };
    let order = match args.get(3).map(|text| text.as_str()) {
        Some("layers") => Order::Layers,
        Some("strips") => Order::Strips,
        _ => Order::Auto,
    };
    if let Err(message) = bench(&args[0], h, w, order) {
        println!("{}", message);
        std::process::exit(1);
    }
}

fn bench(path: &str, h: usize, w: usize, order: Order) -> Result<(), &'static str> {
    let file = File::read(path).map_err(|e| e.0)?;
    let net = Net::new(&file).map_err(|e| e.0)?;
    let mut image = Plane::new(h, w);
    for (i, pixel) in image.data.iter_mut().enumerate() {
        *pixel = (i * 31 % 97) as f32 / 97.0;
    }
    let mut work = Workspace::new();
    work.order = order;
    net.run(&image, &mut work).map_err(|e| e.0)?;

    // The fastest run, layer by layer.
    let mut best = vec![u64::MAX; net.len()];
    let mut whole = f64::INFINITY;
    for _ in 0..RUNS {
        let start = Instant::now();
        net.run(&image, &mut work).map_err(|e| e.0)?;
        whole = whole.min(start.elapsed().as_secs_f64());
    }
    work.is_timed = true;
    for _ in 0..RUNS {
        work.nanos.fill(0);
        net.run(&image, &mut work).map_err(|e| e.0)?;
        for (best, &nanos) in best.iter_mut().zip(&work.nanos) {
            *best = (*best).min(nanos);
        }
    }

    let costs = net.costs(h, w).map_err(|e| e.0)?;
    println!("{:>4} {:<12} {:>9} {:>9} {:>7}", "", "layer", "Mmadd", "us", "G/s");
    for i in 0..net.len() {
        let (cost, micros) = (costs[i] as f64, best[i] as f64 / 1e3);
        println!(
            "{:>4} {:<12} {:>9.2} {:>9.1} {:>7.1}",
            i,
            net.step_name(i),
            cost / 1e6,
            micros,
            cost / 1e3 / micros
        );
    }
    let total = costs.iter().sum::<u64>() as f64;
    println!(
        "total {:.1} M multiply-adds, {:.3} ms, {:.1} G/s, {:.1} MB of images",
        total / 1e6,
        whole * 1e3,
        total / 1e9 / whole,
        work.bytes() as f64 / 1e6
    );
    Ok(())
}
