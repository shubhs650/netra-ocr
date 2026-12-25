// SPDX-License-Identifier: Apache-2.0

//! Runs each fixture with the fast layers and with the plain ones, and compares both with what
//! PyTorch returned. The hashes it prints have to be the same from both compilers.

use netra::net::{Net, Order, Workspace};
use netra::reference;
use netra::tensor::{Plane, Tensor};
use netra::weights::File;
use std::ops::Range;

/// The largest error allowed, as a share of the largest number in PyTorch's result.
const LIMIT: f32 = 1e-4;

fn main() {
    let mut work = Workspace::new();
    let (mut count, mut failures) = (0, 0);
    for path in std::env::args().skip(1) {
        count += 1;
        let name = path.rsplit('/').next().unwrap_or("");
        match check(&path, &mut work) {
            Ok((fast, plain, hash)) => {
                let is_good = fast <= LIMIT && plain <= LIMIT;
                if !is_good {
                    failures += 1;
                }
                let verdict = if is_good { "ok" } else { "FAILED" };
                println!(
                    "{} {} fast {:.2e} plain {:.2e} hash {:016x}",
                    verdict, name, fast, plain, hash
                );
            }
            Err(message) => {
                failures += 1;
                println!("FAILED {}: {}", name, message);
            }
        }
    }
    println!("{} fixtures, {} failures", count, failures);
    if count == 0 || failures > 0 {
        std::process::exit(1);
    }
}

fn check(path: &str, work: &mut Workspace) -> Result<(f32, f32, u64), &'static str> {
    let file = File::read(path).map_err(|e| e.0)?;
    let net = Net::new(&file).map_err(|e| e.0)?;
    let input = file.find("test.input").ok_or("no input")?;
    let expected = file.find("test.output").ok_or("no output")?;
    let dims = &file.tensors[input].dims;
    if dims.len() != 2 {
        return Err("the input isn't a grey image");
    }
    let plane = Plane { h: dims[0], w: dims[1], data: file.values(input).to_vec() };
    let expected_dims = file.tensors[expected].dims.as_slice();
    let expected = file.values(expected);

    work.order = Order::Layers;
    let out = net.run(&plane, work).map_err(|e| e.0)?;
    if expected_dims != [out.h, out.w, out.c].as_slice() {
        return Err("the fast result has the wrong shape");
    }
    let fast = out.to_vec();
    // Each order has to give the same bits, also in memory that another run used.
    for order in [Order::Strips, Order::Layers, Order::Auto] {
        work.order = order;
        let again = net.run(&plane, work).map_err(|e| e.0)?.to_vec();
        if hash(&again) != hash(&fast) {
            return Err("two runs differ");
        }
        let mut parts = Vec::new();
        let mut take = |image: &Tensor, rows: Range<usize>| {
            for y in rows {
                for x in 0..image.w {
                    parts.extend((0..image.c).map(|c| image.get(y, x, c)));
                }
            }
        };
        net.run_by_rows(&plane, work, &mut take).map_err(|e| e.0)?;
        if parts.len() != fast.len() || hash(&parts) != hash(&fast) {
            return Err("a run in parts differs");
        }
    }
    let plain = reference::run(&file, &plane).map_err(|e| e.0)?;
    if expected_dims != [plain.h, plain.w, plain.c].as_slice() {
        return Err("the plain result has the wrong shape");
    }
    Ok((error(&fast, expected), error(&plain.data, expected), hash(&fast)))
}

fn error(found: &[f32], expected: &[f32]) -> f32 {
    let (mut most, mut worst) = (0.0f32, 0.0f32);
    for (&f, &e) in found.iter().zip(expected) {
        most = most.max(e.abs());
        let difference = (f - e).abs();
        // `max` drops a NaN, which must count as a failure.
        if !difference.is_finite() {
            return f32::INFINITY;
        }
        worst = worst.max(difference);
    }
    worst / most.max(f32::MIN_POSITIVE)
}

fn hash(values: &[f32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &value in values {
        // Adding 0 turns -0 into 0, whose sign the two compilers may choose differently.
        hash = (hash ^ (value + 0.0).to_bits() as u64).wrapping_mul(0x0100_0000_01b3);
    }
    hash
}
