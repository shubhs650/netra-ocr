// SPDX-License-Identifier: Apache-2.0

//! Reads the pictures of each formula fixture with the engine, and compares the tokens and the scores
//! of every step with what PyTorch gave. The hashes it prints have to be the same from both compilers.

use netra::cut::Frame;
use netra::document::{Part, Role};
use netra::formula::{Formula, FormulaWork, Formulas};
use netra::order::Box;
use netra::page::{GreyPage, Line, PageText, Word};
use netra::tensor::{Picture, Plane};
use netra::weights::File;

/// The largest error allowed, as a share of the largest score in PyTorch's result.
const LIMIT: f32 = 1e-4;

fn main() {
    let mut work = FormulaWork::default();
    let (mut count, mut failures) = (0, 0);
    for path in std::env::args().skip(1) {
        count += 1;
        let name = path.rsplit('/').next().unwrap_or("");
        match check(&path, &mut work) {
            Ok((error, steps, hash)) => {
                let is_good = error <= LIMIT;
                if !is_good {
                    failures += 1;
                }
                let verdict = if is_good { "ok" } else { "FAILED" };
                println!(
                    "{} {} {} steps, error {:.2e}, hash {:016x}",
                    verdict, name, steps, error, hash
                );
            }
            Err(message) => {
                failures += 1;
                println!("FAILED {}: {}", name, message);
            }
        }
    }
    if let Some(path) = std::env::args().nth(1) {
        for dpi in [200, 300] {
            match page(&path, dpi) {
                Ok(latex) => println!("ok a page at {dpi} dpi: {latex:?}"),
                Err(message) => {
                    failures += 1;
                    println!("FAILED a page at {dpi} dpi: {message}");
                }
            }
        }
    }
    println!("{} fixtures, {} failures", count, failures);
    if count == 0 || failures > 0 {
        std::process::exit(1);
    }
}

fn check(path: &str, work: &mut FormulaWork) -> Result<(f32, usize, u64), String> {
    let file = File::read(path).map_err(|e| e.0.to_string())?;
    let reader = Formula::new(&file).map_err(|e| e.0.to_string())?;
    let mut planes = Vec::new();
    while let Some(i) = file.find(&format!("test.input{}", planes.len())) {
        let dims = &file.tensors[i].dims;
        planes.push(Plane { h: dims[0], w: dims[1], data: file.values(i).to_vec() });
    }
    if planes.is_empty() {
        return Err(String::from("no pictures"));
    }
    let pictures: Vec<&dyn Picture> = planes.iter().map(|p| p as &dyn Picture).collect();
    let mut scores: Vec<Vec<f32>> = vec![Vec::new(); planes.len()];
    // Twice, so that memory from the first run can't change the second.
    let mut found = Vec::new();
    for _ in 0..2 {
        scores.iter_mut().for_each(Vec::clear);
        let mut keep = |i: usize, s: &[f32]| scores[i].extend_from_slice(s);
        found = reader.read(&pictures, 24, work, &mut keep).map_err(|e| e.0.to_string())?;
    }
    let (mut worst, mut steps, mut hash) = (0.0f32, 0, 0xcbf2_9ce4_8422_2325u64);
    for (i, tokens) in found.iter().enumerate() {
        let expected = file.values(file.find(&format!("test.tokens{i}")).ok_or("no tokens")?);
        let wanted: Vec<usize> =
            expected.iter().map(|&t| t as usize).take_while(|&t| t != 0).collect();
        if *tokens != wanted {
            return Err(format!("picture {i}: tokens {tokens:?}, PyTorch {wanted:?}"));
        }
        let expected = file.values(file.find(&format!("test.scores{i}")).ok_or("no scores")?);
        if scores[i].len() != expected.len() {
            return Err(format!(
                "picture {i}: {} scores, PyTorch {}",
                scores[i].len(),
                expected.len()
            ));
        }
        let most = expected.iter().fold(0.0f32, |m, &e| m.max(e.abs()));
        for (&f, &e) in scores[i].iter().zip(expected) {
            let difference = (f - e).abs();
            if !difference.is_finite() {
                return Err(String::from("a score that is no number"));
            }
            worst = worst.max(difference / most.max(f32::MIN_POSITIVE));
            hash = (hash ^ (f + 0.0).to_bits() as u64).wrapping_mul(0x0100_0000_01b3);
        }
        steps += tokens.len();
        let text = reader.latex(tokens);
        hash = text.bytes().fold(hash, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3));
    }
    Ok((worst, steps, hash))
}

/// Reads a formula of a page, with a number beside it that the picture has to leave out to fit
/// into the small reader of the fixtures. Gives what it read, if the reading ended.
fn page(path: &str, dpi: usize) -> Result<Option<String>, String> {
    let formulas = Formulas::read(path).map_err(|e| e.0.to_string())?;
    let s = |v: i32| (v as usize * dpi / 200) as i32;
    let (width, height) = (s(600) as usize, s(300) as usize);
    let mut pixels = vec![255u8; width * height];
    for y in s(105)..s(135) {
        for x in (s(100)..s(300)).chain(s(500)..s(530)) {
            if (x / 7 + y / 5) % 3 == 0 {
                pixels[y as usize * width + x as usize] = 20;
            }
        }
    }
    let image = GreyPage { width, height, stride: width, dpi, pixels, ..GreyPage::default() };
    let word = |text: &str, x0: i32, x1: i32| Word {
        text: String::from(text),
        bounds: [x0, s(100), x1, s(140)],
        extent: (x0 as f64, x1 as f64),
        ..Word::default()
    };
    let words = vec![word("x+y", s(100), s(300)), word("(1)", s(500), s(530))];
    let place =
        Box { x0: s(100) as f64, x1: s(530) as f64, y: s(120) as f64, height: s(40) as f64 };
    let line = Line {
        text: String::from("x+y (1)"),
        words,
        place,
        direction: [1.0, 0.0],
        ..Line::default()
    };
    let mut text =
        PageText { width, height, lines: vec![line.clone(), line], ..PageText::default() };
    text.view = Frame { ox: 0.0, oy: 0.0, ux: 1.0, uy: 0.0 };
    let mut parts = vec![
        Part { role: Role::Formula, lines: vec![0], ..Part::default() },
        Part { role: Role::Text, lines: vec![1], ..Part::default() },
    ];
    let count = formulas.add_latex(&image, &text, &mut parts);
    if count != 1 || parts[1].latex.is_some() {
        return Err(format!("{count} pictures read"));
    }
    let again = parts[0].latex.clone();
    parts[0].latex = None;
    formulas.add_latex(&image, &text, &mut parts);
    if parts[0].latex != again {
        return Err(String::from("another reading the second time"));
    }
    Ok(again)
}
