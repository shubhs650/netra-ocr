// SPDX-License-Identifier: Apache-2.0

//! Reads the pictures of each formula fixture with the engine, and compares the tokens and the scores
//! of every step with what PyTorch gave. The hashes it prints have to be the same from both compilers.

use netra::cut::Frame;
use netra::document::{Part, Role};
use netra::formula::{Formula, FormulaWork, Formulas, own_ink};
use netra::order::Box;
use netra::page::{GreyPage, Line, PageText, Word};
use netra::regions::{Region, Seen};
use netra::sight::Sight;
use netra::tensor::{Picture, Plane};
use netra::weights::File;
use std::sync::Arc;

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
    match cutting() {
        Ok(()) => println!("ok cutting a formula"),
        Err(message) => {
            failures += 1;
            println!("FAILED cutting a formula: {message}");
        }
    }
    if let Some(path) = std::env::args().nth(1) {
        for dpi in [200, 300] {
            match page(&path, dpi) {
                Ok(latex) => println!("ok a page at {dpi} dpi: {latex}"),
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
fn page(path: &str, dpi: usize) -> Result<String, String> {
    let formulas = Formulas::read(path).map_err(|e| e.0.to_string())?;
    let s = |v: i32| (v as usize * dpi / 200) as i32;
    let (width, height) = (s(600) as usize, s(300) as usize);
    let mut pixels = vec![255u8; width * height];
    for (top, xs) in [(105, [(100, 300), (500, 530)]), (205, [(150, 230), (250, 290)])] {
        for y in s(top)..s(top + 30) {
            for (from, to) in xs {
                for x in s(from)..s(to) {
                    if (x / 7 + y / 5) % 3 == 0 {
                        pixels[y as usize * width + x as usize] = 20;
                    }
                }
            }
        }
    }
    let image = GreyPage { width, height, stride: width, dpi, pixels, ..GreyPage::default() };
    let word = |text: &str, x0: i32, x1: i32, y: i32| Word {
        text: String::from(text),
        bounds: [x0, y - s(20), x1, y + s(20)],
        extent: (x0 as f64, x1 as f64),
        ..Word::default()
    };
    let words = vec![word("x+y", s(100), s(300), s(120)), word("(1)", s(500), s(530), s(120))];
    let place =
        Box { x0: s(100) as f64, x1: s(530) as f64, y: s(120) as f64, height: s(40) as f64 };
    let line = Line {
        text: String::from("x+y (1)"),
        words,
        place,
        direction: [1.0, 0.0],
        ..Line::default()
    };
    // A line of text with a formula inside, which the page network found.
    let y = s(220);
    let words = vec![
        word("so", s(100), s(130), y),
        word("a+b", s(150), s(230), y),
        word("is", s(250), s(290), y),
    ];
    let place = Box { x0: s(100) as f64, x1: s(290) as f64, y: y as f64, height: s(40) as f64 };
    let inline = Line {
        text: String::from("so a+b is"),
        words,
        place,
        direction: [1.0, 0.0],
        ..Line::default()
    };
    let mut text =
        PageText { width, height, lines: vec![line.clone(), line, inline], ..PageText::default() };
    text.view = Frame { ox: 0.0, oy: 0.0, ux: 1.0, uy: 0.0 };
    let area = [s(145) as f32, s(200) as f32, s(235) as f32, s(240) as f32];
    let regions = vec![Region { kind: Seen::Inline, score: 1.0, area }];
    text.sight = Some(Arc::new(Sight { regions, bands: vec![None] }));
    let mut parts = vec![
        Part { role: Role::Formula, lines: vec![0], ..Part::default() },
        Part { role: Role::Text, lines: vec![1, 2], ..Part::default() },
    ];
    let count = formulas.add_latex(&image, &text, &mut parts);
    if count != 2 || parts[1].latex.is_some() {
        return Err(format!("{count} pictures read"));
    }
    // A formula that doesn't end keeps its words.
    let inside: Vec<(usize, usize, usize)> =
        parts[1].math.iter().map(|m| (m.line, m.from, m.to)).collect();
    if !(inside.is_empty() || inside == vec![(2, 1, 2)]) {
        return Err(format!("the formula inside a line has the words {inside:?}"));
    }
    let again = (parts[0].latex.clone(), parts[1].math.clone());
    parts[0].latex = None;
    parts[1].math.clear();
    formulas.add_latex(&image, &text, &mut parts);
    if (parts[0].latex.clone(), parts[1].math.clone()) != again {
        return Err(String::from("another reading the second time"));
    }
    let inline = again.1.first().map(|m| m.latex.clone());
    Ok(format!("{:?}, inside a line {:?}", again.0, inline))
}

/// The ink of a formula without its neighbours', with paper around.
fn cutting() -> Result<(), String> {
    let (h, w) = (60, 200);
    let mut data = vec![0.0f32; h * w];
    let mut fill = |x0: usize, y0: usize, x1: usize, y1: usize, value: f32| {
        for y in y0..y1 {
            for x in x0..x1 {
                data[y * w + x] = value;
            }
        }
    };
    fill(60, 22, 140, 38, 1.0); // the formula, on its words
    fill(142, 12, 148, 17, 0.8); // a raised digit beside them
    fill(10, 0, 40, 5, 1.0); // a neighbour's letters at the edge
    fill(5, 50, 7, 51, 1.0); // dust
    let sum = |plane: &Plane| plane.data.iter().sum::<f32>();
    let plane =
        own_ink(Plane { h, w, data }, &[[50, 20, 150, 40]]).ok_or(String::from("no ink"))?;
    let expected = 80.0 * 16.0 + 0.8 * 6.0 * 5.0;
    let (oh, ow) = (39 - 11 + 24, 149 - 59 + 24);
    if (plane.h, plane.w) != (oh, ow) || (sum(&plane) - expected).abs() > 1e-3 {
        return Err(format!("{} x {} with {} of ink", plane.h, plane.w, sum(&plane)));
    }
    let at = |x: usize, y: usize| plane.data[y * plane.w + x];
    if at(12, 12) != 0.0 || at(13, 23) != 1.0 || at(95, 13) != 0.8 {
        return Err(String::from("the ink isn't where it was"));
    }
    Ok(())
}
