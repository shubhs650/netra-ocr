// SPDX-License-Identifier: Apache-2.0

//! Finds the parts of some pages, their pictures and the cells of their tables, and compares them with
//! those that the plain Python version finds. `tests/make_structure.py` writes the pages and the answers.
//!
//!     structure MODEL FIXTURE

use netra::deflate::unzlib;
use netra::document::Part;
use netra::look::{Rule, Style, Tiles};
use netra::order::Box;
use netra::page::{Kind, Line, PageText, Word};
use netra::pictures::add_pictures;
use netra::structure::Structure;

const KINDS: [Kind; 4] = [Kind::Body, Kind::Header, Kind::Footer, Kind::PageNumber];

fn number(text: &str) -> f64 {
    text.parse::<f64>().expect("a number")
}

fn pages(text: &str) -> Vec<PageText> {
    let mut pages: Vec<PageText> = Vec::new();
    for row in text.lines() {
        let rest: Vec<&str> = row.split(' ').skip(1).collect();
        if row.starts_with("page ") {
            let ends = [number(rest[0]), number(rest[1]), number(rest[2]), number(rest[3])];
            pages.push(PageText { ends, ..PageText::default() });
            continue;
        }
        let page = pages.last_mut().expect("a page first");
        if row.starts_with("tiles ") {
            let across = number(rest[2]) as usize;
            let digit = |c: char| c.to_digit(16).expect("a digit") as u8;
            let levels: Vec<u8> = rest[3].chars().map(digit).collect();
            let down = levels.len() / across.max(1);
            page.tiles =
                Tiles { left: number(rest[0]), top: number(rest[1]), across, down, levels };
        } else if row.starts_with("rule ") {
            let [from, to, at] = [number(rest[1]), number(rest[2]), number(rest[3])];
            page.rules.push(Rule { is_level: rest[0] == "1", from, to, at });
        } else if row.starts_with("line ") {
            let [x0, x1] = [number(rest[2]), number(rest[3])];
            let place = Box { x0, x1, y: number(rest[4]), height: number(rest[5]) };
            let kind = KINDS[number(rest[1]) as usize];
            let block = number(rest[0]) as usize;
            page.lines.push(Line { block, kind, place, ..Line::default() });
        } else {
            let line = page.lines.last_mut().expect("a line first");
            let text = String::from(rest[5]);
            if !line.text.is_empty() {
                line.text.push(' ');
            }
            line.text.push_str(&text);
            line.words.push(Word {
                text,
                confidence: number(rest[4]) as f32,
                extent: (number(rest[0]), number(rest[1])),
                style: Style { weight: number(rest[2]) as f32, slant: number(rest[3]) as f32 },
                ..Word::default()
            });
        }
    }
    pages
}

fn write(out: &mut Vec<String>, part: &Part) {
    let lines: Vec<String> = part.lines.iter().map(|i| i.to_string()).collect();
    out.push(format!("part {} {}", part.role.name(), lines.join(" ")));
    if let Some([x0, y0, x1, y1]) = part.area {
        out.push(format!("area {:.3} {:.3} {:.3} {:.3}", x0, y0, x1, y1));
    }
    let Some(grid) = &part.grid else { return };
    out.push(format!("grid {} {}", grid.rows, grid.columns));
    for cell in &grid.cells {
        let mut words = Vec::new();
        for &(line, from, to) in &cell.words {
            words.extend((from..to).map(|at| format!("{}.{}", line, at)));
        }
        out.push(format!(
            "cell {} {} {} {} {} {}",
            cell.row,
            cell.column,
            cell.rows,
            cell.columns,
            cell.is_head as u8,
            words.join(" ")
        ));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let structure = Structure::read(&args[1]).unwrap_or_else(|error| panic!("{}", error.0));
    let bytes = unzlib(&std::fs::read(&args[2]).expect("the fixture"), 1 << 28);
    let text = String::from_utf8(bytes).expect("text");
    let (pages_text, answers) = text.split_once("\nanswers\n").expect("answers");
    let pages = pages(pages_text);
    let mut found = Vec::new();
    for page in &pages {
        let mut parts = structure.parts(page);
        add_pictures(page, &mut parts);
        parts.iter().for_each(|part| write(&mut found, part));
    }
    let expected: Vec<&str> = answers.lines().collect();
    for (i, (one, two)) in found.iter().zip(&expected).enumerate() {
        assert!(one == two, "answer {} is\n  {}\nand not\n  {}", i, one, two);
    }
    assert!(found.len() == expected.len(), "{} answers, not {}", found.len(), expected.len());
    let tables = found.iter().filter(|row| row.starts_with("grid ")).count();
    let pictures = found.iter().filter(|row| row.starts_with("area ")).count();
    println!(
        "the parts of {} pages with {} tables and {} pictures are right",
        pages.len(),
        tables,
        pictures
    );

    // Damaged trees never lead out of their file.
    let model = std::fs::read(&args[1]).expect("the model");
    let mut refused = 0;
    for k in 0..200usize {
        let mut damaged = model.clone();
        let at = 64 + (k * 7919 * 31) % (damaged.len() - 64);
        damaged[at] ^= 1 << (k % 8);
        let crc = netra::crc::Crc::new().of(&damaged[64..]);
        damaged[12..16].copy_from_slice(&crc.to_le_bytes());
        match netra::weights::File::parse(&damaged).and_then(|file| Structure::new(&file)) {
            Ok(structure) => {
                let page = &pages[k % pages.len()];
                add_pictures(page, &mut structure.parts(page));
            }
            Err(_) => refused += 1,
        }
    }
    println!("200 models with one wrong bit, {} refused", refused);
}
