// SPDX-License-Identifier: Apache-2.0

//! Looks at a made-up page with two small networks, and compares the regions, rows, columns and merged
//! cells with those that the plain Python version finds. Then does the same with the parts of a page
//! whose regions are known. `tests/make_sight.py` writes the networks, the page and the answers.
//!
//!     sight FOLDER

use netra::clean::Ink;
use netra::crc::Crc;
use netra::cut::{Cutter, Frame};
use netra::deflate::unzlib;
use netra::document::Part;
use netra::grid::{Bands, decode};
use netra::net::Workspace;
use netra::order::Box;
use netra::page::{GreyPage, Kind, Line, PageText, Word};
use netra::regions::{KINDS, Region, Seen, settle};
use netra::sight::{Eyes, Pose, Sight, add_pictures, page_input, parts};
use netra::tensor::{Shades, Tensor};

const LINE_KINDS: [Kind; 4] = [Kind::Body, Kind::Header, Kind::Footer, Kind::PageNumber];
const W: usize = 850;
const H: usize = 1100;

fn numbers(row: &str) -> Vec<f64> {
    row.split(' ').skip(1).filter_map(|text| text.parse::<f64>().ok()).collect()
}

fn frame(v: &[f64]) -> Frame {
    Frame { ox: v[0], oy: v[1], ux: v[2], uy: v[3] }
}

/// The page that tests/make_sight.py draws.
fn picture(rows: &[&str]) -> GreyPage {
    let mut pixels = vec![250u8; W * H];
    for row in rows.iter().filter(|row| row.starts_with("box ")) {
        let area: Vec<usize> = numbers(row).iter().map(|&v| v as usize).collect();
        for y in area[1]..area[3] {
            for x in area[0]..area[2] {
                pixels[y * W + x] = ((x * x + 3 * y) % 7 * 30) as u8;
            }
        }
    }
    for y in 940..1000 {
        pixels[y * W + 300..y * W + 420].fill(0);
    }
    GreyPage { width: W, height: H, stride: W, dpi: 200, pixels, ..GreyPage::default() }
}

fn write_bands(out: &mut Vec<String>, bands: &Bands) {
    let places =
        |all: &[f64]| all.iter().map(|v| format!("{:.4}", v)).collect::<Vec<String>>().join(" ");
    let mut spans = Vec::new();
    for [r0, c0, r1, c1] in &bands.spans {
        spans.push(format!("{},{},{},{}", r0, c0, r1, c1));
    }
    out.push(format!("rows {}", places(&bands.rows)));
    out.push(format!("columns {}", places(&bands.columns)));
    out.push(format!("spans {}", spans.join(" ")));
    out.push(format!("heads {}", bands.heads));
}

fn name_of(kind: Seen) -> &'static str {
    KINDS.iter().find(|pair| pair.0 == kind).map_or("", |pair| pair.1)
}

fn write_part(out: &mut Vec<String>, part: &Part) {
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
        let place = [cell.row, cell.column, cell.rows, cell.columns, cell.is_head as usize];
        let place: Vec<String> = place.iter().map(|v| v.to_string()).collect();
        out.push(format!("cell {} {}", place.join(" "), words.join(" ")));
    }
}

/// Whether two rows have the same words, and numbers with a point that differ by little.
fn agree(one: &str, two: &str) -> bool {
    let (one, two): (Vec<&str>, Vec<&str>) = (one.split(' ').collect(), two.split(' ').collect());
    one.len() == two.len()
        && one.iter().zip(&two).all(|(a, b)| {
            a == b
                || a.contains('.')
                    && match (a.parse::<f64>(), b.parse::<f64>()) {
                        (Ok(a), Ok(b)) => (a - b).abs() < 0.02,
                        _ => false,
                    }
        })
}

fn compare(found: &[String], expected: &[&str]) {
    for (i, (one, two)) in found.iter().zip(expected).enumerate() {
        assert!(agree(one, two), "answer {} is\n  {}\nand not\n  {}", i, one, two);
    }
    assert!(found.len() == expected.len(), "{} answers, not {}", found.len(), expected.len());
}

fn starts_with_any(row: &str, names: &[&str]) -> bool {
    names.iter().any(|name| row.split(' ').next() == Some(*name))
}

/// Both networks on the same page in three poses.
fn look(folder: &str, rows: &[&str]) {
    let eyes = Eyes::load(folder).unwrap_or_else(|error| panic!("{}", error.0));
    let eyes = eyes.expect("both networks");
    let mut ink = Ink::default();
    ink.read(&picture(rows));
    let (mut cutter, mut image) = (Cutter::default(), Shades::default());
    let mut work = Workspace::new();
    let starts: Vec<usize> = (0..rows.len()).filter(|&i| rows[i].starts_with("pose ")).collect();
    let (mut regions, mut tables) = (0, 0);
    for (k, &start) in starts.iter().enumerate() {
        let own = &rows[start..starts.get(k + 1).copied().unwrap_or(rows.len())];
        let [turns, slope] = numbers(own[0])[..] else { panic!("a pose has two numbers") };
        let mut view = Frame::default();
        let mut lines = Vec::new();
        for row in own {
            let v = numbers(row);
            if row.starts_with("view ") {
                view = frame(&v);
            } else if row.starts_with("at ") {
                let place = Box { x0: v[0], x1: v[1], y: v[2], height: v[3] };
                lines.push(Line { place, ..Line::default() });
            }
        }
        let pose = Pose { view, turns: turns as usize, slope, dpi: 200.0 };
        page_input(&ink, pose, &mut cutter, &mut image).expect("ink");
        let most = image.most as f64;
        let shade = |&v: &u8| (v.min(image.most) as f64 / most * 255.0 + 0.5) as u8;
        let bytes: Vec<u8> = image.data[..image.h * image.w].iter().map(shade).collect();
        let mut found = vec![format!("image {} {} {}", image.h, image.w, Crc::new().of(&bytes))];
        let sight = eyes.look(&ink, pose, &lines, &mut cutter, &mut image, &mut work);
        for (region, bands) in sight.regions.iter().zip(&sight.bands) {
            let [x0, y0, x1, y1] = region.area;
            found.push(format!(
                "region {} {:.6} {:.4} {:.4} {:.4} {:.4}",
                name_of(region.kind),
                region.score,
                x0,
                y0,
                x1,
                y1
            ));
            if let Some(bands) = bands {
                write_bands(&mut found, bands);
                tables += 1;
            }
        }
        regions += sight.regions.len();
        let answers = ["image", "region", "rows", "columns", "spans", "heads"];
        let expected: Vec<&str> =
            own.iter().copied().filter(|row| starts_with_any(row, &answers)).collect();
        compare(&found, &expected);
    }
    println!("{} poses with {} regions and {} tables are right", starts.len(), regions, tables);
}

fn page_of(rows: &[&str]) -> PageText {
    let mut page = PageText::default();
    for row in rows {
        let v = numbers(row);
        if row.starts_with("line ") {
            let place = Box { x0: v[2], x1: v[3], y: v[4], height: v[5] };
            let kind = LINE_KINDS[v[1] as usize];
            page.lines.push(Line { block: v[0] as usize, kind, place, ..Line::default() });
        } else if row.starts_with("word ") {
            let line = page.lines.last_mut().expect("a line first");
            let text = String::from(row.split(' ').nth(6).unwrap_or(""));
            if !line.text.is_empty() {
                line.text.push(' ');
            }
            line.text.push_str(&text);
            line.words.push(Word { text, extent: (v[0], v[1]), ..Word::default() });
        }
    }
    page
}

/// The parts of a page with known regions and the maps of its table.
fn arrange(rows: &[&str]) {
    let start = rows.iter().position(|row| row.starts_with("maps ")).expect("maps");
    let size = numbers(rows[start]);
    let (h, w) = (size[0] as usize, size[1] as usize);
    let mut maps = Tensor::default();
    maps.reshape(h, w, 10, 0);
    for (i, row) in rows[start + 1..start + 1 + 10 * h].iter().enumerate() {
        for (x, value) in numbers(row).iter().enumerate() {
            let place = &mut maps.run_mut(i % h, i / h / 8)[x];
            let mut all = place.to_array();
            all[i / h % 8] = *value as f32 / 16.0;
            *place = netra::tensor::V::from_array(all);
        }
    }
    let area = [size[2], size[3], size[4], size[5]];
    let mut bands = decode(&maps, area).expect("a table");
    let mut found = Vec::new();
    write_bands(&mut found, &bands);
    bands.rows.iter_mut().for_each(|v| *v = 150.0 + *v / 1.2);
    bands.columns.iter_mut().for_each(|v| *v = 45.0 + *v / 1.2);

    let page = page_of(rows);
    let mut regions = Vec::new();
    for row in rows.iter().filter(|row| row.starts_with("seen ")) {
        let name = row.split(' ').nth(1).unwrap_or("");
        let kind = KINDS.iter().find(|pair| pair.1 == name).expect("a kind").0;
        let v: Vec<f32> = numbers(row).iter().map(|&v| v as f32).collect();
        regions.push(Region { kind, score: v[0], area: [v[1], v[2], v[3], v[4]] });
    }
    let regions = settle(&regions);
    let is_table = |region: &Region| region.kind == Seen::Table;
    let bands = regions.iter().map(|region| is_table(region).then(|| bands.clone())).collect();
    let sight = Sight { regions, bands };
    let mut all = parts(&page, &sight, &|_| None);
    add_pictures(&page, &sight, &mut all);
    all.iter().for_each(|part| write_part(&mut found, part));
    let answers = ["rows", "columns", "spans", "heads", "part", "area", "grid", "cell"];
    let expected: Vec<&str> =
        rows[start..].iter().copied().filter(|row| starts_with_any(row, &answers)).collect();
    compare(&found, &expected);
    println!("a page with {} known regions has the right {} parts", sight.regions.len(), all.len());
}

fn main() {
    let folder = std::env::args().nth(1).expect("the folder");
    let packed = std::fs::read(&format!("{}/page.z", folder)).expect("the fixture");
    let bytes = unzlib(&packed, 1 << 28);
    let text = String::from_utf8(bytes).expect("text");
    let rows: Vec<&str> = text.lines().collect();
    let half = rows.iter().position(|row| row.starts_with("maps ")).expect("two halves");
    look(&folder, &rows[..half]);
    arrange(&rows[half..]);
}
