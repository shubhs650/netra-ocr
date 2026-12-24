// SPDX-License-Identifier: Apache-2.0

//! Adds text to PDFs of several kinds, and to damaged ones, which must not cause a panic.
//!
//!     pdf [FOLDER]     also writes the PDFs there, for tests/searchable.py

use netra::deflate::zlib;
use netra::output::{Finished, Output, Source};
use netra::overlay::Overlay;
use netra::page::{Line, PageText, Word};
use netra::pdf::Document;

const DAMAGED: usize = 4000;

struct Random(u64);

impl Random {
    fn below(&mut self, end: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % end as u64) as usize
    }
}

/// Text that is seen, two kinds of invisible text, an image between other operators, and a square.
const TEXT: &str = "q BT /F1 12 Tf 20 170 Td (seen) Tj ET Q q 3 Tr BT /F1 12 Tf 20 100 Td (old) Tj \
                    0 -20 Td [(ol) 20 (der)] TJ ET Q BI /W 2 /H 1 /CS /G /BPC 8 ID ,) EI\n\
                    0.5 g 150 20 30 30 re f";

/// The objects of four pages: one that shares its fonts, one that inherits everything, one with
/// fonts of its own, and one without any content. The first is turned by `turn`.
fn bodies(turn: usize) -> Vec<String> {
    let text = format!("<</Length {}>>\nstream\n{}\nendstream", TEXT.len(), TEXT);
    let first = format!(
        "<</Type/Page/Parent 2 0 R/Rotate {}/CropBox[0 -9 +900 200.0]/Contents 6 0 R\
         /Resources 8 0 R/A#20(a\\)b)>>",
        turn
    );
    [
        "<</Type/Catalog/Pages 2 0 R>>",
        "<</Type/Pages/Count 4/Kids[3 0 R 4 0 R]/MediaBox[0 0 200 300]\
         /Resources<</Font 7 0 R/ProcSet[/PDF/Text]>>>>",
        &first,
        "<</Type/Pages/Parent 2 0 R/Count 3/Kids[5 0 R 9 0 R 10 0 R]>>",
        "<</Type/Page/Parent 4 0 R/Contents[6 0 R 6 0 R]>>",
        &text,
        "<</F1 11 0 R>>",
        "<</Font<</F1 11 0 R>>>>",
        "<</Type/Page/Parent 4 0 R/Contents 6 0 R/Resources<</Font<</F1 11 0 R>>>>>>",
        "<</Type/Page/Parent 4 0 R/Resources null>>",
        "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    .iter()
    .map(|body| String::from(*body))
    .collect()
}

/// A file whose list of objects is text.
fn plain(bodies: &[String], before: &str) -> Vec<u8> {
    let mut out = format!("{}%PDF-1.4\n", before);
    let mut list = String::from("0000000000 65535 f \n");
    for (i, body) in bodies.iter().enumerate() {
        list.push_str(&format!("{:010} 00000 n \n", out.len() - before.len()));
        out.push_str(&format!("{} 0 obj\n{}\nendobj\n", i + 1, body));
    }
    let (start, size) = (out.len() - before.len(), bodies.len() + 1);
    out.push_str(&format!("xref\n0 {}\n{}trailer\n<</Size {}/Root 1 0 R>>\n", size, list, size));
    out.push_str(&format!("startxref\n{}\n%%EOF", start));
    out.into_bytes()
}

fn put_stream(out: &mut Vec<u8>, number: usize, about: &str, data: &[u8]) {
    out.extend(format!("{} 0 obj\n<<{}/Filter/FlateDecode", number, about).bytes());
    out.extend(format!("/Length {}>>\nstream\r\n", data.len()).bytes());
    out.extend_from_slice(data);
    out.extend_from_slice(b"\nendstream\nendobj\n");
}

/// A file whose objects without a stream are packed in one, and whose list of objects is one too.
fn packed(bodies: &[String]) -> Vec<u8> {
    let mut out = b"%PDF-1.5\n".to_vec();
    let (mut heads, mut objects) = (String::new(), String::new());
    let place = |out: &Vec<u8>| [1, (out.len() >> 8) as u8, out.len() as u8, 0];
    let mut rows = vec![[0u8, 0, 0, 255]];
    let count = bodies.len();
    let mut index = 0;
    for (i, body) in bodies.iter().enumerate() {
        if body.contains("stream") {
            rows.push(place(&out));
            out.extend(format!("{} 0 obj\n{}\nendobj\n", i + 1, body).bytes());
        } else {
            rows.push([2, 0, count as u8 + 1, index]);
            index += 1;
            heads.push_str(&format!("{} {} ", i + 1, objects.len()));
            objects.push_str(body);
            objects.push(' ');
        }
    }
    rows.push(place(&out));
    let about = format!("/Type/ObjStm/N {}/First {}", index, heads.len());
    put_stream(&mut out, count + 1, &about, &zlib((heads + &objects).as_bytes()));
    let start = out.len();
    rows.push(place(&out));
    // Each row is what it adds to the one above, as most writers have it.
    let mut filtered = Vec::new();
    let mut above = [0u8; 4];
    for row in rows {
        filtered.push(2);
        filtered.extend(row.iter().zip(&above).map(|(a, b)| a.wrapping_sub(*b)));
        above = row;
    }
    let settings = "/DecodeParms<</Predictor 12/Columns 4>>";
    let about = format!("/Type/XRef/Size {}/Root 1 0 R/W[1 2 1]{}", count + 3, settings);
    put_stream(&mut out, count + 2, &about, &zlib(&filtered));
    out.extend(format!("startxref\n{}\n%%EOF\n", start).bytes());
    out
}

/// A page at 200 dpi with one level line and one that slopes.
fn text(width: usize, height: usize) -> PageText {
    let word = |text: &str, bounds| Word { text: String::from(text), bounds, ..Word::default() };
    let line = |words: Vec<Word>, direction| Line { words, direction, ..Line::default() };
    let level =
        vec![word("New", [100, 90, 160, 120]), word("\u{b5}m\u{1f600}", [170, 90, 230, 120])];
    let slope = vec![word("goes", [100, 200, 160, 233]), word("up", [170, 196, 200, 227])];
    let lines = vec![line(level, [1.0, 0.0]), line(slope, [0.9987, -0.05])];
    PageText { width, height, lines, ..PageText::default() }
}

/// Adds text to all pages. Gives the new file, and how many pages failed.
fn add_text(bytes: &[u8], replaces: bool) -> Result<(Vec<u8>, usize), &'static str> {
    let output = Output::Pdf(Overlay::new(bytes.to_vec(), replaces)?);
    let (first, mut progress) = output.start();
    let mut out = first.to_vec();
    let mut failed = 0;
    for page in 0..4 {
        let height = if page == 0 { 556 } else { 834 };
        let result = Ok((text(556, height), Source::Image));
        let mut finished = Finished { page, dpi: 200, result };
        let part = output.page(page, &mut finished, None);
        failed += finished.result.is_err() as usize;
        output.add(&mut progress, part, &mut out);
    }
    output.end(&mut progress, &mut out);
    Ok((out, failed))
}

fn hash(bytes: &[u8]) -> u64 {
    let start = 0xCBF2_9CE4_8422_2325u64;
    bytes.iter().fold(start, |hash, &byte| (hash ^ byte as u64).wrapping_mul(0x100_0000_01B3))
}

/// Changes a few bytes, or leaves some out, or puts some in twice.
fn damage(random: &mut Random, bytes: &mut Vec<u8>) {
    for _ in 0..1 + random.below(4) {
        let at = random.below(bytes.len());
        match random.below(4) {
            0 => bytes[at] = random.below(256) as u8,
            1 => bytes[at] = b"0123456789/<>[]()RrT "[random.below(21)],
            2 => {
                bytes.remove(at);
            }
            _ => {
                let part = bytes[at..(at + random.below(40)).min(bytes.len())].to_vec();
                let rest = bytes.split_off(random.below(bytes.len()));
                bytes.extend_from_slice(&part);
                bytes.extend_from_slice(&rest);
            }
        }
    }
    if random.below(8) == 0 {
        bytes.truncate(random.below(bytes.len()));
    }
}

fn main() {
    let folder = std::env::args().nth(1);
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    for turn in [0, 90, 180, 270] {
        files.push((format!("plain-{}", turn), plain(&bodies(turn), "")));
    }
    files.push((String::from("packed"), packed(&bodies(0))));
    files.push((String::from("late"), plain(&bodies(0), "some bytes before\n")));
    // The lists of these are wrong, so their objects have to be searched for.
    for k in [0, 4] {
        let (start, rest) = files[k].1.split_at(9);
        let lost = [start, &b"% more\n"[..], rest].concat();
        files.push((format!("lost-{}", files[k].0), lost));
    }

    for (name, bytes) in &files {
        for replaces in [false, true] {
            let (out, failed) = add_text(bytes, replaces).unwrap();
            assert!(failed == 0 && out.starts_with(bytes), "{} changes or fails", name);
            let again = Document::new(out.clone()).unwrap();
            assert!(again.pages.len() == 4 && again.list.is_some(), "{} isn't whole", name);
            println!("ok {} {}, hash {:016x}", name, replaces, hash(&out));
            if let Some(folder) = &folder {
                let end = if replaces { "-replaced" } else { "" };
                std::fs::write(format!("{}/{}{}.pdf", folder, name, end), &out).unwrap();
            }
        }
    }

    let text = String::from_utf8(plain(&bodies(0), "")).unwrap();
    let encrypted = text.replace("/Root", "/Encrypt 7 0 R/Root");
    let reason = add_text(encrypted.as_bytes(), true).err().expect("it is encrypted");
    println!("ok an encrypted file is refused: {}", reason);

    let mut random = Random(5);
    let (mut refused, mut whole, mut sum) = (0, 0, 0u64);
    for k in 0..DAMAGED {
        let mut bytes = files[k % files.len()].1.clone();
        damage(&mut random, &mut bytes);
        match add_text(&bytes, k % 3 > 0) {
            Ok((out, failed)) => {
                whole += (failed == 0) as usize;
                sum = sum.wrapping_mul(31).wrapping_add(hash(&out));
            }
            Err(_) => refused += 1,
        }
    }
    println!("{} damaged files, {} refused, {} got all their text", DAMAGED, refused, whole);
    println!("hash {:016x}", sum);
}
