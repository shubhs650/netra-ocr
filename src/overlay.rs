// SPDX-License-Identifier: Apache-2.0

//! Makes a PDF searchable: its pages get the text that was read from them, invisible and in its
//! place. The file itself stays as it is, byte by byte, and what is new comes after its end, as PDF
//! has it for changes ("incremental update"). So a page looks the same before and after.

use crate::deflate::zlib;
use crate::page::{Line, PageText};
use crate::pdf::{Dict, Document, Object, Page, Parser, Place, find};
use std::collections::BTreeSet;

/// The name of our font on each page.
const FONT: &str = "NetraText";
/// Of our font, in thousandths of its size: all letters are as wide, and a line's box reaches from
/// the ascent to the descent.
const WIDTH: f64 = 500.0;
const DESCENT: f64 = 225.0;
/// Between two words, in heights of their line.
const SMALLEST_SPACE: f64 = 0.2;
/// The largest slope of a line that counts as none.
const LEVEL: f64 = 0.003;
/// Objects that all pages share.
const SHARED: u32 = 6;
/// Of a page's shape in the file and in its image. More means that they aren't the same page.
const LARGEST_DIFFERENCE: f64 = 0.03;

/// A PDF whose pages get text.
pub struct Overlay {
    document: Document,
    /// Whether invisible text that a page has already makes room for ours. Otherwise such a page
    /// stays as it is.
    replaces: bool,
    /// Of the first object that is new.
    first: u32,
}

/// What one page gets.
pub struct Layer {
    page: usize,
    text: Vec<u8>,
    /// The page's own content without its invisible text, if it had some.
    content: Option<Vec<u8>>,
}

/// What was written so far.
#[derive(Default)]
pub struct Update {
    /// How long the file is by now.
    length: usize,
    next: u32,
    /// Number, generation and place of each new object.
    objects: Vec<(u32, u32, usize)>,
    /// Fonts and resources of the file that have ours already.
    shared: BTreeSet<u32>,
}

impl Overlay {
    pub fn new(bytes: Vec<u8>, replaces: bool) -> Result<Overlay, &'static str> {
        let document = Document::new(bytes)?;
        let first = document.free_number();
        Ok(Overlay { document, replaces, first })
    }

    /// The file as it was.
    pub fn original(&self) -> &[u8] {
        &self.document.bytes
    }

    pub fn start(&self) -> Update {
        let length = self.document.bytes.len();
        Update { length, next: self.first + SHARED, ..Update::default() }
    }

    /// The text for the page that is at place `number` in the file. `None` if it stays as it is.
    pub fn layer(&self, number: usize, text: &PageText) -> Result<Option<Layer>, &'static str> {
        let Some(page) = self.document.pages.get(number) else {
            return Err("the page isn't where the PDF's list of pages has it");
        };
        if text.lines.is_empty() {
            return Ok(None);
        }
        let Some(place) = Mapping::new(page, text) else {
            return Err("the page's size in the PDF isn't that of its image");
        };
        let content = self.without_invisible(page);
        if content.is_some() && !self.replaces {
            return Ok(None);
        }
        let text = zlib(&place.content(&text.lines));
        Ok(Some(Layer { page: number, text, content: content.map(|content| zlib(&content)) }))
    }

    /// Writes a page's text and the page's new entry.
    pub fn add(&self, update: &mut Update, layer: &Layer, out: &mut Vec<u8>) {
        if update.objects.is_empty() {
            self.add_shared(update, out);
        }
        let page = &self.document.pages[layer.page];
        let mut contents = vec![update.stream(out, Dict::default(), &layer.text)];
        match &layer.content {
            Some(content) => contents.push(update.stream(out, Dict::default(), content)),
            None => contents.extend(self.contents(page)),
        }
        let mut dict = page.dict.clone();
        // An entry that is null isn't there, but PDFium would inherit nothing in its place.
        dict.0.retain(|entry| entry.1 != Object::Null);
        dict.set("Contents", Object::Array(contents));
        if let Some(resources) = self.with_font(update, page, out) {
            dict.set("Resources", Object::Dict(resources));
        }
        update.object(out, page.number, page.generation, &Object::Dict(dict));
    }

    /// The references to a page's content streams.
    fn contents(&self, page: &Page) -> Vec<Object> {
        let Some(contents) = page.dict.get("Contents") else { return Vec::new() };
        match self.document.resolve(contents) {
            Object::Array(items) => items,
            Object::Null => Vec::new(),
            _ => vec![contents.clone()],
        }
    }

    /// Adds our font to the page's fonts. Pages can share their fonts, and then the shared object
    /// gets it, once. Returns the page's own resources if these have to change.
    fn with_font(&self, update: &mut Update, page: &Page, out: &mut Vec<u8>) -> Option<Dict> {
        let font = Object::Reference(self.first, 0);
        let shared = match &page.resources {
            Some(Object::Reference(number, generation)) => Some((*number, *generation)),
            _ => None,
        };
        let resources = self.document.dict(page.resources.as_ref());
        let fonts = resources.as_ref().and_then(|resources| resources.get("Font")).cloned();
        if let Some(Object::Reference(number, generation)) = fonts {
            if let Some(mut fonts) = self.document.dict(fonts.as_ref()) {
                if update.shared.insert(number) {
                    fonts.set(FONT, font);
                    update.object(out, number, generation, &Object::Dict(fonts));
                }
                // The page may have inherited them, and that stays so.
                return None;
            }
        }
        let is_known = resources.is_some();
        let mut resources = resources.unwrap_or_default();
        let mut fonts = match fonts {
            Some(Object::Dict(fonts)) => fonts,
            _ => Dict::default(),
        };
        fonts.set(FONT, font);
        resources.set("Font", Object::Dict(fonts));
        match shared.filter(|_| is_known) {
            Some((number, generation)) => {
                if update.shared.insert(number) {
                    update.object(out, number, generation, &Object::Dict(resources));
                }
                None
            }
            None => Some(resources),
        }
    }

    /// A font without any shapes, whose codes are the characters' own numbers.
    fn add_shared(&self, update: &mut Update, out: &mut Vec<u8>) {
        if !matches!(self.document.bytes.last(), Some(b'\n' | b'\r')) {
            out.push(b'\n');
            update.length += 1;
        }
        let first = self.first;
        let texts = [
            format!(
                "<</Type/Font/Subtype/Type0/BaseFont/{}/Encoding/Identity-H/DescendantFonts\
                 [{} 0 R]/ToUnicode {} 0 R>>",
                FONT,
                first + 1,
                first + 4
            ),
            format!(
                "<</Type/Font/Subtype/CIDFontType2/BaseFont/{}/CIDSystemInfo<</Registry(Adobe)\
                 /Ordering(Identity)/Supplement 0>>/FontDescriptor {} 0 R/DW {}/CIDToGIDMap {} 0 R>>",
                FONT,
                first + 2,
                WIDTH,
                first + 5
            ),
            format!(
                "<</Type/FontDescriptor/FontName/{}/Flags 5/FontBBox[0 -{} {} {}]/ItalicAngle 0\
                 /Ascent {}/Descent -{}/CapHeight {}/StemV 80/FontFile2 {} 0 R>>",
                FONT,
                DESCENT,
                WIDTH,
                1000.0 - DESCENT,
                1000.0 - DESCENT,
                DESCENT,
                1000.0 - DESCENT,
                first + 3
            ),
        ];
        for (k, text) in texts.iter().enumerate() {
            update.raw(out, first + k as u32, 0, text.as_bytes());
        }
        let font = font_file();
        let mut about = Dict::default();
        about.set("Length1", Object::Integer(font.len() as i64));
        update.stream_at(out, first + 3, about, &zlib(&font));
        update.stream_at(out, first + 4, Dict::default(), &zlib(&characters()));
        // Every character has the same shape.
        let shapes: Vec<u8> = [0u8, 1].repeat(1 << 16);
        update.stream_at(out, first + 5, Dict::default(), &zlib(&shapes));
    }

    /// The list of the new objects, which is the end of the file.
    pub fn end(&self, update: &mut Update, out: &mut Vec<u8>) {
        if update.objects.is_empty() {
            return;
        }
        let base = self.document.base();
        let mut entries: Vec<(u32, Place)> = Vec::new();
        if self.document.list.is_none() {
            entries.extend(self.document.places());
        }
        for &(number, generation, at) in &update.objects {
            entries.push((number, Place::Offset(at - base, generation)));
        }
        let mut trailer = Dict::default();
        for key in ["Root", "Info", "ID"] {
            if let Some(value) = self.document.trailer.get(key) {
                trailer.set(key, value.clone());
            }
        }
        if let Some(list) = self.document.list {
            trailer.set("Prev", Object::Integer(list as i64));
        }
        let start = update.length - base;
        if self.document.has_stream_list {
            let number = update.next;
            entries.push((number, Place::Offset(start, 0)));
            let sections = sections(entries);
            let mut index = Vec::new();
            let mut rows = Vec::new();
            for section in &sections {
                index.push(Object::Integer(section[0].0 as i64));
                index.push(Object::Integer(section.len() as i64));
                for &(_, place) in section {
                    let (kind, a, b) = match place {
                        Place::Free => (0, 0, 0),
                        Place::Offset(at, generation) => (1, at as u64, generation),
                        Place::Packed(stream, index) => (2, stream as u64, index),
                    };
                    rows.push(kind);
                    rows.extend_from_slice(&a.to_be_bytes()[2..]);
                    rows.extend_from_slice(&b.to_be_bytes()[1..]);
                }
            }
            trailer.set("Type", Object::Name(b"XRef".to_vec()));
            trailer.set("Size", Object::Integer(number as i64 + 1));
            trailer.set("Index", Object::Array(index));
            trailer.set("W", Object::Array([1, 6, 3].map(Object::Integer).to_vec()));
            update.stream_at(out, number, trailer, &zlib(&rows));
        } else {
            out.extend_from_slice(b"xref\n");
            for section in sections(entries) {
                let head = format!("{} {}\n", section[0].0, section.len());
                out.extend_from_slice(head.as_bytes());
                for (_, place) in section {
                    let Place::Offset(at, generation) = place else { continue };
                    out.extend_from_slice(format!("{:010} {:05} n \n", at, generation).as_bytes());
                }
            }
            trailer.set("Size", Object::Integer(update.next as i64));
            out.extend_from_slice(b"trailer\n");
            trailer.write(out);
            out.push(b'\n');
        }
        out.extend_from_slice(format!("startxref\n{}\n%%EOF\n", start).as_bytes());
    }

    /// The page's content without its invisible text, or `None` if it has none, or if that can't
    /// be told.
    fn without_invisible(&self, page: &Page) -> Option<Vec<u8>> {
        let mut all = Vec::new();
        for content in self.contents(page) {
            let Object::Reference(number, _) = content else { return None };
            let (Object::Dict(dict), Some(start)) = self.document.object(number)? else {
                return None;
            };
            all.extend_from_slice(&self.document.unpacked(&dict, start)?);
            all.push(b'\n');
        }
        without_invisible(&all)
    }
}

/// Leaves out the operators that show invisible text.
fn without_invisible(content: &[u8]) -> Option<Vec<u8>> {
    // Most pages have none, and that shows quickly.
    find(content, b"Tr")?;
    let mut parser = Parser::new(content, 0);
    let mut out = Vec::new();
    let mut has_some = false;
    let (mut mode, mut modes) = (0, Vec::new());
    // Up to where the content is in `out`, and where the operands of the next operator start.
    let (mut done, mut start) = (0, 0);
    let mut last = None;
    loop {
        parser.skip_space();
        let Some(byte) = parser.peek() else { break };
        if let Some(object) = parser.object() {
            last = Some(object);
            continue;
        }
        let word = parser.word();
        if word.is_empty() {
            // A mark that has no place here.
            if byte == parser.peek().unwrap_or(0) {
                parser.at += 1;
            }
            continue;
        }
        match word {
            b"q" => modes.push(mode),
            b"Q" => mode = modes.pop().unwrap_or(mode),
            b"Tr" => {
                mode = match last {
                    Some(Object::Integer(mode)) => mode,
                    _ => mode,
                }
            }
            b"ID" => {
                // The bytes of an image, up to an "EI" that stands alone.
                let is_space = |at: usize| {
                    content.get(at).is_none_or(|byte| matches!(byte, 0 | 9 | 10 | 12 | 13 | 32))
                };
                while let Some(next) = find(&content[parser.at..], b"EI") {
                    let at = parser.at + next;
                    parser.at = at + 2;
                    if is_space(at - 1) && is_space(at + 2) {
                        break;
                    }
                }
            }
            b"Tj" | b"TJ" | b"'" | b"\"" if mode == 3 => {
                has_some = true;
                out.extend_from_slice(&content[done..start]);
                // These two go to the next line first.
                if matches!(word, b"'" | b"\"") {
                    out.extend_from_slice(b" T*");
                }
                done = parser.at;
            }
            _ => {}
        }
        last = None;
        start = parser.at;
    }
    out.extend_from_slice(&content[done..]);
    if has_some { Some(out) } else { None }
}

/// Runs of entries whose numbers follow each other. Of several with one number, the last counts.
fn sections(mut entries: Vec<(u32, Place)>) -> Vec<Vec<(u32, Place)>> {
    entries.sort_by_key(|entry| entry.0);
    let mut sections: Vec<Vec<(u32, Place)>> = Vec::new();
    for entry in entries {
        match sections.last_mut() {
            Some(section) if section[section.len() - 1].0 == entry.0 => {
                let last = section.len() - 1;
                section[last] = entry;
            }
            Some(section) if section[section.len() - 1].0 + 1 == entry.0 => section.push(entry),
            _ => sections.push(vec![entry]),
        }
    }
    sections
}

impl Update {
    fn raw(&mut self, out: &mut Vec<u8>, number: u32, generation: u32, body: &[u8]) {
        let before = out.len();
        self.objects.push((number, generation, self.length));
        out.extend_from_slice(format!("{} {} obj\n", number, generation).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
        self.length += out.len() - before;
    }

    fn object(&mut self, out: &mut Vec<u8>, number: u32, generation: u32, object: &Object) {
        let mut body = Vec::new();
        object.write(&mut body);
        self.raw(out, number, generation, &body);
    }

    /// A new object with a stream that is packed already.
    fn stream(&mut self, out: &mut Vec<u8>, about: Dict, data: &[u8]) -> Object {
        let number = self.next;
        self.next += 1;
        self.stream_at(out, number, about, data);
        Object::Reference(number, 0)
    }

    fn stream_at(&mut self, out: &mut Vec<u8>, number: u32, mut about: Dict, data: &[u8]) {
        about.set("Filter", Object::Name(b"FlateDecode".to_vec()));
        about.set("Length", Object::Integer(data.len() as i64));
        let mut body = Vec::new();
        about.write(&mut body);
        body.extend_from_slice(b"\nstream\n");
        body.extend_from_slice(data);
        body.extend_from_slice(b"\nendstream");
        self.raw(out, number, 0, &body);
    }
}

/// From a page's image to the PDF's own places, which count from the bottom left and don't know
/// that a page is shown turned.
struct Mapping {
    /// A point (x, y) goes to (a x + c y + e, b x + d y + f).
    by: [f64; 6],
}

impl Mapping {
    fn new(page: &Page, image: &PageText) -> Option<Mapping> {
        let [left, bottom, right, top] = page.shown;
        let (width, height) = (image.width as f64, image.height as f64);
        let (mut wide, mut high) = (right - left, top - bottom);
        if page.quarter_turns % 2 == 1 {
            (wide, high) = (high, wide);
        }
        if !(wide > 0.0 && high > 0.0) || image.width == 0 || image.height == 0 {
            return None;
        }
        // An image has whole pixels, so a narrow one may differ more.
        let (across, down) = (wide / width, high / height);
        let slack = LARGEST_DIFFERENCE + 1.5 / width.min(height);
        if (across / down - 1.0).abs() > slack {
            return None;
        }
        let by = match page.quarter_turns {
            0 => [across, 0.0, 0.0, -down, left, top],
            1 => [0.0, across, down, 0.0, left, bottom],
            2 => [-across, 0.0, 0.0, down, right, bottom],
            _ => [0.0, -across, -down, 0.0, right, top],
        };
        Some(Mapping { by })
    }

    /// The operators that show the lines, one after the other.
    fn content(&self, lines: &[Line]) -> Vec<u8> {
        let mut out = String::from("q BT 3 Tr\n");
        for line in lines {
            self.line(line, &mut out);
        }
        out.push_str("ET Q\n");
        out.into_bytes()
    }

    /// The words stand on one line, or each a little higher or lower than the one before if the
    /// line slopes. None is turned by the slope, since some programs then take it for several.
    fn line(&self, line: &Line, out: &mut String) {
        let [ux, uy] = line.direction.map(|v| v as f64);
        // The nearest of the four upright directions.
        let (dx, dy) = if ux.abs() >= uy.abs() { (ux.signum(), 0.0) } else { (0.0, uy.signum()) };
        // Where each word starts and ends along the line, and how far down its middle is.
        let mut words: Vec<(f64, f64, f64, &str)> = Vec::new();
        let mut height = 0.0;
        for word in line.words.iter().filter(|word| !word.text.is_empty()) {
            let [x0, y0, x1, y1] = word.bounds.map(|v| v as f64);
            let (x, y) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
            let (length, high) = sides(x1 - x0, y1 - y0, ux, uy);
            let (along, down) = (x * dx + y * dy, y * dx - x * dy);
            words.push((along - length / 2.0, along + length / 2.0, down, &word.text));
            height += high;
        }
        if words.is_empty() {
            return;
        }
        let count = words.len() as f64;
        height /= count;
        // Some viewers go by the space between words, and not by the character for it.
        for k in 1..words.len() {
            let end = words[k].0 - SMALLEST_SPACE * height;
            let before = &mut words[k - 1];
            before.1 = before.1.min(end).max((before.0 + before.1) / 2.0);
        }
        let is_level = (ux * dy - uy * dx).abs() < LEVEL;
        if is_level {
            let mean = words.iter().map(|word| word.2).sum::<f64>() / count;
            words.iter_mut().for_each(|word| word.2 = mean);
        }
        let [a, b, c, d, e, f] = self.by;
        let scale = (a * d - b * c).abs().sqrt();
        let size = short((height * scale).max(1.0), 1);
        out.push_str(&format!("/{} {} Tf\n", FONT, size));
        let size = size.parse::<f64>().unwrap_or(1.0);
        let mut at = words[0].0;
        for (k, &(start, end, down, text)) in words.iter().enumerate() {
            if k == 0 || !is_level {
                at = start;
                let base = down + (0.5 - DESCENT / 1000.0) * height;
                let (x, y) = (start * dx - base * dy, start * dy + base * dx);
                let (x, y) = (a * x + c * y + e, b * x + d * y + f);
                let (right, up) = ((a * dx + c * dy) / scale, (b * dx + d * dy) / scale);
                for value in [right, up, -up, right] {
                    out.push_str(&short(value, 0));
                    out.push(' ');
                }
                out.push_str(&format!("{} {} Tm\n", short(x, 2), short(y, 2)));
            }
            // All letters are as wide, so each word is stretched until it ends where it should,
            // and so is the space after it.
            let code = |char: char| u16::try_from(char as u32).unwrap_or(b'?' as u16);
            let codes: Vec<u16> = text.chars().map(code).collect();
            stretch(out, &codes, (end - at) * scale, size, &mut at, scale);
            if let Some(next) = words.get(k + 1) {
                stretch(out, &[32], (next.0 - at) * scale, size, &mut at, scale);
            }
        }
    }
}

/// Shows characters over a certain width, and moves `at` to where they end.
fn stretch(out: &mut String, codes: &[u16], width: f64, size: f64, at: &mut f64, scale: f64) {
    let usual = codes.len() as f64 * size * WIDTH / 1000.0;
    if usual <= 0.0 {
        return;
    }
    let percent = short((100.0 * width / usual).max(1.0).min(9999.0), 1);
    *at += percent.parse::<f64>().unwrap_or(100.0) / 100.0 * usual / scale;
    out.push_str(&percent);
    out.push_str(" Tz <");
    for code in codes {
        out.push_str(&format!("{:04X}", code));
    }
    out.push_str("> Tj\n");
}

/// The length and the height of a box along a line, from the size of the upright box around it.
fn sides(width: f64, height: f64, ux: f64, uy: f64) -> (f64, f64) {
    let (ux, uy) = (ux.abs(), uy.abs());
    let by = ux * ux - uy * uy;
    // At 45 degrees, the upright box doesn't tell.
    if by.abs() < 0.3 {
        return (width.max(1.0), height.max(1.0));
    }
    let length = (width * ux - height * uy) / by;
    let high = (height * ux - width * uy) / by;
    (length.max(1.0), high.max(1.0))
}

/// A number with at most so many digits after the point.
fn short(value: f64, digits: usize) -> String {
    let mut text = format!("{:.*}", digits, value);
    if text.contains('.') {
        text.truncate(text.trim_end_matches('0').trim_end_matches('.').len());
    }
    if text == "-0" { String::from("0") } else { text }
}

/// Says that each code of our font is the character with that number.
fn characters() -> Vec<u8> {
    let mut out = String::from(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n/CIDSystemInfo\n\
         << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n",
    );
    // At most 100 ranges may stand together, and in each the first byte is the same.
    let rows: Vec<usize> = (0..256).collect();
    for some in rows.chunks(100) {
        out.push_str(&format!("{} beginbfrange\n", some.len()));
        for row in some {
            out.push_str(&format!("<{:02X}00> <{:02X}FF> <{:02X}00>\n", row, row, row));
        }
        out.push_str("endbfrange\n");
    }
    out.push_str("endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n");
    out.into_bytes()
}

/// A TrueType font with an empty shape, and one for all characters. That is a line without any
/// width, so it can't be seen, but it has a size: PDFium leaves out turned text without one.
/// Viewers want a font to be there, even for text that nobody sees.
fn font_file() -> Vec<u8> {
    let ascent = 1000 - DESCENT as i32;
    let descent = -(DESCENT as i32);
    let wide = WIDTH as i32;
    let words = |values: &[i32]| -> Vec<u8> {
        values.iter().flat_map(|&value| (value as i16).to_be_bytes()).collect()
    };
    let mut style = words(&[4, wide, 400, 5, 0]);
    // Sizes and places of raised, lowered and struck letters, and the class.
    style.extend(words(&[500, 500, 0, 100, 500, 500, 0, 400, 50, 250, 0]));
    style.extend([0u8; 10 + 16]);
    style.extend(b"NTRA");
    style.extend(words(&[64, 32, 32, ascent, descent, 0, ascent, -descent, 1, 0, 0, 0]));
    style.extend(words(&[ascent, ascent, 0, 32, 1]));
    let mut map = words(&[0, 1, 3, 1, 0, 12]);
    // Segments: the space, and the end that every such table has.
    map.extend(words(&[4, 32, 0, 4, 4, 1, 0, 32, -1, 0, 32, -1, 1 - 32, 1, 0, 0]));
    let mut head = words(&[1, 0, 1, 0, 0, 0, 0x5F0F, 0x3CF5, 0b1011, 1000]);
    head.extend([0u8; 16]);
    head.extend(words(&[0, descent, wide, ascent, 0, 8, 2, 0, 0]));
    let mut across = words(&[1, 0, ascent, descent, 0, wide, 0, 0, wide, 1, 0, 0]);
    across.extend(words(&[0, 0, 0, 0, 0, 2]));
    let name: Vec<u8> = FONT.encode_utf16().flat_map(|code| code.to_be_bytes()).collect();
    let mut names = words(&[0, 4, 6 + 4 * 12]);
    for kind in [1, 2, 4, 6] {
        names.extend(words(&[3, 1, 0x409, kind, name.len() as i32, 0]));
    }
    names.extend(name);
    let mut post = words(&[3, 0, 0, 0, -100, 50, 0, 1]);
    post.extend([0u8; 16]);
    // One contour of two points, from the bottom left to the top right.
    let mut shape = words(&[1, 0, descent, wide, ascent, 1, 0]);
    shape.extend([1, 1]);
    shape.extend(words(&[0, wide, descent, ascent - descent]));
    let half = shape.len() as i32 / 2;
    let tables: [(&[u8; 4], Vec<u8>); 10] = [
        (b"OS/2", style),
        (b"cmap", map),
        (b"glyf", shape),
        (b"head", head),
        (b"hhea", across),
        (b"hmtx", words(&[wide, 0, wide, 0])),
        (b"loca", words(&[0, 0, half])),
        (b"maxp", words(&[1, 0, 2, 2, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0])),
        (b"name", names),
        (b"post", post),
    ];
    let sum = |bytes: &[u8]| {
        bytes.chunks(4).fold(0u32, |sum, part| {
            let mut word = [0u8; 4];
            word[..part.len()].copy_from_slice(part);
            sum.wrapping_add(u32::from_be_bytes(word))
        })
    };
    let count = tables.len();
    let mut out = vec![0, 1, 0, 0];
    out.extend(words(&[count as i32, 128, 3, count as i32 * 16 - 128]));
    let mut at = 12 + 16 * count;
    let mut head_at = 0;
    for (name, table) in &tables {
        if *name == b"head" {
            head_at = at;
        }
        out.extend_from_slice(&name[..]);
        for value in [sum(table), at as u32, table.len() as u32] {
            out.extend_from_slice(&value.to_be_bytes());
        }
        at += table.len().next_multiple_of(4);
    }
    for (_, table) in &tables {
        out.extend_from_slice(table);
        out.resize(out.len().next_multiple_of(4), 0);
    }
    let whole = 0xB1B0_AFBAu32.wrapping_sub(sum(&out));
    out[head_at + 8..head_at + 12].copy_from_slice(&whole.to_be_bytes());
    out
}
