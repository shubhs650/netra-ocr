// SPDX-License-Identifier: Apache-2.0

//! Writes what was read as plain text, JSON or hOCR, as a document with headings and tables, or
//! into the PDF that it comes from.

use crate::document::{Block, Document, Part, Role, Run, blocks};
use crate::formula::Formulas;
use crate::hyphens::body_lines;
use crate::overlay::{Layer, Overlay, Update};
use crate::page::{Bounds, GreyPage, Kind, Line, PageText, join};
use crate::pictures::{add_pictures, bounds};
use crate::quality::quality;
use crate::structure::Structure;
use crate::{excel, html, markdown, word};

/// What becomes of the pages.
pub enum Output {
    /// Page by page. With the second part, JSON also has the headings, paragraphs and so on.
    Text(Format, Option<Structure>),
    /// One document from all pages, and its formulas if there is a reader for them.
    Document(DocumentFormat, Structure, Option<Formulas>),
    /// The PDF itself, with the text of its pages.
    Pdf(Overlay),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DocumentFormat {
    Markdown,
    Html,
    Word,
    /// Only the tables.
    Excel,
}

impl DocumentFormat {
    pub fn from_name(name: &str) -> Option<DocumentFormat> {
        match name {
            "markdown" | "md" => Some(DocumentFormat::Markdown),
            "html" => Some(DocumentFormat::Html),
            "word" | "docx" => Some(DocumentFormat::Word),
            "excel" | "xlsx" => Some(DocumentFormat::Excel),
            _ => None,
        }
    }

    /// The others have no place for the files.
    fn has_pictures(self) -> bool {
        matches!(self, DocumentFormat::Html | DocumentFormat::Word)
    }
}

/// What a worker makes of a page. It gets its place in the output once all pages before are there.
pub enum Made {
    Text(String),
    /// The page's width and height in points, its language, and what stands on it.
    Blocks([f32; 2], String, Vec<Block>),
    /// `None` if the page stays as it is.
    Layer(Option<Layer>),
}

/// What the end of the output has to know about what came before.
#[derive(Default)]
pub struct Progress {
    update: Update,
    document: Document,
}

impl Output {
    pub fn start(&self) -> (&[u8], Progress) {
        match self {
            Output::Text(format, _) => (format.start().as_bytes(), Progress::default()),
            Output::Document(..) => (&[], Progress::default()),
            Output::Pdf(overlay) => {
                (overlay.original(), Progress { update: overlay.start(), ..Progress::default() })
            }
        }
    }

    /// Whether `page` needs the pages' images.
    pub fn has_pictures(&self) -> bool {
        matches!(self, Output::Document(format, _, formulas) if format.has_pictures() || formulas.is_some())
    }

    /// The page that is at place `turn` in the output. It fails if it can't be written. Pictures
    /// come from its image.
    pub fn page(&self, turn: usize, finished: &mut Finished, image: Option<&GreyPage>) -> Made {
        let overlay = match self {
            Output::Text(format, structure) => {
                return Made::Text(format.page(turn, finished, structure.as_ref()));
            }
            Output::Document(format, structure, formulas) => {
                let Ok((page, _)) = &finished.result else {
                    return Made::Blocks([0.0; 2], String::new(), Vec::new());
                };
                let points = 72.0 / finished.dpi.max(1) as f32;
                let size = [page.width as f32 * points, page.height as f32 * points];
                let page = page.bare();
                let mut parts = structure.parts(page);
                if format.has_pictures() {
                    add_pictures(page, &mut parts);
                }
                if let (Some(formulas), Some(image)) = (formulas, image) {
                    let _ = formulas.add_latex(image, page, &mut parts);
                }
                let blocks = blocks(finished.page, page, finished.dpi, &parts, image);
                return Made::Blocks(size, page.language.clone(), blocks);
            }
            Output::Pdf(overlay) => overlay,
        };
        // A page with a sound text layer is searchable.
        let layer = match &finished.result {
            Ok((text, Source::Image)) => overlay.layer(finished.page, text),
            _ => Ok(None),
        };
        Made::Layer(layer.unwrap_or_else(|reason| {
            finished.result = Err(String::from(reason));
            None
        }))
    }

    /// Writes the next page.
    pub fn add(&self, progress: &mut Progress, made: Made, out: &mut Vec<u8>) {
        match (self, made) {
            (_, Made::Text(text)) => out.extend_from_slice(text.as_bytes()),
            (_, Made::Blocks(size, language, blocks)) => {
                progress.document.count_language(language);
                if progress.document.size == [0.0; 2] {
                    progress.document.size = size;
                }
                progress.document.add(blocks);
            }
            (Output::Pdf(overlay), Made::Layer(Some(layer))) => {
                overlay.add(&mut progress.update, &layer, out)
            }
            _ => {}
        }
    }

    pub fn end(&self, progress: &mut Progress, out: &mut Vec<u8>) {
        match self {
            Output::Text(format, _) => out.extend_from_slice(format.end().as_bytes()),
            Output::Document(format, ..) => {
                let document = &mut progress.document;
                document.finish();
                match format {
                    DocumentFormat::Markdown => out.extend(markdown::write(document).into_bytes()),
                    DocumentFormat::Html => out.extend(html::write(document).into_bytes()),
                    // Only a file of over 4 GB fails.
                    DocumentFormat::Word => out.extend(word::write(document).unwrap_or_default()),
                    DocumentFormat::Excel => out.extend(excel::write(document).unwrap_or_default()),
                }
            }
            Output::Pdf(overlay) => overlay.end(&mut progress.update, out),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Text,
    /// Text without running heads, footers and page numbers, and with words in one piece that a
    /// line's end splits.
    BodyText,
    Json,
    Hocr,
    /// What the rules for a page's structure go by, for `train/`.
    Look,
}

/// Where a page's text comes from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Source {
    Image,
    TextLayer,
}

/// A page that is ready to write, or the reason that it isn't there.
pub struct Finished {
    /// The page's place in the document, from 0.
    pub page: usize,
    pub dpi: usize,
    pub result: Result<(PageText, Source), String>,
}

impl Format {
    pub fn from_name(name: &str) -> Option<Format> {
        match name {
            "text" => Some(Format::Text),
            "body" => Some(Format::BodyText),
            "json" => Some(Format::Json),
            "hocr" => Some(Format::Hocr),
            "look" => Some(Format::Look),
            _ => None,
        }
    }

    /// What comes before the first page.
    pub fn start(self) -> &'static str {
        match self {
            Format::Text | Format::BodyText | Format::Look => "",
            Format::Json => "{\"pages\":[",
            Format::Hocr => HOCR_START,
        }
    }

    /// What comes after the last page.
    pub fn end(self) -> &'static str {
        match self {
            Format::Text | Format::BodyText | Format::Look => "",
            Format::Json => "\n]}\n",
            Format::Hocr => " </body>\n</html>\n",
        }
    }

    /// The page that is at place `turn` in the output.
    pub fn page(self, turn: usize, finished: &Finished, structure: Option<&Structure>) -> String {
        let mut out = String::new();
        match self {
            Format::Text => text(&mut out, finished, all_lines),
            Format::BodyText => text(&mut out, finished, body_lines),
            Format::Json => {
                out.push_str(if turn == 0 { "\n" } else { ",\n" });
                json(&mut out, finished, structure);
            }
            Format::Hocr => hocr(&mut out, finished),
            Format::Look => look(&mut out, finished),
        }
        out
    }
}

/// Lines, with an empty line between blocks and a form feed after the page. `lines` gives the
/// block and the text of each.
fn text(out: &mut String, finished: &Finished, lines: impl Fn(&[Line]) -> Vec<(usize, String)>) {
    if let Ok((page, _)) = &finished.result {
        let mut last = None;
        for (block, text) in lines(&page.lines) {
            if last.is_some_and(|last| last != block) {
                out.push('\n');
            }
            last = Some(block);
            out.push_str(&text);
            out.push('\n');
        }
    }
    out.push('\x0c');
}

fn all_lines(lines: &[Line]) -> Vec<(usize, String)> {
    lines.iter().map(|line| (line.block, line.text.clone())).collect()
}

fn json(out: &mut String, finished: &Finished, structure: Option<&Structure>) {
    out.push_str(&format!("{{\"page\":{}", finished.page + 1));
    let (page, source) = match &finished.result {
        Ok((page, source)) => (page, *source),
        Err(reason) => {
            out.push_str(",\"error\":");
            quote(out, reason);
            out.push('}');
            return;
        }
    };
    let source = if source == Source::Image { "ocr" } else { "text layer" };
    let (width, height, dpi) = (page.width, page.height, finished.dpi);
    out.push_str(&format!(",\"width\":{},\"height\":{},\"dpi\":{}", width, height, dpi));
    out.push_str(&format!(",\"source\":\"{}\"", source));
    if !page.language.is_empty() {
        out.push_str(&format!(",\"language\":\"{}\"", page.language));
    }
    if let Some(quality) = quality(page).filter(|_| source == "ocr") {
        out.push_str(&format!(",\"quality\":{:.3}", quality));
    }
    out.push_str(",\"lines\":[");
    for (i, line) in page.lines.iter().enumerate() {
        out.push_str(if i == 0 { "\n {\"text\":" } else { ",\n {\"text\":" });
        quote(out, &line.text);
        place(out, line.confidence, line.bounds);
        let kind = match line.kind {
            Kind::Body => "body",
            Kind::Header => "header",
            Kind::Footer => "footer",
            Kind::PageNumber => "page number",
        };
        out.push_str(&format!(",\"block\":{},\"kind\":\"{}\"", line.block, kind));
        out.push_str(",\"words\":[");
        for (j, word) in line.words.iter().enumerate() {
            out.push_str(if j == 0 { "{\"text\":" } else { ",{\"text\":" });
            quote(out, &word.text);
            place(out, word.confidence, word.bounds);
            out.push('}');
        }
        out.push_str("]}");
    }
    out.push(']');
    if let Some(structure) = structure {
        out.push_str(",\"blocks\":[");
        let page = page.bare();
        let mut parts = structure.parts(page);
        add_pictures(page, &mut parts);
        let blocks = blocks(0, page, dpi, &parts, None);
        for (i, (part, block)) in parts.iter().zip(&blocks).enumerate() {
            out.push_str(if i == 0 { "\n " } else { ",\n " });
            json_block(out, page, part, block);
        }
        out.push(']');
    }
    out.push('}');
}

fn json_block(out: &mut String, page: &PageText, part: &Part, block: &Block) {
    out.push_str(&format!("{{\"role\":\"{}\"", block.role.name()));
    let boxes = part.lines.iter().map(|&i| page.lines[i].bounds);
    let lines = boxes.reduce(join).unwrap_or_default();
    let whole = part.area.map_or(lines, |area| bounds(page, area));
    out.push_str(&format!(",\"box\":{:?},\"lines\":{:?}", whole, part.lines));
    if block.role == Role::Item && !block.marker.is_empty() {
        out.push_str(",\"marker\":");
        quote(out, &block.marker);
    }
    let text = |out: &mut String, runs: &[Run]| {
        out.push_str(",\"text\":");
        quote(out, &runs.iter().map(|run| run.text.as_str()).collect::<String>());
    };
    if let Some(table) = &block.table {
        out.push_str(&format!(",\"rows\":{},\"columns\":{}", table.rows, table.columns));
        out.push_str(",\"cells\":[");
        for (i, cell) in table.cells.iter().enumerate() {
            out.push_str(if i == 0 { "{" } else { ",{" });
            out.push_str(&format!("\"row\":{},\"column\":{}", cell.row, cell.column));
            if cell.rows > 1 {
                out.push_str(&format!(",\"rows\":{}", cell.rows));
            }
            if cell.columns > 1 {
                out.push_str(&format!(",\"columns\":{}", cell.columns));
            }
            if cell.is_head {
                out.push_str(",\"head\":true");
            }
            text(out, &cell.runs);
            out.push('}');
        }
        out.push(']');
    } else {
        text(out, &block.runs);
    }
    out.push('}');
}

fn place(out: &mut String, confidence: f32, b: Bounds) {
    out.push_str(&format!(",\"confidence\":{:.3}", confidence));
    out.push_str(&format!(",\"box\":[{},{},{},{}]", b[0], b[1], b[2], b[3]));
}

/// A page as one line of JSON.
fn look(out: &mut String, finished: &Finished) {
    let Ok((page, _)) = &finished.result else { return };
    let page = page.bare();
    out.push_str(&format!("{{\"page\":{},\"ends\":{:.1?}", finished.page, page.ends));
    out.push_str(&format!(",\"size\":[{},{}],\"rules\":[", page.width, page.height));
    for (i, rule) in page.rules.iter().enumerate() {
        let comma = if i == 0 { "" } else { "," };
        let places = [rule.from, rule.to, rule.at];
        out.push_str(&format!("{}[{},{:.1?}]", comma, rule.is_level as u8, places));
    }
    let tiles = &page.tiles;
    out.push_str(&format!("],\"tiles\":[{:.1},{:.1},{},\"", tiles.left, tiles.top, tiles.across));
    out.extend(
        tiles.levels.iter().map(|&level| b"0123456789abcdef"[level.min(15) as usize] as char),
    );
    out.push_str("\"],\"lines\":[");
    for (i, line) in page.lines.iter().enumerate() {
        out.push_str(if i == 0 { "{\"text\":" } else { ",{\"text\":" });
        quote(out, &line.text);
        let place = [line.place.x0, line.place.x1, line.place.y, line.place.height];
        out.push_str(&format!(",\"place\":{:.2?},\"box\":{:?}", place, line.bounds));
        out.push_str(&format!(
            ",\"block\":{},\"kind\":{},\"words\":[",
            line.block, line.kind as u8
        ));
        for (j, word) in line.words.iter().enumerate() {
            let comma = if j == 0 { "" } else { "," };
            let (extent, style) = (word.extent, word.style);
            out.push_str(&format!("{}[{:.1},{:.1}", comma, extent.0, extent.1));
            out.push_str(&format!(",{:.3},{:.3}", style.weight, style.slant));
            out.push_str(&format!(",{:.3}]", word.confidence));
        }
        out.push_str("]}");
    }
    out.push_str("]}\n");
}

/// A JSON string.
fn quote(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

const HOCR_START: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<!DOCTYPE html PUBLIC \"-//W3C//DTD XHTML 1.0 Transitional//EN\" \
\"http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd\">
<html xmlns=\"http://www.w3.org/1999/xhtml\">
 <head>
  <title></title>
  <meta http-equiv=\"Content-Type\" content=\"text/html;charset=utf-8\"/>
  <meta name=\"ocr-system\" content=\"netra\"/>
  <meta name=\"ocr-capabilities\" content=\"ocr_page ocr_par ocr_line ocr_header ocr_footer ocr_pageno ocrx_word\"/>
 </head>
 <body>
";

fn hocr(out: &mut String, finished: &Finished) {
    let number = finished.page + 1;
    let page = match &finished.result {
        Ok((page, _)) => page,
        Err(reason) => {
            out.push_str(&format!("  <div class='ocr_page' id='page_{}'><!-- ", number));
            // Two hyphens would end the comment.
            markup(out, &reason.replace("-", " "));
            out.push_str(" --></div>\n");
            return;
        }
    };
    let whole = [0, 0, page.width as i32, page.height as i32];
    out.push_str(&format!("  <div class='ocr_page' id='page_{}'", number));
    if !page.language.is_empty() {
        out.push_str(&format!(" lang='{}'", page.language));
    }
    out.push_str(" title='");
    out.push_str(&format!("{}; ppageno {}; ", bbox(whole), finished.page));
    out.push_str(&format!("scan_res {} {}'>\n", finished.dpi, finished.dpi));
    let mut word_number = 0;
    let mut i = 0;
    let mut paragraph = 0;
    while i < page.lines.len() {
        let block = page.lines[i].block;
        let mut end = i;
        let mut bounds = page.lines[i].bounds;
        while end < page.lines.len() && page.lines[end].block == block {
            bounds = crate::page::join(bounds, page.lines[end].bounds);
            end += 1;
        }
        paragraph += 1;
        out.push_str(&format!("   <p class='ocr_par' id='par_{}_{}'", number, paragraph));
        out.push_str(&format!(" title='{}'>\n", bbox(bounds)));
        for (offset, line) in page.lines[i..end].iter().enumerate() {
            let id = i + offset + 1;
            let class = match line.kind {
                Kind::Body => "ocr_line",
                Kind::Header => "ocr_header",
                Kind::Footer => "ocr_footer",
                Kind::PageNumber => "ocr_pageno",
            };
            out.push_str(&format!("    <span class='{}' id='line_{}_{}'", class, number, id));
            out.push_str(&format!(" title='{}'>", bbox(line.bounds)));
            for (j, word) in line.words.iter().enumerate() {
                word_number += 1;
                if j > 0 {
                    out.push(' ');
                }
                let percent = (word.confidence * 100.0) as i32;
                out.push_str(&format!("<span class='ocrx_word' id='word_{}_", number));
                out.push_str(&format!("{}' title='{}; ", word_number, bbox(word.bounds)));
                out.push_str(&format!("x_wconf {}'>", percent));
                markup(out, &word.text);
                out.push_str("</span>");
            }
            out.push_str("</span>\n");
        }
        out.push_str("   </p>\n");
        i = end;
    }
    out.push_str("  </div>\n");
}

fn bbox(b: Bounds) -> String {
    format!("bbox {} {} {} {}", b[0], b[1], b[2], b[3])
}

/// Text in XML, which has no way to write some characters.
fn markup(out: &mut String, text: &str) {
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\u{FFFE}' | '\u{FFFF}' => out.push(' '),
            c if (c as u32) < 0x20 && c != '\t' && c != '\n' => out.push(' '),
            c => out.push(c),
        }
    }
}
