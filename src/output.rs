// SPDX-License-Identifier: Apache-2.0

//! Writes what was read as plain text, JSON or hOCR, or into the PDF that it comes from.

use crate::hyphens::body_lines;
use crate::overlay::{Layer, Overlay, Update};
use crate::page::{Bounds, Kind, Line, PageText};

/// What becomes of the pages.
pub enum Output {
    Text(Format),
    /// The PDF itself, with the text of its pages.
    Pdf(Overlay),
}

/// What a worker makes of a page. It gets its place in the output once all pages before are there.
pub enum Part {
    Text(String),
    /// `None` if the page stays as it is.
    Layer(Option<Layer>),
}

/// What the end of the output has to know about what came before.
pub struct Progress(Update);

impl Output {
    pub fn start(&self) -> (&[u8], Progress) {
        match self {
            Output::Text(format) => (format.start().as_bytes(), Progress(Update::default())),
            Output::Pdf(overlay) => (overlay.original(), Progress(overlay.start())),
        }
    }

    /// The page that is at place `turn` in the output. It fails if it can't be written.
    pub fn page(&self, turn: usize, finished: &mut Finished) -> Part {
        let overlay = match self {
            Output::Text(format) => return Part::Text(format.page(turn, finished)),
            Output::Pdf(overlay) => overlay,
        };
        // A page with a sound text layer is searchable.
        let layer = match &finished.result {
            Ok((text, Source::Image)) => overlay.layer(finished.page, text),
            _ => Ok(None),
        };
        Part::Layer(layer.unwrap_or_else(|reason| {
            finished.result = Err(String::from(reason));
            None
        }))
    }

    /// Writes the next page.
    pub fn add(&self, progress: &mut Progress, part: Part, out: &mut Vec<u8>) {
        match (self, part) {
            (_, Part::Text(text)) => out.extend_from_slice(text.as_bytes()),
            (Output::Pdf(overlay), Part::Layer(Some(layer))) => {
                overlay.add(&mut progress.0, &layer, out)
            }
            _ => {}
        }
    }

    pub fn end(&self, progress: &mut Progress, out: &mut Vec<u8>) {
        match self {
            Output::Text(format) => out.extend_from_slice(format.end().as_bytes()),
            Output::Pdf(overlay) => overlay.end(&mut progress.0, out),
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
            _ => None,
        }
    }

    /// What comes before the first page.
    pub fn start(self) -> &'static str {
        match self {
            Format::Text | Format::BodyText => "",
            Format::Json => "{\"pages\":[",
            Format::Hocr => HOCR_START,
        }
    }

    /// What comes after the last page.
    pub fn end(self) -> &'static str {
        match self {
            Format::Text | Format::BodyText => "",
            Format::Json => "\n]}\n",
            Format::Hocr => " </body>\n</html>\n",
        }
    }

    /// The page that is at place `turn` in the output.
    pub fn page(self, turn: usize, finished: &Finished) -> String {
        let mut out = String::new();
        match self {
            Format::Text => text(&mut out, finished, all_lines),
            Format::BodyText => text(&mut out, finished, body_lines),
            Format::Json => {
                out.push_str(if turn == 0 { "\n" } else { ",\n" });
                json(&mut out, finished);
            }
            Format::Hocr => hocr(&mut out, finished),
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

fn json(out: &mut String, finished: &Finished) {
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
    out.push_str(&format!(",\"source\":\"{}\",\"lines\":[", source));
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
    out.push_str("]}");
}

fn place(out: &mut String, confidence: f32, b: Bounds) {
    out.push_str(&format!(",\"confidence\":{:.3}", confidence));
    out.push_str(&format!(",\"box\":[{},{},{},{}]", b[0], b[1], b[2], b[3]));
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
    out.push_str(&format!("  <div class='ocr_page' id='page_{}' title='", number));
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
