// SPDX-License-Identifier: Apache-2.0

//! How well a page was read, and the list of all pages that says which ones somebody should check.

use crate::page::PageText;

/// How often words with a confidence are right, with straight lines between. `train/fit_quality.py`
/// found this out. It hardly depends on how damaged the page is.
const RIGHT: [(f32, f32); 12] = [
    (0.0, 0.098),
    (0.5, 0.298),
    (0.7, 0.471),
    (0.8, 0.594),
    (0.9, 0.737),
    (0.95, 0.834),
    (0.98, 0.893),
    (0.99, 0.93),
    (0.995, 0.957),
    (0.998, 0.974),
    (0.9995, 0.987),
    (1.0, 0.996),
];

/// The share of a page's words that are most likely right, or `None` if it has no words.
pub fn quality(page: &PageText) -> Option<f32> {
    let (mut sum, mut count) = (0.0, 0);
    for word in page.lines.iter().flat_map(|line| &line.words) {
        sum += right(word.confidence);
        count += 1;
    }
    if count == 0 { None } else { Some(sum / count as f32) }
}

fn right(confidence: f32) -> f32 {
    let above = RIGHT.iter().position(|knot| confidence < knot.0).unwrap_or(RIGHT.len());
    if above == 0 || above == RIGHT.len() {
        return RIGHT[above.min(RIGHT.len() - 1)].1;
    }
    let ((x0, y0), (x1, y1)) = (RIGHT[above - 1], RIGHT[above]);
    y0 + (y1 - y0) * (confidence - x0) / (x1 - x0)
}

/// What the report says about one page.
#[derive(Clone, Debug)]
pub struct Sheet {
    /// Its place in the output, and in the document, from 0.
    pub turn: usize,
    pub page: usize,
    pub is_read: bool,
    pub words: usize,
    pub quality: Option<f32>,
    /// Why it failed, if it did.
    pub error: Option<String>,
}

pub const HEAD: &str = "file,page,source,words,quality,error\n";

/// The pages as rows of a table with commas, which spreadsheets open. `quality` is empty where the
/// text comes from the PDF.
pub fn report(file: &str, sheets: &mut [Sheet]) -> String {
    sheets.sort_by_key(|sheet| sheet.turn);
    let mut out = String::from(HEAD);
    for sheet in sheets.iter() {
        let source = match (&sheet.error, sheet.is_read) {
            (Some(_), _) => "",
            (None, true) => "ocr",
            (None, false) => "text layer",
        };
        let quality = sheet.quality.map_or(String::new(), |quality| format!("{:.3}", quality));
        let error = field(sheet.error.as_deref().unwrap_or(""));
        let numbers = format!("{},{},{},{}", sheet.page + 1, source, sheet.words, quality);
        out.push_str(&format!("{},{},{}\n", field(file), numbers, error));
    }
    out
}

/// The report on a document that can't be read.
pub fn refusal(file: &str, reason: &str) -> String {
    format!("{}{},,,,,{}\n", HEAD, field(file), field(reason))
}

fn field(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        return format!("\"{}\"", text.replace('"', "\"\""));
    }
    String::from(text)
}
