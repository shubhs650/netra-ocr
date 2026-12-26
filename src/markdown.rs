// SPDX-License-Identifier: Apache-2.0

//! Writes a document as Markdown, as CommonMark and GitHub read it.

use crate::document::{BULLETS, Block, Document, Role, Run, Table};
use crate::html;

pub fn write(document: &Document) -> String {
    let mut out = String::new();
    let mut last: Option<&Block> = None;
    for block in &document.blocks {
        let is_row = |role| matches!(role, Role::Item | Role::Contents);
        // Items of one list stand close together.
        let is_close = last.is_some_and(|last| last.role == block.role && is_row(block.role));
        if last.is_some() && !is_close {
            out.push('\n');
        }
        last = Some(block);
        match (&block.table, block.role) {
            (Some(table), _) if is_plain(table) => pipes(&mut out, table),
            (Some(table), _) => html::table(&mut out, table),
            (None, Role::Heading) => {
                out.push_str(&"#".repeat(block.level.clamp(1, 6)));
                out.push(' ');
                out.push_str(&text(&block.runs, false));
            }
            (None, Role::Item) => item(&mut out, block),
            (None, Role::Contents) => {
                out.push_str("- ");
                out.push_str(&text(&block.runs, false));
            }
            (None, Role::Formula) if block.latex.is_some() => {
                out.push_str("$$\n");
                out.push_str(block.latex.as_deref().unwrap_or(""));
                out.push_str("\n$$");
            }
            _ => out.push_str(&guard_start(text(&block.runs, false))),
        }
        if !out.ends_with('\n') {
            out.push('\n');
        }
    }
    out
}

fn item(out: &mut String, block: &Block) {
    for _ in 0..block.level {
        out.push_str("    ");
    }
    let marker = block.marker.as_str();
    let number = marker.trim_end_matches(['.', ')']);
    let is_number = !number.is_empty()
        && number.len() <= 9
        && marker.len() == number.len() + 1
        && number.bytes().all(|byte| byte.is_ascii_digit());
    let is_bullet = marker.is_empty() || BULLETS.contains(marker);
    if is_number {
        out.push_str(marker);
        out.push(' ');
    } else {
        out.push_str("- ");
        if !is_bullet {
            escape(out, marker, false);
            out.push(' ');
        }
    }
    out.push_str(&guard_start(text(&block.runs, false)));
}

/// Whether a table can be written with pipes: one row of heads at most, and no cell that covers
/// several places.
fn is_plain(table: &Table) -> bool {
    table.cells.iter().all(|cell| {
        cell.rows == 1 && cell.columns == 1 && (!cell.is_head || cell.row == 0 || cell.column == 0)
    })
}

fn pipes(out: &mut String, table: &Table) {
    let mut cells = vec![vec![String::new(); table.columns]; table.rows];
    for cell in &table.cells {
        if cell.row < table.rows && cell.column < table.columns {
            cells[cell.row][cell.column] = text(&cell.runs, true);
        }
    }
    for (i, row) in cells.iter().enumerate() {
        out.push_str("| ");
        out.push_str(&row.join(" | "));
        out.push_str(" |\n");
        if i == 0 {
            out.push_str(&"| --- ".repeat(table.columns));
            out.push_str("|\n");
        }
    }
}

fn text(runs: &[Run], is_cell: bool) -> String {
    let mut out = String::new();
    for run in runs {
        if run.is_math {
            // Spaces stay outside.
            let inner = run.text.trim();
            let start = run.text.len() - run.text.trim_start().len();
            out.push_str(&run.text[..start]);
            if !inner.is_empty() {
                out.push('$');
                out.push_str(inner);
                out.push('$');
                out.push_str(&run.text[start + inner.len()..]);
            }
            continue;
        }
        let sign = match (run.is_bold, run.is_italic) {
            (true, true) => "***",
            (true, false) => "**",
            (false, true) => "*",
            (false, false) => "",
        };
        // Signs of style only work right beside a word.
        let inner = run.text.trim();
        let start = run.text.len() - run.text.trim_start().len();
        out.push_str(&run.text[..start]);
        if !inner.is_empty() {
            out.push_str(sign);
            escape(&mut out, inner, is_cell);
            out.push_str(sign);
        }
        if !inner.is_empty() {
            out.push_str(&run.text[start + inner.len()..]);
        }
    }
    out
}

fn escape(out: &mut String, text: &str, is_cell: bool) {
    let mut chars = text.chars().peekable();
    let mut last = ' ';
    while let Some(c) = chars.next() {
        let next = chars.peek().copied().unwrap_or(' ');
        let is_special = match c {
            '\\' | '*' | '`' | '~' | '$' => true,
            // `[` alone is no link, and `\[` would start a formula for some readers. A `]` before
            // these would end the text of one.
            ']' => matches!(next, '(' | '[' | ':'),
            '<' => next.is_ascii_alphabetic() || matches!(next, '/' | '!' | '?'),
            '&' => next.is_ascii_alphabetic() || next == '#',
            // An underscore inside a word has no meaning.
            '_' => !(last.is_alphanumeric() && next.is_alphanumeric()),
            '|' => is_cell,
            _ => false,
        };
        if is_special {
            out.push('\\');
        }
        out.push(c);
        last = c;
    }
}

/// Keeps the start of a paragraph from being read as a heading, a list or a quotation.
fn guard_start(text: String) -> String {
    let digits = text.bytes().take_while(|byte| byte.is_ascii_digit()).count();
    let rest = &text[digits..];
    let at = if digits > 0 && (rest.starts_with(". ") || rest.starts_with(") ")) {
        digits
    } else if text.starts_with(['#', '>', '+', '-', '=']) {
        0
    } else {
        return text;
    };
    format!("{}\\{}", &text[..at], &text[at..])
}
