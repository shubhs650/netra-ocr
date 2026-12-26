// SPDX-License-Identifier: Apache-2.0

//! Writes a document as one HTML file. Each part says which page it comes from.

use crate::document::{BULLETS, Block, Document, Role, Run, Table, TableCell};

const START: &str = "<head>
<meta charset=\"utf-8\">
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<meta name=\"generator\" content=\"netra\">
";
const STYLE: &str = "<style>
body { max-width: 50em; margin: 2em auto; padding: 0 1em; font: 1em/1.5 Georgia, serif; }
h1, h2, h3, h4, h5, h6, table, .caption, .note { font-family: Arial, sans-serif; }
table { border-collapse: collapse; margin: 1em 0; font-size: 0.85em; }
th, td { border: 1px solid #bbb; padding: 0.25em 0.6em; text-align: left; vertical-align: top; }
th { background: #f2f2f2; }
ul, ol { padding-left: 1.5em; }
li { list-style: none; }
figure { margin: 1em 0; }
img { max-width: 100%; height: auto; }
ul > li.dot { list-style: disc; }
.caption { font-weight: bold; font-size: 0.9em; }
.note, .loose { font-size: 0.85em; color: #555; }
</style>
</head>
<body>
";

pub fn write(document: &Document) -> String {
    let mut out = String::from("<!DOCTYPE html>\n<html");
    if !document.language().is_empty() {
        out.push_str(&format!(" lang=\"{}\"", document.language()));
    }
    out.push_str(">\n");
    out.push_str(START);
    let title = document.blocks.iter().find(|block| block.role == Role::Heading);
    out.push_str("<title>");
    if let Some(title) = title {
        title.runs.iter().for_each(|run| escape(&mut out, &run.text));
    }
    out.push_str("</title>\n");
    out.push_str(STYLE);
    let mut lists = 0;
    for block in &document.blocks {
        let depth = if block.role == Role::Item { block.level + 1 } else { 0 };
        while lists > depth {
            out.push_str("</li>\n</ul>\n");
            lists -= 1;
        }
        if lists > 0 && lists == depth {
            out.push_str("</li>\n");
        }
        while lists < depth {
            out.push_str("<ul>\n");
            lists += 1;
            if lists < depth {
                out.push_str("<li>\n");
            }
        }
        self::block(&mut out, block);
    }
    while lists > 0 {
        out.push_str("</li>\n</ul>\n");
        lists -= 1;
    }
    out.push_str("</body>\n</html>\n");
    out
}

fn block(out: &mut String, block: &Block) {
    let page = block.page + 1;
    if let Some(table) = &block.table {
        out.push_str(&format!("<div data-page=\"{}\">\n", page));
        self::table(out, table);
        out.push_str("</div>\n");
        return;
    }
    if let Some(picture) = &block.picture {
        out.push_str(&format!(
            "<figure data-page=\"{}\"><img width=\"{:.0}\" alt=\"",
            page,
            picture.width * 96.0 / 72.0
        ));
        block.runs.iter().for_each(|run| escape(out, &run.text));
        out.push_str("\" src=\"data:image/jpeg;base64,");
        base64(out, &picture.file);
        out.push_str("\"></figure>\n");
        return;
    }
    let heading = ["h1", "h2", "h3", "h4", "h5", "h6"][block.level.clamp(1, 6) - 1];
    let (tag, class) = match block.role {
        Role::Heading => (heading, ""),
        Role::Item if is_bullet(&block.marker) => ("li", "dot"),
        Role::Item => ("li", ""),
        Role::Caption => ("p", "caption"),
        Role::Note => ("p", "note"),
        Role::Contents => ("p", "contents"),
        Role::Formula => ("p", "formula"),
        Role::Loose | Role::Picture => ("p", "loose"),
        Role::Text | Role::Table => ("p", ""),
    };
    out.push_str(&format!("<{}", tag));
    if !class.is_empty() {
        out.push_str(&format!(" class=\"{}\"", class));
    }
    out.push_str(&format!(" data-page=\"{}\">", page));
    if let Some(latex) = &block.latex {
        // As KaTeX and MathJax find formulas in a page.
        out.push_str("\\[");
        escape(out, latex);
        out.push_str(&format!("\\]</{}>\n", tag));
        return;
    }
    if !is_bullet(&block.marker) {
        escape(out, &block.marker);
        out.push(' ');
    }
    runs(out, &block.runs);
    // An item stays open, as it may have a list of its own.
    if block.role != Role::Item {
        out.push_str(&format!("</{}>\n", tag));
    }
}

const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Writes bytes as text, four letters for each three of them.
fn base64(out: &mut String, bytes: &[u8]) {
    for three in bytes.chunks(3) {
        let all =
            three.iter().fold(0, |all, &byte| all << 8 | byte as usize) << (8 * (3 - three.len()));
        for k in 0..4 {
            let digit = DIGITS[all >> (18 - 6 * k) & 63] as char;
            out.push(if k <= three.len() { digit } else { '=' });
        }
    }
}

fn is_bullet(marker: &str) -> bool {
    marker.is_empty() || BULLETS.contains(marker)
}

/// A table on its own, which Markdown may hold, too.
pub fn table(out: &mut String, table: &Table) {
    out.push_str("<table>\n");
    let mut cells = table.cells.iter().peekable();
    // Places that a cell from above or from the left covers.
    let mut taken = vec![vec![false; table.columns]; table.rows];
    for row in 0..table.rows {
        out.push_str("<tr>");
        for column in 0..table.columns {
            let is_here = |cell: &&TableCell| (cell.row, cell.column) == (row, column);
            if let Some(cell) = cells.next_if(is_here) {
                let tag = if cell.is_head { "th" } else { "td" };
                out.push_str(&format!("<{}", tag));
                if cell.rows > 1 {
                    out.push_str(&format!(" rowspan=\"{}\"", cell.rows));
                }
                if cell.columns > 1 {
                    out.push_str(&format!(" colspan=\"{}\"", cell.columns));
                }
                out.push('>');
                runs(out, &cell.runs);
                out.push_str(&format!("</{}>", tag));
                for row in taken.iter_mut().skip(row).take(cell.rows) {
                    row.iter_mut().skip(column).take(cell.columns).for_each(|is| *is = true);
                }
            } else if !taken[row][column] {
                out.push_str("<td></td>");
            }
        }
        out.push_str("</tr>\n");
    }
    out.push_str("</table>\n");
}

fn runs(out: &mut String, runs: &[Run]) {
    for run in runs {
        if run.is_math {
            // Spaces stay outside.
            let inner = run.text.trim();
            let start = run.text.len() - run.text.trim_start().len();
            out.push_str(&run.text[..start]);
            if !inner.is_empty() {
                out.push_str("\\(");
                escape(out, inner);
                out.push_str("\\)");
                out.push_str(&run.text[start + inner.len()..]);
            }
            continue;
        }
        // Spaces stay outside.
        let inner = run.text.trim_end();
        for (is, tag) in [(run.is_bold, "<b>"), (run.is_italic, "<i>")] {
            if is {
                out.push_str(tag);
            }
        }
        escape(out, inner);
        for (is, tag) in [(run.is_italic, "</i>"), (run.is_bold, "</b>")] {
            if is {
                out.push_str(tag);
            }
        }
        out.push_str(&run.text[inner.len()..]);
    }
}

/// Text as XML has it. Control characters aren't allowed there.
pub fn escape(out: &mut String, text: &str) {
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
}
