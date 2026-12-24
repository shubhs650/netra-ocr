// SPDX-License-Identifier: Apache-2.0

//! Writes the tables of a document as an Excel file, with a list of them on the first sheet and
//! each on a sheet of its own. Numbers become numbers that Excel can add up, and look as printed.

use crate::document::{Block, Document, Role, Table, TableCell};
use crate::html::escape;
use crate::zip::pack;

const XML: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n";
const MAIN: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const OFFICE: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const PACKAGE: &str = "http://schemas.openxmlformats.org/package/2006";
const TYPE: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml";

/// More files than this don't fit into the archive.
const MOST_TABLES: usize = 65_000;
/// What Excel can hold: characters in a cell, and digits of a number.
const LONGEST: usize = 32_767;
const DIGITS: usize = 15;
/// The least and the greatest width of a column, in characters.
const WIDTHS: (usize, usize) = (6, 60);
/// The number of the first format that isn't Excel's own.
const FIRST_FORMAT: usize = 164;
/// The styles of a cell. Those for the formats of numbers come after them.
const TEXT: usize = 1;
const HEAD: usize = 2;
const LINK: usize = 3;
const STYLES: usize = 4;

/// `None` if there is too much for one file.
pub fn write(document: &Document) -> Option<Vec<u8>> {
    let tables: Vec<Found> = found(&document.blocks).take(MOST_TABLES).collect();
    let mut formats = Vec::new();
    let mut files = vec![(String::from("xl/worksheets/sheet1.xml"), list(&tables))];
    for (i, found) in tables.iter().enumerate() {
        let name = format!("xl/worksheets/sheet{}.xml", i + 2);
        files.push((name, sheet(found, &mut formats)));
    }
    let count = files.len();
    files.push((String::from("xl/styles.xml"), styles(&formats)));
    files.push((String::from("xl/workbook.xml"), workbook(count)));
    files.push((String::from("xl/_rels/workbook.xml.rels"), links(count)));
    files.push((
        String::from("_rels/.rels"),
        format!(
            "{}<Relationships xmlns=\"{}/relationships\"><Relationship Id=\"rId1\" \
             Type=\"{}/officeDocument\" Target=\"xl/workbook.xml\"/></Relationships>",
            XML, PACKAGE, OFFICE
        ),
    ));
    files.push((String::from("[Content_Types].xml"), types(count)));
    // Programs look for the types first.
    files.reverse();
    let files: Vec<(&str, &[u8])> =
        files.iter().map(|(name, text)| (name.as_str(), text.as_bytes())).collect();
    pack(&files)
}

/// A table with what the list says of it.
struct Found<'a> {
    page: usize,
    title: String,
    block: &'a Block,
}

fn found(blocks: &[Block]) -> impl Iterator<Item = Found<'_>> {
    let is_table = |&(_, block): &(usize, &Block)| block.role == Role::Table;
    blocks.iter().enumerate().filter(is_table).map(|(i, block)| Found {
        page: block.page + 1,
        title: title(blocks, i),
        block,
    })
}

/// The caption before or after a table, or else the heading right before it.
fn title(blocks: &[Block], table: usize) -> String {
    let before = table.checked_sub(1).and_then(|i| blocks.get(i));
    let text = |block: &Block| text(block.runs.iter().map(|run| run.text.as_str()));
    for block in [before, blocks.get(table + 1)].into_iter().flatten() {
        let text = text(block);
        if block.role == Role::Caption && text.to_lowercase().starts_with("tab") {
            return text;
        }
    }
    before.filter(|block| block.role == Role::Heading).map(text).unwrap_or_default()
}

fn text<'a>(runs: impl Iterator<Item = &'a str>) -> String {
    let text: String = runs.flat_map(|run| run.chars()).take(LONGEST).collect();
    String::from(text.trim())
}

fn text_of(cell: &TableCell) -> String {
    text(cell.runs.iter().map(|run| run.text.as_str()))
}

/// The start of a sheet, whose first rows stay in place when the others move.
fn start(heads: usize) -> String {
    let mut out = format!(
        "{}<worksheet xmlns=\"{}\"><sheetViews><sheetView workbookViewId=\"0\">",
        XML, MAIN
    );
    if heads > 0 {
        out.push_str(&format!(
            "<pane ySplit=\"{}\" topLeftCell=\"A{}\" activePane=\"bottomLeft\" state=\"frozen\"/>",
            heads,
            heads + 1
        ));
    }
    out.push_str("</sheetView></sheetViews>");
    out
}

fn push_widths(out: &mut String, widths: &[usize]) {
    out.push_str("<cols>");
    for (i, &width) in widths.iter().enumerate() {
        let width = (width + 2).clamp(WIDTHS.0, WIDTHS.1);
        out.push_str(&format!(
            "<col min=\"{0}\" max=\"{0}\" width=\"{1}\" customWidth=\"1\"/>",
            i + 1,
            width
        ));
    }
    out.push_str("</cols>");
}

/// The name of a cell, such as AB12, for places from 0.
fn name(row: usize, column: usize) -> String {
    let (mut letters, mut rest) = (Vec::new(), column + 1);
    while rest > 0 {
        letters.push((b'A' + ((rest - 1) % 26) as u8) as char);
        rest = (rest - 1) / 26;
    }
    letters.reverse();
    let letters: String = letters.into_iter().collect();
    format!("{}{}", letters, row + 1)
}

fn push_text(out: &mut String, place: &str, style: usize, text: &str) {
    out.push_str(&format!(
        "<c r=\"{}\" s=\"{}\" t=\"inlineStr\"><is><t xml:space=\"preserve\">",
        place, style
    ));
    escape(out, text);
    out.push_str("</t></is></c>");
}

fn push_number(out: &mut String, place: &str, style: usize, value: &str) {
    out.push_str(&format!("<c r=\"{}\" s=\"{}\"><v>{}</v></c>", place, style, value));
}

/// The sheet that lists all tables.
fn list(tables: &[Found]) -> String {
    let mut out = start(1);
    let longest = tables.iter().map(|found| found.title.chars().count()).max().unwrap_or(0);
    push_widths(&mut out, &[10, 4, longest.max(10)]);
    out.push_str("<sheetData><row r=\"1\">");
    for (column, title) in ["Sheet", "Page", "Title"].into_iter().enumerate() {
        push_text(&mut out, &name(0, column), HEAD, title);
    }
    out.push_str("</row>");
    let mut links = String::new();
    for (i, found) in tables.iter().enumerate() {
        out.push_str(&format!("<row r=\"{}\">", i + 2));
        push_text(&mut out, &name(i + 1, 0), LINK, &format!("Table {}", i + 1));
        push_number(&mut out, &name(i + 1, 1), 0, &found.page.to_string());
        push_text(&mut out, &name(i + 1, 2), TEXT, &found.title);
        out.push_str("</row>");
        links.push_str(&format!(
            "<hyperlink ref=\"{}\" location=\"'Table {}'!A1\"/>",
            name(i + 1, 0),
            i + 1
        ));
    }
    out.push_str("</sheetData>");
    if !links.is_empty() {
        out.push_str(&format!("<hyperlinks>{}</hyperlinks>", links));
    }
    out.push_str("</worksheet>");
    out
}

fn sheet(found: &Found, formats: &mut Vec<String>) -> String {
    let Some(table) = &found.block.table else {
        // Its rows and columns weren't found, but no text gets lost.
        let mut out = start(0);
        push_widths(&mut out, &[WIDTHS.1]);
        out.push_str("<sheetData><row r=\"1\">");
        let text = text(found.block.runs.iter().map(|run| run.text.as_str()));
        push_text(&mut out, &name(0, 0), TEXT, &text);
        out.push_str("</row></sheetData></worksheet>");
        return out;
    };
    let is_head = |row: &usize| table.cells.iter().any(|cell| cell.row == *row && cell.is_head);
    let heads = (0..table.rows).take_while(is_head).count();
    let mut out = start(if heads < table.rows { heads } else { 0 });
    let mut widths = vec![0; table.columns];
    for cell in table.cells.iter().filter(|cell| cell.columns == 1) {
        if let Some(width) = widths.get_mut(cell.column) {
            *width = text_of(cell).chars().count().max(*width);
        }
    }
    push_widths(&mut out, &widths);
    out.push_str("<sheetData>");
    let (merged, is_free) = merges(table);
    let mut cells: Vec<&TableCell> = Vec::new();
    for (cell, &is_free) in table.cells.iter().zip(&is_free) {
        if is_free {
            cells.push(cell);
        }
    }
    cells.sort_by_key(|cell| (cell.row, cell.column));
    let mut row = None;
    for cell in cells {
        if row != Some(cell.row) {
            out.push_str(if row.is_some() { "</row>" } else { "" });
            out.push_str(&format!("<row r=\"{}\">", cell.row + 1));
            row = Some(cell.row);
        }
        let (place, text) = (name(cell.row, cell.column), text_of(cell));
        match number(&text) {
            _ if cell.is_head => push_text(&mut out, &place, HEAD, &text),
            Some((value, format)) => {
                let known = formats.iter().position(|own| *own == format);
                let at = known.unwrap_or(formats.len());
                if known.is_none() {
                    formats.push(format);
                }
                push_number(&mut out, &place, STYLES + at, &value);
            }
            None => push_text(&mut out, &place, TEXT, &text),
        }
    }
    out.push_str(if row.is_some() { "</row>" } else { "" });
    out.push_str("</sheetData>");
    if !merged.is_empty() {
        out.push_str(&format!("<mergeCells count=\"{}\">", merged.len()));
        for range in merged {
            out.push_str(&format!("<mergeCell ref=\"{}\"/>", range));
        }
        out.push_str("</mergeCells>");
    }
    out.push_str("</worksheet>");
    out
}

/// The ranges of the cells that cover several places, and which cells have a place of their own.
/// Excel calls a file damaged in which two cells cover the same place.
fn merges(table: &Table) -> (Vec<String>, Vec<bool>) {
    let (rows, columns) = (table.rows, table.columns);
    let mut taken = vec![false; rows * columns];
    let mut merged = Vec::new();
    let mut is_free = Vec::with_capacity(table.cells.len());
    for cell in &table.cells {
        let (down, across) = (cell.row + cell.rows.max(1), cell.column + cell.columns.max(1));
        let is_inside = down <= rows && across <= columns;
        let covered = |row: usize| row * columns + cell.column..row * columns + across;
        let fits = is_inside && (cell.row..down).all(|row| !taken[covered(row)].contains(&true));
        is_free.push(fits);
        if !fits {
            continue;
        }
        (cell.row..down).for_each(|row| taken[covered(row)].fill(true));
        if cell.rows > 1 || cell.columns > 1 {
            merged.push(format!("{}:{}", name(cell.row, cell.column), name(down - 1, across - 1)));
        }
    }
    (merged, is_free)
}

/// The value of a number as print has it, such as −1,234.50, $5 or 12%, and Excel's format that
/// shows it so again. What may be something else, such as 007, (3) or 1.2.3, stays text.
pub fn number(text: &str) -> Option<(String, String)> {
    let (sign, rest) = match text.strip_prefix(['-', '−', '–']) {
        Some(rest) => ("-", rest),
        None => ("", text),
    };
    let money = rest.chars().next().filter(|c| "$£€¥".contains(*c));
    let rest = money.map_or(rest, |c| rest[c.len_utf8()..].trim_start());
    let (rest, is_share) = match rest.strip_suffix('%') {
        Some(rest) => (rest.trim_end(), true),
        None => (rest, false),
    };
    let (whole, fraction) = rest.split_once('.').unwrap_or((rest, ""));
    let is_digits = |part: &str| part.bytes().all(|byte| byte.is_ascii_digit());
    let mut groups = whole.split(',');
    let first = groups.next().unwrap_or("");
    let has_groups = whole.contains(',');
    let is_whole = is_digits(first)
        && groups.all(|group| group.len() == 3 && is_digits(group))
        && (!has_groups || (1..=3).contains(&first.len()));
    let digits: String = whole.chars().filter(|&c| c != ',').collect();
    let is_number = is_whole
        && is_digits(fraction)
        && !(digits.is_empty() && fraction.is_empty())
        && !rest.ends_with('.')
        && !(digits.len() > 1 && digits.starts_with('0'))
        && digits.len() + fraction.len() <= DIGITS
        && !(money.is_some() && is_share);
    if !is_number {
        return None;
    }

    let mut format = String::new();
    if let Some(money) = money {
        format.push_str(&format!("\"{}\"", money));
    }
    format.push_str(match (has_groups, digits.is_empty()) {
        (true, _) => "#,##0",
        (_, true) => "",
        _ => "0",
    });
    if !fraction.is_empty() {
        format.push('.');
        format.push_str(&"0".repeat(fraction.len()));
    }
    // A percent sign in the format shows a hundred times the value.
    let (mut whole, mut fraction) = (digits, String::from(fraction));
    if is_share {
        format.push('%');
        whole.insert_str(0, "00");
        fraction.insert_str(0, &whole[whole.len() - 2..]);
        whole.truncate(whole.len() - 2);
    }
    let whole = whole.trim_start_matches('0');
    let fraction = fraction.trim_end_matches('0');
    let mut value = format!("{}{}", sign, if whole.is_empty() { "0" } else { whole });
    if !fraction.is_empty() {
        value.push('.');
        value.push_str(fraction);
    }
    Some((value, format))
}

fn styles(formats: &[String]) -> String {
    let mut out = format!("{}<styleSheet xmlns=\"{}\">", XML, MAIN);
    if !formats.is_empty() {
        out.push_str(&format!("<numFmts count=\"{}\">", formats.len()));
        for (i, format) in formats.iter().enumerate() {
            out.push_str(&format!("<numFmt numFmtId=\"{}\" formatCode=\"", FIRST_FORMAT + i));
            escape(&mut out, format);
            out.push_str("\"/>");
        }
        out.push_str("</numFmts>");
    }
    out.push_str(
        "<fonts count=\"3\"><font><sz val=\"11\"/><name val=\"Calibri\"/></font>\
         <font><b/><sz val=\"11\"/><name val=\"Calibri\"/></font>\
         <font><u/><sz val=\"11\"/><color rgb=\"FF0563C1\"/><name val=\"Calibri\"/></font></fonts>\
         <fills count=\"2\"><fill><patternFill patternType=\"none\"/></fill>\
         <fill><patternFill patternType=\"gray125\"/></fill></fills>\
         <borders count=\"2\"><border><left/><right/><top/><bottom/><diagonal/></border>\
         <border><left/><right/><top/><bottom style=\"thin\"/><diagonal/></border></borders>\
         <cellStyleXfs count=\"1\"><xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\"/>\
         </cellStyleXfs>",
    );
    out.push_str(&format!("<cellXfs count=\"{}\">", STYLES + formats.len()));
    let wraps = "applyAlignment=\"1\"><alignment vertical=\"top\" wrapText=\"1\"/></xf>";
    let style = |format: usize, font: usize, border: usize| {
        format!(
            "<xf numFmtId=\"{}\" fontId=\"{}\" fillId=\"0\" borderId=\"{}\" xfId=\"0\" ",
            format, font, border
        )
    };
    out.push_str(&format!("{}/>", style(0, 0, 0)));
    out.push_str(&format!("{}{}", style(0, 0, 0), wraps));
    out.push_str(&format!("{}applyFont=\"1\" applyBorder=\"1\" {}", style(0, 1, 1), wraps));
    out.push_str(&format!("{}applyFont=\"1\"/>", style(0, 2, 0)));
    for i in 0..formats.len() {
        let style = style(FIRST_FORMAT + i, 0, 0);
        out.push_str(&style);
        out.push_str(
            "applyNumberFormat=\"1\" applyAlignment=\"1\"><alignment vertical=\"top\"/></xf>",
        );
    }
    out.push_str(
        "</cellXfs><cellStyles count=\"1\"><cellStyle name=\"Normal\" xfId=\"0\" builtinId=\"0\"/>\
         </cellStyles></styleSheet>",
    );
    out
}

fn workbook(count: usize) -> String {
    let mut out = format!("{}<workbook xmlns=\"{}\" xmlns:r=\"{}\"><sheets>", XML, MAIN, OFFICE);
    for i in 1..=count {
        let name = if i == 1 { String::from("Tables") } else { format!("Table {}", i - 1) };
        out.push_str(&format!("<sheet name=\"{0}\" sheetId=\"{1}\" r:id=\"rId{1}\"/>", name, i));
    }
    out.push_str("</sheets></workbook>");
    out
}

fn links(count: usize) -> String {
    let mut out = format!("{}<Relationships xmlns=\"{}/relationships\">", XML, PACKAGE);
    for i in 1..=count {
        out.push_str(&format!(
            "<Relationship Id=\"rId{0}\" Type=\"{1}/worksheet\" Target=\"worksheets/sheet{0}.xml\"/>",
            i, OFFICE
        ));
    }
    out.push_str(&format!(
        "<Relationship Id=\"rId{}\" Type=\"{}/styles\" Target=\"styles.xml\"/></Relationships>",
        count + 1,
        OFFICE
    ));
    out
}

fn types(count: usize) -> String {
    let mut out = format!(
        "{}<Types xmlns=\"{}/content-types\"><Default Extension=\"rels\" \
         ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\
         <Default Extension=\"xml\" ContentType=\"application/xml\"/>\
         <Override PartName=\"/xl/workbook.xml\" ContentType=\"{2}.sheet.main+xml\"/>\
         <Override PartName=\"/xl/styles.xml\" ContentType=\"{2}.styles+xml\"/>",
        XML, PACKAGE, TYPE
    );
    for i in 1..=count {
        out.push_str(&format!(
            "<Override PartName=\"/xl/worksheets/sheet{}.xml\" ContentType=\"{}.worksheet+xml\"/>",
            i, TYPE
        ));
    }
    out.push_str("</Types>");
    out
}
