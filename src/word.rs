// SPDX-License-Identifier: Apache-2.0

//! Writes a document as a Word file, which is a ZIP archive of XML files.

use crate::document::{BULLETS, Block, Document, Image, Role, Run, Table, TableCell};
use crate::html::escape;
use crate::zip::pack;

const XML: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n";
const MAIN: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";

const TYPES: &str = "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\
<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\
<Default Extension=\"xml\" ContentType=\"application/xml\"/>\
<Default Extension=\"jpg\" ContentType=\"image/jpeg\"/>\
<Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/>\
<Override PartName=\"/word/styles.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml\"/>\
<Override PartName=\"/word/numbering.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml\"/>\
</Types>";
const PACKAGE: &str = "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\
<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"word/document.xml\"/>\
</Relationships>";
const LINKS: &str = "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\
<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles\" Target=\"styles.xml\"/>\
<Relationship Id=\"rId2\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering\" Target=\"numbering.xml\"/>";
const LINKS_END: &str = "</Relationships>";
const PICTURE_LINK: &str =
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image";
const DRAWING: &str = "http://schemas.openxmlformats.org/drawingml/2006";

/// In twentieths of a point, as all lengths here.
const INCH: usize = 1440;
/// How far each level of a list goes in, and the space for its marker.
const STEP: usize = 360;
/// The deepest level of a list that Word knows.
const DEEPEST: usize = 8;
/// Drawings have this many units in a twentieth of a point.
const DRAWN: usize = 635;
/// More files than this don't fit into the archive.
const MOST_PICTURES: usize = 65_000;
/// Half points for headings of level 1 to 6.
const SIZES: [usize; 6] = [36, 30, 26, 24, 22, 22];

/// `None` if the document is too large for a Word file.
pub fn write(document: &Document) -> Option<Vec<u8>> {
    let body = body(document);
    let (styles, bullets) = (styles(document.language()), bullets());
    let with_start = |text: &str| format!("{}{}", XML, text);
    let pictures: Vec<&Image> = pictures(document).collect();
    let mut links = with_start(LINKS);
    for number in 1..=pictures.len() {
        links.push_str(&format!(
            "<Relationship Id=\"picture{0}\" Type=\"{1}\" Target=\"media/picture{0}.jpg\"/>",
            number, PICTURE_LINK
        ));
    }
    links.push_str(LINKS_END);
    let names: Vec<String> =
        (1..=pictures.len()).map(|number| format!("word/media/picture{}.jpg", number)).collect();
    let (types, package) = (with_start(TYPES), with_start(PACKAGE));
    let mut files = vec![
        ("[Content_Types].xml", types.as_bytes()),
        ("_rels/.rels", package.as_bytes()),
        ("word/_rels/document.xml.rels", links.as_bytes()),
        ("word/document.xml", body.as_bytes()),
        ("word/styles.xml", styles.as_bytes()),
        ("word/numbering.xml", bullets.as_bytes()),
    ];
    files.extend(names.iter().zip(&pictures).map(|(name, image)| (name.as_str(), &image.file[..])));
    pack(&files)
}

fn pictures(document: &Document) -> impl Iterator<Item = &Image> {
    document.blocks.iter().filter_map(|block| block.picture.as_ref()).take(MOST_PICTURES)
}

fn body(document: &Document) -> String {
    let mut out = format!(
        "{}<w:document xmlns:w=\"{}\" xmlns:wp=\"{2}/wordprocessingDrawing\" \
         xmlns:a=\"{2}/main\" xmlns:pic=\"{2}/picture\" \
         xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\"><w:body>\n",
        XML, MAIN, DRAWING
    );
    let [width, height] = document.size.map(|points| (points * 20.0) as usize);
    let (width, height) = if width > 0 && height > 0 {
        // Word has no larger pages than this.
        (width.clamp(INCH, 22 * INCH), height.clamp(INCH, 22 * INCH))
    } else {
        (12240, 15840)
    };
    let margin = (width / 8).min(INCH);
    let mut count = 0;
    for block in &document.blocks {
        if let Some(image) = block.picture.as_ref().filter(|_| count < MOST_PICTURES) {
            count += 1;
            // Pages have borders of their own, so a picture may be wider than the text here.
            let tallest = height.saturating_sub(3 * margin).max(margin);
            picture(&mut out, block, image, count, [width - 2 * margin, tallest]);
            continue;
        }
        match &block.table {
            Some(table) => {
                self::table(&mut out, table, width - 2 * margin);
                // Without a paragraph between them, two tables are one.
                out.push_str("<w:p><w:pPr><w:spacing w:after=\"0\"/></w:pPr></w:p>\n");
            }
            None => paragraph(&mut out, block),
        }
    }
    let turn = if width > height { " w:orient=\"landscape\"" } else { "" };
    out.push_str(&format!(
        "<w:sectPr><w:pgSz w:w=\"{}\" w:h=\"{}\"{}/><w:pgMar w:top=\"{}\" w:right=\"{}\" \
         w:bottom=\"{}\" w:left=\"{}\" w:header=\"360\" w:footer=\"360\" w:gutter=\"0\"/></w:sectPr>",
        width, height, turn, margin, margin, margin, margin
    ));
    out.push_str("</w:body></w:document>\n");
    out
}

/// A picture as a paragraph, not larger than the space, which is in twentieths of a point.
fn picture(out: &mut String, block: &Block, image: &Image, number: usize, space: [usize; 2]) {
    let (width, height) = (image.width.max(1.0) * 20.0, image.height.max(1.0) * 20.0);
    let shrink = (space[0] as f32 / width).min(space[1] as f32 / height).min(1.0);
    let sides = [width, height].map(|side| ((side * shrink) as usize).max(1) * DRAWN);
    let mut text = String::new();
    block.runs.iter().for_each(|run| escape(&mut text, &run.text));
    let size = format!("cx=\"{}\" cy=\"{}\"", sides[0], sides[1]);
    let name = format!("id=\"{0}\" name=\"Picture {0}\"", number);
    out.push_str(&format!(
        "<w:p><w:pPr><w:keepNext/></w:pPr><w:r><w:drawing><wp:inline distT=\"0\" distB=\"0\" \
         distL=\"0\" distR=\"0\"><wp:extent {}/><wp:docPr {} descr=\"{}\"/>",
        size, name, text
    ));
    out.push_str(&format!(
        "<a:graphic><a:graphicData uri=\"{}/picture\"><pic:pic><pic:nvPicPr><pic:cNvPr {}/>\
         <pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed=\"picture{}\"/><a:stretch>\
         <a:fillRect/></a:stretch></pic:blipFill>",
        DRAWING, name, number
    ));
    out.push_str(&format!(
        "<pic:spPr><a:xfrm><a:off x=\"0\" y=\"0\"/><a:ext {}/></a:xfrm><a:prstGeom prst=\"rect\">\
         <a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline>\
         </w:drawing></w:r></w:p>\n",
        size
    ));
}

fn paragraph(out: &mut String, block: &Block) {
    let style = match block.role {
        Role::Heading => format!("Heading{}", block.level.clamp(1, 6)),
        Role::Item => String::from("ListParagraph"),
        Role::Caption => String::from("Caption"),
        Role::Note | Role::Loose | Role::Picture => String::from("Note"),
        Role::Contents => String::from("TOC1"),
        Role::Text | Role::Formula | Role::Table => String::from("Normal"),
    };
    out.push_str(&format!("<w:p><w:pPr><w:pStyle w:val=\"{}\"/>", style));
    let has_number = !block.marker.is_empty() && !BULLETS.contains(block.marker.as_str());
    if block.role == Role::Item {
        let level = block.level.min(DEEPEST);
        if has_number {
            // The number stays as it is on the page, and doesn't become one that Word counts.
            let left = (level + 1) * STEP + STEP / 2;
            out.push_str(&format!("<w:tabs><w:tab w:val=\"left\" w:pos=\"{}\"/></w:tabs>", left));
            out.push_str(&format!(
                "<w:ind w:left=\"{}\" w:hanging=\"{}\"/>",
                left,
                STEP + STEP / 2
            ));
        } else {
            out.push_str(&format!(
                "<w:numPr><w:ilvl w:val=\"{}\"/><w:numId w:val=\"1\"/></w:numPr>",
                level
            ));
        }
    }
    out.push_str("</w:pPr>");
    if has_number {
        out.push_str("<w:r><w:t xml:space=\"preserve\">");
        escape(out, &block.marker);
        out.push_str("</w:t><w:tab/></w:r>");
    }
    runs(out, &block.runs, false);
    out.push_str("</w:p>\n");
}

fn runs(out: &mut String, runs: &[Run], is_head: bool) {
    for run in runs {
        out.push_str("<w:r>");
        if run.is_bold || run.is_italic || is_head {
            out.push_str("<w:rPr>");
            out.push_str(if run.is_bold || is_head { "<w:b/><w:bCs/>" } else { "" });
            out.push_str(if run.is_italic { "<w:i/><w:iCs/>" } else { "" });
            out.push_str("</w:rPr>");
        }
        out.push_str("<w:t xml:space=\"preserve\">");
        escape(out, &run.text);
        out.push_str("</w:t></w:r>");
    }
}

fn table(out: &mut String, table: &Table, width: usize) {
    if table.rows == 0 || table.columns == 0 {
        return;
    }
    out.push_str("<w:tbl><w:tblPr><w:tblStyle w:val=\"TableGrid\"/>");
    out.push_str("<w:tblW w:w=\"5000\" w:type=\"pct\"/></w:tblPr><w:tblGrid>");
    for _ in 0..table.columns {
        out.push_str(&format!("<w:gridCol w:w=\"{}\"/>", width / table.columns));
    }
    out.push_str("</w:tblGrid>\n");
    // The cell that covers each place.
    let mut covers: Vec<Vec<Option<usize>>> = vec![vec![None; table.columns]; table.rows];
    for (i, cell) in table.cells.iter().enumerate() {
        for row in covers.iter_mut().skip(cell.row).take(cell.rows) {
            for place in row.iter_mut().skip(cell.column).take(cell.columns) {
                *place = place.or(Some(i));
            }
        }
    }
    for (number, row) in covers.iter().enumerate() {
        out.push_str("<w:tr>");
        let mut cells = row.iter().flatten();
        if cells.clone().next().is_some()
            && cells.all(|&i| table.cells[i].is_head && table.cells[i].row == number)
        {
            out.push_str("<w:trPr><w:tblHeader/></w:trPr>");
        }
        let mut column = 0;
        while column < table.columns {
            let place = row[column];
            let mut count = 1;
            while place.is_some() && row.get(column + count) == Some(&place) {
                count += 1;
            }
            let cell = place.map(|i| &table.cells[i]);
            self::cell(out, cell, number, count);
            column += count;
        }
        out.push_str("</w:tr>\n");
    }
    out.push_str("</w:tbl>\n");
}

fn cell(out: &mut String, cell: Option<&TableCell>, row: usize, count: usize) {
    out.push_str("<w:tc><w:tcPr><w:tcW w:w=\"0\" w:type=\"auto\"/>");
    if count > 1 {
        out.push_str(&format!("<w:gridSpan w:val=\"{}\"/>", count));
    }
    let is_first = cell.is_none_or(|cell| cell.row == row);
    if cell.is_some_and(|cell| cell.rows > 1) {
        out.push_str(if is_first { "<w:vMerge w:val=\"restart\"/>" } else { "<w:vMerge/>" });
    }
    out.push_str("</w:tcPr><w:p><w:pPr><w:pStyle w:val=\"TableText\"/></w:pPr>");
    if let Some(cell) = cell.filter(|_| is_first) {
        runs(out, &cell.runs, cell.is_head);
    }
    out.push_str("</w:p></w:tc>");
}

/// How Word calls a language, which it needs to check the spelling.
fn word_name(language: &str) -> &'static str {
    match language {
        "ca" => "ca-ES",
        "cs" => "cs-CZ",
        "da" => "da-DK",
        "de" => "de-DE",
        "es" => "es-ES",
        "et" => "et-EE",
        "fi" => "fi-FI",
        "fr" => "fr-FR",
        "ga" => "ga-IE",
        "hr" => "hr-HR",
        "hu" => "hu-HU",
        "is" => "is-IS",
        "it" => "it-IT",
        "la" => "la-VA",
        "lt" => "lt-LT",
        "lv" => "lv-LV",
        "mt" => "mt-MT",
        "nl" => "nl-NL",
        "no" => "nb-NO",
        "pl" => "pl-PL",
        "pt" => "pt-PT",
        "ro" => "ro-RO",
        "sk" => "sk-SK",
        "sl" => "sl-SI",
        "sv" => "sv-SE",
        "tr" => "tr-TR",
        _ => "en-US",
    }
}

fn styles(language: &str) -> String {
    let mut out = format!("{}<w:styles xmlns:w=\"{}\">", XML, MAIN);
    out.push_str(
        "<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii=\"Calibri\" w:hAnsi=\"Calibri\" \
         w:cs=\"Nirmala UI\"/><w:sz w:val=\"22\"/><w:szCs w:val=\"22\"/>",
    );
    // Devanagari is one of Word's "complex scripts", which have a language, sizes and a font apart.
    let complex = match language {
        "hi" => " w:bidi=\"hi-IN\"",
        "mr" => " w:bidi=\"mr-IN\"",
        _ => "",
    };
    out.push_str(&format!("<w:lang w:val=\"{}\"{}/>", word_name(language), complex));
    out.push_str(
        "</w:rPr></w:rPrDefault>\
         <w:pPrDefault><w:pPr><w:spacing w:after=\"120\" w:line=\"264\" w:lineRule=\"auto\"/></w:pPr>\
         </w:pPrDefault></w:docDefaults>\n\
         <w:style w:type=\"paragraph\" w:default=\"1\" w:styleId=\"Normal\"><w:name w:val=\"Normal\"/></w:style>\n",
    );
    for (i, size) in SIZES.iter().enumerate() {
        out.push_str(&format!(
            "<w:style w:type=\"paragraph\" w:styleId=\"Heading{0}\"><w:name w:val=\"heading {0}\"/>\
             <w:basedOn w:val=\"Normal\"/><w:next w:val=\"Normal\"/><w:pPr><w:keepNext/>\
             <w:spacing w:before=\"240\" w:after=\"80\"/><w:outlineLvl w:val=\"{1}\"/></w:pPr>\
             <w:rPr><w:b/><w:bCs/><w:sz w:val=\"{2}\"/><w:szCs w:val=\"{2}\"/></w:rPr></w:style>\n",
            i + 1,
            i,
            size
        ));
    }
    let mut style = |id: &str, name: &str, paragraph: &str, run: &str| {
        out.push_str(&format!(
            "<w:style w:type=\"paragraph\" w:styleId=\"{}\"><w:name w:val=\"{}\"/>\
             <w:basedOn w:val=\"Normal\"/><w:pPr>{}</w:pPr><w:rPr>{}</w:rPr></w:style>\n",
            id, name, paragraph, run
        ));
    };
    style("ListParagraph", "List Paragraph", "<w:spacing w:after=\"40\"/>", "");
    style(
        "Caption",
        "caption",
        "<w:keepLines/>",
        "<w:b/><w:bCs/><w:sz w:val=\"19\"/><w:szCs w:val=\"19\"/>",
    );
    style(
        "Note",
        "Note",
        "",
        "<w:color w:val=\"555555\"/><w:sz w:val=\"18\"/><w:szCs w:val=\"18\"/>",
    );
    style("TOC1", "toc 1", "<w:spacing w:after=\"40\"/>", "");
    let narrow = "<w:spacing w:before=\"20\" w:after=\"20\" w:line=\"240\" w:lineRule=\"auto\"/>";
    style("TableText", "Table Text", narrow, "<w:sz w:val=\"18\"/><w:szCs w:val=\"18\"/>");
    out.push_str(
        "<w:style w:type=\"table\" w:styleId=\"TableGrid\"><w:name w:val=\"Table Grid\"/><w:tblPr><w:tblBorders>",
    );
    for side in ["top", "left", "bottom", "right", "insideH", "insideV"] {
        out.push_str(&format!(
            "<w:{} w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"BBBBBB\"/>",
            side
        ));
    }
    out.push_str(
        "</w:tblBorders><w:tblCellMar><w:left w:w=\"80\" w:type=\"dxa\"/>\
         <w:right w:w=\"80\" w:type=\"dxa\"/></w:tblCellMar></w:tblPr></w:style>\n</w:styles>\n",
    );
    out
}

/// One kind of list, with a bullet for each level.
fn bullets() -> String {
    let mut out =
        format!("{}<w:numbering xmlns:w=\"{}\"><w:abstractNum w:abstractNumId=\"0\">", XML, MAIN);
    out.push_str("<w:multiLevelType w:val=\"hybridMultilevel\"/>");
    for level in 0..=DEEPEST {
        out.push_str(&format!(
            "<w:lvl w:ilvl=\"{}\"><w:start w:val=\"1\"/><w:numFmt w:val=\"bullet\"/>\
             <w:lvlText w:val=\"{}\"/><w:lvlJc w:val=\"left\"/><w:pPr>\
             <w:ind w:left=\"{}\" w:hanging=\"{}\"/></w:pPr></w:lvl>",
            level,
            ["•", "◦", "▪"][level % 3],
            (level + 1) * STEP + STEP / 2,
            STEP
        ));
    }
    out.push_str("</w:abstractNum><w:num w:numId=\"1\"><w:abstractNumId w:val=\"0\"/></w:num></w:numbering>\n");
    out
}
