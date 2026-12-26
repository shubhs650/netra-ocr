// SPDX-License-Identifier: Apache-2.0

//! Writes a small document in each format, and compares it with what it should be.
//!
//!     documents FOLDER     also puts the files there, for other programs to open

use netra::cut::Frame;
use netra::document::{Block, Cell, Document, Grid, Math, Part, Role, Run, blocks};
use netra::hyphens::mark_joints;
use netra::jpeg::Decoder;
use netra::look::Style;
use netra::margin::without_line_numbers;
use netra::order::Box;
use netra::page::{GreyPage, Kind, Line, PageText, Word};
use netra::{excel, html, markdown, word};

/// A line of a page at 200 dpi. Words in capitals after a "!" are bold, and those after "/" italic.
fn line(text: &str, x: i32, y: i32, height: i32) -> Line {
    let mut line = Line { bounds: [x, y, x, y + height], direction: [1.0, 0.0], ..Line::default() };
    let mut at = x;
    for word in text.split(' ') {
        let (is_bold, is_italic) = (word.starts_with('!'), word.starts_with('/'));
        let text = word.trim_start_matches(['!', '/']);
        let end = at + text.chars().count() as i32 * height / 2;
        let style = Style {
            weight: if is_bold { 4.5 } else { 3.0 },
            slant: if is_italic { 0.2 } else { -0.2 },
        };
        let extent = (at as f64, end as f64);
        let bounds = [at, y, end, y + height];
        line.words.push(Word { text: text.into(), confidence: 0.9, bounds, extent, style });
        line.bounds[2] = end;
        at = end + height / 3;
    }
    let texts: Vec<&str> = line.words.iter().map(|word| word.text.as_str()).collect();
    line.text = texts.join(" ");
    let y = (y + height / 2) as f64;
    line.place = Box { x0: x as f64, x1: at as f64, y, height: height as f64 };
    line
}

fn page(number: usize, parts: Vec<(Role, Vec<Line>, Option<Grid>)>) -> Vec<Block> {
    let mut page = PageText { width: 1654, height: 2339, ..PageText::default() };
    let mut found = Vec::new();
    for (role, lines, grid) in parts {
        let first = page.lines.len();
        page.lines.extend(lines);
        let area = (role == Role::Picture).then_some([100.0, 720.0, 300.0, 820.0]);
        found.push(Part {
            role,
            lines: (first..page.lines.len()).collect(),
            grid,
            area,
            ..Part::default()
        });
    }
    let boxes: Vec<Box> = page.lines.iter().map(|line| line.place).collect();
    mark_joints(&mut page.lines, &boxes, None, "");
    page.view = Frame { ox: 0.0, oy: 0.0, ux: 1.0, uy: 0.0 };
    blocks(number, &page, 200, &found, Some(&image()))
}

/// A page's image that gets lighter from left to right, with a red left half.
fn image() -> GreyPage {
    let (width, height) = (1654, 2339);
    let (w, h) = (width / 2, (height + 1) / 2);
    let color = |i: usize| if i % w < w / 2 { [40, 40, 220] } else { [128; 3] };
    GreyPage {
        width,
        height,
        stride: width,
        dpi: 200,
        pixels: (0..width * height).map(|i| (i % width / 8) as u8).collect(),
        colors: (0..w * h).flat_map(color).collect(),
        ..GreyPage::default()
    }
}

fn cell(row: usize, column: usize, columns: usize, line: usize, words: (usize, usize)) -> Cell {
    let words = vec![(line, words.0, words.1)];
    Cell { row, column, rows: 1, columns, is_head: row == 0, words }
}

fn document() -> Document {
    let plain = Grid {
        rows: 2,
        columns: 2,
        // The table's lines are the eleventh and twelfth of the page.
        cells: vec![
            cell(0, 0, 1, 10, (0, 1)),
            cell(0, 1, 1, 10, (1, 2)),
            cell(1, 0, 1, 11, (0, 1)),
            cell(1, 1, 1, 11, (1, 3)),
        ],
    };
    let wide = Grid {
        rows: 3,
        columns: 3,
        cells: vec![
            cell(0, 1, 2, 3, (0, 2)),
            cell(1, 0, 1, 4, (0, 1)),
            cell(1, 2, 1, 4, (1, 2)),
            cell(2, 1, 1, 5, (0, 3)),
        ],
    };
    let mut document = Document { size: [595.0, 842.0], ..Document::default() };
    document.add(page(
        0,
        vec![
            (Role::Heading, vec![line("!A !Report !on !Steam", 400, 100, 60)], None),
            (Role::Heading, vec![line("!1. !Purpose & !Scope", 100, 200, 40)], None),
            (
                Role::Text,
                vec![
                    line(
                        "The /boiler /feed pump runs at 5 * 10 bar <max> and [no] more repre-",
                        100,
                        300,
                        30,
                    ),
                    line("sentatives say. It !never !stops snake_case or _this_", 100, 340, 30),
                ],
                None,
            ),
            (Role::Note, vec![line("---------------.------", 100, 370, 20)], None),
            (Role::Item, vec![line("• First of all", 100, 400, 30)], None),
            (Role::Item, vec![line("◦ Deeper down", 160, 440, 30)], None),
            (Role::Item, vec![line("• Second", 100, 480, 30)], None),
            (Role::Item, vec![line("(a) With a letter", 100, 520, 30)], None),
            (Role::Caption, vec![line("Table 1. Pressures", 100, 600, 28)], None),
            (
                Role::Table,
                vec![line("Part Limit", 100, 660, 30), line("Drum 12|3 bar", 100, 700, 30)],
                Some(plain),
            ),
            (Role::Text, vec![line("1. January was cold, and the", 100, 800, 30)], None),
        ],
    ));
    document.add(page(
        1,
        vec![
            (Role::Caption, vec![line("Figure 1. A drum", 100, 100, 28)], None),
            (Role::Text, vec![line("pipes froze.", 100, 200, 30)], None),
            (Role::Heading, vec![line("!1.1 !Details", 100, 300, 34)], None),
            (
                Role::Table,
                vec![
                    line("Both sides", 300, 400, 30),
                    line("Left...... Right", 100, 440, 30),
                    line("Middle Co. ........", 300, 480, 30),
                ],
                Some(wide),
            ),
            (Role::Contents, vec![line("Pumps......... 12", 100, 580, 30)], None),
            (Role::Item, vec![line("7. Seventh", 100, 600, 30)], None),
            (Role::Item, vec![line("8. Eighth", 100, 640, 30)], None),
            (Role::Text, vec![line("The valve, which is", 100, 660, 30)], None),
            (Role::Caption, vec![line("Figure 2. A valve", 100, 680, 28)], None),
            (Role::Text, vec![line("(as shown) new, holds.", 100, 690, 30)], None),
            (Role::Note, vec![line("# Not a heading", 100, 700, 24)], None),
            (Role::Picture, vec![line("Inlet <A>", 120, 740, 24)], None),
        ],
    ));
    document.finish();
    document
}

const MARKDOWN: &str = r"# A Report on Steam

## 1. Purpose & Scope

The *boiler feed* pump runs at 5 \* 10 bar \<max> and [no] more representatives say. It **never stops** snake_case or \_this\_

- First of all
    - Deeper down
- Second
- (a) With a letter

Table 1. Pressures

| Part | Limit |
| --- | --- |
| Drum | 12\|3 bar |

1\. January was cold, and the pipes froze.

Figure 1. A drum

### 1.1 Details

<table>
<tr><td></td><th colspan=;2;>Both sides</th></tr>
<tr><td>Left</td><td></td><td>Right</td></tr>
<tr><td></td><td>Middle Co.</td><td></td></tr>
</table>

- Pumps .... 12

7. Seventh
8. Eighth

The valve, which is (as shown) new, holds.

Figure 2. A valve

\# Not a heading

Inlet \<A>
";

/// The page with a number before each of the lines. Every fourth number is a line of its own.
fn numbered(texts: &[&str]) -> PageText {
    let mut page = PageText { width: 1654, height: 2339, ..PageText::default() };
    for (i, text) in texts.iter().enumerate() {
        let (number, y) = (format!("{}", i + 1), 200 + 60 * i as i32);
        let left = 200 - 15 * number.len() as i32;
        if i % 4 == 3 {
            page.lines.push(line(&number, left, y, 30));
            page.lines.push(line(text, 240, y, 30));
        } else {
            page.lines.push(line(&format!("{} {}", number, text), left, y, 30));
        }
    }
    page
}

/// Numbers in print, with their value and Excel's format for them. Without these they stay text.
const NUMBERS: [(&str, &str, &str); 16] = [
    ("2015", "2015", "0"),
    ("−1,234.50", "-1234.5", "#,##0.00"),
    ("$ 12,050,000", "12050000", "\"$\"#,##0"),
    ("-€0.5", "-0.5", "\"€\"0.0"),
    (".05", "0.05", ".00"),
    ("0.00", "0", "0.00"),
    ("12.5%", "0.125", "0.0%"),
    ("5 %", "0.05", "0%"),
    ("100%", "1", "0%"),
    ("007", "", ""),
    ("1,23", "", ""),
    ("1.2.3", "", ""),
    ("(3)", "", ""),
    ("5.", "", ""),
    ("-", "", ""),
    ("1234567890123456", "", ""),
];

fn check_numbers() {
    for (text, value, format) in NUMBERS {
        let (own_value, own_format) = excel::number(text).unwrap_or_default();
        assert!(own_value == value && own_format == format, "{}: {}", text, own_value);
    }
}

/// A title at the top of three pages is a running head.
fn check_running_titles() {
    let mut document = Document::default();
    for (i, title) in ["One day at sea", "On sea and land", "ON SEA AND LAND 7", "On sea, and land"]
        .into_iter()
        .enumerate()
    {
        let mut head = line(title, 100, 100, 60);
        head.kind = Kind::Header;
        let text = line("Some text.", 100, 300, 30);
        let parts = vec![(Role::Heading, vec![head], None), (Role::Text, vec![text], None)];
        document.add(page(i, parts));
    }
    assert!(document.blocks.len() == 8);
    document.finish();
    let titles = document.blocks.iter().filter(|block| block.role == Role::Heading);
    let titles: Vec<&str> = titles.map(|block| block.runs[0].text.as_str()).collect();
    assert!(titles == ["One day at sea", "On sea and land"], "{} titles are left", titles.len());
}

/// The dots between labels and numbers may look like a column of their own.
fn check_dotted_columns() {
    let lines = vec![
        line("Fiscal Year Number", 100, 100, 30),
        line("2015 ........ 307", 100, 140, 30),
        line("2021 ........ 689", 100, 180, 30),
        line("Total 996", 100, 220, 30),
        line("Estimates", 100, 260, 30),
    ];
    let cells = vec![
        cell(0, 0, 1, 0, (0, 1)),
        cell(0, 1, 1, 0, (1, 2)),
        cell(0, 2, 1, 0, (2, 3)),
        cell(1, 0, 1, 1, (0, 1)),
        cell(1, 1, 1, 1, (1, 2)),
        cell(1, 2, 1, 1, (2, 3)),
        cell(2, 0, 2, 2, (0, 2)),
        cell(2, 2, 1, 2, (2, 3)),
        cell(3, 0, 1, 3, (0, 1)),
        cell(3, 2, 1, 3, (1, 2)),
        cell(4, 1, 1, 4, (0, 1)),
    ];
    let grid = Grid { rows: 5, columns: 3, cells };
    let mut document = Document { size: [595.0, 842.0], ..Document::default() };
    document.add(page(0, vec![(Role::Table, lines, Some(grid))]));
    document.finish();
    let expected = "| Fiscal Year | Number |\n| --- | --- |\n| 2015 | 307 |\n| 2021 | 689 |\n| Total | 996 |\n| Estimates |  |";
    assert_eq!(markdown::write(&document).trim(), expected);
}

fn check_line_numbers() {
    let bill = [
        "SEC. 2. PROHIBITION.",
        "(a) A vehicle may not enter or",
        "otherwise be conveyed into the coun-",
        "try if 15 percent of the vehi-",
        "cle is owned by an entity. This is",
        "no limit for vehicles that are in-",
        "tended for tests. The Secretary may",
        "publish a list of such vehicles, and",
        "shall do so before the end of the",
        "year. No vehicle is on this list for",
        "more than 5 years.",
        "(b) This takes effect at once.",
    ];
    let page = numbered(&bill);
    let bare = without_line_numbers(&page, None).expect("the page has line numbers");
    assert!(bare.lines.len() == page.lines.len(), "no line gets another place");
    let body: Vec<&Line> = bare.lines.iter().filter(|line| line.kind == Kind::Body).collect();
    assert!(body.len() == bill.len(), "{} lines are left", body.len());
    for (line, text) in body.iter().zip(bill) {
        assert!(line.text == text, "'{}' is not '{}'", line.text, text);
        assert!(line.bounds[0] > 200 && line.place.x0 > 200.0, "the number is still in the box");
    }
    let joined = |line: &&&Line| line.joint.is_some_and(|joint| !joint.keeps_hyphen);
    assert!(body.iter().filter(joined).count() == 3, "words that a line's end splits");

    let names: Vec<String> = bill.iter().map(|text| format!("Name {}", text)).collect();
    let names: Vec<&str> = names.iter().map(|name| name.as_str()).collect();
    assert!(without_line_numbers(&numbered(&names), None).is_none(), "a numbered list");
    assert!(without_line_numbers(&numbered(&bill[..8]), None).is_none(), "a few numbers");
}

/// Formulas as LaTeX: inside a line, and alone. Dollars of the text are no formula.
fn check_formulas() {
    let run = |text: &str, is_math| Run { text: String::from(text), is_math, ..Run::default() };
    let block = |role, runs, latex: Option<&str>| {
        let mut block = Block::default();
        (block.role, block.runs, block.latex) = (role, runs, latex.map(String::from));
        block
    };
    let mut document = Document::default();
    let runs = vec![run("Energy ", false), run("E = mc^{2}", true), run(" costs $5 [1].", false)];
    document.blocks.push(block(Role::Text, runs, None));
    let runs = vec![run("a2 + b2 < c", false)];
    document.blocks.push(block(Role::Formula, runs, Some("a^{2} + b^{2} < c")));
    let text = markdown::write(&document);
    let expected = "Energy $E = mc^{2}$ costs \\$5 [1].\n\n$$\na^{2} + b^{2} < c\n$$\n";
    assert!(text == expected, "formulas in Markdown:\n{}", text);
    let page = html::write(&document);
    assert!(page.contains("Energy \\(E = mc^{2}\\) costs $5 [1]."), "a formula in a line in HTML");
    let alone = "<p class=\"formula\" data-page=\"1\">\\[a^{2} + b^{2} &lt; c\\]</p>";
    assert!(page.contains(alone), "a formula alone in HTML:\n{}", page);
    // The LaTeX of a formula inside a line stands for its words.
    let word = |text: &str| Word { text: String::from(text), ..Word::default() };
    let words = ["so", "a2", "+b", "is", "c."].map(word).to_vec();
    let line = Line { text: String::from("so a2 +b is c."), words, ..Line::default() };
    let page = PageText { lines: vec![line], ..PageText::default() };
    let math = |from, to, latex: &str| Math { line: 0, from, to, latex: String::from(latex) };
    let math = vec![math(1, 3, "a^{2}+b"), math(4, 5, "c")];
    let parts = vec![Part { role: Role::Text, lines: vec![0], math, ..Part::default() }];
    let document = Document { blocks: blocks(1, &page, 200, &parts, None), ..Document::default() };
    let text = markdown::write(&document);
    assert!(text == "so $a^{2}+b$ is $c$\n", "formulas inside a line in Markdown:\n{}", text);
    assert!(html::write(&document).contains("so \\(a^{2}+b\\) is \\(c\\)</p>"), "and in HTML");
}

fn main() {
    check_formulas();
    check_line_numbers();
    check_dotted_columns();
    check_running_titles();
    check_numbers();
    let document = document();
    let text = markdown::write(&document);
    let expected = MARKDOWN.replace(';', "\"");
    for (one, two) in text.lines().zip(expected.lines()) {
        assert!(one == two, "\n{}\nis not\n{}", one, two);
    }
    assert!(text == expected, "the Markdown has another length");
    let page = html::write(&document);
    assert!(page.contains("<h2 data-page=\"1\">1. Purpose &amp; Scope</h2>"), "a heading in HTML");
    assert!(page.matches("<ul>").count() == page.matches("</ul>").count(), "lists in HTML");
    assert!(page.matches("<li").count() == page.matches("</li>").count(), "items in HTML");
    let start = "<img width=\"96\" alt=\"Inlet &lt;A&gt;\" src=\"data:image/jpeg;base64,/9j/";
    assert!(page.contains(start), "a picture in HTML");
    let picture = document.blocks.iter().find_map(|block| block.picture.as_ref());
    let picture = &picture.expect("a picture").file;
    let mut decoded = Vec::new();
    Decoder::new().decode(picture, (200, 100), &mut decoded).expect("a JPEG file");
    for (i, &value) in decoded.iter().enumerate() {
        let x = 100 + i % 200;
        assert!(value.abs_diff((x / 8) as u8) <= 4, "the picture is another part of the page");
    }
    let file = word::write(&document).expect("a Word file");
    let in_word = file.windows(picture.len()).any(|part| part == &picture[..]);
    assert!(in_word, "the picture isn't in the Word file");
    if let Some(folder) = std::env::args().nth(1) {
        std::fs::write(format!("{}/sample.md", folder), &text).expect("the Markdown file");
        std::fs::write(format!("{}/sample.html", folder), &page).expect("the HTML file");
        std::fs::write(format!("{}/sample.docx", folder), &file).expect("the Word file");
        let tables = excel::write(&document).expect("an Excel file");
        std::fs::write(format!("{}/sample.xlsx", folder), &tables).expect("the Excel file");
    }
    println!("{} blocks as Markdown, HTML, Word and Excel", document.blocks.len());
}
