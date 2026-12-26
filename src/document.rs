// SPDX-License-Identifier: Apache-2.0

//! A document as its parts: headings, paragraphs, lists, tables and so on, with the text of each.
//! `markdown.rs`, `html.rs` and `word.rs` write it.

use crate::devanagari::{is_in_word, plain};
use crate::jpeg_writer;
use crate::page::{GreyPage, Kind, Line, PageText, Word};
use crate::pictures::cut;

/// What a part of a page is.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum Role {
    #[default]
    Text,
    Heading,
    /// Of a list, or one entry of the references.
    Item,
    /// Of a figure or a table.
    Caption,
    /// Below a table or at the foot of a page.
    Note,
    Table,
    /// An entry of a table of contents.
    Contents,
    Formula,
    /// Single words, as inside a figure.
    Loose,
    /// A photo, a chart or a drawing. No trees say so, but `pictures.rs`.
    Picture,
}

pub const ROLES: [Role; 9] = [
    Role::Text,
    Role::Heading,
    Role::Item,
    Role::Caption,
    Role::Note,
    Role::Table,
    Role::Contents,
    Role::Formula,
    Role::Loose,
];

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::Text => "text",
            Role::Heading => "heading",
            Role::Item => "item",
            Role::Caption => "caption",
            Role::Note => "note",
            Role::Table => "table",
            Role::Contents => "contents",
            Role::Formula => "formula",
            Role::Loose => "loose",
            Role::Picture => "picture",
        }
    }
}

/// A part of a page: some of its lines, in reading order.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Part {
    pub role: Role,
    pub lines: Vec<usize>,
    /// The cells of a table, if they were found.
    pub grid: Option<Grid>,
    /// The left, top, right and bottom of a picture, in the units of `Line::place`.
    pub area: Option<[f64; 4]>,
    /// The LaTeX of a formula, once the formula reader has read it.
    pub latex: Option<String>,
    /// Formulas inside its lines, once the formula reader has read them.
    pub math: Vec<Math>,
}

/// A formula inside a line: some of its words, which the formula's LaTeX stands for.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Math {
    pub line: usize,
    /// The first of the words, and the one after the last.
    pub from: usize,
    pub to: usize,
    pub latex: String,
}

#[derive(Clone, Default, PartialEq, Debug)]
pub struct Grid {
    pub rows: usize,
    pub columns: usize,
    /// Row by row, from left to right. Places without a cell are empty.
    pub cells: Vec<Cell>,
}

#[derive(Clone, Default, PartialEq, Debug)]
pub struct Cell {
    pub row: usize,
    pub column: usize,
    /// How many of each it covers.
    pub rows: usize,
    pub columns: usize,
    pub is_head: bool,
    /// The number of a line and the first and the last but one of its words, for each piece.
    pub words: Vec<(usize, usize, usize)>,
}

/// Text in one style.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Run {
    pub text: String,
    pub is_bold: bool,
    pub is_italic: bool,
    /// Whether the text is the LaTeX of a formula inside a line.
    pub is_math: bool,
}

#[derive(Clone, Default, PartialEq, Debug)]
pub struct Table {
    pub rows: usize,
    pub columns: usize,
    pub cells: Vec<TableCell>,
}

#[derive(Clone, Default, PartialEq, Debug)]
pub struct TableCell {
    pub row: usize,
    pub column: usize,
    pub rows: usize,
    pub columns: usize,
    pub is_head: bool,
    pub runs: Vec<Run>,
}

/// One heading, paragraph, item or table of a document.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Block {
    /// The page that it starts on, from 0.
    pub page: usize,
    /// The page that it ends on.
    end: usize,
    pub role: Role,
    /// Of a heading from 1 on, and of an item from 0 on. Others have none.
    pub level: usize,
    /// What an item starts with, as "•", "3." or "(a)", if there is something.
    pub marker: String,
    /// All text but the marker.
    pub runs: Vec<Run>,
    pub table: Option<Table>,
    pub picture: Option<Image>,
    /// Of a formula that stands alone, if it was read. Its runs have the text that was read as lines.
    pub latex: Option<String>,
    /// Whether it stands like a running head, but is as large as a title.
    is_head: bool,
    look: Look,
}

/// A picture as a JPEG file.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Image {
    pub file: Vec<u8>,
    /// In points.
    pub width: f32,
    pub height: f32,
}

/// What a heading's level goes by.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct Look {
    /// Of its letters, in points.
    height: f32,
    is_bold: bool,
    is_upper: bool,
    /// How many numbers its own has, as 2 for "3.1", or 0.
    depth: usize,
    /// Where an item starts, in heights of a line.
    indent: f32,
}

/// When words beside each other have a style. A few letters have to show it more clearly than many.
struct Limits {
    /// What each word has to be more than.
    each: f32,
    /// What they have to be more than together, and how much more if that is for one letter.
    all: f32,
    extra: f32,
}

/// How thick strokes are, against those of most words on the page.
const BOLD: Limits = Limits { each: 1.15, all: 1.25, extra: 1.0 };
/// How much letters lean to the right.
const ITALIC: Limits = Limits { each: -0.02, all: 0.015, extra: 0.2 };
/// Letters in a word that has a style of its own. Shorter ones go with those before them.
const CLEAR: usize = 3;

pub const BULLETS: &str = "•·●○◦▪■□►▶➢✓–—-*";

/// Collects the pages of a document, one after the other.
#[derive(Default)]
pub struct Document {
    /// The width and height of the first page, in points.
    pub size: [f32; 2],
    pub blocks: Vec<Block>,
    /// Those of its pages, and how many pages each has.
    pub languages: Vec<(String, usize)>,
}

impl Document {
    /// Takes down the language of the next page, which is empty if nobody knows it.
    pub fn count_language(&mut self, language: String) {
        if language.is_empty() {
            return;
        }
        match self.languages.iter_mut().find(|(name, _)| *name == language) {
            Some((_, count)) => *count += 1,
            None => self.languages.push((language, 1)),
        }
    }

    /// The language of most pages, or nothing. If two have as many, it is the first.
    pub fn language(&self) -> &str {
        let most = self.languages.iter().map(|(_, count)| *count).max();
        let found = self.languages.iter().find(|(_, count)| Some(*count) == most);
        found.map_or("", |(name, _)| name)
    }

    /// Adds what stands on the next page. A paragraph may go on from the page before, or after a
    /// table or a caption that stands in its middle.
    pub fn add(&mut self, blocks: Vec<Block>) {
        let is_beside = |role: Role| {
            matches!(role, Role::Caption | Role::Note | Role::Table | Role::Loose | Role::Picture)
        };
        // The last block that is part of the running text.
        let mut last = self.blocks.iter().rposition(|block| !is_beside(block.role));
        for block in blocks {
            if is_beside(block.role) {
                self.blocks.push(block);
                continue;
            }
            let count = self.blocks.len();
            let before = last.map(|i| (i, &mut self.blocks[i])).filter(|(i, last)| {
                let is_cut = last.end + 1 == block.page || last.end == block.page && i + 1 < count;
                let goes_on = matches!(last.role, Role::Text | Role::Item);
                is_cut
                    && goes_on
                    && block.role == Role::Text
                    && is_continued(&last.runs, &block.runs)
            });
            if let Some((_, last)) = before {
                last.end = block.end;
                append(&mut last.runs, block.runs);
            } else {
                last = Some(count);
                self.blocks.push(block);
            }
        }
    }

    /// Gives the headings their levels, once all pages are there. A title that stands on the top of
    /// three pages or more is a running head, so only the first one stays.
    pub fn finish(&mut self) {
        let mut titles: Vec<(String, usize)> = Vec::new();
        for (i, block) in self.blocks.iter().enumerate().filter(|(_, block)| block.is_head) {
            let mut letters = String::new();
            for run in &block.runs {
                letters.extend(run.text.chars().filter(|c| c.is_alphabetic()));
            }
            titles.push((letters.to_lowercase(), i));
        }
        titles.sort();
        let mut repeats = vec![false; self.blocks.len()];
        for same in titles.chunk_by(|one, two| one.0 == two.0).filter(|same| same.len() > 2) {
            same[1..].iter().for_each(|&(_, i)| repeats[i] = true);
        }
        let mut at = 0;
        self.blocks.retain(|_| {
            at += 1;
            !repeats[at - 1]
        });
        set_levels(&mut self.blocks);
    }
}

/// Whether the text of one block goes on in another, as it does where a page ends.
fn is_continued(one: &[Run], two: &[Run]) -> bool {
    let end = one.last().and_then(|run| run.text.chars().next_back());
    let start = two.first().and_then(|run| run.text.chars().next());
    let (Some(end), Some(start)) = (end, start) else { return false };
    let is_open = end.is_alphanumeric() || matches!(end, ',' | '-' | '–' | ')' | ']' | '%');
    // Devanagari has no capital letters, but a sentence ends with a stroke.
    is_open && (start.is_lowercase() || start == '(') || is_in_word(end) && is_in_word(start)
}

/// Adds text that goes on from one page to the next, which may split a word.
fn append(runs: &mut Vec<Run>, next: Vec<Run>) {
    let splits = |run: &mut Run| {
        let mut end = run.text.chars().rev();
        end.next() == Some('-') && end.next().is_some_and(|c| c.is_lowercase())
    };
    if let Some(last) = runs.last_mut() {
        if splits(last) {
            last.text.pop();
        } else {
            last.text.push(' ');
        }
    }
    for run in next {
        push(runs, run);
    }
}

/// Adds a run, or lengthens the last one if it has the same style.
fn push(runs: &mut Vec<Run>, run: Run) {
    match runs.last_mut() {
        Some(last)
            if (last.is_bold, last.is_italic, last.is_math)
                == (run.is_bold, run.is_italic, run.is_math) =>
        {
            last.text.push_str(&run.text)
        }
        _ => runs.push(run),
    }
}

/// The text of the parts of a page, and its pictures if its image is there.
pub fn blocks(
    number: usize,
    page: &PageText,
    dpi: usize,
    parts: &[Part],
    image: Option<&GreyPage>,
) -> Vec<Block> {
    let usual = usual_weight(page.lines.iter());
    let points = 72.0 / dpi.max(1) as f32;
    // Boxes in pixels of the image, against those of the upright page.
    let mut blocks = Vec::new();
    for part in parts {
        if let Some(area) = part.area {
            let mut block =
                Block { page: number, end: number, role: part.role, ..Block::default() };
            let pieces = part.lines.iter().map(|&i| (i, 0, page.lines[i].words.len()));
            block.runs = runs(page, pieces, 0, usual, &[]);
            block.picture = image.and_then(|image| self::image(image, page, area, points));
            blocks.push(block);
            continue;
        }
        let Some(&first) = part.lines.first() else { continue };
        if part.grid.is_none() && is_drawn(part.lines.iter().map(|&i| &page.lines[i])) {
            continue;
        }
        let line = &page.lines[first];
        let mut block = Block { page: number, end: number, role: part.role, ..Block::default() };
        if let Some(grid) = &part.grid {
            // Tables often have a font of their own.
            let lines = part.lines.iter().map(|&i| &page.lines[i]);
            block.table = Some(table(page, grid, usual_weight(lines).max(usual)));
            blocks.push(block);
            continue;
        }
        block.is_head = line.kind == Kind::Header;
        let mut words = 0;
        if part.role == Role::Item && line.words.len() > 1 && is_marker(&plain(&line.words[0].text))
        {
            block.marker = line.words[0].text.clone();
            words = 1;
        }
        let pieces = part.lines.iter().map(|&i| (i, 0, page.lines[i].words.len()));
        block.runs = runs(page, pieces, words, usual, &part.math);
        if part.role == Role::Formula {
            block.latex = part.latex.clone();
        }
        let bold = block.runs.iter().filter(|run| run.is_bold).map(|run| run.text.len());
        let letters = block.runs.iter().map(|run| run.text.len()).sum::<usize>();
        let [dx, dy] = line.direction;
        let size = (dx * dx + dy * dy).sqrt();
        block.look = Look {
            height: height_of(line) * size.max(1e-3) * points,
            is_bold: 2 * bold.sum::<usize>() > letters,
            is_upper: !line.text.chars().any(|c| c.is_lowercase()),
            depth: depth_of(&plain(&line.words[0].text)),
            indent: ((line.place.x0 - page.ends[0]) / line.place.height.max(1.0)) as f32,
        };
        if part.role == Role::Heading {
            // Its style is that of a heading, so only what differs inside it counts.
            let is_bold = block.look.is_bold;
            block.runs = merge(block.runs, |run| run.is_bold &= !is_bold);
        }
        blocks.push(block);
    }
    set_depths(&mut blocks);
    blocks
}

/// Whether lines of text are a drawn line in truth, which was read as a row of dashes or dots.
fn is_drawn<'a>(lines: impl Iterator<Item = &'a Line>) -> bool {
    let mut count = 0;
    for line in lines {
        if line.text.chars().any(|c| !"-–—. ".contains(c)) {
            return false;
        }
        count += line.text.chars().filter(|&c| c != ' ').count();
    }
    count >= 10
}

/// How well a picture is kept, from 1 to 100.
const QUALITY: i32 = 85;

fn image(from: &GreyPage, page: &PageText, area: [f64; 4], points: f32) -> Option<Image> {
    let picture = cut(from, page, area)?;
    let (width, height) = (picture.width as f32 * points, picture.height as f32 * points);
    Some(Image { file: jpeg_writer::write(&picture, QUALITY)?, width, height })
}

fn merge(runs: Vec<Run>, change: impl Fn(&mut Run)) -> Vec<Run> {
    let mut merged = Vec::new();
    for mut run in runs {
        change(&mut run);
        push(&mut merged, run);
    }
    merged
}

/// The height of a line on the page's image, in pixels.
fn height_of(line: &Line) -> f32 {
    let [x0, y0, x1, y1] = line.bounds;
    let [dx, _] = line.direction;
    if dx.abs() > 0.5 { (y1 - y0) as f32 } else { (x1 - x0) as f32 }
}

/// The weight of most letters.
fn usual_weight<'a>(lines: impl Iterator<Item = &'a Line>) -> f32 {
    let mut weights: Vec<(f32, usize)> = lines
        .flat_map(|line| &line.words)
        .map(|word| (word.style.weight, word.text.len()))
        .collect();
    weights.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = weights.iter().map(|&(_, count)| count).sum::<usize>() / 2;
    let mut seen = 0;
    for (weight, count) in weights {
        seen += count;
        if seen > half {
            return weight;
        }
    }
    0.0
}

fn table(page: &PageText, grid: &Grid, usual: f32) -> Table {
    let cell = |cell: &Cell| {
        let mut runs = runs(page, cell.words.iter().copied(), 0, usual, &[]);
        drop_leader(&mut runs);
        TableCell {
            row: cell.row,
            column: cell.column,
            rows: cell.rows,
            columns: cell.columns,
            is_head: cell.is_head,
            runs,
        }
    };
    let cells = grid.cells.iter().map(cell).collect();
    let mut table = Table { rows: grid.rows, columns: grid.columns, cells };
    for column in (1..table.columns).rev() {
        if table.columns > 2 && has_only_dots(&table, column) {
            drop_column(&mut table, column);
        }
    }
    table
}

/// Whether a column only is there because of dots, which are taken away already: then no text stands
/// in it, but in the head or where the place before it is free.
fn has_only_dots(table: &Table, column: usize) -> bool {
    let mut is_dotted = false;
    for cell in table.cells.iter().filter(|cell| cell.column == column) {
        is_dotted |= cell.runs.is_empty();
        if cell.runs.is_empty() || cell.is_head || cell.row == 0 {
            continue;
        }
        let is_before = |other: &TableCell| {
            (other.column..other.column + other.columns).contains(&(column - 1))
                && (other.row..other.row + other.rows).contains(&cell.row)
        };
        if table.cells.iter().any(is_before) {
            return false;
        }
    }
    is_dotted
}

/// Takes out a column that the dots after a label made. What stands above them goes to the labels.
fn drop_column(table: &mut Table, column: usize) {
    let mut cells: Vec<TableCell> = Vec::with_capacity(table.cells.len());
    for mut cell in std::mem::take(&mut table.cells) {
        if cell.column == column && cell.runs.is_empty() {
            continue;
        }
        if cell.column >= column {
            cell.column -= 1;
        } else if cell.column + cell.columns > column {
            cell.columns -= 1;
        }
        let place = cells.iter().position(|other| {
            (other.column..other.column + other.columns).contains(&cell.column)
                && (other.row..other.row + other.rows).contains(&cell.row)
        });
        let Some(place) = place else {
            cells.push(cell);
            continue;
        };
        if let Some(last) = cells[place].runs.last_mut() {
            last.text.push(' ');
        }
        cells[place].runs.append(&mut cell.runs);
    }
    table.cells = cells;
    table.columns -= 1;
}

/// Takes away the dots that lead from a cell's text to the next column.
fn drop_leader(runs: &mut Vec<Run>) {
    const FEWEST: usize = 4;
    while let Some(last) = runs.last_mut() {
        let end = last.text.trim_end_matches(['.', ' ']).len();
        let tail = &last.text[end..];
        if tail.bytes().filter(|&byte| byte == b'.').count() >= FEWEST {
            // The dot of an abbreviation stands apart from the others.
            let keeps_dot = end > 0 && tail.starts_with(". ..");
            last.text.truncate(end + keeps_dot as usize);
        }
        if !last.text.trim_end().is_empty() {
            break;
        }
        runs.pop();
    }
    if let Some(last) = runs.last_mut() {
        last.text.truncate(last.text.trim_end().len());
    }
}

/// The words of some pieces of lines, but for the first `skipped`, as text. The LaTeX of a formula
/// stands for its words.
fn runs(
    page: &PageText,
    pieces: impl Iterator<Item = (usize, usize, usize)>,
    mut skipped: usize,
    usual: f32,
    math: &[Math],
) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    // The line whose first word is the other half of the last one.
    let mut other_half = None;
    for (i, from, to) in pieces {
        let line = &page.lines[i];
        let words = &line.words[from..to];
        let weight = |word: &Word| word.style.weight / usual.max(1e-3);
        let is_bold = styled(words, BOLD, weight, char::is_alphanumeric);
        // Digits such as 1 and 7 lean a little always.
        let is_italic = styled(words, ITALIC, |word| word.style.slant, char::is_alphabetic);
        for (at, word) in words.iter().enumerate() {
            if skipped > 0 {
                skipped -= 1;
                continue;
            }
            let is_joined = at == 0 && from == 0 && other_half.take() == Some(i);
            let k = from + at;
            if let Some(formula) = math.iter().find(|m| m.line == i && m.from <= k && k < m.to) {
                // Once, at its first word in these pieces.
                if k == formula.from.max(from) {
                    if let Some(last) = runs.last_mut() {
                        last.text.push(' ');
                    }
                    let text = formula.latex.clone();
                    push(&mut runs, Run { text, is_math: true, ..Run::default() });
                }
                continue;
            }
            let mut text = short_leader(&word.text);
            if from + at + 1 == line.words.len()
                && let Some(joint) = line.joint
            {
                if !joint.keeps_hyphen {
                    text.pop();
                }
                other_half = Some(joint.line);
            }
            if let Some(last) = runs.last_mut()
                && !is_joined
            {
                last.text.push(' ');
            }
            push(
                &mut runs,
                Run { text, is_bold: is_bold[at], is_italic: is_italic[at], is_math: false },
            );
        }
        // A word whose other half stands elsewhere keeps its hyphen.
    }
    if other_half.is_some()
        && let Some(last) = runs.last_mut()
        && !last.text.ends_with('-')
    {
        last.text.push('-');
    }
    runs
}

/// A row of dots, as between a title and its page, gets four.
fn short_leader(word: &str) -> String {
    const DOTS: &str = "....";
    match (word.find(DOTS), word.rfind(DOTS)) {
        (Some(first), Some(last)) if first < last => {
            let (before, after) = (&word[..first], &word[last + DOTS.len()..]);
            let spaces = [before, after].map(|part| if part.is_empty() { "" } else { " " });
            format!("{}{}{}{}{}", before, spaces[0], DOTS, spaces[1], after)
        }
        _ => word.into(),
    }
}

/// Which words have a style, by a number for each word. Only some characters tell.
fn styled(
    words: &[Word],
    limits: Limits,
    number: impl Fn(&Word) -> f32,
    tells: impl Fn(char) -> bool,
) -> Vec<bool> {
    let mut found = vec![false; words.len()];
    let mut from = 0;
    while from < words.len() {
        let (mut sum, mut count, mut end, mut at) = (0.0, 0, from, from);
        while at < words.len() {
            let own = words[at].text.chars().filter(|&c| tells(c)).count();
            let number = number(&words[at]);
            if own >= CLEAR || count == 0 {
                if own == 0 || number <= limits.each {
                    break;
                }
                sum += number * own as f32;
                count += own;
                end = at + 1;
            } else if own > 0 && number > limits.all {
                end = at + 1;
            }
            at += 1;
        }
        let count = count as f32;
        if count >= CLEAR as f32 && sum > limits.all * count + limits.extra {
            found[from..end].fill(true);
        }
        from = at + 1;
    }
    found
}

/// Whether an item's first word is a bullet or a number, and no part of its text.
pub fn is_marker(word: &str) -> bool {
    let mut chars = word.chars();
    let first = chars.next().unwrap_or(' ');
    if word.chars().count() == 1 {
        return BULLETS.contains(first);
    }
    let inner = word.trim_matches(['(', ')', '[', ']', '.', ':']);
    let is_number = inner.split('.').all(|part| {
        (1..=3).contains(&part.len()) && part.bytes().all(|byte| byte.is_ascii_digit())
    });
    let is_letter = inner.len() == 1 && inner.as_bytes()[0].is_ascii_alphabetic();
    let is_roman = inner.len() <= 5 && inner.bytes().all(|byte| b"ivxIVX".contains(&byte));
    inner.len() < word.len() && !inner.is_empty() && (is_number || is_letter || is_roman)
}

/// How many numbers a heading's number has.
fn depth_of(word: &str) -> usize {
    let inner = word.trim_end_matches(['.', ')']);
    let is_number = |part: &str| {
        (1..=2).contains(&part.len()) && part.bytes().all(|byte| byte.is_ascii_digit())
    };
    if inner.split('.').all(is_number) { inner.split('.').count() } else { 0 }
}

/// Items of a list that start further to the right are parts of the item before.
fn set_depths(blocks: &mut [Block]) {
    const STEP: f32 = 0.8;
    let mut starts: Vec<f32> = Vec::new();
    for block in blocks {
        if block.role != Role::Item {
            starts.clear();
            continue;
        }
        let indent = block.look.indent;
        // The next column of a page starts anew.
        if starts.first().is_some_and(|&first| (indent - first).abs() > 12.0) {
            starts.clear();
        }
        while starts.last().is_some_and(|&last| indent < last - STEP) {
            starts.pop();
        }
        if starts.last().is_none_or(|&last| indent > last + STEP) {
            starts.push(indent);
        }
        block.level = starts.len() - 1;
    }
}

/// Headings of the same look have the same level, and larger ones are above smaller ones.
fn set_levels(blocks: &mut [Block]) {
    /// Heights that differ by less are the same.
    const SAME: f32 = 1.09;
    let is_heading = |block: &&mut Block| block.role == Role::Heading;
    let looks: Vec<Look> =
        blocks.iter().filter(|block| block.role == Role::Heading).map(|block| block.look).collect();
    let mut heights: Vec<f32> = looks.iter().map(|look| look.height).collect();
    heights.sort_by(|a, b| b.total_cmp(a));
    // The largest height of each group.
    let mut groups: Vec<f32> = Vec::new();
    for height in heights {
        if groups.last().is_none_or(|&last| height * SAME < last) {
            groups.push(height);
        }
    }
    let key = |look: &Look| {
        let group = groups.iter().rposition(|&largest| look.height <= largest).unwrap_or(0);
        (group, !look.is_bold, !look.is_upper)
    };
    let mut styles: Vec<(usize, bool, bool)> = looks.iter().map(key).collect();
    styles.sort();
    styles.dedup();
    // Numbers say more than looks: "2.1" is one below "2".
    let mut levels: Vec<usize> = (1..=styles.len()).collect();
    let numbered: Vec<(usize, usize)> = looks
        .iter()
        .filter(|look| look.depth > 0)
        .map(|look| (styles.iter().position(|&style| style == key(look)).unwrap_or(0), look.depth))
        .collect();
    // The title, if there is one, is above all numbers.
    let first = numbered.iter().map(|&(style, _)| style).min();
    if let Some(first) = first {
        let above = first.min(1);
        for (style, level) in levels.iter_mut().enumerate() {
            let depths: Vec<usize> =
                numbered.iter().filter(|n| n.0 == style).map(|n| n.1).collect();
            if !depths.is_empty() {
                *level = above + depths.iter().sum::<usize>().div_ceil(depths.len());
            } else if style < first {
                *level = 1;
            }
        }
    }
    for block in blocks.iter_mut().filter(is_heading) {
        let style = styles.iter().position(|&style| style == key(&block.look)).unwrap_or(0);
        let above = first.map_or(0, |first| first.min(1));
        let depth = block.look.depth;
        block.level = if depth > 0 { above + depth } else { levels[style] }.clamp(1, 6);
    }
}

/// The lines of a page that aren't running heads, footers or page numbers.
pub fn body(page: &PageText) -> impl Iterator<Item = usize> {
    (0..page.lines.len()).filter(|&i| page.lines[i].kind == Kind::Body)
}
