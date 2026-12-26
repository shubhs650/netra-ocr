// SPDX-License-Identifier: Apache-2.0

//! Puts the lines of a page together to headings, paragraphs, items of lists, captions and tables.
//!
//! Each line is described by numbers: its size, its style, its place, the space around it, how it
//! starts and ends, and so on. Trees learned from true pages turn them into a score for each kind
//! of line. A second set of trees also sees the first one's scores for the lines around. A third
//! one says for two lines that follow each other whether they belong together.
//!
//! `train/netra/structure.py` is the plain version, and `train/train_structure.py` learns the trees.

use crate::devanagari::plain_page;
use crate::document::{Cell, Part, ROLES, Role};
use crate::forest::{Forest, relative};
use crate::look::{Rule, TILE, Tiles};
use crate::order::Box;
use crate::page::{Kind, Line, PageText};
use crate::sight;
use crate::tables::Tables;
use crate::weights::{Error, File};

/// Stands for a neighbor or a rule that isn't there.
const FAR: f64 = 9.0;
/// What captions start with, up to the first letter with a mark. English is first.
const CAPTIONS: &str = "\
    fig figure table chart plate scheme box map image graph exhibit source abb abbildung tab \
    tabelle grafik karte schema bild quelle tableau carte encadr figura cuadro tabla mapa fuente \
    quadro tabela fonte tabella grafico figuur tabel grafiek afb afbeelding rys rysunek wykres \
    schemat obr tabulka graf tabu slika tablica preglednica figur tabell diagram kuva kuvio \
    taulukko joonis att tabula pav lentel tablo resim tafla mynd";
/// Headings of a single word that many papers and reports have.
const TITLES: &str = "\
    abstract introduction background methods materials results discussion conclusion conclusions \
    references acknowledgements acknowledgments appendix annex summary contents foreword funding \
    overview zusammenfassung einleitung hintergrund methoden methodik ergebnisse diskussion \
    schlussfolgerung schlussfolgerungen fazit literatur literaturverzeichnis danksagung anhang \
    inhalt inhaltsverzeichnis vorwort sommaire remerciements annexe annexes bibliographie resumen \
    resultados conclusiones referencias agradecimientos anexo anexos resumo sumario agradecimentos \
    bibliografia introduzione metodi risultati discussione conclusioni riassunto sommario \
    ringraziamenti allegato inleiding samenvatting methode resultaten discussie conclusie \
    conclusies literatuur bijlage inhoud streszczenie metody wyniki dyskusja wnioski literatura \
    souhrn abstrakt diskuse diskusia sammanfattning inledning metod resultat referenser bilaga \
    litteratur johdanto tulokset rezumat introducere concluzii bibliografie uvod metode rezultati \
    rasprava";
const BULLETS: &str = "•·●○◦▪■□►▶➢✓–—-*§";
const MARKS: &str = ".:,;-?!)";

/// What describes a line. The numbers are the places in the features.
mod is {
    pub const HEIGHT: usize = 0;
    pub const WEIGHT: usize = 1;
    pub const SLANT: usize = 2;
    pub const BOLD_WORDS: usize = 3;
    pub const GAP_UP: usize = 4;
    pub const GAP_DOWN: usize = 5;
    pub const HEIGHT_UP: usize = 6;
    pub const HEIGHT_DOWN: usize = 7;
    pub const WEIGHT_UP: usize = 8;
    pub const WEIGHT_DOWN: usize = 9;
    pub const WIDE: usize = 10;
    pub const INDENT: usize = 11;
    pub const SLACK: usize = 12;
    pub const OFF_CENTER: usize = 13;
    pub const LEFT_TO_UP: usize = 14;
    pub const LEFT_TO_DOWN: usize = 15;
    pub const RIGHT_TO_UP: usize = 16;
    pub const RIGHT_TO_DOWN: usize = 17;
    pub const LENGTH: usize = 18;
    pub const CHARACTERS: usize = 19;
    pub const WORDS: usize = 20;
    pub const DIGITS: usize = 21;
    pub const CAPITALS: usize = 22;
    pub const SIGNS: usize = 23;
    pub const LARGEST_SPACE: usize = 24;
    pub const USUAL_SPACE: usize = 25;
    pub const IN_ROW: usize = 26;
    pub const GAP_LEFT: usize = 27;
    pub const GAP_RIGHT: usize = 28;
    pub const TOP: usize = 29;
    pub const LEFT: usize = 30;
    pub const RIGHT: usize = 31;
    pub const RULE_ABOVE: usize = 32;
    pub const RULE_BELOW: usize = 33;
    pub const RULES_BESIDE: usize = 34;
    pub const BULLET: usize = 35;
    pub const NUMBER: usize = 36;
    pub const CAPTION: usize = 37;
    pub const END: usize = 38;
    pub const SMALL_START: usize = 39;
    pub const CAPITAL_START: usize = 40;
    pub const LEADER: usize = 41;
    pub const TITLE: usize = 42;
    pub const HEAD: usize = 43;
    pub const ROWS_OF_CELLS: usize = 44;
    pub const FIRST_OF_BLOCK: usize = 45;
    pub const LAST_OF_BLOCK: usize = 46;
    pub const BLOCK_LINES: usize = 47;
    pub const CONFIDENCE: usize = 48;
    pub const END_UP: usize = 49;
    pub const SMALL_DOWN: usize = 50;
    pub const PITCH: usize = 51;
    pub const FIRST_BOLD: usize = 52;
    pub const NUMBER_DOWN: usize = 53;
    pub const NUMBER_UP: usize = 54;
    pub const SAME_LEFT: usize = 55;
    pub const COLUMNS: usize = 56;
    pub const PICTURE: usize = 57;
    pub const PICTURE_SIZE: usize = 58;
    pub const PICTURE_ABOVE: usize = 59;
    pub const PICTURE_BELOW: usize = 60;
    pub const RUN_LINE: usize = 61;
    pub const RUN_LINES: usize = 62;
    pub const RUN_BULLET: usize = 63;
    pub const RUN_NUMBER: usize = 64;
    pub const RUN_CAPTION: usize = 65;
    pub const RUN_INDENT: usize = 66;
    pub const FRAME_RULES: usize = 67;
    pub const FRAME_ABOVE: usize = 68;
    pub const FRAME_BELOW: usize = 69;
    pub const FRAME_WIDE: usize = 70;
    pub const COUNT: usize = 71;
}

type Features = [f64; is::COUNT];

/// What a line also gets of the lines around it.
const SHARED: [usize; 22] = [
    is::HEIGHT,
    is::WEIGHT,
    is::BOLD_WORDS,
    is::GAP_UP,
    is::GAP_DOWN,
    is::WIDE,
    is::INDENT,
    is::SLACK,
    is::CHARACTERS,
    is::DIGITS,
    is::CAPITALS,
    is::IN_ROW,
    is::BULLET,
    is::NUMBER,
    is::CAPTION,
    is::END,
    is::SMALL_START,
    is::CAPITAL_START,
    is::TITLE,
    is::ROWS_OF_CELLS,
    is::RULE_ABOVE,
    is::RULE_BELOW,
];
/// What two lines get that may belong together.
const PAIR_SHARED: [usize; 26] = [
    is::HEIGHT,
    is::WEIGHT,
    is::BOLD_WORDS,
    is::SLANT,
    is::WIDE,
    is::INDENT,
    is::SLACK,
    is::CHARACTERS,
    is::BULLET,
    is::NUMBER,
    is::CAPTION,
    is::END,
    is::SMALL_START,
    is::CAPITAL_START,
    is::IN_ROW,
    is::TITLE,
    is::RUN_LINE,
    is::LAST_OF_BLOCK,
    is::FIRST_OF_BLOCK,
    is::LEADER,
    is::OFF_CENTER,
    is::GAP_UP,
    is::GAP_DOWN,
    is::FRAME_RULES,
    is::FRAME_ABOVE,
    is::FRAME_BELOW,
];
const KINDS: usize = ROLES.len();
const NEIGHBORS: usize = 4;
const FIRST: usize = is::COUNT + NEIGHBORS * SHARED.len();
const SECOND: usize = FIRST + (1 + NEIGHBORS) * KINDS;
const BESIDE: usize = 7;
const PAIR: usize = BESIDE + 2 * PAIR_SHARED.len() + 2 * KINDS;
const UNIT: usize = PAIR + 16 + 4 * KINDS;
const KIND: usize = 5 * KINDS + is::COUNT + 3;
/// A score from which on two pieces of a table belong together. 1,024 is a factor of e.
const NEARLY: i32 = -1024;
/// Stands for a score that isn't there.
pub const NOTHING: f32 = 1e9;
/// Lines on each side whose places are compared.
const NEAREST: usize = 12;

/// The learned trees.
pub struct Structure {
    first: Forest,
    second: Forest,
    pairs: Forest,
    units: Forest,
    kinds: Forest,
    tables: Tables,
}

impl Structure {
    pub fn read(path: &str) -> Result<Structure, Error> {
        Structure::new(&File::read(path)?)
    }

    pub fn new(file: &File) -> Result<Structure, Error> {
        Ok(Structure {
            first: Forest::new(file, "first", FIRST, KINDS)?,
            second: Forest::new(file, "second", SECOND, KINDS)?,
            pairs: Forest::new(file, "pairs", PAIR, 1)?,
            units: Forest::new(file, "units", UNIT, 1)?,
            kinds: Forest::new(file, "kinds", KIND, KINDS)?,
            tables: Tables::new(file)?,
        })
    }

    /// The parts of a page in reading order, without running heads, footers and page numbers.
    pub fn parts(&self, page: &PageText) -> Vec<Part> {
        let plain = plain_page(page);
        let page = plain.as_ref().unwrap_or(page);
        if let Some(sight) = &page.sight {
            return sight::parts(page, sight, &|lines| self.tables.grid(page, lines));
        }
        let mut parts = Vec::new();
        for mut part in self.units(page) {
            if part.role == Role::Table {
                part.grid = self.tables.grid(page, &part.lines);
                parts.extend(split_title(page, &mut part));
            }
            parts.push(part);
        }
        parts
    }

    fn units(&self, page: &PageText) -> Vec<Part> {
        let sheet = Sheet::new(page);
        let is_body = |&i: &usize| page.lines[i].kind == Kind::Body || sheet.is_title(i);
        let body: Vec<usize> = (0..page.lines.len()).filter(is_body).collect();
        if body.is_empty() {
            return Vec::new();
        }
        let own = sheet.features();
        let none = vec![[0i32; KINDS]; 0];
        let first = sheet.guess(&self.first, &own, &none);
        let second = sheet.guess(&self.second, &own, &first);

        // Whether each line goes on with the one before, and then again with a look at the units
        // that come out of this.
        let mut pairs: Vec<Vec<f32>> =
            body.windows(2).map(|two| sheet.pair(&own, &second, two[0], two[1])).collect();
        let scores: Vec<i32> = pairs.iter().map(|pair| self.pairs.scores(pair)[0]).collect();
        let first_look = Around::new(&sheet, &body, &second, &scores);
        let mut scores = Vec::with_capacity(pairs.len());
        for (at, pair) in pairs.iter_mut().enumerate() {
            first_look.add(at, pair);
            scores.push(self.units.scores(pair)[0]);
        }
        let around = Around::new(&sheet, &body, &second, &scores);
        let mut pieces = vec![around.units[0]];
        while let Some(&next) = around.units.get(pieces[pieces.len() - 1].last + 1) {
            pieces.push(next);
        }
        let mut parts: Vec<Part> = Vec::with_capacity(pieces.len());
        for (at, piece) in pieces.iter().enumerate() {
            let look = around.look(&pieces, at, &own);
            let kinds = self.kinds.scores(&look);
            let best = (0..KINDS).rev().max_by_key(|&kind| kinds[kind]).unwrap_or(0);
            let (role, lines) = (ROLES[best], &body[piece.first..piece.last + 1]);
            match parts.last_mut() {
                // Two tables in a row are pieces of one if that was nearly likely before their
                // kinds were known.
                Some(last)
                    if role == Role::Table
                        && last.role == Role::Table
                        && scores[piece.first - 1] > NEARLY =>
                {
                    last.lines.extend_from_slice(lines);
                }
                _ => parts.push(Part { role, lines: lines.to_vec(), ..Part::default() }),
            }
        }
        parts
    }
}

/// Takes the rows with a table's title out of its grid, if they are at its top.
fn split_title(page: &PageText, table: &mut Part) -> Option<Part> {
    let grid = table.grid.as_mut()?;
    let first = &page.lines[grid.cells.first()?.words.first()?.0].words;
    let has_number = |word: &str| word.bytes().any(|byte| byte.is_ascii_digit());
    if !is_caption(&first[0].text) || !first.get(1).is_some_and(|word| has_number(&word.text)) {
        return None;
    }
    let columns = grid.columns;
    let is_wide = |row: &usize| {
        grid.cells.iter().filter(|cell| cell.row == *row).all(|cell| cell.columns == columns)
    };
    let count = (0..grid.rows).take_while(is_wide).count();
    if count == 0 || count == grid.rows {
        return None;
    }
    let (title, rest): (Vec<Cell>, Vec<Cell>) =
        std::mem::take(&mut grid.cells).into_iter().partition(|cell| cell.row < count);
    grid.cells = rest;
    for cell in &mut grid.cells {
        cell.row -= count;
    }
    grid.rows -= count;
    let own: Vec<usize> = title.iter().flat_map(|cell| &cell.words).map(|piece| piece.0).collect();
    let is_own = |line: &usize| own.contains(line);
    let (lines, rest) = table.lines.iter().partition(|line| is_own(line));
    table.lines = rest;
    Some(Part { role: Role::Caption, lines, ..Part::default() })
}

/// The value in the middle if each counts several times: the lower one of two.
pub fn middle(values: &[(f64, usize)]) -> f64 {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].0.total_cmp(&values[b].0).then(a.cmp(&b)));
    let half = (values.iter().map(|value| value.1).sum::<usize>() + 1) / 2;
    let mut seen = 0;
    for i in order {
        seen += values[i].1;
        if seen >= half {
            return values[i].0;
        }
    }
    0.0
}

/// How the first word of a line numbers it: 1 is "1.", 2 is "2.1", 3 is "2.1.4" or deeper, 4 is
/// "(a)" or "b)", 5 is "(iv)" or "IV.", 6 is "[12]", 7 is a number alone, and 0 is anything else.
fn number_kind(word: &str) -> usize {
    if word.chars().count() > 12 {
        return 0;
    }
    let inner = word.trim_matches(['(', ')', '[', ']', '.', ':']);
    let is_number = |text: &str| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    if inner.is_empty() {
        return 0;
    }
    if word.starts_with('[') {
        return if is_number(inner) { 6 } else { 0 };
    }
    if inner.split('.').all(|part| is_number(part) && part.len() <= 3) {
        let count = inner.split('.').count();
        return match count {
            1 if inner.len() == word.len() => 7,
            1 => 1,
            _ => count.min(3),
        };
    }
    if inner.len() == word.len() {
        return 0;
    }
    if inner.len() == 1 && inner.as_bytes()[0].is_ascii_alphabetic() {
        return 4;
    }
    if inner.bytes().all(|b| b"ivxlcIVXLC".contains(&b)) { 5 } else { 0 }
}

/// Whether a line starts like a caption.
pub fn is_caption(word: &str) -> bool {
    let lower = word.to_lowercase();
    let end = lower.find(|c: char| !c.is_ascii_lowercase()).unwrap_or(lower.len());
    CAPTIONS.split(' ').any(|word| word == &lower[..end])
}

fn is_title(text: &str) -> bool {
    let lower = text.to_lowercase();
    let mut words = lower.split(|c: char| !c.is_ascii_lowercase()).filter(|word| !word.is_empty());
    let first = words.next().unwrap_or("");
    words.next().is_none() && TITLES.split(' ').any(|word| word == first)
}

fn end_mark(text: &str) -> usize {
    let last = text.chars().next_back().unwrap_or(' ');
    MARKS.find(last).map_or(0, |at| at + 1)
}

fn starts(text: &str, range: std::ops::RangeInclusive<char>) -> bool {
    text.chars().next().is_some_and(|c| range.contains(&c))
}

fn share(count: usize, of: usize) -> f64 {
    count as f64 / of as f64
}

fn flag(is: bool) -> f64 {
    is as usize as f64
}

/// A dark area that isn't text.
struct Picture {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    /// How dark it is, up to 15.
    level: f64,
}

/// The least darkness of a tile in a picture, how far apart its tiles may be, and how many it has
/// at least in each direction.
const DARK: u8 = 2;
const REACH: usize = 2;
const FEWEST: usize = 5;

fn find_pictures(tiles: &Tiles, lines: &[Line], rules: &[Rule]) -> Vec<Picture> {
    let (across, down) = (tiles.across, tiles.down);
    let mut levels = tiles.levels.clone();
    if across == 0 || levels.len() != across * down {
        return Vec::new();
    }
    let size = TILE as f64;
    let mut clear = |x0: f64, y0: f64, x1: f64, y1: f64| {
        let tile = |place: f64, start: f64| ((place - start) / size).floor() as i64;
        let span = |from: i64, to: i64, most: usize| {
            let end = (to + 1).clamp(0, most as i64) as usize;
            (from.max(0) as usize).min(end)..end
        };
        let columns = span(tile(x0, tiles.left), tile(x1, tiles.left), across);
        for row in span(tile(y0, tiles.top), tile(y1, tiles.top), down) {
            levels[row * across..(row + 1) * across][columns.clone()].fill(0);
        }
    };
    for line in lines {
        let Box { x0, x1, y, height: h } = line.place;
        clear(x0 - 0.3 * h, y - 0.8 * h, x1 + 0.3 * h, y + 0.8 * h);
    }
    for rule in rules {
        if rule.is_level {
            clear(rule.from, rule.at - 1.0, rule.to, rule.at + 1.0);
        } else {
            clear(rule.at - 1.0, rule.from, rule.at + 1.0, rule.to);
        }
    }
    let mut pictures = Vec::new();
    let mut stack = Vec::new();
    for first in 0..levels.len() {
        if levels[first] < DARK {
            continue;
        }
        let (mut x0, mut x1) = (first % across, first % across);
        let (mut y0, mut y1) = (first / across, first / across);
        let mut total = levels[first] as usize;
        levels[first] = 0;
        stack.push(first);
        while let Some(at) = stack.pop() {
            let (x, y) = (at % across, at / across);
            (x0, x1, y0, y1) = (x0.min(x), x1.max(x), y0.min(y), y1.max(y));
            for near_y in y.saturating_sub(REACH)..(y + REACH + 1).min(down) {
                for near_x in x.saturating_sub(REACH)..(x + REACH + 1).min(across) {
                    let near = near_y * across + near_x;
                    if levels[near] >= DARK {
                        total += levels[near] as usize;
                        levels[near] = 0;
                        stack.push(near);
                    }
                }
            }
        }
        let (w, h) = (x1 - x0 + 1, y1 - y0 + 1);
        if w >= FEWEST && h >= FEWEST {
            pictures.push(Picture {
                x0: tiles.left + x0 as f64 * size,
                y0: tiles.top + y0 as f64 * size,
                x1: tiles.left + (x1 + 1) as f64 * size,
                y1: tiles.top + (y1 + 1) as f64 * size,
                level: total as f64 / (w * h) as f64,
            });
        }
    }
    pictures
}

/// A page with what its lines are compared with.
struct Sheet<'a> {
    page: &'a PageText,
    words: Vec<Vec<&'a str>>,
    /// Letters of each word, and of all in a line.
    letters: Vec<Vec<usize>>,
    totals: Vec<usize>,
    /// The usual height of a line, weight of a word and distance between lines.
    height: f64,
    weight: f64,
    pitch: f64,
    up: Vec<Option<usize>>,
    down: Vec<Option<usize>>,
    beside: Vec<Vec<usize>>,
    pictures: Vec<Picture>,
}

impl<'a> Sheet<'a> {
    fn new(page: &'a PageText) -> Sheet<'a> {
        let lines = &page.lines;
        let n = lines.len();
        let words: Vec<Vec<&str>> =
            lines.iter().map(|line| line.words.iter().map(|w| w.text.as_str()).collect()).collect();
        let letters: Vec<Vec<usize>> = words
            .iter()
            .map(|words| words.iter().map(|word| word.chars().count()).collect())
            .collect();
        let totals: Vec<usize> =
            letters.iter().map(|letters| letters.iter().sum::<usize>().max(1)).collect();
        let heights: Vec<(f64, usize)> = lines
            .iter()
            .map(|line| (line.place.height, line.text.chars().count().max(1)))
            .collect();
        let height = middle(&heights).max(1e-3);
        let weights: Vec<(f64, usize)> = lines
            .iter()
            .zip(&letters)
            .flat_map(|(line, letters)| {
                line.words.iter().zip(letters).map(|(w, &count)| (w.style.weight as f64, count))
            })
            .collect();
        let weight = middle(&weights).max(1e-3);

        let (mut up, mut down) = (vec![None; n], vec![None; n]);
        let mut beside = vec![Vec::new(); n];
        let mut steps = Vec::new();
        for i in 0..n {
            let one = lines[i].place;
            let (mut least_down, mut least_up) = (f64::INFINITY, f64::INFINITY);
            for j in 0..n {
                let two = lines[j].place;
                let shared = one.x1.min(two.x1) - one.x0.max(two.x0);
                let is_over = shared > 0.3 * (one.x1 - one.x0).min(two.x1 - two.x0);
                let away = two.y - one.y;
                let near = 0.5 * one.height.min(two.height);
                if away.abs() < near {
                    if !is_over && j != i {
                        beside[i].push(j);
                    }
                } else if is_over && away > 0.0 && away < least_down {
                    (least_down, down[i]) = (away, Some(j));
                } else if is_over && away < 0.0 && -away < least_up {
                    (least_up, up[i]) = (-away, Some(j));
                }
            }
            if down[i].is_some() {
                steps.push((least_down, 1));
            }
        }
        let pitch = if steps.is_empty() { 1.5 * height } else { middle(&steps).max(0.5 * height) };
        let pictures = find_pictures(&page.tiles, lines, &page.rules);
        Sheet { page, words, letters, totals, height, weight, pitch, up, down, beside, pictures }
    }

    /// Whether a line that stands like a running head is so large that it is a title. The names of
    /// journals are often large, too, but have fewer words.
    fn is_title(&self, i: usize) -> bool {
        let line = &self.page.lines[i];
        let letters = |word: &&str| word.chars().filter(|c| c.is_alphabetic()).count();
        let counts: Vec<usize> = self.words[i].iter().map(letters).collect();
        let is_long = counts.iter().filter(|&&count| count > 1).count() >= 3
            && counts.iter().sum::<usize>() >= 12;
        line.kind == Kind::Header && line.place.height >= 1.4 * self.height && is_long
    }

    fn features(&self) -> Vec<Features> {
        let lines = &self.page.lines;
        let n = lines.len();
        let (height, pitch) = (self.height, self.pitch);
        let place = |i: usize| lines[i].place;
        let weights: Vec<f64> =
            (0..n).map(|i| self.mean(i, |word| word.style.weight as f64) / self.weight).collect();
        let is_cell: Vec<bool> = (0..n)
            .map(|i| {
                let (one, others) = (place(i), &self.beside[i]);
                others.iter().any(|&j| (place(j).x0 - one.x1).max(one.x0 - place(j).x1) > height)
            })
            .collect();
        let left = (0..n).fold(f64::INFINITY, |a, i| a.min(place(i).x0));
        let right = (0..n).fold(f64::NEG_INFINITY, |a, i| a.max(place(i).x1));
        let (top, bottom) = (self.page.ends[1], self.page.ends[3]);
        let area = ((right - left) * (bottom - top)).max(1.0);
        let numbers: Vec<usize> = self
            .words
            .iter()
            .map(|words| number_kind(words.first().copied().unwrap_or("")))
            .collect();
        // The first line of a run of lines that stand close under each other.
        let mut first: Vec<usize> = (0..n).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| place(a).y.total_cmp(&place(b).y).then(a.cmp(&b)));
        for i in order {
            if let Some(up) = self.up[i] {
                let ratio = place(i).height / place(up).height;
                if place(i).y - place(up).y < 1.3 * pitch && 0.8 < ratio && ratio < 1.25 {
                    first[i] = first[up];
                }
            }
        }
        let frames = self.frames();
        let block_size =
            |block: usize| lines.iter().filter(|line| line.block == block).count().min(50);

        (0..n)
            .map(|i| {
                let mut f = [0.0; is::COUNT];
                let (line, text) = (&lines[i], lines[i].text.as_str());
                let Box { x0, x1, y, height: h } = line.place;
                let (up, down) = (self.up[i], self.down[i]);
                let start = self.words[i].first().copied().unwrap_or("");

                // The column that the line stands in: as far as the lines above and below it go.
                let (mut a, mut b) = (x0, x1);
                for links in [&self.up, &self.down] {
                    let mut at = i;
                    for _ in 0..4 {
                        let Some(next) = links[at] else { break };
                        if (place(next).y - y).abs() > 8.0 * pitch {
                            break;
                        }
                        (a, b) = (a.min(place(next).x0), b.max(place(next).x1));
                        at = next;
                    }
                }
                f[is::HEIGHT] = h / height;
                f[is::WEIGHT] = weights[i];
                f[is::SLANT] = self.mean(i, |word| word.style.slant as f64);
                let is_bold =
                    |word: &crate::page::Word| word.style.weight as f64 > 1.25 * self.weight;
                let bold = line.words.iter().filter(|word| is_bold(word)).count();
                f[is::BOLD_WORDS] = share(bold, line.words.len());
                f[is::FIRST_BOLD] = flag(
                    line.words.first().is_some_and(is_bold)
                        && !line.words.last().is_some_and(is_bold),
                );
                f[is::GAP_UP] = up.map_or(FAR, |j| ((y - place(j).y) / pitch).min(FAR));
                f[is::GAP_DOWN] = down.map_or(FAR, |j| ((place(j).y - y) / pitch).min(FAR));
                let sides = [
                    (
                        up,
                        is::HEIGHT_UP,
                        is::WEIGHT_UP,
                        is::LEFT_TO_UP,
                        is::RIGHT_TO_UP,
                        is::NUMBER_UP,
                    ),
                    (
                        down,
                        is::HEIGHT_DOWN,
                        is::WEIGHT_DOWN,
                        is::LEFT_TO_DOWN,
                        is::RIGHT_TO_DOWN,
                        is::NUMBER_DOWN,
                    ),
                ];
                for (other, to_height, to_weight, to_left, to_right, to_number) in sides {
                    if let Some(j) = other {
                        f[to_height] = place(j).height / h;
                        f[to_weight] = weights[j] - weights[i];
                        f[to_left] = ((x0 - place(j).x0) / height).clamp(-40.0, 40.0);
                        f[to_right] = ((x1 - place(j).x1) / height).clamp(-40.0, 40.0);
                        f[to_number] = numbers[j] as f64;
                    }
                }
                f[is::WIDE] = (x1 - x0) / (b - a).max(1e-3);
                f[is::INDENT] = (x0 - a) / height;
                f[is::SLACK] = (b - x1) / height;
                f[is::OFF_CENTER] = ((x0 + x1) - (a + b)).abs() / height;
                f[is::LENGTH] = (x1 - x0) / height;
                f[is::CHARACTERS] = text.chars().count() as f64;
                f[is::WORDS] = line.words.len() as f64;
                let count = |is: fn(char) -> bool| {
                    share(text.chars().filter(|&c| c != ' ' && is(c)).count(), self.totals[i])
                };
                f[is::DIGITS] = count(|c| c.is_ascii_digit());
                f[is::CAPITALS] = count(|c| c.is_ascii_uppercase());
                f[is::SIGNS] = count(|c| !c.is_alphanumeric());
                let spaces: Vec<(f64, usize)> = line
                    .words
                    .windows(2)
                    .map(|pair| (pair[1].extent.0 - pair[0].extent.1, 1))
                    .collect();
                if !spaces.is_empty() {
                    let largest = spaces.iter().fold(f64::NEG_INFINITY, |a, space| a.max(space.0));
                    f[is::LARGEST_SPACE] = largest / h;
                    f[is::USUAL_SPACE] = middle(&spaces) / h;
                }
                let beside = &self.beside[i];
                f[is::IN_ROW] = beside.len() as f64;
                (f[is::GAP_LEFT], f[is::GAP_RIGHT]) = (40.0, 40.0);
                for &j in beside {
                    if place(j).x1 <= x0 + 0.5 * h {
                        f[is::GAP_LEFT] = f[is::GAP_LEFT].min((x0 - place(j).x1) / height);
                    }
                    if place(j).x0 >= x1 - 0.5 * h {
                        f[is::GAP_RIGHT] = f[is::GAP_RIGHT].min((place(j).x0 - x1) / height);
                    }
                }
                f[is::TOP] = (y - top) / (bottom - top).max(1e-3);
                f[is::LEFT] = (x0 - left) / (right - left).max(1e-3);
                f[is::RIGHT] = (x1 - left) / (right - left).max(1e-3);
                (f[is::RULE_ABOVE], f[is::RULE_BELOW], f[is::RULES_BESIDE]) = self.rules(i);
                f[is::BULLET] = flag(start.chars().next().is_some_and(|c| is_bullet(c)));
                f[is::NUMBER] = numbers[i] as f64;
                f[is::CAPTION] = flag(is_caption(start));
                f[is::TITLE] = flag(is_title(text));
                f[is::END] = end_mark(text) as f64;
                f[is::SMALL_START] = flag(starts(text, 'a'..='z'));
                f[is::CAPITAL_START] = flag(starts(text, 'A'..='Z'));
                f[is::LEADER] = flag(text.contains("...."));
                f[is::HEAD] = line.kind as usize as f64;
                let near = |&j: &usize| (place(j).y - y).abs() < 5.0 * pitch;
                let count_near = (0..n).filter(near).count();
                let cells = (0..n).filter(near).filter(|&j| is_cell[j]).count();
                f[is::ROWS_OF_CELLS] = share(cells, count_near);
                let same = (0..n).filter(near).filter(|&j| (place(j).x0 - x0).abs() < 0.3 * height);
                f[is::SAME_LEFT] = share(same.count(), count_near);
                f[is::FIRST_OF_BLOCK] = flag(i == 0 || lines[i - 1].block != line.block);
                f[is::LAST_OF_BLOCK] = flag(i == n - 1 || lines[i + 1].block != line.block);
                f[is::BLOCK_LINES] = block_size(line.block) as f64;
                let sum = line.words.iter().fold(0.0, |sum, word| sum + word.confidence as f64);
                f[is::CONFIDENCE] = sum / line.words.len() as f64;
                f[is::END_UP] = up.map_or(0, |j| end_mark(&lines[j].text)) as f64;
                f[is::SMALL_DOWN] = flag(down.is_some_and(|j| starts(&lines[j].text, 'a'..='z')));
                f[is::PITCH] = pitch / height;
                f[is::COLUMNS] = (right - left) / (b - a).max(1e-3);

                (f[is::PICTURE_ABOVE], f[is::PICTURE_BELOW]) = (FAR, FAR);
                let center = (x0 + x1) / 2.0;
                for p in &self.pictures {
                    if p.x0 < center && center < p.x1 && p.y0 < y && y < p.y1 {
                        f[is::PICTURE] = f[is::PICTURE].max(p.level);
                        let size = (p.x1 - p.x0) * (p.y1 - p.y0) / area;
                        f[is::PICTURE_SIZE] = f[is::PICTURE_SIZE].max(size);
                    }
                    if p.x1.min(x1) - p.x0.max(x0) > 0.5 * (p.x1 - p.x0).min(x1 - x0) {
                        if p.y1 <= y {
                            f[is::PICTURE_ABOVE] = f[is::PICTURE_ABOVE].min((y - p.y1) / pitch);
                        }
                        if p.y0 >= y {
                            f[is::PICTURE_BELOW] = f[is::PICTURE_BELOW].min((p.y0 - y) / pitch);
                        }
                    }
                }
                let run = first[i];
                let run_start = self.words[run].first().copied().unwrap_or("");
                f[is::RUN_LINE] = ((y - place(run).y) / pitch).min(40.0);
                f[is::RUN_LINES] =
                    first.iter().filter(|&&other| other == run).count().min(60) as f64;
                f[is::RUN_BULLET] = flag(run_start.chars().next().is_some_and(is_bullet));
                f[is::RUN_NUMBER] = numbers[run] as f64;
                f[is::RUN_CAPTION] = flag(is_caption(run_start));
                f[is::RUN_INDENT] = ((x0 - place(run).x0) / height).clamp(-40.0, 40.0);
                // The frame with the most rules around the line.
                (f[is::FRAME_ABOVE], f[is::FRAME_BELOW]) = (FAR, FAR);
                for frame in &frames {
                    let count = frame.places.len();
                    let (top, bottom) = (frame.places[0], frame.places[count - 1]);
                    let is_beside = frame.from < center && center < frame.to;
                    let is_inside = is_beside && top < y && y < bottom;
                    if is_inside && count as f64 > f[is::FRAME_RULES] {
                        f[is::FRAME_RULES] = count as f64;
                        f[is::FRAME_ABOVE] = (y - top) / pitch;
                        f[is::FRAME_BELOW] = (bottom - y) / pitch;
                        f[is::FRAME_WIDE] = (frame.to - frame.from) / (right - left).max(1e-3);
                    }
                }
                f
            })
            .collect()
    }

    /// Of the words of a line, where long ones count more.
    fn mean(&self, i: usize, value: impl Fn(&crate::page::Word) -> f64) -> f64 {
        let words = self.page.lines[i].words.iter().zip(&self.letters[i]);
        words.fold(0.0, |sum, (word, &count)| sum + value(word) * count as f64)
            / self.totals[i] as f64
    }

    /// Level rules that start and end at the same places, as those of a table do.
    fn frames(&self) -> Vec<Frame> {
        let near = 0.7 * self.height;
        let mut rules: Vec<&Rule> = self.page.rules.iter().filter(|rule| rule.is_level).collect();
        rules.sort_by(|a, b| a.at.total_cmp(&b.at));
        let mut frames: Vec<Frame> = Vec::new();
        for rule in &rules {
            let (from, to, at) = (rule.from, rule.to, rule.at);
            if to - from < 5.0 * self.height {
                continue;
            }
            let place = frames
                .iter()
                .position(|f| (f.from - from).abs() < near && (f.to - to).abs() < near);
            let Some(place) = place else {
                frames.push(Frame { from, to, places: vec![at] });
                continue;
            };
            // Both edges of a thick rule count as one.
            let places = &mut frames[place].places;
            if at - places[places.len() - 1] > 0.5 * near {
                places.push(at);
            }
        }
        frames.retain(|frame| frame.places.len() > 1);
        for frame in &mut frames {
            self.add_broken(frame, &rules);
        }
        frames
    }

    /// Adds the rules to a frame of which letters that touch them leave only pieces.
    fn add_broken(&self, frame: &mut Frame, rules: &[&Rule]) {
        let near = 0.7 * self.height;
        let mut first = 0;
        for (last, rule) in rules.iter().enumerate() {
            if rule.at - rules[first].at > 0.15 * self.height {
                first = last;
            }
            let (mut from, mut to, mut length) = (f64::INFINITY, f64::NEG_INFINITY, 0.0);
            for piece in &rules[first..last + 1] {
                if piece.from > frame.from - near && piece.to < frame.to + near {
                    (from, to) = (from.min(piece.from), to.max(piece.to));
                    length += piece.to - piece.from;
                }
            }
            let is_whole = from < frame.from + near && to > frame.to - near;
            let is_new = frame.places.iter().all(|place| (rule.at - place).abs() > 0.5 * near);
            if is_whole && is_new && length > 0.5 * (frame.to - frame.from) {
                frame.places.push(rule.at);
            }
        }
        frame.places.sort_by(f64::total_cmp);
    }

    /// How far the next level rules above and below a line are, and how many upright ones stand
    /// beside it.
    fn rules(&self, i: usize) -> (f64, f64, f64) {
        let Box { x0, x1, y, height: h } = self.page.lines[i].place;
        let (mut above, mut below, mut beside) = (FAR, FAR, 0usize);
        for rule in &self.page.rules {
            if rule.is_level {
                if rule.to.min(x1) - rule.from.max(x0) < 0.5 * (x1 - x0) {
                    continue;
                }
                if rule.at < y {
                    above = above.min((y - rule.at) / self.pitch);
                } else {
                    below = below.min((rule.at - y) / self.pitch);
                }
            } else if rule.from < y && y < rule.to {
                let is_inside = x0 + 0.3 * h < rule.at && rule.at < x1 - 0.3 * h;
                beside += !is_inside as usize;
            }
        }
        (above, below, beside.min(9) as f64)
    }

    /// Scores for each line, that go by its features and those of its neighbors, and also by first
    /// guesses if there are some.
    fn guess(
        &self,
        forest: &Forest,
        own: &[Features],
        guesses: &[[i32; KINDS]],
    ) -> Vec<[i32; KINDS]> {
        let n = own.len();
        let mut all: Vec<f32> = Vec::with_capacity(SECOND);
        (0..n)
            .map(|i| {
                let next = Some(i + 1).filter(|&next| next < n);
                let neighbors = [self.up[i], self.down[i], i.checked_sub(1), next];
                all.clear();
                all.extend(own[i].iter().map(|&value| value as f32));
                for other in neighbors {
                    match other {
                        Some(j) => all.extend(SHARED.iter().map(|&k| own[j][k] as f32)),
                        None => all.extend([-1.0; SHARED.len()]),
                    }
                }
                if !guesses.is_empty() {
                    all.extend(guesses[i].iter().map(|&score| score as f32));
                    for other in neighbors {
                        match other {
                            Some(j) => all.extend(guesses[j].iter().map(|&score| score as f32)),
                            None => all.extend([0.0; KINDS]),
                        }
                    }
                }
                let mut scores = [0; KINDS];
                scores.copy_from_slice(&forest.scores(&all));
                relative(&mut scores);
                scores
            })
            .collect()
    }

    /// What tells whether line `j`, which follows line `i`, belongs to it.
    fn pair(&self, own: &[Features], guesses: &[[i32; KINDS]], i: usize, j: usize) -> Vec<f32> {
        let (one, two) = (&self.page.lines[i], &self.page.lines[j]);
        let (a, b) = (one.place, two.place);
        let beside: [f64; BESIDE] = [
            (b.y - a.y) / self.pitch,
            (b.x0 - a.x0) / self.height,
            (b.x1 - a.x1) / self.height,
            (b.x0 - a.x1) / self.height,
            b.height / a.height,
            flag(one.block == two.block),
            own[j][is::WEIGHT] - own[i][is::WEIGHT],
        ];
        let mut all: Vec<f32> = Vec::with_capacity(PAIR);
        all.extend(beside.iter().map(|&value| value as f32));
        for line in [i, j] {
            all.extend(PAIR_SHARED.iter().map(|&k| own[line][k] as f32));
        }
        for line in [i, j] {
            all.extend(guesses[line].iter().map(|&score| score as f32));
        }
        all
    }
}

/// Level rules with the same ends.
struct Frame {
    from: f64,
    to: f64,
    /// Their heights on the page, from top to bottom.
    places: Vec<f64>,
}

/// Consecutive body lines from the first to the last one, by their numbers in the body.
#[derive(Clone, Copy)]
struct Piece {
    first: usize,
    last: usize,
}

/// The units that a first look finds on a page.
struct Around<'a> {
    sheet: &'a Sheet<'a>,
    body: &'a [usize],
    guesses: &'a [[i32; KINDS]],
    /// For each line but the last the score that the next one goes on with it.
    scores: &'a [i32],
    /// For each line the unit that it is in.
    units: Vec<Piece>,
}

impl<'a> Around<'a> {
    fn new(
        sheet: &'a Sheet<'a>,
        body: &'a [usize],
        guesses: &'a [[i32; KINDS]],
        scores: &'a [i32],
    ) -> Around<'a> {
        let mut units = Vec::with_capacity(body.len());
        let mut first = 0;
        for at in 0..body.len() {
            if at + 1 == body.len() || scores[at] <= 0 {
                units.resize(at + 1, Piece { first, last: at });
                first = at + 1;
            }
        }
        Around { sheet, body, guesses, scores, units }
    }

    /// Adds what is known of the units that end with the body line `at` and start after it. Where
    /// both lines are in one unit, its two pieces count.
    fn add(&self, at: usize, all: &mut Vec<f32>) {
        let one = Piece { first: self.units[at].first, last: at };
        let two = Piece { first: at + 1, last: self.units[at + 1].last };
        let score = |at: usize| self.scores.get(at).map_or(NOTHING, |&score| score as f32);
        let before = |steps: usize| at.checked_sub(steps).map_or(NOTHING, score);
        all.extend([before(2), before(1), score(at), score(at + 1), score(at + 2)]);
        all.push(one.first.checked_sub(1).map_or(NOTHING, score));
        all.push(score(two.last));
        for piece in [one, two] {
            let inside = &self.scores[piece.first..piece.last];
            all.push(inside.iter().min().map_or(NOTHING, |&score| score as f32));
        }
        all.push((one.last - one.first + 1) as f32);
        all.push((two.last - two.first + 1) as f32);
        self.add_places(one, two, all);
        self.add_guess(Some(one), all);
        self.add_guess(Some(two), all);
        self.add_guess(one.first.checked_sub(1).map(|last| self.units[last]), all);
        self.add_guess(self.units.get(two.last + 1).copied(), all);
    }

    fn lines(&self, piece: Piece) -> impl DoubleEndedIterator<Item = Box> + '_ {
        self.body[piece.first..piece.last + 1].iter().map(|&i| self.sheet.page.lines[i].place)
    }

    fn add_places(&self, one: Piece, two: Piece, all: &mut Vec<f32>) {
        let wide = self.sheet.height.max(1e-3);
        let mut sides = [(f64::INFINITY, f64::NEG_INFINITY); 2];
        for (side, piece) in sides.iter_mut().zip([one, two]) {
            for line in self.lines(piece) {
                *side = (side.0.min(line.x0), side.1.max(line.x1));
            }
        }
        let [(left, right), (other_left, other_right)] = sides;
        let bottom = self.lines(one).fold(f64::NEG_INFINITY, |y, line| y.max(line.y));
        let top = self.lines(two).next().map_or(0.0, |line| line.y);
        // How many of the next lines share a side or their middle with one of the last lines.
        let (mut shared, mut count) = (0usize, 0usize);
        for next in self.lines(two).take(NEAREST) {
            let mut least = f64::INFINITY;
            for last in self.lines(one).rev().take(NEAREST) {
                let middle = (next.x0 + next.x1) / 2.0 - (last.x0 + last.x1) / 2.0;
                let off = (next.x0 - last.x0).abs().min((next.x1 - last.x1).abs());
                least = least.min(off.min(middle.abs()));
            }
            shared += (least < 0.4 * wide) as usize;
            count += 1;
        }
        let places = [
            (other_left - left) / wide,
            (other_right - right) / wide,
            (other_right - other_left) / (right - left).max(wide),
            (top - bottom) / wide,
            shared as f64 / count as f64,
        ];
        all.extend(places.iter().map(|&value| value as f32));
    }

    /// What tells the kind of a unit: the mean guesses for its lines and for those of the two units
    /// before and after it, its first line, and its size.
    fn look(&self, units: &[Piece], at: usize, own: &[Features]) -> Vec<f32> {
        let mut all = Vec::with_capacity(KIND);
        for near in 0..5 {
            let place = (at + near).checked_sub(2);
            self.add_guess(place.and_then(|place| units.get(place).copied()), &mut all);
        }
        let unit = units[at];
        all.extend(own[self.body[unit.first]].iter().map(|&value| value as f32));
        let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut top, mut bottom) = (f64::INFINITY, f64::NEG_INFINITY);
        for line in self.lines(unit) {
            (left, right) = (left.min(line.x0), right.max(line.x1));
            (top, bottom) = (top.min(line.y), bottom.max(line.y));
        }
        let height = self.sheet.height.max(1e-3);
        all.push((unit.last - unit.first + 1) as f32);
        all.extend([((right - left) / height) as f32, ((bottom - top) / height) as f32]);
        all
    }

    /// Adds the mean guess of a piece for each kind.
    fn add_guess(&self, piece: Option<Piece>, all: &mut Vec<f32>) {
        let Some(piece) = piece else {
            all.extend([NOTHING; KINDS]);
            return;
        };
        let mut sums = [0i64; KINDS];
        for &i in &self.body[piece.first..piece.last + 1] {
            for (sum, &score) in sums.iter_mut().zip(&self.guesses[i]) {
                *sum += score as i64;
            }
        }
        let count = (piece.last - piece.first + 1) as f64;
        all.extend(sums.iter().map(|&sum| (sum as f64 / count) as f32));
    }
}

fn is_bullet(c: char) -> bool {
    BULLETS.contains(c)
}
