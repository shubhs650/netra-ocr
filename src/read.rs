// SPDX-License-Identifier: Apache-2.0

//! Reads a page: from grey pixels to text in reading order. docs/PIPELINE.md explains the steps.

use crate::choose::Chooser;
use crate::clean::{Image, Ink, halve};
use crate::ctc::{Char, Decoder, Span};
use crate::cut::{Cutter, Frame, LINE_HEIGHT, Place, finder_scale, widen};
use crate::dashes::reach_dashes;
use crate::devanagari::{self, HOOK, LONG, SPACED, has_headline, is_devanagari, is_in_word, spell};
use crate::heads::{find_kinds, mark_heads, upright_boxes};
use crate::hyphens::mark_joints;
use crate::langid::{Evidence, Languages, respelled};
use crate::language::{Classes, Language};
use crate::lines::{Fit, Lines};
use crate::lists::Look;
use crate::look::{Looker, Rule, Style, Tiles, find_rules};
use crate::margin::without_line_numbers;
use crate::net::{Net, Workspace};
use crate::order::{Box, Extent, LONGEST_LABEL, Piece, order, split_lines};
use crate::page::{Bounds, GreyPage, Line, PageText, Word, join};
use crate::sideways::{find_sideways, is_suspect};
use crate::sight::{Eyes, Pose};
use crate::skew::{SLOPE_UNITS, Skew, Turn, find_turn};
use crate::tensor::{Plane, Shades, Tensor};
use crate::weights::{Error, File};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, RwLock, RwLockWriteGuard};
use std::time::Instant;

/// Positions on a page up to this size fit 16 bits before the point and 16 after it.
const LARGEST_SIDE: usize = 16_000;
const USUAL_DPI: usize = 200;
/// Nobody can read text at less than this, so a page that claims it is wrong.
const LEAST_DPI: usize = 50;
/// Lines that tell whether the page is turned right.
const PROBES: usize = 6;
/// The probes' length, in heights, if there is a choice.
const PROBE_LENGTH: f64 = 15.0;
/// Upright text reads with at least this mean confidence. Below it, the reader also tries the
/// page upside down, and maybe after a quarter turn.
const SURE: f32 = 0.9;
/// Single lines in Devanagari have at least this mean confidence, and so has a page that isn't in
/// English with the readers of English. Handwriting has less, and can look like any language.
const LIKELY: f32 = 0.75;
/// The page is upside down if the probes read better so, by more than this. That is a sum of
/// confidences above `LEAST_CERTAIN`, so a few letters of one word aren't enough.
const FLIPPED: f32 = 1.0;
/// If the two sums differ by less than this, more lines have to tell.
const PLAIN: f32 = 5.0;
/// A page that may have large letters is tried again at a quarter of its size, unless that is too
/// small to have text.
const SMALLER: usize = 4;
const LEAST_SIDE: usize = 16;
/// The height of large letters' lines, at 200 dpi.
const LARGE: f64 = 80.0;
/// Characters in the probes.
const FEW: usize = 10;
/// Lines of a page of usual text.
const MANY: usize = 20;
/// Lines with less than this mean confidence are mostly specks, pictures or the page behind.
const LEAST_CERTAIN: f32 = 0.6;
/// A line with a character of less confidence than this goes to the careful reader too.
const UNSURE: f32 = 0.9;
/// Where the careful reader's mean confidence is less than this, and the first reader disagrees, it
/// also reads the line a little wider.
const HARD: f32 = 0.95;
/// `widen` makes a line this much wider.
const WIDER: f32 = 9.0 / 8.0;

/// All models. The threads share them.
pub struct Models {
    finder: Net,
    english: Reader,
    careful: Option<Net>,
    helper: Option<Helper>,
    /// For the other languages in Latin script, and for Hindi, if they are there.
    latin: Option<Later>,
    devanagari: Option<Later>,
    languages: Option<Languages>,
    /// The language of all pages, or nothing if each page has to tell.
    wanted: String,
    /// The networks that find regions and tables, if they are there.
    eyes: Option<Eyes>,
    /// Whether pages come with their ruled lines, regions and tables, and words with their style. That
    /// takes longer.
    pub sees_look: bool,
}

/// Which readers read a line.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Set {
    #[default]
    English,
    /// The other languages in that script.
    Latin,
    /// The same, but without the careful reader and the helper. For a few names, they aren't worth
    /// their time and memory.
    LatinAlone,
    Devanagari,
}

/// What reads the lines of some languages.
struct Reader {
    net: Net,
    charset: Vec<char>,
    /// Whether its classes are the shapes of Devanagari.
    is_shaped: bool,
    /// Accents on capitals stand above a line's box, so some readers see so many rows more there.
    rise: usize,
}

/// A language model that helps with doubtful lines, and what it knows of the readers' classes.
struct Helper {
    language: Language,
    classes: Classes,
}

fn check(holds: bool, message: &'static str) -> Result<(), Error> {
    if holds { Ok(()) } else { Err(Error(message)) }
}

/// A reader whose steps have a score for the blank and for each of the characters.
fn new_reader(file: &File, characters: usize) -> Result<Net, Error> {
    let net = Net::new(file)?;
    let is_whole = net.output_channels() % (characters + 1) == 0;
    check(is_whole, "reader: its scores don't match its charset")?;
    Ok(net)
}

/// How many rows more a reader sees above a line's box, and its characters.
fn view(file: &File) -> Result<(usize, Vec<char>), Error> {
    let Some(charset) = file.text("charset") else {
        return Err(Error("reader: the weights file has no charset"));
    };
    let rise = file.text("rise").map_or(Some(0), |rise| rise.parse().ok());
    let Some(rise) = rise.filter(|&rise| rise < LINE_HEIGHT) else {
        return Err(Error("reader: its rise is no number of rows"));
    };
    Ok((rise, charset.chars().collect()))
}

impl Reader {
    /// Loads `reader.ntr`.
    fn load(folder: &str) -> Result<Reader, Error> {
        let file = File::read(&format!("{}/reader.ntr", folder))?;
        let (rise, charset) = view(&file)?;
        let net = new_reader(&file, charset.len())?;
        let is_shaped = charset.contains(&HOOK);
        Ok(Reader { net, charset, is_shaped, rise })
    }

    /// Loads `careful.ntr` if it is there: a larger reader, which reads the lines again that this one
    /// is unsure of.
    fn careful(&self, folder: &str) -> Result<Option<Net>, Error> {
        let path = format!("{}/careful.ntr", folder);
        if !is_there(&path) {
            return Ok(None);
        }
        let file = File::read(&path)?;
        let (rise, charset) = view(&file)?;
        let is_same = rise == self.rise && charset == self.charset;
        check(is_same, "careful: its charset or its rise is not the reader's")?;
        new_reader(&file, charset.len()).map(Some)
    }

    /// Loads `language.nlm` if it is there.
    fn helper(&self, folder: &str) -> Result<Option<Helper>, Error> {
        let path = format!("{}/language.nlm", folder);
        if !is_there(&path) {
            return Ok(None);
        }
        let language = Language::read(&path)?;
        let classes = language.classes(&self.charset);
        Ok(Some(Helper { language, classes }))
    }
}

/// The readers of other languages are only loaded once a line needs them, so that English ones don't
/// wait for that. The helper of those in Latin script takes several times as much memory, and waits
/// for a whole page.
struct Later {
    folder: String,
    reader: OnceLock<Result<Reader, Error>>,
    careful: OnceLock<Result<Option<Net>, Error>>,
    helper: OnceLock<Result<Option<Helper>, Error>>,
}

impl Later {
    /// Those in the folder, if it is there.
    fn new(folder: String) -> Option<Later> {
        is_there(&folder).then(|| Later {
            folder,
            reader: OnceLock::new(),
            careful: OnceLock::new(),
            helper: OnceLock::new(),
        })
    }

    fn reader(&self) -> Result<&Reader, &Error> {
        self.reader.get_or_init(|| Reader::load(&self.folder)).as_ref()
    }

    fn careful(&self) -> Option<&Net> {
        let load = || self.reader().map_err(|error| *error)?.careful(&self.folder);
        self.careful.get_or_init(load).as_ref().ok()?.as_ref()
    }

    fn helper(&self) -> Option<&Helper> {
        let load = || self.reader().map_err(|error| *error)?.helper(&self.folder);
        self.helper.get_or_init(load).as_ref().ok()?.as_ref()
    }

    fn failure(&self) -> Option<&Error> {
        let of_reader = self.reader.get().and_then(|reader| reader.as_ref().err());
        let of_careful = || self.careful.get()?.as_ref().err();
        of_reader.or_else(of_careful).or_else(|| self.helper.get()?.as_ref().err())
    }
}

fn is_there(path: &str) -> bool {
    std::fs::metadata(path).is_ok()
}

impl Models {
    /// Loads `finder.ntr` and the readers of English and, from the folders `latin` and `devanagari` in
    /// it, those of other languages if they are there.
    pub fn load(folder: &str) -> Result<Models, Error> {
        Models::load_for(folder, "")
    }

    /// Loads what pages in a language need, such as "de". If it is empty, each page has to tell.
    pub fn load_for(folder: &str, language: &str) -> Result<Models, Error> {
        let finder = Net::new(&File::read(&format!("{}/finder.ntr", folder))?)?;
        check(finder.output_channels() == 3, "finder: it should give 3 maps")?;
        let english = Reader::load(folder)?;
        let careful = english.careful(folder)?;
        let helper = english.helper(folder)?;
        let mut models = Models {
            finder,
            english,
            careful,
            helper,
            latin: None,
            devanagari: None,
            languages: None,
            wanted: String::from(language),
            eyes: Eyes::load(folder)?,
            sees_look: false,
        };
        let is_ours = devanagari::LANGUAGES.contains(&language);
        if language.is_empty() || is_ours {
            models.devanagari = Later::new(format!("{}/devanagari", folder));
        }
        if language != "en" && !is_ours {
            models.latin = Later::new(format!("{}/latin", folder));
        }
        if let Some(latin) = &models.latin {
            models.languages = Some(Languages::read(&format!("{}/languages.nli", latin.folder))?);
        }
        let is_known = match language {
            "" | "en" => true,
            _ if is_ours => models.devanagari.is_some(),
            _ => models.languages.as_ref().is_some_and(|languages| languages.has(language)),
        };
        check(is_known, "there are no models for this language")?;
        if !language.is_empty() {
            models.careful(models.first_set());
            models.helper(models.first_set());
        }
        match models.failure() {
            Some(error) => Err(*error),
            None => Ok(models),
        }
    }

    /// Why the readers of other languages don't load, if a page has needed them. The ones of English
    /// have read it instead.
    pub fn failure(&self) -> Option<&Error> {
        [&self.latin, &self.devanagari].into_iter().flatten().find_map(Later::failure)
    }

    /// The short names of the languages that these models can read.
    pub fn languages(&self) -> Vec<String> {
        let english = || vec![String::from("en")];
        let latin = self.languages.as_ref();
        let mut names = latin.map_or_else(english, |languages| languages.names().to_vec());
        if self.devanagari.is_some() {
            names.extend(devanagari::LANGUAGES.iter().map(|name| String::from(*name)));
        }
        names
    }

    /// Where the readers of a set are, if they load.
    fn later(&self, set: Set) -> Option<&Later> {
        let later = match set {
            Set::English => None,
            Set::Latin | Set::LatinAlone => self.latin.as_ref(),
            Set::Devanagari => self.devanagari.as_ref(),
        };
        later.filter(|later| later.reader().is_ok())
    }

    /// What reads the lines of a set. If its readers don't load, those of English have to.
    fn reader(&self, set: Set) -> &Reader {
        self.later(set).and_then(|later| later.reader().ok()).unwrap_or(&self.english)
    }

    /// What reads its doubtful lines again.
    fn careful(&self, set: Set) -> Option<&Net> {
        match self.later(set) {
            Some(_) if set == Set::LatinAlone => None,
            Some(later) => later.careful(),
            None => self.careful.as_ref(),
        }
    }

    /// What reads a page's first lines.
    fn first_set(&self) -> Set {
        match self.wanted.as_str() {
            "" | "en" => Set::English,
            wanted if devanagari::LANGUAGES.contains(&wanted) => Set::Devanagari,
            _ => Set::Latin,
        }
    }

    /// Whether each page has to tell if it is in Devanagari.
    fn looks_for_hindi(&self) -> bool {
        self.wanted.is_empty() && self.devanagari.is_some()
    }

    /// What helps those readers.
    fn helper(&self, set: Set) -> Option<&Helper> {
        match self.later(set) {
            Some(_) if set == Set::LatinAlone => None,
            Some(later) => later.helper(),
            None => self.helper.as_ref(),
        }
    }

    fn is_foreign(&self, readings: &[Reading]) -> bool {
        let Some(languages) = &self.languages else { return false };
        languages.is_foreign(&evidence(languages, readings))
    }

    /// Whether a single line is in another language, or has names from one. Formulas can look like
    /// that too, but have fewer letters.
    fn is_odd(&self, line: &Reading) -> bool {
        let seen = line.chars.iter().filter(|char| !char.char.is_whitespace()).count();
        let letters = seen - line.signs().count();
        10 * letters >= 7 * seen && self.is_foreign(std::slice::from_ref(line))
    }

    /// The language of a page with these lines.
    fn language_of<L: Iterator<Item = char>>(&self, lines: impl Fn() -> Vec<L>) -> String {
        if !self.wanted.is_empty() {
            return self.wanted.clone();
        }
        let count = |test: &dyn Fn(char) -> bool| -> usize {
            lines().into_iter().map(|line| line.filter(|&char| test(char)).count()).sum()
        };
        if count(&is_devanagari) > count(&|char| char.is_ascii_alphabetic()) {
            return String::from(devanagari::language_of(lines()));
        }
        let Some(languages) = &self.languages else { return String::new() };
        let mut evidence = Evidence::default();
        lines().into_iter().for_each(|line| languages.add(line, &mut evidence));
        String::from(languages.name(&evidence))
    }

    /// The language model for pages in a language. That of Devanagari knows shapes, and not text.
    fn language_model(&self, name: &str) -> Option<&Language> {
        let set = match name {
            "" | "en" => Set::English,
            _ if devanagari::LANGUAGES.contains(&name) => return None,
            _ => Set::Latin,
        };
        self.helper(set).map(|helper| &helper.language)
    }
}

/// The characters of all lines with text.
fn lines_with_text(readings: &[Reading]) -> Vec<impl Iterator<Item = char>> {
    let some = readings.iter().filter(|reading| reading.is_text());
    some.map(|reading| reading.chars.iter().map(|char| char.char)).collect()
}

/// What the letters of all lines with text say about their language.
fn evidence(languages: &Languages, readings: &[Reading]) -> Evidence {
    let mut evidence = Evidence::default();
    lines_with_text(readings).into_iter().for_each(|line| languages.add(line, &mut evidence));
    evidence
}

/// The steps that `PageWork` counts the time of.
pub const STAGES: [&str; 10] = [
    "clean",
    "turn",
    "scale",
    "find lines",
    "fit boxes",
    "cut",
    "read lines",
    "decode",
    "order",
    "look",
];

/// One worker's memory. It grows to what the largest page needs, and is then reused.
#[derive(Default)]
pub struct PageWork {
    share: Share,
    skew: Skew,
    cutter: Cutter,
    /// The page as the finder sees it.
    image: Shades,
    finder: Workspace,
    lines: Lines,
    /// A line as the readers see it.
    plane: Plane,
    reader: Workspace,
    careful: Workspace,
    /// The careful reader's first scores, while it reads the line again, and the wider line.
    kept: Tensor,
    wide: Plane,
    decoder: Decoder,
    /// For what the careful reader gives, and for its second reading.
    second: Decoder,
    third: Decoder,
    chooser: Chooser,
    looker: Looker,
    /// Nanoseconds in each of `STAGES`, over all pages.
    pub nanos: [u64; STAGES.len()],
}

impl PageWork {
    pub fn new() -> PageWork {
        PageWork::default()
    }

    pub fn bytes(&self) -> usize {
        let ink = self.share.0.sheet.read().unwrap_or_else(PoisonError::into_inner).ink.bytes();
        ink + self.skew.bytes()
            + self.cutter.bytes()
            + self.image.data.capacity()
            + self.finder.bytes()
            + self.lines.bytes()
            + self.plane.data.capacity() * size_of::<f32>()
            + self.reader.bytes()
            + self.careful.bytes()
            + self.kept.bytes()
            + self.wide.data.capacity() * size_of::<f32>()
            + self.decoder.bytes()
            + self.second.bytes()
            + self.third.bytes()
            + self.chooser.bytes()
            + self.looker.bytes()
    }
}

/// A page whose lines several workers can read. Copies stand for the same page, and its worker
/// uses it for one page after another.
#[derive(Clone, Default)]
pub struct Share(Arc<Shared>);

#[derive(Default)]
struct Shared {
    /// Everyone who reads lines holds this lock for reading, so while they do, neither the ink nor
    /// the places change.
    sheet: RwLock<Sheet>,
    /// The next of the places to read.
    next: AtomicUsize,
    /// What other workers have read, and at which of the places.
    by_others: Mutex<Vec<(usize, Reading)>>,
    has_reading: Condvar,
}

#[derive(Default)]
struct Sheet {
    ink: Ink,
    places: Vec<Place>,
    /// What reads the lines at the places.
    set: Set,
}

impl Shared {
    fn lock(&self) -> RwLockWriteGuard<'_, Sheet> {
        self.sheet.write().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes one of the places. Nobody else gets the same one.
    fn take(&self, sheet: &Sheet) -> Option<(usize, Place)> {
        let i = self.next.fetch_add(1, Ordering::Relaxed);
        sheet.places.get(i).map(|&place| (i, place))
    }

    /// Waits until other workers have read `count` lines, and collects them.
    fn collect(&self, count: usize, readings: &mut [Reading]) {
        let mut by_others = self.by_others.lock().unwrap_or_else(PoisonError::into_inner);
        while by_others.len() < count {
            by_others = self.has_reading.wait(by_others).unwrap_or_else(PoisonError::into_inner);
        }
        for (i, reading) in by_others.drain(..) {
            readings[i] = reading;
        }
    }
}

/// Reads lines of another worker's page until none are left.
pub fn help(models: &Models, share: &Share, work: &mut PageWork) {
    let shared = &share.0;
    // If the page's worker has the lock, these lines are read already.
    let Ok(sheet) = shared.sheet.try_read() else { return };
    let mut watch = Watch(Instant::now());
    while let Some((i, place)) = shared.take(&sheet) {
        let reading = read_line(models, &sheet, &place, work, &mut watch);
        shared.by_others.lock().unwrap_or_else(PoisonError::into_inner).push((i, reading));
        shared.has_reading.notify_one();
    }
}

/// Reads the lines at `places` of the shared page, together with those who follow the `call`.
fn read_lines(
    models: &Models,
    share: &Share,
    (places, set): (Vec<Place>, Set),
    work: &mut PageWork,
    call: &impl Fn(&Share),
    watch: &mut Watch,
) -> Vec<Reading> {
    let shared = &share.0;
    let mut readings = Vec::new();
    readings.resize_with(places.len(), Reading::default);
    let mut left = places.len();
    let mut sheet = shared.lock();
    (sheet.places, sheet.set) = (places, set);
    shared.next.store(0, Ordering::Relaxed);
    drop(sheet);
    let sheet = shared.sheet.read().unwrap_or_else(PoisonError::into_inner);
    loop {
        // Workers may have run out of pages since the last line.
        if left > 1 {
            call(share);
        }
        let Some((i, place)) = shared.take(&sheet) else { break };
        readings[i] = read_line(models, &sheet, &place, work, watch);
        left -= 1;
    }
    shared.collect(left, &mut readings);
    readings
}

/// Counts the time between laps.
struct Watch(Instant);

impl Watch {
    fn lap(&mut self, nanos: &mut [u64; STAGES.len()], stage: usize) {
        let now = Instant::now();
        nanos[stage] += (now - self.0).as_nanos() as u64;
        self.0 = now;
    }
}

/// What the reader found in one line.
#[derive(Default)]
struct Reading {
    chars: Vec<Char>,
    words: Vec<Span>,
    /// Of the words, or none.
    styles: Vec<Style>,
    /// The sum of the characters' confidences before the language model's help, and how many.
    certainty: f32,
    count: usize,
    /// Whether it is doubtful, and may be in Devanagari.
    has_headline: bool,
    /// Also with gaps between the letters.
    is_headed: bool,
}

impl Reading {
    fn is_text(&self) -> bool {
        !self.words.is_empty() && self.certainty >= LEAST_CERTAIN * self.count as f32
    }

    /// Whether it has letters in Devanagari.
    fn is_hindi(&self) -> bool {
        self.chars.iter().any(|char| is_in_word(char.char))
    }

    /// Whether it has letters, and none of them are in Devanagari.
    fn is_plain(&self) -> bool {
        !self.is_hindi() && self.chars.iter().any(|char| char.char.is_alphabetic())
    }

    fn is_sure(&self) -> bool {
        self.certainty >= SURE * self.count as f32
    }

    /// Whether it reads at least as well as another reading of its line.
    fn is_better(&self, other: &Reading) -> bool {
        self.certainty * other.count as f32 >= other.certainty * self.count as f32
    }

    /// All that is no letter and no space.
    fn signs(&self) -> impl Iterator<Item = char> {
        let chars = self.chars.iter().map(|char| char.char);
        chars.filter(|char| !char.is_alphabetic() && !char.is_whitespace())
    }

    /// Whether it can tell which way is up. A rule in a chart reads as a sure row of dashes, and also
    /// upside down.
    fn has_letters(&self) -> bool {
        self.chars.iter().any(|char| char.char.is_alphanumeric())
    }
}

/// Whether a line of these is a rule on the page, or a part of one. Text rarely has dashes alone.
fn has_only_dashes(chars: &[Char]) -> bool {
    chars.iter().all(|char| matches!(char.char, '-' | '–' | '—' | '_'))
}

/// The characters in lines with letters.
fn count_telling(readings: &[Reading]) -> usize {
    let some = readings.iter().filter(|reading| reading.has_letters());
    some.map(|reading| reading.count).sum()
}

/// How far the confidences of characters in lines with letters are above those of junk, summed up, and
/// their mean.
fn sum_up(readings: &[Reading]) -> (f32, f32) {
    let some = readings.iter().filter(|reading| reading.has_letters());
    let sum: f32 = some.map(|reading| reading.certainty).sum();
    let count = count_telling(readings) as f32;
    (sum - LEAST_CERTAIN * count, sum / count.max(1.0))
}

/// Finds the lines on a page whose words are known, as from the PDF, and puts these in their
/// places. That gives all that reading gives, but with no wrong letters, and it is faster.
pub fn place_words(
    models: &Models,
    page: GreyPage,
    words: &PageText,
    work: &mut PageWork,
    give_back: &mut dyn FnMut(GreyPage),
) -> PageText {
    read_or_place(models, page, Some(words), work, &|_| (), give_back)
}

/// Reads a page on this thread alone.
pub fn read_page(models: &Models, page: GreyPage, work: &mut PageWork) -> PageText {
    read_shared_page(models, page, work, &|_| (), &mut |_| ())
}

/// Reads a page of any size. A page without pixels, or whose rows aren't all there, has no text.
///
/// It passes a share of the page to `call` before each line, so that others can `help` with it.
/// The text is the same whether they do or not. Once the page's lines are found, `give_back` gets
/// the page, whose memory the next one can use.
pub fn read_shared_page(
    models: &Models,
    page: GreyPage,
    work: &mut PageWork,
    call: &impl Fn(&Share),
    give_back: &mut dyn FnMut(GreyPage),
) -> PageText {
    read_or_place(models, page, None, work, call, give_back)
}

fn read_or_place(
    models: &Models,
    page: GreyPage,
    known: Option<&PageText>,
    work: &mut PageWork,
    call: &impl Fn(&Share),
    give_back: &mut dyn FnMut(GreyPage),
) -> PageText {
    let (w, h) = (page.width, page.height);
    let mut text = PageText { width: w, height: h, ..PageText::default() };
    if !is_whole(&page) {
        give_back(page);
        return text;
    }
    if w.max(h) <= LARGEST_SIDE {
        read_whole(models, page, 1, known, work, call, give_back, &mut text);
        return text;
    }
    let (small, times) = shrink(&page);
    give_back(page);
    read_whole(models, small, times, known, work, call, &mut |_| (), &mut text);
    text
}

/// Whether the page has pixels, and all of them are there.
fn is_whole(page: &GreyPage) -> bool {
    let (w, h) = (page.width, page.height);
    w > 0
        && h > 0
        && page.stride >= w
        && (h - 1)
            .checked_mul(page.stride)
            .and_then(|n| n.checked_add(w))
            .is_some_and(|n| n <= page.pixels.len())
}

/// Halves the page until its sides are short enough. Also returns by how much it is smaller.
fn shrink(page: &GreyPage) -> (GreyPage, usize) {
    let mut times = 1;
    while page.width.max(page.height).div_ceil(times) > LARGEST_SIDE {
        times *= 2;
    }
    let dpi = if page.dpi < LEAST_DPI { USUAL_DPI } else { page.dpi };
    (smaller(page, times, (dpi / times).max(LEAST_DPI)), times)
}

/// The page `times` smaller, which is a power of 2.
fn smaller(page: &GreyPage, times: usize, dpi: usize) -> GreyPage {
    let mut image = Image::default();
    image.reshape(page.height, page.width);
    for y in 0..page.height {
        image.row_mut(y).copy_from_slice(page.row(y));
    }
    for _ in 0..times.ilog2() {
        let mut half = Image::default();
        halve(&image, &mut half);
        image = half;
    }
    GreyPage {
        width: image.w,
        height: image.h,
        stride: image.w,
        dpi,
        pixels: image.data,
        ..GreyPage::default()
    }
}

/// Reads a page whose sides are `times` smaller than those of the page that `text` is for. Known
/// words, whose boxes are in the pixels of that page, take the place of what could be read.
fn read_whole(
    models: &Models,
    page: GreyPage,
    times: usize,
    known: Option<&PageText>,
    work: &mut PageWork,
    call: &impl Fn(&Share),
    give_back: &mut dyn FnMut(GreyPage),
    text: &mut PageText,
) {
    let mut watch = Watch(Instant::now());
    let share = work.share.clone();
    let mut attempt = try_page(models, &share, &page, work, call, &mut watch);
    let (mut times, mut small) = (times, None);
    loop {
        let now = small.as_ref().unwrap_or(&page);
        if !attempt.may_be_large(now.dpi) || now.width.min(now.height) < SMALLER * LEAST_SIDE {
            break;
        }
        let next = smaller(now, SMALLER, USUAL_DPI);
        let second = try_page(models, &share, &next, work, call, &mut watch);
        if second.certainty <= attempt.certainty {
            share.0.lock().ink.read(now);
            watch.lap(&mut work.nanos, 0);
            break;
        }
        (attempt, small, times) = (second, Some(next), times * SMALLER);
    }
    drop(small);
    // From here on, the ink is enough.
    give_back(page);

    let Attempt { mut fits, mut places, sequence, probed, is_flipped, ends, .. } = attempt;
    let (rules, tiles) = (attempt.rules, attempt.tiles);
    let mut readings: Vec<Reading> = Vec::new();
    if let Some(known) = known {
        let sheet = share.0.sheet.read().unwrap_or_else(PoisonError::into_inner);
        let mut words = KnownWord::all(known, times);
        words.retain(|word| word.is_seen(&sheet.ink.levels[0]));
        let owners = owners(&words, &mut fits, &mut places, &attempt.frame, is_flipped);
        readings.extend(places.iter().zip(owners).map(|(place, own)| {
            let own = own.into_iter().map(|i| words[i]).collect();
            known_reading(models, &sheet.ink, place, own, work, &mut watch)
        }));
    } else {
        let others = sequence[probed.len()..].iter().map(|&i| places[i]).collect();
        let others = (others, attempt.set);
        let others = read_lines(models, &share, others, work, call, &mut watch);
        readings.resize_with(fits.len(), Reading::default);
        for (&i, reading) in sequence.iter().zip(probed.into_iter().chain(others)) {
            readings[i] = reading;
        }
        let readings = (&mut readings[..], attempt.set);
        settle_language(models, &share, &places, readings, work, call, &mut watch);
    }
    text.language = models.language_of(|| lines_with_text(&readings));
    if known.is_none() {
        for chars in readings.iter_mut().map(|reading| &mut reading.chars) {
            for i in 0..chars.len() {
                let at = |i: usize| chars.get(i).map_or(' ', |char| char.char);
                let before = [at(i.wrapping_sub(2)), at(i.wrapping_sub(1))];
                chars[i].char = respelled(&text.language, before, at(i), at(i + 1));
            }
        }
    }

    let is_kept = |reading: &Reading| {
        reading.is_text() && (known.is_some() || !has_only_dashes(&reading.chars))
    };
    let mut kept: Vec<usize> = (0..fits.len()).filter(|&i| is_kept(&readings[i])).collect();
    if known.is_none() {
        let is_suspect = |i: &usize| {
            let reading = &readings[*i];
            is_suspect(&reading.chars, reading.certainty / reading.count.max(1) as f32)
        };
        let suspects: Vec<usize> = kept.iter().copied().filter(is_suspect).collect();
        let suspected: Vec<Place> = suspects.iter().map(|&i| places[i]).collect();
        let sheet = share.0.sheet.read().unwrap_or_else(PoisonError::into_inner);
        let found = find_sideways(&sheet.ink.levels[0], &suspected);
        let sideways = suspects.iter().zip(found).filter(|(_, is_found)| *is_found);
        sideways.for_each(|(i, _)| kept.retain(|k| k != i));
    }
    let boxes: Vec<Box> = kept.iter().map(|&i| upright_box(&fits[i], is_flipped)).collect();
    let extents: Vec<Vec<Extent>> =
        kept.iter().zip(&boxes).map(|(&i, b)| extents(&readings[i].words, b, &places[i])).collect();
    // From the first word to the last. The finder's box may reach into the space between columns,
    // so it doesn't count for the order.
    let part = |piece: &Piece| {
        let words = &extents[piece.line][piece.from..piece.to];
        let span = (words[0].0, words[words.len() - 1].1);
        part_of_box(&fits[kept[piece.line]], is_flipped, span)
    };
    let whole = |line: usize| Piece { line, from: 0, to: extents[line].len() };
    let tight: Vec<Box> = (0..kept.len()).map(|line| part(&whole(line))).collect();
    // The rule between two columns can be read as a mark. Then it's part of the space around it.
    let is_rule = |line: usize, word: usize| {
        let reading = &readings[kept[line]];
        known.is_none() && text_of(reading, &reading.words[word]) == "|"
    };
    let mut spaced = extents.clone();
    for (line, words) in spaced.iter_mut().enumerate() {
        for word in 1..words.len() {
            if is_rule(line, word) {
                words[word] = (words[word - 1].1, words[word - 1].1);
            }
        }
    }
    let mut pieces = split_lines(&tight, &spaced);
    for piece in &mut pieces {
        while piece.from < piece.to && is_rule(piece.line, piece.from) {
            piece.from += 1;
        }
        while piece.from < piece.to && is_rule(piece.line, piece.to - 1) {
            piece.to -= 1;
        }
    }
    pieces.retain(|piece| piece.from < piece.to);
    let tight: Vec<Box> = pieces.iter().map(part).collect();
    let is_whole = |piece: &Piece| *piece == whole(piece.line);
    let parts: Vec<Box> = pieces
        .iter()
        .zip(&tight)
        .map(|(piece, &part)| if is_whole(piece) { boxes[piece.line] } else { part })
        .collect();
    let texts: Vec<String> = pieces
        .iter()
        .map(|piece| {
            let reading = &readings[kept[piece.line]];
            let words = &reading.words[piece.from..piece.to];
            words.iter().map(|word| text_of(reading, word)).collect::<Vec<String>>().join(" ")
        })
        .collect();
    let shown: Vec<&str> = texts.iter().map(|text| text.as_str()).collect();
    let kinds = find_kinds(&parts, &shown, ends[1], ends[3]);
    (text.rules, text.tiles, text.ends) = (rules, tiles, ends);
    let (size, turn) = (times as f64, if is_flipped { -1.0 } else { 1.0 });
    text.view = Frame {
        ox: attempt.frame.ox * size,
        oy: attempt.frame.oy * size,
        ux: attempt.frame.ux * size * turn,
        uy: attempt.frame.uy * size * turn,
    };
    let limits = [text.width as i32, text.height as i32];
    let looks: Vec<Look> = texts.iter().map(|text| Look::new(text)).collect();
    for (number, block) in order(&tight, &looks).iter().enumerate() {
        for row in block {
            for (at, &k) in row.iter().enumerate() {
                let (i, words) = (kept[pieces[k].line], pieces[k].from..pieces[k].to);
                let mut line = line(&readings[i], words.clone(), &places[i], number, times, limits);
                line.kind = kinds[k];
                line.place = parts[k];
                for (word, &extent) in line.words.iter_mut().zip(&extents[pieces[k].line][words]) {
                    word.extent = extent;
                }
                // An entry of a contents table is one line, from its number to the page's.
                let is_label = at > 0 && {
                    let label = &parts[row[at - 1]];
                    label.x1 - label.x0 < LONGEST_LABEL * label.height
                };
                match text.lines.last_mut() {
                    Some(left)
                        if at > 0
                            && left.kind == line.kind
                            && (left.leader().1 || is_label && line.leader().0) =>
                    {
                        left.append(line);
                    }
                    _ => text.lines.push(line),
                }
            }
        }
    }
    let boxes: Vec<Box> = text.lines.iter().map(|line| line.place).collect();
    let language = models.language_model(&text.language);
    mark_joints(&mut text.lines, &boxes, language, &text.language);
    watch.lap(&mut work.nanos, 8);
    if let Some(eyes) = models.eyes.as_ref().filter(|_| models.sees_look) {
        let frame = attempt.frame;
        let pose = Pose {
            view: Frame { ux: frame.ux * turn, uy: frame.uy * turn, ..frame },
            turns: attempt.turns + 2 * is_flipped as usize,
            slope: attempt.slope,
            dpi: attempt.dpi,
        };
        let sheet = share.0.sheet.read().unwrap_or_else(PoisonError::into_inner);
        let (image, finder) = (&mut work.image, &mut work.finder);
        let sight = eyes.look(&sheet.ink, pose, &text.lines, &mut work.cutter, image, finder);
        text.sight = Some(Arc::new(sight));
        watch.lap(&mut work.nanos, 9);
    }
    if models.sees_look {
        text.without_numbers = without_line_numbers(text, language).map(Arc::new);
    }
    watch.lap(&mut work.nanos, 8);
}

/// Finds out what `read_page` finds out besides the text, for lines that come from elsewhere and
/// are upright. Without models, a word that a line's end splits always loses its hyphen.
pub fn complete(models: Option<&Models>, page: &mut PageText) {
    let boxes = upright_boxes(page);
    mark_heads(page, &boxes);
    if let Some(models) = models {
        page.language = models.language_of(|| page.lines.iter().map(|l| l.text.chars()).collect());
    }
    let language = models.and_then(|models| models.language_model(&page.language));
    mark_joints(&mut page.lines, &boxes, language, &page.language);
}

/// Now that all lines tell the page's language, reads those again that the readers of another have
/// read: the whole page if its first lines misled, or single lines.
fn settle_language(
    models: &Models,
    share: &Share,
    places: &[Place],
    (readings, set): (&mut [Reading], Set),
    work: &mut PageWork,
    call: &impl Fn(&Share),
    watch: &mut Watch,
) {
    settle_script(models, share, places, (&mut *readings, set), work, call, watch);
    if !models.wanted.is_empty() || set == Set::Devanagari {
        return;
    }
    let was_foreign = set == Set::Latin;
    if !was_foreign && sum_up(readings).1 < LIKELY {
        return;
    }
    let is_foreign = models.is_foreign(readings);
    let is_chosen = |&i: &usize| {
        let line = &readings[i];
        !line.is_hindi() && (is_foreign || models.is_odd(line)) != was_foreign
    };
    let chosen: Vec<usize> = (0..readings.len()).filter(is_chosen).collect();
    if chosen.is_empty() {
        return;
    }
    let count = readings.iter().filter(|reading| reading.is_text()).count();
    let other = match set {
        Set::Latin => Set::English,
        _ if !is_foreign && 4 * chosen.len() < count => Set::LatinAlone,
        _ => Set::Latin,
    };
    let some = (chosen.iter().map(|&i| places[i]).collect(), other);
    let again = read_lines(models, share, some, work, call, watch);
    for (i, new) in chosen.into_iter().zip(again) {
        let old = &mut readings[i];
        // An English line of names can look like Italian, but it reads better as English. The other
        // readers know more accents, but are worse at raised digits and marks.
        let is_better =
            new.is_better(old) && (other != Set::LatinAlone || new.signs().eq(old.signs()));
        if is_foreign || was_foreign || is_better {
            *old = new;
        }
    }
}

/// Reads lines again that seem to be in another script than most of the page.
fn settle_script(
    models: &Models,
    share: &Share,
    places: &[Place],
    (readings, set): (&mut [Reading], Set),
    work: &mut PageWork,
    call: &impl Fn(&Share),
    watch: &mut Watch,
) {
    let is_hindi = set == Set::Devanagari;
    if !is_hindi && !models.looks_for_hindi() {
        return;
    }
    let other = if is_hindi { Set::English } else { Set::Devanagari };
    for is_second in [false, true] {
        // The headlines of worn print have gaps. So if some lines are in Hindi, all doubtful ones may be.
        if is_second && (is_hindi || !readings.iter().any(Reading::is_hindi)) {
            return;
        }
        let is_chosen = |i: &usize| {
            let reading = &readings[*i];
            match (is_hindi, is_second) {
                (true, _) => reading.is_plain(),
                (_, false) => reading.has_headline,
                (_, true) => !reading.is_hindi() && !reading.is_sure(),
            }
        };
        let chosen: Vec<usize> = (0..readings.len()).filter(is_chosen).collect();
        if chosen.is_empty() {
            continue;
        }
        let some = (chosen.iter().map(|&i| places[i]).collect(), other);
        let again = read_lines(models, share, some, work, call, watch);
        for (i, new) in chosen.into_iter().zip(again) {
            // In drawings, rows of marks can look like Hindi.
            let is_likely =
                is_hindi || new.is_hindi() && new.certainty >= LIKELY * new.count as f32;
            if is_likely && new.is_better(&readings[i]) {
                readings[i] = new;
            }
        }
    }
}

/// The page's lines after one of the turns, of which only the probes are read.
struct Attempt {
    fits: Vec<Fit>,
    places: Vec<Place>,
    /// Numbers of lines. The probes come first, and then all others from top to bottom.
    sequence: Vec<usize>,
    probed: Vec<Reading>,
    is_flipped: bool,
    certainty: f32,
    is_sure: bool,
    /// What reads the page, as far as the probes tell.
    set: Set,
    /// The left, top, right and bottom of the upright page, in the units of `fits`.
    ends: [f64; 4],
    /// Where the finder's image is on the page, and how the page was turned for it.
    frame: Frame,
    dpi: f64,
    turns: usize,
    slope: f64,
    rules: Vec<Rule>,
    tiles: Tiles,
}

impl Attempt {
    /// Whether the letters may be too large for the finder, as in the title of a poster. It then
    /// gives large lines, or a few pieces of them, or nothing.
    fn may_be_large(&self, dpi: usize) -> bool {
        let mut heights: Vec<f64> = self.places.iter().map(|place| place.height).collect();
        heights.sort_by(|a, b| a.total_cmp(b));
        let height = heights.get(heights.len() / 2).copied().unwrap_or(0.0);
        height * USUAL_DPI as f64 > LARGE * dpi.max(USUAL_DPI) as f64
            || count_telling(&self.probed) < FEW
            || !self.is_sure && heights.len() < MANY
    }
}

/// Cleans the page, and finds its lines after the turn that reads best.
fn try_page(
    models: &Models,
    share: &Share,
    page: &GreyPage,
    work: &mut PageWork,
    call: &impl Fn(&Share),
    watch: &mut Watch,
) -> Attempt {
    let mut sheet = share.0.lock();
    let ink = &mut sheet.ink;
    ink.read(page);
    watch.lap(&mut work.nanos, 0);
    let (turn, other) = find_turn(&ink.levels[1], ink.contrast(), &mut work.skew);
    drop(sheet);
    watch.lap(&mut work.nanos, 1);

    let dpi = if page.dpi < LEAST_DPI { USUAL_DPI } else { page.dpi } as f64;
    let size = [page.width as f64, page.height as f64];
    let first = try_turn(models, share, turn, (dpi, size), work, call, watch);
    // A single O that reads well may be a letter of a line that is turned.
    let is_certain = first.is_sure && count_telling(&first.probed) >= FEW;
    let Some(other) = other.filter(|_| !is_certain) else { return first };
    let second = try_turn(models, share, other, (dpi, size), work, call, watch);
    let more = if first.is_sure { FLIPPED } else { 0.0 };
    if second.certainty > first.certainty + more { second } else { first }
}

/// Finds the page's lines after a turn, and reads a few of them, also upside down if need be.
fn try_turn(
    models: &Models,
    share: &Share,
    turn: Turn,
    (dpi, size): (f64, [f64; 2]),
    work: &mut PageWork,
    call: &impl Fn(&Share),
    watch: &mut Watch,
) -> Attempt {
    // A tenth of a degree isn't worth sampling the whole page at an angle.
    let slope = if turn.slope.abs() < 2 { 0.0 } else { turn.slope as f64 / SLOPE_UNITS };
    let scale = finder_scale(dpi, size[0].max(size[1]), &turn);
    let sheet = share.0.sheet.read().unwrap_or_else(PoisonError::into_inner);
    let image = &mut work.image;
    let frame = work.cutter.finder_input(&sheet.ink, scale, turn.turns, slope, false, image);
    drop(sheet);
    watch.lap(&mut work.nanos, 2);
    let (mut fits, mut rules, mut tiles) = (Vec::new(), Vec::new(), Tiles::default());
    if work.image.h > 0 {
        if models.sees_look {
            rules = find_rules(&work.image);
            tiles = Tiles::new(&work.image);
        }
        let lines = &mut work.lines;
        lines.clear();
        let mut take = |maps: &Tensor, rows: Range<usize>| lines.add(maps, rows);
        let result = models.finder.run_by_rows(&work.image, &mut work.finder, &mut take);
        watch.lap(&mut work.nanos, 3);
        if result.is_ok() {
            work.lines.find();
            fits.extend_from_slice(&work.lines.found);
            reach_dashes(&mut fits, &work.image);
        }
    }
    let mut places: Vec<Place> = fits.iter().map(|fit| fit.on_page(&frame)).collect();
    watch.lap(&mut work.nanos, 4);

    let mut sequence: Vec<usize> = (0..fits.len()).collect();
    let far = |i: usize| (fits[i].length() / fits[i].height - PROBE_LENGTH).abs();
    sequence.sort_by(|&a, &b| far(a).total_cmp(&far(b)).then(a.cmp(&b)));
    let mut set = models.first_set();
    let ordered: Vec<Place> = sequence.iter().map(|&i| places[i]).collect();
    let mut probe = |set: Set, looks: bool| {
        probe(models, share, &ordered, (set, looks), &mut *work, call, &mut *watch)
    };
    let first = probe(set, models.looks_for_hindi());
    let Probed { readings: mut probed, mut mean, is_flipped } = first.unwrap_or_else(|| {
        let hindi = probe(Set::Devanagari, false).unwrap_or_default();
        // Marks in drawings can look as if they had a headline.
        let is_hindi = are_many(&hindi.readings, Reading::is_hindi);
        if !is_hindi || hindi.mean < SURE {
            let other = probe(set, false).unwrap_or_default();
            if !is_hindi || other.certainty() >= hindi.certainty() {
                return other;
            }
        }
        set = Set::Devanagari;
        hindi
    });
    if is_flipped {
        places.iter_mut().for_each(turn_over);
    }
    // Which way is up shows in any language, and now also in which one.
    if set == Set::English && mean >= LIKELY && models.is_foreign(&probed) {
        set = Set::Latin;
        let some = sequence[..probed.len()].iter().map(|&i| places[i]).collect();
        probed = read_lines(models, share, (some, set), work, call, watch);
        (_, mean) = sum_up(&probed);
    }
    sequence[probed.len()..].sort_unstable();
    let is_sure = mean >= SURE;
    // The other turn may have read fewer lines.
    let (certainty, _) = sum_up(&probed[..PROBES.min(probed.len())]);
    let ends = page_ends(&frame, size, is_flipped);
    if is_flipped {
        rules.iter_mut().for_each(turn_rule);
        tiles.turn();
    }
    Attempt {
        fits,
        places,
        sequence,
        probed,
        is_flipped,
        certainty,
        is_sure,
        set,
        ends,
        frame,
        dpi,
        turns: turn.turns,
        slope,
        rules,
        tiles,
    }
}

/// A page's first lines, and whether they read better upside down.
#[derive(Default)]
struct Probed {
    readings: Vec<Reading>,
    mean: f32,
    is_flipped: bool,
}

impl Probed {
    /// Of as many lines as any turn has read.
    fn certainty(&self) -> f32 {
        sum_up(&self.readings[..PROBES.min(self.readings.len())]).0
    }
}

/// Whether this holds for so many of the lines that the whole page may be in Devanagari.
fn are_many(readings: &[Reading], holds: impl Fn(&Reading) -> bool) -> bool {
    let count = readings.iter().filter(|reading| holds(reading)).count();
    count > 0 && 3 * count >= readings.len()
}

/// Reads the first of these lines with one set, and also upside down if need be. If it `looks`, it
/// gives up when lines have headlines.
fn probe(
    models: &Models,
    share: &Share,
    places: &[Place],
    (set, looks): (Set, bool),
    work: &mut PageWork,
    call: &impl Fn(&Share),
    watch: &mut Watch,
) -> Option<Probed> {
    let (mut readings, mut flipped) = (Vec::new(), Vec::new());
    loop {
        let more = readings.len()..(readings.len() + PROBES).min(places.len());
        let mut some = places[more].to_vec();
        readings.extend(read_lines(models, share, (some.clone(), set), work, call, watch));
        let (certainty, mean) = sum_up(&readings);
        if looks && are_many(&readings, |reading| reading.is_headed) {
            return None;
        }
        if readings.is_empty() || flipped.is_empty() && mean >= SURE {
            return Some(Probed { readings, mean, is_flipped: false });
        }
        some.iter_mut().for_each(turn_over);
        flipped.extend(read_lines(models, share, (some, set), work, call, watch));
        if looks && are_many(&flipped, |reading| reading.is_headed) {
            return None;
        }
        let (other_certainty, other_mean) = sum_up(&flipped);
        // Pictures can give many lines that are no text either way.
        let is_open = (other_certainty - certainty).abs() < PLAIN;
        if is_open && readings.len() < places.len() {
            continue;
        }
        if other_mean > mean && other_certainty > certainty + FLIPPED {
            return Some(Probed { readings: flipped, mean: other_mean, is_flipped: true });
        }
        return Some(Probed { readings, mean, is_flipped: false });
    }
}

fn read_line(
    models: &Models,
    sheet: &Sheet,
    place: &Place,
    work: &mut PageWork,
    watch: &mut Watch,
) -> Reading {
    let reader = models.reader(sheet.set);
    work.cutter.line(&sheet.ink, place, reader.rise, &mut work.plane);
    watch.lap(&mut work.nanos, 5);
    let scores = reader.net.run(&work.plane, &mut work.reader);
    watch.lap(&mut work.nanos, 6);
    let Ok(scores) = scores else { return Reading::default() };
    let PageWork { decoder, second, third, chooser, .. } = work;
    decoder.decode(scores, &reader.charset);
    let is_doubtful = decoder.least_confidence() < UNSURE;
    let careful = if is_doubtful { models.careful(sheet.set) } else { None };
    let mut again = None;
    if let Some(careful) = careful {
        watch.lap(&mut work.nanos, 7);
        again = careful.run(&work.plane, &mut work.careful).ok();
        watch.lap(&mut work.nanos, 6);
        if let Some(again) = again {
            second.decode(again, &reader.charset);
        }
    }
    let last = if again.is_some() { &*second } else { &*decoder };
    let certainty: f32 = last.chars.iter().map(|char| char.confidence).sum();
    let count = last.chars.len();
    // What is no text stays out anyway.
    let is_text = certainty >= LEAST_CERTAIN * count as f32;
    let helper = if is_text { models.helper(sheet.set) } else { None };
    // The careful reader is as good at a wider line, but makes other mistakes.
    let mut wider = None;
    let is_hard = certainty < HARD * count as f32;
    if let (Some(careful), Some(first), Some(_)) = (careful, again, helper)
        && is_hard
        && !decoder.agrees_with(second)
    {
        work.kept.copy_from(first);
        again = Some(&work.kept);
        widen(&work.plane, &mut work.wide);
        watch.lap(&mut work.nanos, 7);
        wider = careful.run(&work.wide, &mut work.careful).ok();
        watch.lap(&mut work.nanos, 6);
        if let Some(wider) = wider {
            third.decode(wider, &reader.charset);
        }
    }
    if let Some(again) = again {
        chooser.clear();
        let mut offer = |decoder: &mut Decoder, scores: &Tensor, scale: f32| {
            chooser.offer(&decoder.chars, scale);
            if let Some(Helper { language, classes }) = helper {
                decoder.improve(scores, &reader.charset, classes, language);
                chooser.offer(&decoder.chars, scale);
            }
        };
        // The careful reader comes first, and so it wins if two texts are as likely.
        offer(second, again, 1.0);
        if let Some(wider) = wider {
            offer(third, wider, 1.0 / WIDER);
        }
        offer(decoder, scores, 1.0);
        if let Some(Helper { language, classes }) = helper {
            let (careful, fast) = ((again, &second.tops[..]), (scores, &decoder.tops[..]));
            let chosen = match wider {
                Some(wider) => {
                    let readings = [careful, (wider, &third.tops[..]), fast];
                    chooser.choose(&readings, classes, language)
                }
                None => chooser.choose(&[careful, fast], classes, language),
            };
            decoder.chars.clear();
            decoder.chars.extend_from_slice(chosen);
        } else {
            decoder.chars.clone_from(&second.chars);
        }
    } else if let Some(Helper { language, classes }) = helper {
        decoder.improve(scores, &reader.charset, classes, language);
    }
    if reader.is_shaped {
        spell(&mut decoder.chars);
    }
    decoder.split_words(&work.plane);
    // What reads well is in the right script.
    let is_unsure = certainty < SURE * count as f32;
    let looks = is_unsure && models.looks_for_hindi();
    let [has_headline, is_headed] =
        [LONG, SPACED].map(|least| looks && has_headline(&work.plane, least));
    let (chars, words) = (decoder.chars.clone(), decoder.words.clone());
    let has_styles = models.sees_look && is_text;
    let styles = if has_styles { work.looker.styles(&work.plane, &words) } else { Vec::new() };
    let reading = Reading { chars, words, styles, certainty, count, has_headline, is_headed };
    watch.lap(&mut work.nanos, 7);
    reading
}

/// A word whose text is known, and its box in the pixels of the page.
#[derive(Clone, Copy)]
struct KnownWord<'a> {
    text: &'a str,
    /// Its center and half of its sides.
    x: f64,
    y: f64,
    half_width: f64,
    half_height: f64,
}

impl KnownWord<'_> {
    fn all(page: &PageText, times: usize) -> Vec<KnownWord<'_>> {
        let words = page.lines.iter().flat_map(|line| &line.words);
        words
            .map(|word| {
                let [x0, y0, x1, y1] = word.bounds.map(|side| side as f64 / times as f64);
                let (half_width, half_height) = ((x1 - x0) / 2.0, (y1 - y0) / 2.0);
                let (x, y) = (x0 + half_width, y0 + half_height);
                KnownWord { text: &word.text, x, y, half_width, half_height }
            })
            .collect()
    }

    /// Whether there is any ink in its place. PDFs may hold text that nobody sees, such as marks for
    /// a printer.
    fn is_seen(&self, ink: &Image) -> bool {
        /// Of 255. Paper is 0.
        const LEAST: u8 = 16;
        let end = |at: f64, most: usize| (at.ceil() as usize + 1).min(most);
        let start = |at: f64| (at.max(1.0) as usize) - 1;
        let columns = start(self.x - self.half_width)..end(self.x + self.half_width, ink.w);
        let rows = start(self.y - self.half_height)..end(self.y + self.half_height, ink.h);
        rows.into_iter().any(|y| {
            ink.row(y)
                .get(columns.clone())
                .is_some_and(|row| row.iter().any(|&level| level >= LEAST))
        })
    }

    /// Where its center is along a line, from the line's center, and how far below it.
    fn on(&self, place: &Place) -> (f64, f64) {
        let (dx, dy) = (self.x - place.cx, self.y - place.cy);
        let along = dx * place.ux + dy * place.uy;
        (along, dy * place.ux - dx * place.uy - place.bend * along * along)
    }

    /// Half of its length along a line.
    fn half_length(&self, place: &Place) -> f64 {
        self.half_width * place.ux.abs() + self.half_height * place.uy.abs()
    }
}

/// The words of each line. Those that no line has get lines of their own.
fn owners(
    words: &[KnownWord],
    fits: &mut Vec<Fit>,
    places: &mut Vec<Place>,
    frame: &Frame,
    is_flipped: bool,
) -> Vec<Vec<usize>> {
    /// How far from a line's center its words may be, in heights of the line, and how far beyond
    /// its ends.
    const NEAR: f64 = 0.6;
    const BEYOND: f64 = 0.7;
    let found = places.len();
    let mut owners: Vec<Vec<usize>> = vec![Vec::new(); found];
    for (i, word) in words.iter().enumerate() {
        let distance = |place: &Place| {
            let (along, down) = word.on(place);
            let beyond = (along.abs() - place.length / 2.0).max(0.0) / place.height;
            (down.abs() / place.height, beyond)
        };
        let near = (0..found).filter_map(|k| {
            let (down, beyond) = distance(&places[k]);
            (down < NEAR && beyond < BEYOND).then_some((down + beyond, k))
        });
        if let Some((_, k)) = near.min_by(|a, b| a.0.total_cmp(&b.0)) {
            owners[k].push(i);
            continue;
        }
        // Next to the word before, or a new line.
        let last = places.len().saturating_sub(1);
        if places.len() > found {
            let (down, beyond) = distance(&places[last]);
            if down < NEAR && beyond < 2.0 * BEYOND {
                owners[last].push(i);
                let place = &mut places[last];
                let (along, _) = word.on(place);
                let end = (along + word.half_length(place)).max(place.length / 2.0);
                let more = end - place.length / 2.0;
                place.cx += more / 2.0 * place.ux;
                place.cy += more / 2.0 * place.uy;
                place.length += more;
                let scale = (frame.ux * frame.ux + frame.uy * frame.uy).sqrt();
                if is_flipped {
                    fits[last].x0 -= more / scale;
                } else {
                    fits[last].x1 += more / scale;
                }
                continue;
            }
        }
        let size = frame.ux * frame.ux + frame.uy * frame.uy;
        let scale = size.sqrt();
        let (dx, dy) = (word.x - frame.ox, word.y - frame.oy);
        let (x, y) =
            ((dx * frame.ux + dy * frame.uy) / size, (dy * frame.ux - dx * frame.uy) / size);
        let is_level = frame.ux.abs() >= frame.uy.abs();
        let (across, up) = if is_level {
            (word.half_width, word.half_height)
        } else {
            (word.half_height, word.half_width)
        };
        let half = across.max(1.0) / scale;
        let fit = Fit {
            x0: x - half,
            x1: x + half,
            y,
            slope: 0.0,
            bend: 0.0,
            height: 2.0 * up.max(1.0) / scale,
            thickness: 0.0,
            weight: 0,
        };
        let mut place = fit.on_page(frame);
        if is_flipped {
            turn_over(&mut place);
        }
        fits.push(fit);
        places.push(place);
        owners.push(vec![i]);
    }
    owners
}

/// What the reader would find in a line that has these words.
fn known_reading(
    models: &Models,
    ink: &Ink,
    place: &Place,
    mut own: Vec<KnownWord>,
    work: &mut PageWork,
    watch: &mut Watch,
) -> Reading {
    if own.is_empty() {
        return Reading::default();
    }
    own.sort_by(|a, b| a.on(place).0.total_cmp(&b.on(place).0));
    let step = place.height * crate::cut::LINE_ROOM / LINE_HEIGHT as f64;
    let middle = place.length / step / 2.0 + crate::cut::END_ROOM as f64;
    let mut reading = Reading::default();
    for word in &own {
        let (center, half) = (word.on(place).0 / step + middle, word.half_length(place) / step);
        let (x0, x1) = ((center - half) as f32, (center + half) as f32);
        let from = reading.chars.len();
        reading.chars.extend(word.text.chars().map(|char| Char {
            char,
            class: 0,
            confidence: 1.0,
            x0,
            x1,
        }));
        let to = reading.chars.len();
        reading.words.push(Span { from, to, confidence: 1.0, x0, x1 });
    }
    reading.count = reading.chars.len();
    reading.certainty = reading.count as f32;
    if models.sees_look {
        work.cutter.line(ink, place, 0, &mut work.plane);
        watch.lap(&mut work.nanos, 5);
        reading.styles = work.looker.styles(&work.plane, &reading.words);
        watch.lap(&mut work.nanos, 7);
    }
    reading
}

fn turn_over(place: &mut Place) {
    (place.ux, place.uy, place.bend) = (-place.ux, -place.uy, -place.bend);
}

fn turn_rule(rule: &mut Rule) {
    (rule.from, rule.to, rule.at) = (-rule.to, -rule.from, -rule.at);
}

fn upright_box(fit: &Fit, is_flipped: bool) -> Box {
    if is_flipped {
        Box { x0: -fit.x1, x1: -fit.x0, y: -fit.y, height: fit.height }
    } else {
        Box { x0: fit.x0, x1: fit.x1, y: fit.y, height: fit.height }
    }
}

/// The part of the line's box from one place in it to another.
fn part_of_box(fit: &Fit, is_flipped: bool, (x0, x1): Extent) -> Box {
    if is_flipped {
        Box { x0, x1, y: -fit.at((-x1 + -x0) / 2.0), height: fit.height }
    } else {
        Box { x0, x1, y: fit.at((x0 + x1) / 2.0), height: fit.height }
    }
}

/// The left, top, right and bottom of the page after it is turned upright.
fn page_ends(frame: &Frame, [w, h]: [f64; 2], is_flipped: bool) -> [f64; 4] {
    let size = frame.ux * frame.ux + frame.uy * frame.uy;
    let across = |x: f64, y: f64| ((x - frame.ox) * frame.ux + (y - frame.oy) * frame.uy) / size;
    let down = |x: f64, y: f64| ((y - frame.oy) * frame.ux - (x - frame.ox) * frame.uy) / size;
    let span = |place: &dyn Fn(f64, f64) -> f64| {
        let corners = [place(0.0, 0.0), place(w, 0.0), place(0.0, h), place(w, h)];
        let low = corners.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let high = corners.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        if is_flipped { (-high, -low) } else { (low, high) }
    };
    let ((left, right), (top, bottom)) = (span(&across), span(&down));
    [left, top, right, bottom]
}

fn text_of(reading: &Reading, word: &Span) -> String {
    reading.chars[word.from..word.to].iter().map(|char| char.char).collect()
}

/// Where the words start and end in the line's box.
fn extents(words: &[Span], line: &Box, place: &Place) -> Vec<Extent> {
    let step = place.height * crate::cut::LINE_ROOM / LINE_HEIGHT as f64;
    let middle = place.length / step / 2.0 + crate::cut::END_ROOM as f64;
    let step = step * (line.x1 - line.x0) / place.length;
    let x = (line.x0 + line.x1) / 2.0;
    let at = |column: f32| x + (column as f64 - middle) * step;
    words.iter().map(|word| (at(word.x0), at(word.x1))).collect()
}

/// Some of the words that a line has.
fn line(
    reading: &Reading,
    words: Range<usize>,
    place: &Place,
    block: usize,
    times: usize,
    limits: [i32; 2],
) -> Line {
    let direction = [place.ux as f32, place.uy as f32];
    let mut line = Line { block, direction, ..Line::default() };
    let mut sum = 0.0;
    for i in words {
        let span = &reading.words[i];
        let text = text_of(reading, span);
        let bounds = bounds(place, span, times, limits);
        if line.words.is_empty() {
            line.bounds = bounds;
        } else {
            line.text.push(' ');
            line.bounds = join(line.bounds, bounds);
        }
        line.text.push_str(&text);
        sum += span.confidence;
        let style = reading.styles.get(i).copied().unwrap_or_default();
        let confidence = span.confidence.min(1.0);
        line.words.push(Word { text, confidence, bounds, style, ..Word::default() });
    }
    line.confidence = (sum / line.words.len().max(1) as f32).min(1.0);
    line
}

/// The upright box on the page around a word, whose own box may be at an angle.
fn bounds(place: &Place, span: &Span, times: usize, limits: [i32; 2]) -> Bounds {
    let step = place.height * crate::cut::LINE_ROOM / LINE_HEIGHT as f64;
    let middle = place.length / step / 2.0 + crate::cut::END_ROOM as f64;
    let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for column in [span.x0, span.x1] {
        let along = (column as f64 - middle) * step;
        for side in [-0.5, 0.5] {
            let down = place.bend * along * along + side * place.height;
            let x = place.cx + along * place.ux - down * place.uy;
            let y = place.cy + along * place.uy + down * place.ux;
            for (axis, at) in [x, y].into_iter().enumerate() {
                low[axis] = low[axis].min(at * times as f64);
                high[axis] = high[axis].max(at * times as f64);
            }
        }
    }
    let first = |axis: usize| (low[axis].floor() as i32).max(0).min(limits[axis]);
    let end = |axis: usize| (high[axis].ceil() as i32).max(0).min(limits[axis]);
    [first(0), first(1), end(0), end(1)]
}
