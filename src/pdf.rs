// SPDX-License-Identifier: Apache-2.0

//! Reads the objects of a PDF: as much of the format as it takes to add something to its pages.
//!
//! Files come from anywhere, so nothing in them is trusted: a damaged one gives an error or fewer
//! objects. A file whose list of objects is wrong gets a new one, from a search through all of it.

use crate::deflate::unzlib;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

/// Arrays and dictionaries inside each other.
const DEEPEST: usize = 64;
/// Of page tree nodes above a page.
const DEEPEST_TREE: usize = 64;
const MOST_PAGES: usize = 1 << 20;
/// The largest object number that PDF allows.
const LARGEST_NUMBER: u32 = 8_388_607;
/// The most bytes that one stream may hold once it is unpacked.
const MOST_BYTES: usize = 256 << 20;

#[derive(Clone, PartialEq, Debug)]
pub enum Object {
    Null,
    Bool(bool),
    Integer(i64),
    /// As it is in the file.
    Real(Vec<u8>),
    /// Without its slash, and with its codes such as #20 replaced.
    Name(Vec<u8>),
    /// As it is in the file, with its brackets.
    Text(Vec<u8>),
    Array(Vec<Object>),
    Dict(Dict),
    /// The number and the generation of an object.
    Reference(u32, u32),
}

#[derive(Clone, Default, PartialEq, Debug)]
pub struct Dict(pub Vec<(Vec<u8>, Object)>);

impl Dict {
    pub fn get(&self, key: &str) -> Option<&Object> {
        self.0.iter().find(|entry| entry.0 == key.as_bytes()).map(|entry| &entry.1)
    }

    pub fn set(&mut self, key: &str, value: Object) {
        match self.0.iter_mut().find(|entry| entry.0 == key.as_bytes()) {
            Some(entry) => entry.1 = value,
            None => self.0.push((key.as_bytes().to_vec(), value)),
        }
    }

    pub fn has_name(&self, key: &str, name: &str) -> bool {
        matches!(self.get(key), Some(Object::Name(own)) if own == name.as_bytes())
    }
}

impl Object {
    fn integer(&self) -> Option<i64> {
        match self {
            Object::Integer(value) => Some(*value),
            Object::Real(_) => self.number().map(|value| value as i64),
            _ => None,
        }
    }

    pub fn number(&self) -> Option<f64> {
        match self {
            Object::Integer(value) => Some(*value as f64),
            Object::Real(text) => {
                // Some writers put more signs in front, or leave digits out.
                let text = std::str::from_utf8(text).ok()?;
                let bare = text.trim_start_matches(['+', '-']);
                let value = match bare.split_once('.') {
                    Some((whole, part)) => {
                        let part: &str = part.split('-').next().unwrap_or("");
                        format!("0{}.{}0", whole, part).parse::<f64>().ok()?
                    }
                    None => bare.parse::<f64>().ok()?,
                };
                Some(if text.starts_with('-') { -value } else { value })
            }
            _ => None,
        }
    }

    /// Writes the object as PDF has it.
    pub fn write(&self, out: &mut Vec<u8>) {
        match self {
            Object::Null => out.extend_from_slice(b"null"),
            Object::Bool(value) => {
                out.extend_from_slice(if *value { &b"true"[..] } else { &b"false"[..] })
            }
            Object::Integer(value) => out.extend_from_slice(value.to_string().as_bytes()),
            Object::Real(text) | Object::Text(text) => out.extend_from_slice(text),
            Object::Name(name) => write_name(out, name),
            Object::Array(items) => {
                out.push(b'[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(b' ');
                    }
                    item.write(out);
                }
                out.push(b']');
            }
            Object::Dict(dict) => dict.write(out),
            Object::Reference(number, generation) => {
                out.extend_from_slice(format!("{} {} R", number, generation).as_bytes())
            }
        }
    }
}

impl Dict {
    pub fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(b"<<");
        for (key, value) in &self.0 {
            write_name(out, key);
            out.push(b' ');
            value.write(out);
        }
        out.extend_from_slice(b">>");
    }
}

fn write_name(out: &mut Vec<u8>, name: &[u8]) {
    out.push(b'/');
    for &byte in name {
        if is_regular(byte) && byte > b' ' && byte < 127 && byte != b'#' {
            out.push(byte);
        } else {
            out.extend_from_slice(format!("#{:02X}", byte).as_bytes());
        }
    }
}

fn is_space(byte: u8) -> bool {
    matches!(byte, 0 | 9 | 10 | 12 | 13 | 32)
}

fn is_regular(byte: u8) -> bool {
    let is_mark = matches!(byte, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%');
    !is_space(byte) && !is_mark
}

/// Reads objects and words from bytes, one after the other.
pub struct Parser<'a> {
    pub bytes: &'a [u8],
    pub at: usize,
}

impl<'a> Parser<'a> {
    pub fn new(bytes: &'a [u8], at: usize) -> Parser<'a> {
        Parser { bytes, at }
    }

    pub fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    /// Also skips comments.
    pub fn skip_space(&mut self) {
        while let Some(byte) = self.peek() {
            if byte == b'%' {
                while !matches!(self.peek(), None | Some(b'\n' | b'\r')) {
                    self.at += 1;
                }
            } else if is_space(byte) {
                self.at += 1;
            } else {
                return;
            }
        }
    }

    /// The next word: bytes that aren't space or marks.
    pub fn word(&mut self) -> &'a [u8] {
        let start = self.at;
        while self.peek().is_some_and(is_regular) {
            self.at += 1;
        }
        &self.bytes[start..self.at]
    }

    fn takes(&mut self, word: &str) -> bool {
        self.skip_space();
        let is_there = self.bytes[self.at..].starts_with(word.as_bytes());
        if is_there {
            self.at += word.len();
        }
        is_there
    }

    fn digits(&mut self) -> Option<u64> {
        self.skip_space();
        let start = self.at;
        let mut value = 0u64;
        while let Some(digit @ b'0'..=b'9') = self.peek() {
            value = value.checked_mul(10)?.checked_add((digit - b'0') as u64)?;
            self.at += 1;
        }
        if self.at > start { Some(value) } else { None }
    }

    /// The next object, or `None` if there is something else.
    pub fn object(&mut self) -> Option<Object> {
        self.nested(0)
    }

    fn nested(&mut self, depth: usize) -> Option<Object> {
        self.skip_space();
        if depth > DEEPEST {
            return None;
        }
        match self.peek()? {
            b'/' => Some(Object::Name(self.name())),
            b'(' => self.text(),
            b'<' if self.bytes.get(self.at + 1) == Some(&b'<') => {
                self.at += 2;
                let mut dict = Dict::default();
                loop {
                    self.skip_space();
                    match self.peek()? {
                        b'>' => {
                            self.at = (self.at + 2).min(self.bytes.len());
                            return Some(Object::Dict(dict));
                        }
                        b'/' => {
                            let key = self.name();
                            let value = self.nested(depth + 1)?;
                            dict.0.push((key, value));
                        }
                        _ => return None,
                    }
                }
            }
            b'<' => {
                let start = self.at;
                while self.peek()? != b'>' {
                    self.at += 1;
                }
                self.at += 1;
                Some(Object::Text(self.bytes[start..self.at].to_vec()))
            }
            b'[' => {
                self.at += 1;
                let mut items = Vec::new();
                loop {
                    self.skip_space();
                    if self.peek()? == b']' {
                        self.at += 1;
                        return Some(Object::Array(items));
                    }
                    items.push(self.nested(depth + 1)?);
                }
            }
            b'0'..=b'9' | b'+' | b'-' | b'.' => self.number(),
            _ => {
                let start = self.at;
                let object = match self.word() {
                    b"true" => Some(Object::Bool(true)),
                    b"false" => Some(Object::Bool(false)),
                    b"null" => Some(Object::Null),
                    _ => None,
                };
                if object.is_none() {
                    self.at = start;
                }
                object
            }
        }
    }

    fn name(&mut self) -> Vec<u8> {
        self.at += 1;
        let word = self.word();
        let mut name = Vec::new();
        let mut i = 0;
        let digit = |i: usize| word.get(i).and_then(|&byte| (byte as char).to_digit(16));
        while i < word.len() {
            match (word[i], digit(i + 1), digit(i + 2)) {
                (b'#', Some(high), Some(low)) => {
                    name.push((high * 16 + low) as u8);
                    i += 3;
                }
                (byte, _, _) => {
                    name.push(byte);
                    i += 1;
                }
            }
        }
        name
    }

    fn text(&mut self) -> Option<Object> {
        let start = self.at;
        let mut depth = 0;
        loop {
            match self.peek()? {
                b'\\' => self.at += 1,
                b'(' => depth += 1,
                b')' => depth -= 1,
                _ => {}
            }
            self.at += 1;
            if depth == 0 {
                let end = self.at.min(self.bytes.len());
                return Some(Object::Text(self.bytes[start..end].to_vec()));
            }
        }
    }

    /// A number, or a reference such as 12 0 R.
    fn number(&mut self) -> Option<Object> {
        let word = self.word();
        if word.iter().all(|byte| byte.is_ascii_digit()) {
            let after = self.at;
            if let Some(number) = whole_number(word).filter(|&n| n <= LARGEST_NUMBER as i64) {
                let generation = self.digits();
                self.skip_space();
                let is_end = !self.bytes.get(self.at + 1).copied().is_some_and(is_regular);
                if self.peek() == Some(b'R') && is_end {
                    if let Some(generation) = generation.filter(|&g| g <= 65535) {
                        self.at += 1;
                        return Some(Object::Reference(number as u32, generation as u32));
                    }
                }
            }
            self.at = after;
        }
        match whole_number(word) {
            Some(value) => Some(Object::Integer(value)),
            None => {
                let is_real = word.iter().all(|b| matches!(b, b'0'..=b'9' | b'+' | b'-' | b'.'));
                if is_real { Some(Object::Real(word.to_vec())) } else { None }
            }
        }
    }
}

fn whole_number(word: &[u8]) -> Option<i64> {
    std::str::from_utf8(word).ok()?.parse::<i64>().ok()
}

/// Where an object is.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Place {
    Free,
    /// From the start of the file, with its generation.
    Offset(usize, u32),
    /// In a stream of objects: the stream's number, and the object's index in it.
    Packed(u32, u32),
}

/// A page, with what it inherits from the nodes above it.
#[derive(Clone, Debug)]
pub struct Page {
    pub number: u32,
    pub generation: u32,
    pub dict: Dict,
    pub resources: Option<Object>,
    /// The part of the page that is shown: left, bottom, right and top.
    pub shown: [f64; 4],
    /// Clockwise, from 0 to 3.
    pub quarter_turns: usize,
}

/// A stream of objects, with the number and the place of each.
type Packed = Arc<(Vec<u8>, Vec<(u32, usize)>)>;

pub struct Document {
    pub bytes: Vec<u8>,
    /// Where the file's offsets count from, since some have other bytes first.
    base: usize,
    places: BTreeMap<u32, Place>,
    /// Of the newest list of objects.
    pub trailer: Dict,
    /// Where that list is, if it is right.
    pub list: Option<usize>,
    /// Whether that list is a stream and not text.
    pub has_stream_list: bool,
    /// The object streams that were used last.
    packed: Mutex<Vec<(u32, Packed)>>,
    pub pages: Vec<Page>,
}

const PACKED: usize = 8;

impl Document {
    pub fn new(bytes: Vec<u8>) -> Result<Document, &'static str> {
        let head = &bytes[..bytes.len().min(1024)];
        let Some(base) = find(head, b"%PDF-") else {
            return Err("it isn't a PDF");
        };
        let mut document = Document {
            bytes,
            base,
            places: BTreeMap::new(),
            trailer: Dict::default(),
            list: None,
            has_stream_list: false,
            packed: Mutex::new(Vec::new()),
            pages: Vec::new(),
        };
        if document.read_lists().is_some() {
            document.check()?;
            if document.find_pages().is_some() {
                return Ok(document);
            }
        }
        document.search();
        document.check()?;
        match document.find_pages() {
            Some(()) => Ok(document),
            None => Err("its pages can't be found"),
        }
    }

    fn check(&self) -> Result<(), &'static str> {
        let is_encrypted = !matches!(self.trailer.get("Encrypt"), None | Some(Object::Null));
        if is_encrypted { Err("it is encrypted") } else { Ok(()) }
    }

    /// The first number that no object has.
    pub fn free_number(&self) -> u32 {
        let size = self.trailer.get("Size").and_then(Object::integer).unwrap_or(0);
        let last = self.places.keys().next_back().map_or(0, |&last| last + 1);
        last.max(size.clamp(1, LARGEST_NUMBER as i64) as u32)
    }

    pub fn places(&self) -> impl Iterator<Item = (u32, Place)> + '_ {
        self.places.iter().map(|(&number, &place)| (number, place))
    }

    /// Offsets in the file's lists count from here.
    pub fn base(&self) -> usize {
        self.base
    }

    /// Reads the lists of objects from the newest to the oldest.
    fn read_lists(&mut self) -> Option<()> {
        let from = self.bytes.len().saturating_sub(2048);
        let at = from + find_last(&self.bytes[from..], b"startxref")?;
        let first = Parser::new(&self.bytes, at + 9).digits()? as usize;
        let mut waiting = vec![first];
        let mut seen: Vec<usize> = Vec::new();
        while let Some(offset) = waiting.pop() {
            if seen.contains(&offset) {
                continue;
            }
            seen.push(offset);
            let at = offset.checked_add(self.base).filter(|&at| at < self.bytes.len())?;
            let is_text = Parser::new(&self.bytes, at).takes("xref");
            let (trailer, places) =
                if is_text { self.text_list(at)? } else { self.stream_list(at)? };
            for (number, place) in places {
                self.places.entry(number).or_insert(place);
            }
            let next = |key: &str| {
                trailer.get(key).and_then(Object::integer).and_then(|at| usize::try_from(at).ok())
            };
            // What a stream adds to a text list comes before the older lists.
            waiting.extend(next("Prev"));
            if is_text {
                waiting.extend(next("XRefStm"));
            }
            if seen.len() == 1 {
                self.trailer = trailer;
                self.list = Some(offset);
                self.has_stream_list = !is_text;
            }
        }
        Some(())
    }

    fn text_list(&self, at: usize) -> Option<(Dict, Vec<(u32, Place)>)> {
        let mut parser = Parser::new(&self.bytes, at);
        let mut places = Vec::new();
        parser.takes("xref");
        while !parser.takes("trailer") {
            let (first, count) = (parser.digits()?, parser.digits()?);
            for number in first..first.checked_add(count)? {
                let (offset, generation) = (parser.digits()? as usize, parser.digits()?);
                let place = if parser.takes("n") {
                    Place::Offset(offset, generation.min(65535) as u32)
                } else if parser.takes("f") {
                    Place::Free
                } else {
                    return None;
                };
                if number <= LARGEST_NUMBER as u64 {
                    places.push((number as u32, place));
                }
            }
        }
        match parser.object()? {
            Object::Dict(trailer) => Some((trailer, places)),
            _ => None,
        }
    }

    fn stream_list(&self, at: usize) -> Option<(Dict, Vec<(u32, Place)>)> {
        let (_, _, object, start) = self.object_at(at)?;
        let Object::Dict(dict) = object else { return None };
        if !dict.has_name("Type", "XRef") {
            return None;
        }
        let data = self.unpacked(&dict, start?)?;
        let integers = |key: &str| match dict.get(key) {
            Some(Object::Array(items)) => items.iter().map(Object::integer).collect(),
            _ => None,
        };
        let widths: Vec<i64> = integers("W")?;
        let size = dict.get("Size").and_then(Object::integer)?;
        let sections: Vec<i64> = integers("Index").unwrap_or(vec![0, size]);
        if widths.len() < 3 || widths.iter().any(|width| !(0..=8).contains(width)) {
            return None;
        }
        let widths = [widths[0] as usize, widths[1] as usize, widths[2] as usize];
        let length: usize = widths.iter().sum();
        let mut rows = data.chunks_exact(length.max(1));
        let mut places = Vec::new();
        for section in sections.chunks_exact(2) {
            for number in section[0]..section[0].checked_add(section[1])? {
                let Some(row) = rows.next() else { break };
                let mut fields = [1u64, 0, 0];
                let mut rest = row;
                for (field, &width) in fields.iter_mut().zip(&widths) {
                    let (own, more) = rest.split_at(width);
                    if width > 0 {
                        *field = own.iter().fold(0, |value, &byte| value << 8 | byte as u64);
                    }
                    rest = more;
                }
                let place = match fields[0] {
                    1 => Place::Offset(fields[1] as usize, fields[2].min(65535) as u32),
                    2 if fields[1] <= LARGEST_NUMBER as u64 => {
                        Place::Packed(fields[1] as u32, fields[2] as u32)
                    }
                    _ => Place::Free,
                };
                if (0..=LARGEST_NUMBER as i64).contains(&number) {
                    places.push((number as u32, place));
                }
            }
        }
        Some((dict, places))
    }

    /// Finds all objects without their list. Of several with one number, the last counts.
    fn search(&mut self) {
        self.places.clear();
        self.packed = Mutex::new(Vec::new());
        self.trailer = Dict::default();
        (self.list, self.has_stream_list) = (None, true);
        let mut streams = Vec::new();
        let mut at = 0;
        while let Some(next) = find(&self.bytes[at..], b"obj") {
            let end = at + next;
            at = end + 3;
            let Some((number, generation, start)) = self.number_before(end) else { continue };
            self.places.insert(number, Place::Offset(start - self.base.min(start), generation));
            let Some(Object::Dict(dict)) = Parser::new(&self.bytes, at).object() else { continue };
            if dict.has_name("Type", "ObjStm") {
                streams.push(number);
            }
            if dict.has_name("Type", "XRef") {
                self.take_trailer(&dict);
            }
            if dict.has_name("Type", "Catalog") && self.trailer.get("Root").is_none() {
                self.trailer.set("Root", Object::Reference(number, generation));
            }
        }
        at = 0;
        while let Some(next) = find(&self.bytes[at..], b"trailer") {
            at += next + 7;
            if let Some(Object::Dict(dict)) = Parser::new(&self.bytes, at).object() {
                self.take_trailer(&dict);
            }
        }
        for stream in streams {
            let Some(packed) = self.object_stream(stream) else { continue };
            for (index, &(number, place)) in packed.1.iter().enumerate() {
                let is_free = !matches!(self.places.get(&number), Some(Place::Offset(..)));
                if is_free && number <= LARGEST_NUMBER {
                    self.places.insert(number, Place::Packed(stream, index as u32));
                }
                let mut parser = Parser::new(&packed.0, place);
                if self.trailer.get("Root").is_none() {
                    if let Some(Object::Dict(dict)) = parser.object() {
                        if dict.has_name("Type", "Catalog") {
                            self.trailer.set("Root", Object::Reference(number, 0));
                        }
                    }
                }
            }
        }
    }

    fn take_trailer(&mut self, dict: &Dict) {
        for key in ["Root", "Info", "ID", "Encrypt"] {
            if let Some(value) = dict.get(key) {
                self.trailer.set(key, value.clone());
            }
        }
    }

    /// The number and the generation before the word "obj" at `end`, and where they start.
    fn number_before(&self, end: usize) -> Option<(u32, u32, usize)> {
        let mut at = end;
        let mut fields = [0u32; 2];
        for (k, field) in fields.iter_mut().enumerate() {
            let before = at;
            while at > 0 && is_space(self.bytes[at - 1]) {
                at -= 1;
            }
            if k == 1 && at == before {
                return None;
            }
            let stop = at;
            while at > 0 && stop - at < 8 && self.bytes[at - 1].is_ascii_digit() {
                at -= 1;
            }
            *field = whole_number(&self.bytes[at..stop])? as u32;
        }
        Some((fields[1], fields[0], at))
    }

    /// The object with its number in front, as files have it: number, generation, object, and where
    /// its stream starts, if it has one.
    fn object_at(&self, at: usize) -> Option<(u32, u32, Object, Option<usize>)> {
        let mut parser = Parser::new(&self.bytes, at);
        let number = u32::try_from(parser.digits()?).ok()?;
        let generation = u32::try_from(parser.digits()?).ok()?;
        if !parser.takes("obj") {
            return None;
        }
        let object = parser.object()?;
        let mut start = None;
        if matches!(object, Object::Dict(_)) && parser.takes("stream") {
            if parser.peek() == Some(b'\r') {
                parser.at += 1;
            }
            if parser.peek() == Some(b'\n') {
                parser.at += 1;
            }
            start = Some(parser.at);
        }
        Some((number, generation, object, start))
    }

    /// An object by its number, and where its stream starts.
    pub fn object(&self, number: u32) -> Option<(Object, Option<usize>)> {
        match *self.places.get(&number)? {
            Place::Free => None,
            Place::Offset(offset, _) => {
                let at = offset.checked_add(self.base).filter(|&at| at < self.bytes.len())?;
                let (own, _, object, start) = self.object_at(at)?;
                if own == number { Some((object, start)) } else { None }
            }
            Place::Packed(stream, index) => {
                let packed = self.object_stream(stream)?;
                let own = packed.1.get(index as usize).filter(|own| own.0 == number);
                let place = own.or_else(|| packed.1.iter().find(|own| own.0 == number))?.1;
                Some((Parser::new(&packed.0, place).object()?, None))
            }
        }
    }

    /// What a reference leads to, or else the object itself.
    pub fn resolve(&self, object: &Object) -> Object {
        let mut object = object.clone();
        for _ in 0..8 {
            let Object::Reference(number, _) = object else { return object };
            object = self.object(number).map_or(Object::Null, |found| found.0);
        }
        Object::Null
    }

    pub fn dict(&self, object: Option<&Object>) -> Option<Dict> {
        match self.resolve(object?) {
            Object::Dict(dict) => Some(dict),
            _ => None,
        }
    }

    fn object_stream(&self, number: u32) -> Option<Packed> {
        let lock = || self.packed.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(found) = lock().iter().find(|packed| packed.0 == number) {
            return Some(found.1.clone());
        }
        // A stream of objects can't be in another one.
        let Some(&Place::Offset(offset, _)) = self.places.get(&number) else { return None };
        let at = offset.checked_add(self.base).filter(|&at| at < self.bytes.len())?;
        let (_, _, object, start) = self.object_at(at)?;
        let Object::Dict(dict) = object else { return None };
        let data = self.unpacked(&dict, start?)?;
        let first = usize::try_from(dict.get("First")?.integer()?).ok()?;
        let count = usize::try_from(dict.get("N")?.integer()?).ok()?;
        let mut parser = Parser::new(&data, 0);
        let mut places = Vec::new();
        while places.len() < count {
            let (Some(number), Some(place)) = (parser.digits(), parser.digits()) else { break };
            let place = (place as usize).checked_add(first).filter(|&place| place < data.len());
            // One that isn't there still counts for the index of those after it.
            places.push((number.min(u32::MAX as u64) as u32, place.unwrap_or(data.len())));
        }
        let packed = Arc::new((data, places));
        let mut all = lock();
        if all.len() == PACKED {
            all.remove(0);
        }
        all.push((number, packed.clone()));
        Some(packed)
    }

    /// The bytes of the stream that starts at `start`, as they are in the file.
    pub fn raw_stream(&self, dict: &Dict, start: usize) -> &[u8] {
        let length = match dict.get("Length") {
            // The length of an object stream can't be looked up in itself.
            Some(&Object::Reference(number, _)) => match self.places.get(&number) {
                Some(&Place::Offset(offset, _)) => offset
                    .checked_add(self.base)
                    .filter(|&at| at < self.bytes.len())
                    .and_then(|at| self.object_at(at))
                    .and_then(|found| found.2.integer()),
                _ => None,
            },
            Some(object) => object.integer(),
            None => None,
        };
        let rest = &self.bytes[start.min(self.bytes.len())..];
        let length = length.and_then(|length| usize::try_from(length).ok());
        if let Some(length) = length.filter(|&length| length <= rest.len()) {
            if Parser::new(rest, length).takes("endstream") {
                return &rest[..length];
            }
        }
        &rest[..find(rest, b"endstream").unwrap_or(rest.len())]
    }

    /// What a stream holds, or `None` if it is packed in a way that isn't known here.
    pub fn unpacked(&self, dict: &Dict, start: usize) -> Option<Vec<u8>> {
        let raw = self.raw_stream(dict, start);
        let filters = match dict.get("Filter") {
            None | Some(Object::Null) => return Some(raw.to_vec()),
            Some(Object::Array(items)) if items.is_empty() => return Some(raw.to_vec()),
            Some(Object::Array(items)) => items.clone(),
            Some(one) => vec![one.clone()],
        };
        let is_known = filters.len() == 1
            && matches!(&filters[0], Object::Name(name) if name == b"FlateDecode" || name == b"Fl");
        if !is_known {
            return None;
        }
        let data = unzlib(raw, MOST_BYTES);
        let settings = match dict.get("DecodeParms") {
            Some(Object::Array(items)) => items.first().cloned(),
            other => other.cloned(),
        };
        match settings {
            Some(Object::Dict(settings)) => unpredicted(data, &settings),
            _ => Some(data),
        }
    }

    /// Lists the pages in their order.
    fn find_pages(&mut self) -> Option<()> {
        struct Node {
            number: u32,
            generation: u32,
            depth: usize,
            above: [Option<Object>; 4],
        }
        const INHERITED: [&str; 4] = ["Resources", "MediaBox", "CropBox", "Rotate"];
        let root = self.dict(self.trailer.get("Root"))?;
        let Some(&Object::Reference(number, generation)) = root.get("Pages") else { return None };
        let mut waiting =
            vec![Node { number, generation, depth: 0, above: [const { None }; 4] }];
        let mut seen: BTreeMap<u32, ()> = BTreeMap::new();
        let mut pages = Vec::new();
        while let Some(node) = waiting.pop() {
            let Some((Object::Dict(dict), _)) = self.object(node.number) else {
                // The list of objects may be wrong, and then a search can still find it.
                if self.list.is_some() {
                    return None;
                }
                continue;
            };
            let mut above = node.above;
            for (value, key) in above.iter_mut().zip(INHERITED) {
                if let Some(own) = dict.get(key).filter(|own| **own != Object::Null) {
                    *value = Some(own.clone());
                }
            }
            let kids = match dict.get("Kids").map(|kids| self.resolve(kids)) {
                Some(Object::Array(kids)) if !dict.has_name("Type", "Page") => kids,
                _ => {
                    let page = self.page(node.number, node.generation, dict, above);
                    pages.push(page);
                    if pages.len() == MOST_PAGES {
                        break;
                    }
                    continue;
                }
            };
            if node.depth == DEEPEST_TREE || seen.insert(node.number, ()).is_some() {
                continue;
            }
            for kid in kids.iter().rev() {
                if let &Object::Reference(number, generation) = kid {
                    let (depth, above) = (node.depth + 1, above.clone());
                    waiting.push(Node { number, generation, depth, above });
                }
            }
        }
        self.pages = pages;
        if self.pages.is_empty() { None } else { Some(()) }
    }

    fn page(&self, number: u32, generation: u32, dict: Dict, above: [Option<Object>; 4]) -> Page {
        let [resources, media, crop, rotate] = above;
        let media = media.and_then(|media| self.rectangle(&media)).unwrap_or([0., 0., 612., 792.]);
        let shown = match crop.and_then(|crop| self.rectangle(&crop)) {
            Some(crop) => {
                let left_bottom = [media[0].max(crop[0]), media[1].max(crop[1])];
                let right_top = [media[2].min(crop[2]), media[3].min(crop[3])];
                [left_bottom[0], left_bottom[1], right_top[0], right_top[1]]
            }
            None => media,
        };
        let rotate = rotate.and_then(|rotate| self.resolve(&rotate).integer()).unwrap_or(0);
        let quarter_turns = (rotate / 90).rem_euclid(4) as usize;
        Page { number, generation, dict, resources, shown, quarter_turns }
    }

    /// Left, bottom, right and top, or `None` if it holds nothing.
    fn rectangle(&self, object: &Object) -> Option<[f64; 4]> {
        let Object::Array(items) = self.resolve(object) else { return None };
        let mut sides = [0.0; 4];
        for (side, item) in sides.iter_mut().zip(&items) {
            *side = self.resolve(item).number()?;
        }
        let [a, b, c, d] = sides;
        let sides = [a.min(c), b.min(d), a.max(c), b.max(d)];
        if sides[0] < sides[2] && sides[1] < sides[3] { Some(sides) } else { None }
    }
}

/// Undoes a PNG filter, which lists of objects often have.
fn unpredicted(data: Vec<u8>, settings: &Dict) -> Option<Vec<u8>> {
    let setting = |key: &str, usual: i64| settings.get(key).and_then(Object::integer).unwrap_or(usual);
    if setting("Predictor", 1) == 1 {
        return Some(data);
    }
    let (colors, bits, columns) =
        (setting("Colors", 1), setting("BitsPerComponent", 8), setting("Columns", 1));
    let is_usual = (1..=32).contains(&colors) && bits == 8 && (1..1 << 24).contains(&columns);
    if setting("Predictor", 1) < 10 || !is_usual {
        return None;
    }
    let (step, length) = (colors as usize, (colors * columns) as usize);
    let mut out: Vec<u8> = Vec::with_capacity(data.len());
    let mut above = vec![0u8; length];
    for row in data.chunks(length + 1) {
        let mut own = row[1..].to_vec();
        own.resize(length, 0);
        for i in 0..length {
            let left = if i >= step { own[i - step] as i32 } else { 0 };
            let up = above[i] as i32;
            let corner = if i >= step { above[i - step] as i32 } else { 0 };
            let guess = match row[0] {
                1 => left,
                2 => up,
                3 => (left + up) / 2,
                4 => {
                    let near = left + up - corner;
                    let far = [(near - left).abs(), (near - up).abs(), (near - corner).abs()];
                    if far[0] <= far[1] && far[0] <= far[2] {
                        left
                    } else if far[1] <= far[2] {
                        up
                    } else {
                        corner
                    }
                }
                _ => 0,
            };
            own[i] = own[i].wrapping_add(guess as u8);
        }
        out.extend_from_slice(&own);
        above = own;
    }
    Some(out)
}

/// Where `what` starts first.
pub fn find(bytes: &[u8], what: &[u8]) -> Option<usize> {
    let mut from = 0;
    while let Some(next) = bytes[from..].iter().position(|&byte| byte == what[0]) {
        from += next;
        if bytes[from..].starts_with(what) {
            return Some(from);
        }
        from += 1;
    }
    None
}

fn find_last(bytes: &[u8], what: &[u8]) -> Option<usize> {
    (0..bytes.len()).rev().find(|&at| bytes[at..].starts_with(what))
}
