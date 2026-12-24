// SPDX-License-Identifier: Apache-2.0

//! The pages that the page source sends through a pipe. `docs/PIPE.md` has the format.
//!
//! The page source handles hostile files, so nothing it sends is trusted. Every size is checked
//! before any memory is set aside for it.

use crate::page::{GreyPage, Line, PageText, Word, join};
use std::io::Read;

pub const HEADER: usize = 64;
const MAX_SIDE: usize = 20_000;
/// The most bytes in one message. The largest page, with some padding, fits.
const MAX_BYTES: usize = 128 << 20;
/// The most bytes that a row may have after its last pixel.
const MAX_PADDING: usize = 4096;
pub const MAX_PAGES: usize = 1 << 20;
/// Payloads are read in parts of this size, so a header alone can't claim much memory.
const PART: usize = 1 << 20;

pub enum Message {
    /// The pixels are in the buffer that was passed in.
    Grey,
    /// A JPEG file is in the buffer, in place of the pixels.
    Jpeg,
    /// The page's text layer.
    Words(PageText),
    /// The page's text layer, and the pixels are in the buffer that was passed in.
    Both(PageText),
    /// The page couldn't be opened, and this is why.
    Failed(String),
    /// Every page was sent, and `turn` is how many there were.
    End,
    /// There won't be any more pages, and this is why.
    Refused(String),
}

pub struct Received {
    /// The page's place in the output, from 0.
    pub turn: usize,
    /// The page's place in the document, from 0.
    pub page: usize,
    pub dpi: usize,
    pub message: Message,
}

struct Header {
    kind: usize,
    turn: usize,
    page: usize,
    width: usize,
    height: usize,
    stride: usize,
    dpi: usize,
    len: usize,
    /// Whether the page in color comes after the payload.
    has_colors: bool,
}

impl Header {
    /// Bytes of the page in color, which is half as wide and high and has three for each pixel.
    fn colors(&self) -> usize {
        let size = 3 * self.width.div_ceil(2) * self.height.div_ceil(2);
        if self.has_colors { size } else { 0 }
    }
}

/// Reads one message. A grey page's pixels go into `page`, whose memory is reused.
pub fn receive(input: &mut impl Read, page: &mut GreyPage) -> Result<Received, &'static str> {
    let mut bytes = [0u8; HEADER];
    if input.read_exact(&mut bytes).is_err() {
        return Err("the page source stopped before its last page");
    }
    let header = parse(&bytes)?;
    let message = match header.kind {
        1 | 5 => {
            read_payload(input, header.len, &mut page.pixels)?;
            (page.width, page.height) = (header.width, header.height);
            (page.stride, page.dpi) = (header.stride, header.dpi);
            if header.kind == 1 { Message::Grey } else { Message::Jpeg }
        }
        2 => {
            let mut payload = Vec::new();
            read_payload(input, header.len, &mut payload)?;
            Message::Words(words(&payload, header.width, header.height)?)
        }
        7 => {
            let mut length = [0u8; 4];
            read_payload_part(input, &mut length)?;
            let length = u32::from_le_bytes(length) as usize;
            let pixels = header.stride * header.height;
            if header.len < 4 || length != (header.len - 4).wrapping_sub(pixels) {
                return Err("a page's size doesn't add up");
            }
            let mut payload = Vec::new();
            read_payload(input, length, &mut payload)?;
            let words = words(&payload, header.width, header.height)?;
            read_payload(input, pixels, &mut page.pixels)?;
            (page.width, page.height) = (header.width, header.height);
            (page.stride, page.dpi) = (header.stride, header.dpi);
            Message::Both(words)
        }
        3 | 6 => {
            let mut payload = Vec::new();
            read_payload(input, header.len, &mut payload)?;
            let Ok(reason) = std::str::from_utf8(&payload) else {
                return Err("a message's text isn't UTF-8");
            };
            let reason = String::from(reason);
            if header.kind == 3 { Message::Failed(reason) } else { Message::Refused(reason) }
        }
        _ => Message::End,
    };
    if matches!(message, Message::Grey | Message::Jpeg | Message::Both(_)) {
        read_payload(input, header.colors(), &mut page.colors)?;
    }
    Ok(Received { turn: header.turn, page: header.page, dpi: header.dpi, message })
}

fn parse(bytes: &[u8; HEADER]) -> Result<Header, &'static str> {
    if bytes[..4] != *b"NPG1" || bytes[4..6] != [1, 0] {
        return Err("the input isn't a stream of pages");
    }
    if bytes[40] > 1 || bytes[41..].iter().any(|&b| b != 0) {
        return Err("a message has reserved fields set");
    }
    let kind = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
    let len = word(bytes, 32) as u64 | (word(bytes, 36) as u64) << 32;
    if len > MAX_BYTES as u64 {
        return Err("a message is too long");
    }
    let header = Header {
        kind,
        turn: word(bytes, 8) as usize,
        page: word(bytes, 12) as usize,
        width: word(bytes, 16) as usize,
        height: word(bytes, 20) as usize,
        stride: word(bytes, 24) as usize,
        dpi: word(bytes, 28) as usize,
        len: len as usize,
        has_colors: bytes[40] == 1,
    };
    if header.has_colors && !matches!(header.kind, 1 | 5 | 7) {
        return Err("a message without pixels has colors");
    }
    if header.turn > MAX_PAGES || header.page > MAX_PAGES {
        return Err("a page number is too large");
    }
    let has_size = (1..=MAX_SIDE).contains(&header.width)
        && (1..=MAX_SIDE).contains(&header.height)
        && (1..=10_000).contains(&header.dpi);
    if has_size && header.colors() > MAX_BYTES {
        return Err("a message is too long");
    }
    match header.kind {
        1 => {
            // With these limits, the product can't overflow.
            let fits = has_size
                && header.stride >= header.width
                && header.stride <= header.width + MAX_PADDING
                && header.stride * header.height == header.len;
            if !fits {
                return Err("a page's size doesn't add up");
            }
        }
        7 => {
            let fits = has_size
                && header.stride >= header.width
                && header.stride <= header.width + MAX_PADDING
                && header.stride * header.height + 4 <= header.len;
            if !fits {
                return Err("a page's size doesn't add up");
            }
        }
        2 | 5 => {
            if !has_size || header.stride != 0 {
                return Err("a page's size doesn't add up");
            }
        }
        3 | 6 => {
            if header.len > 4096 {
                return Err("a message is too long");
            }
        }
        4 => {
            if header.len != 0 {
                return Err("a message is too long");
            }
        }
        _ => return Err("a message has an unknown kind"),
    }
    Ok(header)
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn read_payload_part(input: &mut impl Read, to: &mut [u8]) -> Result<(), &'static str> {
    input.read_exact(to).map_err(|_| "the page source stopped in the middle of a page")
}

/// Makes `to` hold the next `len` bytes.
fn read_payload(input: &mut impl Read, len: usize, to: &mut Vec<u8>) -> Result<(), &'static str> {
    to.truncate(len);
    let mut done = 0;
    while done < len {
        let end = len.min((done + PART).max(to.len()));
        if to.len() < end {
            to.resize(end, 0);
        }
        read_payload_part(input, &mut to[done..end])?;
        done = end;
    }
    Ok(())
}

/// Puts the words of a text layer into lines.
fn words(payload: &[u8], width: usize, height: usize) -> Result<PageText, &'static str> {
    let mut page = PageText { width, height, ..PageText::default() };
    let mut last = None;
    let mut rest = payload;
    while !rest.is_empty() {
        if rest.len() < 28 {
            return Err("a word is cut off");
        }
        let at = |i: usize| word(rest, 4 * i) as usize;
        let (block, line, len) = (at(0), at(1), at(6));
        let (left, top, right, bottom) = (at(2), at(3), at(4), at(5));
        let is_inside = left <= right && right <= width && top <= bottom && bottom <= height;
        if !is_inside || block > MAX_BYTES || line > MAX_BYTES {
            return Err("a word is outside its page");
        }
        if len > rest.len() - 28 {
            return Err("a word is cut off");
        }
        let Ok(text) = std::str::from_utf8(&rest[28..28 + len]) else {
            return Err("a message's text isn't UTF-8");
        };
        let bounds = [left as i32, top as i32, right as i32, bottom as i32];
        let word = Word { text: String::from(text), confidence: 1.0, bounds, ..Word::default() };
        if last != Some((block, line)) {
            if matches!(last, Some(before) if (block, line) < before) {
                return Err("a page's lines are out of order");
            }
            last = Some((block, line));
            page.lines.push(Line {
                text: String::new(),
                confidence: 1.0,
                bounds,
                direction: [1.0, 0.0],
                block,
                ..Line::default()
            });
        }
        let count = page.lines.len();
        let line = &mut page.lines[count - 1];
        if !line.words.is_empty() {
            line.text.push(' ');
        }
        line.text.push_str(text);
        line.bounds = join(line.bounds, bounds);
        line.words.push(word);
        rest = &rest[28 + len..];
    }
    Ok(page)
}
