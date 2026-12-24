// SPDX-License-Identifier: Apache-2.0

//! The weights file: a model's layers, its tensors and some text. `docs/WEIGHTS_FORMAT.md`
//! describes it. Nothing in the file is trusted, so every number is checked before it is used.

use crate::crc::Crc;

pub const MAGIC: [u8; 8] = *b"NETRAWT1";
pub const VERSION: u32 = 1;
const HEADER: usize = 64;
const RECORD: usize = 64;
const ALIGN: usize = 64;
const MAX_NODES: usize = 4096;
const MAX_TENSORS: usize = 16384;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Error(pub &'static str);

/// A layer as the file has it. `net` checks what the numbers mean.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub op: u32,
    pub act: u32,
    /// Value 0 is the network's input, and value `i + 1` is what node `i` returns.
    pub in0: u32,
    pub in1: u32,
    /// Output channels.
    pub cout: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub top: u32,
    pub bottom: u32,
    pub left: u32,
    pub right: u32,
    pub weight: u32,
    pub bias: u32,
    /// For a layer with 8-bit weights: a number for each input channel and each output.
    pub scales: u32,
}

/// The number that stands for no input, or no tensor.
pub const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Float,
    /// From -128 to 127.
    Byte,
}

impl Format {
    fn size(self) -> usize {
        match self {
            Format::Float => 4,
            Format::Byte => 1,
        }
    }
}

pub struct Entry {
    pub name: String,
    pub dims: Vec<usize>,
    pub format: Format,
    /// Where it starts among the numbers of its format, and how many it has.
    start: usize,
    len: usize,
}

pub struct File {
    pub nodes: Vec<Node>,
    pub tensors: Vec<Entry>,
    pub texts: Vec<(String, String)>,
    floats: Vec<f32>,
    bytes: Vec<i8>,
}

impl File {
    pub fn read(path: &str) -> Result<File, Error> {
        let Ok(bytes) = std::fs::read(path) else {
            return Err(Error("can't read the weights file"));
        };
        File::parse(&bytes)
    }

    pub fn parse(bytes: &[u8]) -> Result<File, Error> {
        if bytes.len() < HEADER {
            return Err(Error("weights: the file is shorter than its header"));
        }
        if bytes[..8] != MAGIC {
            return Err(Error("weights: not a Netra weights file"));
        }
        if word(bytes, 8) != VERSION {
            return Err(Error("weights: unknown version"));
        }
        if long(bytes, 16) != bytes.len() as u64 {
            return Err(Error("weights: the file has the wrong length"));
        }
        if Crc::new().of(&bytes[HEADER..]) != word(bytes, 12) {
            return Err(Error("weights: wrong checksum"));
        }
        if word(bytes, 48) != 0 || word(bytes, 52) != 0 || long(bytes, 56) != 0 {
            return Err(Error("weights: reserved fields are set"));
        }

        let (node_count, tensor_count) = (word(bytes, 24) as usize, word(bytes, 28) as usize);
        if node_count > MAX_NODES || tensor_count > MAX_TENSORS {
            return Err(Error("weights: too many layers or tensors"));
        }
        let tensors_at = HEADER + node_count * RECORD;
        let texts_at = tensors_at + tensor_count * RECORD;
        let (text_len, data_at) = (long(bytes, 32), long(bytes, 40));
        if data_at > bytes.len() as u64 || text_len > data_at {
            return Err(Error("weights: a table is outside the file"));
        }
        let (text_len, data_at) = (text_len as usize, data_at as usize);
        if data_at % ALIGN != 0 || texts_at > data_at || text_len > data_at - texts_at {
            return Err(Error("weights: tables overlap"));
        }

        let mut nodes = Vec::with_capacity(node_count);
        for i in 0..node_count {
            nodes.push(node(&bytes[HEADER + i * RECORD..HEADER + (i + 1) * RECORD]));
        }
        let mut tensors = Vec::with_capacity(tensor_count);
        let (mut floats, mut small) = (Vec::new(), Vec::new());
        let mut end = data_at;
        for i in 0..tensor_count {
            let record = &bytes[tensors_at + i * RECORD..tensors_at + (i + 1) * RECORD];
            let mut entry = entry(record, end, bytes.len())?;
            let start = end.next_multiple_of(ALIGN);
            if bytes[end..start].iter().any(|&b| b != 0) {
                return Err(Error("weights: bytes between two tensors"));
            }
            end = start + entry.len * entry.format.size();
            match entry.format {
                Format::Float => {
                    entry.start = floats.len();
                    for b in bytes[start..end].chunks_exact(4) {
                        let value = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        if !value.is_finite() {
                            return Err(Error("weights: a value isn't finite"));
                        }
                        floats.push(value);
                    }
                }
                Format::Byte => {
                    entry.start = small.len();
                    small.extend(bytes[start..end].iter().map(|&b| b as i8));
                }
            }
            tensors.push(entry);
        }
        if end != bytes.len() {
            return Err(Error("weights: bytes after the last tensor"));
        }
        let texts = texts(&bytes[texts_at..texts_at + text_len])?;
        Ok(File { nodes, tensors, texts, floats, bytes: small })
    }

    /// A tensor's numbers, or none if they are bytes.
    pub fn values(&self, tensor: usize) -> &[f32] {
        let entry = &self.tensors[tensor];
        match entry.format {
            Format::Float => &self.floats[entry.start..entry.start + entry.len],
            Format::Byte => &[],
        }
    }

    /// A tensor's bytes, or none if they are other numbers.
    pub fn bytes(&self, tensor: usize) -> &[i8] {
        let entry = &self.tensors[tensor];
        match entry.format {
            Format::Float => &[],
            Format::Byte => &self.bytes[entry.start..entry.start + entry.len],
        }
    }

    pub fn find(&self, name: &str) -> Option<usize> {
        self.tensors.iter().position(|t| t.name.as_str() == name)
    }

    pub fn text(&self, key: &str) -> Option<&str> {
        for (k, v) in &self.texts {
            if k.as_str() == key {
                return Some(v.as_str());
            }
        }
        None
    }
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn long(bytes: &[u8], at: usize) -> u64 {
    word(bytes, at) as u64 | (word(bytes, at + 4) as u64) << 32
}

fn node(record: &[u8]) -> Node {
    let at = |i: usize| word(record, 4 * i);
    Node {
        op: at(0),
        act: at(1),
        in0: at(2),
        in1: at(3),
        cout: at(4),
        kh: at(5),
        kw: at(6),
        sh: at(7),
        sw: at(8),
        top: at(9),
        bottom: at(10),
        left: at(11),
        right: at(12),
        weight: at(13),
        bias: at(14),
        scales: at(15),
    }
}

/// Reads a tensor's record. The tensor has to start at the first aligned byte after `end`, where
/// the one before it stops, so no two can overlap. The caller finds out its `start`.
fn entry(record: &[u8], end: usize, file_len: usize) -> Result<Entry, Error> {
    let name_len = record[..24].iter().position(|&b| b == 0).unwrap_or(24);
    let Ok(name) = std::str::from_utf8(&record[..name_len]) else {
        return Err(Error("weights: a tensor's name isn't text"));
    };
    let format = match word(record, 24) {
        0 => Format::Float,
        1 => Format::Byte,
        _ => return Err(Error("weights: unknown number format")),
    };
    let rank = word(record, 28) as usize;
    if rank > 4 {
        return Err(Error("weights: a tensor has more than 4 dimensions"));
    }
    let mut dims = Vec::with_capacity(rank);
    let mut count = 1u64;
    for i in 0..rank {
        let dim = word(record, 32 + 4 * i);
        // Each step's count is below 2^32, so the product can't overflow.
        count *= dim as u64;
        if count > u32::MAX as u64 {
            return Err(Error("weights: a tensor is too large"));
        }
        dims.push(dim as usize);
    }
    let (offset, len) = (long(record, 48), long(record, 56));
    if len != count * format.size() as u64 {
        return Err(Error("weights: a tensor's length doesn't match its shape"));
    }
    if offset != end.next_multiple_of(ALIGN) as u64 || offset > file_len as u64 {
        return Err(Error("weights: a tensor is out of place"));
    }
    if len > file_len as u64 - offset {
        return Err(Error("weights: a tensor is outside the file"));
    }
    Ok(Entry { name: String::from(name), dims, format, start: 0, len: count as usize })
}

fn texts(mut bytes: &[u8]) -> Result<Vec<(String, String)>, Error> {
    let mut texts = Vec::new();
    while !bytes.is_empty() {
        if bytes.len() < 8 {
            return Err(Error("weights: a text is cut off"));
        }
        let (key, value) = (word(bytes, 0) as usize, word(bytes, 4) as usize);
        bytes = &bytes[8..];
        if key > bytes.len() || value > bytes.len() - key {
            return Err(Error("weights: a text is cut off"));
        }
        let (Ok(k), Ok(v)) =
            (std::str::from_utf8(&bytes[..key]), std::str::from_utf8(&bytes[key..key + value]))
        else {
            return Err(Error("weights: a text isn't UTF-8"));
        };
        texts.push((String::from(k), String::from(v)));
        bytes = &bytes[key + value..];
    }
    Ok(texts)
}
