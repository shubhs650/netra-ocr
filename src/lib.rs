// SPDX-License-Identifier: Apache-2.0

//! Netra: a CPU OCR engine in Rattle.
//!
//! Every file here is valid for two compilers. Rattle builds the engine that ships, and `rustc`
//! builds the same source as a check, since their outputs have to match bit for bit.

pub mod act;
pub mod beam;
pub mod boxes;
pub mod choose;
pub mod clean;
pub mod conv;
pub mod crc;
pub mod crew;
pub mod ctc;
pub mod cut;
pub mod dashes;
pub mod deflate;
pub mod devanagari;
pub mod document;
pub mod dwconv;
pub mod elementwise;
pub mod excel;
pub mod forest;
pub mod gemm;
pub mod grid;
pub mod heads;
pub mod html;
pub mod hyphens;
pub mod jpeg;
pub mod jpeg_writer;
pub mod langid;
pub mod language;
pub mod lines;
pub mod lists;
pub mod look;
pub mod margin;
pub mod markdown;
pub mod message;
pub mod net;
pub mod order;
pub mod output;
pub mod overlay;
pub mod page;
pub mod pairs;
pub mod pdf;
pub mod pictures;
pub mod quality;
pub mod quant;
pub mod queue;
pub mod read;
pub mod reference;
pub mod regions;
pub mod resample;
pub mod serve;
pub mod shape;
pub mod sideways;
pub mod sight;
pub mod skew;
pub mod spans;
pub mod stem;
pub mod structure;
pub mod tables;
pub mod tensor;
pub mod weights;
pub mod word;
pub mod zip;
