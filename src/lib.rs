// SPDX-License-Identifier: Apache-2.0

//! Netra: a CPU OCR engine in Rattle.
//!
//! Every file here is valid for two compilers. Rattle builds the engine that ships, and `rustc`
//! builds the same source as a check, since their outputs have to match bit for bit.

pub mod act;
pub mod conv;
pub mod crc;
pub mod dwconv;
pub mod elementwise;
pub mod gemm;
pub mod message;
pub mod net;
pub mod output;
pub mod page;
pub mod queue;
pub mod reference;
pub mod resample;
pub mod serve;
pub mod shape;
pub mod stem;
pub mod tensor;
pub mod weights;
