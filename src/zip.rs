// SPDX-License-Identifier: Apache-2.0

//! Packs files into a ZIP archive, which is what a Word document is.

use crate::crc::Crc;
use crate::deflate::deflate;

/// A file always gets this date, 1 January 1980, so that the same pages give the same bytes.
const DATE: u16 = 0x21;
/// The version of the format that has Deflate, and the flag for names in UTF-8.
const VERSION: u16 = 20;
const UTF8: u16 = 0x800;
const STORED: u16 = 0;
const DEFLATED: u16 = 8;

/// `None` if a file is too large for the format, which holds less than 4 GB.
pub fn pack(files: &[(&str, &[u8])]) -> Option<Vec<u8>> {
    let crc = Crc::new();
    let (mut out, mut list) = (Vec::new(), Vec::new());
    for &(name, bytes) in files {
        // Pictures are small already.
        let is_picture = name.ends_with(".jpg");
        let packed = if is_picture { bytes.to_vec() } else { deflate(bytes) };
        let method = if is_picture { STORED } else { DEFLATED };
        let start = u32::try_from(out.len()).ok()?;
        let sizes =
            [crc.of(bytes), u32::try_from(packed.len()).ok()?, u32::try_from(bytes.len()).ok()?];
        let mut common = Vec::new();
        for value in [VERSION, UTF8, method, 0, DATE] {
            common.extend_from_slice(&value.to_le_bytes());
        }
        for value in sizes {
            common.extend_from_slice(&value.to_le_bytes());
        }
        common.extend_from_slice(&(name.len() as u16).to_le_bytes());
        common.extend_from_slice(&[0, 0]);

        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&common);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&packed);

        list.extend_from_slice(b"PK\x01\x02");
        list.extend_from_slice(&VERSION.to_le_bytes());
        list.extend_from_slice(&common);
        // No comment, the first disk, and no attributes.
        list.extend_from_slice(&[0; 10]);
        list.extend_from_slice(&start.to_le_bytes());
        list.extend_from_slice(name.as_bytes());
    }
    let count = u16::try_from(files.len()).ok()?.to_le_bytes();
    let (size, start) = (u32::try_from(list.len()).ok()?, u32::try_from(out.len()).ok()?);
    out.extend_from_slice(&list);
    out.extend_from_slice(b"PK\x05\x06\0\0\0\0");
    out.extend_from_slice(&count);
    out.extend_from_slice(&count);
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(&start.to_le_bytes());
    out.extend_from_slice(&[0, 0]);
    Some(out)
}
