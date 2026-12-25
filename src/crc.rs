// SPDX-License-Identifier: Apache-2.0

//! CRC-32 with the polynomial that zlib and PNG use, eight bytes at a time.

pub struct Crc {
    tables: Vec<[u32; 256]>,
}

impl Crc {
    pub fn new() -> Crc {
        let mut tables = vec![[0u32; 256]; 8];
        for i in 0..256usize {
            let mut value = i as u32;
            for _ in 0..8 {
                value = if value & 1 == 1 { 0xEDB8_8320 ^ (value >> 1) } else { value >> 1 };
            }
            tables[0][i] = value;
        }
        for t in 1..8usize {
            for i in 0..256usize {
                let before = tables[t - 1][i];
                tables[t][i] = (before >> 8) ^ tables[0][(before & 0xFF) as usize];
            }
        }
        Crc { tables }
    }

    pub fn of(&self, bytes: &[u8]) -> u32 {
        self.of_more(0, bytes)
    }

    /// The checksum of what has the checksum `before`, with more bytes after it. That of nothing
    /// is 0.
    pub fn of_more(&self, before: u32, bytes: &[u8]) -> u32 {
        let t = &self.tables;
        let mut crc = !before;
        let whole = bytes.len() / 8 * 8;
        let mut i = 0;
        while i < whole {
            let b = &bytes[i..i + 8];
            let low = crc ^ u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            crc = t[7][(low & 0xFF) as usize]
                ^ t[6][((low >> 8) & 0xFF) as usize]
                ^ t[5][((low >> 16) & 0xFF) as usize]
                ^ t[4][(low >> 24) as usize]
                ^ t[3][b[4] as usize]
                ^ t[2][b[5] as usize]
                ^ t[1][b[6] as usize]
                ^ t[0][b[7] as usize];
            i += 8;
        }
        for &byte in &bytes[whole..] {
            crc = (crc >> 8) ^ t[0][((crc ^ byte as u32) & 0xFF) as usize];
        }
        !crc
    }
}
