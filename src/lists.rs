// SPDX-License-Identifier: Apache-2.0

//! Tells lists in columns, such as a book's index, from tables. Both have lines side by side, but a
//! list is read down each column. `train/netra/lists.py` is the plain version.

/// Letters of an entry that count for the alphabet.
const LETTERS: usize = 3;
/// Rows that make a column a list.
const FEWEST_ROWS: usize = 5;

/// They can stand after an entry instead of a number.
const MARKS: [char; 5] = ['*', '?', '†', '‡', '§'];
/// Signs of Roman numerals in the order in which they stand, and how many of each there can be.
/// Old books write IIII too.
const ROMAN: [(&str, usize); 13] = [
    ("m", 4),
    ("cm", 1),
    ("d", 1),
    ("cd", 1),
    ("c", 4),
    ("xc", 1),
    ("l", 1),
    ("xl", 1),
    ("x", 4),
    ("ix", 1),
    ("v", 1),
    ("iv", 1),
    ("i", 4),
];

/// Whether a word is a Roman numeral, all in capitals or all in small letters.
fn is_roman(word: &str) -> bool {
    let small = word.to_ascii_lowercase();
    if word != small && word != word.to_ascii_uppercase() {
        return false;
    }
    let mut rest = small.as_str();
    for (sign, most) in ROMAN {
        for _ in 0..most {
            rest = rest.strip_prefix(sign).unwrap_or(rest);
        }
    }
    rest.is_empty()
}

/// What a line's text shows of a list.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Look {
    /// Its first letters, if it starts with a capital, as a number that goes up in the alphabet.
    key: Option<u32>,
    /// It starts with a letter, and isn't just Roman numerals.
    starts: bool,
    /// It ends with a number, or with a mark that can stand for one.
    ends: bool,
    /// It has two numbers with a comma and a space between them.
    is_series: bool,
}

impl Look {
    pub fn new(text: &str) -> Look {
        let ends_marked = text.trim_end().ends_with(MARKS);
        let words = || text.split(|char: char| !char.is_ascii_alphanumeric());
        let mut known = words().filter(|word| !word.is_empty());
        let Some(first) = known.next() else { return Look { ends: ends_marked, ..Look::default() } };
        let last = known.last().unwrap_or(first);
        let ends = last.ends_with(|char: char| char.is_ascii_digit()) || is_roman(last);
        let has_letter = first.starts_with(|char: char| char.is_ascii_alphabetic());
        let starts = has_letter && !words().all(is_roman);
        let key = (starts && first.starts_with(|char: char| char.is_ascii_uppercase())).then(|| {
            let letters = text.chars().filter(|char| char.is_ascii_alphabetic());
            let codes = letters.map(|char| char.to_ascii_lowercase() as u32 - 'a' as u32 + 1);
            codes.chain([0; LETTERS]).take(LETTERS).fold(0, |key, code| 32 * key + code)
        });
        let is_series = text.as_bytes().windows(4).any(|part| {
            part[0].is_ascii_digit() && &part[1..3] == b", " && part[3].is_ascii_digit()
        });
        Look { key, starts, ends: ends || ends_marked, is_series }
    }

    /// Only numbers and marks.
    fn is_number(&self) -> bool {
        self.ends && !self.starts
    }
}

/// Whether most of these lines are only numbers and marks.
pub fn are_numbers(looks: &[Look], some: &[usize]) -> bool {
    10 * some.iter().filter(|&&i| looks[i].is_number()).count() >= 8 * some.len()
}

/// The lists that these columns are, from left to right, or none if they aren't lists. The lines of
/// a list may stand in two columns: the entries, and the numbers of their pages. `rows` puts lines
/// side by side into rows.
pub fn find_lists(
    looks: &[Look],
    columns: &[Vec<usize>],
    rows: impl Fn(&[usize]) -> Vec<Vec<usize>>,
) -> Option<Vec<Vec<usize>>> {
    let mut lists: Vec<Vec<usize>> = Vec::new();
    for column in columns {
        match lists.last_mut() {
            Some(list) if are_numbers(looks, column) => list.extend_from_slice(column),
            _ => lists.push(column.clone()),
        }
    }
    let (mut found, mut others, mut before) = (0, 0, None);
    for list in &lists {
        let rows = rows(list);
        let is_entry = |row: &&Vec<usize>| {
            let (first, last) = (&looks[row[0]], &looks[row[row.len() - 1]]);
            last.ends && (first.starts || last.is_series)
        };
        let entries = rows.iter().filter(is_entry).count();
        if rows.len() >= FEWEST_ROWS {
            if 3 * entries >= rows.len() { found += 1 } else { others += 1 }
        }
        let keys: Vec<u32> = rows.iter().filter_map(|row| looks[row[0]].key).collect();
        let (Some(&first), Some(&last)) = (keys.first(), keys.last()) else {
            before = None;
            continue;
        };
        let drops = keys.windows(2).filter(|pair| pair[1] < pair[0]).count();
        let is_sorted = keys.len() >= FEWEST_ROWS && 7 * drops <= keys.len() && first < last;
        if is_sorted && before.is_some_and(|before| first >= before) {
            return Some(lists);
        }
        before = is_sorted.then_some(last);
    }
    (found >= 2 && others == 0).then_some(lists)
}
