// SPDX-License-Identifier: Apache-2.0

//! Reading order: splits the page into zones, zones into columns, and columns into blocks.
//! `train/netra/pipeline.py` is the plain version.

/// The narrowest gap between columns, in heights of the lines around it.
const SMALLEST_GUTTER: f64 = 1.0;
const DEEPEST: usize = 6;
/// Lines overlap up and down if they do so within this share of their height, to each side.
const REACH: f64 = 0.35;

/// A line's box in the upright page.
#[derive(Clone, Copy, Debug)]
pub struct Box {
    pub x0: f64,
    pub x1: f64,
    /// Of its center.
    pub y: f64,
    pub height: f64,
}

impl Box {
    fn top(&self) -> f64 {
        self.y - REACH * self.height
    }

    fn bottom(&self) -> f64 {
        self.y + REACH * self.height
    }
}

/// Lines from left to right.
pub type Row = Vec<usize>;
/// Rows from top to bottom.
pub type Block = Vec<Row>;

/// Blocks of rows of indices into `boxes`, in the order that a person reads them.
pub fn order(boxes: &[Box]) -> Vec<Block> {
    let mut blocks = Vec::new();
    let all: Vec<usize> = (0..boxes.len()).collect();
    order_some(boxes, &all, 0, &mut blocks);
    blocks
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

/// The right ends of gaps at least this wide that no line reaches into, from left to right.
fn gutters(boxes: &[Box], which: impl Iterator<Item = usize>, least: f64) -> Vec<f64> {
    let mut spans: Vec<(f64, f64)> = which.map(|i| (boxes[i].x0, boxes[i].x1)).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut found = Vec::new();
    let mut end = f64::INFINITY;
    for (i, &(x0, x1)) in spans.iter().enumerate() {
        if i > 0 && x0 - end >= least {
            found.push(x0);
        }
        end = if i == 0 { x1 } else { end.max(x1) };
    }
    found
}

/// Groups of lines, from top to bottom, with a horizontal cut between each two.
fn bands(boxes: &[Box], which: &[usize]) -> Vec<Vec<usize>> {
    let mut sorted = which.to_vec();
    sorted.sort_by(|&a, &b| boxes[a].top().total_cmp(&boxes[b].top()).then(a.cmp(&b)));
    let mut bands: Vec<Vec<usize>> = Vec::new();
    let mut end = f64::NEG_INFINITY;
    for i in sorted {
        match bands.last_mut() {
            Some(band) if boxes[i].top() < end => {
                band.push(i);
                end = end.max(boxes[i].bottom());
            }
            _ => {
                bands.push(vec![i]);
                end = boxes[i].bottom();
            }
        }
    }
    bands
}

/// From the bottom of one band to the top of the next.
fn space(boxes: &[Box], above: &[usize], below: &[usize]) -> f64 {
    let end = above.iter().fold(f64::NEG_INFINITY, |end, &i| end.max(boxes[i].bottom()));
    below.iter().fold(f64::INFINITY, |top, &i| top.min(boxes[i].top())) - end
}

/// Joins bands into zones, as long as they keep the zone's gutters.
fn zones(boxes: &[Box], which: &[usize], usual: f64) -> Vec<Vec<Vec<usize>>> {
    let least = SMALLEST_GUTTER * usual;
    let mut zones: Vec<Vec<Vec<usize>>> = Vec::new();
    // Of the last zone.
    let mut count = 0;
    for band in bands(boxes, which) {
        let own = gutters(boxes, band.iter().copied(), least).len();
        if let Some(zone) = zones.last_mut() {
            let lines = zone.iter().flatten().chain(&band).copied();
            let is_plain = own == 0 && count == 0;
            let together = if is_plain { 0 } else { gutters(boxes, lines, least).len() };
            let keeps = count > 0
                && together >= count
                && space(boxes, &zone[zone.len() - 1], &band) < 2.0 * usual;
            if is_plain || keeps {
                zone.push(band);
                count = together;
                continue;
            }
        }
        let mut zone = vec![band];
        // Columns may start at different heights, so lines just above can belong to one of them.
        // Zones with gutters stay whole.
        while own > 0 && count == 0 {
            let Some(before) = zones.last_mut() else { break };
            let above = &before[before.len() - 1];
            let lines = above.iter().chain(zone.iter().flatten()).copied();
            if space(boxes, above, &zone[0]) >= usual || gutters(boxes, lines, least).len() < own {
                break;
            }
            if let Some(band) = before.pop() {
                zone.insert(0, band);
            }
            if before.is_empty() {
                zones.pop();
                break;
            }
        }
        zones.push(zone);
        count = own;
    }
    zones
}

fn order_some(boxes: &[Box], which: &[usize], depth: usize, blocks: &mut Vec<Block>) {
    if which.is_empty() {
        return;
    }
    let usual = median(which.iter().map(|&i| boxes[i].height).collect());
    for zone in zones(boxes, which, usual) {
        let zone: Vec<usize> = zone.into_iter().flatten().collect();
        let gutters = gutters(boxes, zone.iter().copied(), SMALLEST_GUTTER * usual);
        if gutters.is_empty() || depth == DEEPEST {
            paragraphs(boxes, &zone, blocks);
            continue;
        }
        let mut columns = vec![Vec::new(); gutters.len() + 1];
        for &i in &zone {
            let k = gutters.iter().filter(|&&end| boxes[i].x0 >= end).count();
            columns[k].push(i);
        }
        if is_table(boxes, &columns) {
            blocks.push(rows(boxes, &zone));
            continue;
        }
        for column in &columns {
            order_some(boxes, column, depth + 1, blocks);
        }
    }
}

/// Cells are short and side by side, and text in columns is neither.
fn is_table(boxes: &[Box], columns: &[Vec<usize>]) -> bool {
    let length = |&i: &usize| (boxes[i].x1 - boxes[i].x0) / boxes[i].height;
    let mut lengths: Vec<f64> =
        columns.iter().map(|column| median(column.iter().map(length).collect())).collect();
    lengths.sort_by(|a, b| a.total_cmp(b));
    if lengths[lengths.len() - 2] >= 7.0 {
        return false;
    }
    // Lines by height on the page, each with its column, so that only neighbors need a look.
    let mut lines: Vec<(f64, usize, usize)> = Vec::new();
    for (k, column) in columns.iter().enumerate() {
        lines.extend(column.iter().map(|&i| (boxes[i].y, k, i)));
    }
    lines.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut aligned = 0;
    for (n, &(y, k, i)) in lines.iter().enumerate() {
        let near = REACH * boxes[i].height;
        let is_partner = |other: &&(f64, usize, usize)| other.1 != k;
        let above = lines[..n].iter().rev().take_while(|other| (other.0 - y).abs() < near);
        let below = lines[n + 1..].iter().take_while(|other| (other.0 - y).abs() < near);
        if above.chain(below).any(|other| is_partner(&other)) {
            aligned += 1;
        }
    }
    aligned * 10 >= lines.len() * 7
}

/// Lines side by side make one row.
fn rows(boxes: &[Box], which: &[usize]) -> Block {
    let mut sorted = which.to_vec();
    sorted.sort_by(|&a, &b| boxes[a].y.total_cmp(&boxes[b].y).then(a.cmp(&b)));
    let mut rows: Vec<Row> = Vec::new();
    for i in sorted {
        if let Some(row) = rows.last_mut() {
            let first = &boxes[row[0]];
            if boxes[i].y - first.y < 0.5 * first.height.min(boxes[i].height) {
                row.push(i);
                continue;
            }
        }
        rows.push(vec![i]);
    }
    for row in &mut rows {
        row.sort_by(|&a, &b| boxes[a].x0.total_cmp(&boxes[b].x0).then(a.cmp(&b)));
    }
    rows
}

/// Cuts one column where the space between rows or the size of the text changes.
fn paragraphs(boxes: &[Box], which: &[usize], blocks: &mut Vec<Block>) {
    let rows = rows(boxes, which);
    let firsts: Vec<Box> = rows.iter().map(|row| boxes[row[0]]).collect();
    let steps: Vec<f64> = firsts.windows(2).map(|pair| pair[1].y - pair[0].y).collect();
    let mut block: Block = Vec::new();
    for (k, row) in rows.into_iter().enumerate() {
        if k > 0 {
            let (a, b) = (firsts[k - 1].height, firsts[k].height);
            // The space that the rows around this one keep.
            let around = &steps[k.max(2) - 2..(k + 1).min(steps.len())];
            let near = around.iter().fold(f64::INFINITY, |least, &step| least.min(step));
            let step = steps[k - 1];
            let is_apart = step > 1.3 * near || step > 2.2 * a.max(b);
            if is_apart || a.max(b) > 1.25 * a.min(b) {
                blocks.push(std::mem::take(&mut block));
            }
        }
        block.push(row);
    }
    blocks.push(block);
}
