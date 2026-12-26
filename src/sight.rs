// SPDX-License-Identifier: Apache-2.0

//! Looks at a page with the two networks that find its regions and the cells of its tables, and makes
//! the page's parts from what they say. Without these networks, `structure.rs` does it with trees.
//!
//! `train/netra/sight.py` is the plain version. docs/LAYOUT.md has the whole picture.

use crate::clean::Ink;
use crate::cut::{Cutter, FINDER_DPI, Frame};
use crate::document::{Part, Role};
use crate::grid::{self, Bands};
use crate::net::{Net, Workspace};
use crate::page::{Kind, Line, PageText};
use crate::pictures::insert_picture;
use crate::regions::{self, Region, Seen};
use crate::tensor::Shades;
use crate::weights::{Error, File};

/// Sides of the networks' images are multiples of this.
const MULTIPLE: usize = 32;
/// The most pixels that the page network and the table network get. Larger pages get smaller.
const MOST_OF_PAGE: f64 = 1_250_000.0;
const MOST_OF_TABLE: f64 = 1_600_000.0;
/// Pixels of a line's height in the table network's image.
const LINE: f64 = 12.0;
/// A line belongs to a region that has this much of it.
const LEAST_COVER: f64 = 0.5;

/// The networks. All workers share them.
pub struct Eyes {
    regions: Net,
    grid: Option<Net>,
}

/// What the networks see on a page, in the units of `Line::place`.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Sight {
    pub regions: Vec<Region>,
    /// For each region the cells, if it is a table.
    pub bands: Vec<Option<Bands>>,
}

/// How an upright page lies on the image that it comes from.
#[derive(Clone, Copy)]
pub struct Pose {
    /// Where the units of `Line::place` lie on the image.
    pub view: Frame,
    /// Quarter turns to the left that make the page upright, and the slope of its lines after that.
    pub turns: usize,
    pub slope: f64,
    pub dpi: f64,
}

impl Eyes {
    /// Loads `regions.ntr` and `grid.ntr`. Without the first there are none.
    pub fn load(folder: &str) -> Result<Option<Eyes>, Error> {
        let load = |name: &str, maps: usize| -> Result<Option<Net>, Error> {
            let path = format!("{}/{}.ntr", folder, name);
            if std::fs::metadata(&path).is_err() {
                return Ok(None);
            }
            let net = Net::new(&File::read(&path)?)?;
            if net.output_channels() != maps {
                return Err(Error("sight: a network has the wrong number of maps"));
            }
            Ok(Some(net))
        };
        let Some(regions) = load("regions", regions::MAPS)? else { return Ok(None) };
        Ok(Some(Eyes { regions, grid: load("grid", grid::MAPS)? }))
    }

    /// Looks at the page of these lines.
    pub fn look(
        &self,
        ink: &Ink,
        pose: Pose,
        lines: &[Line],
        cutter: &mut Cutter,
        image: &mut Shades,
        work: &mut Workspace,
    ) -> Sight {
        let mut sight = Sight::default();
        let Some(frame) = page_input(ink, pose, cutter, image) else { return sight };
        let Ok(maps) = self.regions.run(&*image, work) else { return sight };
        // From the image to the page and on to the units of `Line::place`.
        let (scale, x, y) = from_one_to_other(&frame, &pose.view);
        let place = |[x0, y0, x1, y1]: [f32; 4]| {
            let across = |v: f32| (x + v as f64 * scale) as f32;
            let down = |v: f32| (y + v as f64 * scale) as f32;
            [across(x0), down(y0), across(x1), down(y1)]
        };
        for region in regions::settle(&regions::detect(maps)) {
            sight.regions.push(Region { area: place(region.area), ..region });
        }
        for line in lines {
            let own = line.place;
            let (left, right) = ((own.x0 - x) / scale, (own.x1 - x) / scale);
            let (middle, half) = ((own.y - y) / scale, own.height / 2.0 / scale);
            let own = [left, middle - half, right, middle + half];
            for (from, to) in regions::formulas_in(maps, own) {
                let area = [from, middle - half, to, middle + half].map(|v| v as f32);
                sight.regions.push(Region { kind: Seen::Inline, score: 1.0, area: place(area) });
            }
        }
        sight.bands = vec![None; sight.regions.len()];
        if let Some(net) = &self.grid {
            for (region, bands) in sight.regions.iter().zip(&mut sight.bands) {
                if region.kind == Seen::Table {
                    *bands = look_at_table(net, region, ink, pose, lines, (cutter, image, work));
                }
            }
        }
        sight
    }
}

/// The page network's image: upright, at 100 dpi, without its empty margins.
pub fn page_input(ink: &Ink, pose: Pose, cutter: &mut Cutter, image: &mut Shades) -> Option<Frame> {
    let (w, h) = (ink.levels[0].w as f64, ink.levels[0].h as f64);
    let mut scale = pose.dpi / FINDER_DPI;
    scale *= (w * h / (scale * scale) / MOST_OF_PAGE).sqrt().max(1.0);
    let frame = cutter.finder_input(ink, scale, pose.turns, pose.slope, false, image);
    if image.h == 0 {
        return None;
    }
    image.pad(MULTIPLE);
    Some(frame)
}

/// The scale and the place of one frame's origin in the units of another. Both lie the same way.
fn from_one_to_other(from: &Frame, to: &Frame) -> (f64, f64, f64) {
    let size = to.ux * to.ux + to.uy * to.uy;
    let scale = (from.ux * to.ux + from.uy * to.uy) / size;
    let (dx, dy) = (from.ox - to.ox, from.oy - to.oy);
    (scale, (dx * to.ux + dy * to.uy) / size, (dy * to.ux - dx * to.uy) / size)
}

/// Whether the middle of a line lies in an area.
fn is_in(line: &Line, area: &[f32; 4]) -> bool {
    let (x, y) = ((line.place.x0 + line.place.x1) / 2.0, line.place.y);
    area[0] as f64 <= x && x <= area[2] as f64 && area[1] as f64 <= y && y <= area[3] as f64
}

fn look_at_table(
    net: &Net,
    region: &Region,
    ink: &Ink,
    pose: Pose,
    lines: &[Line],
    (cutter, image, work): (&mut Cutter, &mut Shades, &mut Workspace),
) -> Option<Bands> {
    let mut heights: Vec<f64> = Vec::new();
    for line in lines {
        if is_in(line, &region.area) {
            heights.push(line.place.height);
        }
    }
    if heights.is_empty() {
        return None;
    }
    heights.sort_by(|a, b| a.total_cmp(b));
    let height = heights[heights.len() / 2].max(1e-3);
    let [x0, y0, x1, y1] = region.area.map(|v| v as f64);
    // With a line's height of what is around it.
    let (wide, high) = (x1 - x0 + 2.0 * height, y1 - y0 + 2.0 * height);
    let mut times = LINE / height;
    times = times.min((MOST_OF_TABLE / (wide * high).max(1.0)).sqrt());
    let (ox, oy) = pose.view.to_page(x0 - height, y0 - height);
    let frame = Frame { ox, oy, ux: pose.view.ux / times, uy: pose.view.uy / times };
    let side = |v: f64| (v * times).ceil().max(1.0) as usize;
    cutter.part(ink, frame, side(high), side(wide), image);
    image.pad(MULTIPLE);
    let maps = net.run(&*image, work).ok()?;
    let area = [height, height, height + x1 - x0, height + y1 - y0].map(|v| v * times);
    let mut bands = grid::decode(maps, area)?;
    bands.rows.iter_mut().for_each(|v| *v = y0 - height + *v / times);
    bands.columns.iter_mut().for_each(|v| *v = x0 - height + *v / times);
    Some(bands)
}

/// The region that a line belongs to: the surest one that has most of it.
fn region_of(line: &Line, sight: &Sight) -> Option<usize> {
    let place = line.place;
    let (y0, y1) = (place.y - place.height / 2.0, place.y + place.height / 2.0);
    let size = ((place.x1 - place.x0) * place.height).max(1e-6);
    let (mut best, mut most) = (None, 0.0);
    for (i, region) in sight.regions.iter().enumerate() {
        if region.kind == Seen::Inline {
            continue;
        }
        let area = region.area.map(|v| v as f64);
        let wide = (area[2].min(place.x1) - area[0].max(place.x0)).max(0.0);
        let high = (area[3].min(y1) - area[1].max(y0)).max(0.0);
        let cover = wide * high / size;
        let value = cover * region.score as f64;
        if cover >= LEAST_COVER && value > most {
            (best, most) = (Some(i), value);
        }
    }
    best
}

fn role_of(kind: Seen) -> Option<Role> {
    match kind {
        Seen::Text => Some(Role::Text),
        Seen::Title | Seen::Heading => Some(Role::Heading),
        Seen::Item => Some(Role::Item),
        Seen::Caption => Some(Role::Caption),
        Seen::Note => Some(Role::Note),
        Seen::Table => Some(Role::Table),
        Seen::Contents => Some(Role::Contents),
        Seen::Formula => Some(Role::Formula),
        Seen::Picture => Some(Role::Loose),
        Seen::Header | Seen::Footer | Seen::Inline => None,
    }
}

/// Whether a paragraph goes on at the top of the next column.
fn goes_on(page: &PageText, last: &Part, line: usize) -> bool {
    let Some(&before) = last.lines.last() else { return false };
    let (one, two) = (&page.lines[before], &page.lines[line]);
    let is_end = |c: char| matches!(c, '.' | '!' | '?' | ':' | ';');
    last.role == Role::Text
        && two.place.y < one.place.y
        && !one.text.ends_with(is_end)
        && two.text.starts_with(char::is_lowercase)
}

/// The parts of a page in reading order, without what repeats on each page. `grid_of` finds the cells
/// of a table for which the network gives none.
pub fn parts(
    page: &PageText,
    sight: &Sight,
    grid_of: &dyn Fn(&[usize]) -> Option<crate::document::Grid>,
) -> Vec<Part> {
    let mut parts: Vec<Part> = Vec::new();
    // The part that each region has become, and the block of the last part's lines without one.
    let mut part_of: Vec<Option<usize>> = vec![None; sight.regions.len()];
    let mut free_block = None;
    for (i, line) in page.lines.iter().enumerate() {
        let Some(own) = region_of(line, sight) else {
            if line.kind != Kind::Body {
                continue;
            }
            let count = parts.len();
            if free_block == Some(line.block) && count > 0 {
                parts[count - 1].lines.push(i);
            } else {
                parts.push(Part { role: Role::Text, lines: vec![i], ..Part::default() });
            }
            free_block = Some(line.block);
            continue;
        };
        let kind = sight.regions[own].kind;
        let Some(role) = role_of(kind) else { continue };
        free_block = None;
        // Each entry of a table of contents is a part.
        if let Some(at) = part_of[own].filter(|_| role != Role::Contents) {
            parts[at].lines.push(i);
            continue;
        }
        let count = parts.len();
        if role == Role::Text && count > 0 && goes_on(page, &parts[count - 1], i) {
            parts[count - 1].lines.push(i);
            part_of[own] = Some(count - 1);
            continue;
        }
        parts.push(Part { role, lines: vec![i], ..Part::default() });
        part_of[own] = Some(count);
    }
    for (bands, at) in sight.bands.iter().zip(&part_of) {
        let Some(part) = at.map(|at| &mut parts[at]).filter(|part| part.role == Role::Table) else {
            continue;
        };
        part.grid = bands.as_ref().and_then(|bands| grid::fill(page, &part.lines, bands));
        if part.grid.is_none() {
            part.grid = grid_of(&part.lines);
        }
    }
    parts
}

/// Puts the pictures among the parts.
pub fn add_pictures(page: &PageText, sight: &Sight, parts: &mut Vec<Part>) {
    for region in &sight.regions {
        if region.kind == Seen::Picture {
            insert_picture(page, parts, region.area.map(|v| v as f64));
        }
    }
}
