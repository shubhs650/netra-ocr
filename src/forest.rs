// SPDX-License-Identifier: Apache-2.0

//! Decision trees that were learned from examples, as `train/netra/forest.py` writes them. Their
//! scores are whole numbers, so all builds agree.

use crate::weights::{Error, File};

/// The feature of a node that is a leaf.
const LEAF: u8 = 255;
/// The least score that `relative` gives. One is 1,024.
const FLOOR: i32 = -8 * 1024;

pub struct Forest {
    /// Each feature's first limit, and the end.
    first: Vec<usize>,
    limits: Vec<f32>,
    /// The first node of each tree. The trees belong to the classes in turns.
    roots: Vec<usize>,
    nodes: Vec<[u8; 3]>,
    classes: usize,
}

impl Forest {
    /// Checks all that `scores` relies on, so that no file can lead it out of a tree.
    pub fn new(file: &File, name: &str, features: usize, classes: usize) -> Result<Forest, Error> {
        let find = |part: &str| {
            let tensor = file.find(&format!("{}.{}", name, part));
            tensor.ok_or(Error("structure: a part of the trees is missing"))
        };
        let counts = file.values(find("counts")?);
        let limits = file.values(find("limits")?).to_vec();
        let starts = file.values(find("starts")?);
        let bytes = file.bytes(find("nodes")?);
        if counts.len() != features || features >= LEAF as usize {
            return Err(Error("structure: the trees expect other features"));
        }
        let mut first = vec![0usize];
        for &count in counts {
            let last = first[first.len() - 1];
            if !(0.0..256.0).contains(&count) {
                return Err(Error("structure: a feature has too many limits"));
            }
            first.push(last + count as usize);
        }
        if first[features] != limits.len() || bytes.len() % 3 != 0 {
            return Err(Error("structure: limits or nodes are missing"));
        }
        let nodes: Vec<[u8; 3]> =
            bytes.chunks_exact(3).map(|b| [b[0] as u8, b[1] as u8, b[2] as u8]).collect();
        let roots: Vec<usize> = starts.iter().map(|&start| start as usize).collect();
        let is_whole = roots.len() > 1
            && classes > 0
            && (roots.len() - 1) % classes == 0
            && roots[0] == 0
            && roots[roots.len() - 1] == nodes.len()
            && roots.windows(2).all(|pair| pair[0] < pair[1]);
        if !is_whole {
            return Err(Error("structure: a tree has no nodes"));
        }
        for tree in roots.windows(2) {
            for at in tree[0]..tree[1] {
                let [feature, limit, step] = nodes[at];
                if feature == LEAF {
                    continue;
                }
                let feature = feature as usize;
                let is_sound = feature < features
                    && first[feature] + (limit as usize) < first[feature + 1]
                    && step > 0
                    && at + 1 < tree[1]
                    && at + (step as usize) < tree[1];
                if !is_sound {
                    return Err(Error("structure: a tree has a wrong node"));
                }
            }
        }
        Ok(Forest { first, limits, roots, nodes, classes })
    }

    /// Each class's score for something with these features.
    pub fn scores(&self, features: &[f32]) -> Vec<i32> {
        let mut scores = vec![0i32; self.classes];
        for (tree, &root) in self.roots[..self.roots.len() - 1].iter().enumerate() {
            let mut at = root;
            let value = loop {
                let [feature, low, high] = self.nodes[at];
                if feature == LEAF {
                    break i16::from_le_bytes([low, high]);
                }
                let limit = self.limits[self.first[feature as usize] + low as usize];
                at += if features[feature as usize] <= limit { 1 } else { high as usize };
            };
            scores[tree % self.classes] += value as i32;
        }
        scores
    }

    /// Whether something with these features is what a forest with one class looks for.
    pub fn says(&self, features: &[f32]) -> bool {
        self.scores(features)[0] > 0
    }
}

/// How far each class is behind the best one.
pub fn relative(scores: &mut [i32]) {
    let best = scores.iter().copied().max().unwrap_or(0);
    for score in scores {
        *score = (*score - best).max(FLOOR);
    }
}
