# SPDX-License-Identifier: Apache-2.0
"""The fonts that text is drawn with, and what each one can draw."""

import json
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont
from PIL import ImageFont

from .charset import BROAD, VARIANTS
from .devanagari import BOTTOM, TOP
from .devanagari import RAW as DEVANAGARI
from .paths import DATA, SOURCES

# How often each kind of font is used, and how often each style of a family.
CATEGORIES = {"Serif": 48, "Sans Serif": 36, "Monospace": 9, "Display": 7}
STYLES = {"regular": 60, "italic": 21, "bold": 15, "bold italic": 4}
# Fonts that stand for those of most printed documents, or for old print, come up more often.
COMMON = {
    "Tinos": 14, "Arimo": 14, "Cousine": 14, "Carlito": 6, "Caladea": 6, "Latin Modern": 14,
    "STIX Two Text": 8, "EB Garamond": 6, "Old Standard TT": 10, "Goudy Bookletter 1911": 6, "Roboto": 5,
    "Open Sans": 5, "Noto Sans": 4, "Noto Serif": 5, "Source Serif 4": 4, "Source Sans 3": 4, "Lato": 4,
    "Courier Prime": 8, "Cutive Mono": 5, "Special Elite": 8, "Libertinus Serif": 6, "Merriweather": 3,
    "Bitter": 2, "PT Serif": 4, "PT Sans": 4, "Playfair Display": 3, "Playfair": 3, "IM Fell English": 4,
    "IM Fell DW Pica": 4, "IM Fell Double Pica": 3, "IM Fell French Canon": 3, "IM Fell Great Primer": 3,
    "Prata": 2, "Rasa": 2, "Lora": 3, "Neuton": 2, "Cormorant Garamond": 3, "Sorts Mill Goudy": 6,
    "Linden Hill": 6, "Fanwood Text": 5, "Bentham": 6, "Gupter": 2, "Oranienbaum": 2, "Domine": 2,
    "Noto Sans Devanagari": 6, "Noto Serif Devanagari": 6, "Tiro Devanagari Hindi": 6, "Annapurna SIL": 4, "Hind": 3, "Mukta": 3,
}


@dataclass
class Font:
    file: str
    family: str
    category: str
    split: str
    style: str
    chars: frozenset  # those of BROAD and VARIANTS that it can draw
    top: float  # of a "d" above the baseline, for a size of 1
    bottom: float  # of a "p" below the baseline

    def at(self, size: float, engine: int = 0):
        return _load(self.file, round(size * 4) / 4, engine)


@lru_cache(64)
def _load(file, size, engine):
    return ImageFont.truetype(str(DATA / "fonts" / file), size, layout_engine=engine)


def _facts(file):
    """The characters that a font can draw, and how far its letters reach up and down."""
    font = TTFont(DATA / "fonts" / file, lazy=True)
    glyphs, cmap, em = font.getGlyphSet(), font.getBestCmap(), font["head"].unitsPerEm
    chars, bounds = [], {}
    for c in BROAD + VARIANTS + DEVANAGARI:
        if ord(c) not in cmap:
            continue
        pen = BoundsPen(glyphs)
        try:
            glyphs[cmap[ord(c)]].draw(pen)
        except Exception:
            continue
        if pen.bounds is not None or c == " ":
            chars.append(c)
            bounds[c] = pen.bounds
    if "क" in bounds:
        head = bounds["क"][3] / em
        return "".join(chars), TOP * head, BOTTOM * head
    return "".join(chars), bounds["d"][3] / em, -bounds["p"][1] / em


class Fonts:
    def __init__(self, split: str | None = None, names: str = "fonts.tsv", beside: "Fonts | None" = None):
        self.beside = beside  # has the characters that all of these lack
        rows = [line.split("\t") for line in (SOURCES / names).read_text().splitlines()[1:]]
        cache = DATA / names.replace(".tsv", f"-{len(BROAD)}.json")
        facts = json.loads(cache.read_text()) if cache.exists() else {}
        missing = [r[0] for r in rows if r[0] not in facts and (DATA / "fonts" / r[0]).exists()]
        if missing:
            with ProcessPoolExecutor() as pool:
                facts.update(zip(missing, pool.map(_facts, missing, chunksize=16)))
            cache.write_text(json.dumps(facts))
        self.all = []
        for file, family, category, of, *_ in rows:
            if file not in facts:
                continue
            chars, top, bottom = facts[file]
            low = file.lower()
            italic = low.split(".")[0].endswith("i") or "italic" in low or "slant" in low
            bold = "-700" in low or "-800" in low or "-900" in low or "bold" in low
            style = " ".join(["bold"] * bold + ["italic"] * italic) or "regular"
            self.all.append(Font(file, family, category, of, style, frozenset(chars), top, bottom))
        self.fonts = [f for f in self.all if split is None or f.split == split]
        self.families: dict[str, dict[str, dict[str, list[Font]]]] = {}
        for f in self.fonts:
            family = self.families.setdefault(f.category, {}).setdefault(f.family, {})
            family.setdefault(f.style, []).append(f)
        self.weights = {c: [COMMON.get(n, 1) for n in fs] for c, fs in self.families.items()}
        self.names = {c: list(fs) for c, fs in self.families.items()}

    def pick(self, rng: random.Random, categories=CATEGORIES) -> Font:
        kinds = [c for c in categories if c in self.families]
        category = rng.choices(kinds, [categories[c] for c in kinds])[0]
        family = rng.choices(self.names[category], self.weights[category])[0]
        styles = self.families[category][family]
        style = rng.choices(list(styles), [STYLES[s] for s in styles])[0]
        return rng.choice(styles[style])

    def sibling(self, rng: random.Random, font: Font) -> Font:
        """Another style of the same family, for a word that stands out."""
        styles = [s for s in self.families[font.category][font.family] if s != font.style]
        if not styles:
            return font
        return rng.choice(self.families[font.category][font.family][rng.choice(styles)])

    @lru_cache(None)
    def having(self, char: str) -> list[Font]:
        """Fonts that have a character which the line's own font lacks."""
        plain = [f for f in self.fonts if char in f.chars and f.category != "Display"]
        return plain or [f for f in self.all if char in f.chars] or self.beside.having(char)
