# SPDX-License-Identifier: Apache-2.0
"""What the rules for a page's structure go by: numbers that describe each line and its neighbors.

`src/structure.rs` is the fast version, and has to give the same numbers.
"""

import re
from dataclasses import dataclass

import numpy as np

from .devanagari import plain
from .forest import UNIT, relative
from .truth import KINDS

FAR = 9.0  # stands for a neighbor or a rule that isn't there
NOTHING = 1e9  # stands for a score that isn't there
NEAREST = 12  # lines on each side whose places are compared
# What captions start with, up to the first letter with a mark: in English, and in other languages.
CAPTIONS = (
    "fig", "figure", "table", "chart", "plate", "scheme", "box", "map", "image", "graph", "exhibit", "source",
    "abb", "abbildung", "tab", "tabelle", "grafik", "karte", "schema", "bild", "quelle", "tableau", "carte", "encadr",
    "figura", "cuadro", "tabla", "mapa", "fuente", "quadro", "tabela", "fonte", "tabella", "grafico", "figuur", "tabel",
    "grafiek", "afb", "afbeelding", "rys", "rysunek", "wykres", "schemat", "obr", "tabulka", "graf", "tabu", "slika",
    "tablica", "preglednica", "figur", "tabell", "diagram", "kuva", "kuvio", "taulukko", "joonis", "att", "tabula", "pav",
    "lentel", "tablo", "resim", "tafla", "mynd",
)  # fmt: skip
TITLES = (  # headings of a single word that many papers and reports have
    "abstract", "introduction", "background", "methods", "materials", "results", "discussion", "conclusion", "conclusions",
    "references", "acknowledgements", "acknowledgments", "appendix", "annex", "summary", "contents", "foreword", "funding",
    "overview",
    "zusammenfassung", "einleitung", "hintergrund", "methoden", "methodik", "ergebnisse", "diskussion", "schlussfolgerung",
    "schlussfolgerungen", "fazit", "literatur", "literaturverzeichnis", "danksagung", "anhang", "inhalt",
    "inhaltsverzeichnis", "vorwort", "sommaire", "remerciements", "annexe", "annexes", "bibliographie", "resumen",
    "resultados", "conclusiones", "referencias", "agradecimientos", "anexo", "anexos", "resumo", "sumario",
    "agradecimentos", "bibliografia", "introduzione", "metodi", "risultati", "discussione", "conclusioni", "riassunto",
    "sommario", "ringraziamenti", "allegato", "inleiding", "samenvatting", "methode", "resultaten", "discussie",
    "conclusie", "conclusies", "literatuur", "bijlage", "inhoud", "streszczenie", "metody", "wyniki", "dyskusja", "wnioski",
    "literatura", "souhrn", "abstrakt", "diskuse", "diskusia", "sammanfattning", "inledning", "metod", "resultat",
    "referenser", "bilaga", "litteratur", "johdanto", "tulokset", "rezumat", "introducere", "concluzii", "bibliografie",
    "uvod", "metode", "rezultati", "rasprava",
)  # fmt: skip
BULLETS = "•·●○◦▪■□►▶➢✓–—-*§"
MARKS = ".:,;-?!)"


def middle(values, counts) -> float:
    """The median of values that count several times each: the lower one of two."""
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    half, seen = (sum(counts) + 1) // 2, 0
    for i in order:
        seen += counts[i]
        if seen >= half:
            return values[i]
    return 0.0


def number_kind(word: str) -> int:
    """How the first word of a line numbers it: 1 is "1.", 2 is "2.1", 3 is "2.1.4" or deeper, 4 is "(a)"
    or "b)", 5 is "(iv)" or "IV.", 6 is "[12]", 7 is a number alone, and 0 is anything else."""
    if len(word) > 12:
        return 0
    inner = word.strip("()[].:")
    if not inner:
        return 0
    if word[0] == "[":
        return 6 if inner.isascii() and inner.isdigit() else 0
    parts = inner.split(".")
    if all(p.isascii() and p.isdigit() and len(p) <= 3 for p in parts):
        if len(parts) == 1:
            return 7 if inner == word else 1
        return min(len(parts), 3)
    if inner == word:
        return 0
    if len(inner) == 1 and inner.isascii() and inner.isalpha():
        return 4
    if all(c in "ivxlcIVXLC" for c in inner):
        return 5
    return 0


NAMES = [
    "height", "weight", "slant", "bold words", "gap up", "gap down", "height up", "height down", "weight up", "weight down",
    "wide", "indent", "slack", "off center", "left to up", "left to down", "right to up", "right to down", "length", "characters",
    "words", "digits", "capitals", "signs", "largest space", "usual space", "in row", "gap left", "gap right", "top", "left",
    "right", "rule above", "rule below", "rules beside", "bullet", "number", "caption", "end", "small start", "capital start",
    "leader", "title", "head", "rows of cells", "first of block", "last of block", "block lines", "confidence", "end up", "small down",
    "pitch", "first bold", "number down", "number up", "same left", "columns", "picture", "picture size", "picture above", "picture below",
    "run line", "run lines", "run bullet", "run number", "run caption", "run indent",
    "frame rules", "frame above", "frame below", "frame wide",
]  # fmt: skip


class Sheet:
    """A page as the engine sees it, with what its lines are compared with."""

    def __init__(self, look):
        lines = self.lines = look["lines"]
        n = len(lines)
        place = np.array([line["place"] for line in lines], np.float64).reshape(n, 4)
        self.x0, self.x1, self.y, self.h = place.T
        self.ends = look["ends"]
        self.texts = [plain(line["text"]) for line in lines]
        self.counts = [max(1, len(t)) for t in self.texts]
        self.words = [t.split(" ") for t in self.texts]
        self.height = max(middle(list(self.h), self.counts), 1e-3)
        weights = [w[2] for line in lines for w in line["words"]]
        sizes = [len(w) for words in self.words for w in words]
        self.weight = max(middle(weights, sizes), 1e-3) if weights else 1.0
        self.rules = look["rules"]
        self.pictures = find_pictures(look)
        shared = np.minimum(self.x1[:, None], self.x1) - np.maximum(self.x0[:, None], self.x0)
        narrow = np.minimum(self.x1 - self.x0, (self.x1 - self.x0)[:, None])
        self.is_over = shared > 0.3 * narrow
        self.away = self.y[None, :] - self.y[:, None]  # from line i down to line j
        self.up, self.down = [-1] * n, [-1] * n
        self.beside = [[] for _ in range(n)]
        for i in range(n):
            near = 0.5 * np.minimum(self.h[i], self.h)
            same = np.abs(self.away[i]) < near
            below = np.flatnonzero(self.is_over[i] & (self.away[i] >= near))
            above = np.flatnonzero(self.is_over[i] & (self.away[i] <= -near))
            if below.size:
                self.down[i] = int(below[np.argmin(self.away[i][below])])
            if above.size:
                self.up[i] = int(above[np.argmax(self.away[i][above])])
            self.beside[i] = [int(j) for j in np.flatnonzero(same & ~self.is_over[i]) if j != i]
        self.links = np.array([(self.up[i], self.down[i], i - 1, i + 1 if i + 1 < n else -1) for i in range(n)], int).reshape(n, 4)
        self.blocks = np.array([line["block"] for line in lines])
        self.body = np.array([i for i, line in enumerate(lines) if line["kind"] == 0 or self.is_title(i)], int)
        steps = [self.away[i][self.down[i]] for i in range(n) if self.down[i] >= 0]
        self.pitch = max(middle(steps, [1] * len(steps)), 0.5 * self.height) if steps else 1.5 * self.height

    def is_title(self, i: int) -> bool:
        """Whether a line that stands like a running head is so large that it is a title. The names of journals
        are often large, too, but have fewer words."""
        counts = [sum(c.isalpha() for c in word) for word in self.words[i]]
        is_long = sum(count > 1 for count in counts) >= 3 and sum(counts) >= 12
        return self.lines[i]["kind"] == 1 and self.h[i] >= 1.4 * self.height and is_long


TILE = 8  # pixels
DARK = 2  # levels


@dataclass
class Picture:
    """A dark area that isn't text: its box, and how dark that is, up to 15."""

    x0: float
    y0: float
    x1: float
    y1: float
    level: float


def find_pictures(look) -> list[Picture]:
    left, top, across, levels = look["tiles"]
    if not across:
        return []
    levels = [int(c, 16) for c in levels]
    down = len(levels) // across

    def clear(x0, y0, x1, y1):
        a, b = max(int((x0 - left) // TILE), 0), min(int((x1 - left) // TILE) + 1, across)
        for y in range(max(int((y0 - top) // TILE), 0), min(int((y1 - top) // TILE) + 1, down)):
            levels[y * across + a : y * across + b] = [0] * max(b - a, 0)

    for line in look["lines"]:
        x0, x1, y, h = line["place"]
        clear(x0 - 0.3 * h, y - 0.8 * h, x1 + 0.3 * h, y + 0.8 * h)
    for is_level, (start, end, at) in look["rules"]:
        if is_level:
            clear(start, at - 1, end, at + 1)
        else:
            clear(at - 1, start, at + 1, end)
    pictures = []
    for first in range(len(levels)):
        if levels[first] < DARK:
            continue
        x0 = x1 = first % across
        y0 = y1 = first // across
        total, stack = levels[first], [first]
        levels[first] = 0
        while stack:
            at = stack.pop()
            x, y = at % across, at // across
            x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
            for ny in range(max(y - 2, 0), min(y + 3, down)):
                for nx in range(max(x - 2, 0), min(x + 3, across)):
                    if levels[ny * across + nx] >= DARK:
                        total += levels[ny * across + nx]
                        levels[ny * across + nx] = 0
                        stack.append(ny * across + nx)
        w, h = x1 - x0 + 1, y1 - y0 + 1
        if w >= 5 and h >= 5:
            box = (left + x0 * TILE, top + y0 * TILE, left + (x1 + 1) * TILE, top + (y1 + 1) * TILE)
            pictures.append(Picture(*box, total / (w * h)))
    return pictures


def slim(sheet: Sheet) -> Sheet:
    """Leaves only what `pair_features` needs."""
    for name in ("lines", "texts", "words", "is_over", "away", "rules", "pictures"):
        delattr(sheet, name)
    return sheet


def rule_distances(sheet: Sheet, i: int):
    """To the next level rule above and below a line, and how many upright rules stand beside it."""
    x0, x1, y, h = sheet.x0[i], sheet.x1[i], sheet.y[i], sheet.h[i]
    above = below = FAR
    beside = 0
    for is_level, (start, end, at) in sheet.rules:
        if is_level:
            if min(end, x1) - max(start, x0) < 0.5 * (x1 - x0):
                continue
            if at < y:
                above = min(above, (y - at) / sheet.pitch)
            else:
                below = min(below, (at - y) / sheet.pitch)
        elif start < y < end and not x0 + 0.3 * h < at < x1 - 0.3 * h:
            beside += 1
    return above, below, min(beside, 9)


def frames(sheet: Sheet) -> list[tuple[float, float, list[float]]]:
    """Level rules that start and end at the same places, as those of a table do: their ends, and the
    heights at which they stand."""
    near = 0.7 * sheet.height
    rules = [rule for is_level, rule in sheet.rules if is_level]
    rules.sort(key=lambda rule: rule[2])
    out: list[tuple[float, float, list[float]]] = []
    for start, end, at in rules:
        if end - start < 5 * sheet.height:
            continue
        for a, b, places in out:
            if abs(a - start) < near and abs(b - end) < near:
                if at - places[-1] > 0.5 * near:
                    places.append(at)
                break
        else:
            out.append((start, end, [at]))
    out = [frame for frame in out if len(frame[2]) > 1]
    # Letters that touch a rule leave only pieces of it.
    for a, b, places in out:
        first = 0
        for k, (start, end, at) in enumerate(rules):
            if at - rules[first][2] > 0.15 * sheet.height:
                first = k
            row = [rule for rule in rules[first : k + 1] if rule[0] > a - near and rule[1] < b + near]
            if not row or min(abs(at - place) for place in places) <= 0.5 * near:
                continue
            is_whole = min(rule[0] for rule in row) < a + near and max(rule[1] for rule in row) > b - near
            if is_whole and sum(rule[1] - rule[0] for rule in row) > 0.5 * (b - a):
                places.append(at)
        places.sort()
    return out


def features(sheet: Sheet) -> np.ndarray:
    n = len(sheet.lines)
    out = np.zeros((n, len(NAMES)))
    if not n:
        return out
    x0, x1, y, h = sheet.x0, sheet.x1, sheet.y, sheet.h
    height, pitch = sheet.height, sheet.pitch
    weights = np.array([
        sum(w[2] * len(t) for w, t in zip(line["words"], words)) / sum(map(len, words)) / sheet.weight
        for line, words in zip(sheet.lines, sheet.words)
    ])  # fmt: skip
    is_cell = np.array([
        any(max(x0[j] - x1[i], x0[i] - x1[j]) > 1.0 * height for j in sheet.beside[i]) for i in range(n)
    ])  # fmt: skip
    left, right, top, bottom = min(x0), max(x1), sheet.ends[1], sheet.ends[3]
    blocks = [line["block"] for line in sheet.lines]
    size = {b: blocks.count(b) for b in set(blocks)}
    kinds = [number_kind(words[0]) for words in sheet.words]
    starts = [i for i in range(n)]
    for i in sorted(range(n), key=lambda i: (y[i], i)):
        up = sheet.up[i]
        if up >= 0 and y[i] - y[up] < 1.3 * pitch and 0.8 < h[i] / h[up] < 1.25:
            starts[i] = starts[up]
    page = max((right - left) * (bottom - top), 1.0)
    all_frames = frames(sheet)
    for i in range(n):
        f = {}
        text, words, line = sheet.texts[i], sheet.words[i], sheet.lines[i]
        up, down = sheet.up[i], sheet.down[i]
        # The column that the line stands in: as far as the lines above and below it go.
        a, b, j = x0[i], x1[i], i
        for links in (sheet.up, sheet.down):
            j = i
            for _ in range(4):
                j = links[j]
                if j < 0 or abs(y[j] - y[i]) > 8 * pitch:
                    break
                a, b = min(a, x0[j]), max(b, x1[j])
        f["height"], f["weight"] = h[i] / height, weights[i]
        slants = [w[3] * len(t) for w, t in zip(line["words"], words)]
        f["slant"] = sum(slants) / sum(map(len, words))
        bold = [w[2] > 1.25 * sheet.weight for w in line["words"]]
        f["bold words"] = sum(bold) / len(bold)
        f["first bold"] = bold[0] and not bold[-1]
        f["gap up"] = min((y[i] - y[up]) / pitch, FAR) if up >= 0 else FAR
        f["gap down"] = min((y[down] - y[i]) / pitch, FAR) if down >= 0 else FAR
        for j, side in ((up, "up"), (down, "down")):
            f[f"height {side}"] = h[j] / h[i] if j >= 0 else 0
            f[f"weight {side}"] = weights[j] - weights[i] if j >= 0 else 0
            f[f"left to {side}"] = np.clip((x0[i] - x0[j]) / height, -40, 40) if j >= 0 else 0
            f[f"right to {side}"] = np.clip((x1[i] - x1[j]) / height, -40, 40) if j >= 0 else 0
            f[f"number {side}"] = kinds[j] if j >= 0 else 0
        f["wide"] = (x1[i] - x0[i]) / max(b - a, 1e-3)
        f["indent"], f["slack"] = (x0[i] - a) / height, (b - x1[i]) / height
        f["off center"] = abs((x0[i] + x1[i]) - (a + b)) / height
        f["length"], f["characters"], f["words"] = (x1[i] - x0[i]) / height, len(text), len(words)
        solid = text.replace(" ", "")
        f["digits"] = sum("0" <= c <= "9" for c in solid) / len(solid)
        f["capitals"] = sum("A" <= c <= "Z" for c in solid) / len(solid)
        f["signs"] = sum(not c.isalnum() for c in solid) / len(solid)
        spaces = [q[0] - p[1] for p, q in zip(line["words"], line["words"][1:])]
        f["largest space"] = max(spaces) / h[i] if spaces else 0
        f["usual space"] = middle(spaces, [1] * len(spaces)) / h[i] if spaces else 0
        beside = sheet.beside[i]
        f["in row"] = len(beside)
        f["gap left"] = min([(x0[i] - x1[j]) / height for j in beside if x1[j] <= x0[i] + 0.5 * h[i]] + [40])
        f["gap right"] = min([(x0[j] - x1[i]) / height for j in beside if x0[j] >= x1[i] - 0.5 * h[i]] + [40])
        f["top"] = (y[i] - top) / max(bottom - top, 1e-3)
        f["left"], f["right"] = ((v - left) / max(right - left, 1e-3) for v in (x0[i], x1[i]))
        f["rule above"], f["rule below"], f["rules beside"] = rule_distances(sheet, i)
        f["bullet"] = words[0][0] in BULLETS
        f["number"] = kinds[i]
        f["caption"] = is_caption(sheet.words[i][0])
        plain = " ".join(re.findall(r"[a-z]+", text.lower()))
        f["title"] = plain in TITLES
        f["end"] = MARKS.find(text[-1]) + 1
        f["small start"], f["capital start"] = "a" <= text[0] <= "z", "A" <= text[0] <= "Z"
        f["leader"] = "...." in text
        f["head"] = line["kind"]
        near = np.abs(y - y[i]) < 5 * pitch
        f["rows of cells"] = is_cell[near].mean()
        block = blocks[i]
        f["first of block"] = i == 0 or blocks[i - 1] != block
        f["last of block"] = i == n - 1 or blocks[i + 1] != block
        f["block lines"] = min(size[block], 50)
        f["confidence"] = sum(w[4] for w in line["words"]) / len(words)
        f["end up"] = MARKS.find(sheet.texts[up][-1]) + 1 if up >= 0 else 0
        f["small down"] = down >= 0 and "a" <= sheet.texts[down][0] <= "z"
        f["pitch"] = pitch / height
        f["same left"] = (np.abs(x0[near] - x0[i]) < 0.3 * height).sum() / near.sum()
        f["columns"] = (right - left) / max(b - a, 1e-3)
        inside = [p for p in sheet.pictures if p.x0 < (x0[i] + x1[i]) / 2 < p.x1 and p.y0 < y[i] < p.y1]
        f["picture"] = max([p.level for p in inside], default=0)
        f["picture size"] = max([(p.x1 - p.x0) * (p.y1 - p.y0) / page for p in inside], default=0)
        shared = [p for p in sheet.pictures if min(p.x1, x1[i]) - max(p.x0, x0[i]) > 0.5 * min(p.x1 - p.x0, x1[i] - x0[i])]
        f["picture above"] = min([(y[i] - p.y1) / pitch for p in shared if p.y1 <= y[i]] + [FAR])
        f["picture below"] = min([(p.y0 - y[i]) / pitch for p in shared if p.y0 >= y[i]] + [FAR])
        first = starts[i]
        f["run line"] = min((y[i] - y[first]) / pitch, 40)
        f["run lines"] = min(starts.count(first), 60)
        f["run bullet"] = sheet.words[first][0][0] in BULLETS
        f["run number"] = kinds[first]
        f["run caption"] = is_caption(sheet.words[first][0])
        f["run indent"] = np.clip((x0[i] - x0[first]) / height, -40, 40)
        # The frame with the most rules around the line.
        f["frame rules"], f["frame above"], f["frame below"], f["frame wide"] = 0, FAR, FAR, 0
        for a, b, places in all_frames:
            if a < (x0[i] + x1[i]) / 2 < b and places[0] < y[i] < places[-1] and len(places) > f["frame rules"]:
                f["frame rules"], f["frame wide"] = len(places), (b - a) / max(right - left, 1e-3)
                f["frame above"], f["frame below"] = (y[i] - places[0]) / pitch, (places[-1] - y[i]) / pitch
        out[i] = [f[name] for name in NAMES]
    return out


# Features of a line's neighbors that it gets too.
SHARED = [NAMES.index(n) for n in (
    "height", "weight", "bold words", "gap up", "gap down", "wide", "indent", "slack", "characters", "digits", "capitals", "in row", "bullet",
    "number", "caption", "end", "small start", "capital start", "title", "rows of cells", "rule above", "rule below",
)]  # fmt: skip


def with_neighbors(own: np.ndarray, links: np.ndarray, more: np.ndarray | None = None) -> np.ndarray:
    """Each line's numbers, those of the lines above, below, before and after it, and, if there are
    some, first guesses for all of them."""
    padded = np.vstack([own, np.full((1, own.shape[1]), -1.0)])
    parts = [own] + [padded[links[:, k]][:, SHARED] for k in range(4)]
    if more is not None:
        padded = np.vstack([more, np.zeros((1, more.shape[1]))])
        parts += [more] + [padded[links[:, k]] for k in range(4)]
    return np.hstack(parts)


PAIR_SHARED = [NAMES.index(n) for n in (
    "height", "weight", "bold words", "slant", "wide", "indent", "slack", "characters", "bullet", "number", "caption", "end", "small start",
    "capital start", "in row", "title", "run line", "last of block", "first of block", "leader", "off center", "gap up", "gap down",
    "frame rules", "frame above", "frame below",
)]  # fmt: skip


def is_caption(word: str) -> bool:
    """Whether a line that starts with this word starts like a caption."""
    return re.split(r"[^a-z]", word.lower())[0] in CAPTIONS


def pair_features(sheet: Sheet, own: np.ndarray, guesses: np.ndarray) -> np.ndarray:
    """For each two body lines that follow each other what tells whether they are in one unit."""
    a, b = sheet.body[:-1], sheet.body[1:]
    x0, x1, y, h = sheet.x0, sheet.x1, sheet.y, sheet.h
    blocks = sheet.blocks
    weight = own[:, NAMES.index("weight")]
    beside = np.stack([
        (y[b] - y[a]) / sheet.pitch, (x0[b] - x0[a]) / sheet.height, (x1[b] - x1[a]) / sheet.height, (x0[b] - x1[a]) / sheet.height,
        h[b] / h[a], blocks[a] == blocks[b], weight[b] - weight[a],
    ], 1)  # fmt: skip
    return np.hstack([beside, own[a][:, PAIR_SHARED], own[b][:, PAIR_SHARED], guesses[a], guesses[b]])


def parts_of(scores) -> tuple[np.ndarray, np.ndarray]:
    """For each body line the first and the last one of its unit, by the scores of the pairs."""
    n = len(scores) + 1
    ends = np.flatnonzero(scores <= 0)
    first, last = np.zeros(n, int), np.full(n, n - 1)
    first[ends + 1], last[ends] = ends + 1, ends
    return np.maximum.accumulate(first), np.minimum.accumulate(last[::-1])[::-1]


def around_features(sheet: Sheet, guesses: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """For each two body lines that follow each other what is known of the units that end and start there,
    if the units are parted by these scores. Where the lines are in one unit, its two pieces count."""
    n = len(scores) + 1
    scores = scores.astype(float)
    body, at = sheet.body, np.arange(n - 1)
    first, last = parts_of(scores)
    a, d = first[:-1], last[1:]  # the pieces are a to at, and at + 1 to d
    more = np.concatenate([[NOTHING] * 2, scores, [NOTHING] * 2])
    weakest = [[scores[i:j].min() if i < j else NOTHING for i, j in zip(*ends)] for ends in ((a, at), (at + 1, d))]
    x0, x1, y = sheet.x0[body], sheet.x1[body], sheet.y[body]
    wide = max(sheet.height, 1e-3)
    beside = np.zeros((n - 1, 5))
    for p in at:
        one, two = slice(a[p], p + 1), slice(p + 1, d[p] + 1)
        left, right, other_left, other_right = x0[one].min(), x1[one].max(), x0[two].min(), x1[two].max()
        one, two = slice(max(a[p], p - NEAREST + 1), p + 1), slice(p + 1, min(d[p], p + NEAREST) + 1)
        off = [np.abs(v[two][:, None] - v[one]).min(1) for v in (x0, x1, (x0 + x1) / 2)]
        beside[p] = (
            (other_left - left) / wide, (other_right - right) / wide, (other_right - other_left) / max(right - left, wide),
            (y[p + 1] - y[a[p] : p + 1].max()) / wide, (np.min(off, axis=0) < 0.4 * wide).mean(),
        )  # fmt: skip
    sums = np.vstack([np.zeros((1, guesses.shape[1]), int), np.cumsum(guesses[body], axis=0)])

    def mean(i, j, there):
        """The mean guess of the lines i to j."""
        out = (sums[j + 1] - sums[i]) / (j - i + 1)[:, None]
        return np.where(there[:, None], out, NOTHING)

    before, after = np.maximum(a - 1, 0), np.minimum(d + 1, n - 1)
    always = np.ones(n - 1, bool)
    return np.hstack([
        np.stack([more[k : k + n - 1] for k in range(5)] + [more[a + 1], more[d + 2], *weakest, at - a + 1, d - at], axis=1), beside,
        mean(a, at, always), mean(at + 1, d, always), mean(first[before], before, a > 0), mean(after, last[after], d < n - 1),
    ])  # fmt: skip


def find_units(sheet: Sheet, forests: dict) -> list[tuple[int, list[int]]]:
    """The units of a page as the number of their kind and their lines, in reading order."""
    return units_of(sheet, features(sheet), forests)


def unit_features(sheet: Sheet, own: np.ndarray, guesses: np.ndarray, units: list[list[int]]) -> np.ndarray:
    """What tells the kind of each unit: the mean guesses for its lines and for those of the two units before
    and after it, its first line, and its size."""
    means = np.array([guesses[unit].sum(0) / len(unit) for unit in units])
    none = np.full((2, means.shape[1]), NOTHING)
    means = np.vstack([none, means, none])
    height = max(sheet.height, 1e-3)
    sizes = [
        (len(unit), (sheet.x1[unit].max() - sheet.x0[unit].min()) / height, (sheet.y[unit].max() - sheet.y[unit].min()) / height)
        for unit in units
    ]  # fmt: skip
    return np.hstack([*(means[k : k + len(units)] for k in range(5)), own[[unit[0] for unit in units]], sizes])


def split(body: np.ndarray, scores: np.ndarray) -> list[list[int]]:
    """The units, where a score above 0 says that a line goes on with the one before."""
    return [unit.tolist() for unit in np.split(body, np.flatnonzero(scores <= 0) + 1)]


def units_of(sheet: Sheet, own: np.ndarray, forests: dict) -> list[tuple[int, list[int]]]:
    if not sheet.body.size:
        return []
    first = relative(forests["first"].scores(with_neighbors(own, sheet.links)))
    second = relative(forests["second"].scores(with_neighbors(own, sheet.links, first)))
    scores = np.zeros(0, int)
    if len(sheet.body) > 1:
        pairs = pair_features(sheet, own, second)
        scores = forests["pairs"].scores(pairs)[:, 0]
        scores = forests["units"].scores(np.hstack([pairs, around_features(sheet, second, scores)]))[:, 0]
    units = split(sheet.body, scores)
    kinds = forests["kinds"].scores(unit_features(sheet, own, second, units)).argmax(1)
    return join_tables(kinds.tolist(), units, scores)


def join_tables(kinds: list[int], units: list[list[int]], scores: np.ndarray) -> list[tuple[int, list[int]]]:
    """Two tables in a row are pieces of one if that was nearly likely before their kinds were known."""
    out: list[tuple[int, list[int]]] = []
    table = KINDS.index("table")
    at = -1  # the place of the score that parted a unit from the one before
    for kind, unit in zip(kinds, units):
        if out and kind == out[-1][0] == table and scores[at] > -UNIT:
            out[-1] = (kind, out[-1][1] + unit)
        else:
            out.append((kind, unit))
        at += len(unit)
    return out
