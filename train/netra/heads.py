# SPDX-License-Identifier: Apache-2.0
"""Tells running heads, footers and page numbers from the body of a page.

This is the plain version. `src/heads.rs` does the same in the engine. `train/fit_heads.py` finds
the points below, and docs/PIPELINE.md explains the rule.
"""

from dataclasses import dataclass, replace

from .devanagari import plain

BODY, HEADER, FOOTER, PAGE_NUMBER = "body", "header", "footer", "page number"


@dataclass
class Seen:
    """A line of the upright page."""

    x0: float
    x1: float
    y: float  # of its center
    height: float
    text: str


# A smaller image is only a part of a page. In rows, and in heights of its lines.
FEWEST_ROWS = 5
LEAST_HEIGHT = 25.0
DEEPEST = 4  # rows at an edge that can be a running head or a footer
LONG = 12  # characters of a line that shows how wide the text is
SAME_ROW = 0.6  # of a line's height, between the centers

# What a row has, and how many points it then gets as the outermost row at the top and at the
# bottom that isn't taken yet. It needs more than 0 in all. `gap` is the distance to the next row
# towards the body in heights, and `pitch` is the usual distance between lines.
POINTS = (
    ("always", -35, -45),
    ("gap over 1.5", 7, 7),
    ("gap over 2", -2, 9),
    ("gap over 3.5", 3, 6),
    ("gap over 1.2 pitches", 16, -2),
    ("gap over 1.5 pitches", 4, 5),
    ("a later gap over 2", 8, 9),
    ("a later gap over 3", 8, 3),
    ("only a number", 27, 21),
    ("a number in the middle", 13, 12),
    ("a number at an end", 9, 1),
    ("several lines", 12, 7),
    ("under 0.3 wide", 2, 5),
    ("under 0.6 wide", -4, 9),
    ("over 0.9 wide", -1, -6),
    ("capitals", 13, 1),
    ("small", 15, 9),
    ("large", -8, -3),
    ("starts small", -2, -12),
    ("ends in a mark", -3, -11),
    ("within 0.08", 10, 14),
    ("within 0.13", 10, 8),
    ("beyond 0.2", -23, -16),
    ("second or later", -10, -10),
    ("over 9 words", -11, -5),
    ("a caption", -9, 0),
    ("signs", 11, 17),
)


def is_number(word: str) -> bool:
    """Such as 12, (iv) or 7."""
    word = _bare(word)
    return 0 < len(word) <= 6 and (_is_digits(word) or all(c in "ivxlcIVXLC" for c in word))


def _bare(word: str) -> str:
    """The word without the marks around it."""
    kept = [i for i, c in enumerate(word) if c.isalnum()]
    return word[kept[0] : kept[-1] + 1] if kept else ""


def _is_digits(word: str) -> bool:
    return word != "" and all("0" <= c <= "9" for c in word)


def _is_year(word: str) -> bool:
    word = _bare(word)
    return len(word) == 4 and _is_digits(word) and word[:2] in ("19", "20")


def is_only_number(words: list[str]) -> bool:
    """A number, maybe with marks beside it."""
    return (
        len(words) <= 3
        and any(is_number(word) for word in words)
        and all(is_number(word) or not _bare(word) for word in words)
    )


# What stands beside a page's number in some languages, as in "Page 3 of 12".
PAGE_WORDS = (
    "page", "of", "p", "seite", "von", "s", "sur", "página", "pagina", "pág", "pag", "pàgina", "de", "di", "van", "blz",
    "strona", "str", "z", "strana", "oldal", "din", "stranica", "stran", "od", "sida", "side", "av", "af", "sivu", "lk",
    "lpp", "psl", "sayfa", "leathanach",
)  # fmt: skip


def is_page_number(text: str) -> bool:
    """Also "Page 3" and "3 of 12"."""
    words = [word for word in text.split() if _bare(word).lower() not in PAGE_WORDS]
    return is_only_number(words)


SIGNS = ("©", "doi", "www.", "http", ".org", "vol.", "page", "et al", "journal", "copyright", "manuscript")

CAPTIONS = (
    "fig", "table", "chart", "plate", "scheme", "abb.", "tabelle", "tableau", "tabla", "tabela", "tabella", "tabell",
    "tablica", "tabulka", "obr.", "rys.",
)  # fmt: skip


def _middle(values: list[tuple[float, int]]) -> float:
    """The median of values that count several times each: the lower one of two."""
    values = sorted(values)
    half = (sum(count for _, count in values) + 1) // 2
    for value, count in values:
        half -= count
        if half <= 0:
            return value
    return 0.0


def rows_of(lines: list[Seen]) -> list[list[int]]:
    """The lines side by side, from the top."""
    rows: list[list[int]] = []
    for i in sorted(range(len(lines)), key=lambda i: (lines[i].y, i)):
        if rows:
            first = lines[rows[-1][0]]
            if lines[i].y - first.y < SAME_ROW * first.height:
                rows[-1].append(i)
                continue
        rows.append([i])
    return [sorted(row, key=lambda i: (lines[i].x0, i)) for row in rows]


class Edges:
    """What all rows of a page are compared with."""

    def __init__(self, lines: list[Seen], top: float, bottom: float):
        self.lines, self.top, self.bottom = lines, top, bottom
        self.rows = rows_of(lines)
        self.centers = [sum(lines[i].y for i in row) / len(row) for row in self.rows]
        self.height = _middle([(line.height, max(len(line.text) // 10, 1)) for line in lines])
        long = [line for line in lines if len(line.text) > LONG] or lines
        x0, x1 = min((line.x0 for line in long), default=0.0), max((line.x1 for line in long), default=0.0)
        self.width = max(x1 - x0, 1.0)
        self.middle = x0 + x1  # twice
        self.pitch = self.usual_pitch()

    def is_page(self) -> bool:
        return len(self.rows) >= FEWEST_ROWS and self.bottom - self.top >= LEAST_HEIGHT * self.height

    def usual_pitch(self) -> float:
        """From a line to the next one below it, in pixels."""
        lines = [self.lines[i] for i in sorted(range(len(self.lines)), key=lambda i: (self.lines[i].y, i))]
        steps = []
        for i, a in enumerate(lines):
            for b in lines[i + 1 :]:
                shared = min(a.x1, b.x1) - max(a.x0, b.x0)
                if b.y - a.y > 0.5 * self.height and shared > 0.5 * min(a.x1 - a.x0, b.x1 - b.x0):
                    steps.append((b.y - a.y, 1))
                    break
        return _middle(steps)

    def features(self, is_top: bool, k: int) -> dict[str, bool]:
        """Of the row that is number `k` from an edge."""
        step = 1 if is_top else -1
        n = len(self.rows)
        at = k if is_top else n - 1 - k
        lines = [self.lines[i] for i in self.rows[at]]
        # The distances from this row to the next ones towards the body.
        centers = [self.centers[at + step * j] for j in range(min(4, n - k))]
        gaps = [abs(b - a) / self.height for a, b in zip(centers, centers[1:])]
        gap, later = (gaps[0] if gaps else 0.0), max(gaps[1:], default=0.0)
        pitch = self.pitch / self.height
        height = _middle([(line.height, 1) for line in lines]) / self.height
        width = sum(line.x1 - line.x0 for line in lines) / self.width
        whole = self.bottom - self.top
        away = (centers[0] - self.top if is_top else self.bottom - centers[0]) / whole
        text = " ".join(line.text for line in lines)
        words, small = text.split(), text.lower()
        only = is_only_number(words)
        ends = [_bare(words[0]), _bare(words[-1])] if words else []
        letters = [c for c in text if c.isalpha()]
        return {
            "always": True,
            "gap over 1.5": gap > 1.5,
            "gap over 2": gap > 2.0,
            "gap over 3.5": gap > 3.5,
            "gap over 1.2 pitches": gap > 1.2 * pitch,
            "gap over 1.5 pitches": gap > 1.5 * pitch,
            "a later gap over 2": gap <= 2.0 and later > 2.0 and later > 1.4 * pitch,
            "a later gap over 3": gap <= 2.0 and later > 3.0 and later > 1.4 * pitch,
            "only a number": only,
            "a number in the middle": only and abs(lines[0].x0 + lines[-1].x1 - self.middle) < 0.2 * self.width,
            "a number at an end": not only and any(_is_digits(end) and len(end) <= 5 for end in ends),
            "several lines": len(lines) > 1,
            "under 0.3 wide": width < 0.3,
            "under 0.6 wide": width < 0.6,
            "over 0.9 wide": width > 0.9,
            "capitals": len(letters) > 3 and sum(c.isupper() for c in letters) > 0.8 * len(letters),
            "small": height < 0.88,
            "large": height > 1.2,
            "starts small": text[:1].islower(),
            "ends in a mark": text[-1:] in tuple(".,;:") or not only and text[-1:] == "-",
            "within 0.08": away < 0.08,
            "within 0.13": away < 0.13,
            "beyond 0.2": away > 0.2,
            "second or later": k > 0,
            "over 9 words": len(words) > 9,
            "a caption": small.startswith(CAPTIONS),
            "signs": any(sign in small for sign in SIGNS) or any(_is_year(word) for word in words),
        }

    def points(self, is_top: bool, k: int) -> int:
        has = self.features(is_top, k)
        return sum((top if is_top else bottom) for name, top, bottom in POINTS if has[name])


def find_kinds(lines: list[Seen], top: float, bottom: float) -> list[str]:
    """The kind of each line of a page that reaches from `top` to `bottom`."""
    kinds = [BODY] * len(lines)
    lines = [replace(line, text=plain(line.text)) for line in lines]
    edges = Edges(lines, top, bottom)
    if not edges.is_page():
        return kinds
    # At least one row is left for the body.
    most = min(DEEPEST, (len(edges.rows) - 1) // 2)
    for is_top in (True, False):
        for k in range(most):
            if edges.points(is_top, k) <= 0:
                break
            for i in edges.rows[k if is_top else len(edges.rows) - 1 - k]:
                is_number_ = is_page_number(lines[i].text)
                kinds[i] = PAGE_NUMBER if is_number_ else HEADER if is_top else FOOTER
    return kinds
