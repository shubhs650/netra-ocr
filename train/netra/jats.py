# SPDX-License-Identifier: Apache-2.0
"""True structure for the lines of an article whose publisher also gives its text as JATS XML.

PubMed Central has such a file for each of its articles. The engine writes what it sees of the PDF with
`ocr FILE --ocr-all --format look`, and this finds each of those lines in the text of the XML file.
"""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
from lxml import etree

from .labels import Cell, Label

SKIPPED = {
    "journal-meta", "article-id", "article-categories", "pub-date", "volume", "issue", "elocation-id", "history", "counts", "custom-meta-group",
    "self-uri", "object-id", "graphic", "inline-graphic", "media", "xref-group", "related-article", "alternatives-graphic", "tex-math",
    "processing-meta", "fpage", "lpage", "pub-history",
}  # fmt: skip


@dataclass
class Unit:
    kind: str
    level: int
    words: list[str] = field(default_factory=list)
    cell: Cell | None = None


def plain_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.findall(r"[a-z0-9]+", text)


class Article:
    def __init__(self, file):
        self.units: list[Unit] = []
        self.tables: list[str] = []
        self.has_drawn_tables = False  # whether some table is only there as a picture
        self.number: list[str] = []  # of the section whose title comes next
        parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, huge_tree=False)
        root = etree.parse(file, parser).getroot()
        self.walk(root, "text", 0, None)

    def new(self, kind, level=0, cell=None) -> Unit:
        self.units.append(Unit(kind, level, cell=cell))
        return self.units[-1]

    def walk(self, node, kind: str, level: int, unit: Unit | None):
        """Collects the text below a node. Text goes to the unit, or to a new one of this kind."""
        if not isinstance(node.tag, str):
            return
        name = etree.QName(node).localname
        if name in SKIPPED:
            return
        if name == "article-title" and node.getparent().tag == "title-group":
            unit = self.new("heading", 1)
        elif name in ("sec", "abstract", "ack", "app", "ref-list", "fn-group", "notes", "glossary", "bio", "trans-abstract"):
            level, unit = level + 1, None
            kind = "note" if name == "fn-group" else "text"
        elif name == "title":
            parent = etree.QName(node.getparent()).localname
            if parent == "caption":
                unit = unit or self.new("caption")
            else:
                unit = self.new("heading", level + 1)
                unit.words, self.number = self.number, []
        elif name == "label" and unit is None and node.getnext() is not None and node.getnext().tag == "title":
            self.number = plain_words("".join(node.itertext()))
            return
        elif name in ("fig", "table-wrap", "boxed-text", "supplementary-material"):
            if name in ("fig", "table-wrap"):
                if name == "table-wrap" and not any(etree.QName(x).localname == "table" for x in node.iter(etree.Element)):
                    self.has_drawn_tables = True
                unit = self.new("caption")
                kind = "caption"
            else:
                unit = None
        elif name == "table-wrap-foot":
            kind, unit = "note", None
        elif name == "table":
            self.table(node)
            return
        elif name == "list-item":
            unit = self.new("item", level)
            kind = "item"
        elif name == "ref":
            unit = self.new("item", 1)
            kind = "item"
        elif name == "disp-formula":
            unit = self.new("formula")
        elif name == "fn":
            unit = self.new("note")
            kind = "note"
        elif name in ("p", "contrib-group", "aff", "author-notes", "permissions", "kwd-group", "def-item", "disp-quote", "attrib", "corresp"):
            if not (kind in ("caption", "item", "note") and unit is not None):
                unit = self.new(kind)
        start = len(self.units)
        inner = unit
        if node.text and node.text.strip():
            if inner is None:
                inner = self.new(kind)
            inner.words += plain_words(node.text)
        for child in node:
            before = len(self.units)
            self.walk(child, kind, level, inner)
            if child.tail and child.tail.strip():
                # Text that goes on after a list or a formula inside a paragraph is a part of its own.
                if inner is None or (len(self.units) > before and kind == "text"):
                    inner = self.new(kind)
                inner.words += plain_words(child.tail)
        del start

    def table(self, node):
        number = len(self.tables)
        self.tables.append(node.getroottree().getpath(node))
        taken: dict[tuple[int, int], bool] = {}
        rows = [r for r in node.iter() if isinstance(r.tag, str) and etree.QName(r).localname == "tr"]
        for r, row in enumerate(rows):
            in_head = any(etree.QName(a).localname == "thead" for a in row.iterancestors())
            c = 0
            for cell in row:
                if not isinstance(cell.tag, str) or etree.QName(cell).localname not in ("td", "th"):
                    continue
                while (r, c) in taken:
                    c += 1
                spans = [min(max(int(cell.get(k, "1")) if cell.get(k, "1").isdigit() else 1, 1), 100) for k in ("rowspan", "colspan")]
                for a in range(spans[0]):
                    for b in range(spans[1]):
                        taken[r + a, c + b] = True
                is_head = in_head or etree.QName(cell).localname == "th"
                unit = self.new("table", cell=Cell(number, r, c, spans[0], spans[1], is_head))
                unit.words = plain_words(" ".join(cell.itertext()))
                c += spans[1]


class Finder:
    """Finds the words of lines in the running text of an article."""

    def __init__(self, article: Article):
        self.article = article
        self.words, self.owner = [], []
        for u, unit in enumerate(article.units):
            self.words += unit.words
            self.owner += [u] * len(unit.words)
        self.places = defaultdict(list)
        for size in (3, 2, 1):
            for i in range(len(self.words) - size + 1):
                self.places[tuple(self.words[i : i + size])].append(i)

    def offsets(self, words) -> Counter:
        """How many words fit when the line starts at each place in the text."""
        votes = Counter()
        for size in (3, 2):
            for i in range(len(words) - size + 1):
                for p in self.places.get(tuple(words[i : i + size]), ())[:200]:
                    votes[p - i] += 1
            if votes:
                return votes
        if len(words) == 1:
            for p in self.places.get((words[0],), ())[:400]:
                votes[p] += 1
        return votes

    def fit(self, words, start: int) -> tuple[float, Counter]:
        """The share of words that stand in the text near this start, and the units that they are in."""
        a, b = max(0, start - 3), min(len(self.words), start + len(words) + 3)
        here = self.words[a:b]
        units, found, at = Counter(), 0, 0
        for word in words:
            for k in range(at, min(at + 6, len(here))):
                other = here[k]
                if other == word or (len(word) > 3 and (other.startswith(word) or other.endswith(word) or word.startswith(other) and len(other) > 3)):
                    units[self.owner[a + k]] += 1
                    found, at = found + 1, k + 1
                    break
        return found / max(len(words), 1), units


def settle_tables(article: Article, words, labels) -> None:
    """Gives the lines of a table on the page to one table of the article. Numbers and short texts often
    stand in several tables or in a caption, too, and then the first look may take a wrong one."""
    cells = defaultdict(list)  # of each table
    for u, unit in enumerate(article.units):
        if unit.cell:
            cells[unit.cell.table].append(u)
    texts = {table: {w for u in own for w in article.units[u].words} for table, own in cells.items()}
    runs = [[]]  # lines of tables that follow each other without other text between them
    for i, label in enumerate(labels):
        if label is not None and label.cell:
            runs[-1].append(i)
        elif label is not None and label.unit >= 0 and len(words[i]) >= 3 and runs[-1]:
            if not texts[labels[runs[-1][-1]].cell.table].issuperset(words[i]):
                runs.append([])
    for run in filter(None, runs):
        own = Counter(labels[i].cell.table for i in run)
        # Some lines are in no table, because the XML file writes their signs in another way.
        known = [i for i in run if any(texts[table].issuperset(words[i]) for table in own)]
        votes = {table: sum(texts[table].issuperset(words[i]) for i in known) for table in own}
        table = max(own, key=lambda table: (votes[table], own[table]))
        is_small = len({w for i in run for w in words[i]}) < 6 and len(texts[table]) > 24
        if is_small or len(run) < 0.4 * (run[-1] - run[0] + 1):
            for i in run:  # numbers in a figure or in the text
                labels[i] = None
            continue
        first, last = run[0], run[-1]
        if votes[table] < 0.8 * len(known):
            sure = [i for i in run if labels[i].cell.table == table]
            first, last = sure[0], sure[-1]

        def is_of_table(i):
            label = labels[i]
            if i in run and i not in known:
                return True
            if not words[i] or not texts[table].issuperset(words[i]):
                return False
            if label is None or label.cell or label.unit < 0:
                return label is None or label.cell is not None
            is_end = article.units[label.unit].words[-len(words[i]) :] == words[i]
            return len(words[i]) < (8 if run[0] < i < run[-1] else 3) and not is_end

        while first > 0 and is_of_table(first - 1):
            first -= 1
        while last + 1 < len(words) and is_of_table(last + 1):
            last += 1
        for i in range(first, last + 1):
            label = labels[i]
            if is_of_table(i) and not (label and label.cell and label.cell.table == table):
                u = max(cells[table], key=lambda u: fits(article.units[u], words[i]))
                unit = article.units[u]
                labels[i] = Label(unit.kind, u, unit.level, 1.0, unit.cell, len(unit.words))


def fits(unit: Unit, words) -> tuple[int, int]:
    """How well a line's words fit into a cell: those that it has, and those that it has besides."""
    return sum(w in unit.words for w in words), -len(unit.words)


def table_words(finder: Finder, look, labels) -> dict[int, list]:
    """For each table with lines on this page the cells of its words, as (line, word, unit). A word
    that several cells have goes to the one whose row and column fit best."""
    units, lines = finder.article.units, look["lines"]
    by_table = defaultdict(lambda: defaultdict(list))  # table, word: units
    for u, unit in enumerate(units):
        if unit.cell:
            for word in set(unit.words):
                by_table[unit.cell.table][word].append(u)
    of_table = defaultdict(list)
    for i, label in enumerate(labels):
        if label is not None and label.cell is not None:
            of_table[label.cell.table].append(i)
    out = {}
    for table, own in of_table.items():
        if len(own) < 4:
            continue
        place = np.array([lines[i]["place"] for i in own])
        x0, x1, y0, y1 = place[:, 0].min(), place[:, 1].max(), place[:, 2].min(), place[:, 2].max()
        h = float(np.median(place[:, 3]))
        words = []  # line, word, middle, y, units that may have it
        for i, line in enumerate(lines):
            a, b, y, _ = line["place"]
            if a < x0 - h or b > x1 + h or y < y0 - 0.4 * h or y > y1 + 0.4 * h:
                continue
            for w, (word, text) in enumerate(zip(line["words"], line["text"].split(" "))):
                votes = Counter(u for part in plain_words(text) for u in by_table[table].get(part, ()))
                if votes:
                    best = votes.most_common(1)[0][1]
                    words.append((i, w, (word[0] + word[1]) / 2, y, [u for u, v in votes.items() if v == best]))
        # Where each row and column is, from words with one place only, and then from all of them.
        chosen = [w[4][0] if len(w[4]) == 1 else None for w in words]
        for i, word in enumerate(words):
            label = labels[word[0]]
            if chosen[i] is None and label is not None and label.unit in word[4]:
                chosen[i] = label.unit
        for _ in range(3):
            rows, columns = defaultdict(list), defaultdict(list)
            for word, u in zip(words, chosen):
                if u is None:
                    continue
                cell = units[u].cell
                if cell.row_span == 1:
                    rows[cell.row].append(word[3])
                if cell.column_span == 1:
                    columns[cell.cell].append(word[2])
            rows = {k: float(np.median(v)) for k, v in rows.items()}
            columns = {k: float(np.median(v)) for k, v in columns.items()}

            def far(word, u):
                cell = units[u].cell
                down = [abs(rows[r] - word[3]) for r in range(cell.row, cell.row + cell.row_span) if r in rows]
                along = [abs(columns[c] - word[2]) for c in range(cell.cell, cell.cell + cell.column_span) if c in columns]
                return min(down, default=20 * h) + 0.5 * min(along, default=20 * h)

            chosen = [min(word[4], key=lambda u: far(word, u)) for word in words]
        out[table] = [(word[0], word[1], u) for word, u in zip(words, chosen)]
    return out


def pages_with_labels(article: Article, look_file):
    """As `labels.pages_with_labels`, but from the XML file. The words' elements are left out."""
    finder = Finder(article)
    with open(look_file) as f:
        looks = [json.loads(line) for line in f]
    reached = 0  # the place in the text up to which the pages have come
    for look in looks:
        lines = look["lines"]
        words = [plain_words(line["text"]) for line in lines]
        spots: list[int | None] = [None] * len(lines)
        labels: list[Label | None] = [None] * len(lines)

        def settle(i, start):
            share, units = finder.fit(words[i], start)
            if share < 0.6 or not units:
                return False
            u, count = units.most_common(1)[0]
            unit = article.units[u]
            labels[i] = Label(unit.kind, u, unit.level, count / len(words[i]), unit.cell, len(unit.words))
            spots[i] = start
            return True

        # Lines with some words that stand in one place only.
        for i, line in enumerate(words):
            if len(line) < 4:
                continue
            votes = finder.offsets(line)
            if not votes:
                continue
            best = votes.most_common(1)[0][1]
            starts = [s for s, v in votes.items() if v >= best - 1]
            if max(starts) - min(starts) <= 3:
                settle(i, starts[0])
            elif best >= 2:
                near = min(starts, key=lambda s: abs(s - reached))
                settle(i, near)
        known = [s for s in spots if s is not None]
        if known:
            reached = int(np.median(known))
        # Shorter ones go where the lines around them are.
        for _ in range(3):
            for i, line in enumerate(words):
                if spots[i] is not None or not line:
                    continue
                around = [spots[j] for j in range(max(0, i - 3), min(len(lines), i + 4)) if spots[j] is not None]
                if not around:
                    continue
                votes = finder.offsets(line)
                near = [(min(abs(s - a) for a in around), s) for s in votes]
                near = [n for n in near if n[0] < 60]
                if near:
                    settle(i, min(near)[1])
        settle_tables(article, words, labels)
        # A heading is a whole line or several, never a word in a text.
        for i, label in enumerate(labels):
            if label is None:
                if len(words[i]) >= 4:
                    labels[i] = Label("none", -1, 0, 1.0)
        yield article.has_drawn_tables, look, labels, table_words(finder, look, labels)
