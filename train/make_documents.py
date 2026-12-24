# SPDX-License-Identifier: Apache-2.0
"""Prints documents of many layouts, whose tags say exactly what each word is: DATA/pdfs/made-*.pdf.

    python train/make_documents.py DATA COUNT [--first N] [--jobs N]

Their contents come from the papers in DATA/xml, in pieces and in another order, and from the
technical tables, forms and contents pages that this program makes up. Chromium prints them with
tags for headings, paragraphs, lists, tables and cells. A private language, such as `x-note`, marks
what has no tag of its own, and `netra/tags.py` reads it. Without a role, Chromium drops boxes that
hold only boxes, and their marks.

Real papers and reports have few of the layouts that people scan: three narrow columns, headings that
are only bold or in capitals, tables without lines or with cells of many lines, letters, forms, and
laws with numbered paragraphs in each other. From the 2,000th on, most documents have their tables in
the style of official notices and of accounts: dots lead from a label to its numbers, and the only
lines stand between the columns.
"""

import argparse
import collections
import html
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lxml import etree

sys.path.insert(0, str(Path(__file__).parent))
from fetch_fonts import FONTS, LIST  # noqa: E402
from netra.paths import SOURCES  # noqa: E402
from netra.textgen import FIELDS, MATERIALS, PARTS, UNITS, Text  # noqa: E402

PRINT = """
const {chromium} = require('playwright');
(async () => {
  const browser = await chromium.launch();
  const jobs = require('fs').readFileSync(process.argv[2], 'utf8').trim().split('\\n').map((row) => JSON.parse(row));
  const work = async () => {
    const page = await browser.newPage();
    for (let job; (job = jobs.pop()); ) {
      try {
        await page.goto('file://' + job.html, {timeout: 20000});
        await page.evaluate(() => document.fonts.ready);
        await page.evaluate(() => window.lead && window.lead());
        await page.pdf({path: job.pdf, tagged: true, preferCSSPageSize: true, pageRanges: job.pages,
          displayHeaderFooter: true, headerTemplate: job.header, footerTemplate: job.footer});
      } catch (error) { console.error(job.html, String(error).slice(0, 200)); }
    }
  };
  await Promise.all(Array.from({length: Number(process.argv[3])}, work));
  await browser.close();
})();
"""
# Fills what is left of a cell's last line with dots, without making the cell higher or wider.
LEAD = """
for (const table of document.querySelectorAll('table')) {
  const rows = [...table.rows], most = Math.max(...rows.map((row) => row.cells.length));
  const row = rows.find((row) => row.cells.length === most && [...row.cells].every((cell) => cell.colSpan === 1));
  if (!row) continue;
  const columns = document.createElement('colgroup'), wide = table.getBoundingClientRect().width;
  for (const cell of row.cells) columns.append(Object.assign(document.createElement('col'), {width: cell.getBoundingClientRect().width}));
  table.prepend(columns);
  table.style.tableLayout = 'fixed';
  table.style.width = wide + 'px';
}
for (const cell of document.querySelectorAll('.lead')) {
  const dots = document.createElement('span');
  cell.append(' ', dots);
  const high = cell.scrollHeight, one = DOT;
  let low = 0, most = 400;
  while (low < most) {
    const count = (low + most + 1) >> 1;
    dots.textContent = one.repeat(count);
    if (cell.scrollHeight > high || cell.scrollWidth > cell.clientWidth) most = count - 1; else low = count;
  }
  dots.textContent = low > 2 ? one.repeat(low - 1) : '';
}
"""
ACCOUNTS = (
    "Cash and cash equivalents|Accounts receivable|Inventories|Prepaid expenses|Property, plant and equipment|Goodwill|Intangible assets|Other assets|"
    "Accounts payable|Accrued liabilities|Deferred revenue|Long-term debt|Common stock|Retained earnings|Revenue|Cost of sales|Research and development|"
    "Selling, general and administrative|Interest expense|Income taxes|Depreciation|Salaries and wages|Travel|Rent|Supplies|Contract services|Grants|"
    "Training|Insurance|Utilities|Maintenance and repairs|Postage and printing"
).split("|")
FIRST_OFFICIAL = 2000
KEPT = {"bold": "b", "italic": "i", "sup": "sup", "sub": "sub"}
LEFT_OUT = {"xref-group", "graphic", "inline-graphic", "tex-math", "object-id", "label", "fn", "media", "supplementary-material"}


def name_of(node) -> str:
    return etree.QName(node).localname if isinstance(node.tag, str) else ""


def inline(node, inner=("list", "disp-formula", "table-wrap", "fig", "disp-quote")) -> str:
    """The text of a node as HTML, without the blocks that stand in it."""
    out = html.escape(node.text or "")
    for child in node:
        name = name_of(child)
        if name and name not in LEFT_OUT and name not in inner:
            text = inline(child, inner)
            out += f"<{KEPT[name]}>{text}</{KEPT[name]}>" if name in KEPT else text
        out += html.escape(child.tail or "")
    return " ".join(out.split()) if node.tail is None else out


def flat(node, glue: str = "") -> str:
    """All of a node's text. Between the parts of a reference stands what `glue` says."""
    if glue:
        return " ".join(filter(None, map(str.strip, (html.escape(text) for text in node.itertext()))))
    return " ".join(inline(node).split())


def table_of(node):
    """Rows of cells: text, rows and columns that it covers, and whether it is a head."""
    rows = []
    for row in node.iter():
        if name_of(row) != "tr":
            continue
        in_head = any(name_of(a) == "thead" for a in row.iterancestors())
        cells = []
        for cell in row:
            if name_of(cell) in ("td", "th"):
                spans = [max(1, min(int(v), 60)) if (v := cell.get(k, "1")).isdigit() else 1 for k in ("rowspan", "colspan")]
                cells.append((flat(cell), *spans, in_head or name_of(cell) == "th"))
        rows.append(cells)
    return rows


def columns_of(rows) -> list[list[int]]:
    """For each cell of each row the number of its first column."""
    taken, out = set(), []
    for r, row in enumerate(rows):
        own, c = [], 0
        for _, down, across, _ in row:
            while (r, c) in taken:
                c += 1
            taken |= {(r + a, c + b) for a in range(down) for b in range(across)}
            own.append(c)
        out.append(own)
    return out


def blocks_of(file: Path) -> list[tuple]:
    """The body of a paper as headings, paragraphs, lists, tables, figures and formulas."""
    parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, huge_tree=False)
    root = etree.parse(str(file), parser).getroot()
    out = []

    def walk(node, level):
        name = name_of(node)
        if name in ("sec", "abstract", "ack", "app"):
            level += 1
        if name == "title":
            out.append(("heading", level, re.sub(r"^([0-9.]+|[IVX]+\.|[A-Z]\.)\s+", "", flat(node))))
        elif name == "p":
            text = flat(node)
            if text:
                out.append(("text", text))
            for child in node:
                if name_of(child) in ("list", "disp-formula", "table-wrap", "fig", "disp-quote"):
                    walk(child, level)
        elif name == "list":
            items = [" ".join(flat(p) for p in item if name_of(p) == "p") for item in node if name_of(item) == "list-item"]
            out.append(("list", [i for i in items if i]))
        elif name in ("table-wrap", "fig"):
            title = " ".join(flat(x) for x in node.iter() if name_of(x) in ("title", "p") and name_of(x.getparent()) == "caption")
            if name == "fig":
                out.append(("figure", title))
            else:
                notes = [flat(x) for x in node.iter() if name_of(x) == "p" and any(name_of(a) == "table-wrap-foot" for a in x.iterancestors())]
                out.extend(("table", title, rows, notes) for x in node.iter() if name_of(x) == "table" and len(rows := table_of(x)) > 1)
        elif name == "disp-formula":
            text = " ".join("".join(node.itertext()).split())
            if len(text) < 90:
                out.append(("formula", text))
        elif name == "ref":
            out.append(("ref", re.sub(r"^\[?[0-9]+[.\]]?\s", "", flat(node, " "))))
        else:
            for child in node:
                walk(child, level)

    for part in root:
        if name_of(part) in ("front", "body", "back"):
            for child in part:
                if name_of(child) != "journal-meta":
                    walk(child, 0)
    return [b for b in out if b[1] or b[0] != "heading"]


class Maker:
    def __init__(self, seed: int, blocks: list[tuple], fonts: dict[str, list[str]], text: Text):
        self.r = random.Random(seed)
        self.blocks, self.fonts, self.text = blocks, fonts, text
        self.faces: dict[str, str] = {}
        self.numbers = {"table": 0, "figure": 0}
        self.kind = "law" if seed % 8 == 7 else self.pick(paper=30, notice=22, report=28, legal=8, letter=12)
        columns = {"paper": (2, 6, 2), "notice": (0, 3, 7), "report": (8, 2, 0), "legal": (8, 2, 0), "letter": (1, 0, 0), "law": (8, 1, 1)}[self.kind]
        self.columns = self.r.choices((1, 2, 3), columns)[0]
        self.is_official = seed >= FIRST_OFFICIAL and self.kind != "law" and self.chance(0.8)

    def pick(self, **weights) -> str:
        return self.r.choices(list(weights), list(weights.values()))[0]

    def chance(self, p: float) -> bool:
        return self.r.random() < p

    # Styles

    def family(self, categories) -> str:
        """The CSS name of a font in regular, bold and italic."""
        name = self.r.choice(self.fonts[self.r.choice(categories)])
        self.faces[name] = name
        return f"'{name}'"

    def style(self) -> str:
        r, out = self.r, []
        width, height = r.choice(((216, 279), (210, 297), (210, 297), (216, 279), (176, 250), (148, 210), (216, 356)))
        if self.chance(0.06):
            width, height = height, width
        sides, ends = r.uniform(11, 30) * width / 210, r.uniform(13, 28)
        out.append(f"@page {{size: {width}mm {height}mm; margin: {ends + 3:.1f}mm {sides:.1f}mm {ends + r.uniform(0, 8):.1f}mm}}")
        if self.is_official:
            out.append(f".main {{width: {width - 2 * sides:.1f}mm}}")  # so that the dots are measured as they get printed
        most = {1: (8.5, 12.5), 2: (7.5, 10.5), 3: (7, 9.5)}[self.columns]
        self.size = r.uniform(*most) * (0.85 if width < 200 else 1)
        serif = self.family(["Serif"] if self.chance(0.55) else ["Sans Serif"])
        other = self.family(["Sans Serif"] if self.chance(0.7) else ["Serif"]) if self.chance(0.5) else serif
        lead = r.uniform(1.05, 1.35) if self.columns > 1 else r.uniform(1.1, 1.75)
        align = "justify" if self.chance(0.5) else "left"
        hyphens = "auto" if self.chance(0.6) else "manual"
        out.append(f"body {{margin: 0; font: {self.size:.2f}pt/{lead:.2f} {serif}, serif; text-align: {align}; hyphens: {hyphens}; color: {self.dark()}}}")
        rule = f"column-rule: {r.uniform(0.3, 1):.1f}pt solid #555;" if self.chance(0.12) else ""
        fill = "auto" if self.chance(0.3) else "balance"
        out.append(f".main {{column-count: {self.columns}; column-gap: {r.uniform(3.8, 9):.1f}mm; column-fill: {fill}; {rule}}}")
        spacing = self.pick(indent=42, space=42, both=10, none=6)
        indent = r.uniform(0.9, 2.5) if spacing in ("indent", "both") else 0
        space = r.uniform(0.3, 1.1) if spacing in ("space", "both") else r.choice((0, 0, r.uniform(0, 0.15)))
        out.append(f"p {{margin: 0 0 {space:.2f}em; text-indent: {indent:.2f}em; orphans: 1; widows: 1}}")
        if indent and self.chance(0.6):
            out.append("h1 + p, h2 + p, h3 + p, h4 + p {text-indent: 0}")
        out.append(f".line {{margin: 0; text-indent: 0}} .small {{font-size: {r.uniform(0.78, 0.95):.2f}em}} .wide {{column-span: all}}")
        out += self.headings(other)
        out += self.lists(space)
        out += self.tables(other)
        place = r.choice(("left", "left", "left", "justify", "center"))
        look = r.choice(("", "", "font-weight: bold", "font-style: italic", f"font-family: {other}"))
        gap = r.uniform(0.3, 1.2)
        out.append(f".caption {{font-size: {r.uniform(0.8, 1):.2f}em; text-align: {place}; {look}; margin: {gap:.2f}em 0; text-indent: 0; line-height: {min(lead, 1.3):.2f}}}")
        line = f"border-top: 0.6pt solid #333; padding-top: {r.uniform(0.2, 0.8):.1f}em" if self.chance(0.6) else ""
        out.append(f".notes {{font-size: {r.uniform(0.72, 0.88):.2f}em; line-height: 1.2; margin-top: {r.uniform(0.8, 2.5):.1f}em; {line}}} .notes p {{text-indent: 0; margin: 0 0 0.2em}}")
        out.append(f".box {{border: {r.choice(('none', '0.6pt solid #444'))}; background: {r.choice(('#f1f1f1', '#fff', '#e4ebf2'))}; padding: 0.7em; margin: 0.8em 0}}")
        out.append(".entry {display: flex; margin: 0 0 0.25em; text-indent: 0} .entry .dots {flex: 1; overflow: hidden; white-space: nowrap; text-align: right; margin: 0 0.3em}")
        out.append(".formula {text-align: center; margin: 0.7em 0; text-indent: 0} figure {margin: 1em 0; text-align: center} svg {max-width: 100%}")
        for name in self.faces:
            for style, suffix in (("normal", ""), ("italic", "i")):
                for weight in (400, 700):
                    if (FONTS / f"{name}-{weight}{suffix}.ttf").exists():
                        out.append(f"@font-face {{font-family: '{name}'; font-weight: {weight}; font-style: {style}; src: url('file://{FONTS}/{name}-{weight}{suffix}.ttf')}}")
        return "\n".join(out)

    def dark(self) -> str:
        return self.r.choice(("#000", "#000", "#111", "#222", "#333"))

    def headings(self, other: str) -> list[str]:
        """Three levels that differ from the text, by their size or only by bold letters or capitals."""
        r, out = self.r, []
        size = r.choice((r.uniform(1.5, 2.6), r.uniform(1.1, 1.5)))
        self.title = f"font-size: {max(size, r.uniform(1.3, 2.4)):.2f}em; font-weight: {r.choice((400, 700, 700))}; font-family: {other}; text-align: {r.choice(('left', 'center'))}"
        for level in (1, 2, 3, 4):
            ways = {
                "bold": "font-weight: 700", "caps": "text-transform: uppercase; font-weight: 400", "both": "text-transform: uppercase; font-weight: 700",
                "italic": "font-style: italic; font-weight: 400", "large": "font-weight: 400", "small": "font-variant: small-caps; font-weight: 400",
                "strong": "font-weight: 700; font-style: italic",
            }  # fmt: skip
            weights = (60, 6, 14, 4, 10, 4, 2) if level < 3 else (45, 6, 6, 25, 0, 5, 13)
            way = r.choices(list(ways), weights)[0]
            size = max(1.0, size * r.uniform(0.75, 0.95)) if level > 1 else size
            if way == "large":
                size = max(size, 1.25)
            before, after = r.uniform(0.5, 1.6), r.choice((0, r.uniform(0, 0.4), r.uniform(0.3, 0.8)))
            place = r.choice(("left", "left", "left", "center")) if level < 3 else "left"
            color = r.choice((self.dark(), self.dark(), "#1f3f77", "#7a1f1f", "#2b6b4b"))
            line = r.choice(("", "", "", "", "border-bottom: 0.7pt solid #444", "border-top: 0.7pt solid #444; padding-top: 0.3em"))
            face = other if self.chance(0.8) else "inherit"
            out.append(f"h{level} {{font-size: {size:.2f}em; {ways[way]}; font-family: {face}; margin: {before:.2f}em 0 {after:.2f}em; text-align: {place}; color: {color}; {line}; line-height: 1.2; hyphens: manual; break-after: avoid}}")
        self.numbering = self.pick(none=45, dots=30, roman=10, letters=8, parts=7)
        if self.kind == "law":
            self.numbering = self.pick(parts=60, dots=25, none=15)
        self.counts = [0, 0, 0, 0]
        self.runs_in = self.chance(0.25)
        return out

    def lists(self, space: float) -> list[str]:
        self.marker = self.r.choice(("disc", "disc", "disc", "circle", "square", "'– '", "'• '", "'▪ '", "'* '", "'▶ '"))
        inside = "inside" if self.chance(0.12) else "outside"
        gap = self.r.choice((0, space, self.r.uniform(0, 0.8)))
        return [f"ul, ol {{margin: 0.4em 0 0.6em; padding-left: {self.r.uniform(1.1, 3.4):.1f}em; list-style-position: {inside}}} li {{margin: 0 0 {gap:.2f}em}} li p {{text-indent: 0; margin: 0}}"]

    def tables(self, other: str) -> list[str]:
        r = self.r
        line = f"{r.uniform(0.3, 1.1):.1f}pt solid {r.choice(('#000', '#333', '#888', '#bbb'))}"
        rules = "official" if self.is_official else self.pick(grid=30, across=20, ends=25, none=15, stripes=10)
        out = [
            f"table {{border-collapse: collapse; font-size: {r.uniform(0.78, 1):.2f}em; line-height: {r.uniform(1.05, 1.35):.2f}; margin: 0.5em {r.choice(('0', 'auto'))}; hyphens: manual; "
            f"font-family: {r.choice(('inherit', 'inherit', other))}}}",
            f"td, th {{padding: {r.uniform(0.05, 0.55):.2f}em {r.uniform(0.35, 1.1):.2f}em; vertical-align: {r.choice(('top', 'top', 'top', 'middle', 'bottom'))}; text-align: left}}",
            f"th {{font-weight: {r.choice((700, 700, 700, 400))}; vertical-align: {r.choice(('top', 'middle', 'bottom'))}; {r.choice(('', '', 'background: #ddd', 'background: #334; color: #fff'))}}}",
            f".full {{width: 100%}} .num {{text-align: {r.choice(('right', 'center', 'left'))}}}",
        ]
        if rules == "grid":
            out.append(f"td, th {{border: {line}}}")
        elif rules == "across":
            out.append(f"tr {{border-bottom: {line}}} table {{border-top: {line}}}")
        elif rules == "ends":
            out.append(f"table {{border-top: {line}; border-bottom: {line}}} thead {{border-bottom: {line}}}")
        elif rules == "stripes":
            out.append("tbody tr:nth-child(even) {background: #eee}")
        elif rules == "official":
            between = f"th + th, td + td, td + th {{border-left: {line}}}" if self.chance(0.65) else ""
            out.append(f"table {{border-top: {line}; border-bottom: {line}; width: 100%}} thead {{border-bottom: {line}}} {between}")
            out.append(f"th {{font-weight: {r.choice((400, 400, 700))}; text-align: center; vertical-align: middle; background: none; color: inherit}} .num {{text-align: right}}")
            out.append(f".total {{border-top: {line}}} .deep {{padding-left: {r.uniform(1, 2.6):.1f}em}}")
            self.dot = r.choice((".", ".", ".", " ."))
            self.leads = self.pick(first=60, texts=30, all=10)
            self.official_caption = r.choice(("text-align: center; font-variant: small-caps", "text-align: center; text-transform: uppercase", "text-align: center", ""))
        self.caption_first = self.chance(0.75)
        return out

    # Parts of a document

    def heading(self, level: int, text: str) -> str:
        level = max(1, min(level, 4))
        self.counts[level - 1] += 1
        self.counts[level:] = [0] * (4 - level)
        n = self.counts[: level]
        roman = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]
        number = ""
        if self.numbering == "dots":
            number = ".".join(map(str, n)) + ("." if level == 1 else "")
        elif self.numbering in ("roman", "letters") and n[-1] < 15:
            capital = chr(64 + n[-1])
            number = [roman[n[-1]] if self.numbering == "roman" else capital, capital if self.numbering == "roman" else str(n[-1]), str(n[-1]), chr(96 + n[-1])][level - 1] + "."
        elif self.numbering == "parts" and level == 1:
            words = ("Section", "SEC.", "§", "Article") if self.kind == "law" else ("Part", "Section", "Chapter")
            number = f"{self.r.choice(words)} {n[0]}{self.r.choice((':', '.', ' –'))}"
        return f"<h{level}>{number} {text}</h{level}>"

    def paragraph(self, text: str, start: str = "") -> str:
        return f"<p>{start}{text}</p>"

    def list_of(self, items: list[str]) -> str:
        r = self.r
        way = self.pick(bullets=55, numbers=20, letters=13, roman=6, brackets=6)
        kinds = {"bullets": f"list-style-type: {self.marker}", "numbers": "list-style-type: decimal", "letters": "list-style-type: lower-alpha", "roman": "list-style-type: lower-roman"}
        tag = "ul" if way == "bullets" else "ol"
        out, k = f'<{tag} style="{kinds.get(way, "list-style: none; text-indent: -1.6em")}">', 0
        while k < len(items):
            inner = ""
            if len(items) - k > 3 and self.chance(0.1):
                deeper = items[k + 1 : k + r.randint(2, 4)]
                inner = '<ul style="list-style-type: circle; text-indent: 0">' + "".join(f"<li>{i}</li>" for i in deeper) + "</ul>"
            mark = f"({chr(97 + k % 26)}) " if way == "brackets" else ""
            out += f"<li>{mark}{items[k]}{inner}</li>"
            k += 1 + inner.count("<li>")
        return out + f"</{tag}>"

    def caption(self, what: str, text: str) -> str:
        self.numbers[what] += 1
        word = {"table": ("Table", "Table", "TABLE"), "figure": ("Figure", "Fig.", "FIGURE", "Fig")}[what]
        label = f"{self.r.choice(word)} {self.numbers[what]}{self.r.choice(('.', ':', '', ' |', ' –'))}"
        label = f"<b>{label}</b>" if self.chance(0.6) else label
        if self.is_official and what == "table":
            label = f"{'TABLE' if self.chance(0.6) else 'Table'} {self.numbers[what]}{self.r.choice(('—', '—', '. ', ': '))}"
            return f'<p class="caption" lang="x-caption" style="{self.official_caption}">{label}{text.title() if "<" not in text and "&" not in text else text}</p>'
        return f'<p class="caption" lang="x-caption">{label} {text}</p>'

    def table(self, title: str, rows, notes=()) -> str:
        r, body, in_head = self.r, "", True
        width = max(sum(c[2] for c in row) for row in rows)
        full = "full" if self.chance(0.55) or width > 5 else ""
        # As in real tables, all cells of a column stand alike, and heads mostly like what is below.
        columns, numbers = columns_of(rows), collections.defaultdict(list)
        for own, row in zip(columns, rows):
            for c, (text, _, across, head) in zip(own, row):
                if text and across == 1 and not head:
                    numbers[c].append(sum(x.isdigit() for x in text) * 2 > len(text))
        numeric = {c for c, own in numbers.items() if sum(own) * 2 > len(own)} if self.chance(0.7) else set()
        heads_too = self.chance(0.7)
        if self.is_official:
            numeric, heads_too = {c for c, own in numbers.items() if c and sum(own) * 2 > len(own)}, False
        for own, row in zip(columns, rows):
            is_head = bool(row) and all(c[3] for c in row)
            if in_head and not is_head:
                body, in_head = f"<thead>{body}</thead>" if body else "", False
                body += "<tbody>"
            cells = ""
            for c, (text, down, across, head) in zip(own, row):
                tag = "th" if head else "td"
                way = ' class="num"' if c in numeric and across == 1 and (heads_too or not head) else ""
                if self.is_official and not is_head and across == 1 and c < width - 1 and self.is_led(c, text, c in numeric):
                    text = f'<div class="lead">{text}</div>'
                cells += f"<{tag}{way}" + (f" rowspan={down}" if down > 1 else "") + (f" colspan={across}" if across > 1 else "") + f">{text}</{tag}>"
            body += f"<tr>{cells}</tr>"
        out = f'<table class="{full}">{body}{"" if in_head else "</tbody>"}</table>'
        caption = self.caption("table", title) if title or self.chance(0.5) else ""
        out = caption + out if self.caption_first else out + caption
        out += "".join(f'<p class="small line" lang="x-note">{note}</p>' for note in notes[:4])
        needs_room = width > {1: 99, 2: 4, 3: 2}[self.columns]
        if self.columns > 1 and (needs_room or self.chance(0.1)):
            return f'<div class="wide">{out}</div>'
        return f'<div style="break-inside: {r.choice(("avoid", "auto"))}">{out}</div>'

    def is_led(self, column: int, text: str, is_number: bool) -> bool:
        """Whether dots fill the rest of a cell."""
        if not text:
            return self.leads != "first"
        return column == 0 or not is_number and self.leads != "first" or self.leads == "all"

    def official_table(self) -> str:
        """Numbers by years or items, accounts with sums, or a table of labels and texts."""
        r, t, esc = self.r, self.text, html.escape
        way = self.pick(years=30, items=30, accounts=25, texts=15)
        count, columns = r.randint(3, 16), r.randint(1, 3 if self.columns > 1 else 5)
        size, sign = 10 ** r.randint(1, 7), r.choice(("$", "$", "", "€", ""))
        number = lambda k: f"{sign if k == 0 else ''}{r.uniform(0.05, 1) * size:,.{0 if size > 999 else r.choice((0, 1, 2))}f}" if self.chance(0.95) else ""  # noqa: E731
        first = r.randint(1960, 2030)
        labels = {
            "years": lambda i: str(first + i),
            "items": lambda i: esc(t.prose(r.randint(5, 45))),
            "accounts": lambda i: esc(r.choice(ACCOUNTS)),
            "texts": lambda i: (f"{i // 3 + 1}{'abc'[i % 3]}. " if self.leads != "first" else "") + esc(t.prose(r.randint(8, 40))),
        }[way]
        head = [esc({"years": r.choice(("Year", "Fiscal year", "Calendar year")), "accounts": ""}.get(way, t.short()[:24]))]
        rows = []
        if way == "texts":
            head += [esc(t.short()[:18]), r.choice(("Source", "Remarks", "Description"))]
            rows = [[labels(i), number(0), esc(t.prose(r.randint(20, 160)))] for i in range(count)]
        else:
            of_years = way == "accounts" and self.chance(0.7)
            head += [str(first + k) if of_years else esc(t.prose(r.randint(6, 24))) for k in range(columns)]
            rows = [[labels(i)] + [number(i) for _ in range(columns)] for i in range(count)]
        cells = [[(c, 1, 1, True) for c in head]] if self.chance(0.93) else []
        cells += [[(c, 1, 1, False) for c in row] for row in rows]
        if way != "texts" and self.chance(0.6):
            for name in r.sample(("Total", "Average", "Annualized", "Net total"), r.choice((1, 1, 2))):
                cells.append([(f'<span class="deep">{name}</span>', 1, 1, False)] + [(f'<span class="total">{number(0)}</span>', 1, 1, False) for _ in range(columns)])
        notes = [esc(t.prose(r.randint(30, 220))) for _ in range(r.choice((0, 0, 1, 2)))]
        return self.table(esc(t.prose(r.randint(20, 70))) if self.chance(0.85) else "", cells, notes)

    def figure(self, title: str) -> str:
        """A chart with labels, or a grey picture."""
        r = self.r
        w, h = r.randint(180, 420), r.randint(90, 240)
        words = [self.text.short()[:14] for _ in range(12)]
        shapes = f'<rect x="30" y="8" width="{w - 40}" height="{h - 34}" fill="{r.choice(("none", "#eee", "#bcd", "#999"))}" stroke="#333"/>'
        if self.chance(0.7):
            for i in range(count := r.randint(3, 7)):
                x, tall = 36 + i * (w - 50) / count, r.uniform(0.1, 0.9) * (h - 40)
                shapes += f'<rect x="{x:.0f}" y="{h - 26 - tall:.0f}" width="{(w - 60) / count * 0.6:.0f}" height="{tall:.0f}" fill="{r.choice(("#357", "#a42", "#777"))}"/>'
                shapes += f'<text x="{x:.0f}" y="{h - 13}" font-size="8">{html.escape(words[i][:8])}</text>'
            shapes += "".join(f'<text x="8" y="{12 + i * (h - 40) / 4:.0f}" font-size="8">{40 - i * 10}</text>' for i in range(5))
        picture = f'<svg width="{w}" height="{h}">{shapes}</svg>'
        return f'<figure>{picture}{self.caption("figure", title) if title else ""}</figure>'

    def made_table(self) -> str:
        """A parts list, a data sheet, an invoice or the like."""
        r, t = self.r, self.text
        esc = html.escape
        count = r.randint(3, 16)
        number = lambda a, b: f"{r.uniform(a, b):,.{r.choice((0, 1, 2))}f}"  # noqa: E731
        way = self.pick(parts=30, sheet=30, invoice=20, matrix=20)
        if way == "parts":
            head = ["Item", "Qty", "Description", "Material", "Part No."]
            rows = [[str(i + 1), str(r.randint(1, 24)), esc(r.choice(PARTS)), esc(r.choice(MATERIALS)), esc(t.tag())] for i in range(count)]
        elif way == "sheet":
            head = ["Parameter", "Unit", "Value"] + (["Remarks"] if self.chance(0.4) else [])
            rows = [[esc(r.choice(FIELDS)), esc(r.choice(UNITS)), number(0, 900)] + ([esc(t.prose(r.randint(10, 90)))] if len(head) > 3 else []) for _ in range(count)]
        elif way == "invoice":
            head = ["No.", "Description", "Quantity", "Unit price", "Amount"]
            rows = [[str(i + 1), esc(t.prose(r.randint(12, 70))), str(r.randint(1, 40)), number(1, 900), number(10, 9000)] for i in range(count)]
            rows.append(["", "<b>Total</b>", "", "", f"<b>{number(500, 90000)}</b>"])
        else:
            columns = r.randint(2, 6)
            head = [""] + [esc(t.short()[:16]) for _ in range(columns)]
            rows = [[esc(t.prose(r.randint(6, 40)))] + [r.choice((number(0, 100), "–", "Yes", "No", "n/a", number(0, 1))) for _ in range(columns)] for _ in range(count)]
        has_head = self.chance(0.88)
        cells = [[(c, 1, 1, True) for c in head]] if has_head else []
        for row in rows:
            cells.append([(c, 1, 1, False) for c in row])
        return self.table(esc(t.prose(r.randint(20, 80))) if self.chance(0.6) else "", cells)

    def fields(self) -> str:
        """Lines that each stand alone, as in an address or a form."""
        r, t = self.r, self.text
        ways = (t.person, t.date, t.web, t.tag, lambda: t.prose(r.randint(8, 40)), lambda: f"{r.choice(FIELDS)}: {t.quantity()}", lambda: f"{r.choice(FIELDS)}: {t.short()}")
        return "".join(f'<p class="line">{html.escape(r.choice(ways)())}</p>' for _ in range(r.randint(2, 7))) + "<p></p>"

    def contents(self) -> str:
        r, out, page = self.r, "", 1
        dots = r.choice((".", ".", " .", ""))
        titles = [b[2] for b in self.blocks if b[0] == "heading"] or [self.text.prose(20) for _ in range(8)]
        for i, title in enumerate(titles[: r.randint(8, 30)]):
            page += r.randint(0, 6)
            number = f"{i // 4 + 1}.{i % 4}" if self.numbering == "dots" else ""
            indent = 1.5 * (i % 4 > 0) if self.numbering == "dots" else 0
            out += f'<div role="group" class="entry" lang="x-contents" style="padding-left: {indent}em"><span>{number} {title}</span><span class="dots">{dots * 200}</span><span>{page}</span></div>'
        return f"<h2>{r.choice(('Contents', 'Table of Contents', 'CONTENTS'))}</h2>{out}"

    def front(self) -> str:
        r, t = self.r, self.text
        titles = [b[2] for b in self.blocks if b[0] == "heading" and len(b[2]) > 20] or [t.prose(50)]
        out = f'<h1 style="{self.title}">{r.choice(titles)}</h1>'
        if self.kind == "letter":
            return self.fields() + self.fields() + (out if self.chance(0.3) else "") + f'<p class="line">Dear {html.escape(t.person())},</p><p></p>'
        if self.kind == "paper":
            out += f'<p class="line">{html.escape(", ".join(t.person() for _ in range(r.randint(1, 7))))}</p>'
            out += "".join(f'<p class="line small">{html.escape(t.prose(60))}</p>' for _ in range(r.randint(0, 3)))
        elif self.chance(0.5):
            out += self.fields()
        return f'<div class="{"wide" if self.chance(0.7) else ""}">{out}</div>'

    def pieces(self, text: str) -> list[str]:
        """A paragraph as it is, or in shorter ones."""
        if "<" in text or len(text) < 300 or not self.chance(0.4 if self.columns < 3 else 0.6):
            return [text]
        ends = [i + 1 for i in range(80, len(text) - 80) if text[i - 1] == "." and text[i] == " " and text[i + 1].isupper()]
        cuts = [0, *sorted(self.r.sample(ends, min(len(ends), self.r.randint(1, 3)))), len(text)]
        return [text[a:b].strip() for a, b in zip(cuts, cuts[1:])]

    def body(self) -> str:
        r, out, words = self.r, [], 0
        most = r.randint(900, 2600)
        starts = [i for i, b in enumerate(self.blocks) if b[0] == "heading" and i < 0.6 * len(self.blocks)] or [0]
        at = r.choice(starts)
        lead = ""
        notes = []
        while words < most and at < len(self.blocks):
            kind, *rest = self.blocks[at]
            at += 1
            words += sum(len(str(part).split()) for part in rest)
            if kind == "heading":
                level, text = rest
                if len(text) > 160:
                    continue
                if self.runs_in and level >= 2:
                    lead = f"<{(tag := r.choice(('b', 'i', 'b')))}>{text}{r.choice(('.', ':', '.—'))}</{tag}> "
                else:
                    out.append(self.heading(level, text))
            elif kind == "text":
                for text in self.pieces(rest[0]):
                    if self.chance(0.04):
                        notes.append(self.text.reference() if self.chance(0.5) else self.text.prose(r.randint(30, 200)))
                        text += f"<sup>{len(notes)}</sup>"
                    out.append(self.paragraph(text, lead))
                    lead = ""
            elif kind == "list" and rest[0]:
                out.append(self.list_of(rest[0]))
            elif kind == "table":
                title, rows, foot = rest
                if len(rows) < 60 and 2 <= max(sum(c[2] for c in row) for row in rows) <= 12:
                    out.append(self.table(title, rows, foot))
            elif kind == "figure" and self.chance(0.6):
                out.append(self.figure(rest[0]))
            elif kind == "formula":
                out.append(f'<p class="formula" lang="x-formula">{html.escape(rest[0])}</p>')
            elif kind == "ref":
                refs = [rest[0]]
                while at < len(self.blocks) and self.blocks[at][0] == "ref":
                    refs.append(self.blocks[at][1])
                    at += 1
                refs = refs[: r.randint(5, 40)]
                words += sum(len(ref.split()) for ref in refs)
                style = r.choice(("decimal", "none", "decimal"))
                out.append(f'<ol class="small" style="list-style-type: {style}">' + "".join(f"<li>{ref}</li>" for ref in refs) + "</ol>")
            if self.chance(0.05 if self.kind != "report" else 0.09):
                out.append(self.made_table())
                words += 60
            if self.is_official and self.chance(0.16):
                out.append(self.official_table())
                words += 60
            if self.chance(0.03):
                inner = self.paragraph(self.text.paragraph()[:500])
                out.append(f'<div class="box">{self.heading(4, self.text.short()) if self.chance(0.5) else ""}{inner}</div>')
            if self.chance(0.04 if self.kind != "letter" else 0.1):
                out.append(self.fields())
        if notes:
            out.append('<div class="notes">' + "".join(f'<p lang="x-note"><sup>{i + 1}</sup> {html.escape(n)}</p>' for i, n in enumerate(notes)) + "</div>")
        return "".join(out)

    def law(self) -> str:
        """Sections of a law or a contract, with paragraphs like (a), (1), (A) and (i) in each other."""
        r = self.r
        texts = [re.sub("<[^>]+>", "", b[1]) for b in self.blocks if b[0] == "text"]
        sentences = [s for text in texts for s in re.split(r"(?<=[.;]) (?=[A-Z])", text) if 20 < len(s) < 500] or [self.text.prose(90)]
        titles = [b[2] for b in self.blocks if b[0] == "heading" and len(b[2]) < 90] or [self.text.prose(30)]
        step, first = r.choice((0, r.uniform(0.8, 2.6))), r.choice((0, r.uniform(1, 2.5), r.uniform(1, 2.5), -r.uniform(1.5, 2.2)))
        lead, gap = r.choice((1.15, 1.3, r.uniform(1.6, 2.3))), r.choice((0, 0, r.uniform(0.2, 0.9)))
        marks = r.choice((("(a)", "(1)", "(A)", "(i)"), ("(a)", "(i)", "(A)", "(1)"), ("1.", "(a)", "(i)", "(A)"), ("(1)", "(a)", "(i)", "(A)")))
        roman = ("i", "ii", "iii", "iv", "v", "vi", "vii", "viii")
        look = r.choice(("font-variant: small-caps", "font-style: italic", "font-weight: 700", ""))
        end = r.choice((".—", ". ", ".—", ": "))
        out, words = [], 0

        def paragraph(text: str, level: int, mark: str = ""):
            nonlocal words
            words += len(text.split())
            title = ""
            if mark and level < 2 and self.chance(0.4):
                title = f'<span style="{look}">{r.choice(titles)}{end}</span>'
            left = step * level + max(0, -first)
            style = f"margin: 0 0 {gap:.2f}em {left:.2f}em; text-indent: {first:.2f}em; line-height: {lead:.2f}"
            out.append(f'<p style="{style}">{mark} {title}{text}</p>')

        def part(level: int):
            count = r.randint(2, 5)
            for k in range(count):
                sign = roman[k] if "i" in marks[level] else marks[level].strip("().")
                sign = sign if "i" in marks[level] else str(k + 1) if sign == "1" else chr(ord(sign) + k)
                text = r.choice(sentences)
                if level and self.chance(0.7):
                    text = text[0].lower() + text[1:].rstrip(".;")[: r.choice((40, 90, 200, 400))].rsplit(" ", 1)[0]
                    text += "." if k == count - 1 else r.choice((";", ";", "; and", "; or")) if k == count - 2 else ";"
                goes_on = level < 3 and self.chance((0.4, 0.3, 0.2)[level])
                if goes_on:
                    text = text.rstrip(".;") + r.choice(("—", ":", ", if—", " the following:"))
                paragraph(text, level, re.sub("[1aAi]", sign, marks[level]))
                if goes_on:
                    part(level + 1)

        most = r.randint(500, 1500)
        while words < most:
            out.append(self.heading(r.choice((1, 1, 2)), r.choice(titles)))
            for _ in range(r.randint(0, 2)):
                paragraph(" ".join(r.sample(sentences, min(len(sentences), r.randint(1, 4)))), 0)
            part(0)
        return "".join(out)

    def document(self) -> str:
        style = self.style()
        body = self.law() if self.kind == "law" else self.body()
        body = (self.front() if self.chance(0.7) else "") + (self.contents() if self.chance(0.12) else "") + body
        script = f"<script>window.lead = () => {{const DOT = '{self.dot}';{LEAD}}}</script>" if self.is_official else ""
        return f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Made</title><style>{style}</style><body><div class="main">{body}</div>{script}</body></html>'

    def edges(self) -> tuple[str, str]:
        """What stands above and below each page."""
        r = self.r
        texts = [html.escape(self.text.short()), '<span class="pageNumber"></span>', html.escape(self.text.date()), ""]
        sides = [f'<div style="font: {self.size * 0.9:.1f}pt serif; width: 100%; margin: 0 14mm; display: flex; justify-content: {r.choice(("space-between", "center"))}">' for _ in range(2)]
        chosen = [r.sample(texts, r.randint(1, 3)) if self.chance(0.7) else [""] for _ in range(2)]
        top, bottom = (side + "".join(f"<span>{text}</span>" for text in some) + "</div>" for side, some in zip(sides, chosen))
        return top, bottom


def families() -> dict[str, list[str]]:
    """The fonts for text that have a bold and an italic one, by their category."""
    out: dict[str, list[str]] = {}
    rows = [row.split("\t") for row in LIST.read_text().splitlines()[1:]]
    files = {row[0] for row in rows if row[3] == "train"}
    for file, _, category, *_ in rows:
        name = file.removesuffix("-400.ttf")
        if file.endswith("-400.ttf") and {f"{name}-700.ttf", f"{name}-400i.ttf"} <= files:
            out.setdefault(category, []).append(name)
    return out


def main():
    import json

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("count", type=int)
    p.add_argument("--first", type=int, default=0, help="the number of the first document")
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    rows = [row.split("\t") for row in (SOURCES / "pdfs_2026.tsv").read_text().splitlines()[1:]]
    papers = [row[0].removeprefix("pmc-") for row in rows if row[1] == "pmc" and (a.data / "xml" / f"{row[0][4:]}.xml").exists()]
    fonts = families()
    print({k: len(v) for k, v in fonts.items()}, "families,", len(papers), "papers")
    text = Text("train", random.Random(1))
    known: dict[str, list] = {}
    with tempfile.TemporaryDirectory() as folder:
        jobs = []
        for n in range(a.first, a.count):
            paper = papers[n * 7919 % len(papers)]
            out = a.data / "pdfs" / f"made-{paper}-{n}.pdf"
            if out.exists():
                continue
            if paper not in known:
                known[paper] = blocks_of(a.data / "xml" / f"{paper}.xml")
            text.rng = random.Random(n)
            maker = Maker(n, known[paper], fonts, text)
            page = Path(folder) / f"{n}.html"
            page.write_text(maker.document())
            header, footer = maker.edges()
            jobs.append({"html": str(page), "pdf": str(out), "header": header, "footer": footer, "pages": "1-5"})
        for k in range(a.jobs):
            (Path(folder) / f"{k}.jobs").write_text("\n".join(map(json.dumps, jobs[k :: a.jobs])))
        (Path(folder) / "print.js").write_text(PRINT)

        def run(k):
            if jobs[k :: a.jobs]:
                subprocess.run(["node", f"{folder}/print.js", f"{folder}/{k}.jobs", "2"], check=True)

        with ThreadPoolExecutor(a.jobs) as pool:
            list(pool.map(run, range(a.jobs)))
    print(len(list((a.data / "pdfs").glob("made-*.pdf"))), "made documents")


if __name__ == "__main__":
    main()
