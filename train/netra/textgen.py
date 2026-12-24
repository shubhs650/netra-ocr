# SPDX-License-Identifier: Apache-2.0
"""Makes the text of lines: from books, rules and papers, and made-up technical text."""

import random
import re

from .charset import ENGLISH, to_charset
from .paths import DATA

UNITS = (
    "mm cm m km in ft µm nm kg g mg t lb lbs oz N kN MN Nm kNm Pa kPa MPa GPa bar mbar psi psig psia "
    "°C °F K W kW MW HP hp V kV mV A mA Hz kHz MHz GHz Ω kΩ MΩ F µF pF s ms min h hr rpm r/min m/s "
    "m³/h m³ m² mm² cm² cm³ kg/m³ kg/h l L ml mL l/s L/min gpm cfm dB dB(A) % ppm mol J kJ MJ kWh "
    "W/mK W/m²K kJ/kg cP mPa·s deg rad lm lx kVA MVA VA Vac Vdc V/Hz ft² ft³ in² in³ ft-lb BTU/h"
).split()
TAGS = (
    "P PU PMP V VLV FV HV XV PSV PRV LCV TCV PCV FCV MOV SDV BDV TK T E HE HX EX C K R D FT PT TT LT "
    "FIT PIT TIT LIT PI TI FI LI PDT PSH PSL TSH LSHH LSLL FIC TIC PIC LIC M MCC MTR FAN AHU PLC JB "
    "CB TR SW GEN ENG PV HMI RTD TE ZS HS BRG SHT DWG REV SK ISO GA PID BOM"
).split()
MATERIALS = (
    "ASTM A36|ASTM A106 Gr. B|ASTM A193 B7|ASTM A105N|AISI 304|AISI 316L|SS316|SS 304L|EN 10025 S355JR|"
    "S275JR|IS 2062 E250|42CrMo4|C45|EN8|EN-GJL-250|ASTM A216 WCB|Al 6061-T6|CuZn39Pb3|PTFE|EPDM|NBR|"
    "Viton|HDPE|PVC|GRP|1.4401|1.4571|DIN 933|ISO 4014|ISO 4762|ASME B16.5|ASME B16.9|API 610|API 5L X52|"
    "ISO 2768-mK|ISO 286-2|DIN 2501 PN16|ANSI 150#|Class 300 RF|IP55|IP 65|IEC 60034-1|NEMA 4X"
).split("|")
PARTS = (
    "Bolt|Hex bolt|Nut|Washer|Spring washer|Gasket|Flange|Blind flange|Shaft|Shaft sleeve|Impeller|Casing|"
    "Bearing|Ball bearing|Bearing housing|O-ring|Mechanical seal|Coupling|Key|Pin|Dowel pin|Stud|Pipe|Elbow 90°|"
    "Reducer|Tee|Gate valve|Globe valve|Check valve|Ball valve|Strainer|Motor|Gearbox|Pump|Fan|Base plate|"
    "Support|Bracket|Plate|Cover|Housing|Spacer|Bush|Sprocket|Chain|V-belt|Pulley|Cable tray|Junction box|"
    "Pressure gauge|Thermowell|Nozzle|Shell|Tube sheet|Baffle|Tie rod|Lifting lug|Name plate|Hose|Clamp|Weld"
).split("|")
FIELDS = (
    "Design pressure|Design temperature|Operating pressure|Flow rate|Head|Speed|Power|Efficiency|Weight|"
    "Material|Capacity|Diameter|Length|Width|Height|Thickness|Tolerance|Surface finish|Hardness|Test pressure|"
    "Voltage|Current|Frequency|Density|Viscosity|Serial No.|Part No.|Drawing No.|Rev.|Date|Scale|Checked by|"
    "Approved by|Drawn by|Client|Project|Location|Item|Qty|Order No.|Invoice No.|Total|Subtotal|Tax|Page|"
    "Reference|Status|Type|Model|Manufacturer|Name|Address|Phone|Fax|E-mail|Account|Amount|Balance|Remarks"
).split("|")
MONTHS = "January February March April May June July August September October November December".split()
FIRST = "James Mary Robert Anna John Priya David Elena Wei Fatima Omar Sofia Luis Ingrid Björn Zoë René José Chloë Jürgen Søren Marek Ana Raj Mei Amélie".split()
LAST = "Smith Müller Garcia Patel Chen Johansson O’Brien McDonald Nguyen Kowalski Rossi Dubois Hansen Łukasik Novák Peña Fernández Øster Schäfer Lefèvre Kim Singh Brown Taylor Šimić Čapek Weiß Côté Åberg".split()
SITES = "example acme-pumps northfield techdocs ieee openlibrary city-council riverside data metalworks".split()
FRACTIONS = "½ ¼ ¾ ⅛ ⅜ ⅝ ⅞".split()
SIGNS = "°±×÷≤≥≠≈∞√µ∆∑∫∂→←↑↓‰§¶†‡©®™•·′″«»„…–—£€¥¢½¼¾⅛⅜⅝⅞²³¹⁰⁴⁵⁶⁷⁸⁹⁺⁻ⁿ₀₁₂₃₄₅₆₇₈₉■□✓♂♀"
RAISED = str.maketrans("0123456789+-n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ")
LOWERED = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
GREEK = [c for c in ENGLISH if "α" <= c <= "ω" or "Γ" <= c <= "Ω"]
ACCENTED = [c for c in ENGLISH if "À" <= c <= "ž"]
ACCENTS = {"a": "àâäáãåæ", "e": "éèêëéé", "i": "îïíì", "o": "ôöóòõøœ", "u": "ûüùú", "c": "ç", "n": "ñ", "s": "šß",
           "y": "ýÿ", "z": "ž", "A": "ÀÂÄÁÅÆ", "E": "ÉÈÊË", "O": "ÔÖÓØŒ", "U": "ÜÛÚ", "C": "ÇČ"}
ASCII = [chr(c) for c in range(33, 127)]

# How often each source is used, by its name in DATA/text.
SOURCES = {"general": 17, "nature": 15, "articles": 20, "technical": 15, "science": 13, "rules": 9, "reference": 6, "languages": 5}


class Text:
    """Lines of text for one split. Each has the characters of the set only."""

    known = frozenset(ENGLISH)
    keep = ""  # variants of characters that stay as they are
    accented = ACCENTED

    def __init__(self, split: str, rng: random.Random, sources: dict[str, int] = SOURCES):
        self.rng = rng
        self.sources = sources
        self.paragraphs = {}
        for kind in sources:
            lines = (DATA / "text" / f"{split}-{kind}.txt").read_text().splitlines()
            self.paragraphs[kind] = lines

    def to_charset(self, text: str) -> str:
        return to_charset(text, self.keep)

    def letters_of(self, text: str) -> str:
        """The letters that have to come from the line's own font. In English, single ones may be taken
        from another, as word processors do."""
        return ""

    def upper(self, text: str) -> str:
        return text.upper()

    def paragraph(self) -> str:
        """A paragraph, in one of its printed forms."""
        kind = self.rng.choices(list(self.sources), self.sources.values())[0]
        p = self.rng.choice(self.paragraphs[kind])
        p = to_charset(p)
        r = self.rng
        # Books on the web have typewriter quotes, and printed ones have not.
        if r.random() < 0.6:
            p = re.sub(r'(^|[\s(\[—-])"', r"\1“", p).replace('"', "”")
            p = re.sub(r"(^|[\s(\[—“-])'", r"\1‘", p).replace("'", "’")
        elif r.random() < 0.7:
            for a, b in (("“", '"'), ("”", '"'), ("‘", "'"), ("’", "'")):
                p = p.replace(a, b)
        if r.random() < 0.15:
            p = p.replace("—", " – ")
        elif r.random() < 0.1:
            p = p.replace("—", "-")
        return " ".join("".join(c for c in p if c in self.known).split())

    def prose(self, length: int) -> str:
        """Words from the middle of a paragraph, about `length` characters."""
        words = self.paragraph().split()
        start = self.rng.randrange(len(words)) if words else 0
        if self.rng.random() < 0.15:
            start = 0
        out, n = [], 0
        for w in words[start:]:
            if n and n + len(w) > length:
                break
            out.append(w)
            n += len(w) + 1
        # A line may end in the middle of a word.
        if out and self.rng.random() < 0.04:  # a note's number or mark
            i = self.rng.randrange(len(out))
            out[i] += self.rng.choice((str(self.rng.randint(1, 9)), str(self.rng.randint(10, 99)))).translate(RAISED) if self.rng.random() < 0.8 else self.rng.choice("*†‡")
        if out and self.rng.random() < 0.04:  # words of other languages
            i = self.rng.randrange(len(out))
            out[i] = "".join(self.rng.choice(ACCENTS[c]) if c in ACCENTS and self.rng.random() < 0.4 else c for c in out[i])
        if out and len(out[-1]) > 6 and out[-1].isalpha() and self.rng.random() < 0.12:
            out[-1] = out[-1][: self.rng.randrange(2, len(out[-1]) - 2)] + "-"
        return " ".join(out)

    # Pieces of technical text.

    def number(self) -> str:
        r = self.rng
        kind = r.randrange(10)
        if kind < 3:
            return str(r.randrange(10 ** r.randint(1, 4)))
        if kind < 6:
            return f"{r.random() * 10 ** r.randint(0, 4):.{r.randint(1, 3)}f}"
        if kind == 6:
            return f"{r.randrange(1000, 10**r.randint(4, 8)):,}"
        if kind == 7:
            return f"{r.random() * 10 ** r.randint(1, 3):.1f}".replace(".", ",")
        if kind == 8:
            whole = str(r.randrange(1, 40)) if r.random() < 0.7 else ""
            return whole + r.choice(FRACTIONS)
        power = str(r.choice([-9, -6, -5, -4, -3, -2, 2, 3, 4, 5, 6, 8, 10, 12])).translate(RAISED)
        return f"{r.randint(1, 9)}.{r.randrange(100)} × 10{power}"

    def quantity(self) -> str:
        r = self.rng
        unit = r.choice(UNITS)
        gap = "" if unit in ("%", "°C", "°F") and r.random() < 0.7 or r.random() < 0.2 else " "
        q = self.number() + gap + unit
        x = r.random()
        if x < 0.12:
            q = f"{self.number()} ± {self.number()}{gap}{unit}"
        elif x < 0.2:
            q = r.choice(["≤ ", "≥ ", "< ", "> ", "~", "≈ ", "-", "+", "±"]) + q
        elif x < 0.27:
            q = f"{self.number()}{r.choice(['–', '-', ' to ', ' … '])}{q}"
        return q

    def dimension(self) -> str:
        r = self.rng
        n = lambda: r.choice([str(r.randrange(2, 2000)), f"{r.random() * 200:.{r.randint(1, 3)}f}"])
        return r.choice([
            lambda: f"Ø{n()} {r.choice('HhgfkpEJ')}{r.randint(5, 11)}",
            lambda: f"Ø {n()} ±{r.random():.2f}",
            lambda: f"{n()} × {n()} × {n()}",
            lambda: f"{n()}x{n()}x{n()} mm",
            lambda: f"M{r.choice([3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 30, 36])}x{r.choice([1.25, 1.5, 2, 20, 35, 60, 100])}",
            lambda: f"R{n()}",
            lambda: f"{r.randint(1, 12)}{r.choice(['', ' '])}{r.choice(FRACTIONS)}\"",
            lambda: f"{r.randint(1, 99)}′-{r.randint(0, 11)}″",
            lambda: f"{r.randint(0, 359)}° {r.randint(0, 59)}′ {r.randint(0, 59)}″",
            lambda: f"{r.randint(2, 24)}× Ø{n()} THRU",
            lambda: f"DN{r.choice([15, 25, 40, 50, 80, 100, 150, 200, 300])} PN{r.choice([6, 10, 16, 25, 40])}",
            lambda: f"Ra {r.choice(['0.8', '1.6', '3.2', '6.3', '12.5'])} µm",
            lambda: f"{n()} +{r.random():.3f}/-{r.random():.3f}",
            lambda: f"{r.choice(['1:', 'SCALE 1:'])}{r.choice([1, 2, 5, 10, 20, 50, 100, 200])}",
        ])()

    def tag(self) -> str:
        r = self.rng
        code, n = r.choice(TAGS), r.randrange(1, 10 ** r.randint(2, 5))
        return r.choice([
            lambda: f"{code}-{n:03d}", lambda: f"{code}-{n}{r.choice('ABCD')}",
            lambda: f"{r.randint(1, 99):02d}-{code}-{n:04d}", lambda: f"{code}{n}",
            lambda: f"{code}-{n}A/B", lambda: f"{n}-{code}-{r.randint(1, 999):03d}-{r.choice('ABCX')}{r.randint(1, 9)}",
            lambda: f"{r.randint(1, 24)}\"-{code}-{n}-{r.choice(['A1A', 'B2C', 'C3S', '150#'])}",
            lambda: "".join(r.choice("ABCDEFGHJKLMNPRSTUVWXYZ0123456789") for _ in range(r.randint(5, 12))),
        ])()

    def date(self) -> str:
        r = self.rng
        d, m, y = r.randint(1, 28), r.randint(1, 12), r.randint(1750, 2030)
        month = MONTHS[m - 1]
        return r.choice([
            f"{d:02d}/{m:02d}/{y}", f"{y}-{m:02d}-{d:02d}", f"{d}.{m}.{y}", f"{month} {d}, {y}",
            f"{d} {month} {y}", f"{d}-{month[:3]}-{y % 100:02d}", f"{month[:3]}. {d}, {y}", f"{m}/{d}/{y % 100:02d}",
            f"{r.randint(0, 23):02d}:{r.randint(0, 59):02d}", f"{r.randint(1, 12)}:{r.randint(0, 59):02d} {r.choice(['AM', 'PM', 'a.m.', 'p.m.'])}",
        ])

    def person(self) -> str:
        r = self.rng
        first, last = r.choice(FIRST), r.choice(LAST)
        return r.choice([f"{first} {last}", f"{first[0]}. {last}", f"{last}, {first[0]}.", f"{last}, {first}", f"{first} {r.choice('ABCDEFGHJKLMNPRSTW')}. {last}"])

    def web(self) -> str:
        r = self.rng
        site = r.choice(SITES) + r.choice([".com", ".org", ".net", ".edu", ".co.uk", ".gov"])
        path = "/".join(r.choice(["docs", "index.html", "v2", "a?id=7", "pump_data", "~user", "2026", "file#top", "x&y=1"]) for _ in range(r.randint(1, 3)))
        return r.choice([f"www.{site}", f"https://{site}/{path}", f"{r.choice(FIRST).lower()}.{r.choice(LAST).lower()}@{site}", f"http://www.{site}/{path}", f"doi:10.{r.randrange(1000, 9999)}/{r.choice(SITES)}.{r.randrange(10**6)}"])

    def money(self) -> str:
        r = self.rng
        return r.choice("$£€¥$$") + r.choice(["", " "]) + f"{r.randrange(10 ** r.randint(1, 7)):,}" + r.choice(["", f".{r.randrange(100):02d}", ".00"])

    def leaders(self) -> str:
        """The dots of a table of contents, which often touch the words before them."""
        r = self.rng
        space = r.choice(("", " "))
        return space + r.choice((".", ".", ". ", ". ", "·", "…")) * r.randint(3, 40) + r.choice(("", " "))

    def science(self) -> str:
        """Words with raised, lowered or Greek letters inside, and with I, l and 1 side by side."""
        r = self.rng
        n = lambda least, most: str(r.randint(least, most))
        ion = lambda: r.choice(("⁺", "⁻", "²⁺", "³⁺", "²⁻"))
        isotope = lambda: r.choice(("¹³C", "¹⁴C", "¹⁵N", "¹⁸O", "¹⁶O", "³H", "³²P", "³⁹Ar", "⁴⁰Ar", "⁸⁷Sr", "⁸⁶Sr", "²³⁸U", "²³⁵U", "¹³⁷Cs", "⁶⁰Co", "¹⁸F"))
        return r.choice([
            lambda: f"CD{n(1, 99)}{r.choice(('⁺', '⁻', ''))}", lambda: f"IL-{n(1, 38)}{r.choice(('', 'α', 'β', 'ra', 'R'))}",
            lambda: r.choice(("TNF-α", "NF-κB", "IFN-γ", "TGF-β1", "β-actin", "α-helix", "γδ T", "PPARγ", "αβ", "λ-DNA", "σ₁", "ε₀", "µ₀")),
            lambda: r.choice(("HbA1c", "HbA₁c", "FEV₁", "VO₂max", "SpO₂", "PM₂.₅", "PM₁₀", "log₁₀", "log₂", "H₂O₂", "TiO₂", "Al³⁺")),
            lambda: f"{isotope()}/{isotope()}", isotope, lambda: r.choice(("Ca", "Mg", "K", "Na", "Fe", "Zn", "Cl", "Li")) + ion(),
            lambda: f"{n(80, 99)}% CI", lambda: f"(95% CI: {n(0, 9)}.{n(0, 9)}{n(0, 9)}–{n(10, 19)}.{n(0, 9)})", lambda: f"I² = {n(0, 99)}%",
            lambda: r.choice(("GSTP1", "IIIa", "Type II", "Type I", "Class III", "Illinois", "Iowa", "R.I.", "Ill.", "II", "III", "VIII", "AI", "IEEE",
                              "ILO", "IgG1", "ICl", "AlCl₃", "Il-1", "l/l", "mmol/l", "ml", "MNI", "ID", "Inc.", "Intl.", "I–III", "l. 11", "lli")),
            lambda: f"{self.prose(r.randint(4, 20))}{n(1, 99).translate(RAISED)}",
            lambda: ", ".join(f"{self.person()}{n(1, 9).translate(RAISED)}{r.choice(('', '', '*', ',' + n(1, 9).translate(RAISED)))}" for _ in range(r.randint(1, 4))),
            lambda: f"{n(1, 9)}.{n(0, 99)} × 10{r.choice(('⁻', ''))}{n(1, 12).translate(RAISED)}",
            lambda: f"{r.choice(('m', 's', 'kg', 'mol', 'cm', 'K', 'L', 'W'))} {r.choice(('m', 's', 'kg', 'mol', 'cm', 'K', 'h'))}⁻{n(1, 3).translate(RAISED)}",
        ])()

    def reference(self) -> str:
        r = self.rng
        a, b = r.randint(1, 400), r.randint(1, 30)
        word = self.prose(r.randint(8, 30))
        return r.choice([
            f"[{b}] {self.person()}, {word}, vol. {b}, no. {r.randint(1, 12)}, pp. {a}–{a + b}, {r.randint(1890, 2026)}.",
            f"Fig. {b}.{r.randint(1, 9)} {word}", f"Table {b}: {word}", f"({r.randint(1, 40)}) {word}",
            f"{b}.{r.randint(1, 12)}.{r.randint(1, 9)} {word.title()}", f"§ {a}.{b}({r.choice('abcdef')})({r.randint(1, 9)})",
            f"{word}{str(b).translate(RAISED)}", f"• {word}", f"{r.choice('abcdefgh')}) {word}", f"– {word}",
            f"{r.choice(['i', 'ii', 'iii', 'iv', 'v', 'vi', 'vii', 'viii', 'ix', 'x', 'xi', 'xii'])}. {word}",
            f"{word}{self.leaders()}{a}", f"{word}{self.leaders()}", f"{self.tag()}{self.leaders()}{a}", f"* {word}", f"† {word}", f"✓ {word}", f"□ {word}", f"■ {word}",
            f"{word} & {self.person()} (eds.)", f"{a} {word.upper()}", f"Pl. {b}, figs. {r.randint(1, 5)}-{r.randint(6, 9)}, {r.choice('♂♀')}",
        ])

    def formula(self) -> str:
        r = self.rng
        v = lambda: r.choice([r.choice("abcdefghkmnpqrstuvwxyzABCDEFGHKLMNPQRSTUVW"), r.choice(GREEK)])
        s = lambda: v() + r.choice(["", "", str(r.randint(0, 9)).translate(LOWERED), str(r.randint(2, 4)).translate(RAISED)])
        chemical = lambda: r.choice(["H₂O", "CO₂", "SO₂", "NOₓ".replace("ₓ", "₂"), "H₂SO₄", "Fe₂O₃", "CaCO₃", "NH₄⁺", "SO₄²⁻", "Na⁺", "Ca²⁺", "CH₄", "O₂", "Al₂O₃"])
        return r.choice([
            lambda: f"{s()} = {s()} {r.choice('+-·×/')} {s()}", lambda: f"{s()} = {self.number()} {r.choice(UNITS)}",
            lambda: f"∆{v()} ≈ {self.number()}", lambda: f"{s()}({v()}) = {s()}/{s()} + {self.number()}",
            lambda: f"{r.choice('σταβηµρΦΩ')} = {self.quantity()}", chemical, lambda: f"{chemical()} → {chemical()}",
            lambda: f"{s()} {r.choice('≤≥≠≈<>')} {self.number()}", lambda: f"√{v()} · ∑{s()}", lambda: f"p < 0.0{r.randint(1, 5)}",
            lambda: f"{self.number()}°{r.choice('CFNSEW')}", lambda: f"n = {r.randint(2, 500)}; {v()}² = 0.{r.randrange(1000):03d}",
        ])()

    def marks(self) -> str:
        """Characters in no order, so that each is seen often enough."""
        r = self.rng
        x = r.random()
        pool = ASCII if x < 0.55 else SIGNS if x < 0.8 else GREEK if x < 0.88 else self.accented
        words = []
        for _ in range(r.randint(1, 4)):
            words.append("".join(r.choice(pool) for _ in range(r.randint(1, 7))))
        return " ".join(words)

    def part_row(self) -> str:
        r = self.rng
        pieces = [str(r.randint(1, 99)), r.choice(PARTS), r.choice([self.dimension, self.tag, self.quantity])(), r.choice(MATERIALS), str(r.randint(1, 64))]
        k = r.randint(2, 5)
        start = r.randrange(6 - k)
        return " ".join(pieces[start : start + k])

    def field(self) -> str:
        r = self.rng
        value = r.choice([self.quantity, self.tag, self.date, self.person, self.number, self.money, self.dimension])()
        return f"{r.choice(FIELDS)}{r.choice([':', ':', ' :', ' =', ''])} {value}"

    def technical(self, length: int) -> str:
        r = self.rng
        makers = [self.field, self.part_row, self.quantity, self.dimension, self.tag, self.number, self.date,
                  self.reference, self.formula, self.money, self.web, self.person, lambda: r.choice(MATERIALS), self.marks, self.science]
        weights = [10, 9, 9, 8, 8, 7, 5, 12, 8, 3, 3, 4, 3, 9, 12]
        out = r.choices(makers, weights)[0]()
        while len(out) < length * 0.6:
            glue = r.choice([" ", " ", ", ", "; ", " / ", " | ", " (", " - "])
            more = r.choice([lambda: self.prose(r.randint(5, 25)), r.choices(makers, weights)[0]])()
            out += glue + more + (")" if glue == " (" else "")
        return self.to_charset(out)

    def short(self) -> str:
        """What stands alone: a page number, a cell of a table, the number of a heading or an item.

        Nobody can tell a lone 0 from an O, or 1 from l and I, so only the usual one is made."""
        r = self.rng
        whole = lambda: str(r.randrange(10 ** r.choice([1, 1, 2, 2, 2, 3])) if r.random() < 0.85 else r.randint(1800, 2040))
        roman = lambda: r.choice("II III IV V VI VII VIII IX X XI XII XIV XV XX".split())
        letter = lambda: r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ")
        small = lambda: r.choice("abdefghknpqrtxy")
        item = lambda: r.choice([whole, whole, letter, small, roman, lambda: roman().lower()])()
        makers = {
            whole: 34,
            lambda: r.choice(["", "", "-", "–", "+", "<"]) + f"{r.random() * 10 ** r.choice([0, 0, 1, 2]):.{r.randint(1, 3)}f}": 13,
            lambda: whole() + r.choice(["%", "%", "°", "+", "*", ",", "th", "a", "b", "A", " mm", " kg", " °C", " h", "x"]): 5,
            lambda: r.choice(["{}.", "{}.", "{})", "({})", "[{}]", "{}:", "{}-", "- {} -", "–{}", "-{}", "${}", "p. {}", "No. {}", "#{}"]).format(item()): 15,
            lambda: f"{r.randint(1, 20)}.{r.randint(1, 20)}{r.choice(['', '', '.'])}": 4,
            lambda: f"{r.randint(1, 99)}/{r.randint(1, 99)}": 2,
            letter: 5, small: 2, roman: 2, lambda: r.choice(GREEK): 1,
            lambda: r.choice("- - – — * * • + ✓ ± → = % × † ‡ § & ? $".split()): 5,
            lambda: r.choice("Yes No Fig. Table Page Total N/A n/a Note Date Name ID NO YES ns mm kg cm Mean SD min max All Part Step Vol. No. to and of or by Male Age Sum Ref. Eq.".split()): 7,
            lambda: self.prose(r.randint(1, 5)): 5,
        }
        for _ in range(20):
            text = " ".join("".join(c for c in self.to_charset(r.choices([*makers], [*makers.values()])[0]()) if c in self.known).split())
            if text:
                return text[:9].strip()
        return "0"

    def line(self, length: int) -> str:
        """One line of about `length` characters."""
        r = self.rng
        for _ in range(20):
            x = r.random()
            text = self.prose(length) if x < 0.62 else self.technical(length)
            if x < 0.03:
                text = self.upper(text)
            elif x < 0.05:
                text = text.title()
            text = " ".join("".join(c for c in self.to_charset(text) if c in self.known).split())
            if text and (len(text) <= length * 1.6 or length < 12):
                return text[: max(length * 2, 16)].strip()
        return "0"
