# SPDX-License-Identifier: Apache-2.0
"""Makes the text of lines in the languages of `languages.py`, as `textgen.py` does for English."""

import datetime
import random
import re

from babel.dates import format_date
from babel.numbers import format_currency, format_decimal

from .charset import CHARSET, CLASS, ENGLISH, VARIANTS
from .languages import LANGUAGES
from .paths import DATA
from .textgen import RAISED, Text

FOLDER = DATA / "text" / "languages"
# How often each kind of text is used, if there is some in the language.
KINDS = {"papers": 4, "pdfs": 5, "acts": 3, "sentences": 4, "books": 3}
MOST = 60_000  # paragraphs of one kind
OPENING, CLOSING = "“„«»\"‘", "”“»«\"’"
CURRENCIES = {"pl": "PLN", "cs": "CZK", "hu": "HUF", "ro": "RON", "sv": "SEK", "da": "DKK", "no": "NOK", "is": "ISK", "tr": "TRY"}
LETTERS = "".join(dict.fromkeys("".join(x.letters + x.letters.upper().replace("SS", "") for x in LANGUAGES.values())))
ADDED = CHARSET[len(ENGLISH) :]


class LanguageText(Text):
    """Lines in one language after another. `only` names those to choose from."""

    known = frozenset(CHARSET + VARIANTS)
    keep = VARIANTS
    accented = [c for c in LETTERS if c.isalpha()]

    def __init__(self, split: str, rng: random.Random, only: tuple[str, ...] = ()):
        super().__init__(split, rng, {})
        self.texts: dict[str, dict[str, list[str]]] = {}
        for language in LANGUAGES:
            paths = {kind: FOLDER / f"{split}-{kind}-{language}.txt" for kind in KINDS}
            texts = {kind: path.read_text().splitlines() for kind, path in paths.items() if path.exists()}
            self.texts[language] = {k: some[:: len(some) // MOST + 1] for k, some in texts.items() if some}
        self.shares = {x: LANGUAGES[x].share for x in only or LANGUAGES if self.texts[x]}
        self.language = next(iter(self.shares))

    def choose(self):
        """Goes on in another language."""
        self.language = self.rng.choices([*self.shares], [*self.shares.values()])[0]

    def line(self, length: int) -> str:
        self.choose()
        return super().line(length)

    def short(self) -> str:
        self.choose()
        return super().short()

    def letters_of(self, text: str) -> str:
        return "".join(c for c in text if c.isalpha() and not c.isascii() or c in "„«»¿¡")

    def upper(self, text: str) -> str:
        return text.replace("i", "İ").upper() if self.language == "tr" else text.upper()

    def paragraph(self) -> str:
        r, texts = self.rng, self.texts[self.language]
        kind = r.choices([*texts], [KINDS[k] for k in texts])[0]
        for _ in range(20):
            words = self.to_charset(r.choice(texts[kind])).split()
            some = [w for w in words if all(c in self.known for c in w)]
            if len(some) > 0.8 * len(words):
                break
        text = " ".join(some)
        marks = r.choices(LANGUAGES[self.language].quotes, (6, 2, 1)[: len(LANGUAGES[self.language].quotes)])[0]
        if r.random() < 0.75:
            text = quoted(text, marks, "\u00a0" if self.language == "fr" and marks == "«»" else "")
        if r.random() < 0.75:
            text = text.replace("'", "’")
        return " ".join(text.split())

    def number(self) -> str:
        r = self.rng
        if self.language in ("ga", "mt") or r.random() < 0.3:
            return super().number()
        value = r.random() * 10 ** r.randint(0, 6)
        places = r.choice((0, 0, 1, 1, 2, 2, 3))
        form = "#,##0" + ("." + "0" * places if places else "")
        return self.to_charset(format_decimal(value, form, locale=self.locale()))

    def locale(self) -> str:
        return "it" if self.language == "la" else self.language

    def date(self) -> str:
        r = self.rng
        day = datetime.date(r.randint(1850, 2030), r.randint(1, 12), r.randint(1, 28))
        return self.to_charset(format_date(day, r.choice(("short", "medium", "long", "full", "MMMM y", "d. M. y")), locale=self.locale()))

    def money(self) -> str:
        r = self.rng
        currency = CURRENCIES.get(self.language, "EUR") if r.random() < 0.6 else "EUR"
        return self.to_charset(format_currency(r.random() * 10 ** r.randint(1, 7), currency, locale=self.locale()))

    def field(self) -> str:
        """The label of a field in a form, and its value."""
        r = self.rng
        words = self.paragraph().split()
        first = r.randrange(max(len(words) - 2, 1))
        label = " ".join(words[first : first + r.randint(1, 3)]).strip(".,;:()") or "Nr"
        value = r.choice((self.quantity, self.tag, self.date, self.person, self.number, self.money, self.ordinal))()
        return f"{label[:1].upper() + label[1:]}{r.choice((':', ':', ' :', ''))} {value}"

    def ordinal(self) -> str:
        n = str(self.rng.randint(1, 120))
        if self.language in ("es", "pt", "it", "ca"):
            return self.rng.choice((f"{n}.º", f"{n}º", f"{n}ª", f"{n}.ª", f"n.º {n}", f"N.º {n}", f"n° {n}", f"Art. {n}.º"))
        if self.language == "fr":
            return self.rng.choice((f"n° {n}", f"N° {n}", f"{n}e", f"art. {n}", "1er", "1re"))
        return f"{n}."

    def person(self) -> str:
        """Two words that start with capitals are often a name."""
        words = [w for w in self.paragraph().split() if w[:1].isupper() and w.isalpha()]
        if len(words) < 2:
            return super().person()
        first, last = self.rng.choice(words), self.rng.choice(words)
        return self.rng.choice((f"{first} {last}", f"{first[0]}. {last}", f"{last}, {first[0]}.", f"{last} {first}"))

    def marks(self) -> str:
        """As in English, but half of it is letters with marks among plain ones."""
        r = self.rng
        if r.random() < 0.5:
            return super().marks()
        own = LANGUAGES[self.language].letters
        pool = own + own.upper().replace("SS", "") if own and r.random() < 0.5 else LETTERS + ADDED
        plain = "aeiouyscznrtdlgkAEIOUSCZNRTDLGK"
        return " ".join("".join(r.choice(pool if r.random() < 0.5 else plain) for _ in range(r.randint(2, 9))) for _ in range(r.randint(1, 4)))

    def technical(self, length: int) -> str:
        r = self.rng
        if r.random() < 0.55:
            return super().technical(length)
        makers = (self.field, self.date, self.money, self.quantity, self.number, self.marks, self.person, self.ordinal,
                  lambda: self.prose(r.randint(3, 25)), lambda: f"{self.prose(r.randint(4, 20))}{str(r.randint(1, 99)).translate(RAISED)}")
        weights = (10, 6, 5, 6, 5, 12, 6, 3, 12, 2)
        out = r.choices(makers, weights)[0]()
        while len(out) < length * 0.6:
            out += r.choice((" ", " ", ", ", "; ", " – ", " / ")) + r.choices(makers, weights)[0]()
        return self.to_charset(out)


def quoted(text: str, marks: str, inside: str) -> str:
    """The text with other quotes. `inside` stands between them and the words."""
    pieces = re.split(r"(«\s*|\s*»|[“”„\"])", text)
    if sum(1 for p in pieces[1::2]) % 2:
        return text  # nobody can tell which of them opens
    for i in range(1, len(pieces), 2):
        pieces[i] = marks[0] + inside if i % 4 == 1 else inside + marks[1]
    return "".join(pieces)


assert all(c in CLASS or c in VARIANTS for c in LETTERS), [c for c in LETTERS if c not in CLASS]
