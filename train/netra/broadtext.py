# SPDX-License-Identifier: Apache-2.0
"""Makes the text of lines for the larger readers, which know English, 26 other languages and signs of
mathematics at once."""

import random

from .charset import BROAD, CHARSET, VARIANTS, to_charset
from .languagetext import LanguageText
from .textgen import Text

SMALL = "αβγδεζηθικλμνξοπρςστυφχψωϑϖ"
LARGE = "ΓΔΘΛΞΠΣΦΨΩ"
SETS = "∈ ∉ ∋ ⊂ ⊃ ⊆ ⊇ ∪ ∩".split()
LOGIC = "⇒ ⇔ ↔ → ∧ ∨ ≡".split()
COMPARE = "= = = ≤ ≥ < > ≠ ≈ ≡ ≅ ≃ ≪ ≫ ≲ ≳ ∝ ~".split()
OPERATE = "+ − - · × ± ⊕ ⊗ / ∘ *".split()
PAIRS = ("()", "()", "()", "[]", "{}", "⟨⟩", "⌈⌉", "⌊⌋", "||", "∥∥")
BOXES = "□☑☒■✓○"
BULLETS = "•■□◆◇▲△▼▽★☆►○→"
GREEK = "και το της των με για είναι από στην που δεν ότι αυτό μια στο θεώρημα λόγος άνθρωπος πόλις φύσις ψυχή ώρα ήλιος ύδωρ έργον ζωή".split()


class BroadText:
    """Hands each line to one of the makers of text."""

    known = frozenset(BROAD + VARIANTS)

    def __init__(self, split: str, rng: random.Random):
        self.rng = rng
        self.english = Text(split, rng)
        self.languages = LanguageText(split, rng)
        self.now = self.english

    def choose(self):
        self.now = self.languages if self.rng.random() < 0.42 else self.english

    def letters_of(self, text: str) -> str:
        """The characters that the line's own font has to have. Signs may come from another one."""
        return "".join(c for c in self.now.letters_of(text) if c in CHARSET)

    def prose(self, length: int) -> str:
        return self.now.prose(length)

    def line(self, length: int) -> str:
        self.choose()
        if self.rng.random() > 0.14:
            return self.now.line(length)
        self.now = self.english
        text = ""
        while len(text) < length:
            text += self.rng.choice((self.sentence, self.sentence, self.ticks, self.bullet, self.greek))() + " "
        return self.clean(text)[: max(16, 2 * length)].strip()

    def short(self) -> str:
        self.choose()
        if self.rng.random() > 0.1:
            return self.now.short()
        self.now = self.english
        r = self.rng
        return self.clean(r.choice((self.name, lambda: r.choice(BOXES + BULLETS), lambda: f"{self.name()} {r.choice(COMPARE)} {self.value()}")))[:9].strip() or "□"

    def clean(self, text) -> str:
        text = to_charset(text() if callable(text) else text)
        return " ".join("".join(c for c in text if c in self.known).split())

    def name(self) -> str:
        """A letter that stands for a number, a set or a function."""
        r = self.rng
        one = r.choice(SMALL) if r.random() < 0.4 else r.choice(LARGE) if r.random() < 0.15 else r.choice("abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZℓℏ")
        return one + (r.choice("₀₁₂₃₄₅²³′⁺⁻") if r.random() < 0.3 else "")

    def value(self) -> str:
        r = self.rng
        return r.choice((self.name, lambda: str(r.randint(0, 20)), lambda: f"{r.random() * 10:.{r.randint(1, 3)}f}", lambda: r.choice(("∞", "∅", "½"))))()

    def expression(self, depth: int = 0) -> str:
        r = self.rng
        x = r.random()
        if depth > 2 or x < 0.35:
            return self.value()
        if x < 0.5:
            left, right = r.choice(PAIRS)
            return r.choice(("", self.name())) + left + self.expression(depth + 1) + r.choice(("", ", " + self.value())) + right
        if x < 0.6:
            return r.choice("∑∏∫∇∂√∆") + self.expression(depth + 1)
        glue = r.choice(OPERATE)
        space = r.choice(("", " "))
        return self.expression(depth + 1) + space + glue + space + self.expression(depth + 1)

    def claim(self) -> str:
        r = self.rng
        x = r.random()
        if x < 0.3:
            return f"{self.name()} {r.choice(SETS)} {self.name()}"
        if x < 0.4:
            return f"{r.choice('∀∃¬')}{self.name()} {r.choice(SETS)} {self.name()}"
        if x < 0.48:
            return f"{self.name()} {r.choice('⊥∥')} {self.name()}" if r.random() < 0.6 else f"∠{r.choice('ABCDEFGH')}{r.choice('ABCDEFGH')}{r.choice('ABCDEFGH')}"
        if x < 0.6:
            return f"{self.name()} {r.choice(LOGIC)} {self.name()}"
        if x < 0.68:
            return f"{self.name()}₁, {self.name()}₂, {r.choice(('⋯', '…', '...'))}, {self.name()}"
        return f"{self.expression()} {r.choice(COMPARE)} {self.expression()}"

    def sentence(self) -> str:
        r = self.rng
        before, after = (self.english.prose(r.randint(4, 40)) for _ in range(2))
        number = f" ({r.randint(1, 60)})" if r.random() < 0.15 else ""
        return f"{before} {self.claim()}{r.choice(('', ',', '.', ' and ' + self.claim()))} {after}{number}"

    def ticks(self) -> str:
        """Answers to tick on a form."""
        r = self.rng
        words = r.choice((("Yes", "No"), ("Male", "Female"), ("Yes", "No", "N/A"), None))
        words = words or [self.english.prose(r.randint(3, 14)) for _ in range(r.randint(1, 4))]
        return r.choice((" ", "  ")).join(f"{r.choice(BOXES)}{r.choice(('', ' '))}{w}" for w in words)

    def bullet(self) -> str:
        return f"{self.rng.choice(BULLETS)} {self.english.prose(self.rng.randint(10, 60))}"

    def greek(self) -> str:
        return " ".join(self.rng.choice(GREEK) for _ in range(self.rng.randint(1, 5)))
