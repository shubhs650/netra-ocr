# SPDX-License-Identifier: Apache-2.0
"""What the PDFs of Hindi and Marathi documents print, in Unicode.

Many have fonts like Kruti Dev, which call each shape by a Latin letter, and in others some shapes have
wrong characters. `text_of` turns the first kind into Unicode, and `share_known` finds the second."""

import re
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import groupby
from statistics import median

from .charset import to_charset
from .devanagari import BOTTOM, LANGUAGES, TOP, cleaned, closed_up, is_known, with_visarga
from .kokila import DIGITS, OURS, in_print, opened
from .kokila import to_unicode as from_kokila
from .krutidev import is_krutidev, to_unicode
from .paths import DATA
from .pdftext import Letter, Page, PdfLine
from .textgen import RAISED

MIXED = re.compile(r"[\u0900-\u097f][^\W\d_\u0900-\u097f]|[^\W\d_\u0900-\u097f][\u0900-\u097f]")  # two scripts in one word
RAISED_DIGIT = 0xF000  # these stand for raised digits, which mean something else in old fonts
# So many of a document's words are in the books, or else its fonts are wrong. Papers in Marathi have many modern
# words that the old books don't know, but no more than 0.61 with wrong fonts.
SOUND = {"hi": 0.82, "mr": 0.67}
WORD = re.compile("[\u0900-\u0963\u0970\u0972-\u097f]+")
TORN = re.compile("(?<![\u0900-\u097f])[\u0916-\u0939]ि(?![\u0900-\u097f])")  # a syllable that is no word
TWICE = re.compile("(?<=\u094d)([\u0915-\u0939])(?=\\1)")  # InDesign has fonts that say a letter after half a letter twice
ALONE = frozenset("वनएओईआऔक०१२३४५६७८९")  # words of one letter
_words: dict[str, Counter] = {}


def old_fonts(letters) -> set[str]:
    """The fonts among the letters of some pages that aren't in Unicode."""
    texts = defaultdict(list)
    for a in letters:
        if a.space:
            texts[a.font].append(" ")
        texts[a.font].append(a.text)
    return {font for font, parts in texts.items() if is_krutidev("".join(parts))}


def is_apart(a, b) -> bool:
    """Whether there is a space before `b`. PDFium guesses many after signs, though the headline goes on there."""
    if abs(a.y - b.y) > 0.4 * a.size or b.x < a.x - a.size:
        return True  # another line
    gap = (b.box[0] - max(a.box[1], a.end - 0.05 * a.size)) / a.size
    if OURS.match(b.text) and not DIGITS.issuperset((a.text, b.text)):  # letters of Kokila touch, and its spaces are narrow
        return gap > 0.09
    return gap > 0.09 if b.space and b.guessed else b.space or gap > 0.2


def text_of(letters, old: set[str], language: str = "hi") -> str:
    """The text of some letters, in the order that the PDF has them in."""
    out = []

    def is_old(pair) -> bool:
        """Word processors take the codes that aren't in ASCII from other fonts at times."""
        before, a = pair
        return a.font in old or before is not None and before.font in old and not a.text.isascii() and not is_apart(before, a)

    for in_old, some in groupby(zip([None, *letters], letters), is_old):
        part = "".join(" " * (before is not None and is_apart(before, a)) + a.text for before, a in some)
        lead = " " * (part[:1] == " ")
        out.append(lead + to_unicode(part) if in_old else part)
    text = from_kokila("".join(out))
    text = re.sub(" +(?=[\u0900-\u0903\u093a-\u093c\u093e-\u094f])", "", text)  # no word starts with a sign
    text = to_charset(with_visarga(cleaned(text.replace("|", "।"))))
    return " ".join(WORD.sub(lambda m: once(m[0], language), text).split())


def words(language: str) -> Counter:
    """Those that books and sentences have more than once, and how often."""
    if language not in _words:
        count = Counter()
        for path in (DATA / "text" / LANGUAGES[language]).glob("train-[bs]*.txt"):
            count.update(WORD.findall(path.read_text()))
        _words[language] = Counter({w: n for w, n in count.items() if n > 1})
    return _words[language]


def once(word: str, language: str) -> str:
    """The word without the doubled letters of some fonts, unless it is common with them."""
    short = TWICE.sub("", word)
    return short if short != word and words(language)[short] > words(language)[word] else word


def share_known(text: str, language: str = "hi") -> float:
    """How many of the words of a text are in the language's books, too."""
    found, known = WORD.findall(text), words(language)
    return sum(w in known and (len(w) > 1 or w in ALONE) for w in found) / len(found) if len(found) > 5 else 0.0


def is_sound(text: str, language: str = "hi") -> bool:
    """Whether a document has the characters that it prints, and spaces only between words."""
    return share_known(text, language) > SOUND[language] and len(TORN.findall(text)) < 0.003 * text.count(" ")


class HindiPage(Page):
    """A page whose lines are in Hindi or Marathi, as Unicode has them. `old` are the document's fonts that aren't."""

    def __init__(self, document, number: int, dpi: float, old: set[str] = frozenset(), language: str = "hi"):
        super().__init__(document, number, dpi)
        self.old, self.language = old, language

    def letters(self) -> list[Letter]:
        return in_print(super().letters())

    @staticmethod
    def follows(a: Letter, b: Letter) -> bool:
        """Signs stand over, under and before the letter that they come after, so only the origins count."""
        em = max(a.size, b.size)
        return abs(a.y - b.y) < 0.3 * em and b.x > a.x - em and b.box[0] - max(a.box[1], a.end) < 1.4 * em

    def line(self, run: list[Letter], shapes) -> PdfLine | None:
        size = median(a.size for a in run)
        font = Counter(a.font for a in run).most_common(1)[0][0]
        base = median(a.y for a in run)
        # The headline is the top of most letters, and the line finder's boxes reach so far beyond it.
        heads = [base - a.box[2] for a in run if a.box[3] - a.box[2] > 0.3 * size]
        head = median(heads) if heads else 0.0
        if size < 5 or not 0.4 * size < head < 0.95 * size or any(abs(a.size - size) > 0.35 * size for a in run):
            return None
        box = (min(a.box[0] for a in run), max(a.box[1] for a in run), base - TOP * head, base + BOTTOM * head)
        run = [replace(a, text=chr(RAISED_DIGIT + int(a.text))) if a.text in "0123456789" and base - a.y > 0.14 * size else a for a in run]
        text = re.sub(f"[{chr(RAISED_DIGIT)}-{chr(RAISED_DIGIT + 9)}]", lambda m: str(ord(m[0]) - RAISED_DIGIT).translate(RAISED), text_of(run, self.old, self.language))
        return PdfLine(closed_up(text), box, size, font, run)

    def lines(self, known: str = "") -> list[PdfLine]:
        return [line for line in self.layout()[0] if is_sure(line.text, self.language)]


def is_sure(text: str, language: str) -> bool:
    """Whether a line has some words in the language, and only ones that can be right."""
    found, known = WORD.findall(text), words(language)
    right = sum(w in known and (len(w) > 1 or w in ALONE) for w in found)
    if any(w not in known and TWICE.search(w) for w in found):
        return False
    if any(known[a + b] > 20 * min(known[a], known[b]) for a, b in zip(found, found[1:])):
        return False  # there may be a space too many
    if any(w not in known and any(w[:i] in known and w[i:] in known for i in range(3, len(w) - 2)) for w in found):
        return False  # or one is missing
    return bool(found) and right >= 0.7 * len(found) and not MIXED.search(text) and all(map(is_known, text.split()))


def is_hindi(text: str) -> bool:
    """Whether a text is mostly in Devanagari, and each word can be."""
    letters = sum("\u0900" <= c < "\u0980" for c in text)
    return letters > 0.5 * len(text.replace(" ", "")) and not MIXED.search(text) and all(map(is_known, text.split()))


def paragraphs(path, language: str = "hi", most: int = 40) -> list[str]:
    """Pieces of the text of a document, if its fonts are right."""
    import pypdfium2

    try:
        document = opened(path)
        pages = [HindiPage(document, i, 10).letters() for i in range(min(most, len(document)))]
    except (pypdfium2.PdfiumError, ValueError):
        return []
    old = old_fonts([a for page in pages for a in page])
    out = []
    for page in pages:
        found = text_of(page, old, language).split()
        while found:
            out.append(" ".join(found[:40]))
            found = found[40:]
    if not is_sound(" ".join(out), language):
        return []
    return [p for p in out if is_hindi(p) and share_known(p, language) > SOUND[language]]
