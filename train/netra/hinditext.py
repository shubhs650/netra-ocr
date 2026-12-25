# SPDX-License-Identifier: Apache-2.0
"""Makes lines of Hindi and of Marathi, with the English words, numbers and signs that such pages have in between."""

import datetime
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from babel.dates import format_date

from .charset import ENGLISH, to_charset
from .devanagari import CONSONANTS, DOTTED, HALANT, LANGUAGES, LASH, LETTERS, SYLLABLE, VOWELS, fewest_steps, is_known, shown
from .fonts import Fonts
from .paths import DATA
from .render import LineMaker, Style, random_style
from .textgen import RAISED, Text

KINDS = {"books": 3, "sentences": 2, "pdfs": 6}
STEP = 2  # columns of a line for each step of the reader
MOST = 150_000  # paragraphs of one kind
TO_HINDI = str.maketrans("0123456789", "०१२३४५६७८९")
TO_LATIN = str.maketrans("०१२३४५६७८९", "0123456789")
CATEGORIES = {"Serif": 44, "Sans Serif": 44, "Display": 7, "Handwriting": 5}


@dataclass(frozen=True)
class Office:
    """What forms, lists and tables in a language have."""

    fields: list[str]
    units: list[str]
    titles: list[str]
    items: list[str]
    money: tuple[str, ...]
    usual: str  # a word that is always right


OFFICES = {
    "hi": Office(
        (
            "नाम|पिता का नाम|माता का नाम|पति का नाम|जन्म तिथि|दिनांक|तिथि|पता|स्थायी पता|मोबाइल नं॰|दूरभाष|ई-मेल|क्रम सं॰|क्र॰ सं॰|क्रमांक|"
            "पत्रांक|संख्या|आवेदन संख्या|पंजीकरण संख्या|अनुक्रमांक|खाता संख्या|आधार संख्या|जिला|तहसील|ग्राम|राज्य|पिन कोड|आयु|लिंग|जाति|धर्म|"
            "व्यवसाय|शैक्षिक योग्यता|राशि|कुल राशि|कुल|योग|दर|मात्रा|मूल्य|भुगतान|शेष|हस्ताक्षर|स्थान|विषय|संदर्भ|प्रति|सेवा में|रोगी का नाम|"
            "निदान|दवा|खुराक|रक्तचाप|वजन|तापमान|रक्त समूह|जाँच|परिणाम|विभाग|पदनाम|कार्यालय|अध्यक्ष|सचिव|कक्षा|वर्ष|माह|पृष्ठ|अध्याय|"
            "तालिका|चित्र|स्रोत|धारा|नियम|अनुच्छेद|खण्ड|भाग|प्रश्न|उत्तर|अंक|पूर्णांक|समय|विवरण|टिप्पणी|शुल्क|पद|वेतनमान|अंतिम तिथि"
        ).split("|"),
        "मि॰ली॰|मि॰ग्रा॰|ग्राम|कि॰ग्रा॰|किग्रा|मीटर|कि॰मी॰|किमी|से॰मी॰|सेमी|लीटर|हेक्टेयर|एकड़|प्रतिशत|%|रु॰|रुपये|लाख|करोड़|दिन|वर्ष|माह|घंटे|मिनट|बजे|mg|ml|kg|cm|°C|km".split("|"),
        "डॉ॰|डॉ.|श्री|श्रीमती|सुश्री|प्रो॰|प्रो.|पं॰|स्व॰|कु॰|मो॰".split("|"),
        "क ख ग घ ङ च छ ज झ अ ब स द य".split(),
        ("₹{}", "₹ {}", "रु॰ {}", "रु. {}/-", "{} रुपये", "{}/- रु॰"),
        "है",
    ),
    "mr": Office(
        (
            "नाव|वडिलांचे नाव|आईचे नाव|पतीचे नाव|जन्मतारीख|जन्म दिनांक|दिनांक|दि.|तारीख|पत्ता|कायमचा पत्ता|मोबाईल क्र.|दूरध्वनी|ई-मेल|अ. क्र.|अ.क्र.|"
            "अनु. क्र.|क्रमांक|जावक क्र.|संख्या|अर्ज क्रमांक|नोंदणी क्रमांक|आसन क्रमांक|खाते क्रमांक|आधार क्रमांक|जिल्हा|जि.|तालुका|ता.|गाव|मु. पो.|राज्य|"
            "पिन कोड|वय|लिंग|जात|धर्म|व्यवसाय|शैक्षणिक पात्रता|रक्कम|एकूण रक्कम|एकूण|बेरीज|दर|प्रमाण|किंमत|भरणा|शिल्लक|स्वाक्षरी|सही|स्थळ|ठिकाण|विषय|"
            "संदर्भ|प्रति|रुग्णाचे नाव|निदान|औषध|मात्रा|रक्तदाब|वजन|तापमान|रक्तगट|तपासणी|निष्कर्ष|विभाग|पदनाम|कार्यालय|अध्यक्ष|सचिव|इयत्ता|वर्ष|महिना|"
            "पृष्ठ|पान|प्रकरण|तक्ता|तक्ता क्र.|आकृती|स्रोत|कलम|नियम|अनुच्छेद|खंड|भाग|प्रश्न|उत्तर|गुण|एकूण गुण|वेळ|तपशील|टीप|शुल्क|पद|वेतनश्रेणी|अंतिम तारीख"
        ).split("|"),
        "मि.ली.|मि.ग्रॅ.|ग्रॅम|कि.ग्रॅ.|किलो|मीटर|कि.मी.|किमी|सें.मी.|सेमी|लिटर|हेक्टर|एकर|टक्के|%|रु.|रुपये|लाख|कोटी|दिवस|वर्षे|महिने|तास|मिनिटे|वाजता|mg|ml|kg|cm|°C|km".split("|"),
        "डॉ.|श्री.|श्री|श्रीमती|सौ.|प्रा.|प्रा. डॉ.|पं.|कै.|कु.|मा.|ह. भ. प.|न्या.".split("|"),
        "अ ब क ड इ फ ग ह ख घ च".split(),
        ("₹{}", "₹ {}", "रु. {}", "रु. {}/-", "{} रुपये", "{}/- रु.", "रुपये {}"),
        "आहे",
    ),
}
# With these fonts, ऱ् keeps its dot, or stands beside the next letter with a halant.
NO_LASH = frozenset(
    ("Alkatra", "Amita", "Annapurna SIL", "Dekko", "Gajraj One", "Inknut Antiqua", "Jaldi", "Kadwa", "Kurale", "Sarpanch", "Sumana", "Teko")
)
is_word = lru_cache(1 << 18)(is_known)


class HindiText(Text):
    """Lines of Hindi or Marathi for one split. Each is in Unicode, and `devanagari.shown` turns it into classes."""

    known = frozenset(ENGLISH + "".join(c for c in LETTERS if not 0xE000 <= ord(c) < 0xF900) + LASH + HALANT)

    def __init__(self, split: str, rng: random.Random, language: str = "hi"):
        self.language, self.office = language, OFFICES[language]
        self.english = Text(split, rng)
        super().__init__(split, rng, {})
        self.texts = {}
        for kind in KINDS:
            path = DATA / "text" / LANGUAGES[language] / f"{split}-{kind}.txt"
            if path.exists():
                some = path.read_text().splitlines()
                self.texts[kind] = some[:: len(some) // MOST + 1]
        syllables = Counter()
        for some in self.texts.values():
            for p in some[:: len(some) // 12_000 + 1]:
                syllables.update(m[0] for m in SYLLABLE.finditer(p))
        # Rare ones may be mistakes.
        self.syllables = [s for s, n in syllables.items() if n > 2] + list(VOWELS)

    def paragraph(self) -> str:
        r = self.rng
        kind = r.choices([*self.texts], [KINDS[k] for k in self.texts])[0]
        text = to_charset(r.choice(self.texts[kind]))
        x = r.random()
        if x < 0.2:
            text = text.translate(TO_HINDI)
        elif x < 0.6:
            text = text.translate(TO_LATIN)
        if r.random() < 0.6:
            text = re.sub(r'(^|[\s(\[—-])"', r"\1“", text).replace('"', "”")
            text = re.sub(r"(^|[\s(\[—“-])'", r"\1‘", text).replace("'", "’")
        if r.random() < 0.08:
            text = text.replace("।", " ।")
        elif r.random() < 0.03:
            text = text.replace("।", ".")
        return " ".join(text.split())

    def prose(self, length: int) -> str:
        r = self.rng
        words = self.paragraph().split()
        start = r.randrange(len(words)) if words and r.random() > 0.15 else 0
        out, n = [], 0
        for word in words[start:]:
            if n and n + len(word) > length:
                break
            if is_word(word):
                out.append(word)
                n += len(word) + 1
        if out and r.random() < 0.09:
            i = r.randrange(len(out)) + 1
            more = self.english.prose(r.randint(3, 22))
            out.insert(i, r.choice((more, f"({more})", f"({more})", f"‘{more}’")))
        if out and r.random() < 0.03:
            out[r.randrange(len(out))] += str(r.randint(1, 40)).translate(RAISED)
        return unicodedata.normalize("NFC", " ".join(out))

    def digits(self, text: str) -> str:
        return text.translate(TO_HINDI) if self.rng.random() < 0.3 else text

    def syllable(self) -> str:
        """Mostly one that some text has, so that rare ones come up too."""
        r = self.rng
        if r.random() < 0.85:
            return r.choice(self.syllables)
        return r.choice(CONSONANTS + DOTTED) + r.choice("ािीुूृेैोौॉ" + "ंँः")

    def random_words(self) -> str:
        r = self.rng
        return " ".join("".join(self.syllable() for _ in range(r.randint(1, 5))) for _ in range(r.randint(1, 6)))

    def number(self) -> str:
        r = self.rng
        if r.random() < 0.5:
            return self.digits(str(r.randrange(10 ** r.randint(1, 5))))
        value = f"{r.random() * 10 ** r.randint(0, 7):.{r.choice((0, 0, 1, 2, 2))}f}"
        whole, _, part = value.partition(".")
        while re.search(r"\d{4}(?!\d|,\d{3}$)", whole) or re.fullmatch(r"\d{4,}", whole):  # 12,34,567
            whole = re.sub(r"^(\d+)(\d{3})$", r"\1,\2", whole) if "," not in whole else re.sub(r"^(\d+)(\d\d),", r"\1,\2,", whole)
            if len(whole.split(",")[0]) <= 2:
                break
        return self.digits(whole + ("." + part if part else ""))

    def date(self) -> str:
        r = self.rng
        day = datetime.date(r.randint(1900, 2030), r.randint(1, 12), r.randint(1, 28))
        if r.random() < 0.5:
            return self.digits(day.strftime(r.choice(("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d.%m.%y", "%Y-%y"))))
        return self.digits(format_date(day, r.choice(("long", "full", "d MMMM, y", "MMMM y")), locale=self.language))

    def money(self) -> str:
        n = self.number()
        return self.rng.choice(self.office.money).format(n)

    def quantity(self) -> str:
        return f"{self.number()} {self.rng.choice(self.office.units)}"

    def person(self) -> str:
        words = [w for w in self.prose(40).split() if w.isalpha() or len(w) > 2][:2]
        return f"{self.rng.choice(self.office.titles)} {' '.join(words)}"

    def item(self) -> str:
        r = self.rng
        n = r.choice((r.choice(self.office.items), self.digits(str(r.randint(1, 40))), r.choice("ivx")))
        return f"{r.choice(('({})', '({})', '{}.', '{})', '{}-')).format(n)} {self.prose(r.randint(8, 60))}"

    def field(self) -> str:
        r = self.rng
        value = r.choice((self.number, self.date, self.money, self.quantity, self.person, self.english.tag, lambda: self.prose(r.randint(4, 20))))()
        return f"{r.choice(self.office.fields)}{r.choice((':', ':', ' :', ' :-', ' -', ''))} {value}"

    def technical(self, length: int) -> str:
        r = self.rng
        makers = (self.field, self.item, self.date, self.money, self.quantity, self.number, self.person, self.random_words,
                  lambda: self.english.prose(r.randint(4, 30)), lambda: self.english.technical(r.randint(4, 20)))
        weights = (16, 9, 5, 6, 6, 5, 4, 22, 10, 5)
        out = r.choices(makers, weights)[0]()
        while len(out) < length * 0.6:
            out += r.choice((" ", " ", ", ", "; ", " / ", " - ", " | ")) + r.choices(makers, weights)[0]()
        return out

    def short(self) -> str:
        r = self.rng
        text = r.choices((self.number, lambda: r.choice(self.office.fields), lambda: r.choice(self.office.units), self.random_words, lambda: self.prose(r.randint(1, 8)),
                          lambda: r.choice(("({})", "{}.", "{}")).format(r.choice(self.office.items)), self.english.short), (5, 4, 1, 4, 5, 2, 3))[0]()
        text = " ".join(text.split()[:2])
        return unicodedata.normalize("NFC", text) if text and is_known(text) else "।"

    def line(self, length: int) -> str:
        r = self.rng
        for _ in range(30):
            text = self.prose(length) if r.random() < 0.72 else self.technical(length)
            text = " ".join(text.split())
            if len(text) > max(length * 1.6, 12):
                text = " ".join(text[: int(length * 1.6)].split()[:-1])
            if text and is_known(text) and len(text) < 220:
                return unicodedata.normalize("NFC", text)
        return self.office.usual


class HindiLines(LineMaker):
    """Lines of Hindi or Marathi for the reader. Letters can't be set apart or shaken one by one, since they join."""

    def __init__(self, split: str, seed: int, language: str = "hi"):
        super().__init__(split, seed, CATEGORIES, lambda split, rng: HindiText(split, rng, language))
        self.language = language
        self.latin = self.fonts
        self.fonts = Fonts(split, "fonts_hindi.tsv", self.latin)

    def style_for(self, text: str) -> Style:
        r = self.rng
        letters = {c for c in text if "\u0900" <= c < "\u0980"}
        while True:
            style = random_style(self.fonts, r, self.size(), self.categories)
            if style.font.chars.issuperset(letters) and not (LASH in letters and style.font.family in NO_LASH):
                break
        style.language = self.language  # some fonts have other shapes of ल and श for Marathi
        style.engine, style.tracking, style.shake, style.apart = 1, 0.0, 0.0, 0.0
        # Offices write English words in a font of their own, such as Times.
        if r.random() < 0.55:
            style.latin = self.latin.pick(r)
        return style

    def capitals(self, text):
        return text, None

    def fits(self, text: str, columns: int) -> bool:
        return columns // STEP >= fewest_steps(shown(text))

    def size(self) -> float:
        return super().size() * 1.1
