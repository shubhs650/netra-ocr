# SPDX-License-Identifier: Apache-2.0
"""The characters that the readers know. Class 0 is CTC's blank, and class i is CHARSET[i - 1].

The reader of English knows those of ENGLISH, which come first, and the reader of all other
languages in Latin letters knows all of them."""

import re
import unicodedata

ENGLISH = (
    "".join(chr(c) for c in range(32, 127))
    + "‘’“”„–—…•·′″†‡§¶©®™«»£€¥¢"
    + "°±×÷≤≥≠≈∞√µ∆∑∫∂→←↑↓‰½¼¾⅛⅜⅝⅞"
    + "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ₀₁₂₃₄₅₆₇₈₉"
    + "αβγδεζηθικλνξπρστφχψωΓΔΘΛΞΠΣΦΨΩ".replace("Δ", "").replace("Σ", "")
    + "ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÑÒÓÔÕÖØÙÚÛÜÝßàáâãäåæçèéêëìíîïñòóôõöøùúûüýÿŒœŠšŽžČčĆćŁł"
    + "■□✓♂♀"
)
# Beyond these, Polish, Czech and Slovak, Hungarian, Romanian, Turkish, Croatian, the Baltic languages,
# Icelandic, Maltese and Spanish need a few more. Letters that nobody can tell apart in print are one
# character here, and the language decides: Ş is Ș in Romanian, Ţ is Ț, Đ is Ð in Icelandic, and ° is º
# after a number in Spanish, Portuguese and Italian.
CHARSET = ENGLISH + (
    "¿¡ªĄąĘęŃńŚśŹźŻżĚěŘřŮůĎďŤťŇňĹĺĽľŔŕŐőŰűĂăŞşŢţĞğİıĐđ"
    + "ĀāĒēĢģĪīĶķĻļŅņŪūĖėĮįŲųÞþðĊċĠġĦħ"
)
# The large reader knows these too: signs of formulas that stand in a line of text, boxes to tick, and the
# Greek letters that the others lack.
BROAD = CHARSET + "ουςϑϖάέήίόύώ" + "∈∉∋⊂⊃⊆⊇∪∩∀∃¬∧∨⊕⊗⊥∥∠∇∝≡≅≃≪≫≲≳⟨⟩⌈⌉⌊⌋∏ℓℏ⇒⇔↔⋯⋮" + "☑☒○◆◇▲△▼▽★☆►"

# What a letter that ENGLISH lacks looks like among those that it has.
BASES = {"¿": "?", "¡": "!", "ª": "a", "Đ": "D", "đ": "d", "ı": "i", "Þ": "P", "þ": "p", "ð": "d", "Ħ": "H", "ħ": "h"}
BASES |= {c: unicodedata.normalize("NFD", c)[0] for c in CHARSET[len(ENGLISH) :] if c not in BASES}
CLASS = {c: i + 1 for i, c in enumerate(CHARSET)}
BROAD_CLASS = {c: i + 1 for i, c in enumerate(BROAD)}

# Characters that look the same as one of the set, or that print as two of it.
SAME = {
    "\u00a0": " ", "\u2009": " ", "\u200a": " ", "\u202f": " ", "\u2002": " ", "\u2003": " ",
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2212": "-", "\u00ad": "", "\u2015": "—",
    "\u201a": ",", "\u2032": "′", "\u2033": "″", "\u00b4": "’", "\u02bc": "’",
    "\u03bc": "µ", "\u2126": "Ω", "Δ": "∆", "Σ": "∑", "º": "°", "\u02da": "°", "⌀": "Ø", "∅": "Ø",
    "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "Ĳ": "IJ", "ĳ": "ij",
    "Ș": "Ş", "ș": "ş", "Ț": "Ţ", "ț": "ţ", "Ð": "Đ", "Ŀ": "L·", "ŀ": "l·",
    "\u2219": "·", "\u22c5": "·", "●": "•", "▪": "■", "∼": "~", "∣": "|", "ϕ": "φ", "ϵ": "ε", "ϱ": "ρ", "▶": "►", "\u2044": "/", "‹": "<", "›": ">",
}

# Of these, print shows which one it is, or the language does. Made lines are drawn from them.
VARIANTS = "ȘșȚțÐº"

# What scoring treats as equal, for every engine: marks that ground truths write in many ways.
_PLAIN = str.maketrans(
    {
        "‘": "'", "’": "'", "′": "'", "`": "'", "“": '"', "”": '"', "„": '"', "″": '"',
        "–": "-", "—": "-", "…": "...", "·": ".", "•": ".",
        **{c: str(i) for i, c in enumerate("⁰¹²³⁴⁵⁶⁷⁸⁹")},
        **{c: str(i) for i, c in enumerate("₀₁₂₃₄₅₆₇₈₉")},
        "⁺": "+", "⁻": "-", "ⁿ": "n",
    }
)


def to_charset(text: str, keep: str = "") -> str:
    """The text in the characters of the set, but for those to `keep`. What the set can't write is left
    as it is."""
    return "".join(c if c in keep else SAME.get(c, c) for c in text)


def short_leaders(text: str) -> str:
    """Rows of dots, as in a table of contents, with four dots each. That is how the reader gives
    them: in print, such dots are closer than CTC can tell apart, and their number says nothing."""
    return re.sub(r"([.·])\1{4,}", r"\1\1\1\1", text)


def plain(text: str) -> str:
    """The text as it is scored: one form for quotes, dashes, raised digits, rows of dots and spaces."""
    text = to_charset(text).translate(_PLAIN)
    return " ".join(re.sub(r"\.(?:\s?\.){3,}", "....", text).split())


assert len(set(BROAD)) == len(BROAD)
