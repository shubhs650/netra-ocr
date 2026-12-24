# SPDX-License-Identifier: Apache-2.0
"""The characters that the reader knows. Class 0 is CTC's blank, and class i is CHARSET[i - 1]."""

CHARSET = (
    "".join(chr(c) for c in range(32, 127))
    + "‘’“”„–—…•·′″†‡§¶©®™«»£€¥¢"
    + "°±×÷≤≥≠≈∞√µ∆∑∫∂→←↑↓‰½¼¾⅛⅜⅝⅞"
    + "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ₀₁₂₃₄₅₆₇₈₉"
    + "αβγδεζηθικλνξπρστφχψωΓΔΘΛΞΠΣΦΨΩ".replace("Δ", "").replace("Σ", "")
    + "ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÑÒÓÔÕÖØÙÚÛÜÝßàáâãäåæçèéêëìíîïñòóôõöøùúûüýÿŒœŠšŽžČčĆćŁł"
    + "■□✓♂♀"
)
CLASS = {c: i + 1 for i, c in enumerate(CHARSET)}
CLASSES = len(CHARSET) + 1

# Characters that look the same as one of the set, or that print as two of it.
SAME = {
    "\u00a0": " ", "\u2009": " ", "\u200a": " ", "\u202f": " ", "\u2002": " ", "\u2003": " ",
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2212": "-", "\u00ad": "", "\u2015": "—",
    "\u201a": ",", "\u2032": "′", "\u2033": "″", "\u00b4": "’", "\u02bc": "’",
    "\u03bc": "µ", "\u2126": "Ω", "Δ": "∆", "Σ": "∑", "º": "°", "\u02da": "°", "⌀": "Ø", "∅": "Ø",
    "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "Ĳ": "IJ", "ĳ": "ij",
    "\u2219": "·", "\u22c5": "·", "●": "•", "▪": "■", "\u2044": "/", "‹": "<", "›": ">",
}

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


def to_charset(text: str) -> str:
    """The text in the characters of the set. What the set can't write is left as it is."""
    return "".join(SAME.get(c, c) for c in text)


def plain(text: str) -> str:
    """The text as it is scored: one form for quotes, dashes, raised digits and spaces."""
    return " ".join(to_charset(text).translate(_PLAIN).split())


assert len(set(CHARSET)) == len(CHARSET)
