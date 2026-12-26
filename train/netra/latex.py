# SPDX-License-Identifier: Apache-2.0
"""Formulas out of LaTeX sources, in one plain form that KaTeX can draw.

    files = unpack(Path("arxiv-2601.00004.src"))
    text = flatten(files)                      # the main file, with its \\input files, without comments
    for f in formulas(text):                   # each with its kind, "inline" or "display"
        latex = plain(f.latex, f.kind, macros(text))

`plain` expands the paper's own macros, leaves out labels and numbers, puts the environments of
amsmath into the forms that KaTeX has inside $$..$$, and writes each formula the same way every time,
so that the network has one answer to learn: `x^2` and `x^{2}` both become `x^{2}`, `\\le` becomes
`\\leq`. `tokens` cuts it into the units that the network reads and writes.
"""

import gzip
import io
import json
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

DISPLAY = {
    "equation": None, "equation*": None, "displaymath": None,
    "align": "aligned", "align*": "aligned", "flalign": "aligned", "flalign*": "aligned",
    "alignat": "aligned", "alignat*": "aligned", "xalignat": "aligned", "xxalignat": "aligned",
    "eqnarray": "array", "eqnarray*": "array",
    "gather": "gathered", "gather*": "gathered", "multline": "gathered", "multline*": "gathered",
    "dmath": None, "dmath*": None,
}
INLINE_ENVS = {"math"}
# Where a $ is no formula.
SKIPPED = {"verbatim", "verbatim*", "lstlisting", "minted", "comment", "Verbatim", "alltt", "filecontents", "filecontents*",
           "tikzpicture", "pgfpicture", "forest", "algorithmic", "algorithm2e"}
# Inner environments that KaTeX knows by another name.
RENAMED = {"split": "aligned", "align": "aligned", "align*": "aligned", "alignedat": "alignedat", "multlined": "gathered",
           "dcases": "dcases", "cases*": "cases", "smallmatrix": "smallmatrix", "subarray": "subarray"}
SYNONYMS = {
    r"\le": r"\leq", r"\ge": r"\geq", r"\ne": r"\neq", r"\gets": r"\leftarrow", r"\rightarrow": r"\to",
    r"\lbrace": r"\{", r"\rbrace": r"\}", r"\lvert": "|", r"\rvert": "|", r"\vert": "|", r"\lVert": r"\|",
    r"\rVert": r"\|", r"\Vert": r"\|", r"\mbox": r"\text", r"\textrm": r"\text", r"\hbox": r"\text",
    r"\bm": r"\boldsymbol", r"\pmb": r"\boldsymbol", r"\land": r"\wedge", r"\lor": r"\vee", r"\lnot": r"\neg",
    r"\dotsc": r"\ldots", r"\dotsb": r"\cdots", r"\dotsm": r"\cdots", r"\dotsi": r"\cdots", r"\dotso": r"\ldots",
    r"\>": r"\:", r"\textnormal": r"\text", r"\textup": r"\text", r"\bold": r"\mathbf", r"\Bbb": r"\mathbb",
    r"\mathbold": r"\boldsymbol", r"\upmu": r"\mu", r"\varnothing": r"\varnothing", r"\nicefrac": r"\frac",
    r"\sfrac": r"\frac", r"\cfrac": r"\dfrac", r"\intop": r"\int", r"\ensuremath": None, r"\hdots": r"\ldots",
    r"\Tilde": r"\tilde", r"\Hat": r"\hat", r"\Bar": r"\bar", r"\Vec": r"\vec", r"\mathlarger": None, r"\mathsmaller": None,
    r"\dag": r"\dagger", r"\textsuperscript": None, r"\ddag": r"\ddagger", r"\bigl": r"\big", r"\bigr": r"\big",
    r"\Bigl": r"\Big", r"\Bigr": r"\Big", r"\biggl": r"\bigg", r"\biggr": r"\bigg", r"\Biggl": r"\Bigg",
    r"\Biggr": r"\Bigg", r"\bigm": r"\big", r"\Bigm": r"\Big", r"\lgroup": "(", r"\rgroup": ")",
    r"\xspace": None, r"\boldmath": None, r"\unboldmath": None, r"\mathbbm": r"\mathbb", r"\mathbbl": r"\mathbb",
    r"\pazocal": r"\mathcal", r"\mathds": r"\mathbb", r"\varmathbb": r"\mathbb", r"\EuScript": r"\mathcal",
}
# Commands that leave no ink, with the number of their arguments.
DROPPED = {r"\label": 1, r"\nonumber": 0, r"\notag": 0, r"\tag": 1, r"\tag*": 1, r"\displaystyle": 0,
           r"\vspace": 1, r"\vspace*": 1, r"\hspace": 1, r"\hspace*": 1, r"\color": 1, r"\eqref": 1, r"\ref": 1,
           r"\index": 1, r"\allowdisplaybreaks": 0, r"\protect": 0, r"\nolinebreak": 0, r"\linebreak": 0,
           r"\nobreak": 0, r"\relax": 0, r"\hfill": 0, r"\hfil": 0, r"\vfill": 0, r"\strut": 0, r"\mathstrut": 0,
           r"\noindent": 0, r"\centering": 0, r"\small": 0, r"\footnotesize": 0, r"\normalsize": 0, r"\scriptsize": 0,
           r"\large": 0, r"\Large": 0, r"\eqno": 0, r"\leqno": 0, r"\intertext": 1, r"\shortintertext": 1,
           r"\phantomsection": 0, r"\hypertarget": 1, r"\cite": 1, r"\citep": 1, r"\citet": 1, r"\footnote": 1,
           r"\textcolor": 1, r"\colorbox": 1, r"\nonscript": 0, r"\displaybreak": 0, r"\hyperlink": 1}
# Commands whose arguments are braced in the plain form, and how many they take.
ARGUMENTS = {r"\frac": 2, r"\dfrac": 2, r"\tfrac": 2, r"\binom": 2, r"\dbinom": 2, r"\tbinom": 2, r"\overset": 2,
             r"\underset": 2, r"\stackrel": 2, r"\sqrt": 1, r"\mathbf": 1, r"\mathrm": 1, r"\mathit": 1,
             r"\mathcal": 1, r"\mathbb": 1, r"\mathsf": 1, r"\mathtt": 1, r"\mathfrak": 1, r"\mathscr": 1,
             r"\boldsymbol": 1, r"\hat": 1, r"\bar": 1, r"\tilde": 1, r"\vec": 1, r"\dot": 1, r"\ddot": 1,
             r"\check": 1, r"\breve": 1, r"\acute": 1, r"\grave": 1, r"\widehat": 1, r"\widetilde": 1,
             r"\overline": 1, r"\underline": 1, r"\overrightarrow": 1, r"\overleftarrow": 1, r"\mathring": 1,
             r"\text": 1, r"\operatorname": 1, r"\operatorname*": 1, r"\textbf": 1, r"\textit": 1, r"\emph": 1}
TEXTS = {r"\text", r"\textbf", r"\textit", r"\textsf", r"\texttt", r"\emph", r"\textsc", r"\operatorname", r"\operatorname*"}
SPACE = "␣"  # a space inside text, as a token
_GREEK = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon "
          "phi chi psi omega").split()
# Letters and signs that some sources type as themselves, as KaTeX knows them in formulas.
UNICODE = {chr(0x3B1 + i): "\\" + name for i, name in enumerate(_GREEK[:17] + ["varsigma"] + _GREEK[17:])}
UNICODE |= {chr(0x391 + i): "\\" + name.capitalize() for i, name in enumerate(_GREEK[:17] + [""] + _GREEK[17:]) if name}
for _c, _name in zip("ΑΒΕΖΗΙΚΜΝΟΡΤΧ", "ABEZHIKMNOPTX"):
    UNICODE[_c] = _name
UNICODE |= {"ϵ": r"\epsilon", "ε": r"\varepsilon", "ϑ": r"\vartheta", "ϕ": r"\phi", "φ": r"\varphi", "ϱ": r"\varrho",
            "ϖ": r"\varpi", "ο": "o", "≤": r"\leq", "≥": r"\geq", "≠": r"\neq", "±": r"\pm", "∓": r"\mp", "×": r"\times",
            "·": r"\cdot", "⋅": r"\cdot", "→": r"\to", "←": r"\leftarrow", "↔": r"\leftrightarrow", "⇒": r"\Rightarrow",
            "⇔": r"\Leftrightarrow", "∞": r"\infty", "∑": r"\sum", "∏": r"\prod", "∫": r"\int", "∂": r"\partial",
            "∇": r"\nabla", "∈": r"\in", "∉": r"\notin", "⊂": r"\subset", "⊆": r"\subseteq", "∪": r"\cup", "∩": r"\cap",
            "∀": r"\forall", "∃": r"\exists", "≈": r"\approx", "∼": r"\sim", "≡": r"\equiv", "∝": r"\propto",
            "√": r"\surd", "…": r"\ldots", "⋯": r"\cdots", "−": "-", "ℓ": r"\ell", "ℏ": r"\hbar", "∅": r"\emptyset",
            "⟨": r"\langle", "⟩": r"\rangle", "‖": r"\|", "°": r"^{\circ}", "′": "'", "∘": r"\circ", "⊗": r"\otimes",
            "⊕": r"\oplus", "†": r"\dagger", "ℝ": r"\mathbb{R}", "ℕ": r"\mathbb{N}", "ℤ": r"\mathbb{Z}", "ℚ": r"\mathbb{Q}",
            "ℂ": r"\mathbb{C}", "≪": r"\ll", "≫": r"\gg", "≃": r"\simeq", "≅": r"\cong", "∧": r"\wedge", "∨": r"\vee",
            "¬": r"\neg", "∖": r"\setminus", "⊥": r"\perp", "∥": r"\parallel", "\u00a0": " ", "\u2009": " ", "\u200b": ""}
MOST_TOKENS = 600


@dataclass
class Formula:
    kind: str  # "inline" or "display"
    latex: str
    env: str = ""
    start: int = 0  # where it is in the flattened text
    end: int = 0


def unpack(path: Path) -> dict[str, bytes]:
    """The files of an arXiv source by name: of a tar file, or one .tex file packed with gzip."""
    data = gzip.decompress(path.read_bytes())
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            return {m.name.removeprefix("./"): tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    except tarfile.TarError:
        return {"main.tex": data}


def decode(data: bytes) -> str:
    """The text of a file, with lines that end in \n alone."""
    try:
        text = data.decode()
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def strip_comments(text: str) -> str:
    """Leaves out each % that no backslash escapes, and the rest of its line, but keeps the line's end."""
    out = []
    for line in text.split("\n"):
        i = 0
        while True:
            i = line.find("%", i)
            if i < 0:
                break
            slashes = len(line[:i]) - len(line[:i].rstrip("\\"))
            if slashes % 2 == 0:
                line = line[:i]
                break
            i += 1
        out.append(line)
    return "\n".join(out)


def main_name(files: dict[str, bytes]) -> str | None:
    if "00README.json" in files:
        try:
            for one in json.loads(files["00README.json"]).get("sources", []):
                if one.get("usage") == "toplevel" and one.get("filename") in files:
                    return one["filename"]
        except (ValueError, AttributeError):
            pass
    tops = [n for n, d in files.items() if n.endswith(".tex") and re.search(rb"^[^%\n]*\\documentclass", d, re.M)]
    # The one with \begin{document}, and of those the longest.
    tops.sort(key=lambda n: (b"\\begin{document}" in files[n], len(files[n])), reverse=True)
    return tops[0] if tops else None


def flatten(files: dict[str, bytes], name: str | None = None, depth: int = 0) -> str:
    """The main file, with the files that it reads by \\input and \\include in their places."""
    name = name or main_name(files)
    if name is None or depth > 8:
        return ""
    text = strip_comments(decode(files[name]))
    folder = str(Path(name).parent)

    def insert(m):
        wanted = m[2].strip()
        for candidate in (wanted, wanted + ".tex", str(Path(folder) / wanted), str(Path(folder) / (wanted + ".tex"))):
            candidate = candidate.removeprefix("./")
            if candidate in files and candidate != name:
                return "\n" + flatten(files, candidate, depth + 1) + "\n"
        return ""

    return re.sub(r"\\(input|include|subfile)\s*\{([^}]*)\}", insert, text)


def group(text: str, i: int) -> int:
    """Where the braced group that starts at `i` ends, just after its }. -1 if it doesn't."""
    depth = 0
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def argument(text: str, i: int) -> tuple[str, int] | None:
    """The argument at `i`, after spaces: a braced group without its braces, or one token."""
    while i < len(text) and text[i] in " \t\n":
        i += 1
    if i >= len(text):
        return None
    if text[i] == "{":
        end = group(text, i)
        return (text[i + 1 : end - 1], end) if end > 0 else None
    if text[i] == "\\":
        m = re.match(r"\\([a-zA-Z@]+|.)", text[i:])
        return (m[0], i + len(m[0])) if m else None
    return text[i], i + 1


def optional(text: str, i: int) -> tuple[str | None, int]:
    j = i
    while j < len(text) and text[j] in " \t\n":
        j += 1
    if j < len(text) and text[j] == "[":
        depth, k = 0, j
        while k < len(text):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
            elif text[k] == "]" and depth == 0:
                return text[j + 1 : k], k + 1
            k += 1
    return None, i


@dataclass
class Macro:
    count: int
    body: str
    default: str | None = None
    paired: bool = False  # of \DeclarePairedDelimiter, which may have a * or a size first


def macros(text: str) -> dict[str, Macro]:
    """The paper's own commands: \\newcommand and its kin, \\def with plain #1#2, \\DeclareMathOperator
    and \\let."""
    found: dict[str, Macro] = {}
    for m in re.finditer(r"\\(?:re)?(?:new|provide)command\*?\s*", text):
        i = m.end()
        if text[i : i + 1] == "{":
            name = argument(text, i)
        else:
            name = re.match(r"\\[a-zA-Z@]+", text[i:])
            name = (name[0], i + len(name[0])) if name else None
        if not name:
            continue
        name, i = name
        name = name.strip()
        count, i = optional(text, i)
        default, i = optional(text, i)
        body = argument(text, i)
        if body and re.fullmatch(r"\\[a-zA-Z]+", name) and (count is None or count.strip().isdigit()):
            found[name] = Macro(int(count) if count else 0, body[0], default)
    for m in re.finditer(r"\\def\s*(\\[a-zA-Z]+)((?:#\d)*)\s*\{", text):
        end = group(text, m.end() - 1)
        if end > 0:
            found[m[1]] = Macro(len(m[2]) // 2, text[m.end() : end - 1])
    for m in re.finditer(r"\\DeclareMathOperator(\*?)\s*\{?\s*(\\[a-zA-Z]+)\s*\}?\s*", text):
        body = argument(text, m.end())
        if body:
            found[m[2]] = Macro(0, rf"\operatorname{m[1]}{{{body[0]}}}")
    for m in re.finditer(r"\\DeclarePairedDelimiter\s*\{?\s*(\\[a-zA-Z]+)\s*\}?", text):
        left = argument(text, m.end())
        right = argument(text, left[1]) if left else None
        if left and right:
            found[m[1]] = Macro(1, f"{left[0]} #1 {right[0]}", paired=True)
    for m in re.finditer(r"\\let\s*(\\[a-zA-Z]+)\s*=?\s*(\\[a-zA-Z]+)", text):
        found.setdefault(m[1], Macro(0, m[2]))
    return found


def all_macros(files: dict[str, bytes], text: str) -> dict[str, Macro]:
    """The commands of a source's own packages, and those of its text, which win."""
    found = {}
    for name, data in sorted(files.items()):
        if name.endswith((".sty", ".cls", ".def", ".tex")) and len(data) < 2_000_000:
            found |= macros(strip_comments(decode(data)))
    return found | macros(text)


def expand(latex: str, known: dict[str, Macro], rounds: int = 12) -> str | None:
    """With the paper's commands replaced by what they stand for. None if that doesn't end."""
    if not known:
        return latex
    pattern = re.compile(r"\\([a-zA-Z]+)")
    for _ in range(rounds):
        out, i, changed = [], 0, False
        for m in pattern.finditer(latex):
            if m.start() < i:
                continue
            macro = known.get(m[0])
            if macro is None or (m.start() > 0 and latex[m.start() - 1] == "\\" and _escaped(latex, m.start())):
                continue
            j, args = m.end(), []
            if macro.paired:
                while j < len(latex) and latex[j] == " ":
                    j += 1
                if latex[j : j + 1] == "*":
                    j += 1
                _, j = optional(latex, j)
            if macro.default is not None:
                value, j = optional(latex, j)
                args.append(macro.default if value is None else value)
            while len(args) < macro.count:
                found = argument(latex, j)
                if found is None:
                    break
                args.append(found[0])
                j = found[1]
            if len(args) < macro.count:
                continue
            body = macro.body
            for k, value in enumerate(args):
                body = body.replace(f"#{k + 1}", value)
            # A command that ends in a letter must not run into the letter after it.
            if re.search(r"\\[a-zA-Z]+$", body) and j < len(latex) and latex[j].isalpha():
                body += " "
            out.append(latex[i : m.start()])
            out.append(body)
            i, changed = j, True
        out.append(latex[i:])
        latex = "".join(out)
        if not changed:
            return latex
        if len(latex) > 20_000:
            return None
    return None


def _escaped(text: str, i: int) -> bool:
    """Whether the character at `i` comes after an odd number of backslashes."""
    slashes = len(text[:i]) - len(text[:i].rstrip("\\"))
    return slashes % 2 == 1


def formulas(text: str) -> list[Formula]:
    """The formulas of a document's body in their order, as they are written."""
    start = text.find("\\begin{document}")
    body_at = start + len("\\begin{document}") if start >= 0 else 0
    found = []
    i, n = body_at, len(text)
    begin = re.compile(r"\\begin\s*\{([a-zA-Z*]+)\}")
    while i < n:
        c = text[i]
        if c == "\\":
            m = begin.match(text, i)
            if m:
                env = m[1]
                end = _end_of(text, m.end(), env)
                if end is None:
                    i = m.end()
                    continue
                if env in DISPLAY or env in INLINE_ENVS:
                    inner = text[m.end() : end[0]]
                    kind = "inline" if env in INLINE_ENVS else "display"
                    found.append(Formula(kind, inner, env, i, end[1]))
                    i = end[1]
                    continue
                if env in SKIPPED:
                    i = end[1]
                    continue
                i = m.end()
                continue
            two = text[i : i + 2]
            if two in ("\\[", "\\("):
                close = "\\]" if two == "\\[" else "\\)"
                j = _closing(text, i + 2, close)
                if j > 0:
                    kind = "display" if two == "\\[" else "inline"
                    found.append(Formula(kind, text[i + 2 : j], "", i, j + 2))
                    i = j + 2
                    continue
            if text.startswith("\\verb", i) and i + 5 < n and not text[i + 5].isalpha():
                stop = text.find(text[i + 5], i + 6)
                i = stop + 1 if stop > 0 else n
                continue
            if re.match(r"\\(url|href|path)\s*\{", text[i : i + 8]):
                j = text.find("{", i)
                end = group(text, j)
                i = end if end > 0 else i + 2
                continue
            i += 2
            continue
        if c == "$":
            if text.startswith("$$", i):
                j = _closing(text, i + 2, "$$")
                if j > 0:
                    found.append(Formula("display", text[i + 2 : j], "", i, j + 2))
                    i = j + 2
                    continue
                i += 2
                continue
            j = _closing(text, i + 1, "$")
            if j > 0:
                found.append(Formula("inline", text[i + 1 : j], "", i, j + 1))
                i = j + 1
                continue
        i += 1
    return found


def _end_of(text: str, i: int, env: str) -> tuple[int, int] | None:
    """Where the \\end of an environment starts and ends, with others of the same name inside it."""
    opening = re.compile(r"\\(begin|end)\s*\{" + re.escape(env) + r"\}")
    depth = 1
    for m in opening.finditer(text, i):
        depth += 1 if m[1] == "begin" else -1
        if depth == 0:
            return m.start(), m.end()
    return None


def _closing(text: str, i: int, close: str) -> int:
    """Where a formula ends: the next `close` outside braces, that no backslash escapes. A blank line
    can't be inside an inline formula."""
    depth, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\":
            if close in ("\\]", "\\)") and text.startswith(close, i) and depth <= 0:
                return i
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif depth <= 0 and text.startswith(close, i):
            if close == "$" and text.startswith("$$", i):
                return -1
            return i
        elif c == "\n" and close in ("$", "\\)") and text.startswith("\n\n", i):
            return -1
        i += 1
    return -1


TOKEN = re.compile(r"\\begin\s*\{[a-zA-Z*]+\}|\\end\s*\{[a-zA-Z*]+\}|\\operatorname\*|\\[a-zA-Z]+|\\.|\s+|.", re.S)


def tokens(latex: str) -> list[str]:
    """The units of a formula. Spaces count only inside text, where they are SPACE."""
    if any(ord(c) > 127 for c in latex):
        latex = "".join(UNICODE.get(c, c) + (" " if UNICODE.get(c, "").startswith("\\") else "") for c in latex)
    out, depth, text_at = [], 0, []
    pending_text = False
    for m in TOKEN.finditer(latex):
        t = m[0]
        if t.startswith("\\begin") or t.startswith("\\end"):
            t = re.sub(r"\s+", "", t)
        if t.isspace():
            if text_at and depth > text_at[-1]:
                if out and out[-1] != SPACE:
                    out.append(SPACE)
            continue
        if t == "{":
            depth += 1
            if pending_text:
                text_at.append(depth - 1)
                pending_text = False
        elif t == "}":
            depth -= 1
            if text_at and depth == text_at[-1]:
                text_at.pop()
        pending_text = t in TEXTS
        out.append(t)
    return out


def _arg_span(ts: list[str], i: int) -> int:
    """Where the argument that starts at token `i` ends: after its } or after its one token."""
    if i >= len(ts):
        return -1
    if ts[i] == "{":
        depth = 0
        for j in range(i, len(ts)):
            depth += ts[j] == "{"
            depth -= ts[j] == "}"
            if depth == 0:
                return j + 1
        return -1
    return i + 1


# Old switches of fonts, which act to the end of their group.
SWITCHES = {r"\rm": r"\mathrm", r"\bf": r"\mathbf", r"\it": r"\mathit", r"\cal": r"\mathcal",
            r"\sf": r"\mathsf", r"\tt": r"\mathtt"}


def switched(ts: list[str]) -> list[str]:
    r"""Switches of fonts as commands with an argument: \rm{x} and {\rm x} as \mathrm{x}, but x_{\mathrm{x}}."""
    out, i = [], 0
    while i < len(ts):
        t = ts[i]
        if t not in SWITCHES:
            out.append(t)
            i += 1
        elif i + 1 < len(ts) and ts[i + 1] == "{":
            out.append(SWITCHES[t])
            i += 1
        else:
            # To the end of the group, of a cell or of a line.
            depth, j = 0, i + 1
            while j < len(ts) and not (depth == 0 and ts[j] in ("}", "&", r"\\")):
                depth += (ts[j] == "{") - (ts[j] == "}")
                j += 1
            inner = [x for x in switched(ts[i + 1 : j]) if x != SPACE or j > i + 2]
            # A group of its own that is no argument needs no braces around it.
            before = out[-2] if len(out) >= 2 else None
            is_alone = (out and out[-1] == "{" and j < len(ts) and ts[j] == "}"
                        and (before is None or before in ("&", r"\\") or (len(before) == 1 and before not in "^_}]")))
            if is_alone:
                out.pop()
                j += 1
            if inner:
                out += [SWITCHES[t], "{", *inner, "}"]
            i = j
    return out


def canonical(ts: list[str]) -> list[str] | None:
    """One way of writing what looks the same. None if the formula can't be used."""
    ts = switched(ts)
    out: list[str] = []
    i = 0
    while i < len(ts):
        t = ts[i]
        if t in SYNONYMS:
            t = SYNONYMS[t]
            if t is None:
                i += 1
                continue
        if t in DROPPED:
            j = i + 1
            if t in (r"\tag",) and j < len(ts) and ts[j] == "*":
                j += 1
            for _ in range(DROPPED[t]):
                j = _arg_span(ts, j)
                if j < 0:
                    return None
            i = j
            continue
        if t.startswith("\\begin{") or t.startswith("\\end{"):
            env = t[t.index("{") + 1 : -1]
            if env in RENAMED:
                t = t[: t.index("{") + 1] + RENAMED[env] + "}"
        out.append(t)
        i += 1
        # Bare arguments get braces.
        count = ARGUMENTS.get(t, 0) if not t.startswith("\\begin") else 0
        if t in ("^", "_"):
            count = 1
        if t == r"\sqrt" and i < len(ts) and ts[i] == "[":
            close = ts.index("]", i) if "]" in ts[i:] else -1
            if close < 0:
                return None
            out.extend(ts[i : close + 1])
            i = close + 1
        for _ in range(count):
            if i >= len(ts):
                return None
            if ts[i] == "{":
                break  # braced already, and later ones too as a rule
            if ts[i] in ("}", "^", "_", "&", r"\\"):
                return None
            single = SYNONYMS.get(ts[i], ts[i])
            if single is None or (single.startswith("\\") and ARGUMENTS.get(single)):
                break
            out.extend(["{", single])
            out.append("}")
            i += 1
    # x^{\prime} is drawn as x'.
    for primes in ([r"\prime", r"\prime"], [r"\prime"]):
        pattern = ["^", "{", *primes, "}"]
        k = 0
        while k + len(pattern) <= len(out):
            if out[k : k + len(pattern)] == pattern:
                out[k : k + len(pattern)] = ["'"] * len(primes)
            k += 1
    # Spaces at the ends of text say nothing.
    out = [t for k, t in enumerate(out) if not (t == SPACE and (k == 0 or out[k - 1] == "{" or k + 1 == len(out) or out[k + 1] == "}"))]
    # A formula that ends with a new line or & has nothing there.
    while out and out[-1] in (r"\\", "&", ",", ".", ";"):
        if out[-1] in (",", ".", ";"):
            break
        out.pop()
    while out and out[0] in (r"\\",):
        out.pop(0)
    if not out or len(out) > MOST_TOKENS or out.count("{") != out.count("}"):
        return None
    return out


def plain(latex: str, kind: str, known: dict[str, Macro] | None = None, env: str = "") -> list[str] | None:
    """The formula's tokens in the plain form, or None if it can't be used."""
    latex = expand(latex, known or {})
    if latex is None:
        return None
    ts = tokens(latex)
    # A whole environment of amsmath becomes one of KaTeX inside $$..$$.
    inner = DISPLAY.get(env)
    if env.startswith("alignat") or env.startswith("xalignat") or env.startswith("xxalignat"):
        j = _arg_span(ts, 0)
        ts = ts[j:] if j > 0 else ts
        inner = "aligned"
    if env.startswith("eqnarray"):
        ts = [r"\begin{array}", "{", "r", "c", "l", "}"] + ts + [r"\end{array}"]
    elif inner:
        ts = [rf"\begin{{{inner}}}"] + ts + [rf"\end{{{inner}}}"]
    ts = canonical(ts)
    if ts is None:
        return None
    if inner and len(ts) >= 2 and r"\\" not in ts and "&" not in ts:
        ts = ts[1:-1]  # one line alone needs no environment
    return ts or None


def joined(ts: list[str]) -> str:
    """LaTeX again, from tokens: as short as can be, and read back to the same tokens."""
    out = []
    for k, t in enumerate(ts):
        if t == SPACE:
            out.append(" ")
            continue
        if out and re.fullmatch(r"\\[a-zA-Z]+\*?", ts[k - 1]) and (t[:1].isalpha() or t == "*"):
            out.append(" ")
        out.append(t)
    return "".join(out)
