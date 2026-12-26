# SPDX-License-Identifier: Apache-2.0
"""Downloads the fonts that the generator renders text with.

    python train/fetch_fonts.py            the fonts that train/data_sources/fonts.tsv lists
    python train/fetch_fonts.py --update   makes that list again from Google Fonts and CTAN
    python train/fetch_fonts.py --hindi    the same with fonts_hindi.tsv, for Devanagari

Each font's own licence text decides whether it is used. Nothing here goes into the engine or
into the repository: only the list does, with the source, the licence and a checksum of each file.
"""

import argparse
import hashlib
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

sys.path.insert(0, str(Path(__file__).parent))
from netra.devanagari import CONSONANTS, DOTS, OTHERS, SIGNS, VOWELS  # noqa: E402
from netra.paths import DATA, SOURCES  # noqa: E402

LIST = SOURCES / "fonts.tsv"
HINDI = SOURCES / "fonts_hindi.tsv"
FONTS = DATA / "fonts"
COLUMNS = ["file", "family", "category", "split", "licence", "sha256", "url"]

# Archives with fonts that look like those of scientific papers. The part after "#" is a file in
# the archive.
CTAN = {
    "https://mirrors.ctan.org/fonts/lm.zip": ("Latin Modern", r"lm/fonts/opentype/.*/(lmroman(8|10|12|17)-(regular|italic|bold)|lmsans10-(regular|bold)|lmmono10-regular|lmromanslant10-regular|lmromancaps10-regular)\.otf"),
    "https://mirrors.ctan.org/fonts/tex-gyre.zip": ("TeX Gyre", r"tex-gyre/opentype/texgyre(termes|heros|pagella|bonum|schola|adventor|cursor|heroscn)-(regular|italic|bold|bolditalic)\.otf"),
}

# Display and handwriting fonts are only used if a printed document could have them.
DISPLAY_LIMIT = 90
# These draw no letters, or not those that the text says.
SKIP = re.compile(
    r"Barcode|Redacted|Flow |Color|Symbols|Emoji|Icons|Playwrite|Guides|Dots|Rubik .+ .*|"
    r"\bSC\b|Outline|Inline|Shadow|Wavefont|Linefont|Kumar One|Bungee|Monoton|Ballet|Faster One|"
    r"Unifraktur|Nabla|Kablammo|Blaka|Moirai|Sixtyfour|Workbench|Jersey|Tiny5|Micro 5|Danfo"
)
# Always for training: copies of the fonts that most office documents use.
TRAIN = {"Tinos", "Arimo", "Cousine", "Carlito", "Caladea", "Roboto", "Open", "Noto", "Source",
         "IBM", "IM", "Latin", "Old"}
# Always kept unseen, because they stand for Times, Helvetica, Palatino and so on.
TEST = {"TeX", "Libre", "Gelasio", "Spectral", "Inter"}


def split_of(family: str) -> str:
    """Families that share their first word are often one design, so they stay together."""
    word = family.split()[0]
    if word in TRAIN:
        return "train"
    if word in TEST:
        return "test"
    return "test" if hashlib.sha256(word.encode()).digest()[0] < 22 else "train"


def get(url: str, tries: int = 4) -> bytes:
    """A server that says it gets too many requests (429) is given the time that it asks for, or a minute."""
    failed = refused = 0
    while True:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            with urllib.request.urlopen(request, timeout=60) as r:
                return r.read()
        except Exception as error:
            if isinstance(error, urllib.error.HTTPError) and error.code == 429 and refused < 10:
                refused += 1
                asked = error.headers.get("Retry-After") or ""
                time.sleep(min(int(asked) if asked.isdigit() else 60, 600))
                continue
            failed += 1
            if failed == tries:
                raise
            time.sleep(2 ** (failed - 1))


def licence_of(font: TTFont) -> str | None:
    text = " ".join(str(font["name"].getDebugName(i) or "") for i in (13, 14, 0)).lower()
    if "open font license" in text or "openfontlicense" in text or "/ofl" in text:
        return "OFL-1.1"
    if "apache" in text:
        return "Apache-2.0"
    if "ubuntu font" in text:
        return "UFL-1.0"
    if "gust" in text:
        return "GUST-FL"
    return None


def has_lowercase(font: TTFont) -> bool:
    """Whether small letters are more than small capitals."""
    glyphs, cmap = font.getGlyphSet(), font.getBestCmap()
    if any(ord(c) not in cmap for c in "aegrtEGRTxX09.,"):
        return False

    def aspect(c):
        pen = BoundsPen(glyphs)
        glyphs[cmap[ord(c)]].draw(pen)
        if pen.bounds is None:
            return 0.0, 0.0
        x0, y0, x1, y1 = pen.bounds
        return y1, y0

    # "g" goes below the line and "t" is taller than "r", unless they are capitals.
    return aspect("g")[1] < aspect("r")[1] - 0.05 * aspect("x")[0] and (
        aspect("t")[0] > 1.04 * aspect("r")[0]
    )


def google_families() -> list[dict]:
    raw = get("https://fonts.google.com/metadata/fonts").decode().lstrip(")]}'\n")
    return json.loads(raw)["familyMetadataList"]


def hindi_candidates():
    """All fonts with Devanagari, also those that look written or drawn, since there are few."""
    for f in google_families():
        if "devanagari" in f["subsets"] and f["isOpenSource"]:
            yield f["family"], f["category"], [s for s in f["fonts"] if s.rstrip("i") in ("300", "400", "500", "600", "700", "800")]


def has_devanagari(font: TTFont) -> bool:
    cmap = font.getBestCmap()
    return "GSUB" in font and all(ord(c) in cmap for c in CONSONANTS + VOWELS + SIGNS + DOTS + OTHERS if c not in "ऍऽॐ॥॰ळॅॉऑ₹")


def google_candidates():
    families = google_families()
    families.sort(key=lambda f: f["popularity"])
    display = 0
    for f in families:
        name, category = f["family"], f["category"]
        if "latin" not in f["subsets"] or not f["isOpenSource"] or SKIP.search(name):
            continue
        if category == "Handwriting":
            continue
        if category == "Display":
            display += 1
            if display > DISPLAY_LIMIT:
                continue
        # Fonts made for other scripts repeat the same few Latin designs.
        if re.match(r"Noto (Sans|Serif) (?!Display|Mono)\w", name):
            continue
        have = set(f["fonts"])
        styles = [s for s in ("400", "700", "400i", "700i") if s in have]
        if not styles:
            styles = [min(have, key=lambda s: abs(int(s.rstrip("i")) - 400))]
        yield name, category, styles


def google_urls(family, styles):
    pairs = sorted((int(s.endswith("i")), int(s.rstrip("i"))) for s in styles)
    axes = "ital,wght@" + ";".join(f"{i},{w}" for i, w in pairs)
    if not any(i for i, _ in pairs):
        axes = "wght@" + ";".join(str(w) for _, w in pairs)
    url = f"https://fonts.googleapis.com/css2?family={urllib.parse.quote_plus(family)}:{axes}"
    css = get(url).decode()
    found = re.findall(r"font-style: (\w+);\s*font-weight: (\d+);.*?url\((.*?)\)", css, re.S)
    return [(w + ("i" if s == "italic" else ""), u) for s, w, u in found]


def check(data: bytes, is_right=has_lowercase):
    font = TTFont(io.BytesIO(data), lazy=True)
    licence = licence_of(font)
    if licence is None:
        return None, "unclear licence"
    if not is_right(font):
        return None, "no plain small letters" if is_right is has_lowercase else "no whole Devanagari"
    return licence, ""


def update(path: Path):
    rows, dropped = [], []
    is_hindi = path == HINDI

    def one(family, category, style, url):
        data = get(url)
        name = re.sub(r"\W", "", family) + "-" + style + (".otf" if url.endswith("otf") else ".ttf")
        return add(name, family, category, url, data)

    def add(name, family, category, url, data):
        try:
            licence, why = check(data, has_devanagari if is_hindi else has_lowercase)
        except Exception as e:
            licence, why = None, f"damaged: {e}"
        if licence is None:
            dropped.append((name, why))
            return
        (FONTS / name).write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        rows.append([name, family, category, split_of(family), licence, digest, url])

    with ThreadPoolExecutor(12) as pool:
        lists = pool.map(lambda c: [(c[0], c[1], s, u) for s, u in google_urls(c[0], c[2])],
                         list(hindi_candidates() if is_hindi else google_candidates()))
        jobs = [pool.submit(one, *x) for found in lists for x in found]
        for job in jobs:
            job.result()
    for url, (family, pattern) in ({} if is_hindi else CTAN).items():
        archive = zipfile.ZipFile(io.BytesIO(get(url)))
        for member in archive.namelist():
            if re.fullmatch(pattern, member):
                name = Path(member).name
                add(name, family, "Serif", f"{url}#{member}", archive.read(member))
    rows.sort()
    path.write_text("\n".join("\t".join(r) for r in [COLUMNS, *rows]) + "\n")
    print(f"{len(rows)} fonts of {len({r[1] for r in rows})} families; dropped {len(dropped)}")
    for name, why in sorted(dropped):
        print("  dropped", name, why)


def fetch(path: Path):
    rows = [line.split("\t") for line in path.read_text().splitlines()[1:]]

    def good(row):
        path = FONTS / row[0]
        return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == row[5]

    missing = [r for r in rows if not good(r)]
    archives = {r[6].split("#")[0] for r in missing if "#" in r[6]}
    archives = {u: zipfile.ZipFile(io.BytesIO(get(u))) for u in archives}
    failed = []

    def one(row):
        url, _, member = row[6].partition("#")
        try:
            data = archives[url].read(member) if member else get(url)
        except Exception as e:
            failed.append((row[0], str(e)))
            return
        if hashlib.sha256(data).hexdigest() != row[5]:
            failed.append((row[0], "the file has changed at its source"))
            return
        (FONTS / row[0]).write_bytes(data)

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(one, missing))
    for name, why in failed:
        print("  FAILED", name, why)
    print(f"{len(rows) - len(failed)} of {len(rows)} fonts are in {FONTS}")
    if len(failed) > len(rows) // 20:
        sys.exit("too many fonts are missing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--hindi", action="store_true")
    FONTS.mkdir(parents=True, exist_ok=True)
    a = parser.parse_args()
    (update if a.update else fetch)(HINDI if a.hindi else LIST)
