# SPDX-License-Identifier: Apache-2.0
"""Formulas for the formula reader, from the LaTeX sources of fetch_formulas.py.

    python train/make_formulas.py check         leaves out papers that share text with a benchmark's page, by the
                                                keys of benchmark/overlap.py: formulas_excluded.txt
    python train/make_formulas.py texts         the formulas of each paper in their plain form, which KaTeX
                                                draws: DATA/formulas/texts/NAME.jsonl
    python train/make_formulas.py draw [--each 1] [--limit N] [--name drawn --seed 1]
                                                each formula drawn by LaTeX in some of our fonts, as ink:
                                                DATA/formulas/NAME/PART/NNNNN.npz, PART "train" or "test"
    python train/make_formulas.py look PART     a picture of some of them, with their LaTeX, for the eye

A paper's split in formulas_2026.tsv decides the part of its formulas, so that the test part has papers that no
training saw. A formula is drawn at a size where a line of the text around it is about 32 pixels high, as the
engine cuts its lines, give or take a third. Damage comes later, while training (train/netra/formulas.py).
"""

import argparse
import csv
import dataclasses
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from netra import latex  # noqa: E402
from netra.katex import KaTeX  # noqa: E402
from netra.paths import DATA, SOURCES  # noqa: E402

TEX = DATA / "tex"
XML = DATA / "xml"
OUT = DATA / "formulas"
LIST = SOURCES / "formulas_2026.tsv"
# The fonts of formulas, as packages of TeX Live, all of them free: see DATA_LICENSES.md.
FONTS = {
    "cm": r"\usepackage{amsmath,amssymb}",
    "lmodern": r"\usepackage{lmodern}\usepackage{amsmath,amssymb}",
    "mlmodern": r"\usepackage{mlmodern}\usepackage{amsmath,amssymb}",
    "stix2": r"\usepackage{amsmath}\usepackage{stix2}",
    "fourier": r"\usepackage{amsmath,amssymb}\usepackage{fourier}",
    "euler": r"\usepackage{tgpagella}\usepackage{amsmath,amssymb}\usepackage[euler-digits]{eulervm}",
    "concrete": r"\usepackage{ccfonts}\usepackage{amsmath,amssymb}\usepackage[euler-digits]{eulervm}",
    "cmbright": r"\usepackage{amsmath,amssymb}\usepackage{cmbright}",
    "arev": r"\usepackage{amsmath}\usepackage{arev}",
    "noto": r"\usepackage{amsmath}\usepackage{notomath}",
    "termes": r"\usepackage{tgtermes}\usepackage{amsmath,amssymb}",
    "schola": r"\usepackage{tgschola}\usepackage{amsmath,amssymb}",
    "heros": r"\usepackage{tgheros}\usepackage{amsmath,amssymb}\usepackage{sansmath}\sansmath",
}
# How often each is taken: Computer Modern and its kin are what most papers have.
SHARES = {"cm": 6, "lmodern": 3, "mlmodern": 1, "stix2": 3, "fourier": 1, "euler": 1, "concrete": 1, "cmbright": 1,
          "arev": 1, "noto": 1, "termes": 2, "schola": 1, "heros": 1}
PACKAGES = r"\usepackage{mathrsfs,bm,mathtools,cancel}"
CHUNK = 64
MARGIN = 12  # pixels of paper around each formula
LINE = 32  # pixels of a line of text, at the middle size
MOST_WIDTH, MOST_HEIGHT = 2000, 640
SHARD = 4000


EXCLUDED = SOURCES / "formulas_excluded.txt"  # papers that share text with a benchmark's page
LICENCE = re.compile(r"licen[cs]|creative commons|permits unrestricted|open access", re.I)


# Workers: a pool of concurrent.futures, since one of multiprocessing waits for ever when a worker dies.


def in_order(pool, fn, items, ahead: int):
    """fn of each item, in their order, with at most `ahead` given to the workers at a time."""
    waiting = deque()
    for item in items:
        waiting.append(pool.submit(fn, item))
        if len(waiting) >= ahead:
            yield waiting.popleft().result()
    while waiting:
        yield waiting.popleft().result()


def as_they_end(pool, fn, items, ahead: int):
    """fn of each item, in the order that they end, with at most `ahead` given to the workers at a time."""
    pending = set()
    for item in items:
        pending.add(pool.submit(fn, item))
        if len(pending) >= ahead:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
    for future in as_completed(pending):
        yield future.result()


def rows() -> list[dict]:
    left_out = set(EXCLUDED.read_text().split()) if EXCLUDED.exists() else set()
    with open(LIST) as f:
        return [r for r in csv.DictReader(f, delimiter="\t") if r["name"] not in left_out]


def words_of(one: dict) -> str | None:
    """The text of a paper without its formulas and commands, about as a page shows it."""
    try:
        if one["source"] == "pmc":
            xml = (XML / f"{one['name']}.xml").read_text(errors="replace")
            xml = re.sub(r"<(tex-math|mml:math|alternatives)\b.*?</\1>", " ", xml, flags=re.S)
            return re.sub(r"<[^>]+>", " ", xml)
        text = latex.flatten(latex.unpack(TEX / f"{one['name']}.src"))
    except (OSError, EOFError, ValueError, RecursionError):
        return None
    parts, last = [], 0
    for f in latex.formulas(text):
        if f.start >= last:
            parts.append(text[last : f.start])
            last = f.end
    text = "".join(parts) + text[last:]
    return re.sub(r"\\[a-zA-Z@]+\*?|[{}]", " ", text)


def shared_of(one: dict) -> tuple[str, list[tuple[int, int]] | None]:
    """The runs of eight words of a paper's sentences that a benchmark's page has, as (sentence, key)."""
    from netra.known import key, load, runs, says_something

    text = words_of(one)
    if text is None:
        return one["name"], None
    known = load()
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if not LICENCE.search(s)]
    found = [(i, key(run)) for i, s in enumerate(sentences) for run in runs(s) if says_something(run)]
    if not found:
        return one["name"], []
    values = np.array([k for _, k in found], np.uint64)
    at = np.minimum(np.searchsorted(known, values), len(known) - 1)
    return one["name"], [found[j] for j in np.flatnonzero(known[at] == values)]


def check(a):
    """Leaves out papers that have two sentences or more in common with a benchmark's page. A run of words that
    three papers of ours or more share with one is a set phrase, as of a publisher or a funder, and doesn't count."""
    from netra.known import FILE

    if not FILE.exists():
        sys.exit(f"{FILE} is missing: benchmark/overlap.py --keys makes it")
    todo = [r for r in rows() if (TEX / f"{r['name']}.src").exists() or (XML / f"{r['name']}.xml").exists()]
    shared, papers, counts = {}, Counter(), Counter()
    with ProcessPoolExecutor(a.cores) as pool:
        for name, found in as_they_end(pool, shared_of, todo, 8 * a.cores):
            if found is None:
                counts["unreadable"] += 1
                continue
            shared[name] = found
            papers.update({k for _, k in found})
    found = []
    for name, pairs in shared.items():
        sentences = {i for i, k in pairs if papers[k] < 3}
        counts["shared" if len(sentences) >= 2 else "one sentence" if sentences else "clean"] += 1
        if len(sentences) >= 2:
            found.append(name)
    counts["set phrases"] = sum(n >= 3 for n in papers.values())
    before = set(EXCLUDED.read_text().split()) if EXCLUDED.exists() else set()
    EXCLUDED.write_text("".join(f"{n}\n" for n in sorted(before | set(found))))
    print(dict(counts), "left out:", sorted(found))


# The plain forms -------------------------------------------------------------------------------------------------


TEX_MATH = re.compile(r"<tex-math[^>]*>(.*?)</tex-math>", re.S)
CDATA = re.compile(r"<!\[CDATA\[(.*?)\]\]>", re.S)


def tex_math(xml: str) -> list[latex.Formula]:
    """The formulas of a paper's XML from PubMed Central, whose tex-math is mostly a small LaTeX
    document with the formula between dollars."""
    found = []
    for m in TEX_MATH.finditer(xml):
        inner = CDATA.sub(lambda c: c.group(1), m.group(1))
        inner = inner.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
        if "\\begin{document}" not in inner:
            inner = "\\begin{document}" + inner
        # The element around it tells whether it stands in a line or alone, as its dollars mostly don't.
        at = m.start()
        kind = "inline" if xml.rfind("<inline-formula", 0, at) > xml.rfind("<disp-formula", 0, at) else "display"
        found += [dataclasses.replace(f, kind=kind) for f in latex.formulas(inner)]
    return found


def texts_of(one: dict) -> tuple[str, int]:
    is_xml = one["source"] == "pmc"
    path = (XML / f"{one['name']}.xml") if is_xml else (TEX / f"{one['name']}.src")
    out = OUT / "texts" / f"{one['name']}.jsonl"
    if out.exists() or not path.exists():
        return one["name"], -1
    try:
        if is_xml:
            # Their macros are those of the usual packages only.
            files, known = {}, {}
            found = tex_math(path.read_text(errors="replace"))
        else:
            files = latex.unpack(path)
            text = latex.flatten(files)
            known = latex.all_macros(files, text)
            found = latex.formulas(text)
    except (OSError, EOFError, ValueError, RecursionError):
        found = []
    counts, kinds = Counter(), {}
    for f in found:
        ts = latex.plain(f.latex, f.kind, known, f.env)
        if ts:
            s = latex.joined(ts)
            if latex.tokens(s) == ts:
                counts[s] += 1
                kinds.setdefault(s, f.kind)
    good = []
    with KaTeX() as k:
        for s, ok in zip(counts, k.check([(s, kinds[s] == "display") for s in counts])):
            if ok:
                good.append({"latex": s, "kind": kinds[s], "count": counts[s]})
    part = out.with_suffix(".part")
    part.write_text("".join(json.dumps(g) + "\n" for g in good))
    part.rename(out)
    return one["name"], len(good)


def texts(a):
    (OUT / "texts").mkdir(parents=True, exist_ok=True)
    todo = rows()
    total = Counter()
    with ProcessPoolExecutor(a.cores) as pool:
        for i, (name, n) in enumerate(as_they_end(pool, texts_of, todo, 8 * a.cores)):
            total["papers" if n >= 0 else "missing"] += 1
            total["formulas"] += max(n, 0)
            if i % 200 == 199:
                print(dict(total), flush=True)
    print(dict(total))


# Drawing ----------------------------------------------------------------------------------------------------------


def document(font: str, size: int, items: list[tuple[str, str]]) -> str:
    body = []
    for i, (s, kind) in enumerate(items):
        body.append(rf"\typeout{{NETRA {i}}}")
        if kind == "display":
            body.append(r"\begin{preview}\begin{minipage}{6.5in}\[" + s + r"\]\end{minipage}\end{preview}")
        else:
            body.append(r"\begin{preview}$" + s + r"$\end{preview}")
    body.append(rf"\typeout{{NETRA {len(items)}}}")
    return "\n".join([
        rf"\documentclass[{size}pt]{{article}}", FONTS[font], PACKAGES,
        r"\usepackage[active,tightpage]{preview}", r"\setlength\PreviewBorder{2pt}", r"\pagestyle{empty}",
        r"\begin{document}", *body, r"\end{document}", ""])


def compile_chunk(font: str, size: int, items: list[tuple[str, str]], folder: Path) -> tuple[bytes | None, set[int]]:
    """The PDF, one page for each formula, and which formulas TeX complained about."""
    (folder / "f.tex").write_text(document(font, size, items))
    try:
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "f.tex"], cwd=folder, capture_output=True,
                       timeout=60 + 2 * len(items))
    except subprocess.TimeoutExpired:
        return None, set(range(len(items)))
    log = (folder / "f.log").read_text(errors="replace") if (folder / "f.log").exists() else ""
    bad, at = set(), None
    for line in log.splitlines():
        m = re.match(r"NETRA (\d+)$", line)
        if m:
            at = int(m[1])
        elif line.startswith("!") and at is not None:
            bad.add(at)
    pdf = folder / "f.pdf"
    data = pdf.read_bytes() if pdf.exists() else None
    for name in ("f.pdf", "f.log", "f.aux"):
        (folder / name).unlink(missing_ok=True)
    return data, bad


def ink_box(ink: np.ndarray) -> tuple[int, int, int, int] | None:
    rows, cols = np.nonzero(ink.max(1) > 40)[0], np.nonzero(ink.max(0) > 40)[0]
    if len(rows) == 0:
        return None
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


def draw_chunk(job) -> list[tuple[np.ndarray, str, str, str]]:
    """Drawn formulas of one chunk: ink, LaTeX, kind and font."""
    import pypdfium2 as pdfium

    seed, font, items = job
    rng = random.Random(seed)
    size = rng.choice((10, 10, 11, 12))
    folder = Path(tempfile.mkdtemp(prefix="formulas-"))
    try:
        data, bad = compile_chunk(font, size, items, folder)
        if data is None:
            return []
        pdf = pdfium.PdfDocument(data)
        if len(pdf) != len(items):
            # A formula that broke the page count: each one alone, then.
            if len(items) == 1:
                return []
            half = len(items) // 2
            return draw_chunk((seed + 1, font, items[:half])) + draw_chunk((seed + 2, font, items[half:]))
        out = []
        baseline = size * 1.2  # points from one line to the next
        for i, (s, kind) in enumerate(items):
            if i in bad:
                continue
            line = LINE * np.exp(rng.uniform(np.log(0.72), np.log(1.4)))
            scale = line / baseline
            grey = np.asarray(pdf[i].render(scale=scale, grayscale=True).to_pil().convert("L"))
            ink = 255 - grey
            box = ink_box(ink)
            if box is None:
                continue
            top, bottom, left, right = box
            ink = ink[top:bottom, left:right]
            h, w = ink.shape
            if h + 2 * MARGIN > MOST_HEIGHT or w + 2 * MARGIN > MOST_WIDTH:
                continue
            out.append((np.pad(ink, MARGIN), s, kind, font))
        return out
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def chosen(part: str, each: int, limit: int, seed: int) -> list[tuple[str, str]]:
    """Formulas to draw, `each` times each, and short ones that are in many papers only so often."""
    names = [r["name"] for r in rows() if (r["split"] == "test") == (part == "test")]
    papers = Counter()
    kinds = {}
    for name in names:
        path = OUT / "texts" / f"{name}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            g = json.loads(line)
            papers[g["latex"]] += 1
            kinds.setdefault(g["latex"], g["kind"])
    items = []
    for s, n in papers.items():
        # Single letters are in every paper: a few of them go a long way.
        times = each if len(latex.tokens(s)) > 3 else min(each, 1 + n // 20)
        items += [(s, kinds[s])] * times
    rng = random.Random(seed)
    rng.shuffle(items)
    return items[:limit] if limit else items


def draw(a):
    for part in ("test", "train"):
        if part == "test" and a.name != "drawn":
            continue  # one test part is enough
        folder = OUT / a.name / part
        folder.mkdir(parents=True, exist_ok=True)
        items = chosen(part, a.each, a.limit if part == "train" else a.limit // 10, a.seed)
        rng = random.Random(a.seed)
        fonts = [f for f, n in SHARES.items() for _ in range(n)]
        jobs = [(a.seed * 1_000_003 + i, rng.choice(fonts), items[i : i + CHUNK]) for i in range(0, len(items), CHUNK)]
        print(f"{part}: {len(items)} formulas in {len(jobs)} chunks", flush=True)
        for left in folder.glob("*.part.npz"):
            left.unlink()  # from a stop while it was written
        done = sorted(folder.glob("*.npz"))
        # Shards are written in order, and each knows the chunk that comes after it, so a stop costs one shard.
        start = 0
        if done:
            with np.load(done[-1]) as z:
                start = int(z["next"]) if "next" in z.files else len(done) * SHARD // CHUNK
        shard, kept, t0 = [], len(done), time.time()
        with ProcessPoolExecutor(a.cores) as pool:
            for i, drawn in enumerate(in_order(pool, draw_chunk, jobs[start:], 4 * a.cores)):
                shard += drawn
                if len(shard) >= SHARD or start + i + 1 == len(jobs):
                    write_shard(folder / f"{kept:05}.npz", shard, next_chunk=start + i + 1)
                    kept += 1
                    rate = (i + 1) * CHUNK / (time.time() - t0)
                    print(f"{part}: shard {kept}, {rate:.0f} formulas a second", flush=True)
                    shard = []


def write_shard(path: Path, drawn: list[tuple[np.ndarray, str, str, str]], next_chunk: int = -1):
    """`next_chunk` is the first chunk of drawings that the shard doesn't hold, so that a stop can go on."""
    shapes = np.array([d[0].shape for d in drawn], np.int32).reshape(-1, 2)
    pixels = np.concatenate([d[0].ravel() for d in drawn]) if drawn else np.zeros(0, np.uint8)
    part = path.with_suffix(".part.npz")
    np.savez_compressed(part, pixels=pixels, shapes=shapes, latex=np.array([d[1] for d in drawn]),
                        kinds=np.array([d[2] for d in drawn]), fonts=np.array([d[3] for d in drawn]),
                        next=np.array(next_chunk))
    part.rename(path)


def read_shard(path: Path) -> list[tuple[np.ndarray, str, str]]:
    with np.load(path) as z:
        pixels, shapes, texts, kinds = z["pixels"], z["shapes"], z["latex"], z["kinds"]
    out, at = [], 0
    for (h, w), s, k in zip(shapes, texts, kinds):
        out.append((pixels[at : at + h * w].reshape(h, w), str(s), str(k)))
        at += h * w
    return out


def look(a):
    from PIL import Image, ImageDraw

    path = sorted((OUT / "drawn" / a.part).glob("*.npz"))[0]
    some = read_shard(path)[: a.count]
    width = max(i.shape[1] for i, _, _ in some) + 10
    height = sum(i.shape[0] + 16 for i, _, _ in some)
    page = Image.new("L", (min(width, 2000), height), 255)
    pen, y = ImageDraw.Draw(page), 0
    for ink, s, kind in some:
        pen.text((2, y), f"{kind}: {s[:180]}", fill=0)
        page.paste(Image.fromarray(255 - ink), (0, y + 14))
        y += ink.shape[0] + 16
    page.save(a.out)
    print(a.out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("check", "texts", "draw", "look"))
    p.add_argument("part", nargs="?", default="train")
    p.add_argument("--cores", type=int, default=os.cpu_count())
    p.add_argument("--each", type=int, default=1, help="drawings of each formula, in other fonts")
    p.add_argument("--limit", type=int, default=0, help="at most so many formulas for training, a tenth for tests")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--name", default="drawn", help="the folder, for another drawing with another --seed")
    p.add_argument("--count", type=int, default=40)
    p.add_argument("--out", default="/tmp/formulas.png")
    a = p.parse_args()
    {"check": check, "texts": texts, "draw": draw, "look": look}[a.step](a)


if __name__ == "__main__":
    main()
