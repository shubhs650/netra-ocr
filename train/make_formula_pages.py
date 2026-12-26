# SPDX-License-Identifier: Apache-2.0
"""Pages of arXiv papers of 2026 with the place of each formula on them, for the page network and the formula reader.

    python train/make_formula_pages.py [--count N] [--workers 4] [--pages 8]

Each paper from fetch_formulas.py is compiled twice by pdflatex. In one, each formula has a color of its own and
is drawn without smoothing, so that its pixels tell where it is. The other is the same in black, the page as
anybody sees it. A color makes no space, so both have the same layout, which the script checks for each page:
drawn without smoothing, too, both have ink in the same pixels.

    DATA/regions/arxiv-math(-test)/PAPER-PAGE.npz    for the page network (netra/regions.py): formulas inside a
                                                     line as "inline", one box for each line that one spans, and
                                                     those that stand alone as "formula", without their number
    DATA/formulas/pages/PART/PAPER.npz               the picture of each formula with its plain LaTeX, a third set
                                                     beside the drawn ones (train_formula.py --mix pages=..)

Math that no formula of ours holds, as from a macro with dollars in it, has a color of its own too, and becomes a
region of no kind: it counts neither for nor against the network. A paper's split in formulas_2026.tsv decides
its part, as for the drawn formulas. It goes on after a stop.
"""

import argparse
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from netra import latex  # noqa: E402
from netra.paths import DATA  # noqa: E402

TEX = DATA / "tex"
REGIONS = DATA / "regions"
PAGES = DATA / "formulas" / "pages"
DPI = 200
KNOWN = ("formula", "inline")
LEVELS = 254  # of green and of blue for the colors of formulas; 0 is black, and 255 is for other math
OTHER = (0, 255, 255)
# Pixels at 200 dpi. Lines of text are about 33 apart, and raised and lowered signs move by up to 10.
LOWER = 15  # the middles of two lines of a formula are further apart
SIDE = 40  # the part of a formula in the next line starts and ends further left than the part above
MARGIN = 12  # pixels of the page around the picture of a formula, as make_formulas.py has
MOST_WIDTH, MOST_HEIGHT = 2000, 640
SAME = 0.995  # share of the pixels with ink in either drawing of a page that have ink in both

# Put before \begin{document}. COLOR is the command that each formula gets, with its green and blue.
PREAMBLE = r"""
\makeatletter
\RequirePackage{xcolor}
\newif\ifnetra@in
\DeclareRobustCommand\netraC[2]{\netra@intrue\color[RGB]{0,COLOR}}
\def\netra@other{\ifnetra@in\else\color[RGB]{OTHER}\fi}
\AtBeginDocument{%
  \everymath\expandafter{\the\everymath\netra@other}%
  \everydisplay\expandafter{\the\everydisplay\netra@other}%
  \@ifpackageloaded{hyperref}{\hypersetup{hidelinks}}{}%
  \def\@eqnnum{{\normalfont\color{black}(\theequation)}}%
  \@ifpackageloaded{amsmath}{\def\maketag@@@#1{\hbox{\color{black}\m@th\normalfont#1}}}{}%
}
\makeatother
"""


def preamble(is_colored: bool) -> str:
    color, other = ("#1,#2", "0,255,255") if is_colored else ("0,0", "0,0,0")
    return PREAMBLE.replace("COLOR", color).replace("OTHER", other)


def color_of(i: int) -> tuple[int, int]:
    return 1 + i // LEVELS, 1 + i % LEVELS


def marked(text: str, found: list, is_colored: bool) -> str | None:
    """The paper with each formula in a group with its color, or None if it has no body."""
    at = text.find("\\begin{document}")
    if at < 0:
        return None
    parts, last = [], 0
    for i, f in enumerate(found):
        if f.start < last or f.start < at:
            continue
        g, b = color_of(i)
        parts += [text[last : f.start], f"{{\\netraC{{{g}}}{{{b}}}", text[f.start : f.end], "}"]
        last = f.end
    body = "".join(parts) + text[last:]
    at = body.find("\\begin{document}")
    return body[:at] + preamble(is_colored) + body[at:]


def compile_pdf(folder: Path, name: str, text: str) -> Path | None:
    (folder / f"{name}.tex").write_text(text)
    try:
        subprocess.run(["pdflatex", "-interaction=batchmode", f"{name}.tex"], cwd=folder,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=150)
    except subprocess.TimeoutExpired:
        return None
    pdf = folder / f"{name}.pdf"
    return pdf if pdf.exists() and pdf.stat().st_size > 0 else None


def pieces(ys: np.ndarray, xs: np.ndarray, split: bool) -> list[tuple[int, int, int, int]]:
    """Boxes of pixels: one, or for a formula inside lines one for each line that it is in."""
    import cv2

    x0, y0 = int(xs.min()), int(ys.min())
    if not split:
        return [(x0, y0, int(xs.max()) + 1, int(ys.max()) + 1)]
    mask = np.zeros((int(ys.max()) - y0 + 1, int(xs.max()) - x0 + 1), np.uint8)
    mask[ys - y0, xs - x0] = 1
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for line in lines_of(list(range(1, count)), centers[:, 1], stats):
        left, top = min(stats[k, 0] for k in line), min(stats[k, 1] for k in line)
        right, bottom = max(stats[k, 0] + stats[k, 2] for k in line), max(stats[k, 1] + stats[k, 3] for k in line)
        out.append((x0 + int(left), y0 + int(top), x0 + int(right), y0 + int(bottom)))
    return out


def lines_of(parts: list[int], middles: np.ndarray, stats: np.ndarray) -> list[list[int]]:
    """The pieces of a formula on each line, top first. A formula that goes on in the next line has a lower
    part, which starts and ends further left, and the widest gap between the middles of its pieces parts them."""
    if len(parts) < 2:
        return [parts]
    order = sorted(parts, key=lambda k: middles[k])
    j = int(np.argmax(np.diff([middles[k] for k in order])))
    upper, lower = order[: j + 1], order[j + 1 :]

    def middle(ks):
        return np.average([middles[k] for k in ks], weights=[stats[k, 4] for k in ks])

    def ends(ks):
        return min(stats[k, 0] for k in ks), max(stats[k, 0] + stats[k, 2] for k in ks)

    (upper_left, upper_right), (lower_left, lower_right) = ends(upper), ends(lower)
    if middle(lower) - middle(upper) > LOWER and upper_left - lower_left > SIDE and upper_right - lower_right > SIDE:
        return lines_of(upper, middles, stats) + lines_of(lower, middles, stats)
    return [parts]


def others(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Boxes around the pixels of math that no formula of ours holds."""
    import cv2

    grown = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(grown)
    return [(int(x) + 4, int(y) + 4, int(x + w) - 4, int(y + h) - 4) for x, y, w, h, _ in stats[1:count]]


def paper(job) -> tuple[str, Counter, list]:
    """Saves the pages of one paper, and gives what it counted and the pictures of its formulas."""
    import cv2
    import pypdfium2

    from netra.fastpage import FastPage
    from netra.katex import KaTeX
    from netra.regions import page_input, save

    row, most_pages = job
    cv2.setNumThreads(1)
    name, counts, crops = row["name"], Counter(), []
    is_test = row["split"] == "test"
    out = REGIONS / ("arxiv-math-test" if is_test else "arxiv-math")
    r = random.Random(name)
    try:
        files = latex.unpack(TEX / f"{name}.src")
        main = latex.main_name(files)
        text = latex.flatten(files)
        known = latex.all_macros(files, text)
        found = latex.formulas(text)
    except (OSError, EOFError, ValueError, RecursionError):
        return name, Counter(broken=1), []
    if not main or not found or len(found) > LEVELS * LEVELS:
        return name, Counter(no_formulas=1), []
    plain = []
    for f in found:
        ts = latex.plain(f.latex, f.kind, known, f.env)
        plain.append(latex.joined(ts) if ts and latex.tokens(latex.joined(ts)) == ts else None)
    with tempfile.TemporaryDirectory(prefix="formula-pages-") as folder:
        folder = Path(folder)
        for file, data in files.items():
            if ".." in Path(file).parts or Path(file).is_absolute():
                continue
            path = folder / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        where = (folder / main).parent
        pdfs = [compile_pdf(where, f"netra-{kind}", marked(text, found, kind == "color") or "") for kind in ("color", "black")]
        if None in pdfs:
            return name, Counter(not_compiled=1), []
        color, black = (pypdfium2.PdfDocument(pdf) for pdf in pdfs)
        if len(color) != len(black):
            return name, Counter(other_layout=1), []
        pages = []
        for k in range(len(color)):
            rgb = color[k].render(scale=DPI / 72, no_smoothtext=True, no_smoothpath=True, no_smoothimage=True,
                                  draw_annots=False, rev_byteorder=True).to_numpy()[:, :, :3]
            is_formula = (rgb[:, :, 0] == 0) & ((rgb[:, :, 1] > 0) | (rgb[:, :, 2] > 0))
            if is_formula.any():
                pages.append((k, rgb, is_formula))
        r.shuffle(pages)
        found_on = Counter()
        for k, rgb, is_formula in sorted(pages[:most_pages], key=lambda p: p[0]):
            grey = black[k].render(scale=DPI / 72, grayscale=True, draw_annots=False).to_numpy()
            grey = np.ascontiguousarray(grey[:, :, 0] if grey.ndim == 3 else grey)
            sharp = black[k].render(scale=DPI / 72, no_smoothtext=True, no_smoothpath=True, no_smoothimage=True,
                                    draw_annots=False, rev_byteorder=True).to_numpy()[:, :, :3]
            if grey.shape != rgb.shape[:2] or sharp.shape != rgb.shape:
                counts["other_size"] += 1
                continue
            # Pictures have the same colors in both drawings, and math is black in the other one.
            is_formula &= (sharp == 0).all(axis=2)
            if not is_formula.any():
                counts["pictures_only"] += 1
                continue
            # Unsmoothed, both drawings have ink in the same pixels. The colors of math are light, but ink.
            luminance = np.float32([0.299, 0.587, 0.114])
            a = sharp @ luminance < 128
            b = (rgb @ luminance < 128) | is_formula
            if (a & b).sum() < SAME * (a | b).sum():
                counts["other_layout"] += 1
                continue
            ys, xs = np.nonzero(is_formula)
            g, b = rgb[ys, xs, 1].astype(np.int64), rgb[ys, xs, 2].astype(np.int64)
            is_other = (g == OTHER[1]) & (b == OTHER[2])
            ids = (g - 1) * LEVELS + (b - 1)
            boxes, kinds = [], []
            mask = np.zeros(grey.shape, bool)
            mask[ys[is_other], xs[is_other]] = True
            for box in others(mask):
                boxes.append(box)
                kinds.append(None)
            keep = ~is_other & (ids >= 0) & (ids < len(found))
            ys, xs, ids = ys[keep], xs[keep], ids[keep]
            order = np.argsort(ids, kind="stable")
            ys, xs, ids = ys[order], xs[order], ids[order]
            starts = np.flatnonzero(np.r_[True, np.diff(ids) != 0]) if len(ids) else np.zeros(0, np.int64)
            for start, end in zip(starts, np.r_[starts[1:], len(ids)]):
                i = int(ids[start])
                kind = "inline" if found[i].kind == "inline" else "formula"
                own = pieces(ys[start:end], xs[start:end], kind == "inline")
                boxes += own
                kinds += [kind] * len(own)
                counts[kind] += len(own)
                found_on[i] += 1
                x0, y0, x1, y1 = own[0]
                if len(own) == 1 and plain[i] and found_on[i] == 1:
                    h, w = y1 - y0 + 2 * MARGIN, x1 - x0 + 2 * MARGIN
                    if h <= MOST_HEIGHT and w <= MOST_WIDTH and y0 >= MARGIN and x0 >= MARGIN:
                        picture = 255 - grey[y0 - MARGIN : y1 + MARGIN, x0 - MARGIN : x1 + MARGIN]
                        if picture.shape == (h, w):
                            # Only the formula's own ink, and its smooth edges, as the engine cuts it.
                            mine = np.zeros((h, w), np.uint8)
                            mine[ys[start:end] - (y0 - MARGIN), xs[start:end] - (x0 - MARGIN)] = 1
                            mine = cv2.dilate(mine, np.ones((5, 5), np.uint8))
                            crops.append((picture * mine, plain[i], found[i].kind))
            # Clean: the page network's training adds damage of its own.
            image, frame = page_input(FastPage(grey, DPI))
            if image.size == 0:
                continue
            boxes = (np.array(boxes, np.float32).reshape(-1, 4) - [frame.ox, frame.oy] * 2) / frame.ux
            save(out / f"{name}-{k + 1}.npz", image, boxes, kinds, KNOWN)
            counts["pages"] += 1
    # Only what KaTeX draws, as for the drawn formulas.
    if crops:
        with KaTeX() as k:
            good = k.check([(s, kind == "display") for _, s, kind in crops])
        crops = [c for c, ok in zip(crops, good) if ok]
    counts["pictures"] += len(crops)
    return name, counts, crops


def main():
    from make_formulas import as_they_end, write_shard
    from make_formulas import rows as all_rows

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, default=0, help="papers, of those whose sources are there")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--pages", type=int, default=8, help="of one paper, those with formulas")
    a = p.parse_args()
    if not shutil.which("pdflatex"):
        sys.exit("pdflatex is missing")
    # Without the papers that share text with a benchmark's page (make_formulas.py check).
    rows = [r for r in all_rows() if r["source"] == "arxiv" and (TEX / f"{r['name']}.src").exists()]
    rows = sorted(rows, key=lambda r: r["name"])[: a.count or None]
    for folder in (REGIONS / "arxiv-math", REGIONS / "arxiv-math-test", PAGES / "train", PAGES / "test"):
        folder.mkdir(parents=True, exist_ok=True)
    part_of = lambda r: "test" if r["split"] == "test" else "train"
    # A paper is done once its file of pictures is there, which may have none.
    todo = [r for r in rows if not (PAGES / part_of(r) / f"{r['name']}.npz").exists()]
    parts = {r["name"]: part_of(r) for r in rows}
    total, started = Counter(), time.time()
    # In the order that they end, so that a slow paper doesn't keep the others' pictures waiting.
    with ProcessPoolExecutor(a.workers) as pool:
        for i, (name, counts, crops) in enumerate(as_they_end(pool, paper, [(r, a.pages) for r in todo], 2 * a.workers)):
            total += counts
            total["papers"] += 1
            write_shard(PAGES / parts[name] / f"{name}.npz", [(*c, "page") for c in crops])
            if i % 20 == 19 or i + 1 == len(todo):
                rate = (i + 1) / (time.time() - started) * 3600
                print(f"{i + 1} of {len(todo)} papers, {rate:.0f} an hour:", dict(total), flush=True)
    print(dict(total))


if __name__ == "__main__":
    main()
