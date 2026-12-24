# SPDX-License-Identifier: Apache-2.0
"""Learns how pages are built, from PDFs whose files say so.

    python train/train_structure.py look  DATA    # what the engine sees of the PDFs in DATA/pdfs
    python train/train_structure.py label DATA    # the true structure, from their tags and from DATA/xml
    python train/train_structure.py fit   DATA    # writes models/structure.ntr
    python train/train_structure.py test  DATA    # on documents that `fit` never sees

`train/fetch_pdfs.py` gets the files.
"""

import argparse
import collections
import functools
import pickle
import random
import struct
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pypdfium2

from netra import cells, jats, labels, tables
from netra.damage import damage
from netra.forest import UNIT, Forest, load_forests, relative
from netra.format import ModelFile
from netra.structure import Sheet, around_features, features, pair_features, slim, split, unit_features, units_of, with_neighbors
from netra.truth import KINDS, settle

ROOT = Path(__file__).resolve().parent.parent
MOST_PAGES = 16  # of one document
FOLDS = 3
DOUBT = 1.5 * UNIT
PAPER = 2.0  # how much a page of a paper counts, against others
SETTINGS = {
    "bagging_freq": 1, "bagging_fraction": 0.7, "feature_fraction": 0.5, "lambda_l2": 2, "max_bin": 63, "verbose": -1, "seed": 1,
    "deterministic": True, "force_row_wise": True,
}  # fmt: skip
LINES = SETTINGS | {"objective": "multiclass", "num_class": len(KINDS), "learning_rate": 0.15, "num_leaves": 31, "min_data_in_leaf": 80}
LARGE = LINES | {"num_leaves": 63}
PAIRS = SETTINGS | {"objective": "binary", "learning_rate": 0.15, "num_leaves": 63, "min_data_in_leaf": 80}
CELLS = SETTINGS | {"objective": "binary", "learning_rate": 0.12, "num_leaves": 16, "min_data_in_leaf": 40, "feature_fraction": 0.6}


def split_of(name: str) -> str:
    """A made document goes with the paper that its text is from."""
    return splits()[f"pmc-{name.split('-')[1]}" if name.startswith("made-") else name]


@functools.cache
def splits() -> dict[str, str]:
    rows = (ROOT / "train/data_sources/pdfs_2026.tsv").read_text().splitlines()[1:]
    return {row.split("\t")[0]: row.split("\t")[2] for row in rows}


def spoiled(stream: bytes, seed: str) -> bytes:
    """The page source's messages with pages that look scanned. Everything stays in its place."""
    out, at, r = [], 0, random.Random(seed)
    while at < len(stream):
        kind, _, _, width, height, stride, _, length = struct.unpack_from("<HIIIIIIQ", stream, at + 6)
        head, payload = stream[at : at + 64], stream[at + 64 : at + 64 + length]
        if kind == 1 and stride == width:
            grey = np.frombuffer(payload, np.uint8).reshape(height, width)
            payload = damage(255 - grey, r, r.uniform(0.1, 0.8)).tobytes()
        out += (head, payload)
        at += 64 + length
    return b"".join(out)


def look(data: Path, jobs: int):
    """Writes what the engine sees of each document that has a true structure."""
    (data / "look").mkdir(exist_ok=True)
    engine = next(file for file in (ROOT / "build/netra-proved", ROOT / "build/netra") if file.exists())

    def one(file: Path):
        out = data / "look" / f"{file.stem}.jsonl"
        if out.exists():
            return
        try:
            document = pypdfium2.PdfDocument(file)
        except pypdfium2.PdfiumError:
            return
        if not (data / "xml" / f"{file.stem.split('-')[-1]}.xml").exists() and not pypdfium2.raw.FPDFCatalog_IsTagged(document.raw):
            return
        pages = list(range(1, len(document) + 1))
        if len(pages) > MOST_PAGES:
            pages = pages[:6] + sorted(random.Random(file.stem).sample(pages[6:], MOST_PAGES - 6))
        source = [sys.executable, ROOT / "page-source/page_source.py", "--ocr-all", "--pages", ",".join(map(str, pages)), "--", file]
        stream = subprocess.run(source, capture_output=True).stdout
        # Every eighth document is a law, and every second one of these stays clean, too.
        number = int(file.stem.split("-")[-1]) if file.stem.startswith("made-") else 0
        if number % 2 and number % 16 != 15:
            stream = spoiled(stream, file.stem)
        command = [engine, "--models", ROOT / "models", "--cores", "1", "--format", "look"]
        run = subprocess.run(command, input=stream, capture_output=True)
        if run.returncode in (0, 3):
            out.write_bytes(run.stdout)
        else:
            print(file.stem, run.stderr[-300:])

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, sorted((data / "pdfs").glob("*.pdf"))))


def label_one(job):
    data, name, split = job
    file = data / "look" / f"{name}.jsonl"
    xml = data / "xml" / f"{name.split('-')[-1]}.xml"
    pages, grids = [], []
    if xml.exists():
        article = jats.Article(str(xml))
        for has_drawn_tables, seen, found, words in jats.pages_with_labels(article, file):
            pages.append((seen, *settle(seen, found, True, has_drawn_tables)))
            grids += [(seen, table) for table in cells.from_article(seen, article.units, words)]
    else:
        document = pypdfium2.PdfDocument(data / "pdfs" / f"{name}.pdf")
        for page, seen, found, words in labels.pages_with_labels(document, file):
            pages.append((seen, *settle(seen, found, False)))
            grids += [(seen, table) for table in cells.from_tags(seen, page, words)]
    out = []
    for seen, kinds, units in pages:
        if any(line["kind"] == 0 for line in seen["lines"]):
            sheet = Sheet(seen)
            own = features(sheet).astype(np.float32)
            out.append({"name": name, "split": split, "page": seen["page"], "kinds": kinds, "units": units, "own": own, "sheet": slim(sheet)})
    for seen, _ in grids:
        seen.pop("tiles", None)
    return out, [{"name": name, "split": split, "look": seen, "table": table} for seen, table in grids]


def label(data: Path, jobs: int):
    names = sorted(file.stem for file in (data / "look").glob("*.jsonl"))
    with ProcessPoolExecutor(jobs) as pool:
        found = list(pool.map(label_one, [(data, name, split_of(name)) for name in names], chunksize=4))
    pages, grids = ([x for one in found for x in one[k]] for k in (0, 1))
    with open(data / "labels.pkl", "wb") as f:
        pickle.dump((pages, grids), f)
    print(len(names), "documents,", len(pages), "pages,", sum(len(p["kinds"]) for p in pages), "lines,", len(grids), "tables")


def folds_of(items) -> np.ndarray:
    """All of a document goes into one part."""
    names = sorted({item["name"] for item in items})
    order = np.random.RandomState(1).permutation(len(names))
    part = {name: int(order[i]) % FOLDS for i, name in enumerate(names)}
    return np.array([part[item["name"]] for item in items])


def learn(settings, rounds, x, y, classes, weight=None):
    if weight is not None:
        weight = weight / weight.mean()
    return Forest.of(lgb.train(settings, lgb.Dataset(x, y, weight=weight), rounds), classes)


def crossed(settings, rounds, xs, ys, parts, classes, jobs, is_even=False, weights=None):
    """Scores for each item from trees that never saw its document, and trees that saw all. With
    `is_even`, a long item counts less for each of its rows than a short one. `weights` says what each row counts."""
    x, y = np.vstack(xs).astype(np.float32), np.concatenate(ys)
    weight = np.repeat([max(len(one), 1) ** (-0.5 if is_even else 0.0) for one in ys], [len(one) for one in ys])
    weight = weight if weights is None else np.concatenate(weights)
    part = np.repeat(parts, [len(one) for one in ys])
    settings = settings | {"num_threads": jobs}
    out = np.zeros((len(y), classes), np.int64)
    for k in range(FOLDS):
        use = (part != k) & (y >= 0)
        out[part == k] = learn(settings, rounds, x[use], y[use], classes, weight[use]).scores(x[part == k])
    ends = np.cumsum([len(one) for one in ys])[:-1]
    forest = learn(settings, rounds, x[y >= 0], y[y >= 0], classes, weight[y >= 0])
    return np.split(out, ends), forest


def same_unit(page) -> np.ndarray:
    """For each two body lines that follow each other whether they are in one unit, or -1."""
    a, b = page["sheet"].body[:-1], page["sheet"].body[1:]
    kinds, units = page["kinds"], page["units"]
    is_unknown = (kinds[a] < 0) | (kinds[b] < 0) | (units[a] < 0) & (units[b] < 0)
    return np.where(is_unknown, -1, units[a] == units[b])


def doubt(pages, jobs: int) -> None:
    """Forgets labels from tagged PDFs that are most likely wrong. Many programs tag a bold heading
    as a paragraph, or a whole section as one. The papers and the made documents say what is right:
    rules learned from them have to find a label possible. That's only asked of paragraphs and
    headings, because the lists, tables and notes of reports often look unlike those of papers."""
    is_sure = [page["name"].startswith(("pmc-", "made-")) for page in pages]
    xs = [with_neighbors(p["own"], p["sheet"].links) for p in pages]
    sure = [(p, x) for p, x, is_ in zip(pages, xs, is_sure) if is_]
    x, y = np.vstack([x for _, x in sure]), np.concatenate([p["kinds"] for p, _ in sure])
    kinds = learn(LINES | {"num_threads": jobs}, 30, x[y >= 0], y[y >= 0], len(KINDS))
    guesses = [relative(kinds.scores(x)) for x in xs]
    pairs = [pair_features(p["sheet"], p["own"], g) for p, g in zip(pages, guesses)]
    x = np.vstack([x for x, is_ in zip(pairs, is_sure) if is_])
    y = np.concatenate([same_unit(p) for p, _ in sure])
    joins = learn(PAIRS | {"num_threads": jobs}, 60, x[y >= 0], y[y >= 0], 1)
    counts = np.zeros(4, int)
    for page, x, guess, is_ in zip(pages, pairs, guesses, is_sure):
        page["joins"] = same_unit(page)
        if is_:
            continue
        own = page["kinds"]
        is_open = (own == KINDS.index("text")) | (own == KINDS.index("heading"))
        is_wrong = is_open & (guess[np.arange(len(own)), own] < -DOUBT)
        score = joins.scores(x)[:, 0]
        is_known = page["joins"] >= 0
        body = page["sheet"].body
        is_torn = is_known & is_open[body[:-1]] & is_open[body[1:]] & (np.where(page["joins"] == 1, score, -score) < -DOUBT)
        counts += (is_wrong.sum(), (own >= 0).sum(), is_torn.sum(), is_known.sum())
        page["kinds"] = np.where(is_wrong, -1, own)
        page["joins"] = np.where(is_torn, -1, page["joins"])
    print("of the tagged PDFs, %d of %d kinds and %d of %d joints are left out" % tuple(counts))


def most_common(kinds) -> int:
    """The kind of most lines whose kind is known, or -1."""
    counts = np.bincount(kinds[kinds >= 0], minlength=1)
    return int(counts.argmax()) if counts.any() else -1


def fit(data: Path, jobs: int):
    with open(data / "labels.pkl", "rb") as f:
        pages, grids = pickle.load(f)
    pages = [page for page in pages if page["split"] == "train"]
    doubt(pages, jobs)
    parts = folds_of(pages)
    ys = [np.where(np.isin(np.arange(len(p["kinds"])), p["sheet"].body), p["kinds"], -1) for p in pages]
    model = ModelFile()
    # There are far fewer papers than made documents, but they are real.
    counts = [PAPER if p["name"].startswith("pmc-") else 1.0 for p in pages]
    lines = [np.full(len(y), count) for y, count in zip(ys, counts)]

    xs = [with_neighbors(p["own"], p["sheet"].links) for p in pages]
    scores, first = crossed(LINES, 40, xs, ys, parts, len(KINDS), jobs, weights=lines)
    report("first", scores, ys, pages)
    first_guesses = [relative(s) for s in scores]
    xs = [with_neighbors(p["own"], p["sheet"].links, g) for p, g in zip(pages, first_guesses)]
    scores, second = crossed(LARGE, 40, xs, ys, parts, len(KINDS), jobs, weights=lines)
    report("second", scores, ys, pages)
    guesses = [relative(s) for s in scores]
    xs = [pair_features(p["sheet"], p["own"], g) for p, g in zip(pages, guesses)]
    joins = [p["joins"] for p in pages]
    lines = [np.full(len(y), count) for y, count in zip(joins, counts)]
    scores, pairs = crossed(PAIRS, 80, xs, joins, parts, 1, jobs, weights=lines)
    known = np.concatenate(joins) >= 0
    print("pairs %.4f" % ((np.concatenate(scores)[:, 0] > 0) == np.concatenate(joins))[known].mean())
    xs = [np.hstack([x, around_features(p["sheet"], g, s[:, 0])]) for p, x, g, s in zip(pages, xs, guesses, scores)]
    scores, units = crossed(PAIRS, 60, xs, joins, parts, 1, jobs, weights=lines)
    print("units %.4f" % ((np.concatenate(scores)[:, 0] > 0) == np.concatenate(joins))[known].mean())
    # A unit is of the kind that most of its lines are. Long ones count more, or large tables get lost.
    some = [i for i, p in enumerate(pages) if len(p["sheet"].body)]
    found = [split(pages[i]["sheet"].body, scores[i][:, 0]) for i in some]
    ys = [np.array([most_common(pages[i]["kinds"][unit]) for unit in own]) for i, own in zip(some, found)]
    xs = [unit_features(pages[i]["sheet"], pages[i]["own"], guesses[i], own) for i, own in zip(some, found)]
    weights = [np.array([counts[i] * len(unit) ** 0.25 for unit in own]) for i, own in zip(some, found)]
    scores, kinds = crossed(LINES, 40, xs, ys, parts[some], len(KINDS), jobs, weights=weights)
    known = np.concatenate(ys) >= 0
    print("kinds %.4f" % (np.concatenate(scores).argmax(1) == np.concatenate(ys))[known].mean())
    for name, forest in (("first", first), ("second", second), ("pairs", pairs), ("units", units), ("kinds", kinds)):
        model.tensors |= forest.tensors(name)
    fit_tables([g for g in grids if g["split"] == "train"], model, jobs)
    model.texts["kinds"] = " ".join(KINDS)
    model.write(ROOT / "models/structure.ntr")


def true_rows(bands, table) -> list[int]:
    """The row of each band, or -1."""
    rows = []
    for band in bands:
        spots = [table.words.get((w.line, w.at)) for w in band.words]
        spots = [s for s in spots if s]
        # A cell over several rows says little about where a band is.
        some = [s.row for s in spots if s.rows == 1] or [s.row for s in spots]
        rows.append(collections.Counter(some).most_common(1)[0][0] if some else -1)
    return rows


def true_cells(bands, table) -> tuple[dict, set]:
    """The text of each cell, and the words in them. Words that aren't in the file, because the engine
    has misread them, go with the ones beside them."""
    texts, known = collections.defaultdict(str), set()
    for band in bands:
        words = band.words
        spots = [table.words.get((w.line, w.at)) for w in words]
        for order, step in ((range(1, len(words)), -1), (range(len(words) - 2, -1, -1), 1)):
            for i in order:
                near = max(words[i].x0 - words[i + step].x1, words[i + step].x0 - words[i].x1) < 0.8 * band.height
                spots[i] = spots[i] or (spots[i + step] if near else None)
        for word, spot in zip(words, spots):
            if spot:
                texts[spot] += word.text
                known.add((word.line, word.at))
    return {(spot.row, spot.column): (text, spot.rows, spot.columns) for spot, text in texts.items()}, known


def found_cells(grid, known) -> dict:
    """The same for a table that was found. Nobody knows where the other words belong."""
    texts = {(c.row, c.column): ("".join(w.text for w in c.words if (w.line, w.at) in known), c.rows, c.columns) for c in grid.cells}
    return {place: cell for place, cell in texts.items() if cell[0]}


def compared(grid, bands, table) -> tuple[dict, dict]:
    true, known = true_cells(bands, table)
    return found_cells(grid, known), true


def score_tables(pairs) -> str:
    """Of cells beside and below each other, as in the ICDAR 2013 competition on tables."""
    counts, right, whole = np.zeros(3), 0, 0
    for found, true in pairs:
        a, b = tables.neighbors_in(found), tables.neighbors_in(true)
        same = sum((a & b).values())
        counts += (same, sum(a.values()), sum(b.values()))
        whole += a == b
        right += max(c + s[2] for (_, c), s in found.items()) == max(c + s[2] for (_, c), s in true.items())
    same, said, true = counts
    numbers = (same / said, same / true, 2 * same / (said + true), right / len(pairs), whole / len(pairs))
    return "P %.3f  R %.3f  F %.3f, right number of columns %.3f, all right %.3f" % numbers


def prepare_table(item):
    bands = tables.bands_of(item["look"], item["table"].lines)
    gaps = tables.gaps_of(bands)
    if len(bands) < 2 or not gaps or len(gaps) > 5000:
        return None
    spots = [[item["table"].words.get((w.line, w.at)) for w in bands[g.band].words[g.after : g.after + 2]] for g in gaps]
    is_border = np.array([-1 if a is None or b is None else a.column != b.column for a, b in spots])
    return bands, gaps, tables.gap_features(bands, gaps, item["look"]["rules"]), is_border, true_rows(bands, item["table"])


def fit_tables(items, model, jobs):
    with ProcessPoolExecutor(jobs) as pool:
        ready = list(pool.map(prepare_table, items, chunksize=8))
    items, ready = zip(*((i, r) for i, r in zip(items, ready) if r))
    parts = folds_of(items)
    bands, gaps, xs, borders, rows = zip(*ready)
    scores, gap_trees = crossed(CELLS, 80, xs, borders, parts, 1, jobs)
    known = np.concatenate(borders) >= 0
    print("gaps  %.4f" % ((np.concatenate(scores)[:, 0] > 0) == np.concatenate(borders))[known].mean())
    # The other rules learn from what the first one says.
    pieces = [tables.pieces_by(b, g, s[:, 0] > 0) for b, g, s in zip(bands, gaps, scores)]
    rules = [item["look"]["rules"] for item in items]
    xs = looks = [tables.row_features(b, p, len(cuts) + 1, r) for b, (cuts, p), r in zip(bands, pieces, rules)]
    joins = [np.array([-1 if a < 0 or b < 0 else a == b for a, b in zip(r, r[1:])]) for r in rows]
    scores, row_trees = crossed(CELLS, 80, xs, joins, parts, 1, jobs, is_even=True)
    known = np.concatenate(joins) >= 0
    print("rows  %.4f" % ((np.concatenate(scores)[:, 0] > 0) == np.concatenate(joins))[known].mean())
    xs = [tables.again_features(x, s[:, 0]) for x, s in zip(xs, scores)]
    scores, again_trees = crossed(CELLS, 60, xs, joins, parts, 1, jobs, is_even=True)
    print("again %.4f" % ((np.concatenate(scores)[:, 0] > 0) == np.concatenate(joins))[known].mean())
    xs, heads = [], []
    for item, b, (cuts, p), r, rule in zip(items, bands, pieces, rows, rules):
        own = tables.rows_by([x == y for x, y in zip(r, r[1:])])
        votes = collections.defaultdict(list)
        for spot in item["table"].words.values():
            votes[spot.row].append(spot.is_head)
        has_heads = any(map(np.mean, votes.values()))
        xs.append(tables.head_features(b, p, own, len(cuts) + 1, rule))
        heads.append(np.array([np.mean(votes[r[row[0]]]) > 0.5 if has_heads and r[row[0]] in votes else -1 for row in own]))
    head_scores, head_trees = crossed(CELLS, 40, xs, heads, parts, 1, jobs)
    known = np.concatenate(heads) >= 0
    print("heads %.4f" % ((np.concatenate(head_scores)[:, 0] > 0) == np.concatenate(heads))[known].mean())
    grids = [
        tables.grid_of(b, p, own := tables.rows_by(tables.keep_apart(x, s[:, 0])), [False] * len(own), cuts, rule)
        for b, (cuts, p), x, s, rule in zip(bands, pieces, looks, scores, rules)
    ]  # fmt: skip
    print(len(items), "tables:", score_tables([compared(g, b, i["table"]) for g, b, i in zip(grids, bands, items)]))
    for name, forest in (("gaps", gap_trees), ("rows", row_trees), ("again", again_trees), ("heads", head_trees)):
        model.tensors |= forest.tensors(name)


def score_units(pages, results) -> None:
    """How many units have exactly their lines and their kind. Lines without a known kind don't count."""
    said, true, both = (collections.Counter() for _ in range(3))
    right = count = 0
    for page, units in zip(pages, results):
        kinds, of = page["kinds"], page["units"]
        body = set(page["sheet"].body.tolist())
        truth = collections.defaultdict(list)
        for i in sorted(body):
            if of[i] >= 0 and kinds[i] >= 0:
                truth[of[i]].append(i)
        found = {}
        for kind, unit in units:
            known = kinds[unit][kinds[unit] >= 0]
            right, count = right + (known == kind).sum(), count + len(known)
            said[kind] += len(known) > 0
            found[tuple(i for i in unit if kinds[i] >= 0)] = kind
        for unit in truth.values():
            kind = collections.Counter(kinds[unit].tolist()).most_common(1)[0][0]
            true[kind] += 1
            both[kind] += found.get(tuple(unit)) == kind
    print("%d pages, %d lines, %.4f of their kinds are right. Whole units:" % (len(pages), count, right / count))
    for k, kind in enumerate(KINDS):
        if true[k] and kind != "loose":
            print("  %-9s%6d  P %.3f  R %.3f" % (kind, true[k], both[k] / max(said[k], 1), both[k] / true[k]))


def test(data: Path, jobs: int):
    forests = load_forests(ROOT / "models/structure.ntr")
    with open(data / "labels.pkl", "rb") as f:
        pages, grids = pickle.load(f)
    pages = [page for page in pages if page["split"] == "test"]
    results = [units_of(page["sheet"], page["own"], forests) for page in pages]
    for source in ("", *sorted({page["name"].split("-")[0] for page in pages})):
        some = [(p, r) for p, r in zip(pages, results) if p["name"].startswith(source)]
        print(source or "all", end=": ")
        score_units(*zip(*some))
    pairs = []
    for item in (g for g in grids if g["split"] == "test"):
        grid = tables.find_grid(item["look"], item["table"].lines, forests)
        if grid:
            bands = tables.bands_of(item["look"], item["table"].lines)
            pairs.append(compared(grid, bands, item["table"]))
    print(len(pairs), "tables:", score_tables(pairs))


def report(name, scores, ys, pages):
    said, true = np.concatenate(scores).argmax(1), np.concatenate(ys)
    known = true >= 0
    print(name, "%.4f of lines are right" % (said == true)[known].mean())
    source = np.repeat([page["name"].split("-")[0] for page in pages], [len(y) for y in ys])
    print("  " + ", ".join("%s %.4f" % (s, (said == true)[known & (source == s)].mean()) for s in np.unique(source[known])))
    for k, kind in enumerate(KINDS):
        both = ((said == k) & (true == k)).sum()
        print("  %-9s%7d  P %.3f  R %.3f" % (kind, (true == k).sum(), both / max(((said == k) & known).sum(), 1), both / max((true == k).sum(), 1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["look", "label", "fit", "test"])
    parser.add_argument("data", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    arguments = parser.parse_args()
    {"look": look, "label": label, "fit": fit, "test": test}[arguments.step](arguments.data, arguments.jobs)
