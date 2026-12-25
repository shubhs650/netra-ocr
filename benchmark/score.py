# SPDX-License-Identifier: Apache-2.0
"""Scores the raw output that run.py kept, with each benchmark's own scorer.

usage: score.py     (with $NETRA_BENCH_HOME/venv-score/bin/python)

Writes $NETRA_BENCH_HOME/results/scores.json. A page or block that an engine failed on counts as
read empty. Ranges are 95% intervals from 1,000 random draws of the pages, with replacement.
"""

import json
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HOME = Path(os.environ.get("NETRA_BENCH_HOME", Path.home() / "netra-bench"))
RESULTS = HOME / "results"
SETS = ("omnidoc", "omnidoc-margin", "bhl", "bhl-full", "olmocr", "olmocr-full")
PARTS = ("multi_column", "long_tiny_text", "old_scans", "headers_footers")  # of olmOCR-bench
PIECES = 16
ALL_PARTS = (*PARTS, "table_tests", "arxiv_math", "old_scans_math")
sys.path += [str(HOME / "src/bhl-ocr-eval/scoring"), str(HOME / "src/OmniDocBench")]


def outputs(name: str, engine: str, results: Path = RESULTS) -> dict[str, dict]:
    lines = (results / name / f"{engine}.jsonl").read_text(encoding="utf-8").splitlines()
    return {page["id"]: page for page in map(json.loads, lines)}


def with_range(units: list, statistic) -> dict:
    """The statistic of all units, and its 95% interval over random draws of them."""
    draw = random.Random(1)
    values = sorted(statistic(draw.choices(units, k=len(units))) for _ in range(1000))
    return {"value": statistic(units), "low": values[25], "high": values[974]}


def share(units: list[tuple[float, float]]) -> float:
    return sum(part for part, _ in units) / max(sum(whole for _, whole in units), 1e-9)


def average(units: list[float]) -> float:
    return sum(units) / max(len(units), 1)


def omnidoc_pages(found: dict[str, dict], name: str) -> tuple[dict, dict]:
    """The edits and characters of each page's blocks: of all, and of those that aren't empty."""
    from rapidfuzz.distance import Levenshtein
    from utils.data_preprocess import clean_string, textblock2unicode

    truth = json.loads((HOME / f"data/{name}/truth.json").read_text())
    pages, read_only = defaultdict(list), defaultdict(list)
    for block, page in found.items():
        answer = page.get("text", "").strip()
        wanted, given = (clean_string(textblock2unicode(text)) for text in (truth[block], answer))
        edits = (Levenshtein.distance(wanted, given), max(len(wanted), len(given)))
        if edits[1] == 0:
            continue
        pages[block.split("#")[0]].append(edits)
        if answer:
            read_only[block.split("#")[0]].append(edits)
    return pages, read_only


def omnidoc(engine: str, name: str = "omnidoc") -> dict:
    """OmniDocBench's edit distance for text blocks: spaces and punctuation don't count."""
    found = outputs(name, engine)
    pages, read_only = omnidoc_pages(found, name)
    return {
        "blocks": len(found),
        "empty": sum(not page.get("text", "").strip() for page in found.values()),
        "edit_distance": with_range([share(blocks) for blocks in pages.values()], average),
        # The official script leaves out blocks that an engine returned nothing for.
        "edit_distance_official": average([share(blocks) for blocks in read_only.values()]),
        "edit_distance_all_characters": share([edits for blocks in pages.values() for edits in blocks]),
    }


def bhl_pages(found: dict[str, dict], name: str = "bhl") -> dict[str, tuple[str, tuple[int, int]]]:
    """Each page's language, and its edits and characters."""
    import gt_docling
    import gt_score

    truth = json.loads((HOME / f"data/{name}/truth.json").read_text())
    rows = {}
    for page, answer in found.items():
        right = truth[page]
        row = {
            "text": right["text"],
            "body_text": gt_docling.body_text(right["docling"]),
            "furniture_text": gt_docling.furniture_text(right["docling"]),
            "regions_json": json.dumps(gt_docling.regions(right["docling"])),
            "language": right["language"],
            "volume": right["volume"],
            "PageID": page,
        }
        score = gt_score.score_gt_row(row, answer.get("markdown", "").strip(), model="", err=False)
        counts = [score[f"cer_body_read_{kind}"] or 0 for kind in "sdih"]
        rows[page] = (right["language"], (sum(counts[:3]), counts[0] + counts[1] + counts[3]))
    return rows


def bhl(engine: str, name: str = "bhl") -> dict:
    """The BHL leaderboard's character error rate: case, ligatures and long s don't count."""
    rows = list(bhl_pages(outputs(name, engine), name).values())
    result = {"pages": len(rows), "character_error": with_range([edits for _, edits in rows], share)}
    for language in ("en", "fr", "de", "la"):
        of = [edits for found_in, edits in rows if found_in == language]
        result[f"character_error_{language}"] = with_range(of, share) if of else None
    return result


def olmocr_pages(found: dict[str, dict], part: str, piece: int = 0, pieces: int = 1) -> dict[str, tuple[int, int]]:
    """How many of each page's tests pass, and how many it has. With `pieces`, only for one page in so many."""
    from olmocr.bench.tests import load_single_test

    mine = set(sorted(found)[piece::pieces])
    pages = defaultdict(list)
    for line in (HOME / f"data/olmocr/{part}.jsonl").read_text().splitlines():
        if pieces > 1 and json.loads(line)["pdf"] not in mine:
            continue
        test = load_single_test(line)
        if test.pdf in found:
            passed, _ = test.run(found[test.pdf].get("markdown", ""))
            pages[test.pdf].append(passed)
    return {page: (sum(tests), len(tests)) for page, tests in pages.items()}


def olmocr(engine: str, name: str = "olmocr") -> dict:
    """olmOCR-bench: the share of its yes-or-no tests that pass."""
    found = outputs(name, engine)
    result = {"pages": len(found)}
    parts = PARTS if name == "olmocr" else ALL_PARTS
    # A browser sets each formula, which takes half a second of waiting, so many are at work at once.
    with ProcessPoolExecutor(PIECES) as pool:
        pieces = {part: [pool.submit(olmocr_pages, found, part, i, PIECES) for i in range(PIECES)] for part in parts}
        for part in parts:
            units = [counts for piece in pieces[part] for counts in piece.result().values()]
            result[part] = with_range(units, share) if units else None
    if name == "olmocr-full":
        result["baseline"] = olmocr_baseline(found)
        # As the official report has it: the mean of the parts, and of the check that a page gives sound text.
        parts = [result[part] for part in (*ALL_PARTS, "baseline")]
        if all(parts):
            result["overall"] = {"value": average([part["value"] for part in parts])}
    return result


def olmocr_baseline(found: dict[str, dict]) -> dict:
    """The official test for pages that no part has one for: some text, no loops, no odd characters."""
    from olmocr.bench.tests import BaselineTest, load_single_test

    has_own = set()
    for part in ALL_PARTS:
        for line in (HOME / f"data/olmocr/{part}.jsonl").read_text().splitlines():
            test = load_single_test(line)
            if test.type == "baseline":
                has_own.add(test.pdf)
    units = []
    for page, answer in found.items():
        if page not in has_own:
            test = BaselineTest(id=f"{page}_baseline", pdf=page, page=1, type="baseline")
            units.append((test.run(answer.get("markdown", ""))[0], 1))
    return with_range(units, share)


def speed() -> dict:
    """For each engine: runs by number of cores, and page times from the runs on one core."""
    result = defaultdict(lambda: {"runs": defaultdict(list), "peak_mb": 0})
    times = defaultdict(lambda: defaultdict(list))
    for file in sorted(RESULTS.glob("speed/*/*.json")):
        run = json.loads(file.read_text())
        engine = result[file.stem]
        engine["runs"][str(run["cores"])].append(run["pages_per_second"])
        engine["peak_mb"] = max(engine["peak_mb"], run["peak_mb"])
        engine["pages"] = run["pages"]
        if run["cores"] == 1:
            for page in outputs(file.parent.relative_to(RESULTS), file.stem).values():
                times[file.stem][page["id"]].append(page["ms"])
    for name, pages in times.items():
        # Each page's own median over the repeats removes pauses that another tenant causes.
        middle = sorted(sorted(of)[len(of) // 2] for of in pages.values())
        result[name]["median_ms"] = middle[len(middle) // 2]
        result[name]["p90_ms"] = middle[min(len(middle) - 1, round(len(middle) * 0.9))]
        result[name]["mean_ms"] = average(middle)
    return result


def score(job: tuple[str, str]) -> tuple[str, str, dict]:
    name, engine = job
    if name.startswith("omnidoc"):
        return name, engine, omnidoc(engine, name)
    if name.startswith("olmocr"):
        return name, engine, olmocr(engine, name)
    return name, engine, bhl(engine, name)


def main():
    jobs = [(name, file.stem) for name in SETS for file in RESULTS.glob(f"{name}/*.json")]
    scores = {name: {} for name in SETS} | {"speed": speed()}
    with ProcessPoolExecutor() as pool:
        for name, engine, result in pool.map(score, sorted(jobs)):
            scores[name][engine] = result
    for name in SETS:
        for engine, result in scores[name].items():
            run = json.loads((RESULTS / name / f"{engine}.json").read_text())
            result |= {key: run[key] for key in ("failed", "peak_mb", "pages_per_second", "date", "commit")}
    (RESULTS / "scores.json").write_text(json.dumps(scores, indent=1))
    for name in SETS:
        for engine, result in scores[name].items():
            values = [f"{key} {value['value']:.4f}" for key, value in result.items() if isinstance(value, dict)]
            print(f"{name:>14}  {engine:<20} {', '.join(values)}")


if __name__ == "__main__":
    main()
