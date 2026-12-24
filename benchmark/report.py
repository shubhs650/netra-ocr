# SPDX-License-Identifier: Apache-2.0
"""Writes the tables of docs/BENCHMARK.md from scores.json.

usage: report.py     (after score.py; any Python 3.11 or later)
"""

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("NETRA_BENCH_HOME", Path.home() / "netra-bench")) / "results"
REPORT = ROOT / "docs/BENCHMARK.md"

# Name, version as it was run, and licence of the weights.
ENGINES = {
    "netra": ("**Netra**", "`build/netra-proved-wide`, for AVX-512 VNNI", "Apache 2.0"),
    "netra-avx2": ("**Netra on AVX2**", "`build/netra-proved`, for any CPU with AVX2", "Apache 2.0"),
    "netra-unproved": ("Netra, unproved", "`build/netra`, without the proved kernels", "Apache 2.0"),
    "indra-tiny": ("Indra Tiny", "indra-ocr 1.3.1, models v1", "Apache 2.0"),
    "indra": ("Indra", "indra-ocr 1.3.1, models v1.2.0", "Modified OpenRAIL-M"),
    "indra-no-math": ("Indra, no formulas", "the same with math off", "Modified OpenRAIL-M"),
    "ocria-nano-1": ("OCRia-nano-1", "models 1.0.1 in LiteParse 2.22.0", "Modified OpenRAIL"),
    "ocria-nano-1.5": ("OCRia-nano-1.5", "models 1.5.2 in LiteParse 2.26.0", "Modified OpenRAIL"),
    "tesseract": ("Tesseract", "5.5.6, tessdata_fast", "Apache 2.0"),
    "tesseract-best": ("Tesseract, best models", "5.5.6, tessdata_best", "Apache 2.0"),
    "ppocr-tiny": ("PP-OCRv6 tiny", "RapidOCR 3.10.1 with ONNX Runtime", "Apache 2.0"),
    "ppocr-small": ("PP-OCRv6 small", "RapidOCR 3.10.1 with OpenVINO", "Apache 2.0"),
}


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def percent(score: dict | None, digits: int = 1) -> str:
    """A share with its 95% range, such as 5.4 (4.1 to 6.9)."""
    if not score:
        return ""
    value, low, high = (f"{100 * score[key]:.{digits}f}" for key in ("value", "low", "high"))
    return f"{value} ({low} to {high})"


def engines(scores: dict, key) -> list[str]:
    return sorted((name for name in ENGINES if name in scores), key=lambda name: key(scores[name]))


def middle(values: list[float]) -> float:
    return sorted(values)[len(values) // 2]


def speed(scores: dict) -> str:
    cores = sorted({int(count) for engine in scores.values() for count in engine["runs"]})
    rows = []
    for name in engines(scores, lambda score: score.get("median_ms", 1e9)):
        score = scores[name]
        rates = {count: middle(score["runs"][str(count)]) for count in cores if str(count) in score["runs"]}
        most = max(rates)
        rows.append(
            [ENGINES[name][0], f"{score['median_ms']:.0f}", f"{score['p90_ms']:.0f}"]
            + [f"{rates[count]:.2f}" if count in rates else "" for count in cores]
            + [f"{100 * rates[most] / rates[1] / most:.0f}%", f"{score['peak_mb']:.0f}"]
        )
    head = ["Engine", "Median ms a page", "90th percentile ms"]
    head += [f"Pages/s, {count} core{'s' * (count > 1)}" for count in cores]
    return table(head + [f"Scaling to {cores[-1]}", "Peak MB a worker"], rows)


def omnidoc(cut: dict, margin: dict) -> str:
    """Each engine counts with the better of its two runs."""

    def distance(score: dict | None) -> float:
        return score["edit_distance"]["value"] if score else 1.0

    better = {name: min(cut.get(name), margin.get(name), key=distance) for name in cut | margin}
    rows = []
    for name in engines(better, distance):
        value = better[name]["edit_distance"]
        rows.append([
            ENGINES[name][0],
            f"{value['value']:.3f} ({value['low']:.3f} to {value['high']:.3f})",
            *(f"{distance(run[name]):.3f}" if name in run else "" for run in (cut, margin)),
            f"{better[name]['edit_distance_all_characters']:.3f}",
            str(better[name]["empty"]),
        ])  # fmt: skip
    head = ["Engine", "Edit distance", "Blocks as cut", "With a margin", "All characters pooled", "Left empty"]
    return table(head, rows)


def bhl(scores: dict) -> str:
    rows = [
        [ENGINES[name][0], percent(scores[name]["character_error"])]
        + [percent(scores[name][f"character_error_{language}"]) for language in ("en", "fr", "de", "la")]
        for name in engines(scores, lambda score: score["character_error"]["value"])
    ]
    return table(["Engine", "All pages", "English", "French", "German", "Latin"], rows)


def olmocr(scores: dict) -> str:
    parts = ("old_scans", "long_tiny_text", "multi_column", "headers_footers")
    rows = [
        [ENGINES[name][0]] + [percent(scores[name][part]) for part in parts]
        for name in engines(scores, lambda score: -score["old_scans"]["value"])
    ]
    return table(["Engine", "Old scans", "Long tiny text", "Several columns", "Headers and footers left out"], rows)


def main():
    scores = json.loads((RESULTS / "scores.json").read_text())
    known = {name for part in scores.values() for name in part}
    versions = [[ENGINES[name][0], ENGINES[name][1], ENGINES[name][2]] for name in ENGINES if name in known]
    tables = {
        "engines": table(["Engine", "Version", "Licence of the weights"], versions).replace("---:", "---"),
        "speed": speed(scores["speed"]),
        "omnidoc": omnidoc(scores["omnidoc"], scores["omnidoc-margin"]),
        "bhl": bhl(scores["bhl"]),
        "olmocr": olmocr(scores["olmocr"]),
    }
    text = REPORT.read_text()
    for name, lines in tables.items():
        pattern = rf"(<!-- table {name} -->\n).*?(\n<!-- end -->)"
        text, count = re.subn(pattern, lambda found: found[1] + lines + found[2], text, flags=re.DOTALL)
        if count != 1:
            raise SystemExit(f"report: {REPORT} has no place for the table {name}")
    REPORT.write_text(text)
    # Scores only. The raw text stays outside the repository: see benchmark/README.md.
    (ROOT / "benchmark/scores.json").write_text(json.dumps(scores, indent=1) + "\n")


if __name__ == "__main__":
    main()
