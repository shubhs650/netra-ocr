# SPDX-License-Identifier: Apache-2.0
"""Finds out how often the engine's words are right for each confidence: RIGHT in src/quality.rs.

    python train/fit_quality.py DATA [--jobs N]

It reads pages of the PDFs in DATA/pdfs that no model was trained on, clean or with scan damage of
any strength, and compares each word with the characters that the PDF has in the same place. Half of
the documents say what the numbers are, and the other half how well they predict a page's errors.
"""

import argparse
import json
import random
import struct
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pypdfium2

from netra.damage import damage
from netra.paths import SOURCES
from read_pdfs import LARGEST, is_printed, tidy, true_chars

ROOT = Path(__file__).resolve().parent.parent
LEVELS = (-1, 0.2, 0.5, 0.8, 1.0, 1.3)
KNOTS = (0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.9995, 1)


def damaged(stream: bytes, r: random.Random, level: float) -> tuple[bytes, np.ndarray | None]:
    """The page source's message with a page that looks scanned, and the page as it was."""
    out, at, clean = [], 0, None
    while at < len(stream):
        kind, _, _, width, height, stride, _, length = struct.unpack_from("<HIIIIIIQ", stream, at + 6)
        head, payload = stream[at : at + 64], stream[at + 64 : at + 64 + length]
        if kind == 1 and stride == width:
            clean = np.frombuffer(payload, np.uint8).reshape(height, width)
            payload = damage(255 - clean, r, level).tobytes() if level >= 0 else payload
        out += (head, payload)
        at += 64 + length
    return b"".join(out), clean


def read(job) -> list[tuple[float, bool]] | None:
    """The confidence of each word of a page, and whether it is right."""
    file, engine, level, seed = job
    r = random.Random(f"{file.stem} {level} {seed}")
    try:
        document = pypdfium2.PdfDocument(file)
    except pypdfium2.PdfiumError:
        return None
    number = r.randrange(len(document))
    page = document[number]
    if max(page.get_size()) > LARGEST:
        return None
    source = [sys.executable, ROOT / "page-source/page_source.py", "--ocr-all", "--pages", str(number + 1), "--", file]
    stream, clean = damaged(subprocess.run(source, capture_output=True).stdout, r, level)
    if clean is None:
        return None
    command = [engine, "--models", ROOT / "models", "--cores", "1", "--format", "json"]
    found = json.loads(subprocess.run(command, input=stream, capture_output=True).stdout)["pages"][0]
    chars = [c for c in true_chars(page) if is_printed(clean, *c[1:])]
    if len(chars) < 100 or "lines" not in found:
        return None
    x, y = (np.array([c[axis] for c in chars]) for axis in (1, 2))
    out = []
    for word in (word for line in found["lines"] for word in line["words"]):
        left, top, right, bottom = word["box"]
        own = np.flatnonzero((x > left - 1) & (x < right + 1) & (y > top - 2) & (y < bottom + 2))
        # Text in pictures isn't in the file.
        if own.size and tidy(word["text"]):
            true = tidy("".join(chars[i][0] for i in own))
            out.append((word["confidence"], sorted(true) == sorted(tidy(word["text"]))))
    sure = [is_right for confidence, is_right in out if confidence > 0.998]
    # Where many sure words are wrong, the file says something else than what is printed.
    return out if len(out) >= 30 and (len(sure) < 10 or np.mean(sure) > 0.8) else None


def hats(confidence: np.ndarray) -> np.ndarray:
    """How near each value is to each of the knots, for straight lines between them."""
    return np.stack([np.interp(confidence, KNOTS, one) for one in np.eye(len(KNOTS))], 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--each", type=int, default=4, help="pages of each document")
    a = p.parse_args()
    engine = next(file for file in (ROOT / "build/netra-proved", ROOT / "build/netra") if file.exists())
    rows = [row.split("\t") for row in (SOURCES / "pdfs_2026.tsv").read_text().splitlines()[1:]]
    files = [file for row in rows if row[2] == "test" and (file := a.data / "pdfs" / f"{row[0]}.pdf").exists()]
    jobs = [(file, engine, LEVELS[(i + k) % len(LEVELS)], k) for i, file in enumerate(files) for k in range(a.each)]
    with ProcessPoolExecutor(a.jobs) as pool:
        pages = list(pool.map(read, jobs))
    fit, check = ([np.array(page, float) for page, job in zip(pages, jobs) if page and files.index(job[0]) % 2 == k] for k in (0, 1))
    words = np.vstack(fit)
    shares = np.linalg.lstsq(hats(words[:, 0]), words[:, 1], rcond=None)[0]
    shares = np.clip(np.maximum.accumulate(shares), 0, 1)
    print(len(files), "documents,", len(fit), "pages with", len(words), "words to fit,", len(check), "to check")
    print("RIGHT:", ", ".join(f"({knot}, {share:.3f})" for knot, share in zip(KNOTS, shares)))
    said = np.array([np.interp(page[:, 0], KNOTS, shares).mean() for page in check])
    true = np.array([page[:, 1].mean() for page in check])
    print("correlation %.3f, mean difference %.3f" % (np.corrcoef(said, true)[0, 1], np.abs(said - true).mean()))
    for low, high in ((0.98, 1), (0.95, 0.98), (0.9, 0.95), (0.8, 0.9), (0, 0.8)):
        some = (said >= low) & (said < high)
        if some.any():
            print("quality %.2f to %.2f: %3d pages, %.3f of the words are right, %.3f in the worst tenth" % (
                low, high, some.sum(), true[some].mean(), np.quantile(true[some], 0.1)))  # fmt: skip


if __name__ == "__main__":
    main()
