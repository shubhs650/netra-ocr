# SPDX-License-Identifier: Apache-2.0
"""Runs `ocr` on damaged copies of a PDF. Each run has to end by itself, with a known exit code
and complete JSON, and must not report a crash of the engine.

    python tests/damaged_pdfs.py FILE.pdf [COUNT] [MODELS] [-- COMMAND ..]

COMMAND stands in for `ocr`, as on Windows.
"""

import collections
import json
import os
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OCR = [Path(__file__).resolve().parents[1] / "ocr"]


def damage(data: bytes, rng: random.Random) -> bytes:
    data = bytearray(data)
    kind = rng.randrange(5)
    if kind == 0:
        del data[rng.randrange(len(data)) :]
    elif kind == 1:
        start = rng.randrange(len(data))
        del data[start : start + rng.randrange(1, 5000)]
    elif kind == 2:
        start = rng.randrange(len(data))
        size = rng.randrange(1, 2000)
        data[start : start + size] = rng.randbytes(size)
    elif kind == 3:
        # Change numbers in the PDF's own syntax, such as sizes and offsets.
        places = [i for i, b in enumerate(data) if 48 <= b <= 57]
        for i in rng.sample(places, min(len(places), rng.randrange(1, 200))):
            data[i] = rng.randrange(48, 58)
    else:
        for _ in range(rng.randrange(1, 100)):
            data[rng.randrange(len(data))] = rng.randrange(256)
    return bytes(data)


def attempt(good: bytes, seed: int, folder: str, options: list[str]) -> str:
    rng = random.Random(seed)
    path = os.path.join(folder, f"{seed}.pdf")
    Path(path).write_bytes(damage(good, rng))
    extra = ["--ocr-all"] if rng.random() < 0.5 else []
    command = [*OCR, path, "--format", "json", "--cores", "2", *options, *extra]
    try:
        done = subprocess.run(command, capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        return "FAILED: no end"
    finally:
        os.unlink(path)
    # 0: all pages; 1: the file can't be opened; 3: some pages failed.
    if done.returncode not in (0, 1, 3):
        return f"FAILED: exit code {done.returncode}: {done.stderr[-200:]}"
    try:
        json.loads(done.stdout)
    except ValueError:
        return f"FAILED: broken JSON for seed {seed}"
    return {0: "all pages", 1: "refused", 3: "some pages failed"}[done.returncode]


def stops_with_its_reader(path: str, options: list[str]) -> bool:
    """Whether `ocr` ends by itself if nobody reads its output to the end."""
    command = [*OCR, path, "--ocr-all", "--cores", "2", *options]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    process.stdout.close()
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        return False
    return True


def main():
    if "--" in sys.argv:
        at = sys.argv.index("--")
        OCR[:], sys.argv[at:] = sys.argv[at + 1 :], []
    good = Path(sys.argv[1]).read_bytes()
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    options = ["--models", sys.argv[3]] if len(sys.argv) > 3 else []
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(os.cpu_count()) as pool:
        results = collections.Counter(pool.map(lambda i: attempt(good, i, folder, options), range(count)))
    for result, number in results.most_common():
        print(f"{number:5} {result}")
    is_stopped = stops_with_its_reader(sys.argv[1], options)
    if not is_stopped:
        print("FAILED: goes on after its output is closed")
    sys.exit(not is_stopped or any(r.startswith("FAILED") for r in results))


if __name__ == "__main__":
    main()
