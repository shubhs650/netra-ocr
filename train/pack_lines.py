# SPDX-License-Identifier: Apache-2.0
"""Turns shards of lines into one file for each kind, which `train_broad.py` keeps in memory.

    python train/pack_lines.py real pdf short [--out DATA/packed] [--workers 4]

`netra/corpus.py` describes the files. Lines whose text has an unknown character are left out, and so are
those with more characters than columns. A folder may get more shards later: then pack it again.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from make_lines import read  # noqa: E402
from netra.charset import BROAD_CLASS, short_leaders, to_charset  # noqa: E402
from netra.paths import DATA  # noqa: E402
from netra.render import fewest_columns  # noqa: E402


def lines_of(path: Path):
    """The pixels of a shard's lines in one piece, their widths, classes and lengths, and how many were left out."""
    pixels, widths, classes, lengths, bad = [], [], [], [], 0
    for image, text in read(path):
        text = short_leaders(to_charset(text))
        if not text or any(c not in BROAD_CLASS for c in text) or fewest_columns(text) > image.shape[1] // 4:
            bad += 1
            continue
        pixels.append(np.ascontiguousarray(image).tobytes())
        widths.append(image.shape[1])
        classes += [BROAD_CLASS[c] for c in text]
        lengths.append(len(text))
    return b"".join(pixels), np.array(widths, np.int32), np.array(classes, np.uint16), np.array(lengths, np.int32), bad


def pack(folder: Path, out: Path, pool) -> str:
    out.parent.mkdir(parents=True, exist_ok=True)
    shards = sorted(folder.glob("*.npz"))
    if not shards:
        raise SystemExit(f"{folder} has no shards")
    parts, bad = [], 0
    part = out.with_suffix(".pixels.part")
    with open(part, "wb") as f:
        for pixels, *rest, left_out in pool.map(lines_of, shards):
            f.write(pixels)
            parts.append(rest)
            bad += left_out
    widths, classes, lengths = (np.concatenate(p) for p in zip(*parts))
    np.savez_compressed(out.with_suffix(".npz"), widths=widths, classes=classes, lengths=lengths)
    part.rename(out.with_suffix(".pixels"))
    size = out.with_suffix(".pixels").stat().st_size / 1e9
    return f"{folder.name}: {len(widths):,} lines, {lengths.sum() / 1e6:.1f} M characters, {size:.2f} GB, {bad} left out"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+")
    p.add_argument("--lines", type=Path, default=DATA / "lines", help="where the folders with shards are")
    p.add_argument("--out", type=Path, default=DATA / "packed")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--there", action="store_true", help="leave out the folders that aren't there")
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        for name in a.folders:
            if a.there and not any((a.lines / name).glob("*.npz")):
                print(f"{name} isn't there", flush=True)
                continue
            start = time.time()
            print(pack(a.lines / name, a.out / name, pool), f"in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
