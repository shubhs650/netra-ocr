# SPDX-License-Identifier: Apache-2.0
"""Turns shards of lines into one file for each kind, which `train_broad.py` keeps in memory.

    python train/pack_lines.py real pdf short [--out DATA/packed] [--workers 4] [--remove] [--unchecked]

`netra/corpus.py` describes the files. Lines whose text has an unknown character are left out, and so are
those with more characters than columns, and those with words of a benchmark's page, by the file of `netra/known.py`.
Without that file it stops, unless --unchecked says that the lines were compared otherwise. A folder may get more
shards later: then pack it again. `--remove` deletes each folder of shards once it is
packed, as the disk doesn't hold both.
"""

import argparse
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from make_lines import read  # noqa: E402
from netra import known  # noqa: E402
from netra.charset import BROAD_CLASS, short_leaders, to_charset  # noqa: E402
from netra.paths import DATA  # noqa: E402
from netra.render import fewest_columns  # noqa: E402

AT_ONCE = 32  # shards


def lines_of(path: Path):
    """The pixels of a shard's lines in one piece, their widths, classes and lengths, how many were left out as
    unfit, and how many because of a benchmark."""
    pixels, widths, classes, lengths, bad = [], [], [], [], 0
    lines = list(read(path))
    keys = known.load()
    shared = np.zeros(len(lines), bool) if keys is None else known.in_benchmarks([text for _, text in lines], keys)
    for (image, text), leave in zip(lines, shared):
        if leave:
            continue
        text = short_leaders(to_charset(text))
        if not text or any(c not in BROAD_CLASS for c in text) or fewest_columns(text) > image.shape[1] // 4:
            bad += 1
            continue
        pixels.append(np.ascontiguousarray(image).tobytes())
        widths.append(image.shape[1])
        classes += [BROAD_CLASS[c] for c in text]
        lengths.append(len(text))
    return b"".join(pixels), np.array(widths, np.int32), np.array(classes, np.uint16), np.array(lengths, np.int32), (bad, int(shared.sum()))


def pack(folder: Path, out: Path, pool) -> str:
    out.parent.mkdir(parents=True, exist_ok=True)
    shards = sorted(folder.glob("*.npz"))
    if not shards:
        raise SystemExit(f"{folder} has no shards")
    parts, bad = [], np.zeros(2, int)
    part = out.with_suffix(".pixels.part")
    with open(part, "wb") as f:
        # Some at a time, or a slow disk would leave the rest waiting in memory.
        for first in range(0, len(shards), AT_ONCE):
            for pixels, *rest, left_out in pool.map(lines_of, shards[first : first + AT_ONCE]):
                f.write(pixels)
                parts.append(rest)
                bad += left_out
            if first and first % (10 * AT_ONCE) == 0:
                print(f"{folder.name}: {first} of {len(shards)} shards", flush=True)
    widths, classes, lengths = (np.concatenate(p) for p in zip(*parts))
    np.savez_compressed(out.with_suffix(".npz"), widths=widths, classes=classes, lengths=lengths)
    part.rename(out.with_suffix(".pixels"))
    size = out.with_suffix(".pixels").stat().st_size / 1e9
    return f"{folder.name}: {len(widths):,} lines, {lengths.sum() / 1e6:.1f} M characters, {size:.2f} GB, {bad[0]} left out as unfit and {bad[1]} for a benchmark"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+")
    p.add_argument("--lines", type=Path, default=DATA / "lines", help="where the folders with shards are")
    p.add_argument("--out", type=Path, default=DATA / "packed")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--there", action="store_true", help="leave out the folders that aren't there")
    p.add_argument("--remove", action="store_true", help="delete each folder of shards once it is packed")
    p.add_argument("--unchecked", action="store_true", help="pack without the file of netra/known.py")
    a = p.parse_args()
    if known.load() is None and not a.unchecked:
        sys.exit(f"{known.FILE} isn't there, so lines from the benchmarks' pages would stay in; benchmark/overlap.py --keys writes it")
    with ProcessPoolExecutor(a.workers) as pool:
        for name in a.folders:
            if a.there and not any((a.lines / name).glob("*.npz")):
                print(f"{name} isn't there", flush=True)
                continue
            start = time.time()
            print(pack(a.lines / name, a.out / name, pool), f"in {time.time() - start:.0f} s", flush=True)
            if a.remove:
                shutil.rmtree(a.lines / name)


if __name__ == "__main__":
    main()
