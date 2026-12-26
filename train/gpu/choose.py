# SPDX-License-Identifier: Apache-2.0
"""Compares trials, and writes the options of the best one for the long runs that follow.

    python train/gpu/choose.py FILE BASE [TRIAL=OPTIONS ...]

BASE is the run without any change, and each TRIAL is a run with one thing changed by OPTIONS. All trials that
beat BASE by 1% or more give their options to FILE, the best one last, so of two for the same thing the better
one counts. A trial that is missing or has broken down counts as no better.
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netra.paths import RUNS  # noqa: E402

LEAST = 0.01


def score(run: str) -> float:
    """The last one, as all trials take the same time. A trial that broke down went on at a lower rate than its
    options say, so it doesn't count."""
    if (RUNS / run / "broke").exists():
        return math.inf
    try:
        return json.loads((RUNS / run / "log.jsonl").read_text().splitlines()[-1])["score"]
    except (OSError, IndexError, ValueError, KeyError):
        return math.inf


def main():
    file, base, *trials = sys.argv[1:]
    trials = dict(t.split("=", 1) for t in trials)
    own = score(base)
    if own == math.inf:
        # The long runs must not wait for ever because one trial broke down: the best other one counts alone.
        found = sorted((score(run), options) for run, options in trials.items() if score(run) < math.inf)
        if not found:
            raise SystemExit(f"neither {base} nor any other trial has a result")
        Path(file).write_text(found[0][1] + "\n")
        print(f"{base} has no result, so the long runs get the best other trial's options: {found[0][1]}")
        return
    better = []
    print(f"{base:<20} {own:.4f}")
    for run, options in trials.items():
        gain = 1 - score(run) / own
        print(f"{run:<20} {score(run):.4f} {gain:+.1%}  {options}")
        if gain >= LEAST:
            better.append((gain, options))
    chosen = " ".join(options for _, options in sorted(better))
    Path(file).write_text(chosen + "\n")
    print(f"the long runs get: {chosen or 'no changes'}")


if __name__ == "__main__":
    main()
