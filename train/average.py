# SPDX-License-Identifier: Apache-2.0
"""Averages the weights of runs of one design, where each started from the one before.

    python train/average.py --run tall-mean --of tall tall2 tall3

Each run ends at another place around the same optimum, and the middle of these places does better
than any of them. The result is a run as well, so others can start from it.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from netra import models  # noqa: E402
from netra.pipeline import load  # noqa: E402
from netra.graph import Net  # noqa: E402
from netra.paths import RUNS  # noqa: E402


def average(states: list[dict]) -> dict:
    """Whole numbers, such as counts of steps, come from the last one."""
    return {k: torch.stack([s[k] for s in states]).mean(0) if v.dtype.is_floating_point else v
            for k, v in states[-1].items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="the name of the result")
    p.add_argument("--of", nargs="+", required=True, help="the runs")
    a = p.parse_args()
    runs = [torch.load(RUNS / run / "last.pt", map_location="cpu") for run in a.of]
    arch, = {run["arch"] for run in runs}
    is_reader = (RUNS / a.of[0] / "reader.ntr").exists()
    kept = {}
    if is_reader:
        kept = {k: v for k, v in load(RUNS / a.of[0] / "reader.ntr")[1].items() if k in ("charset", "rise")}
    net = Net(models.READERS[arch](len(kept["charset"]) + 1) if is_reader else models.FINDERS[arch]())
    net.load_state_dict(average([run["mean"] for run in runs]))
    folder = RUNS / a.run
    folder.mkdir(parents=True, exist_ok=True)
    weights = net.state_dict()
    torch.save({"net": weights, "mean": weights, "step": 0, "log": [], "arch": arch, "of": a.of}, folder / "average.pt")
    (folder / "average.pt").rename(folder / "last.pt")
    texts = {"model": "reader" if is_reader else "finder", **kept}
    net.export({**texts, "arch": arch, "average": " ".join(a.of)}).write(folder / f"{texts['model']}.ntr")


if __name__ == "__main__":
    main()
