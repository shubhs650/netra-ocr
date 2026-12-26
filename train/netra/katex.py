# SPDX-License-Identifier: Apache-2.0
"""Asks KaTeX, the same version that olmOCR-bench draws with, whether it can draw formulas.

    with KaTeX() as k:
        k.check([("x^{2}", False), (r"\\frac{a}{b}", True)])     # [True, True]

KaTeX is installed into DATA/node by npm when it isn't there.
"""

import json
import os
import subprocess
from pathlib import Path

from .paths import DATA

VERSION = "0.16.21"
NODE = DATA / "node"
SCRIPT = Path(__file__).with_name("katex_check.js")


def install() -> Path:
    if not (NODE / "node_modules/katex/package.json").exists():
        NODE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["npm", "install", "--silent", "--prefix", str(NODE), f"katex@{VERSION}"], check=True)
    return NODE / "node_modules"


class KaTeX:
    def __enter__(self):
        env = dict(os.environ, NODE_PATH=str(install()))
        self.process = subprocess.Popen(["node", str(SCRIPT)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, env=env)
        return self

    def __exit__(self, *_):
        self.process.stdin.close()
        self.process.wait()

    def check(self, formulas: list[tuple[str, bool]]) -> list[bool]:
        return [answer["ok"] for answer in self.answers(formulas)]

    def answers(self, formulas: list[tuple[str, bool]]) -> list[dict]:
        out = []
        # In parts, so that neither side waits on a full pipe.
        for start in range(0, len(formulas), 500):
            part = formulas[start : start + 500]
            self.process.stdin.write("".join(json.dumps({"latex": f, "display": d}) + "\n" for f, d in part))
            self.process.stdin.flush()
            out += [json.loads(self.process.stdout.readline()) for _ in part]
        return out
