# SPDX-License-Identifier: Apache-2.0
"""Where downloaded data and training runs are kept: outside the repository."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "train" / "data_sources"
DATA = Path(os.environ.get("NETRA_DATA", ROOT.parent / "netra-data"))
RUNS = DATA / "runs"
