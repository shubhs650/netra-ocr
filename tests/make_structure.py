# SPDX-License-Identifier: Apache-2.0
"""Writes tests/fixtures/structure.z: some pages as the engine sees them, and the parts, pictures, rows
and cells that the plain Python version finds on them. tests/structure.rs has to find the same.

    python tests/make_structure.py LOOK_FILE:PAGE ..

The look files come from `ocr FILE.pdf --ocr-all --format look`. Without any, the pages that the
fixture has are done again, as after new trees.
"""

import json
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

from netra.forest import Forest  # noqa: E402
from netra.format import read_tensors  # noqa: E402
from netra.pictures import with_pictures  # noqa: E402
from netra.structure import Sheet, find_units  # noqa: E402
from netra.tables import find_grid, split_title  # noqa: E402
from netra.truth import KINDS  # noqa: E402

FILE = ROOT / "tests/fixtures/structure.z"


def write_page(look) -> str:
    left, top, across, levels = look["tiles"]
    out = ["page " + " ".join(map(repr, look["ends"])), f"tiles {left!r} {top!r} {across} {levels}"]
    out += [f"rule {is_level} {a!r} {b!r} {at!r}" for is_level, (a, b, at) in look["rules"]]
    for line in look["lines"]:
        out.append(f"line {line['block']} {line['kind']} " + " ".join(map(repr, line["place"])))
        for word, text in zip(line["words"], line["text"].split(" ")):
            out.append("word " + " ".join(map(repr, word)) + " " + text)
    return "\n".join(out) + "\n"


def read_pages(text: str) -> list[dict]:
    pages = []
    for row in text.splitlines():
        name, *rest = row.split(" ")
        if name == "page":
            pages.append({"ends": [float(v) for v in rest], "rules": [], "lines": []})
        elif name == "tiles":
            pages[-1]["tiles"] = [float(rest[0]), float(rest[1]), int(rest[2]), rest[3]]
        elif name == "rule":
            pages[-1]["rules"].append([int(rest[0]), [float(v) for v in rest[1:]]])
        elif name == "line":
            line = {"block": int(rest[0]), "kind": int(rest[1]), "place": [float(v) for v in rest[2:]], "words": [], "text": ""}
            pages[-1]["lines"].append(line)
        elif name == "word":
            line = pages[-1]["lines"][-1]
            line["words"].append([float(v) for v in rest[:5]])
            line["text"] += (" " if line["text"] else "") + rest[5]
    return pages


def answers(look, forests) -> str:
    # The engine has these as 32-bit numbers.
    for line in look["lines"]:
        line["words"] = [word[:2] + [float(np.float32(v)) for v in word[2:]] for word in line["words"]]
    parts, grids = [], {}
    for kind, unit in find_units(Sheet(look), forests):
        grid = find_grid(look, unit, forests) if KINDS[kind] == "table" else None
        if grid:
            title, unit = split_title(look, unit, grid)
            if title:
                parts.append(("caption", title))
            grids[unit[0]] = grid
        parts.append((KINDS[kind], unit))
    out = []
    for kind, unit, area in with_pictures(look, parts):
        out.append(f"part {kind} " + " ".join(map(str, unit)))
        if area:
            out.append("area " + " ".join(f"{v:.3f}" for v in area))
        grid = grids.get(unit[0]) if kind == "table" else None
        if grid:
            out.append(f"grid {grid.rows} {grid.columns}")
            for c in grid.cells:
                words = " ".join(f"{w.line}.{w.at}" for w in c.words)
                out.append(f"cell {c.row} {c.column} {c.rows} {c.columns} {int(c.is_head)} {words}")
    return "".join(row + "\n" for row in out)


def main():
    if len(sys.argv) > 1:
        pages = []
        for name in sys.argv[1:]:
            file, page = name.rsplit(":", 1)
            looks = [json.loads(line) for line in open(file)]
            pages += [look for look in looks if look["page"] == int(page)]
        text = "".join(map(write_page, pages))
    else:
        text = zlib.decompress(FILE.read_bytes()).decode().split("\nanswers\n")[0] + "\n"
    tensors = read_tensors(ROOT / "models/structure.ntr")
    names = {name.split(".")[0] for name in tensors}
    forests = {name: Forest.read(tensors, name, len(KINDS) if name in ("first", "second") else 1) for name in names}
    found = "".join(answers(look, forests) for look in read_pages(text))
    FILE.write_bytes(zlib.compress(f"{text}answers\n{found}".encode(), 9))
    print(text.count("\nline "), "lines,", found.count("part "), "parts,", found.count("grid "), "tables,", FILE.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
