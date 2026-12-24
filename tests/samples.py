# SPDX-License-Identifier: Apache-2.0
"""Checks that the files which the other tests wrote are well-formed, and what the Excel file has in
its cells. Needs nothing but Python.

    python tests/samples.py [FOLDER]
"""

import json
import sys
import xml.etree.ElementTree as etree
import zipfile
from pathlib import Path

MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
# The rows of each sheet, and the ranges of its merged cells.
SHEETS = {
    "xl/worksheets/sheet1.xml": (
        [["Sheet", "Page", "Title"], ["Table 1", "1", "Table 1. Pressures"], ["Table 2", "2", "1.1 Details"]],
        [],
    ),
    "xl/worksheets/sheet2.xml": ([["Part", "Limit"], ["Drum", "12|3 bar"]], []),
    "xl/worksheets/sheet3.xml": ([["Both sides"], ["Left", "Right"], ["Middle Co."]], ["B1:C1"]),
}


def parts_of(path):
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None, f"{path} is damaged"
        files = {name: archive.read(name) for name in archive.namelist()}
    return {name: etree.fromstring(file) for name, file in files.items() if not name.endswith(".jpg")}


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "build/tests")
    json.loads((folder / "sample.json").read_text(encoding="utf-8"))
    etree.parse(folder / "sample.hocr")
    parts_of(folder / "sample.docx")
    parts = parts_of(folder / "sample.xlsx")
    for name, (rows, merged) in SHEETS.items():
        sheet = parts[name]
        found = [["".join(cell.itertext()) for cell in row] for row in sheet.iter(MAIN + "row")]
        assert found == rows, f"{name} has {found}"
        ranges = [cell.get("ref") for cell in sheet.iter(MAIN + "mergeCell")]
        assert ranges == merged, f"{name} has joined {ranges}"
    assert set(parts) >= set(SHEETS) and len([name for name in parts if "sheet" in name]) == len(SHEETS)
    print("the JSON, hOCR, Word and Excel samples are well-formed")


if __name__ == "__main__":
    main()
