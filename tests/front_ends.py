# SPDX-License-Identifier: Apache-2.0
"""Checks that another command does exactly what `ocr` does: the same files, texts and exit codes.

    python tests/front_ends.py                          compares windows/ocr.py with ocr
    python tests/front_ends.py make FOLDER [PDF ..]     keeps what `ocr` does with some made documents
                                                        and with these
    python tests/front_ends.py check FOLDER COMMAND ..  compares COMMAND with that, maybe on Windows

It needs pypdfium2, and NETRA_ENGINE with the engine to use.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Wine counts, too.
IS_WINDOWS = os.name == "nt" or any(part.endswith(".exe") for part in sys.argv)
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "page-source"))
from made_pdf import MadePdf  # noqa: E402

FONT = b"/Font<</F<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>"
# What tells the places of words, or how sure they are. PDFium draws text.pdf with a font of the system,
# since the PDF has none, so these differ between two systems.
WITH_PLACES = ["json", "hocr"]
FORMATS = {
    "text": "txt", "body": "txt", "markdown": "md", "html": "html", "word": "docx", "excel": "xlsx",
    "json": "json", "hocr": "hocr", "pdf": "pdf",
}
LINES = [
    "1. The boiler room", "Close both valves before the pump starts, and wait until", "the gauge reads 12 bar.",
    "Water at 80 degrees may still be in the pipes.",
]
# Arguments that are about no page, and what goes wrong with a file.
OTHERS = [
    [], ["--help"], ["--wrong"], ["text.pdf", "scan.pdf"], ["--cores"], ["text.pdf", "--cores", "0"],
    ["text.pdf", "--cores", "x"], ["text.pdf", "--dpi", "0"], ["text.pdf", "--pages", "1,,2"],
    ["text.pdf", "--format", "doc"], ["text.pdf", "--language", "DE"], ["text.pdf", "--language", "xx"],
    ["missing.pdf"], ["wrong.pdf"], ["text.pdf", "--pages", "7-"],
    ["folder"], ["folder", "--output", "x", "--report", "y"], ["-"],
    ["folder", "--output", "folder", "--format", "pdf"], ["empty", "--output", "out/empty"],
    ["text.pdf", "--output", "missing/text.txt"], ["folder", "--output", "text.pdf"],
    ["text.pdf", "--models", "missing", "--ocr-all"], ["text.pdf", "--models", "missing"],
    ["text.pdf", "--password", "unneeded"],
]


def text_pdf(pages, image=None):
    """Pages with some lines each, or with an image."""
    made = MadePdf([3 + 2 * i for i in range(pages)])
    for i in range(pages):
        rest = b"/XObject<</I %d 0 R>>" % (3 + 2 * pages) if image else FONT
        made.add(
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 420 300]/Contents %d 0 R/Resources<<%b>>>>"
            % (4 + 2 * i, rest)
        )
        content = b"q 420 0 0 300 0 0 cm /I Do Q"
        if not image:
            rows = [b"BT /F 14 Tf 30 %d Td (%b) Tj ET" % (250 - 20 * k, line.encode()) for k, line in enumerate(LINES)]
            content = b"\n".join([*rows, b"BT /F 9 Tf 200 20 Td (%d) Tj ET" % (i + 1)])
        made.stream(b"", content)
    if image:
        width, height, pixels = image
        kind = b"/Type/XObject/Subtype/Image/Width %d/Height %d/BitsPerComponent 8/ColorSpace/DeviceGray"
        made.stream(kind % (width, height) + b"/Filter/FlateDecode", zlib.compress(pixels))
    return made.finish()


def drawn(file):
    """The first page as an image."""
    from pages import Pages, options_from
    from pdfium import Pdfium

    pages = Pages(Pdfium(), options_from([str(file)]))
    pages.open()
    page = pages.pdf.LoadPage(pages.document, 0)
    return 1167, 833, bytes(pages.grey(page, 1167, 833))


def make_documents(folder, more):
    """What is there before any command runs."""
    (folder / "folder/deeper, still").mkdir(parents=True)
    (folder / "empty").mkdir()
    (folder / "text.pdf").write_bytes(text_pdf(3))
    (folder / "scan.pdf").write_bytes(text_pdf(2, drawn(folder / "text.pdf")))
    (folder / "wrong.pdf").write_bytes(b"This is no PDF.")
    for i, file in enumerate(more):
        shutil.copy(file, folder / f"more-{i + 1}.pdf")
    for name, copy in [
        ("scan.pdf", "Größe – 数.pdf"), ("scan.pdf", "deeper, still/SCAN.PDF"), ("wrong.pdf", "wrong.pdf"),
        *((f"more-{i + 1}.pdf", f"more-{i + 1}.pdf") for i in range(len(more))),
    ]:
        shutil.copy(folder / name, folder / "folder" / copy)


def commands(folder):
    """The arguments of each run. All of them write to other files."""
    found = list(OTHERS)
    documents = sorted(path.name for path in folder.glob("*.pdf") if path.name != "wrong.pdf")
    for k, (name, options) in enumerate((name, options) for name in documents for options in ([], ["--ocr-all"])):
        if name == "text.pdf" and options:
            continue
        for kind, ending in FORMATS.items():
            if name == "text.pdf" and kind in WITH_PLACES:
                continue
            to = f"out/{k}-{kind}.{ending}"
            found.append([name, *options, "--format", kind, "--output", to, "--report", to + ".csv"])
    found += [["scan.pdf", *options] for options in ([], ["--pages", "2"], ["--dpi", "120"], ["--cores", "1"])]
    found += [["text.pdf"], ["scan.pdf", "--format", "json", "--pages", "2-9,1"]]
    found += [["folder", "--output", f"out/all-{kind}", "--format", kind] for kind in FORMATS]
    # A file that is replaced.
    found += [["again.pdf", "--output", "again.pdf"], ["scan.pdf", "--output", "out/named.html"]]
    return found


def run(command, arguments, folder):
    done = subprocess.run([*command, *arguments], capture_output=True, cwd=folder, timeout=600)
    out, said = done.stdout, done.stderr.decode()
    if IS_WINDOWS:
        # There, paths may have a \ where others have a /, and what no page says has other line ends.
        said = said.replace("\r\n", "\n").replace("\\", "/")
        out = out.replace(b"\r\n", b"\n") if arguments == ["--help"] else out
    said = re.sub("in /.*/models |in [A-Z]:/.*/models ", "in models ", said)  # wherever they are
    return {"code": done.returncode, "out": out.hex(), "said": said}


def run_all(command, folder, results):
    """Runs all commands, and gives what they say. `results` is where their files end up."""
    shutil.copy(folder / "scan.pdf", folder / "again.pdf")
    (folder / "out").mkdir()
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        texts = pool.map(lambda arguments: [arguments, run(command, arguments, folder)], commands(folder))
        texts = list(texts)
    shutil.move(folder / "again.pdf", folder / "out")
    shutil.move(folder / "out", results)
    return texts


def files_of(folder):
    """The content of all files, without the ones that only a later run needs."""
    found = {}
    for path in folder.rglob("*"):
        name = path.relative_to(folder).as_posix()
        if path.is_file() and "/.netra/" not in name:
            content = path.read_bytes()
            is_report = IS_WINDOWS and name.endswith("report.csv")
            found[name] = content.replace(b"\\", b"/") if is_report else content
    return found


def make(folder, more):
    shutil.rmtree(folder, ignore_errors=True)
    make_documents(folder / "documents", more)
    texts = run_all([ROOT / "ocr"], folder / "documents", folder / "expected")
    (folder / "expected.json").write_text(json.dumps(texts, indent=1))


def check(folder, command):
    """Prints all differences, and returns whether there are none."""
    results = folder / "results"
    shutil.rmtree(results, ignore_errors=True)
    wanted = json.loads((folder / "expected.json").read_text())
    found = run_all(command, folder / "documents", results)
    assert [arguments for arguments, _ in found] == [arguments for arguments, _ in wanted]
    differences = [
        f"{arguments}: {name} is {str(mine[name])[:400]!r} instead of {str(its[name])[:400]!r}"
        for (arguments, its), (_, mine) in zip(wanted, found)
        for name in its if mine[name] != its[name]
    ]
    old, new = files_of(folder / "expected"), files_of(results)
    for name in sorted(old.keys() | new.keys()):
        if name not in new or name not in old:
            differences.append(f"{name} is {'missing' if name in old else 'not expected'}")
        elif old[name] != new[name]:
            differences.append(f"{name} has another content")
    for difference in differences:
        print("FAILED:", difference)
    print(f"{len(found)} commands with {len(new)} files, and {len(differences)} differences")
    return not differences


def main():
    if len(sys.argv) > 2:
        kind, folder, *rest = sys.argv[1:]
        folder = Path(folder).resolve()
        return make(folder, rest) if kind == "make" else not check(folder, rest)
    with tempfile.TemporaryDirectory() as folder:
        make(Path(folder, "test"), [])
        return not check(Path(folder, "test"), [sys.executable, str(ROOT / "windows/ocr.py")])


if __name__ == "__main__":
    sys.exit(main())
