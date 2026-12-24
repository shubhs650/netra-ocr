# SPDX-License-Identifier: Apache-2.0
"""Reads a folder with `ocr`: every file once, on from where it stopped, and a report on each page.

    python tests/folders.py
"""

import csv
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COUNT = 200
sys.path.insert(0, str(Path(__file__).parent))
from made_pdf import MadePdf  # noqa: E402


def pdf(*texts) -> bytes:
    made = MadePdf(range(4, 4 + 2 * len(texts), 2))
    made.add(b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>")
    for i, text in enumerate(texts):
        box = b"/MediaBox[0 0 400 300]/Resources<</Font<</F 3 0 R>>>>"
        made.add(b"<</Type/Page/Parent 2 0 R%b/Contents %d 0 R>>" % (box, 5 + 2 * i))
        made.stream(b"", b"BT /F 20 Tf 50 200 Td (%b) Tj ET" % text.encode())
    return made.finish()


def start(*arguments):
    environment = os.environ | {"NETRA_PYTHON": sys.executable}
    command = [ROOT / "ocr", *arguments]
    return subprocess.Popen(
        command, stderr=subprocess.PIPE, text=True, env=environment, start_new_session=True
    )


def ocr(*arguments, status=0) -> str:
    run = start(*arguments)
    said = run.communicate()[1]
    assert run.returncode == status, (run.returncode, said)
    return said


def rows(folder: Path) -> list[dict]:
    with open(folder / "report.csv", newline="") as file:
        return list(csv.DictReader(file))


def times(folder: Path) -> dict:
    return {path: path.stat().st_mtime_ns for path in folder.rglob("*.txt")}


def main():
    # The background jobs of a shell ignore Ctrl-C, and so would the programs that are started here.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    with tempfile.TemporaryDirectory() as folder:
        old, new = Path(folder) / "old", Path(folder) / "new"
        (old / "a, b" / "c").mkdir(parents=True)
        (old / "one.pdf").write_bytes(pdf("The first page", "The second page"))
        (old / 'a, b/say "so".pdf').write_bytes(pdf("In a folder"))
        (old / "a, b/c/LOUD.PDF").write_bytes(pdf("In capitals"))
        (old / "note.txt").write_text("This is no PDF.")
        ocr(old, "--output", new)
        found = {str(path.relative_to(new)): path.read_text() for path in new.rglob("*.txt")}
        assert found == {
            "one.txt": "The first page\n\fThe second page\n\f",
            'a, b/say "so".txt': "In a folder\n\f",
            "a, b/c/LOUD.PDF.txt": "In capitals\n\f",
        }, found
        pages = [(row["file"], row["page"], row["words"]) for row in rows(new)]
        assert pages == [
            ("a, b/c/LOUD.PDF", "1", "2"), ('a, b/say "so".pdf', "1", "3"), ("one.pdf", "1", "3"), ("one.pdf", "2", "3"),
        ], pages  # fmt: skip

        # Only a new file, a changed one and a broken one are read.
        before = times(new)
        time.sleep(0.02)
        (old / "one.pdf").write_bytes(pdf("Now it's only one"))
        (old / "two.pdf").write_bytes(pdf("The second file"))
        (old / "bad.pdf").write_bytes(b"This is no PDF, either.")
        for _ in range(2):
            said = ocr(old, "--output", new, status=3)
            assert "1 file failed" in said, said
            after = times(new)
            changed = {path.name for path in after if after[path] != before.get(path)}
            assert changed == {"one.txt", "two.txt"}, changed
        errors = {row["file"]: row["error"] for row in rows(new) if row["error"]}
        assert list(errors) == ["bad.pdf"] and "it isn't a PDF" in errors["bad.pdf"], errors
        assert len(rows(new)) == 5, rows(new)
        assert ocr(old, "--output", new, "--again", status=3) and times(new) != after

        # A scan, which has a quality, and an output beside the PDFs.
        said = ocr(old / "a, b", "--output", old / "a, b", "--ocr-all")
        qualities = [float(row["quality"]) for row in rows(old / "a, b")]
        assert len(qualities) == 2 and min(qualities) > 0.5, qualities
        assert "another folder" in ocr(old, "--output", old, "--format", "pdf", status=2)
        # The new PDFs aren't read as old ones the next time.
        for _ in range(2):
            ocr(old, "--output", old / "new", "--format", "pdf", status=3)
        assert len(rows(old / "new")) == 5, rows(old / "new")

        # Ctrl-C leaves only whole files, twice or not, and the same command does the others.
        many, out = Path(folder) / "many", Path(folder) / "out"
        many.mkdir()
        for i in range(COUNT):
            (many / f"{i}.pdf").write_bytes(pdf(f"File number {i}"))
        for count in (1, 2):
            before = len(times(out))
            # Slow enough that the stop comes before the end on a busy machine, too.
            run = start(many, "--output", out, "--ocr-all", "--cores", "1")
            while len(times(out)) < before + 3:
                time.sleep(0.01)
            for _ in range(count):
                os.killpg(run.pid, signal.SIGINT)
                time.sleep(0.02)
            said = run.communicate()[1]
            first = times(out)
            assert run.returncode == 130 and len(first) < COUNT, (run.returncode, len(first), said)
            assert "finishing" in said and "failed" not in said, said
            assert count == 2 or not list(out.rglob("*.part")), said
        ocr(many, "--output", out)
        assert not list(out.rglob("*.part"))
        assert len(rows(out)) == COUNT and first.items() <= times(out).items()
        for i in range(COUNT):
            assert (out / f"{i}.txt").read_text() == f"File number {i}\n\f"
    print("folders are read whole, and on from a stop")


if __name__ == "__main__":
    main()
