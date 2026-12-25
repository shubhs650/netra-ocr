# SPDX-License-Identifier: Apache-2.0
"""Checks what only Windows can do to `ocr`: long paths, files that are open in another program, Ctrl-C,
and programs that go on after the one that started them.

    python tests/windows.py OCR.EXE
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
from folders import hear_ctrl_c, press_ctrl_c  # noqa: E402
from front_ends import text_pdf  # noqa: E402

OCR = sys.argv[1]
WORDS = "Close both valves before the pump starts"


def run(*arguments, status=0):
    done = subprocess.run([OCR, *arguments], capture_output=True, timeout=120)
    said = done.stderr.decode()
    assert done.returncode == status, (done.returncode, said)
    return done.stdout.decode(), said


def long_paths(folder):
    deep = "\\\\?\\" + os.path.join(folder, *["a folder with a rather long name"] * 9)
    os.makedirs(deep)
    shutil.copy(folder / "text.pdf", deep + "\\deep.pdf")
    assert len(deep) > 290
    for path in (deep + "\\deep.pdf", deep[4:] + "\\deep.pdf"):
        assert WORDS in run(path)[0]
        run(path, "--output", path + ".docx", "--report", path + ".csv")
        assert os.path.getsize(deep + "\\deep.pdf.docx") > 1000
    for kind, ending in (("pdf", "pdf"), ("text", "txt")):
        run(folder / "a folder with a rather long name", "--output", folder / kind, "--format", kind)
        names = [os.path.join(path, name) for path, _, names in os.walk(f"\\\\?\\{folder / kind}") for name in names]
        assert any(name.endswith("\\deep." + ending) for name in names), names


def open_output(folder):
    output = folder / "open.docx"
    with open(output, "wb"):
        said = run(folder / "text.pdf", "--output", output, status=1)[1]
        assert "Is it open in another program?" in said, said
    run(folder / "text.pdf", "--output", output)
    assert output.stat().st_size > 1000 and not list(folder.glob("*.part"))


def start_long(folder):
    """A run that takes a minute, when it is in the middle of its work."""
    console = subprocess.CREATE_NEW_CONSOLE
    command = [OCR, folder / "long.pdf", "--output", folder / "long.txt"]
    command += ["--ocr-all", "--dpi", "600", "--cores", "1"]
    process = subprocess.Popen(command, stderr=subprocess.PIPE, creationflags=console)
    while not any(part.stat().st_size for part in folder.glob("long.txt.*.part")):
        assert process.poll() is None, process.stderr.read()
        time.sleep(0.01)
    # ocr.exe, the engine, and the two Pythons of the command and of its page source.
    running = programs()
    assert len(running) == 4 and process.poll() is None, running
    print("running:", *(Path(name).name for name in running))
    return process


def programs():
    """The engines and Pythons of this `ocr` that are running."""
    code = f"(Get-Process | Where-Object {{ $_.Path -like '{Path(OCR).parent}*' }}).Path"
    found = subprocess.run(["powershell", "-NoProfile", "-Command", code], capture_output=True, text=True)
    return found.stdout.split("\n")[:-1]


def ctrl_c(folder):
    process = start_long(folder)
    press_ctrl_c(process)
    said = process.communicate(timeout=10)[1]
    assert process.returncode == 130 and not said, (process.returncode, said)
    assert not list(folder.glob("long.txt*")) and not programs(), programs()


def killed(folder):
    process = start_long(folder)
    process.kill()
    process.wait()
    time.sleep(1)
    assert not programs(), programs()


def main():
    hear_ctrl_c()
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder).resolve()
        (folder / "text.pdf").write_bytes(text_pdf(2))
        (folder / "long.pdf").write_bytes(text_pdf(3000))
        for check in (long_paths, open_output, ctrl_c, killed):
            check(folder)
            print(f"{check.__name__.replace('_', ' ')}: as it should be")
        shutil.rmtree(f"\\\\?\\{folder}", ignore_errors=True)
        folder.mkdir()


if __name__ == "__main__":
    main()
