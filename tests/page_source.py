# SPDX-License-Identifier: Apache-2.0
"""Checks how the page source's processes work together, with a PDFium that is made up. So it needs
no PDFium, and can crash, hang and die at will. Windows has only the processes of spawn.py, and other
systems have those of page_source.py, too.

    python tests/page_source.py
"""

import os
import signal
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "page-source"))
import pages  # noqa: E402
import spawn  # noqa: E402

IS_WINDOWS = os.name == "nt"
if not IS_WINDOWS:
    import page_source  # noqa: E402

PAGES = 12
LONG = 300_000  # bytes, more than fits in some pipes


class FakePdf:
    def __init__(self, case):
        self.case = case

    def open(self, *_):
        if self.case == "crashes at the start":
            os.kill(os.getpid(), signal.SIGSEGV)
        if self.case == "hangs at the start":
            time.sleep(60)
        if self.case == "is no PDF":
            raise pages.PdfiumError("it isn't a PDF")

    def GetPageCount(self, _):
        return PAGES


def fake_draw(self, turn, index):
    case = self.pdf.case
    time.sleep(0.002)
    if case == "crashes on pages" and turn in (0, 3, 4, PAGES - 1):
        os.kill(os.getpid(), signal.SIGSEGV)
    if case == "hangs on a page" and turn == 5:
        time.sleep(60)
    if case == "fails on a page" and turn == 5:
        raise pages.PdfiumError("no such page")
    if case == "dies in a message" and turn == 5:
        if hasattr(self, "board"):
            self.board.lock(1)
            self.board.writer = self.me
        os.write(1, b"NPG1")
        os.kill(os.getpid(), signal.SIGTERM if IS_WINDOWS else signal.SIGKILL)
    pixels = bytes([turn]) * LONG
    return pages.message(1, turn, index, LONG, 1, LONG, 200, LONG), pixels


def options_for(case, jobs):
    options = pages.options_from(["--jobs", str(jobs), __file__])
    wanted = {"has all pages from the third on": "3-", "has none of the pages": "13,20-"}
    options.pages = wanted.get(case)
    return options


def fork(case, jobs):
    """What runs in a process of its own, with its output in a pipe."""
    page_source.PAGE_SECONDS = 0.3
    page_source.Child.draw = fake_draw
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    return page_source.Parent(FakePdf(case), options_for(case, jobs)).run()


def spawned(case, jobs):
    """The same with the processes of spawn.py."""
    spawn.PAGE_SECONDS = 2  # A new process takes longer to start.
    spawn.PROGRAM = [sys.executable, __file__, "child", case]
    source = spawn.Source(options_for(case, jobs), jobs, spawn.binary(1))
    try:
        return source.send(__file__)
    except OSError:
        return False
    finally:
        source.stop()


def child(case, *arguments):
    pages.Pages.draw = fake_draw
    spawn.load_pdfium = lambda: FakePdf(case)
    spawn.answer_parent(pages.options_from([*arguments, "FILE"]))


def messages(stream):
    """The kind and turn of each message, sorted, or None if the stream is damaged."""
    at, found = 0, []
    while at < len(stream):
        mark, version, kind, turn, *_, length = struct.unpack_from("<4sHHIIIIIIQ", stream, at)
        payload = stream[at + 64 : at + 64 + length]
        if (mark, version) != (b"NPG1", 1) or len(payload) != length:
            return None
        if kind == 1 and payload != bytes([turn]) * LONG or kind == 6 and not payload:
            return None
        found.append((kind, turn))
        at += 64 + length
    return sorted(found, key=lambda message: (message[1], message[0]))


def expected(failed=()):
    pages = [(3 if turn in failed else 1, turn) for turn in range(PAGES)]
    return pages + [(4, PAGES)]


CASES = {
    "goes well": (0, expected()),
    "crashes on pages": (0, expected((0, 3, 4, PAGES - 1))),
    "hangs on a page": (0, expected((5,))),
    "fails on a page": (0, expected((5,))),
    "has all pages from the third on": (0, [(1, turn) for turn in range(10)] + [(4, 10)]),
    "has none of the pages": (1, [(6, 0)]),
    "crashes at the start": (1, [(6, 0)]),
    "hangs at the start": (1, [(6, 0)]),
    "is no PDF": (1, [(6, 0)]),
    "dies in a message": (1, None),
}


def fault(way, case, jobs):
    """What is wrong with one case, or None."""
    code, wanted = CASES[case]
    if way == "spawned" and case == "dies in a message":
        code, wanted = 0, expected((5,))  # The parent leaves out what isn't whole.
    command = [sys.executable, __file__, way, case, str(jobs)]
    done = subprocess.run(command, capture_output=True, timeout=60)
    found = messages(done.stdout) if wanted is not None else None
    if done.returncode == code and found == wanted and b"Traceback" not in done.stderr:
        return None
    return f"{way}, {case}, {jobs} processes: exit code {done.returncode}, {found}\n{done.stderr.decode()}"


def goes_on(way):
    """Whether it goes on although nobody reads the pages."""
    process = subprocess.Popen([sys.executable, __file__, way, "goes well", "3"], stdout=subprocess.PIPE)
    process.stdout.close()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        return f"{way}: goes on although nobody reads the pages"


def main():
    ways = ["spawned"] if IS_WINDOWS else ["fork", "spawned"]
    with ThreadPoolExecutor(4) as pool:
        runs = [pool.submit(fault, way, case, jobs) for way in ways for case in CASES for jobs in (1, 2, 5)]
        faults = [run.result() for run in [*runs, *(pool.submit(goes_on, way) for way in ways)]]
    faults = list(filter(None, faults))
    for text in faults:
        print("FAILED:", text)
    if not faults:
        print(f"the page source's processes pass {len(CASES) + 1} cases, {' and '.join(ways)}")
    sys.exit(bool(faults))


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        child(*sys.argv[2:])
    elif len(sys.argv) > 1:
        way, case, jobs = sys.argv[1:]
        sys.exit(not {"fork": fork, "spawned": spawned}[way](case, int(jobs)))
    else:
        main()
