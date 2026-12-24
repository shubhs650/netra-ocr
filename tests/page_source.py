# SPDX-License-Identifier: Apache-2.0
"""Checks how the page source's processes work together, with a PDFium that is made up. So it needs
no PDFium, and can crash, hang and die at will.

    python tests/page_source.py
"""

import os
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "page-source"))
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
            raise page_source.PdfiumError("it isn't a PDF")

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
        raise page_source.PdfiumError("no such page")
    if case == "dies in a message" and turn == 5:
        self.board.lock(1)
        self.board.writer = self.me
        os.write(1, b"NPG1")
        os.kill(os.getpid(), signal.SIGKILL)
    pixels = bytes([turn]) * LONG
    return page_source.message(1, turn, index, LONG, 1, LONG, 200, LONG), pixels


def child(case, jobs):
    """What runs in a process of its own, with its output in a pipe."""
    pages = {"has all pages from the third on": "3-", "has none of the pages": "13,20-"}
    page_source.PAGE_SECONDS = 0.3
    page_source.Child.draw = fake_draw
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    options = page_source.options_from(["--jobs", str(jobs), "FILE"])
    options.pages = pages.get(case)
    sys.exit(0 if page_source.Parent(FakePdf(case), options).run() else 1)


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


def main():
    is_good = True
    for case, (code, wanted) in CASES.items():
        for jobs in (1, 2, 5):
            command = [sys.executable, __file__, case, str(jobs)]
            done = subprocess.run(command, capture_output=True, timeout=30)
            found = messages(done.stdout) if wanted is not None else None
            if done.returncode != code or found != wanted or b"Traceback" in done.stderr:
                is_good = False
                print(f"FAILED: {case}, {jobs} processes: exit code {done.returncode}, {found}")
                print(done.stderr.decode())
    # Nobody reads the pages.
    command = [sys.executable, __file__, "goes well", "3"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    process.stdout.close()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        is_good = False
        print("FAILED: goes on although nobody reads the pages")
    if is_good:
        print(f"the page source's processes pass {len(CASES) + 1} cases")
    sys.exit(not is_good)


if __name__ == "__main__":
    child(sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 1 else main()
