# SPDX-License-Identifier: Apache-2.0
"""Does what page_source.py does on systems that can't fork, such as Windows.

    python spawn.py FILE ..      takes the options of page_source.py

Here the parent asks each child for one page at a time, and passes it on once all of it has come. So
a child that crashes leaves no half of a message behind. A child goes on with the next document.
windows/ocr.py uses `Source` directly, with a thread for each document that is read at the same time.
"""

import os
import struct
import subprocess
import sys
import threading
import time

from pages import (
    END, KEPT_BYTES, Pages, Refused, check_file, chosen, failure, load_pdfium, message, options_from,
    refusal
)

PAGE_SECONDS = 60
# The engine had to wait for a page if it takes it at once: within so many seconds, and some more for
# each byte.
AT_ONCE, FOR_BYTE = 0.01, 2e-9
# How to start a child. The options for it follow.
PROGRAM = [sys.executable, "-X", "utf8", os.path.abspath(__file__), "--child"]
IS_WINDOWS = os.name == "nt"
# Only the program that the user has started gets Ctrl-C.
APART = {"creationflags": 0x200} if IS_WINDOWS else {"start_new_session": True}


def write_all(to, *parts):
    for part in parts:
        view = memoryview(part).cast("B")
        while view:
            view = view[os.write(to, view) :]


def binary(file):
    """The number of a standard stream that passes bytes on as they are."""
    if IS_WINDOWS:
        import msvcrt

        msvcrt.setmode(file, os.O_BINARY)
    return file


# --- A child ---


def answer_parent(options):
    """Each question is a file to open, or a page to draw with its turn. The answers are the number of
    pages, or a message for the engine. Both begin with their length."""
    questions, answers = os.fdopen(binary(0), "rb"), binary(1)
    pages = missing = None
    try:
        pages = Pages(load_pdfium(), options)
    except Refused as reason:
        missing = reason
    while size := questions.read(4):
        file, turn, page = questions.read(int.from_bytes(size, "little")).decode().split("\0")
        if missing:
            parts = refusal(missing)
        elif file:
            options.file = file
            try:
                parts = [struct.pack("<Q", pages.open())]
            except Refused as reason:
                parts = refusal(reason)
        else:
            parts = pages.message(int(turn), int(page))
        write_all(answers, struct.pack("<Q", sum(map(len, parts))), *parts)


# --- The parent ---


class Crashed(Exception):
    pass


class Child:
    def __init__(self, options):
        self.command = [*PROGRAM, "--dpi", str(options.dpi)]
        for name in ("password", "pages"):
            if getattr(options, name) is not None:
                self.command += ["--" + name, getattr(options, name)]
        for name in ("ocr_all", "with_pixels", "with_colors"):
            if getattr(options, name):
                self.command.append("--" + name.replace("_", "-"))
        self.process, self.file, self.buffer = None, None, bytearray()

    def open(self, file):
        """The number of pages, or the message that says why there is none."""
        self.file = None
        answer = self.ask(file, "", "")
        if len(answer) != 8:
            return answer
        self.file = file
        return int.from_bytes(answer, "little")

    def draw(self, file, turn, page):
        """The message for a page."""
        try:
            if self.file != file and not isinstance(self.open(file), int):
                raise Crashed("the file doesn't open again")
            return self.ask("", turn, page)
        except Crashed as reason:
            return b"".join(failure(turn, page, reason))

    def ask(self, *question):
        """The answer stays where it is until the next question."""
        if self.process is None:
            pipe = subprocess.PIPE
            self.process = subprocess.Popen(self.command, stdin=pipe, stdout=pipe, bufsize=0, **APART)
        question = "\0".join(map(str, question)).encode()
        is_late = threading.Event()
        timer = threading.Timer(PAGE_SECONDS, lambda: (is_late.set(), self.kill()))
        timer.start()
        try:
            write_all(self.process.stdin.fileno(), struct.pack("<I", len(question)), question)
            return self.read(int.from_bytes(self.read(8), "little"))
        except (OSError, EOFError):
            self.stop()
            reason = "PDFium took too long" if is_late.is_set() else "PDFium crashed"
            raise Crashed(reason) from None
        finally:
            timer.cancel()

    def read(self, size):
        if not size <= len(self.buffer) <= max(size, KEPT_BYTES):
            self.buffer = bytearray(size)
        whole = memoryview(self.buffer)[:size]
        rest = whole
        while rest:
            count = self.process.stdout.readinto(rest)
            if not count:
                raise EOFError
            rest = rest[count:]
        return whole

    def kill(self):
        """Any thread may do this. The one that waits for an answer then gets none."""
        process = self.process
        if process:
            process.kill()

    def stop(self):
        self.kill()
        process, self.process, self.file = self.process, None, None
        if process:
            process.wait()
            process.stdin.close()
            process.stdout.close()


class Source:
    """Sends documents to the engine, one after another. `out` is the number of its pipe, and `jobs`
    how many children there may be at once."""

    def __init__(self, options, jobs, out):
        self.options, self.out = options, out
        self.children = [Child(options) for _ in range(jobs)]
        self.lock = threading.Lock()  # for `out`
        self.places = threading.Lock()  # for `next` and `workers`
        self.error = None

    def send(self, file):
        """Sends all pages of one file. Returns whether it could be opened. If the engine takes no more
        of them, that is an `OSError`."""
        try:
            check_file(file)
            total = self.children[0].open(file)
        except Refused as reason:
            total = b"".join(refusal(reason))
        except Crashed as reason:
            total = b"".join(refusal(f"can't open {file}: {reason}"))
        if not isinstance(total, int):
            self.write(total)
            return False
        self.file, self.pages, self.next = file, chosen(self.options.pages, total), 0
        self.workers = []
        self.work(self.children[0])
        for worker in self.workers:  # This may still get more.
            worker.join()
        if self.error:
            raise self.error
        self.write(message(END, len(self.pages)))
        return True

    def work(self, child):
        """Sends pages with one child until none is left."""
        while (turn := self.take_turn()) is not None:
            answer = child.draw(self.file, turn, self.pages[turn])
            try:
                is_wanted = self.write(answer)
            except OSError as error:
                self.error = error
                self.kill()  # The other workers then come here, too.
                return
            if is_wanted:
                self.add_worker()

    def take_turn(self):
        with self.places:
            if self.error or self.next == len(self.pages):
                return None
            self.next += 1
            return self.next - 1

    def add_worker(self):
        with self.places:
            count = len(self.workers) + 1
            if count < len(self.children) and self.next < len(self.pages):
                self.workers.append(threading.Thread(target=self.work, args=[self.children[count]]))
                self.workers[-1].start()

    def write(self, data):
        """Returns whether the engine was waiting for this."""
        is_free = not self.lock.locked()
        with self.lock:
            start = time.perf_counter()
            write_all(self.out, data)
            return is_free and time.perf_counter() - start < AT_ONCE + FOR_BYTE * len(data)

    def kill(self):
        for child in self.children:
            child.kill()

    def stop(self):
        for child in self.children:
            child.stop()


def main():
    arguments = sys.argv[1:]
    is_child = arguments[:1] == ["--child"]
    try:
        # A child gets its files later.
        options = options_from([*arguments[1:], "later"] if is_child else arguments)
    except ValueError as error:
        print(f"page source: {error}", file=sys.stderr)
        return 2
    if is_child:
        try:
            answer_parent(options)
        except OSError:
            os._exit(1)  # PDFium crashed, or the parent is gone.
        return 0
    files = [options.file]
    if options.list:
        with open(options.list, encoding="utf-8") as file:
            files = file.read().split("\0")[:-1:4]
    source = Source(options, options.jobs, binary(1))
    try:
        return 0 if all([source.send(file) for file in files]) else 1
    except OSError:
        return 1  # Nobody reads the pages.
    finally:
        source.stop()


if __name__ == "__main__":
    sys.exit(main())
