# SPDX-License-Identifier: Apache-2.0
"""Opens a PDF with PDFium and writes its pages to standard output for the engine.

    python page_source.py FILE [--dpi 200] [--jobs 1] [--ocr-all] [--password ..] [--pages 1-3,7]
    python page_source.py --list LIST ..      the documents that a list names, one after another

A page with a sound text layer goes out as words, and any other as grey pixels. docs/PIPE.md has
the format. PDFs are complex and often damaged, so child processes do the work: if PDFium crashes
or hangs on a page, only that page fails, and a new child goes on with the next one.

It starts with one child, and adds one, up to --jobs, whenever the engine has to wait for a page.
"""

import fcntl
import mmap
import os
import select
import signal
import sys
import termios
import time

from pages import (
    END, Pages, Refused, check_file, chosen, failure, load_pdfium, message, options_from, refusal
)

PAGE_SECONDS = 60
WAIT_MS = 200  # between looks at children that may hang
PIPE_BYTES = 1 << 20
WANTED = b"+"  # what a child tells the parent if the engine had to wait


def write_all(*parts):
    for part in parts:
        view = memoryview(part).cast("B")
        while view:
            view = view[os.write(1, view) :]


def nameless_file():
    try:
        return os.memfd_create("locks")
    except AttributeError:  # as in some builds of Python 3.9
        import tempfile

        return tempfile.TemporaryFile()


class Board:
    """What the parent and its children all see: numbers in shared memory, and two locks."""

    def __init__(self, jobs):
        self.numbers = memoryview(mmap.mmap(-1, 8 * (3 + 2 * jobs))).cast("q")
        self.turns = self.numbers[3 : 3 + jobs]  # what each child works on, or -1
        self.starts = self.numbers[3 + jobs :]  # since when, in nanoseconds
        self.total, self.writer = -1, -1
        for me in range(jobs):
            self.turns[me] = -1
        self.file = nameless_file()

    def _number(at):
        def put(self, value):
            self.numbers[at] = value

        return property(lambda self: self.numbers[at], put)

    next = _number(0)  # the next page to draw
    total = _number(1)  # pages in the document, or -1 before it is open
    writer = _number(2)  # the child in the middle of a message, or -1

    # A lock ends with the process that has it.
    def lock(self, which, how=fcntl.LOCK_EX):
        fcntl.lockf(self.file, how, 1, which)

    def unlock(self, which):
        fcntl.lockf(self.file, fcntl.LOCK_UN, 1, which)

    def take_turn(self):
        self.lock(0)
        turn = self.next
        self.next = turn + 1
        self.unlock(0)
        return turn


# --- A child ---


class Child(Pages):
    def __init__(self, pdf, options, board, me, bell):
        super().__init__(pdf, options)
        self.board, self.me, self.bell = board, me, bell

    def run(self):
        """Sends pages until none is left. Returns the exit code."""
        board, me = self.board, self.me
        try:
            total = self.open()
        except Refused as reason:
            self.send(refusal(reason))
            return 1
        pages = chosen(self.options.pages, total)
        board.total = total
        while (turn := board.take_turn()) < len(pages):
            board.starts[me] = time.monotonic_ns()
            board.turns[me] = turn
            is_wanted = self.send(self.message(turn, pages[turn]))
            board.turns[me] = -1
            if is_wanted:
                os.write(self.bell, WANTED)
        return 0

    def send(self, parts):
        """Returns whether the engine was waiting for this page."""
        board = self.board
        board.lock(1)
        if board.writer >= 0:
            os._exit(1)  # That child died in the middle of a message.
        board.writer = self.me
        is_wanted = is_drained()
        write_all(*parts)
        board.writer = -1
        board.unlock(1)
        return is_wanted

def is_drained():
    """Whether the engine has read all that was sent."""
    count = bytearray(4)
    try:
        fcntl.ioctl(1, termios.FIONREAD, count)
    except OSError:
        return True  # not a pipe
    return not any(count)


# --- The parent ---


class Parent:
    def __init__(self, pdf, options):
        self.pdf, self.options = pdf, options
        self.board = Board(options.jobs)
        self.children = [None] * options.jobs
        self.is_refused = False  # Then another document may follow.
        # Children ring this, and so does the system when one of them ends.
        self.bell, self.ring = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        signal.signal(signal.SIGCHLD, lambda *_: None)
        signal.set_wakeup_fd(self.ring, warn_on_full_buffer=False)

    def run(self):
        """Returns whether all pages were sent."""
        try:
            self.start(0)
            is_whole = self.watch()
        finally:
            for child in filter(None, self.children):
                os.kill(child, signal.SIGKILL)
                os.waitpid(child, 0)
            signal.set_wakeup_fd(-1)
            os.close(self.bell)
            os.close(self.ring)
        if is_whole:
            write_all(message(END, self.count()))
        return is_whole

    def start(self, me):
        self.board.starts[me] = time.monotonic_ns()
        child = os.fork()
        if child:
            self.children[me] = child
            return
        code = 1
        try:
            signal.set_wakeup_fd(-1)
            signal.signal(signal.SIGCHLD, signal.SIG_DFL)
            code = Child(self.pdf, self.options, self.board, me, self.ring).run()
        except BaseException:
            sys.excepthook(*sys.exc_info())
        finally:
            sys.stderr.flush()
            os._exit(code)

    def count(self):
        """How many pages there are to send, or 0 before the document is open."""
        total = self.board.total
        return len(chosen(self.options.pages, total)) if total > 0 else 0

    def watch(self):
        """Waits for the children, and replaces those that crash or take too long. Returns whether
        all pages were sent."""
        bell = select.poll()
        bell.register(self.bell, select.POLLIN)
        while any(self.children):
            is_wanted = bool(bell.poll(WAIT_MS)) and WANTED in os.read(self.bell, 4096)
            for me, child in enumerate(self.children):
                if child and not self.check(me, child):
                    return False
            if is_wanted and None in self.children and self.board.next < self.count():
                self.start(self.children.index(None))
        return True

    def check(self, me, child):
        """Looks after one child. Returns whether the others can go on."""
        board = self.board
        turn = board.turns[me]
        is_open = board.total >= 0
        is_late = (turn >= 0 or not is_open) and (
            time.monotonic_ns() - board.starts[me] > PAGE_SECONDS * 1e9
        )
        if is_late:
            self.stop(child, me, turn)
        done, status = os.waitpid(child, os.WNOHANG)
        if not done:
            return True
        self.children[me] = None
        code = os.waitstatus_to_exitcode(status)
        if code == 0:
            return True
        if code == -signal.SIGPIPE:
            return False  # Nobody reads the pages any more.
        reason = "PDFium took too long" if is_late else "PDFium crashed"
        turn = board.turns[me]  # It may have gone on since.
        if code > 0:
            self.is_refused = board.writer < 0
            return False  # It has said why.
        if not is_open:
            write_all(*refusal(f"can't open {self.options.file}: {reason}"))
            self.is_refused = True
            return False
        board.lock(1)
        if board.writer >= 0:
            return False  # The engine sees that the message has no end.
        if turn >= 0:
            page = chosen(self.options.pages, board.total)[turn]
            write_all(*failure(turn, page, reason))
            board.turns[me] = -1
        board.unlock(1)
        self.start(me)
        return True

    def stop(self, child, me, turn):
        # While the parent has the lock, the child isn't in the middle of a message.
        try:
            self.board.lock(1, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return
        if self.board.turns[me] == turn:
            os.kill(child, signal.SIGKILL)
            os.waitid(os.P_PID, child, os.WEXITED | os.WNOWAIT)
        self.board.unlock(1)


def main():
    # Ends without a word if nobody reads the pages, or at Ctrl+C.
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    try:
        options = options_from(sys.argv[1:])
    except ValueError as error:
        print(f"page source: {error}\nusage: {__doc__.splitlines()[2].strip()}", file=sys.stderr)
        return 2
    files = [options.file]
    if options.list:
        with open(options.list, "rb") as file:
            files = [os.fsdecode(name) for name in file.read().split(b"\0")[:-1:4]]
    try:
        pdf = load_pdfium()
    except Refused as reason:
        write_all(*refusal(reason))
        return 2
    try:
        fcntl.fcntl(1, fcntl.F_SETPIPE_SZ, PIPE_BYTES)
    except (AttributeError, OSError):
        pass  # It works with a smaller one too.
    is_whole = True
    for options.file in files:
        try:
            check_file(options.file)
        except Refused as reason:
            write_all(*refusal(reason))
            is_whole = False
            continue
        parent = Parent(pdf, options)
        is_whole = parent.run()
        if not is_whole and not parent.is_refused:
            break
    return 0 if is_whole else 1


if __name__ == "__main__":
    sys.exit(main())
