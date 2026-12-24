# SPDX-License-Identifier: Apache-2.0
"""Opens a PDF with PDFium and writes its pages to standard output for the engine.

    python page_source.py FILE [--dpi 200] [--jobs 1] [--ocr-all] [--password ..] [--pages 1-3,7]
    python page_source.py --list LIST ..      the documents that a list names, one after another

A page with a sound text layer goes out as words, and any other as grey pixels. docs/PIPE.md has
the format. PDFs are complex and often damaged, so child processes do the work: if PDFium crashes
or hangs on a page, only that page fails, and a new child goes on with the next one.

It starts with one child, and adds one, up to --jobs, whenever the engine has to wait for a page.
"""

import ctypes
import fcntl
import math
import mmap
import os
import select
import signal
import struct
import sys
import termios
import time

from pdfium import COLOR_BITMAP, GREY_BITMAP, WITH_ANNOTATIONS, Pdfium, PdfiumError
from scans import Scans
from text_layer import sound_words

GREY, WORDS, FAILED, END, JPEG, REFUSED, BOTH = 1, 2, 3, 4, 5, 6, 7
MAX_SIDE = 20_000
MAX_PIXELS = 100_000_000
PAGE_SECONDS = 60
WAIT_MS = 200  # between looks at children that may hang
PIPE_BYTES = 1 << 20
# A page buffer up to this size is kept for the next page.
KEPT_BYTES = 32 << 20
MAX_COLOR_BYTES = 128 << 20
WANTED = b"+"  # what a child tells the parent if the engine had to wait


class Options:
    file = password = pages = list = None
    dpi, jobs, ocr_all, with_pixels, with_colors = 200, 1, False, False, False


def message(kind, turn, page=0, width=0, height=0, stride=0, dpi=0, length=0, has_colors=False):
    sizes = (turn, page, width, height, stride, dpi, length, has_colors)
    return struct.pack("<4sHHIIIIIIQB23x", b"NPG1", 1, kind, *sizes)


def write_all(*parts):
    for part in parts:
        view = memoryview(part).cast("B")
        while view:
            view = view[os.write(1, view) :]


def fitting_dpi(width, height, dpi):
    """The most dots per inch, up to `dpi`, that keep a huge page within the engine's limits."""
    inches = (max(width, 1e-3) / 72, max(height, 1e-3) / 72)
    dpi = min(dpi, (MAX_SIDE - 1) / inches[0], (MAX_SIDE - 1) / inches[1])
    dpi = min(dpi, (MAX_PIXELS / (inches[0] * inches[1])) ** 0.5)
    return max(1, int(dpi))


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


class Child:
    def __init__(self, pdf, options, board, me, bell):
        self.pdf, self.options, self.board, self.me, self.bell = pdf, options, board, me, bell
        self.pixels = [None, None]  # grey, and in color
        self.scans = Scans(pdf, options.file)

    def run(self):
        """Sends pages until none is left. Returns the exit code."""
        pdf, board, me = self.pdf, self.board, self.me
        file, wanted = self.options.file, self.options.pages
        try:
            self.document = pdf.open(file, self.options.password)
        except PdfiumError as error:
            self.send(refusal(f"can't open {file}: {error}"))
            return 1
        total = pdf.GetPageCount(self.document)
        pages = chosen(wanted, total)
        if not pages:
            has = "1 page" if total == 1 else f"{total} pages"
            self.send(refusal(f"{file} has {has}, and none of them is in --pages {wanted}"))
            return 1
        board.total = total
        while (turn := board.take_turn()) < len(pages):
            board.starts[me] = time.monotonic_ns()
            board.turns[me] = turn
            try:
                parts = self.draw(turn, pages[turn])
            except (PdfiumError, ValueError, MemoryError, OSError) as error:
                parts = failure(turn, pages[turn], str(error))
            is_wanted = self.send(parts)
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

    def draw(self, turn, index):
        """The message for one page."""
        pdf, options = self.pdf, self.options
        page = pdf.LoadPage(self.document, index)
        if not page:
            raise PdfiumError("PDFium can't load the page")
        try:
            size = pdf.GetPageWidthF(page), pdf.GetPageHeightF(page)
            dpi = fitting_dpi(*size, options.dpi)
            if not options.ocr_all:
                width, height = whole_size(size, dpi)
                payload = self.words(page, size, dpi)
                if payload is not None and options.with_pixels:
                    pixels = self.grey(page, width, height)
                    length = 4 + len(payload) + len(pixels)
                    colors = self.colors(page, width, height)
                    start = message(BOTH, turn, index, width, height, width, dpi, length, bool(colors))
                    return start, struct.pack("<I", len(payload)), payload, pixels, *colors
                if payload is not None:
                    return message(WORDS, turn, index, width, height, 0, dpi, len(payload)), payload
            scan = self.scans.find(page, size, dpi)
            if scan:
                data, *sides = scan
                (width, height), dpi = scan_size(sides, size, dpi)
                colors = self.colors(page, width, height)
                start = message(JPEG, turn, index, width, height, 0, dpi, len(data), bool(colors))
                return start, data, *colors
            width, height = drawn_size(size, dpi)
            pixels, colors = self.grey(page, width, height), self.colors(page, width, height)
            start = message(GREY, turn, index, width, height, width, dpi, len(pixels), bool(colors))
            return start, pixels, *colors
        finally:
            pdf.ClosePage(page)

    def words(self, page, size, dpi):
        """The page's text layer, or None if it isn't sound."""
        words = sound_words(self.pdf, page, *whole_size(size, dpi))
        if words is None:
            return None
        payload = bytearray()
        for *place, word in words:
            word = word.encode()
            payload += struct.pack("<7I", *place, len(word)) + word
        return payload

    def grey(self, page, width, height):
        # With FPDF_GRAYSCALE, PDFium would turn each color of an image to grey one by one, which
        # takes several times as long. Drawing into a grey image does the same.
        return self.drawn(page, width, height, 0)

    def colors(self, page, width, height):
        """The page in color at half its size, if pictures are wanted, for the end of a message."""
        width, height = (width + 1) // 2, (height + 1) // 2
        if not self.options.with_colors or 3 * width * height > MAX_COLOR_BYTES:
            return []
        return [self.drawn(page, width, height, 1)]

    def drawn(self, page, width, height, is_colored):
        """The page's image, in memory that the next page uses again."""
        row = width * (3 if is_colored else 1)
        pdf, size = self.pdf, row * height
        pixels = self.pixels[is_colored]
        if pixels is None or not size <= len(pixels) <= max(size, KEPT_BYTES):
            pixels = self.pixels[is_colored] = mmap.mmap(-1, max(size, 1))
        address = ctypes.addressof(ctypes.c_char.from_buffer(pixels))
        ctypes.memset(address, 255, size)
        form = COLOR_BITMAP if is_colored else GREY_BITMAP
        bitmap = pdf.bitmap_CreateEx(width, height, form, address, row)
        if not bitmap:
            raise PdfiumError("PDFium can't make an image of this size")
        pdf.RenderPageBitmap(bitmap, page, 0, 0, width, height, 0, WITH_ANNOTATIONS)
        pdf.bitmap_Destroy(bitmap)
        return memoryview(pixels)[:size]


def whole_size(size, dpi):
    return [min(MAX_SIDE, max(1, round(side * dpi / 72))) for side in size]


def drawn_size(size, dpi):
    return [math.ceil(side * dpi / 72) for side in size]


def scan_size(sides, size, dpi):
    """The width, height and dots per inch for a page that is an image with these sides. More than
    the image has would only be slower."""
    own = max(side / inches * 72 for side, inches in zip(sides, size))
    if own >= dpi:
        return drawn_size(size, dpi), dpi
    has_square_pixels = min(side / inches * 72 for side, inches in zip(sides, size)) > 0.98 * own
    dpi = max(1, round(own))
    return sides if has_square_pixels else drawn_size(size, own), dpi


def failure(turn, page, reason):
    reason = shortened(reason)
    return message(FAILED, turn, page, length=len(reason)), reason


def refusal(reason):
    """The last message if no more pages can come. The engine shows the reason to the user."""
    reason = shortened(reason)
    return message(REFUSED, 0, length=len(reason)), reason


def shortened(text):
    # The name of a file may have bytes that aren't UTF-8.
    return text.encode(errors="replace")[:4000].decode(errors="ignore").encode()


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


def chosen(text, total):
    """Page indices from text such as 1-3,7 or 5-, or all."""
    if not text:
        return range(total)
    pages = set()
    for part in text.split(","):
        first, dash, last = part.partition("-")
        end = int(last or first) if last or not dash else total
        pages.update(range(int(first) - 1, min(end, total)))
    return sorted(p for p in pages if 0 <= p < total)


def options_from(arguments):
    """Reads the command line. `argparse` would take longer to load than some pages to draw."""
    options, rest = Options(), iter(arguments)
    files = []
    for argument in rest:
        if argument == "--":
            files += rest
        elif argument == "--ocr-all":
            options.ocr_all = True
        elif argument == "--with-colors":
            options.with_colors = True
        elif argument == "--with-pixels":
            options.with_pixels = True
        elif argument in ("--dpi", "--jobs", "--password", "--pages", "--list"):
            value = next(rest, None)
            if value is None:
                raise ValueError(f"{argument} needs a value")
            if argument in ("--dpi", "--jobs"):
                value = int(value)
            setattr(options, argument[2:], value)
        elif argument.startswith("-"):
            raise ValueError(f"unknown option '{argument}'")
        else:
            files.append(argument)
    if len(files) != (options.list is None) or options.dpi < 1 or not 1 <= options.jobs <= 1024:
        raise ValueError("it takes one file, and a dpi and jobs of at least 1")
    chosen(options.pages, 0)
    options.file = files[0] if files else None
    return options


def is_file(name):
    if os.path.isfile(name):
        return True
    reason = "it isn't a file" if os.path.exists(name) else "there is no such file"
    write_all(*refusal(f"can't open {name}: {reason}"))
    return False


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
    elif not is_file(options.file):
        return 1
    try:
        pdf = Pdfium()
    except (ImportError, OSError, AttributeError):
        install = f"{sys.executable} -m pip install -U pypdfium2"
        write_all(*refusal(f"PDFium is missing or too old. Install it with: {install}"))
        return 2
    try:
        fcntl.fcntl(1, fcntl.F_SETPIPE_SZ, PIPE_BYTES)
    except (AttributeError, OSError):
        pass  # It works with a smaller one too.
    is_whole = True
    for options.file in files:
        if options.list and not is_file(options.file):
            continue
        parent = Parent(pdf, options)
        is_whole = parent.run()
        if not is_whole and not parent.is_refused:
            break
    return 0 if is_whole else 1


if __name__ == "__main__":
    sys.exit(main())
