# SPDX-License-Identifier: Apache-2.0
"""Opens a PDF with PDFium and writes its pages to standard output for the engine.

    python page_source.py FILE [--dpi 200] [--jobs 1] [--ocr-all] [--password ..] [--pages 1-3,7]

A page with a sound text layer goes out as words, and any other as grey pixels. docs/PIPE.md has
the format. PDFs are complex and often damaged, so child processes do the work: if PDFium crashes
or hangs on a page, only that page fails, and a new child goes on with the next one.
"""

import argparse
import ctypes
import multiprocessing as mp
import os
import signal
import struct
import sys
import time

import pypdfium2 as pdfium
import pypdfium2.raw as raw

GREY, WORDS, FAILED, END = 1, 2, 3, 4
MAX_SIDE = 20_000
MAX_PIXELS = 100_000_000
PAGE_SECONDS = 60


def message(kind, turn, page=0, width=0, height=0, stride=0, dpi=0, length=0):
    return struct.pack(
        "<4sHHIIIIIIQ24x", b"NPG1", 1, kind, turn, page, width, height, stride, dpi, length
    )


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


# --- The text layer ---


def is_sound(page, text, count):
    """Whether the text layer can stand in for reading the page's image."""
    shown = [c for c in text if not c.isspace()]
    if len(shown) < 16:
        return False
    is_bad = lambda c: c == "\ufffd" or "\ue000" <= c <= "\uf8ff" or (c < " " and c != "\x02")
    if sum(map(is_bad, shown)) > 0.01 * len(shown):
        return False
    letters = [c.lower() for c in shown if c.isalpha()]
    digits = sum(c.isdigit() for c in shown)
    if len(letters) + digits < 0.4 * len(shown):
        return False
    # A font with a wrong character map gives letters, but not words.
    if len(letters) > 100:
        vowels = sum(c in "aeiouy" for c in letters) / len(letters)
        if not 0.2 < vowels < 0.6:
            return False
    # Text over a scan comes from some other OCR engine, or is only a stamp.
    left, bottom, right, top = page.get_bbox()
    area = max((right - left) * (top - bottom), 1e-6)
    covered = 0.0
    for image in page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE], max_depth=4):
        try:
            l, b, r, t = image.get_bounds()
        except pdfium.PdfiumError:
            continue
        covered += max(0, min(r, right) - max(l, left)) * max(0, min(t, top) - max(b, bottom))
    return covered < 0.5 * area


def words_of(page, textpage, count, width, height):
    """The words of the text layer: (block, line, left, top, right, bottom, text), in pixels."""
    corners = [ctypes.c_double() for _ in range(4)]
    refs = [ctypes.byref(c) for c in corners]
    x, y = ctypes.c_int(), ctypes.c_int()
    words, chars, box = [], [], None
    block = line = 0
    last = None  # the pixel box of the line before

    def to_pixels(px, py):
        raw.FPDF_PageToDevice(page, 0, 0, width, height, 0, px, py, x, y)
        return min(max(x.value, 0), width), min(max(y.value, 0), height)

    def end_word():
        nonlocal chars, box
        if chars and box:
            (x0, y0), (x1, y1) = to_pixels(box[0], box[3]), to_pixels(box[2], box[1])
            bounds = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            words.append([block, line, *bounds, "".join(chars)])
        chars, box = [], None

    def end_line():
        nonlocal line, block, last
        end_word()
        mine = [w for w in words[-512:] if w[1] == line]
        if not mine:
            return
        here = (min(w[2] for w in mine), min(w[3] for w in mine), max(w[5] for w in mine))
        if last is not None:
            tall = max(here[2] - here[1], 1)
            if here[1] - last[2] > 0.8 * tall or here[1] < last[1] - 0.5 * tall:
                block += 1
                for w in mine:
                    w[0] = block
        last = here
        line += 1

    for i in range(count):
        code = raw.FPDFText_GetUnicode(textpage, i)
        c = chr(code) if code < 0x110000 and not 0xD800 <= code < 0xE000 else "\ufffd"
        if c in "\r\n":
            if c == "\n":
                end_line()
            continue
        if c.isspace():
            end_word()
            continue
        # PDFium marks a hyphen at the end of a line this way, and leaves the line break out.
        ends_line = c == "\x02"
        chars.append("-" if ends_line else c)
        if raw.FPDFText_GetCharBox(textpage, i, refs[0], refs[2], refs[1], refs[3]):
            l, b, r, t = (corners[0].value, corners[1].value, corners[2].value, corners[3].value)
            box = [l, b, r, t] if box is None else [
                min(box[0], l), min(box[1], b), max(box[2], r), max(box[3], t)
            ]
        if ends_line:
            end_line()
    end_line()
    return words


# --- One page ---


def send_page(document, turn, index, options, lock):
    page = document[index]
    dpi = fitting_dpi(*page.get_size(), options.dpi)
    if not options.ocr_all:
        textpage = page.get_textpage()
        count = textpage.count_chars()
        text = textpage.get_text_range() if count > 0 else ""
        if is_sound(page, text, count):
            width = min(MAX_SIDE, max(1, round(page.get_width() * dpi / 72)))
            height = min(MAX_SIDE, max(1, round(page.get_height() * dpi / 72)))
            payload = b""
            for *place, word in words_of(page, textpage, count, width, height):
                word = word.encode()
                payload += struct.pack("<7I", *place, len(word)) + word
            with lock:
                write_all(message(WORDS, turn, index, width, height, 0, dpi, len(payload)), payload)
            return
    bitmap = page.render(scale=dpi / 72, grayscale=True)
    width, height, stride = bitmap.width, bitmap.height, bitmap.stride
    head = message(GREY, turn, index, width, height, stride, dpi, stride * height)
    with lock:
        write_all(head, bitmap.buffer)


def child(options, pages, shared, me, lock):
    document = pdfium.PdfDocument(options.file, password=options.password)
    while True:
        with shared.next.get_lock():
            turn = shared.next.value
            shared.next.value += 1
        if turn >= len(pages):
            return
        shared.started[me] = time.monotonic()
        shared.turn[me] = turn
        try:
            send_page(document, turn, pages[turn], options, lock)
        except (pdfium.PdfiumError, ValueError, MemoryError, OSError) as error:
            if isinstance(error, BrokenPipeError):
                return
            send_failure(turn, pages[turn], str(error), lock)
        shared.turn[me] = -1


def send_failure(turn, page, reason, lock):
    reason = reason.encode()[:1000].decode(errors="ignore").encode()
    with lock:
        write_all(message(FAILED, turn, page, length=len(reason)), reason)


# --- The parent ---


class Shared:
    """What the parent and its children both see."""

    def __init__(self, jobs):
        self.next = mp.Value("q", 0)
        self.turn = mp.Array("q", [-1] * jobs, lock=False)
        self.started = mp.Array("d", [0.0] * jobs, lock=False)


def run(options):
    if not os.path.isfile(options.file):
        print(f"page source: no such file: {options.file}", file=sys.stderr)
        return 1
    # The parent opens the file only to count its pages, in a process that may crash too.
    context = mp.get_context("fork")
    receive, send = context.Pipe(False)

    def count():
        try:
            send.send(len(pdfium.PdfDocument(options.file, password=options.password)))
        except (pdfium.PdfiumError, OSError) as error:
            send.send(str(error))

    counter = context.Process(target=count)
    counter.start()
    send.close()
    try:
        total = receive.recv() if receive.poll(PAGE_SECONDS) else "PDFium took too long"
    except EOFError:
        total = "PDFium crashed"
    counter.kill()
    counter.join()
    if isinstance(total, str):
        print(f"page source: can't open {options.file}: {total}", file=sys.stderr)
        return 1

    pages = chosen(options.pages, total)
    jobs = max(1, min(options.jobs, len(pages)))
    shared, lock = Shared(jobs), context.Lock()
    start = lambda me: context.Process(target=child, args=(options, pages, shared, me, lock))
    children = [start(me) for me in range(jobs)]
    for process in children:
        process.start()
    try:
        is_whole = watch(children, start, shared, lock, pages)
    finally:
        for process in filter(None, children):
            process.kill()
    if is_whole:
        write_all(message(END, len(pages)))
    return 0 if is_whole else 1


def watch(children, start, shared, lock, pages):
    """Waits for the children, and replaces those that crash or take too long. Returns whether all
    pages were sent."""
    while any(children):
        for me, process in enumerate(children):
            if process is None:
                continue
            turn = shared.turn[me]
            is_late = turn >= 0 and time.monotonic() - shared.started[me] > PAGE_SECONDS
            if is_late and lock.acquire(block=False):
                # While the parent has the lock, the child isn't in the middle of a message.
                if shared.turn[me] == turn:
                    process.kill()
                    process.join()
                lock.release()
            if process.is_alive():
                continue
            process.join()
            if process.exitcode == -signal.SIGPIPE:
                # Nobody reads the pages any more. The child still has the lock.
                return False
            turn = shared.turn[me]
            if turn >= 0:
                reason = "took too long" if is_late else "PDFium crashed"
                send_failure(turn, pages[turn], reason, lock)
                shared.turn[me] = -1
                children[me] = start(me)
                children[me].start()
            elif process.exitcode != 0:
                print("page source: a child failed", file=sys.stderr)
                return False
            else:
                children[me] = None
        time.sleep(0.002)
    return True


def chosen(text, total):
    """Page indices from text such as 1-3,7, or all."""
    if not text:
        return list(range(total))
    pages = set()
    for part in text.split(","):
        first, _, last = part.partition("-")
        pages.update(range(int(first) - 1, int(last or first)))
    return sorted(p for p in pages if 0 <= p < total)


def main():
    parser = argparse.ArgumentParser(description="Writes a PDF's pages for the Netra engine.")
    parser.add_argument("file")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--jobs", type=int, default=1, help="processes that render pages")
    parser.add_argument("--ocr-all", action="store_true", help="ignore text layers")
    parser.add_argument("--password")
    parser.add_argument("--pages", help="such as 1-3,7")
    options = parser.parse_args()
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    sys.exit(run(options))


if __name__ == "__main__":
    main()
