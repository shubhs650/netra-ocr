# SPDX-License-Identifier: Apache-2.0
"""The command `ocr` for systems without bash, such as Windows. windows/launcher.rs starts it, and says
with NETRA_ENGINE which engine fits the CPU.

It does the same as the scripts `ocr` and page-source/folder.sh, and tests/front_ends.py compares them.
Whoever changes an option there has to change it here, too.
"""

import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "page-source"))
from pages import Options  # noqa: E402
from spawn import APART, IS_WINDOWS, Source  # noqa: E402

HELP = """\
usage: ocr FILE.pdf [--format text|body|markdown|html|word|excel|json|hocr|pdf]
                    [--output FILE] [--cores N] [--dpi N] [--pages 1-3,7] [--ocr-all]
                    [--language auto|en|de|..] [--password TEXT] [--models FOLDER]
                    [--report FILE] [--stats]
       ocr FOLDER --output FOLDER [--again] ..

Reads a PDF and writes its text to standard output, or to a file. If it gets a folder, it reads all
PDFs in it and in the folders inside, and writes a file for each to the other folder. Run the same
command again after a stop, and it goes on where it was.

  --format F        what to write. Without it, the name of the output file tells, such as
                    new.docx or new.html, or else it is text
                    text: all text on the pages
                    body: without running heads, footers and page numbers, and with words in one
                    piece that a line's end splits
                    markdown, html, word: a document with headings, paragraphs, lists and tables
                    excel: all tables, each on a sheet of its own
                    json: all of that, and the place of each line and word
                    hocr: the place of each line and word
                    pdf: the same PDF, in which you can now search, and select and copy text
  --output FILE     where to write. The file only appears once it is complete
  --cores N         how many cores to use, if not all
  --dpi N           dots per inch at which pages are drawn, 200 if not given
  --pages LIST      which pages, such as 1-3,7 or 5- for all from the fifth on
  --ocr-all         read each page's image, even if the PDF has the page's text. With --format
                    pdf, this also replaces invisible text that some other program has added
  --language L      the language of all pages. Without it, each page's own words tell. English is
                    en, and the others are ca, cs, da, de, es, et, fi, fr, ga, hi, hr, hu, is, it,
                    la, lt, lv, mr, mt, nl, no, pl, pt, ro, sk, sl, sv and tr
  --password TEXT   opens an encrypted PDF
  --models FOLDER   other models than those that come with ocr
  --report FILE     a table of all pages, which spreadsheets open, with the share of the words on
                    each that are most likely right. For a folder it is always there, as report.csv
  --again           read all files of a folder, not only new or changed ones
  --stats           show how many pages were read, and how fast

Exit codes: 0 if all went well, 1 if there is no complete output, 2 if something is wrong with
the command, 3 if single pages failed, or single files of a folder."""
ENDINGS = {
    ".docx": "word", ".xlsx": "excel", ".md": "markdown", ".markdown": "markdown", ".html": "html",
    ".htm": "html", ".json": "json", ".hocr": "hocr", ".pdf": "pdf",
}
FORMATS = "text body markdown md html word docx excel xlsx json hocr pdf look".split()
# What a heading or a table is shows in the page's picture, also if its text is known.
WITH_PIXELS = "markdown md html word docx excel xlsx json look".split()
WITH_COLORS = "html word docx".split()
BINARY = "pdf word docx excel xlsx".split()
PAGE_LIST = re.compile("[0-9]+(-[0-9]*)?(,[0-9]+(-[0-9]*)?)*")
FILES = {"body": "txt", "text": "txt", "markdown": "md", "word": "docx", "excel": "xlsx"}
HEAD = "file,page,source,words,quality,error\n"
# Files of at least this size are read one by one on all cores. Each core reads the others, in
# batches of up to so many files and bytes, since starting takes as long as reading a page.
LARGE, MOST = 5_000_000, 32
STOPPED = 130  # the exit code after Ctrl-C
WAIT = 0.2  # On Windows, Ctrl-C has no effect as long as the main thread waits.


class Wrong(Exception):
    """What is wrong with the command."""


class Failed(Exception):
    """Why there is no output."""


class Help(Exception):
    pass


def say(text):
    print(f"ocr: {text}", file=sys.stderr, flush=True)


def reachable(path):
    """The path in a form that works for any length. Windows has a limit of 259 characters for others."""
    if not IS_WINDOWS or len(os.path.abspath(path)) < 220 or path.startswith("\\\\?\\"):
        return path
    path = os.path.abspath(path)
    return "\\\\?\\UNC" + path[1:] if path.startswith("\\\\") else "\\\\?\\" + path


class Command:
    """What the user wants."""

    def __init__(self, arguments):
        self.source = Options()
        self.file = self.format = self.output = self.report = None
        self.name, self.models, self.language = "", str(ROOT / "models"), "auto"
        self.cores = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        self.has_stats = self.is_new = self.replaces = False
        rest = iter(arguments)
        for argument in rest:
            if argument in self.VALUES:
                value = next(rest, None)
                if value is None:
                    raise Wrong(f"{argument} needs a value")
                self.set(argument[2:], value)
            elif argument in ("-h", "--help"):
                raise Help
            elif argument == "--stats":
                self.has_stats = True
            elif argument == "--ocr-all":
                self.source.ocr_all = self.replaces = True
            elif argument == "--again":
                self.is_new = True
            elif argument.startswith("-") and argument != "-":
                raise Wrong(f"unknown option '{argument}'", usage())
            elif self.file:
                raise Wrong(f"it reads one file, not both '{self.file}' and '{argument}'")
            else:
                self.file = argument
        if not self.file:
            raise Wrong(usage())
        if not self.format:
            ending = os.path.splitext(self.output or "")[1].lower()
            self.format = "text" if os.path.isdir(self.file) else ENDINGS.get(ending, "text")
        self.source.with_pixels = self.format in WITH_PIXELS
        self.source.with_colors = self.format in WITH_COLORS

    VALUES = {
        "--" + name
        for name in "cores format language output models dpi pages password report name".split()
    }

    def set(self, name, value):
        if name == "cores":
            if not re.fullmatch("[0-9]{1,4}", value) or not 1 <= int(value) <= 1024:
                raise Wrong(f"--cores needs a number from 1 to 1024, not '{value}'")
            self.cores = int(value)
        elif name == "dpi":
            if not re.fullmatch("[0-9]{1,5}", value) or not 1 <= int(value) <= 10000:
                raise Wrong(f"--dpi needs a number from 1 to 10000, not '{value}'")
            self.source.dpi = int(value)
        elif name == "pages":
            if not PAGE_LIST.fullmatch(value):
                raise Wrong(f"--pages needs page numbers such as 1-3,7, not '{value}'")
            self.source.pages = value
        elif name == "format":
            if value not in FORMATS:
                known = "text, body, markdown, html, word, excel, json, hocr or pdf"
                raise Wrong(f"--format needs {known}, not '{value}'")
            self.format = value
        elif name == "language":
            if value != "auto" and not re.fullmatch("[a-z]{2}", value):
                raise Wrong(f"--language needs a name of two letters such as de, or auto, not '{value}'")
            self.language = value
        elif name == "password":
            self.source.password = value
        else:
            setattr(self, name, value)


def usage():
    return "\n".join(line.strip() for line in HELP.split("\n")[:5])


class Engines:
    """Starts engines, each with a source of pages, and can stop them all."""

    def __init__(self, command):
        self.command = command
        self.running, self.is_stopped = [], False

    def read(self, files, cores, options, output=None, errors=None):
        """Reads the files with one engine, and returns its exit code."""
        command = self.command
        engine = [os.environ["NETRA_ENGINE"], "--models", command.models, "--cores", str(cores)]
        if command.replaces and command.format == "pdf":
            engine.append("--replace-text")
        engine += ["--format", command.format, "--language", command.language, *options]
        try:
            process = subprocess.Popen(
                engine, stdin=subprocess.PIPE, stdout=output, stderr=errors, bufsize=0, **APART
            )
        except OSError as error:
            raise Failed(f"the engine doesn't start: {error}") from None
        run = process, Source(command.source, cores, process.stdin.fileno())
        self.running.append(run)
        if self.is_stopped:
            self.stop()
        try:
            for file in files:
                run[1].send(file)
        except OSError:
            pass  # The engine is gone. Its exit code says why.
        run[1].stop()
        process.stdin.close()
        status = process.wait()
        self.running.remove(run)
        if status not in range(4) and not self.is_stopped:
            raise Failed("the engine crashed")
        return status

    def read_one(self, file, output, report, name, cores, errors=None):
        """Reads one file as a whole, and returns the engine's exit code."""
        options = ["--original", reachable(file)] if self.command.format == "pdf" else []
        if report:
            options += ["--report", reachable(report), "--name", name]
        if self.command.has_stats:
            options.append("--stats")
        if not output:
            return self.read([file], cores, options, None, errors)
        part = f"{output}.{os.getpid()}.part"
        try:
            to = open(reachable(part), "wb")
        except OSError:
            raise Failed(f"can't write {output}") from None
        is_whole = False
        try:
            with to:
                status = self.read([reachable(file)], cores, options, to, errors)
            is_whole = status in (0, 3) and not self.is_stopped
            if is_whole:
                replace(part, output)
            return status
        finally:
            if not is_whole:
                remove(part)

    def stop(self):
        self.is_stopped = True
        for process, source in list(self.running):
            process.kill()
            source.kill()


class Folder:
    """Reads all PDFs of a folder.

    OUTPUT/.netra/pages keeps a table with the pages of each file that was read, and
    OUTPUT/report.csv is all of them. A file is done if its output and its table are newer than
    itself."""

    def __init__(self, command, engines):
        self.command, self.engines = command, engines
        self.old, self.new = command.file, command.output
        if not self.new:
            raise Wrong("a folder needs --output with another folder")
        if command.report:
            raise Wrong("the report on a folder is report.csv in the other folder")
        if command.format == "pdf" and os.path.realpath(self.old) == os.path.realpath(self.new):
            raise Wrong("the new PDFs need another folder than the old ones")
        self.ending = FILES.get(command.format, command.format)
        self.tables = os.path.join(self.new, ".netra", "pages")
        self.count, self.is_stopping = 0, False

    def read(self):
        try:
            os.makedirs(reachable(self.tables), exist_ok=True)
            self.lock = open(os.path.join(self.new, ".netra", "lock"), "a")
        except OSError:
            raise Failed(f"can't write to {self.new}") from None
        if not is_locked(self.lock):
            raise Failed(f"another run is writing to {self.new}")
        self.remove_rest()
        files = sorted(files_in(self.old, lambda name: name.lower().endswith(".pdf"), self.new))
        if not files:
            raise Failed(f"there is no PDF in {self.old}")
        todo = [name for name in files if self.command.is_new or not self.is_done(name)]
        self.files, self.before = files, len(files) - len(todo)
        if self.before:
            say(f"{self.before} of {len(files)} files are done already")
        on_stop(self.stop)
        self.read_all({name: os.path.getsize(self.path(name)) for name in todo})
        if sys.stderr.isatty():
            print("\r" + " " * 40, end="\r", file=sys.stderr, flush=True)
        if self.is_stopping:
            say("stopped. The same command goes on from here")
            return STOPPED
        return self.report()

    def read_all(self, sizes):
        cores = self.command.cores
        large = [name for name, size in sizes.items() if size >= LARGE]
        small = [name for name, size in sizes.items() if size < LARGE]
        with ThreadPoolExecutor(1) as pool:
            finish([pool.submit(self.read_one, name, cores) for name in large])
        # Several batches for each core, so that all are busy to the end.
        most = max(1, min(MOST, len(small) // cores // 4))
        batches, batch, size = [], [], 0
        for name in small:
            batch.append(name)
            size += sizes[name]
            if len(batch) == most or size >= LARGE or name is small[-1]:
                batches.append(batch)
                batch, size = [], 0
        with ThreadPoolExecutor(cores) as pool:
            finish([pool.submit(self.read_batch, batch) for batch in batches])

    def stop(self, *_):
        """Finishes the files that are being read, and stops them at the second time."""
        if self.is_stopping:
            self.engines.stop()
        self.is_stopping = True
        # This may come in the middle of another output, where `print` would fail.
        os.write(2, b"ocr: finishing the files that are being read\n")

    def path(self, name):
        return reachable(os.path.join(self.old, name))

    def target(self, name):
        return os.path.join(self.new, f"{name.removesuffix('.pdf')}.{self.ending}")

    def table(self, name):
        return os.path.join(self.tables, name + ".csv")

    def is_done(self, name):
        try:
            made = [os.stat(reachable(path)) for path in (self.target(name), self.table(name))]
        except OSError:
            return False
        return min(file.st_mtime_ns for file in made) > os.stat(self.path(name)).st_mtime_ns

    def start(self, name):
        """Makes room for what comes from one file."""
        for path in (self.target(name), self.table(name)):
            os.makedirs(reachable(os.path.dirname(path)), exist_ok=True)
        remove(self.table(name))

    def show_count(self, more):
        self.count += more
        if sys.stderr.isatty():
            text = f"\rocr: file {self.before + self.count} of {len(self.files)} "
            print(text, end="", file=sys.stderr, flush=True)

    def read_one(self, name, cores, is_new=True):
        if self.engines.is_stopped or is_new and self.is_stopping:
            return
        if is_new:
            self.show_count(1)
        self.start(name)
        table, said = self.table(name), ""
        with tempfile.TemporaryFile() as errors:
            try:
                file, target = os.path.join(self.old, name), self.target(name)
                status = self.engines.read_one(file, target, table, name, cores, errors)
                errors.seek(0)
                said = errors.read().decode(errors="replace").strip().split("\n")[-1]
                said = said.partition(": ")[2] or said
            except Failed as reason:
                status, said = 1, str(reason)
        if self.engines.is_stopped:
            remove(table)
        elif status not in (0, 3):
            remove(self.target(name))
            with open(reachable(table), "w", encoding="utf-8", newline="") as file:
                file.write(f"{HEAD}{quoted(name)},,,,,{quoted(said)}\n")
            say(f"{name}: {said}")

    def read_batch(self, names):
        """Reads small files with one page source and one engine. What they leave out, because one of
        them crashed, is read again file by file."""
        if self.is_stopping:
            return
        self.show_count(len(names))
        places = []
        for name in names:
            self.start(name)
            places += [self.path(name), reachable(self.target(name)), reachable(self.table(name)), name]
        number, texts = tempfile.mkstemp(prefix="list.", dir=os.path.join(self.new, ".netra"))
        with open(number, "wb") as file:
            file.write("".join(place + "\0" for place in places).encode())
        try:
            self.engines.read(places[::4], 1, ["--list", texts])
        except Failed:
            pass
        remove(texts)
        for name in names:
            if not os.path.exists(reachable(self.table(name))):
                self.read_one(name, 1, is_new=False)

    def remove_rest(self):
        """Removes what a run that was killed has left."""
        part = re.compile(rf".*\.{self.ending}\..*\.part", re.DOTALL)
        for name in files_in(self.new, part.fullmatch):
            remove(os.path.join(self.new, name))
        for entry in os.scandir(os.path.join(self.new, ".netra")):
            if entry.name.startswith("list."):
                remove(entry.path)

    def report(self):
        """Puts the tables of all files together, and says what one should look at."""
        rows, failed = [], 0
        for name in self.files:
            failed += not os.path.exists(reachable(self.target(name)))
            with open(reachable(self.table(name)), encoding="utf-8", newline="") as file:
                rows += file.read().split("\n")[1:-1]
        with open(os.path.join(self.new, "report.csv"), "w", encoding="utf-8", newline="") as file:
            file.write(HEAD + "".join(row + "\n" for row in rows))
        # The last column says why a page failed, and is empty for all others.
        doubtful = sum(bool(re.search(r",ocr,[0-9]+,0\.[0-8][0-9]*,$", row)) for row in rows)
        broken = sum(bool(re.search(",[0-9]*,,[0-9]*,,.+$", row)) for row in rows) - failed
        read, pages = len(self.files) - failed, len(rows) - failed
        say(f"read {some(read, 'file')} with {some(pages, 'page')} into {self.new}")
        if doubtful:
            say(f"look at {some(doubtful, 'page')} with a quality below 0.9 in report.csv")
        if broken:
            say(f"{some(broken, 'page')} failed, and report.csv says why")
        if failed:
            say(f"{some(failed, 'file')} failed, and report.csv says why")
        return 3 if broken + failed else 0


def files_in(folder, is_wanted, skipped=None, below=""):
    """The names of files in a folder and the ones inside, with / between their parts."""
    for entry in os.scandir(reachable(os.path.join(folder, below))):
        name = below + entry.name
        if entry.is_dir(follow_symlinks=False):
            if not skipped or os.path.realpath(entry.path) != os.path.realpath(skipped):
                yield from files_in(folder, is_wanted, skipped, name + "/")
        elif entry.is_file(follow_symlinks=False) and is_wanted(name):
            yield name


def is_locked(file):
    """Locks a file for this run, if no other has it. The lock ends with this process."""
    try:
        if IS_WINDOWS:
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def finish(runs):
    while wait(runs, timeout=WAIT).not_done:
        pass
    for run in runs:
        run.result()


def some(count, name):
    return f"{count} {name}" if count == 1 else f"{count} {name}s"


def quoted(text):
    return '"' + text.replace('"', '""') + '"'


def replace(part, output):
    try:
        os.replace(reachable(part), reachable(output))
    except OSError:
        remove(part)
        why = ". Is it open in another program?" if os.path.isfile(reachable(output)) else ""
        raise Failed(f"can't write {output}{why}") from None


def remove(path):
    try:
        os.remove(reachable(path))
    except OSError:
        pass


def main():
    try:
        command = Command(sys.argv[1:])
        engines = Engines(command)
        if os.path.isdir(command.file):
            return Folder(command, engines).read()
        if command.format in BINARY and not command.output and sys.stdout.isatty():
            raise Wrong(f"{command.format} can't be shown here, so add --output FILE")
        return read_file(command, engines)
    except Help:
        print(HELP)
        return 0
    except Wrong as reasons:
        for reason in reasons.args:
            print(reason if reason == usage() else f"ocr: {reason}", file=sys.stderr)
        return 2
    except Failed as reason:
        say(reason)
        return 1


def read_file(command, engines):
    done = []

    def read():
        try:
            name = command.name or os.path.basename(command.file)
            done.append(engines.read_one(command.file, command.output, command.report, name, command.cores))
        except Failed as reason:
            done.append(reason)

    on_stop(lambda *_: engines.stop())
    reader = threading.Thread(target=read)
    reader.start()
    while reader.is_alive():
        reader.join(WAIT)
    if engines.is_stopped:
        return STOPPED
    if isinstance(done[0], Failed):
        raise done[0]
    return done[0]


def on_stop(do):
    """What to do at Ctrl-C."""
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), do)


if __name__ == "__main__":
    sys.exit(main())
