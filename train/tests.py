# SPDX-License-Identifier: Apache-2.0
"""Tests of the training code that need no downloads:  python train/tests.py"""

import random
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from netra.charset import CHARSET, plain, to_charset  # noqa: E402
from netra.fastpage import FastPage  # noqa: E402
from netra.language import differences  # noqa: E402
from netra.page import Frame, Line, Page, widen  # noqa: E402
from netra.score import best_path, distance  # noqa: E402
from netra.targets import targets  # noqa: E402


def test_fast_page_is_page():
    """The compiled cleaning and cutting give the same bits as the plain ones."""
    r = np.random.default_rng(0)
    for i in range(24):
        h, w = int(r.integers(40, 400)), int(r.integers(60, 1200))
        grey = r.normal(230, 8, (h, w))
        for _ in range(w // 4):
            y, x = r.integers(0, h - 6), r.integers(0, w - 6)
            grey[y : y + 5, x : x + 3] = r.integers(0, 120)
        grey = np.clip(grey, 0, 255).astype(np.uint8)
        a, bend = r.normal(0, 0.01), float(r.normal(0, 1e-4)) * (i % 2)
        line = Line(w / 2 + r.normal(), h / 2 + r.normal(), float(np.cos(a)), float(np.sin(a)),
                    w * 0.8, float(r.uniform(15, h * 0.8)), bend)
        plain_page, fast = Page(grey), FastPage(grey)
        assert (plain_page.cut(line) == fast.cut(line)).all()
        assert all((x == y).all() for x, y in zip(plain_page.levels, fast.levels))
        one, two = plain_page.finder_input(i % 4, a), fast.finder_input(i % 4, a)
        assert (one[0] == two[0]).all() and one[1] == two[1]


def test_targets():
    """A line's core covers the middle half of its box."""
    line = Line(cx=200, cy=96, ux=1, uy=0, length=160, height=32)
    core, size, counts = targets((96, 208), Frame(0, 0, 2, 0), [line])
    rows = np.stack([core[0], core[1]], 1).reshape(-1, core.shape[2])  # a row covers 4 px of page
    assert (np.flatnonzero(rows.max(1) > 127) == [20 + 2, 23, 24, 25]).all()
    columns = np.flatnonzero(rows[23] > 127)
    assert columns[0] == 120 // 8 and columns[-1] == 280 // 8 - 1
    assert abs(size[12, 20] - np.log2(16 / 12)) < 1e-3 and counts.all()


def test_scoring():
    assert distance("kitten", "sitting") == 3 and distance("", "ab") == 2
    assert plain("“Ø 5 mm” — 10⁻³") == '"Ø 5 mm" - 10-3'
    assert plain("Index ........ 12") == plain("Index . . . . . 12") == "Index .... 12"
    assert to_charset("ﬁt −5 μm") == "fit -5 µm"
    scores = np.zeros((7, len(CHARSET) + 1))
    for t, c in enumerate([0, 5, 5, 0, 5, 7, 0]):
        scores[t, c] = 1
    assert best_path(scores) == (CHARSET[4] * 2 + CHARSET[6]).strip()


def tiny_pdf(shows) -> bytes:
    """A PDF of one page, 400 by 200 pt, with texts in Helvetica: (x, y, size, text)."""
    content = "".join(f"BT /F {size} Tf {x} {y} Td ({text}) Tj ET\n" for x, y, size, text in shows)
    font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Contents 4 0 R /Resources << /Font << /F {font} >> >> >>",
               f"<< /Length {len(content)} >>\nstream\n{content}endstream"]
    out, places = "%PDF-1.4\n", []
    for i, body in enumerate(objects, 1):
        places.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n"
    table = "".join(f"{at:010} 00000 n \n" for at in places)
    return f"{out}xref\n0 5\n0000000000 65535 f \n{table}trailer << /Size 5 /Root 1 0 R >>\nstartxref\n{len(out)}\n%%EOF".encode()


def test_pdf_lines():
    """Two columns, a raised digit, a line written in two goes, and a number far to the right."""
    import pypdfium2

    from netra.pdftext import Page as PdfPage

    data = tiny_pdf([(20, 150, 10, "Depth of 25 mm"), (92, 154, 6, "2"), (200, 150, 10, "Right column"),
                     (20, 130, 10, "Two"), (42, 130, 10, "goes"), (150, 130, 10, "1171")])
    page = PdfPage(pypdfium2.PdfDocument(data), 0, 144)
    lines = {line.text: line for line in page.lines()}
    assert set(lines) == {"Depth of 25 mm²", "Right column", "Two goes", "1171"}, set(lines)
    x0, x1, top, bottom = lines["Two goes"].box
    assert 38 < x0 < 42 and 124 < x1 < 132 and 124 < top < 127 and 143 < bottom < 146
    ink = np.flatnonzero(page.grey[115:155, 30:130].min(1) < 128) + 115
    assert abs(ink[0] - top) < 2 and abs(ink[-1] - bottom) < 2


def test_blocks():
    """A page number alone: its small image, written and read again, has the core on the number."""
    import cv2

    from netra import blocks
    from netra.pagegen import MadePage

    grey = np.full((900, 700), 255, np.uint8)
    cv2.putText(grey, "27", (330, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2, cv2.LINE_AA)
    rows, columns = np.flatnonzero(grey.min(1) < 128), np.flatnonzero(grey.min(0) < 128)
    line = Line((columns[0] + columns[-1]) / 2, (rows[0] + rows[-1]) / 2, 1, 0, columns[-1] - columns[0], 1.4 * (rows[-1] - rows[0]))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "0.npz")
        blocks.save(path, MadePage(grey, [line], ["27"]), random.Random(0), 5)
        made = list(blocks.read(path))
    assert len(made) == 5
    for image, core, size, counts in made:
        assert max(image.shape) <= 240 and image.shape[0] % 16 == image.shape[1] % 16 == 0
        ink = np.argwhere(image > 128)
        cells = np.argwhere(core.max(0) > 127)
        assert np.abs(ink.mean(0) - (4 * cells + 2).mean(0)).max() < 4 and counts.all()
        assert np.ptp(size[core.max(0) > 127]) < 0.01


def test_letters():
    """A letter cut out of a line stands alone, and its line's box is around it."""
    import cv2

    from netra import blocks
    from netra.pagegen import MadePage

    grey = np.full((900, 700), 255, np.uint8)
    cv2.putText(grey, "HILFE", (100, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2, cv2.LINE_AA)
    rows, columns = np.flatnonzero(grey.min(1) < 128), np.flatnonzero(grey.min(0) < 128)
    line = Line((columns[0] + columns[-1]) / 2, (rows[0] + rows[-1]) / 2, 1, 0, columns[-1] - columns[0], 1.2 * (rows[-1] - rows[0]))
    made = list(blocks.alone(MadePage(grey, [line], ["HILFE"]), random.Random(0), 5))
    assert len(made) == 5
    for image, (letter,), ignore in made:
        ink = np.flatnonzero(image.min(0) < 128)
        assert abs(letter.cx - (ink[0] + ink[-1] + 1) / 2) < 1.5 and abs(letter.length - len(range(ink[0], ink[-1] + 1))) < 3
        rows = np.flatnonzero(image.min(1) < 128)
        assert abs(letter.cy - (rows[0] + rows[-1]) / 2) < 1.5 and letter.height == line.height and not ignore


def test_gaps():
    """A gap counts as closed only if all of it is, and a narrow one or one of unknown cells never."""
    from train_finder import count_gaps

    truth, found, counts = np.zeros((4, 30), bool), np.zeros((4, 30), bool), np.ones((4, 30), bool)
    truth[:, 2:8] = truth[:, 12:20] = truth[:, 22:25] = True
    found[0, 2:25] = found[1, 2:11] = found[3, 2:25] = True
    counts[3, 9] = False
    # Of the two gaps in each row, the unknown cell takes one away.
    assert count_gaps(truth, found, counts) == (7, 3)


def test_tears():
    """A piece of text counts as torn only if two cells or more are missing inside it, not at an end."""
    from train_finder import count_tears

    truth, found, counts = np.zeros((5, 30), bool), np.zeros((5, 30), bool), np.ones((5, 30), bool)
    truth[:, 2:14] = truth[:, 20:25] = True
    found[0, 2:14] = found[1, 5:12] = True
    found[2, 2:7] = found[2, 9:14] = found[3, 2:7] = found[3, 8:14] = True
    found[4] = found[2]
    counts[4, 12] = False
    assert count_tears(truth, found, counts) == (4, 1)


def test_strays():
    """Found pieces that touch no text are strays, but not next to what nobody knows, and not if tiny."""
    from train_finder import count_strays

    truth, found, counts = np.zeros((20, 40), bool), np.zeros((20, 40), bool), np.ones((20, 40), bool)
    truth[2:4, 2:20] = found[1:4, 5:30] = True
    found[8, 3:12] = found[12, 3:5] = found[16, 3:12] = True
    counts[16, 11] = False
    assert count_strays(truth, found, counts) == 1


def test_letters_of_languages():
    """The reader of all languages knows every letter of each, and a new one starts as a plain one."""
    from netra.charset import BASES, ENGLISH
    from netra.languages import LANGUAGES

    for language in LANGUAGES.values():
        used = language.letters + language.letters.upper().replace("SS", "") + "".join(language.quotes)
        assert not set(to_charset(used)) - set(CHARSET), language.name
    assert len(set(CHARSET)) == len(CHARSET) and all(BASES[c] in ENGLISH for c in CHARSET[len(ENGLISH) :])


def test_languages():
    """A table made from a sentence of each language tells them apart, and signs and digits say nothing."""
    from netra.langid import ROWS, UNIT, Languages, rows_of, write

    texts = {"de": "Der Vertrag endet nach drei Jahren, wenn ihn niemand verlängert.",
             "en": "The contract ends after three years unless somebody renews it."}
    counts = np.full((ROWS, 2), 0.01)
    for k, text in enumerate(texts.values()):
        np.add.at(counts[:, k], rows_of(text), 1)
    logs = np.log(counts) * UNIT
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "languages.nli")
        write(path, list(texts), np.round(logs - logs.mean(1, keepdims=True)))
        table = Languages(path)
    for name, text in texts.items():
        sums = table.score(text)
        assert table.name(sums, len(rows_of(text))) == name and table.is_foreign(sums) == (name == "de")
    assert not rows_of("12 + 3 = 15 € (x) Привет") and table.name(table.score("12"), 0) == ""


def test_devanagari():
    """What the reader gives turns back into the text, and so do the glyphs of Kokila."""
    from netra.devanagari import cleaned, language_of, shown, spelled
    from netra.kokila import FIRST, to_unicode

    for text in ("करणाऱ्या दुसऱ्या तऱ्हा ऱ्हास", "ॲप कार्या र्कि आर्ट्स", "किंवा स्त्री क्ष्म वाक्"):
        assert spelled(shown(text)) == text
    assert cleaned("करणार्\u200dया अॅप दुसऱ") == "करणाऱ्या ॲप दुसर"
    words = {(68, 107, 94, 107, 170): "कार्या", (53, 189, 170, 103): "आर्ट्स", (103, 50, 110, 85, 95): "सुंदर",
             (85, 103, 246, 94, 107): "दसऱ्या", (78, 172, 68): "ट्रक", (108, 68, 171): "र्किं"}
    for glyphs, word in words.items():
        assert to_unicode("".join(chr(FIRST + n) for n in glyphs)) == word
    assert language_of("शाळेच्या मुलांना") == "mr" and language_of("यह एक पुस्तक है") == "hi"


def test_average():
    """The average of two runs gives what the middle of their weights gives."""
    import torch

    from average import average

    a, b = ({"w": torch.tensor([x, 2.0]), "steps": torch.tensor(n)} for x, n in ((1.0, 5), (4.0, 7)))
    both = average([a, b])
    assert both["w"].tolist() == [2.5, 2.0] and int(both["steps"]) == 7


def test_differences():
    """Swapping all parts that differ turns one text into the other."""
    r = random.Random(0)
    for _ in range(2000):
        a, b = ([r.randrange(3) for _ in range(r.randrange(9))] for _ in range(2))
        mix = list(a)
        for i, j, k, l in differences(a, b):
            mix[i:j] = b[k:l]
        assert mix == b


def test_corpus():
    """Packed lines come back as they were, moved by less than 8 columns and by the rows asked for."""
    import torch
    from make_lines import write
    from netra.charset import BROAD
    from netra.corpus import Batches, Corpus
    from pack_lines import lines_of

    r = np.random.default_rng(0)
    lines = [(r.integers(1, 255, (32, int(w)), np.uint8), "".join(r.choice(list("abc°µé"), w // 8))) for w in r.integers(24, 700, 300)]
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        write(folder / "lines.npz", lines)
        pixels, widths, classes, lengths, bad = lines_of(folder / "lines.npz")
        assert bad == (0, 0) and list(widths) == [p.shape[1] for p, _ in lines]
        (folder / "x.pixels").write_bytes(pixels)
        np.savez(folder / "x.npz", widths=widths, classes=classes, lengths=lengths)
        corpus = Corpus(folder / "x", 2, warm=False)
    known = {text: pixels for pixels, text in lines}
    batches = Batches({corpus: 1}, 0, 4000, 2)
    for _ in range(20):
        images, widths, labels, lengths, _ = next(batches)
        texts = ["".join(BROAD[c - 1] for c in part) for part in torch.split(labels, lengths.tolist())]
        for image, width, text in zip(images.numpy(), widths, texts):
            line = known[text]
            start = int(width) - line.shape[1]
            assert 0 <= start < 8 and (image[0, 2:, start:width] == line[:-2]).all() and not image[0, :2].any()


def test_known():
    """A line that says what a benchmark's page says stays out of the packed file, and the others keep their places.
    A page is found by all its lines."""
    import pack_lines
    from make_lines import write
    from netra import known

    page = "The committee met on Tuesday, and heard from the owners of both mills. 0 0 0 0 0 0 0 0 0 0"
    texts = ["Nothing of this is on any page of ours, or so we hope", "MET on Tuesday and heard from the owners of both,",
             "heard from the owners of both", "0 0 0 0 0 0 0 0 0 0", "and this one ends the shard, as short as it is"]  # fmt: skip
    keys = known.keys(known.runs(page))
    assert list(known.in_benchmarks(texts, keys)) == [False, True, False, False, False]
    assert not known.in_benchmarks(texts, keys[:0]).any() and not known.in_benchmarks(["", "a"], keys).any()
    lines = [(np.full((32, 600), i + 1, np.uint8), text) for i, text in enumerate(texts)]
    before = known.FILE
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        known.FILE = folder / "keys.npy"
        np.save(known.FILE, keys)
        try:
            write(folder / "lines.npz", lines)
            pixels, widths, _, _, left_out = pack_lines.lines_of(folder / "lines.npz")
        finally:
            known.FILE = before
    assert left_out == (0, 1) and list(widths) == [600] * 4
    assert list(np.frombuffer(pixels, np.uint8)[:: 32 * 600]) == [1, 3, 4, 5]
    # A page by its short lines, which none says enough alone; a page of other words with one set phrase isn't one.
    column = ["The committee met on Tuesday,", "and heard from the owners", "of both mills."]
    assert not known.in_benchmarks(column, keys).any() and known.page_in_benchmarks(column, keys)
    other = [f"Line {i} of another page says something else entirely, as pages do" for i in range(5)]
    assert not known.page_in_benchmarks(other + column, keys) and not known.page_in_benchmarks(column, None)


def test_wear():
    """Damage keeps the size, stays between 0 and 1, and leaves lines alone that should get none."""
    import torch
    from netra.wear import Wear

    lines = torch.rand(12, 1, 32, 200)
    level = torch.tensor([0.0, 1.0] * 6)
    worn = Wear(torch.device("cpu"), 0)(lines, level, torch.full((12,), 180))
    assert worn.shape == lines.shape and worn.min() >= 0 and worn.max() <= 1 and worn.isfinite().all()
    assert (worn[::2] - lines[::2]).abs().max() < 1e-2 and (worn[1::2] - lines[1::2]).abs().mean() > 0.01


def test_bad_steps():
    """A training whose loss is no number at a few steps leaves them out and goes on with finite weights. One whose
    trials all broke down still gives the long runs the best of the others."""
    import io
    import os
    from contextlib import redirect_stdout

    import torch

    with tempfile.TemporaryDirectory() as folder:
        os.environ["NETRA_DATA"] = folder
        import importlib

        from netra import longrun, paths

        importlib.reload(paths)
        importlib.reload(longrun)

        class Toy(longrun.LongRun):
            def batches(self):
                while True:
                    yield torch.randn(16, 4)

            def loss(self, x):
                y = self.net(x).pow(2).mean()
                return (y * float("nan") if self.step in (7, 8, 30) else y), len(x), {}

            def check(self):
                return {"score": 1.0}

            def export(self):
                pass

        a = longrun.LongRun.arguments(1, 1e-2).parse_args(["--run", "toy", "--steps", "120", "--checks", "1"])
        toy = Toy(a, torch.nn.Linear(4, 1))
        with redirect_stdout(io.StringIO()) as said:
            toy.run()
        assert toy.step == 120 and all(p.isfinite().all() for p in toy.net.parameters()), said.getvalue()
        assert '"steps_left_out": 3' in said.getvalue()

        class Falls(Toy):
            def loss(self, x):
                y = self.net(x).pow(2).mean()
                return (y * float("nan") if self.step >= 60 and self.a.rate > 5e-3 else y), len(x), {}

        a = longrun.LongRun.arguments(1, 1e-2).parse_args(["--run", "falls", "--steps", "400", "--checks", "1"])
        falls = Falls(a, torch.nn.Linear(4, 1))
        falls.save()
        try:
            with redirect_stdout(io.StringIO()):
                falls.run()
            raise AssertionError("it should have broken down")
        except SystemExit:
            pass
        a = longrun.LongRun.arguments(1, 1e-2).parse_args(["--run", "falls", "--steps", "400", "--checks", "1"])
        again = Falls(a, torch.nn.Linear(4, 1))
        assert again.falls == 1 and abs(a.rate - 5e-3) < 1e-12
        assert all(torch.equal(v, again.net.state_dict()[k]) for k, v in again.mean.items())
        with redirect_stdout(io.StringIO()):
            again.run()
        assert again.step == 400 and all(p.isfinite().all() for p in again.net.parameters())
        import subprocess

        runs = Path(folder) / "runs"
        for run, score in (("other", 1.5), ("best", 1.4), ("fell", 1.0)):
            (runs / run).mkdir(parents=True)
            (runs / run / "log.jsonl").write_text(f'{{"score": {score}}}\n')
        (runs / "fell" / "broke").write_text("1\n")
        out = Path(folder) / "options"
        subprocess.run([sys.executable, str(Path(__file__).parent / "gpu" / "choose.py"), str(out), "broken",
                        "other=--a 1", "best=--b 2", "fell=--c 3"], check=True, capture_output=True, env={**os.environ})
        assert out.read_text() == "--b 2\n"
        del os.environ["NETRA_DATA"]
        importlib.reload(paths)
        importlib.reload(longrun)


def test_supervisor():
    """A plan's jobs run in order, again after a failure, and fillers give way. A job that needs one that failed is
    held, and those that wait for it to end go on."""
    import subprocess

    plan = """
        [[job]]
        name = "first"
        command = "test -e {0}/seen && exit 0; touch {0}/seen; exit 3"
        memory = 10
        [[job]]
        name = "second"
        after = ["first"]
        memory = 20
        command = "echo 2 >> {0}/order"
        [[job]]
        name = "filler"
        filler = true
        memory = 10
        command = "echo f >> {0}/order; sleep 1"
        [[job]]
        name = "broken"
        command = "exit 1"
        [[job]]
        name = "broken-early"
        command = "false | true; false; true"
        [[job]]
        name = "hangs"
        command = "echo once; sleep 60"
        [[job]]
        name = "last"
        ended = ["broken"]
        command = "true"
        [[job]]
        name = "never"
        after = ["broken"]
        command = "true"
        [[job]]
        name = "after-never"
        ended = ["never"]
        command = "true"
        """
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "plan.toml").write_text(plan.format(folder))
        program = Path(__file__).parent / "gpu" / "supervise.py"
        options = ["--every", "0.05", "--wait", "0.1", "--patience", "0.005", "--quiet", "0.001", "--at-end", f"touch {folder}/end"]
        subprocess.run([sys.executable, program, f"{folder}/plan.toml", "--work", folder, *options], check=True, capture_output=True, timeout=50)
        jobs = __import__("json").loads((Path(folder) / "state.json").read_text())["jobs"]
        assert {n: j["state"] for n, j in jobs.items()} == {"first": "done", "second": "done", "filler": "done", "broken": "failed",
                                                              "broken-early": "failed", "hangs": "failed", "last": "done", "never": "held",
                                                              "after-never": "done"}
        assert "2" in (Path(folder) / "order").read_text() and (Path(folder) / "end").exists()


def test_listener():
    """It carries out a command that arrives as a file, and leaves the output before the exit code."""
    sys.path.insert(0, str(Path(__file__).parent / "gpu"))
    from listen import listen

    with tempfile.TemporaryDirectory() as folder:
        inbox = Path(folder) / "inbox"
        inbox.mkdir()
        threading.Thread(target=listen, args=(inbox,), daemon=True).start()
        (inbox / "a.part").write_text("echo here $PWD; exit 3\n")
        (inbox / "a.part").rename(inbox / "a.sh")
        for _ in range(100):
            if (inbox / "a.code").exists():
                break
            time.sleep(0.05)
        assert (inbox / "a.code").read_text() == "3\n"
        assert (inbox / "a.log").read_text() == f"here {Path(folder).resolve()}\n"


def test_library():
    """Pictures come at the speed asked for; a broken transfer is tried again, a missing page gives nothing, and
    three refusals make all wait, but a lasting one ends it."""
    import http.client
    import urllib.error

    import make_letter_lines as letters

    jpeg, asked = b"\xff\xd8 picture", []

    def fake(url):
        asked.append((url, time.time()))
        if url == "broken" and sum(u == url for u, _ in asked) == 1:
            raise http.client.IncompleteRead(b"half", 100)
        if url == "missing":
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if url.startswith("busy"):
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, None)
        return jpeg

    before = letters.fetch
    letters.fetch = fake
    try:
        library = letters.Library(600, 0.5)
        assert [library.get(u) for u in ("a", "broken", "missing")] == [jpeg, jpeg, b""]
        gaps = [t - s for (_, s), (_, t) in zip(asked, asked[1:])]
        assert min(gaps) > 0.09, gaps
        start = time.time()
        assert [library.get(f"busy{i}") for i in range(3)] == [None] * 3 and library.get("a") == jpeg
        assert time.time() - start > 0.5  # the fourth waited
        try:
            for i in range(30):
                library.get(f"busy{i}")
            assert False, "it should have ended"
        except SystemExit:
            pass
    finally:
        letters.fetch = before


def test_typed_letters():
    """Notes of the volunteers go, a line keeps other brackets, and the benchmarks' collections stay out."""
    import csv
    import io
    import zipfile

    import make_letter_lines as letters

    assert letters.clean('Dear [*Paid*] Sir,\n[[underlined]]"It"[[/underlined]] was [?]') == 'Dear Sir, "It" was [?]'
    text = "We met on May 3rd, 1913, and spoke of it at length. " * 8
    rows = [("A", "Records", text), ("B", "Clara Barton Papers", text), ("C", "Records", text.replace("1913", "1947")), ("D", "Records", "1913")]
    with tempfile.TemporaryDirectory() as folder:
        for number in letters.COLLECTIONS:
            table = io.StringIO()
            out = csv.writer(table)
            out.writerow(("Campaign", "Item", "ItemId", "Asset", "DownloadUrl", "Transcription"))
            out.writerows((item, item, name, name, "http://x/full/pct:100/0/default.jpg", body) for name, item, body in rows)
            with zipfile.ZipFile(Path(folder) / f"{number}.zip", "w") as file:
                file.writestr("table.csv", table.getvalue())
        found = letters.pages(Path(folder))
    assert [page[0] for page in found] == ["A"] * len(letters.COLLECTIONS)
    assert found[0][2] == f"https://x/full/{letters.WIDTH},/0/default.jpg"


def test_widen():
    """Each edge moves to 9/8 of its place, and an even color stays as it is."""
    line = np.zeros((32, 160), np.float32)
    line[:, 40:120] = 1.0
    wide = widen(line)
    assert wide.shape == (32, 184) and abs(wide[0].sum() - 80 * 9 / 8) < 1e-4
    assert (wide[:, :44] == 0).all() and np.allclose(wide[:, 46:134], 1) and (wide[:, 136:] == 0).all()


def test_formulas():
    """LaTeX of papers becomes the plain form that the formula reader learns, and its 8 bits stay close."""
    import torch

    from netra import latex
    from netra.formulas import QuantLinear

    text = r"""\newcommand{\vect}[1]{\mathbf{#1}}
\begin{document}
Let $\vect{x} \in \R^n$ and \begin{align} a &= b^{\prime} \label{e} \\ c &= \frac12 \end{align} % $no$
"""
    files = {"main.tex": text.encode()}
    found = latex.formulas(latex.strip_comments(text))
    assert [f.kind for f in found] == ["inline", "display"], found
    known = latex.all_macros(files, text)
    plain = [latex.joined(latex.plain(f.latex, f.kind, known, f.env)) for f in found]
    assert plain[0].startswith(r"\mathbf{x}"), plain
    assert r"\begin{aligned}" in plain[1] and "\\label" not in plain[1] and "b'" in plain[1], plain
    assert latex.tokens(plain[1]) == latex.tokens(latex.joined(latex.tokens(plain[1])))
    # Old switches of fonts come out as the commands that draw the same.
    for old, new in [(r"x_{\rm max}", r"x_{\mathrm{max}}"), (r"{\rm d}x", r"\mathrm{d}x"), (r"\frac{a}{\bf b}", r"\frac{a}{\mathbf{b}}")]:
        assert latex.plain(old, "inline") == latex.plain(new, "inline"), (old, latex.plain(old, "inline"))
    torch.manual_seed(0)
    linear = torch.nn.Linear(40, 24)
    x = torch.randn(50, 40)
    small = QuantLinear.from_floats(linear.weight, linear.bias, x.abs().amax(0), signed=True)
    error = (small(x) - linear(x)).abs().max() / linear(x).abs().max()
    assert error < 0.03, error
    assert small.weight.abs().max() <= 64


def test_formula_batches():
    """Formula batches come in few shapes and stay under their pixels and tokens."""
    import numpy as np

    import train_formula as tf

    rnd = np.random.default_rng(0)
    vocabulary = ["end", "start", "a"]
    def formulas(count, tall):
        return [(np.zeros((int(rnd.integers(30, tall)), int(rnd.integers(40, 900))), np.uint8), ["a"] * int(rnd.integers(1, 90)))
                for _ in range(count)]
    sets = {"one": (formulas(3000, 200), 3.0), "two": (formulas(1000, 470), 1.0)}
    feed = tf.Feed(sets, vocabulary, 400_000, 1, 100, tokens=3_000, largest=(480, 2560))
    shapes, counts = set(), 0
    for _, (x, sizes, labels, lengths) in zip(range(300), feed):
        n, _, h, w = x.shape
        shapes.add((n, h, w))
        counts += n
        assert h % tf.STRIDE == 0 and w % tf.STRIDE == 0 and h <= 480, x.shape
        assert n == 1 or n * h * w <= 400_000, x.shape
        assert n * labels.shape[1] <= 3_000 or n == 1, labels.shape
        assert (sizes[:, 0] <= h).all() and (sizes[:, 1] <= w).all()
        assert (lengths == (labels != 0).sum(1)).all()
    assert len(shapes) < 300 // 2, len(shapes)
    assert [tf.side(n, tf.HEIGHTS, 768) for n in (30, 129, 300, 760, 900)] == [32, 160, 320, 768, 960]


def test_regions():
    """Maps that say the truth give the true regions back, and the right measure for them."""
    from netra import regions

    true = np.float32([[10, 8, 300, 30], [10, 40, 150, 200], [170, 40, 300, 120], [170, 130, 300, 200], [40, 60, 90, 72]])
    kinds = regions.numbers(["header", "text", "text", "table", "inline"])
    kind, box, _, inline = regions.targets(true, kinds, 224, 320)
    maps = np.full((19, 28, 40), -6.0, np.float32)
    y, x = np.mgrid[0:28, 0:40] + 0.5
    for i in range(4):
        maps[kinds[i], kind == kinds[i]] = 6
    sides = np.stack([x - box[0] / 8, y - box[1] / 8, box[2] / 8 - x, box[3] / 8 - y])
    maps[12:16] = np.sqrt(np.maximum(sides, 0))
    maps[16] = 6
    found = regions.detect(maps, 0.5)
    assert sorted(k for k, _, _ in found) == sorted(kinds[:4].tolist())
    for k, _, area in found:
        assert min(np.abs(area - b).max() for b, own in zip(true, kinds) if own == k) < 0.01
    assert set(regions.average_precision([(found, true, kinds)]).values()) == {100.0}
    assert inline.sum() > 0 and not inline[:, :, 12:].any()
    # Math of no kind counts neither for nor against a formula inside a line, but where one is, it stays one.
    unsure = np.float32([[60, 60, 200, 72]])
    both = regions.targets(np.concatenate([true, unsure]), np.append(kinds, np.int8(regions.UNSURE)), 224, 320)[3]
    for row in both[:, 7:9].transpose(1, 2, 0).reshape(2, -1).tolist():  # half cells of 4 pixels
        assert row == [0] * 10 + [1] * 12 + [regions.UNCLEAR] * 28 + [0] * 30


def test_grids():
    """The same for tables: rows, columns, merged cells and heads, after a trip through a file."""
    from netra import grids

    rows, columns = np.float32([[20, 25], [40, 42], [57, 64], [80, 90]]), np.float32([[50, 60], [120, 140], [190, 193]])
    spans = [(0, 1, 0, 3), (2, 0, 4, 0)]
    table = grids.Table(np.zeros((130, 270), np.uint8), 12.0, (6.0, 5.0, 260.0, 118.0), rows, columns, spans, 2, "one")
    with tempfile.TemporaryDirectory() as folder:
        grids.write(Path(folder) / "0.npz", [table, table])
        table, _ = grids.read(Path(folder) / "0.npz")
    maps, counts = grids.targets(table, 160, 288)
    assert counts.all() and maps.shape == (10, 40, 72)
    assert grids.compare(table, grids.decode(maps * 12 - 6, table.box)).tolist() == [1] * 5
    maps[0:2, 9:12] = 0  # the second band between rows is missed
    assert grids.compare(table, grids.decode(maps * 12 - 6, table.box))[:2].tolist() == [0, 1]


def test_lines_apart():
    """A paragraph that goes on in the next column is two regions."""
    from make_paper_regions import lines_apart

    places = [(0, 100, 10, 10), (0, 100, 22, 10), (0, 60, 34, 10), (120, 220, 10, 10), (120, 220, 22, 10)]
    lines = [{"place": place} for place in places]
    assert sorted(map(sorted, lines_apart(lines, [0, 1, 2, 3, 4]))) == [[0, 1, 2], [3, 4]]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
