# SPDX-License-Identifier: Apache-2.0
"""One benchmark worker: loads an engine, then reads page images one at a time.

usage: worker.py ENGINE [--home FOLDER]     (run.py starts this, in the engine's own environment)
       worker.py --download                 (fetches the PP-OCRv6 models)

It reads one JSON object per line, {"id", "path", "dpi"?, "language"?}, and answers each with
{"id", "ms", "text", "markdown"} or {"id", "ms", "error"}. The time goes from opening the image file
to having the text. The first line it writes says that the engine is loaded, and the last one, once
its input ends, how much memory it took at most.
"""

import ctypes
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path


class Tesseract:
    """Tesseract's C interface, so that the model is loaded once and not for each page."""

    def __init__(self, home: Path, models: str, blocks: bool):
        self.lib = ctypes.CDLL(str(home / "tesseract/lib/libtesseract.so.5"))
        self.lib.TessBaseAPICreate.restype = ctypes.c_void_p
        self.lib.TessBaseAPIGetUTF8Text.restype = ctypes.c_void_p
        for name in ("Init3", "SetPageSegMode", "SetImage", "SetSourceResolution", "GetUTF8Text", "Clear"):
            getattr(self.lib, f"TessBaseAPI{name}").argtypes = None
        self.models = str(home / "models" / models).encode()
        # A crop of one block is "a single uniform block of text" (6). For pages, the default (3).
        self.mode = 6 if blocks else 3
        self.by_language = {}
        self.engine("eng")

    def engine(self, language: str):
        if language not in self.by_language:
            api = ctypes.c_void_p(self.lib.TessBaseAPICreate())
            if self.lib.TessBaseAPIInit3(api, self.models, language.encode()) != 0:
                raise RuntimeError(f"Tesseract has no model for {language}")
            self.lib.TessBaseAPISetPageSegMode(api, self.mode)
            self.by_language[language] = api
        return self.by_language[language]

    def read(self, page: dict) -> tuple[str, str]:
        from PIL import Image

        api = self.engine(page.get("language", "eng"))
        image = Image.open(page["path"]).convert("L")
        self.lib.TessBaseAPISetImage(api, image.tobytes(), image.width, image.height, 1, image.width)
        if page.get("dpi"):
            self.lib.TessBaseAPISetSourceResolution(api, page["dpi"])
        pointer = self.lib.TessBaseAPIGetUTF8Text(api)
        if not pointer:
            raise RuntimeError("Tesseract gave no result")
        text = ctypes.string_at(pointer).decode("utf-8", "replace")
        self.lib.TessDeleteText(ctypes.c_void_p(pointer))
        self.lib.TessBaseAPIClear(api)
        return text, text


class PaddleOcr:
    """PP-OCRv6 through RapidOCR, which runs PaddleOCR's models and steps without PaddlePaddle."""

    def __init__(self, size: str):
        from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

        # The fastest setup of those tried on one core. The check for upside-down lines costs time
        # and turned some upright ones, and lines of different widths in one batch need padding.
        runtime = EngineType.ONNXRUNTIME if size == "tiny" else EngineType.OPENVINO
        size, version = ModelType(size), OCRVersion.PPOCRV6
        self.engine = RapidOCR(
            params={
                "Global.log_level": "error",
                "Global.use_cls": False,
                "Det.model_type": size,
                "Det.ocr_version": version,
                "Rec.model_type": size,
                "Rec.ocr_version": version,
                "Rec.rec_batch_num": 1,
                # PaddleOCR's own limit. RapidOCR's enlarges small images, which takes longer and
                # reads no better.
                "Det.limit_side_len": 64,
                "Det.engine_type": runtime,
                "Rec.engine_type": runtime,
                "EngineConfig.openvino.inference_num_threads": 1,
                "EngineConfig.onnxruntime.intra_op_num_threads": 1,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            }
        )

    def read(self, page: dict) -> tuple[str, str]:
        result = self.engine(page["path"])
        if not result.txts:
            return "", ""
        lines = []
        for place, (corners, text) in enumerate(zip(result.boxes, result.txts, strict=True)):
            across, down = [x for x, _ in corners], [y for _, y in corners]
            lines.append((min(across), min(down), max(across), max(down), place, text))
        heights = sorted(line[3] - line[1] for line in lines)
        text = "\n".join(line[-1] for line in by_columns(lines, heights[len(heights) // 2]))
        return text, text


def by_columns(lines: list[tuple], height: float) -> list[tuple]:
    """Lines (left, top, right, bottom, place, text) in reading order.

    RapidOCR sorts lines by their top, which mixes the columns of a page. This cuts the page at an
    empty strip between columns, or else at its widest one between lines, again and again. Lines
    that no strip parts keep their order.
    """

    def widest(start: int, end: int) -> tuple[float, list[tuple], list[tuple]]:
        ordered = sorted(lines, key=lambda line: line[start])
        best, reached = (0.0, ordered, []), ordered[0][end]
        for place, line in enumerate(ordered[1:], 1):
            if line[start] - reached > best[0]:
                best = (line[start] - reached, ordered[:place], ordered[place:])
            reached = max(reached, line[end])
        return best

    def is_column(part: list[tuple]) -> bool:
        # And not the numbers of a list, or two pieces of one line.
        width = max((line[2] for line in part), default=0) - min((line[0] for line in part), default=0)
        return len(part) >= 3 and width >= 8 * height

    if len(lines) < 2:
        return lines
    gap, first, second = widest(0, 2)
    if gap < height / 2 or not (is_column(first) and is_column(second)):
        gap, first, second = widest(1, 3)
        if gap <= 0:
            return sorted(lines, key=lambda line: line[4])
    return by_columns(first, height) + by_columns(second, height)


class Indra:
    def __init__(self, variant: str, **options):
        import indra_ocr

        self.converter = indra_ocr.load(variant=variant, threads=1, mode="ocr", **options)

    def read(self, page: dict) -> tuple[str, str]:
        [(_, result)] = list(self.converter.convert(page["path"]))
        if result.source == "error":
            raise RuntimeError(result.note)
        return result.text, result.markdown


class Ocria:
    """OCRia-nano runs inside LiteParse."""

    def __init__(self):
        from liteparse import LiteParse

        self.parser = LiteParse(
            ocr_backend="ocria-nano",
            output_format="markdown",
            num_workers=1,
            ocr_failure_fatal=True,
            quiet=True,
        )

    def read(self, page: dict) -> tuple[str, str]:
        result = self.parser.parse(page["path"])
        if result.page_errors or len(result.pages) != 1:
            raise RuntimeError(f"{len(result.pages)} pages, errors: {result.page_errors}")
        return result.pages[0].text, result.pages[0].markdown


class Netra:
    """This repository's engine, with pages sent as page-source does (docs/PIPE.md)."""

    def __init__(self, program: str, blocks: bool):
        root = Path(__file__).resolve().parent.parent
        # On pages, running heads, footers and page numbers are left out, as Indra and OCRia do. A
        # block may be one of those itself.
        form = "text" if blocks else "body"
        self.process = subprocess.Popen(
            [root / "build" / program, "--models", root / "models", "--cores", "1", "--format", form],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.turn = 0

    def send(self, kind: int, width=0, height=0, dpi=0, pixels=b""):
        header = (self.turn, self.turn, width, height, width, dpi, len(pixels))
        self.process.stdin.write(struct.pack("<4sHHIIIIIIQ24x", b"NPG1", 1, kind, *header) + pixels)
        self.process.stdin.flush()

    def read(self, page: dict) -> tuple[str, str]:
        from PIL import Image

        image = Image.open(page["path"]).convert("L")
        self.send(1, image.width, image.height, page.get("dpi") or 200, image.tobytes())
        self.turn += 1
        # A form feed ends each page. A page that the engine couldn't read is empty here.
        text = b""
        while not text.endswith(b"\f"):
            part = os.read(self.process.stdout.fileno(), 1 << 16)
            if not part:
                raise RuntimeError("netra has stopped")
            text += part
        text = text[:-1].decode()
        return text, text


class NetraMarkdown(Netra):
    """The same, with tables, headings and formulas. A document in Markdown ends with its last page, so each
    page gets a process of its own. That costs time, so it isn't for the speed test."""

    def __init__(self, program: str):
        self.root = Path(__file__).resolve().parent.parent
        self.program = self.root / "build" / program

    def read(self, page: dict) -> tuple[str, str]:
        from PIL import Image

        image = Image.open(page["path"]).convert("L")
        pixels = image.tobytes()
        first = (0, 0, image.width, image.height, image.width, page.get("dpi") or 200, len(pixels))
        pack = lambda kind, header: struct.pack("<4sHHIIIIIIQ24x", b"NPG1", 1, kind, *header)
        done = subprocess.run(
            [self.program, "--models", self.root / "models", "--cores", "1", "--format", "markdown"],
            input=pack(1, first) + pixels + pack(4, (1, 1, 0, 0, 0, 0, 0)),
            stdout=subprocess.PIPE,
            check=True,
        )
        return done.stdout.decode(), done.stdout.decode()


def load(name: str, home: Path):
    blocks = name.endswith("+blocks")
    match name.removesuffix("+blocks"):
        case "tesseract":
            return Tesseract(home, "tessdata-fast", blocks)
        case "tesseract-best":
            return Tesseract(home, "tessdata-best", blocks)
        case "ppocr-tiny" | "ppocr-small" as size:
            return PaddleOcr(size.removeprefix("ppocr-"))
        case "indra-tiny":
            return Indra("tiny")
        case "indra":
            return Indra("default")
        case "indra-no-math":
            return Indra("default", math=False)
        case "ocria-nano-1" | "ocria-nano-1.5":
            return Ocria()
        case "netra":
            wide = subprocess.run([Path(__file__).resolve().parent.parent / "tools/has-wide.sh"]).returncode == 0
            return Netra("netra-proved-wide" if wide else "netra-proved", blocks)
        case "netra-avx2":
            return Netra("netra-proved", blocks)
        case "netra-unproved":
            return Netra("netra", blocks)
        case "netra-markdown":
            wide = subprocess.run([Path(__file__).resolve().parent.parent / "tools/has-wide.sh"]).returncode == 0
            return NetraMarkdown("netra-proved-wide" if wide else "netra-proved")
    raise SystemExit(f"worker: unknown engine {name}")


def peak_memory(process: int | str) -> float:
    """The most memory that a process has taken so far, in MB."""
    for line in Path(f"/proc/{process}/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    return 0.0


def main():
    if sys.argv[1:] == ["--download"]:
        for size in ("tiny", "small"):
            PaddleOcr(size)
        return
    home = Path(os.environ.get("NETRA_BENCH_HOME", Path.home() / "netra-bench"))
    # Engines may print, so results go to a copy of standard output that they don't know.
    results = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def answer(value: dict):
        print(json.dumps(value, ensure_ascii=False), file=results, flush=True)

    engine = load(sys.argv[1], home)
    answer({"ready": True})
    for line in sys.stdin:
        page = json.loads(line)
        start = time.perf_counter()
        try:
            text, markdown = engine.read(page)
            value = {"text": text, "markdown": markdown}
        except Exception as error:  # A failed page counts as an empty one, and the run goes on.
            value = {"error": f"{type(error).__name__}: {error}"}
        answer({"id": page["id"], "ms": round((time.perf_counter() - start) * 1000, 2), **value})
    memory = peak_memory("self")
    if isinstance(engine, Netra) and not isinstance(engine, NetraMarkdown):
        memory = peak_memory(engine.process.pid)
        engine.send(4)
    answer({"peak_mb": round(memory, 1)})


if __name__ == "__main__":
    main()
