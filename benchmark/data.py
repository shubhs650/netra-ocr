# SPDX-License-Identifier: Apache-2.0
"""Downloads the benchmark pages and writes one manifest for each set.

usage: data.py [SET...]     sets: omnidoc bhl olmocr (default: all)

Run it with $NETRA_BENCH_HOME/venv-score/bin/python. Pages go to $NETRA_BENCH_HOME/data/SET, never
into the repository, and must never reach training (see benchmark/README.md). A manifest has one JSON
object per page with its id, image path, and what an engine may know about it. The right answers are
in truth.json beside it, which engines never see.

    omnidoc  Every English text block of OmniDocBench 1.0, cut from its page. The published
             scores for Tesseract, PaddleOCR and others are for these blocks. It also makes
             the set omnidoc-margin, the same blocks with an empty margin around them: engines
             that expect whole pages drop text that touches the edge of the image.
    bhl      Every fifth page of six books from 1708 to 1913, in English, French, German and Latin
    olmocr   The olmOCR-bench pages that test text and not tables or formulas, at 200 dpi
    bhl-full     All 2,165 pages of it, as the public board counts them. Not made by default
    olmocr-full  All 1,403 pages of it, as the public board counts them. Not made by default
    speed    40 pages of olmocr, all of them A4 or US Letter at 200 dpi
"""

import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

HOME = Path(os.environ.get("NETRA_BENCH_HOME", Path.home() / "netra-bench"))
DATA = HOME / "data"
HUB = "https://huggingface.co/datasets"
# Labels of version 1.0, the last ones that name each block's language. The images are the current
# ones: version 1.0 had newspapers and notes at 72 dpi, which nothing reads.
OMNIDOC = f"{HUB}/opendatalab/OmniDocBench/resolve"
OMNIDOC_LABELS, OMNIDOC_IMAGES = "f5f559bddf", "aa1ee96d10"
OMNIDOC_MARGIN = 150  # pixels, about a page's own margin
BHL = f"{HUB}/finebooks/bhl-impact-gt/resolve/b7bda5fac0471d6d2237360abc799c6d13559465"
BHL_IMAGES = "https://bhl-open-data.s3.amazonaws.com/web"
OLMOCR = f"{HUB}/allenai/olmOCR-bench/resolve/54a96a6fb6a2bd3b297e59869491db4d3625b711/bench_data"
# The parts, with the number of pages that each gives to the speed test.
OLMOCR_PARTS = {"multi_column": 14, "long_tiny_text": 5, "old_scans": 10, "headers_footers": 11}

OLMOCR_ALL = (*OLMOCR_PARTS, "table_tests", "arxiv_math", "old_scans_math")

# Tesseract has to be told each book's language. The other engines find out themselves.
BOOKS = {
    "birdsofgreatbrit02butl": ("en", "eng"),
    "conchologiaiconi05reev": ("en", "eng"),
    "daschitinskelett00prel": ("de", "deu"),
    "histoirenaturell10cuvi": ("fr", "fra"),
    "pisciumquerelaee00sche": ("la", "lat"),
    "trudyrusskagoent161881russ": ("fr", "deu+fra"),
}


def download(url: str, file: Path) -> Path:
    if file.exists():
        return file
    file.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=60) as answer:
                body = answer.read()
            part = file.with_name(file.name + ".part")
            part.write_bytes(body)
            part.rename(file)
            return file
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504):
                raise
            # The host allows a number of downloads for each few minutes, and says how long to wait.
            time.sleep(float(error.headers.get("Retry-After") or 5 * (attempt + 1)))
        except (urllib.error.URLError, TimeoutError):
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"data: could not download {url}")


def download_all(files: list[tuple[str, Path]]):
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda file: download(*file), files))


def write(name: str, pages: list[dict], truth: dict):
    folder = DATA / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.jsonl").write_text("".join(json.dumps(page) + "\n" for page in pages))
    (folder / "truth.json").write_text(json.dumps(truth, ensure_ascii=False))
    print(f"data: {name} has {len(pages)} images")


def omnidoc():
    import numpy as np
    from PIL import Image

    folder = DATA / "omnidoc"
    labels = json.loads(download(f"{OMNIDOC}/{OMNIDOC_LABELS}/OmniDocBench.json", folder / "labels.json").read_text())
    blocks, sizes = {}, {}
    for page in labels:
        info = page["page_info"]
        sizes[info["image_path"]] = (info["width"], info["height"])
        for block in page["layout_dets"]:
            if block.get("text") and (block.get("attribute") or {}).get("text_language") == "text_english":
                blocks.setdefault(info["image_path"], []).append(block)
    download_all([(f"{OMNIDOC}/{OMNIDOC_IMAGES}/images/{quote(name)}", folder / "pages" / name) for name in blocks])

    for kind in ("blocks", "margin"):
        (folder / kind).mkdir(exist_ok=True)

    def with_margin(block: Image.Image) -> Image.Image:
        """The block in the middle of a larger sheet, which gets the usual colour of its edge."""
        pixels = np.asarray(block)
        edge = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
        size = (block.width + 2 * OMNIDOC_MARGIN, block.height + 2 * OMNIDOC_MARGIN)
        sheet = Image.new("RGB", size, tuple(int(value) for value in np.median(edge, axis=0)))
        sheet.paste(block, (OMNIDOC_MARGIN, OMNIDOC_MARGIN))
        return sheet

    def cut(name: str) -> list[dict]:
        image = Image.open(folder / "pages" / name).convert("RGB")
        across, down = image.width / sizes[name][0], image.height / sizes[name][1]
        if abs(across / down - 1) > 0.01:
            raise SystemExit(f"data: the labels of {name} don't fit its image")
        pages = []
        for block in blocks[name]:
            x, y = block["poly"][0::2], block["poly"][1::2]
            file = folder / "blocks" / f"{Path(name).stem}-{block['anno_id']}.png"
            wide = folder / "margin" / file.name
            if not (file.exists() and wide.exists()):
                # The box that OmniDocBench's own example script cuts.
                box = (min(x) * across, min(y) * down, max(x) * across, max(y) * down)
                crop = image.crop(box)
                crop.save(file)
                with_margin(crop).save(wide)
            pages.append({"id": f"{name}#{block['anno_id']}", "path": str(file)})
        return pages

    with ThreadPoolExecutor(4) as pool:
        pages = [page for found in pool.map(cut, sorted(blocks)) for page in found]
    truth = {f"{name}#{block['anno_id']}": block["text"] for name in blocks for block in blocks[name]}
    write("omnidoc", pages, truth)
    write("omnidoc-margin", [page | {"path": page["path"].replace("/blocks/", "/margin/")} for page in pages], truth)


def bhl(is_full: bool = False):
    import pyarrow.parquet

    folder = DATA / "bhl"
    table = pyarrow.parquet.read_table(download(f"{BHL}/metadata.parquet", folder / "metadata.parquet"))
    rows = table.select(["file_name", "PageID", "BarCode", "text", "docling"]).to_pylist()
    rows = rows if is_full else rows[2::5]
    files = []
    for row in rows:
        name = Path(row["file_name"]).name
        files.append((f"{BHL_IMAGES}/{row['BarCode']}/{name}", folder / "pages" / name))
    download_all(files)
    pages, truth = [], {}
    for row, (_, file) in zip(rows, files, strict=True):
        language, tesseract = BOOKS[row["BarCode"]]
        page = str(row["PageID"])
        pages.append({"id": page, "path": str(file), "language": tesseract})
        truth[page] = {key: row[key] for key in ("text", "docling")} | {"volume": row["BarCode"], "language": language}
    write("bhl-full" if is_full else "bhl", pages, truth)


def olmocr(is_full: bool = False):
    import pypdfium2

    folder, parts = DATA / "olmocr", OLMOCR_ALL if is_full else tuple(OLMOCR_PARTS)
    download_all([(f"{OLMOCR}/{part}.jsonl", folder / f"{part}.jsonl") for part in parts])
    names = {}
    for part in parts:
        for line in (folder / f"{part}.jsonl").read_text().splitlines():
            names.setdefault(json.loads(line)["pdf"], part)
    download_all([(f"{OLMOCR}/pdfs/{quote(name)}", folder / "pdfs" / name) for name in names])

    def render(name: str, scale: float, file: Path) -> dict:
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            page = pypdfium2.PdfDocument(folder / "pdfs" / name)[0]
            page.render(scale=scale).to_pil().convert("RGB").save(file, compress_level=1)
        return {"id": name, "path": str(file), "dpi": 200}

    pages, candidates = [], {part: [] for part in parts}
    for name, part in names.items():
        page = pypdfium2.PdfDocument(folder / "pdfs" / name)[0]
        width, height = page.get_size()
        # Many old scans have pages of 35 inches and more, because each of their pixels became a
        # point. A scan is never enlarged beyond its own pixels.
        scale = min(200 / 72, scan_scale(page) or 200 / 72)
        pages.append(render(name, scale, folder / "pages" / Path(name).with_suffix(".png")))
        if part == "old_scans" and 1.25 <= height / width <= 1.45:
            candidates[part].append((name, 2200 / height))  # US Letter at 200 dpi
        elif 590 <= width <= 615 and 780 <= height <= 845:
            candidates[part].append((name, 200 / 72))
    write("olmocr-full" if is_full else "olmocr", pages, names)
    if is_full:
        return

    choice, chosen = random.Random(1), []
    for part, count in OLMOCR_PARTS.items():
        chosen += choice.sample(candidates[part], count)
    choice.shuffle(chosen)
    speed = DATA / "speed/pages"
    write("speed", [render(name, scale, speed / Path(name).with_suffix(".png")) for name, scale in chosen], {})


def scan_scale(page) -> float | None:
    """How many pixels a page's scan has for each point, if one image covers most of the page."""
    from pypdfium2 import raw

    width, height = page.get_size()
    for image in page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE]):
        left, bottom, right, top = image.get_bounds()
        if (right - left) * (top - bottom) >= 0.8 * width * height:
            across, down = image.get_px_size()
            return max(across, down) / max(right - left, top - bottom)
    return None


if __name__ == "__main__":
    for name in sys.argv[1:] or ("omnidoc", "bhl", "olmocr"):
        sets = {"omnidoc": omnidoc, "bhl": bhl, "olmocr": olmocr, "bhl-full": lambda: bhl(is_full=True), "olmocr-full": lambda: olmocr(is_full=True)}
        sets[name]()
