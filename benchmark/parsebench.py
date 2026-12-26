# SPDX-License-Identifier: Apache-2.0
"""Runs Netra through ParseBench, with that benchmark's own program and scores.

    export NETRA_BENCH_HOME=~/netra-bench
    $NETRA_BENCH_HOME/venv-parse/bin/parse-bench download --data_dir $NETRA_BENCH_HOME/data/parsebench
    $NETRA_BENCH_HOME/venv-parse/bin/python benchmark/parsebench.py run netra --max_concurrent 4 --open_report False \
        --input_dir $NETRA_BENCH_HOME/data/parsebench --output_dir $NETRA_BENCH_HOME/results/parsebench

All of parse-bench's commands work, and there is one more parser, `netra`. It gives the text as Markdown, with
running heads and page numbers, as the benchmark's other local parsers do, and tables as HTML. The benchmark's
pages are PDFs, most of them with a text layer, which engines may use.
"""

import html
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from parse_bench import extensions
from parse_bench.evaluation.layout_adapters.adapters import LiteParseLayoutAdapter
from parse_bench.evaluation.layout_label_mappers.mappers import LiteParseLabelMapper
from parse_bench.inference.providers.base import Provider, ProviderPermanentError
from parse_bench.schemas.parse_output import LayoutItemIR, LayoutSegmentIR, PageIR, ParseLayoutPageIR, ParseOutput
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import InferenceResult, RawInferenceResult
from parse_bench.schemas.product import ProductType
from PIL import Image

OCR = Path(__file__).resolve().parents[1] / "ocr"
LABELS = {"text": "Text", "heading": "Section-header", "item": "List-item", "caption": "Caption", "note": "Footnote",
          "table": "Table", "contents": "Document Index", "formula": "Formula", "loose": "Text", "picture": "Picture"}
FURNITURE = {"header": "Page-header", "footer": "Page-footer", "page number": "Page-footer"}
PIPES = re.compile(r"(?:^\|.*\n?)+", re.M)


def read(file: Path, *options: str) -> str:
    done = subprocess.run([OCR, file, "--cores", "1", *options], capture_output=True, text=True)
    if done.returncode:
        raise ProviderPermanentError(f"ocr ended with {done.returncode}: {done.stderr.strip()}")
    return done.stdout


def as_html(table: dict) -> str:
    rows = [[] for _ in range(table["rows"])]
    for cell in table["cells"]:
        tag = "th" if cell.get("head") else "td"
        spans = "".join(f' {name}span="{cell[key]}"' for name, key in (("row", "rows"), ("col", "columns")) if key in cell)
        rows[cell["row"]].append(f"<{tag}{spans}>{html.escape(cell['text'], quote=False)}</{tag}>")
    return "<table>\n" + "\n".join(f"<tr>{''.join(row)}</tr>" for row in rows) + "\n</table>\n"


def text_of(block: dict) -> str:
    return as_html(block) if "cells" in block else block["text"]


def furniture(page: dict) -> tuple[list[str], list[str]]:
    """The lines at the top and at the bottom that `ocr` leaves out of documents."""
    lines = [line for line in page["lines"] if line["kind"] in FURNITURE]
    middle = page["height"] / 2
    return [n["text"] for n in lines if n["box"][1] < middle], [n["text"] for n in lines if n["box"][1] >= middle]


def with_furniture(page: dict, markdown: str) -> str:
    """The page's Markdown with its tables as HTML, and with its furniture."""
    tables = [as_html(b) for b in page["blocks"] if "cells" in b]
    if len(PIPES.findall(markdown)) == len(tables):
        markdown = PIPES.sub(lambda _: tables.pop(0), markdown)
    above, below = furniture(page)
    return "\n\n".join(part for part in (*above, markdown.strip(), *below) if part) + "\n"


def layout(page: dict) -> ParseLayoutPageIR:
    w, h = page["width"], page["height"]
    found = [(LABELS[b["role"]], b["box"], text_of(b)) for b in page["blocks"]]
    found += [(FURNITURE[line["kind"]], line["box"], line["text"]) for line in page["lines"] if line["kind"] in FURNITURE]
    items = []
    for label, (x0, y0, x1, y1), text in found:
        if x1 > x0 and y1 > y0:
            box = LayoutSegmentIR(x=x0 / w, y=y0 / h, w=(x1 - x0) / w, h=(y1 - y0) / h, confidence=1.0, label=label)
            items.append(LayoutItemIR(type=label, value=text, md=text, html=text if label == "Table" else "", bbox=box, layout_segments=[box]))
    above, below = map(" ".join, furniture(page))
    return ParseLayoutPageIR(page_number=page["page"], width=w, height=h, md=page["markdown"], items=items,
                             page_header_markdown=above, page_footer_markdown=below)


@extensions.register_provider("netra")
class Netra(Provider):
    def run_inference(self, pipeline, request) -> RawInferenceResult:
        file, begun = Path(request.source_file_path), datetime.now()
        with tempfile.TemporaryDirectory() as folder:
            if file.suffix.lower() != ".pdf":
                paper = Path(folder) / "image.pdf"
                Image.open(file).convert("RGB").save(paper, resolution=200)
                file = paper
            pages = json.loads(read(file, "--format", "json"))["pages"]
            for page in pages:
                one = read(file, "--format", "markdown", "--pages", str(page["page"]))
                page["markdown"] = with_furniture(page, one)
        ended = datetime.now()
        for page in pages:  # words would fill the disk
            for line in page["lines"]:
                del line["words"]
        return RawInferenceResult(
            request=request, pipeline=pipeline, pipeline_name=pipeline.pipeline_name, product_type=request.product_type,
            raw_output={"pages": pages, "output_format": "markdown"}, started_at=begun, completed_at=ended,
            latency_in_ms=int((ended - begun).total_seconds() * 1000))

    def normalize(self, raw: RawInferenceResult) -> InferenceResult:
        pages = raw.raw_output["pages"]
        output = ParseOutput(
            task_type="parse", example_id=raw.request.example_id, pipeline_name=raw.pipeline_name,
            pages=[PageIR(page_index=page["page"] - 1, markdown=page["markdown"]) for page in pages],
            layout_pages=[layout(page) for page in pages], markdown="\n".join(page["markdown"] for page in pages))
        return InferenceResult(
            request=raw.request, pipeline_name=raw.pipeline_name, product_type=raw.product_type, raw_output=raw.raw_output,
            output=output, started_at=raw.started_at, completed_at=raw.completed_at, latency_in_ms=raw.latency_in_ms)


@extensions.register_layout_adapter("netra", priority=95)
class NetraLayout(LiteParseLayoutAdapter):
    pass


extensions.register_layout_label_mapper("netra", priority=95)(LiteParseLabelMapper)
extensions.register_pipeline(PipelineSpec(pipeline_name="netra", provider_name="netra", product_type=ProductType.PARSE, config={}))

if __name__ == "__main__":
    from parse_bench.cli import main

    sys.exit(main())
