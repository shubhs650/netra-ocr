# Netra OCR

A CPU-only OCR engine for printed English in PDFs, written from first principles in Anthropic's
[Rattle](https://github.com/anthropics/rattle) language. Code and weights are to be Apache 2.0.

**Status: early.** Its speed is there, and its accuracy isn't yet. On 40 pages of a public benchmark it
takes 138 ms a page on one core with AVX2, against 621 ms for the next fastest engine. On modern print
it makes fewer errors than Tesseract and more than the best small models, and on old print about as
many as Tesseract. [docs/BENCHMARK.md](docs/BENCHMARK.md) compares it with seven other engines.
[PROGRESS.md](PROGRESS.md) says what is done and what comes next.

## Try it

You need x86-64 Linux with AVX2. This installs the compiler, builds the tests and runs them:

```bash
git clone https://github.com/shubhs650/netra-ocr && cd netra-ocr && tools/test.sh
```

The text of a PDF, as plain text, JSON or hOCR (this needs `pip install pypdfium2`):

```bash
./ocr file.pdf --format json --cores 4
```

JSON and hOCR say which lines are running heads, footers and page numbers. `--format body` gives plain
text without them, and with words in one piece that a line's end splits.

Speed of the kernels on your machine, with 1 thread and with 4:

```bash
bench/run.sh kernels 1
bench/run.sh kernels 4
```

## Where things are

| Path | Contents |
| --- | --- |
| `src/` | The engine, in Rattle's Rust dialect. It also builds with `rustc`, as a check. |
| `int8/` | The int8 matrix kernels in machine code, with a proof that they are correct |
| `programs/` | The engine's command line |
| `page-source/` | Opens PDFs with PDFium, in its own process |
| `tests/` | Test programs, and fixtures that hold PyTorch's results |
| `bench/` | Speed tests of our own code |
| `benchmark/` | The comparison with other OCR engines on public pages |
| `train/` | Python for model descriptions, training and export |
| `tools/` | Compiler setup, build scripts and the test runner |
| `docs/` | [Architecture](docs/ARCHITECTURE.md), [benchmark](docs/BENCHMARK.md), [engine code](docs/ENGINE.md), [weights format](docs/WEIGHTS_FORMAT.md), [output formats](docs/OUTPUT.md), [page pipe](docs/PIPE.md), [speed log](docs/PERF_LOG.md) |
| `DECISIONS.md` | Technical choices, with one line of reasoning each |
| `DATA_LICENSES.md` | Every font, text and image source |
