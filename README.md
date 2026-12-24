# Netra OCR

A CPU-only OCR engine for printed English in PDFs, written from first principles in Anthropic's
[Rattle](https://github.com/anthropics/rattle) language. Code and weights are to be Apache 2.0.

**Status: early.** The compute core and the PDF front end work and are tested. There are no trained
models yet, so it can only give the text of PDFs that already have a sound text layer.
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

Speed of the kernels on your machine, with 1 thread and with 4:

```bash
bench/run.sh kernels 1
bench/run.sh kernels 4
```

## Where things are

| Path | Contents |
| --- | --- |
| `src/` | The engine, in Rattle's Rust dialect. It also builds with `rustc`, as a check. |
| `programs/` | The engine's command line |
| `page-source/` | Opens PDFs with PDFium, in its own process |
| `tests/` | Test programs, and fixtures that hold PyTorch's results |
| `bench/` | Benchmarks |
| `train/` | Python for model descriptions, training and export |
| `tools/` | Compiler setup, build scripts and the test runner |
| `docs/` | [Architecture](docs/ARCHITECTURE.md), [engine code](docs/ENGINE.md), [weights format](docs/WEIGHTS_FORMAT.md), [page pipe](docs/PIPE.md), [speed log](docs/PERF_LOG.md) |
| `DECISIONS.md` | Technical choices, with one line of reasoning each |
| `DATA_LICENSES.md` | Every font, text and image source |
