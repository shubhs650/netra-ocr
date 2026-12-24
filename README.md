# Netra OCR

A CPU-only OCR engine for printed English in PDFs, written from first principles in Anthropic's
[Rattle](https://github.com/anthropics/rattle) language. Code and weights are to be Apache 2.0.

**Status: early.** It reads a full page from its image in 106 ms on one core of a 2.1 GHz
Xeon. The first weights still make many mistakes: on the 12 text pages of a digital paper, 95% of the words
in the PDF's own text also came out of the image. No public benchmark has been run yet.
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
| `int8/` | The int8 matrix kernels in machine code, with a proof that they are correct |
| `programs/` | The engine's command line |
| `page-source/` | Opens PDFs with PDFium, in its own process |
| `tests/` | Test programs, and fixtures that hold PyTorch's results |
| `bench/` | Benchmarks |
| `train/` | Python for model descriptions, training and export |
| `tools/` | Compiler setup, build scripts and the test runner |
| `docs/` | [Architecture](docs/ARCHITECTURE.md), [engine code](docs/ENGINE.md), [weights format](docs/WEIGHTS_FORMAT.md), [page pipe](docs/PIPE.md), [speed log](docs/PERF_LOG.md) |
| `DECISIONS.md` | Technical choices, with one line of reasoning each |
| `DATA_LICENSES.md` | Every font, text and image source |
