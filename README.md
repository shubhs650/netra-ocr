# Netra OCR

A CPU-only OCR engine for printed English in PDFs, written from first principles in Anthropic's
[Rattle](https://github.com/anthropics/rattle) language. Code and weights are to be Apache 2.0.

**Status: early.** The compute core works and is tested. There are no trained models yet, so it
can't read a page. [PROGRESS.md](PROGRESS.md) says what is done and what comes next.

## Try it

You need x86-64 Linux with AVX2. This installs the compiler, builds the tests and runs them:

```bash
git clone https://github.com/shubhs650/netra-ocr && cd netra-ocr && tools/test.sh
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
| `tests/` | Test programs, and fixtures that hold PyTorch's results |
| `bench/` | Benchmarks |
| `train/` | Python for model descriptions, training and export |
| `tools/` | Compiler setup, build scripts and the test runner |
| `docs/` | [Architecture](docs/ARCHITECTURE.md), [engine code](docs/ENGINE.md), [weights format](docs/WEIGHTS_FORMAT.md), [speed log](docs/PERF_LOG.md) |
| `DECISIONS.md` | Technical choices, with one line of reasoning each |
| `DATA_LICENSES.md` | Every font, text and image source |
