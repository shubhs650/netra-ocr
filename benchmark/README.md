# Benchmark

Runs Netra and its rivals on the same page images, and scores them with each benchmark's own
scorer. The results are in [docs/BENCHMARK.md](../docs/BENCHMARK.md).

**Nothing from here may reach training.** That goes for the pages, their right answers and what the
rivals read. They stay under `$NETRA_BENCH_HOME` (default `~/netra-bench`), outside the repository,
and nothing in `train/` may read that folder. No setting of our engine or models may be chosen by its
score on these pages either.

## Run it

It needs Linux on x86-64, [uv](https://docs.astral.sh/uv/), about 4 GB of disk and network access.

```bash
benchmark/setup.sh                                  # rivals and scorers, about a minute
python=~/netra-bench/venv-score/bin/python
$python benchmark/data.py                           # pages, about ten minutes
$python benchmark/run.py speed                      # with nothing else running
$python benchmark/run.py accuracy
$python benchmark/score.py
$python benchmark/report.py                         # writes the tables of docs/BENCHMARK.md
```

Our engine is `netra`, the build that `ocr` picks for this CPU, and `netra-avx2` is the one for CPUs
without AVX-512 VNNI. Both need `tools/prove.sh engine` first. `netra-unproved` is the quick build from
`tools/rattle-build.sh build/netra programs/netra.rs -O3`: the same text, but slower. `--engines`,
`--sets`, `--cores` and `--limit` make shorter runs, and a run that is already there isn't repeated
unless you pass `--again`.

`data.py olmocr-full` adds all 1,403 pages of olmOCR-bench, with its tests of tables and formulas. Read
them with `--sets olmocr-full --engines netra-markdown`, which writes Markdown as `ocr` does. `score.py`
then also gives the overall number of the public leaderboard. Formulas are compared as a browser draws
them: set `PLAYWRIGHT_BROWSERS_PATH` to a folder that has the Chromium of Playwright 1.63.

[ParseBench](https://huggingface.co/datasets/llamaindex/ParseBench) has its own program for all of this, and
`parsebench.py` adds Netra to it. The start of that file says how to run it. It takes 15 minutes on four cores.

| File | What it does |
| --- | --- |
| `setup.sh` | Installs each rival in its own environment, with pinned versions |
| `data.py` | Downloads the pages from pinned versions of the datasets |
| `worker.py` | Loads one engine and reads images one at a time. An engine is a class with a `read` method. |
| `run.py` | Starts one worker per core, hands out pages, and keeps text, times and memory |
| `score.py` | Scores the text |
| `report.py` | Writes the tables |
| `compare.py` | Compares two versions of our engine page by page, with the range of the difference |
| `parsebench.py` | Runs Netra through ParseBench, with its 2,078 PDF pages of tables, charts, text and layout |
| `overlap.py` | Looks for text that training lines share with these pages. With `--keys` it writes the file with which `train/pack_lines.py` leaves such lines out |

## Hosts

`github.com`, `raw.githubusercontent.com`, `pypi.org`, `huggingface.co`,
`api.anaconda.org`, `conda.anaconda.org` and `bhl-open-data.s3.amazonaws.com`. Hugging Face limits
the number of downloads from one address, so `data.py` waits when it is told to.
