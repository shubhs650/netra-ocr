# Progress

Read this first in every session, then [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[docs/ENGINE.md](docs/ENGINE.md). Then go on with the first milestone that isn't done.

| Milestone | State |
| --- | --- |
| M0. Foundation | Done |
| M1. Compute core | Done |
| M2. Data and models | Data done; first weights in `models/`, training goes on |
| M3. Reading a page | All steps run, waits for trained weights to measure its gate |
| M4. PDF to text at full speed | Done but for its speed gates, which wait for trained weights |
| M5. Public benchmark | Not started |
| M6. Int8 and proofs | Not started |
| M7. Win and release | Not started |

## Start a session

```bash
tools/test.sh      # installs the compiler if needed, then builds and runs all tests
```

For `train/` and new fixtures, also install PyTorch as `train/requirements.txt` says.

## Gates

| Milestone | Gate | Result |
| --- | --- | --- |
| M0 | From clone to a passing test with one command | Yes: `tools/test.sh` |
| M0 | Reproduce 39 to 41 G multiply-adds/s for the f32 kernel on one core | 46.6 |
| M1 | Every layer within 1e-4 of PyTorch | Yes: 25 fixtures, worst error 5.7e-7 |
| M1 | Both compilers agree | Yes: identical bits on all fixtures |
| M1 | Packed 1x1 kernel at 35 G multiply-adds/s per core | 41 to 47, depending on the layer's size |
| M3 | Bit-stable output | Yes for every step but the models: 445 results are the same bits from Python and both compilers |
| M3 | Text error within 0.1 points of the PyTorch pipeline | Not measured yet |
| M4 | No crash on 1,000 malformed inputs | Yes: 3,000 damaged page streams, and 1,000 damaged PDFs |
| M4 | Identical output for any thread count | Yes with 1, 2, 4, 7 and 9 workers on 60 pages, with stand-in models |
| M4 | 350 ms a page on one core | Not measured yet. A page of 42 lines takes 150 ms with stand-in models of the draft size. |
| M4 | 85% scaling | Not measured yet. With stand-in models it is 93% on 4 cores. |

[docs/PERF_LOG.md](docs/PERF_LOG.md) has the machine and the commands. The damaged PDFs are
`tests/damaged_pdfs.py FILE.pdf 1000 MODELS`, which `tools/test.sh` doesn't run.

## Next

- **M2:** `train/netra/graph.py` describes a model once and gives both its PyTorch module and its
  weights file. `train/netra/models.py` has draft models of the planned size to start from.
- **M3:** put trained weights in `models/finder.ntr` and `models/reader.ntr`, and compare the engine
  with `train/netra/pipeline.py`. Set `SURE` in `src/read.rs` from the reader's real confidences.
  `bench/run.sh page MODELS IMAGE.pgm` shows a page's text or the time of each step.
- **M4:** repeat the speed gates on real scans with the trained weights. `ocr --models FOLDER` and
  `build/netra --stats` do this.
- **Speed:** the finder's first layer still runs at a third of the kernels' rate (2.6 ms a page).

## Known problems

- No proof covers any code yet. That is M6's work.
- The compiler says that `Depthwise::run` "is simplified only in part". Its inner loops are in
  other functions, so this costs little.
