# Progress

Read this first in every session, then [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[docs/ENGINE.md](docs/ENGINE.md). Then go on with the first milestone that isn't done.

| Milestone | State |
| --- | --- |
| M0. Foundation | Done |
| M1. Compute core | Done |
| M2. Data and models | Done but for one gate: clean lines have 1.29% errors, not under 1%. [docs/MODELS.md](docs/MODELS.md) has the results |
| M3. Reading a page | Done with the first weights |
| M4. PDF to text at full speed | Done |
| M5. Public benchmark | Done with the first weights: [docs/BENCHMARK.md](docs/BENCHMARK.md) |
| M6. Int8 and proofs | Done with the first weights |
| M7. Win and release | Not started |

## Start a session

```bash
tools/test.sh      # installs the compiler if needed, then builds and runs all tests
tools/prove.sh     # only for proofs: installs Bazel too, proves the int8 kernels and tests them
```

For `train/` and new fixtures, also install PyTorch as `train/requirements.txt` says.

## Gates

| Milestone | Gate | Result |
| --- | --- | --- |
| M0 | From clone to a passing test with one command | Yes: `tools/test.sh` |
| M0 | Reproduce 39 to 41 G multiply-adds/s for the f32 kernel on one core | 46.6 |
| M1 | Every layer within 1e-4 of PyTorch | Yes: 30 fixtures, worst error 5.7e-7 |
| M1 | Both compilers agree | Yes: identical bits on all fixtures |
| M1 | Packed 1x1 kernel at 35 G multiply-adds/s per core | 41 to 47, depending on the layer's size |
| M2 | Under 1% character errors on unseen fonts, clean at 200 dpi | Not yet: 1.29% on 2,000 lines, where Tesseract has 4.37%. Half of the 83 font families have less than 0.55%, and four odd ones hold 47% of the errors. The larger second reader isn't in this number |
| M2 | Fewer errors than Tesseract on the damaged set | Yes: 3.98% and 9.41% on 2,000 lines, and 3.04% and 7.78% on 40 pages |
| M3 | Bit-stable output | Yes: 948 results are the same bits from Python and both compilers, and 400 odd pages give the same text from both compilers and in repeated runs |
| M3 | Text error within 0.1 points of the PyTorch pipeline | Yes: 1.48% and 1.49% on 60 made pages, many of them badly damaged, with the same text in 3,945 of 3,971 lines (`train/read_pages.py`, 8-bit weights of commit fce212a) |
| M3 | Errors on real scans (no gate) | 0.23% of characters on 95 pages of old books that no training uses, median page 0.05%. At most 1.4% of the text is missed, and most of that is text that isn't on the page (`train/read_scans.py --page 1`) |
| M3 | Errors on real modern pages (no gate) | 0.50% of characters on 125 pages of journals, the Federal Register and government reports, with 0.55% missed (`train/read_pdfs.py --first 2`). Some of these errors are in the PDFs' own text, where they use fonts of signs. Most of what is missed are single dashes in cells of tables |
| M3 | Print of any size (no gate) | From 14 to 400 px a line, 3 to 5 of 120 blocks of the test documents have over 10% errors, at 10 px 9, and at 700 px 8 of 92. Before, nearly all failed from 240 px on (`train/read_sizes.py --split test`) |
| M3 | Light text on dark boxes (no gate) | 5.6% of 394 characters wrong on the 11 pages that have some among 251 of the test documents, where it was 27%, and 1.2% of 12,477 on the pages used for tuning, where it was 8.7% (`train/read_light.py`) |
| M3 | Running heads, footers and page numbers are told from the body (no gate) | 89% of them are found on 218 pages of 109 modern PDFs that the rule wasn't made with, and 94% on 93 pages of old books, whose other pages it was made with. It takes 0.14% of the body's characters for one (`train/fit_heads.py --test`), and part of that is mistakes in the test itself |
| M3 | Words that a line's end splits are joined rightly, with a hyphen or without (no gate) | 98.1% of 2,387 on pages of the test documents, and 98.5% of 11,107 on those that the rule was made with. Dropping every hyphen would be right in 92% (`train/test_hyphens.py`) |
| M3 | Lines of one sentence follow each other as in the PDF (no gate) | 98.0% of 35,793 pairs on 1,111 pages of the test documents. 31 pairs are in the wrong order. Many of the rest are right and only differ from the PDF's own order, which can have footnotes anywhere (`train/read_order.py --split test --pages 12`) |
| M4 | No crash on 1,000 malformed inputs | Yes: 3,000 damaged page streams, 20,000 damaged JPEG images, and 1,000 damaged PDFs |
| M4 | Identical output for any thread count | Yes with 1, 2, 4, 7 and 9 workers on 60 pages |
| M4 | 350 ms a page on one core | Yes: 141 ms for a page of 42 full lines, and 142 ms a page for a 15-page PDF with rendering and start-up. Since then 81 ms a page for that PDF with AVX2 on a faster machine, or 60 to 62 with AVX-512 VNNI, and 47 to 55 for JPEG scans of it |
| M4 | 85% scaling | Yes: no loss measurable on 4 virtual cores. Not measured on more. |
| M5 | A reproducible report with raw outputs, including where this engine loses | Yes: `benchmark/README.md` has the commands, and docs/BENCHMARK.md the results. With AVX2 Netra is 4.9 times as fast as Indra Tiny. It has 0.054 on OmniDocBench (target 0.058), and 5.66% on BHL (target: below the 5.75% of Indra Tiny). Both are narrower than the scores' ranges |
| M6 | Int8 kernel proved equal to the plain integer formula, with no overflow | Yes: `tools/prove.sh`, at 91 to 114 G multiply-adds/s on one core. A second one for AVX-512 VNNI reaches 261 to 370. Both now include scaling, adding and storing, and the proof covers those too. |
| M6 | Exact match with the reference integer model | Yes: the proof covers each sum, and the proved engine gives the same text, scores and boxes as one with the plain 16-bit kernel, on 111 pages |
| M6 | Accuracy loss under 0.1 points | Yes: -0.02 points on 48 clean made pages and 0.02 on 48 damaged ones, without training for 8 bits |
| M6 | 250 ms a page on one core | Yes: 106 ms for a page of 42 full lines, and since then 83 ms for one of 50 lines on a faster machine, or 50 ms with AVX-512 VNNI |
| M6 | Page-message reader and weights loader can't go out of bounds | Yes as part of the whole engine: `tools/prove.sh engine` proves it memory safe. Damaged input can still end in a panic, as far as the proof goes. |

[docs/PERF_LOG.md](docs/PERF_LOG.md) has the machine and the commands. The damaged PDFs are
`tests/damaged_pdfs.py FILE.pdf 1000 MODELS`, which `tools/test.sh` doesn't run.

## Next

- **M2:** measure `train/evaluate.py lines` again once the larger second reader is in `models/`.
  More steps don't help the first reader, so better results need other data or a larger design.
  `train/run_all.sh full` is the whole training in one command that can be stopped and repeated.
- **M3:** with new weights, run `train/read_pages.py --name test` to compare the engine with
  PyTorch and `train/read_scans.py` and `train/read_pdfs.py` for real pages, and check `SURE`, `LEAST_CERTAIN`, `DOUBTFUL` and the language model's weight again.
  `bench/run.sh page MODELS IMAGE.pgm` shows a page's text or the time of each step.
- **M4:** measure scaling on a machine with more cores, and speed on scans from a scanner.
- **M5:** with new weights or a faster engine, run `tools/prove.sh engine`, and then
  `benchmark/run.py` for `netra` and `netra-avx2` with `--again`. Nothing under `~/netra-bench` may
  reach training. Scaling needs a machine with more cores.
- **New weights:** train in `f32`, then run `train/quantize.py` to put 8-bit ones in `models/`. It
  takes half a minute. `train/run_all.sh` does this at its end. Compare both kinds with
  `train/read_pages.py`, because the loss was measured with the first two sets of weights only.
- **Speed of the page source:** what PDFium still draws slowly are books in JPEG 2000, at 60 to 70 ms
  a page. Only a decoder of our own would change that. Turned scans and progressive JPEG files are
  drawn too, at about 50 ms a page.
- **Speed:** reading lines takes 70% of a page's time with AVX2, almost all of it in the int8 kernel,
  and 55% with AVX-512 VNNI. A kernel call that does a whole tile, not 6 rows, could save about 5% of
  that with VNNI and 1.5% with AVX2. More than that needs a smaller reader.

## Known problems

- In a table whose cells have several lines, each line is read across the whole row.
- A page with text in two directions is read in one of them. If they are about equal, a tiny change
  decides which, as on pages 14 and 15 of the paper in `docs/PERF_LOG.md`.
- `tools/rattle-build.sh`, and so `ocr`, makes a program that no proof covers, and that takes
  102 ms for a page against 81 with AVX2, or 58 with AVX-512 VNNI. `tools/prove.sh engine` makes a proved one from the same source, and
  one more for CPUs with AVX-512 VNNI. `ocr` takes the best that is there and up to date.
- The compiler says that `Depthwise::run` "is simplified only in part". Its inner loops are in
  other functions, so this costs little.
