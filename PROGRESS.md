# Progress

Read this first in every session, then [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[docs/ENGINE.md](docs/ENGINE.md). Then go on with the first milestone that isn't done.

| Milestone | State |
| --- | --- |
| M0. Foundation | Done |
| M1. Compute core | Done |
| M2. Data and models | Done. The gate for clean lines, under 1% errors, is met only just: 0.98% on 48,000 lines, but 1.05% on the first 2,000 of them. [docs/MODELS.md](docs/MODELS.md) has the results |
| M3. Reading a page | Done |
| M4. PDF to text at full speed | Done |
| M5. Public benchmark | Done: [docs/BENCHMARK.md](docs/BENCHMARK.md) |
| M6. Int8 and proofs | Done |
| M7. Win and release | [v0.6](https://github.com/shubhs650/netra-ocr/releases/tag/v0.6) is the first release. v0.1 to v0.5 were packed, but not published. It meets all targets, but scaling was only measured on 4 virtual cores, not on physical ones, and the models for English fit into 3 MB, but not those for the other languages, which take 9.7 MB more. One worker takes 62 MB of memory, where the plan's goal is 64 MB |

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
| M2 | Under 1% character errors on unseen fonts, clean at 200 dpi | Only just: 0.98% on 48,000 lines, where 90% of samples lie between 0.95 and 1.02%. The first 2,000 of them, which were the measure before, have 1.05%, and Tesseract 4.37%. Half of the 83 font families have less than 0.45%, and four odd ones hold 53% of the errors |
| M2 | Fewer errors than Tesseract on the damaged set | Yes: 3.33% and 9.41% on 2,000 lines, and 0.49% and 1.94% on 40 pages |
| M3 | Bit-stable output | Yes: 1,008 results are the same bits from Python and both compilers, and 400 odd pages give the same text from both compilers and in repeated runs |
| M3 | Text error within 0.1 points of the PyTorch pipeline | Yes: 1.48% and 1.49% on 60 made pages, many of them badly damaged, with the same text in 3,945 of 3,971 lines (`train/read_pages.py`, 8-bit weights of commit fce212a) |
| M3 | Errors on real scans (no gate) | 0.20% of characters on 94 pages of old books that no training uses, median page 0.00%. At most 1.2% of the text is missed, and most of that is text that isn't on the page (`train/read_scans.py --page 1`) |
| M3 | Errors on real modern pages (no gate) | 0.44% of characters on 125 pages of journals, the Federal Register and government reports, with 0.54% missed (`train/read_pdfs.py --first 2`). Some of these errors are in the PDFs' own text, where they use fonts of signs. Most of what is missed are single dashes in cells of tables |
| M3 | Print of any size (no gate) | From 14 to 400 px a line, 3 to 6 of 120 blocks of the test documents have over 10% errors, at 10 px 8, and at 700 px 3 of 92. Before, nearly all failed from 240 px on (`train/read_sizes.py --split test`) |
| M3 | Images of a number or a short word (no gate) | 5.4% errors on 702 pieces of 1 to 8 characters from the test documents, where it was 9.5%, and 8.5% at half the size, where it was 53% |
| M3 | Light text on dark boxes (no gate) | 5.6% of 394 characters wrong on the 11 pages that have some among 251 of the test documents, where it was 27%, and 1.2% of 12,477 on the pages used for tuning, where it was 8.7% (`train/read_light.py`) |
| M3 | Running heads, footers and page numbers are told from the body (no gate) | 89% of them are found on 218 pages of 109 modern PDFs that the rule wasn't made with, and 94% on 93 pages of old books, whose other pages it was made with. It takes 0.14% of the body's characters for one (`train/fit_heads.py --test`), and part of that is mistakes in the test itself |
| M3 | Words that a line's end splits are joined rightly, with a hyphen or without (no gate) | 98.1% of 2,387 on pages of the test documents, and 98.5% of 11,107 on those that the rule was made with. Dropping every hyphen would be right in 92% (`train/test_hyphens.py`) |
| M3 | Lines of one sentence follow each other as in the PDF (no gate) | 98.0% of 35,801 pairs on 1,111 pages of the test documents. 33 pairs are in the wrong order. Many of the rest are right and only differ from the PDF's own order, which can have footnotes anywhere (`train/read_order.py --split test --pages 12`) |
| M4 | No crash on 1,000 malformed inputs | Yes: 3,000 damaged page streams, 20,000 damaged JPEG images, and 1,000 damaged PDFs |
| M4 | Identical output for any thread count | Yes with 1, 2, 4, 7 and 9 workers on 60 pages |
| M4 | 350 ms a page on one core | Yes: 141 ms for a page of 42 full lines, and 142 ms a page for a 15-page PDF with rendering and start-up. Since then 81 ms a page for that PDF with AVX2 on a faster machine, or 60 to 62 with AVX-512 VNNI, and 47 to 55 for JPEG scans of it |
| M4 | 85% scaling | Yes: no loss measurable on 4 virtual cores. Not measured on more. |
| M5 | A reproducible report with raw outputs, including where this engine loses | Yes: `benchmark/README.md` has the commands, and docs/BENCHMARK.md the results. At 615bd21 Netra is 3.7 times as fast as Indra Tiny with AVX2. It has 0.040 on OmniDocBench (target 0.058), and 3.5% on BHL (target: below the 5.7% of Indra Tiny). v0.1 had 0.045 and 3.5%. Version 0.6 (14f4e70) has 0.040 and 3.3%, is 3.5 times as fast as Indra Tiny, and takes 62 MB with one worker (0.5: 74 MB) |
| M6 | Int8 kernel proved equal to the plain integer formula, with no overflow | Yes: `tools/prove.sh`, at 91 to 114 G multiply-adds/s on one core. A second one for AVX-512 VNNI reaches 261 to 370. Both now include scaling, adding and storing, and the proof covers those too. |
| M6 | Exact match with the reference integer model | Yes: the proof covers each sum, and the proved engine gives the same text, scores and boxes as one with the plain 16-bit kernel, on 111 pages |
| M6 | Accuracy loss under 0.1 points | Yes: 0.01 points on 2,000 clean made lines and 0.05 on 2,000 damaged ones, without training for 8 bits |
| M6 | 250 ms a page on one core | Yes: 106 ms for a page of 42 full lines, and since then 83 ms for one of 50 lines on a faster machine, or 50 ms with AVX-512 VNNI |
| M6 | Page-message reader and weights loader can't go out of bounds | Yes as part of the whole engine: `tools/prove.sh engine` proves it memory safe. Damaged input can still end in a panic, as far as the proof goes. |

[docs/PERF_LOG.md](docs/PERF_LOG.md) has the machine and the commands. The damaged PDFs are
`tests/damaged_pdfs.py FILE.pdf 1000 MODELS`, which `tools/test.sh` doesn't run.

## After v0.1: structure and exports

1. **Searchable PDFs, done.** `ocr FILE.pdf --format pdf --output NEW.pdf` puts the text behind the
   pages and leaves the rest of the file as it is ([docs/OUTPUT.md](docs/OUTPUT.md)). `tests/pdf.rs`
   has 4,000 damaged files, and `tests/searchable.py` looks for the words with PDFium.
2. **Headings, paragraphs, lists, captions and tables with their cells.** Decision
   trees find them (`src/structure.rs`, `src/tables.rs`), and `--format markdown`, `html`, `word` and
   `json` write them. [docs/MODEL_CARD.md](docs/MODEL_CARD.md) has the results: 96% of the lines are
   right. Of the tables, 70% in papers and 82% in pages we made come out with exactly their lines, and
   given these, 55 and 84% have no mistake in their cells.
3. **A quality for each page, and whole folders.** `ocr FOLDER --output OTHER` reads all PDFs in it, goes
   on after a stop, and lists all pages with their quality in `report.csv`. Quality and the true share of
   right words have a correlation of 0.96 (`src/quality.rs`, `tests/folders.py`).
4. **Excel.** `--format excel` writes each table on a sheet of its own, with numbers that Excel can add
   up (`src/excel.rs`). The name of the output file is enough to choose any of the formats.
5. **Pictures in Word and HTML.** `src/pictures.rs` finds photos, charts and drawings by the ink that isn't
   text, and `src/jpeg_writer.rs` writes them in color. `tests/pictures.py` checks place and colors.
6. **Windows.** `tools/windows.sh VERSION` packs a zip with `ocr.exe` on Linux. The workflow "windows" runs
   exactly that zip on Windows Server 2025 and compares all outputs with those on Linux. Not tested:
   Windows 10 and 11, network drives, and what virus scanners say to a program without a signature.
7. **25 more languages of Europe, and Latin.** `models/latin` has readers and a language model of its own,
   and a table that tells the language of each page (`src/langid.rs`, `settle_language` in `src/read.rs`).
   English pages are read as before, and as fast. On 453 pages of 2026 in these languages, 0.9% of the
   characters are wrong, against 3.4% with Tesseract. [docs/MODEL_CARD.md](docs/MODEL_CARD.md) has
   each language, and `train/read_languages.py --tesseract` measures it.
8. **Hindi and Marathi.** `models/devanagari` has readers and a language model for both, whose characters
   are the printed shapes of Devanagari, and `src/devanagari.rs` turns them into text. The line over the
   words tells which pages and which single lines are in Devanagari (`settle_script` in `src/read.rs`).
   On papers of 2026, 0.8% of the characters are wrong in Hindi and 0.4% in Marathi, against 3.8% and 2.4%
   with Tesseract, and on old books 2.2% and 3.9% against 8.0% and 7.3%. `train/read_hindi.py --tesseract`
   measures it, with `--language mr` for Marathi and `--scans` for the old books. Other languages in
   Devanagari, such as Nepali, haven't been tried.
9. **Next:** other parts that are taken for tables, such as lists of authors, and figures that come out in
   several pieces because their panels lie far apart.

## Formulas (preparation for the GPU run, 2026-12-26)

1. **Data.** `train/fetch_formulas.py` lists 4,738 arXiv papers first published in 2026 under CC BY 4.0
   or CC0, from all fields with formulas, and 1,500 papers of the PubMed Central open data set whose XML
   has `tex-math`, and downloads their sources (arXiv asks for one every 3 seconds, so about 4 hours).
   `train/make_formulas.py texts` takes out each formula with the paper's own macros expanded, in one plain
   form (`train/netra/latex.py`), and keeps those that KaTeX 0.16.21 draws, as olmOCR-bench does: 98.6% of
   the inline ones and 91% of those that stand alone. `draw` draws them with pdflatex in 13 open math fonts
   at the size of a text line, about 400 a second on 4 cores. The test part is papers that training never sees.
2. **The reader.** `train/netra/formulas.py`: a MobileNet-like encoder to 1/16, a transformer decoder with
   attention to the map and greedy reading, in three sizes: xs 0.8 M, s 5.3 M and m 14 M weights.
   `train/train_formula.py` trains it by hours with damage from `wear.py`. A CPU run of 0.4 hours brought the
   loss from 3.7 to 1.8; it reads hardly any formula right yet, which is what 0.4 hours of xs can do.
3. **The engine.** `src/formula.rs` and `src/attention.rs` read all formulas of a page together, in f32 or
   with 8-bit layers. `tests/formula.rs` checks tokens and scores of every step against PyTorch (within
   5e-7), and Rattle and rustc agree. With `models/formula.ntr` there, `--format markdown` writes formulas
   that stand alone as `$$..$$` and HTML as `\[..\]`, and formulas inside lines that the page network
   finds as `$..$` and `\(..\)`, in place of their words. Each formula is cut to its own ink with 12 pixels
   of paper around, as the training pictures are; ink at the edge that meets none of its words is a
   neighbour's. Markdown no longer writes `[` as `\[`, which olmOCR-bench takes for a formula.
4. **Speed with random weights**, one core, `bench/formula.rs`: s reads an inline formula of 15 tokens in
   5.5 to 7 ms when 20 are read together, and one that stands alone, of 60 tokens, in 33 to 35 ms when
   3 are. m takes about three times as long, so s is the size for X and m for X+ (docs/PERF_LOG.md).
5. **GPU plan.** Its section in `train/gpu/plan.toml`: five trials of 20 minutes, the long run of 12 hours
   with a second drawing made on the machine and the formulas of real pages, and the 8-bit file.
   `train/gpu/rehearse.sh` runs them. `train/pack_formulas.sh` packs all formula data and pages into archives
   with checksums, which `upload.sh` checks before and after sending them. The shared folder refuses files of
   500 MB, so each is cut into pieces of 400 MB that unpack on their own: 15 pieces, 4.9 GB in all, with
   4,582 papers' formulas, 1.17 million drawings and 29,170 pages.
6. **Real pages.** `train/make_formula_pages.py` sets each arXiv paper twice with pdflatex, once with a color
   for each formula and once in black, and keeps the pages whose ink is the same in both: 97 in 100 are.
   From about 6.6 pages a paper it saves where each formula stands, for the page network
   (`regions/arxiv-math`), and the picture of each formula with its LaTeX, about 170 a paper, as a third set
   for the reader with a check of its own (`pages_score`).
7. **Benchmarks stay out.** `train/make_formulas.py check` compares every paper's sentences with the
   benchmarks' pages (`benchmark/overlap.py --keys`): 94 of the 4,827 papers we have shared two or more in one of the checks and
   are left out (`train/data_sources/formulas_excluded.txt`). All our papers are from 2026, and
   olmOCR-bench's arXiv papers from 2025 or before.

## Next

- **M2:** more steps don't help either reader, so better results need other data or larger designs.
  `train/run_all.sh full` is the whole training in one command that can be stopped and repeated.
- **M3:** with new weights, run `train/read_pages.py --name test` to compare the engine with
  PyTorch and `train/read_scans.py` and `train/read_pdfs.py` for real pages, and check `SURE`, `LEAST_CERTAIN`, `DOUBTFUL` and the language model's weight again.
  `bench/run.sh page MODELS IMAGE.pgm` shows a page's text or the time of each step.
- **Pages and tables:** two networks shall take over from the decision trees. Their data, their training and
  the engine's part are ready, and the long training waits for a GPU ([docs/LAYOUT.md](docs/LAYOUT.md),
  [docs/GPU_PLAN.md](docs/GPU_PLAN.md)). They go into `models/` only if papers that they never saw come out better.
- **M4:** measure scaling on a machine with more cores, and speed on scans from a scanner.
- **M5:** with new weights or a faster engine, run `tools/prove.sh engine`, and then
  `benchmark/run.py` for `netra` and `netra-avx2` with `--again`. Nothing under `~/netra-bench` may
  reach training. Scaling needs a machine with more cores.
- **New weights:** train in `f32`, then run `train/quantize.py` to put 8-bit ones in `models/`. It
  takes half a minute. `train/run_all.sh` does this at its end. Compare both kinds with
  `train/evaluate.py lines`. The float weights aren't in the repository, only in the runs' folders.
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
  143 ms for a page of that paper against 94 with AVX2, or 64 with AVX-512 VNNI. `tools/prove.sh engine` makes a proved one from the same source, and
  one more for CPUs with AVX-512 VNNI. `ocr` takes the best that is there and up to date.
- The compiler says that `Depthwise::run` "is simplified only in part". Its inner loops are in
  other functions, so this costs little.
