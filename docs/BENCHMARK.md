# Benchmark

Netra is the fastest engine here by far, and among the most accurate. On one core it reads a page in
208 ms with AVX2, and in 167 ms with AVX-512, where the next fastest, Indra Tiny, takes 742 ms. On old
print it makes the fewest errors of all. On modern print only PP-OCRv6 makes fewer, about a third less.
On whole pages it is level with Indra, the best rival there, but leaves in more running heads.

## Against the targets

The targets are those of milestone M7, with the stretch target in brackets.

| Measure | Target | Netra | |
| --- | --- | --- | --- |
| One A4 page on one AVX2 core | 250 ms (125 ms) | 208 ms, the median of 40 pages. One in ten takes over 340 ms | Target met |
| Throughput against Indra Tiny | Faster (2 times) | 3.9 times with AVX2, 4.9 times with AVX-512, on one core | Stretch met |
| Scaling to all physical cores | 85% (95%) | 86% with AVX2 and 90% with AVX-512, on 4 virtual cores. In other hours of this machine it was 79 to 95% | Not settled: needs a machine with physical cores of its own |
| Weights | 3 MB (1 MB) | 2.9 MB | Target met |
| OmniDocBench English, edit distance | 0.058 (0.045) | 0.040 | Stretch met |
| BHL old print, character error | Fewer than Indra Tiny, 5.7% (4.8%) | 3.7% | Stretch met |

The target for old print was 6.2%, the error of Indra 1.1.2. Shubham raised it on 24 December 2026,
because today's Indra Tiny is already better than that.

## Since v0.1

The same pages, read by v0.1 and by this version, and compared page by page with
`benchmark/compare.py`. A change whose range includes 0 may be chance.

| Measure | v0.1 | Now | Change |
| --- | ---: | ---: | --- |
| OmniDocBench English, blocks as cut | 0.049 | 0.040 | Better by 0.009 (0.004 to 0.017) |
| OmniDocBench English, with a margin | 0.045 | 0.043 | Within chance (0.006 better to 0.001 worse) |
| BHL old print, character error | 3.5% | 3.7% | Within chance (0.4 points better to 0.8 worse) |
| olmOCR-bench, several columns | 76.7% | 78.5% | Better by 1.8 points (0.2 to 3.4) |
| olmOCR-bench, headers and footers left out | 80.1% | 81.2% | Within chance (0.5 points worse to 3.1 better) |
| olmOCR-bench, long tiny text | 89.1% | 89.6% | Within chance (1.1 points worse to 2.2 better) |
| olmOCR-bench, old scans | 29.3% | 29.8% | Within chance (1.3 points worse to 2.1 better) |
| Pages a second on one core, AVX2 | 4.52 | 4.59 | Within noise |
| Pages a second on one core, AVX-512 | 6.31 | 6.12 | Within noise |
| Memory of a process with one worker | 61 MB | 64 MB | 3 MB more |

- One image of a typed letter is read clearly worse than by v0.1. It shows two pages side by side, whose
  lines are read in turn.
- An earlier version, `af68f87`, had 4.2% on old print and 84.8% on long tiny text, because it joined lines
  across the space between columns. That is mended, after tests on other books and documents.
- For the speeds in this table both versions took turns, three times. The runs of one version differ by
  up to 11%.

## About these numbers

These are results of 24 December 2026. The errors are those of commit `e99aa42`, from which version 0.3 is
packed. The table of speed and memory was measured at `cee74b0`, which has the same line finder, readers
and language model. Only 24 of 9,694 images give another text since then.

The machine is a cloud VM with 4 virtual cores of an Intel Xeon at 2.1 GHz, which has AVX-512 VNNI, and
15 GB of memory. Every engine may use what the CPU has, and "Netra on AVX2" shows ours without AVX-512.

The scripts and how to run them are in [benchmark/](https://github.com/shubhs650/netra-ocr/tree/main/benchmark), and the scores with all
their digits in [benchmark/scores.json](https://github.com/shubhs650/netra-ocr/blob/main/benchmark/scores.json). Every number that isn't marked as
published was measured here.

<!-- table engines -->
| Engine | Version | Licence of the weights |
| --- | --- | --- |
| **Netra** | `build/netra-proved-wide`, for AVX-512 VNNI | Apache 2.0 |
| **Netra on AVX2** | `build/netra-proved`, for any CPU with AVX2 | Apache 2.0 |
| Indra Tiny | indra-ocr 1.3.1, models v1 | Apache 2.0 |
| Indra | indra-ocr 1.3.1, models v1.2.0 | Modified OpenRAIL-M |
| OCRia-nano-1 | models 1.0.1 in LiteParse 2.22.0 | Modified OpenRAIL |
| OCRia-nano-1.5 | models 1.5.2 in LiteParse 2.26.0 | Modified OpenRAIL |
| Tesseract | 5.5.6, tessdata_fast | Apache 2.0 |
| PP-OCRv6 tiny | RapidOCR 3.10.1 with ONNX Runtime | Apache 2.0 |
| PP-OCRv6 small | RapidOCR 3.10.1 with OpenVINO | Apache 2.0 |
<!-- end -->

## Speed

40 pages of olmOCR-bench at 200 dpi, all of them A4 or US Letter: 14 with several columns, 5 with
small print, 11 with headers and footers, and 10 old scans. The clock runs from opening the image
file to having the text. Every engine has one single-threaded worker process per core, and each
worker is kept on its own core.

<!-- table speed -->
| Engine | Median ms a page | 90th percentile ms | Pages/s, 1 core | Pages/s, 2 cores | Pages/s, 4 cores | Scaling to 4 | Peak MB a worker |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Netra** | 167 | 246 | 5.62 | 11.25 | 20.23 | 90% | 64 |
| **Netra on AVX2** | 208 | 340 | 4.48 | 8.25 | 15.40 | 86% | 64 |
| Indra Tiny | 742 | 1596 | 1.16 | 2.12 | 3.89 | 84% | 458 |
| Indra | 789 | 1490 | 1.09 | 1.95 | 3.36 | 77% | 782 |
| Tesseract | 935 | 1914 | 0.96 | 1.92 | 3.17 | 83% | 118 |
| OCRia-nano-1 | 1230 | 1682 | 0.76 | 1.39 | 2.55 | 84% | 604 |
| PP-OCRv6 tiny | 1846 | 3176 | 0.50 | 0.97 | 1.59 | 79% | 589 |
| OCRia-nano-1.5 | 3028 | 4465 | 0.32 | 0.60 | 1.30 | 100% | 830 |
| PP-OCRv6 small | 6957 | 14673 | 0.13 | 0.25 | 0.50 | 93% | 1975 |
<!-- end -->

Pages per second are the middle one of three runs, and page times come from the runs on one core.
PP-OCRv6 small and OCRia-nano-1.5 ran once.

- The memory is the peak of a process with one worker, because here every engine has one process per core.
  Netra needs a seventh of Indra Tiny's.
- As `ocr` runs it, Netra has one process whose workers share the weights. With four workers that takes
  174 MB on these pages, or 44 MB a worker.
- Very large pages take more, up to 316 MB for a process with one worker on the pages of olmOCR-bench.
- Tesseract is much closer to Indra here than in Indra's own test. Here its model is loaded only
  once, and not for every page.
- The three runs of an engine differed by up to 16%, so differences of that size in the scaling column mean
  little.

## Text blocks: OmniDocBench

4,302 blocks of English text from 473 pages, each cut out of its page. The score is OmniDocBench's
own edit distance, averaged over pages, where 0 is perfect. Spaces and punctuation don't count, and
case does.

<!-- table omnidoc -->
| Engine | Edit distance | Blocks as cut | With a margin | All characters pooled | Left empty |
| --- | ---: | ---: | ---: | ---: | ---: |
| PP-OCRv6 small | 0.026 (0.018 to 0.036) | 0.027 | 0.026 | 0.011 | 4 |
| PP-OCRv6 tiny | 0.030 (0.021 to 0.040) | 0.035 | 0.030 | 0.011 | 14 |
| **Netra** | 0.040 (0.030 to 0.050) | 0.040 | 0.043 | 0.012 | 17 |
| OCRia-nano-1.5 | 0.056 (0.043 to 0.071) | 0.056 | 0.060 | 0.016 | 61 |
| Indra | 0.066 (0.053 to 0.082) | 0.304 | 0.066 | 0.010 | 52 |
| OCRia-nano-1 | 0.069 (0.054 to 0.088) | 0.070 | 0.069 | 0.017 | 74 |
| Indra Tiny | 0.083 (0.068 to 0.099) | 0.305 | 0.083 | 0.013 | 55 |
| Tesseract | 0.090 (0.072 to 0.108) | 0.092 | 0.090 | 0.020 | 11 |
<!-- end -->

- **Where Netra loses:** PP-OCRv6 makes about a third fewer errors, and a quarter fewer even with its
  tiny models. The ranges of Netra and OCRia-nano-1.5 overlap, so 473 pages don't settle their order.
- Most of every engine's score comes from short blocks, such as headings and numbers, because an error
  there costs a large share of the block. With all characters pooled, the engines lie between 1.0% and
  2.0%, and Netra has 1.2%. By that measure Indra has the fewest errors, and PP-OCRv6 comes next.

## Old print: BHL

433 pages from six books printed between 1708 and 1913, which is every fifth page of the set. The
score is the share of wrong characters in the body text, in percent, by the leaderboard's own
scorer. Ranges are 95% intervals.

<!-- table bhl -->
| Engine | All pages | English | French | German | Latin |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Netra** | 3.7 (2.5 to 4.9) | 3.8 (2.3 to 5.5) | 3.4 (1.8 to 5.3) | 2.5 (0.8 to 5.9) | 11.6 (6.6 to 21.6) |
| OCRia-nano-1.5 | 4.6 (3.0 to 6.7) | 5.2 (2.3 to 8.8) | 3.6 (2.1 to 5.1) | 5.6 (2.2 to 12.6) | 11.2 (6.5 to 21.2) |
| Indra | 5.0 (3.6 to 6.7) | 6.3 (4.0 to 9.3) | 3.3 (1.7 to 5.3) | 5.0 (1.9 to 10.8) | 11.9 (6.8 to 22.2) |
| OCRia-nano-1 | 5.3 (3.9 to 7.1) | 6.2 (3.3 to 9.3) | 4.2 (2.6 to 5.9) | 5.7 (2.0 to 12.4) | 13.3 (8.2 to 23.5) |
| Indra Tiny | 5.7 (4.1 to 7.7) | 6.7 (4.0 to 9.9) | 4.6 (2.4 to 7.0) | 5.3 (2.1 to 11.2) | 13.6 (8.0 to 24.4) |
| Tesseract | 6.4 (5.2 to 7.9) | 7.3 (5.3 to 9.6) | 5.5 (3.7 to 7.3) | 4.4 (1.4 to 10.5) | 17.3 (11.6 to 30.4) |
| PP-OCRv6 small | 6.7 (5.0 to 8.8) | 9.1 (6.2 to 12.9) | 4.2 (2.6 to 6.0) | 6.3 (2.5 to 13.6) | 12.3 (7.4 to 22.7) |
| PP-OCRv6 tiny | 8.1 (6.0 to 10.6) | 11.2 (7.4 to 15.7) | 5.1 (3.3 to 7.3) | 6.0 (2.5 to 13.4) | 13.6 (8.5 to 24.5) |
<!-- end -->

- Netra makes 20% fewer errors than the best rival, OCRia-nano-1.5, and 36% fewer than Indra Tiny.
  The ranges of Netra and OCRia-nano-1.5 overlap.
- On the English pages, which are Phase 0's goal, Netra has 3.8%, OCRia-nano-1.5 5.2%, Indra 6.3%,
  Indra Tiny 6.7% and Tesseract 7.3%.
- Netra's training includes scans of about 900 other old books, so this kind of print is not new to it.
  We don't know whether that is so for the rivals.
- The ranges are wide, because few pages hold most errors: the worst 5% of them have 64% of
  Netra's errors, and as many of Indra Tiny's.

## Whole pages: olmOCR-bench

657 pages from the four parts of olmOCR-bench that test text. The score is the share of its
yes-or-no tests that pass, in percent, so more is better. Its tests for tables and formulas aren't
attempted. Netra finds tables since v0.1, but they aren't measured here yet, and it doesn't read
formulas.

<!-- table olmocr -->
| Engine | Old scans | Long tiny text | Several columns | Headers and footers left out |
| --- | ---: | ---: | ---: | ---: |
| **Netra** | 29.8 (23.0 to 36.8) | 89.6 (84.8 to 93.3) | 78.5 (74.5 to 82.2) | 81.2 (76.4 to 85.1) |
| OCRia-nano-1.5 | 28.9 (22.3 to 35.8) | 78.5 (72.1 to 83.6) | 74.7 (70.7 to 78.5) | 89.1 (85.3 to 92.7) |
| Indra | 28.1 (21.6 to 34.8) | 80.1 (73.5 to 85.8) | 77.3 (73.4 to 80.9) | 90.0 (86.8 to 93.0) |
| OCRia-nano-1 | 24.9 (19.0 to 31.1) | 78.7 (72.3 to 84.1) | 72.3 (67.9 to 76.3) | 86.7 (83.1 to 90.5) |
| Indra Tiny | 21.7 (16.3 to 27.6) | 69.7 (61.8 to 76.8) | 75.0 (70.7 to 78.8) | 89.7 (86.6 to 92.9) |
| Tesseract | 21.5 (16.5 to 26.6) | 53.8 (41.9 to 65.1) | 53.3 (48.7 to 57.9) | 37.6 (33.9 to 41.3) |
| PP-OCRv6 small | 20.2 (14.3 to 26.0) | 56.3 (43.8 to 66.7) | 57.0 (52.1 to 62.0) | 25.5 (21.7 to 29.1) |
| PP-OCRv6 tiny | 16.5 (12.0 to 21.3) | 49.5 (38.2 to 58.8) | 53.2 (48.4 to 58.5) | 30.0 (26.2 to 33.8) |
<!-- end -->

- **Where Netra loses:** on headers and footers. It leaves in more running heads and page numbers than
  Indra and OCRia-nano.
- On pages with several columns it is level with Indra. Of its failed tests there, about half are
  misread characters, and a quarter are sentences whose halves are in the wrong order or have other
  text between them.
- Netra's format `body` joins words that the end of a line splits, as those rivals do. That is worth 12
  points on pages with several columns, and Tesseract and PP-OCRv6 would gain as much from it.
- The last column asks that running heads and page numbers are left out. Netra does so in its format
  `body`, and Indra and OCRia-nano in their Markdown. Tesseract and PP-OCRv6 have no such step.
- No engine does well on old scans. More than half of these are handwritten.
- PP-OCRv6 has no step for reading order of its own. See below for the one it gets here.

## How each engine was set up

Each rival got the fastest setup found that costs no accuracy, with one thread per process.

- **Netra** reads pages through its page pipe, so its time holds the decoding of the image file in
  Python too, which its command line doesn't need. Pages are read with `--format body`, and single
  blocks with `--format text`.
- **Tesseract** runs through its C interface, which loads its model once. Its command line loads the
  model again for each page. For the old books it is told the language, which the others find out
  themselves, and for blocks it is told that the image is one block.
- **PP-OCRv6** runs in RapidOCR, tiny on ONNX Runtime and small on OpenVINO, which was the faster one
  for each. It reads one line at a time and skips the check for upside-down lines. The limit for
  small images is PaddleOCR's own. It has no step for reading order, so `worker.py` adds a simple
  one that cuts the page into columns. That took its error on the English old books from 48.5% to
  11.2%.
- **Indra** and **Indra Tiny** run in their OCR mode, with formulas on, as they come.
- **OCRia-nano** runs in LiteParse, as its authors run it. OCRia-nano-1.5 is a newer and larger model
  that the plan didn't name.

## Data

- **OmniDocBench** labels name each block's language only in version 1.0, but that version has
  newspapers and notes at 72 dpi, on which every engine does far worse than published. So the labels
  are from version 1.0 and the images from the current one, with the boxes scaled to them. Tesseract
  then gets 0.085 by the official script, against a published 0.096. Our table counts a block that an
  engine left empty as wrong, while the official script skips it.
- Every engine reads the blocks **as cut, and with an empty margin of 150 pixels** around them, and
  its better score counts. Engines made for whole pages drop text at the edge of an image.
- **BHL** is scored on every fifth page, and the public leaderboard on all 2,165. On that board
  Tesseract has 6.42% and Indra Tiny 5.37%, so both come out close here.
- **olmOCR-bench** pages are drawn at 200 dpi, but a scan never larger than its own pixels. Its old
  scans are letters and notes from the Library of Congress. In a random sample of 18, 10 were
  handwritten, which Phase 0 leaves out.
- Our engine changed during the day after measurements here. Those who worked on it were told totals
  and kinds of failure, and never a page or its text. Two steps came from that: joining words that a
  line's end splits, and leaving out running heads. They were fitted to other documents.
- **Nothing here reaches training.** The pages, answers and output of all engines are kept outside
  the repository. The books that training takes its scanned lines from
  (`train/data_sources/scans.tsv`) were checked against these sets, and none is in both.
- `benchmark/overlap.py` compares the text too. The 467,000 lines that the readers learned from, taken
  from real documents or made for short texts, share 168 runs of eight words with these pages. All are
  set phrases, such as notes about licences and names of laws and journals.
- OmniDocBench is for research only, so its pages and text aren't passed on, and only scores are.
- `benchmark/run.py` keeps every engine's **raw output** under `~/netra-bench/results`. It isn't in this
  repository, so that nothing here can lead it into training.

## What this doesn't show

- The machine has 4 virtual cores. Scaling to more, and on physical cores, isn't measured.
- It is a shared cloud machine, and the same run can be 25% slower in another hour. Netra, Indra Tiny and
  Tesseract were measured in turns within 10 minutes. The other rivals were measured eight hours
  earlier, when Indra Tiny was 4% slower on one core and 13% slower on four. So their speeds may be
  that much too low beside Netra's.
- PDF rendering isn't in these times. It takes the same time for every engine.
- Tables, formulas, handwriting and other languages than English aren't goals of Phase 0. Over half of
  the BHL pages aren't English.
