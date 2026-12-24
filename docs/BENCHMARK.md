# Benchmark

SUMMARY

These are results of 24 December 2026, on one machine. The scripts and how to run them are in
[benchmark/](../benchmark/README.md), and the scores with all their digits in
[benchmark/scores.json](../benchmark/scores.json). Every number that isn't marked as published was
measured here.

<!-- table engines -->

<!-- end -->

## Speed

40 pages of olmOCR-bench at 200 dpi, all of them A4 or US Letter: 14 with several columns, 5 with
small print, 11 with headers and footers, and 10 old scans. The clock runs from opening the image
file to having the text. Every engine has one single-threaded worker process per core, and each
worker is kept on its own core.

<!-- table speed -->

<!-- end -->

Pages per second are the middle one of three runs, and page times come from the runs on one core.
PP-OCRv6 small ran once.

SPEEDTEXT

## Text blocks: OmniDocBench

4,302 blocks of English text from 473 pages, each cut out of its page. The score is OmniDocBench's
own edit distance, averaged over pages, where 0 is perfect. Spaces and punctuation don't count, and
case does.

<!-- table omnidoc -->

<!-- end -->

OMNITEXT

## Old print: BHL

433 pages from six books printed between 1708 and 1913, which is every fifth page of the set. The
score is the share of wrong characters in the body text, in percent, by the leaderboard's own
scorer. Ranges are 95% intervals.

<!-- table bhl -->

<!-- end -->

BHLTEXT

## Whole pages: olmOCR-bench

657 pages from the four parts of olmOCR-bench that test text. The score is the share of its
yes-or-no tests that pass, in percent, so more is better. Its tests for tables and formulas aren't
attempted, because this engine doesn't read either yet.

<!-- table olmocr -->

<!-- end -->

OLMTEXT

## How each engine was set up

Each rival got the fastest setup found that costs no accuracy, with one thread per process.

- **Netra** reads pages through its page pipe, so its time holds the decoding of the image file in
  Python too, which its command line doesn't need.
- **Tesseract** runs through its C interface, which loads its model once. Its command line loads the
  model again for each page. For the old books it is told the language, which the others find out
  themselves, and for blocks it is told that the image is one block.
- **PP-OCRv6** runs in RapidOCR, tiny on ONNX Runtime and small on OpenVINO, which was the faster one
  for each. It reads one line at a time and skips the check for upside-down lines. The limit for
  small images is PaddleOCR's own. It has no step for reading order, so `worker.py` adds a simple
  one that cuts the page into columns. Without it, its error on the English old books was SEVENTIMES.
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
  scans are letters and notes from the Library of Congress, many of them handwritten, which Phase 0
  leaves out.
- **Nothing here reaches training.** The pages, answers and output of all engines are kept outside
  the repository. The books that training takes its scanned lines from
  (`train/data_sources/scans.tsv`) were checked against these sets, and none is in both.
- OmniDocBench is for research only, so its pages and text aren't passed on, and only scores are.

## What this doesn't show

- The machine has 4 virtual cores. Scaling to more, and on physical cores, isn't measured.
- It is a shared cloud machine, and the same run can be 20% slower in another hour. All speeds in the
  table come from the same hour.
- PDF rendering isn't in these times. It takes the same time for every engine.
- Tables, formulas, handwriting and other languages than English aren't goals of Phase 0. Over half of
  the BHL pages aren't English.
