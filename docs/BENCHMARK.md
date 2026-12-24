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
