# Training on a rented GPU

What `train/gpu/plan.toml` does and why. No GPU has been rented yet: hours and results to come are
estimates until `train/gpu/measure.py` has run on the real machine.

## Targets

0.6 stays, as the small model. The larger one, "base", stands beside it. X is what we expect, and X+ is what
places it among the vision-language models on public leaderboards.

| Measure | 0.6 | X | X+ | Others |
| --- | --- | --- | --- | --- |
| olmOCR-bench, all 1,403 pages | 55.1 | 65 | 75 | Indra 60.8, OCRia-nano-1 60.9, GLM-OCR 75.2, DeepSeek-OCR-2 76.3 |
| OmniDocBench English blocks, edit distance | 0.040 | 0.028 | 0.025 | PP-OCRv6 small 0.026 |
| BHL old print, all 2,165 pages, character error | 2.72% | 2.4% | 2.1% | OCRia-nano-1 4.62%, PaddleOCR-VL-1.8 2.36%, chandra-ocr-2 2.13% |
| ParseBench, all 2,078 PDF pages | 46.2 | 54 | 60 | PyMuPDF4LLM 55.0, MinerU2.5 45.9, DeepSeek-OCR-2 41.2, LightOnOCR-3-4B 75.1 |
| A page on one AVX2 core | 173 ms | 450 ms | 700 ms | Indra Tiny 710 ms |
| Memory of one worker | 62 MB | 200 MB | 200 MB | PP-OCRv6 small over 500 MB |

On old print, 0.6 would be third of 33 on the board of 2026-12-25, by its own scoring program run here.

olmOCR-bench is the mean of eight parts. 0.6 has these, and the last columns show what X and X+ need:

| Part | 0.6 | X | X+ | From |
| --- | --- | --- | --- | --- |
| Formulas in arXiv papers | 0.4 | 50 | 72 | formula network |
| Formulas in old scans | 0.0 | 20 | 45 | formula network |
| Tables | 63.0 | 73 | 80 | table network |
| Old scans | 29.1 | 33 | 42 | reader; X+ needs typed and written letters |
| Headers and footers left out | 80.7 | 90 | 94 | page network |
| Several columns | 79.1 | 82 | 84 | page network |
| Long text in tiny print | 88.9 | 90 | 92 | reader |
| Sound text at all | 99.2 | 99.2 | 99.5 | |
| Mean | 55.1 | 67 | 76 | |

ParseBench is the mean of five parts. Most of its pages have a text layer, which engines may use, so it is mainly
about structure. By its own program, run here on 2026-12-26, 0.6 would be about 32nd of 49 in the official list on
Hugging Face:

| Part | 0.6 | X | X+ | From |
| --- | --- | --- | --- | --- |
| Text | 83.3 | 86 | 88 | page network, for the order |
| Formatting | 54.4 | 62 | 66 | page network, for headings; bold and raised print from the text layer |
| Layout | 47.9 | 60 | 66 | page network |
| Tables | 44.0 | 60 | 68 | table network, above all for the rows with column headings |
| Charts as tables | 1.3 | 2 | 12 | X+ only for charts that print their values |
| Mean | 46.2 | 54 | 60 | |

These pages are for reports only. Trials are compared on our own held-out lines and pages.

## The readers

8-bit weights, one line of 1,024 px, on one core of the machine in docs/PERF_LOG.md:

| Reader | Weights | Multiply-adds | AVX2 | AVX-512 VNNI |
| --- | --- | --- | --- | --- |
| tall (0.6's first reader) | 0.44 M | 89 M | 1.4 ms | 0.6 ms |
| large (0.6's careful reader) | 0.59 M | 180 M | 2.7 ms | 1.2 ms |
| broad-s | 1.4 M | 311 M | 4.6 ms | 1.9 ms |
| broad-m | 4.0 M | 638 M | 8.9 ms | 3.4 ms |
| broad-l | 9.4 M | 1,521 M | 21.9 ms | 7.6 ms |

0.6 reads every line with a fast reader, and three in ten again with a careful one. That stays: with broad-l as
the careful reader, a page of 45 full lines costs about 430 ms after tall and 570 ms after broad-s, where broad-l
alone would take over a second. So all sizes get trained, and the engine's own measurements pick the pair.

All of them read English, 26 more languages and signs of mathematics with one set of 420 characters.
The four readers of 0.6 have these errors on the sets that the training checks, with a fifth of the lines:

| Reader of 0.6 | val-clean | val-mixed | real-test | pdf-test | score | other languages |
| --- | --- | --- | --- | --- | --- | --- |
| English, fast | 1.85 | 4.24 | 0.40 | 1.51 | 1.47 | 1.26 |
| English, careful | 1.59 | 4.01 | 0.39 | 1.29 | 1.34 | 1.02 |
| All languages, fast | 2.18 | 4.94 | 0.44 | 1.81 | 1.71 | 1.14 |
| All languages, careful | 1.87 | 4.45 | 0.40 | 1.50 | 1.49 | 1.03 |

The score is the geometric mean of the four English sets, and what `choose.py` compares. The last column is
`real-test-languages`, all 1,381 lines of old books in other languages. It isn't in the score. The training
shows it, so that a gain in English that costs the other languages doesn't go unseen.

## Pages and tables

[LAYOUT.md](LAYOUT.md) describes the two networks, their data and their speed. Both have a middle size as the
main plan, since the larger ones take more than twice the time. DocLayNet and PubTables-1M are far larger than what
the trees of 0.6 learned from, even without all documents that benchmarks have, too: 39,000 pages that people have
labeled and 445,000 tables, where the trees had 515 papers, some tagged PDFs and 2,800 documents that we printed.

| Network | 0.6 has | Trials, 20 minutes each | Long run |
| --- | --- | --- | --- |
| page-m | Decision trees on lines of text | as is; twice the rate; batches of 10 instead of 24 million pixels; boxes count 2.5 times as much | 6 hours |
| grid-m | Decision trees on gaps between words | as is; twice the rate; batches of 8 instead of 18 million pixels | 8 hours |

Then, without the GPU: `train/quantize_sight.py` makes them 8-bit ones, `train_structure.py test` compares the engine
with and without them on papers that neither has seen, and only what is better goes into `models/`. If one of them
is behind the trees on papers, more hours won't mend it, and its labels are the first suspect.

For X+, `page-l` and `grid-l` are ready to train with the same data and commands (`--arch`).

## Hours

For one RTX 3090 with 16 cores. Trials of all networks come first, since a wrong setting is cheapest there.

| Hours | GPU | CPU meanwhile |
| --- | --- | --- |
| 0 to 0.5 | speed and memory of each size | unpacks our lines |
| 0.5 to 4 | reader: 8 trials of 20 minutes, one change each | 4 million made lines, 900 old books, 7,000 papers, about 20,000 pages of letters in 6 hours |
| 4 to 8 | formulas, pages, tables: trials of 20 to 40 minutes | PubTables-1M, DocLayNet, formulas drawn |
| 8 to 16 | broad-l, the large reader | |
| 16 to 28 | formula network | |
| 28 to 42 | page network, then table network | |
| 42 to 51 | broad-m, broad-s and tall, which learn from broad-l | |
| any gap | broad-l goes on | |

## Disk and memory

Estimated from the files that we have here. The shards of the lines that the machine makes go once they are packed.

| What | GB of disk | Of these in memory |
| --- | --- | --- |
| Lines that we send, as shards and packed | 8 + 13 | 13 |
| broad-more: 1.3 million made lines | 19 | 19 |
| Old books: 470,000 lines in English and 120,000 in other languages | 12 | 12 |
| Papers: up to 1.6 million lines, and 280,000 in other languages | 36 | 36 |
| Typed letters, about 400,000 lines from 20,000 pages | 7 | 7 |
| Shards of all these before they are packed | 38 for some hours | |
| Pages and tables | 75, later 45 | read from the disk |
| Formulas: two drawn sets of 1.6 million and crops from pages, and pages with their places | 14 | 13 |
| PDFs, fonts, texts, Python, runs | 15 | |
| Most at one time | about 230 | about 105 |

So the volume has 300 GB, and the machine should have 110 GB of memory or more: this is the computer's memory, not
the GPU's. Only the long runs of the reader need it all, as they read about 87 GB of lines, and the programs take some
10 GB beside. The programs share one copy of the lines in memory, and the system can drop part of it when the memory
runs short, which slows the training but doesn't stop it. With 64 GB a third of the lines would come from the disk
each time: `waiting_percent` in the numbers of reader-l shows within its first hour whether the GPU waits for them,
and if it does, fewer lines of papers go in. `setup.sh` warns if the disk or the memory is too little.

## Benchmarks stay out

`benchmark/overlap.py` found only set phrases, such as licence notes and the beginnings of statutes, and rows of
numbers in common between our lines and all four benchmarks and ParseBench-2 (2026-12-26). But the machine
fetches 7,700 papers, 880 books and 31,600 letters that nobody has compared. So `overlap.py --keys` writes a number
for each eight words in a row on the benchmarks' pages, `upload.sh` sends these numbers without any text, and
`train/pack_lines.py` leaves out each line that has one of them and says how many there were. It stops if the
numbers aren't there. Most lines have fewer than eight words, so the programs that make lines of papers, old books and
letters also look at whole pages: a page of which a fifth of the runs are on a benchmark's page goes, and with a page
of a paper the whole paper. On 2026-12-26 that caught 745 of 761 benchmark pages and none of 4,437 pages of our own
papers, of which only 2 had a tenth of their runs on a benchmark page. The jobs that make lines wait for the numbers,
which `upload.sh` sends first.
## Rules for the money

- **Hour 8, first gate.** If the best trial of broad-s isn't below a score of 1.45 after 20 minutes, or its curve
  is flat, the long reader runs don't start until we know why. About $4 are spent by then.
- **Hour 16, second gate.** broad-l has to beat 0.6's careful reader for all languages by 15% (a score of 1.27).
  If it doesn't, its data is the limit, and the GPU goes to formulas and tables instead.
- **Hour 51, third gate.** The networks go into the engine and onto the public pages. X+ starts only if X holds.
- A run whose loss is no number stops itself. A job that fails starts again, three times at most.
- `status` shows how busy the GPU is. Below 80% the batches or the threads change, or a second job joins.
- The machine stops itself when all jobs are done, or after 60 hours whatever happens. A stopped machine
  costs only its disk. The balance on the account is the last limit, so automatic payment stays off.
- Each run saves itself every ten minutes, and the disk outlives the machine.

## X+: 30 to 50 hours more

1. A second round for formulas, with a larger decoder and formulas from old print.
2. Handwriting: more transcriptions by volunteers of the Library of Congress, without the three campaigns that
   olmOCR-bench took its pages from (Clara Barton, Theodore Roosevelt, Joseph Holt). X already has typed letters.
3. broad-l goes on with lines that it and PP-OCRv6 (Apache 2.0) read alike in books without a proofread text.
4. The page network at a finer resolution, for headers, footnotes and tiny print.

## How to run it

```bash
export NETRA_POD_URL=https://ID-8888.proxy.runpod.net NETRA_POD_TOKEN=PASSWORD    # or ~/.netra-pod
python train/gpu/pod.py setup         # this commit, Python and PyTorch
python train/gpu/pod.py start         # the jobs that need no upload begin
train/gpu/upload.sh                   # our lines; the trials begin when they are there
python train/gpu/pod.py status
python train/gpu/pod.py get /workspace/netra/data/runs/reader-l/reader.ntr runs/reader-l
```

Before that, somebody has to paste one line into a terminal of the machine, and again after each restart:

```bash
curl -fsSL https://raw.githubusercontent.com/shubhs650/netra-ocr/main/train/gpu/listen.py | python3 -
```

Our sessions reach the machine by plain HTTPS only, without SSH or WebSockets. That is enough for Jupyter to take
files but not commands. So `pod.py` leaves commands as files, and `listen.py` carries them out.

To change the plan while it runs, send a new file to `/workspace/netra/data/work/plan.toml`. All of this was tried
out with a Jupyter server on our own machine, not yet on a rented one.
