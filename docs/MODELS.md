# Models

What the three networks are, what they learn from, and how well they do.
[PIPELINE.md](PIPELINE.md) says what goes in and comes out of each, and
[DATA_LICENSES.md](../DATA_LICENSES.md) lists every font and text.

## Training them

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0   # with a GPU: pip install torch==2.16.0
pip install -r train/requirements.txt
train/run_all.sh full      # with a GPU; or `small` for 4 CPU cores and a night
```

The one command downloads the fonts and texts, makes the data, trains all three, measures them,
and puts them into `models/`. After a stop, the same command goes on where it was. Everything else
that it makes is in `../netra-data`, or where `NETRA_DATA` points.

| Step | Program |
| --- | --- |
| Fonts and texts | `train/fetch_fonts.py`, `train/fetch_text.py` |
| Lines for the reader | `train/make_lines.py` |
| Real lines for the reader | `train/fetch_scans.py`, `train/make_scan_lines.py` |
| Modern lines for the reader, and modern pages for the finder | `train/fetch_pdfs.py`, `train/make_pdf_lines.py`, `train/make_pdf_pages.py` |
| Made pages for the finder, or as images with their true lines | `train/make_pages.py` |
| Training | `train/train_reader.py`, `train/train_finder.py` |
| Errors on unseen fonts, next to Tesseract | `train/evaluate.py` |

## Made data

All of them start from pages and lines that `train/netra` prints:

- **Text** (`textgen.py`): 62% comes from books, regulations and science abstracts. The rest is made
  up: quantities, tolerances, tag numbers, part lists, dates, references, formulas, and characters
  in no order, so that rare signs are seen often enough.
- **Print** (`render.py`, `pagegen.py`): 1,896 font files, with kerning, ligatures, letter spacing,
  underlines, raised digits, table rules, neighboring lines, and typewriters with uneven letters.
- **Damage** (`damage.py`): lower resolution, blur, thick and thin ink, broken and touching letters,
  copies in black and white, stains, show-through, specks, streaks, JPEG, and pages that aren't flat.
  A quarter of the lines are clean.
- **Cut** (`page.py`): by the engine's own steps, with the mistakes that the finder makes.

## Real lines

About 3 in 100 English books of Project Gutenberg name the scan at the Internet Archive that they were
typed from. `train/fetch_scans.py` gets a few pages of 900 such books, printed until 1928.
`train/make_scan_lines.py` reads them with the engine's own steps, finds each page in the book's
proofread text, and gives each line the words that stand there. A line gets no text if it reads
too differently, has a footnote mark, or has capitals where the text doesn't. So page numbers and
running titles drop out. About 88 of 100 lines get one.

A tenth of these books are only for tests, as `real-test`. They are no benchmark, and nothing of the
Biodiversity Heritage Library is in them, because BHL's old print is one.

A small share are books in French, German, Latin, Italian, Spanish, Portuguese and Dutch, with their
tests in `real-test-languages`. Phase 0 is English, but the old-print target counts such pages.

`train/read_scans.py` reads whole pages of these books, and of five technical ones, with the engine.
It finds each line that was read in the book's text, and counts the errors.

## Modern print

A PDF that was typeset on a computer says which letter stands where. So `train/netra/pdftext.py` can
tell the exact text and box of nearly every printed line, with any layout that people publish.
`train/fetch_pdfs.py` gets 1,744 documents, from papers and laws to slides and posters, all under licences that allow any use, and all
first published in 2026, which is after the public benchmarks were made.

- **Lines:** `train/make_pdf_lines.py` prints pages at 130 to 300 dpi, cuts the lines out as the
  engine does, and damages two thirds of them. Some fonts name the wrong characters, so a line stays
  out if an earlier reader reads something else altogether. So does a font with many such lines.
- **Pages:** `train/make_pdf_pages.py` gives the finder whole pages, with their skew and damage.
  Pictures, turned text and formulas don't count in training. Neither do words in drawings that the
  PDF only has as curves: the earlier models look for those.

- **Alone:** people often have only a title, a cell of a table or a page number as an image. With
  `--short`, `make_lines.py` and `make_pdf_lines.py` make lines of a few characters, cut with the
  larger mistakes that the finder makes there. With `--blocks`, `make_pages.py` and `make_pdf_pages.py`
  give the finder small parts of pages, by the engine's own steps. With `--letters` too, those are
  single letters.

A tenth of the documents are only for tests, as `pdf-test`, `pdf-short-test` and `pdf-val`. They are no
benchmark. `train/read_blocks.py` reads single blocks of them, and counts errors by their length.

## Fonts and books for tests

Fonts whose family names start alike stay together, and 232 files of 89 families are never used in
training. The same goes for a tenth of the books. All results below are on those fonts and texts.

## Results

The weights in `models/`, in 8 bits, on 4 virtual cores of a 2.1 GHz Xeon, 2026-12-24. Errors are in
percent of the characters, with one form for all quotes, dashes and raised digits. Tesseract 5 with
its English model gets the same pixels and the same scoring, at 200 and at 300 dpi, and its better
result counts. The commands are at the top of `train/evaluate.py`.

| Unseen fonts and texts | Reader alone | With all steps | Tesseract |
| --- | --- | --- | --- |
| 2,000 clean lines, 8 to 12 points at 200 dpi | 1.52 | **1.05** | 4.37 |
| 8,000 such lines | | **0.96** | |
| 48,000 such lines | | **0.98** | |
| 2,000 damaged lines | 4.63 | **3.33** | 9.41 |
| 2,000 clean lines, 5.5 to 7.5 points | 1.94 | **1.41** | 5.11 |
| 2,000 clean lines in display fonts | 3.94 | **2.18** | 6.42 |
| 40 clean pages | | 1.15 | **1.11** |
| 40 damaged pages | | **0.49** | 1.94 |

The gate for clean print is under 1%. On the 2,000 lines that all earlier weights were measured on, 1.05%
misses it. On 48,000 lines, which include these, 0.98% meets it, but only just: 90% of random samples of
so many lines have between 0.95 and 1.02%, and each sixth of them has between 0.96 and 1.01%. The
weights of v0.1 have 0.98% on the first 8,000 with the same engine, where these have 0.96%. Of the 83 font families, half have less than 0.45% errors. One, the decorative Sankofa
Display, holds 18% of all errors on the 8,000 lines, and three more with odd letter shapes (Yuji Boku,
Yuji Mai, Wire One) another 35%. Most of the rest are in strings of random characters, where a
language model can't help.

On the lines of 5.5 to 7.5 points, a single line holds 0.05 points. Its 39 leader dots are read as
hyphens.

The pages change with the generator, so don't compare them with those in earlier versions of this table.
On the same pages, the last three finders above are within 0.02 points of each other. One of the clean pages holds
74% of our errors there, and the other 39 have 0.31%.

"All steps" are the careful reader and the language model. Without the careful reader, the four sets
of lines have 1.21, 3.89, 1.60 and 2.84% errors.

| 2,000 lines of a number or a short word | Weights of v0.1 | These |
| --- | --- | --- |
| From test PDFs | 6.00 | **4.55** |
| Made | 10.32 | **7.42** |

| Real print that training never sees | First weights | These |
| --- | --- | --- |
| 94 pages of old English books (`train/read_scans.py --page 1`) | 0.38 | **0.20** |
| 125 pages of modern PDFs (`train/read_pdfs.py --first 2`) | 0.65 | **0.44** |

| 1,400 to 2,000 real lines of tests, each reader alone | Reader | Careful reader |
| --- | --- | --- |
| Test PDFs of 2026 | 1.55 | 1.38 |
| Old English books | 0.27 | 0.24 |
| Old books in five other languages | 1.09 | 0.90 |

8 bits cost less than 0.01 points on 4,000 clean lines, where 0.1 is allowed.

**The finder** covers the middle half of each line. On real modern pages, what it finds and the truth
share 89.7% of the area that either has, where the first weights had 87.7%, and on made pages 88.3%
and 86.2%. 4,600 later steps were for small images that hold a number or a short word alone. Of
612 such images from test PDFs, with 1 to 8 characters, the engine read 90.8% right before and
93.3% after. It finds 97% of the lines of modern pages. Most of the rest are pieces of formulas.

**Columns, wide spaces and rules** came last. The average of two earlier runs, which was on main for an
hour, took the lines of two columns for one more often than the finder of v0.1, and old scans got
worse. The made pages had no narrow columns. Two more runs of 3,000 steps changed that:

- The first learned from 2,200 more pages: indexes, encyclopedia pages, two book pages in one image, and
  old print with up to 1.3 ems more space after a full stop. The last kind is needed. A first try without
  it, and with more weight on the space between columns, tore 35 lines on 262 old book pages at such
  spaces.
- But many of these indexes had rows of dashes, and there was no chart on any page. So that finder took
  the rules of charts and tables for text. The second run had 800 pages with charts, ruled tables and
  dashed rules, and hardly any rows of dashes.

All finders are measured with the same engine and readers. The rows without a bold number are about the
same for all.

| | v0.1 | Average | First run | Now |
| --- | --- | --- | --- | --- |
| 108 pairs of old book pages side by side, 0.4 letter heights apart: lines that cross, of about 5,900 | 102 | 169 | **91** | 92 |
| The same, 0.7 heights apart | 10 | 35 | **8** | 9 |
| Rules read as dashes on 462 pages of test PDFs | 13 | **9** | 165 | 39 |
| Lines torn on 784 old book pages that the average keeps whole | not measured | | 14 | 11 |
| Pairs of lines torn apart in the reading order, of 11,700 on modern pages | **278** | 298 | 285 | 297 |
| 612 small images read right, in percent | 95.1 | 95.9 | **96.6** | 96.2 |
| Errors on 95 old book pages, in percent | 0.198 | 0.202 | 0.205 | 0.206 |
| Errors on 125 modern pages | 0.428 | 0.435 | 0.441 | 0.442 |
| Errors on 240 made and damaged pages | 1.27 | 1.31 | 1.40 | 1.35 |

So it isn't best at everything. It still takes more rules for text than the earlier ones, which the
engine then leaves out. It tears "Fig." from the rest of the line on some pages of plates. And on two of the
240 damaged pages it takes more text for real that shines through from the back.

An earlier version of this page said that the first run misses less text on old scans, 1.24% and not
1.66%. That was wrong. The whole difference came from one page, where the count took lines for missing
that were read. Without it, the first three miss the same.

`gaps_closed_percent`, `lines_torn_percent` and `strays_per_page` in the checks of `train_finder.py` show
these three mistakes.

**The reader** is the design `tall` of `train/netra/models.py`, which keeps the height of the letters for
longer than `base`. Both cost the same. More steps no longer help it: from step 28,000 to 34,000 its
errors on made and real lines stayed the same. So fewer errors need a larger reader, or other data.

**Averages** do help. A run that starts from the last one, with another `--seed` and a high rate, ends
at another place that is about as good, and `train/average.py` takes the middle of both. On 1,500 lines
of each set, before the change to 8 bits:

| Reader alone | Second run | Third run | Their average |
| --- | --- | --- | --- |
| Clean made lines | 1.20 | 1.23 | **1.18** |
| Damaged made lines | 4.60 | 4.49 | **4.43** |
| Old English books | **0.26** | 0.27 | 0.27 |
| Test PDFs of 2026 | 1.46 | 1.42 | **1.41** |
| Made lines of a few characters | 8.75 | **8.71** | 8.73 |

The careful reader gains as much, and both are averages in `models/`. Learning from the careful
reader's scores, on the other hand, brought nothing: `DECISIONS.md` has the numbers.

A fourth run with more made lines didn't help any more. Its average with the third has 3% fewer
errors alone, but in the whole engine it has 0.99% on the 48,000 clean lines, where the one in use has
0.98%.

**The careful reader** is the design `large`, with twice the reader's multiply-adds. It learned from
the same lines for 30,000 steps, and its errors stayed the same from step 26,000. Two more runs of
12,000 and 10,000 steps, now also with lines of a number or a short word, are the two of the average.
With the run of 30,000 in it, too, those short lines got 3 to 6% more errors, and the others were no
better on the whole.
It reads only lines with a character below 0.9 in confidence: 29% of the clean made lines and 8% of
those from old books. The two readers make different mistakes, so choosing between their texts beats
either one. The hard ones it reads twice, which are 15 to 35% of what it reads
([PIPELINE.md](PIPELINE.md#from-scores-to-text)).
