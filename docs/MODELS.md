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
`train/fetch_pdfs.py` gets 1,294 documents, all under licences that allow any use, and all
first published in 2026, which is after the public benchmarks were made.

- **Lines:** `train/make_pdf_lines.py` prints pages at 130 to 300 dpi, cuts the lines out as the
  engine does, and damages two thirds of them. Some fonts name the wrong characters, so a line stays
  out if an earlier reader reads something else altogether. So does a font with many such lines.
- **Pages:** `train/make_pdf_pages.py` gives the finder whole pages, with their skew and damage.
  Pictures, turned text and formulas don't count in training. Neither do words in drawings that the
  PDF only has as curves: the earlier models look for those.

A tenth of the documents are only for tests, as `pdf-test` and `pdf-val`. They are no benchmark.

## Fonts and books for tests

Fonts whose family names start alike stay together, and 232 files of 89 families are never used in
training. The same goes for a tenth of the books. All results below are on those fonts and texts.

## Results

The weights in `models/`, in 8 bits, on 4 virtual cores of a 2.1 GHz Xeon, 2026-12-24. Errors are in
percent of the characters, with one form for all quotes, dashes and raised digits. Tesseract 5 with
its English model gets the same pixels and the same scoring, at 200 and at 300 dpi, and its better
result counts. The commands are at the top of `train/evaluate.py`.

| Unseen fonts and texts | Reader alone | With the language model | Tesseract |
| --- | --- | --- | --- |
| 2,000 clean lines, 8 to 12 points at 200 dpi | 1.55 | **1.29** | 4.37 |
| 2,000 damaged lines | 4.65 | **3.98** | 9.41 |
| 2,000 clean lines, 5.5 to 7.5 points | 1.89 | **1.50** | 5.11 |
| 2,000 clean lines in display fonts | 4.15 | **2.95** | 6.42 |
| 40 clean pages | | **1.43** | 1.90 |
| 40 damaged pages | | **3.04** | 7.78 |

The gate for clean print is under 1%, and 1.29% misses it. Of its 83 font families, half have less
than 0.55% errors. One, the decorative Sankofa Display, holds 24% of all errors, and three more with
odd letter shapes (Yuji Mai, Yuji Boku, Wire One) another 23%.

| Real print that training never sees | First weights | These |
| --- | --- | --- |
| 95 pages of old English books (`train/read_scans.py --page 1`) | 0.38 | **0.23** |
| 125 pages of modern PDFs (`train/read_pdfs.py --first 2`) | 0.76 | **0.61** |
| 4,000 lines of the test PDFs of 2026, reader alone | 2.60 | **1.60** |
| 4,000 lines of old English books, reader alone | 0.65 | **0.27** |
| 1,381 lines of old books in five other languages, reader alone | 2.70 | **1.28** |

8 bits cost nothing on the clean lines and 0.05 points on the damaged ones, where 0.1 is allowed.

**The finder** covers the middle half of each line. On real modern pages, what it finds and the truth
share 89.7% of the area that either has, where the first weights had 87.7%, and on made pages 87.9%
and 86.2%. It finds 97% of the lines of modern pages. Most of the rest are pieces of formulas.

**The reader** is the design `tall` of `train/netra/models.py`, which keeps the height of the letters for
longer than `base`. Both cost the same. More steps no longer help it: from step 28,000 to 34,000 its
errors on made and real lines stayed the same. So fewer errors need a larger reader, or other data.
