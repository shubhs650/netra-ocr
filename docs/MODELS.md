# Models

What the two models are, what they learn from, and how well they do.
[PIPELINE.md](PIPELINE.md) says what goes in and comes out of each, and
[DATA_LICENSES.md](../DATA_LICENSES.md) lists every font and text.

## Training them

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0   # with a GPU: pip install torch==2.16.0
pip install -r train/requirements.txt
train/run_all.sh full      # with a GPU; or `small` for 4 CPU cores and a night
```

The one command downloads the fonts and texts, makes the data, trains both models, measures them,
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

Both models start from pages and lines that `train/netra` prints:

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
training. The same goes for a tenth of the books. `train/evaluate.py` measures on those fonts and texts.
