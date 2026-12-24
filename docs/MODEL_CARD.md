# Model card

Netra OCR's models read printed English from page images. They are trained from scratch by the
programs in `train/`, and their weights are Apache 2.0, like the code.

| File in `models/` | What it does | Parameters | Size | Multiply-adds |
| --- | --- | ---: | ---: | --- |
| `finder.ntr` | Finds the lines on a page, at 100 dpi | 57,000 | 0.10 MB | 0.69 G a page |
| `reader.ntr` | Reads each line, 32 pixels high | 441,000 | 0.52 MB | 84 M for a line of 1,024 pixels |
| `careful.ntr` | Reads lines again that have a doubtful character | 587,000 | 0.69 MB | 174 M for such a line |
| `language.nlm` | Helps to choose between texts for doubtful lines | 300,000 strings | 1.15 MB | |
| `structure.ntr` | Finds headings, paragraphs, lists and tables | 1,480 decision trees | 0.43 MB | |

The first three are networks of convolutions only, with 8-bit weights in most layers.
[MODELS.md](https://github.com/shubhs650/netra-ocr/blob/main/docs/MODELS.md) describes how they are
trained, [PIPELINE.md](https://github.com/shubhs650/netra-ocr/blob/main/docs/PIPELINE.md) how the engine uses
them, and [LANGUAGE.md](https://github.com/shubhs650/netra-ocr/blob/main/docs/LANGUAGE.md) the language model.

## Meant for

Printed English in PDFs and scans: books, reports, papers, forms, tables, typewritten pages, and
labels in drawings. The readers know 274 characters: Latin letters with accents, digits, punctuation,
units, Greek letters, and technical signs such as ° ± µ Ø.

## Not meant for

- Handwriting, and scripts other than Latin.
- The structure of formulas. Their characters come out as lines of text.
- Text that nobody checks where a mistake can do harm, such as doses, amounts of money, or decisions
  about people. A wrong digit sometimes looks as sure as a right one. JSON and hOCR give each word's
  confidence, and words with a low one deserve a look.

## Training data

| Kind | How much | Source |
| --- | --- | --- |
| Made lines | 942,000 | Printed by our generator in 1,896 open-licence font files, three quarters of them with scan damage. Their words come from public-domain books, US regulations and science abstracts, or are made up |
| Real lines of old print | 160,000 | Internet Archive scans of 900 English books printed until 1928, and of 73 books in seven other languages, with Project Gutenberg's proofread text |
| Lines of modern print | 147,000 | 1,294 PDFs first published in 2026 under open licences, drawn and damaged by our programs. Their text comes from the PDF itself |
| Pages for the line finder | 8,200 made, 4,929 real | Made by our generator, or from the same PDFs |
| Documents for the structure | 2,749 | 749 of the same PDFs, where the paper's text in XML or the PDF's own tags say what is a heading, a paragraph, a list or a table, and 2,000 that `train/make_documents.py` prints with the papers' text in other layouts, such as reports, laws and pages with three columns |

Every source is in [DATA_LICENSES.md](../DATA_LICENSES.md). A tenth of the books, PDFs and fonts is only for
tests. No page of a public benchmark was used for training, nor for choosing between models or
settings, and nothing was learned from another OCR engine's output.

## Results

Errors in percent of the characters, on fonts, books and documents that training never saw.
Tesseract 5 got the same pixels.

| | Netra | Tesseract |
| --- | ---: | ---: |
| 2,000 clean made lines, 8 to 12 points at 200 dpi | 1.05 | 4.37 |
| 48,000 such lines | 0.98 | not measured |
| 2,000 damaged made lines | 3.33 | 9.41 |
| 2,000 clean made lines, 5.5 to 7.5 points | 1.41 | 5.11 |
| 40 clean made pages | 1.04 | 1.08 |
| 40 damaged made pages | 1.27 | 1.84 |
| 94 pages of old English books | 0.20 | not measured |
| 125 pages of modern PDFs | 0.44 | not measured |

Our goal for the clean lines was less than 1%, and these weights are right at it. The made lines and
pages use many decorative fonts and strings of random characters, which makes them harder than
usual print. A single page holds 70% of the errors of the 40 clean pages.

[BENCHMARK.md](BENCHMARK.md) compares Netra with seven other engines on public pages. The weights of v0.1
have 0.045 edit distance on modern print (OmniDocBench) and 3.5% wrong characters on old print (BHL).
Later ones had 0.041 and 4.2%, because their line finder joined columns on scans. The line finder that is
here now was trained against that, and hasn't been measured there yet.

Structure, on documents that training never saw. A unit counts if it has exactly its lines and its kind,
so one line too many makes it wrong. "Papers" are 550 pages with their text in XML. "Made" are 606 pages
that we printed in layouts that papers don't have, such as reports, notices, letters and laws, nearly
half of them with scan damage. Lines whose true kind isn't known are left out.

| | Papers | Made |
| --- | ---: | ---: |
| Lines whose kind is right | 95.9% | 96.8% |
| Whole headings found, and right among those found | 92%, 87% | 94%, 94% |
| Whole paragraphs, likewise | 78%, 74% | 85%, 88% |
| Whole list items, likewise | 88%, 86% | 80%, 82% |
| Whole tables, likewise | 68%, 46% | 82%, 73% |

A table still comes out in two pieces at times, or with its caption or a note inside, and lists of
authors are sometimes taken for tables. The next results are about
the cells alone, so there the table reader is given the lines of each true table.

| | Papers | Made |
| --- | ---: | ---: |
| Tables | 65 | 165 |
| Pairs of cells beside or below each other | F 0.934 | F 0.982 |
| Tables without any mistake in their rows, columns and wide cells | 55% | 87% |

In tagged PDFs from governments and arXiv, 67 to 77% of the lines have the kind that the tags say, but
these tags are often wrong.

## Known limits

- In tables without lines, a cell over several rows comes out as several cells. Of the tables in papers,
  45% have a mistake somewhere in their rows, columns or wide cells. The most common one is that two
  rows of numbers become one where the text beside them has two lines.
- Lines with only a number, a letter or a short word have more errors than whole lines: about 6% of
  their characters on our test PDFs, for each reader alone.
- The long s (ſ) of print before 1800 isn't among the characters that the readers know.
- A chart whose labels run in two directions can be read in the wrong one.
- A page is read at one size, so a huge title on a page of small text may be missed. Pages that are
  all in large print are read well: below 1% errors with capitals up to 1.8 inches high, on made pages
  in 48 fonts. v0.1 still misreads capitals over 0.6 inches.
