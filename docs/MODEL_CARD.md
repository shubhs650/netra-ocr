# Model card

Netra OCR's models read printed English and 26 other languages in Latin letters from page images. They are trained from scratch by the
programs in `train/`, and their weights are Apache 2.0, like the code.

| File in `models/` | What it does | Parameters | Size | Multiply-adds |
| --- | --- | ---: | ---: | --- |
| `finder.ntr` | Finds the lines on a page, at 100 dpi | 57,000 | 0.10 MB | 0.69 G a page |
| `reader.ntr` | Reads each line, 32 pixels high | 441,000 | 0.52 MB | 84 M for a line of 1,024 pixels |
| `careful.ntr` | Reads lines again that have a doubtful character | 587,000 | 0.69 MB | 174 M for such a line |
| `language.nlm` | Helps to choose between texts for doubtful lines | 300,000 strings | 1.15 MB | |
| `structure.ntr` | Finds headings, paragraphs, lists and tables | 1,480 decision trees | 0.43 MB | |
| `latin/languages.nli` | Tells which language a text is in | 8,192 rows for 27 languages | 0.22 MB | |
| `latin/reader.ntr` | Reads lines in other languages than English | 451,000 | 0.53 MB | 87 M for a line of 1,024 pixels |
| `latin/language.nlm` | Helps with doubtful lines in these languages | 1,370,000 strings | 4.63 MB | |

The engine only loads the folder `latin` once a page needs it. The finder and the readers are networks of convolutions only, with 8-bit weights in most layers.
[MODELS.md](https://github.com/shubhs650/netra-ocr/blob/main/docs/MODELS.md) describes how they are
trained, [PIPELINE.md](https://github.com/shubhs650/netra-ocr/blob/main/docs/PIPELINE.md) how the engine uses
them, and [LANGUAGE.md](https://github.com/shubhs650/netra-ocr/blob/main/docs/LANGUAGE.md) the language model.

## Meant for

Printed English in PDFs and scans: books, reports, papers, forms, tables, typewritten pages, and
labels in drawings. The readers know 274 characters: Latin letters with accents, digits, punctuation,
units, Greek letters, and technical signs such as ° ± µ Ø.

The readers in `latin` know 354 characters, for German, French, Spanish, Portuguese, Italian, Dutch,
Polish, Czech, Slovak, Hungarian, Romanian, Croatian, Slovenian, Swedish, Danish, Norwegian, Icelandic,
Finnish, Estonian, Latvian, Lithuanian, Turkish, Irish, Maltese and Catalan, and for Latin in old books.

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
| Lines in other languages | 459,000 made, 195,000 of modern print | Made by the same generator, with the letters, quotes, dates and numbers of each language, and cut out of 1,032 PDFs of 2026: EU documents, papers, and what people put on Zenodo. The words come from these, from leaflets of the European Medicines Agency, from 567 public-domain books, EU acts and the sentences of Tatoeba |
| Pages for the line finder | 9,500 made, 4,929 real | Made by our generator, or from the same PDFs |
| Documents for the structure | 3,549 | 749 of the same PDFs, where the paper's text in XML or the PDF's own tags say what is a heading, a paragraph, a list or a table, and 2,800 that `train/make_documents.py` prints with the papers' text in other layouts, such as reports, laws, pages with three columns and tables with dots between labels and numbers |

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
| 40 clean made pages | 1.15 | 1.11 |
| 40 damaged made pages | 0.49 | 1.94 |
| 94 pages of old English books | 0.20 | not measured |
| 125 pages of modern PDFs | 0.44 | not measured |

Our goal for the clean lines was less than 1%, and these weights are right at it. The made lines and
pages use many decorative fonts and strings of random characters, which makes them harder than
usual print. A single page holds 74% of the errors of the 40 clean pages.

[BENCHMARK.md](BENCHMARK.md) compares Netra with seven other engines on public pages: 0.040 edit
distance on modern print (OmniDocBench) and 3.7% wrong characters on old print (BHL). The weights of v0.1
had 0.045 and 3.5%.

Structure, on documents that training never saw. A unit counts if it has exactly its lines and its kind,
so one line too many makes it wrong. "Papers" are 550 pages with their text in XML. "Made" are 868 pages
that we printed in layouts that papers don't have, such as reports, notices, letters and laws, nearly
half of them with scan damage. Lines whose true kind isn't known are left out.

| | Papers | Made |
| --- | ---: | ---: |
| Lines whose kind is right | 95.9% | 97.1% |
| Whole headings found, and right among those found | 92%, 87% | 93%, 93% |
| Whole paragraphs, likewise | 78%, 75% | 86%, 80% |
| Whole list items, likewise | 86%, 85% | 78%, 84% |
| Whole tables, likewise | 70%, 63% | 82%, 70% |

A third of the made pages have tables with dots between label and number, as the Federal Register prints
them. Before the trees learned from such pages, these mostly came out line by line, in pieces or as
pictures. A table still comes out in two pieces at times, or with its caption or
a note inside, and lists of authors are sometimes taken for tables. The next results are about the cells
alone, so there the table reader is given the lines of each true table.

| | Papers | Made |
| --- | ---: | ---: |
| Tables | 66 | 274 |
| Pairs of cells beside or below each other | F 0.942 | F 0.976 |
| Tables without any mistake in their rows, columns and wide cells | 55% | 84% |

In tagged PDFs from governments and arXiv, 69 to 78% of the lines have the kind that the tags say, but
these tags are often wrong.

## Known limits

- In tables without lines, a cell over several rows comes out as several cells. Of the tables in papers,
  45% have a mistake somewhere in their rows, columns or wide cells.
- Lines with only a number, a letter or a short word have more errors than whole lines: about 6% of
  their characters on our test PDFs, for each reader alone.
- The long s (ſ) of print before 1800 isn't among the characters that the readers know.
- A chart whose labels run in two directions can be read in the wrong one.
- A page is read at one size, so a huge title on a page of small text may be missed. Pages that are
  all in large print are read well: below 1% errors with capitals up to 1.8 inches high, on made pages
  in 48 fonts.
