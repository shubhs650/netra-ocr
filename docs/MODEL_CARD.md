# Model card

Netra OCR's models read printed English, Hindi, Marathi, and 26 other languages in Latin letters from page images.
They are trained from scratch by the programs in `train/`, and their weights are Apache 2.0, like the code.

| File in `models/` | What it does | Parameters | Size | Multiply-adds |
| --- | --- | ---: | ---: | --- |
| `finder.ntr` | Finds the lines on a page, at 100 dpi | 57,000 | 0.10 MB | 0.69 G a page |
| `reader.ntr` | Reads each line, 32 pixels high | 441,000 | 0.52 MB | 84 M for a line of 1,024 pixels |
| `careful.ntr` | Reads lines again that have a doubtful character | 587,000 | 0.69 MB | 174 M for such a line |
| `language.nlm` | Helps to choose between texts for doubtful lines | 300,000 strings | 1.15 MB | |
| `structure.ntr` | Finds headings, paragraphs, lists and tables | 1,480 decision trees | 0.43 MB | |
| `latin/languages.nli` | Tells which language a text is in | 8,192 rows for 27 languages | 0.22 MB | |
| `latin/reader.ntr` | Reads lines in other languages than English | 451,000 | 0.53 MB | 87 M for a line of 1,024 pixels |
| `latin/careful.ntr` | Reads their lines again that have a doubtful character | 600,000 | 0.70 MB | 177 M for such a line |
| `latin/language.nlm` | Helps with doubtful lines in these languages | 1,370,000 strings | 4.63 MB | |
| `devanagari/reader.ntr` | Reads lines in Hindi and Marathi | 510,000 | 0.59 MB | 101 M for a line of 1,024 pixels |
| `devanagari/careful.ntr` | Reads their lines again that have a doubtful character | 673,000 | 0.78 MB | 196 M for such a line |
| `devanagari/language.nlm` | Helps with doubtful lines in both | 637,000 strings | 2.22 MB | |

The engine only loads the folders `latin` and `devanagari` once a page needs them. The finder and the readers are networks of convolutions only, with 8-bit weights in most layers.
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

The reader in `devanagari` knows the letters of Hindi and Marathi in modern and old print, digits of both
kinds, and English words between them. It gives the shapes in the order of print, and the engine turns these into text.
Other languages in Devanagari, such as Nepali, have letters or conjuncts that it never saw, and nobody has
tested them.

## Not meant for

- Handwriting, and scripts other than Latin and Devanagari.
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
| Lines in Hindi | 262,000 made, 33,000 of modern print, 47,000 of old print | Made by the same generator in 233 open-licence font files, cut out of 435 papers of 2026 from Zenodo, and out of scans of 51 books printed until 1930, with Wikisource's proofread text. The words come from these, from 133 such books and from Tatoeba |
| Lines in Marathi | 82,000 made, 25,000 of modern print, 16,000 of old print | Made likewise, and cut out of 176 papers of 2026 from Zenodo, whose text comes from the numbers of their glyphs where the names are wrong, and out of scans of 5 books printed until 1930. The words come from these, from 86 such books and from Tatoeba |
| Pages for the line finder | 9,500 made, 4,929 real | Made by our generator, or from the same PDFs |
| Documents for the structure | 3,549 | 749 of the same PDFs, where the paper's text in XML or the PDF's own tags say what is a heading, a paragraph, a list or a table, and 2,800 that `train/make_documents.py` prints with the papers' text in other layouts, such as reports, laws, pages with three columns and tables with dots between labels and numbers |

Every source is in [DATA_LICENSES.md](../DATA_LICENSES.md). A tenth of the books, PDFs and fonts is only for
tests. No page of a public benchmark was used for training, and nothing was learned from another OCR
engine's output. Benchmark scores did steer some work between versions: running heads are left out and
split words joined because of the kinds of mistakes they showed, and a line finder that did worse on
scans was replaced. What came of that was trained and tested on other documents.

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
distance on modern print (OmniDocBench) and 3.3% wrong characters on old print (BHL). The weights of v0.1
had 0.045 and 3.5%.

Other languages, on 453 pages of 138 documents of 2026 that training never saw, half of them damaged
like prints that were scanned. Tesseract 5.3.4 got the same pixels and was told each page's language.
Netra found out itself, rightly on all pages but one. Clean pages have 0.53% errors (Tesseract 1.89%)
and damaged ones 1.31% (5.04%). Not in the table is a damaged French page on which both had more than a
fifth wrong until the careful reader came. Netra now has 20% there, and Tesseract 22%.

| | Pages | Netra | Tesseract | | Pages | Netra | Tesseract |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Catalan | 7 | 2.65 | 4.57 | Latvian | 1 | 0.22 | 3.90 |
| Croatian | 29 | 1.79 | 2.36 | Lithuanian | 15 | 0.22 | 7.47 |
| Czech | 8 | 0.25 | 2.06 | Maltese | 10 | 1.38 | 9.32 |
| Danish | 33 | 1.09 | 2.44 | Norwegian | 15 | 1.09 | 7.40 |
| Dutch | 22 | 0.29 | 1.08 | Polish | 14 | 0.19 | 1.24 |
| Estonian | 17 | 0.21 | 1.13 | Portuguese | 17 | 2.71 | 7.18 |
| Finnish | 23 | 0.66 | 4.26 | Romanian | 31 | 0.94 | 4.84 |
| French | 20 | 0.47 | 1.16 | Slovak | 12 | 1.36 | 2.68 |
| German | 34 | 0.97 | 3.47 | Slovenian | 20 | 0.05 | 1.31 |
| Hungarian | 23 | 0.10 | 0.75 | Spanish | 30 | 1.22 | 3.54 |
| Icelandic | 8 | 1.14 | 4.54 | Swedish | 26 | 1.02 | 5.30 |
| Irish | 7 | 0.37 | 6.20 | Turkish | 5 | 0.58 | 1.34 |
| Italian | 26 | 1.14 | 2.70 | All | 453 | 0.91 | 3.44 |

With few pages, one bad page decides: a page whose back shines through holds most of the Croatian
errors, and another one half of the Italian ones.

On the benchmark's 433 pages of old print, these models lower the errors from 3.7% to 3.3%: French from
3.4 to 2.7%, and English from 3.8 to 3.7%, since such books have names and quotes in other languages.
German stays at 2.5%, and the 12 pages in Latin at 11.5 to 11.6%. On modern English nothing changes.

Hindi and Marathi, on documents that training never saw. The modern ones are papers, and every other page
is damaged like a print that was scanned. The old books were printed from 1933 to 1956 in Hindi, and in
1895 and 1902 in Marathi. Tesseract 5.3.4 got the same pixels, with its model for the language alone.
Only on the papers in Marathi it did better with the one for English too, so that is the number here.

| | Pages | Netra | Tesseract |
| --- | ---: | ---: | ---: |
| Hindi, 19 modern papers | 68 | 0.75 | 3.76 |
| Hindi, scans of 7 old books | 109 | 2.20 | 7.97 |
| Marathi, 26 modern papers | 99 | 0.44 | 2.35 |
| Marathi, scans of 2 old books | 75 | 3.94 | 7.33 |

Clean pages of the papers have 0.50% errors in Hindi (Tesseract 1.95%) and 0.26% in Marathi (1.51%), and
damaged ones 1.01% (5.66%) and 0.62% (3.25%). In 7 of 40 lines with errors in the Hindi papers that we
looked at, the file was wrong and Netra was right. In the old books, the dots over and under letters are
what goes wrong most often. 17 more pages of the books were left out, since the proofread text belongs to
another print or no engine can read them. Two books are few, so other old print in Marathi can do better or
worse. The engine named the right language on all of these pages but 4, which have little text in Hindi or Marathi.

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
