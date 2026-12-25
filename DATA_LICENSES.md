# Data licences

Every font, text and image that training or tests use has a line here before it is used.
Non-commercial data, benchmark test pages, and anything from Indra or OCRia are not allowed.

| Source | Used for | Licence | Checked on |
| --- | --- | --- | --- |
| Random numbers from `tests/make_fixtures.py` | Layer tests | Ours, Apache 2.0 | 2026-12-24 |
| Small pictures drawn by `tests/make_jpegs.py` | Tests of the JPEG decoder | Ours, Apache 2.0 | 2026-12-24 |
| Google Fonts, 2,090 font files of 937 families, listed in `train/data_sources/fonts.tsv` | Text in made pages and lines | SIL OFL 1.1, Apache 2.0 or Ubuntu Font Licence 1.0; the list names it for each file | 2026-12-24 |
| Latin Modern and TeX Gyre fonts from CTAN, 38 files, in the same list | The same | GUST Font Licence | 2026-12-24 |
| Project Gutenberg, 150 books listed in `train/data_sources/books.tsv` | Words of made pages and lines | Public domain in the USA; its header, footer and name are removed | 2026-12-24 |
| Page scans of about 900 books printed until 1928, from the Internet Archive, listed in `train/data_sources/scans.tsv`, and of five more in `scans_technical.tsv` | Real lines for training, and our own tests on real scans (`real-test`, `train/read_scans.py`, and `train/read_columns.py` with the pages of `index_pages.tsv` and others). The rule for running heads (`train/fit_heads.py`) is fitted to four pages of each test book. The five are only for tests | Public domain in the USA, as faithful copies of pages that are. Items with a licence of their own, Google's scans and everything of the Biodiversity Heritage Library are left out | 2026-12-24 |
| 77 PDFs that `train/data_sources/pdfs.tsv` lists | Our own tests on real modern pages (`train/read_pdfs.py`), never training | PLOS articles: CC BY. Federal Register, Morbidity and Mortality Weekly Report, US Geological Survey reports: public domain, as works of the US government | 2026-12-24 |
| Page scans of 73 books in other languages, printed from 1695 to 1923, listed in `train/data_sources/scans_languages.tsv` | Real lines for training and tests (`real-test-languages`) | The same as the scans above, with the same left out | 2026-12-24 |
| Project Gutenberg, 90 books in other languages listed in `train/data_sources/books_languages.tsv` | Words of made lines | Public domain in the USA; its header, footer and name are removed | 2026-12-24 |
| Project Gutenberg's texts of the same books | The true text of those lines | Public domain in the USA; no header, footer or name gets into a line | 2026-12-24 |
| 1,744 documents that were first published in 2026, listed with their links and licences in `train/data_sources/pdfs_2026.tsv`: papers from arXiv and the PubMed Central open data set, documents from govinfo.gov and the Federal Register, NASA reports, publications of the UK government, and slides, posters and lessons from Zenodo | Modern print with its exact text: lines for the reader, pages for the finder, the rule for running heads (`train/fit_heads.py`), and our own tests on them (`pdf-test`, `pdf-val`) | CC BY and CC0 papers only; public domain, as works of the US government; Open Government Licence 3.0. The list names the licence of each, and its link names the authors. Neither the documents nor their lines are in this repository | 2026-12-24 |
| The same documents: the texts in XML of 515 papers from PubMed Central, and the tags in tagged PDFs | What each line is, for headings, paragraphs, lists and tables (`train/train_structure.py`) | The same as the documents | 2026-12-24 |
| 2,800 documents that `train/make_documents.py` prints, with the texts of the same 515 papers, words from the lists above, and Google Fonts | The same, for layouts that these PDFs don't have | The papers' licences, and ours for the layouts. None of the documents is in this repository | 2026-12-24 |
| Eight pages of five papers from PubMed Central, as lines, words and places in `tests/fixtures/structure.z`: [10.1186/s12245-026-01123-2](https://doi.org/10.1186/s12245-026-01123-2), [10.1038/s41597-025-06523-2](https://doi.org/10.1038/s41597-025-06523-2), [10.1039/d5sc05880e](https://doi.org/10.1039/d5sc05880e), [10.3390/ani16040670](https://doi.org/10.3390/ani16040670) and [10.3389/fpsyg.2026.1767661](https://doi.org/10.3389/fpsyg.2026.1767661). The last one is in our own layout | Test that the engine finds the same structure as the training code | CC BY 4.0, and CC BY 3.0 for the third one. The credit goes to the authors of each paper at its link. Our engine read the text from the pages, so it may have mistakes | 2026-12-24 |
| US Code of Federal Regulations, titles 29 and 49, from govinfo.gov | The same | Public domain, as a work of the US government | 2026-12-24 |
| Documents in 25 languages that were first published in 2026, listed with their links and licences in `train/data_sources/pdfs_languages.tsv`: acts, judgments, reports and leaflets from the Publications Office of the EU, product information from the European Medicines Agency, papers from the PubMed Central open data set, and papers, slides and lessons from Zenodo | Modern print in these languages with its exact text (`latin-pdf`, `latin-pdf-test`), words of made lines, and our own tests (`train/read_languages.py`) | EU acts and judgments: free reuse under Decision 2011/833/EU. EU publications: CC BY 4.0, and only those whose own text says so. European Medicines Agency: free reuse if the source is named. Papers and Zenodo: CC BY and CC0 only. The list names the licence of each, and its link names the authors. Neither the documents nor their lines are in this repository | 2026-12-25 |
| Texts of EU acts and judgments, from the same Publications Office | Words of made lines, the language model and the table of languages | Free reuse under Decision 2011/833/EU, © European Union | 2026-12-25 |
| Project Gutenberg, 567 books in 20 languages listed in `train/data_sources/books_latin.tsv` | The same | Public domain in the USA; its header, footer and name are removed | 2026-12-25 |
| Sentences from [Tatoeba](https://tatoeba.org) in 25 languages | The same | CC BY 2.0 France. The credit goes to the contributors of Tatoeba. We changed the sentences to plain lines and counted their strings | 2026-12-25 |
| Google Fonts with Devanagari, 233 files of 60 families, listed in `train/data_sources/fonts_hindi.tsv` | Text in made lines of Hindi | SIL OFL 1.1 | 2026-12-25 |
| 133 books in Hindi printed until 1930, listed in `train/data_sources/books_hindi.tsv`, as proofread at [Hindi Wikisource](https://hi.wikisource.org) | Words of made lines and the language model of Hindi | The books are in the public domain in the USA. The credit for the transcripts goes to the contributors of Wikisource, who share them under CC BY-SA 4.0. We changed them to plain lines and counted their strings, and none of the text is in this repository | 2026-12-25 |
| 12,900 sentences in Hindi from Tatoeba | The same | CC BY 2.0 France, as above | 2026-12-25 |
| 480 documents in Hindi from Zenodo that were first published in 2026, listed with their links in `train/data_sources/pdfs_hindi.tsv` | Modern print in Hindi with its exact text (`hindi-pdf`, `hindi-pdf-test`), words of made lines, and our own tests (`train/read_hindi.py`) | CC BY 4.0. The credit goes to the authors of each at its link. Neither the documents nor their lines are in this repository | 2026-12-25 |
| 480 articles of 2026 from PLOS journals, listed with their DOIs in `train/data_sources/articles.tsv` | Text for the language model and for made lines | CC BY 4.0, or CC0 for 28 of them; the list names it for each. The credit goes to the authors of each article at `https://doi.org/` and its DOI. We changed the text to plain lines and counted its strings | 2026-12-24 |
| 22 issues of the Federal Register of 2026, from govinfo.gov, whose dates are in `train/fetch_text.py` | Text for the language model only | Public domain, as a work of the US government | 2026-12-24 |
| Titles and abstracts of about 7,000 arXiv papers | The same | CC0, as all arXiv metadata | 2026-12-24 |
| Damage, layouts, tables and drawings made by `train/netra` | Made pages and lines | Ours, Apache 2.0 | 2026-12-24 |

`train/fetch_fonts.py` reads the licence in each font file and drops a font if it isn't one of
these. Neither the fonts nor the texts are in this repository.

## Only for the benchmark

`benchmark/` downloads these to a folder outside the repository. None of it may reach training.

| Source | Used for | Licence | Checked on |
| --- | --- | --- | --- |
| [OmniDocBench](https://huggingface.co/datasets/opendatalab/OmniDocBench), 473 pages with English text | Scoring only | Research use only: we publish scores, and never its pages or text | 2026-12-24 |
| [BHL ground truth](https://huggingface.co/datasets/finebooks/bhl-impact-gt), 433 pages of six books, with images from the Biodiversity Heritage Library | Scoring only | CC BY 3.0 | 2026-12-24 |
| [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench), 657 pages | Scoring and the speed test | ODC-BY 1.0 | 2026-12-24 |
| Weights and output of Indra, OCRia, PP-OCRv6 and Tesseract | Running rivals for comparison | Theirs; not in this repository | 2026-12-24 |
