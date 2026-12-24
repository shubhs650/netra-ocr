# Data licences

Every font, text and image that training or tests use has a line here before it is used.
Non-commercial data, benchmark test pages, and anything from Indra or OCRia are not allowed.

| Source | Used for | Licence | Checked on |
| --- | --- | --- | --- |
| Random numbers from `tests/make_fixtures.py` | Layer tests | Ours, Apache 2.0 | 2026-12-24 |
| Google Fonts, 2,090 font files of 937 families, listed in `train/data_sources/fonts.tsv` | Text in made pages and lines | SIL OFL 1.1, Apache 2.0 or Ubuntu Font Licence 1.0; the list names it for each file | 2026-12-24 |
| Latin Modern and TeX Gyre fonts from CTAN, 38 files, in the same list | The same | GUST Font Licence | 2026-12-24 |
| Project Gutenberg, 150 books listed in `train/data_sources/books.tsv` | Words of made pages and lines | Public domain in the USA; its header, footer and name are removed | 2026-12-24 |
| Page scans of about 900 books printed until 1928, from the Internet Archive, listed in `train/data_sources/scans.tsv`, and of five more in `scans_technical.tsv` | Real lines for training, and our own tests on real scans (`real-test`, `train/read_scans.py`). The five are only for tests | Public domain in the USA, as faithful copies of pages that are. Items with a licence of their own, Google's scans and everything of the Biodiversity Heritage Library are left out | 2026-12-24 |
| 77 PDFs that `train/data_sources/pdfs.tsv` lists | Our own tests on real modern pages (`train/read_pdfs.py`), never training | PLOS articles: CC BY. Federal Register, Morbidity and Mortality Weekly Report, US Geological Survey reports: public domain, as works of the US government | 2026-12-24 |
| Project Gutenberg's texts of the same books | The true text of those lines | Public domain in the USA; no header, footer or name gets into a line | 2026-12-24 |
| 1,294 documents that were first published in 2026, listed with their links and licences in `train/data_sources/pdfs_2026.tsv`: papers from arXiv and the PubMed Central open data set, documents from govinfo.gov and the Federal Register, NASA reports, and publications of the UK government | Modern print with its exact text: lines for the reader, pages for the finder, and our own tests on them (`pdf-test`, `pdf-val`) | CC BY and CC0 papers only; public domain, as works of the US government; Open Government Licence 3.0. The list names the licence of each, and its link names the authors. Neither the documents nor their lines are in this repository | 2026-12-24 |
| US Code of Federal Regulations, titles 29 and 49, from govinfo.gov | The same | Public domain, as a work of the US government | 2026-12-24 |
| 480 articles of 2025 from PLOS journals, listed with their DOIs in `train/data_sources/articles.tsv` | Text for the language model only | CC BY 4.0, or CC0 for 16 of them; the list names it for each. The credit goes to the authors of each article at `https://doi.org/` and its DOI. We changed the text to plain lines and counted its strings | 2026-12-24 |
| 20 issues of the Federal Register of 2025, from govinfo.gov, whose dates are in `train/fetch_text.py` | Text for the language model only | Public domain, as a work of the US government | 2026-12-24 |
| Titles and abstracts of about 7,000 arXiv papers | The same | CC0, as all arXiv metadata | 2026-12-24 |
| Damage, layouts, tables and drawings made by `train/netra` | Made pages and lines | Ours, Apache 2.0 | 2026-12-24 |

`train/fetch_fonts.py` reads the licence in each font file and drops a font if it isn't one of
these. Neither the fonts nor the texts are in this repository.
