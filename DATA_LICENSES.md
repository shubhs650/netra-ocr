# Data licences

Every font, text and image that training or tests use has a line here before it is used.
Non-commercial data, benchmark test pages, and anything from Indra or OCRia are not allowed.

| Source | Used for | Licence | Checked on |
| --- | --- | --- | --- |
| Random numbers from `tests/make_fixtures.py` | Layer tests | Ours, Apache 2.0 | 2026-12-24 |
| Google Fonts, 2,090 font files of 937 families, listed in `train/data_sources/fonts.tsv` | Text in made pages and lines | SIL OFL 1.1, Apache 2.0 or Ubuntu Font Licence 1.0; the list names it for each file | 2026-12-24 |
| Latin Modern and TeX Gyre fonts from CTAN, 38 files, in the same list | The same | GUST Font Licence | 2026-12-24 |
| Project Gutenberg, 150 books listed in `train/data_sources/books.tsv` | Words of made pages and lines | Public domain in the USA; its header, footer and name are removed | 2026-12-24 |
| US Code of Federal Regulations, titles 29 and 49, from govinfo.gov | The same | Public domain, as a work of the US government | 2026-12-24 |
| Titles and abstracts of about 7,000 arXiv papers | The same | CC0, as all arXiv metadata | 2026-12-24 |
| Damage, layouts, tables and drawings made by `train/netra` | Made pages and lines | Ours, Apache 2.0 | 2026-12-24 |

`train/fetch_fonts.py` reads the licence in each font file and drops a font if it isn't one of
these. Neither the fonts nor the texts are in this repository.
