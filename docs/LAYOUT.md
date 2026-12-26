# Regions and tables

Two networks look at a page after its lines are read. The **page network** finds the regions: paragraphs, headings,
tables, pictures and so on. The **table network** gets each table that it found, and finds rows, columns, merged
cells and the rows that are heads.

They are used if `regions.ntr` and `grid.ntr` lie in the folder of the models. Without the first, the decision
trees of `structure.ntr` do this work, as in all versions up to 0.6. Without the second, the trees find the cells
of a table. **Neither has been trained yet**: that needs a GPU, and [GPU_PLAN.md](GPU_PLAN.md) has the plan. What is
here is the data, the training, and the engine's part, tried out with random weights.

| | Python | Engine |
| --- | --- | --- |
| Networks | `train/netra/layoutnets.py` | any network runs on `src/net.rs` |
| From maps to regions | `train/netra/regions.py` | `src/regions.rs` |
| From maps to rows and columns | `train/netra/grids.py` | `src/grid.rs` |
| From both to the parts of a page | `train/netra/sight.py` | `src/sight.rs` |
| Data | `train/make_layout_pages.py`, `make_grids.py`, `make_paper_regions.py` | |
| Training | `train/train_layout.py`, `train/train_grid.py` | |

`tests/sight.rs` compares the two on random maps, and on a page and its networks from start to end.

## The page network

**In:** the page's ink at 100 dpi, as the line finder gets it, but upright and straight, and without its empty
margins. A page over 1.25 million pixels gets smaller. Sides are multiples of 32.

**Out:** 19 maps with a cell for each 8 x 8 pixels.

| Maps | What |
| --- | --- |
| 0 to 11 | A score for each kind: text, title, heading, item, caption, note, table, contents, formula, picture, header, footer |
| 12 to 15 | How far the region's left, top, right and bottom are from the cell's middle, as roots of numbers of cells |
| 16 | How well these four fit |
| 17, 18 | Whether the left and the right half of the cell are part of a formula inside a line |

**Decoding:** each cell votes for a box, with the root of its score times its fit. The surest box takes all votes of
its kind that overlap it by 60%, and so on. Then a region that lies in a surer table or picture goes, and of two in
the same place the surer one stays.

**Then** each line goes to the region that has most of it, and each region is a part of the page. Lines without a
region stay as they were. Headers and footers don't come into the text. The formulas inside lines are for the
formula network.

## The table network

**In:** the table with some of the page around it, scaled so that its lines are 12 pixels high, up to 1.6 million
pixels. In training they are 8.5 to 15 pixels high.

**Out:** 10 maps with a cell for each 4 x 4 pixels. Bands lie between two rows or two columns, where nothing is
printed. Of each two maps, one is for the first half of the 4 pixels and one for the second.

| Maps | What |
| --- | --- |
| 0, 1 | Bands between rows, through the whole table |
| 2, 3 | Bands between columns |
| 4, 5 | Borders between rows: the same bands, but they stop where a merged cell reaches over them |
| 6, 7 | Borders between columns |
| 8 | Inside of the table |
| 9 | Rows that are heads |

**Decoding:** the mean of a band's map along the table tells whether a band is there, so a single weak place does no
harm. Then each piece of each band, between two bands of the other kind, is a border or not. Where borders are
missing, the cells are one, and grow until they are a rectangle. The words of the lines go into the cells by their
middles.

Both networks have layers that give each pixel the mean of its whole row and its whole column (`MEAN_ACROSS` and
`MEAN_DOWN` in [WEIGHTS_FORMAT.md](WEIGHTS_FORMAT.md)). For a table, what matters is whether anything in the whole row
stands in the way.

## Sizes

With 8-bit weights, on one core of machine B in [PERF_LOG.md](PERF_LOG.md), with random weights. The page has
1088 x 800 pixels, and the table 512 x 1088, which is one over half a page.

| Network | Weights | Multiply-adds | AVX2 | AVX-512 VNNI | Memory for images |
| --- | --- | --- | --- | --- | --- |
| page-s | 0.66 M | 1.9 G | 34 ms | 23 ms | 38 MB |
| **page-m** | 1.69 M | 4.8 G | **80 ms** | 47 ms | 53 MB |
| page-l | 4.85 M | 14.5 G | 208 ms | 116 ms | 70 MB |
| grid-s | 0.42 M | 1.6 G | 33 ms | 23 ms | 45 MB |
| **grid-m** | 1.25 M | 4.4 G | **77 ms** | 47 ms | 65 MB |
| grid-l | 3.50 M | 11.4 G | 177 ms | 100 ms | 103 MB |

Most pages are smaller: on two pages of papers, page-m with all that belongs to it took 53 and 62 ms.

## What they learn from

| Source | Pages or tables | Labels |
| --- | --- | --- |
| DocLayNet | 39,000 of 69,000 pages of reports, manuals, patents, laws, papers and tenders | Drawn by people |
| PubTables-1M | about 375,000 tables of papers, half of those that we may use | From the papers' XML, by its authors |
| FinTabNet.c | about 70,000 of 78,500 tables of annual reports | From the reports' HTML, by its authors |
| PubMed Central, 2026 | about 50,000 pages and 7,000 tables of 4,000 papers | From the papers' XML, by us |
| arXiv, 2026 | 26,166 pages with formulas of 3,524 papers | From the papers' LaTeX, by `train/make_formula_pages.py` |

[DATA_LICENSES.md](../DATA_LICENSES.md) has the licences.

**Documents that a benchmark has, too, stay out as a whole**, and `train/data_sources/excluded_*.tsv` lists them. That
matters: the two versions of ParseBench have 49 pages straight from DocLayNet and 19 from FinTabNet, and other
documents share text with olmOCR-bench and OmniDocBench. `benchmark/overlap.py --documents` finds them by runs of eight
words, and papers of 2026 are compared as they are downloaded (`train/netra/known.py`). For a check: of the 19 pages of
FinTabNet that ParseBench's file names give away, the text alone found 18, and all 37 documents of DocLayNet. The names
count now, too. DocLayNet lost almost half of its pages by this.

A source tells some kinds only. DocLayNet has no formulas inside lines, and our papers don't say where pictures
are. So each page lists the kinds that it tells of (`known`), and the others don't count there. Reports, manuals and
tenders of DocLayNet have practically no formulas, so these pages do tell of formulas inside lines: that there are
none. Else the network would learn what is no formula from papers alone.

## Training

```bash
python train/make_layout_pages.py fetch                             # 8 GB
python train/make_layout_pages.py make --split train --workers 8    # an hour or two
python train/train_layout.py --run page-m --hours 6 --mix doclaynet-train=4 papers-train=4 arxiv-math=2
python train/train_grid.py --run grid-m --hours 8 --mix pubtables-train=3 fintabnet-train=1 papers-train=1
```

Both write the engine's weights at each check: copy `regions.ntr` or `grid.ntr` from the run's folder into a folder
with the other models. The checks give these numbers:

- **Pages:** the mean precision of the boxes for each kind (mAP, at overlaps from 50 to 95%, as in COCO). For pages that
  tell of formulas inside lines, F1 says how well half cells of 4 x 8 pixels with such a formula are found. Math that
  the page's source can't name counts neither way, in training and here.
- **Tables:** how many have all rows right, all columns, all merged cells, all of these ("whole"), and all heads. A
  row counts as right if each band lies where it should.

## Tried out on a CPU

These runs only show that the programs work and that both networks learn. All with the small sizes, on 4 virtual cores.

**grid-s, one hour, about 3,000 tables.** Measured on 100 tables each that it never saw, from articles and reports that
aren't in the training:

| | Rows | Columns | Heads | Whole |
| --- | --- | --- | --- | --- |
| PubTables-1M after 15 minutes | 51% | 62% | 49% | 24% |
| after an hour | 69% | 78% | 78% | 32% |
| FinTabNet.c after 15 minutes | 18% | 23% | 4% | 3% |
| after an hour | 50% | 31% | 26% | 9% |

The long run on the GPU has a network of three times the size, and should see more than a thousand times as many
tables, if our guess of 150 a second holds.

**page-s, 21 minutes, 24 pages again and again.** A network that can't learn a few pages by heart has a mistake in it
or in its labels. This one gives 99.6% of the regions the right kind. Upper and lower edges are off by 2 pixels (the
median), but left and right ones by 14 and 21, and the mAP is 29. Most lines have the same height, while their
lengths differ, so lengths take longer to learn.

The same with `--boxes 2.5`, so that places count more, had an mAP of 54 after 1,800 steps, where the first run had 26
after 1,650 and 29 at its end. After 1,200 steps, left and right edges were off by 8 and 11 pixels, upper and lower
ones by 1. We stopped it before its end. So this is one of the trials on the GPU, with pages that the network doesn't
know.

**page-s, 12 minutes, 2,494 pages of DocLayNet and all of arXiv in equal shares.** On 60 pages each that it never saw,
F1 for formulas inside lines is 54% (41% after 6 minutes), and a page of a report or a manual has less than one of
the half cells by mistake. Formulas that stand alone have an mAP of 39, and all kinds of DocLayNet 12.

One process makes 116 pages or 156 tables a second for the training, so four are enough for the GPU.
