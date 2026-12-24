# From a page to text

What happens between the grey page and the text, and what the two models have to give and get.
`train/netra/page.py` is the plain version of the first and third steps. Training uses it too, so
the models see in training the same pixels as in the engine.

| Step | What it does |
| --- | --- |
| Clean | Evens out the light, and turns grey into ink: 0 is paper and 1 is ink |
| Find lines | The finder reads the page at 100 dpi, and its maps become line boxes |
| Cut | Samples each line from the page at full size, 32 px high |
| Read | The reader gives scores for each column, and CTC decoding turns them into text |
| Order | Sorts lines into columns and blocks |

The page itself is never rotated. Its quarter turn and its skew only change where the finder's image
and the crops are sampled, so the reader gets pixels that were resampled once.

## Line box

- From the top of a "d" to the bottom of a "p" of the line's font and size, whichever letters the
  line has.
- From the first ink to the last. A gap of 1.5 box heights or more starts a new line.

## Finder

- **Input:** the page at 100 dpi, upright and without skew. Its sides are multiples of 16, filled up
  with 0. Ink is divided by that of the page's darkest thousandth.
- **Output:** three maps at a quarter of that size, so a cell covers 8 px of a 200 dpi page.
  - Maps 0 and 1 are the scores (logits) of the "core" in the upper and the lower half of a cell. The
    core is the middle half of the box's height, over the line's whole length.
  - Map 2 is log2(box height / 12), in pixels at 100 dpi. It only counts inside the core.

## Reader

- **Input:** 32 rows that cover 1.25 box heights, so 10 pt text at 200 dpi keeps about its own size.
  There are 8 columns of page before and after the line, then zeros up to a multiple of 8 columns.
- Each line is stretched to full contrast, and light text on a dark ground is inverted.
- **Output:** scores for each 4 columns. Class 0 is CTC's blank, and class `i` is character `i` of the
  text `charset` in the weights file, counted from 1.
- If the output has `k` times as many channels as there are classes, each column holds `k` steps, from
  left to right.

## Cleaning

1. Each tile of 32 px has one paper level: the mean of its pixels that are at least as bright as the
   tile's mean. Text is darker than that, so it doesn't count.
2. A tile far darker than the page's usual paper is a picture or a bar. It takes the level of its
   neighbors to the left and right.
3. Levels are smoothed, and between tile centers they are interpolated.
4. Ink is how much darker a pixel is than its paper, as a share of the paper's level.

A page whose median is nearly black is inverted first. Copies at half size, a quarter and so on
follow, and sampling takes the one where a step is at most 1.5 px, so large text doesn't alias.

All of this is integer arithmetic on 8-bit pixels, so the engine and Python give the same bits.
