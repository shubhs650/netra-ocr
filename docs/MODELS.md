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
| Pages for the finder, or as images with their true lines | `train/make_pages.py` |
| Training | `train/train_reader.py`, `train/train_finder.py` |
| Errors on unseen fonts, next to Tesseract | `train/evaluate.py` |

## Made data

There are no real scans in the training data yet. Everything is printed by `train/netra`:

- **Text** (`textgen.py`): 62% comes from books, regulations and science abstracts. The rest is made
  up: quantities, tolerances, tag numbers, part lists, dates, references, formulas, and characters
  in no order, so that rare signs are seen often enough.
- **Print** (`render.py`, `pagegen.py`): 1,896 font files, with kerning, ligatures, letter spacing,
  underlines, raised digits, table rules, neighboring lines, and typewriters with uneven letters.
- **Damage** (`damage.py`): lower resolution, blur, thick and thin ink, broken and touching letters,
  copies in black and white, stains, show-through, specks, streaks, JPEG, and pages that aren't flat.
  A quarter of the lines are clean.
- **Cut** (`page.py`): by the engine's own steps, with the mistakes that the finder makes.

Fonts whose family names start alike stay together, and 232 files of 79 families are never used in
training. The same goes for a tenth of the books. All results below are on those fonts and texts.
