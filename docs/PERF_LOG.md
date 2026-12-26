# Speed log

Every change made for speed, with numbers before and after. "G/s" is billion multiply-adds per
second. Each number is the best of many short runs, because the cloud machine's other tenants slow
single runs down by up to 40%.

**Machine A:** cloud VM, 4 vCPU of an Intel Xeon at 2.1 GHz (family 6, model 207), 48 KB of
first-level data cache and 2 MB of second-level cache per core, 15 GB of memory, Linux. The code
uses AVX2 only, though the CPU has AVX-512.

## 2026-12-24: first kernels (machine A)

`bench/run.sh kernels THREADS`, at the commit that added this file. In G/s:

| Kernel | Rattle, 1 thread | 2 threads | 4 threads | rustc, 1 thread |
| --- | --- | --- | --- | --- |
| Matrix 128 to 16, 6 rows, all in first-level cache | 46.6 | 92.9 | 186.0 | 46.9 |
| Matrix 64 to 64, 400 rows | 41.0 | 70.8 | 163.4 | 42.8 |
| Matrix 128 to 128, 400 rows (a packed 1x1 layer) | 43.9 | 75.3 | 175.1 | 44.8 |
| Conv 3x3, 16 to 32 channels, 24x400 | 43.2 | 86.5 | 160.9 | 44.1 |
| Depthwise 3x3, 32 channels, 24x400 | 23.1 | 46.4 | 93.4 | 20.4 |
| Depthwise 5x5, 64 channels, 24x100 | 24.4 | 41.0 | 99.0 | 27.2 |
| Depthwise 1x7, 192 channels, 1x256 | 28.9 | 57.6 | 117.3 | 17.0 |

The first line at 4 threads is from an earlier run of the same code. The run made for this table
gave 140.5, and the 2-thread column has similar dips, so read these as what the code can reach and
not as steady speeds.

| Change | Before | After |
| --- | --- | --- |
| Depthwise 3x3, 32 channels: blocks of channels side by side, 4 pixels at a time, bias and activation inside the kernel | 12.8 G/s | 23.1 G/s |
| First layer of the draft line finder, 1184x832: own kernel in place of gathered windows | 4.65 ms | 3.48 ms |

## 2026-12-24: draft models with random weights (machine A, 1 thread)

These have the size that the plan expects, but no training, so they only show speed.
`python -m netra.models ../build` in `train/` writes them, and `bench/run.sh network` runs them.

| Model | Image | Multiply-adds | Time | Rate | Memory for images |
| --- | --- | --- | --- | --- | --- |
| Line reader, 0.48 M parameters | 32x1024 | 76.7 M | 2.01 ms | 38 G/s | 1.5 MB |
| Line finder, 0.058 M parameters | 1184x832 | 694.7 M | 34.2 ms | 20 G/s | 50.4 MB |

For 45 full-width lines this is about 90 ms, so both models need about 125 ms a page before any
cleaning, cutting or decoding. The finder runs at half the kernels' rate because its largest
images don't fit in the second-level cache.

## 2026-12-24: large images in strips (machine A)

`bench/run.sh scaling build/draft-finder.ntr 1184 832`: the draft line finder, where each thread
has its own page. "Layers" is the order from before this change.

| Threads | Layers, pages/s | Strips, pages/s |
| --- | --- | --- |
| 1 | 27.4 | 34.2 |
| 2 | 52.8 | 68.6 |
| 4 | 93.6 (85% of perfect scaling) | 122.7 (90%) |

On one thread, `bench/run.sh network` gives 26.9 ms a page against 35.5 before, and 10.5 MB of
images against 50.4. Strips of 4, 8 and 16 rows gave 35.1, 34.2 and 34.6 pages/s, which is within
the noise. The line reader is small enough for the cache, and keeps the old order.

## 2026-12-24: page source (machine A)

`page-source/page_source.py attn.pdf --ocr-all`, a digital paper of 15 US Letter pages, rendered at
200 dpi to a file. Single runs, with about 0.2 s of start-up in each:

| Processes | Time |
| --- | --- |
| 1 | 0.55 s |
| 4 | 0.25 s |

So a digital page takes about 23 ms to render, against a budget of 45. Scans are not measured yet.

## 2026-12-24: whole pages (machine A)

**The models here are stand-ins, made only to measure speed.** The line finder is the draft one after
a minute of training on made-up lines, so it finds a normal number of lines. The line reader has
random weights, so the text is nonsense. Its low confidence also makes the engine read six lines of
each page a second time, upside down, which a trained reader would avoid. No accuracy follows from
this, and the times have to be repeated with the trained models.

The page is a made one of 42 lines at 200 dpi, 1654x2339 px, sent 40 times to
`build/netra --cores N --stats`. Best of 3 runs, of which the slowest took 36% longer, because other
tenants share the machine:

| Workers | Time | Pages/s | Against perfect scaling | Peak memory of the engine |
| --- | --- | --- | --- | --- |
| 1 | 5.99 s | 6.7 | | 36 MB |
| 2 | 3.09 s | 12.9 | 97% | 60 MB |
| 4 | 1.60 s | 24.9 | 93% | 110 MB |

Steps of this page on one thread, `bench/run.sh page`, best of 15:

| Clean | Turn | Scale | Find lines | Fit boxes | Cut | Read lines | Decode | Whole page |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3.2 ms | 1.8 ms | 2.2 ms | 24.3 ms | 0.6 ms | 6.2 ms | 106.4 ms | 5.1 ms | 150 ms |

A single page, from starting the engine to its end, best of 6. Before this change, more workers made
no difference to one page:

| Workers | Time |
| --- | --- |
| 1 | 163 ms |
| 2 | 107 ms |
| 4 | 82 ms |

Cleaning and the line finder stay on one thread, which is about 32 ms of it.

## 2026-12-24: whole pages with the first trained weights (machine A)

Weights: `models/` at commit fbb6874, trained on made pages only, and still in training. Of the
6,133 words in the paper's text layer, 5,564 also came out of its images (91%), wherever they are on
the page.

The made A4 page of 42 full lines, on one thread, `bench/run.sh page`, best of 10:

| Clean | Turn | Scale | Find lines | Fit boxes | Cut | Read lines | Decode | Whole page |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3.1 ms | 1.7 ms | 2.1 ms | 23.5 ms | 0.6 ms | 5.5 ms | 96.9 ms | 5.9 ms | 141 ms |

A digital paper of 15 US Letter pages, "Attention Is All You Need", rendered at 200 dpi. Its pages
were sent 4 times to `build/netra --cores N --stats`, without the time to render them. Best of 3
runs, of which the slowest took 38% longer:

| Workers | Time for 60 pages | Pages/s | Against perfect scaling | Peak memory of the engine |
| --- | --- | --- | --- | --- |
| 1 | 6.23 s | 9.6 | | 37 MB |
| 2 | 3.06 s | 19.6 | 102% | 64 MB |
| 4 | 1.56 s | 38.5 | 100% | 117 MB |

The machine shows its 4 virtual CPUs as 4 cores of one thread each, but other tenants use it too, so
these can't show a loss of a few percent.

The whole command on the same PDF, with starting Python and rendering, best of 3:

| Command | Time for 15 pages | Per page |
| --- | --- | --- |
| `taskset -c 1 ./ocr attn.pdf --ocr-all --cores 1` | 2.13 s | 142 ms |
| `./ocr attn.pdf --ocr-all --cores 4` | 0.76 s | 51 ms |

## 2026-12-24: int8 matrix kernel (machine B)

**Machine B:** cloud VM, 4 vCPU of an Intel Xeon at 2.3 GHz (family 6, model 167), 48 KB of
first-level data cache and 2 MB of second-level cache per core, 15 GB of memory, Linux.

`tools/prove.sh kernel THREADS` for int8, and `bench/run.sh kernels 1` for `f32`, both at the commit
that added this section. In G/s. The layers leave out the step that scales sums back to 8 bits, so a
real int8 layer will be a little slower:

| Kernel | int8, 1 thread | int8, 4 threads | f32, 1 thread |
| --- | --- | --- | --- |
| Matrix 64 to 16, 6 rows | 99.8 | 391.3 | |
| Matrix 128 to 16, 6 rows | 101.9 | 397.2 | 55.7 |
| Matrix 256 to 16, 6 rows | 111.3 | 439.8 | |
| Matrix 512 to 16, 6 rows | 113.6 | 442.0 | |
| 64 to 64, 396 rows (400 for f32) | 91.3 | 354.9 | 49.4 |
| 128 to 128, 396 rows (400 for f32) | 99.3 | 380.5 | 53.1 |
| 256 to 256, 126 rows (128 for f32) | 102.8 | 404.1 | 53.5 |

So int8 multiplies 1.8 to 1.9 times as fast as `f32`. The same kernel in C, with AVX2 intrinsics and
6 rows by 16 outputs, reached 81 (gcc) and 111 (clang) for 128 to 16, and 85 and 113 for 512 to 16.
The kernel's plain reference, which runs in an unproved build, reaches 1.9.

What changed the speed, on one thread:

| Change | 128 to 16 | 512 to 16 | 128 to 128 |
| --- | --- | --- | --- |
| Both halves of a row's outputs in turn | 94.8 | 101.4 | 94.4 |
| All rows for one half, then for the other | 100.1 | 110.1 | 96.1 |
| Inputs in blocks of 8, as tensors have them | 101.9 | 113.6 | 99.3 |

Keeping the weights in registers and the constant of ones in memory was slower in a trial (73 to
78). Inputs of 7 bits would save an instruction for every second group of inputs. In C that gave 117
to 126 G/s, about 11% more at best, which doesn't make up for the lost bit.

The engine's other code is as fast in a proved build as in an unproved one: `bench/kernels.rs` gave
the same speeds within 2%.

## 2026-12-24: 8-bit weights in the engine (machine A)

A made A4 page of 42 full lines, on one thread. `tools/prove.sh bench` builds `build/page-proved`,
which has the proved int8 kernel. Best of 3 runs for each step, with the first weights as `f32` and
as `train/quantize.py` turns them into 8 bits:

| Step | `f32` | 8 bits |
| --- | --- | --- |
| Find lines | 22.7 ms | 20.6 ms |
| Read lines | 96.5 ms | 64.0 ms |
| All others | 19.2 ms | 19.2 ms |
| Whole page | 138.6 ms | 105.8 ms |

`build/netra-proved --cores N --stats` on the 15 pages of "Attention Is All You Need", sent 4 times,
best of 3:

| Workers | Pages/s in 8 bits | Against perfect scaling |
| --- | --- | --- |
| 1 | 11.3 | |
| 2 | 22.2 | 98% |
| 4 | 39.5 | 88% |

Accuracy, through the engine. The made pages are 48 clean and 48 damaged ones, with fonts that
training never saw, and the numbers are the share of wrong characters. "Earlier" and "current" are
the first weights before and after the change that `docs/MODELS.md` describes:

| Pages | Earlier, `f32` | Earlier, 8 bits | Current, `f32` | Current, 8 bits |
| --- | --- | --- | --- | --- |
| Clean | 1.472% | 1.527% | 1.257% | 1.238% |
| Damaged | 4.757% | 4.763% | 3.291% | 3.313% |

Of the 5,680 words in the PDF's own text of the paper's first 12 pages, the current weights got 95.05%
as `f32` and 95.25% in 8 bits. The last three pages are charts with text in two directions. There the
engine reads one direction, and the two kinds of weights chose differently on two pages. Over all 15
pages this makes 91.7% as `f32` and 89.7% in 8 bits.

The two weights files went from 2.23 MB to 0.67 MB.

Rates of single layers in the proved build, in G/s. The kernel alone reaches 91 to 114:

| Layer | `f32` | 8 bits |
| --- | --- | --- |
| Reader, 192 to 192, 1x1 | 45 | 76 |
| Reader, conv | 42 | 63 |
| Finder, 64 to 64, 1x1 | 42 | 54 |
| Finder, 32 to 32, 1x1 | 39 | 44 |
| Finder, 16 to 32, 1x1 | 34 | 32, so it stays in `f32` |

What changed the speed of the parts around the kernel. The first line is a reader line of 32x1120
and the last is the finder's first layer at 1184x832:

| Change | Before | After |
| --- | --- | --- |
| Four floats' numbers packed into one vector with shifts, not in a loop | 1.59 ms | 1.55 ms |
| First layer: no division in its kernel, and the activation chosen once for 6 pixels | 2.56 ms | 2.10 ms |

In an unproved build, whose kernel multiplies in 16 bits, a reader line takes 2.04 ms against 2.36 in
`f32`, but the finder takes 28.4 ms against 26.8. The whole page takes 126 ms against 141.

What didn't help:

- `--whole-program` and `--no-debug-assertions` gave no measurable gain.
- Bytes as inputs of the 16-bit kernel, widened as it runs: 2.66 ms for a reader line against 2.04.
- Adding a constant to turn sums into floats, not `as f32`: 1 to 3% faster, but it limits the sums to
  2^22, so it was left out.
- AVX-512 for `f32`, tried with `rustc`: 97 ms a page against 137. An unproved Rattle build can't use
  it, so this isn't in the code.

## 2026-12-24: decoding with the language model, and cutting out lines (machine A)

Before is commit edee667. Both used the weights of commit b4ed9c4 on made pages of 200 dpi, on one
thread. These are the best of 5 rounds of 6 runs each, with the two programs in turns. `read lines` is
the same code in both, so its differences show what the other tenants of the machine cost.

| Page | Lines | Cut | Read lines | Decode |
| --- | --- | --- | --- | --- |
| level | 140 | 6.5 → 4.7 ms | 124 → 132 ms | 9.3 → 7.2 ms |
| 1.6° off level, light and noisy | 56 | 14.7 → 12.3 ms | 141 → 141 ms | 51.3 → 19.6 ms |
| level, noisy | 168 | 6.5 → 5.0 ms | 83 → 81 ms | 20.9 → 12.3 ms |
| 0.4° off level, noisy | 69 | 8.0 → 5.8 ms | 124 → 116 ms | 41.7 → 20.0 ms |

- The reader is sure of the blank at about half of all steps. The first pass over the scores finds
  those, a block at a time, and nothing else looks at them again.
- A character's place used to come from a second search for the best path through the scores. Now it
  is the character's best step between when its text and the next one first came up.
- The language model isn't used on lines that will be left out anyway.
- Eight pixels of a line come from 16 neighbors on each of three rows of the page, with byte shuffles
  instead of 32 single loads. Rattle turns a cast from 32 to 8 bits into single moves, and one from 32
  to 16 and then to 8 bits into packing, which took a quarter off the time for lines that aren't level.

## 2026-12-24: int8 kernel for AVX-512 VNNI (machine B)

Machine B is the one of "int8 matrix kernel" above, and it has AVX-512 VNNI. Both columns are from
`tools/prove.sh kernel THREADS` at the commit that added this section, in G/s:

| Kernel | AVX2, 1 thread | 4 threads | AVX-512 VNNI, 1 thread | 4 threads |
| --- | --- | --- | --- | --- |
| 64 inputs, 6 rows | 102 | 410 | 344 | 1373 |
| 128 inputs, 6 rows | 106 | 422 | 363 | 1450 |
| 256 inputs, 6 rows | 111 | 443 | 364 | 1457 |
| 512 inputs, 6 rows | 111 | 446 | 367 | 1468 |
| 64 to 64, 396 rows | 95 | 380 | 309 | 1240 |
| 128 to 128, 396 rows | 96 | 386 | 322 | 1288 |
| 256 to 256, 126 rows | 103 | 413 | 348 | 1391 |

Tile shapes, tried in C with intrinsics and `gcc`, on one thread, by the number of inputs:

| Rows x outputs | 64 | 128 | 256 | 512 |
| --- | --- | --- | --- | --- |
| 6x16 | 235 | 250 | 248 | 251 |
| 12x16 | 311 | 331 | 343 | 348 |
| 24x16 | 329 | 351 | 359 | 368 |
| **6x32** | 345 | 362 | 377 | 397 |
| 12x32 | 350 | 383 | 404 | 415 |
| 14x32 | 360 | 406 | 420 | 428 |
| 8x48 | 355 | 400 | 423 | 429 |

What changed the speed of the kernel, on one thread:

| Change | 64 inputs | 128 inputs | 512 inputs |
| --- | --- | --- | --- |
| With a bias for each output, copied into the sums before each call | 256 | 304 | 361 |
| Sums start from 0 | 344 | 363 | 367 |

The same page on one thread: page 2 of "Attention Is All You Need" at 200 dpi, 50 lines. This is
`build/page-proved` and `build/page-proved-wide`, best of 15:

| Step | AVX2 | AVX-512 VNNI |
| --- | --- | --- |
| Find lines | 12.2 ms | 9.9 ms |
| Read lines | 60.4 ms | 31.0 ms |
| All others | 14.3 ms | 14.4 ms |
| Whole page | 87.3 ms | 55.8 ms |

`build/netra-proved --cores N --stats` and the same with `-wide`, on all 15 pages of the paper, best
of 3:

| Workers | AVX2, pages/s | AVX-512 VNNI, pages/s |
| --- | --- | --- |
| 1 | 15.2 | 22.3 |
| 2 | 29.7 | 42.8 |
| 4 | 55.7 | 76.2 |

The text, JSON and hOCR of these pages are the same bytes from both, and from the unproved build. A
192 to 192 layer of the reader went from 93 to 249 G/s.

## 2026-12-24: the finder's scale follows the text (machine A)

Before is commit e4c2fea. Made pages, one thread, best of 3 rounds of 5 runs, with the two programs in
turns:

| Page | Scale of the finder's image | Find lines | Whole page | Memory |
| --- | --- | --- | --- | --- |
| usual text, 38 lines | as before | 11.2 → 11.0 ms | 61 → 61 ms | 12.7 MB |
| small text, 140 lines | larger | 19.6 → 41.4 ms | 173 → 174 ms | 22.6 → 33.1 MB |
| small text and specks, 167 lines | larger | 26.0 → 38.0 ms | 128 → 115 ms | 23.9 → 29.3 MB |
| small text, skewed, 56 lines | larger | 19.4 → 28.4 ms | 204 → 224 ms | 23.1 → 29.6 MB |

Text error on 60 made pages went from 2.03% to 1.51%, and on 100 others, two of which nobody could
read, from 5.36% to 5.28%.

## 2026-12-24: cut lines that run on into the next column (machine A)

Before is commit 379f662. The step "order" on a page of the Federal Register with three columns and
212 lines, best of 3 rounds of 15 runs: 0.50 → 0.38 ms, so no slower. The error on the 60 made pages
and the 95 scans is the same as before.

| Pages of real PDFs | Breaks in the reading order |
| --- | --- |
| 146 to tune with | 1,149 → 1,109 |
| 125 others | 1,341 → 1,330 |

Most of what is left is in tables and charts, or where a PDF's own order is another one.

## 2026-12-24: the layers around the int8 kernels (machine B)

Before is commit 1671e86, and after is the commit that added this section. Both give the same bits.
Programs were run in turns, and each number is the best of all runs. `f32` kernels, from
`bench/run.sh kernels` with the new `bench/kernels.rs` for both, in G multiply-adds/s on one thread:

| Kernel | Before | After |
| --- | --- | --- |
| First layer, 3x3 step 2, 16 outputs, 32x416 | 27.1 | 40.0 |
| First layer, 3x3 step 2, 24 outputs, 16x560 | 22.3 | 39.2 |
| Depthwise 3x3, 32 channels, 24x400 | 30.4 | 35.4 |
| Depthwise 3x3, 128 channels, 24x100 | 24.8 | 32.5 |
| Depthwise 5x5, 64 channels, 24x100 | 29.4 | 45.8 |
| Depthwise 1x7, 192 channels, 1x256 | 35.9 | 45.4 |
| Matrix 32x8, 300 rows | 24.8 | 38.9 |

Whole models on one thread: `build/network-proved` and `-wide` from `tools/prove.sh bench`, best
of 6.

| Model and image | AVX2 | AVX-512 VNNI |
| --- | --- | --- |
| Reader, 32x1120 | 1.204 → 1.125 ms | 0.631 → 0.564 ms |
| Finder, 1168x832 | 17.6 → 14.2 ms | 13.5 → 10.2 ms |

By steps, from an earlier base (477d5d1), with the same two images:

| Change | Reader, AVX2 | Reader, VNNI | Finder, AVX2 | Finder, VNNI |
| --- | --- | --- | --- | --- |
| Before | 1.230 | 0.635 | 18.5 | 14.5 |
| Layers joined, and new depthwise kernel | 1.176 | 0.590 | 15.1 | 11.4 |
| New kernels for the first layer and for 8 outputs | 1.152 | 0.552 | 14.4 | 10.7 |

Page 2 of "Attention Is All You Need" at 200 dpi, 50 lines, `build/page-proved` and `-wide`, best of
15 in each of 3 rounds:

| Step | AVX2 | AVX-512 VNNI |
| --- | --- | --- |
| Find lines | 14.5 → 11.2 ms | 11.5 → 8.2 ms |
| Read lines | 59.9 → 56.0 ms | 31.0 → 26.8 ms |
| Whole page | 89.6 → 82.5 ms | 58.0 → 50.1 ms |

All 15 pages of the paper, with `--cores N --stats`, best of 3, in pages/s:

| Workers | AVX2 | AVX-512 VNNI |
| --- | --- | --- |
| 1 | 14.3 → 15.8 | 20.7 → 24.7 |
| 2 | 27.8 → 30.7 | 39.6 → 46.6 |
| 4 | 51.5 → 56.8 | 71.2 → 83.7 |

Tried, and not kept:

| Trial | Result |
| --- | --- |
| Other ways to turn `f32` into bytes (now 2.7 ns for 4 vectors) | 2.9 and 5.1 ns |
| Other ways to turn sums into `f32` (now 22 to 24 ns for 24 vectors) | 27 to 77 ns. `rustc` gets 12 from the same source, because Rattle converts through an array in memory. |
| Tiles of 24 or 32 KB, not 16 | Within 1.5% either way. They would leave no room for weights in a 32 KB first-level cache. |
| First layer with 6 pixels by 16 outputs, not 5 | 62 µs against 57 in the same loop, since one of the sums had to go through memory. Unrolling the loop then gave 46. |

With VNNI, the reader now spends 9% of its time in the first layer and 13% in the depthwise layer
and the convolution with `f32` weights that follow it. Its int8 layers reach about 215 G/s with all
their steps, against 309 to 367 for their kernel alone.

## 2026-12-24: long depthwise windows, and decoding (machine B)

Before is commit 87d7b9f, and after is the commit that added this section. Both give the same bits:
the text, JSON and hOCR of the paper's 15 pages are the same in all three programs, and so are the
scores of the two models below. Programs were run in turns, and each number is the best of all runs.

`f32` kernels, from `bench/run.sh kernels` with the new `bench/kernels.rs` for both, in G
multiply-adds/s on one thread. The new readers `tall_reader` and `large_reader` in
`train/netra/models.py` have these windows, which had no kernel of their own:

| Kernel | Before | After |
| --- | --- | --- |
| Depthwise 1x11, 256 channels, 1x140 | 18.9 | 49.5 |
| Depthwise 1x15, 256 channels, 1x140 | 19.7 | 50.0 |

Whole models on one thread, one line of 32x1120, `build/network-proved` and `-wide`, best of 8. The
two new readers had random weights, since their training wasn't finished. That doesn't change the
work:

| Model | Multiply-adds | AVX2 | AVX-512 VNNI |
| --- | --- | --- | --- |
| `tall_reader` | 91.6 M | 1.282 → 1.226 ms | 0.708 → 0.645 ms |
| `large_reader` | 190 M | 2.590 → 2.535 ms | 1.319 → 1.248 ms |

Page 2 of "Attention Is All You Need" at 200 dpi, 50 lines, `build/page-proved` and `-wide`:

| Step | AVX2 | AVX-512 VNNI |
| --- | --- | --- |
| Decode | 5.98 → 3.17 ms | 6.07 → 3.23 ms |
| Whole page | 82.9 → 80.4 ms | 50.7 → 47.5 ms |

All 15 pages of the paper, with `--cores N --stats`, best of 5, in pages/s:

| Workers | AVX2 | AVX-512 VNNI |
| --- | --- | --- |
| 1 | 15.8 → 16.3 | 24.4 → 25.4 |
| 2 | 30.6 → 31.3 | 46.3 → 48.3 |
| 4 | 55.6 → 57.3 | 82.0 → 83.1 |

Where decoding's time went, in the program without proofs:

| Part | Before | After |
| --- | --- | --- |
| Best class and confidence of each step | 3.9 ms | 1.75 ms |
| Reading doubtful lines again with the letter model | 1.5 ms | 1.0 to 1.1 ms |
| Splitting into words | 0.3 ms | 0.3 ms |

Tried, and not kept, both in `src/language.rs`: comparing 16 characters at a time in the letter
model's tree, and packing its scores next to each other. Neither changed the time. What is left of a
doubtful line is mostly branches that the CPU can't predict.

## 2026-12-24: a language model that knows technical text (machine A)

Not faster, but more correct. The language model learned from books, rules and abstracts, so on
modern pages it spoiled almost as much as it corrected. It now learns from 480 journal articles and
22 issues of the Federal Register too, 65 M characters, and has room for 300,000 strings. All were
first published in 2026, after the public benchmarks were made. (A first version learned from texts
of 2025, some of which could be in a benchmark. It was replaced after 15 minutes and never measured
on one.)
Wrong characters, with the same weights of the reader:

| Pages | Without it | Old | New |
| --- | --- | --- | --- |
| Books, 95 pages used for tuning (`read_scans.py --page 0`) | 0.460% | 0.361% | 0.356% |
| Modern PDFs, 146 pages used for tuning (`read_pdfs.py --first 0`) | 0.726% | 0.743% | 0.700% |
| Books, 95 other pages (`--page 1`) | | 0.387% | 0.374% |
| Modern PDFs, 125 other pages (`--first 2`) | | 0.842% | 0.765% |

The file grows from 0.77 to 1.15 MB, and decoding takes the same time (41 to 45 ms for 7 full pages
with both, best of 3 runs each).

Tried with the tuning pages, and not kept, since most only move errors from one kind of page to the
other. They were measured with earlier mixes of the texts, whose own results are within 0.006 points
of the new model's:

| Change | Books | Modern PDFs |
| --- | --- | --- |
| Weight 22 for 26, with a bonus to match | 0.354% | 0.690% |
| A character costs 9 at most, not 16 | 0.367% | 0.684% |
| A character costs 7 at most | 0.374% | 0.677% |
| 400,000 strings | 0.356% | 0.696% |
| Twice as much of the new text | 0.359% | 0.696% |

## 2026-12-24: small images (machine A)

Not faster, but more correct. An image of a single title, caption or word had too few letters for
the pipeline to tell the text's size, so small print reached the finder too small. The mean height
of only two stretches of ink turned out to be good enough. A narrow column of numbers was taken for
turned text, and single words and a page with a large photo were read upside down.

Blocks and words cut out of the PDFs of `train/data_sources/pdfs_2026.tsv` in the way of
`train/read_blocks.py`. The number is the mean of the pieces' own error rates:

| Pieces | Before | After |
| --- | --- | --- |
| 868 blocks of the training documents, used for tuning | 2.15% | 1.19% |
| 823 pieces of 1 to 3 words, used for tuning | 3.28% | 2.15% |
| 915 blocks of the test documents | 2.91% | 2.47% |

On whole pages, the scans, the made pages and the 125 PDF pages kept for reports don't change. The
146 PDF pages used for tuning go from 0.700% to 0.653%, because of one page with a photo.

What is left in single words is mostly the case of letters that look alike, such as "is" read as
"iS": without other words, the line's box doesn't show whether they are small.

## 2026-12-24: int8 kernels that also scale, add and store (machine B)

Before is commit 46dc06d, and after is this section's change on top of it. The proved kernels now
turn their sums into `f32`, scale them, add another image and store the result, which was a second
pass in plain Rattle. With AVX-512, a second proved function turns `f32` into bytes. The text, JSON
and hOCR of the paper's 15 pages are the same as before in all three programs.

`build/network-proved` and `-wide` on one thread, best of 8, with the change on top of commit
6b85ef6. The weights of the two new readers are random:

| Model and image | AVX2 | AVX-512 VNNI |
| --- | --- | --- |
| Present reader, 32x1120 | 1.151 → 1.136 ms | 0.552 → 0.533 ms |
| `tall_reader`, 32x1120 | 1.221 → 1.201 ms | 0.644 → 0.620 ms |
| `large_reader`, 32x1120 | 2.518 → 2.396 ms | 1.223 → 1.180 ms |
| Finder, 1168x832 | 14.12 → 13.15 ms | 10.75 → 10.02 ms |

One layer of 8-bit weights with all its steps, in µs for a row of the image:

| Layer | AVX2 | AVX-512 VNNI |
| --- | --- | --- |
| 256x256, 140 columns | 95.6 → 95.8 | 37.8 → 34.4 |
| 128x256, 140 columns | 52.8 → 51.1 | 22.6 → 19.7 |
| 128x128, 280 columns | 53.6 → 51.7 | 24.5 → 20.8 |
| 64x64, 280 columns | 16.6 → 15.5 | 8.9 → 7.2 |

Page 2 of "Attention Is All You Need" at 200 dpi, `build/page-proved` and `-wide`, best of 8 rounds
of 15 runs:

| Step | AVX2 | AVX-512 VNNI |
| --- | --- | --- |
| Find lines | 11.3 → 10.2 ms | 8.2 → 7.8 ms |
| Read lines | 56.1 → 54.7 ms | 26.8 → 25.4 ms |
| Whole page | 80.0 → 77.6 ms | 47.7 → 45.9 ms |

The same again on top of commit 6b85ef6 gave 79.6 → 78.8 and 47.8 → 46.5 ms for the whole page, so
the gain with AVX2 is 1 to 3%, about as much as such runs differ.

All 15 pages of the paper, with `--cores N --stats`, best of 5, in pages/s:

| Workers | AVX2 | AVX-512 VNNI |
| --- | --- | --- |
| 1 | 16.0 → 16.4 | 25.4 → 26.1 |
| 2 | 31.4 → 32.2 | 48.4 → 50.2 |
| 4 | 58.4 → 59.6 | 86.1 → 88.1 |

`tools/prove.sh kernel` now measures the last steps too, and still gives 91 to 114 G/s with AVX2 and
261 to 370 with VNNI.

Tried, and not kept:

| Trial | Result |
| --- | --- |
| Storing in a function of its own, after the kernel (in C) | 14 to 17 ns a call, against 1 to 6 for a kernel that ends with it |
| Making bytes with 512-bit vectors in plain Rattle | Rattle splits them into 256-bit pieces |
| Making bytes with 512-bit code everywhere | The depthwise layer just before it, in 256-bit code, got slower by more than that saved. So it runs only for 128 pixels or more at once. |
| Loading 64 bytes in two halves, in case they were stored just before | `large_reader` took 1.163 ms, not 1.144 |

What is left with VNNI: each call of the kernel for 6 rows costs about 10 ns of 75 before and after
its loop. One call for a whole tile would save most of that, by estimate 5% of a line with VNNI and
1.5% with AVX2.

## 2026-12-24: from PDF to text, a cheaper page source (machine B)

Before is commit 800684b, and after is the commit that added this section. The time of the whole
`./ocr FILE.pdf --ocr-all`, in seconds, with starting it, best of 7 runs in turns. "One CPU" is
`taskset -c 1 ./ocr ... --cores 1`, which keeps all processes on one CPU. `ocr` ran
`build/netra-proved-wide`, the engine for AVX-512 VNNI.

| File | One CPU | `--cores 4` |
| --- | --- | --- |
| Digital paper, 15 pages | 1.068 → 0.920 | 0.489 → 0.329 |
| The same without `--ocr-all`, so from its text layer | 0.352 → 0.210 | 0.346 → 0.112 |
| Page 2 of it | 0.212 → 0.114 | 0.175 → 0.072 |
| Scan in color, JPEG, 300 dpi, 15 pages | 1.923 → 1.461 | 1.310 → 0.457 |
| Scan in grey, JPEG, 200 dpi, 15 pages | 1.320 → 0.843 | 0.716 → 0.259 |
| Fax, CCITT, 300 dpi, 15 pages | 1.012 → 0.873 | 0.408 → 0.281 |
| Book from archive.org, JPEG 2000 in color, 20 pages | 2.079 → 1.920 | 1.613 → 0.599 |
| Book from archive.org, JPEG 2000 in grey, 20 pages | 2.124 → 1.710 | 1.745 → 0.583 |

The paper is "Attention Is All You Need". The first three scans are its pages, drawn and packed into
PDFs like those of an office scanner. The books are pages 41 to 60 of `serpentstooth00crok.pdf` and
`brandtaleofflath00brodrich_bw.pdf`.

What changed:

- PDFium draws into a grey image without `FPDF_GRAYSCALE`. With that flag it turns each color of an
  image to grey one by one. A 200 dpi grey scan took 30 ms a page to draw, and now takes 9. A color
  one at 300 dpi took 66 and takes 47. The pixels are the same, or differ by 1 or 2 of 255 in under
  0.4% of them.
- With `--cores 4`, only one process drew. That is enough for digital pages, but a scan takes longer
  to draw than to read. Now there are as many as the engine can use, up to `--cores`. The first one
  starts alone, and another is added whenever the engine has read all that was sent. Starting 2 or 4
  at once was not faster beyond the noise.
- Starting takes about 0.1 s less. The check for `pypdfium2`, which imported it once more, is gone.
  `pdfium.py` declares the 24 functions that we need in 3 ms, where importing the package takes 35.
  `multiprocessing` and `argparse` took 15. The engine is chosen while the PDF already opens.
- The process that counted the pages now also draws them.

What drawing still takes, per page: 4 ms for plain digital text, 9 for the grey scan, 13 for the fax,
47 for the color scan, and 60 to 70 for the books, of which decoding JPEG 2000 is more than half.

## 2026-12-24: from PDF to text, scans go to the engine as JPEG files (machine B)

A page that is nothing but one JPEG image now goes to the engine as that file, and `src/jpeg.rs`
decodes it. Before is commit 3a03642, and after is the commit that added this section. Measured like
the section above, best of 7.

| File | One CPU | `--cores 4` |
| --- | --- | --- |
| Scan in color, JPEG, 300 dpi, 15 pages | 1.459 → 0.823 | 0.474 → 0.265 |
| Scan in grey, JPEG, 200 dpi, 15 pages | 0.837 → 0.724 | 0.270 → 0.218 |
| Digital paper, 15 pages | 0.918 → 0.925 | 0.278 → 0.295 |
| The same from its text layer | 0.204 → 0.207 | 0.096 → 0.099 |
| Fax, CCITT, 300 dpi, 15 pages | 0.863 → 0.864 | 0.272 → 0.277 |
| Books in JPEG 2000, 20 pages | 1.777 → 1.764, 1.769 → 1.769 | 0.603 → 0.603, 0.565 → 0.571 |

Files without such pages gain nothing. Looking for them costs 2 to 3 ms a run, mostly to load the
module. The digital paper's 17 ms with `--cores 4` are more than that, and in another comparison it
was 7 ms faster, so most of it is noise. On one CPU, 25 more runs in turns gave 0.911 and 0.912.

Other kinds of scans, 15 pages with `--cores 4`, best of 5:

| Scan in color, JPEG | Before → after |
| --- | --- |
| 100 dpi | 0.238 → 0.177 |
| 150 dpi | 0.244 → 0.191 |
| 600 dpi | 0.998 → 0.337 |
| 200 dpi, in a PDF that gives each pixel a point, as if it had 72 dpi | 1.077 → 0.244 |
| 300 dpi, 4:4:4 with restarts | 0.475 → 0.246 |
| 300 dpi, 4:2:2 | 0.434 → 0.235 |
| 300 dpi, progressive, which PDFium still draws | 0.661 → 0.684 |

The programs above are for AVX-512 VNNI. With the AVX2 one, `build/netra-proved`, on the same
machine, best of 5:

| File | One CPU | `--cores 4` |
| --- | --- | --- |
| Digital paper, 15 pages | 1.216 | 0.369 |
| Scan in color, JPEG, 300 dpi, 15 pages | 1.118 | 0.321 |
| Scan in grey, JPEG, 200 dpi, 15 pages | 1.030 | 0.293 |
| Fax, CCITT, 300 dpi, 15 pages | 1.164 | 0.359 |
| Books in JPEG 2000, 20 pages | 2.074, 2.024 | 0.694, 0.637 |

The decoder alone takes 12.3 ms for the color page at 300 dpi, a file of 1 MB, and 6.1 ms for the
grey one. PDFium takes 47 and 9. Three quarters of the 12.3 ms are Huffman codes and the transform,
and most of the rest is scaling to 200 dpi. It gets there so fast because it skips the two color
components, and because most blocks of a page are flat: 93% on that one.

The decoded page is at most 1 level of 255 from libjpeg's grey component. Scaled, it is on average
0.2 levels from PDFium's page, and at most 2, except for a few strongly colored pixels. Compared with
the PDF's own text, the pages have as many errors as before within the noise, 6.1 to 6.3% of the
characters with all figures and tables. The one that changed is the scan
that seems to have 72 dpi: from 7.2 to 6.6%, since it is no longer enlarged almost three times.

Tried for the Huffman loop, on both pages:

| Trial | Result |
| --- | --- |
| A copy of the reader's state, so that it stays in registers | 12.7 → 12.4 ms, kept |
| Loading new bits only when fewer than 31 are left | 12.4 → 12.3 ms, kept |
| A table for 9 or 11 bits, not 10 | 13.9 and 13.0 ms |

## 2026-12-24: light text on dark boxes (machine A)

More correct, for 0.5 ms more on most pages. Light text on a dark ground was read badly, above all
on middle shades, because the paper's level there came from the letters, and because the line finder
missed such lines. Now `src/boxes.rs` paints dark boxes over before the page is cleaned.

`train/read_light.py`, with the engine before (8d27fd8) and after:

| Text | Before | After |
| --- | --- | --- |
| Light text on 100 pages of the training documents, used for tuning, 12,477 characters | 8.74% wrong | 1.15% |
| Dark text of the same pages, 306,255 characters | 0.74% | 0.72% |
| Light text on 11 pages of the test documents, 394 characters | 27.41% | 5.58% |
| Dark text of the same pages, 34,553 characters | 0.47% | 0.47% |

The other sets stay as they were: scans 0.384% on page 1, modern PDFs 0.765% → 0.764%, with 0.53%
missed. 434 blocks of text, all turned into white text on a middle grey, had 8.0% errors, and now
have as many as in black on white.

A shadow on a page is dark paper with lighter paper beside it, and the first version took it for a
box: it changed 38 of 80 pages with made-up shadows, and on those, 13,982 instead of 1,826
characters came out wrong. Since then the ground has to end sharply. With shadows on 251 pages
(`read_light.py --shadows`), 6.27% of the characters change, and 6.21% did before.

Time of `repaint` alone, on one thread: 0.54 ms for the median of 138 whole pages, half of which
were chosen because they have light text, 1.2 ms on average, and 12.7 ms for the worst page of a
usual size, a poster with photos. It takes 1 MB more memory for a page without boxes, and a copy of
the page for one with them.

## 2026-12-24: contents pages, and words that a line's end splits (machine A)

More useful text, for 0.06 ms a page. (Ordering took 0.32 ms before and 0.38 ms after, the mean of
six journal pages.)

On 105 contents pages of the 2026 documents, 1,915 of 2,186 lines with a row of dots ended in the
dots, and the page's number was a line of its own. Now 933 of 2,031 do. In most of those, the reader
gives nothing for the number after dense dots, which new weights should mend. Lines that are only a
number went from 674 to 132.

`--format body` now joins split words. `train/test_hyphens.py`, on 822 documents:

| Words | Joined wrongly | If all lost their hyphens |
| --- | --- | --- |
| 11,107 from pages of the training documents, which the rule was made with | 1.49% | 8.32% |
| 2,387 from pages of the test documents | 1.93% | 7.75% |

What is right was not checked by hand but by counting which form is more frequent, and some of the
mistakes are words that are written both ways, such as "post-operative".

The four numbers of the rule come from a logistic regression, rounded. With only two of the three
costs, 2.0% of the test words were wrong. Six more properties, such as the lengths of the halves,
brought it from 1.5% to 1.35%, which is not worth the code.

## 2026-12-24: columns that were read straight across (machine A)

`train/read_order.py` looks at two lines that follow each other in a PDF and belong to one sentence.
They are torn if anything but a running head or foot stands between them in the engine's text, or if
they are in the wrong order. Before (d802f47) and after, both with the models of 44ef12f:

| Pages | Pairs of lines | Torn before | after | Wrong order before | after |
| --- | --- | --- | --- | --- | --- |
| 1,111 of the test documents (`--split test --pages 12`) | 35,790 | 907 | 726 | 41 | 31 |

On the 1,797 pages of the training documents, which showed the mistakes, torn pairs went from 1,440
to 1,163, and those in the wrong order from 73 to 56 (with the models before those). Many of the
rest are no mistakes: a PDF's own order can have footnotes, line numbers or a figure's text anywhere.
Of the pages with a pair in the wrong order, six were looked at, and the engine's order was right on
all six.

Three things were wrong:

- One mark in the margin, such as a sign read from text that runs up the side, was taken for the label of a
  list, and then the whole page beside it was read as one column.
- A narrow side column under a wide head made its neighbor look like cells of a table.
- A line that runs on into the next column was often not cut, because the boxes of the lines around
  it reach a pixel further than their words. Such a line cuts the page in two, and then the lower
  half of the first column comes after the upper half of the second.

Also tried: letting columns go on over a space of more than 2.5 heights. With 3 to 5 heights, more
pages got worse than better, also if only columns of running text could do so.

Ordering takes 0.40 ms a page, where it took 0.38. The errors in the characters stay the same: 0.610%
(before 0.611%) on 125 modern pages, and 0.228% on 95 pages of old books.

## 2026-12-24: the final readers (machine A)

Not faster, but more accurate: the first reader is now the `tall` design, and lines with a doubtful
character are read again by the larger `careful.ntr`. `build/netra-proved` and `-wide` with
`--cores N --stats` and all pages drawn as images at 200 dpi, best of 5, in pages/s:

| Pages | CPU, cores | First weights | New finder and reader | With the careful reader |
| --- | --- | --- | --- | --- |
| "Attention Is All You Need", 15 pages | AVX2, 1 | 13.2 | 12.8 | 10.6 |
| | AVX2, 4 | 47.3 | 45.6 | 38.5 |
| | AVX-512 VNNI, 1 | 19.4 | 18.7 | 15.7 |
| | AVX-512 VNNI, 4 | 66.2 | 64.5 | 54.1 |
| A PLOS article (`pone.0165630`), 33 pages | AVX2, 1 | 10.1 | 9.9 | 7.5 |
| | AVX2, 4 | 38.8 | 37.9 | 29.2 |
| | AVX-512 VNNI, 1 | 15.3 | 14.7 | 11.4 |
| | AVX-512 VNNI, 4 | 58.2 | 54.4 | 42.5 |

So the careful reader costs 15 to 25% of the speed. For that, the four sets of made lines have 11 to
16% fewer errors, and real pages 8 to 13% fewer. Reading every line twice would gain only another
2%.

## 2026-12-24: large print and tiny images (machine A)

`train/read_sizes.py` draws a block of up to three lines from each of 160 documents in ten sizes. 120
of the test documents have such a block (92 at 700 px, where the longest get too large). A block is
bad if over 10% of its characters are wrong. Before (3bded23) and after, with `--split test`:

| Height of a line | Bad before | after | Mean error rate before | after |
| --- | --- | --- | --- | --- |
| 10 px | 8 | 8 | 3.96% | 3.96% |
| 14 px | 4 | 4 | 1.86% | 1.86% |
| 20 px | 3 | 3 | 1.53% | 1.53% |
| 30 px | 4 | 4 | 1.58% | 1.58% |
| 60 px | 5 | 5 | 1.80% | 1.80% |
| 110 px | 8 | 5 | 2.29% | 1.87% |
| 160 px | 24 | 6 | 6.37% | 1.88% |
| 240 px | 103 | 5 | 67.81% | 2.62% |
| 400 px | 120 | 3 | 97.98% | 1.52% |
| 700 px | 92 of 92 | 7 of 92 | 99.91% | 4.34% |

Whole pages at 200 dpi, each in one of 48 fonts that training never sees (`--pages`). PR 51 had just
solved the same problem in another way: it measured the letters in smaller images of the page and
gave the finder a coarser one. It is taken out again, since this is better at all sizes:

| Height of the capitals | Error rate before | PR 51 | now |
| --- | --- | --- | --- |
| 0.1 to 0.3 inches | 0.1 to 0.2% | the same | the same |
| 0.5 inches | 0.21% | 0.21% | 0.14% |
| 0.7 inches | 4.70% | 4.43% | 0.15% |
| 0.9 inches | 54.29% | 4.42% | 0.17% |
| 1.2 inches | 92.02% | 20.69% | 0.61% |
| 1.8 inches | 99.89% | 40.28% | 0.87% |

On the blocks above, PR 51 had 80 bad ones of 120 at 400 px and 80 of 92 at 700 px. On the pages
that PR 51 was made with, it had 40.7% errors with capitals of 1.2 inches, and this has less than 0.1%.

The page is read again at a quarter of its size if its lines are high, have few characters or aren't
clear (docs/PIPELINE.md). 550 usual pages, 300 of modern PDFs and 250 of old books, keep their text to
the last sign. 11 of them get the second look, of which 10 have no text and one has a line. That
takes about 8 ms on such a page. The mean of 200 pages was 119.2 ms, and 119.5 before (unproved
builds, one core, without the careful reader).

Tiny images are now read as they stand before they are read as turned. On blocks of 1 to 8
characters, cut out of modern pages, the mean error rate went from 14.1 to 12.0% (1,293 blocks of the
training documents) and from 15.7 to 14.6% (752 of the test documents). The rest is mostly the
finder's: it finds nothing in a fifth of the single characters. Longer blocks of the test documents
stay at 2.01%.

At first this made turned blocks worse, 5.6% instead of 3.0%: a turned line, read as it stands, may
give nothing but one clear O. So a page is sure of its turn only with ten characters or more. With
fewer, the other turn is read too, and wins if its sum of confidences is higher by more than 1. That
brought turned blocks back to 3.0%. Turned blocks of 1 to 8 characters have 39.0%, where it was 38.7%.

**The scorer was too strict.** `train/read_pdfs.py` took PDFium's sign for a hyphen at a line's end
for an unknown letter, so each hyphen that was read right counted as an error. It is mended, and all
numbers for modern PDFs above this section are about 0.11 points too high. On the 125 pages of
`--first 2`, the first weights have 0.653% errors, those of 44ef12f 0.498%, and today's 0.448%, with
0.560% missed. On the pages for tuning (`--first 0`) it is 0.362%. Old books stay at 0.199%, since
their scorer is another one.

Tried again with the weights of 44ef12f, and left as they were, because nothing was clearly better: the
language model's weight and its limit for doubtful characters, the best height for the finder and
the range around it, and the confidence at which a page is sure. A lower limit for junk finds 143
more characters and adds 841 that aren't text. The rule for running heads, fitted again, finds no more
of them on the test pages.

## 2026-12-24: a third reading of hard lines (machine A)

Slower, but more accurate. Where the two readers disagree, the careful one reads the line once more,
stretched by an eighth, and the vote then also swaps parts between the texts. With the weights of
v0.1, `build/netra-proved` and `-wide` on one core, all pages drawn as images, best of 5:

| Pages | CPU | v0.1 | now | Pages/s now |
| --- | --- | --- | --- | --- |
| "Attention Is All You Need", 15 pages | AVX2 | 1,422 ms | 1,559 ms | 9.6 |
| | AVX-512 VNNI | 960 ms | 1,063 ms | 14.1 |
| A PLOS article (`pone.0165630`), 33 pages | AVX2 | 4,314 ms | 4,442 ms | 7.4 |
| | AVX-512 VNNI | 2,805 ms | 2,867 ms | 11.5 |

| Percent of characters wrong | v0.1 | now |
| --- | --- | --- |
| 2,000 clean made lines | 1.09 | 1.05 |
| 2,000 damaged made lines | 3.55 | 3.38 |
| 2,000 clean made lines, 5.5 to 7.5 points | 1.29 | 1.34 |
| 2,000 clean made lines in decorative fonts | 2.53 | 2.29 |
| 125 pages of modern PDFs (`read_pdfs.py --first 2`) | 0.452 | 0.444 |
| 95 pages of old books (`read_scans.py --page 1`) | 0.199 | 0.200 |

The small print is worse because of a single line, whose 39 leader dots are now read as hyphens.

Which lines are worth it was chosen on lines kept for tuning. The share of the text that is read again,
in percent (careful reader + third reading), and the errors relative to two readings:

| Third reading | Modern PDFs: read again | errors | Clean made lines: read again | errors |
| --- | --- | --- | --- | --- |
| never | 31 + 0 | 1.00 | 37 + 0 | 1.00 |
| where the readers disagree | 31 + 21 | 0.98 | 37 + 19 | 0.91 |
| and the mean confidence is below 0.95 | 31 + 9 | 0.99 | 37 + 6 | 0.93 |

Other changes to the image as the third reading, on lines that the readers disagree on: narrower by
8%, higher or lower letters, and more or less contrast gave less than half of the gain. Stretching by
8, 12, 15, 17, 20 and 25% was equally good. A third reading by the first reader gave nothing. A fourth
reading gave another 1%.

## 2026-12-24: the order with the finder of PR 55 (machine A)

The new finder reads more single characters, but its lines run on into the next column more often,
and its boxes reach further into the space between. `train/read_order.py`, before (5f9db67 with 8fd8494)
and after:

| Pages | Finder, program | Pairs of lines | Torn | Wrong order |
| --- | --- | --- | --- | --- |
| 1,111 of the test documents (`--split test --pages 12`) | old, before | 35,795 | 733 | 32 |
| | new, before | 35,768 | 803 | 45 |
| | new, after | 35,781 | 729 | 31 |
| 1,797 of the training documents, for tuning | old, before | 61,803 | 1,138 | 55 |
| | new, before | 61,765 | 1,196 | 70 |
| | new, after | 61,778 | 1,127 | 54 |

- **Boxes from word to word.** This alone brings the tuning pages to 1,157 torn pairs.
  Only the order uses them. The trees that find headings, lists and tables learned from the finder's
  boxes, and with the others they had fewer right kinds of lines in tagged PDFs (68.0 instead of 72.6%
  in NASA's).
- **Gaps that stand above each other.** On some pages nearly all lines ran across, so none was left to
  show the gutter. Compared with the first change alone, 1,150 other pages have 7 more lines cut, on
  two pages, all of them rightly. With three rows instead of four, it also cut two lines of old books
  at a wide space. With two rows, 1,190 pairs were torn.

With both, 15 lines of those 1,150 pages are cut that weren't before. Four of them are no columns,
such as the numbers along a chart's axis.

The structure is as good as before on 63 of the test documents (`train/train_structure.py test`):
92.0% of the lines have the right kind, where it was 92.1%, and whole paragraphs have a precision of
73.8% and a recall of 63.3%, where they had 73.0 and 62.6%. The tables stay at F 0.934.

The rest stays as it was, measured before the readers of 8fd8494. On 125 modern pages (`--first 2`),
0.452% of the characters are wrong, and 0.448% with the old finder. On 95 pages of old books it is
0.200% with both. There 1.74% of the text counts as missed instead of 1.19%, nearly all of it on one
page, where the back page's print shows through and confuses the matching. Both finders read all of
that page's own lines. The order takes 0.41 ms a page, where it took 0.39.

Of 32,347 lines on the first four pages of 120 PDFs, 3 changed between body and head. Of blocks from 10
to 700 px a line (`train/read_sizes.py --split test`), about as many are bad as with the old finder,
and at 700 px 3 of 92 instead of 7. Pieces of 1 to 8 characters have a mean error rate of 13.8%
instead of 14.6% on the test documents.

## 2026-12-24: images of a number or a short word (machine A)

More correct, not faster. Such an image has too few letters for the pipeline to tell their size, so the
finder got it at 100 dpi, where a digit is one or two cells of its map. Then its core often stayed
below the limit that keeps out specks, and nothing was read. Now all rows with text, from the first to
the last, give the size.

Pieces with a letter or a digit and at most 8 characters, cut out of the PDFs of
`train/data_sources/pdfs_2026.tsv`. The error is the mean of the pieces' own error rates. "At half
the size" is about what a screenshot has:

| Pieces | Error before | after | Nothing read before | after |
| --- | --- | --- | --- | --- |
| 1,217 of the training documents, for tuning | 8.50% | 6.28% | 41 | 19 |
| the same at half the size | 44.67% | 8.06% | 388 | 37 |
| 469 turned pieces, for tuning | 34.29% | 30.85% | 39 | 26 |
| 702 of the test documents | 9.52% | 7.31% | 24 | 12 |
| the same at half the size | 53.04% | 10.21% | 249 | 29 |

`train/read_blocks.py --least 1 --pages 200` goes from 3.70 to 3.38%, all of it on blocks of 1 to 4
characters (17.34 to 15.09%). None of 550 usual pages changes, nor do longer blocks.

Tried on the pieces for tuning, first as they are and then at half the size:

| Scale, in times 100 dpi | Error | at half the size |
| --- | --- | --- |
| 4/3 for all images below 2 inches | 7.03% | 23.65% |
| by the rows with text, times 1.15 | 6.32% | 6.87% |
| times 1.3 | 6.30% | 7.52% |
| times 1.45 | 6.82% | 8.08% |
| times 1.15, and at least 4/3 | 7.27% | 6.87% |

1.27 is what the height of longer text already uses. The one loss is images of nothing but a dot or an
asterisk: a dozen more of the 76 for tuning are read as something else, or as nothing.

Two more ideas for these images brought nothing, so they aren't in the engine:

- **A lead for the upright reading.** Of the 1,217 pieces, 3 are read wrong because a digit reads better
  as a letter on its side. A lead of 0.3 saves all 3, but of 469 pieces that really are turned, about 5
  more are then read wrong.
- **Rows of letters across two strips.** In a slanted stroke, as in a 7, two strips can each see only a
  few rows, which makes it look like very small print. With the rows of neighboring strips together,
  the height is off by more than 1.74 times on 0.5% of such pieces instead of 2.7%. But the finder of
  PR 55 then leaves 17 pieces empty instead of 19, and the one after it (`runs/finder-mean2`) 11
  instead of 12, with the same errors.

With `runs/finder-mean2`, the scale by the rows with text takes the errors from 7.87 to 5.93%.

## 2026-12-24: averaged weights (machine A)

All three networks are now the average of two training runs (docs/MODELS.md). `build/netra-proved` and
`-wide` from 05ed4e9 with these weights, on one core, all pages drawn as images, best of 5, against
v0.1 a minute earlier or later:

| Pages | CPU | v0.1 | now | Pages/s now |
| --- | --- | --- | --- | --- |
| "Attention Is All You Need", 15 pages | AVX2 | 1,404 ms | 1,601 ms | 9.4 |
| | AVX-512 VNNI | 939 ms | 1,106 ms | 13.6 |
| A PLOS article (`pone.0165630`), 33 pages | AVX2 | 4,253 ms | 4,210 ms | 7.8 |
| | AVX-512 VNNI | 2,771 ms | 2,791 ms | 11.8 |

The first reader is sure of 71% of the clean made lines, where v0.1's was of 69%. That pays for a part of
the third reading.

The weights of the vote (`WEIGHT`, `BONUS`, `DOUBTFUL`) were fitted again on one half of the lines kept
for tuning, and checked on the other. No other choice was better by more than 1% on both, so they stay.

## 2026-12-24: indexes and columns on old scans (machine A)

The benchmark of af68f87 showed that scans with columns had become worse than in v0.1. None of our own
measurements looked at that, so `train/read_columns.py` now does, on pages of books that we train with:

- 48 pages of indexes. When a line's first letter comes before that of the line above, the text may have
  jumped to another column. In the right order, a page still has a few such steps back.
- 149 pairs of pages side by side in one image. The text should be the same as from each page alone.

| Program and finder | Steps back in 3,140 lines | Text that differs in pairs |
| --- | --- | --- |
| v0.1 (2aba969) with its own finder | 870 | |
| v0.1 with the finder of PR 68 | 804 | 1.43% |
| b8a0e09 with the finder of PR 68 | 849 | 1.37% |
| with the rules for lists | **211** | 1.39% |

Most indexes were taken for tables and read row by row, in v0.1 as well. What the pairs still have wrong is
mostly the running heads, which come first for both pages.

On modern PDFs, nothing changes: 298 of 11,700 pairs of lines come out torn (299 before), 18 in the wrong
order (18), and of 107 real tables in 97 documents the same 57.9% have no mistake. Old books that are read
whole have the same errors, 0.202%.

Things that didn't help enough to stay:

- Cutting a line at a narrow space where three of the rows around it show two columns. It cut 9 of 390 pages
  rightly, and 8 titles and advertisements above real columns wrongly. With stricter rules, it did almost
  nothing. The new finder does this better.
- Straightening columns that lean, before looking for gutters: no difference on these pages.
- The narrowest gap between columns: 0.1, 0.2, 0.3 or 0.5 heights give 214, 211, 213 and 228 steps back.

## 2026-12-24: pictures for Word and HTML, and whole folders

Cutting a picture of 1,400 × 1,400 px in color out of its page and writing it as JPEG, one AVX2 core, best
of several runs:

| Step | Before | Now |
| --- | ---: | ---: |
| Cut out, on a straight page | 74 ms | 6.5 ms |
| Cut out, on a tilted page | 83 ms | 50 ms |
| Write | 78 ms | 27 ms |

A straight page's pixels are now copied, where they went through the sampling for tilted pages before.
That one now takes whole numbers. The writer takes 8 numbers of a block at a time with SIMD, and the
files are the same as those of the plain version, byte for byte (`tests/jpeg.rs`).

300 PDFs with 615 pages, 4 cores of the shared 2.1 GHz Xeon, proved engine, before this change:

| `ocr FOLDER --output OTHER` | Time | Pages a second |
| --- | ---: | ---: |
| `--ocr-all`, text | 29.4 s | 21 |
| `--ocr-all`, Word | 36.1 s | 17 |
| Text that the PDFs have | 7.4 s | 83 |
| All pages in one PDF, `--ocr-all`, text | 25.3 s | 24 |

## 2026-12-24: rules that turned pages upside down (machine A)

The finder of PR 68 gives thin rules as lines more often, such as those of a chart. The reader is sure of
their rows of dashes, and as sure upside down. On one of 1,111 test pages, a chart's rules decided the
turn, and the page was read from its foot to its head. The rules also came out as text.

- **Only lines with a letter or a digit tell which way is up.** Leaving out single marks instead, also
  in lines with letters, took errors on 469 turned small pieces from 29.0 to 31 or 32%: a full stop or a
  hyphen in a word does help.
- **Lines of nothing but dashes are left out**, unless the words come from the PDF itself. On 1,350 pages
  of the training documents there were 351 of them, where the PDFs have dashes at 7 places. With the
  finder of PR 63 there were 39. About 30 lines of dashes with a few other characters stay, since some
  are real, as in "------- 2024-25".

1,155 pieces of a few words from the training documents, on which I drew rules, a box or a row of dots,
the mean of the pieces' own error rates:

| Drawn on them | Finder of PR 63 | of PR 68, before | after |
| --- | --- | --- | --- |
| one rule below | 1.9% | 1.5% | 1.5% |
| one above | 2.9% | 2.6% | 2.6% |
| above and below | 2.0% | 3.2% | 2.2% |
| two below | 2.6% | 2.8% | 2.4% |
| six below | 3.0% | 55.9% | 3.4% |
| a box | 10.8% | 11.4% | 11.5% |
| a row of dots, which is read as text | 25.0% | 25.4% | 25.4% |

Other small pieces stay the same or get slightly better (469 turned ones 29.0 to 28.7%). Of the pairs of
lines in `train/read_order.py --split test --pages 12`, 727 of 35,801 are torn and 33 in the wrong order,
where it was 733 and 40.

Whole pages stay the same: 0.441% errors on 125 modern pages and 0.205% on 95 of old books, and in
`train/read_columns.py` 211 steps back, and 1.50% on 147 pairs, where main (0e0e69d) has 1.48% on the same.

## 2026-12-24: typed letters, numerals and marks in lists, and memory (machine A)

The benchmark of 0e0e69d named three kinds of old scans that were still read across. We made pages of
these kinds ourselves, and `train/read_columns.py` now measures them too: 117 pairs of old book pages
with more space between their lines, and 120 made lists in two columns. All with the finder of PR 68:

| Text that differs | v0.1 | 0e0e69d | now |
| --- | --- | --- | --- |
| 149 pairs of pages side by side | 1.55% | 1.45% | 1.49% |
| 117 pairs with wide line spacing | 9.19% | 8.47% | **1.84%** |
| made lists that end in Roman numerals | 26.37% | 24.59% | **1.16%** |
| made lists that end in stars and question marks | 65.09% | 65.09% | **2.69%** |
| Steps back on 48 index pages | 804 | 211 | 211 |

- **A space as wide as two usual steps can lie within columns of running text.** Before, 2.5 heights of a
  line ended the columns, and a typed letter has that between two paragraphs. The same for all columns,
  not only for running text, lost 5 of 253 tables in modern PDFs.
- **Roman numerals, stars and question marks end an entry like numbers do**, and a third of the rows is
  enough. But then each of the columns has to look like entries. With two of them, as before, some tables
  of papers became lists.
- **A title above a list doesn't hide its gutters.** Leaving such lines out for all stretches, and not only
  for lists, lost 4 of 147 tables in papers.
- The lines of a typed letter stay in one block, so plain text has no empty line after each of them.

Modern PDFs: 287 of 11,706 pairs of lines torn (285 before) and 17 in the wrong order (18). On 97 test
documents, 88.4% of the lines have the right kind, as before, and 64.4% of 104 tables have no mistake, as
before. Of all 253 tables, two fewer are found whole. Old books: 0.208% errors, 0.205% before.

**Memory.** There is now one page buffer more than workers, not two. A page that waits and one on its way
don't need one each: the page source is fast enough. Unproved builds, peak:

| Pages | Before | Now |
| --- | --- | --- |
| a paper of 15 pages with one worker | 54.6 MB | 51.2 MB |
| one of 33 pages with one worker | 58.2 MB | 54.6 MB |
| the 33 pages with four workers | 169.4 MB | 165.9 MB |

The time is the same, 2,378 and 2,382 ms with one worker, 1,656 and 1,653 ms with four.

Tried and left out:

- One workspace for all three networks. It saves as much again with one worker, and 14 MB with four, but
  takes 3% more time.
- Reading only the doubtful words of a line again, and not all of it. It saves 10% of a page's time, but
  the errors on clean made lines go from 0.72 to 0.73% or more, and that gate is only just met.
- A better choice of the lines that the careful reader gets. Now a line needs one character below 0.9, and
  that is 30% of modern print. Rules that also use all doubtful characters, how unusual the letters
  around them are, and a model of boosted trees on 21 such numbers need 25% for the same errors, or 20%
  for 1% more of them. That is 3 to 4% of a page's time, too little for another rule.

## 2026-12-24: two typed letters whose lines stand at different heights (machine A)

`train/read_columns.py` now also makes 120 pairs of typewritten letters in one image. Each letter has its
own space between lines, starts at its own height, and may end early. With the finder of PR 73:

| Text that differs | v0.1 | v0.2 | now |
| --- | --- | --- | --- |
| 120 pairs of made letters | 2.76% | 1.16% | **0.53%** |
| 80 pairs of pages with wide line spacing | not measured | 1.93% | **1.55%** |
| 98 pairs of pages side by side | not measured | 2.36% | 2.36% |
| 120 made lists | not measured | 1.85% | 1.85% |
| Steps back on 48 index pages | not measured | 208 | 208 |

- **Bands whose lines stand in turn can start a stretch of columns.** If all lines of the left letter stand
  between those of the right one, no band has two lines, and so none has a gutter of its own.
- **The space within columns depends on each column's own usual step**, not on the one of the whole page.
  One letter can have twice the step of the other.
- **On a typewriter, a wide space is no gutter.** All its spaces are wide, and some line up by chance.

The first two hold only for columns of running text with mostly even steps. Without that condition, they
put running feet at the end of the left column, and fewer of 230 tables in papers were found whole: 45.2
instead of 48.3%. With it, it is 48.3% as before. Modern PDFs: 305 of 11,711 pairs of lines torn and 16 in
the wrong order, as before.

## 2026-12-24: letters of sideways text (machine A)

30 of our 33 test papers from arXiv had stray letters on their first page: the finder takes a few letters
of the stamp in the margin for lines, and the readers see an O, an N or a bracket in them. They landed in
the middle of the abstract. v0.1 and v0.2 have this. On 569 pages of our 187 test PDFs:

| | v0.2 | now |
| --- | --- | --- |
| Lines of up to three characters on sideways text | 125 | **25** |
| arXiv papers with such lines | 30 | **2** |
| Other lines left out | | 5, all of them in pictures or on text that is drawn as a picture |

- **The ink above and below gives such a line away**: it goes on in letters as wide as this one, close to
  each other, and the paper beside them is empty. `docs/PIPELINE.md` has the details.
- **Lines with a digit stay**, and half of the spaces between the letters have to be narrower than 0.15 of
  the line's length. With 0.2 and digits, a narrow column of a table lost two of its numbers.
- Another draw of 875 pages of the same PDFs loses 48 lines, of which 41 are on sideways text and 7 in
  pictures, one of them a part of a logo. 700 pages of old books lose none of their 21,502 lines.

The time is the same: 2,317 and 2,345 ms for a paper of 15 pages, 6,472 and 6,504 ms for one of 33 (unproved
builds, best of four). Sideways text itself still isn't read.

## 2026-12-25: the memory of the other languages (machine A)

A line of names in an English paper can look like another language, and is then read by those readers
too. That loads their models, which v0.3 doesn't have. The largest is the language model with 4.6 MB: its
file and the parsed model were in memory at the same time, and each backoff took 4 bytes.

| Highest memory of the proved engine with one worker, in MB | v0.3 | with the languages | now |
| --- | --- | --- | --- |
| English paper, 33 pages | 53.4 | 67.4 | **60.5** |
| English paper, 15 pages | 45.3 | 59.1 | **52.7** |
| German leaflet, 14 pages | | 51.5 | **46.9** |
| Old book, which needs no other language | 53.0 | 53.2 | 52.6 |

- **Exact sizes for the vectors, and one byte for each backoff**, bring 4 MB.
- **Reading the file part by part** brings 1 to 3 MB more.

The text is the same, and so is the time.

## 2026-12-25: minus signs in tables (machine A)

One in ten negative numbers lost its minus sign, mostly in cells of tables, and with full confidence. All
versions up to 0.3 have this. The finder's box starts at the digits. The sign is then at the very edge of
what the readers see, where they take it for a part of a neighbour, or outside of it.

| `train/read_signs.py` | before | now |
| --- | --- | --- |
| Signs lost, 251 pages used for tuning (`--split train`) | 242 of 2,375 (10.2%) | **24 of 2,375 (1.0%)** |
| Signs lost, 61 other pages | 36 of 615 (5.9%) | **17 of 615 (2.8%)** |
| Numbers with a sign that the PDF doesn't have, same pages for tuning | 107 of 16,832 | 114 of 16,833 |
| The same, 61 other pages | 23 of 3,574 | 23 of 3,574 |

- **A line now reaches to the end of a dash right beside it**, which is looked for in the finder's image
  (`src/dashes.rs`). It does so at both ends, so many hyphens of broken words come back too.
- **Where the dash was told the reason.** With at least 4 columns of the readers' input before it, 1 to 2%
  were lost, with fewer 43 to 94%, and nearly all of those that began outside.
- **Most of what is left on the 61 pages, 11 of 17, is in formulas**, such as an exponent.
- **The numbers that newly got a sign do have one on the page.** In one chart it isn't in the PDF's text,
  and in formulas such as "1.76 - 0.72i" it stands before the number with a space.

| Errors | before | now |
| --- | --- | --- |
| 125 pages of modern PDFs (`read_pdfs.py --first 2`) | 0.443% | **0.437%** |
| 95 pages of old books (`read_scans.py --page 1`) | 0.201% | 0.201% |
| 1,217 images of 1 to 8 characters | 4.87% | 4.91% |
| 868 small images | 1.00% | 1.00% |
| Tables found with the right rows and cells (`train_structure.py test`, F) | 0.940 | 0.940 |
| Torn pairs of 35,824 in reading order (`--split test --pages 12`) | 744 | 744 |

A page takes the same time: 98 to 104 ms before and 99 to 101 ms now, for the plain build on one core.

## 2026-12-25: single lines of names on English pages (machine A)

On an English page, a line that looks like another language was read again by the readers of those, and
their text was taken if they were surer. Mostly these are lines of names, but also formulas. On 264 of our
English training PDFs, up to 12 pages of each, that is 1,156 lines. Compared with the PDFs' own text:

| Which of these lines take the new text | Better | Worse | Wrong characters in the lines that differ |
| --- | --- | --- | --- |
| All, if the readers are surer | 35 | 39 | 628, then 647 |
| Only lines with 70% letters, no raised or lowered digits | 19 | 17 | 376, then 374 |
| **Only lines with 70% letters, if nothing but letters and spaces changes** | **14** | **10** | 225, then 221 |

- **The other readers know more accents** (Nørgaard, Käpylä, Křenek, Karakuş), **but are worse at raised digits
  and formulas.** In five of the ten worse lines, it's the PDF's own text that lacks an accent, as in
  RUHR-UNIVERSITAT.
- **Single lines do as well without the language model** of the other languages. So it is only loaded
  for a page in one of them, or if a quarter of a page's lines are. Of 80 English PDFs, 4 load it now, and 56 did.
- That brings the memory back to what v0.3 took. One worker, proved engine: 53.6 MB instead of 60.5 for the
  paper of 33 pages, and 45.6 instead of 52.7 for the one of 15 pages.

Pages that are in another language as a whole read as before.

## 2026-12-25: less memory for each worker (machine A)

Version 0.5 takes 74 MB with one worker on the benchmark's pages, where the goal is 64. The heaviest page
of a paper, full of small text, had 49 MB in use: 10 for the line finder's results, 8 for its input, 9 for
the language models, 7 for the readers' work, 4 for the page and 4 for a cleaned copy of it.

| Highest memory of the proved engine, in MB | v0.5, one worker | now | v0.5, 4 workers | now |
| --- | --- | --- | --- | --- |
| English paper, 33 pages | 66.9 | **50.1** | 174.8 | **129.4** |
| Its heaviest page alone | 52.7 | **40.7** | 71.4 | **61.8** |
| English paper, 15 pages | 46.1 | **37.0** | 130.3 | **101.9** |
| Old book | 52.5 | **45.2** | 114.8 | **98.7** |
| German leaflet, 14 pages, with the careful reader | 48.1 | **37.4** | 122.2 | **97.0** |

- **The finder's input stays in bytes** (`Shades` in `src/tensor.rs`), and only the rows that the first layer
  needs become `f32`. **Its output goes on in parts**, a few rows at a time (`Net::run_by_rows`), so it's
  never there as a whole. On the heaviest page, both together bring 7.6 MB in a build with `rustc`.
- **A language model keeps one start for 16 strings** and the number of children of each in a byte, not a
  start of 4 bytes for each string. That brings 3.2 MB if both English and the other languages are loaded.
- **A page's buffer goes back once its lines are found**, after about a third of the time, and the next page
  arrives in it. So 4 workers need 3 buffers, not 5. Word and HTML files get pictures cut out of the page at
  the end, so for these it stays as it was.

The text is the same on these five sets, and so are 140 files in seven formats, made from five other PDFs
with one and with four workers. The time is the same with one worker. With four it's 1 to 2% more in these
runs, no more than the noise: the same comparison of two builds with `rustc` gave 0 to 3% less. In turns
with v0.5, proved engine, median:

| Time in s | Runs | v0.5 | now |
| --- | --- | --- | --- |
| English paper, 33 pages, one worker | 9 | 4.20 | 4.26 |
| English paper, 15 pages, one worker | 9 | 1.59 | 1.58 |
| Old book, one worker | 9 | 1.09 | 1.08 |
| English paper, 33 pages, 4 workers | 25 | 1.11 | 1.13 |
| English paper, 15 pages, 4 workers | 120 | 0.45 | 0.46 |
| Old book, 4 workers | 9 | 0.30 | 0.30 |

## 2026-12-25: no careful reader for single lines of names (machine A)

Since the languages of Europe have a careful reader, English pages used it too, for single lines that look like
another language. Mostly these are names in lists of references. On the first 12 pages of 405 PDFs that we
train with, that is 1,171 lines:

| These lines are read again | Better | Worse | Wrong characters in the lines that differ | Time |
| --- | --- | --- | --- | --- |
| By both readers for the languages of Europe | 46 | 14 | 331, then 290 | 4.4 s |
| **Only by the fast one** | 45 | 13 | 278, then 229 | **3.3 s** |

- **The careful reader brings nothing here**, so now only pages in one of these languages use it. It's also
  loaded only then.
- **Three papers with many such lines take 3 to 6% less time**: 2.25 s instead of 2.32, 1.32 instead of 1.39,
  and 1.83 instead of 1.95 (one core, build with `rustc`, median of 15 runs in turns). Most papers take the same.
- **Old English books stay the same.** On 380 pages in four sets (`read_scans.py --page 0` to `3`), one page got
  one wrong character more, and one got one less.
- **Few English pages are read twice as a whole.** In 2 of the 405 PDFs, one page was taken for another
  language and read again by its readers.

## 2026-12-25: stains and shadows are no pictures (machine A)

On old scans, Word and HTML files got pictures of nothing: of stains, of the shadow in the fold, and of the
print that shines through from the other side. On 480 pages, one from each of 480 books, about 45 had one.
Their ink is much paler than a picture's. So now a picture has to have a mean level of 1.5 or more in the
tiles of its ink (`Tiles`, from 1 to 15), and of 2.5 if it touches the edge of the page.

| Pictures found on two pages each of the other books, 757 pages | before | now |
| --- | --- | --- |
| Real ones, of which one is a table | 55 | 55 |
| False ones, told by eye | 97 | **8** |

- **All 89 that went are false.** The 8 that stay are mostly print from the other side that is nearly black.
- **Modern PDFs lose pale backgrounds**: on 4,255 pages of 405 PDFs, about 118 of 2,041 pictures go. Of the
  109 that I looked at, nearly all are ornaments, colored fields or parts of a dark background. But a few
  are pictures, such as a world map in pale colors, a logo and the photo on a cover.

## 2026-12-25: a careful reader for Hindi and Marathi (machine A)

`models/devanagari/careful.ntr` reads the lines again that have a doubtful character, as for the other
languages. `train/read_hindi.py` gives the errors, in percent of the characters on pages that training never
saw. The columns to the right send fewer lines to it, with another `UNSURE` in `src/read.rs`.

| Pages | Without it | **Below 0.9** | Below 0.8 | Below 0.65 | Below 0.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hindi, 68 of papers | 1.05 | **0.75** | 0.82 | 0.94 | 0.99 |
| Hindi, 109 of old books | 2.83 | **2.20** | 2.26 | 2.40 | 2.57 |
| Marathi, 99 of papers | 0.73 | **0.44** | 0.53 | 0.66 | 0.69 |
| Marathi, 75 of old books | 4.71 | **3.94** | 4.06 | 4.30 | 4.55 |

- **These pages take about half as long again**: 34 pages of papers took 7.8 s instead of 5.3 with
  `build/netra-proved` on one core, the best of 5 runs in turns. Memory rises by 1 to 5 MB, to 47 and 51 MB.
- **Fewer lines save little and cost accuracy** at every step, so the threshold stays at 0.9.
- **Nothing changes elsewhere.** 146 of 146 English pages give the same text, and the scores stay at 0.0398 on
  OmniDocBench and at 3.26% on BHL.

## 2026-12-26: the formula reader with random weights (machine of the formula thread)

`python bench/formula.py build/formula` writes readers of each size with random weights, whose end never
wins, and `bench/run.sh formula build/formula/*.ntr` reads pictures of formulas for so many tokens, the best
of 7 runs, on one core of the 4-vCPU Xeon, with an unproved build (8-bit layers with the slower kernel of
`pairs.rs`). A CPU training ran on two other cores at the time. Milliseconds a picture:

| Reader | inline 48x400, 15 tokens, alone | 20 together | display 96x800, 60 tokens, alone | 3 together |
| --- | ---: | ---: | ---: | ---: |
| xs, f32 | 1.9 | 1.2 | 8.9 | 6.5 |
| s, f32 | 13.4 | 6.9 | 58.0 | 35.3 |
| s, 8 bits | 12.4 | 5.5 | 54.6 | 33.0 |
| m, f32 | 36.2 | 19.6 | 152.4 | 92.6 |
| m, 8 bits | 31.1 | 16.9 | 141.2 | 82.2 |

- **One formula alone is bound by memory**: s reads 15 MB of f32 weights for each token, 0.6 ms. Read together,
  20 formulas share each reading, and a token costs 0.15 to 0.22 ms each.
- **The encoder and the keys of the map** are the first step: 3.4 to 4.7 ms for an inline picture with s, and
  13 to 15 ms for one that stands alone.
- **A page of a math paper**, with 30 inline formulas and 5 alone, would take about 0.4 s with s and 1 s with m.
  Not measured yet: proved builds, whose 8-bit kernel is faster, and real formulas, which end earlier.
## 2026-12-26: networks for regions and tables, with random weights (machine B)

Nothing changes in the engine that ships, since these networks aren't trained. What they will cost, with 8-bit
weights on one core (`build/network-proved MODEL 1088 800` for pages, `512 1088` for tables):

| Network | Weights | Multiply-adds | AVX2 | AVX-512 VNNI | Memory for images |
| --- | --- | --- | --- | --- | --- |
| page-s | 0.66 M | 1.9 G | 34 ms | 23 ms | 38 MB |
| **page-m** | 1.69 M | 4.8 G | **80 ms** | 47 ms | 53 MB |
| page-l | 4.85 M | 14.5 G | 208 ms | 116 ms | 70 MB |
| grid-s | 0.42 M | 1.6 G | 33 ms | 23 ms | 45 MB |
| **grid-m** | 1.25 M | 4.4 G | **77 ms** | 47 ms | 65 MB |
| grid-l | 3.50 M | 11.4 G | 177 ms | 100 ms | 103 MB |

- **A whole page of a paper takes 53 to 62 ms more** with page-m (`build/page-proved`, the stage "look", two pages),
  where 0.6 needs 55 and 99 ms for the rest. These pages have few lines.
- **A first page-m took 88 ms.** With 80 channels in place of 96 on the way back up, and one block in place of two at
  the end, it is 80. One layer at the coarsest stage that sees whole rows and columns costs next to nothing.
- **Votes cost time if the network is sure of nothing.** With random weights, taking the boxes from the maps took 350 ms,
  as all cells voted for all kinds. With scores as at the start of the training, it isn't measurable.
