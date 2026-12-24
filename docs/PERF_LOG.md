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
`build/netra --cores N --stats`. Best of 4 runs, of which the slowest took 18% longer:

| Workers | Time | Pages/s | Against perfect scaling | Peak memory of the engine |
| --- | --- | --- | --- | --- |
| 1 | 7.75 s | 5.2 | | 38 MB |
| 2 | 3.65 s | 11.0 | 106% | 65 MB |
| 4 | 1.89 s | 21.2 | 103% | 118 MB |

More than 100% can't be real. It comes from other tenants on the machine, so the table only shows
that no loss is measurable.

Steps of this page on one thread, `bench/run.sh page`, best of 20:

| Clean | Turn | Scale | Find lines | Fit boxes | Cut | Read lines | Decode | Whole page |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2.9 ms | 1.8 ms | 2.4 ms | 31.5 ms | 0.7 ms | 6.5 ms | 107.8 ms | 5.1 ms | 161 ms |

A single page, from starting the engine to its end, best of 6. Before this change, more workers made
no difference to one page:

| Workers | Time |
| --- | --- |
| 1 | 193 ms |
| 2 | 128 ms |
| 4 | 98 ms |

Cleaning and the line finder stay on one thread, which is about 40 ms of it.
