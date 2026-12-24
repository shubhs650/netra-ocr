# Decisions

One line of reasoning each, newest last.

| Date | Decision | Reason |
| --- | --- | --- |
| 2026-12-24 | The engine is one crate, `netra`, and each program is a root file that uses it | Both compilers build it with one short script and no package manager |
| 2026-12-24 | No `unsafe` in the engine | Array chunks already remove most bounds checks, and M6 has less to prove |
| 2026-12-24 | The weights file holds the layers too, not only the numbers | Models can change in training without a change to the engine |
| 2026-12-24 | Feature channels in blocks of 8, with each block's pixels side by side | Together with a tighter kernel, this took depthwise layers from about 12 to 23 G multiply-adds/s; the matrix kernel is as fast either way |
| 2026-12-24 | Matrix kernel of 6 rows by 16 outputs | As fast as 5x16 and 4x24 in a trial, and it fits outputs in blocks of 8 or 16 |
| 2026-12-24 | Padding comes from margins of zeros in memory | Inner loops need no edge cases |
| 2026-12-24 | No batch dimension; each line runs at its own width | One thread gains nothing from a batch of lines, and no work goes to padding |
| 2026-12-24 | A separate kernel for the first layer | Without gathering windows for the matrix kernel, it takes 3.5 ms a page and not 4.7 |
| 2026-12-24 | Fixtures with PyTorch's results are in the repository (under 1 MB) | Tests need neither Python nor PyTorch |
| 2026-12-24 | Weights are checked with CRC-32 | Python has it built in; it guards against damage, not against an attacker |
| 2026-12-24 | Large images run in strips of 8 first-layer rows, not layer by layer | The draft line finder went from 35 to 27 ms and from 50 to 10.5 MB, and scales better over cores; strips of 4 or 16 rows were as fast |
| 2026-12-24 | The page source is Python with `pypdfium2`, not C++ | PDFium does nearly all its work either way, and there is nothing to compile; starting up costs about 0.05 s |
| 2026-12-24 | Child processes open the PDF and render, and the parent watches them | A crash or a hang in PDFium costs one page, not the document |
| 2026-12-24 | A text layer is not used if images cover half of the page | It is then most likely another engine's OCR of a scan |
| 2026-12-24 | Workers put pages in order themselves, under a lock | Needs no extra thread, and the output can't depend on how many there are |
| 2026-12-24 | Reading order starts from the tallest stretch with a gutter, not from the top of the page | On 80 generated pages with 5,567 true lines, lines that don't follow the one before them went from 896 to 257, mostly labels in figures |
| 2026-12-24 | Pixel steps use integers, and float steps a fixed order of operations | Python, Rattle and rustc then give the same bits, so one text file of checksums tests every step |
| 2026-12-24 | The page is never rotated; its turn and slope only change where crops are sampled | Lines are resampled once, not twice, and an upright page costs nothing extra |
| 2026-12-24 | The slope comes from how ink changes along rows, not from the ink itself | Table rules have no such changes. In a trial with 100 made-up pages, wrong quarter turns fell from 2 in 40 to none |
| 2026-12-24 | The slope's score is added up over windows of 256 px | Summed over the whole width, lines of one column matched the next column's at a wrong slope, and the worst error was 1.2 degrees and not 0.35 |
| 2026-12-24 | Upside-down pages are found by the reader's confidence | It costs nothing on upright pages, and needs no model of its own |
| 2026-12-24 | A worker without a page reads lines of another worker's page | A single page takes about half the time on 4 cores, and pages still come first, so throughput doesn't suffer |
| 2026-12-24 | A page's ink and lines stay in one place behind a read-write lock, which workers share | Helping needs no copy, no `unsafe` and no new memory for each page |
| 2026-12-24 | A language model of character strings helps with doubtful lines; it is a table of 0.8 MB, not a network | On 4,070 made lines with the first weights, using it on every line took errors from 2.38% to 1.44%. Half the table gave 1.54% at a setting where the full one gave 1.50% |
| 2026-12-24 | It keeps up to 16 texts, and drops those 5 below the best | As accurate as with a limit of 7, with 3.0 texts kept on average and not 4.2; 8 texts gave 1.49% and 32 gave 1.43% |
| 2026-12-24 | Lines with a mean confidence below 0.6 are left out | On 150 made pages, leaving them out cost fewer errors than keeping them, for every length of text |
| 2026-12-24 | Pages turn over below a mean confidence of 0.9 | On 100 made pages in four turns each, upside-down text never read with more than 0.86, and one page of 400 was turned wrong |
| 2026-12-24 | The int8 kernel is a crate of its own in `int8/`, which `src/` uses only in a proved build | `rustc` can't build contracts, and an unproved build would run the slow reference |
| 2026-12-24 | The int8 kernel takes 6 rows by 16 outputs, and one half of the outputs at a time | It loads fewer weights than taking a row's two halves in turn, and was up to 9% faster |
| 2026-12-24 | Its inputs lie in blocks of 8 with rows 8 bytes apart, not in groups of 4 | That is how tensors hold their channels, so nothing has to be repacked, and it is as fast |
| 2026-12-24 | Its inputs have all 8 bits | With 7 bits, one instruction could serve two groups of inputs, but a trial in C was only about 11% faster |
| 2026-12-24 | `int8::Panel` checks weights once, when a model is loaded | The kernel's contract needs those limits, and then code without contracts can call it |
| 2026-12-24 | Proof builds use Rattle's own Bazel rules, from the prebuilt toolchain's source | They hold the steps that lead to a verdict, and need no setup but Bazel itself |
| 2026-12-24 | Only the matrix layers have 8-bit weights; images stay in `f32` between layers | Each such layer stands alone, so the other layers and their tests don't change. Going to bytes and back takes about a quarter of such a layer's time |
| 2026-12-24 | Weights are turned into 8 bits after training, with 48 made pages to find the ranges | Errors on made pages changed by -0.02 to 0.06 points, where 0.1 is allowed, so training with 8 bits in mind isn't needed yet |
| 2026-12-24 | Layers with fewer than 32 inputs or 9 outputs keep `f32` weights | There, going to bytes and back takes as long as the kernel saves |
| 2026-12-24 | One weights file for all builds, and a 16-bit kernel where the proved one can't run | Two files could drift apart. The 16-bit kernel takes a page from 141 to 126 ms, and the proved one to 106 |
| 2026-12-24 | No AVX-512 for now | Unproved Rattle builds can't use it. With `rustc` and `f32` it took a page from 137 to 97 ms, so a proved AVX-512 kernel is worth a try later |
| 2026-12-24 | The benchmark has a folder of its own, `benchmark/`, and keeps pages, answers and rival output under `~/netra-bench` | Benchmark data and rival output must not reach `train/` or the repository |
| 2026-12-24 | OmniDocBench is scored on its text blocks, with the labels of version 1.0 and the current images | The published edit distances are for blocks. Version 1.0's own images have pages at 72 dpi, on which Tesseract makes about three times as many errors as published |
| 2026-12-24 | Each engine reads those blocks twice, as cut and with a margin of 150 pixels, and counts with its better score | Indra drops text that touches the edge of an image: 0.16 as cut, 0.05 with a margin, on 300 blocks |
| 2026-12-24 | PP-OCRv6 runs in RapidOCR, one line at a time and without its check for upside-down lines | The fastest setup of those tried on one core, and as accurate |
| 2026-12-24 | The finder's scale follows the size of the text, which comes from the strips that also give the slope | Errors on 198 made pages went from 13,843 to 11,382 characters, and on a scanned handbook page of small tables it found twice as much text. Two passes at different scales were 2% better still, but cost a second run of the finder |
| 2026-12-24 | The turn whose characters have the most confidence above 0.6 wins | The plain sum of confidences chose a scan's wrong turn, because it gave longer lines of junk |
| 2026-12-24 | `read_pages.py` compares table cells that were read as one line with their joined text | They are in reading order, so this isn't an error. All results before commit e4c2fea count them as missed |
| 2026-12-24 | A second proved kernel for AVX-512 VNNI, in place of "No AVX-512 for now" | It takes a page from 87 to 56 ms, and rivals use VNNI too. AVX2 stays the main target |
| 2026-12-24 | It takes 6 rows by 32 outputs | In C, 12x16 was held back by its loads, and 12x32, 14x32 and 8x48 were 5 to 10% faster, which is about 1% of a page. The rows stay as they are |
| 2026-12-24 | One program for each kind of CPU, and `ocr` picks | A proof with AVX-512 code holds only on such CPUs, so it can't cover one program for both kinds |
| 2026-12-24 | The int8 kernels take no biases | The engine adds them as `f32`, and copying start values cost 13 ns a call, a sixth of a call with 128 inputs |
| 2026-12-24 | Real lines for training come from Internet Archive scans of books that Project Gutenberg has typed and proofread | Made lines can't show everything that old print and scanners do, and this text is free of an OCR engine's errors |
| 2026-12-24 | A larger second reader for lines with a character below 0.9 confidence | With the first weights, the 23% of real old print with such a character held 72% of the errors, and the least confident 30% of clean made text held 86%. A line's least confident character finds errors as well as the best path's whole probability does |
| 2026-12-24 | Real scans are compared line by line with the best-fitting part of the proofread book, and running titles count apart | That text has no page breaks, and has footnotes and captions in other places, so a comparison of whole pages would count those as errors |
| 2026-12-24 | Layouts are tested on born-digital PDFs drawn as images, and not with the PDFs' tags | Each character's place is known, so missed text and the order can be counted on real pages without anybody labelling them |
| 2026-12-24 | Lines that run on into the next column are cut after they are read | The reader already gives each word's place, so it costs nothing, and the finder's map often has no gap there |
| 2026-12-24 | A depthwise layer, the 1x1 convolution after it and an addition run as one step, tile by tile | Their images stay in the first-level cache. The finder took 10 to 16% less time, and the bits are the same. `Net`'s interface doesn't change |
| 2026-12-24 | Depthwise layers and the first layer have kernels for the models' windows, with the window as constants, and a plain loop for all others | Rattle unrolls only loops with constant bounds. The new kernels are 1.2 to 1.8 times as fast |
| 2026-12-24 | A depthwise window of 1x15 runs as three windows of 1x5 side by side | Rattle doesn't unroll a loop of 15 taps, and that kernel made 38 G multiply-adds a second, not 50 |
| 2026-12-24 | Decoding goes through the scores block by block of classes, not step by step | They lie in memory that way. Decoding takes half the time, and gives the same bits |
| 2026-12-24 | The first layer takes 5 pixels by 16 outputs | With 6, one sum has no register left beside the zero of the ReLU, and goes through memory |
| 2026-12-24 | `quantize` and `store` stay in plain Rattle for now | Four other ways to write them were slower. An `asm fn` with floats needs a proof about NaN and rounding, and would save at most a fifth of the reader's time with VNNI |
| 2026-12-24 | The language model learns from journal articles and the Federal Register of 2026 too, and keeps 300,000 strings, not 200,000 | It took signs, references and names of genes for errors, since the books and rules hardly have them. Now it corrects more than it spoils on modern pages too, and old books don't get worse |
| 2026-12-24 | Two readers and the language model choose a doubtful line's text together, from up to four | With both readers half trained, on 800 lines of each kind: 1.08% wrong and not 1.20% on clean made lines, 3.79 and not 4.35 on damaged ones, 0.25 and not 0.27 on old books, 1.52 and not 1.62 on modern PDFs. More texts from the beams gained 1% more, which isn't worth their time |
| 2026-12-24 | Shubham raised the target for old print: fewer errors than Indra Tiny on the same BHL pages, and not 6.2% | 6.2% was the error of Indra 1.1.2, and Indra Tiny makes 5.7% today |
| 2026-12-24 | Two stretches of ink are enough to tell the text's size | On images with 4 to 7 of them, nine in ten estimates were within 15% of the truth, and without one the finder missed small print |
| 2026-12-24 | A page is turned upside down only if a sum of confidences over at least six lines says so clearly | The mean confidence of one word or of a photo's "lines" is often higher upside down by chance |
| 2026-12-24 | The finder's truth is the middle half of each line's height, as the share of each half cell that it covers | Soft edges say where a line is to less than a cell, and lines set close together stay apart |
| 2026-12-24 | Made lines that keep less than half of their print are not used | Nobody could read them, and a reader that must guess learns to be sure of junk |
| 2026-12-24 | Real lines and pages of modern print come from born-digital PDFs, whose own text says what is printed | It is exact and free, with every layout that people publish. An earlier reader leaves out fonts that name the wrong characters |
| 2026-12-24 | Those PDFs were all first published in 2026 | The public benchmarks were made before, so none of their pages can be among them |
| 2026-12-24 | In the finder's pages, words that a PDF draws as curves don't count, but only if the earlier models can read them | Without that, the finder would learn that labels in drawings are no text. What can't be read stays an example of what is no text |
| 2026-12-24 | One in 30 lines that the reader learns from is old print in French, German, Latin, Italian, Spanish, Portuguese or Dutch, and so are 5 in 100 made lines | Other languages are for Phase 1, and nothing else is built for them. But the old-print target counts such pages, and English texts quote them. The reader made 1.4% errors on such lines, where English old print had 0.3% |
| 2026-12-24 | The int8 kernels end with scaling, the addition, the ReLU and the store, and the proof covers these too. This replaces the earlier choice to keep `store` in plain Rattle | A kernel that ends with them takes 1 to 6 ns more, and a function of its own took 14 to 17. A page takes 1 to 3% less time with AVX2, and 3 to 4% less with VNNI |
| 2026-12-24 | A NaN becomes the lower limit, 0 or minus infinity, in every kernel | That is what the CPU's instruction for the greater of two numbers does, so it costs nothing, and all programs then agree on every input |
| 2026-12-24 | `f32` becomes bytes in a proved function only with AVX-512, and only for 128 pixels or more after a depthwise layer | For AVX2, plain Rattle is as fast. In shorter runs, 512-bit code slows the 256-bit code around it by more than it saves |
| 2026-12-24 | The page source declares PDFium's functions itself, and takes only the library from `pypdfium2` | Importing the package took 35 ms, as long as drawing a few pages |
| 2026-12-24 | The page source adds a drawing process whenever the engine has read all that was sent, up to `--cores` | A scan can take three times as long to draw as to read, and a digital page a quarter. The pipe shows which it is |
| 2026-12-24 | The engine decodes a scan itself if the page is nothing but one JPEG image, and only its grey component | PDFium also decodes the colors, mixes red, green and blue, and scales those. That takes 47 ms for a color page at 300 dpi, against 13. PDFium still draws every page that has anything unusual, such as other objects, a mask or a turned image |
| 2026-12-24 | Such a page has no more dots per inch than its image | Enlarging adds nothing, and costs time. A 100 dpi scan takes 26% less time, with the same errors |
| 2026-12-24 | Progressive JPEG, JPEG 2000, CCITT and JBIG2 stay with PDFium | Office scanners rarely write the first. The others would each need a decoder of its own, and JPEG 2000 is a large one |
| 2026-12-24 | Running heads, footers and page numbers are found by points for 27 properties of a row, on each page alone | A network would need labels and time. Comparing pages would find a few more, but a page's result would have to wait for the next pages |
| 2026-12-24 | They stay in the text, JSON and hOCR, and only the format `body` leaves them out | Leaving out text that somebody needs is worse than keeping a page number |
| 2026-12-24 | Dark boxes with light text are painted over before the page is cleaned, by their exact pixels | The finder missed such lines, so turning round the light and dark of a line that it found was not enough. Turning round whole tiles leaves black edges |
| 2026-12-24 | An area only counts as a box if it ends sharply toward something lighter | Without that rule, 38 of 80 pages with made-up shadows were taken for boxes, and those had seven times as many wrong characters |
| 2026-12-24 | The page source turns a page upright before it asks PDFium for the text | PDFium sorts lines by their place on the page, and gave those of text that reads downwards from last to first |
| 2026-12-24 | If a PDF can't be opened, the page source sends the reason through the pipe, and only the engine writes it | Both used to write a message, and the second one was no help |
| 2026-12-24 | Only the format `body` joins words that a line's end splits. `text`, JSON and hOCR keep the printed lines | Whoever wants the body wants to search it or read on, and the others may want to find a word where it stands |
| 2026-12-24 | The language model decides whether a hyphen stays | It is loaded anyway, and does it wrongly in under 2% of the cases, against 8% for dropping them all. A word list would be larger and know fewer names |
| 2026-12-24 | The first reader is the `tall` design, not `base` | It costs the same, and keeps the height of the letters for longer. With all the data, it made 0.27% errors on old print and 1.60% on modern lines, where `base` with the first data had 0.65 and 2.60. The two were not compared on the same data to the end |
| 2026-12-24 | Rows of five or more dots get the label "....", in training and in scores | They stand 1.7 columns apart, and CTC needs two for each repeated sign, so exact labels pushed dots into the words beside them. Errors in the words of such lines went from 8.4 to 1.5% |
| 2026-12-24 | The reading order is measured by pairs of lines from one sentence, against the PDFs' own order | It needs no labels, and a sentence has one right order, while that of blocks such as notes and figures is a matter of taste |
| 2026-12-24 | The careful reader reads lines with a character below 0.9 in confidence, as before, and the weights for choosing a text were fitted again | With the final readers, 0.7 gives 3% more errors and reading every line 2% fewer. Of 2,000 lines of each kind, one half chose the weights and the other confirmed them |
| 2026-12-24 | A doubtful line isn't read again at other offsets | The mean of the careful reader's scores at two or three offsets had 1 to 2% fewer errors, and each one costs as much as the careful reader |
| 2026-12-24 | The gate for clean lines stays at 1%, though we miss it with 1.09% | One decorative font holds 29% of the errors. Leaving it out would pass the gate, but would be choosing the test after the result |
