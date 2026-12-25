# Netra OCR

Netra reads printed English, Hindi, Marathi and 25 more languages, all of them European, from PDFs and
scans, on ordinary CPUs. It needs no GPU, no cloud and no machine learning library: everything after the page image
is written from first principles in Anthropic's [Rattle](https://github.com/anthropics/rattle) language.
Code and weights are Apache 2.0.

| | Netra | Indra Tiny | Tesseract 5.5 |
| --- | ---: | ---: | ---: |
| Pages a second on one core | 4.2 | 1.2 | 1.0 |
| Pages a second on four cores | 14.3 | 4.2 | 3.4 |
| Memory with one worker | 74 MB | 483 MB | 116 MB |
| Errors in modern print (OmniDocBench, edit distance) | 0.040 | 0.083 | 0.090 |
| Errors in old print (BHL, wrong characters) | 3.5% | 5.7% | 6.4% |

All engines read the same images on the same shared cloud machine with 4 virtual cores at 2.1 GHz. The
speeds are for Netra on AVX2, while the others could use the CPU's AVX-512. With that, Netra
reads 6.0 pages a second on one core and 22 on four. Several workers share the weights, so with four,
each takes 46 MB.
[The benchmark report](docs/BENCHMARK.md) has five more engines, the method, and where Netra loses: on
modern print PP-OCRv6 makes a quarter to a third fewer errors, at about an eighth of the speed or less.

## Use it

You need a PC with a CPU with AVX2 (most since 2013).

**On Windows**, unpack `netra-ocr-VERSION-x86_64-windows.zip`, and open a terminal in its folder. It has
its own Python and PDFium, so nothing has to be installed, and it never uses the network:

```powershell
.\ocr file.pdf --output new.docx
```

**On Linux**, Python 3.9 or later opens the PDFs with PDFium:

```bash
pip install "pypdfium2>=4.30"
curl -LO https://github.com/shubhs650/netra-ocr/releases/download/v0.5/netra-ocr-0.5-x86_64-linux.tar.gz
tar -xf netra-ocr-0.5-x86_64-linux.tar.gz
cd netra-ocr-0.5-x86_64-linux
./ocr file.pdf
```

It also reads a whole archive. This makes a Word file for each PDF in `scans` and in the folders inside
it, and `texts/report.csv` says how well each page was read. After a stop, the same command goes on
where it was.

```bash
./ocr scans --format word --output texts
```

| Option | What it does |
| --- | --- |
| `--format body` | Plain text without running heads, footers and page numbers, and with words in one piece that a line's end splits |
| `--format json` or `--format hocr` | Gives each word with its place and confidence |
| `--format word --output new.docx` | A Word document with headings, paragraphs, lists, tables and pictures. `html` gives the same as a web page, and `markdown` all but the pictures |
| `--format excel --output new.xlsx` | An Excel file with all tables, each on a sheet of its own, and with numbers that Excel can add up |
| `--format pdf --output new.pdf` | Makes the PDF searchable: the same file with invisible text in its place |
| `--report pages.csv` | Also writes a table with the quality of each page |
| `--language hi` | Reads all pages as Hindi, and `mr` as Marathi. Without it, each page itself tells its language |
| `--cores 4` | Uses this many cores. Without it, all of them |
| `--pages 1-3,7` or `--pages 5-` | Reads only these pages |
| `--ocr-all` | Reads the image of every page, even if the PDF has the page's text |

Without `--format`, the name of the output file tells: `--output new.docx` is enough for a Word document.
`./ocr --help` lists the rest, and [OUTPUT.md](docs/OUTPUT.md) describes the formats and exit codes.
Without `--ocr-all`, a page whose own text is sound isn't read from its image.

## How it works

1. PDFium opens the PDF in its own process and draws each page at 200 dpi.
2. The engine straightens the page and evens out its contrast.
3. A small network marks the lines of text, and each line is cut out, 32 pixels high.
4. A second network reads each line. Lines with a doubtful character are read again by a larger one, and
   a small language model helps to choose. Pages that aren't in English get other networks, which know 80
   more characters, or the shapes of Devanagari. The first lines tell, and also a single line in Devanagari.
5. The lines are put in reading order.
6. For Word, Markdown, HTML and JSON, small decision trees find headings, paragraphs, lists, captions and
   tables with their rows and columns. Photos, charts and drawings are found by the ink that isn't text.

Each core reads its own page. The networks are convolution-only, with 8-bit weights. All models for
English take 2.9 MB together, those for the other languages of Europe 6.1 MB more, and those for Hindi
and Marathi 2.8 MB. The [model card](docs/MODEL_CARD.md) says what they learned from.
[ARCHITECTURE.md](https://github.com/shubhs650/netra-ocr/blob/main/docs/ARCHITECTURE.md) and
[PIPELINE.md](https://github.com/shubhs650/netra-ocr/blob/main/docs/PIPELINE.md) have the details.

The matrix kernels are machine code with a proof that they compute the plain integer formula, which the
compiler checks. The engine in the release is also proved memory safe as a whole: no page image or
weights file, however damaged, can make it read or write out of bounds. The proofs don't cover PDFium,
which is why it runs in a process of its own, and they say nothing about how good the text is.

## Limits

- Only print in Latin letters and Devanagari, no other script and no handwriting. The languages are
  English, Hindi, Marathi, German, French, Spanish, Portuguese, Italian, Dutch, Polish, Czech, Slovak, Hungarian,
  Romanian, Croatian, Slovenian, Swedish, Danish, Norwegian, Icelandic, Finnish, Estonian, Latvian,
  Lithuanian, Turkish, Irish, Maltese, Catalan, and Latin. Nepali and other languages in
  Devanagari haven't been tried. The speed and accuracy above are for English. The
  [model card](docs/MODEL_CARD.md#results) has the others.
- Headings, lists and tables aren't always found rightly. In papers, 96% of the lines get the right kind,
  but only 70% of the tables come out whole. Given a table's lines, 55% have no mistake in their cells.
  Formulas come out as plain characters.
- Running heads are left out by `--format body` in 81% of the benchmark's cases, and by Indra in 90%.
- A huge title on a page of small text may be missed.
- 64-bit Linux and Windows on Intel and AMD processors only. The program for Windows is the same source
  built with `rustc`, so the proofs don't cover it. It gives the same results, but for PDFs
  without fonts of their own, which are drawn with those of the system.
- Rattle is a research preview that nobody maintains. The same source also builds with `rustc`.

## Build it yourself

```bash
git clone https://github.com/shubhs650/netra-ocr && cd netra-ocr
tools/test.sh            # installs the compiler, builds everything and runs all tests
./ocr file.pdf           # the first run builds the engine
tools/prove.sh engine    # makes the faster, proved engine in 6 to 10 minutes; needs 12 GB of memory
```

| Path | Contents |
| --- | --- |
| `src/`, `programs/` | The engine and its command line, in Rattle's Rust dialect |
| `int8/` | The matrix kernels in machine code, with their proof |
| `page-source/` | Opens PDFs with PDFium |
| `windows/` | The command for Windows, which `tools/windows.sh` packs |
| `train/` | Data, training and export of the models, in Python |
| `benchmark/` | The comparison with other engines |
| `tests/`, `bench/`, `tools/` | Tests, speed tests and build scripts |

[PROGRESS.md](https://github.com/shubhs650/netra-ocr/blob/main/PROGRESS.md) says what is done and what
comes next, and
[DECISIONS.md](https://github.com/shubhs650/netra-ocr/blob/main/DECISIONS.md) why things are as they are.
Every font, text and image that the models learned from is in [DATA_LICENSES.md](DATA_LICENSES.md).
