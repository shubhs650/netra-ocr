# CPU-first OCR engine in Rattle: high-level architecture

Dec 24, 2026 · @Shubham

Phase 0 is an Apache 2.0 engine that reads printed English at 250 ms per A4 page on one AVX2 core. That is about 4 pages per second per core. The speed comes from very small int8 models and one page per core; Rattle adds proof that the fast code is correct.

This is the design from before the first line of code. [ENGINE.md](ENGINE.md) and [PIPELINE.md](PIPELINE.md) describe the engine as it is, [DECISIONS.md](../DECISIONS.md) says what was decided since, and [PROGRESS.md](../PROGRESS.md) what is done.

## Decisions at a glance

| Decision | Choice | Reason |
| --- | --- | --- |
| Main rival | Indra Tiny, not Tesseract | It is already CPU-only and Apache 2.0, so it sets the bar |
| Process split | PDF reading in one process, OCR engine in another | Linking PDFium into the engine would void Rattle’s proof of the program |
| Engine language | Rattle for everything after the page image | It has threads, SIMD and verified assembly |
| Models | Own weights, about 0.6 million parameters in total | Clean licence, and small enough to stay near the CPU cache |
| Training | PyTorch on a GPU, offline | Rattle has no training stack; users never need a GPU |
| Number format | 8-bit integers | Highest arithmetic rate on AVX2 machines, and exact enough to prove |
| Threading | One page per core, no threads inside a model | This is the pattern behind the best published scaling |
| First platform | x86-64 Linux with AVX2 | Rattle supports nothing else today |

## The bar to beat

CPU-first OCR now exists, so the open gap is narrower than “no CPU engine”: it is full accuracy, Apache 2.0 weights and top speed in one package. Speed and error figures below come from one run by the [OCRia-nano-1 authors](https://arxiv.org/pdf/2611.38018), who were also testing their own model.

| Engine | Weights licence | One core, ms per page | 16 vCPU, pages/s | Character error, old print (BHL) |
| --- | --- | --- | --- | --- |
| [OCRia-nano-1](https://arxiv.org/pdf/2611.38018) | Modified OpenRAIL | 426 | 27.8 | 4.8% |
| [Indra 1.1.2](https://github.com/datalab-to/indra) | Modified OpenRAIL-M | 440 | 29.6 | 6.2% |
| Tesseract, via LiteParse | Apache 2.0 | 751 | 14.2 | 27.5% |
| [PP-OCRv6 tiny](https://arxiv.org/pdf/2606.13108), via LiteParse | Apache 2.0 | 773 | 14.7 | Not reported |

[Indra Tiny](https://huggingface.co/datalab-to/indra-tiny) is the closest rival for Phase 0. Its six models total 975 KB, its weights are Apache 2.0, and it reads printed Latin text, layout and tables. No page speed is published for it, so measuring it is the first benchmark task.

Published speeds disagree widely. [Indra’s own test](https://github.com/datalab-to/indra/blob/main/docs/benchmarks.md) puts Tesseract 8 to 15 times behind Indra, while the table above shows about 2 times. Only a run on our own machines settles it.

Tesseract’s weak point is scaling. In Indra’s test, going from 4 to 32 cores kept 47% of Tesseract’s per-core speed and 89% of Indra’s.

## What Rattle allows

Rattle can carry the engine core, but not a Windows, Mac or browser product yet. Its repository calls it an unmaintained research preview, not audited and not for production use ([README](https://github.com/anthropics/rattle)). The table reflects the source as released on 17 December 2026.

| Topic | What the source shows | Effect on this design |
| --- | --- | --- |
| Threads | Locks, atomics and scoped threads; the [ray tracer example](https://github.com/anthropics/rattle/blob/main/rattle/examples/ray_tracer/README.md) runs near Intel Embree’s speed on large scenes | A multi-threaded engine is realistic |
| SIMD | Portable vectors up to 64 lanes, plus [verified assembly](https://github.com/anthropics/rattle/blob/main/rattle/logic/assembly/README.md) with the AVX2 and AVX-512 int8 instructions | The hot kernels are written as `asm fn` |
| Unproved builds | They run the slow reference code in place of the assembly | Start with portable SIMD, which is fast without proofs; add proved int8 assembly later |
| AVX-512 | Chosen at build time; the program crashes on a CPU without it | Ship two binaries, and let the launcher choose |
| Foreign code | Calling C removes the proof of the final program | PDFium runs in its own process |
| Standard library | [No `mmap`, no starting of other processes](https://github.com/anthropics/rattle/blob/main/rattle/docs/GUIDE.md), no package manager | Weights are read into memory; a small launcher starts both processes |
| Platforms | x86-64 Linux only | Windows needs WSL2; a browser app such as Triya PDF cannot embed it |
| Compiler bugs | The front end [silently miscompiles some programs](https://github.com/anthropics/rattle/blob/main/rattle/docs/THREAT_MODEL.md) | Every build is also checked against reference outputs |

**Exit route.** Rattle also accepts ordinary Rust in `.rs` files. Writing everything except the kernels that way should let `rustc` build the same code for Windows, ARM and WebAssembly. In a trial, one kernel file built with both compilers and ran at about the same speed.

## System architecture

*Diagram: Only the page image crosses into the Rattle engine (system architecture · 2 processes, 8 engine steps)*

+ Launcher · picks the AVX2 or AVX-512 build and starts both processes
+ Page source · Python and PDFium
  + Open PDF · password, page list
  + Check text layer · skip OCR if sound
  + Render to grey · 200 dpi by default
+ OCR engine · Rattle, one worker thread per core
  + Frame reader · checks every size first (proved memory safe)
  + Page queue · one page per core (proved memory safe)
  + Clean page · rotate, deskew, contrast (tested only)
  + Find lines · small CNN, then boxes (tested only)
  + Read lines · small CNN, by width (tested only)
  + Decode text · CTC, then a letter model (tested only)
  + Order blocks · columns and paragraphs (tested only)
  + Write output · words, boxes, confidence (tested only)
  + Int8 kernels (proved correct) · memory arenas · weight loader (proved memory safe)
+ Output files · plain text, JSON, hOCR
+ Benchmark harness · scores every rival too
+ Training, offline · PyTorch on a GPU: clean-licence data in, int8 weights out
+ Launcher → Page source
+ Launcher → OCR engine
+ Page source → Frame reader: grey pages · over a pipe
+ Frame reader → Page queue
+ Page queue → Clean page
+ Clean page → Find lines
+ Find lines → Read lines
+ Read lines → Decode text
+ Decode text → Order blocks
+ Order blocks → Write output
+ Write output → Output files
+ Output files → Benchmark harness
+ Training, offline → weight loader: weights file

PDF files are complex and often malformed, so PDFium handles them in a separate process and passes on only pixels, or a scan's own JPEG file, which the engine decodes. The message is a fixed header (page number, width, height, row length, dpi) followed by grey bytes; [PIPE.md](PIPE.md) has all of it. Pages with a sound text layer skip OCR, unless the user forces it.

## Page pipeline

Reading the lines takes about half of the 250 ms budget, so that model’s size decides the engine’s speed. The budget is for one A4 page of 45 full-width lines on one AVX2 core. The two model rows are calculated; the others are allowances to check in the first build.

| Step | Method | Budget, ms |
| --- | --- | --- |
| Open and check | PDFium; test whether the text layer is usable | 5 |
| Decode and render | Grey image at 200 dpi; a scan that is one JPEG image goes to the engine as it is | 45 |
| Clean | Quarter-turn detection, deskew, local contrast; no black-and-white conversion | 15 |
| Find lines | CNN at about 100 dpi gives a text map; connected regions become line boxes | 25 |
| Cut lines | Straighten and scale each line to 32 px high; group by width | 10 |
| Read lines | Convolution-only CNN; each output column covers 4 px | 125 |
| Decode text | Best path first; a small letter-sequence model only for low-confidence lines | 10 |
| Order and write | Split columns by white space; write words, boxes and confidence | 5 |
| **Total** |  | **240** |

Phase 0 leaves out tables, formulas, handwriting and photos of pages. Text inside a table is still read, as plain lines.

## Compute core

AVX2 comes first, because AVX-512 added only about 30% in a trial kernel. The trial was a hand-written C int8 matrix kernel, run twice on a 2-core cloud Xeon at 2.1 GHz with all data in the first-level cache. It sets a ceiling; it is not a page speed. Later the engine got a second kernel for CPUs with AVX-512 VNNI, which is over three times as fast as the one for AVX2 ([speed log](PERF_LOG.md)). A float kernel in plain Rattle, with no proofs, reached 39 to 41 on one core and 71 to 83 on two.

| Kernel | One core, billion multiply-adds/s | Two cores, billion multiply-adds/s |
| --- | --- | --- |
| AVX2 | 79 to 93 | 155 to 172 |
| AVX-512 VNNI | 102 to 120 | 202 to 250 |

The page budget assumes 40% of the lowest AVX2 figure, or 32 billion per second. Two small models at 4.6 billion operations per page then need about 140 ms.

**Kernels.** Two are enough for Phase 0: matrix multiply for 1×1 layers, which also scales its sums back, and small per-channel filters. The first has an AVX2 version and an AVX-512 version in proved machine code. The filters stay in 32-bit floats and portable SIMD. Each kernel has a plain reference version.

**Overflow rule.** AVX2 adds two products in a 16-bit slot. Weights are limited to ±64, so the largest sum is 2 × 255 × 64 = 32,640, just under the 32,767 limit. Training enforces the limit, the loader checks it, and the proof relies on it.

**Threads.** Each worker takes a whole page and runs it alone, which avoids waiting between layers. For a single urgent page, idle workers take lines from it instead. The target is 85% of perfect scaling up to the number of physical cores.

**Memory.** Each worker allocates its buffers once and reuses them, with a target of 64 MB per worker. All workers share one read-only copy of the weights. The page queue is bounded, so a fast renderer cannot fill the memory.

## Models and training data

Both models are trained from scratch so that code and weights can carry one Apache 2.0 licence. The sizes below are counted from a draft layer list. [MODELS.md](MODELS.md) describes the trained ones.

| Model | Parameters | Operations | Role |
| --- | --- | --- | --- |
| Line finder | 0.06 million | 0.54 billion per page | Marks where text lines are |
| Line reader | 0.56 million | 0.09 billion per full-width line | Turns a line image into characters |

The reader runs its middle layers at one column per 8 px and returns to 4 px at the end. A first draft that stayed at 4 px throughout cost 2.5 times as much per line. The character set is printed English plus common technical signs such as °, ±, µ and Ø.

**Training route.** Train in PyTorch, simulate 8-bit rounding in the last epochs, then export to a simple weights file. [PP-OCRv6](https://arxiv.org/pdf/2606.13108) medium can label real scans as a teacher. Indra’s default weights cannot, because [their licence](https://github.com/datalab-to/indra) bars competing use.

| Data source | Licence | Use |
| --- | --- | --- |
| Rendered lines: open fonts, public-domain text, simulated scan damage | Ours to release | Main Phase 0 source |
| [PMC Open Access articles](https://arxiv.org/pdf/2611.38018), CC BY and CC0 only | Open | Real page layouts |
| [PDFA English](https://huggingface.co/datasets/pixparse/pdfa-eng-wds), 18.6 million pages | Custom; needs review | Only after a licence check |
| [GNHK handwriting](https://goodnotes.com/gnhk), 687 images | CC BY 4.0 | Phase 1 |
| [IAM handwriting](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database) | Non-commercial research only | Excluded |
| Every benchmark set in this plan | Varies | Never used for training |

## What gets proved

Proofs cover correctness of the code, never the accuracy of the text or the speed. Rattle [makes no claim about time or memory use](https://github.com/anthropics/rattle/blob/main/rattle/docs/THREAT_MODEL.md), so both are measured.

| Part | Assurance | Claim or check |
| --- | --- | --- |
| Int8 kernels | Proved | Same result as the plain integer formula, with no overflow |
| Frame reader, weight loader, memory arenas | Proved | No bad input can read or write outside a buffer |
| Page queue | Proved and tested | Proved: no data races. Tested: every accepted page is processed once |
| Best-path decoder | Tested | Same text as the plain version in Python |
| Whole models | Tested | The same text, scores and boxes with the proved kernels and the plain one. Each layer is within 1e-4 of PyTorch |
| Line boxes, reading order, letter model | Tested | Scored on benchmark pages |
| PDFium, launcher, Rattle’s own front end | Trusted | Fuzzing, plus comparison with reference outputs |

Build the whole engine first with unproved float kernels. Then prove the int8 assembly, which shows its real speed only in a proved build.

## Benchmark plan

Phase 0 passes when it meets all four marks below, measured by one public script that runs every engine on the same machines.

| Pass mark | Target | Reference point |
| --- | --- | --- |
| English text error, OmniDocBench | 0.058 or lower | [PP-OCRv5 0.058, Tesseract 0.096](https://openaccess.thecvf.com/content/CVPR2026/papers/Cui_PP-OCRv5_A_Specialized_5M-Parameter_Model_Rivaling_Billion-Parameter_Vision-Language_Models_on_CVPR_2026_paper.pdf) |
| Character error, old print (BHL) | Lower than Indra Tiny on the same pages, 5.7% on 24 December 2026. Until then the target was 6.2% | [Indra 1.1.2: 6.2%](https://arxiv.org/pdf/2611.38018) |
| Speed, scanned pages | Faster than every rival tested, and 250 ms or less on one core | Our own runs, Indra Tiny included |
| Scaling | 85% or better, one core to all physical cores | [Indra: 89% from 4 to 32 cores](https://github.com/datalab-to/indra/blob/main/docs/benchmarks.md) |

| Dataset | Content | Licence | Use |
| --- | --- | --- | --- |
| [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench) | 1,403 PDFs, 7,010 pass/fail tests, English | ODC-BY 1.0 | Main public score; table and maths tests reported as not attempted |
| [OmniDocBench](https://github.com/opendatalab/OmniDocBench) | 1,651 pages with line-level text | Data for research only | Run locally, never redistribute |
| BHL old print | Scanned historical books | To confirm | Character error on hard scans |
| [ISRI/UNLV set](https://github.com/tesseract-ocr/tessdoc/blob/main/UNLV-Testing-of-Tesseract.md) | 1990s letters, reports, magazines, newspapers at 300 dpi | To confirm | Direct comparison on Tesseract’s own classic test |
| [OmniParseBench](https://huggingface.co/datasets/datalab-to/omni_parse_bench) | 2,937 pages, 16,288 tests, 92 languages | Mixed, per source | Phase 1 languages and handwriting |

**Rivals.** Tesseract 5.5.4, PP-OCRv6 tiny and small, Indra default, Indra Tiny and OCRia-nano-1.

**Rules for a fair test**

- Every engine gets the same images and ignores the PDF text layer.
- Each rival runs its best setup: one single-threaded worker per core.
- Report pages per second at 1, 2, 4 and all cores, median and 90th-percentile page time, and peak memory.
- Use two machines: an AVX2-only laptop (Core i5-8365U class) and a cloud server with AVX-512 VNNI.
- Publish versions, settings, raw text output and scripts.

## Phases and gates

*Diagram: Kernel and model work start together and meet in the engine (roadmap · phases 0 and 1, diamonds are gates)*

+ 0A · Kernel trial
  + Fast float kernel first, then one proved int8
  + Core code also built with rustc, as a check
+ 0B · Models
  + Train line finder and line reader in PyTorch
  + Score them through ONNX Runtime first
+ 85% of the C kernel speed
+ 0C · Engine
  + PDF page source, page queue, full pipeline, text and JSON output
  + AVX-512 build and launcher added once the AVX2 build is stable
+ exact match to the 8-bit model, and 250 ms a page
+ 0D · Benchmark and first release (highlighted)
  + Every rival on the same two machines; scripts and raw output public
  + Code and weights under Apache 2.0
+ meets all four pass marks
+ 1A · More languages
  + One small reader per script, plus a router
  + Latin-script languages first, then a new script
+ 1B · Handwriting
  + A separate, larger reader with its own data
  + Loaded only when handwriting is found
+ 0A · Kernel trial → 0C · Engine
+ 0B · Models → 0C · Engine: beats PP-OCRv6 tiny
+ 0C · Engine → 0D · Benchmark and first release
+ 0D · Benchmark and first release → 1A · More languages, 1B · Handwriting

The first two milestones test the two largest unknowns cheaply: whether Rattle’s proved kernel is fast enough, and whether models this small are accurate enough. If the kernel misses its gate, the same design moves to Rust with little lost. English users pay nothing for Phase 1, because extra readers load only when a page needs them.

## Risks and open decisions

The largest risk is accuracy at this model size, followed by dependence on a language that nobody maintains.

| Risk | Early sign | Response |
| --- | --- | --- |
| Small models miss the accuracy marks | 0B gate fails | Widen the line reader; each 10% more work adds about 13 ms per page |
| Rattle has no upstream fixes | A compiler bug blocks a build | Pin one compiler build, keep the code buildable with `rustc` |
| Proof work slows progress | A kernel proof takes longer than the kernel is worth | Prove only the parts listed above; leave the rest tested |
| Rivals improve during the build | A new Indra Tiny or PP-OCR release | Re-run the public benchmark before each milestone |
| Data licence problem | A source has unclear page rights | Keep rendered data as the main source, log the origin of every file |

**Decisions needed**

- [ ] Is Linux or WSL2 enough for the first release, or is native Windows a must?
- [ ] Does Phase 0 need tables? Indra Tiny has them, and they are common in engineering documents.
- [ ] Which script comes first in Phase 1?
- [ ] What GPU budget is available for training?
- [x] What is the engine called? Netra OCR.

## Sources

- [Rattle repository](https://github.com/anthropics/rattle): README, guide, threat model, assembly notes, ray tracer and zlib examples
- [Indra OCR repository](https://github.com/datalab-to/indra) and its [benchmark page](https://github.com/datalab-to/indra/blob/main/docs/benchmarks.md)
- [Indra Tiny model card](https://huggingface.co/datalab-to/indra-tiny)
- [OCRia-nano-1 paper](https://arxiv.org/pdf/2611.38018)
- [PP-OCRv6 paper](https://arxiv.org/pdf/2606.13108)
- [Tesseract releases](https://github.com/tesseract-ocr/tesseract/releases)

The two papers and the Tesseract release page were read through an automated extract. Dataset sizes and licences, and the OmniDocBench error figures, come from search extracts of the linked pages. Confirm any figure before publishing it. The kernel speeds and operation counts were produced for this document.
