# Engine code

How the code in `src/` is laid out, for whoever changes it next. [ARCHITECTURE.md](ARCHITECTURE.md)
has the design and its reasons.

| File | What it does |
| --- | --- |
| `weights.rs` | Reads and checks the [weights file](WEIGHTS_FORMAT.md) |
| `net.rs` | Checks and packs a model's layers, plans its memory, and runs it |
| `tensor.rs` | Images of feature channels |
| `gemm.rs` | The matrix kernel for `f32` weights |
| `quant.rs`, `pairs.rs` | The same for 8-bit weights, which most layers have, and its kernel for builds without proofs |
| `conv.rs`, `stem.rs`, `dwconv.rs` | Convolutions: mixing, on the grey input, and one filter per channel |
| `elementwise.rs`, `resample.rs`, `act.rs` | The other layers, and activations |
| `reference.rs` | A plain, slow version of every layer, kept as the check on the fast ones |
| `message.rs` | Reads and checks the [pages](PIPE.md) that the page source sends |
| `jpeg.rs` | Turns a scan's JPEG file into a grey page. The worker that reads the page does this first. |
| `page.rs` | A page's image, and the lines and words read from it |
| `read.rs` | Reads a page, by the steps in [PIPELINE.md](PIPELINE.md) |
| `boxes.rs` | Light text on dark boxes becomes dark text on paper |
| `hyphens.rs` | Words that a line's end splits |
| `clean.rs`, `skew.rs`, `cut.rs` | From grey to ink, the page's turn and slope, and sampling from it |
| `lines.rs`, `ctc.rs`, `order.rs` | Line boxes, decoding, and reading order |
| `dashes.rs` | Adds the minus signs and hyphens beside a line that its box has missed |
| `heads.rs` | Which lines are running heads, footers and page numbers |
| `sideways.rs` | Finds the letters that text running up or down the page leaves among the lines |
| `choose.rs` | Which of several texts for a doubtful line two readers and the language model find likeliest |
| `language.rs`, `beam.rs` | The [language model](LANGUAGE.md), and reading a doubtful line with it |
| `queue.rs`, `crew.rs`, `serve.rs` | A bounded queue, what the workers do next, and the workers |
| `look.rs` | How bold and slanted words are, ruled lines, and how dark each spot of a page is |
| `structure.rs`, `tables.rs`, `forest.rs` | What each line is, a table's rows and cells, and the decision trees that say so |
| `sight.rs`, `regions.rs`, `grid.rs` | The same with [two networks](LAYOUT.md) in place of trees, once these are trained |
| `spans.rs` | Table cells over several rows and columns, by the table's lines |
| `pictures.rs`, `jpeg_writer.rs` | Finds photos, charts and drawings on a page, cuts them out, and writes them as JPEG files |
| `document.rs` | Headings, paragraphs, lists and tables with their text, joined over the ends of pages |
| `output.rs` | Plain text, JSON and hOCR |
| `markdown.rs`, `html.rs`, `word.rs`, `zip.rs` | Whole documents |
| `pdf.rs`, `overlay.rs`, `deflate.rs` | Searchable PDFs: reads the file, and writes the text into it |
| `crc.rs`, `shape.rs` | Checksum, and how a window slides over an image |

## Running a model

```rust
let file = File::read("reader.ntr")?;
let net = Net::new(&file)?;         // never changes again, so all threads share it
let mut work = Workspace::new();    // one for each thread
let scores = net.run(&image, &mut work)?;
```

- There is no batch dimension. A worker runs one image at a time, at that image's own size.
- A workspace keeps its memory, so once it has seen the largest image, runs allocate nothing.
- There are two orders, which give the same bits, and `Order::Auto` picks one by the image's
  size. Layer by layer suits a text line. The planner gives each result a slot, and reuses the
  slot after its last reader. For a page, the strip order makes 8 rows of the first layer, then
  what each later layer can make of them, and so on down the page. A result then keeps only the
  rows that a later layer still needs, in a ring, so the data stays in the second-level cache.
- `net.run_by_rows` passes the result on in parts, a few rows at a time, and never keeps all of it. The line
  finder uses it. The image can be a `Plane` of `f32` or `Shades`, with one byte per pixel.
- A global mean needs its whole input, so a model with one can't save much by strips.
- `net.run` returns an `Err` for an image that doesn't fit the model. It doesn't panic.
- Set `work.is_timed` to collect the time of each layer. `bench/network.rs` prints it, with joined
  layers in one line.

## Joined layers

`join` in `net.rs` makes one step of a depthwise layer, the 1x1 convolution that takes its result, and
the addition after that, if nothing else needs the images between them. The step then works on one
tile of pixels at a time: `conv.rs` asks `dwconv.rs` for the tile, `quant.rs` turns it into bytes
and multiplies, and the other image is added as the sums are stored. The images between the layers
never reach memory. An addition is joined only to a convolution with 8-bit weights.

A ReLU just before 8-bit inputs is left out, because turning a negative number into an unsigned byte
gives 0 anyway.

## Layout of a tensor

Channels come in blocks of 8, which is one AVX2 vector for each pixel. A row holds its first
block for all pixels, then its second, and so on. Three rules follow:

- Unused lanes of the last block hold zeros, and every layer has to keep them so.
- Each run of pixels has margins of zeros, as wide as the layers that read it need.
- Runs of one row are never a multiple of 4 KiB apart, or they would share cache sets.

## Layers with 8-bit weights

Most layers that mix channels have 8-bit weights, and everything between them stays in `f32`.
`quant.rs` turns a tile of inputs into bytes, and a kernel multiplies them, scales the exact sums
back and stores them as `f32`, so no other layer knows about it.
[WEIGHTS_FORMAT.md](WEIGHTS_FORMAT.md) has the formula. A layer runs this way if its weights in the
file are i8, and `train/quantize.py` decides which are.

Two kernels give the same results. A build with proofs has the one in `int8/`. Any other build has
the one in `pairs.rs`, which multiplies in 16 bits and is only a little faster than `f32`. So one
weights file serves both builds, and they give the same text.

## The int8 kernels and their proof

`int8/` is a crate of its own, in full Rattle. Its machine code multiplies 6 rows of unsigned 8-bit
inputs by signed 8-bit weights, then scales the sums, adds another image and stores the result. A
proof says that every output equals the plain formula, bit for bit, also for infinities and NaNs. It
has two kernels, whose interface differs only in how many outputs they give at once:

| Kernel | `OUTPUTS` | Runs on | G multiply-adds/s on one core |
| --- | --- | --- | --- |
| `int8::Panel` | 16 | Any CPU with AVX2 | 91 to 114 |
| `int8::wide::Panel` | 32 | CPUs with AVX-512 VNNI | 261 to 370 |

For the second kind of CPU, `int8::numbers::Rounder` also turns the `f32` inputs into bytes, with the
same kind of proof. For AVX2, plain Rattle in `quant.rs` does that as fast.

| File | What it does |
| --- | --- |
| `int8/src/lib.rt`, `wide.rt` | `Panel`, which checks weights once, and the kernel's contract with its slow reference |
| `int8/src/numbers.rt` | The same for `Rounder` |
| `int8/specs/Lib.antt` | The formula, and what the kernels ask for. Read this to see what is proved. |
| `int8/specs/Kernel.antt`, `Wide.antt`, `Rounding.antt` | The machine code |
| `int8/proofs/` | The proof. The compiler checks it, so nobody has to read it to trust it. |
| `int8/check/` | A program that compares a kernel with the formula again, and measures its speed |

```bash
tools/prove.sh kernel 4   # proves the kernels, tests them, and measures them on 4 threads
tools/prove.sh dev        # only rechecks the kernels' proofs after an edit, in seconds
tools/prove.sh engine     # proves the whole engine memory safe: build/netra-proved and -proved-wide
tools/prove.sh bench      # the same for two benchmarks, as only a proved build shows int8's speed
```

```rust
let panel = Panel::new(weights)?;            // None if a weight is beyond 64 either way
panel.fill(&x[8 * pixel..], stride, &scales, &least, other, out);
```

- Input `8 * b + i` of row `r` is at `stride * b + 8 * r + i`. This is a tensor's row with bytes in
  place of `f32`, where the kernel's rows are pixels and `stride` is 8 times the tensor's.
- Weight `i` of output `o` is at `4 * OUTPUTS * (i / 4) + 4 * o + i % 4`. Pad the inputs with weights
  of 0 to a multiple of 8.
- Output `8 * b + k` of row `r` goes to lane `k` of `out[b][r]`, which is a tensor's layout. It is
  `at_least(least[1], at_least(least[0], sum * scale + bias) + other)`, with the scales of all outputs
  in `scales` and then their biases. The first product and sum are rounded once, together.
- `at_least(least, x)` is `x` if `x > least`, and otherwise `least`, also if `x` is a NaN. A ReLU has 0
  for it, and no activation has minus infinity. Any other activation runs in plain code afterwards.
- `other` is the image to add. If there is none, give rows of -0.0, since adding 0.0 would turn a -0.0
  into 0.0.
- With fewer than 6 rows left, `quant.rs` moves the last tile back over rows that are done. If that
  isn't possible, it lets the kernel write to 6 rows of its own and copies what it needs.
- **The machine code runs only in a proved build.** Any other build runs the reference, which is
  about fifty times slower. So `src/` uses this crate only under `#[cfg(feature = "int8")]`, and
  `wide` under `#[cfg(feature = "wide")]`. Only `tools/prove.sh` turns these on.
- **A program with `-wide` in its name crashes on a CPU without AVX-512 VNNI.** The choice is made
  when it is built. `ocr` asks `tools/has-wide.sh` before it starts one.

What the proofs don't cover: a panic, how long anything takes, and how good the text is. Code in
`src/` has no contracts, so for it "proved" means that it can't read or write out of bounds.

### Changing a kernel

1. Try the machine code in C first, for the speed of the whole layer.
2. Change the formula in `specs/Lib.antt`, the contract and the reference in `src/`, and then the
   code in `specs/`.
3. Repair the proof with `tools/prove.sh dev`. `proofs/Ending.antt` has what both kernels share: the
   steps after the sum, for any number of outputs. `Floats.antt` and `Limits.antt` have the steps on
   floats, `Upto.antt` and `Reference.antt` the loops of the slow reference.
4. Plant a few mistakes in a copy of the machine code, such as a wrong register, offset or order, and
   see that the trial refuses each. An accepted proof of too weak a contract says little.

## Rules for code here

- Every `.rs` file must build with both compilers, and `tools/test.sh` compares their outputs.
- No `unsafe`, and nothing outside the standard library.
- Bounds checks cost little if a loop takes a fixed-size array from a slice once per block. See
  `gemm.rs` for the pattern.
- Write kernels so that sums are locals which the compiler can keep in registers. A sum behind an
  index that isn't constant ends up in memory, at half the speed.

Things in Rattle that differ from `rustc` and have cost us time:

- A macro defined inside a function can't be called from another macro there. Define both outside.
- `cast()` between vectors of floats and integers goes lane by lane. A plain loop over a slice, with
  `as`, becomes vector instructions, but only if the loop is over the whole slice. The bits of a
  vector of floats are free as `from_array(x.to_array().map(|x| x.to_bits()))`.
- A loop with constant bounds is unrolled up to some size. In `stem.rs`, 9 taps of 10 pixels are, and
  9 of 12 were not. So the kernels for the usual windows take the window as `const` parameters.
  A window of 1x15 counts as three of 1x5 side by side, since a loop of 15 taps isn't unrolled.
- A condition that is rarely true costs more in Rattle than with `rustc` if its code is long and
  stands in the hot loop. Keep such loops short, and in functions of their own, like `add_block` in
  `ctc.rs`.
- 16 vector registers have to hold the sums, the weights, the input, and also the zero of a ReLU.
  With one too many, a sum goes through memory, which can cost a third of the speed. Count the uses
  of `rsp` in the output of `objdump`.
- `w.mul_add(x[i], sum)` loads `x[i]` as it multiplies, and `x[i].mul_add(w, sum)` takes one more
  instruction.
- If an unrolled loop reads the same input for two taps, the compiler keeps it in a register that
  the sums need. A slice for each tap, as in `stem.rs`, avoids that.
- `simd_swizzle!` of one vector is one or a few instructions. With two vectors it may go lane by lane.
- `chunks_exact` divides, which counts in a function that runs for a few hundred cycles.
- Code with 512-bit vectors slows 256-bit code that runs just before or after it, since the CPU then
  closes one of its units. So `quant.rs` calls `Rounder` only for 128 pixels or more after a
  depthwise layer. Measure such a change on whole layers, not on the kernel alone.
- A vector that is copied to the stack in two halves and then loaded whole stalls. Pass a reference to
  where it already is.
- A closure that captures a local by reference makes the loop load it again each time. Write `move`.
- `*out = rows.map(Number::from)` compiles better than a loop over both with `zip`.
- `rattle build` says "is simplified only in part" when it gives up on optimizing a large
  function. Move the hot loop into its own `#[inline(never)]` function.

## Adding a layer

1. Give it a number in `net.rs`, and in `OPS` in `train/netra/format.py`.
2. Write the plain version in `reference.rs`, then a case in `tests/make_fixtures.py`.
3. Write the fast version, and check it with `tools/test.sh`.
