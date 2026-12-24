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
| `page.rs` | A page's image, and the lines and words read from it |
| `read.rs` | Reads a page, by the steps in [PIPELINE.md](PIPELINE.md) |
| `clean.rs`, `skew.rs`, `cut.rs` | From grey to ink, the page's turn and slope, and sampling from it |
| `lines.rs`, `ctc.rs`, `order.rs` | Line boxes, decoding, and reading order |
| `language.rs`, `beam.rs` | The [language model](LANGUAGE.md), and reading a doubtful line with it |
| `queue.rs`, `crew.rs`, `serve.rs` | A bounded queue, what the workers do next, and the workers |
| `output.rs` | Plain text, JSON and hOCR |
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
- A global mean needs its whole input, so a model with one can't save much by strips.
- `net.run` returns an `Err` for an image that doesn't fit the model. It doesn't panic.
- Set `work.is_timed` to collect the time of each layer. `bench/network.rs` prints it.

## Layout of a tensor

Channels come in blocks of 8, which is one AVX2 vector for each pixel. A row holds its first
block for all pixels, then its second, and so on. Three rules follow:

- Unused lanes of the last block hold zeros, and every layer has to keep them so.
- Each run of pixels has margins of zeros, as wide as the layers that read it need.
- Runs of one row are never a multiple of 4 KiB apart, or they would share cache sets.

## Layers with 8-bit weights

Most layers that mix channels have 8-bit weights, and everything between them stays in `f32`.
`quant.rs` turns a tile of inputs into bytes, multiplies, and scales the exact sums back, so no
other layer knows about it. [WEIGHTS_FORMAT.md](WEIGHTS_FORMAT.md) has the formula. A layer runs this
way if its weights in the file are i8, and `train/quantize.py` decides which are.

Two kernels give the same sums. A build with proofs has the one in `int8/`. Any other build has the
one in `pairs.rs`, which multiplies in 16 bits and is only a little faster than `f32`. So one weights
file serves both builds, and they give the same text.

## The int8 kernel and its proof

`int8/` is a crate of its own, in full Rattle. Its machine code multiplies 6 rows of unsigned 8-bit
inputs by the signed 8-bit weights of 16 outputs, and a proof says that every sum equals the plain
formula.

| File | What it does |
| --- | --- |
| `int8/src/lib.rt` | `Panel`, which checks weights once, and the kernel's contract with its slow reference |
| `int8/specs/Lib.antt` | The formula, and what the kernel asks for. Read this to see what is proved. |
| `int8/specs/Kernel.antt` | The machine code |
| `int8/proofs/` | The proof. The compiler checks it, so nobody has to read it to trust it. |
| `int8/check/` | A program that compares the kernel with the formula again, and measures its speed |

```bash
tools/prove.sh kernel 4   # proves the kernel, tests it, and measures it on 4 threads
tools/prove.sh dev        # only rechecks the kernel's proof after an edit, in seconds
tools/prove.sh engine     # proves the whole engine memory safe, and writes build/netra-proved
tools/prove.sh bench      # the same for two benchmarks, as only a proved build shows int8's speed
```

```rust
let panel = Panel::new(weights, &biases)?;   // None if a weight is beyond 64 either way
panel.multiply(&x[8 * pixel..], stride, &mut sums);
```

- Input `8 * b + i` of row `r` is at `stride * b + 8 * r + i`. This is a tensor's row with bytes in
  place of `f32`, where the kernel's rows are pixels and `stride` is 8 times the tensor's.
- Weight `i` of output `o` is at `64 * (i / 4) + 4 * o + i % 4`. Pad the inputs with weights of 0 to a
  multiple of 8.
- The sum of row `r` and output `o` is at `16 * r + o`. Sums are 32-bit integers that start from the
  biases, and scaling them is up to the caller.
- With fewer than 6 rows left, move the last tile back over rows that are done, or let it read the
  margin and ignore those sums.
- **The machine code runs only in a proved build.** Any other build runs the reference, which is
  about fifty times slower. So `src/` uses this crate only under `#[cfg(feature = "int8")]`, which
  `tools/prove.sh engine` turns on.

What the proofs don't cover: a panic, how long anything takes, and how good the text is. Code in
`src/` has no contracts, so for it "proved" means that it can't read or write out of bounds.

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
- `simd_swizzle!` of one vector is one or a few instructions. With two vectors it may go lane by lane.
- `chunks_exact` divides, which counts in a function that runs for a few hundred cycles.
- `rattle build` says "is simplified only in part" when it gives up on optimizing a large
  function. Move the hot loop into its own `#[inline(never)]` function.

## Adding a layer

1. Give it a number in `net.rs`, and in `OPS` in `train/netra/format.py`.
2. Write the plain version in `reference.rs`, then a case in `tests/make_fixtures.py`.
3. Write the fast version, and check it with `tools/test.sh`.
