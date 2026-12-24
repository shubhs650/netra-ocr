# Engine code

How the code in `src/` is laid out, for whoever changes it next. [ARCHITECTURE.md](ARCHITECTURE.md)
has the design and its reasons.

| File | What it does |
| --- | --- |
| `weights.rs` | Reads and checks the [weights file](WEIGHTS_FORMAT.md) |
| `net.rs` | Checks and packs a model's layers, plans its memory, and runs it |
| `tensor.rs` | Images of feature channels |
| `gemm.rs` | The matrix kernel, which does nearly all multiply-adds |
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

## Rules for code here

- Every `.rs` file must build with both compilers, and `tools/test.sh` compares their outputs.
- No `unsafe`, and nothing outside the standard library.
- Bounds checks cost little if a loop takes a fixed-size array from a slice once per block. See
  `gemm.rs` for the pattern.
- Write kernels so that sums are locals which the compiler can keep in registers. A sum behind an
  index that isn't constant ends up in memory, at half the speed.

Things in Rattle that differ from `rustc` and have cost us time:

- A macro defined inside a function can't be called from another macro there. Define both outside.
- `rattle build` says "is simplified only in part" when it gives up on optimizing a large
  function. Move the hot loop into its own `#[inline(never)]` function.

## Adding a layer

1. Give it a number in `net.rs`, and in `OPS` in `train/netra/format.py`.
2. Write the plain version in `reference.rs`, then a case in `tests/make_fixtures.py`.
3. Write the fast version, and check it with `tools/test.sh`.
