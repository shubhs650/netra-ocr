# Weights file, version 1

One file (`.ntr`) holds a model's layers, tensors and texts. `train/netra/format.py` writes it and
`src/weights.rs` reads it. All numbers are little-endian. Offsets count from the start of the file.

| Part | Size |
| --- | --- |
| Header | 64 bytes |
| Layers | 64 bytes each |
| Tensor table | 64 bytes each |
| Texts | As the header says |
| Zeros up to a multiple of 64 | |
| Tensors, each starting at a multiple of 64 | To the end of the file |

## Header

| Offset | Type | Meaning |
| --- | --- | --- |
| 0 | 8 bytes | `NETRAWT1` |
| 8 | u32 | Version, 1 |
| 12 | u32 | CRC-32, as in zlib, of everything after the header |
| 16 | u64 | Length of the file |
| 24 | u32 | Number of layers, at most 4,096 |
| 28 | u32 | Number of tensors, at most 16,384 |
| 32 | u64 | Length of the texts |
| 40 | u64 | Offset of the first tensor |
| 48 | 16 bytes | Zeros |

## Layer

Sixteen u32. Value 0 is the model's grey input, and value `i + 1` is the result of layer `i`. The
last layer's result is the model's. `0xFFFFFFFF` stands for "none".

| Index | Meaning |
| --- | --- |
| 0 | Kind: 1 conv, 2 depthwise, 3 add, 4 mul, 5 concat, 6 nearest upsampling, 7 bilinear upsampling, 8 mean pool, 9 max pool, 10 global mean, 11 mean of each row, 12 mean of each column |
| 1 | Activation: 0 none, 1 ReLU, 2 ReLU6, 3 hard swish, 4 hard sigmoid |
| 2, 3 | Values that it reads. The second is "none" unless the layer is add, mul or concat. |
| 4 | Output channels, at most 4,096 |
| 5, 6 | Kernel height and width, at most 64. For upsampling, its factors, at most 8. |
| 7, 8 | Stride down and across, at most 16 |
| 9 to 12 | Zeros around the image: top, bottom, left, right. Each is less than the kernel. |
| 13, 14 | Which tensors are its weights and its bias |
| 15 | For a conv with 8-bit weights, which tensor holds its scales. Otherwise not read. |

Only a conv can read value 0. In mul, the second value may be a single pixel, which then scales
every pixel. Bilinear upsampling places pixels as PyTorch does with `align_corners=False`.
The means of rows and columns keep the image's size: each pixel gets the mean of its row or column.

## Tensor table

| Offset | Type | Meaning |
| --- | --- | --- |
| 0 | 24 bytes | Name in UTF-8, then zeros |
| 24 | u32 | Number format: 0 is f32, 1 is i8 |
| 28 | u32 | Number of dimensions, at most 4 |
| 32 | 4 × u32 | Dimensions |
| 48 | u64 | Offset, which is the first multiple of 64 after the tensor before it |
| 56 | u64 | Length in bytes |

A conv's weights are `[outputs, kernel height, kernel width, inputs]`, a depthwise layer's are
`[channels, kernel height, kernel width]`, and a bias is `[outputs]`. A NaN or an infinity makes
the file invalid. Batch norms are folded into the weights before export.

## 8-bit layers

A conv that doesn't read the grey input can have i8 weights, each from -64 to 64, and at most 32,768
of them for each output. Its scales are an f32 tensor `[inputs + outputs]`: first a step for each
input channel, then a scale for each output. All other layers, and the bias, stay in f32.

```
number(i) = x(i) * step(i), rounded with halves to even, and from 0 to 255
output(o) = act(scale(o) * sum over i of weight(o, i) * number(i) + bias(o))
```

The sum is exact. So the layer's input should have no negative numbers, as after a ReLU.
`train/quantize.py` makes such a file from one with f32 weights.

## The formula reader

`formula.ntr` has the layers of its encoder as any network, and the decoder's tensors by name, which
`src/formula.rs` reads. The texts `model` (= `formula`), `dim`, `heads`, `layers`, `hidden`, `stride` and
`vocabulary` (the tokens, one a line: the end first, then the start) give their sizes.

| Tensor | Shape | What |
| --- | --- | --- |
| `rows`, `columns` | `[most rows or columns of the map, dim]` | added to each place of the encoder's map |
| `memory.norm.w`, `.b` | `[dim]` | layer norm of the map |
| `tokens`, `places` | `[tokens, dim]`, `[longest, dim]` | vectors of each token and each step |
| `I.norm1.w` .. `I.norm3.b` | `[dim]` | the three layer norms of decoder layer I |
| `I.sq`, `I.sk`, `I.sv`, `I.so` | `.w [dim, dim]`, `.b [dim]` | attention to the tokens so far |
| `I.cq`, `I.ck`, `I.cv`, `I.co` | the same | attention to the map |
| `I.up`, `I.down` | `.w [hidden, dim]` and `[dim, hidden]` | the two layers with a ReLU between |
| `norm.w`, `.b`, `bias` | `[dim]`, `[tokens]` | the last norm, and the bias of the scores |
| `scores` | `.w [tokens, dim]` | only with 8 bits: the tokens' vectors, which give the scores otherwise |

A linear layer `NAME` with 8 bits has an i8 `NAME.w`, and `NAME.s` with a step for each input, then a scale
for each output, as above. Its inputs can be below 0, so `NAME.z` holds the number that 0 becomes, 128 or 0:

```
number(i) = (x(i) + z / step(i)) * step(i), rounded with halves to even, and from 0 to 255
output(o) = scale(o) * sum over i of weight(o, i) * number(i) + bias(o) - scale(o) * z * sum over i of weight(o, i)
```

`train/quantize_formula.py` makes such a file from one in f32.

## Texts

Pairs of a key and a value in UTF-8. Each pair is two u32 with their lengths, then the bytes.
Test fixtures keep their input and PyTorch's result as the tensors `test.input` and `test.output`.
