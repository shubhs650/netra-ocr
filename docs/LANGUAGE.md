# Language model

`models/language.nlm` knows how likely a character is after the five before it. The engine asks it
only about doubtful lines, where the reader gave a character less than 0.7 confidence.
`train/make_language.py` makes it in about a minute from the texts of the training lines, and from
journal articles and issues of the Federal Register, which `train/fetch_text.py` downloads too.
`train/netra/language.py` is the plain version, and `src/language.rs` and `src/beam.rs` the fast one.

## How it is used

1. Scores become integers in 1/1024, with 0 for each step's best class. Classes more than 5 below
   the best don't count.
2. At each step, up to 16 texts are kept, each with its best score with a blank at the end and with
   its last character. Each text goes on with every likely character.
3. A new character adds 1.4 and takes off 0.41 times the language model's cost, which is minus the
   logarithm of the character's probability. Without the 1.4, short texts would win.
4. Texts more than 5 below the best one are dropped.
5. The best text at the end wins. If it isn't what the reader alone says, each character gets its
   place and confidence from its best step, between when the text first had it and when the text
   first had the next one.

A text's score is that of its best path, not the sum over all its paths. So there are no
logarithms to add up, and every step is integer arithmetic.

## Choosing between several readings

A doubtful line is read by two readers, if there is a `careful.ntr`, and a hard one also a third time
([docs/PIPELINE.md](PIPELINE.md#from-scores-to-text)). Each reading gives the text that it finds likeliest
alone, and one with the language model's help. `src/choose.rs` takes the text with the largest sum of:

- the score of the best path that gives the text, in each reading's scores,
- for each reading, 819 for each character, minus 16 times the language model's cost of the text.

If two texts have the same sum, the careful reader's text wins, and then the one without the
language model.

The best text can still have a word wrong that another one has right. So `choose` goes through the
other texts, finds the parts where they differ from the best one, and swaps in each part that makes
the sum larger. This takes 1 to 3% more errors off, and costs 3% of the time on a page of formulas.

Mixing both readers' scores step by step is worse than either reader, because the two
often see the same character one step apart. A whole text's score doesn't mind that.

## What it knows

- Digits share one symbol, since a text's digits say nothing about the next one. So do raised
  digits, lowered digits, and the characters that are too rare for a symbol of their own. There are
  up to 256 symbols.
- It keeps the 300,000 strings of 2 to 6 symbols that change a probability most, weighted by how
  often they occur, and all that those need. If a string isn't there, the one without its first
  symbol counts, plus a cost for the shorter string (its backoff).
- Costs are in sixteenths of a natural logarithm, and take one byte.

## File, version 1

All numbers are little-endian. The header has 64 bytes:

| Offset | Type | Meaning |
| --- | --- | --- |
| 0 | 8 bytes | `NETRALM1` |
| 8 | u32 | Order: the longest string, 2 to 8 symbols |
| 12 | u32 | CRC-32 of everything after the header |
| 16 | u32 | Number of characters |
| 24 | 8 × u32 | Number of strings ("nodes") of each length |

Then come 8 bytes for each character: its code point, its symbol, and the cost of picking it among
the characters that share the symbol. Then, for each length:

| Bytes for each node | Meaning |
| --- | --- |
| 1 | Its last symbol |
| 1 | The cost of that symbol after the others |
| 1 | Its backoff plus 128, except for the last length |
| 1 | How many nodes of the next length start with it, except for the last length |

Nodes are sorted, so those that start with the same string stand next to each other. The nodes of
length 1 are all symbols in order.
