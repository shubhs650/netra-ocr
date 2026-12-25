# Pages through the pipe

The page source writes one message for each page to a pipe, and the engine reads them.
`page-source/pages.py` writes this format and `src/message.rs` reads it. All numbers are
little-endian. A message is a header of 64 bytes and then its payload.

| Offset | Type | Meaning |
| --- | --- | --- |
| 0 | 4 bytes | `NPG1` |
| 4 | u16 | Version, 1 |
| 6 | u16 | Kind: 1 grey pixels, 2 words, 3 failed, 4 end, 5 a JPEG file, 6 refused, 7 words and grey pixels |
| 8 | u32 | Turn: the page's place in the output, from 0. For the end, the number of pages. |
| 12 | u32 | Page: its place in the document, from 0 |
| 16 | u32 | Width in pixels, 1 to 20,000 |
| 20 | u32 | Height in pixels, 1 to 20,000 |
| 24 | u32 | Row length in bytes: the width and up to 4,096 more. 0 if there are no pixels. |
| 28 | u32 | Dots per inch, 1 to 10,000. Less than asked for if a scan has less. |
| 32 | u64 | Payload length in bytes, at most 128 MiB |
| 40 | u8 | 1 if the page in color comes after the payload, and else 0. Only for kinds 1, 5 and 7 |
| 41 | 23 bytes | Zeros |

The page in color is half as wide and half as high, rounded up, and has a byte each for blue, green and red
of every pixel. `--with-colors` asks for it, for the pictures in Word and HTML files. The payload length
doesn't count it.

Messages may come in any order, since several processes render pages, but each turn comes once and
the end comes last. The engine then knows that no page is missing. A stream that breaks a rule is
refused at that point, and the pages before it are still written.

| Kind | Payload |
| --- | --- |
| Grey pixels | Height times row length bytes, where 0 is black |
| Words | The page's text layer. For each word seven u32 (block, line, left, top, right, bottom, text length), then its text in UTF-8. Blocks and lines never go down, and boxes lie inside the page. |
| JPEG file | The file in which a scanner put the whole page. `src/jpeg.rs` decodes its grey component and scales it to the width and height above. `page-source/scans.py` decides which pages can be sent like this. |
| Words and grey pixels | The length in bytes of the words as a u32, the words as above, and then the grey pixels as above. `--with-pixels` asks for these in place of words alone, since the picture shows what is a heading or a table. |
| Failed | Why the page couldn't be opened, in UTF-8, at most 4,096 bytes. Sizes are 0. |
| End | Nothing. Sizes are 0. |
| Refused | Why there won't be any more pages, in UTF-8, at most 4,096 bytes. No page of this document comes after it. Sizes are 0. |

With `--list FILE`, both programs do several documents one after another, each with all of the above.
The file has four texts for each document, with a zero byte after each: the PDF, where its output goes,
where the table with its pages goes, and what that table calls it. `page-source/folder.sh` and `windows/ocr.py` write such lists.
