# What `ocr` writes

`ocr FILE.pdf` writes to standard output, page by page, as soon as a page and all before it are done.
With `--output FILE` it writes a file, which appears once it is complete and may be the PDF itself.
Messages go to standard error. All text is UTF-8. `ocr --help` explains the options.

| `--format` | Contents |
| --- | --- |
| `text` | All text. An empty line between blocks, and a form feed (`\f`) after each page |
| `body` | The same without running heads, footers and page numbers. Words that a line's end splits are in one piece |
| `json` | The place, confidence and kind of each line, and the place and confidence of each word |
| `hocr` | The same as [hOCR](https://kba.github.io/hocr-spec/1.2/), which many tools for scanned books read |
| `pdf` | The same PDF, in which you can search, and select and copy the text |

Lines come in reading order. [PIPELINE.md](https://github.com/shubhs650/netra-ocr/blob/main/docs/PIPELINE.md) says how that is found.

## JSON

```json
{"pages":[
{"page":1,"width":1700,"height":2200,"dpi":200,"source":"ocr","lines":[
 {"text":"Figure 2: Flow","confidence":0.998,"box":[347,205,551,235],"block":0,"kind":"body","words":[
  {"text":"Figure","confidence":0.999,"box":[347,205,431,235]}, ...]}]},
{"page":2,"error":"PDFium crashed"}
]}
```

| Field | Meaning |
| --- | --- |
| `page` | The page's place in the PDF, from 1 |
| `width`, `height`, `dpi` | The size in pixels that all boxes refer to, and its dots per inch. A box divided by `dpi` is in inches. `dpi` is 200 unless `--dpi` says otherwise, or less for a huge page or a coarse scan |
| `source` | `ocr` if the page was read from its image, or `text layer` if the PDF had its text |
| `error` | Why the page failed. Such a page has only this and `page` |
| `text` | The line's words with a space between them, or a word |
| `confidence` | From 0 to 1. For a text layer it is always 1 |
| `box` | Left, top, right, bottom in pixels, from the page's top left corner as a viewer shows it |
| `block` | Lines with the same number belong together, as in a paragraph. It counts from 0 on each page |
| `kind` | `body`, `header`, `footer` or `page number` |

## hOCR

Pages are `ocr_page`, blocks `ocr_par`, and words `ocrx_word` with `x_wconf` from 0 to 100. Lines are
`ocr_line`, `ocr_header`, `ocr_footer` or `ocr_pageno`. A page that failed has the reason in a comment.

## Searchable PDF

`ocr scan.pdf --format pdf --output searchable.pdf` adds the text of each page, invisible and in its
place. The file itself stays as it is, byte by byte, and the text comes after its end, so nothing
looks different and no image loses quality. A page of text adds about 5 KB.

- A page with a sound text layer stays as it is, and so does one that has invisible text from
  another program. With `--ocr-all`, Netra reads all pages and replaces that invisible text.
- An encrypted PDF is refused, even if it opens without a password.
- If the list of objects in a damaged PDF is wrong, the new file gets a right one.

`src/pdf.rs` reads the PDF and `src/overlay.rs` writes the text. PDFium only draws the pages.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | All pages are there |
| 1 | There is no complete output, for example because the PDF can't be opened or the disk is full. JSON and hOCR are still well-formed if they could be written |
| 2 | Something is wrong with the command, or PDFium is missing |
| 3 | Single pages failed, and all others are there |
