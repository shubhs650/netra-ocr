# From a page to text

What happens between the grey page and the text, and what the two models have to give and get.
`train/netra/page.py` is the plain version of cleaning and cutting. Training uses it too, so the
models see in training the same pixels as in the engine. `train/netra/pipeline.py` is the plain
version of the other steps, and reads whole pages with PyTorch.

| Step | What it does |
| --- | --- |
| Clean | Evens out the light, and turns grey into ink: 0 is paper and 1 is ink |
| Turn | Finds the quarter turn and the slope that make the lines level |
| Find lines | The finder reads a small copy of the page, and its maps become line boxes |
| Cut | Samples each line from the page at full size, 32 px high |
| Read | The reader gives scores for each column, and CTC decoding turns them into text |
| Order | Sorts lines into columns and blocks |

The page itself is never rotated. Its quarter turn and its skew only change where the finder's image
and the crops are sampled, so the reader gets pixels that were resampled once.

## Line box

- From the top of a "d" to the bottom of a "p" of the line's font and size, whichever letters the
  line has.
- From the first ink to the last. A gap of 1.5 box heights or more starts a new line.

## Finder

- **Input:** the page at 100 dpi, or at the scale that suits its text (see below), upright and
  without skew. Its sides are multiples of 16, filled up
  with 0. Ink is divided by that of the page's darkest thousandth. Empty margins are left
  out, but for 16 to 32 px beside the ink.
- **Output:** three maps at a quarter of that size, so a cell covers 8 px of a 200 dpi page.
  - Maps 0 and 1 are the scores (logits) of the "core" in the upper and the lower half of a cell. The
    core is the middle half of the box's height, over the line's whole length.
  - Map 2 is log2(box height / 12), in the finder's pixels. It only counts inside the core.

## Reader

- **Input:** 32 rows that cover 1.25 box heights, so 10 pt text at 200 dpi keeps about its own size.
  There are 8 columns of page before and after the line, then zeros up to a multiple of 8 columns.
- Each line is stretched to full contrast, and light text on a dark ground is inverted.
- **Output:** scores for each 4 columns. Class 0 is CTC's blank, and class `i` is character `i` of the
  text `charset` in the weights file, counted from 1.
- If the output has `k` times as many channels as there are classes, each column holds `k` steps, from
  left to right.

## Dark boxes

The head of a table is often light text on a dark box. Such text is turned into dark text on paper
before anything else sees the page (`src/boxes.rs`):

1. Each cell of 16 px gets one shade: the mean of its brighter or of its darker pixels, whichever
   are more, if 45% of its pixels are near that. Most pages have no dark cells next to each other,
   and are done here.
2. Dark cells that touch, and whose shades differ by 12 at most, form an area. It takes at least one
   block of 2 by 2 cells. The pixels near its middle shade that hang together are the ground.
3. What the ground encloses is on the box, unless it is a panel of its own: a large light area that
   fills its bounds, or a long one.
4. It is a box if something on it is light, and if the ground ends sharply where it gets lighter. In
   the shadow of a page's fold, paper gets lighter bit by bit. A small area also has to fill its
   bounds, or it might be the strokes of thick letters.
5. The ground turns into white, and all that is on it into ink, by how far it is from the ground's
   shade. So black text on a box in color gets full contrast too.

## Cleaning

1. Each tile of 32 px has one paper level: the mean of its pixels that are at least as bright as the
   tile's mean. Text is darker than that, so it doesn't count.
2. A tile far darker than the page's usual paper is a picture or a bar. It takes the level of its
   neighbors to the left and right.
3. Levels are smoothed, and between tile centers they are interpolated.
4. Ink is how much darker a pixel is than its paper, as a share of the paper's level.

A page whose median is nearly black is inverted first. Copies at half size, a quarter and so on
follow, and sampling takes the one where a step is at most 1.5 px, so large text doesn't alias.

All of this is integer arithmetic on 8-bit pixels, so the engine and Python give the same bits.

## Turn and slope

On the page at 100 dpi, the changes of ink along each row are summed in strips of 16 px. With the
right slope, the sums of 16 strips next to each other jump at the top and the bottom of each line of
text. So a slope's score is the sum of the squares of those jumps. Slopes up to 10 degrees are tried,
in steps of 1/512, for the page as it is and after a quarter turn, and the best score wins.

If the other quarter turn scores a third as much or more, it comes second. On a small image, less
than an eighth of a usual page, that looks turned, the page as it is always comes first and the
quarter turn second, because a narrow column of numbers or a single digit looks turned, too.

Whether the page is upside down shows only when it is read. If six lines of middling length read
with a mean confidence below 0.9, they are read again upside down. What counts is the sum of the
characters' confidences above 0.6, which is about what junk gets. If the two sums differ by less
than 5, six more lines are read both ways, since the first ones may be from a photo. Lines without
any letter or digit don't count: a rule in a chart reads as a row of dashes, as surely upside down.
The page is upside down if it reads better so by more than 1. A single word that isn't clear stays
as it is.

If the page isn't sure either way, the second quarter turn is tried in the same way. The one whose
first six lines have the higher sum wins.

A turned line, read as it stands, may give nothing but one clear O. So if the first lines have fewer
than ten characters, the second turn is tried even if they are clear, and then wins only if its sum
is higher by more than 1.

## Large letters

The finder knows lines of up to about 100 px at 200 dpi. Of larger letters, as in the title of a
poster or a photo of a sign, it finds pieces or nothing. So the page may have large letters if one of
these is true:

- half of its lines or more are higher than 80 px at 200 dpi,
- the first lines that were read have fewer than 10 characters together, or
- they read with a mean confidence below 0.9, and the page has fewer than 20 lines.

Then the page is tried again at a quarter of its size, from the cleaning on. It stays at that size if
its first lines have a higher sum of confidences, and may then become smaller once more. Few usual
pages get such a second look, and those that do are nearly all empty. A page with both a huge title
and small text is still read at one size, which is that of the text.

## The finder's scale

The finder is at its best with lines about 14 of its pixels high. In a map with a cell for 4 pixels,
lines of small print set close together would run into each other.

- The strips above also tell the size of the text. Each is about as wide as a letter or two, so its
  rows with much change come in stretches as long as letters are high. The mean of those from the
  70th to the 80th hundredth, times 1.27, is the usual height of a line's box. On 200 made pages, half
  of these were within 4% of the truth, and nine in ten within 15%. Two stretches are enough: on
  images of a few lines with 4 to 7 of them, nine in ten were within 15%, too.
- An image of a digit or a short word has fewer. Then the height is that of all rows with text, from
  the first to the last, again times 1.27. On a page that is a large number, which changes nothing.
- If that is less than 13 px at 100 dpi, the finder's image gets larger, up to 2.5 times, so that it
  is 14 px.
- If it is more than 20 px, the image gets smaller. The page must not have small text then, so the
  20th to 30th hundredth have to be large too.
- 10 pt text is about 13 px high at 100 dpi, so most pages keep the usual scale.

## From maps to lines

1. Cells of the core that touch up, down or sideways make a region.
2. Each region gets a line by least squares, and a long one also gets a bend. The box's height is the
   mean of the height map over the region.
3. A region that is too thick for its line is cut again with a higher threshold.
4. Pieces of one line join if they are at most 0.4 heights apart and in line with each other.
5. Short lines take the slope that most long lines have.
6. A line gets longer by a short dash right beside it. The finder often misses the minus sign of a number
   in a table and the hyphen of a broken word, and the readers take ink at the very edge of a line for a
   neighbour's. `src/dashes.rs` looks in the finder's image, up to half a line's height from both ends, for
   a thin stroke at half the height with free paper above, below and behind it. `train/read_signs.py`
   counts the minus signs that get lost.

## From scores to text

1. The best class of each step, without repeats and blanks, is the text (greedy CTC).
2. If a character's confidence is below 0.9 and the folder has a `careful.ntr`, that larger reader
   reads the line again. A few lines hold most of the errors, so this costs much less than reading
   every line with the larger model. A single line of foreign names on an English page goes to the fast
   reader for the languages of Europe alone.
3. If a character's confidence is below 0.7 for a reader, its scores are read again with the help of
   the [language model](LANGUAGE.md).
4. If the two disagree, and the careful reader's mean confidence is below 0.95, it reads the line a
   third time, stretched by an eighth (`widen`). It is as good at that, but makes other mistakes.
5. Then there are up to six texts for the line, and [all readings and the language model
   choose](LANGUAGE.md#choosing-between-several-readings) together.
6. A line whose mean confidence was below 0.6 before the language model's help is left out. Most of these are
   specks, pictures, or print that shines through from the other side.
7. Text that runs up or down the page, such as the stamp in the margin of an arXiv paper, isn't read. But
   the finder takes some of its letters for lines, which then read as an O or a bracket.
   `src/sideways.rs` leaves out lines of up to three characters without a digit, whose mean confidence is
   below 0.99, if the ink goes on above and below them in letters of the same width, close to each other
   and with empty paper on both sides. Then other such lines further up or down go too.

## Reading order

1. The finder's boxes sometimes run on across a narrow gutter. So a line is cut at a wide space, of
   at least half its height, if the rows around it show a gutter there. For that, two of the four
   rows above and the four below need lines on both sides of the space, the right one starting
   about where the line goes on, and no row between may have a word in it. Then the pieces can show
   the gutter to other lines, so this is repeated until no line has to be cut.
   Where all lines around run across too, none shows two sides. Then the gap has to be at least 0.8
   heights wide and twice as wide as the line's other spaces usually are, with 8 heights of text on
   both sides, and four of the eight rows have to leave it free and have a word that starts within 0.3
   heights of where the line goes on.
   For all of this and for the order, a line reaches from its first word to its last. The finder's
   box can be longer and then closes the gutter for the whole page.
   A rule between two columns is sometimes read as a "|". It counts as part of the space around it,
   and is left out at both ends of a line.
2. Bands are groups of lines with a clear horizontal cut between them. A gutter is a gap from top to
   bottom of at least a fifth of a line's height. The tallest stretch of bands with a gutter through
   all of it comes first, and then the bands above and below it by the same rule. A running head
   doesn't count, though it often has a gap. A space of more than 2.5 heights ends a stretch. But if
   two of its columns are running text, it may be as wide as two usual steps from line to line: typed
   letters have a lot of space between their lines, and still more between paragraphs. If all columns
   are running text with mostly even steps, the largest of their own usual steps counts. Two such
   letters can also have all their lines at different heights, so that no band has a gutter of its own.
3. The columns of a book's index or of another list have lines side by side, too, but each is read from
   top to bottom. The text tells them from a table's (`src/lists.rs`): either the first letters of two
   columns go up in the alphabet, from the end of the one to the start of the next as well, or two
   columns or more have at least 5 rows, and in each of these, a third of the rows go from a letter to
   a number at the end. Roman numerals count as numbers, and so do marks such as a star or a question
   mark. A column of only numbers belongs to the entries on its left. Up to four lines that stand alone
   above or below don't count if they hide a gutter, as the title of a list does.
   Otherwise, a stretch is cut where bands move apart, and each part with cells side by side is a table. It is
   read row by row. Columns count as running text, and not as cells, if most of their rows reach
   about as far as the next column, from where most of its rows start. A table's wide head can hide
   gutters, so one of the columns may also have its cells side by side within itself.
4. The rest is read column by column, each by these same rules. A narrow column of numbers or marks
   that stand beside the next column's lines belongs to those lines, or else to those of the column
   before. Behind a column, numbers can be long, such as LXXXVIII. They are left out while that
   column is ordered, since it can have columns itself, and then join the rows beside them.
5. A column is cut into blocks where the space between lines or the size of the text changes, or is
   more than 3.5 heights.
6. An entry of a contents table becomes one line. A piece that ends in a row of four or more dots
   takes in the next one of its row, and a piece with such dots takes in a short number to its left.

`train/read_order.py` compares the order with that of the text in real PDFs. `train/read_columns.py`
measures it on old scans: on pages of indexes, and on two pages side by side, also with the space
between lines of a typed letter. And on made lists and made letters.

## Words that a line's end splits

In "repre-" and "sentatives" the hyphen goes, and in "long-" and "term" it stays. Only the format
`body` puts such words together, at the end of the first line (`src/hyphens.rs`). The other formats
show the lines as they are printed.

1. The other half stands in the next line of the block that is further down. If there is none, it is
   the first line of the next block, but only if that starts with a small letter.
2. Nothing is joined before "and", "or" and "to", as in "pre- and post-war".
3. Before a digit or a capital the hyphen stays, as in "COVID-19", but not in lines of capitals.
4. Before a small letter the language model decides, by what the second half costs after the first
   one: without anything between them, after a hyphen, and after a space. The hyphen goes if
   4 × hyphen + 2 × space - 5 × nothing is above 16 nats.

`train/test_hyphens.py` measures this on pairs whose usual form is known from counting.

## Running heads, footers and page numbers

Each line is one of these kinds: `body`, `header`, `footer` or `page number`. JSON gives it as `kind`.
hOCR gives the line the class `ocr_line`, `ocr_header`, `ocr_footer` or `ocr_pageno`. The format
`body` leaves out all but the first kind. Pages with a text layer get kinds, too.

1. Lines side by side make a row. At the top and at the bottom, the rows are looked at from the edge
   inwards, up to four of them, until one belongs to the body.
2. A row gets points for what it has, such as a large gap to the next row, a place near the edge, a
   number at one end, capitals, small print or a web address. Other things cost points, such as a
   small first letter or a comma at the end. With more than 0 points it is a head or a foot.
   `train/fit_heads.py` finds the points by logistic regression, and `src/heads.rs` has them.
3. A line of such a row that is only a number, or like "Page 3 of 12", is a page number.

An image with less than 5 rows, or less than 25 line heights high, is only a part of a page, and all
of it is body. The rule looks at one page at a time, so a head that looks like a title of a section
may stay in the body.

Nobody had to label pages for this. In a PDF, what repeats in the same place on the next pages is a
head or a foot. On a scan, it is what the proofread book doesn't have.

## Headings, paragraphs, lists and tables

Laws in draft and court papers have a number before each line. `src/margin.rs` first takes them out
if there are at least 10 that go up by 1 or by 5, and if 30% of the texts after them start with a
small letter, which those of numbered lists don't. Of 420 documents this changed 13, all of them
bills or committee prints. `lines` in JSON and the plain formats keep the numbers.

A title at the top of a page often looks like a running head to the rule above, above all on slides. If
it is 1.4 times as large as most text and has three words, it takes part in the steps below. Should it
stand on three pages or more, all but the first one are left out of the document.

Two networks shall take over what follows, and [LAYOUT.md](LAYOUT.md) describes them. They aren't trained yet.

`src/structure.rs` says what each line is, and which lines belong together. It uses decision trees,
which add up integers, so any build gives the same result. They take about 3 ms a page.

| Step | What it does |
| --- | --- |
| Look | Measures each word's stroke width and slant in the image of its line, and finds ruled lines and the darkness of 8 px tiles on the page |
| Describe | 71 numbers for each line, such as its size and weight against the rest of the page, the room around it, its indent, bullets, numbers and digits, the columns that it shares with its neighbors, dark tiles above and below, where pictures are, and how many ruled lines with the same ends stand around it, as in a table |
| Kinds | The first trees score nine kinds for each line. The second trees see these scores for the line and its neighbors, too |
| Units | Another group of trees says for each two lines that follow each other whether they are in one paragraph, item, heading or table. The next group decides that again, and sees the whole units that end and start between the two lines |
| Kinds again | The last trees say what each unit is, from the scores of all its lines, its first line, its size and the units around it. Two tables in a row become one if the step before nearly joined them |
| Tables | Trees say for each gap between two words whether a column ends in it, and the fewest cuts that part all of these gaps are the columns. Others say whether a line of text starts a new row, and look twice, so that they see what was said of the lines around it. Between two whole numbers that stand below each other, a row always ends. The last ones say how many rows at the top are heads |
| Wide cells | Where the table has lines, `src/spans.rs` follows them: an upright line that is missing in one row joins two columns there, a level line under some columns belongs to the title above them, and one that leaves out a column lets that cell go on in the next row. Without lines, a title in the head reaches over the free columns beside it if it stands in the middle of them all |
| Pictures | `src/pictures.rs` takes the dark tiles that no text covers, puts those near each other together, and adds parts that lie close by with hardly any text between them, such as the panels of a figure. A frame around text, or a colored field below it, is no picture. Labels inside belong to the picture What is as pale as a stain, a shadow or the print of the other side is left out, mainly at the edges of the page |
| Document | Joins paragraphs that go on after a page's end, and gives headings their levels by their numbers and sizes |

`train/train_structure.py` trains the trees on PDFs that say themselves what their parts are: papers
from PubMed Central, which come with their text in XML, tagged PDFs, and documents in many layouts
that `train/make_documents.py` prints with the papers' text. The documents from number 2,000 on mostly
have tables as governments print them, with dots between labels and numbers. Since most documents are
made, a page of a real paper counts twice. All of it takes about an hour and a half on 4 cores:

```bash
python train/fetch_fonts.py && python train/fetch_text.py && python train/fetch_pdfs.py
python train/make_documents.py ../netra-data 2800     # needs Node.js with Playwright and Chromium
for step in look label fit test; do python train/train_structure.py $step ../netra-data; done
python tests/make_structure.py                        # the new trees need a new test file
```

`structure.py`, `tables.py`, `spans.py` and `pictures.py` in `train/netra` are the plain versions of these
steps, and `tests/structure.rs` compares them with the engine's.

If a PDF has its own text, the page source sends that and the page's picture. The engine finds the
lines in the picture as always, but doesn't read them. It puts the PDF's words in their places. PDFium
gives 10⁶ as 106, so `page-source/text_layer.py` looks for small digits that stand higher or lower than
the character before them.

## Quality of a page

`src/quality.rs` turns each word's confidence into how often words like it are right, and a page's
quality is the mean of that. A table of 12 numbers is enough, because words with the same confidence
are right about equally often on clean and on badly damaged pages. `train/fit_quality.py` finds the numbers on
documents that no model was trained on, and checks them on others: over 235 pages, quality and the true
share of right words have a correlation of 0.96 and differ by 0.03 on average.
