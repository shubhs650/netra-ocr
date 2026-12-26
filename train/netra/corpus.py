# SPDX-License-Identifier: Apache-2.0
"""All lines of one kind in one file, for a machine that keeps them in memory and hands thousands a second
to a GPU. `make_lines.py` and its like write shards, and `train/pack_lines.py` turns these into:

    NAME.pixels      the lines one after the other, each with 32 rows of one byte a pixel
    NAME.npz         where each line starts, its width, and its text as classes of the character set

    lines = Corpus(folder / "real")
    for images, widths, labels, lengths, sources in Batches({lines: 0.5, ..}, seed, columns): ..
"""

import queue
import threading
from pathlib import Path

import numba
import numpy as np
import torch

HEIGHT = 32
BUCKET = 64  # widths are rounded up to this, so that a GPU sees few sizes
NARROW = 160  # most lines up to this wide get no empty columns, as in the engine
MOST_LINES = 1024


class Corpus:
    """`rise` moves the lines down by so many rows, as if they had been cut further up.

    The system keeps the pixels in memory, once for all programs that read them, and drops some if it needs the
    room. `warm` reads the file once in the background, since a network disk is slow at single lines."""

    def __init__(self, path: Path, rise: int = 0, warm: bool = True):
        with np.load(path.with_suffix(".npz")) as f:
            self.widths, self.classes, self.lengths = f["widths"], f["classes"], f["lengths"]
        self.name, self.rise = path.name, rise
        self.starts = np.concatenate([[0], np.cumsum(self.widths.astype(np.int64) * HEIGHT)])
        self.places = np.concatenate([[0], np.cumsum(self.lengths.astype(np.int64))])
        pixels = path.with_suffix(".pixels")
        if pixels.stat().st_size != self.starts[-1] or len(self.classes) != self.places[-1]:
            raise ValueError(f"{pixels} isn't whole")
        self.pixels = np.asarray(np.memmap(pixels, np.uint8, "r"))
        if warm:
            threading.Thread(target=_read_once, args=(pixels,), daemon=True).start()

    def __len__(self):
        return len(self.widths)


def _read_once(path: Path):
    room = bytearray(1 << 24)
    with open(path, "rb", buffering=0) as f:
        while f.readinto(room):
            pass


@numba.njit(nogil=True, cache=True)
def _place(out, row, pixels, start, width, at, rise):
    """Copies one line into a batch, `at` columns from the left and `rise` rows further down."""
    room = min(width, out.shape[3] - at)
    for y in range(out.shape[2] - rise):
        source = start + y * width
        for x in range(room):
            out[row, 0, y + rise, at + x] = pixels[source + x]


class Batches:
    """Endless batches of about `columns` pixels across, all lines of a batch being of about one width.
    `shares` says how often each corpus is drawn from. Each goes through all of its lines before one
    comes again. Several threads make the batches, as copying doesn't hold Python's lock."""

    def __init__(self, shares: dict[Corpus, float], seed: int, columns: int, threads: int = 3, ahead: int = 24):
        self.corpora = list(shares)
        total = sum(shares.values())
        self.shares = np.array([shares[c] / total for c in self.corpora])
        self.random = np.random.default_rng(seed)
        self.columns = columns
        self.orders = [np.empty(0, np.int64) for _ in self.corpora]
        self.waiting: queue.Queue = queue.Queue(ahead)
        self.jobs: queue.Queue = queue.Queue(threads * 2)
        for work in (self._plan, *[self._make] * threads):
            threading.Thread(target=self._guard, args=(work,), daemon=True).start()

    def _guard(self, work):
        try:
            work()
        except Exception as error:
            self.waiting.put(error)

    def _draw(self, count: int) -> list[tuple[int, int]]:
        """So many lines, each as its corpus and its place there."""
        found = []
        for i, some in enumerate(self.random.multinomial(count, self.shares)):
            while len(self.orders[i]) < some:
                self.orders[i] = np.concatenate([self.orders[i], self.random.permutation(len(self.corpora[i]))])
            found += [(i, int(j)) for j in self.orders[i][:some]]
            self.orders[i] = self.orders[i][some:]
        return found

    def lines_of(self, width: int) -> int:
        """How many lines a batch of this width has. A multiple of 8, and always the same for a width."""
        return max(8, min(MOST_LINES, self.columns // width) // 8 * 8)

    def _plan(self):
        """Sorts lines by their width. A batch is made once enough lines of one width have come."""
        buckets: dict[int, list] = {}
        while True:
            for i, j in self._draw(4096):
                width = int(self.corpora[i].widths[j])
                if width > NARROW or self.random.random() < 0.4:
                    width = -(-(width + 8) // BUCKET) * BUCKET
                else:
                    width = -(-width // 8) * 8
                bucket = buckets.setdefault(width, [])
                bucket.append((i, j))
                if len(bucket) == self.lines_of(width):
                    self.jobs.put((width, buckets.pop(width), int(self.random.integers(1 << 62))))

    def _make(self):
        while True:
            self.waiting.put(self.batch(*self.jobs.get()))

    def batch(self, width: int, lines: list, seed: int):
        random = np.random.default_rng(seed)
        images = np.zeros((len(lines), 1, HEIGHT, width), np.uint8)
        widths, labels, lengths = np.empty(len(lines), np.int64), [], np.empty(len(lines), np.int64)
        for row, (i, j) in enumerate(lines):
            c = self.corpora[i]
            # A line may start at any column, so strides see each letter at every phase.
            at = int(random.integers(0, max(1, min(8, width - int(c.widths[j]) + 1))))
            _place(images, row, c.pixels, int(c.starts[j]), int(c.widths[j]), at, c.rise)
            widths[row] = min(width, at + int(c.widths[j]))
            labels.append(c.classes[c.places[j] : c.places[j + 1]])
            lengths[row] = c.lengths[j]
        sources = np.array([i for i, _ in lines])
        found = (images, widths, np.concatenate(labels).astype(np.int64), lengths, sources)
        found = tuple(torch.from_numpy(x) for x in found)
        return tuple(x.pin_memory() for x in found) if torch.cuda.is_available() else found

    def __iter__(self):
        return self

    def __next__(self):
        batch = self.waiting.get()
        if isinstance(batch, Exception):
            raise batch
        return batch
