# SPDX-License-Identifier: Apache-2.0
"""Trains the formula reader, on a GPU or for a rehearsal on a CPU.

    python train/train_formula.py --run NAME --arch s --hours 6 [--mix drawn=3 pages=1]

`--mix` names the folders of DATA/formulas whose "train" part to learn from, and how often to draw from
each: "drawn" from make_formulas.py, and "pages", formulas cut from whole papers that LaTeX set
(make_formula_pages.py). The checks read the "test" part of "drawn", whose papers no training saw, and
count how many formulas come out exactly right and how many tokens are wrong: that is the score. Where the
"test" part of "pages" is there, they count the same for formulas as their papers set them, as pages_exact and
pages_score. Damage comes from wear.py, on the device that trains, so a formula is never seen twice the same.
"""

import json
import queue
import random
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from make_formulas import read_shard  # noqa: E402
from netra.formulas import END, SIZES, STRIDE, FormulaNet, pad_to, vocabulary_of  # noqa: E402
from netra.latex import tokens  # noqa: E402
from netra.longrun import LongRun  # noqa: E402
from netra.paths import DATA  # noqa: E402
from netra.score import distance  # noqa: E402
from netra.wear import Wear  # noqa: E402

FORMULAS = DATA / "formulas"
MARGIN = 12  # of paper around each drawn formula, of which a batch keeps a random part
# A batch's height and width for a picture's: up to a side, in steps of. All are multiples of STRIDE.
HEIGHTS = ((128, 16), (256, 32), (1 << 30, 64))
WIDTHS = ((256, 32), (768, 64), (1 << 30, 128))


def side(n: int, steps: tuple, most: int) -> int:
    """The side of the batch for a picture's side `n`: rounded up in `steps`, but never past `most`."""
    step = next(s for top, s in steps if n <= top)
    up = -(-n // step) * step
    return min(up, most) if n <= most else up


def token_distance(a: list[str], b: list[str]) -> int:
    """Tokens to insert, delete or replace to get from one list to the other."""
    codes: dict[str, str] = {}
    code = lambda ts: "".join(codes.setdefault(t, chr(0x100 + len(codes))) for t in ts)
    return distance(code(a), code(b))


class Packed:
    """A picture of ink kept as a PNG file, about a tenth of its pixels, so that millions fit in memory."""

    __slots__ = ("png", "shape")

    def __init__(self, ink: np.ndarray):
        self.shape = ink.shape
        self.png = cv2.imencode(".png", ink, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()

    def image(self) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(self.png, np.uint8), cv2.IMREAD_GRAYSCALE)


def load(folder: Path, limit: int = 0, packed: bool = False) -> list[tuple]:
    """The formulas of a folder of shards with their tokens, as pictures or packed ones."""

    def one(shard):
        return [(Packed(ink) if packed else ink, [sys.intern(t) for t in tokens(s)]) for ink, s, _ in read_shard(shard)]

    out = []
    with ThreadPoolExecutor(8) as pool:
        # Not those that are being written, which end in .part.npz.
        for some in pool.map(one, sorted(f for f in folder.glob("*.npz") if not f.name.endswith(".part.npz"))):
            out += some
            if limit and len(out) >= limit:
                return out[:limit]
    return out


class Feed:
    """Endless batches of formulas of one padded size, at most `pixels` in all, made by a thread."""

    def __init__(self, sets: dict[str, tuple[list, float]], vocabulary: list[str], pixels: int, seed: int, longest: int,
                 tokens: int = 1 << 62, largest: tuple[int, int] = (1 << 30, 1 << 30)):
        index = {t: i for i, t in enumerate(vocabulary)}
        self.sets = []
        for name, (items, share) in sets.items():
            kept = []
            for ink, ts in items:
                ids = [index.get(t, -1) for t in ts]
                if -1 not in ids and len(ids) < longest:
                    kept.append((ink, np.array(ids + [END], np.int16)))
            print(f"  {name}: {len(kept):,} of {len(items):,} formulas, with known tokens only", flush=True)
            if kept:
                self.sets.append((kept, share))
        if not self.sets:
            raise SystemExit("no formulas to learn from")
        self.pixels, self.tokens, self.largest, self.random = pixels, tokens, largest, random.Random(seed)
        self.queue = queue.Queue(16)
        threading.Thread(target=self.fill, daemon=True).start()

    def fill(self):
        shares = np.array([share for _, share in self.sets], float)
        orders = [[] for _ in self.sets]
        # Formulas wait in buckets of one padded size and leave in batches of one count for that size, so that
        # batches come in about a hundred shapes. The GPU's convolution library plans for each new shape, at about
        # 46 ms of the CPU a layer: batches of a new shape each time kept an RTX 3090 idle most of the time.
        buckets: dict[tuple, list] = {}
        while True:
            k = self.random.choices(range(len(self.sets)), weights=shares)[0]
            items = self.sets[k][0]
            if not orders[k]:
                orders[k] = list(range(len(items)))
                self.random.shuffle(orders[k])
            ink, ids = items[orders[k].pop()]
            h, w = side(ink.shape[0], HEIGHTS, self.largest[0]), side(ink.shape[1], WIDTHS, self.largest[1])
            some = buckets.setdefault((k, h, w), [])
            some.append((ink, ids))
            if len(some) >= max(1, min(256, self.pixels // (h * w))):
                del buckets[(k, h, w)]
                # The longest formula sets the labels' length: a rare batch of long ones is split for the token cap.
                each = max(1, self.tokens // max(len(i) for _, i in some))
                for start in range(0, len(some), each):
                    self.queue.put(self.batch(some[start : start + each], (h, w)))

    def batch(self, some, size: tuple[int, int] | None = None):
        images = []
        for ink, _ in some:
            ink = ink.image() if isinstance(ink, Packed) else ink
            h, w = ink.shape
            top, bottom, left, right = (self.random.randint(1, MARGIN) for _ in range(4))
            images.append(ink[MARGIN - top : h - MARGIN + bottom, MARGIN - left : w - MARGIN + right])
        x, sizes = pad_to(images, size)
        longest = max(len(ids) for _, ids in some)
        labels = np.zeros((len(some), longest), np.int64)
        for row, (_, ids) in zip(labels, some):
            row[: len(ids)] = ids
        lengths = np.array([len(ids) - 1 for _, ids in some], np.int64)
        return torch.from_numpy(x), torch.from_numpy(sizes), torch.from_numpy(labels), torch.from_numpy(lengths)

    def __iter__(self):
        while True:
            yield self.queue.get()


class FormulaRun(LongRun):
    def __init__(self, a):
        torch.manual_seed(a.seed)
        folder = DATA / "runs" / a.run
        saved = folder / "vocabulary.json"
        self.sets = {}
        for part in a.mix:
            name, share = part.split("=")
            self.sets[name] = (load(FORMULAS / name / "train", a.limit, packed=True), float(share))
        if saved.exists():
            vocabulary = json.loads(saved.read_text())
        else:
            counts = Counter(t for items, _ in self.sets.values() for _, ts in items for t in ts)
            vocabulary = vocabulary_of(counts, a.least)
            folder.mkdir(parents=True, exist_ok=True)
            saved.write_text(json.dumps(vocabulary))
        print(f"{len(vocabulary)} tokens", flush=True)
        self.vocabulary = vocabulary
        net = FormulaNet(SIZES[a.arch], vocabulary, a.arch)
        print(f"{net.parameters_count() / 1e6:.2f} M weights", flush=True)
        super().__init__(a, net)
        # Formula batches come in about a hundred sizes, and NVIDIA's convolution library plans anew for each, at some
        # seconds of the CPU a size for this network. On an RTX 3090 that left 150 formulas a second after 100 s of
        # training, against 650 to 690 a second from the start with PyTorch's own kernels.
        torch.backends.cudnn.enabled = False
        self.wear = Wear(self.device, a.seed)
        self.tests = load(FORMULAS / "drawn" / "test", a.check_count)
        self.page_tests = load(FORMULAS / "pages" / "test", a.check_count)

    def batches(self):
        size = self.net.size
        return Feed(self.sets, self.vocabulary, self.a.pixels, self.a.seed * 1000 + self.step, size.longest, self.a.tokens,
                    (size.rows * STRIDE, size.columns * STRIDE))

    def loss(self, batch):
        images, sizes, labels, lengths = (x.to(self.device, non_blocking=True) for x in batch)
        n = len(images)
        x = images.float().div_(255)
        level = torch.rand(n, device=self.device) ** 1.5 * self.a.wear
        level = level * (torch.rand(n, device=self.device) > 0.25)
        x = self.wear(x, level, sizes[:, 1])
        with self.precision():
            loss = self.net(x.contiguous(memory_format=torch.channels_last), sizes, labels, lengths)
        return loss, n, {"tokens": lengths.float().mean()}

    @torch.no_grad()
    def reads(self, tests: list[tuple]) -> tuple[float, float]:
        """Of formulas, how many in a hundred come out exactly right, and of their tokens how many are wrong."""
        right = wrong = total = 0
        order = sorted(range(len(tests)), key=lambda i: tests[i][0].shape)
        for start in range(0, len(order), 32):
            some = [tests[i] for i in order[start : start + 32]]
            x, sizes = pad_to([ink for ink, _ in some])
            x = torch.from_numpy(x).to(self.device).float().div_(255)
            with self.precision():
                found = self.net.read(x, torch.from_numpy(sizes).to(self.device), most=max(len(ts) for _, ts in some) + 20)
            for (_, ts), ids in zip(some, found):
                got = [self.vocabulary[i] for i in ids]
                right += got == ts
                wrong += token_distance(ts, got)
                total += len(ts)
        return round(100 * right / max(len(tests), 1), 2), round(100 * wrong / max(total, 1), 3)

    def check(self) -> dict:
        exact, score = self.reads(self.tests)
        out = {"exact": exact, "score": score}
        if self.page_tests:
            out["pages_exact"], out["pages_score"] = self.reads(self.page_tests)
        return out

    def export(self):
        self.net.export({"steps": str(self.step)}).write(self.folder / "formula.ntr")


def main():
    p = LongRun.arguments(hours=6, rate=1e-3)
    p.add_argument("--arch", default="s", choices=list(SIZES))
    p.add_argument("--mix", nargs="+", default=["drawn=1"], metavar="NAME=SHARE")
    p.add_argument("--pixels", type=int, default=2_000_000, help="of the pictures of one batch, padded")
    p.add_argument("--tokens", type=int, default=48_000, help="of the formulas of one batch, padded")
    p.add_argument("--wear", type=float, default=0.8, help="the most damage, from 0 to 1")
    p.add_argument("--least", type=int, default=20, help="how often a token has to be seen to be in the vocabulary")
    p.add_argument("--limit", type=int, default=0, help="formulas of each set, for a rehearsal")
    p.add_argument("--check-count", type=int, default=1000)
    FormulaRun(p.parse_args()).run()


if __name__ == "__main__":
    main()
