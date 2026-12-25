# SPDX-License-Identifier: Apache-2.0
"""Trains the line reader on the lines that make_lines.py made.

    python train/train_reader.py --run NAME --arch base --steps 20000

A run that was stopped goes on from its last checkpoint with the same command. It uses a GPU if
there is one.

With --languages, it is the reader of all languages in Latin letters. It learns from the lines of
`make_lines.py --languages` and `make_pdf_lines.py --languages`, and still from English ones. It can start
from a reader of English, and then each new letter starts as the plain one that it looks like.

With --hindi, it is the reader of Hindi and Marathi, which knows the English letters too. It learns from the
lines of `make_lines.py --hindi`, `make_pdf_lines.py --hindi` and `make_scan_lines.py --hindi`, from some
English ones, and with --marathi from those that these scripts make with --marathi.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
from make_lines import read  # noqa: E402
from netra import devanagari, models  # noqa: E402
from netra.charset import BASES, CHARSET, CLASS, ENGLISH  # noqa: E402
from netra.data import Lines, lower  # noqa: E402
from netra.languages import RISE  # noqa: E402
from netra.paths import DATA  # noqa: E402
from netra.score import best_path, error_rates  # noqa: E402
from netra.training import Training, ahead  # noqa: E402

BLANK_BIAS = 3.0
HINDI_STEPS = 2  # that the reader of Hindi gives for each 4 px, as its signs stand close together
SHARDS = 8  # that lines are taken from at once


def steps_of(scores: torch.Tensor, classes: int) -> torch.Tensor:
    """The model's result [n, k * classes, 1, columns] as [n, k * columns, classes]."""
    n, c, _, w = scores.shape
    k = c // classes
    return scores.reshape(n, k, classes, w).permute(0, 3, 1, 2).reshape(n, w * k, classes)


def prepare(net, classes: int):
    with torch.no_grad():  # most columns are blank, so start from there
        net.convs[str(len(net.graph.nodes) - 1)].bias[::classes] = BLANK_BIAS


def with_more_letters(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A reader of English as one of all languages. A new letter gets the scores of the plain one, less a
    bit."""
    last = max((k for k in weights if k.startswith("convs.")), key=lambda k: int(k.split(".")[1])).split(".")[1]
    like = torch.tensor([CLASS[BASES[c]] for c in CHARSET[len(ENGLISH) :]])
    out = dict(weights)
    for kind, less in ("weight", 0.0), ("bias", 2.0):
        old = weights[f"convs.{last}.{kind}"]
        out[f"convs.{last}.{kind}"] = torch.cat([old, old[like] - less])
    return out


def with_devanagari(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A reader of English as one of Hindi. The new letters start with small random weights."""
    last = max((k for k in weights if k.startswith("convs.")), key=lambda k: int(k.split(".")[1])).split(".")[1]
    out = dict(weights)
    old, bias = weights[f"convs.{last}.weight"], weights[f"convs.{last}.bias"]
    count = len(devanagari.CHARSET) - len(ENGLISH)
    parts = [torch.cat([old, torch.randn(count, *old.shape[1:]) * old.std() * 0.3]) for _ in range(HINDI_STEPS)]
    out[f"convs.{last}.weight"] = torch.cat(parts)
    out[f"convs.{last}.bias"] = torch.cat([bias, bias.median().expand(count)]).repeat(HINDI_STEPS)
    return out


def with_marathi(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A reader of Hindi as one of Marathi too. Its two letters more start as those that they look like."""
    last = max((k for k in weights if k.startswith("convs.")), key=lambda k: int(k.split(".")[1])).split(".")[1]
    like = torch.tensor([devanagari.CLASS[c] for c in ("अ", devanagari.JOINED["न"])])
    out = dict(weights)
    for kind, less in ("weight", 0.0), ("bias", 1.0):
        parts = weights[f"convs.{last}.{kind}"].chunk(HINDI_STEPS)
        out[f"convs.{last}.{kind}"] = torch.cat([x for part in parts for x in (part, part[like] - less)])
    return out


class ReaderTraining(Training):
    def __init__(self, a):
        self.charset = devanagari.CHARSET if a.hindi else ENGLISH if a.languages is None else CHARSET
        self.classes = len(self.charset) + 1
        self.texts = {"model": "reader", "charset": self.charset}
        if a.languages is not None:
            self.texts["rise"] = str(RISE)
        steps = HINDI_STEPS if a.hindi else 1
        super().__init__(a, models.READERS[a.arch](self.classes, steps=steps), lambda net: prepare(net, self.classes))

    def started(self, weights):
        few = len(ENGLISH) + 1
        is_english = any(v.ndim == 4 and v.shape[0] == few for k, v in weights.items() if k.startswith("convs."))
        if self.a.hindi:
            shapes = HINDI_STEPS * (self.classes - len(devanagari.MARATHI))
            knows_hindi = any(v.ndim == 4 and v.shape[0] == shapes for k, v in weights.items() if k.startswith("convs."))
            return with_devanagari(weights) if is_english else with_marathi(weights) if knows_hindi else weights
        return with_more_letters(weights) if is_english and self.classes > few else weights

    def batches(self):
        lines, a = DATA / "lines", self.a
        if a.hindi:
            old = a.real // 2 if a.marathi else 0
            counts = {lines / a.data: SHARDS - 1 - a.real - a.modern - 2 * a.marathi, lines / "hindi-real": a.real - old,
                      lines / "hindi-pdf": a.modern, lines / "marathi": a.marathi, lines / "marathi-real": old,
                      lines / "marathi-pdf": a.marathi, lines / "pdf": 1}
            return ahead(iter(Lines(counts, self.step + a.seed, a.columns, encode=devanagari.encode)))
        if a.languages is not None:
            counts = {lines / a.data: SHARDS - a.real - a.modern - a.languages, lines / "latin-pdf": a.languages,
                      lines / "real": a.real, lines / "pdf": a.modern, lines / "short": a.short, lines / "latin-pdf-short": a.short}
            lowered = {lines / name: RISE for name in ("real", "pdf", "short")}
            return ahead(iter(Lines(counts, self.step + a.seed, self.a.columns, lowered)))
        counts = {lines / a.data: SHARDS - a.real - a.modern, lines / "real": a.real, lines / "pdf": a.modern,
                  lines / "short": (a.short + 1) // 2, lines / "pdf-short": a.short // 2}
        return ahead(iter(Lines(counts, self.step + a.seed, self.a.columns)))

    def vary(self, x: torch.Tensor) -> torch.Tensor:
        """Small changes that cost little, as each line is seen more than once."""
        n = len(x)
        some = lambda p: (torch.rand(n, 1, 1, 1, device=x.device) < p).float()
        grain = torch.randn_like(x) * 0.12 * torch.rand(n, 1, 1, 1, device=x.device) * some(0.3)
        power = torch.exp((torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.8 * some(0.4))
        return (x.clamp_min(1e-4) ** power + grain).clamp(0, 1)

    def loss(self, batch):
        images, labels, lengths = batch
        x = self.vary(images.to(self.device, non_blocking=True).float().div_(255))
        with self.precision():
            scores = self.net(x.contiguous(memory_format=torch.channels_last))
        logs = steps_of(scores.float(), self.classes).log_softmax(-1).transpose(0, 1)
        columns = torch.full((len(images),), logs.shape[0], dtype=torch.long)
        loss = F.ctc_loss(logs, labels.to(self.device), columns, lengths, reduction="sum", zero_infinity=True)
        return loss / lengths.sum(), len(images)

    def check(self):
        result = {}
        for name in self.a.check:
            lines = read(min((DATA / "lines" / name).glob("*.npz")))[: self.a.check_lines]
            if self.a.languages is not None and not name.startswith("latin"):
                lines = lower(lines, RISE)
            rates = error_rates(read_lines(self.net, lines, self.device, self.classes, self.a.hindi))
            result[name] = {k: round(v, 3) for k, v in rates.items()}
        return result


@torch.no_grad()
def read_lines(net, lines, device="cpu", classes=len(ENGLISH) + 1, hindi=False):
    """Pairs of the true text and what the model reads, a few lines of like width at a time."""
    order = sorted(range(len(lines)), key=lambda i: lines[i][0].shape[1])
    pairs = [None] * len(lines)
    for i in range(0, len(order), 64):
        some = order[i : i + 64]
        width = max(lines[j][0].shape[1] for j in some)
        x = np.zeros((len(some), 1, 32, width), np.float32)
        for row, j in zip(x, some):
            row[0, :, : lines[j][0].shape[1]] = lines[j][0] / np.float32(255)
        scores = steps_of(net(torch.from_numpy(x).to(device)).float(), classes).cpu().numpy()
        for row, j in zip(scores, some):
            steps = scores.shape[1] * lines[j][0].shape[1] // width
            text = devanagari.spelled(best_path(row[:steps], devanagari.CHARSET)) if hindi else best_path(row[:steps])
            pairs[j] = (devanagari.closed_up(lines[j][1]) if hindi else lines[j][1], text)
    return pairs


def main():
    p = Training.arguments(models.READERS)
    p.add_argument("--columns", type=int, default=40960, help="pixels across in one batch")
    p.add_argument("--real", type=int, default=0, help="of the 8 shards in use at once, how many are from old books")
    p.add_argument("--modern", type=int, default=0, help="and how many are from modern PDFs")
    p.add_argument("--short", type=int, default=0, help="and how many more have only a number or a word on each line")
    p.add_argument("--languages", type=int, help="the reader of all languages; how many of the shards are from their PDFs")
    p.add_argument("--hindi", action="store_true", help="the reader of Hindi; one more of the shards is from English PDFs")
    p.add_argument("--marathi", type=int, default=0, help="how many shards are lines in Marathi, and as many from PDFs in it")
    p.add_argument("--check", nargs="*", default=["val-clean", "val-mixed"])
    p.add_argument("--check-lines", type=int, default=2000)
    p.set_defaults(data="train", steps=20000, rate=3e-3, every=2000)
    a = p.parse_args()
    ReaderTraining(a).run()


if __name__ == "__main__":
    main()
