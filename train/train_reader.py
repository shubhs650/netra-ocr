# SPDX-License-Identifier: Apache-2.0
"""Trains the line reader on the lines that make_lines.py made.

    python train/train_reader.py --run NAME --arch base --steps 20000

A run that was stopped goes on from its last checkpoint with the same command. It uses a GPU if
there is one.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
from make_lines import read  # noqa: E402
from netra import models  # noqa: E402
from netra.charset import CHARSET, CLASSES  # noqa: E402
from netra.data import Lines  # noqa: E402
from netra.paths import DATA  # noqa: E402
from netra.pipeline import load  # noqa: E402
from netra.score import best_path, error_rates  # noqa: E402
from netra.training import Training, ahead  # noqa: E402

BLANK_BIAS = 3.0
SHARDS = 8  # that lines are taken from at once
# Both readers put a character into one column, but not into the same one. With the image moved by so
# many pixels for the careful reader, 92% of the characters are in the same column of both.
TEACHER_MOVES = 3
SOFTER = 2.0


def steps_of(scores: torch.Tensor, classes: int) -> torch.Tensor:
    """The model's result [n, k * classes, 1, columns] as [n, k * columns, classes]."""
    n, c, _, w = scores.shape
    k = c // classes
    return scores.reshape(n, k, classes, w).permute(0, 3, 1, 2).reshape(n, w * k, classes)


def same_letters(logs, told):
    """How far the reader is from the teacher at each character, wherever both have it: the teacher's
    column and the reader's may be one apart, and the blanks between don't count. Both are softened,
    so that the teacher's second and third guess count more."""
    with torch.no_grad():
        column, line = (told[..., 0].exp() < 0.5).nonzero(as_tuple=True)
        letter = told[column, line, 1:].argmax(-1) + 1
        near = torch.stack([column - 1, column, column + 1]).clamp(0, len(logs) - 1)
        mine = near.gather(0, logs[near, line, letter].argmax(0)[None])[0]
        told = (told[column, line, 1:] / SOFTER).log_softmax(-1)
    return SOFTER**2 * F.kl_div((logs[mine, line, 1:] / SOFTER).log_softmax(-1), told, reduction="sum", log_target=True)


def prepare(net):
    with torch.no_grad():  # most columns are blank, so start from there
        net.convs[str(len(net.graph.nodes) - 1)].bias[::CLASSES] = BLANK_BIAS


class ReaderTraining(Training):
    texts = {"model": "reader", "charset": CHARSET}

    def __init__(self, a, *others):
        super().__init__(a, *others)
        self.teacher = load(a.teacher)[0].to(self.device, memory_format=torch.channels_last).eval() if a.teacher else None

    def batches(self):
        lines, a = DATA / "lines", self.a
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
        plain = images.to(self.device, non_blocking=True).float().div_(255)
        x = self.vary(plain)
        with self.precision():
            scores = self.net(x.contiguous(memory_format=torch.channels_last))
        logs = steps_of(scores.float(), CLASSES).log_softmax(-1).transpose(0, 1)
        columns = torch.full((len(images),), logs.shape[0], dtype=torch.long)
        loss = F.ctc_loss(logs, labels.to(self.device), columns, lengths, reduction="sum", zero_infinity=True)
        if self.teacher:
            moved = F.pad(plain, (TEACHER_MOVES, -TEACHER_MOVES))
            with torch.no_grad(), self.precision():
                told = self.teacher(moved.contiguous(memory_format=torch.channels_last))
            told = steps_of(told.float(), CLASSES).log_softmax(-1).transpose(0, 1)
            far = same_letters(logs, told) if self.a.teacher_by == "letter" else F.kl_div(logs, told, reduction="sum", log_target=True)
            loss = loss + self.a.teacher_share * far
        return loss / lengths.sum(), len(images)

    def check(self):
        result = {}
        for name in self.a.check:
            lines = read(DATA / "lines" / name / "00000.npz")[: self.a.check_lines]
            rates = error_rates(read_lines(self.net, lines, self.device))
            result[name] = {k: round(v, 3) for k, v in rates.items()}
        return result


@torch.no_grad()
def read_lines(net, lines, device="cpu"):
    """Pairs of the true text and what the model reads, a few lines of like width at a time."""
    order = sorted(range(len(lines)), key=lambda i: lines[i][0].shape[1])
    pairs = [None] * len(lines)
    for i in range(0, len(order), 64):
        some = order[i : i + 64]
        width = max(lines[j][0].shape[1] for j in some)
        x = np.zeros((len(some), 1, 32, width), np.float32)
        for row, j in zip(x, some):
            row[0, :, : lines[j][0].shape[1]] = lines[j][0] / np.float32(255)
        scores = steps_of(net(torch.from_numpy(x).to(device)).float(), CLASSES).cpu().numpy()
        for row, j in zip(scores, some):
            steps = scores.shape[1] * lines[j][0].shape[1] // width
            pairs[j] = (lines[j][1], best_path(row[:steps]))
    return pairs


def main():
    p = Training.arguments(models.READERS)
    p.add_argument("--columns", type=int, default=40960, help="pixels across in one batch")
    p.add_argument("--real", type=int, default=0, help="of the 8 shards in use at once, how many are from old books")
    p.add_argument("--modern", type=int, default=0, help="and how many are from modern PDFs")
    p.add_argument("--short", type=int, default=0, help="and how many more have only a number or a word on each line")
    p.add_argument("--teacher", help="weights of a better reader, to learn what it sees in each column")
    p.add_argument("--teacher-by", default="letter", choices=["letter", "column"])
    p.add_argument("--teacher-share", type=float, default=0.5)
    p.add_argument("--check", nargs="*", default=["val-clean", "val-mixed"])
    p.add_argument("--check-lines", type=int, default=2000)
    p.set_defaults(data="train", steps=20000, rate=3e-3, every=2000)
    a = p.parse_args()
    ReaderTraining(a, models.READERS[a.arch](CLASSES), prepare).run()


if __name__ == "__main__":
    main()
