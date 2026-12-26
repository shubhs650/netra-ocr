# SPDX-License-Identifier: Apache-2.0
"""Trains the larger readers of all languages in Latin letters, on a GPU.

    python train/train_broad.py --run NAME --arch broad-m --hours 4 --mix real=3 pdf=3 train=4

`--mix` names the files that pack_lines.py made, and how often to draw from each. A name with ":2" after it
has its lines moved down by 2 rows, for lines that were cut without room for the marks on capitals. In training
a small decoder with attention reads the same features beside CTC (as in PP-OCR's "guided training of CTC").
It pushes the network to tell letters apart, and isn't part of the result.

With `--teacher RUN`, a small reader also learns to give each column the scores that a larger one gives it.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
from make_lines import read  # noqa: E402
from netra.charset import BROAD, plain  # noqa: E402
from netra.corpus import Batches, Corpus  # noqa: E402
from netra.data import lower  # noqa: E402
from netra.graph import Net  # noqa: E402
from netra.languages import RISE  # noqa: E402
from netra.longrun import LongRun  # noqa: E402
from netra.models import READERS  # noqa: E402
from netra.paths import DATA, RUNS  # noqa: E402
from netra.score import distance  # noqa: E402
from netra.wear import Wear  # noqa: E402

BLANK_BIAS = 3.0


class Helper(nn.Module):
    """Reads the line letter by letter from the network's features."""

    def __init__(self, channels: int, classes: int, width: int = 256, layers: int = 2, longest: int = 256):
        super().__init__()
        self.enter = nn.Linear(channels, width)
        self.letters = nn.Embedding(classes + 1, width)  # one more for the start, and 0 is the end
        self.places = nn.Parameter(torch.randn(1, longest + 1, width) * 0.02)
        self.columns = nn.Parameter(torch.randn(1, 1024, width) * 0.02)
        layer = nn.TransformerDecoderLayer(width, 4, 2 * width, 0.1, "gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers, nn.LayerNorm(width))
        self.leave = nn.Linear(width, classes)
        self.start, self.longest = classes, longest

    def forward(self, features: torch.Tensor, labels: torch.Tensor, columns: torch.Tensor) -> torch.Tensor:
        """`labels` is [lines, letters], filled up with -1. Returns the mean loss of a letter."""
        n, most = labels.shape
        memory = features.flatten(2).transpose(1, 2)
        memory = self.enter(memory) + self.columns[:, : memory.shape[1]]
        empty = torch.arange(memory.shape[1], device=memory.device)[None] >= columns[:, None]
        begin = torch.full((n, 1), self.start, device=labels.device)
        given = torch.cat([begin, labels.clamp_min(0)], 1)
        wanted = F.pad(labels, (0, 1), value=-1)
        wanted[torch.arange(n, device=labels.device), (labels >= 0).sum(1)] = 0
        x = self.letters(given) + self.places[:, : most + 1]
        ahead = nn.Transformer.generate_square_subsequent_mask(most + 1, device=x.device, dtype=torch.bool)
        x = self.decoder(x, memory, tgt_mask=ahead, memory_key_padding_mask=empty, tgt_is_causal=True)
        return F.cross_entropy(self.leave(x).float().flatten(0, 1), wanted.flatten(), ignore_index=-1, label_smoothing=0.05)


def steps_of(scores: torch.Tensor, classes: int) -> torch.Tensor:
    """The model's result [n, k * classes, 1, columns] as [n, k * columns, classes]."""
    n, c, _, w = scores.shape
    k = c // classes
    return scores.reshape(n, k, classes, w).permute(0, 3, 1, 2).reshape(n, w * k, classes)


class BroadReader(LongRun):
    def __init__(self, a):
        self.classes = len(BROAD) + 1
        torch.manual_seed(a.seed)
        for name in a.check + a.watch:
            if not any((DATA / "lines" / name.partition(":")[0]).glob("*.npz")):
                raise SystemExit(f"no lines of {name} to check with")
        graph = READERS[a.arch](self.classes, steps=a.letters)
        net = Net(graph)
        with torch.no_grad():  # most columns are blank, so start from there
            net.convs[str(len(graph.nodes) - 1)].bias[:: self.classes] = BLANK_BIAS
        self.features = graph.nodes[-1].in0  # the value that the last layer reads
        helper = Helper(graph.channels[self.features], self.classes) if a.guide else None
        super().__init__(a, net, helper)
        self.wear = Wear(self.device, a.seed)
        self.teacher = self.load_teacher(a.teacher) if a.teacher else None

    def load_teacher(self, run: str) -> Net:
        state = torch.load(RUNS / run / "best.pt", map_location=self.device)
        net = Net(READERS[state["arch"]](self.classes, steps=self.a.letters))
        net.load_state_dict(state["mean"])
        return net.to(self.device, memory_format=torch.channels_last).eval().requires_grad_(False)

    def batches(self):
        shares = {}
        for part in self.a.mix:
            name, share = part.split("=")
            name, _, rise = name.partition(":")
            if not (DATA / "packed" / f"{name}.npz").exists():
                print(f"  {name} isn't there, and the others take its share", flush=True)
                continue
            shares[Corpus(DATA / "packed" / name, int(rise or 0))] = float(share)
        for corpus, share in shares.items():
            print(f"  {corpus.name}: {len(corpus):,} lines, {share / sum(shares.values()):.0%} of the batches", flush=True)
        scans = [c.name == "typed" or "real" in c.name for c in shares]
        self.worn = torch.tensor([self.a.wear_real if s else self.a.wear for s in scans], device=self.device)
        return Batches(shares, self.a.seed * 1000 + self.step, self.a.columns, self.a.loaders)

    def loss(self, batch):
        images, widths, labels, lengths, sources = (x.to(self.device, non_blocking=True) for x in batch)
        n = len(images)
        x = images.float().div_(255)
        # A quarter of the lines stay as they are, and few get the worst.
        level = torch.rand(n, device=self.device) ** 1.5 * self.worn[sources]
        level = level * (torch.rand(n, device=self.device) > 0.25)
        x = self.wear(x, level, widths)
        with self.precision():
            result = self.net(x.contiguous(memory_format=torch.channels_last), self.features if self.a.guide else None)
            scores, features = result if self.a.guide else (result, None)
        logs = steps_of(scores.float(), self.classes).log_softmax(-1).transpose(0, 1)
        columns = torch.full((n,), logs.shape[0], dtype=torch.long)
        lengths_here = batch[3]
        ctc = F.ctc_loss(logs, labels, columns.to(self.device), lengths, reduction="sum", zero_infinity=True) / lengths.sum()
        named = {"ctc": ctc}
        loss = ctc
        if self.a.guide:
            most = min(int(lengths_here.max()), self.helper.longest)
            table = torch.full((n, most), -1, device=self.device)
            letters = torch.arange(most, device=self.device)[None]
            table[letters < lengths[:, None]] = labels
            with self.precision() if not self.a.guide_float else torch.autocast(self.device.type, enabled=False):
                guided = self.helper(features if not self.a.guide_float else features.float(), table, (widths + 3) // 4)
            named["guide"] = guided
            loss = ctc + self.a.guide * guided
        if self.teacher:
            with torch.no_grad(), self.precision():
                known = self.teacher(x)
            known = steps_of(known.float(), self.classes).log_softmax(-1).transpose(0, 1)
            here = torch.arange(logs.shape[0] // self.a.letters, device=self.device)[:, None] < (widths + 3) // 4
            here = here.repeat_interleave(self.a.letters, 0)
            apart = F.kl_div(logs, known, reduction="none", log_target=True).sum(-1)
            named["teacher"] = (apart * here).sum() / lengths.sum()
            loss = loss + self.a.follow * named["teacher"]
        return loss, n, named

    @torch.no_grad()
    def check(self) -> dict:
        result = {}
        for name in self.a.check + self.a.watch:
            name, _, rise = name.partition(":")
            shards = sorted((DATA / "lines" / name).glob("*.npz"))
            lines = [line for shard in shards[:3] for line in read(shard)][: self.a.check_lines]
            wrong = total = 0
            for text, found in self.read(lower(lines, int(rise or 0))):
                wrong, total = wrong + distance(plain(text), plain(found)), total + len(plain(text))
            result[name] = round(100 * wrong / max(total, 1), 3)
        # All sets count the same, though they differ in how hard they are.
        counted = [result[name.partition(":")[0]] for name in self.a.check]
        result["score"] = float(np.exp(np.mean([np.log(max(v, 1e-3)) for v in counted])))
        return result

    def read(self, lines):
        """Pairs of the true text and what the network reads."""
        order = sorted(range(len(lines)), key=lambda i: lines[i][0].shape[1])
        for i in range(0, len(order), 128):
            some = [lines[j] for j in order[i : i + 128]]
            width = -(-max(pixels.shape[1] for pixels, _ in some) // 64) * 64
            x = np.zeros((len(some), 1, 32, width), np.float32)
            for row, (pixels, _) in zip(x, some):
                row[0, :, : pixels.shape[1]] = pixels / np.float32(255)
            with self.precision():
                scores = self.net(torch.from_numpy(x).to(self.device, memory_format=torch.channels_last))
            best = steps_of(scores.float(), self.classes).argmax(-1).cpu().numpy()
            for row, (pixels, text) in zip(best, some):
                row = row[: best.shape[1] * pixels.shape[1] // width]
                fresh = np.flatnonzero((row > 0) & (row != np.concatenate([[0], row[:-1]])))
                yield text, "".join(BROAD[c - 1] for c in row[fresh])

    def export(self):
        texts = {"model": "reader", "charset": BROAD, "rise": str(RISE), "arch": self.a.arch, "steps": str(self.step)}
        self.net.export(texts).write(self.folder / "reader.ntr")


def arguments():
    p = LongRun.arguments(hours=4, rate=4e-3)
    p.add_argument("--arch", default="broad-m", choices=list(READERS))
    p.add_argument("--letters", type=int, default=1, help="how many steps of CTC each 4 px have")
    p.add_argument("--mix", nargs="+", required=True, metavar="NAME[:ROWS]=SHARE")
    p.add_argument("--columns", type=int, default=400_000, help="pixels across in one batch")
    p.add_argument("--loaders", type=int, default=3, help="threads that make batches")
    p.add_argument("--guide", type=float, default=0.5, help="how much the helper's loss counts; 0 is without it")
    # At the full rate the helper broke down a trial on an RTX 3090 after 300 steps (2026-12-26).
    p.add_argument("--helper-rate", type=float, default=0.25, help="the helper's rate, as a share of --rate")
    p.add_argument("--guide-float", action="store_true", help="the helper in 32-bit numbers, also on a GPU")
    p.add_argument("--teacher", help="the run of a larger reader to learn from")
    p.add_argument("--follow", type=float, default=1.0, help="how much the difference to the teacher counts")
    p.add_argument("--wear", type=float, default=0.8, help="the most damage that lines get, from 0 to 1")
    p.add_argument("--wear-real", type=float, default=0.45, help="the same for lines from scans, which have their own")
    p.add_argument("--check", nargs="+", default=[f"val-clean:{RISE}", f"val-mixed:{RISE}", f"real-test:{RISE}", f"pdf-test:{RISE}"])
    p.add_argument("--watch", nargs="*", default=[f"real-test-languages:{RISE}"], help="measured too, but not in the score")
    p.add_argument("--check-lines", type=int, default=4000)
    return p


def main():
    BroadReader(arguments().parse_args()).run()


if __name__ == "__main__":
    main()
