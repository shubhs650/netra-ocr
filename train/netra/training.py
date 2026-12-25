# SPDX-License-Identifier: Apache-2.0
"""The training loop that both models share. A stopped run goes on from its last checkpoint."""

import argparse
import contextlib
import json
import math
import os
import queue
import threading
import time

import numpy as np
import torch

from .graph import Net
from .paths import RUNS

# Batches come in many widths, and oneDNN would build its kernels again for most of them.
os.environ.setdefault("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "20000")


def ahead(batches, n=8):
    """Makes the next batches while the model learns from this one."""
    q = queue.Queue(n)

    def fill():
        try:
            for b in batches:
                q.put(b)
        except Exception as e:
            q.put(e)

    threading.Thread(target=fill, daemon=True).start()
    while True:
        batch = q.get()
        if isinstance(batch, Exception):
            raise batch
        yield batch


class Training:
    texts: dict[str, str] = {}

    @staticmethod
    def arguments(archs) -> argparse.ArgumentParser:
        p = argparse.ArgumentParser()
        p.add_argument("--run", required=True, help="the run's name")
        p.add_argument("--arch", default="base", choices=list(archs))
        p.add_argument("--data", help="which of the made data to learn from")
        p.add_argument("--start", help="a finished run whose weights to start from")
        p.add_argument("--seed", type=int, default=1, help="another one for each run whose weights are averaged")
        p.add_argument("--steps", type=int)
        p.add_argument("--rate", type=float)
        p.add_argument("--decay", type=float, default=0.02)
        p.add_argument("--every", type=int, help="steps between checks")
        p.add_argument("--threads", type=int, default=0)
        p.add_argument("--minutes", type=float, default=0, help="stops after this time")
        return p

    def __init__(self, a, graph, prepare=lambda net: None):
        self.a = a
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if a.threads:
            torch.set_num_threads(a.threads)
        self.folder = RUNS / a.run
        self.folder.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(a.seed)
        self.net = Net(graph)
        prepare(self.net)
        self.net = self.net.to(self.device, memory_format=torch.channels_last)
        self.mean = self.weights()
        decay = [p for p in self.net.parameters() if p.ndim > 1]
        rest = [p for p in self.net.parameters() if p.ndim <= 1]
        self.optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": a.decay}, {"params": rest, "weight_decay": 0.0}],
            lr=a.rate, betas=(0.9, 0.98), fused=True)
        self.step, self.log = 0, []
        path = self.folder / "last.pt"
        if path.exists():
            state = torch.load(path, map_location=self.device)
            self.net.load_state_dict(state["net"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.mean, self.step, self.log = state["mean"], state["step"], state["log"]
            print(f"goes on from step {self.step}")
        elif a.start:
            self.mean = self.started(torch.load(RUNS / a.start / "last.pt", map_location=self.device)["mean"])
            self.net.load_state_dict(self.mean)
            self.mean = self.weights()

    def started(self, weights: dict) -> dict:
        """What another run's weights become at the start of this one."""
        return weights

    def weights(self):
        return {k: v.detach().clone() for k, v in self.net.state_dict().items()}

    def save(self):
        state = {"net": self.net.state_dict(), "optimizer": self.optimizer.state_dict(),
                 "mean": self.mean, "step": self.step, "log": self.log, "arch": self.a.arch}
        torch.save(state, self.folder / "last.part")
        (self.folder / "last.part").rename(self.folder / "last.pt")

    def rate(self) -> float:
        """Rises for the first steps, then falls along a cosine."""
        warm = min(1000, self.a.steps // 10)
        if self.step < warm:
            return self.a.rate * (self.step + 1) / warm
        part = min((self.step - warm) / max(1, self.a.steps - warm), 1)
        return self.a.rate * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * part)))

    def precision(self):
        return torch.autocast(self.device.type, torch.bfloat16)

    @contextlib.contextmanager
    def averaged(self):
        """The mean of the weights over the last steps does better than the last ones."""
        now = self.weights()
        self.net.load_state_dict(self.mean)
        self.net.eval()
        yield
        self.net.load_state_dict(now)
        self.net.train()

    def run(self):
        a = self.a
        batches = self.batches()
        self.net.train()
        start, seen, losses = time.time(), 0, []
        while self.step < a.steps:
            for group in self.optimizer.param_groups:
                group["lr"] = self.rate()
            loss, count = self.loss(next(batches))
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.optimizer.step()
            self.step += 1
            seen += count
            losses.append(loss.item())
            keep = min(0.9995, (1 + self.step) / (20 + self.step))
            with torch.no_grad():
                for k, v in self.net.state_dict().items():
                    if v.dtype.is_floating_point:
                        self.mean[k].lerp_(v, 1 - keep)
            if self.step % 200 == 0:
                rate = seen / (time.time() - start)
                print(f"step {self.step} loss {np.mean(losses):.4f} rate {self.rate():.2e} {rate:.0f}/s", flush=True)
                losses = []
            late = a.minutes and time.time() - start > a.minutes * 60
            if self.step % a.every == 0 or self.step == a.steps:
                with self.averaged():
                    result = {"step": self.step, **self.check()}
                self.log.append(result)
                print(json.dumps(result), flush=True)
                self.export()
                self.save()
            elif late:
                self.save()
            if late and self.step < a.steps:
                print("time is up; the same command goes on from here")
                return

    def export(self):
        path = self.folder / f"{self.texts['model']}.ntr"
        with self.averaged():
            texts = {**self.texts, "arch": self.a.arch, "steps": str(self.step)}
            self.net.export(texts).write(path)
