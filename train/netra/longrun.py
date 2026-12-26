# SPDX-License-Identifier: Apache-2.0
"""The training loop for a rented GPU, which every larger network shares.

A run gets hours, not steps, since hours are what is paid for. The rate follows the time that is used up, so
a run always ends with its small last steps, on a slow machine too. It can be stopped at any moment, and the
same command goes on from the last checkpoint with the time that is left. Beside the weights, its folder has:

    log.jsonl     a line for each check: errors, speed, and how long the GPU waited for data
    status.json   the newest state, for `train/gpu/pod.py status`
"""

import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .paths import RUNS

SAVE_EVERY = 600  # seconds between checkpoints, which is what a crash can cost


class LongRun:
    """A kind of network gives `batches`, `loss`, `check` and `export`. `loss` returns the sum to lower, how many
    examples it had, and named numbers for the log."""

    keep = 0.9998  # of the running mean of the weights, at each step

    @staticmethod
    def arguments(hours: float, rate: float) -> argparse.ArgumentParser:
        p = argparse.ArgumentParser()
        p.add_argument("--run", required=True, help="the run's name")
        p.add_argument("--hours", type=float, default=hours, help="that the training takes, without the checks")
        p.add_argument("--rate", type=float, default=rate, help="the highest one")
        p.add_argument("--decay", type=float, default=0.03)
        p.add_argument("--warm", type=float, default=0.03, help="the share of the time in which the rate rises")
        p.add_argument("--start", help="a run whose weights to start from")
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--checks", type=int, default=12, help="how often to measure, evenly over the time")
        p.add_argument("--steps", type=int, default=0, help="stops after so many, for a rehearsal")
        return p

    def __init__(self, a, net: torch.nn.Module, helper: torch.nn.Module | None = None):
        """`helper` only takes part in training."""
        self.a = a
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            # Trying out the ways to convolve makes a step 6% faster, but takes 12 seconds for each new size of a
            # batch (RTX 3090). Lines come in some 50 sizes, so that pays only in a long run.
            torch.backends.cudnn.benchmark = a.hours >= 6
            torch.set_float32_matmul_precision("high")
        self.folder: Path = RUNS / a.run
        self.folder.mkdir(parents=True, exist_ok=True)
        self.net = net.to(self.device, memory_format=torch.channels_last)
        self.helper = helper.to(self.device) if helper else None
        self.parts = torch.nn.ModuleList([p for p in (self.net, self.helper) if p is not None])
        # A helper may learn at its own share of the rate, as a decoder with attention takes less than a CNN.
        groups = []
        for part, scale in ((self.net, 1.0), (self.helper, getattr(a, "helper_rate", 1.0))):
            if part is not None:
                groups += [{"params": [p for p in part.parameters() if p.ndim > 1], "weight_decay": a.decay, "scale": scale},
                           {"params": [p for p in part.parameters() if p.ndim <= 1], "weight_decay": 0.0, "scale": scale}]
        self.optimizer = torch.optim.AdamW(groups, lr=a.rate, betas=(0.9, 0.98), fused=True)
        self.step, self.used, self.checks_done, self.best = 0, 0.0, 0, math.inf
        path = self.folder / "last.pt"
        # After each breakdown the run goes on at half the rate, from the running mean of its weights, which lags
        # behind what went wrong, and with a fresh optimizer. So a rate that a trial found for a smaller network
        # can't cost a long run more than minutes.
        self.falls = int((self.folder / "broke").read_text()) if (self.folder / "broke").exists() else 0
        a.rate *= 0.5**self.falls
        if path.exists():
            state = torch.load(path, map_location=self.device)
            self.parts.load_state_dict(state["parts"])
            self.mean = state["mean"]
            self.step, self.used, self.checks_done, self.best = (state[k] for k in ("step", "used", "checks_done", "best"))
            if state.get("falls", 0) == self.falls:
                self.optimizer.load_state_dict(state["optimizer"])
            else:
                self.net.load_state_dict(self.mean)
                print(f"broke down {self.falls} times: goes on from the running mean, at the rate {a.rate:.1e}", flush=True)
            print(f"goes on from step {self.step}, after {self.used / 3600:.2f} of {a.hours} hours", flush=True)
        else:
            if a.start:
                self.take(torch.load(RUNS / a.start / "best.pt", map_location=self.device)["mean"])
            self.mean = self.weights()

    def take(self, weights: dict[str, torch.Tensor]):
        """Starts from another run's weights. Layers of another shape start new."""
        own = self.net.state_dict()
        fits = {k: v for k, v in weights.items() if k in own and own[k].shape == v.shape}
        self.net.load_state_dict(fits, strict=False)
        print(f"starts with {len(fits)} of {len(own)} tensors of {self.a.start}", flush=True)

    def weights(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.net.state_dict().items()}

    @property
    def share(self) -> float:
        """How much of the time is used up, from 0 to 1."""
        if self.a.steps:
            return min(self.step / self.a.steps, 1.0)
        return min(self.used / (self.a.hours * 3600), 1.0)

    def rate(self) -> float:
        warm, share = self.a.warm, self.share
        if share < warm:
            return self.a.rate * max(share / warm, 0.01)
        part = (share - warm) / (1 - warm)
        return self.a.rate * (0.005 + 0.995 * 0.5 * (1 + math.cos(math.pi * part)))

    def precision(self):
        """Numbers of 16 bits are faster on a GPU, and slower on most CPUs."""
        return torch.autocast(self.device.type, torch.bfloat16, enabled=self.device.type == "cuda")

    @torch.no_grad()
    def look(self, image: np.ndarray) -> np.ndarray:
        """What the network gives for one image of bytes, for checks."""
        x = torch.from_numpy(image[None, None].astype(np.float32) / 255).to(self.device, memory_format=torch.channels_last)
        with self.precision():
            return self.net(x)[0].float().cpu().numpy()

    @contextlib.contextmanager
    def averaged(self):
        """The mean of the weights over the last steps does better than the last ones."""
        now, tries_out = self.weights(), torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = False  # a check has other sizes, each only once or twice
        self.net.load_state_dict(self.mean)
        self.net.eval()
        yield
        self.net.load_state_dict(now)
        self.net.train()
        torch.backends.cudnn.benchmark = tries_out

    def save(self, name: str = "last"):
        state = {"mean": self.mean, "arch": getattr(self.a, "arch", ""), "step": self.step, "used": self.used}
        if name == "last":
            state |= {"parts": self.parts.state_dict(), "optimizer": self.optimizer.state_dict(),
                      "checks_done": self.checks_done, "best": self.best, "falls": self.falls}
        part = self.folder / f"{name}.part"
        torch.save(state, part)
        part.rename(self.folder / f"{name}.pt")

    def report(self, state: str, **more):
        left = self.a.hours * 3600 - self.used
        text = {"run": self.a.run, "state": state, "step": self.step, "hours": round(self.used / 3600, 3),
                "of": self.a.hours, "minutes_left": round(max(left, 0) / 60, 1), "at": time.strftime("%Y-%m-%d %H:%M:%S"), **more}
        part = self.folder / "status.part"
        part.write_text(json.dumps(text))
        part.rename(self.folder / "status.json")

    def measure(self, numbers: dict) -> None:
        with self.averaged():
            result = self.check()
            self.export()
        self.checks_done += 1
        line = {"step": self.step, "hours": round(self.used / 3600, 3), "rate": round(self.rate(), 7), **numbers, **result}
        with open(self.folder / "log.jsonl", "a") as f:
            print(json.dumps(line), file=f)
        print(json.dumps(line), flush=True)
        if result["score"] < self.best:
            self.best = result["score"]
            self.save("best")
        self.save()

    def run(self):
        a, batches = self.a, iter(self.batches())
        self.parts.train()
        sums, count, waited, trained, bad, saved, skipped = {}, 0, 0.0, 0.0, 0, time.time(), 0
        losses = []
        clock = time.time()
        while self.share < 1:
            for group in self.optimizer.param_groups:
                group["lr"] = self.rate() * group.get("scale", 1.0)
            before = time.time()
            batch = next(batches)
            waited += time.time() - before
            loss, examples, named = self.loss(batch)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            length = torch.nn.utils.clip_grad_norm_(self.parts.parameters(), 2.0)
            # A step whose gradient is no number would spoil the weights for good, so its gradient becomes 0. This
            # waits for nothing, unlike a test in Python.
            unfit = ~torch.isfinite(length)
            for p in self.parts.parameters():
                if p.grad is not None:
                    p.grad.masked_fill_(unfit, 0.0)
            losses.append((loss.detach(), length.detach(), {k: v.detach() for k, v in named.items()}))
            self.optimizer.step()
            self.step += 1
            count += examples
            keep = min(self.keep, (1 + self.step) / (20 + self.step))
            with torch.no_grad():
                own, mean = [], []
                for k, v in self.net.state_dict().items():
                    if v.dtype.is_floating_point:
                        own.append(v)
                        mean.append(self.mean[k])
                torch._foreach_lerp_(mean, own, 1 - keep)
            if len(losses) >= 50 or self.share >= 1:
                # Only here does the program wait for the GPU, so that it never runs out of work.
                values = [(float(x), float(y), {k: float(v) for k, v in n.items()}) for x, y, n in losses]
                losses = []
                now = time.time()
                self.used, trained, clock = self.used + now - clock, trained + now - clock, now
                fine = [math.isfinite(x) and math.isfinite(y) for x, y, _ in values]
                skipped += len(fine) - sum(fine)
                if not all(fine):
                    print(f"step {self.step}: {len(fine) - sum(fine)} of {len(fine)} steps without a number, left out", flush=True)
                # Single bad steps are left out; many in a row mean that the run has broken down.
                bad = bad + 1 if sum(fine) < len(fine) / 2 else 0
                if bad >= 3 or not all(v.isfinite().all() for v in self.parts.parameters()):
                    (self.folder / "broke").write_text(f"{self.falls + 1}\n")
                    raise SystemExit("the run has broken down; the next start goes on at half the rate")
                values = [v for v, ok in zip(values, fine) if ok] or values
                sums = {"loss": float(np.mean([x for x, _, _ in values])),
                        **{k: float(np.mean([n[k] for _, _, n in values])) for k in values[0][2]}}
                numbers = {k: round(v, 4) for k, v in sums.items()}
                numbers |= {"per_second": round(count / max(trained, 1e-9)), "waiting_percent": round(100 * waited / max(trained, 1e-9), 1),
                            "steps_left_out": skipped}
                if torch.cuda.is_available():
                    # What the run has held at most, so that the plan's `memory` can be set from it.
                    numbers["gpu_gb_most"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
                self.report("training", **numbers)
                if self.step % 1000 < 50:
                    print(f"step {self.step} at {self.share:.1%} rate {self.rate():.1e} {numbers}", flush=True)
                if self.share >= (self.checks_done + 1) / a.checks or self.share >= 1:
                    self.report("checking", **numbers)
                    self.measure(numbers)
                    count, waited, trained, saved = 0, 0.0, 0.0, time.time()
                elif now - saved > SAVE_EVERY:
                    self.save()
                    saved = time.time()
                clock = time.time()
        self.report("done", score=round(self.best, 4))
        (self.folder / "done").touch()
