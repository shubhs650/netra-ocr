# SPDX-License-Identifier: Apache-2.0
"""Wear and dirt for whole batches of lines, on the device that trains.

    wear = Wear("cuda", seed)
    x = wear(x, level, widths)      x is [lines, 1, 32, columns], where 0 is paper and 1 is ink

`damage.py` does this to a page before its lines are cut, which is truer and takes a CPU core for each 60
lines a second. A GPU reads thousands. So each stored line is seen many times, and never twice the same.
`level` is a number from 0 to 1 for each line, and `widths` says how many columns each one has.
"""

import math

import torch
from torch.nn import functional as F


class Wear:
    def __init__(self, device, seed: int):
        self.device = device
        self.random = torch.Generator(device)
        self.random.manual_seed(seed)
        k = torch.arange(8, device=device)
        # The transform of JPEG files, as 64 filters of 8 x 8 pixels.
        rows = torch.cos((2 * k[None] + 1) * k[:, None] * math.pi / 16) * 0.5
        rows[0] /= math.sqrt(2)
        self.waves = torch.einsum("ay,bx->abyx", rows, rows).reshape(64, 1, 8, 8)
        # High frequencies lose the most.
        self.steps = (1 + k[:, None] + k[None]).reshape(1, 64, 1, 1).float()

    def number(self, n: int, low=0.0, high=1.0) -> torch.Tensor:
        return low + (high - low) * torch.rand(n, 1, 1, 1, device=self.device, generator=self.random)

    def some(self, share: torch.Tensor) -> torch.Tensor:
        """Which lines get a kind of damage: each with its own chance."""
        return torch.rand(share.shape, device=self.device, generator=self.random) < share

    def noise(self, n: int, h: int, w: int, cell: int = 1) -> torch.Tensor:
        """Normal noise that changes over about `cell` pixels."""
        if cell == 1:
            return torch.randn(n, 1, h, w, device=self.device, generator=self.random)
        size = (max(2, math.ceil(h / cell) + 1), max(2, math.ceil(w / cell) + 1))
        small = torch.randn(n, 1, *size, device=self.device, generator=self.random)
        return F.interpolate(small, (h, w), mode="bilinear", align_corners=True)

    def moved(self, x: torch.Tensor, level: torch.Tensor, widths: torch.Tensor) -> torch.Tensor:
        """Cut a bit too high or low, too large or small, stretched, with a slope, or from a bent page."""
        n, _, h, w = x.shape
        rows = (torch.arange(h, device=self.device) + 0.5).view(1, h, 1)
        columns = (torch.arange(w, device=self.device) + 0.5).view(1, 1, w)
        flat = lambda t: t.view(n, 1, 1)
        much = (0.3 + 0.7 * flat(level)) * flat(level).ceil()
        wide = 1 + flat(self.number(n, -0.10, 0.07)) * much  # above 1 the text gets narrower
        wide = torch.maximum(wide, flat(widths.to(x)) / w)  # and it may not run out of the image
        high = 1 + flat(self.number(n, -0.07, 0.09)) * much
        shift = flat(self.number(n, -1.3, 1.3)) * much
        slope = flat(self.number(n, -1.2, 1.2)) * much / w
        bend = flat(self.number(n, 0, 0.8)) * much * flat(self.some(0.3 * level))
        period = flat(self.number(n, 200, 1500))
        start = flat(self.number(n, 0, 2 * math.pi))
        across = (columns * wide).expand(n, h, w)
        down = (rows - h / 2) * high + h / 2 + shift + slope * (columns - w / 2)
        down = down + bend * torch.sin(columns * 2 * math.pi / period + start)
        grid = torch.stack([across * 2 / w - 1, down * 2 / h - 1], -1)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    def blurred(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Each line with its own width of blur, in pixels."""
        n, _, h, w = x.shape
        k = torch.arange(-4, 5, device=self.device).float()
        taps = torch.exp(-0.5 * (k[None] / sigma.view(n, 1).clamp_min(0.05)) ** 2)
        taps = taps / taps.sum(1, keepdim=True)
        y = F.conv2d(F.pad(x.view(1, n, h, w), (4, 4, 4, 4)), taps.view(n, 1, 1, 9), groups=n)
        return F.conv2d(y, taps.view(n, 1, 9, 1), groups=n).view(n, 1, h, w)

    def saved(self, x: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        """As a JPEG file that keeps each frequency in steps of this size."""
        n, _, h, w = x.shape
        y = F.conv2d(x, self.waves, stride=8)
        steps = step * self.steps
        return F.conv_transpose2d((y / steps).round() * steps, self.waves, stride=8)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, level: torch.Tensor, widths: torch.Tensor) -> torch.Tensor:
        n, _, h, w = x.shape
        level = level.view(n, 1, 1, 1).to(x)
        x = self.moved(x, level, widths)
        keep = lambda chance, new, old: torch.where(self.some(chance * level.ceil()), new, old)
        # What the scan or the copy loses.
        x = keep(0.2 + 0.4 * level, self.blurred(x, self.number(n, 0.2, 0.55) + 0.75 * level * self.number(n)), x)
        # Ink that didn't cover, in grains or in patches.
        cell = (1, 2, 4, 10, 30)[int(torch.randint(5, (1,), device=self.device, generator=self.random))]
        faded = x * (1 - self.number(n, 0.05, 0.6) * level * (self.noise(n, h, w, cell) + 0.6)).clamp(0, 1.2)
        x = keep(0.05 + 0.3 * level, faded, x)
        # Strokes get thinner or thicker, and edges harder.
        at = 0.5 + self.number(n, -0.25, 0.2) * level + self.noise(n, h, w, 2) * self.number(n, 0, 0.12) * level
        hard = ((x - at) * torch.exp(self.number(n, 0.0, 2.2)) + 0.5).clamp(0, 1)
        x = keep(0.05 + 0.5 * level, hard, x)
        # The print of the other side, and stains.
        other = torch.roll(x.flip(0, 3), (int(h * 0.4), int(w * 0.3)), (2, 3))
        x = keep(0.2 * level, torch.maximum(x, x + other * self.number(n, 0.03, 0.3) * level), x)
        x = keep(0.3 * level, x + self.noise(n, h, w, 12) * self.number(n, 0.0, 0.12), x)
        x = keep(0.1 + 0.5 * level, x + self.noise(n, h, w) * self.number(n, 0.0, 0.03 + 0.13), x)
        dirt = self.noise(n, h, w) > 2.6 + 1.5 * (1 - level) + self.number(n)
        x = keep(0.25 * level, torch.where(dirt, self.number(n).round().expand_as(x), x), x)
        if h % 8 == 0 and w % 8 == 0:
            x = keep(0.1 + 0.3 * level, self.saved(x, self.number(n, 0.02, 0.05 + 0.2) * (0.2 + level)), x)
        # Lines get their full contrast back when they are cut, but not exactly.
        most = x.flatten(1).amax(1).view(n, 1, 1, 1).clamp_min(0.4)
        power = torch.exp(self.number(n, -0.45, 0.45) * level.ceil())
        return (x / most).clamp(1e-4, 1) ** power
