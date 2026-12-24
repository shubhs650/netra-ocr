# SPDX-License-Identifier: Apache-2.0
"""What printers, copiers, scanners and time do to a page.

    grey = damage(ink, rng, level)      ink and grey are uint8 images, at 200 dpi

`ink` is 255 where the page is fully printed. `level` goes from 0, a clean page, to 1.
"""

import math
import random

import cv2
import numpy as np

_noise = np.random.default_rng(20261224).standard_normal((1200, 4096)).astype(np.float32)


def noise(rng: random.Random, h: int, w: int) -> np.ndarray:
    """Normal noise. A window of one large image, as making it anew would take too long."""
    if h > _noise.shape[0] or w > _noise.shape[1]:
        tiles = np.tile(_noise, (h // _noise.shape[0] + 1, w // _noise.shape[1] + 1))
        return tiles[:h, :w]
    y, x = rng.randrange(_noise.shape[0] - h + 1), rng.randrange(_noise.shape[1] - w + 1)
    out = _noise[y : y + h, x : x + w]
    return out[:: rng.choice((1, -1)), :: rng.choice((1, -1))]


def smooth(rng: random.Random, h: int, w: int, cell: float) -> np.ndarray:
    """Noise that changes over about `cell` pixels."""
    gh, gw = max(2, math.ceil(h / cell) + 1), max(2, math.ceil(w / cell) + 1)
    small = np.ascontiguousarray(noise(rng, min(gh, 1200), min(gw, 4096)))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC if cell > 3 else cv2.INTER_LINEAR)


def blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma) if sigma > 0.15 else image


def wave(ink: np.ndarray, rng: random.Random, most: float) -> np.ndarray:
    """Bends the rows, as a page that doesn't lie flat."""
    h, w = ink.shape
    period = rng.uniform(300, 2500)
    x = np.arange(w, dtype=np.float32)
    shift = rng.uniform(0.2, 1) * most * np.sin(2 * np.pi * (x / period + rng.random()))
    ys = np.arange(h, dtype=np.float32)[:, None] + shift.astype(np.float32)
    return cv2.remap(ink, np.broadcast_to(x, (h, w)).copy(), ys, cv2.INTER_LINEAR)


def scan(ink: np.ndarray, rng: random.Random, level: float) -> np.ndarray:
    """The print as a scanner sees it: ink from 0 to 1. This is where letters break and touch."""
    h, w = ink.shape
    x = ink.astype(np.float32) / 255
    u = rng.random
    # The scan's resolution. Text that is small already can't lose as much.
    down = 1.0
    if u() < 0.25 + 0.4 * level:
        down = 1 + rng.random() * (0.35 + 0.95 * level)
    fine = 1.0
    if down > 1.03:
        x = cv2.resize(x, (max(8, round(w / down)), max(8, round(h / down))), interpolation=cv2.INTER_AREA)
        fine = 1 / down
    sh, sw = x.shape
    x = blur(x, rng.uniform(0.0, 0.5 + 0.75 * level) * fine**0.5)
    if u() < 0.05 + 0.35 * level:  # ink that didn't cover, in patches or in grains
        cell = rng.choice((1.5, 3, 8, 30, 120))
        x = x * np.clip(1 - rng.uniform(0.1, 0.25 + 0.4 * level) * (smooth(rng, sh, sw, cell) + 0.6), 0, 1.2)
    if u() < 0.15 + 0.65 * level:
        # Strokes become thinner or thicker, and edges harder, up to only black and white.
        at = 0.5 + rng.uniform(-0.28, 0.24) * (0.3 + 0.7 * level)
        if u() < 0.6:
            at = at + smooth(rng, sh, sw, rng.choice((1.5, 2.5, 6, 40))) * rng.uniform(0, 0.05 + 0.13 * level)
        slope = math.exp(rng.uniform(0.2, 3.2))
        x = np.clip((x - at) * slope + 0.5, 0, 1)
    if down > 1.03:
        how = rng.choice((cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_CUBIC, cv2.INTER_NEAREST))
        x = cv2.resize(x, (w, h), interpolation=how)
    return x


def paper(x: np.ndarray, rng: random.Random, level: float) -> np.ndarray:
    """Puts ink on paper, with the paper's color, stains, the other side and dirt."""
    h, w = x.shape
    u = rng.random
    white = 255.0 if u() < 0.35 * (1.3 - level) else rng.uniform(255 - 95 * (0.25 + 0.75 * level), 255)
    black = 0.0 if u() < 0.4 else rng.uniform(0, 60 + 70 * level)
    black = min(black, white - 70)
    ground = np.full((1, 1), white, np.float32)
    if u() < 0.1 + 0.45 * level:  # uneven light
        gy, gx = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None], np.linspace(-0.5, 0.5, w, dtype=np.float32)
        ground = ground + gy * rng.uniform(-15, 15) * (1 + level) + gx * rng.uniform(-30, 30) * (1 + level)
    if u() < 0.05 + 0.4 * level:  # stains and grain
        ground = ground + smooth(rng, h, w, rng.choice((2, 5, 20, 80))) * rng.uniform(1, 4 + 8 * level)
    if u() < 0.3 * level:  # the print on the other side shows through
        back = blur(np.roll(x[:, ::-1], (rng.randrange(-h, h), rng.randrange(-w, w)), (0, 1)), rng.uniform(0.8, 2.5))
        ground = ground - np.ascontiguousarray(back) * rng.uniform(8, 25 + 45 * level)
    out = ground + (black - ground) * x
    if u() < 0.15 + 0.55 * level:
        out = out + noise(rng, h, w) * rng.uniform(1, 5 + 20 * level**1.5)
    if u() < 0.4 * level:  # specks of dirt and holes in the ink
        n = int(h * w * rng.uniform(0.01, 1) ** 2 * (0.0005 + 0.007 * level)) + 1
        ys = np.fromiter((rng.randrange(h) for _ in range(n)), np.int64, n)
        xs = np.fromiter((rng.randrange(w) for _ in range(n)), np.int64, n)
        spots = np.zeros((h, w), np.uint8)
        spots[ys, xs] = 1
        if u() < 0.6:
            spots = cv2.dilate(spots, np.ones((rng.randint(1, 3), rng.randint(1, 3)), np.uint8))
        out = np.where(spots > 0, black if u() < 0.6 else white, out)
    if u() < 0.06 * level:  # a streak down or across the scan
        at, tone = rng.random(), rng.uniform(black, white)
        thick = rng.randint(1, 2)
        if u() < 0.7:
            out[:, int(at * w) : int(at * w) + thick] = tone
        else:
            out[int(at * h) : int(at * h) + thick, :] = tone
    return np.clip(np.broadcast_to(out, (h, w)) + 0.5, 0, 255).astype(np.uint8)


def jpeg(grey: np.ndarray, rng: random.Random, level: float) -> np.ndarray:
    quality = int(rng.uniform(88 - 65 * level, 95))
    _, data = cv2.imencode(".jpg", grey, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def damage(ink: np.ndarray, rng: random.Random, level: float) -> np.ndarray:
    if level > 0 and rng.random() < 0.3 * level:
        ink = wave(ink, rng, 2.5)
    if level <= 0:
        return 255 - ink
    grey = paper(scan(ink, rng, level), rng, level)
    if rng.random() < 0.3 + 0.3 * level:
        grey = jpeg(grey, rng, level)
    return grey


def random_level(rng: random.Random) -> float:
    """A quarter of all training pages is clean, and few are at the worst."""
    return 0.0 if rng.random() < 0.22 else rng.random() ** 1.15
