# SPDX-License-Identifier: Apache-2.0
"""Makes tests/fixtures/jpeg: small JPEG files of all the kinds that the engine reads, and what
libjpeg makes of their grey component. Needs Pillow and NumPy.

    python tests/make_jpegs.py
"""

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

FOLDER = Path(__file__).parent / "fixtures" / "jpeg"
KINDS = {
    "grey": ("L", (97, 75), dict(quality=80)),
    "grey_fine": ("L", (64, 48), dict(quality=98)),
    "color": ("RGB", (97, 75), dict(quality=75)),  # colors at half the width and height
    "color_full": ("RGB", (83, 61), dict(quality=85, subsampling=0)),
    "color_across": ("RGB", (90, 70), dict(quality=60, subsampling=1, optimize=True)),
    "restarts": ("RGB", (100, 90), dict(quality=70, restart_marker_blocks=2)),
    "restarts_grey": ("L", (75, 97), dict(quality=50, restart_marker_rows=1)),
    "coarse": ("RGB", (97, 75), dict(quality=5)),
    "one_pixel": ("L", (1, 1), dict(quality=80)),
    "narrow": ("RGB", (3, 40), dict(quality=80)),
}


def picture(width, height, rng):
    """Paper, a ramp, strokes like those of letters, and noise in one corner."""
    ramp = np.linspace(255, 120, width)[None, :, None].repeat(height, 0).repeat(3, 2)
    ramp[: height // 3, : width // 3] = rng.integers(0, 256, (height // 3, width // 3, 3))
    image = Image.fromarray(ramp.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for _ in range(25):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        color = tuple(int(c) for c in rng.integers(0, 120, 3))
        dx, dy = (int(d) for d in rng.integers(-12, 13, 2))
        draw.line((x, y, x + dx, y + dy), fill=color, width=int(rng.integers(1, 4)))
    return image


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    for name, (mode, size, options) in KINDS.items():
        data = io.BytesIO()
        picture(*size, rng).convert(mode).save(data, "JPEG", **options)
        (FOLDER / f"{name}.jpg").write_bytes(data.getvalue())
        image = Image.open(io.BytesIO(data.getvalue()))
        image.draft("L", image.size)
        assert image.mode == "L" and image.size == size
        (FOLDER / f"{name}.pgm").write_bytes(b"P5\n%d %d\n255\n" % size + image.tobytes())


if __name__ == "__main__":
    main()
