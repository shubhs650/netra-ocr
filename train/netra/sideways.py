# SPDX-License-Identifier: Apache-2.0
"""Text that runs up or down an upright page: the twin of src/sideways.rs, which explains it."""

import numpy as np

from .page import Line

MOST_CHARS = 3
SURE = 0.99
LONGEST = 2.5  # in heights of the line
INKED = 64  # of 255
# Shares of the line's length, which is about the height of the sideways letters.
WIDEST_SPACE = 0.45
USUAL_SPACE = 0.15
SHORTEST = 2.5
FURTHEST = 12.0
FEWEST_LETTERS = 4
BESIDE = (0.15, 0.6)
MOST_BESIDE = 0.2
IN_STRIP = 0.8


def is_suspect(text: str, confidence: float) -> bool:
    return len(text) <= MOST_CHARS and confidence < SURE and not any(char in "0123456789" for char in text)


def find_sideways(ink: np.ndarray, suspects: list[Line]) -> list[bool]:
    seen = [place for place in suspects if goes_on(ink, place)]
    return [any(place is other or is_in_strip(place, other) for other in seen) for place in suspects]


def is_in_strip(place: Line, other: Line) -> bool:
    along = (place.cx - other.cx) * other.ux + (place.cy - other.cy) * other.uy
    half, other_half = place.length / 2, other.length / 2
    return min(along + half, other_half) - max(along - half, -other_half) > IN_STRIP * place.length


def goes_on(ink: np.ndarray, place: Line) -> bool:
    length, half = place.length, place.length / 2
    if length >= LONGEST * place.height:
        return False
    near, furthest = int(place.height / 2), int(FURTHEST * length)
    reach = max(near, furthest)
    rows = np.arange(-reach, reach + 1)

    def inked_rows(start: float, end: float) -> np.ndarray:
        """Which of the rows have ink between two places along the line."""
        along = start + np.arange(int(max(end - start, 0)) + 1)
        x = np.floor(place.cx + along * place.ux - rows[:, None] * place.uy)
        y = np.floor(place.cy + along * place.uy + rows[:, None] * place.ux)
        inside = (x >= 0) & (y >= 0) & (x < ink.shape[1]) & (y < ink.shape[0])
        values = ink[np.where(inside, y, 0).astype(int), np.where(inside, x, 0).astype(int)]
        return (inside & (values >= INKED)).any(1)

    inked = rows[inked_rows(-half, half)]
    starts = inked[abs(inked) <= near]
    if not len(starts):
        return False
    # The letters around the line, as far as no space is too wide.
    first = last = int(np.flatnonzero(inked == starts[0])[0])
    widest = int(WIDEST_SPACE * length)
    while first > 0 and inked[first] - inked[first - 1] <= widest + 1 and abs(inked[first - 1]) <= furthest:
        first -= 1
    while last + 1 < len(inked) and inked[last + 1] - inked[last] <= widest + 1 and abs(inked[last + 1]) <= furthest:
        last += 1
    text = inked[first : last + 1]
    spaces = sorted(step - 1 for step in np.diff(text) if step > 1)
    count = text[-1] - text[0] + 1
    if count < SHORTEST * length or len(spaces) + 1 < FEWEST_LETTERS:
        return False
    if spaces[len(spaces) // 2] >= USUAL_SPACE * length:
        return False
    span = (rows >= text[0]) & (rows <= text[-1])
    start, end = (half + share * length for share in BESIDE)
    beside = [(inked_rows(a, b) & span).sum() for a, b in ((-end, -start), (start, end))]
    return max(beside) < MOST_BESIDE * count
