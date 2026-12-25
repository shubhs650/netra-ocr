# SPDX-License-Identifier: Apache-2.0
"""Short dashes right beside a line that the finder has missed. The plain version of `src/dashes.rs`."""

import math

MIDDLE = 0.18  # how close to the line's middle a dash lies, up or down, in heights of the line's box
AROUND = 0.5  # there is nothing else from there to this far from the middle
DASH = 0.1  # how dark a dash is at least, from 0 for paper to 1
PAPER = 0.12  # how dark the paper around it is at most
FURTHEST = 0.5  # from the line's end to the start of a dash
OUTSIDE = 0.4  # so much of the first or last letter can stick out of the box
SHORTEST = 0.15
LONGEST = 0.9


def reach_dashes(lines, image):
    """Makes lines longer by the dashes beside them. `image` is the finder's, with the lines in its
    pixels."""
    for line in lines:
        start = find_dash(line, image, -1)
        if start is not None:
            stretch(line, start, line.x1)
        end = find_dash(line, image, 1)
        if end is not None:
            stretch(line, line.x0, end)


def height_at(line, x):
    t = x - line.x
    return line.y + line.slope * t + line.bend * t * t


def stretch(line, x0, x1):
    """Gives the line other ends on the same curve."""
    middle = (x0 + x1) / 2
    y, moved = height_at(line, middle), middle - line.x
    line.slope += 2.0 * line.bend * moved
    line.x0, line.x1, line.y = x0, x1, y


def find_dash(line, image, way):
    """The far end of a dash that sticks out of the line's start (`way` is -1) or its end (1)."""
    edge = math.floor(line.x0) if way < 0 else math.ceil(line.x1) - 1
    x = edge
    while look(line, image, x) != "dash":
        far = (x - edge) * way
        if far >= FURTHEST * line.height or far >= OUTSIDE * line.height and look(line, image, x) == "other":
            return None
        x += way
    # The line can also end inside the dash.
    longest = int(LONGEST * line.height)
    start = x
    while look(line, image, start - way) == "dash" and (x - start) * way <= longest:
        start -= way
    while look(line, image, x) == "dash" and (x - start) * way <= longest:
        x += way
    length = (x - start) * way
    is_dash = SHORTEST * line.height <= length <= longest
    is_alone = look(line, image, x) == look(line, image, x + way) == "paper"
    end = float(x + 1 if way < 0 else x)
    sticks_out = end < line.x0 if way < 0 else end > line.x1
    return end if is_dash and is_alone and sticks_out else None


def look(line, image, x):
    """What a column of the image shows at the height of the line."""
    h, w = image.shape
    if not 0 <= x < w:
        return "paper"
    y = height_at(line, x + 0.5)
    top, high, low, bottom = (
        min(max(math.floor(y + by * line.height), 0), h) + more
        for by, more in ((-AROUND, 0), (-MIDDLE, 0), (MIDDLE, 1), (AROUND, 1))
    )
    column = image[:, x]
    if max(column[top:high].max(initial=0), column[low:bottom].max(initial=0)) > PAPER:
        return "other"
    return "dash" if column[high:low].max(initial=0) > DASH else "paper"
