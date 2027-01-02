"""Whether a pressed row looks different in a later frame.

A page draws the result of a click on one of its rows (a check box in a
label menu) a moment after the click. The client acks the click first, so
the screenshot the next turn would plan on can still show the row as it
was, and the planner presses it again, undoing what the first press did.
After a click on a page's text row the loop waits, at most REDRAW_WAIT_S,
for a frame in which the row looks different from the last frame before
the ack (`band_changed`), and the press's status says whether it saw one.

Only pixels of the row's band count: the row's rectangle from the element
table, a little wider on the left for a check box, with the pointer's box
around the click point left out (the click moved the pointer there and the
page may highlight the row under it).
"""

from __future__ import annotations

import io
from collections.abc import Sequence

from PIL import Image, ImageChops

# The longest a turn waits for a pressed row to look different.
REDRAW_WAIT_S = 1.0
# The wait also ends once no frame changed for this long after the ack (or
# the last change): the click changed nothing (plain text). A label menu's
# check box came about 50 ms after the ack in the recorded runs.
REDRAW_QUIET_S = 0.4
# How far left of the row's text the band reaches (a check box), in frame pixels.
BAND_LEFT_PX = 32
# The pointer's box around the click point, in frame pixels: left out of the compare.
POINTER_BOX = (-8, -8, 32, 32)
# A pixel counts as changed past this grey-level difference (JPEG noise stays below it).
PIXEL_DELTA = 48
# The band changed when at least this many pixels did, and this share of the band.
MIN_PIXELS = 30
MIN_SHARE = 0.003


def band(rect: Sequence[int], width: int, height: int) -> tuple[int, int, int, int] | None:
    """The compared box (left, top, right, bottom) for a row `rect` [x, y, w,
    h] in a frame of `width` x `height`; None when nothing of it is on the frame."""
    x, y, w, h = rect
    left, top = max(0, x - BAND_LEFT_PX), max(0, y)
    right, bottom = min(width, x + w), min(height, y + h)
    return (left, top, right, bottom) if right > left and bottom > top else None


def _grey(jpeg: bytes, box: tuple[int, int, int, int]) -> Image.Image:
    with Image.open(io.BytesIO(jpeg)) as im:
        return im.convert("L").crop(box)


def band_changed(
    before: bytes, after: bytes, rect: Sequence[int], size: tuple[int, int], click: tuple[int, int] | None
) -> bool:
    """Whether the row `rect` looks different in `after` than in `before`
    (both JPEG frames of `size`), the pointer's box around `click` left out.
    A frame that cannot be read counts as unchanged."""
    box = band(rect, *size)
    if box is None:
        return False
    try:
        a, b = _grey(before, box), _grey(after, box)
    except (OSError, ValueError):
        return False
    if a.size != b.size:
        return False
    diff = ImageChops.difference(a, b).point(lambda v: 255 if v > PIXEL_DELTA else 0)
    if click is not None:
        cx, cy = click[0] - box[0], click[1] - box[1]
        dx0, dy0, dx1, dy1 = POINTER_BOX
        diff.paste(0, (max(0, cx + dx0), max(0, cy + dy0), max(0, cx + dx1), max(0, cy + dy1)))
    changed = diff.histogram()[255]
    area = a.size[0] * a.size[1]
    return changed >= MIN_PIXELS and changed >= MIN_SHARE * area
