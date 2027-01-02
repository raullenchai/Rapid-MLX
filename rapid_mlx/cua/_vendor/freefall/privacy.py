"""Frame privacy guard for tests and benchmarks against one target app.

In Private mode (`--target-app NAME --capture app`), the client must send only that app's windows at their
screen positions, everything else black. `lit_outside` measures how much of a
frame is lit outside a box around the app, so a run can refuse to continue
when capture is not limited to the target. This is a heuristic check on one
observed frame (a padded box, 2% tolerance), not proof that every frame is
isolated; the enforcement is the client's per-frame window mask.
"""

from __future__ import annotations

import time
from io import BytesIO

from PIL import Image, ImageChops, ImageDraw

LIT = 24  # gray level above which a pixel counts as content
MAX_LIT_OUTSIDE = 0.02


def _box(box) -> tuple[int, int, int, int]:
    """The four corners of a box, refused by name when it cannot be one.

    `lit_outside` and `check` take a box from a caller (a bench, a pointer
    guard) and handed it straight to Pillow, so an inverted or non-numeric box
    came back as `ValueError: x1 must be greater than or equal to x0` or a
    TypeError from the subtraction below, neither of which names the box.
    """
    values = list(box) if isinstance(box, (tuple, list)) else None
    if (
        values is None
        or len(values) != 4
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values)
    ):
        raise ValueError(f"box must be four numbers (got {box!r})")
    x0, y0, x1, y1 = (int(v) for v in values)
    if x1 < x0 or y1 < y0:
        raise ValueError(f"box needs x0 <= x1 and y0 <= y1 (got {box!r})")
    return x0, y0, x1, y1


def lit_outside(jpeg: bytes, box: tuple[int, int, int, int]) -> float:
    """Share of lit pixels outside `box` (x0, y0, x1, y1) in frame pixels."""
    x0, y0, x1, y1 = _box(box)
    with Image.open(BytesIO(jpeg)) as im:
        g = im.convert("L")
    mask = Image.new("L", g.size, 255)
    ImageDraw.Draw(mask).rectangle((x0, y0, x1, y1), fill=0)
    lit = g.point(lambda v: 255 if v > LIT else 0)
    hist = ImageChops.multiply(lit, mask).histogram()
    # The mask rectangle is inclusive (x0..x1, y0..y1), clipped to the image.
    inside = max(0, min(x1, g.width - 1) - max(x0, 0) + 1) * max(0, min(y1, g.height - 1) - max(y0, 0) + 1)
    return hist[255] / max(1, g.width * g.height - inside)


def box_around(
    points: list[tuple[int, int, int, int]], margin_x: int = 60, margin_y: int = 80
) -> tuple[int, int, int, int]:
    """Box around element rects (x, y, w, h) plus margins for window chrome."""
    if not points:
        # min() on an empty list was "min() iterable argument is empty".
        raise ValueError("box_around needs at least one rect")
    return (
        min(p[0] for p in points) - margin_x,
        min(p[1] for p in points) - margin_y,
        max(p[0] + p[2] for p in points) + margin_x,
        max(p[1] + p[3] for p in points) + margin_y,
    )


def lit_outside_rects(jpeg: bytes, rects: list[list[int]], pad: int = 6) -> float:
    """Share of lit pixels outside the union of window rects [x, y, w, h]
    (each grown by `pad` px for JPEG bleed at the mask edge)."""
    with Image.open(BytesIO(jpeg)) as im:
        return _lit_outside_rects(im.convert("L"), _rects(rects), pad)


def _lit_outside_rects(g: Image.Image, rects: list[list[int]], pad: int = 6) -> float:
    keep = Image.new("L", g.size, 255)
    draw = ImageDraw.Draw(keep)
    for x, y, w, h in rects:
        draw.rectangle((x - pad, y - pad, x + w + pad, y + h + pad), fill=0)
    outside = keep.histogram()[255]
    lit = g.point(lambda v: 255 if v > LIT else 0)
    return ImageChops.multiply(lit, keep).histogram()[255] / max(1, outside)


def _rects(rects) -> list[list[int]]:
    """The window rects a frame check can use: four numbers each, positive size.

    The rects come from the client's AX answer, so a rect can arrive with a
    string, a null or three values in it. `r[2] > 0` on those was a TypeError
    out of the guard, which turned a malformed mask into a crash instead of a
    frame that cannot pass; a rect is dropped here, and the guard then holds
    frames the way it does when it has no rects at all.
    """
    out = []
    for r in rects if isinstance(rects, list) else []:
        if not isinstance(r, list) or len(r) != 4:
            continue
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in r):
            continue
        if r[2] <= 0 or r[3] <= 0:
            continue
        out.append(list(map(int, r)))
    return out


class FrameGuard:
    """Per-frame check installed on a Session: a frame passes only when it
    shows nothing lit outside the target's window rects, which the client's
    AX answer gives in the pixels of one frame size. The capture crop can
    change size (a region switch), so rects are kept per frame size; a frame
    of a size not learned yet is held back (dropped, `unknown` set so the
    session can ask AX again); held frames for more than `max_held_s` in a
    row trip the guard (also checked by `held_too_long`, since held frames
    may stop arriving). A frame that fails the check against known
    rects trips the guard: it and every later frame are refused, and the
    owner (the bench) stops the whole run. Fails closed: no rects means
    nothing passes."""

    def __init__(self, rects: list[list[int]] | None = None, size: tuple[int, int] | None = None, limit: float = 0.005):
        self.by_size: dict[tuple[int, int], list[list[int]]] = {}
        self.unknown: tuple[int, int] | None = None
        self.any_size = _rects(rects or []) if size is None else []  # rects valid for every size (tests)
        if size is not None:
            self.learn(size, rects or [])
        self.limit = limit
        self.passed = 0
        self.blocked = 0  # failed the check against known rects (trips the guard)
        self.held = 0  # unknown frame size, waiting for rects
        self.held_since: float | None = None  # start of the current run of held frames
        self.max_held_s = 2.0  # held longer than this in a row trips the guard
        self.tripped: str | None = None
        self.worst = 0.0
        self.log: list[tuple[int, int, float, bool]] = []  # (w, h, lit outside, passed), first 64 frames

    def held_too_long(self) -> bool:
        """Trip if the current run of held frames is older than the limit,
        even when no new frame has arrived to notice it."""
        if not self.tripped and self.held_since is not None and time.monotonic() - self.held_since > self.max_held_s:
            self.tripped = f"frames held (unknown size) for over {self.max_held_s:g} s"
        return bool(self.tripped)

    def learn(self, size, rects) -> None:
        """Keep the target's window rects for one frame size.

        An empty answer replaces what was kept: AX reporting no windows means
        the old rects no longer describe the target, so that size is held
        again instead of passing frames against stale rects.
        """
        if not (isinstance(size, (list, tuple)) and len(size) == 2):
            return
        key = (int(size[0]), int(size[1]))
        self.by_size[key] = _rects(rects)
        if self.by_size[key] and self.unknown == key:
            self.unknown = None

    def __call__(self, jpeg: bytes) -> bool:
        if self.tripped:
            self.blocked += 1
            return False
        with Image.open(BytesIO(jpeg)) as im:
            size = im.size
            rects = self.by_size[size] if size in self.by_size else self.any_size
            frac = _lit_outside_rects(im.convert("L"), rects) if rects else 1.0
        ok = bool(rects) and frac <= self.limit
        if len(self.log) < 64:
            self.log.append((size[0], size[1], round(frac, 4), ok))
        now = time.monotonic()
        if not rects:
            self.unknown = size
            self.held += 1
            if self.held_since is None:
                self.held_since = now
            elif now - self.held_since > self.max_held_s:
                self.tripped = f"frames held (unknown size {size[0]}x{size[1]}) for over {self.max_held_s:g} s"
            return False
        self.held_since = None
        self.worst = max(self.worst, frac)
        if ok:
            self.passed += 1
        else:
            self.blocked += 1
            self.tripped = f"{size[0]}x{size[1]} frame {frac:.2%} lit outside the target's windows"
        return ok


def check(jpeg: bytes, box: tuple[int, int, int, int], limit: float = MAX_LIT_OUTSIDE) -> None:
    frac = lit_outside(jpeg, box)
    if frac > limit:
        raise RuntimeError(f"frame shows content outside the target app ({frac:.1%} lit); refusing to continue")
