"""Pure-Pillow image helpers: downscale, JPEG encode and change gating."""

from __future__ import annotations

import io

from PIL import Image, ImageChops, ImageStat

THUMB = (96, 60)


def fit_size(width: int, height: int, max_edge: int) -> tuple[int, int]:
    """Size with the long edge capped at max_edge, aspect kept, never upscaled."""
    if width <= 0 or height <= 0 or max_edge <= 0:
        raise ValueError("fit_size dimensions and max_edge must be positive")
    long_edge = max(width, height)
    if long_edge <= max_edge:
        return width, height
    s = max_edge / long_edge
    return max(1, round(width * s)), max(1, round(height * s))


def downscale(img: Image.Image, max_edge: int) -> Image.Image:
    size = fit_size(img.width, img.height, max_edge)
    if size == img.size:
        return img
    return img.resize(size, Image.Resampling.BILINEAR)


def encode_jpeg(img: Image.Image, quality: int = 70) -> bytes:
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue()


def thumbnail(img: Image.Image) -> Image.Image:
    return img.convert("L").resize(THUMB, Image.Resampling.BILINEAR)


def diff_score(a: Image.Image | None, b: Image.Image) -> float:
    """Mean absolute difference of two gray thumbnails, 0..255. None -> 255."""
    if a is None:
        return 255.0
    return float(ImageStat.Stat(ImageChops.difference(a, b)).mean[0])


# The local check: one cell per CELL x CELL pixels (320 x 200 cells on a
# 1280 x 800 frame), and a cell whose mean gray moved by more than
# LOCAL_PER_THRESHOLD x the gate's threshold is a change (6 at the default
# 1.5, the Mac client's per-point threshold).
CELL = 4
LOCAL_PER_THRESHOLD = 4.0
# A small change whose moved pixels fit a text caret (at most CARET_W wide and
# CARET_H tall) is a caret blink, not the app reacting: no change, as before
# the local check existed. Typing moves the caret and draws a character, so
# its area is wider. A thin horizontal line (a progress bar) still counts.
CARET_W = 4
CARET_H = 48


def moved_rect(a: Image.Image, b: Image.Image, level: float) -> list[int] | None:
    """[x, y, w, h] around the pixels of gray `b` that differ from gray `a`
    by more than `level`, in their own pixels; None when none does."""
    box = ImageChops.difference(a, b).point(lambda v: 255 if v > level else 0).getbbox()
    return None if box is None else [box[0], box[1], box[2] - box[0], box[3] - box[1]]


class ChangeGate:
    """Keep a frame when it differs from the last kept frame, or when
    `heartbeat_s` has passed so the model never works from a stale view.

    Three checks, cheapest first. The same size and the same gray pixels,
    byte for byte: no change, nothing more to compute (an idle screen). A new
    size is always a change. The mean difference of a
    small thumbnail reaching `threshold`: a broad change (a new page, a
    dialog). Otherwise the largest change of any small cell: a typed
    character, a label or a checkbox that the thumbnail's mean averages away,
    which would leave the model on the old picture until the heartbeat. A
    small change that only a text caret's blink explains is no change.

    After each check, `rect` is the changed area in the frame's pixels, as
    the Mac client reports it (a frame's meta `changed_rect`): [] when
    unchanged, the whole frame for the first one or a new size, else the box
    around the pixels that moved."""

    def __init__(self, threshold: float = 1.5, heartbeat_s: float = 2.0):
        self.threshold = threshold
        self.heartbeat_s = heartbeat_s
        self.last_thumb: Image.Image | None = None
        self.last_kept_t: float | None = None
        self.rect: list[int] = []
        self._last_gray: Image.Image | None = None
        self._last_bytes: bytes | None = None
        self._last_cells: Image.Image | None = None

    def check(self, img: Image.Image, t: float) -> tuple[bool, bool, float]:
        """Return (keep, changed, score); score is the thumbnail's mean difference."""
        gray = img.convert("L")
        raw = gray.tobytes()
        th: Image.Image | None = None
        cells: Image.Image | None = None
        rect: list[int] = []
        same_size = self._last_gray is not None and self._last_gray.size == gray.size
        if same_size and self.threshold > 0 and raw == self._last_bytes:
            score, changed = 0.0, False
        else:
            th = gray.resize(THUMB, Image.Resampling.BILINEAR)
            score = diff_score(self.last_thumb, th)
            # A new size always counts, even when the thumbnails match (one
            # colour, or the same bytes transposed): it becomes the baseline,
            # so the next frame's cell check runs at the new size.
            changed = score >= self.threshold or not same_size
            local = LOCAL_PER_THRESHOLD * self.threshold
            if changed:
                full = [0, 0, gray.width, gray.height]
                if not same_size:
                    rect = full
                else:  # threshold 0 keeps every frame: an identical one still has no area
                    rect = moved_rect(self._last_gray, gray, local) or ([] if raw == self._last_bytes else full)
            elif same_size:
                if self._last_cells is None:
                    self._last_cells = self._last_gray.reduce(CELL)
                cells = gray.reduce(CELL)
                if ImageChops.difference(self._last_cells, cells).getextrema()[1] > local:
                    r = moved_rect(self._last_gray, gray, local)
                    caret = r is not None and r[2] <= CARET_W and r[3] <= CARET_H
                    changed = not caret
                    rect = r or []
        heartbeat = self.last_kept_t is None or (t - self.last_kept_t) >= self.heartbeat_s
        keep = changed or heartbeat
        if keep:
            if th is not None:  # an identical frame keeps the baseline it already matches
                self.last_thumb = th
                self._last_gray, self._last_bytes, self._last_cells = gray, raw, cells
            self.last_kept_t = t
        self.rect = rect if changed else []
        return keep, changed, score
