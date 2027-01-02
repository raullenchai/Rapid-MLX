"""Screenshot pixels <-> global display points. Pure math, unit tested.

The model sees a downscaled screenshot of one display (W x H pixels). CGEvent
wants Quartz global points: origin at the main display's top-left, Y down,
secondary displays offset by their bounds origin (which can be negative).
Retina is handled by mapping to points, never backing pixels. No Y flip is
needed because Quartz global space is already top-left based (AppKit's
NSScreen space is the bottom-left one).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..types import DisplayGeometry, Frame


@dataclass(frozen=True)
class Mapping:
    shot_w: int
    shot_h: int
    origin_x: float
    origin_y: float
    width_pt: float
    height_pt: float
    display_id: int = 0

    @classmethod
    def for_frame(cls, frame: Frame) -> "Mapping":
        d = frame.display or DisplayGeometry(0, 0.0, 0.0, float(frame.width), float(frame.height), 1.0)
        return cls(frame.width, frame.height, d.x, d.y, d.width_pt, d.height_pt, d.display_id)

    def to_global(self, x: float, y: float) -> tuple[float, float]:
        x = min(max(x, 0), self.shot_w - 1)
        y = min(max(y, 0), self.shot_h - 1)
        gx = self.origin_x + (x + 0.5) * self.width_pt / self.shot_w
        gy = self.origin_y + (y + 0.5) * self.height_pt / self.shot_h
        return round(gx, 1), round(gy, 1)

    def to_shot(self, gx: float, gy: float) -> tuple[int, int] | None:
        """Global point -> screenshot pixel, or None if not on this display."""
        lx, ly = gx - self.origin_x, gy - self.origin_y
        if not (0 <= lx < self.width_pt and 0 <= ly < self.height_pt):
            return None
        return int(lx * self.shot_w / self.width_pt), int(ly * self.shot_h / self.height_pt)

    def scale_delta(self, dx: float, dy: float) -> tuple[float, float]:
        return dx * self.width_pt / self.shot_w, dy * self.height_pt / self.shot_h
