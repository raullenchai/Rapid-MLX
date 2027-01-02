"""Display enumeration and cursor position: Quartz on macOS, Win32 on Windows."""

from __future__ import annotations

import sys

from ..types import DisplayGeometry
from .errors import CaptureError


def _quartz():
    if sys.platform != "darwin":
        raise CaptureError(
            f"display enumeration is macOS (Quartz) and Windows (Win32) only; there is none on {sys.platform}"
        )
    try:
        import Quartz  # noqa: N813
    except ImportError as exc:
        raise CaptureError("Quartz (pyobjc-framework-Quartz) is not installed, so displays cannot be listed") from exc

    return Quartz


def _list_displays_quartz() -> list[DisplayGeometry]:
    Q = _quartz()
    err, ids, count = Q.CGGetActiveDisplayList(16, None, None)
    if err:
        raise CaptureError(f"could not list the displays: CGGetActiveDisplayList returned {err}")
    main = Q.CGMainDisplayID()
    out = []
    for did in list(ids)[:count]:
        b = Q.CGDisplayBounds(did)
        mode = Q.CGDisplayCopyDisplayMode(did)
        scale = 1.0
        if mode is not None and Q.CGDisplayModeGetWidth(mode):
            scale = Q.CGDisplayModeGetPixelWidth(mode) / Q.CGDisplayModeGetWidth(mode)
        out.append(
            DisplayGeometry(
                display_id=int(did),
                x=float(b.origin.x),
                y=float(b.origin.y),
                width_pt=float(b.size.width),
                height_pt=float(b.size.height),
                scale=float(scale),
                is_main=int(did) == int(main),
            )
        )
    out.sort(key=lambda d: (not d.is_main, d.x, d.y))
    return out


def _cursor_position_quartz() -> tuple[float, float]:
    Q = _quartz()
    p = Q.CGEventGetLocation(Q.CGEventCreate(None))
    return float(p.x), float(p.y)


def list_displays() -> list[DisplayGeometry]:
    if sys.platform == "win32":
        from .displays_win import list_displays as _win_list

        return _win_list()
    return _list_displays_quartz()


def cursor_position() -> tuple[float, float]:
    if sys.platform == "win32":
        from .displays_win import cursor_position as _win_cursor

        return _win_cursor()
    return _cursor_position_quartz()


def display_at(x: float, y: float, displays: list[DisplayGeometry] | None = None) -> DisplayGeometry | None:
    for d in displays or list_displays():
        if d.x <= x < d.x + d.width_pt and d.y <= y < d.y + d.height_pt:
            return d
    return None


def pick_display(index: int = 0) -> DisplayGeometry:
    """index 0 = display under the cursor; 1..N = sorted list (main first)."""
    displays = list_displays()
    if not displays:
        raise CaptureError("no active display: the screen is asleep or locked, wake it and retry")
    if index < 0:
        raise CaptureError(f"{index} is not a display number; 0 means the display under the cursor, 1..N the list")
    if index > 0:
        if index > len(displays):
            known = ", ".join(
                f"{n} = {d.width_pt:.0f}x{d.height_pt:.0f}{' (main)' if d.is_main else ''}"
                for n, d in enumerate(displays, 1)
            )
            raise CaptureError(f"display {index} does not exist: this computer has {len(displays)} ({known})")
        return displays[index - 1]
    x, y = cursor_position()
    return display_at(x, y, displays) or displays[0]
