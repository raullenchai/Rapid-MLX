"""Display enumeration and cursor position via Win32 (ctypes).

Coordinates are physical virtual-screen pixels with the origin at the primary
display's top-left, Y growing down. Secondary monitors to the left or above can
therefore have negative origins, matching Mapping's assumptions and mss's
capture rectangles.
"""

from __future__ import annotations

import ctypes
import re
from ctypes import wintypes

from .._win32 import ensure_dpi_aware
from ..types import DisplayGeometry
from .errors import CaptureError

MONITORINFOF_PRIMARY = 1

user32 = ctypes.WinDLL("user32", use_last_error=True)


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


_MONITORENUMPROC = ctypes.WINFUNCTYPE(
    wintypes.BOOL,
    wintypes.HMONITOR,
    wintypes.HDC,
    ctypes.POINTER(wintypes.RECT),
    wintypes.LPARAM,
)


user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFOEXW)]
user32.GetMonitorInfoW.restype = wintypes.BOOL
user32.EnumDisplayMonitors.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), _MONITORENUMPROC, wintypes.LPARAM]
user32.EnumDisplayMonitors.restype = wintypes.BOOL


def _display_number(device: str, fallback: int) -> int:
    """'\\\\.\\DISPLAY2' -> 2 (stable per monitor), else the enumeration index."""
    match = re.search(r"(\d+)$", device or "")
    return int(match.group(1)) if match else fallback


def list_displays() -> list[DisplayGeometry]:
    ensure_dpi_aware()
    found: list[DisplayGeometry] = []
    unreadable: list[int] = []

    def collect(hmonitor, _hdc, _rect, _lparam):
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if not user32.GetMonitorInfoW(hmonitor, ctypes.byref(info)):
            # Dropping this monitor would renumber the rest, so the display the
            # user asked for by number would silently become another screen.
            unreadable.append(ctypes.get_last_error())
            return True
        rect = info.rcMonitor
        found.append(
            DisplayGeometry(
                display_id=_display_number(info.szDevice, len(found) + 1),
                x=float(rect.left),
                y=float(rect.top),
                width_pt=float(rect.right - rect.left),
                height_pt=float(rect.bottom - rect.top),
                scale=1.0,
                is_main=bool(info.dwFlags & MONITORINFOF_PRIMARY),
            )
        )
        return True

    # Keep a reference to the callback for the duration of the call.
    callback = _MONITORENUMPROC(collect)
    if not user32.EnumDisplayMonitors(None, None, callback, 0):
        raise CaptureError(f"could not list the displays: EnumDisplayMonitors failed ({ctypes.get_last_error()})")
    if unreadable:
        raise CaptureError(
            f"could not read {len(unreadable)} of {len(found) + len(unreadable)} monitors "
            f"(GetMonitorInfoW failed: {unreadable[0]}), so display numbers cannot be trusted"
        )
    found.sort(key=lambda d: (not d.is_main, d.x, d.y))
    return found


def cursor_position() -> tuple[float, float]:
    ensure_dpi_aware()
    point = wintypes.POINT()
    if not user32.GetCursorPos(ctypes.byref(point)):
        raise CaptureError(f"could not read the cursor position: GetCursorPos failed ({ctypes.get_last_error()})")
    return float(point.x), float(point.y)
