"""Bring the target app back to the front before keyboard input (issue #236).

The CLI posts keys to whichever app has focus. To answer a terminal
confirmation the user brings the terminal forward (cmd-tab or a click), so
after the prompt an approved `type` or `press` would land in the terminal.
The brain records the app in front when a prompt opens and, before the next
keyboard line, activates it again and checks it is frontmost
(`bring_to_front`); if it cannot, the line is refused and nothing is typed.
Activation is asked of AppKit first; `activateWithOptions_` is deprecated
from macOS 14 and may be declined for a process that is not an app with a
main run loop (the CLI), so when the target is not read back in front the
app is opened by its bundle id (`/usr/bin/open -b`) and read back again.

On macOS the frontmost app is read from LaunchServices (`lsappinfo`),
which is always current: NSWorkspace's frontmostApplication is refreshed on
the main run loop, which the CLI does not run, so it can be stale. On
Windows it is the foreground window's process (`WindowsFrontApp`). Other
platforms have no reader (`make_front_app` returns None): no target is
recorded and keyboard lines go to whichever app has focus, as before.

Public #3172: both readers also read windows (`window_at`, `front_window`,
`window_alive`, `activate_window`; `bring_window_to_front`), so the brain can
bind a keyboard line to the window the planner's last click landed on
(brain/planned_window.py) and bring back that exact window, not only its app.
"""

from __future__ import annotations

import functools
import re
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Callable, Protocol

LSAPPINFO = "/usr/bin/lsappinfo"
OPEN = "/usr/bin/open"
# NSApplicationActivateIgnoringOtherApps
ACTIVATE_IGNORING_OTHER_APPS = 1 << 1
# How long the target app has to become frontmost after it is activated.
REFOCUS_TIMEOUT_S = 1.0
REFOCUS_POLL_S = 0.05
_PID = re.compile(r'"pid"\s*=\s*(\d+)')
# A bundle id as `open -b` takes it; anything else (NULL, an option-like
# string) is not passed on.
_BUNDLE = re.compile(r'"CFBundleIdentifier"\s*=\s*"([A-Za-z0-9][A-Za-z0-9.\-]*)"')
_NAME = re.compile(r'"LSDisplayName"\s*=\s*"(.*)"\s*$', re.M)


class FrontApp(Protocol):
    def front_pid(self) -> int | None:
        """The frontmost app's process id, None if it cannot be read."""

    def activate(self, pid: int) -> bool:
        """Ask for the app with this pid to come to the front."""

    def open_app(self, pid: int) -> bool:
        """Fallback: open the app with this pid by its bundle id."""

    def bundle_id(self, pid: int) -> str | None:
        """The app's bundle id, None if it cannot be read."""

    def app_name(self, pid: int) -> str | None:
        """The app's display name, None if it cannot be read."""

    # Optional (public #3172), read with getattr: `transient_front() -> str |
    # None` names a short-lived surface in front ("search", "menu", "popup"),
    # one that closes when the user clicks elsewhere; None for a normal window
    # or when it cannot be read.
    #
    # Optional (public #3172, the planned window), read with getattr; all
    # five or none are used. A window is `(window id, pid)`.
    # - `window_at(x, y) -> Window | None`: the top-level app window under a
    #   global point (what a click there lands on); None for the taskbar,
    #   the desktop, a menu or popup, or when it cannot be read.
    # - `front_window() -> Window | None`: the window in front.
    # - `window_alive(win, pid) -> bool`: the window still exists and is
    #   still that process's.
    # - `activate_window(win, pid) -> bool`: ask for that window to come to
    #   the front.
    # - `window_title(win, pid) -> str | None`: the window's title for the
    #   prompt ("" when it has none); None when it is gone or not that
    #   process's.


# Public #3172: what a short-lived surface in front is called, by the
# executable (Windows) or bundle id (macOS) that shows it. Each closes when
# the user clicks another window, and activating its process again does not
# bring it back as it was.
TRANSIENT_KINDS = ("search", "menu", "popup")
WINDOWS_TRANSIENT_EXES = {
    "searchhost.exe": "search",  # Windows 11 Start-menu search
    "searchapp.exe": "search",  # Windows 10
    "searchui.exe": "search",  # older Windows 10
    "startmenuexperiencehost.exe": "search",  # the Start menu itself
    "shellexperiencehost.exe": "popup",  # the clock, network and Action center flyouts
}
MAC_TRANSIENT_BUNDLES = {
    "com.apple.spotlight": "search",
    "com.apple.controlcenter": "menu",
    "com.apple.notificationcenterui": "popup",
}
# The Freefall app, whose full-screen overlay windows (above layer 0, click
# through) cover every display while it runs.
#
# ASSUMPTION (MacFrontApp.window_at looks through these): every window of
# this app above layer 0 that covers a whole display is one of the two
# click-through overlays, OverlayPanel (.screenSaver, layer 1000) and
# DrawPanel (layer 999), app/Sources/FreefallClient/UI. They take a click
# only over the pill, which drops input Freefall posts, or over a drawing,
# which the click dismisses; there the click lands on no app window, and the
# window under it is only ever bound if it is in front for the keyboard
# lines after (planned_window.py). A full-display Freefall window that takes
# clicks (a modal, a shield) must never be looked through:
# test_freefall_full_display_windows_are_the_click_through_overlays pins the
# app's window frames and levels so a new one fails until this is decided.
FREEFALL_BUNDLE = "ai.freefall.app"


class MacFrontApp:
    def _run(self, *args: str) -> str:
        return subprocess.run([LSAPPINFO, *args], capture_output=True, text=True, timeout=2, check=False).stdout.strip()

    def front_pid(self) -> int | None:
        try:
            asn = self._run("front")
            if not asn:
                return None
            m = _PID.search(self._run("info", "-only", "pid", asn))
        except Exception:
            return None
        return int(m.group(1)) if m else None

    def activate(self, pid: int) -> bool:
        try:
            from AppKit import NSRunningApplication

            app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
            return bool(app is not None and app.activateWithOptions_(ACTIVATE_IGNORING_OTHER_APPS))
        except Exception:
            return False

    def bundle_id(self, pid: int) -> str | None:
        try:
            m = _BUNDLE.search(self._run("info", "-only", "bundleid", f"#{pid}"))
        except Exception:
            return None
        return m.group(1) if m else None

    def app_name(self, pid: int) -> str | None:
        """The display name for a prompt: control characters dropped, at
        most 60 characters."""
        try:
            m = _NAME.search(self._run("info", "-only", "name", f"#{pid}"))
        except Exception:
            return None
        if not m:
            return None
        name = "".join(ch for ch in m.group(1) if ch.isprintable())[:60].strip()
        return name or None

    def transient_front(self) -> str | None:
        """Spotlight, Control Center or Notification Center in front (public
        #3172). An app's own open menu leaves that app in front and is not
        seen here."""
        pid = self.front_pid()
        bundle = self.bundle_id(pid) if pid is not None else None
        return MAC_TRANSIENT_BUNDLES.get(bundle.lower()) if bundle else None

    # Public #3172, the planned window. Quartz's window list (no Screen
    # Recording needed for ids, owners, layers and bounds), front to back.
    def _windows(self, win: int = 0) -> list:
        """On-screen windows (no desktop), or with `win` that one window
        alone, on screen or not."""
        try:
            import Quartz as Q

            if win:
                return list(Q.CGWindowListCopyWindowInfo(Q.kCGWindowListOptionIncludingWindow, win) or [])
            option = Q.kCGWindowListOptionOnScreenOnly | Q.kCGWindowListExcludeDesktopElements
            return list(Q.CGWindowListCopyWindowInfo(option, 0) or [])
        except Exception:
            return []

    @staticmethod
    def _row(w) -> tuple[int, int, int, float, dict] | None:
        try:
            return (
                int(w["kCGWindowNumber"]),
                int(w["kCGWindowOwnerPID"]),
                int(w.get("kCGWindowLayer", 0)),
                float(w.get("kCGWindowAlpha", 1.0)),
                dict(w.get("kCGWindowBounds") or {}),
            )
        except Exception:
            return None

    @staticmethod
    def _display_rects() -> set[tuple[float, float, float, float]]:
        """The active displays' bounds in global points."""
        try:
            import Quartz as Q

            err, ids, _ = Q.CGGetActiveDisplayList(16, None, None)
            if err:
                return set()
            out = set()
            for d in ids or []:
                r = Q.CGDisplayBounds(d)
                out.add((float(r.origin.x), float(r.origin.y), float(r.size.width), float(r.size.height)))
            return out
        except Exception:
            return set()

    def window_at(self, x: float, y: float) -> tuple[int, int] | None:
        """The topmost visible window under a global point; None when it is
        not a normal app window (layer 0: not the menu bar, the Dock, a menu
        or a panel) or is Spotlight, Control Center or Notification Center.
        Freefall's own overlay (a click-through window of the app covering a
        whole display) is looked through; any other window of the app above
        layer 0 (a partial one) is not. This rests on FREEFALL_BUNDLE's
        assumption: no full-display window of the app takes clicks."""
        displays: set | None = None
        for w in self._windows():
            row = self._row(w)
            if row is None:
                continue
            num, pid, layer, alpha, b = row
            if alpha <= 0:
                continue
            bx, by = float(b.get("X", 0)), float(b.get("Y", 0))
            bw, bh = float(b.get("Width", 0)), float(b.get("Height", 0))
            if not (bx <= x < bx + bw and by <= y < by + bh):
                continue
            if layer != 0:
                if (self.bundle_id(pid) or "").lower() == FREEFALL_BUNDLE:
                    displays = self._display_rects() if displays is None else displays
                    if (bx, by, bw, bh) in displays:
                        continue  # the overlay: clicks pass through it
                return None
            bundle = self.bundle_id(pid)
            if bundle is not None and bundle.lower() in MAC_TRANSIENT_BUNDLES:
                return None
            return num, pid
        return None

    def front_window(self) -> tuple[int, int] | None:
        """The front app's topmost normal window."""
        pid = self.front_pid()
        if pid is None:
            return None
        for w in self._windows():
            row = self._row(w)
            if row is not None and row[1] == pid and row[2] == 0 and row[3] > 0:
                return row[0], pid
        return None

    def window_alive(self, win: int, pid: int) -> bool:
        rows = self._windows(win) if win else []
        return any((row := self._row(w)) is not None and row[0] == win and row[1] == pid for w in rows)

    def activate_window(self, win: int, pid: int) -> bool:
        """macOS activates apps, not windows: the app comes forward and the
        caller reads back that this window is its front window."""
        return self.window_alive(win, pid) and self.activate(pid)

    def window_title(self, win: int, pid: int) -> str | None:
        """kCGWindowName, "" when the window has none or Screen Recording
        is not granted (macOS then leaves names out)."""
        for w in self._windows(win) if win else []:
            row = self._row(w)
            if row is not None and row[0] == win and row[1] == pid:
                try:
                    return str(w.get("kCGWindowName") or "")
                except Exception:
                    return ""
        return None

    def open_app(self, pid: int) -> bool:
        """`/usr/bin/open -b <bundle id>`: a fixed argv, no shell. If several
        instances share the bundle id, another may come forward; the caller
        reads the front app back by pid, so that fails closed."""
        bundle = self.bundle_id(pid)
        if bundle is None:
            return False
        try:
            done = subprocess.run([OPEN, "-b", bundle], capture_output=True, text=True, timeout=5, check=False)
        except Exception:
            return False
        return done.returncode == 0


@functools.cache
def _win32() -> SimpleNamespace:
    """user32 and kernel32 with typed signatures, loaded on first use (ctypes,
    no new dependency; nothing is loaded on other platforms)."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.EnumWindows.argtypes = [enum_proc, wintypes.LPARAM]
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetWindow.restype = wintypes.HWND
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    class GUITHREADINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("hwndActive", wintypes.HWND),
            ("hwndFocus", wintypes.HWND),
            ("hwndCapture", wintypes.HWND),
            ("hwndMenuOwner", wintypes.HWND),
            ("hwndMoveSize", wintypes.HWND),
            ("hwndCaret", wintypes.HWND),
            ("rcCaret", wintypes.RECT),
        ]

    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowLongW.restype = wintypes.LONG
    user32.GetGUIThreadInfo.argtypes = [wintypes.DWORD, ctypes.POINTER(GUITHREADINFO)]
    user32.GetGUIThreadInfo.restype = wintypes.BOOL
    user32.WindowFromPoint.argtypes = [wintypes.POINT]
    user32.WindowFromPoint.restype = wintypes.HWND
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetAncestor.restype = wintypes.HWND
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.FindWindowExW.argtypes = [wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowExW.restype = wintypes.HWND
    return SimpleNamespace(
        ctypes=ctypes,
        wintypes=wintypes,
        user32=user32,
        kernel32=kernel32,
        enum_proc=enum_proc,
        GUITHREADINFO=GUITHREADINFO,
    )


GW_OWNER = 4
SW_RESTORE = 9
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
GWL_STYLE = -16
GWL_EXSTYLE = -20
WS_POPUP = 0x80000000
WS_CAPTION = 0x00C00000
WS_EX_TOOLWINDOW = 0x00000080
GUI_INMENUMODE = 0x00000004
GUI_POPUPMENUMODE = 0x00000010
MENU_CLASS = "#32768"
GA_ROOT = 2
# Public #3172: shell surfaces a click can land on that are not an app window
# a line is planned for: the taskbars and the desktop.
SHELL_CLASSES = frozenset({"Shell_TrayWnd", "Shell_SecondaryTrayWnd", "Progman", "WorkerW"})
DIALOG_CLASS = "#32770"  # a standard dialog, such as the Run box
# #870, Store apps (Settings, Windows Security, Calculator): the top-level
# window is a frame owned by one host process that every Store app shares;
# the app itself runs in the process of the frame's CoreWindow child.
WINDOWS_FRAME_HOSTS = frozenset({"applicationframehost.exe"})
CORE_WINDOW_CLASS = "Windows.UI.Core.CoreWindow"


class WindowsFrontApp:
    """The foreground window's process (user32). Windows lets only the
    process that owns the foreground, or one attached to its input thread,
    move it: activation attaches to that thread for the call, so no key is
    pressed to unlock it. There is no bundle id to open an app by, so the
    `open_app` fallback fails closed; `bundle_id` is the executable's name."""

    def _pid_of(self, hwnd) -> int | None:
        w = _win32()
        pid = w.wintypes.DWORD()
        w.user32.GetWindowThreadProcessId(hwnd, w.ctypes.byref(pid))
        return pid.value or None

    def front_pid(self) -> int | None:
        try:
            hwnd = _win32().user32.GetForegroundWindow()
            return self._pid_of(hwnd) if hwnd else None
        except Exception:
            return None

    def _window(self, pid: int):
        """The process's topmost visible, unowned window (EnumWindows goes top
        down), or None."""
        w = _win32()
        found = []

        def visit(hwnd, _):
            if w.user32.IsWindowVisible(hwnd) and not w.user32.GetWindow(hwnd, GW_OWNER) and self._pid_of(hwnd) == pid:
                found.append(hwnd)
                return False
            return True

        w.user32.EnumWindows(w.enum_proc(visit), 0)
        return found[0] if found else None

    def activate(self, pid: int) -> bool:
        try:
            w = _win32()
            hwnd = self._window(pid) if pid > 0 else None
            if hwnd is None:
                return False
            if w.user32.IsIconic(hwnd):
                w.user32.ShowWindow(hwnd, SW_RESTORE)
            me = w.kernel32.GetCurrentThreadId()
            front = w.user32.GetForegroundWindow()
            theirs = w.user32.GetWindowThreadProcessId(front, None) if front else 0
            attached = bool(theirs) and theirs != me and bool(w.user32.AttachThreadInput(me, theirs, True))
            try:
                return bool(w.user32.SetForegroundWindow(hwnd))
            finally:
                if attached:
                    w.user32.AttachThreadInput(me, theirs, False)
        except Exception:
            return False

    def open_app(self, pid: int) -> bool:
        return False

    def bundle_id(self, pid: int) -> str | None:
        """The executable's file name, lowercased (`notepad.exe`)."""
        try:
            w = _win32()
            handle = w.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return None
            try:
                size = w.wintypes.DWORD(32768)
                buf = w.ctypes.create_unicode_buffer(size.value)
                if not w.kernel32.QueryFullProcessImageNameW(handle, 0, buf, w.ctypes.byref(size)):
                    return None
            finally:
                w.kernel32.CloseHandle(handle)
        except Exception:
            return None
        return buf.value.rsplit("\\", 1)[-1].lower() or None

    def app_name(self, pid: int) -> str | None:
        return None  # the prompt names the app by its executable (bundle_id)

    def transient_front(self) -> str | None:
        """Public #3172: the foreground is a surface that closes when the user
        clicks elsewhere. "menu": its thread is in menu mode (a menu bar or
        context menu is open) or the window is a menu. "search": the Start
        menu or its search (`WINDOWS_TRANSIENT_EXES`). "popup": a shell flyout,
        or an owned or tool window with the popup style and no title bar (a
        drop-down list, an app's own menu). A dialog has a title bar and an
        app's main window has no owner, so neither counts. None otherwise or
        when it cannot be read."""
        try:
            w = _win32()
            hwnd = w.user32.GetForegroundWindow()
            if not hwnd:
                return None
            thread = w.user32.GetWindowThreadProcessId(hwnd, None)
            info = w.GUITHREADINFO(cbSize=w.ctypes.sizeof(w.GUITHREADINFO))
            if thread and w.user32.GetGUIThreadInfo(thread, w.ctypes.byref(info)):
                if info.flags & (GUI_INMENUMODE | GUI_POPUPMENUMODE):
                    return "menu"
            buf = w.ctypes.create_unicode_buffer(256)
            if w.user32.GetClassNameW(hwnd, buf, 256) and buf.value == MENU_CLASS:
                return "menu"
            pid = self._pid_of(hwnd)
            kind = WINDOWS_TRANSIENT_EXES.get(self.bundle_id(pid) or "") if pid else None
            if kind is not None:
                return kind
            style = w.user32.GetWindowLongW(hwnd, GWL_STYLE) & 0xFFFFFFFF
            ex = w.user32.GetWindowLongW(hwnd, GWL_EXSTYLE) & 0xFFFFFFFF
            owned = bool(w.user32.GetWindow(hwnd, GW_OWNER)) or bool(ex & WS_EX_TOOLWINDOW)
            if style & WS_POPUP and not style & WS_CAPTION and owned:
                return "popup"
        except Exception:
            return None
        return None

    # Public #3172, the planned window: an HWND and its process.
    def _app_window(self, hwnd) -> bool:
        """A window a line can be planned for: not a taskbar or the desktop,
        not a menu, not a popup (no title bar, owned or a tool window), and
        not the Start menu, its search or a shell flyout."""
        w = _win32()
        buf = w.ctypes.create_unicode_buffer(256)
        if not w.user32.GetClassNameW(hwnd, buf, 256) or buf.value in SHELL_CLASSES or buf.value == MENU_CLASS:
            return False
        style = w.user32.GetWindowLongW(hwnd, GWL_STYLE) & 0xFFFFFFFF
        ex = w.user32.GetWindowLongW(hwnd, GWL_EXSTYLE) & 0xFFFFFFFF
        owned = bool(w.user32.GetWindow(hwnd, GW_OWNER)) or bool(ex & WS_EX_TOOLWINDOW)
        if style & WS_POPUP and not style & WS_CAPTION and owned:
            return False
        pid = self._pid_of(hwnd)
        return pid is not None and (self.bundle_id(pid) or "") not in WINDOWS_TRANSIENT_EXES

    def window_at(self, x: float, y: float) -> tuple[int, int] | None:
        try:
            w = _win32()
            hwnd = w.user32.WindowFromPoint(w.wintypes.POINT(int(round(x)), int(round(y))))
            root = w.user32.GetAncestor(hwnd, GA_ROOT) if hwnd else None
            if not root or not self._app_window(root):
                return None
            pid = self._pid_of(root)
            return (int(root), pid) if pid else None
        except Exception:
            return None

    def shell_at(self, x: float, y: float) -> bool:
        """Public #3172: the point is on the taskbar or the desktop
        (`SHELL_CLASSES`). A click there may restore a minimised window or
        open a thumbnail or a flyout: the screen moves under every line
        planned after it. False when it cannot be read."""
        try:
            w = _win32()
            hwnd = w.user32.WindowFromPoint(w.wintypes.POINT(int(round(x)), int(round(y))))
            root = w.user32.GetAncestor(hwnd, GA_ROOT) if hwnd else None
            if not root:
                return False
            buf = w.ctypes.create_unicode_buffer(256)
            return bool(w.user32.GetClassNameW(root, buf, 256)) and buf.value in SHELL_CLASSES
        except Exception:
            return False

    def run_box_front(self) -> bool:
        """Public #3172: the foreground is the Run box (win+r): a dialog
        (`DIALOG_CLASS`) of the shell's own process (explorer.exe). Return
        there closes it and may open an app. False when it cannot be read."""
        try:
            w = _win32()
            hwnd = w.user32.GetForegroundWindow()
            if not hwnd:
                return False
            buf = w.ctypes.create_unicode_buffer(256)
            if not w.user32.GetClassNameW(hwnd, buf, 256) or buf.value != DIALOG_CLASS:
                return False
            pid = self._pid_of(hwnd)
            return pid is not None and self.bundle_id(pid) == "explorer.exe"
        except Exception:
            return False

    def front_window(self) -> tuple[int, int] | None:
        try:
            hwnd = _win32().user32.GetForegroundWindow()
            pid = self._pid_of(hwnd) if hwnd else None
            return (int(hwnd), pid) if pid else None
        except Exception:
            return None

    def window_alive(self, win: int, pid: int) -> bool:
        try:
            w = _win32()
            return bool(w.user32.IsWindow(win)) and bool(w.user32.IsWindowVisible(win)) and self._pid_of(win) == pid
        except Exception:
            return False

    def activate_window(self, win: int, pid: int) -> bool:
        """`activate` for one HWND: restored if minimized, then
        SetForegroundWindow with the input thread attached for the call."""
        try:
            w = _win32()
            if not self.window_alive(win, pid):
                return False
            if w.user32.IsIconic(win):
                w.user32.ShowWindow(win, SW_RESTORE)
            me = w.kernel32.GetCurrentThreadId()
            front = w.user32.GetForegroundWindow()
            theirs = w.user32.GetWindowThreadProcessId(front, None) if front else 0
            attached = bool(theirs) and theirs != me and bool(w.user32.AttachThreadInput(me, theirs, True))
            try:
                return bool(w.user32.SetForegroundWindow(win))
            finally:
                if attached:
                    w.user32.AttachThreadInput(me, theirs, False)
        except Exception:
            return False

    def hosted_pid(self, win: int, pid: int) -> int | None:
        """#870: for a Store app's frame window (owned by a shared frame host,
        `WINDOWS_FRAME_HOSTS`), the process of the app it hosts, read from
        its CoreWindow child. None for any other window, or when the hosted
        app cannot be read (Windows moves the CoreWindow out of the frame
        while the app is minimized or suspended)."""
        try:
            if (self.bundle_id(pid) or "") not in WINDOWS_FRAME_HOSTS:
                return None
            child = _win32().user32.FindWindowExW(win, None, CORE_WINDOW_CLASS, None)
            hosted = self._pid_of(child) if child else None
            return hosted if hosted and hosted != pid else None
        except Exception:
            return None

    def window_title(self, win: int, pid: int) -> str | None:
        """The title bar text (GetWindowTextW, at most 255 characters)."""
        try:
            w = _win32()
            if not self.window_alive(win, pid):
                return None
            buf = w.ctypes.create_unicode_buffer(256)
            w.user32.GetWindowTextW(win, buf, 256)
            return buf.value
        except Exception:
            return None


WINDOW_READERS = ("window_at", "front_window", "window_alive", "activate_window", "window_title")


def window_readers(front: FrontApp | None) -> bool:
    """The front app reader reads windows, not only apps (public #3172)."""
    return front is not None and all(callable(getattr(front, name, None)) for name in WINDOW_READERS)


def bring_window_to_front(
    front,
    win: tuple[int, int],
    timeout_s: float = REFOCUS_TIMEOUT_S,
    poll_s: float = REFOCUS_POLL_S,
    sleep: Callable[[float], None] = time.sleep,
) -> str | None:
    """`bring_to_front` for one window (public #3172; `front` has the window
    readers): returns how it got there ("already", "activate", "open") only
    once the window in front has been read back as `win`; None if the window
    is gone or never came."""
    if front.front_window() == win:
        return "already"
    if not front.window_alive(*win):
        return None

    def read_back() -> bool:
        for _ in range(max(1, round(timeout_s / poll_s))):
            sleep(poll_s)
            if front.front_window() == win:
                return True
        return False

    if front.activate_window(*win) and read_back():
        return "activate"
    if front.open_app(win[1]) and read_back():
        return "open"
    return None


def bring_to_front(
    front: FrontApp,
    pid: int,
    timeout_s: float = REFOCUS_TIMEOUT_S,
    poll_s: float = REFOCUS_POLL_S,
    sleep: Callable[[float], None] = time.sleep,
) -> str | None:
    """Bring `pid` to the front and wait until it is frontmost. Returns how it
    got there ("already", "activate", "open") only once the frontmost app has
    been read back as `pid`; None if it never was (activation declined or not
    obeyed, and the `open -b` fallback did not bring it either)."""
    if front.front_pid() == pid:
        return "already"

    def read_back() -> bool:
        for _ in range(max(1, round(timeout_s / poll_s))):
            sleep(poll_s)
            if front.front_pid() == pid:
                return True
        return False

    if front.activate(pid) and read_back():
        return "activate"
    if front.open_app(pid) and read_back():
        return "open"
    return None


def make_front_app() -> FrontApp | None:
    if sys.platform == "darwin":
        return MacFrontApp()
    return WindowsFrontApp() if sys.platform == "win32" else None
