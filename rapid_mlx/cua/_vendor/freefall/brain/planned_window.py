"""The window a keyboard line was planned for (public #3172).

A terminal confirmation records the app in front when the `[y/N]` prompt
opens, and after a yes `_refocus` brings that app back before the line is
sent. When something else came forward between the planner's last click and
the prompt (the terminal, the Start-menu search, a flyout or popup of another
app), that record names the wrong window, and the approved line was refused
even though the window it was planned for was still there.

`PlannedWindow` keeps the window the last approved left click landed on (read
just before the click was posted: the top-level window under the point) as
the window the keyboard lines after it are for. It is kept only while that is
proven:
- each keyboard line sent after the click is sent while that window is in
  front (`look`), and at least one was (`seen`);
- every line after the click stays inside the window (`ran`): text with no
  line break, caret and selection keys, and a few in-window shortcuts. Any
  other line (Return, Escape, Win, Alt+Tab, `open`, a held key, a drag or a
  right click) may bring another window forward, and the line after it may be
  for that window, so the binding is dropped until the next click.

At the prompt (`at_prompt`), the binding is used when the window in front is
of another app (the window that came forward is not one the planned app
opened) or is the planned window itself. Another window of the planned app in
front (a dialog it opened, a new window in place of the old) is refused: the
line may be for it, and it is not the window the line was planned for. A
menu or popup of the planned app in front leaves the prompt's own record (the
line may be for that menu). Anything unproven (no binding, nothing readable)
leaves the prompt's own record too, so the refocus is exactly as strict as
before.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..commands import Command

Window = tuple[int, int]  # (window id, process id)

# Keys that move the caret or selection, or move focus inside the window
# (Tab). None of them opens or brings a window.
IN_WINDOW_KEYS = frozenset({"delete", "forwarddelete", "left", "right", "up", "down", "home", "end", "tab"})
# Shortcuts that stay inside the window: select all, copy, cut, paste, undo,
# and the browser address bar. Taken with the platform's shortcut key only
# (Cmd on macOS, Ctrl elsewhere): on Windows "cmd" is the Win key.
IN_WINDOW_SHORTCUTS = frozenset({"a", "c", "x", "v", "z", "l"})


def keeps_window(cmd: Command, platform: str) -> bool:
    """A line after which the window in front is the one it was sent to.
    False for anything that may bring another window forward."""
    v, a = cmd.verb, cmd.args
    if v == "type":
        text = a.get("text", "")
        return "\n" not in text and "\r" not in text
    if v == "press":
        keys = set(a.get("keys", ()))
        mod = "cmd" if platform == "macos" else "control"
        rest = keys - {"shift"}
        if rest and rest <= IN_WINDOW_KEYS:
            return True
        return keys - {mod} <= IN_WINDOW_SHORTCUTS and mod in keys and len(keys) == 2
    if v in ("move", "scroll"):
        return True  # the pointer moves; no window is activated
    # Lines that do not act: they cannot bring a window.
    return v in ("wait", "say", "note", "answer", "done", "inspect", "task", "point", "el_point")


@dataclass
class Binding:
    """What a prompt binds its line to: the planned window, or the reason
    the line is refused when the planned window was replaced."""

    window: Window
    replaced: bool = False


class PlannedWindow:
    def __init__(self) -> None:
        self.window: Window | None = None
        self.seen = False

    def drop(self) -> None:
        self.window = None
        self.seen = False

    def clicked(self, window: Window | None) -> None:
        """An approved left click was posted on `window` (None: unreadable,
        or not an app window): it is the new planned window, not yet seen in
        front."""
        self.window = window
        self.seen = False

    def look(self, front: Window | None) -> None:
        """A keyboard line is about to be sent with `front` in front."""
        if self.window is None:
            return
        if front is not None and front == self.window:
            self.seen = True
        else:
            self.drop()  # keys go elsewhere: the planned window is not proven any more

    def ran(self, cmd: Command, platform: str) -> None:
        """A line other than a left click ran."""
        if self.window is not None and not keeps_window(cmd, platform):
            self.drop()

    def at_prompt(self, front: Window | None, kind: str | None = None) -> Binding | None:
        """A prompt opened with `front` in front, showing a short-lived
        surface `kind` ("search", "menu", "popup") or None. None: no proven
        planned window, or the planned app itself shows a menu or popup the
        line may be for; the prompt's own record stands."""
        if self.window is None or not self.seen or front is None:
            return None
        win = self.window
        if front[1] == win[1]:
            if kind is not None:
                return None  # its own menu or popup: the line may be for it (#3172 rule)
            if front != win:
                return Binding(win, replaced=True)
        return Binding(win)
