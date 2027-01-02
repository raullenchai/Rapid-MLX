"""Live input injection with Quartz CGEvent. Only used with --live.

Every event we post carries OUR_TAG in kCGEventSourceUserData so the
listen-only tap in `interrupt.py` can tell agent input from user input.
"""

from __future__ import annotations

import time

from .events import OSEvent

OUR_TAG = 0x05C7D1FE  # "freefall" marker in kCGEventSourceUserData


class QuartzBackend:
    name = "quartz"

    def __init__(self) -> None:
        import Quartz as Q

        self.Q = Q
        self.source = Q.CGEventSourceCreate(Q.kCGEventSourceStateHIDSystemState)
        # Let our events through even right after real user input.
        Q.CGEventSourceSetLocalEventsSuppressionInterval(self.source, 0.0)
        self.buttons_down: set[str] = set()
        self.down_codes: dict[str, int] = {}
        self.down_flags: dict[str, int] = {}  # layer modifiers each held key was pressed with
        self._layout_fp: tuple[str, ...] | None = None
        self._char_table: dict[str, tuple[int, int]] = {}

    def _tag(self, ev) -> None:
        self.Q.CGEventSetIntegerValueField(ev, self.Q.kCGEventSourceUserData, OUR_TAG)

    def _post(self, ev, flags: int) -> None:
        Q = self.Q
        Q.CGEventSetFlags(ev, flags)
        self._tag(ev)
        Q.CGEventPost(Q.kCGHIDEventTap, ev)

    def _cursor(self) -> tuple[float, float]:
        p = self.Q.CGEventGetLocation(self.Q.CGEventCreate(None))
        return p.x, p.y

    def _mouse_types(self, button: str):
        Q = self.Q
        return {
            "left": (Q.kCGEventLeftMouseDown, Q.kCGEventLeftMouseUp, Q.kCGEventLeftMouseDragged, Q.kCGMouseButtonLeft),
            "right": (
                Q.kCGEventRightMouseDown,
                Q.kCGEventRightMouseUp,
                Q.kCGEventRightMouseDragged,
                Q.kCGMouseButtonRight,
            ),
            "middle": (
                Q.kCGEventOtherMouseDown,
                Q.kCGEventOtherMouseUp,
                Q.kCGEventOtherMouseDragged,
                Q.kCGMouseButtonCenter,
            ),
        }[button]

    def _probe_char(self, code: int, flags: int) -> str:
        """The character `code` types with `flags` on the active layout (never posted)."""
        from AppKit import NSEvent, NSEventTypeKeyDown

        probe = self.Q.CGEventCreateKeyboardEvent(self.source, code, True)
        self.Q.CGEventSetFlags(probe, flags)
        event = NSEvent.eventWithCGEvent_(probe)
        if not event or event.type() != NSEventTypeKeyDown:
            return ""
        return (event.characters() or "").lower()

    def _layout_table(self) -> dict[str, tuple[int, int]]:
        Q = self.Q
        layers = (
            0,
            Q.kCGEventFlagMaskShift,
            Q.kCGEventFlagMaskAlternate,
            Q.kCGEventFlagMaskShift | Q.kCGEventFlagMaskAlternate,
        )
        # Main keyboard keys only, across the plain, Shift and Option layers, so
        # ISO and non-US punctuation (which often needs Shift or Option)
        # resolves without falling back to numeric keypad codes.
        main_codes = (*range(51), 93, 94)
        table: dict[str, tuple[int, int]] = {}
        for flags in layers:
            for code in main_codes:
                ch = self._probe_char(code, flags)
                if len(ch) == 1 and ord(ch) >= 0x20 and ch not in table:
                    table[ch] = (code, flags)
        return table

    def character_stroke(self, key: str) -> tuple[int, int]:
        """(key code, layer flags) that type `key` on the active layout.

        Resolved without posting anything. Never substitutes ANSI positions
        when the layout cannot produce the character. The table is rebuilt
        when a fingerprint of the layout changes."""
        fp_codes = (0, 6, 10, 12, 24, 29, 30, 33, 43, 50)
        fp = tuple(self._probe_char(code, 0) for code in fp_codes)
        if fp != self._layout_fp or not self._char_table:
            self._char_table = self._layout_table()
            self._layout_fp = fp
        stroke = self._char_table.get(key)
        if stroke is None:
            raise ValueError("unavailable key in active layout")
        return stroke

    def post(self, e: OSEvent) -> None:
        Q = self.Q
        if e.kind == "sleep":
            time.sleep(e.ms / 1000.0)
            return
        if e.kind in {"mouse_move", "mouse_down", "mouse_up", "mouse_drag"}:
            x, y = (e.x, e.y) if e.x is not None else self._cursor()
            down_t, up_t, drag_t, btn = self._mouse_types(e.button)
            if e.kind == "mouse_move":
                etype = drag_t if self.buttons_down else Q.kCGEventMouseMoved
            elif e.kind == "mouse_down":
                etype = down_t
                self.buttons_down.add(e.button)
            elif e.kind == "mouse_up":
                etype = up_t
                self.buttons_down.discard(e.button)
            else:
                etype = drag_t
            ev = Q.CGEventCreateMouseEvent(self.source, etype, (x, y), btn)
            if e.kind in {"mouse_down", "mouse_up"}:
                Q.CGEventSetIntegerValueField(ev, Q.kCGMouseEventClickState, e.click_state)
            self._post(ev, e.flags)
            return
        if e.kind in {"key_down", "key_up"}:
            down = e.kind == "key_down"
            # A key goes up with the code and layer flags it went down with,
            # even if the layout changed while it was held.
            code = self.down_codes.get(e.key)
            extra = self.down_flags.get(e.key, 0)
            if code is None:
                code, extra = self.character_stroke(e.key) if len(e.key) == 1 else (e.keycode, 0)
            ev = Q.CGEventCreateKeyboardEvent(self.source, code, down)
            self._post(ev, e.flags | extra)
            if down:
                self.down_codes[e.key] = code
                self.down_flags[e.key] = extra
            else:
                self.down_codes.pop(e.key, None)
                self.down_flags.pop(e.key, None)
            return
        if e.kind == "unicode":
            for down in (True, False):
                ev = Q.CGEventCreateKeyboardEvent(self.source, 0, down)
                Q.CGEventKeyboardSetUnicodeString(ev, len(e.text.encode("utf-16-le")) // 2, e.text)
                self._post(ev, e.flags)
            time.sleep(0.004)
            return
        if e.kind == "scroll":
            ev = Q.CGEventCreateScrollWheelEvent(self.source, Q.kCGScrollEventUnitLine, 2, e.dy, e.dx)
            self._post(ev, e.flags)
            return
        raise ValueError(f"unknown event kind {e.kind}")


# What `plan_events` emits, and all the live backend can post.
EVENT_KINDS = frozenset(
    {"mouse_move", "mouse_down", "mouse_up", "mouse_drag", "key_down", "key_up", "scroll", "unicode", "sleep"}
)
# A dry run lasts as long as the session; it keeps the recent events only.
MAX_POSTED = 1000


class DryRunBackend:
    """Records events instead of posting them. Injects nothing.

    Refuses a kind the live backend would refuse with "unknown event kind", so
    a plan that cannot be posted fails here too, and keeps only the most recent
    MAX_POSTED events rather than one per event of a long run.
    """

    name = "dry-run"

    def __init__(self, keep: int = MAX_POSTED) -> None:
        self.posted: list[OSEvent] = []
        self.keep = keep

    def post(self, e: OSEvent) -> None:
        if e.kind not in EVENT_KINDS:
            raise ValueError(f"unknown event kind {e.kind}")
        self.posted.append(e)
        if len(self.posted) > self.keep:
            del self.posted[: len(self.posted) - self.keep]
