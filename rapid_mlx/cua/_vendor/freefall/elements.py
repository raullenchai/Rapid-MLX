"""Accessibility element tables from the client (`ax.elements`, PROTOCOL.md).

The client reads the target app's accessibility tree into a numbered table
(id, role, name, value, enabled, rect in the frame's pixels) and pushes it
when it changes. The planner gets it next to the screenshot and may act on an
element by id (`press #12`, `type #7 "Jev"`, `focus #3`) instead of guessing
pixels. The client re-reads the element before acting and refuses with
`stale_target` when its role, name or frame changed since the table.

Privacy: tables are accepted only from a client that limits capture and input
to one target app; the client reads only that app's process. Elements whose
centre is outside the frame are dropped here as well, so nothing the
screenshot does not show reaches a model through the table.
"""

from __future__ import annotations

import asyncio
import math
import time
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from .commands import element_name, element_role, quote

# Password field roles (macOS AXSecureTextField; "password" from the Windows
# and Linux clients; AT-SPI's own name, password text).
SECURE_ROLES = {"AXSecureTextField", "password text", "password"}
# Names of fields whose value is a secret: a password, a PIN, a card number
# or its security code, a one-time code. Their value never goes into the
# app state a decider reads (state_text); a password field's own value is
# dropped when the table is parsed.
SECRET_FIELD_NAME = re.compile(
    r"pass ?(?:word|code|phrase|wort)|passwd|\bpwd\b|\bpin\b|kennw|wachtw|mot de passe|contrase|\bsenha|"
    r"\bcvv|\bcvc|\bcsc\b|security code|card ?(?:number|no\b|holder|details|code)|(?:credit|debit|bank) card|"
    r"kartennummer|\biban\b|"
    r"one[- ]time|\botp\b|verification code|\b2fa\b|密码|密碼|パスワード|비밀번호|парол",
    re.I,
)
MAX_ELEMENTS = 150  # what the prompt may carry; the client sends at most this many
MAX_WIRE_ELEMENTS = 300  # a table longer than this is refused outright
MAX_TEXT = 200
MAX_APP_NAME = 80
MAX_MENU_BAR_ITEMS = 24
MAX_MENU_BAR_TITLE = 40
PROMPT_VALUE_CHARS = 60
# Display hints only. An app name is never evidence of browser identity.
BROWSER_APP_NAMES = frozenset({"Safari", "Safari Technology Preview", "Google Chrome", "Chromium"})
# Compact AX-tree diff cadence and fallback threshold for turns 2+ within the
# same window: auto-reanchor every 6 turns or when diff >= 65% of full table.
AX_REANCHOR_TURNS = 6
AX_DIFF_MAX_RATIO = 0.65
# help: the AX help text (tooltip); ancestor: the nearest named ancestor of an
# element without a name of its own; dialog: the title and text of the dialog,
# sheet or alert around it. The safety gate reads all three.
TEXT_KEYS = ("title", "label", "placeholder", "id", "value", "help", "ancestor", "dialog")
# layer: the open menu, popover, sheet or dialog an element sits in. The
# client lists those elements first; the prompt marks them, so the model
# targets what is on top instead of a control behind it with the same name.
LAYERS = ("menu", "popover", "sheet", "dialog")
ACTIONABLE = {
    "AXButton",
    "AXCheckBox",
    "AXRadioButton",
    "AXMenuItem",
    "AXMenuButton",
    "AXPopUpButton",
    "AXLink",
    "AXDisclosureTriangle",
    "AXTab",
    "AXTextField",
    "AXSecureTextField",
    "AXTextArea",
    "AXSearchField",
    "AXComboBox",
    "AXCell",
    "AXRow",
    "AXSlider",
    "AXIncrementor",
    "AXColorWell",
    # The controls the Rust clients (Windows, Linux) report, as in
    # clients/core/src/privacy.rs CONTROLS ("document" and "terminal" left
    # out: a whole page and a shell are not one control to press again).
    "button",
    "field",
    "link",
    "tab",
    "menuitem",
    "cell",
    "row",
    "checkbox",
    "radio",
    "combobox",
    "slider",
}


def _printable_chars(text: str) -> Iterator[str]:
    for ch in text:
        if ch.isprintable():
            yield ch
        elif unicodedata.category(ch) != "Cf":
            yield " "


def _clean_text(v: Any) -> str | None:
    """One line of printable text, capped; None when empty or not a string.
    Format characters (zero-width space and joiners, soft hyphen, direction
    marks) are dropped rather than spaced, so "Se\u200bnd" reads as Send for
    the safety gate instead of "Se nd"."""
    if not isinstance(v, str):
        return None
    # Format characters are never printable. A printable label still needs
    # its spaces collapsed before applying the length cap.
    if not v.isprintable():
        v = "".join(_printable_chars(v))
    return " ".join(v.split())[:MAX_TEXT] or None


def _int(v: Any) -> int | None:
    return v if type(v) is int and -(2**31) <= v < 2**31 else None


@dataclass
class ElementTable:
    table: str  # the client's id for this table; element commands carry it back
    frame_seq: int
    width: int  # the frame size the rects are in
    height: int
    elements: dict[int, dict]
    truncated: bool = False
    t: float = field(default_factory=time.monotonic)
    # Elements scrolled or collapsed out of view (`offscreen` on the wire),
    # each marked "offscreen": True. For the safety gate's names only: never
    # in the prompt, a click's target or an element line.
    offscreen: list[dict] = field(default_factory=list)
    # The app the table lists, when the whole screen is shared (the client
    # names it; app text, so untrusted). None for a client bound to one app.
    app: str | None = None
    # When the read behind these elements finished (`read_t`, client clock,
    # as a frame's `captured`). The read runs after its frame is sent, so the
    # app can have moved on in between. None: the client does not say.
    read_t: float | None = None
    # When an `unchanged` update last said these elements still hold for a
    # newer frame (time.monotonic), or None. `t` stays the time the table
    # itself came; only the written done's stale-table read
    # (loop._table_since_last_action) counts its age from this.
    confirmed_t: float | None = None
    # Top-level menu bar titles of the listed app (e.g. File, Edit, View, Help).
    # App text (untrusted); shown as one concise line in the planner prompt.
    menu_bar: list[str] = field(default_factory=list)

    def get(self, n: int) -> dict | None:
        return self.elements.get(n)

    def __len__(self) -> int:
        return len(self.elements)

    def fits(self, width: int, height: int) -> bool:
        return (self.width, self.height) == (width, height)

    def line_map(self, space: str = "pixels", limit: int = MAX_ELEMENTS, focused: int | None = None) -> dict[int, str]:
        """Rendered prompt line per element id (`#2 button "Search" @734,144`),
        in table order.

        The point is the element's centre in the coordinate space the model
        writes (pixels or the 0-1000 grid), so it can match ids to the image.
        `focused`: the row that holds keyboard focus (the brain matched it to
        a fresh focus report), marked "(keyboard focus)"; never a password
        field.
        """
        out: dict[int, str] = {}
        browser = self.app in BROWSER_APP_NAMES
        for n, el in list(self.elements.items())[:limit]:
            cx, cy = el["x"] + el["w"] // 2, el["y"] + el["h"] // 2
            if space == "norm1000":
                cx, cy = round(cx * 1000 / max(1, self.width)), round(cy * 1000 / max(1, self.height))
            name = element_name(el)
            line = f"#{n} {element_role(el)}"
            if name:
                line += " " + quote(name[:PROMPT_VALUE_CHARS])
            elif browser and el.get("ancestor") and el["role"] not in SECURE_ROLES:
                # Context only. Never promote a parent into a control name.
                line += " in " + quote(el["ancestor"][:PROMPT_VALUE_CHARS])
            value = el.get("value")
            if value and value != name:
                # Keep the end of a visible web paragraph through the client's cap.
                cap = 120 if browser and el["role"] == "AXStaticText" else PROMPT_VALUE_CHARS
                line += " = " + quote(value[:cap])
            if el.get("enabled") is False:
                line += " (disabled)"
            if el.get("suggestion"):
                line += " (suggestion: press it to pick it)"
            if el.get("layer"):
                line += f" (in open {el['layer']})"
            if el.get("covered"):
                line += " (behind another window: press it by number, a click there misses)"
            if n == focused and el.get("role") not in SECURE_ROLES:
                line += " (keyboard focus)"
            out[n] = f"{line} @{cx},{cy}"
        return out

    def lines(self, space: str = "pixels", limit: int = MAX_ELEMENTS, focused: int | None = None) -> list[str]:
        """Compact prompt lines: `#2 button "Search" @734,144`."""
        return list(self.line_map(space, limit, focused).values())

    def state_text(self, limit: int = 40) -> str:
        """Names and values for a decision question ("App state ...")."""
        parts = []
        for el in list(self.elements.values())[:limit]:
            name, value = element_name(el), el.get("value")
            if not (name or value):
                continue
            s = f"{element_role(el)} {quote(name[:40])}" if name else element_role(el)
            if value and value != name:
                secret = bool(SECRET_FIELD_NAME.search(name or ""))
                s += " = [hidden]" if secret else f" = {quote(value[:PROMPT_VALUE_CHARS])}"
            parts.append(s)
        return "; ".join(parts)


@dataclass(frozen=True)
class ElementDiff:
    """Compact serialized AX diff between an anchor turn and a later turn."""

    lines: list[str]
    added: int
    changed: int
    removed: int
    ratio: float
    reanchor: bool


def diff_element_lines(
    anchor: dict[int, str],
    current: dict[int, str],
    *,
    max_ratio: float = AX_DIFF_MAX_RATIO,
) -> ElementDiff:
    """Diff `current` rendered element lines against `anchor` by `#N` id.

    Emits `+#N ...` for added rows, `~#N ...` for changed rows, and `-#N` for
    removed rows. Sets `reanchor=True` whenever the diff is at least
    `max_ratio` (default 65%) of the full table by line count or character
    count so callers resend the full anchor table instead.
    """
    out: list[str] = []
    added = changed = removed = 0
    for n, line in current.items():
        prev = anchor.get(n)
        if prev is None:
            out.append(f"+{line}")
            added += 1
        elif prev != line:
            out.append(f"~{line}")
            changed += 1
    for n in anchor:
        if n not in current:
            out.append(f"-#{n}")
            removed += 1
    if not current:
        return ElementDiff(out, added, changed, removed, 1.0 if out else 0.0, bool(out))
    line_ratio = len(out) / len(current)
    full_chars = sum(len(s) for s in current.values())
    diff_chars = sum(len(s) for s in out)
    char_ratio = (diff_chars / full_chars) if full_chars else 0.0
    ratio = max(line_ratio, char_ratio)
    return ElementDiff(out, added, changed, removed, ratio, ratio >= max_ratio)


def parse_table(data: dict) -> ElementTable:
    """Validate an `ax.elements` payload. Raises ValueError when malformed.

    Keeps elements whose centre lies inside the frame and caps the table at
    MAX_ELEMENTS in the client's order (actionable and enabled first).
    """
    table, seq, frame, els = data.get("table"), data.get("frame_seq"), data.get("frame"), data.get("elements")
    if not (isinstance(table, str) and 0 < len(table) <= 64 and table.isprintable()):
        raise ValueError("invalid element table id")
    if _int(seq) is None or seq < 0:
        raise ValueError("invalid element table frame_seq")
    if not (isinstance(frame, list) and len(frame) == 2 and all(_int(v) is not None and v > 0 for v in frame)):
        raise ValueError("invalid element table frame size")
    if not isinstance(els, list) or len(els) > MAX_WIRE_ELEMENTS:
        raise ValueError("invalid or oversized element list")
    hidden = data.get("offscreen", [])
    if not isinstance(hidden, list) or len(hidden) > MAX_WIRE_ELEMENTS:
        raise ValueError("invalid or oversized offscreen element list")
    w, h = frame
    out: dict[int, dict] = {}
    seen: set[int] = set()
    for e in els:
        n = _int(e.get("n")) if isinstance(e, dict) else None
        if n is None or n < 1 or n in seen:
            raise ValueError("invalid element")
        seen.add(n)
        el = _element(e, w, h)
        if el is None:
            continue  # not on the frame: the model cannot see it, so it does not get it
        out[n] = el
        if len(out) >= MAX_ELEMENTS:
            break
    capped = len(out) >= MAX_ELEMENTS and len(els) > len(out)
    offscreen = []
    for e in hidden:
        if el := _element(e, w, h):
            el["offscreen"] = True
            offscreen.append(el)
            if len(offscreen) >= MAX_ELEMENTS:
                break
    # Rows of the task's target app under another app's window (whole-screen
    # tables): listed for press #N, never what a click at a point reaches.
    covered = data.get("covered", [])
    if not isinstance(covered, list) or len(covered) > MAX_WIRE_ELEMENTS:
        raise ValueError("invalid covered element list")
    for n in covered:
        if _int(n) is None:
            raise ValueError("invalid covered element")
        if n in out:
            out[n]["covered"] = True
    # The prompt quotes the name: no double quote may close it early.
    app = _clean_text(data.get("app").replace('"', "'") if isinstance(data.get("app"), str) else None)
    # Any other value reads as not said: the table is paired as before.
    read_t = data.get("read_t")
    read_t = (
        float(read_t)
        if isinstance(read_t, (int, float)) and not isinstance(read_t, bool) and math.isfinite(read_t) and read_t >= 0
        else None
    )
    raw_menu_bar = data.get("menu_bar", [])
    if not isinstance(raw_menu_bar, list) or len(raw_menu_bar) > MAX_MENU_BAR_ITEMS:
        raise ValueError("invalid menu_bar list")
    menu_bar: list[str] = []
    seen_menu: set[str] = set()
    for item in raw_menu_bar:
        if not isinstance(item, str):
            raise ValueError("invalid menu_bar entry")
        title = _clean_text(item.replace('"', "'"))
        if not title:
            continue
        title = title[:MAX_MENU_BAR_TITLE]
        key = title.casefold()
        if key == "apple" or key in seen_menu:
            continue
        seen_menu.add(key)
        menu_bar.append(title)
    return ElementTable(
        table,
        seq,
        w,
        h,
        out,
        truncated=data.get("truncated") is True or capped,
        offscreen=offscreen,
        app=app[:MAX_APP_NAME] if app else None,
        read_t=read_t,
        menu_bar=menu_bar,
    )


def parse_element(e: Any, w: int, h: int) -> dict | None:
    """One element a client sent on its own (the `hit` of an `ax.result`
    to a point query), kept as a table row is: the same text rules, a
    password field by role and frame only. None when it is malformed or
    its centre is not on the `w` x `h` frame."""
    try:
        return _element(e, w, h)
    except ValueError:
        return None


def _element(e: Any, w: int, h: int) -> dict | None:
    """One wire element as the brain keeps it; None when its centre is not
    on the `w` x `h` frame. Raises ValueError when malformed."""
    if not isinstance(e, dict):
        raise ValueError("invalid element")
    role = _clean_text(e.get("role"))
    box = [_int(e.get(k)) for k in ("x", "y", "w", "h")]
    if role is None or None in box:
        raise ValueError("invalid element")
    x, y, ew, eh = box
    if ew <= 0 or eh <= 0 or not (0 <= x + ew // 2 < w and 0 <= y + eh // 2 < h):
        return None
    el: dict[str, Any] = {"role": role[:64], "x": x, "y": y, "w": ew, "h": eh}
    # A password field is listed by role and frame only, so the gate can
    # name it; whatever text a client sent with it is dropped.
    for k in () if role in SECURE_ROLES else TEXT_KEYS:
        v = _clean_text(e.get(k))
        if v:
            el[k] = v
    # Window evidence stays out of the model's text, names and hit tests.
    if role in {"AXWebArea", "AXGroup"} and (url := _clean_text(e.get("page_url"))):
        el["page_url"] = url
    if role in {"AXTextField", "AXComboBox", "AXSearchField"}:
        for key in ("page_url", "page_title"):
            if isinstance(e.get(key), str) and len(e[key]) <= MAX_TEXT and (text := _clean_text(e[key])):
                el[key] = text
        rect = e.get("page_rect")
        if isinstance(rect, list) and len(rect) == 4 and all(_int(i) is not None for i in rect):
            el["page_rect"] = rect
    if role in {"AXTextArea", "AXTextField"} and (file := _clean_text(e.get("editor_file"))):
        el["editor_file"] = file
        if isinstance(e.get("editor_dirty"), bool):
            el["editor_dirty"] = e["editor_dirty"]
    if isinstance(e.get("finder_shows_hidden"), bool):
        el["finder_shows_hidden"] = e["finder_shows_hidden"]
    if e.get("enabled") is False:
        el["enabled"] = False
    if e.get("layer") in LAYERS:
        el["layer"] = e["layer"]
    if e.get("suggestion") is True:
        el["suggestion"] = True
    return el


class ElementStore:
    """The newest table from the client, and a way to wait for one that
    matches a frame (the client reads AX right after it sends the frame)."""

    def __init__(self) -> None:
        self.latest: ElementTable | None = None
        self._changed = asyncio.Event()  # frame updates, including unchanged tables
        self._replaced = asyncio.Event()  # Live lookups wait for new contents only
        self.received = 0

    def put(self, table: ElementTable) -> None:
        self.latest = table
        self.received += 1
        self._changed.set()
        self._replaced.set()

    def receive(self, data: dict) -> None:
        """An `ax.elements` payload: a full table, or `unchanged: true` saying
        the table it names still holds for a newer frame."""
        if data.get("unchanged") is True:
            t, seq, frame = self.latest, data.get("frame_seq"), data.get("frame")
            if (
                t is not None
                and data.get("table") == t.table
                and _int(seq) is not None
                and frame == [t.width, t.height]
            ):
                t.frame_seq = max(t.frame_seq, seq)
                t.confirmed_t = time.monotonic()
                self.received += 1
                self._changed.set()
            return
        self.put(parse_table(data))

    def clear(self) -> None:
        self.latest = None

    def for_frame(self, width: int, height: int) -> ElementTable | None:
        t = self.latest
        return t if t is not None and t.fits(width, height) else None

    async def next_table(self, previous: ElementTable | None) -> ElementTable:
        """Wait for new contents. An `unchanged` update only advances frame_seq."""
        while self.latest is None or self.latest is previous:
            self._replaced.clear()
            await self._replaced.wait()
        return self.latest

    async def wait_for(self, seq: int, width: int, height: int, timeout: float = 0.3) -> ElementTable | None:
        """The newest table for this frame size, waiting (bounded) for one
        read at or after frame `seq` when the newest is older."""
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        while True:
            t = self.latest
            if t is not None and t.frame_seq >= seq:
                break
            left = end - loop.time()
            if left <= 0 or self.received == 0:
                break
            self._changed.clear()
            try:
                async with asyncio.timeout(left):  # not wait_for: see tests/test_no_wait_for.py
                    await self._changed.wait()
            except TimeoutError:
                break
        return self.for_frame(width, height)
