"""Act, then read back: after a line runs, read the app through accessibility
and check that the line did what it was for, before the next line runs.

Until now Freefall checked its work at done, and after a whole turn
(recover.py, the unchanged-press note): a typed text that never landed, a
click that hit nothing or a slider that did not move was found one or more
model calls later, after the rest of the turn had run on a wrong picture of
the app. Here each acting line is read back at once:

- `type` and `type #N`: the field must now hold the typed text. A password
  field is never read: the line says "typed into a secure field, not read
  back". Mail's message body shows no AXValue; the client reads it through
  its text markers when it types (Executor.swift textLanded) and refuses the
  line when the text is not there, so a body line that ran is read back by
  that result.
- a click, `press #N`, `press "Name"` or a key that presses or opens
  (Return, Space, a command shortcut): something must change. A window,
  sheet, popover or menu opened or closed, a value or a row changed, focus
  moved, or the screen changed at all. When nothing did, the line "did
  nothing".
- arrow keys on a slider, stepper or picker: its value must move.

A failed read-back adds one feedback line for the planner (what the field
holds, what did not change) and ends the turn there, so the next line is
planned on the app as it is. That is all it can do: it never sends a line,
never changes what the safety gate decided about one, and never accepts a
done. Every read is bounded (READBACK_WAIT_S) and ends at a stop. A client
that cannot read controls, or does not answer, leaves the line as it was
("unread").

Off unless BrainConfig.read_back is set (per-step verify).
"""

from __future__ import annotations

import asyncio
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable

# The longest a read-back waits for the app to show the line's effect. An app
# that answers later is not judged: the line counts as read.
READBACK_WAIT_S = 0.8
# Probe early, then back off while the app redraws. Leave room for one
# final read, including when a probe saw a transiently missing control.
FIRST_READ_S = 0.05
POLL_S = 0.1
HOLDS_CHARS = 80  # what a feedback line quotes of a field's text

SECURE_ROLES = {"AXSecureTextField", "password text", "password"}
TEXT_ROLES = {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox", "field", "text", "entry", "edit"}
# Controls whose value arrow keys move.
VALUE_ROLES = {
    "AXSlider",
    "AXIncrementor",
    "AXStepper",
    "AXValueIndicator",
    "AXDateTimeArea",
    "AXDateField",
    "AXTimeField",
    "slider",
    "spinbutton",
    "spin button",
}
ARROWS = {"up", "down", "left", "right", "pageup", "pagedown", "home", "end"}
MODIFIERS = {"cmd", "command", "ctrl", "control", "alt", "option", "shift", "fn", "win", "super", "meta"}
# Keys that press, open or close something when no text field has focus.
PRESS_KEYS = {"return", "enter", "space"}
# Command shortcuts with no visible effect of their own: copy, select all.
QUIET_CHORD_KEYS = {"c", "a"}
MAIL_APPS = {"mail", "com.apple.mail"}
MAIL_BODY_ROLES = {"AXWebArea", "AXTextArea", "AXGroup", "AXScrollArea"}

OK, FAILED, UNREAD = "ok", "failed", "unread"

# Said only when the read-back ended the reply (Brain._readback_outcome);
# a read-back that is feedback only leaves it out, as the lines after ran.
REST_NOT_RUN = "The rest of this reply was not run. "
SECURE_NOT_READ = "typed into a secure field, not read back"
TEXT_NOT_IN_FIELD = (
    "{line}: read back, {field} does not hold the typed text; it holds {holds}. "
    "{rest}Fix the field first (focus it, select all, type again), "
    "or type into the right field."
)
DID_NOTHING = (
    "{line} did nothing: no window, sheet, popover or menu opened or closed, no value, row or focus changed, "
    "and the screen stayed the same. {rest}Press the control by its name "
    '(press "Name"), use its menu item, or try another way.'
)
TOGGLE_NOT_MOVED = (
    "{line}: {control} still reads {value}. {rest}Read its value on the next "
    "screen before pressing it again: a second press turns it back."
)
TOGGLE_ROLES = {"AXCheckBox", "AXRadioButton", "AXSwitch", "checkbox", "radio", "switch", "toggle button"}
# The same roles as the element table writes them and as a fresh read
# returns them ("radiobutton" there is AXRadioButton here): see role_key.
_ROLE_ALIASES = {"radio": "radiobutton", "togglebutton": "checkbox", "securetextfield": "textfield", "tabbutton": "tab"}
TOGGLE_KEYS = {"checkbox", "radiobutton", "switch"}
# A radio button or tab that already reads on is where a press wants it.
SELECT_KEYS = {"radiobutton", "tab"}
TOGGLE_NOW = "{line}: read back, {control} is now {state}."
SINGLE_LINE_KEYS = {"textfield", "searchfield", "combobox"}
# A button that names its own state and swaps its label when pressed:
# read back where it sits, so the planner hears the new label (real-404).
LABEL_TOGGLES = {"play", "pause", "mute", "unmute", "resume"}
RELABELED = "{line}: read back, the button now reads {label}."
PLACE_PX = 6
VALUE_NOT_MOVED = (
    "{line} did nothing: {control} still reads {value}. {rest}"
    "Focus the control (press #N on it) and use the arrow keys, or set it another way."
)


@dataclass
class Readback:
    status: str  # ok | failed | unread
    kind: str  # text | change | value | secure
    note: str = ""  # the line's status note
    feedback: str = ""  # planner feedback, only when failed
    waited_s: float = 0.0
    reads: int = 0

    @property
    def failed(self) -> bool:
        return self.status == FAILED


# --------------------------------------------------------------- what to check


def _keys(cmd: Any) -> set[str]:
    return {str(k).lower() for k in (cmd.args.get("keys") or ())} if cmd.verb == "press" else set()


def kind_of(cmd: Any, focus: dict | None = None) -> str | None:
    """Which read-back a line gets, or None: `text` for typing, `value` for
    arrow keys on a value control that has focus, `change` for a click or a
    press. Lines that change nothing on screen by design (wait, say, copy
    chords, a caret move in a field) and opens (their app takes seconds to
    show; start_launch and the done check cover them) get none."""
    v = cmd.verb
    if v in ("type", "el_type"):
        return "text"
    if v in ("click", "double"):
        return "change" if "x" in cmd.args and cmd.args.get("button", "left") == "left" else None
    if v in ("el_press", "el_named", "menu", "el_menu"):
        return "change"
    if v != "press":
        return None
    keys = _keys(cmd)
    plain = keys - MODIFIERS
    if not plain:
        return None
    if plain <= ARROWS:
        role = str((focus or {}).get("role") or "")
        return "value" if role in VALUE_ROLES else None
    if keys & MODIFIERS:
        if not keys & (MODIFIERS - {"shift"}):
            return None  # shift+tab, a capital: a caret or focus move in a field
        return None if plain <= QUIET_CHORD_KEYS else "change"
    if plain <= PRESS_KEYS:
        role = str((focus or {}).get("role") or "")
        # Space in a text field types a space: a text check, not a press.
        return None if role in TEXT_ROLES and "space" in plain else "change"
    return None


# --------------------------------------------------------------- the app as read


def role_key(role: Any) -> str:
    """One spelling for a role, whatever wrote it: AXCheckBox, checkbox and
    "check box" are `checkbox`; AXRadioButton, radiobutton and radio are
    `radiobutton`."""
    r = str(role or "")
    if r.startswith("AX"):
        r = r[2:]
    r = re.sub(r"[\s_-]+", "", r).casefold()
    return _ROLE_ALIASES.get(r, r)


def _norm(s: Any) -> str:
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Cf")
    return " ".join(s.split())


def _name(el: dict) -> str:
    for k in ("title", "label", "placeholder", "help", "id"):
        v = _norm(el.get(k))
        if v:
            return v
    return ""


def row(el: dict) -> tuple:
    """One element as the read-back compares it: role, name, value, layer,
    enabled. A password field by role and layer only (its value is never
    read)."""
    role = _norm(el.get("role"))
    if role in SECURE_ROLES:
        return (role, _name(el), "", el.get("layer") or "", True)
    return (role, _name(el), _norm(el.get("value")), el.get("layer") or "", el.get("enabled") is not False)


def signature(elements: Iterable[dict] | None) -> tuple | None:
    """The app's state as one comparable value (order kept: the client lists
    open layers first), or None when nothing was read."""
    if elements is None:
        return None
    return tuple(row(e) for e in elements if isinstance(e, dict))


def find(elements: Iterable[dict] | None, target: dict | None) -> dict | None:
    """The element of a fresh read that is `target` (from the table the line
    was planned on, or the client's focus report): same role and name; among
    several, the one nearest its old place. None when it is not there."""
    if not elements or not isinstance(target, dict):
        return None
    role = role_key(target.get("role"))
    name = _name(target) or _norm(target.get("name"))
    if not role:
        return None
    same = [e for e in elements if isinstance(e, dict) and role_key(e.get("role")) == role and _name(e) == name]
    if not same:
        return None
    if len(same) == 1:
        return same[0]
    if not all(isinstance(target.get(k), int) for k in ("x", "y")):
        return None  # several alike (unnamed text areas) and no place to tell them apart: not read
    tx, ty = target["x"], target["y"]
    return min(same, key=lambda e: abs(int(e.get("x") or 0) - tx) + abs(int(e.get("y") or 0) - ty))


# --------------------------------------------------------------- judging

_WORD = re.compile(r"\w{3,}", re.U)


def _printed(text: str) -> list[str]:
    """The parts of typed text that show in a field: split at line breaks
    and control characters, blank parts dropped."""
    parts = re.split(r"[\x00-\x1f\x7f]+", text)
    return [p for p in (_norm(x) for x in parts) if p]


def leaves_field(text: str) -> bool:
    """Typed text with a line break, Tab, Escape or another control character:
    keys that may submit, clear or leave the field."""
    return any(unicodedata.category(ch) == "Cc" for ch in text)


def holds_text(value: str, text: str) -> bool | None:
    """Does a field's value show `text`? Case and spacing aside. Fields that
    correct as you type (Notes, TextEdit, Mail) may change a word, so a part
    counts as there when it is there whole, or 4 of 5 of its words of 3 or
    more letters are. None: it cannot be told (only keys, or a part with no
    word of 3 letters that is not there as typed: `I'm ok` after smart
    quotes)."""
    parts = _printed(text)
    if not parts:
        return None
    have = _norm(value).casefold()
    for part in parts:
        p = part.casefold()
        if p in have:
            continue
        words = _WORD.findall(p)
        if not words:
            return None
        found = sum(1 for w in words if w in have)
        if found * 5 < len(words) * 4:
            return False
    return True


def _doubled(value: str, text: str) -> bool:
    """The field holds the typed text more than once, and nothing else
    (case and spacing aside): "Coffee with SamCoffee with Sam"."""
    t = re.sub(r"\s+", "", _norm(text)).casefold()
    v = re.sub(r"\s+", "", _norm(value)).casefold()
    return len(t) >= 3 and len(v) >= 2 * len(t) and v == t * (len(v) // len(t))


def _quote(s: str) -> str:
    s = _norm(s)
    if not s:
        return "nothing"
    if len(s) > HOLDS_CHARS:
        s = s[: HOLDS_CHARS - 1] + "…"
    return '"' + s.replace('"', "'") + '"'


def _describe(el: dict) -> str:
    role = str(el.get("role") or "")
    role = (role[2:] if role.startswith("AX") else role).lower() or "field"
    name = _name(el)
    return f'{role} "{name[:60]}"' if name else role


def is_secure(el: dict | None) -> bool:
    """A password field by role or subrole (macOS: AXTextField with subrole
    AXSecureTextField), or one the client marked secure."""
    if not isinstance(el, dict):
        return False
    return (
        str(el.get("role") or "") in SECURE_ROLES
        or str(el.get("subrole") or "") in SECURE_ROLES
        or el.get("secure") is True
    )


def judge_text(
    line: str,
    text: str,
    field_after: dict | None,
    *,
    secure: bool,
    mail_body: bool,
    client_checked: bool,
    field_before: dict | None = None,
    redact: Callable[[str], str] = lambda s: s,
    quote_value: bool = True,
) -> Readback:
    """A typing line, read back. `field_after`: the typed-into field in a
    read made after the line; `field_before`: the same field read before it.
    `client_checked`: the client read the text in the field itself when it
    typed (Mail's body through its text markers).

    Failed only when the text is surely not there: the field is empty, or
    holds just what it held before the line. A value that changed but does
    not match (a phone or date the field formats, 1000 shown as 1,000.00) is
    unread. Text with a line break or Tab is never judged: the field may have
    sent it and emptied, and a "type again" would send it twice."""
    if secure or is_secure(field_after) or is_secure(field_before):
        return Readback(OK, "secure", note=SECURE_NOT_READ)
    if leaves_field(text):
        return Readback(UNREAD, "text")
    if mail_body:
        # AXValue of Mail's body is empty whatever it holds: only the client's
        # text-marker read counts, and a line that ran passed it.
        return Readback(OK if client_checked else UNREAD, "text")
    if field_after is None:
        return Readback(UNREAD, "text")
    value = field_after.get("value")
    if not isinstance(value, str) or (not _norm(value) and client_checked):
        # No value, or an empty one where the client saw the text land: a
        # field that does not show its text over accessibility.
        return Readback(UNREAD, "text")
    ok = holds_text(value, text)
    if ok and role_key(field_after.get("role")) in SINGLE_LINE_KEYS and _doubled(value, text):
        # A one-line field that holds the typed text twice (a title typed
        # again without select-all, calendar-002): contains is not equals.
        ok = False
        unchanged_ok = True
    else:
        unchanged_ok = False
    if not ok and client_checked and not unchanged_ok:
        # The client read the text in the field when it typed it: a read that
        # disagrees found another field, or one that changed since.
        return Readback(UNREAD, "text")
    if ok is None or ok:
        return Readback(OK if ok else UNREAD, "text")
    before = field_before.get("value") if isinstance(field_before, dict) else None
    unchanged = isinstance(before, str) and _norm(before) == _norm(value)
    if _norm(value) and not unchanged and not unchanged_ok:
        return Readback(UNREAD, "text")  # it changed, only not into the typed text
    holds = _quote(redact(value)) if quote_value else "something else (not shown)"
    fb = TEXT_NOT_IN_FIELD.format(line=line, field=_describe(field_after), holds=holds, rest=REST_NOT_RUN)
    return Readback(FAILED, "text", note="text not in the field", feedback=fb)


def judge_change(line: str, before: tuple | None, after: tuple | None, *, moved: bool, fresh: bool = True) -> Readback:
    """A click or press, read back: `moved` is any other sign of an effect
    (focus moved, a changed frame since the line). `fresh`: a frame was
    captured after the line and frames are not held; without one nothing
    is known about the screen, so nothing is said."""
    if before is None or after is None or not fresh:
        return Readback(UNREAD, "change")
    if moved or before != after:
        return Readback(OK, "change")
    return Readback(FAILED, "change", note="did nothing", feedback=DID_NOTHING.format(line=line, rest=REST_NOT_RUN))


def _on_off(value: str) -> str:
    return {"1": "on", "0": "off", "true": "on", "false": "off"}.get(value.casefold(), _quote(value))


def judge_toggle(line: str, before: dict | None, after: dict | None, *, fresh: bool = True) -> Readback:
    """A press on a checkbox, switch or radio button, read back by its own
    value. It never says to try another way: a second press turns it back.
    When it moved, the planner hears where it is now ("... is now on"), so
    it does not press again on an older screenshot (real-401). A radio
    button or tab that read on before the press was already where the
    press wants it: not a failed change (real-404)."""
    if before is None or after is None or not fresh:
        return Readback(UNREAD, "change")
    b, a = _norm(before.get("value")), _norm(after.get("value"))
    if not b and not a:
        return Readback(UNREAD, "change")
    if a != b:
        now = TOGGLE_NOW.format(line=line, control=_describe(after), state=_on_off(a))
        return Readback(OK, "change", feedback=now)
    if role_key(after.get("role")) in SELECT_KEYS and _on_off(a) == "on":
        return Readback(UNREAD, "change")
    fb = TOGGLE_NOT_MOVED.format(line=line, control=_describe(after), value=_quote(a), rest=REST_NOT_RUN)
    return Readback(FAILED, "change", note="did nothing", feedback=fb)


def judge_value(line: str, before: dict | None, after: dict | None) -> Readback:
    """Arrow keys on a slider, stepper or picker, read back. A control whose
    value is not in AXValue (the Clock picker) reads empty: unread."""
    if before is None or after is None:
        return Readback(UNREAD, "value")
    b, a = _norm(before.get("value")), _norm(after.get("value"))
    if not b and not a:
        return Readback(UNREAD, "value")
    if a != b:
        return Readback(OK, "value")
    fb = VALUE_NOT_MOVED.format(line=line, control=_describe(after), value=_quote(a), rest=REST_NOT_RUN)
    return Readback(FAILED, "value", note="did nothing", feedback=fb)


# --------------------------------------------------------------- reading


@dataclass
class Context:
    """What the brain gives a read-back (Brain._read_back)."""

    read: Callable[[], Awaitable[list[dict] | None]]  # a fresh accessibility read, or None
    stopping: Callable[[], bool]
    changes: Callable[[], int | None]  # changed frames so far (FrameRing.changes)
    before: list[dict] | None  # the app as read right before the line
    changes0: int | None  # changed frames when the line went out
    target: dict | None  # the element the line acted on or typed into, when known
    secure: bool = False
    mail_body: bool = False
    client_checked: bool = False
    focus_moved: bool = False  # the client saw focus move with the line
    # A frame captured after the line, and frames not held (a password field
    # check holds them): without one the screen is not known.
    fresh_frame: Callable[[], bool] = lambda: True
    redact: Callable[[str], str] = lambda s: s
    quote_value: bool = True  # False: the typed text was a secret, never quote the field
    wait_s: float = READBACK_WAIT_S
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    retry_missing: bool = True  # a client with no reader cannot answer a retry


async def _pause(ctx: Context, s: float, until: float) -> bool:
    """Sleep up to `s` (not past `until`), in steps, ending at a stop: False when stopped."""
    end = min(time.monotonic() + s, until)
    while not ctx.stopping():
        left = end - time.monotonic()
        if left <= 0:
            return True
        await ctx.sleep(min(POLL_S, left))
    return False


async def _read(ctx: Context, until: float) -> list[dict] | None:
    left = until - time.monotonic()
    if left <= 0 or ctx.stopping():
        return None
    try:
        async with asyncio.timeout(left):  # not wait_for: tests/test_no_wait_for.py
            return await ctx.read()
    except Exception:  # TimeoutError included: no answer is no read
        return None


def _moved(ctx: Context) -> bool:
    if ctx.focus_moved:
        return True
    now = ctx.changes()
    return ctx.changes0 is not None and now is not None and now > ctx.changes0


def _label_toggle(ctx: Context) -> bool:
    t = ctx.target or {}
    return role_key(t.get("role")) == "button" and _name(t).casefold() in LABEL_TOGGLES and _placed(t)


def _placed(el: dict) -> bool:
    return all(isinstance(el.get(k), int) for k in ("x", "y"))


def relabeled(line: str, target: dict | None, after: list[dict] | None) -> Readback | None:
    """The pressed button read again at its own place: OK with its new label
    when the label changed (Play now reads Pause), else None."""
    if not isinstance(target, dict) or not after or not _placed(target):
        return None
    role, name = role_key(target.get("role")), _name(target)
    for e in after:
        if not isinstance(e, dict) or role_key(e.get("role")) != role or not _placed(e):
            continue
        if abs(e["x"] - target["x"]) <= PLACE_PX and abs(e["y"] - target["y"]) <= PLACE_PX:
            now = _name(e)
            if now and now != name:
                return Readback(OK, "change", feedback=RELABELED.format(line=line, label=_quote(now)))
    return None


def _toggle(ctx: Context) -> bool:
    return role_key((ctx.target or {}).get("role")) in TOGGLE_KEYS


def _judge(kind: str, line: str, text: str, ctx: Context, after: list[dict] | None) -> Readback:
    if kind == "text":
        return judge_text(
            line,
            text,
            find(after, ctx.target),
            secure=False,
            mail_body=False,
            client_checked=ctx.client_checked,
            field_before=find(ctx.before, ctx.target),
            redact=ctx.redact,
            quote_value=ctx.quote_value,
        )
    if kind == "value":
        return judge_value(line, find(ctx.before, ctx.target), find(after, ctx.target))
    fresh = ctx.fresh_frame()
    if _label_toggle(ctx) and (out := relabeled(line, ctx.target, after)) is not None:
        return out
    if _toggle(ctx):
        return judge_toggle(line, find(ctx.before, ctx.target), find(after, ctx.target), fresh=fresh)
    return judge_change(line, signature(ctx.before), signature(after), moved=_moved(ctx), fresh=fresh)


async def read_back(kind: str, line: str, text: str, ctx: Context) -> Readback:
    """Read one line back (kind_of's kind), within ctx.wait_s, ending at a stop."""
    t0 = time.monotonic()
    until = t0 + ctx.wait_s
    reads = 0

    def done(rb: Readback) -> Readback:
        rb.waited_s = round(time.monotonic() - t0, 3)
        rb.reads = reads
        return rb

    if kind == "text" and (ctx.secure or ctx.mail_body or leaves_field(text) or is_secure(ctx.target)):
        # Nothing to read: a password field is never read, Mail's body is read
        # by the client, and text with Return or Tab may have been sent.
        return done(
            judge_text(
                line,
                text,
                None,
                secure=ctx.secure or is_secure(ctx.target),
                mail_body=ctx.mail_body,
                client_checked=ctx.client_checked,
            )
        )
    delay = FIRST_READ_S
    while True:
        if not await _pause(ctx, delay, until):
            return done(Readback(UNREAD, kind, note="stopped"))
        if kind == "change" and _moved(ctx) and ctx.fresh_frame() and not _toggle(ctx) and not _label_toggle(ctx):
            return done(Readback(OK, "change"))
        started = time.monotonic()
        after = await _read(ctx, until)
        reads += 1
        if ctx.stopping():
            return done(Readback(UNREAD, kind, note="stopped"))
        last = _judge(kind, line, text, ctx, after)
        # A quick reader can still catch a redraw in the last 50 ms.
        # Reserve two read times for the final probe, bounded for jitter.
        now = time.monotonic()
        reserve = min(FIRST_READ_S, max(0.01, 2 * (now - started)))
        next_in = (until - reserve) - now
        if last.status == OK or next_in <= 0:
            return done(last)
        # A client with no reader has nothing to retry. An empty table,
        # missing value or pre-action frame can still become readable.
        if after is None and ctx.before is None and not ctx.retry_missing:
            return done(last)
        delay = min(delay * 1.5, 2 * POLL_S, next_in)
