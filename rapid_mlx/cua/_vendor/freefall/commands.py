"""Line-command grammar, incremental parser and validation.

One command per line; a line is executed as soon as its newline arrives.

    move X Y            click X Y [left|right|middle] [xN]     double X Y
    drag X1 Y1 X2 Y2    scroll X Y DX DY                        type "text"
    press KEY[+KEY]     hold KEY | release KEY                  wait MS
    hold mouse [left|right|middle] | release mouse
    inspect X Y W H     say "short spoken reply"                done "summary"
    task add "..." | task activate ID | task done ID | note "..."
    point "Click the Apply button"   (hand one mouse step to the pointer lane)
    open "Safari" | open "Downloads"  (open or bring forward an app, or open a
                                       folder; the client resolves the name)
    copy X Y W H        (copy that part of the screenshot to the clipboard as
                         an image; the brain crops the frame, the client only
                         puts the picture on the clipboard)
    press #N | click #N  type #N "text"  focus #N   (act on element N of the
                                                     accessibility table)
    point X Y ["label"] | point #N ["label"]        (Guide: show, never act)
    circle X Y R    arrow X1 Y1 X2 Y2    highlight X Y W H    clear
    box, ellipse, line, stroke, step, label, card, text, pen, marker, erase,
    answer                                          (drawings and the answer
                                                     card on the overlay, see
                                                     draw.py; an `ink ` prefix
                                                     is accepted)

Coordinates are screenshot pixels. Element lines are valid only when the
parser has the element table the model was shown (`elements=`); the id must
be in it. They carry no coordinates: the client acts on the element itself. The parser is lenient with what models
actually write: bullets, numbering, backticks, code fences, commas between
numbers, `click(10, 20)` and smart quotes are accepted. Prose lines that do
not start with a verb are ignored (kept in `LineParser.prose`). A reasoning
model's inline thinking (`<think>` to `</think>`) is skipped whole: the lines
written inside it never run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Union

from . import draw
from .act.keys import MODIFIERS, normalize_key, parse_combo
from .open_links import link_error
from .typed_text import remember as remember_typed

# Every drawing verb (draw.py); the `ink ` prefix takes any of them.
INK_VERBS = draw.DRAW_VERBS
VERBS = {
    "move",
    "click",
    "double",
    "drag",
    "scroll",
    "type",
    "press",
    "hold",
    "release",
    "wait",
    "wait_for",
    "wait_gone",
    "inspect",
    "say",
    "done",
    "task",
    "note",
    "point",
    "focus",
    "menu",
    "open",
    "ink",
    "copy",
} | INK_VERBS
VERB_ALIASES = {
    "doubleclick": "double",
    "double_click": "double",
    "dblclick": "double",
    "rightclick": "click",
    "right_click": "click",
    "mouse_move": "move",
    "hover": "move",
    "key": "press",
    "hotkey": "press",
    "keypress": "press",
    "sleep": "wait",
    "finish": "done",
    "write": "type",
} | draw.DRAW_ALIASES
# Commands that change the outside world (used by safety and timing).
# Element commands (internal verbs; the wire line is `press #N`, `type #N "..."`,
# `focus #N`). They act on an accessibility element by its id in the table.
ELEMENT_VERBS = {"el_press", "el_type", "el_focus"}
# `press "Name"` (named_press.py): a control by name, resolved by the brain on
# the table it has when the line runs, then sent as `el_press`. Only the
# planner's parser reads it (`named=True`); it never reaches a client.
NAMED_VERB = "el_named"
MUTATING = {
    "click",
    "double",
    "drag",
    "type",
    "press",
    "hold",
    "scroll",
    "open",
    "menu",
    "copy",
    NAMED_VERB,
} | ELEMENT_VERBS
POINTER = {"move", "click", "double", "drag", "scroll", "inspect"}
# Mouse drawing in one turn, enforced by the brain where lines run (not only
# said in the prompt): at most this many strokes (a `drag` line, or a `hold
# mouse` ... `release mouse` path), and at most this many `move` points while
# the button is held. Past either, the rest of the turn is skipped (a release
# that lets go of a held button still runs) and the model goes on next turn.
MAX_STROKES_PER_TURN = 6
MAX_STROKE_POINTS = 40
# Rectangles of the screenshot: X Y W H.
RECT_VERBS = {"inspect", "highlight", "copy"}
# Guide mode shows, it never acts: `point X Y` (point_at), `point #N`
# (el_point), drawings and the answer card only draw on the client's overlay.
SHOW_VERBS = {"point_at", "el_point"} | draw.ALL_DRAW_VERBS
# Element-id lines the client resolves in its table (acting or not).
ELEMENT_REF_VERBS = ELEMENT_VERBS | {"el_point"} | draw.ELEMENT_DRAW_VERBS
# Lines with screenshot coordinates (grid conversion, stale checks).
COORD_VERBS = POINTER | {"point_at", "circle", "arrow", "highlight", "copy"}
# Everything Guide mode lets through. Anything else (including `open`) is
# refused in code (brain and client), so a verb added later is refused until
# it is listed here.
GUIDE_VERBS = {"say", "done", "note", "task", "wait", "wait_for", "wait_gone", "inspect"} | SHOW_VERBS
STRING_VERBS = {"type", "say", "done", "note", "point", "open", "menu"}
MAX_WAIT_MS = 10_000
MAX_SEMANTIC_WAIT_MS = 5_000
MAX_WAIT_TEXT_CHARS = 120
MIN_COPY_PX = 8  # copy X Y W H: smaller than this is a slip, not a picture
MAX_TYPE_CHARS = 2_000
# How many lines one act call may carry. Every caller that hands lines to the
# brain goes through SessionBrain.raw, so the cap lives here and each caller
# reads the same number instead of carrying its own.
MAX_ACT_LINES = 12
MAX_POINT_CHARS = 200
MAX_OPEN_CHARS = 200
MAX_LABEL_CHARS = 120
MAX_ELEMENT_ID = 100_000
_ELEMENT = re.compile(r"#(\d{1,6})\b(.*)$", re.S)
# The second word of `double click`, `double-click`, `right click`.
_TWO_WORD_CLICK = re.compile(r"^[\s-]*click\b(.*)$", re.I | re.S)


def quote(text: str) -> str:
    """Double-quoted, with the escapes `_unquote` (and the Swift parser) read."""
    s = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")
    return f'"{s}"'


NAME_KEYS = ("title", "label", "placeholder", "help", "id")


def element_name(el: dict) -> str:
    """The element's visible name: title, label, placeholder, help (tooltip),
    then id."""
    for k in NAME_KEYS:
        v = el.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def element_role(el: dict) -> str:
    """AXButton -> button, AXTextField -> textfield."""
    r = str(el.get("role") or "")
    return (r[2:] if r.startswith("AX") else r).lower() or "element"


def element_describe(el: dict) -> str:
    """`button "Send"`; an unnamed element by its nearest named ancestor
    (`button in "Message actions"`). Untrusted app text, name capped at 80."""
    name = element_name(el)
    if name:
        return f"{element_role(el)} {quote(name[:80])}"
    ancestor = el.get("ancestor")
    if isinstance(ancestor, str) and ancestor.strip():
        return f"{element_role(el)} in {quote(ancestor.strip()[:80])}"
    return element_role(el)


def element_names(el: dict) -> list[str]:
    """Every name the element goes by, for the safety gate's name floor: all
    of title, label, placeholder, help and id (an icon button titled "🗑"
    may have id "delete-button"), and the nearest named ancestor when the
    element has no name of its own."""
    out = [v.strip() for k in NAME_KEYS if isinstance(v := el.get(k), str) and v.strip()]
    if not out and isinstance(a := el.get("ancestor"), str) and a.strip():
        out.append(a.strip())
    return out


def element_dialog(el: dict) -> str:
    """The title and text of the dialog, sheet or alert the element
    sits in (`Delete "Report 12"? This cannot be undone.`), or ""."""
    d = el.get("dialog")
    return d.strip() if isinstance(d, str) else ""


def command_element(cmd: "Command") -> dict | None:
    return cmd.args.get("element") if cmd.verb in ELEMENT_REF_VERBS else None


def element_text(cmd: "Command") -> str:
    """What an element id stands for: `button "Send"` (name capped at 80
    characters), or "" for other commands. Role and name come from the
    target app, so callers treat this as untrusted app text."""
    el = command_element(cmd)
    return element_describe(el) if el else ""


def describe_command(cmd: "Command") -> str:
    """The line plus what an element id stands for, for the confirmation pill
    and logs: `press #12 (button "Send")`."""
    what = element_text(cmd)
    return f"{cmd.raw} ({what})" if what else cmd.raw


@dataclass
class Command:
    verb: str
    args: dict[str, Any]
    raw: str
    index: int = 0
    # The line as the model wrote it, when `raw` was rewritten (coordinates
    # converted from the model's grid). Shown back to that model.
    source: str | None = None
    # A trailing `# ...` or `// ...` comment cut from the line (_drop_comment).
    # Never sent to the client; the gate's risk question shows it after `raw`.
    comment: str | None = None

    def summary(self) -> str:
        return self.raw

    @property
    def as_written(self) -> str:
        return self.source or self.raw


@dataclass
class Rejected:
    raw: str
    reason: str
    index: int = 0


Parsed = Union[Command, Rejected]

_PREFIX = re.compile(r"^\s*(?:[-*•>]+\s*|\d+[.)]\s+|`+)?")
_NUM = r"-?\d+(?:\.\d+)?"
_SMART = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'"})


def _unquote(text: str) -> str:
    s = text.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        s = s[1:-1]
        out, i = [], 0
        while i < len(s):
            ch = s[i]
            if ch == "\\" and i + 1 < len(s):
                nxt = s[i + 1]
                out.append({"n": "\n", "t": "\t", '"': '"', "'": "'", "\\": "\\"}.get(nxt, "\\" + nxt))
                i += 2
                continue
            out.append(ch)
            i += 1
        return "".join(out)
    return s


def _quote_end(s: str) -> int:
    """Index of the quote that closes the one `s` opens with, or -1 (no
    opening quote, or it never closes)."""
    if not s or s[0] not in "\"'":
        return -1
    i = 1
    while i < len(s):
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == s[0]:
            return i
        i += 1
    return -1


def _unterminated_quote(text: str) -> bool:
    """True when `text` opens a quote that never closes (a cut-off line)."""
    s = text.strip()
    return bool(s) and s[0] in "\"'" and _quote_end(s) < 0


def _after_quote(rest: str) -> str:
    """What follows the closing quote of a line's quoted text, stripped: in
    `type "notion.com" press return` that is `press return`. "" when the text
    is quoted to the end of the line, or not quoted at all."""
    s = rest.strip()
    end = _quote_end(s)
    return s[end + 1 :].strip() if end > 0 else ""


def _quoted_then_prose(text: str) -> str | None:
    """The quoted part of `text` when a closed quote is followed by more words and
    the text does not end with that quote: `say "Done." - no, the task is set` is
    the planner's own reasoning after the say, which the user must not hear. None
    otherwise (the whole text then reads as before)."""
    s = text.strip()
    if len(s) < 2 or s[0] not in "\"'" or s[-1] == s[0]:
        return None
    i = 1
    while i < len(s):
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == s[0]:
            return s[: i + 1] if s[i + 1 :].strip() else None
        i += 1
    return None


def _clean(line: str) -> str:
    s = line.translate(_SMART).strip()
    s = _PREFIX.sub("", s, count=1)
    s = s.rstrip("`").strip()
    # click(10, 20) / click 10,20 -> click 10 20
    s = re.sub(r"^([A-Za-z_]+)\((.*)\)\s*;?$", r"\1 \2", s)
    return s


# Options copied with the prompt's brackets: `click X Y [left] [x2]`, `hold
# mouse [left]` (public #3630, #2397). Only on a point, #N or mouse line, so a
# quoted label (`click "Align [left]"`) is never read as options.
_OPTION_HEAD = re.compile(
    rf"(?:((?:right_?)?click)\s+(?:{_NUM}[\s,]+{_NUM}|#\d+)|(?:hold|release)\s+mouse)(?![\w.])", re.I
)
_BRACKETED_OPTION = re.compile(r"\[\s*(left|right|middle|x[1-3])\s*\]", re.I)


def _unbracket_options(s: str) -> str:
    """`click 10 20 [left]` -> `click 10 20 left`: the brackets go only when
    every option after the point is one button and one count at most (one
    button for a mouse line, `right` for a right click), so conflicting
    (`[left][right]`, `left [right]`), repeated or leftover options are
    refused as written. Unbracketed lines are unchanged."""
    m = _OPTION_HEAD.match(s)
    tail = s[m.end() :] if m else ""
    if not ("[" in tail or "]" in tail) or '"' in tail or "'" in tail:
        return s
    tail = _BRACKETED_OPTION.sub(r" \1 ", tail)
    if "[" in tail or "]" in tail:
        return s
    options = [t.lower() for t in re.split(r"[\s,]+", tail) if t]
    buttons = [t for t in options if t in {"left", "right", "middle"}]
    counts = [t for t in options if re.fullmatch(r"x[1-3]", t)]
    click = m.group(1)
    ok = (
        len(buttons) <= 1
        and len(counts) <= (1 if click else 0)
        and len(buttons) + len(counts) == len(options)
        and (click is None or click.lower() == "click" or buttons in ([], ["right"]))
    )
    return " ".join((s[: m.end()] + tail).split()) if ok else s


def _strip_notes(text: str) -> str:
    """Remove balanced [bracket] and (parenthesis) notes, respecting nested
    brackets and quotes (an element name may itself contain parentheses)."""
    out: list[str] = []
    stack: list[str] = []
    quote: str | None = None
    escaped = False
    for ch in text:
        if quote is not None:
            if not stack:
                out.append(ch)
            if quote == '"' and escaped:
                escaped = False
            elif quote == '"' and ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if stack:
            if ch in "\"'":
                quote = ch
            elif ch in "([":
                stack.append(ch)
            elif ch == ")" and stack[-1] == "(":
                stack.pop()
            elif ch == "]" and stack[-1] == "[":
                stack.pop()
            continue
        if ch in "\"'":
            quote = ch
            out.append(ch)
        elif ch in "([":
            stack.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def _trailing_command(tokens: list[str]) -> bool:
    """True when tokens after a verb's own arguments include another command
    word ("scroll 10 20 0 -5 click 30 40"), so the line is rejected instead of
    silently dropping the tail. Balanced bracket/parenthesis notes the brain
    appends ("[release where pressed]", "(button \"Delete selected\")") are
    not commands and keep parsing.
    """
    if not tokens:
        return False
    text = _strip_notes(" ".join(tokens))
    for word in text.split():
        m = re.match(r"([A-Za-z_]+)\b", word)
        if m is None:
            continue
        leading = m.group(1).lower()
        if VERB_ALIASES.get(leading, leading) in VERBS:
            return True
    return False


def _nums(tokens: list[str], n: int) -> list[int] | None:
    if len(tokens) < n:
        return None
    out = []
    for t in tokens[:n]:
        if not re.fullmatch(_NUM, t):
            return None
        value = float(t)
        if not -(2**31) <= value <= 2**31 - 1:
            return None
        out.append(round(value))
    return out


def _label(tail: str) -> str | None:
    """An optional quoted label after a point: "" when absent, None when the
    tail is not one short quoted string."""
    tail = tail.strip()
    if tail.startswith(":"):
        tail = tail[1:].strip()
    if not tail:
        return ""
    if not (len(tail) >= 2 and tail[0] in "\"'" and tail[-1] == tail[0]):
        return None
    text = " ".join(_unquote(tail).split())
    if len(text) > MAX_LABEL_CHARS or not text.isprintable():
        return None
    return text


# What the planner's history says after an element line: ` on button "Send"`,
# ` on textfield in "list view"` or ` on statictext`, then maybe its status
# (` (ok)`). A planner that copies its history writes it back.
_ECHO_STATUS = re.compile(r"\s*\([^()\r\n]{1,300}\)$")
_ECHO = re.compile(r'on [a-z][a-z ]{0,40}?(?: (?:in )?"(?:[^"\\]|\\.)*")?')
_QUOTED = re.compile(r"""(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')""", re.S)
_TYPE_ECHO = re.compile(r"""("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')\s+(on .*)""", re.S)


def _echoed(tail: str, el: dict, named: bool = False) -> bool | None:
    """Whether what follows an element line is the history's words for that
    very element: True (role and name are `el`'s), False (they name another
    one), None (not the history's words at all). `named`: a quoted name alone
    (`press #19 "Play"`) counts too, and must be the element's whole name (or
    the 80 characters the history shows of it)."""
    if named and _QUOTED.fullmatch(tail):
        name = element_name(el).translate(_SMART)
        return bool(name) and _unquote(tail) in (name, name[:80])
    mine = f"on {element_describe(el)}".translate(_SMART)
    bare = _ECHO_STATUS.sub("", tail)
    if mine in (tail, bare):
        return True
    return False if _ECHO.fullmatch(bare) else None


def _element_line(verb: str, verb_raw: str, verb_word: str, rest: str, raw: str, index: int, elements) -> Parsed | None:
    """`press #N`, `click #N`, `type #N "text"`, `focus #N`, `point #N "label"`."""

    def bad(reason: str) -> Rejected:
        return Rejected(raw=raw, reason=reason, index=index)

    m = _ELEMENT.match(rest)
    if not m:
        return None if verb_word[0].isupper() else bad(f"{verb} needs #N (an element id from the table)")
    n, tail = int(m.group(1)), m.group(2).strip()
    if not 1 <= n <= MAX_ELEMENT_ID:
        return bad(f"no element #{n} in the table")
    text = None
    label = None
    echoed = False
    el = elements.get(n) if elements is not None else None
    if isinstance(el, dict) and verb != "point" and verb_raw not in {"rightclick", "right_click"}:
        # The history's own words after the line say nothing new when they
        # name #N, and are dropped. When they name another element, #N is not
        # the one meant: never pressed.
        m = _TYPE_ECHO.fullmatch(tail) if verb == "type" else None
        words = m.group(2) if m else tail if verb != "type" else ""
        same = _echoed(words, el, named=verb in {"press", "click"}) if words else None
        if same is False:
            said = _ECHO_STATUS.sub("", words).removeprefix("on ")[:100]
            return bad(f"the line says #{n} is {said}, but #{n} is {element_describe(el)} now; nothing was sent")
        if same:
            echoed, tail = True, m.group(1) if m else ""
    if verb == "point":
        label = _label(tail)
        if label is None:
            return bad('point #N takes an optional quoted label: point #N "label"')
        kind = "el_point"
    elif verb in {"press", "click"}:
        if verb_raw in {"rightclick", "right_click"} or tail:
            return bad("press #N takes no options; use coordinates for right or multiple clicks")
        kind = "el_press"
    elif verb == "focus":
        if tail:
            return bad("focus #N takes no options")
        kind = "el_focus"
    else:
        if tail.startswith(":"):
            tail = tail[1:].strip()
        if not (len(tail) >= 2 and tail[0] in "\"'" and tail[-1] == tail[0]):
            return bad('type #N needs quoted text: type #N "text"')
        text = _unquote(tail)
        if not text:
            return bad("type needs text")
        if len(text) > MAX_TYPE_CHARS:
            return bad(f"type text longer than {MAX_TYPE_CHARS} chars")
        kind = "el_type"
    if elements is None:
        return bad("no element table this turn; use coordinates")
    if not isinstance(el, dict):
        return bad(f"no element #{n} in the table")
    if kind not in {"el_focus", "el_point"} and el.get("enabled") is False:
        return bad(f"element #{n} is disabled")
    args: dict[str, Any] = {"el": n, "element": el, "table": getattr(elements, "table", None)}
    if kind == "el_point":
        args["label"] = label or element_name(el)[:MAX_LABEL_CHARS]
        line = f"point #{n}" + (f" {quote(label)}" if label else "")
    elif text is None:
        line = f"{'focus' if kind == 'el_focus' else 'press'} #{n}"
    else:
        args["text"] = text
        remember_typed(text)  # written down only as its length (typed_text.py)
        line = f"type #{n} {quote(text)}"
    return Command(kind, args, line, index, source=raw if raw != line and not echoed else None)


_NAMED_LINE = re.compile(r"(?:([A-Za-z][A-Za-z _-]{0,20}?)\s+)?(\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*')\s*$", re.S)


def _named_line(verb_raw: str, rest: str, raw: str, index: int) -> Parsed | None:
    """`press "Name"`, `press button "Name"`, `click "Name"`: a control by
    name (named_press.py). None when `rest` is not one quoted name with an
    optional role word before it (the line is read as before)."""
    m = _NAMED_LINE.fullmatch(rest.strip())
    if not m:
        return None
    from .named_press import ROLE_WORDS, role_word

    def bad(reason: str) -> Rejected:
        return Rejected(raw=raw, reason=reason, index=index)

    role = None
    if m.group(1):
        role = role_word(m.group(1))
        if role is None:
            return bad(f"unknown role {m.group(1).strip()!r} in a named press; use one of {', '.join(ROLE_WORDS)}")
    if verb_raw in {"rightclick", "right_click"}:
        return bad('a right click needs coordinates or #N; press "Name" presses a control')
    name = " ".join(_unquote(m.group(2)).split())
    if not name:
        return bad('press "Name" needs a name')
    if len(name) > MAX_LABEL_CHARS or not name.isprintable():
        return bad(f'press "Name" takes one control name of 1-{MAX_LABEL_CHARS} printable chars')
    line = "press " + (f"{role} " if role else "") + quote(name)
    return Command(NAMED_VERB, {"name": name, "role": role}, line, index, source=raw if raw != line else None)


def _drop_comment(s: str) -> str:
    """The line without a trailing `# comment` or `// comment`: `wait 2000 #
    wait for load` is `wait 2000`. It is cut here, before parsing, so the line
    the client is sent (`raw`) is the line that ran: a client parses that
    line again and has no comment rule. The cut comment stays on the Command
    (`comment`) for the gate's risk question. A comment is a word outside
    quotes, after the verb and at least one word of its own, that starts
    with `//` or with `#` and no digit (`#N` is an element id). A string
    verb's text must be quoted for this (`type use # here` keeps all of its
    text), and a quote that never closes leaves the line as it is."""
    m = re.match(r"([A-Za-z_]+)\b(.*)$", s)
    if m is None:
        return s
    verb = m.group(1).lower()
    if VERB_ALIASES.get(verb, verb) in STRING_VERBS:
        text = m.group(2).strip()
        text = text[1:].strip() if text.startswith(":") else text
        if not text or text[0] not in "\"'":
            return s
    words = 0
    i = m.end(1)
    gap = True  # the first word may touch the verb: type"hello"
    while i < len(s):
        ch = s[i]
        if ch.isspace():
            gap = True
            i += 1
            continue
        if gap:
            words += 1
            gap = False
            digit = s[i + 1 : i + 2] in tuple("0123456789")
            if words >= 2 and (s.startswith("//", i) or (ch == "#" and not digit)):
                return s[:i].rstrip()
        if ch in "\"'":
            end = _quote_end(s[i:])
            if end < 0:
                return s
            i += end + 1
            continue
        i += 1
    return s


COPY_TOO_SMALL = f"copy needs W and H of at least {MIN_COPY_PX}"


def _copy_too_small(w: int, h: int) -> bool:
    """The client refuses a copy region under MIN_COPY_PX pixels either way."""
    return w < MIN_COPY_PX or h < MIN_COPY_PX


def parse_line(
    line: str,
    *,
    width: int | None = None,
    height: int | None = None,
    index: int = 0,
    elements=None,
    grid: bool = False,
    named: bool = False,
) -> Parsed | None:
    """Parse one line. Returns None for blank lines and prose.

    `elements`: the element table the model was shown this turn (anything
    with `.get(n) -> dict`, optionally `.table` for its id). Without it,
    element lines are rejected so the model falls back to coordinates.
    `grid`: the line is on the 0-1000 grid and goes through grid_to_frame
    next, which checks pixel sizes (copy's minimum) once they are pixels.
    `named`: read `press "Name"` as a named press (the planner's brain
    resolves it); off, such a line reads as before (a bad key).
    """
    s = _clean(line)
    if not s or s.startswith("#") or s.startswith("//"):
        return None
    cut = _drop_comment(s)
    out = _parse_cut(
        _unbracket_options(cut), width=width, height=height, index=index, elements=elements, grid=grid, named=named
    )
    if isinstance(out, Command) and cut != s:
        # The gate reads the comment too: `click 100 200 # the Delete
        # account button` is asked about with its comment, as written.
        out = replace(out, comment=s[len(cut) :].strip())
    return out


def _parse_cut(
    s: str, *, width: int | None, height: int | None, index: int, elements, grid: bool = False, named: bool = False
) -> Parsed | None:
    """parse_line on a cleaned line with its trailing comment already cut."""
    m = re.match(r"([A-Za-z_]+)\b(.*)$", s)
    if not m:
        return None
    verb = m.group(1).lower()
    rest = m.group(2).strip()
    verb_raw = verb
    verb = VERB_ALIASES.get(verb, verb)
    if verb in {"double", "right"} and (two := _TWO_WORD_CLICK.match(rest)):
        # `double click X Y`, `double-click X Y`, `right click X Y`: how models
        # write the clicks the grammar spells `double X Y` and `click X Y
        # right`. They read as prose before, so the double click never ran
        # and nothing said why. The line runs, written back in the grammar's
        # words (`raw`) so the clients read it; `source` keeps the model's.
        tail = two.group(1).strip()
        if tail.startswith("#"):
            return Rejected(
                raw=s,
                reason=f"{verb} click #N is not a command: write {'double X Y' if verb == 'double' else 'click X Y right'}"
                " with the element's @X,Y from the table",
                index=index,
            )
        out = parse_line(
            f"{'double' if verb == 'double' else 'rightclick'} {tail}",
            width=width,
            height=height,
            index=index,
            elements=elements,
            grid=grid,
        )
        if isinstance(out, Command):
            return Command(out.verb, out.args, format_command(out), index, source=s)
        return replace(out, raw=s) if isinstance(out, Rejected) else None
    if verb not in VERBS:
        return None
    # A capitalised prose sentence like "Move the mouse to..." has no numbers;
    # treat verb lines that clearly aren't commands as prose, not errors.
    raw = s

    def bad(reason: str) -> Rejected:
        return Rejected(raw=raw, reason=reason, index=index)

    def in_bounds(x: int, y: int) -> bool:
        if width is None or height is None:
            return x >= 0 and y >= 0
        return 0 <= x < width and 0 <= y < height

    verb_word = m.group(1)
    if verb == "ink":
        sub = re.match(r"([A-Za-z_]+)\b(.*)$", rest)
        sub_verb = draw.DRAW_ALIASES.get(sub.group(1).lower(), sub.group(1).lower()) if sub else ""
        if sub_verb not in INK_VERBS:
            return None if verb_word[0].isupper() else bad("ink needs a shape: box, circle, arrow, line, pen, clear...")
        verb, rest = sub_verb, sub.group(2).strip()

    if verb == "double" and rest.startswith("#"):
        # Element lines press once; a double click needs the point.
        return bad("double #N is not a command: write double X Y with the element's @X,Y from the table")

    if verb == "focus" or (verb in {"press", "click", "type", "point"} and rest.startswith("#")):
        return _element_line(verb, verb_raw, m.group(1), rest, raw, index, elements)

    named_verb = verb_raw in {"press", "click", "rightclick", "right_click"}
    if named and named_verb and (p := _named_line(verb_raw, rest, raw, index)) is not None:
        return p

    if verb == "point" and re.match(_NUM, rest):
        # Guide mode: show a place (the pointer overlay flies there with a label).
        pm = re.match(rf"({_NUM})[\s,]+({_NUM})(.*)$", rest, re.S)
        xy = _nums([pm.group(1), pm.group(2)], 2) if pm else None
        if xy is None:
            return bad('point needs X Y: point X Y "label"')
        if not in_bounds(*xy):
            return bad(f"point {xy[0]},{xy[1]} outside screenshot")
        label = _label(pm.group(3))
        if label is None:
            return bad('point X Y takes an optional quoted label: point X Y "label"')
        return Command("point_at", {"x": xy[0], "y": xy[1], "label": label}, raw, index)

    if verb in INK_VERBS:
        return draw.parse(verb, verb_word, rest, raw, index, in_bounds, (width, height), elements, Command)

    if verb in STRING_VERBS:
        quoted = len(rest) >= 2 and rest[0] in "\"'" and rest[-1] == rest[0]
        if not quoted and m.group(1)[0].isupper():
            return None  # "Type the query into..." is prose, not a command
        if rest.startswith(":"):
            rest = rest[1:].strip()
        if verb == "say" and (q := _quoted_then_prose(rest)) is not None:
            # Keep a second command for the rejection below. A separated
            # aside can end in ordinary words like "Done.".
            aside = rest[len(q) :].strip()
            if aside.startswith(("- ", "| ")) or not _trailing_command(aside.split()):
                rest = q
        if _unterminated_quote(rest):
            return bad("unterminated quoted string")
        if not quoted and (tail := _after_quote(rest)):
            # A second command after the quoted text (`type "notion.com" press
            # return`) used to be typed as part of the text, quotes and all,
            # and the Return never ran. `type` and `open` take nothing after
            # their text; the others only refuse a command word there.
            if verb in {"type", "open", "menu"} or _trailing_command(tail.split()):
                return bad(f"{verb} takes one quoted text and nothing after it: send one command per line")
        text = _unquote(rest)
        if verb in {"type"} and not text:
            return bad("type needs text")
        if verb == "type" and len(text) > MAX_TYPE_CHARS:
            return bad(f"type text longer than {MAX_TYPE_CHARS} chars")
        if verb == "point" and not (text.strip() and len(text) <= MAX_POINT_CHARS and text.isprintable()):
            return bad(f"point needs one short instruction (1-{MAX_POINT_CHARS} printable chars)")
        if verb == "menu":
            parts = text.split(">")
            if not (
                quoted
                and text.isprintable()
                and len(text) <= 200
                and 2 <= len(parts) <= 3
                and all(p.strip() for p in parts)
            ):
                return bad("menu needs a quoted path of 2 or 3 titles (up to 200 printable chars)")
        if verb == "open":
            if not (text.strip() and len(text) <= MAX_OPEN_CHARS and text.isprintable()):
                return bad(f"open needs an app, folder or link (1-{MAX_OPEN_CHARS} printable chars)")
            if error := link_error(text):
                return bad(error)
        if verb == "type":
            remember_typed(text)  # written down only as its length (typed_text.py)
        return Command(verb, {"text": text}, raw, index)

    tokens = [t for t in re.split(r"[\s,]+", rest) if t]

    if verb in {"move", "double"}:
        xy = _nums(tokens, 2)
        if xy is None:
            return bad(f"{verb} needs X Y") if tokens and re.match(_NUM, tokens[0]) else None
        if not in_bounds(*xy):
            return bad(f"point {xy[0]},{xy[1]} outside screenshot")
        if _trailing_command(tokens[2:]):
            return bad(f"{verb} takes X Y and nothing after it: send one command per line")
        return Command(verb, {"x": xy[0], "y": xy[1]}, raw, index)

    if verb == "click":
        xy = _nums(tokens, 2)
        if xy is None:
            return bad("click needs X Y") if tokens and re.match(_NUM, tokens[0]) else None
        if not in_bounds(*xy):
            return bad(f"point {xy[0]},{xy[1]} outside screenshot")
        button = "right" if verb_raw in {"rightclick", "right_click"} else "left"
        count = 1
        for t in tokens[2:]:
            tl = t.lower()
            if tl in {"left", "right", "middle"}:
                button = tl
            elif re.fullmatch(r"x[1-3]", tl):
                count = int(tl[1:])
            else:
                return bad(f"unknown click option {t!r}")
        if not 1 <= count <= 3:
            return bad("click count must be 1-3")
        return Command("click", {"x": xy[0], "y": xy[1], "button": button, "count": count}, raw, index)

    if verb == "drag":
        v = _nums(tokens, 4)
        if v is None:
            return bad("drag needs X1 Y1 X2 Y2")
        if not (in_bounds(v[0], v[1]) and in_bounds(v[2], v[3])):
            return bad("drag point outside screenshot")
        if _trailing_command(tokens[4:]):
            return bad("drag takes X1 Y1 X2 Y2 and nothing after it: send one command per line")
        return Command("drag", {"x1": v[0], "y1": v[1], "x2": v[2], "y2": v[3]}, raw, index)

    if verb == "scroll":
        v = _nums(tokens, 4)
        if v is None:
            return bad("scroll needs X Y DX DY")
        if not in_bounds(v[0], v[1]):
            return bad("scroll point outside screenshot")
        if _trailing_command(tokens[4:]):
            return bad("scroll takes X Y DX DY and nothing after it: send one command per line")
        return Command("scroll", {"x": v[0], "y": v[1], "dx": v[2], "dy": v[3]}, raw, index)

    if verb == "inspect":
        v = _nums(tokens, 4)
        if v is None:
            return bad("inspect needs X Y W H")
        if v[2] <= 0 or v[3] <= 0:
            return bad("inspect needs positive W H")
        if _trailing_command(tokens[4:]):
            return bad("inspect takes X Y W H and nothing after it: send one command per line")
        return Command("inspect", {"x": v[0], "y": v[1], "w": v[2], "h": v[3]}, raw, index)

    if verb == "copy":
        v = _nums(tokens, 4)
        if v is None:
            return bad("copy needs X Y W H")
        # On the grid the minimum is in pixels: grid_to_frame checks it (public #3571).
        if not grid and _copy_too_small(v[2], v[3]):
            return bad(COPY_TOO_SMALL)
        if not in_bounds(v[0], v[1]):
            return bad("copy region starts outside screenshot")
        if _trailing_command(tokens[4:]):
            return bad("copy takes X Y W H and nothing after it: send one command per line")
        return Command("copy", {"x": v[0], "y": v[1], "w": v[2], "h": v[3]}, raw, index)

    if verb == "press":
        if not tokens:
            return bad("press needs KEY[+KEY]")
        if _trailing_command(tokens[1:]):
            return bad("press takes one combo and nothing after it: send one command per line")
        combo = parse_combo(rest.replace(" ", "")) if "+" in rest else parse_combo(tokens[0])
        if combo is None:
            return bad(f"unknown key in {rest!r}")
        return Command("press", {"keys": combo}, raw, index)

    if verb in {"hold", "release"}:
        if not tokens:
            return bad(f"{verb} needs KEY")
        if tokens[0].lower() == "mouse":
            # hold mouse [left|right|middle] / release mouse: press or release a
            # button at the current pointer (pair with move for drags).
            button = tokens[1].lower() if len(tokens) > 1 else "left"
            if button not in {"left", "right", "middle"}:
                return bad(f"unknown mouse button {tokens[1]!r}")
            if _trailing_command(tokens[2:]):
                return bad(f"{verb} mouse takes a button and nothing after it: send one command per line")
            return Command(verb, {"key": "mouse", "button": button, "modifier": False}, raw, index)
        key = normalize_key(tokens[0])
        if key is None:
            if verb == "release" and tokens[0].lower() == "all":
                if _trailing_command(tokens[1:]):
                    return bad("release all takes nothing after it: send one command per line")
                return Command("release", {"key": "all"}, raw, index)
            return bad(f"unknown key {tokens[0]!r}")
        if _trailing_command(tokens[1:]):
            return bad(f"{verb} takes one key and nothing after it: send one command per line")
        return Command(verb, {"key": key, "modifier": key in MODIFIERS}, raw, index)

    if verb == "wait":
        v = _nums(tokens, 1)
        if v is None:
            return bad("wait needs MS")
        if not 0 <= v[0] <= MAX_WAIT_MS:
            return bad(f"wait must be 0-{MAX_WAIT_MS} ms")
        if _trailing_command(tokens[1:]):
            return bad("wait takes MS and nothing after it: send one command per line")
        return Command("wait", {"ms": v[0]}, raw, index)

    if verb in {"wait_for", "wait_gone"}:
        if not rest or rest[0] not in "\"'":
            return None if verb_word[0].isupper() else bad(f'{verb} needs quoted text: {verb} "text" [MS]')
        if _unterminated_quote(rest):
            return bad("unterminated quoted string")
        end = _quote_end(rest)
        quoted_part = rest[: end + 1]
        text = _unquote(quoted_part).strip()
        if not text or len(text) > MAX_WAIT_TEXT_CHARS or not text.isprintable():
            return bad(f"{verb} needs 1-{MAX_WAIT_TEXT_CHARS} printable chars")
        tail = rest[end + 1 :].strip()
        ms = MAX_SEMANTIC_WAIT_MS
        if tail:
            tail_tokens = [t for t in re.split(r"[\s,]+", tail) if t]
            if _trailing_command(tail_tokens):
                return bad(f'{verb} takes "text" [MS] and nothing after it: send one command per line')
            v = _nums(tail_tokens, 1)
            if v is None or len(tail_tokens) != 1:
                return bad(f"{verb} takes quoted text and optional MS (0-{MAX_SEMANTIC_WAIT_MS})")
            if not 0 <= v[0] <= MAX_SEMANTIC_WAIT_MS:
                return bad(f"{verb} timeout must be 0-{MAX_SEMANTIC_WAIT_MS} ms")
            ms = v[0]
        return Command(verb, {"text": text, "ms": ms}, raw, index)

    if verb == "task":
        sub, _, tail = rest.partition(" ")
        sub = sub.lower()
        if sub == "add":
            if _unterminated_quote(tail):
                return bad("unterminated quoted string")
            text = _unquote(tail)
            if not text:
                return bad("task add needs text")
            return Command("task", {"op": "add", "text": text}, raw, index)
        if sub in {"activate", "done"}:
            tid = tail.strip().strip('"')
            if not re.fullmatch(r"[0-9]{1,18}", tid):
                return bad(f"task {sub} needs a numeric ID")
            return Command("task", {"op": sub, "id": int(tid)}, raw, index)
        return bad("task needs add|activate|done")

    return None


# --------------------------------------------------------------- coordinates
# How a model writes X and Y. "pixels": screenshot pixels (the grammar's
# native space). "norm1000": a 0-1000 grid over the screenshot, x then y,
# used by Gemini and Qwen3-VL. Lines in "norm1000" are
# validated on the grid, then converted to the frame's pixels (the whole
# display or the app crop, whichever the frame is) and rewritten, so the
# safety gate, the logs and the client only ever see pixels.
PIXELS, NORM1000 = "pixels", "norm1000"
COORDINATE_SPACES = (PIXELS, NORM1000)
GRID = 1000


def grid_to_px(value: int, size: int) -> int:
    """0-1000 grid -> [0, size - 1] pixels (same rule as Gemini computer use)."""
    v = max(0, min(GRID - 1, value))
    return max(0, min(size - 1, int(v / GRID * size)))


def grid_len_to_px(value: int, size: int) -> int:
    """A width or height on the grid -> pixels, at least 1."""
    return max(1, round(max(0, min(GRID, value)) / GRID * size))


def format_command(cmd: Command) -> str:
    """Canonical line for a pointer command (used after a coordinate change)."""
    if cmd.verb in draw.ALL_DRAW_VERBS:
        return draw.format_line(cmd)
    a = cmd.args
    if cmd.verb in {"move", "double"}:
        return f"{cmd.verb} {a['x']} {a['y']}"
    if cmd.verb == "click":
        tail = f" {a['button']}" + (f" x{a['count']}" if a["count"] > 1 else "")
        return f"click {a['x']} {a['y']}{tail}"
    if cmd.verb == "drag":
        return f"drag {a['x1']} {a['y1']} {a['x2']} {a['y2']}"
    if cmd.verb == "scroll":
        return f"scroll {a['x']} {a['y']} {a['dx']} {a['dy']}"
    if cmd.verb in RECT_VERBS:
        return f"{cmd.verb} {a['x']} {a['y']} {a['w']} {a['h']}"
    if cmd.verb == "point_at":
        return f"point {a['x']} {a['y']}" + (f" {quote(a['label'])}" if a.get("label") else "")
    if cmd.verb == "circle":
        return f"circle {a['x']} {a['y']} {a['r']}"
    if cmd.verb == "arrow":
        return f"arrow {a['x1']} {a['y1']} {a['x2']} {a['y2']}"
    return cmd.raw


def grid_to_frame(cmd: Command, width: int, height: int) -> Parsed:
    """Convert a command written on the 0-1000 grid to frame pixels.

    Points, inspect and highlight sizes are scaled; a circle's radius is
    scaled by the mean of the frame's width and height (the grid stretches
    the two axes differently). Scroll amounts (DX DY) stay as they are, since
    the grammar defines them as an amount to scroll, not a place.
    """
    if cmd.verb in draw.ALL_DRAW_VERBS:
        return draw.to_frame(cmd, width, height)
    if cmd.verb not in COORD_VERBS:
        return cmd
    a = dict(cmd.args)
    for kx, ky in (("x", "y"), ("x1", "y1"), ("x2", "y2")):
        if kx in a:
            a[kx], a[ky] = grid_to_px(a[kx], width), grid_to_px(a[ky], height)
    if cmd.verb in RECT_VERBS:
        a["w"], a["h"] = grid_len_to_px(a["w"], width), grid_len_to_px(a["h"], height)
        if cmd.verb == "copy" and _copy_too_small(a["w"], a["h"]):
            # The same region passes or fails on the grid as in pixels.
            return Rejected(cmd.as_written, COPY_TOO_SMALL, cmd.index)
    if cmd.verb == "circle":
        a["r"] = grid_len_to_px(a["r"], round((width + height) / 2))
    out = Command(cmd.verb, a, cmd.raw, cmd.index, source=cmd.raw, comment=cmd.comment)
    out.raw = format_command(out)
    return out


# A reasoning model's thinking, when the reply text carries it between
# THINK_OPEN and THINK_CLOSE instead of a separate reasoning field: a model
# that writes both tags itself (Qwen3 in thinking mode) on a server that does
# not split the thinking out (vLLM started without a reasoning parser, LM
# Studio when reasoning is not separated), or a host that returns the whole
# output. There the model talks to itself: it drafts lines for later turns,
# writes lines it then decides against, and writes done before anything is
# done. None of that is its reply.
# Not covered: a chat template that puts THINK_OPEN in the prompt (DeepSeek
# R1, QwQ-32B). Such a reply starts inside the thinking and carries only
# THINK_CLOSE; its lines have run by the time that tag arrives, so it is read
# as before.
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
THINK_UNCLOSED = (
    "the reply ended inside this thinking block, so nothing after it ran. Keep the thinking short, "
    f"close it with {THINK_CLOSE}, then write the command lines"
)


@dataclass
class LineParser:
    """Feed streamed text; get complete, validated commands back immediately.

    `width`/`height` are the frame's pixel size. With `space="norm1000"` the
    model's numbers are read on a 0-1000 grid and converted to that size.
    """

    width: int | None = None
    height: int | None = None
    buffer: str = ""
    count: int = 0
    in_fence: bool = False
    thinking: bool = field(default=False, init=False)  # inside a thinking block (THINK_OPEN): not the reply
    prose: list[str] = field(default_factory=list)
    space: str = PIXELS
    elements: Any = None  # the element table shown to the model this turn
    named: bool = False  # read press "Name" as a named press (the planner's brain only)

    def __post_init__(self) -> None:
        if self.space not in COORDINATE_SPACES:
            raise ValueError(f"unknown coordinate space {self.space!r}; use one of {COORDINATE_SPACES}")
        if self.space == NORM1000 and not (self.width and self.height and self.width > 0 and self.height > 0):
            # Without the frame size, grid points cannot be converted and
            # would reach the client as if they were pixels.
            raise ValueError(f"{NORM1000} needs the frame width and height, got {self.width}x{self.height}")

    def feed(self, chunk: str) -> list[Parsed]:
        self.buffer += chunk
        out: list[Parsed] = []
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            out.extend(self._line(line))
        return out

    def flush(self) -> list[Parsed]:
        line, self.buffer = self.buffer, ""
        out = self._line(line) if line.strip() else []
        if self.thinking:
            # The reply ended inside its thinking (cut off at the output
            # limit, or never closed). Nothing of the block ran; the model is
            # told why, like for any other line it cannot use.
            self.thinking = False
            out.append(Rejected(raw=THINK_OPEN, reason=THINK_UNCLOSED, index=self.count))
            self.count += 1
        return out

    def _line(self, line: str) -> list[Parsed]:
        while self.thinking or line.lstrip().startswith(THINK_OPEN):
            # Thinking is skipped whole: not run, not rejected, not prose.
            # Text after the closing tag on the same line is read as a line.
            end = line.find(THINK_CLOSE)
            self.thinking = end < 0
            if self.thinking:
                return []
            line = line[end + len(THINK_CLOSE) :]
        stripped = line.strip()
        if stripped.startswith("```"):
            self.in_fence = not self.in_fence
            rest = stripped.lstrip("`").strip()
            # ```text  -> language tag, ignore; ```click 1 2``` -> command
            if not rest or re.fullmatch(r"[A-Za-z0-9_-]+", rest) and rest.lower() not in VERBS:
                return []
            line = rest
        if self.space == NORM1000:
            # Validate on the grid (0..1000 inclusive), then convert.
            p = parse_line(
                line,
                width=GRID + 1,
                height=GRID + 1,
                index=self.count,
                elements=self.elements,
                grid=True,
                named=self.named,
            )
            if isinstance(p, Command):
                p = grid_to_frame(p, self.width, self.height)
        else:
            p = parse_line(
                line, width=self.width, height=self.height, index=self.count, elements=self.elements, named=self.named
            )
        if p is None:
            if stripped:
                self.prose.append(stripped)
            return []
        self.count += 1
        return [p]


def parse_all(
    text: str, *, width: int | None = None, height: int | None = None, space: str = PIXELS, elements=None
) -> list[Parsed]:
    p = LineParser(width=width, height=height, space=space, elements=elements)
    return p.feed(text) + p.flush()


def coordinate_space(provider, override: str | None = None) -> str:
    """The space a planner writes coordinates in: `override` (config) when it
    names a space, else the provider's own `coordinate_space`, else pixels."""
    if override and override != "auto":
        if override not in COORDINATE_SPACES:
            raise ValueError(f"unknown coordinate space {override!r}; use auto or one of {COORDINATE_SPACES}")
        return override
    space = getattr(provider, "coordinate_space", PIXELS)
    return space if space in COORDINATE_SPACES else PIXELS


def model_space(model: str) -> str:
    """Convention by model id, for adapters that serve many vendors' models."""
    model = model.lower()
    # Qwen3-VL, Qwen3.5 and Holo3 (H Company's Qwen3.5 fine-tune, e.g.
    # holo-3.1) point on a 0-1000 grid. Qwen2.5-VL uses pixels.
    name = model.rsplit("/", 1)[-1]
    if re.match(r"(?:qwen3-vl|qwen3\.5|holo-?3(?:\.\d+)?)(?:$|[:-])", name):
        return NORM1000
    return NORM1000 if "gemini" in model else PIXELS
