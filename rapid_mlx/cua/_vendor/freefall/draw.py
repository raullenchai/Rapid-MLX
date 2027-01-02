"""Draw lines: shapes, ink and the answer card on the client's overlay.

One line per drawing, in the same stream as click and type (docs/draw.md):

    box X Y W H ["label"]        box #N ["label"]          (highlight = box)
    circle X Y R ["label"]       circle #N ["label"]
    ellipse X Y W H ["label"]    ellipse #N ["label"]
    line X1 Y1 X2 Y2             arrow X1 Y1 X2 Y2 ["label"]   arrow #N ["label"]
    stroke X1 Y1 X2 Y2 ...       (a smoothed freehand path, 2-48 points)
    step K X Y ["label"]         step K #N ["label"]       (numbered badge 1-99)
    label X Y "text"             label #N "text"           (a short tag)
    card X Y "text"              card #N "text"            (a glass card, \\n for lines)
    text X Y "text"              (plain text with a halo)
    pen X Y DX DY [DX DY ...]    marker X Y DX DY [...]    (ink drawn at a pace:
                                  pen is a thin line, marker a wide highlighter;
                                  X Y is the start, then relative moves)
    erase @id | erase X Y W H    clear
    answer "markdown"            answer #N "..." | answer X Y "..."   (the written
                                  answer card: headings, lists, code, \\n for lines)

Options after the geometry and text, in any order: `@id` (or `id=name`)
names a drawing so a later line with the same id replaces it and `erase @id`
removes it; `color=red` or `color=#RRGGBB[AA]` (a bare colour name works
too); `keep` (stays until erased or cleared instead of fading after a few
seconds); `icon=star.fill` (an SF Symbol on labels, cards and steps);
`width=N` (1-24 pt, lines and ink); `speed=N|slow|normal|fast` (ink pace in
points per second); `straight` (an arrow without its curve).

Coordinates are screenshot pixels like every other line (or the 0-1000 grid,
converted by `to_frame`). Every point must be inside the screenshot. `#N` is
an element of the turn's accessibility table: the client draws on the
element's frame, read again when it draws, and the drawing follows it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Verbs the model writes. `highlight` stays its own verb (an older client
# draws it); `box` is the same shape.
SHAPES = (
    "box",
    "highlight",
    "circle",
    "ellipse",
    "line",
    "arrow",
    "stroke",
    "step",
    "label",
    "card",
    "text",
    "pen",
    "marker",
    "erase",
    "answer",
)
DRAW_VERBS = set(SHAPES) | {"clear"}
DRAW_ALIASES = {
    "rect": "box",
    "rectangle": "box",
    "oval": "ellipse",
    "polyline": "stroke",
    "highlighter": "marker",
    "badge": "step",
    "eraser": "erase",
    "callout": "card",
}
# Shapes that also take `#N` (an element of the turn's table) instead of a place.
ELEMENT_SHAPES = {"box", "highlight", "circle", "ellipse", "arrow", "step", "label", "card", "answer"}
ELEMENT_DRAW_VERBS = {f"el_{s}" for s in ELEMENT_SHAPES}
ALL_DRAW_VERBS = DRAW_VERBS | ELEMENT_DRAW_VERBS
# What every client has drawn since v1: these, with no option, label or
# element, go to clients without the `draw` capability too.
LEGACY_KEYS = {
    "circle": {"x", "y", "r"},
    "arrow": {"x1", "y1", "x2", "y2"},
    "highlight": {"x", "y", "w", "h"},
    "clear": set(),
}

MAX_LABEL = 120
MAX_TEXT = 120
MAX_CARD = 600
MAX_ANSWER = 4000
MAX_STROKE_POINTS = 48
MAX_INK_MOVES = 64
MAX_STEP = 99
MAX_WIDTH = 24
SPEED_PRESETS = {"slow": 300, "normal": 700, "fast": 1600}
MIN_SPEED, MAX_SPEED = 50, 4000
COLORS = (
    "red",
    "orange",
    "yellow",
    "green",
    "mint",
    "teal",
    "cyan",
    "blue",
    "indigo",
    "purple",
    "pink",
    "brown",
    "gray",
    "white",
    "black",
)
_ID = re.compile(r"[A-Za-z0-9_-]{1,24}")
_HEX = re.compile(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{8})")
_ICON = re.compile(r"[a-z0-9.]{1,48}")
# Icons a drawing may not wear: they would pass a mark off as the system's.
REFUSED_ICONS = ("apple.logo", "applelogo")
# A colour's alpha (#RRGGBBAA) is at least this: no near-invisible marks.
MIN_ALPHA = 0x40
# Text that asks the user for a credential: Freefall never asks on screen
# (a drawing that did could pass for a system prompt). Mirror: DrawParser.asksForSecret.
_ASKS_SECRET = re.compile(
    r"\b(?:enter|type|give|send|share|tell|provide|paste|input|write|re-?enter|confirm|submit|say|read out|"
    r"what(?:'s| is))\b[^.\n]{0,30}?\b(?:password|passcode|passphrase|pin|"
    r"(?:verification|security|one[- ]time|2fa|login|sms|authentication) code)s?\b",
    re.IGNORECASE,
)
# Markdown links in card and answer text become their plain text: nothing on
# the overlay opens a page in one click (mirror: AnswerCard.attributed).
_MD_LINK = re.compile(r"\[([^\]\n]*)\]\(([^)\n]*)\)")
_AUTOLINK = re.compile(r"<([a-zA-Z][a-zA-Z0-9+.-]*:[^>\s]*)>")


def asks_for_secret(text: str) -> bool:
    return bool(_ASKS_SECRET.search(text))


def strip_links(text: str) -> str:
    return _AUTOLINK.sub(r"\1", _MD_LINK.sub(r"\1", text))


_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_ELEM = re.compile(r"#(\d{1,6})")
_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|[^\s,"\']+')
_SEP = re.compile(r"[\s,]*")
_NUM_COUNT = {
    "box": 4,
    "highlight": 4,
    "ellipse": 4,
    "circle": 3,
    "line": 4,
    "arrow": 4,
    "label": 2,
    "card": 2,
    "text": 2,
}
_NEEDS = {
    "box": "box needs X Y W H or #N",
    "highlight": "highlight needs X Y W H",
    "ellipse": "ellipse needs X Y W H or #N",
    "circle": "circle needs X Y R",
    "line": "line needs X1 Y1 X2 Y2",
    "arrow": "arrow needs X1 Y1 X2 Y2",
    "label": 'label needs X Y "text" or #N "text"',
    "card": 'card needs X Y "text" or #N "text"',
    "text": 'text needs X Y "text"',
    "stroke": "stroke needs 2-48 points: X1 Y1 X2 Y2 ...",
    "pen": "pen needs X Y then moves DX DY",
    "marker": "marker needs X Y then moves DX DY",
    "step": "step needs K X Y or K #N",
    "erase": "erase needs @id or X Y W H",
    "answer": 'answer needs "text" (answer "...", answer #N "...", answer X Y "...")',
}
LABELED = {"box", "highlight", "circle", "ellipse", "arrow", "step"}
NEEDS_TEXT = {"label", "card", "text", "answer"}
WIDTHS = {"line", "arrow", "stroke", "pen", "marker", "box", "highlight", "circle", "ellipse"}
ICONS = {"label", "card", "step", "answer"}
PACED = {"stroke", "pen", "marker"}


@dataclass
class Bad:
    reason: str


def unquote(text: str) -> str:
    from .commands import _unquote

    return _unquote(text)


def tokens(rest: str) -> list[str] | Bad:
    """Split on spaces and commas outside quotes. A quote that never closes is an error."""
    out: list[str] = []
    i = 0
    while True:
        i = _SEP.match(rest, i).end()
        if i >= len(rest):
            return out
        m = _TOKEN.match(rest, i)
        if not m:
            return Bad("unterminated quoted string")
        out.append(m.group(0))
        i = m.end()


def _quoted(t: str) -> bool:
    return len(t) >= 2 and t[0] in "\"'" and t[-1] == t[0]


def _number(t: str) -> int | None:
    if not _NUM.fullmatch(t):
        return None
    v = float(t)
    if not -(2**31) <= v <= 2**31 - 1:
        return None
    return round(v)


def _text(raw: str, verb: str) -> str | Bad:
    text = unquote(raw)
    if verb in ("card", "answer"):
        limit = MAX_CARD if verb == "card" else MAX_ANSWER
        text = text.strip()
        if not text:
            return Bad(f"{verb} needs text")
        if len(text) > limit:
            return Bad(f"{verb} text longer than {limit} chars")
        if any(not (c.isprintable() or c in "\n\t") for c in text):
            return Bad(f"{verb} text has control characters")
        text = strip_links(text)
    else:
        text = " ".join(text.split())
        limit = MAX_TEXT if verb == "text" else MAX_LABEL
        if verb in NEEDS_TEXT and not text:
            return Bad(f"{verb} needs text")
        if len(text) > limit or not text.isprintable():
            return Bad(f"{verb} text must be 1-{limit} printable chars on one line")
    if asks_for_secret(text):
        return Bad(f"{verb} text asks for a password or code: Freefall never asks for one on screen")
    return text


def _options(verb: str, opts: list[str]) -> dict[str, Any] | Bad:
    out: dict[str, Any] = {}
    for o in opts:
        key, eq, value = o.partition("=")
        key = key.lower()
        if o.startswith("@") or key == "id" and eq:
            name = o[1:] if o.startswith("@") else value
            if not _ID.fullmatch(name):
                return Bad(f"bad id {o!r}: 1-24 letters, digits, - or _")
            out["id"] = name
        elif key == "keep" and not eq:
            out["keep"] = True
        elif key == "straight" and not eq and verb == "arrow":
            out["straight"] = True
        elif key in ("color", "colour") and eq or not eq and key in COLORS:
            c = value if eq else key
            if c.lower() in COLORS:
                out["color"] = c.lower()
            elif _HEX.fullmatch(c):
                if len(c) == 9 and int(c[7:], 16) < MIN_ALPHA:
                    return Bad(f"color {c!r} is nearly invisible: alpha at least {MIN_ALPHA:02x}")
                out["color"] = c.lower()
            else:
                return Bad(f"unknown color {c!r}: use a name ({', '.join(COLORS[:6])}...) or #RRGGBB")
        elif key == "icon" and eq and verb in ICONS:
            if not _ICON.fullmatch(value):
                return Bad(f"bad icon {value!r}: an SF Symbol name like star.fill")
            if value in REFUSED_ICONS:
                return Bad(f"icon {value!r} is not allowed: a drawing never wears the system's marks")
            out["icon"] = value
        elif key == "width" and eq and verb in WIDTHS:
            w = _number(value)
            if w is None or not 1 <= w <= MAX_WIDTH:
                return Bad(f"width must be 1-{MAX_WIDTH}")
            out["width"] = w
        elif key == "speed" and eq and verb in PACED:
            s = SPEED_PRESETS.get(value.lower(), _number(value))
            if s is None or not MIN_SPEED <= s <= MAX_SPEED:
                return Bad(f"speed must be slow, normal, fast or {MIN_SPEED}-{MAX_SPEED}")
            out["speed"] = s
        else:
            return Bad(f"unknown {verb} option {o!r}")
    return out


def parse(verb: str, verb_word: str, rest: str, raw: str, index: int, in_bounds, size, elements, command_cls):
    """One draw line, or None for prose ("Label the field", "Step 1: open it").

    `in_bounds(x, y)`: the point is inside the screenshot. `size`: (width,
    height) or (None, None). Returns a Command, a Rejected or None.
    """
    from .commands import Rejected

    prose_ok = verb_word[:1].isupper()

    def bad(reason: str):
        return None if prose_ok else Rejected(raw=raw, reason=reason, index=index)

    if verb == "clear":
        return command_cls("clear", {}, "clear", index, source=raw if raw != "clear" else None) if not rest else None
    toks = tokens(rest)
    if isinstance(toks, Bad):
        body = rest.lstrip(":").strip()
        if verb != "answer" or prose_ok or not body or body[0] in "\"'#0123456789":
            return bad(toks.reason)
        first_token = _TOKEN.match(body, _SEP.match(body).end())
        if first_token and _number(first_token.group()) is not None:
            return bad(toks.reason)
        toks = [body]  # Let the plain answer path below quote contractions like "don't".
    if verb == "answer" and toks and toks[0].startswith(":"):
        toks[0] = toks[0][1:]
        if not toks[0]:
            toks.pop(0)
    first = toks[0] if toks else ""
    starts = bool(first) and (
        _number(first) is not None
        or _ELEM.fullmatch(first)
        or _quoted(first)
        or (verb == "erase" and first.startswith("@"))
    )
    if verb == "answer" and toks and not starts and not prose_ok:
        # `answer The menu is at the top` (lowercase verb): the rest is the text.
        body = rest.lstrip(":").strip().replace('"', '\\"')
        toks, starts = ['"' + body + '"'], True
    if not starts:
        return None
    args: dict[str, Any] = {}
    i = 0
    element = None
    nums: list[int] = []
    if verb == "step":
        k = _number(first)
        if k is None:
            return bad(_NEEDS["step"])
        if not 1 <= k <= MAX_STEP:
            return bad(f"step number must be 1-{MAX_STEP}")
        args["n"] = k
        i = 1
    if i < len(toks) and (m := _ELEM.fullmatch(toks[i])):
        if verb not in ELEMENT_SHAPES:
            return bad(f"{verb} takes coordinates, not #N")
        element = int(m.group(1))
        i += 1
    else:
        while i < len(toks) and (v := _number(toks[i])) is not None:
            nums.append(v)
            i += 1
    text = None
    if i < len(toks) and _quoted(toks[i]):
        text = _text(toks[i], verb)
        if isinstance(text, Bad):
            return bad(text.reason)
        if verb not in LABELED | NEEDS_TEXT:
            return bad(f"{verb} takes no text")
        i += 1
    opts = _options(verb, toks[i:])
    if isinstance(opts, Bad):
        return bad(opts.reason)
    if verb in NEEDS_TEXT and text is None:
        return bad(_NEEDS[verb])
    w, h = size

    def inside(x: int, y: int) -> bool:
        return in_bounds(x, y)

    if element is not None:
        if elements is None:
            return bad("no element table this turn; use coordinates")
        el = elements.get(element)
        if not isinstance(el, dict):
            return bad(f"no element #{element} in the table")
        args.update(el=element, element=el, table=getattr(elements, "table", None))
        kind = f"el_{verb}"
    else:
        kind = verb
        n = len(nums)
        if verb in _NUM_COUNT:
            if n != _NUM_COUNT[verb]:
                return bad(_NEEDS[verb])
        elif verb == "step":
            if n != 2:
                return bad(_NEEDS["step"])
        elif verb == "stroke":
            if n % 2 or not 4 <= n <= 2 * MAX_STROKE_POINTS:
                return bad(_NEEDS["stroke"])
        elif verb in ("pen", "marker"):
            if n % 2 or not 4 <= n <= 2 + 2 * MAX_INK_MOVES:
                return bad(f"{verb} needs X Y then 1-{MAX_INK_MOVES} moves DX DY")
        elif verb == "erase":
            if n == 0 and "id" in opts and len(opts) == 1:
                pass
            elif n != 4 or len(opts) != 0:
                return bad(_NEEDS["erase"])
        elif verb == "answer":
            if n not in (0, 2):
                return bad(_NEEDS["answer"])
        if verb in ("box", "highlight", "ellipse") or verb == "erase" and n == 4:
            x, y, bw, bh = nums
            if not inside(x, y):
                return bad(f"{verb} corner {x},{y} outside screenshot")
            if bw <= 0 or bh <= 0:
                return bad(f"{verb} needs positive W H")
            if w is not None and h is not None and (x + bw > w or y + bh > h):
                return bad(f"{verb} {x},{y} {bw}x{bh} runs outside screenshot")
            args.update(x=x, y=y, w=bw, h=bh)
        elif verb == "circle":
            x, y, r = nums
            if not inside(x, y):
                return bad(f"circle centre {x},{y} outside screenshot")
            if r <= 0:
                return bad("circle needs a positive R")
            if w is not None and h is not None and r > max(w, h):
                return bad("circle R larger than the screenshot")
            args.update(x=x, y=y, r=r)
        elif verb in ("line", "arrow"):
            x1, y1, x2, y2 = nums
            if not (inside(x1, y1) and inside(x2, y2)):
                return bad(f"{verb} point outside screenshot")
            if (x1, y1) == (x2, y2):
                return bad(f"{verb} needs two different points")
            args.update(x1=x1, y1=y1, x2=x2, y2=y2)
        elif verb == "stroke":
            pts = [[nums[j], nums[j + 1]] for j in range(0, n, 2)]
            if not all(inside(x, y) for x, y in pts):
                return bad("stroke point outside screenshot")
            args["pts"] = pts
        elif verb in ("pen", "marker"):
            x, y = nums[0], nums[1]
            moves = [[nums[j], nums[j + 1]] for j in range(2, n, 2)]
            cx, cy = x, y
            if not inside(cx, cy):
                return bad(f"{verb} start {x},{y} outside screenshot")
            for dx, dy in moves:
                cx, cy = cx + dx, cy + dy
                if not inside(cx, cy):
                    return bad(f"{verb} runs outside screenshot at {cx},{cy}")
            args.update(x=x, y=y, moves=moves)
        elif n == 2:  # step, label, card, text, answer at a place
            x, y = nums
            if not inside(x, y):
                return bad(f"{verb} {x},{y} outside screenshot")
            args.update(x=x, y=y)
    if text is not None:
        args["text" if verb in NEEDS_TEXT else "label"] = text
    args.update(opts)
    cmd = command_cls(kind, args, raw, index)
    cmd.raw = format_line(cmd)
    if cmd.raw != raw:
        cmd.source = raw
    return cmd


def base_verb(verb: str) -> str:
    return verb[3:] if verb in ELEMENT_DRAW_VERBS else verb


def format_line(cmd) -> str:
    """Canonical text of a draw line (what the client parses)."""
    from .commands import quote

    a = cmd.args
    verb = base_verb(cmd.verb)
    parts = [verb]
    if verb == "step":
        parts.append(str(a["n"]))
    if "el" in a:
        parts.append(f"#{a['el']}")
    elif verb in ("box", "highlight", "ellipse", "erase") and "w" in a:
        parts += [str(a[k]) for k in ("x", "y", "w", "h")]
    elif verb == "circle":
        parts += [str(a[k]) for k in ("x", "y", "r")]
    elif verb in ("line", "arrow"):
        parts += [str(a[k]) for k in ("x1", "y1", "x2", "y2")]
    elif verb == "stroke":
        parts += [str(v) for p in a["pts"] for v in p]
    elif verb in ("pen", "marker"):
        parts += [str(a["x"]), str(a["y"])] + [str(v) for m in a["moves"] for v in m]
    elif "x" in a:
        parts += [str(a["x"]), str(a["y"])]
    for key in ("label", "text"):
        if a.get(key):
            parts.append(quote(a[key]))
    if "id" in a:
        parts.append("@" + a["id"])
    if "color" in a:
        parts.append(f"color={a['color']}")
    if "icon" in a:
        parts.append(f"icon={a['icon']}")
    if "width" in a:
        parts.append(f"width={a['width']}")
    if "speed" in a:
        parts.append(f"speed={a['speed']}")
    if a.get("straight"):
        parts.append("straight")
    if a.get("keep"):
        parts.append("keep")
    return " ".join(parts)


def to_frame(cmd, width: int, height: int):
    """A draw line written on the 0-1000 grid, in frame pixels. Places are
    scaled like clicks, sizes like inspect and a radius by the mean side.
    Reject lines whose endpoints, or ink whose whole path, collapse to a
    single pixel."""
    from .commands import Command, Rejected, grid_len_to_px, grid_to_px

    if cmd.verb not in DRAW_VERBS:
        return cmd  # element shapes carry no coordinates
    a = dict(cmd.args)
    for kx, ky in (("x", "y"), ("x1", "y1"), ("x2", "y2")):
        if kx in a:
            a[kx], a[ky] = grid_to_px(a[kx], width), grid_to_px(a[ky], height)
    if cmd.verb in ("line", "arrow") and (a["x1"], a["y1"]) == (a["x2"], a["y2"]):
        return Rejected(cmd.as_written, f"{cmd.verb} needs two different points in pixels", cmd.index)
    if "w" in a:
        # The grid includes 1000. A rounded extent can reach past the last pixel.
        a["w"] = min(grid_len_to_px(a["w"], width), width - a["x"])
        a["h"] = min(grid_len_to_px(a["h"], height), height - a["y"])
    if "r" in a:
        a["r"] = grid_len_to_px(a["r"], round((width + height) / 2))
    if "pts" in a:
        a["pts"] = [[grid_to_px(x, width), grid_to_px(y, height)] for x, y in a["pts"]]
    if "moves" in a:
        # Scale each endpoint before taking differences. Rounding individual
        # steps loses small moves and lets the path drift outside the frame.
        gx, gy = cmd.args["x"], cmd.args["y"]
        x, y = a["x"], a["y"]
        moves = []
        for dx, dy in a["moves"]:
            gx, gy = gx + dx, gy + dy
            nx, ny = grid_to_px(gx, width), grid_to_px(gy, height)
            moves.append([nx - x, ny - y])
            x, y = nx, ny
        if not any(dx or dy for dx, dy in moves):
            # A tiny frame (1x1, say) or tiny moves: the stroke would be a dot.
            return Rejected(cmd.as_written, f"{cmd.verb} needs a path longer than one pixel", cmd.index)
        a["moves"] = moves
    out = Command(cmd.verb, a, cmd.raw, cmd.index, source=cmd.source or cmd.raw, comment=cmd.comment)
    out.raw = format_line(out)
    return out


def is_legacy(cmd) -> bool:
    """True for the four v1 ink lines with nothing new on them: every client draws these."""
    keys = LEGACY_KEYS.get(cmd.verb)
    return keys is not None and set(cmd.args) <= keys


def text_of(cmd) -> str:
    """The words a draw line shows (labels, cards, answers), for history and logs."""
    return cmd.args.get("text") or cmd.args.get("label") or ""


# ------------------------------------------------------------------ limits
@dataclass
class DrawBudget:
    """What the brain lets a model draw, before any line reaches the client.

    - `per_turn` draw lines in one model turn,
    - `per_window` in any `window_s` seconds (a stuck model cannot flood),
    - `max_kept` kept drawings at once (`clear` and `erase` free them).

    The client keeps its own limits too (shapes on screen, secure fields).
    """

    per_turn: int = 12
    per_window: int = 24
    window_s: float = 10.0
    max_kept: int = 8
    answers_per_turn: int = 2
    times: list[float] = field(default_factory=list)
    turn_count: int = 0
    turn_answers: int = 0
    kept: set[str] = field(default_factory=set)
    kept_anonymous: int = 0

    def new_turn(self) -> None:
        self.turn_count = 0
        self.turn_answers = 0

    def check(self, cmd, now: float) -> str | None:
        """None when the line may go out (and it is counted), else why not."""
        verb = base_verb(cmd.verb)
        if verb == "clear":
            self.kept.clear()
            self.kept_anonymous = 0
            return None
        if verb == "erase":
            if "id" in cmd.args:
                self.kept.discard(cmd.args["id"])
            return None
        self.times = [t for t in self.times if now - t < self.window_s]
        if self.turn_count >= self.per_turn:
            return f"too many drawings this turn (at most {self.per_turn}); clear or erase first"
        if len(self.times) >= self.per_window:
            return f"drawing too fast (at most {self.per_window} in {self.window_s:.0f} s)"
        if verb == "answer" and self.turn_answers >= self.answers_per_turn:
            return f"at most {self.answers_per_turn} answer cards per turn"
        if cmd.args.get("keep"):
            name = cmd.args.get("id")
            if (name not in self.kept) and len(self.kept) + self.kept_anonymous >= self.max_kept:
                return f"at most {self.max_kept} kept drawings; erase or clear first"
            if name:
                self.kept.add(name)
            else:
                self.kept_anonymous += 1
        elif cmd.args.get("id"):
            self.kept.discard(cmd.args["id"])  # redrawn without keep: it fades now
        self.turn_count += 1
        self.turn_answers += verb == "answer"
        self.times.append(now)
        return None

    def cleared(self) -> None:
        """The user wiped the drawings (Esc, menu): nothing is kept any more."""
        self.kept.clear()
        self.kept_anonymous = 0

    def release(self, cmd) -> None:
        """A kept line counted by `check` never stayed on screen (the gate or
        the client refused it): its kept slot is free again."""
        if not cmd.args.get("keep") or base_verb(cmd.verb) in ("clear", "erase"):
            return
        if cmd.args.get("id"):
            self.kept.discard(cmd.args["id"])
        elif self.kept_anonymous:
            self.kept_anonymous -= 1

    def dismissed(self, ids: list[str]) -> None:
        """The user dismissed drawings (click, menu): named ones free their
        kept slot; an unnamed one frees one unnamed slot."""
        if ids:
            self.kept.difference_update(ids)
        elif self.kept_anonymous:
            self.kept_anonymous -= 1


# What the client reports back (`draw.event`), as feedback lines for the model.
EVENT_KINDS = ("cleared", "dismissed", "moved", "paused", "resumed")


def feedback_line(kind: str, ids: list[str] | None = None, by: str = "user") -> str:
    """One planner feedback line for a `draw.event` from the client."""
    names = ", ".join("@" + i for i in (ids or [])) or "a drawing"
    if kind == "cleared":
        return (
            "The user cleared your drawings. Do not draw them again unless asked."
            if by == "user"
            else "Your drawings were cleared."
        )
    if kind == "dismissed":
        if by == "client":
            return f"The client removed {names}."
        return f"The user dismissed {names}. Do not draw it again unless asked."
    if kind == "moved":
        return f"{names} moved with its window or element: the screen changed, look again before clicking."
    if kind == "paused":
        return "The user paused drawing: draw lines are not shown until they turn it back on. Answer with say."
    if kind == "resumed":
        return "Drawing is back on."
    return f"drawing event {kind}"
