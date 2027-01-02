"""`press "Name"`: a control pressed by its name, found in the element table
the brain has when the line runs, not in the one the planner was shown.

A planner that knows the next control ("open Maps, then press Directions")
writes it in the same reply: `open "Maps"` then `press "Directions"`. The
brain waits (bounded, `NAMED_WAIT_S`) for the screen to settle after the lines
before it, finds the one control of that name in the newest table and sends
it as `press #N` on that table. The safety gate checks that `press #N` as any
other one (docs/named-press.md); the client re-reads the element before it
presses (stale_target).

Never a guess: the whole name the control shows (case-insensitive, one space
between words, a trailing ellipsis dropped), an optional role, and exactly
one control. Inside an open menu, popover, sheet or dialog, a page's text row
with a name of its own counts as a control (GitHub's label menu lists each
label as text), and when nothing has the whole name, the one row whose name
starts with it does ("bug" for "bug Popular"). The same holds for a link or
row of a search results page, whose titles are long, and "Skip Ad" finds a
video ad's skip button by any of its names. Two or more, one scrolled out
of view too, a disabled or password one, or none at all: the line is refused
with what the table has, and the rest of the reply is skipped
(`Resolution.reason`).

Here only the matching, on a table; the waiting is the brain's
(`Brain._resolve_named`)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .commands import element_describe, element_name, element_names, element_role
from .elements import PROMPT_VALUE_CHARS, SECURE_ROLES
from .instant import PRESSABLE_ROLES, _same_name, is_chrome

# How long a named press waits for its control to appear, in seconds: a
# results page after Return and a video ad's skip button (about 5 s into the
# ad) take longer than a menu. A stop (Esc twice) or an interrupt ends it at
# once, and a control that is there ends it as soon as it is settled.
NAMED_WAIT_S = 6.0
# A name that is on screen but refused for what the screen has (two of them,
# one more out of view, a password field, a dialog over it) is told to the
# planner after this long: waiting on would rarely change it. A control found
# on a table that never stops changing is pressed after this long too.
NAMED_SEEN_S = 1.5
SEEN_KINDS = frozenset({"ambiguous", "hidden", "secure", "behind_layer"})
# A control found on a table read after the lines before it counts as settled
# once the table has not changed for this long (or a later frame reported it
# unchanged).
NAMED_QUIET_S = 0.25
# The same for a results page row found by its first words: results load one
# by one, so a second row that starts the same may still be on its way.
RESULTS_QUIET_S = 0.5
# Candidates named in a refusal, at most.
MAX_CANDIDATES = 6

# Role words a line may name, each with the element roles it matches (the
# role as element_role gives it: AXButton -> button). The Windows and Linux
# clients' roles are listed too.
ROLE_WORDS: dict[str, frozenset[str]] = {
    "button": frozenset({"button", "menubutton", "popupbutton"}),
    "link": frozenset({"link"}),
    "tab": frozenset({"tab", "radiobutton", "tabitem", "page tab"}),
    "checkbox": frozenset({"checkbox", "check box"}),
    "radio": frozenset({"radiobutton", "radio", "radio button"}),
    "menuitem": frozenset({"menuitem", "menu item", "menubaritem"}),
    "menu": frozenset({"menubutton", "menubaritem", "popupbutton"}),
    "popup": frozenset({"popupbutton", "combobox"}),
    "field": frozenset({"textfield", "searchfield", "textarea", "combobox", "edit", "text", "entry"}),
    "row": frozenset({"row", "cell", "listitem", "outlinerow", "list item", "dataitem"}),
    "cell": frozenset({"cell", "row", "listitem", "list item", "dataitem"}),
    "item": frozenset({"cell", "row", "listitem", "list item", "image", "group", "dataitem"}),
    "disclosure": frozenset({"disclosuretriangle"}),
}
ROLE_ALIASES = {
    "btn": "button",
    "check": "checkbox",
    "toggle": "checkbox",
    "switch": "checkbox",
    "radiobutton": "radio",
    "option": "radio",
    "menu_item": "menuitem",
    "popupbutton": "popup",
    "dropdown": "popup",
    "combobox": "popup",
    "textfield": "field",
    "textbox": "field",
    "input": "field",
    "searchfield": "field",
    "listitem": "row",
    "file": "item",
    "folder": "item",
    "icon": "item",
}
_ROLE_RE = re.compile(r"[\s_-]+")


def role_word(word: str) -> str | None:
    """The role word a line names (`button`, `Check box`, `menu-item`), or
    None when it names no role this verb knows."""
    w = _ROLE_RE.sub("", word.strip().lower())
    w = ROLE_ALIASES.get(w, w)
    return w if w in ROLE_WORDS else None


def _role_of(el: dict) -> str:
    return element_role(el)


def _pressable(el: dict) -> bool:
    return el.get("role") in PRESSABLE_ROLES


# Roles nobody presses: text, pictures and containers. Without a role word a
# name matches every other element that has it, so a search field and a
# button both called "Search" are two matches (refused: the planner names
# the role), never the button by default.
NOT_ACTED_ON = frozenset(
    {
        "statictext",
        "text",
        "label",
        "image",
        "group",
        "heading",
        "scrollarea",
        "splitgroup",
        "toolbar",
        "window",
        "webarea",
        "layoutarea",
        "layoutitem",
        "unknown",
        "element",
    }
)


# Text roles a page gives the options of its own menus: GitHub's label menu
# lists each label as AXStaticText "bug Popular" in Safari. Such a row counts
# as a control only inside an open layer and only with a name of its own (a
# plain text has just its value), and the role words that name rows.
TEXT_ROW_ROLES = frozenset({"statictext", "text", "label"})
ROW_WORDS = frozenset({"row", "item", "menuitem"})


def _layer_row(el: dict) -> bool:
    """A text row of an open menu, popover, sheet or dialog: a web menu's
    option, which a page often exposes as text with its own name."""
    return bool(el.get("layer")) and _role_of(el) in TEXT_ROW_ROLES and bool(element_name(el))


def _role_matches(el: dict, role: str | None) -> bool:
    if role is None:
        return _pressable(el) or _role_of(el) not in NOT_ACTED_ON or _layer_row(el)
    return _role_of(el) in ROLE_WORDS[role] or (role in ROW_WORDS and _layer_row(el))


def _named(el: dict, want: str) -> bool:
    """`el` goes by the name `want` (already _same_name): the name it shows
    (`element_name`: its title, else its label, placeholder, help or id, the
    first one it has). Only an element with none of those goes by its
    nearest named ancestor; a second name never matches when the element
    shows a different one (a button titled "Archive" with help "Delete" is
    not "Delete")."""
    first = element_name(el)
    if first:
        return _same_name(first) == want
    return any(_same_name(n) == want for n in element_names(el))


def _leads(el: dict, want: str) -> bool:
    """A layer row whose name starts with the whole wanted words, then more
    after a space: GitHub's "bug Popular" for "bug" ("bug-fix" is not)."""
    first = element_name(el)
    return bool(el.get("layer")) and bool(first) and _same_name(first).startswith(want + " ")


# The address of a search results page, read from the browser's address field.
RESULTS_ADDRESS = re.compile(r"/results\?|/search\?|[?&](?:q|query|search_query|k|p|text|wd)=", re.I)
ADDRESS_ROLES = frozenset({"textfield", "searchfield", "textarea", "combobox", "field"})
RESULT_ROW_ROLES = ROLE_WORDS["link"] | ROLE_WORDS["row"]


def results_address(elements) -> str | None:
    """The address in the browser's address field when it is a search results
    address, or None. `elements`: a table's rows."""
    for el in elements:
        if _role_of(el) in ADDRESS_ROLES and any(k in element_name(el).lower() for k in ("address", "smart search")):
            value = str(el.get("value") or "")
            if RESULTS_ADDRESS.search(value):
                return value
    return None


def _starts_result(el: dict, want: str) -> bool:
    """A link or row of a results page whose title starts with the wanted
    words, whole words only, or whose title the planner's list showed cut
    short exactly as wanted (PROMPT_VALUE_CHARS). Two words or more: many
    addresses look like a search (RESULTS_ADDRESS), and "Next" must not press
    a link "Next day delivery"."""
    if len(want.split()) < 2 or _role_of(el) not in RESULT_ROW_ROLES:
        return False
    full = element_name(el)
    title = _same_name(full)
    if title.startswith(want) and not title[len(want) : len(want) + 1].isalnum():
        return True
    return len(full) > PROMPT_VALUE_CHARS and _same_name(full[:PROMPT_VALUE_CHARS]) == want


# The names a video ad's skip button goes by. Only these whole names: "Skip
# navigation" and "Skip to main content" are page links, never the button.
SKIP_AD_NAMES = frozenset({"skip ad", "skip ads"})
SKIP_ROLES = ROLE_WORDS["button"] | ROLE_WORDS["link"]
# A row that says an ad is on screen (its label, or its button's name).
AD_MARK = re.compile(r"^\s*(?:sponsored|skip\s+ads?|ad(?:\s*[·•]|\s+\d+\s+of\s+\d+)?|advertisement)\b", re.I)


def _skips(el: dict, want: str, ad: bool) -> bool:
    """`el` is the skip button of a video ad under another of its names. A
    bare "Skip" answers to "Skip Ad" only while an ad's mark is on screen
    (`ad`): a setup window has a Skip button too."""
    name = _same_name(element_name(el))
    if _role_of(el) not in SKIP_ROLES:
        return False
    return name in SKIP_AD_NAMES or (name == "skip" and want in SKIP_AD_NAMES and ad)


@dataclass
class Resolution:
    """What a table gives for one named press."""

    n: int | None = None  # the element id to press, when found
    reason: str = ""  # why not, for the planner (empty when found)
    kind: str = ""  # found | missing | ambiguous | disabled | secure | hidden | behind_layer | no_table
    candidates: list[str] = field(default_factory=list)  # `#4 button "Save"` rows for the refusal
    by_start: bool = False  # a results page row found by the first words of its title

    @property
    def found(self) -> bool:
        return self.n is not None


def _row(n: int, el: dict) -> str:
    where = f" (in open {el['layer']})" if el.get("layer") else ""
    off = " (disabled)" if el.get("enabled") is False else ""
    return f"#{n} {element_describe(el)}{off}{where}"


def _near(elements: dict[int, dict], want: str, role: str | None) -> list[str]:
    """Rows whose name contains the wanted words or is contained in them:
    what the refusal offers instead (the planner picks, never the brain)."""
    words = want.split()
    out = []
    for n, el in elements.items():
        name = _same_name(element_name(el))
        if not name or el.get("role") in SECURE_ROLES:
            continue
        if want in name or name in want or (words and all(w in name for w in words)):
            if role is None or _role_matches(el, role) or _pressable(el):
                out.append(_row(n, el))
        if len(out) >= MAX_CANDIDATES:
            break
    return out


def resolve(table, name: str, role: str | None = None, seen_layers: frozenset[str] | None = None) -> Resolution:
    """The one control called `name` (and of `role`, when given) in `table`.

    `seen_layers`: the layers (menu, popover, sheet, dialog) the planner saw
    open on the table it was shown, or None when the planner saw this very
    table. A layer that opened since (after a line of the same reply) takes
    the keys: only a control inside it may be pressed then, so a `press
    "Save"` written for the window is never sent behind a sheet the planner
    never saw. With the layers the planner saw, a match inside one is taken
    over a match outside it of the same name (what is on top)."""
    if table is None:
        return Resolution(reason="no element table for the screen now", kind="no_table")
    want = _same_name(name)
    if not want:
        return Resolution(reason="the name is empty", kind="missing")
    elements = {n: el for n, el in table.elements.items() if not is_chrome(el)}
    named = [(n, el) for n, el in elements.items() if _named(el, want)]
    hits = [(n, el) for n, el in named if _role_matches(el, role)]
    what = f'{role} "{name}"' if role else f'"{name}"'
    also = None  # how a control without the whole name was found
    if not hits:
        if want == "skip" or want in SKIP_AD_NAMES:
            # A video ad's skip button, by any of its names; never by the
            # first word ("Skip navigation").
            ad = any(AD_MARK.match(str(el.get("value") or element_name(el))) for el in elements.values())
            ways = [lambda el: _skips(el, want, ad)]
        else:
            # A row of an open layer whose name starts with it (a web menu
            # adds a group or count to a label's row), then a link or row of
            # a search results page whose title does.
            ways = [lambda el: _leads(el, want)]
            if results_address(elements.values()) is not None:
                ways.append(lambda el: _starts_result(el, want))
        for way in ways:
            hits = [(n, el) for n, el in elements.items() if way(el) and _role_matches(el, role)]
            if hits:
                also = way
                break
    leading = also is not None and want != "skip" and want not in SKIP_AD_NAMES
    by_start = leading and len(ways) > 1 and also is ways[1]
    if any(el.get("role") in SECURE_ROLES for _, el in hits):
        return Resolution(reason=f"{what} is a password field: it is never pressed by name", kind="secure")
    layers_now = {el["layer"] for el in elements.values() if el.get("layer")}
    if hits and layers_now:
        on_top = [(n, el) for n, el in hits if el.get("layer")]
        new_layers = layers_now - set(seen_layers) if seen_layers is not None else set()
        if new_layers and not on_top:
            dialog = next((el.get("dialog") for el in elements.values() if el.get("layer") and el.get("dialog")), "")
            shown = f": {dialog[:120]}" if dialog else ""
            rows = [_row(n, el) for n, el in elements.items() if el.get("layer") and _pressable(el)][:MAX_CANDIDATES]
            return Resolution(
                reason=f"a {sorted(new_layers)[0]} opened over {what}{shown}",
                kind="behind_layer",
                candidates=rows,
            )
        if on_top:
            hits = on_top
    if len(hits) > 1:
        many = f"{len(hits)} rows start with {what}" if leading else f"{len(hits)} controls are called {what}"
        return Resolution(
            reason=many,
            kind="ambiguous",
            candidates=[_row(n, el) for n, el in hits[:MAX_CANDIDATES]],
        )
    # A row out of view with the name (or, for a row found by its first
    # words, starting with it) could be the one meant: never pick between.
    hidden = [
        el
        for el in table.offscreen
        if _role_matches(el, role) and (_named(el, want) or (also is not None and also(el)))
    ]
    if hits and hidden:
        return Resolution(
            reason=f"one more {what} is scrolled out of view",
            kind="hidden",
            candidates=[_row(n, el) for n, el in hits],
        )
    if not hits:
        others = [_row(n, el) for n, el in named if el.get("role") not in SECURE_ROLES][:MAX_CANDIDATES]
        if others:
            kinds = sorted({_role_of(el) for _, el in named})
            return Resolution(
                reason=f'no {role or "pressable control"} is called "{name}" (that name is on: {", ".join(kinds)})',
                kind="missing",
                candidates=others,
            )
        cut = f" {CUT_SHORT}" if table.truncated else ""
        return Resolution(
            reason=f"nothing on screen is called {what}{cut}",
            kind="missing",
            candidates=_near(elements, want, role),
        )
    n, el = hits[0]
    if el.get("enabled") is False:
        return Resolution(reason=f"{what} is disabled", kind="disabled", candidates=[_row(n, el)])
    return Resolution(n=n, kind="found", by_start=by_start)


# Finder lists files, folders and apps as images (AXImage) named by their
# name, and a named press refuses images. Finder in front, a name that is on
# no control but on exactly one such icon: the press selects it (`press #N`,
# a click at its centre), and never opens it. Its name does not tell a folder
# from an app (Finder hides ".app") or a file with a hidden extension, so an
# open could launch an app or run a file; a key chord after it is all the
# gate would see.
FINDER_BUNDLE = "com.apple.finder"


def finder_icon(table, name: str) -> int | None:
    """The one Finder icon (an image, not in an open layer, not disabled)
    whose whole name is `name`, with none of that name scrolled out of view;
    else None."""
    if table is None:
        return None
    want = _same_name(name)
    if not want:
        return None
    hits = [n for n, el in table.elements.items() if not is_chrome(el) and _role_of(el) == "image" and _named(el, want)]
    if len(hits) != 1:
        return None
    el = table.elements[hits[0]]
    if el.get("layer") or el.get("enabled") is False or el.get("role") in SECURE_ROLES:
        return None
    if any(_role_of(o) == "image" and _named(o, want) for o in table.offscreen):
        return None
    return hits[0]


def refusal(line: str, res: Resolution, waited_s: float) -> str:
    """The planner's feedback for a named press that did not run."""
    waited = f" after {waited_s:.1f} s" if waited_s >= 0.05 else ""
    rows = "; ".join(res.candidates)
    seen = f" The screen has: {rows}." if rows else ""
    cut = CUT_SHORT_HINT if res.kind == "missing" and res.reason.endswith(CUT_SHORT) else ""
    return (
        f"{line} did not run: {res.reason}{waited}.{seen} The lines after it were skipped. "
        "Look at the new screenshot; press a control by its #N, or by a name the list shows exactly." + cut
    )


# The element list stops at a fixed number of rows: a control past them is on
# screen but has no row, and no name finds it. Calendar in Year view fills the
# list with its day cells, so press "Day" found nothing three turns running
# (calendar-002, real-237).
CUT_SHORT = "(the table was cut short)"
CUT_SHORT_HINT = (
    " The element list was cut short, so a control you see in the screenshot may have no row and no name finds "
    "it: use the app's menu bar or its keyboard shortcut (to change the view, for example), or click it at its "
    "place in the screenshot, rather than pressing that name again."
)
