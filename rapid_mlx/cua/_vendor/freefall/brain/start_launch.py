"""One ask for a whole Start-menu launch on Windows (public #3519).

A Start-menu launch is three lines: `press win`, `type "<name>"`, `press
return`. The Return asks (on Windows the focused element is unknown), and the
user answers that prompt by clicking the terminal. That click closes the Start
search the Return was for, so the line is refused (`transient_target_closed`)
and the launch never happens, however the user answers.

So the question is asked once, before `press win`, while there is no Start
search for the answer to close. It names the exact text that will be typed and
says Return will launch it. The yes binds to that sequence only:

- the same three lines, in that order, in the same turn, with nothing between
  them but plain waits of at most MAX_WAIT_MS (`wait 800`: no input, and
  planners write one after the Start key and after the name);
- the typed line is the exact text the question named, and it ran;
- when the Return comes, the Start search is still in front, as the window
  the Start key opened; another window, or the search closed, voids it;
- the Return asks for the unknown focus only. Any other reason it asks
  (sends, deletes, purchases, payments, credentials, an "always asks" line, a
  high risk score) is asked again at the Return, as before.

A planner often writes `press win` alone, looks at the open Start menu, and
writes `type "<name>"` and `press return` on the next turn. Then the same one
question is asked before the typed line, while the search is open. The
answer's click closes it, so on a yes Freefall presses the Start key once
more itself (the question names it: press win, type, press return) and the
yes binds to that sequence the same way.

Anything else voids the yes, and the line asks as it did before. The yes is
used once, for that Return, and never counts as a yes for anything else. A
no, or no answer, presses nothing.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Iterable

from ..commands import Command

# Unicode categories a shown name may not hold (typed_name): controls (C0,
# DEL, C1), format characters (bidi, zero-width, BOM), line and paragraph
# separators, surrogates, private use, unassigned.
HIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn"})

# The question, after the `press win` line it is asked on.
# The CLI never prints typed text on its scrubbed console (typed_text.py), so
# the name goes on its own line straight to the interactive terminal (NOTE),
# never to a log or a redirect, and the [y/N] line refers to it (REASON).
NOTE = '\nStart-menu launch: press win, type "{text}", press return. Return launches what the Start search finds for "{text}".'
REASON = "asks once for the whole Start-menu launch above: press win, type that name, press return"
# Why the yes did not cover the Return (the run log's `start_launch_void`).
VOID_OTHER_LINE = "another line came before the Return"
VOID_TURN = "the turn ended"
VOID_TYPE_FAILED = "the typed line did not run"
VOID_SEARCH_CLOSED = "the Start search is not in front"
VOID_REASON = "the Return asks for another reason"
# Longest app name the one ask covers: an app or setting name, not a command line.
MAX_TEXT = 60
# Longest plain wait between the steps of a launch.
MAX_WAIT_MS = 3000


def _keys(cmd: Command) -> set[str] | None:
    if cmd.verb != "press":
        return None
    return {str(k).lower() for k in cmd.args.get("keys", ())}


def is_start_key(cmd: Command) -> bool:
    """`press win` alone (the Start key, as the parser writes it)."""
    return _keys(cmd) == {"cmd"}


def is_return(cmd: Command) -> bool:
    """`press return` alone (Enter is the same key)."""
    return _keys(cmd) == {"return"}


def typed_name(cmd: Command) -> str | None:
    """The text of a plain `type "..."` line that can name an app: one line,
    not empty, at most MAX_TEXT characters, every character one that shows as
    itself; else None (no ask ahead: the Return asks as before). The question
    shows this text and the yes is consent to it, so control and format
    characters are refused: C0, DEL, C1 (CSI U+009B), bidi overrides and
    isolates (U+202A to U+202E, U+2066 to U+2069), zero-width characters
    (U+200B to U+200F, U+FEFF), line and paragraph separators, surrogates,
    private-use and unassigned code points. A right-to-left override could
    make the shown name read differently from the typed one."""
    if cmd.verb != "type" or set(cmd.args) != {"text"}:
        return None
    text = cmd.args.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
        return None
    if any(unicodedata.category(ch) in HIDDEN_CATEGORIES for ch in text):
        return None
    return text


def is_short_wait(cmd: Command) -> bool:
    """A plain `wait N` of at most MAX_WAIT_MS: it sends no input, so it may
    stand between the steps of a launch (planners write `wait 800` after the
    Start key and after the name)."""
    ms = cmd.args.get("ms") if cmd.verb == "wait" else None
    return set(cmd.args) == {"ms"} and isinstance(ms, (int, float)) and 0 <= ms <= MAX_WAIT_MS


MORE = "more"  # the lines so far start a launch, but its last line has not come yet


def _rest(lines: list[Command], typed: bool) -> str | None:
    """Match [type "<text>"] then press return, short waits allowed before
    each: the text ("" when `typed` is False), MORE, or None."""
    i, n, text = 0, len(lines), ""
    for step in ("type", "return") if typed else ("return",):
        while i < n and is_short_wait(lines[i]):
            i += 1
        if i >= n:
            return MORE
        if step == "type":
            name = typed_name(lines[i])
            if name is None:
                return None
            text = name
        elif not is_return(lines[i]):
            return None
        i += 1
    return text


def planned(start: Command, after: Iterable[Command]) -> str | None:
    """The text to type when `start` and the lines right after it are a
    Start-menu launch (press win, type "<text>", press return, short waits
    allowed between them), else None (MORE: not known yet)."""
    if not is_start_key(start):
        return None
    return _rest(list(after), typed=True)


def planned_in_open_search(typed: Command, after: Iterable[Command]) -> str | None:
    """The text to type when `typed` and the lines after it finish a launch
    in a Start search that is open already (`press win` ran on an earlier
    turn): type "<text>", press return, short waits allowed between. Else
    None (MORE: not known yet)."""
    text = typed_name(typed)
    if text is None:
        return None
    rest = _rest(list(after), typed=False)
    return text if rest == "" else rest


@dataclass
class StartLaunch:
    """A yes for one Start-menu launch, given before its `press win` ran."""

    text: str
    turn: int
    # The line expected next: "win" (only when Freefall opens Start again
    # itself), "type", then "return"; "asking" while the Return's own gate
    # decision runs (the only moment the yes can answer).
    stage: str = "type"
    typed_ok: bool = False  # the typed line ran
    typed_at: float = 0.0  # time.monotonic() when it ran

    def waits(self, cmd: Command) -> bool:
        """`cmd` is a short wait between two steps: it moves nothing on."""
        return self.stage in ("type", "return") and is_short_wait(cmd)

    def expects(self, cmd: Command) -> bool:
        """`cmd` is the next line of the approved sequence."""
        if self.stage == "win":
            return is_start_key(cmd)
        if self.stage == "type":
            return typed_name(cmd) == self.text
        if self.stage == "return":
            return is_return(cmd)
        return False
