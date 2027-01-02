"""Two done claims the run's own record contradicts, sent back once.

1. An early done (step_done alone ends the task, Brain._early_done) right
   after a turn that typed again what an earlier turn typed: the first try
   did not land, so one look at one frame saying "done" is not enough. The
   early done is not taken; the planner's turn, already started on the same
   frame, runs, and a done it writes is judged as before. (A Notes task typed
   "butter" four times; the frame after the fourth looked done and the note
   never had it.)
2. A done whose own summary says only search results are showing, for a
   task that asks to find, show or open one thing (not to search): the list
   is a step on the way. It goes back to the planner once with that reason;
   a second done is judged as before. ("Find the Eiffel Tower on Google
   Maps": done on the results list, the place itself never opened.)

Neither one asks the user or adds a done: they only send a done back.
"""

from __future__ import annotations

import re
from typing import Any

SENT_BACK = 1  # times a model done goes back for (2) before it is judged as before

FEEDBACK = (
    "You wrote done, but {why}. The task asks for the thing itself: open the matching result (click it or "
    "press it), check it is the one asked for, then write done. If nothing matches, use say to tell the user."
)

_RESULTS = re.compile(
    r"\b(?:search\s+)?results?\s+(?:are\s+|is\s+)?(?:now\s+)?(?:showing|shown|listed|displayed|visible|appear)"
    r"|\bshowing\s+(?:the\s+)?(?:search\s+)?results\b"
    r"|\b(?:list|page)\s+of\s+(?:search\s+)?results\b",
    re.IGNORECASE,
)
# A task that asks for one thing (a place, a page, a video, a repo), not for
# a search or a list of hits.
_ONE_THING = re.compile(r"^\s*(?:please\s+)?(?:find|show(?:\s+me)?|open|locate|look\s+up|go\s+to|pull\s+up)\b", re.I)
_SEARCH_TASK = re.compile(r"\b(?:search|searches|searching|results|list|all)\b", re.IGNORECASE)


SELECT_ALL = (frozenset({"cmd", "a"}), frozenset({"control", "a"}), frozenset({"ctrl", "a"}))
# Keys that put the insertion point at the end of a document: typing after
# one adds to the text (a note, a file), never replaces it.
TO_END = (
    frozenset({"cmd", "end"}),
    frozenset({"cmd", "down"}),
    frozenset({"control", "end"}),
    frozenset({"ctrl", "end"}),
    frozenset({"end"}),
)


def _keys(r: Any) -> frozenset[str]:
    return frozenset(k.casefold() for k in (getattr(r, "keys", ()) or ()))


def _appends(r: Any, turn_lines: list[Any]) -> bool:
    """A typing line that adds to a document: plain `type` (not `type #N`,
    which sets an element's value) after a key that went to the end of the
    text in its turn, with no select-all in between. A search or a file name
    typed again after Cmd+A, after `focus #N` or into `type #N` replaces
    what was there, and a search often lands on its second try."""
    if r.verb != "type" or not (r.text or "").strip():
        return False
    appending = False
    for b in turn_lines[: turn_lines.index(r)]:
        if b.verb == "press" and _keys(b) in TO_END:
            appending = True
        elif (b.verb == "press" and _keys(b) in SELECT_ALL) or b.verb in ("el_focus", "el_type"):
            appending = False
    return appending


def retyped(lines: list[Any]) -> str | None:
    """Why an early done must not be taken: the last acting turn appended
    text that an earlier turn appended too (plain typing, no select-all), so
    either the first try did not land or the text is there twice; one look
    at one frame is not enough. Retyping that replaces the field (after
    Cmd+A, or `type #N`) does not count: a search often lands on its second
    try. `lines`: table_proof.Ran records."""
    ok = [r for r in lines if getattr(r, "ok", False)]
    if not ok:
        return None
    last = max(r.turn for r in ok)
    by_turn: dict[int, list[Any]] = {}
    for r in ok:
        by_turn.setdefault(r.turn, []).append(r)
    appended: dict[str, set[int]] = {}
    for turn, turn_lines in by_turn.items():
        for r in turn_lines:
            if _appends(r, turn_lines):
                appended.setdefault(r.text.strip().casefold(), set()).add(turn)
    if any(last in seen and len(seen) >= 2 for seen in appended.values()):
        return "the last turn typed again what an earlier turn typed: the first try did not land"
    return None


def results_only(task: str, summary: str) -> str | None:
    """Why a done goes back once: its summary says only search results are
    showing, for a task that asks to find, show or open one thing."""
    if not isinstance(task, str) or not isinstance(summary, str):
        return None
    if not _ONE_THING.search(task) or _SEARCH_TASK.search(task):
        return None
    if not _RESULTS.search(summary):
        return None
    return "your summary says only the search results are showing"
