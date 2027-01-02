"""finder-004 (a test run, "move setup-notes.txt from Downloads to
Documents"): the planner selected the file, pressed cmd+c and opened
Documents, then on the next turn went back to Downloads and pressed cmd+v
there; the file never moved. Another run copied it four times and never pasted
in Documents. In a move task, the first Finder turn after a cmd+c in
Finder with no cmd+option+v since gets this note."""

from __future__ import annotations

import re

from . import app_is

_MOVE = re.compile(r"\bmove\b", re.I)
_COPY = {"cmd", "c"}
_MOVE_PASTE = {"cmd", "option", "v"}

NOTE = (
    "Finder: your cmd+c copied the selected file, and it has not moved yet. Go to the folder it should move to "
    "(press that folder's row in the sidebar if it is not open), then press cmd+option+v there to move it: "
    "cmd+v would leave the file where it was. Do not click the file again first: a click on a selected "
    "name starts a rename."
)


def tip(task: str, table, lines: list) -> str | None:
    if not app_is(table, "Finder") or not _MOVE.search(task):
        return None
    copied = False
    for r in lines:
        if not r.ok or r.verb != "press":
            continue
        keys = set(r.keys)
        if keys == _COPY and r.table is not None and app_is(r.table, "Finder"):
            copied = True
        elif _MOVE_PASTE <= keys:
            copied = False
    return NOTE if copied else None
