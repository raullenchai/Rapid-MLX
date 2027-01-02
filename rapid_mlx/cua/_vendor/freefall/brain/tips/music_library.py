"""real-404 (a test run, "play some music in the Music app"): the planner
searched Apple Music for "jazz" on a Mac with no account signed in, no
results came, and it waited and zoomed until it ran out of turns. The
passing runs played a song from Library > Songs. In two later runs
Music opened on its store page and the planner pressed store links and
iTunes Store, never Songs: the note names its row.
The first turn whose Music table lists the Songs row, in a task that asks to play, gets this note: the
Library first, a search only for what the Library does not have. It never
says to give up on a song or genre the task names."""

from __future__ import annotations

import re

from . import app_is

_PLAY = re.compile(r"\b(?:play|put\s+on|listen\s+to)\b", re.I)

NOTE = (
    'Music: to play something, look in the Library first: press "Songs" (#{n}) in the sidebar, even when '
    "the window shows the Apple Music store, and start a song (double click it, or select it and press "
    "space): any song when the task names none, else the one it "
    "names. Search only for a song, artist or genre the Library does not show, and look in the Library "
    "results too: Apple Music results need a signed-in account and may show nothing."
)


def _shown(el: dict) -> str:
    return " ".join(str(el.get("value") or el.get("title") or el.get("label") or "").split())


def tip(task: str, table, lines: list) -> str | None:
    if not app_is(table, "Music") or not _PLAY.search(task):
        return None
    n = next((k for k, el in table.elements.items() if _shown(el) == "Songs"), None)
    return None if n is None else NOTE.format(n=n)
