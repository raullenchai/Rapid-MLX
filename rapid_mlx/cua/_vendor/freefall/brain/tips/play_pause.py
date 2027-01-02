"""real-404 (test runs, "play some music in the Music app"): in Songs
the planner pressed the Play button #21 on four turns in a row. The first
press started the song; the feedback said the list had not changed, so it
pressed again, and the song ended paused (the done check refused the done:
"pressed 6 times ... it is paused"). Play and Pause are one toggle. After
the first press of a button called Play or Pause in a task, the planner is
told once to read the playing state before it presses again."""

from __future__ import annotations

import re

_TOGGLE = re.compile(r"^\s*(?:play|pause|play\s*/\s*pause|play\s+pause)\s*$", re.I)
_BUTTONS = frozenset({"AXButton", "button"})

NOTE = (
    'Play and Pause are one toggle: a second press undoes the first. You pressed "{name}": before you press '
    "it again, read on this screen whether something is playing (the button now reads Pause, the time or "
    "the Track Position moves). An element list that looks the same does not mean the press did nothing. "
    "If nothing plays, start an item itself (double click a song) instead of pressing the button again."
)


def _name(el: dict) -> str:
    return " ".join(str(el.get("title") or el.get("label") or "").split())


def tip(task: str, table, lines: list) -> str | None:
    for r in lines:
        el = r.element
        if r.ok and r.verb == "el_press" and el is not None and el.get("role") in _BUTTONS:
            name = _name(el)
            if _TOGGLE.match(name):
                return NOTE.format(name=name)
    return None
