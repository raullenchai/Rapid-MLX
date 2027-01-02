"""Built-in app notes: one short line for the planner, given once per task
on the first turn whose element table shows the case the note is for (the
app in front, and what its rows say).

Each module in this package is one note and can be removed alone: it
defines `tip(task, table, lines) -> str | None`, where `table` is this
turn's element table (never None) and `lines` the action lines this task
ran (table_proof.Ran, oldest first). A note is planner text only: the gate,
confirmations and modes never read it, and a note never writes or keeps a
done (step_done and the table proof judge a done as before).
"""

from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType
from typing import Iterable


def app_is(table, name: str) -> bool:
    """The table is read from the app called `name` (case and a trailing
    .app do not matter; "Notes" is not "Stickies Notes")."""
    app = " ".join(str(getattr(table, "app", "") or "").lower().removesuffix(".app").split())
    return app == name.lower()


def _load() -> list[ModuleType]:
    # The helpers above are defined first: the note modules import them.
    found = sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name)
    return [importlib.import_module(f"{__name__}.{m.name}") for m in found if not m.name.startswith("_")]


MODULES = _load()


def due(task: str | None, table, lines: Iterable, given: set) -> list[str]:
    """The notes this turn gets: each module's text when its case shows and
    it was not given for this task yet (`given` holds (task, module) pairs
    and is updated). A note that raises is skipped: a bug in a note never
    ends the run."""
    if table is None:
        return []
    task = task or ""
    ran = list(lines)
    out = []
    for mod in MODULES:
        key = (task, mod.__name__)
        if key in given:
            continue
        try:
            text = mod.tip(task, table, ran)
        except Exception:
            continue
        if text:
            given.add(key)
            out.append(text)
    return out
