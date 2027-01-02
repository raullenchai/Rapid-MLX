"""real-026 (two test runs, "search this site for new york"): the
search ran on the first or second turn (the address field read
search.html?q=new+york) and the page emptied its own search field. The
planner never saw that: it pressed Search and the field eight more times,
typed the words again, and a last empty search changed the address. The
table proof refused its early done each turn ("the last turn ran a click
line", "a typed field does not hold the typed text").

When the address field proves the asked search (table_proof.search_proved:
a search-only task, its words typed and submitted, a new results address on
the right host whose query holds them), the planner is told once. The note
only informs: the done the planner then writes is judged as every done is
(the done check's own search proof, else step_done)."""

from __future__ import annotations

from .. import table_proof

NOTE = (
    "The address field now shows a results address whose query holds the words you searched for: the search "
    "ran (many pages empty their own search field after a search). If the search was the whole task, write "
    "done now; do not type the words or press Search again."
)


def tip(task: str, table, lines: list) -> str | None:
    start = next((r.table for r in sorted(lines, key=lambda r: r.turn) if r.table is not None), None)
    if start is None:
        return None
    rows_after = list(table.elements.values())
    if table_proof.search_proved(task, lines, rows_after, list(start.elements.values())):
        return NOTE
    return None
