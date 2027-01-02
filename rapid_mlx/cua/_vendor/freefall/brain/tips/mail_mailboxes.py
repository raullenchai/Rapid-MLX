"""mail-004 (a test run, "reply to Bob's kickoff email"): Mail opened on an
account Inbox that read "0 messages" while the sidebar listed another
mailbox with 7 unread, and the planner's first reply asked the user where
the email was. The first turn whose Mail table shows an empty mailbox gets
this note: look in the other mailboxes before asking."""

from __future__ import annotations

import re

from . import app_is

_EMPTY = re.compile(r"^\s*(?:0|no)\s+messages?\s*$", re.I)

NOTE = (
    "Mail: the mailbox shown has no messages. Before you tell the user a message is not there, open the other "
    "mailboxes in the sidebar (press the one with an unread count first, then each account's Inbox) and look "
    "for it there."
)


def tip(task: str, table, lines: list) -> str | None:
    if not app_is(table, "Mail"):
        return None
    for el in table.elements.values():
        if any(isinstance(v := el.get(k), str) and _EMPTY.match(v) for k in ("value", "title", "label")):
            return NOTE
    return None
