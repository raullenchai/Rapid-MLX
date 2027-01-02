"""Well-known sites an instant `open <name>` may mean when no app has that
name ("open YouTube" for the website).

A fixed, curated table: a name maps to the https root of its site, and
nothing else. The host is never derived from the name, a name not listed
gets no site, and no path, search or download page is ever made from it.
Used only after an instant open found no app or folder by that name
(Session.run_instant); a planner's own `open` after a name not found keeps
the full link block (SessionBrain.refuses_link_after_not_found).
"""

from __future__ import annotations

import re

# Keep it short: each entry is a name people say for the site itself.
SITES = {
    "youtube": "https://youtube.com",
    "github": "https://github.com",
    "gmail": "https://mail.google.com",
    "google drive": "https://drive.google.com",
    "google docs": "https://docs.google.com",
    "google maps": "https://maps.google.com",
    "wikipedia": "https://wikipedia.org",
    "reddit": "https://reddit.com",
    "linkedin": "https://linkedin.com",
}

_LEAD = re.compile(r"^(?:the\s+)")
_TAIL = re.compile(r"\s+(?:website|web\s+site|site)$")


def site_for(name: str) -> str | None:
    """The https root for `name` when the table lists it ("YouTube",
    "the GitHub website"), else None."""
    if not isinstance(name, str):
        return None
    key = " ".join(name.strip().strip("\"'“”‘’").lower().split())
    key = _TAIL.sub("", _LEAD.sub("", key))
    return SITES.get(key)
