"""How wide text is on a terminal.

`len()` counts code points; a terminal counts columns. A CJK character or an
emoji takes two, a combining mark none, so anything padded with `len()` goes
crooked the first time a command, an app name or a model name is not ASCII: in
the timing table the numbers then sit under the wrong heading, which reads as
the wrong number.

A zero-width joiner sequence (a family emoji, a flag) counts its parts here
rather than as the one glyph a terminal draws. Nothing Freefall prints is
built from those.
"""

from __future__ import annotations

import unicodedata

_WIDE = frozenset({"W", "F"})
_ZERO = frozenset({"Mn", "Me", "Cf"})


def display_width(text: str) -> int:
    """The columns `text` takes on a terminal."""
    width = 0
    for ch in text:
        if unicodedata.category(ch) in _ZERO:
            continue
        width += 2 if unicodedata.east_asian_width(ch) in _WIDE else 1
    return width


def truncate(text: str, width: int, ellipsis: str = "...") -> str:
    """`text` cut to `width` columns, ending in `ellipsis` when it was cut."""
    if display_width(text) <= width:
        return text
    keep = width - display_width(ellipsis)
    kept: list[str] = []
    used = 0
    for ch in text:
        step = display_width(ch)
        if used + step > keep:
            break
        kept.append(ch)
        used += step
    return "".join(kept) + ellipsis


def pad(text: str, width: int, align: str = "<") -> str:
    """`text` padded with spaces to `width` columns."""
    fill = max(0, width - display_width(text))
    if align == ">":
        return " " * fill + text
    if align == "^":
        left = fill // 2
        return " " * left + text + " " * (fill - left)
    return text + " " * fill
