"""Read an answer from the terminal without the keys typed before it.

Keys that reached the terminal before a prompt opened (the agent typing
while the terminal was in front, or the user typing ahead) wait in the
terminal's input buffer. Read as they are, a waiting `y` and Return would
answer the next confirmation without the user ever seeing it. Every
terminal prompt reads through `ask_line`, which discards them first.
"""

from __future__ import annotations

import sys

# A held key repeats; never spin forever draining the Windows console.
_MAX_DRAIN = 65536


def discard_typeahead(stream=None) -> None:
    """Discard the keys waiting in the terminal input buffer of `stream`
    (stdin by default). Does nothing when it is not a terminal: piped input
    is read as before. Raises when the flush fails, so the caller can refuse
    instead of reading keys that may have been typed before the prompt."""
    stream = sys.stdin if stream is None else stream
    if stream is None or not stream.isatty():
        return
    if sys.platform == "win32":
        import msvcrt

        for _ in range(_MAX_DRAIN):
            if not msvcrt.kbhit():
                return
            msvcrt.getwch()
        raise OSError("console input kept arriving while discarding it")
    import termios

    termios.tcflush(stream.fileno(), termios.TCIFLUSH)


def ask_line(prompt: str) -> str:
    """`input(prompt)` that never reads keys typed before the prompt opened.
    A failed flush raises, never returns an answer."""
    discard_typeahead()
    return input(prompt)
