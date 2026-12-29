# SPDX-License-Identifier: Apache-2.0
"""Equal treatment of the sessions that share one engine.

The GPU does one of two things at a time: a decode round, which gives every
writing session one token, or a prompt chunk, which advances one reading
session. Two standard rules decide between them, from measured time and prompt
length only, so nothing here depends on the Mac or the model:

* Writing or reading: deficit round robin over measured GPU time. A prompt
  chunk puts the writers in credit for one equal part per session, and decode
  rounds spend that credit before the next chunk runs.
* Whose prompt: fair queueing. ``clock`` counts the tokens each reading session
  would have had if all of them were read side by side. The prompt that would
  finish first that way is read first, which gets every session to its first
  token as early as side-by-side reading would, or earlier.
"""

from __future__ import annotations

# Widest split between writing and reading sessions, either way: neither a long
# queue nor a full batch may leave the other side almost no time.
SHARE_LIMIT = 4


def decode_share(writing: int, reading: int) -> float:
    """Decode time owed per second of reading: one equal part per session."""
    ratio = writing / max(1, reading)
    return min(SHARE_LIMIT, max(1 / SHARE_LIMIT, ratio))


class FairShare:
    """What the writing sessions are owed, and how far fair reading has got."""

    def __init__(self) -> None:
        self.owed_s = 0.0
        self.clock = 0.0

    def finish(self, start: float, tokens: int) -> float:
        """When a prompt of ``tokens`` that joined at ``start`` is due."""
        return start + max(1, tokens)

    def read(self, tokens: int, seconds: float, share: float, reading: int) -> None:
        """Account for one prompt chunk."""
        self.clock += tokens / max(1, reading)
        # What the last round ran over is carried, so shares hold over time.
        self.owed_s += seconds * share

    def wrote(self, seconds: float) -> None:
        """Account for one decode round that kept a prompt chunk waiting."""
        if self.owed_s > 0:
            self.owed_s -= seconds

    def settle(self) -> None:
        """Forget the balance: one of the two sides has nothing to do."""
        self.owed_s = 0.0
