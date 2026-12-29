# SPDX-License-Identifier: Apache-2.0
"""Equal treatment of the sessions that share one engine.

The GPU does one of two things at a time: a decode round, which gives every
writing session one token, or a prompt chunk, which advances one reading
session. Two standard rules decide between them, from measured time and prompt
length only, so nothing here depends on the Mac or the model:

* Writing or reading: deficit round robin over measured GPU time. A prompt
  chunk puts the writers in credit, and decode rounds spend that credit before
  the next chunk runs. The writers hold one fixed part together, however many
  they are: a round gives all of them a token at once, while a session that
  reads shows nothing until its whole prompt is done.
* Whose prompt: fair queueing. ``clock`` counts the tokens each reading session
  would have had if all of them were read side by side, and a prompt is due when
  it would have been finished that way. The prompt due first is read first, so
  each is read at most about one chunk later than side by side, mostly earlier.
"""

from __future__ import annotations

# Part of the time that writing sessions get while a prompt is read. A fifth
# keeps text coming, and makes a long prompt take a quarter longer than alone.
WRITING_PART = 0.20
# Decode time owed per second of reading.
DECODE_SHARE = WRITING_PART / (1 - WRITING_PART)
# Least a prompt counts for, in tokens. Reading one token takes a whole pass
# through the model, which costs about as much as a full row of matmul tiles.
LEAST_COST = 32


class FairShare:
    """What the writing sessions are owed, and how far fair reading has got."""

    def __init__(self) -> None:
        self.owed_s = 0.0
        # The last decode-only round: the most that can be run over.
        self._round_s = 0.0
        self.clock = 0.0
        # Sessions that side-by-side reading would not have finished yet. One
        # whose prompt was in fact read earlier stays until its time comes.
        self._due: dict[str, float] = {}

    def join(self, session: str, start: float, tokens: int) -> float:
        """When a prompt of ``tokens`` that arrived at ``start`` is due."""
        self._due[session] = due = start + max(LEAST_COST, tokens)
        return due

    def leave(self, session: str) -> None:
        """Drop a session that gave up."""
        self._due.pop(session, None)

    def read(
        self,
        tokens: int,
        seconds: float,
        share: float,
        ended: int = 0,
        wrote_s: float = 0.0,
    ) -> None:
        """Account for one prompt chunk, with which ``ended`` prompts were done.

        ``wrote_s`` is the decode round that ran just before it.
        """
        # What the last round ran over is carried, so shares hold over time. No
        # more than one round is: where a round is worth more than a chunk's
        # credit, the difference would pile up.
        over = max(self._round_s, wrote_s)
        self.owed_s = max(self.owed_s, -over) - wrote_s + seconds * share
        left = float(max(tokens, LEAST_COST * ended))
        for session, due in sorted(self._due.copy().items(), key=lambda i: i[1]):
            step = max(0.0, due - self.clock)
            if step * len(self._due) > left:
                self.clock += left / len(self._due)
                return
            left -= step * len(self._due)
            self.clock += step
            self.leave(session)

    def wrote(self, seconds: float) -> None:
        """Account for one decode round that kept a prompt chunk waiting."""
        if self.owed_s > 0:
            self.owed_s -= seconds
            self._round_s = seconds

    def settle(self) -> None:
        """Forget the balance: one of the two sides has nothing to do."""
        self.owed_s = self._round_s = 0.0
