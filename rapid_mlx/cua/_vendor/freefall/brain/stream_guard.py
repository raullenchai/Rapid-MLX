"""Run each streamed line once.

A planner's reply reaches the brain as text deltas, and the brain runs each
command line as soon as it is complete. Transports can hand over the same text
twice: a chunk delivered again, chunks out of order, a reconnect or a retried
turn that starts the reply over. Without a guard the parser would see
`click 10 20` twice and click twice.

Providers that can see repeats yield `providers.base.Delta`s (text plus its
offset in the reply and the attempt it belongs to). `StreamGuard` turns them
back into the reply's text, in order and once:

- a chunk the brain already has (same offset, same text) is dropped;
- a chunk that arrives ahead of a gap waits until the gap is filled;
- a new attempt passes on only the text beyond what already ran, after
  checking that it starts with that text. A new attempt that disagrees with
  lines that already ran is a different plan: the guard says so
  (`diverged`) and the turn stops, so the planner looks at the screen again
  instead of running half of two plans.

Plain `str` deltas carry no position and pass through unchanged: the model
may write the same line twice on purpose (scroll down, then scroll down).
"""

from __future__ import annotations

from ..providers.base import Delta

MAX_PENDING = 256  # chunks waiting for a gap; beyond this the stream is broken


class StreamGuard:
    def __init__(self) -> None:
        self.text = ""  # what was passed on: the reply as the parser sees it
        self.attempt = 0
        self._got = ""  # this attempt's text, contiguous from offset 0
        self._pending: dict[int, str] = {}  # offset -> text, ahead of a gap
        self.repeats = 0  # chunks dropped as already seen
        self.reordered = 0  # chunks that waited for an earlier one
        self.restarts = 0  # attempts after the first
        self.diverged: str | None = None  # why the stream cannot be trusted

    @property
    def missing(self) -> int:
        """Chunks still waiting for a gap that was never filled."""
        return len(self._pending)

    def feed(self, chunk: str) -> str:
        """The new text to pass on ("" when the chunk adds nothing yet)."""
        if self.diverged is not None:
            return ""
        if not isinstance(chunk, Delta):
            self._got += chunk
            return self._emit()
        if chunk.attempt < self.attempt:
            self.repeats += 1  # a late chunk from an attempt that was replaced
            return ""
        if chunk.attempt > self.attempt:
            self.attempt = chunk.attempt
            self.restarts += 1
            self._got = ""
            self._pending.clear()
        o, s = chunk.offset, str(chunk)
        if o < 0:
            return self._stop("a chunk with a negative offset")
        end = o + len(s)
        have = len(self._got)
        if end <= have:
            if self._got[o:end] != s:
                return self._stop("the same part of the reply arrived with different text")
            self.repeats += 1
            return ""
        if o > have:
            if self._pending.get(o, s) != s:
                return self._stop("the same part of the reply arrived with different text")
            if o in self._pending:
                self.repeats += 1
                return ""
            if len(self._pending) >= MAX_PENDING:
                return self._stop("too many chunks out of order")
            self._pending[o] = s
            self.reordered += 1
            return ""
        if self._got[o:] != s[: have - o]:
            return self._stop("the same part of the reply arrived with different text")
        self._got += s[have - o :]
        self._drain()
        return self._emit()

    def _drain(self) -> None:
        while self._pending:
            have = len(self._got)
            ready = [o for o in self._pending if o <= have]
            if not ready:
                return
            for o in sorted(ready):
                s = self._pending.pop(o)
                if o + len(s) <= len(self._got):
                    if self._got[o : o + len(s)] != s:
                        self._stop("the same part of the reply arrived with different text")
                        return
                    continue
                if self._got[o:] != s[: len(self._got) - o]:
                    self._stop("the same part of the reply arrived with different text")
                    return
                self._got += s[len(self._got) - o :]

    def _emit(self) -> str:
        """The part of this attempt beyond what already ran, once this
        attempt agrees with everything that ran."""
        if self.diverged is not None:
            return ""
        n = len(self.text)
        if len(self._got) <= n:
            if self.text[: len(self._got)] != self._got:
                return self._stop("the model started its reply over with different lines")
            return ""
        if self._got[:n] != self.text:
            return self._stop("the model started its reply over with different lines")
        new = self._got[n:]
        self.text = self._got
        return new

    def _stop(self, why: str) -> str:
        self.diverged = why
        self._pending.clear()
        return ""
