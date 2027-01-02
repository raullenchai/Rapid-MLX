"""Thread-safe ring buffer of timestamped frames with async waiting."""

from __future__ import annotations

import asyncio
import math
import threading
from collections import deque
from typing import Any

from ..types import Frame


# How long _settle waits for a frame's metadata (and its `captured`) after the JPEG.
META_GRACE_S = 0.05


class FrameRing:
    def __init__(self, size: int = 8):
        self._frames: deque[Frame] = deque(maxlen=size)
        self._lock = threading.Lock()
        self._waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self._seq = 0
        self.last_changed_t: float | None = None
        # Counts frames marked changed. Unlike last_changed_t it never ties
        # with a clock reading taken just before (coarse clocks on Windows).
        self.changes = 0
        # True once any frame in this ring received `media.frame.meta`, meaning
        # the client sends split JPEG + meta messages rather than JPEG-only.
        self._saw_meta = False

    def push(self, frame: Frame, *, seq: int | None = None) -> Frame:
        with self._lock:
            self._seq = self._seq + 1 if seq is None else seq
            frame.seq = self._seq
            self._frames.append(frame)
            if frame.meta.get("meta_received"):
                self._saw_meta = True
            if frame.changed:
                self.last_changed_t = frame.t
                self.changes += 1
            waiters = self._take_waiters()
        self._wake(waiters)
        return frame

    def notify(self) -> None:
        """Wake readers after a kept frame changed in place (its metadata arrived
        after the pixels): a predicate may match it now without a new push."""
        with self._lock:
            if not self._saw_meta and any(f.meta.get("meta_received") for f in self._frames):
                self._saw_meta = True
            waiters = self._take_waiters()
        self._wake(waiters)

    def _take_waiters(self) -> set[tuple[asyncio.AbstractEventLoop, asyncio.Event]]:
        # Under the lock. Coalesce a burst until each reader has rescanned the ring.
        waiters, self._waiters = self._waiters, set()
        return waiters

    @staticmethod
    def _wake(waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]]) -> None:
        # Capture can run on a worker thread. Wake each reader on its own loop.
        for loop, ready in waiters:
            try:
                loop.call_soon_threadsafe(ready.set)
            except RuntimeError:
                if not loop.is_closed():
                    raise

    def latest(self, n: int = 1) -> list[Frame]:
        with self._lock:
            return list(self._frames)[-n:] if n > 0 else []

    def newest(self) -> Frame | None:
        with self._lock:
            return self._frames[-1] if self._frames else None

    @property
    def seq(self) -> int:
        return self._seq

    def changed_after(self, t: float) -> Frame | None:
        """First kept frame marked changed with capture time > t."""
        with self._lock:
            for f in self._frames:
                if f.changed and f.t > t:
                    return f
        return None

    async def wait_for(self, predicate, timeout: float, poll: float | None = None) -> Frame | None:
        """Wait for a matching frame. Pass poll for predicates that can change without a push."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            with self._lock:
                for f in self._frames:
                    if predicate(f):
                        return f
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return None
                if poll is None:
                    # Register under the scan lock so a frame cannot arrive in the gap.
                    ready = asyncio.Event()
                    self._waiters.add((loop, ready))
            if poll is not None:
                await asyncio.sleep(min(poll, remaining))
                continue
            try:
                async with asyncio.timeout_at(deadline):
                    await ready.wait()
            except TimeoutError:
                # A push may have won the lock just before the timeout callback.
                # Scan once more against the same deadline.
                continue
            finally:
                with self._lock:
                    self._waiters.discard((loop, ready))

    async def wait_first(self, timeout: float = 5.0) -> Frame | None:
        return await self.wait_for(lambda f: True, timeout)

    async def wait_next_after(
        self, seq: int, t: float, timeout: float, client_t: float | None, *, accepted: Frame | None = None
    ) -> Frame | None:
        """Wait for the newest post-input frame, including an unchanged heartbeat.

        Rechecking an accepted frame can reuse its legacy grace interval.
        """
        loop = asyncio.get_running_loop()
        grace: asyncio.TimerHandle | None = None
        grace_elapsed = False

        def wake() -> None:
            nonlocal grace_elapsed
            grace_elapsed = True
            self.notify()

        def ready(f: Frame) -> bool:
            nonlocal grace
            if f is not self._frames[-1] or f.seq <= seq or not shows_after(f, t, client_t):
                return False
            if client_t is None or _finite_time(f.meta.get("captured")) is not None or f.meta.get("meta_received"):
                return True
            if self._saw_meta:
                return False
            if f is accepted:
                return True
            # One grace interval for a legacy JPEG-only stream, even if a
            # newer frame replaces this one before the timer fires.
            if grace is None and timeout > 0:
                grace = loop.call_later(META_GRACE_S, wake)
            return grace_elapsed

        try:
            return await self.wait_for(ready, timeout)
        finally:
            if grace is not None:
                grace.cancel()

    async def wait_change_after(self, t: float, timeout: float, client_t: float | None = None) -> Frame | None:
        """First frame marked changed that shows the screen after an action.

        `t` is session time (for a client, when its acknowledgement arrived).
        With `client_t`, when the client posted the input on its own clock, a
        frame whose meta carries `captured` (when its pixels were captured, same
        clock) is judged by that instead: such a frame can reach the brain
        before the acknowledgement does, and one captured before the input
        never counts, however late it arrives.

        Clients send a frame's JPEG before its `media.frame.meta`. With
        `client_t`, a frame whose meta has not arrived yet is not judged by its
        arrival time at once: it waits up to META_GRACE_S for `captured`, so a
        late frame captured before the input is not taken in that gap. A client
        that sends no metadata at all only costs that wait."""
        loop = asyncio.get_running_loop()
        seen: dict[int, float] = {}
        timers: dict[int, asyncio.TimerHandle] = {}

        def wake(key: int) -> None:
            timers.pop(key, None)
            self.notify()

        def shows(f: Frame) -> bool:
            if not (f.changed and shows_after(f, t, client_t)):
                return False
            if client_t is None or "captured" in f.meta or f.meta.get("meta_received"):
                return True
            now = loop.time()
            end = seen.setdefault(id(f), now) + META_GRACE_S
            if now >= end:
                return True
            # wait_for wakes on a push only: wake it again when the grace ends,
            # or a client that sends no metadata waits out the whole timeout.
            if id(f) not in timers:
                timers[id(f)] = loop.call_at(end, wake, id(f))
            return False

        try:
            return await self.wait_for(shows, timeout)
        finally:
            for h in timers.values():
                h.cancel()


def _finite_time(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def shows_after(f: Frame, t: float, client_t: float | None) -> bool:
    if client_t is not None:
        captured = _finite_time(f.meta.get("captured"))
        if captured is not None:
            return captured > client_t
        # `captured` is always <= the frame envelope `client_ts`: a strictly
        # earlier envelope cannot show input posted at `client_t`, even before
        # metadata arrives (public #2082). Strict `<` preserves coarse-clock ties.
        client_ts = _finite_time(f.meta.get("client_ts"))
        if client_ts is not None and client_ts < client_t:
            return False
    return f.t > t
