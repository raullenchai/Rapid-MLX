"""Executor: runs validated commands as OS input (live) or prints them (dry-run)."""

from __future__ import annotations

import asyncio
import sys
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable

from ..clock import SessionClock
from ..commands import ELEMENT_VERBS, Command
from ..safety.killswitch import KillSwitch
from ..types import Frame
from .events import HeldState, OSEvent, plan_events, release_all
from .keys import KEY_CODES
from .mapping import Mapping

INPUT_VERBS = {"move", "click", "double", "drag", "scroll", "type", "press", "hold", "release", "wait"}


def type_refusal(n: int, limit: int) -> str | None:
    """Why a type line of `n` characters is refused where one line types at
    most `limit`, else None."""
    if n <= limit:
        return None
    return (
        f"type of {n} characters refused: this computer types at most {limit} characters in one "
        f"type line. Nothing was typed. Split the text into type lines of at most {limit} characters each."
    )


@dataclass
class ExecResult:
    command: Command
    events: list[OSEvent] = field(default_factory=list)
    posted_t: float | None = None  # session time the last OS event was posted
    # A remote client's own clock when it posted the input (its ack's `at`),
    # comparable with frames' `captured`; None for local input.
    posted_client_t: float | None = None
    injected: bool = False
    error: str | None = None
    # The input went out but its effect could not be confirmed or ruled out
    # (a remote client's ack with observed.confirm "unconfirmed"): neither ok
    # nor failed, so the planner checks the screen instead of repeating it.
    unconfirmed: bool = False
    opened_app: str | None = None
    # A remote client's AX read-back for the line (its ack's "observed"):
    # untrusted app text, read only by the safety gate and the brain.
    observed: dict | None = None
    # What an `open` opened, as the client reports it: app | folder | url | draft.
    opened_kind: str | None = None
    # How a remote client acted (its observed.via: pid-events, ax-press, ...).
    via: str | None = None
    # A type line the client sent but could not read back to show the text
    # arrived (observed.verified false): its observed.unverified code. Never
    # proof that the text is there (public #3454).
    unverified: str | None = None
    # The text the agent's own copy chord put on the clipboard, as the client
    # reported it (capped at MAX_COPIED_CHARS). Kept out of `observed`, which
    # test traces log; read only by the written done check (done_proof).
    copied_text: str | None = None
    # A remote client's refusal: its observed.detail, at most 200 characters
    # (untrusted text, read only by the brain to tell refusals apart).
    refusal_detail: str | None = None


MAX_COPIED_CHARS = 500


def take_copied_text(verb: str, observed: Any) -> str | None:
    """Takes the copied clipboard text out of a client's observed fields
    (it is never kept there: test traces log them) and returns it, capped at
    MAX_COPIED_CHARS, for a press line; anything else gives None."""
    copied = observed.pop("copied_text", None) if isinstance(observed, dict) else None
    if verb != "press" or not isinstance(copied, str) or not copied.strip():
        return None
    return copied[:MAX_COPIED_CHARS]


class Executor:
    def __init__(self, backend, clock: SessionClock, killswitch: KillSwitch | None = None, live: bool = False):
        self.backend = backend
        self.clock = clock
        self.killswitch = killswitch or KillSwitch()
        self.live = live
        self.user_event_count: Callable[[], int] | None = None
        self.held = HeldState()
        # Where the last posted pointer event went, and where the held mouse
        # button went down: release_all lets go there.
        self.pointer: tuple[float, float] | None = None
        self.pressed_at: tuple[float, float] | None = None
        self.release_errors: list[str] = []

    async def execute(self, cmd: Command, frame: Frame | None) -> ExecResult:
        res = ExecResult(cmd)
        if cmd.verb in ELEMENT_VERBS:
            # Only a client that sent the element table can act on its ids.
            res.error = "element commands need a client with an element table"
            return res
        if cmd.verb == "open" and self.live:
            # Opening apps and folders is done by the Freefall app client.
            res.error = "open needs the Freefall app client"
            return res
        if cmd.verb == "copy" and self.live:
            res.error = "copy needs the Freefall app client"
            return res
        if cmd.verb not in INPUT_VERBS:
            res.posted_t = self.clock.now()
            return res
        limit = getattr(self.backend, "max_type_chars", None)
        if cmd.verb == "type" and limit is not None:
            # A backend that types one character at a time (Windows, public
            # #1260) takes at most `limit` per line, as the Windows client.
            # The brain refuses such a line first (Brain.refuses) and goes on;
            # this is the backstop for any other caller.
            res.error = type_refusal(len(cmd.args.get("text", "")), limit)
            if res.error:
                return res
        try:
            mapping = Mapping.for_frame(frame) if frame is not None else None
            res.events = plan_events(cmd, mapping, deepcopy(self.held))
        except Exception as exc:
            res.error = str(exc)
            return res
        try:
            await self._post_events(res)
        except BaseException:
            self.release_all()
            raise
        if res.error:
            self.release_all()
        res.posted_t = self.clock.now()
        res.injected = self.live and res.error is None
        return res

    async def _post_events(self, res: ExecResult) -> None:
        if sys.platform == "win32" and res.command.verb in {"press", "hold"} and not self.killswitch.stopped:
            # Check the whole shortcut first. Pressing and releasing Win alone can open Start.
            from .windows import virtual_key

            # A key Windows cannot press fails the line like a stop does: nothing
            # posted, and the run stops with the reason instead of an error.
            try:
                for ev in res.events:
                    if ev.kind == "key_down":
                        virtual_key(ev.key)
            except ValueError as exc:
                res.error = str(exc)
                return

        prev: OSEvent | None = None
        count = self.user_event_count if self.live and res.command.verb == "type" else None
        before = count() if count is not None else 0
        posted = 0
        for index, ev in enumerate(res.events, 1):
            if self.killswitch.stopped:
                res.error = "stopped by kill switch"
                break
            if ev.kind == "sleep":
                await asyncio.sleep(ev.ms / 1000.0)
                continue
            if self.live and prev is not None and prev.kind == "mouse_move" and ev.kind == "mouse_down":
                await asyncio.sleep(0.015)  # let the target see hover before the press
            if self.killswitch.stopped:
                res.error = "stopped by kill switch"
                break
            self.backend.post(ev)
            posted = index
            if self.live and ev.kind == "unicode":
                # Backends pace each chunk synchronously. Let queued stops run
                # before the next chunk or a following command such as Enter.
                await asyncio.sleep(0)
                if self.killswitch.stopped:
                    res.error = "stopped by kill switch"
                    break
                if count is not None and count() != before:
                    res.error = "typing interrupted by user input"
                    break
            if ev.kind == "key_down" and ev.key not in self.held.keys:
                self.held.keys.append(ev.key)
            elif ev.kind == "key_up" and ev.key in self.held.keys:
                self.held.keys.remove(ev.key)
            elif ev.kind == "mouse_down":
                self.held.button = ev.button
                # `hold mouse` goes down where the last move left the pointer.
                self.pressed_at = (ev.x, ev.y) if ev.x is not None and ev.y is not None else self.pointer
            elif ev.kind == "mouse_up":
                self.held.button = None
                self.pressed_at = None
            if ev.x is not None and ev.y is not None:
                self.pointer = (ev.x, ev.y)
            prev = ev
        if self.live and res.error:
            # The CLI reports these events as posted. Omit the unsent tail.
            del res.events[posted:]

    def release_all(self) -> list[OSEvent]:
        """Let go of every held key and button: Esc twice, a stop, a failed
        line, a lost screen or the end of a run. A held mouse button is
        dragged back to where it went down and let go there, since a button
        fires where it is released. Posts even after the kill switch: it only
        lets go. A `release all` line from the planner is planned like any
        line and lets go where the pointer is.

        Only events that post without error are returned and cleared from
        `self.held`; failures are recorded in `self.release_errors` while
        still attempting the remaining held inputs."""
        self.release_errors = []
        # A key name with no key code has nothing to let go of (public #2582):
        # forget it, so a retry is not stuck on it.
        self.held.keys = [k for k in self.held.keys if k in KEY_CODES]
        back = self.pressed_at if self.held.button else None
        evs = release_all(deepcopy(self.held))
        if back is not None:
            x, y = back
            evs = [OSEvent("mouse_drag", x, y, button=evs[0].button)] + [
                OSEvent("mouse_up", x, y, button=e.button) if e.kind == "mouse_up" else e for e in evs
            ]
        posted: list[OSEvent] = []
        for ev in evs:
            try:
                self.backend.post(ev)
            except Exception as exc:
                self.release_errors.append(f"{ev.describe()}: {exc}")
                continue
            posted.append(ev)
            if ev.kind == "mouse_drag" and back is not None:
                self.pointer = back
            elif ev.kind == "mouse_up":
                self.held.button = None
                self.pressed_at = None
            elif ev.kind == "key_up" and ev.key in self.held.keys:
                self.held.keys.remove(ev.key)
        return posted
