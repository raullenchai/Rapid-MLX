"""Act or wait: one decision per step in place of fixed waits.

The loop used to wait a fixed time after acting: until the first changed
frame or app_response_timeout_s (`_settle`). Each step now makes one
act-or-wait decision, again on every new frame and whenever the screen has
been still for `quiet_s`:

  wait while the screen is still changing: a changed frame in the last
       `quiet_s` that is not a caret or an area that was already changing
       before the action (a video, a ticker);
  wait while a page or app is loading, a dialog or sheet is opening, or
       another agent or model is still acting, with a probability at or
       above `threshold`;
  wait once more (one recheck) when one of those is unsettled, between
       UNSURE and `threshold`;
  act otherwise.

The questions come from a judge (`WaitJudge`):

  LocalJudge     cheap local signals only: a busy indicator in the
                 accessibility table, a small spinner-shaped area that keeps
                 changing, a window that appeared less than OPEN_S ago, and
                 the caller's own "another agent is acting" flag.
  DecisionJudge  one decider request with three predicate questions on the
                 newest frame (decide/base.py: page_loading, sheet_opening,
                 agent_acting), through the same Decider interface as every
                 other decision. Stubbed in tests (FakeDecider).

Both use the same frame-diff test for "still changing"; it is free. The
loop settles with LocalJudge, and asks the same three questions alongside
the step_done check it already makes while the next turn is planned
(Brain._early_done): no added wait, and a page that is still loading holds
that turn's lines until it is ready (`wait_reason`).

A hard upper bound ends every step: react_s plus SETTLE_EXTRA_S after a
turn, MS for a planner's `wait MS` line. A wrong "wait" costs at most that,
never a hung task. A stop (Esc twice) ends a wait within STOP_POLL_S. A step
that needs a reaction (after a click or a Return, for the no-change check
of public #624) first waits for one as before, at most `react_s`.

A `wait MS` line ends early only when every line after it is known and
none aims at a screen point or a key (`may_end_early`): a pixel click or a
key after a wait gets the full wait, as the planner asked.

`StepPlan` is the pure part (no clock, no I/O), so the benchmark in
scripts/bench_wait.py drives exactly the rules the loop uses on a virtual
timeline.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Protocol

from ..capture.ring import shows_after
from ..decide import base as dq
from ..elements import SECURE_ROLES
from ..types import Frame

# No real change for this long: the screen stopped moving. More than one
# frame interval at the CLI's 4 fps, so a still screen is not mistaken for a
# gap between two frames of an animation.
QUIET_S = 0.3
# A window or sheet that appeared this recently may still be sliding in.
OPEN_S = 0.35
# After a turn, the screen gets at most this long past the reaction window
# (app_response_timeout_s, 1.5 s) to settle: a step that judges "wait" (a
# page loading, a sheet sliding in) costs at most 1 s more than before, so
# p95 per step moves by at most this much, and only on such steps.
SETTLE_EXTRA_S = 1.0
# A judge's probability at or above this means wait; below UNSURE means no.
WAIT_THRESHOLD = 0.7
UNSURE = 0.3
# A change this thin (px) is a caret or a focus ring, not the screen moving.
CARET_PX = 4
# A changed area this small and square, changing again at the same place, is
# a spinner or a progress indicator.
SPINNER_SHARE = 0.01
SPINNER_REPEATS = 3
# Accessibility roles of busy and progress indicators (macOS, Windows, Linux).
BUSY_ROLES = {"AXBusyIndicator", "AXProgressIndicator", "progress bar", "progressbar", "busy"}

# A stop (Esc twice) ends a wait within this long, even with no new frame.
STOP_POLL_S = 0.05
# A planner's `wait MS` line: a still screen ends it early only after two
# changes and this long without one (or a quarter of MS, if shorter).
WAIT_LINE_QUIET_S = 0.6
# Semantic wait (`wait_for "text"` / `wait_gone "text"`): bounded at 5 s.
SEMANTIC_WAIT_MAX_S = 5.0
SEMANTIC_WAIT_POLL_S = 0.05
SEMANTIC_TEXT_FIELDS = ("title", "label", "placeholder", "value", "help", "dialog")


def table_has_text(table, query: str) -> bool:
    """Case-insensitive substring check over visible non-secure elements of
    `table`. Password fields (`SECURE_ROLES`) are never searched."""
    needle = " ".join(str(query).split()).casefold()
    if not needle or table is None:
        return False
    els = getattr(table, "elements", None)
    if not isinstance(els, dict):
        return False
    for el in els.values():
        if not isinstance(el, dict) or el.get("role") in SECURE_ROLES:
            continue
        for key in SEMANTIC_TEXT_FIELDS:
            val = el.get(key)
            if isinstance(val, str) and needle in " ".join(val.split()).casefold():
                return True
    return False


QUESTIONS = ("loading", "opening", "other_acting")


@dataclass
class Signals:
    """One judge's answers: a probability per question, None when it cannot tell."""

    loading: float | None = None
    opening: float | None = None
    other_acting: float | None = None
    asks: int = 0  # decider requests this look made
    cost_s: float = 0.0  # what the look took (the bench adds it to its virtual clock)

    def items(self) -> list[tuple[str, float | None]]:
        return [(q, getattr(self, q)) for q in QUESTIONS]


@dataclass
class View:
    """What a judge sees: the step started at `since` (session clock), `now`,
    every frame in the ring (oldest first), the element table for the newest
    frame (None when there is none), and whether the caller knows of another
    agent or model acting right now."""

    since: float
    now: float
    frames: Sequence[Frame]
    table: object | None = None
    other_acting: bool = False
    # Read once when the step starts (ActOrWait.wait): the ring keeps only a
    # few frames, so the ones from before the action can be gone later on.
    # None: work them out from `frames`.
    churn: list[list] | None = None
    before: Frame | None = None
    deadline: float | None = None  # when the step's cap ends (a judge's request may not outlast it)
    # The client's own clock when it posted the action (ring.shows_after): a
    # frame captured after it shows the action even when it arrived first.
    client_t: float | None = None

    def newest(self) -> Frame | None:
        return self.frames[-1] if self.frames else None

    def after(self, f: Frame) -> bool:
        """Frame `f` shows the screen after the step's action."""
        return shows_after(f, self.since, self.client_t)

    def churn_areas(self) -> list[list]:
        return self.churn if self.churn is not None else churn_areas(self.frames, self.since, self.client_t)

    def frame_before(self) -> Frame | None:
        if self.before is not None:
            return self.before
        before = [f for f in self.frames if not self.after(f)]
        return before[-1] if before else None


class WaitJudge(Protocol):
    name: str
    recheck_s: float  # after a "wait" on a still screen, look again this soon at the latest

    async def look(self, view: View) -> Signals: ...


def _rect(f: Frame) -> list | None:
    """The changed area the client reported, [] for none, None when unknown."""
    r = f.meta.get("changed_rect")
    if isinstance(r, list) and (not r or (len(r) == 4 and all(isinstance(v, (int, float)) for v in r))):
        return r
    return None


def _inside(r: list, area: list, margin: float = 8) -> bool:
    x, y, w, h = r
    ax, ay, aw, ah = area
    return x >= ax - margin and y >= ay - margin and x + w <= ax + aw + margin and y + h <= ay + ah + margin


def _caret(r: list) -> bool:
    return min(r[2], r[3]) <= CARET_PX


def churn_areas(frames: Sequence[Frame], since: float, client_t: float | None = None) -> list[list]:
    """Areas that kept changing on their own before the step started (before
    the action), such as a video or a ticker: a change inside one later is not
    the app reacting. An area counts once it changed at least twice at the
    same place; one change (the previous action's own reaction) does not,
    and neither does an area covering half the frame or more."""
    rects = [
        r
        for f in frames
        if not shows_after(f, since, client_t)
        and f.changed
        and (r := _rect(f))
        and not _caret(r)
        and r[2] * r[3] < 0.5 * f.width * f.height
    ]
    return [r for i, r in enumerate(rects) if any(_inside(r, o) or _inside(o, r) for o in rects[:i])]


def real_changes(view: View) -> list[Frame]:
    """Changed frames after `since` that move the screen: not a caret, not an
    area that was already changing before the step. A frame without a
    reported area always counts (a client that reports none), and so
    does one whose area the client reported as empty while its pixels differ
    (a heartbeat that already shows the action's result)."""
    churn = view.churn_areas()
    out = []
    for f in view.frames:
        if not f.changed or not view.after(f):
            continue
        r = _rect(f)
        if r and (_caret(r) or any(_inside(r, a) for a in churn)):
            continue
        out.append(f)
    return out


def changing_until(view: View, quiet_s: float) -> float | None:
    """When the screen counts as still again (session time), or None when it
    already is: the newest real change plus `quiet_s`."""
    changes = real_changes(view)
    if not changes:
        return None
    still_at = changes[-1].t + quiet_s
    return still_at if still_at > view.now else None


def _small_square(f: Frame) -> list | None:
    r = _rect(f)
    if not r or _caret(r) or r[2] * r[3] > SPINNER_SHARE * f.width * f.height or not 0.5 <= r[2] / r[3] <= 2:
        return None
    return r


def _spinner(view: View) -> bool:
    """The newest change is a small, square area that changed at the same
    place SPINNER_REPEATS times in the last second, all after the action: a
    spinner or a progress ring still turning. (A hover then a press highlight
    on a small button is two changes, one of them often before the action.)"""
    recent = [f for f in view.frames if f.changed and _rect(f) and f.t > view.now - 1.0 and view.after(f)]
    if not recent or (r := _small_square(recent[-1])) is None:
        return False
    same = sum(1 for f in recent if (o := _small_square(f)) is not None and (_inside(o, r) or _inside(r, o)))
    return same >= SPINNER_REPEATS


def _overlaps(a: list, b: list) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def _busy_table(view: View) -> bool:
    """A busy or progress indicator in the accessibility table that is moving:
    the screen changed where it is, after the action, in the last second. A
    still one (a storage bar, a finished download) is no reason to wait. The
    table must be read for the newest frame."""
    table, newest = view.table, view.newest()
    els = getattr(table, "elements", None)
    if not isinstance(els, dict) or newest is None or getattr(table, "frame_seq", newest.seq) < newest.seq:
        return False
    moved = [r for f in view.frames if f.changed and f.t > view.now - 1.0 and view.after(f) and (r := _rect(f))]
    for el in els.values():
        if not (isinstance(el, dict) and el.get("role") in BUSY_ROLES):
            continue
        box = [el.get(k) for k in ("x", "y", "w", "h")]
        if all(isinstance(v, (int, float)) for v in box) and any(_overlaps(box, r) for r in moved):
            return True
    return False


def _window_opened(view: View) -> bool:
    """The newest frame shows another window count than the frame before the
    step, and arrived less than OPEN_S ago: it may still be animating in."""
    before = view.frame_before()
    newest = view.newest()
    if before is None or newest is None or not view.after(newest):
        return False
    w0, w1 = before.meta.get("windows"), newest.meta.get("windows")
    if w0 is None or w1 is None or w0 == w1:
        return False
    return view.now - newest.t < OPEN_S


class LocalJudge:
    """Approach (a): signals the brain already has, no model call."""

    name = "local"

    def __init__(self, recheck_s: float = QUIET_S):
        self.recheck_s = recheck_s

    async def look(self, view: View) -> Signals:
        return Signals(
            loading=1.0 if _busy_table(view) or _spinner(view) else 0.0,
            opening=1.0 if _window_opened(view) else 0.0,
            other_acting=1.0 if view.other_acting else 0.0,
        )


class DecisionJudge:
    """Approach (b): three typed questions in one decider request on the
    newest frame, each answered with a calibrated probability. The caller's
    own "another agent is acting" flag still counts as a yes. A failed
    request is an error, never a "no": the step waits for the next frame
    (bounded by the cap) instead of acting on a missing answer."""

    name = "decision"

    def __init__(self, decider, recheck_s: float = QUIET_S, context: Callable[[], str] | None = None):
        self.decider = decider
        self.recheck_s = recheck_s
        self.context = context or (lambda: "")
        self._asked: tuple[int, Signals] | None = None  # (frame seq, answers): one request per frame

    def seed(self, frame: Frame, answers) -> None:
        """Answers already asked about `frame` (in another request): not asked again."""
        got = {a.name: a.probability for a in answers or ()}
        self._asked = (frame.seq, Signals(got.get("page_loading"), got.get("sheet_opening"), got.get("agent_acting")))

    async def look(self, view: View) -> Signals:
        frame = view.newest()
        if frame is None:
            return Signals()
        if self._asked is not None and self._asked[0] == frame.seq:
            cached = self._asked[1]
            return Signals(cached.loading, cached.opening, 1.0 if view.other_acting else cached.other_acting)
        qs = wait_questions()
        budget = None if view.deadline is None else max(0.01, view.deadline - view.now)
        try:
            # Never longer than the step's own cap.
            async with asyncio.timeout(budget):
                answers = await self.decider.decide(qs, text=self.context(), images=[frame])
        except Exception:
            # Unknown is not "no": wait (loading=1.0) for a new frame or the
            # cap; this frame is not asked again.
            self._asked = (frame.seq, Signals(loading=1.0))
            return Signals(loading=1.0, other_acting=1.0 if view.other_acting else None, asks=1)
        got = {a.name: a.probability for a in answers}
        model = Signals(got.get("page_loading"), got.get("sheet_opening"), got.get("agent_acting"))
        self._asked = (frame.seq, model)  # the model's own answers, without the caller's flag
        return Signals(
            model.loading,
            model.opening,
            1.0 if view.other_acting else model.other_acting,
            asks=1,
            cost_s=max((a.latency_ms for a in answers), default=0.0) / 1000,
        )


@dataclass
class Decision:
    act: bool
    reason: str  # settled | changing | loading | opening | other_acting | unsure:<question>
    wake_at: float | None = None  # wait: look again at this time, or sooner on a new frame


@dataclass
class StepPlan:
    """The act-or-wait rules for one step, without a clock or I/O."""

    quiet_s: float = QUIET_S
    threshold: float = WAIT_THRESHOLD
    unsure: float = UNSURE
    rechecked: set[str] = field(default_factory=set)  # unsettled questions already given one more look

    def still(self, view: View) -> float | None:
        """None when the screen is still, else when it will count as still."""
        return changing_until(view, self.quiet_s)

    def decide(self, view: View, signals: Signals, recheck_s: float) -> Decision:
        for name, p in signals.items():
            if p is not None and p >= self.threshold:
                wake = view.now + recheck_s
                if name == "opening" and (newest := view.newest()) is not None and newest.t + OPEN_S > view.now:
                    wake = min(wake, newest.t + OPEN_S)  # look again once the window has had time to open
                return Decision(False, name, wake)
        for name, p in signals.items():
            if p is not None and p >= self.unsure and name not in self.rechecked:
                self.rechecked.add(name)
                return Decision(False, f"unsure:{name}", view.now + recheck_s)
        return Decision(True, "settled")


def settle_rule(react_s: float) -> dict:
    """ActOrWait.wait arguments after a turn (Brain._settle; the bench uses the same)."""
    return dict(react_s=react_s, cap_s=react_s + SETTLE_EXTRA_S, need_reaction=True, trust_first=True)


def early_wait_rule() -> dict:
    """ActOrWait.wait arguments when the check made alongside the next turn
    says the screen is not ready (Brain._run): wait for it, from now."""
    return dict(react_s=0.0, cap_s=SETTLE_EXTRA_S + QUIET_S, need_reaction=False, min_changes=0)


# Lines that may follow a `wait` that ends early: element lines (the client
# re-reads the element and refuses one that changed) and lines that post no
# input. A pixel click, a key or typing after a wait gets the whole wait.
EARLY_END_OK = frozenset(
    {
        "el_press",
        "el_type",
        "el_focus",
        "say",
        "answer",
        "el_answer",
        "done",
        "note",
        "task",
        "wait",
        "wait_for",
        "wait_gone",
    }
)
# Re-plans one step may make while the early check says "not ready".
MAX_EARLY_WAITS = 2


def may_end_early(after) -> bool:
    """A `wait MS` line may end before MS: every line after it is known
    (`after` is None while the reply still streams) and in EARLY_END_OK."""
    return bool(after) and all(getattr(c, "verb", None) in EARLY_END_OK for c in after)


def wait_questions() -> list:
    """The three judgments, for a request that already sends the frame."""
    return [dq.page_loading(), dq.sheet_opening(), dq.agent_acting()]


def wait_reason(answers, threshold: float = WAIT_THRESHOLD) -> str | None:
    """The first of the three answered at or above `threshold`, or None."""
    names = {"page_loading": "loading", "sheet_opening": "opening", "agent_acting": "other_acting"}
    for a in answers or ():
        p = getattr(a, "probability", None)
        if a.name in names and p is not None and p >= threshold:
            return names[a.name]
    return None


def wait_line_rule(cap_s: float) -> dict:
    """ActOrWait.wait arguments for a planner's `wait MS` line (Brain._wait_line):
    at most MS, as before; ended early only after two changes and a still screen."""
    quiet = max(QUIET_S, min(WAIT_LINE_QUIET_S, cap_s / 4))
    return dict(react_s=cap_s, cap_s=cap_s, need_reaction=False, min_changes=2, quiet_s=quiet)


@dataclass
class StepWait:
    """How one step's wait ended."""

    waited_s: float
    reason: str  # settled | no_change | cap | stopped
    changed: Frame | None = None  # the first frame that showed a reaction
    looks: int = 0
    asks: int = 0
    waits: list[str] = field(default_factory=list)  # each "wait" reason, in order


class ActOrWait:
    """Drives StepPlan on the live frame ring. Event-driven: it wakes on a new
    frame or when the next look is due, never on a fixed sleep."""

    def __init__(
        self,
        ring,
        judge: WaitJudge,
        clock,
        *,
        stopped: Callable[[], bool] = lambda: False,
        table: Callable[[Frame], object | None] = lambda f: None,
        other_acting: Callable[[], bool] = lambda: False,
        quiet_s: float = QUIET_S,
        threshold: float = WAIT_THRESHOLD,
    ):
        self.ring = ring
        self.judge = judge
        self.clock = clock
        self.stopped = stopped
        self.table = table
        self.other_acting = other_acting
        self.quiet_s = quiet_s
        self.threshold = threshold

    def _view(
        self, since: float, baseline: tuple[list[list], Frame | None], deadline: float, client_t: float | None
    ) -> View:
        frames = self.ring.latest(1 << 16)
        newest = frames[-1] if frames else None
        return View(
            since,
            self.clock.now(),
            frames,
            self.table(newest) if newest is not None else None,
            bool(self.other_acting()),
            churn=baseline[0],
            before=baseline[1],
            deadline=deadline,
            client_t=client_t,
        )

    async def _next_frame_or(self, at: float, deadline: float) -> None:
        """Return on a new frame, a stop, or at `at` (never past `deadline`).
        The ring wakes waiters only on a push; a stop (a thread flag in the
        CLI) is read at least every STOP_POLL_S. Always yields once, so a
        look that is due at once never spins the event loop."""
        seq = self.ring.seq
        end = min(at, deadline)
        await asyncio.sleep(0)
        while not self.stopped() and (left := end - self.clock.now()) > 0:
            if await self.ring.wait_for(lambda f: f.seq > seq or self.stopped(), min(left, STOP_POLL_S)):
                return

    async def _reaction(self, since: float, react: float, client_t: float | None) -> Frame | None:
        """The first changed frame after `since` (ring.wait_change_after),
        ended early by a stop."""
        task = asyncio.ensure_future(self.ring.wait_change_after(since, react, client_t=client_t))
        try:
            while not task.done():
                if self.stopped():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                    return None
                await asyncio.wait({task}, timeout=STOP_POLL_S)
            return task.result()
        finally:
            if not task.done():
                task.cancel()

    async def wait(
        self,
        since: float,
        *,
        react_s: float,
        cap_s: float,
        need_reaction: bool,
        trust_first: bool = False,
        min_changes: int = 1,
        quiet_s: float | None = None,
        client_t: float | None = None,
    ) -> StepWait:
        """One step's wait. `since`: when the step's last action was posted
        (session time). Waits at most `react_s` for a first reaction, then
        until the screen settles, `cap_s` in all from now.

        trust_first: the frame that shows the reaction is judged at once,
        without waiting `quiet_s` for the next one; when the judge sees
        nothing in progress, the step acts on it (as fast as the old settle).
        Once anything said wait, the screen must also be still.

        min_changes: how many real changes after `since` must have come
        before a still screen may end the step early. A planner's `wait MS`
        line asks for 2 (the model expects more to come: a page that went
        blank and has not drawn yet is still, and must not end it) and a
        longer `quiet_s`; with fewer changes it lasts its full MS, as before."""
        t0 = self.clock.now()
        deadline = t0 + cap_s
        quiet = self.quiet_s if quiet_s is None else quiet_s
        frames = self.ring.latest(1 << 16)
        before = [f for f in frames if not shows_after(f, since, client_t)]
        baseline = (churn_areas(frames, since, client_t), before[-1] if before else None)
        out = StepWait(0.0, "settled")
        react = min(react_s, cap_s)
        if react > 0:
            out.changed = await self._reaction(since, react, client_t)
        if self.stopped():
            out.reason = "stopped"
        elif out.changed is None and need_reaction:
            out.reason = "no_change"
        else:
            plan = StepPlan(quiet, self.threshold)
            first = trust_first and out.changed is not None
            while True:
                if self.stopped():
                    out.reason = "stopped"
                    break
                if self.clock.now() >= deadline:
                    out.reason = "cap"
                    break
                view = self._view(since, baseline, deadline, client_t)
                changes = real_changes(view)
                if out.changed is not None and out.changed not in changes:
                    changes.append(out.changed)  # the reaction the step already saw always counts
                if len(changes) < min_changes:
                    if not out.waits or out.waits[-1] != "reaction":
                        out.waits.append("reaction")
                    await self._next_frame_or(deadline, deadline)
                    continue
                if not first and (still_at := plan.still(view)) is not None:
                    if not out.waits or out.waits[-1] != "changing":
                        out.waits.append("changing")
                    await self._next_frame_or(still_at, deadline)
                    continue
                signals = await self.judge.look(view)
                out.looks += 1
                out.asks += signals.asks
                d = plan.decide(view, signals, self.judge.recheck_s)
                if d.act:
                    break
                first = False
                out.waits.append(d.reason)
                await self._next_frame_or(d.wake_at or deadline, deadline)
        out.waited_s = self.clock.now() - t0
        return out
