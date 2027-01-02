"""Recover from a stuck run: notice turns that make no progress,
tell the planner why its lines may have done nothing, and stop running the
lines that already changed nothing.

The repeat guards in loop.py catch an exact copy of the last turn's actions
(and end the run on the third), and the still guard counts only pointer
lines. Recorded runs got stuck around them: a shortcut that does nothing
pressed turn after turn (no Finder window for cmd+shift+., no earlier page
for cmd+[), `open "App"` put in front of a slightly different line each
turn, the same disabled element refused seven turns in a row. Replayed on
37 such runs with the recorded planner, a plain "do something different"
left the planner writing the failed line again in 55% of its replies; this
module's reason-giving feedback plus the skip brought that to 25%, and
replies judged to recover from 29% to 47%.

Nothing here loosens a check: a skipped line never runs, the gate still
judges every line that does, and the feedback steers away from sending,
deleting, buying or paying.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Turns in a row that made no progress before the planner is told why and
# the lines of those turns stop running.
NO_PROGRESS_TURNS = 2
# The same actions this many turns in a row (or A, B, A, B) count as stuck
# even while the screen changes: a feedback, never a skip, since a wizard's
# Next also changes the screen every time.
REPEAT_TURNS = 3
# Whole turns in a row whose every action was skipped here before the run
# ends as stuck: the planner had one turn to write something else.
SKIPPED_TURNS_LIMIT = 2
# Keys whose effect rarely shows on screen (a save, a copy): never counted as
# no progress and never skipped.
SILENT_KEYS = frozenset({"press cmd+s", "press cmd+c", "press ctrl+s", "press ctrl+c"})
# Lines never skipped: typing has its own guard (the same text twice), and a
# field can take text without showing it (a masked password, Background mode).
NEVER_SKIPPED = frozenset({"type", "el_type"})
POINTER_VERBS = frozenset({"click", "double", "drag", "scroll", "el_press"})
STUCK = "lines that changed nothing were written again after they were skipped"


def line_key(verb: str, as_written: str, keys: list[str] | tuple[str, ...] | None = None) -> str:
    """One spelling per action, so `press shift+cmd+.` and `press cmd+shift+.`
    are the same line."""
    if verb == "press" and keys:
        mods, last = sorted(k.lower() for k in keys[:-1]), keys[-1].lower()
        return "press " + "+".join([*mods, last])
    return " ".join(as_written.split())


@dataclass
class TurnOutcome:
    """What one turn did, as the loop saw it after the turn's settle."""

    acts: list[str]  # line_key of every action line the turn wrote (ran or skipped)
    verbs: list[str]  # their verbs, in the same order
    changed: bool  # a changed frame or a changed element table during the turn
    # Line keys that did not run for a reason outside this module (the client
    # refused or failed them, the repeat guard skipped them): never judged.
    not_run: set[str] = field(default_factory=set)
    refused: dict[str, str] = field(default_factory=dict)  # refused line -> reason
    skipped_here: int = 0  # action lines this module skipped
    front: str | None = None  # the app in front after the turn


@dataclass
class Verdict:
    feedback: list[str]
    stuck: str | None = None  # set: end the run as stuck with this error


class Recover:
    """Per-run state. Call end_turn after each turn, blocks before each line."""

    def __init__(self, background: bool = False):
        self.background = background
        self.history: list[TurnOutcome] = []
        self.dead: set[str] = set()
        self._np_streak = 0
        self._skipped_turns = 0
        self._told_at = -10

    def _counted(self, o: TurnOutcome) -> list[str]:
        out = []
        for key, verb in zip(o.acts, o.verbs):
            if key in o.not_run:
                continue  # it never ran: nothing to judge (a stale target may land next time)
            if key.lower() in SILENT_KEYS or verb in NEVER_SKIPPED:
                continue
            if self.background and verb not in POINTER_VERBS:
                continue  # a key or an open can land behind the window in front
            out.append(key)
        return out

    def _maybe_progress(self, o: TurnOutcome) -> bool:
        """A line whose effect may not show ran: typing (a masked field), a
        save or copy key, and in Background mode any key or open (it can land
        in an app behind the window in front). As the still guard does, that
        counts as progress."""
        ran = [k for k in o.acts if k not in o.not_run]
        return len(self._counted(o)) < len(ran)

    def _no_progress(self, o: TurnOutcome) -> bool:
        """It acted (or had a line refused) and nothing changed on screen or
        in the element table. Lines that never ran are not counted: the
        client keeps back a click on a place that keeps changing (a caret,
        a spinner), and the next try may land."""
        acts = self._counted(o)
        if (not acts and not o.refused) or self._maybe_progress(o):
            return False
        return not o.changed

    def blocks(self, verb: str, key: str) -> bool:
        return verb not in NEVER_SKIPPED and key in self.dead

    def end_turn(self, o: TurnOutcome) -> Verdict:
        self.history.append(o)
        n = len(self.history)
        fb: list[str] = []
        acts = self._counted(o)
        if acts and o.skipped_here >= len(acts):
            self._skipped_turns += 1
            if self._skipped_turns >= SKIPPED_TURNS_LIMIT:
                return Verdict([], STUCK)
        else:
            self._skipped_turns = 0
        if o.skipped_here:
            skipped = [k for k in o.acts if k in self.dead]
            fb.append(
                f"Not run: {'; '.join(dict.fromkeys(skipped))}. These changed nothing in your last turns, so "
                "Freefall did not run them again. Write a different action."
            )
        if self._no_progress(o):
            self._np_streak += 1
        else:
            self._np_streak = 0
            if o.changed or self._maybe_progress(o):
                self.dead.clear()
        why = None
        if self._np_streak >= NO_PROGRESS_TURNS:
            why = "np"
        elif self._refused_twice():
            why = "refused"
        elif self._repeats_no_progress():
            why = "repeat_np"
        elif self._same_actions():
            why = "repeat"
        if why is None:
            return Verdict(fb)
        failed = self._recent_acts()
        if why != "repeat":
            # Only lines of turns that changed nothing stop running.
            for t in self.history[-NO_PROGRESS_TURNS:]:
                if self._no_progress(t):
                    self.dead.update(self._counted(t))
        if n - self._told_at > 1:
            self._told_at = n
            fb.append(why_text(failed, self._recent_refused(), o.front, self.background))
        return Verdict(fb)

    def _recent_acts(self) -> list[str]:
        out: list[str] = []
        for t in self.history[-NO_PROGRESS_TURNS:]:
            for k in [*self._counted(t), *t.refused]:
                if k not in out:
                    out.append(k)
        return out

    def _recent_refused(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for t in self.history[-NO_PROGRESS_TURNS:]:
            out.update(t.refused)
        return out

    def _refused_twice(self) -> bool:
        if len(self.history) < 2:
            return False
        a, b = self.history[-1], self.history[-2]
        return bool(set(a.refused) & set(b.refused))

    def _same_actions(self) -> bool:
        h = [self._counted(t) for t in self.history[-4:]]
        if len(h) >= REPEAT_TURNS and h[-1] and all(x == h[-1] for x in h[-REPEAT_TURNS:]):
            return True
        return len(h) == 4 and bool(h[0] and h[1]) and h[0] != h[1] and h[0] == h[2] and h[1] == h[3]

    def _repeats_no_progress(self) -> bool:
        """The same actions as a turn in the last three that changed nothing,
        with `open "App"` lines left out (put in front of each new try)."""
        if len(self.history) < 2:
            return False

        def core(t: TurnOutcome) -> list[str]:
            return [k for k in self._counted(t) if not k.startswith("open ")]

        last = core(self.history[-1])
        if not last:
            return False
        return any(self._no_progress(t) and core(t) == last for t in self.history[-4:-1])


def why_text(failed: list[str], refused: dict[str, str], front: str | None, background: bool = False) -> str:
    """The feedback once a run is stuck: what ran, why it may have done
    nothing, what to fix, and the paths the gate can name. The front app's
    name comes from the client: one line, at most 60 characters."""
    front = " ".join(front.split())[:60] or None if front else None
    shown = "; ".join(failed[:4]) or "the same actions"
    keys = [k for k in failed if k.startswith("press ") and not k.startswith("press #")]
    opens = [k for k in failed if k.startswith("open ")]
    clicks = [k for k in failed if k.split(" ", 1)[0] in ("click", "double", "drag", "scroll")]
    why = []
    if keys:
        who = front or "the app"
        why.append(
            f"a shortcut does nothing when {who} has no window open, when the wrong field or window has focus, "
            "or when it does not apply here (Back with no earlier page in this tab)"
        )
    if opens:
        why.append(f"{'; '.join(opens[:2])} ran but " + (f"{front} is still in front" if front else "nothing changed"))
    if clicks:
        why.append("the click hit nothing that reacts there")
    for line, reason in list(refused.items())[:3]:
        why.append(f"{line} was refused ({reason}) and will be refused again")
    if not why:
        why.append("the action had no effect here")
    return (
        f"No progress: your last turns ran {shown} and nothing changed on screen or in the element table. "
        f"Likely why: {'; '.join(why)}. Fix that first (open a window, focus the right field, switch to the tab "
        "or window that has it, pick an enabled control) or take another way to the goal, such as the menu bar "
        "item. Prefer press #N from the element table or a keyboard path to a click on coordinates. Never use "
        "Send, Delete, Buy or Pay as a way around: do only what the task asked."
    )
