"""Task-local routing decisions. A retry consumes a planner request too."""

from dataclasses import dataclass

MAX_REQUESTS = 5
MAX_CONSECUTIVE = 3
MIDPOINT_TURN = 6


@dataclass
class Escalation:
    remaining: int = MAX_REQUESTS
    refusals: int = 0
    ineffective: int = 0
    still: int = 0
    reason: str = ""
    completed_turns: int = 0
    consecutive: int = 0

    def observe(self, *, changed: bool, acted: bool, refused: bool, repeated: bool, success: bool) -> None:
        self.completed_turns += 1
        # Keep the original trigger while the planner finishes its sequence.
        # Only primary turns can start a new sequence.
        if self.consecutive:
            return
        self.refusals = self.refusals + 1 if refused else 0
        self.still = 0 if changed or success else self.still + 1
        self.ineffective = self.ineffective + 1 if acted and not changed and not success else 0
        if self.refusals >= 2:
            self.reason = "refused"
        elif repeated or self.ineffective >= 2:
            self.reason = "repeat" if repeated else "no_effect"
        elif self.still >= 4:
            self.reason = "stagnation"
        # A changing view can still be a detour. Give an unfinished task one
        # second look if no earlier signal has already brought in this planner.
        elif self.completed_turns == MIDPOINT_TURN - 1 and self.remaining == MAX_REQUESTS:
            self.reason = "midpoint"
        elif changed or success:
            self.reason = ""

    def request(self) -> str:
        if self.consecutive == MAX_CONSECUTIVE or not self.remaining:
            self.reason = ""
            self.consecutive = 0
            return ""
        if not self.reason:
            return ""
        self.refusals = self.ineffective = self.still = 0
        self.consecutive += 1
        self.remaining -= 1
        return self.reason
