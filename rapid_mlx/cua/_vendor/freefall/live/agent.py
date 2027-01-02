"""The always-on live session: one realtime model hears the user and watches
the screen; its function calls become Freefall line commands.

    mic PCM ──────────────┐
    screen frames (≤fps) ─┼─> LiveBackend (Gemini Live / OpenAI Realtime / Qwen)
                          │         │ tool calls          │ transcripts, audio
                          │         v                     v
                          │   act / find / check / say / task   -> client bubble, speaker
                          │     │      │      │            └─ delegate -> planner loop
                          │     │      │      └─ Decider (Decisions API)
                          │     │      └─ Resolver: AX tree -> grounding model
                          │     └─ Session.live_act -> safety gate -> computer.commands
"""

from __future__ import annotations

import asyncio
from collections import deque
from enum import Enum
import json
import re
import sys
import time
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

from PIL import Image, ImageChops

from .. import draw
from ..audio.utterance import is_stop
from ..commands import MAX_ACT_LINES, POINTER, VERB_ALIASES, Command, Rejected, parse_line
from ..decide.base import Question
from ..redact import describe_error
from ..types import Frame, ToolSpec
from .base import PER_MINUTE, LiveBackend, LiveEvent, Usage
from .echo import TranscriptEcho, word_count
from .resolve import Found, Resolver

_DEFAULT_TURN = "Act with tools as soon as the request is clear, even mid-sentence; harmless steps need no permission. Keep spoken replies to a few words and never read out coordinates."
_SPOKEN_TURN = (
    "Wait for a clear request directed to you. Ignore background chatter, your own voice and screen changes alone. "
    "Let the user finish before acting. Respond once in a short, complete sentence unless asked for detail. "
    "Avoid narrating routine steps and never read out coordinates."
)

LIVE_PROMPT = f"""You are Freefall, a voice and screen assistant on the user's {
    "Windows PC" if sys.platform == "win32" else "Mac"
}. You hear the user live and see their screen as a video (about one frame per second; the newest frame is the current screen).

{_DEFAULT_TURN}

Tools:
- act(lines): run Freefall command lines in order, one per item:
    click @"target"    double @"target"    move @"target"    scroll @"target" 0 5
    type "text"        press enter         press {"ctrl" if sys.platform == "win32" else "cmd"}+a       wait 300
  @"target" is a short description of a visible element ("search field", "Search button", "second result"); Freefall locates it. A ref from find (@t1) also works. Never write pixel coordinates.
  To fill a field: click @"the field", then type "text", then press enter if it should submit.{
    ""
    if sys.platform == "win32"
    else '''
  To launch an app or bring it to the front: open "App Name" (open "Notes"). Never press cmd+space or cmd+tab: app search and the app switcher are refused in Background mode.'''
}
- find(target): check whether an element exists and where; returns a ref like t1.
- check(question): yes/no question about the current screen, answered by a fast verifier. Use it to confirm an outcome instead of guessing.
- say(text): show a short message on screen (for things the user must read).
- draw(lines): draw on the user's screen to show where, never acting, one line per item:
    circle @"target" 30    step 1 @"target" "Type here"    label @"target" "This one"    arrow 40 40 @"target"
    answer "a written answer with details"    clear
  @"target" becomes the target's centre. Drawings fade after a few seconds; Esc clears them.
- task(op, text): op "delegate" hands long or multi-app jobs to the planner (it works while you keep talking; you get a note when it ends), "add" notes a task for later, "status" lists tasks, "stop" stops the delegated job.

If a tool fails, fix it or tell the user in a few words. If the user corrects you, follow the correction. Spelled letters ("J E V") mean that exact word."""

# The shared act batch cap (src/freefall/commands.py): the brain refuses a bigger
# batch too, so the number lives in one place.
ACT_LINE_LIMIT = MAX_ACT_LINES
DRAW_LINE_LIMIT = 12
OUT_RATE = 24_000  # the agent's voice, PCM16 mono, to the client
# A backend whose final user transcript comes on its own schedule (OpenAI
# Realtime's input transcription) can call a tool before the words that
# prompted it are judged. A short act then ran before the transcript showed
# those words were Freefall's own question coming back. While a speech's
# final transcript is due and the speech may be an echo (Freefall's voice
# played within the echo window, or the turn before was one), a tool call
# waits for the final transcript of every speech still due, at most
# VERDICT_WAIT_S, and is refused when one does not come, comes empty or
# failed, or, right after an echo, has fewer than VERDICT_MIN_WORDS words
# (noise transcribed as "you" or "Thank you", a cut piece of the echo).
# find, check and task status or stop change nothing the user could not undo:
# they never wait. A speech still due after VERDICT_STALE_S gets no transcript.
VERDICT_WAIT_S = 3.0
VERDICT_STALE_S = 10.0
VERDICT_MIN_WORDS = 3
VERDICT_FREE_TOOLS = frozenset({"find", "check"})
VERDICT_FREE_TASK_OPS = frozenset({"status", "stop"})
UNHEARD = (
    "refused: what the user just said was not transcribed in time, so it may be Freefall's own voice coming back; "
    "nothing ran. Ask the user to say it again"
)
UNCLEAR = (
    "refused: right after Freefall's own words came back, too few words were heard to tell the user from that echo; "
    "nothing ran. Ask the user to say it again in a few more words"
)
# Agent voice counts as still playing this long after its estimated end:
# the client starts playing a little after the audio arrives here.
PLAYBACK_SLACK_S = 1.0
NOT_PLAYING = float("-inf")
BARGED_IN = "stopped: the user started talking over you"
HEARD_STOP = "refused: the user said stop; nothing runs until they ask again"
HEARD_ECHO = "refused: that was Freefall's own words coming back, not the user; nothing runs until the user speaks"
HEARD_TAIL = (
    "refused: those words are your own question as it played, without its first words, so they may be its echo; "
    "nothing runs until the user speaks again (ask them to say yes or no)"
)

TOOLS = [
    ToolSpec(
        "act",
        'Run Freefall command lines in order (click @"target", type "text", press KEY, scroll, wait; on a Mac open "App Name" '
        'to launch or switch apps). Use @"description" or a find ref instead of coordinates.',
        {
            "type": "object",
            "properties": {
                "lines": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": f"One command per item, at most {ACT_LINE_LIMIT} per call.",
                }
            },
            "required": ["lines"],
        },
    ),
    ToolSpec(
        "find",
        "Locate a visible UI element by description. Returns a ref (t1, t2...) for act, or found=false.",
        {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]},
    ),
    ToolSpec(
        "check",
        "Ask a fast verifier a yes/no question about the current screen, e.g. 'Does the result list show Jev?'.",
        {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
    ),
    ToolSpec(
        "say",
        "Show a short message to the user on screen.",
        {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    ),
    ToolSpec(
        "draw",
        'Draw on the user\'s screen to show where (circle, arrow, step badge, label, answer card, clear). Never acts. Use @"description" for a place.',
        {
            "type": "object",
            "properties": {
                "lines": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": f"One draw line per item, at most {DRAW_LINE_LIMIT} per call.",
                }
            },
            "required": ["lines"],
        },
    ),
    ToolSpec(
        "task",
        "Task list and delegation. op: delegate (planner runs a long job in the background), add, status, stop.",
        {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["delegate", "add", "status", "stop"]},
                "text": {"type": "string"},
            },
            "required": ["op"],
        },
    ),
]

_VERB = re.compile(r"^\s*(?:[-*•>]+\s*|\d+[.)]\s+|`+)?([A-Za-z_]+)\b")
REF = re.compile(r'(?:(?<=^)|(?<=[\s(,]))@(?:"([^"]+)"|\'([^\']+)\'|(t\d+)\b)')
# Lines whose @"target" / @tN become coordinates: pointer actions, and
# Guide's `point` (it shows a place, never acts), whose target is only the
# word right after it: `point "instruction"` is text and stays verbatim.
REF_VERBS = POINTER | {"point"}
RAW_TOLERANCE_PX = 16


@dataclass
class LiveMetrics:
    started_t: float = 0.0
    frames_sent: int = 0
    frames_skipped: int = 0
    crops_sent: int = 0
    audio_s: float = 0.0
    dropped_audio_chunks: int = 0
    tool_calls: list[dict] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    decisions: int = 0
    decision_tokens: int = 0
    interrupts: int = 0
    errors: list[str] = field(default_factory=list)
    speech_events: list[tuple[float, bool]] = field(default_factory=list)


def voiced(pcm: bytes, threshold: float = 0.01) -> bool:
    """Cheap energy check on PCM16LE (RMS over full scale)."""
    import array
    import math

    a = array.array("h")
    a.frombytes(pcm[: len(pcm) // 2 * 2][:4800])  # first 100 ms is plenty
    if not a:
        return False
    return math.sqrt(sum(x * x for x in a[::4]) / len(a[::4])) / 32768 > threshold


def diff_box(
    prev: Image.Image | None, cur: Image.Image, threshold: int = 24
) -> tuple[float, tuple[int, int, int, int] | None]:
    """(changed fraction 0..1, bounding box in `cur` pixels) between frames."""
    if prev is None or prev.size != cur.size:
        return 1.0, (0, 0, cur.width, cur.height)
    w = 160
    h = max(1, round(cur.height * w / cur.width))
    a = prev.convert("L").resize((w, h))
    b = cur.convert("L").resize((w, h))
    d = ImageChops.difference(a, b).point(lambda v: 255 if v > threshold else 0)
    box = d.getbbox()
    if box is None:
        return 0.0, None
    sx, sy = cur.width / w, cur.height / h
    full = (int(box[0] * sx), int(box[1] * sy), int(box[2] * sx) + 1, int(box[3] * sy) + 1)
    frac = (box[2] - box[0]) * (box[3] - box[1]) / (w * h)
    return frac, full


QUEUED_AFTER_DENY = "skipped: an earlier action was denied, so this one did not run"
QUEUED_AFTER_CONFIRM = (
    "skipped: an earlier action paused for confirmation, so this queued call did not run; "
    "check the fresh screen before acting again"
)
# After this many seconds with no speech, task or tool activity, the stream
# valve closes (IDLE_PAUSED): 0 frames and 0 silent audio leave the computer
# until speech onset (local VAD) or a new task/tool wakes it.
IDLE_PAUSE_S = 15.0
# Local circular PCM pre-roll ring kept while IDLE_PAUSED (500 ms at 24 kHz
# mono PCM16LE) so waking on local VAD onset clips zero syllables.
PREROLL_MAX_BYTES = int(OUT_RATE * 2 * 0.5)


class StreamState(str, Enum):
    """Unified Live media & tool-admission state."""

    IDLE_PAUSED = "idle_paused"
    STREAMING = "streaming"
    SAFETY_PAUSED = "safety_paused"


@dataclass
class StreamValve:
    """Epoch-fenced gate over Live frame egress, mic egress, and tool admission."""

    state: StreamState = StreamState.STREAMING
    epoch: int = 0
    pause_reason: str | None = None

    @property
    def frames_open(self) -> bool:
        return self.state == StreamState.STREAMING

    @property
    def audio_open(self) -> bool:
        return self.state == StreamState.STREAMING

    @property
    def paused(self) -> bool:
        return self.state != StreamState.STREAMING

    def enter_idle(self, reason: str = "idle") -> bool:
        if self.state != StreamState.STREAMING:
            return False
        self.state = StreamState.IDLE_PAUSED
        self.pause_reason = reason
        return True

    def enter_safety_pause(self, reason: str = "confirm") -> int:
        self.state = StreamState.SAFETY_PAUSED
        self.pause_reason = reason
        self.epoch += 1
        return self.epoch

    def resume(self, reason: str = "resume") -> int:
        self.state = StreamState.STREAMING
        self.pause_reason = None
        return self.epoch


# Outcome words that mean the line did not run. They also appear inside text
# the user asked to type, so only the outcome is inspected, never the command.
_ACT_FAIL = ("denied", "error", "skipped", "busy", "refused")


def _escaped(text: str, i: int) -> bool:
    """Whether the quote at text[i] is escaped: an odd run of backslashes
    before it. quote() writes a name ending in a backslash as two backslashes
    and then the closing quote, which is not escaped."""
    n = 0
    while i - n - 1 >= 0 and text[i - n - 1] == "\\":
        n += 1
    return n % 2 == 1


def _trailing_group(text: str) -> str | None:
    """The text inside the last balanced parenthesis group at the end of
    `text`, or None. Parentheses inside double-quoted text (element names,
    typed text; inner quotes are backslash-escaped) do not count."""
    if not text.endswith(")"):
        return None
    depth, quoted = 0, False
    for i in range(len(text) - 1, -1, -1):
        c = text[i]
        if c == '"' and not _escaped(text, i):
            quoted = not quoted
        elif quoted:
            continue
        elif c == ")":
            depth += 1
        elif c == "(":
            depth -= 1
            if depth == 0:
                return text[i + 1 : -1]
    return None


def act_denied(status: str) -> bool:
    """True when one `act` or `draw` result says the safety gate or the user
    denied that line: a bare `denied: ...` or the brain's trailing
    `(denied: ...)` group."""
    text = (status or "").strip()
    if text.startswith("denied"):
        return True
    return (_trailing_group(text) or "").startswith("denied")


def act_unverified(status: str) -> bool:
    """True when one `act` result says a typed line was sent but its text could
    not be read back (the brain's `(sent, not verified (code))`): it ran, and
    nobody knows whether the text arrived."""
    return (_trailing_group((status or "").strip()) or "").startswith("sent, not verified (")


# What Live's model is told when a batch stops on a typed line that could not
# be read back: it ran (never "failed", or the model types it again and leaves
# the text twice), but what follows it waits until the screen shows the text.
ACT_UNVERIFIED_NOTE = (
    "The last line was sent, but the app's text could not be read back, so it is not known that the text arrived. "
    "The lines after it did not run. Check the field on the screen before typing again: type it again only if it "
    "is missing, then send the rest."
)


def act_failed(status: str) -> bool:
    """True when one `act` result says that line did not run.

    A result is either a bare outcome (`busy: ...`, `denied: ...`) or a command
    plus the outcome the brain appends (`type "busy" (ok)`,
    `click 1 2 (denied: risk 1.00 (not confirmed))`).
    """
    text = (status or "").strip()
    if not text or text == "no result":
        return True
    # Only the brain's own trailing group counts: a reason can quote an
    # element name such as button "Send (ok)", which must never read as ok.
    outcome = _trailing_group(text)
    if outcome is None or not outcome.startswith((*_ACT_FAIL, "ok", "pointer ")):
        # No outcome group the brain wrote (bare "busy: ...", or a status
        # that cannot be read): fail closed, so it never lets a batch go on.
        return not text.endswith("(ok)")
    if outcome.startswith("ok"):
        return False
    if outcome.startswith("pointer "):
        kind = outcome.split()[1].rstrip(",") if len(outcome.split()) > 1 else ""
        return kind not in {"done", "pressed"}
    return outcome.startswith(_ACT_FAIL)


# How long Live's close waits for its pumps to finish a send and stop. A
# backend whose send ignores the cancellation is left behind: holding the
# session's stop is worse (session.py waits the same brief time for Live tools).
PUMP_CLOSE_WAIT_S = 2.0


def _consume_result(task: asyncio.Task) -> None:
    """Retrieve a pump's result: its failure is already in metrics.errors, and
    an unretrieved task exception is noise in brain.log."""
    if not task.cancelled():
        task.exception()


class LiveAgent:
    closed = False  # set by close(); a closed agent never starts or runs a tool

    def __init__(
        self,
        session,
        backend: LiveBackend,
        resolver: Resolver,
        decider,
        *,
        crop_below: float = 0.3,
        keepalive_s: float = 60.0,
        idle_gap_s: float = 3.0,
        busy_hold_s: float = 4.0,
        burst_s: float = 2.0,
        idle_pause_s: float = IDLE_PAUSE_S,
        speak: bool = False,
    ):
        self.s = session
        self.backend = backend
        self.resolver = resolver
        self.decider = decider
        self.crop_below = crop_below
        self.keepalive_s = keepalive_s
        # Frame pacing (LiveKit-style): the backend's max fps while the user
        # speaks or the agent acts, one frame per `idle_gap_s` otherwise.
        self.idle_gap_s = idle_gap_s
        self.busy_hold_s = busy_hold_s
        # For `burst_s` after an act line ran, changed frames go out at the
        # backend's `burst_fps` (public #71): the next step usually depends
        # on what the action just changed on screen.
        self.burst_s = burst_s
        self.idle_pause_s = idle_pause_s
        # Spoken replies are opt-in: the model's voice goes to the client only
        # when it asked for it (live.start speak: true); transcripts always do.
        self.speak = speak
        self.valve = StreamValve()
        self.last_activity_t = 0.0
        self._preroll: deque[bytes] = deque()
        self._preroll_bytes = 0
        self._reanchor_frame = False
        self.last_voice_t = -1e9
        self.last_tool_t = -1e9
        self.trace: list[dict[str, Any]] = []
        self.metrics = LiveMetrics()
        self.refs: dict[str, Found] = {}
        self.tasks: set[asyncio.Task] = set()
        self._tool_tasks: dict[str, asyncio.Task] = {}
        self._call_epochs: dict[asyncio.Task, int] = {}
        self._cancelled_calls: set[str] = set()
        # Tool tasks that have not started yet, and whether a stop already
        # cancelled them (public #3579): see cancel_tools.
        self._queued: dict[asyncio.Task, bool] = {}
        # Answers to finished calls by id (the newest 64): a call the
        # server delivers again, after a reconnect, gets its answer again
        # and never runs a second time.
        self._answered: dict[str, dict] = {}
        self.repeated_calls = 0
        self.loops: list[asyncio.Task] = []
        self.audio_q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=500)
        self.audio_overrun = False
        self.act_lock = asyncio.Lock()
        # Bumped when an act or draw line is denied. A call queued behind the
        # denied one (waiting on act_lock) sees it change and does not run.
        self.denials = 0
        self.last_act_t: float | None = None
        self.agent_text = ""
        self.user_text = ""
        self.closed = False
        # Full-duplex models (gemini-live-duplex-1) send no `interrupted` and
        # cancel no tool calls: the agent does both when the user talks.
        self.duplex = getattr(backend, "full_duplex", False) is True
        self.playing_until = NOT_PLAYING  # session clock: estimated end of the voice sent
        self._barged: set[str] = set()  # call ids cancelled by a barge-in
        # Set by a spoken "stop" until the user speaks again: the agent's
        # voice is dropped and its tool calls (duplex ones come late) refused.
        self.heard_stop = False
        # Freefall's own recent words (replies, say lines). A final user
        # transcript made of them is its own voice or text coming back
        # (another app reading it out, a speaker): it is not shown as the
        # user, and tool calls from that turn are refused.
        self.echo = TranscriptEcho()
        self.echo_turn = False
        self.echo_error = HEARD_ECHO  # why this echo turn refuses tool calls
        # The reply being received sent voice to the client (speak on).
        self._reply_played = False
        self.tails_held = 0
        self.speech_start_t = NOT_PLAYING
        self._tool_start: dict[str, float] = {}
        self._echoed: set[str] = set()  # call ids cancelled as an echo's
        self.echoes_dropped = 0
        # VERDICT_WAIT_S: the speeches whose final transcript has not come
        # yet, oldest first: (the backend's item id or None, start time, a
        # future that resolves "judged", or why the speech gives no verdict).
        # `voice_out_t`: when the agent's voice last went to the client
        # (session clock). `_after_echo`: the turn before was an echo, and no
        # final transcript judged the user's own words since.
        self._due: list[tuple[str | None, float, asyncio.Future[str]]] = []
        self._echo_t = NOT_PLAYING  # when a final transcript was last judged an echo
        self.voice_out_t = NOT_PLAYING
        self._after_echo = False
        self.calls_held = 0
        self.calls_unheard = 0

    # ---------------------------------------------------------------- lifecycle
    @property
    def epoch(self) -> int:
        valve = getattr(self, "valve", None)
        return valve.epoch if valve is not None else 0

    @property
    def stream_state(self) -> StreamState:
        valve = getattr(self, "valve", None)
        return valve.state if valve is not None else StreamState.STREAMING

    def _current_call_epoch(self) -> int:
        """Epoch captured when the currently running tool task arrived."""
        epochs = getattr(self, "_call_epochs", None)
        if epochs:
            task = asyncio.current_task()
            if task is not None and task in epochs:
                return epochs[task]
        return self.epoch

    async def _set_backend_paused(self, paused: bool) -> None:
        fn = getattr(self.backend, "set_paused", None)
        if fn is None:
            return
        try:
            await fn(paused)
        except Exception:
            pass

    def _buffer_preroll(self, pcm: bytes) -> None:
        """Keep at most PREROLL_MAX_BYTES of recent local mic audio while idle."""
        self._preroll.append(pcm)
        self._preroll_bytes += len(pcm)
        while self._preroll and self._preroll_bytes > PREROLL_MAX_BYTES:
            old = self._preroll.popleft()
            self._preroll_bytes -= len(old)

    def _clear_preroll(self) -> None:
        self._preroll.clear()
        self._preroll_bytes = 0

    def _is_idle_now(self) -> bool:
        """True when no task, speech, playback or recent tool call is active
        for at least `idle_pause_s` seconds."""
        idle_pause_s = getattr(self, "idle_pause_s", 0.0)
        if idle_pause_s <= 0 or self.stream_state == StreamState.SAFETY_PAUSED:
            return False
        if self.tasks or getattr(self.s, "acting", False) is True:
            return False
        job = getattr(self.s, "job", None)
        done_fn = getattr(job, "done", None)
        if callable(done_fn) and done_fn() is False:
            return False
        now = self.s.clock.now()
        if not isinstance(now, (int, float)):
            return False
        if now < self.playing_until + PLAYBACK_SLACK_S:
            return False
        last = max(
            getattr(self, "last_activity_t", 0.0),
            self.last_voice_t,
            self.last_tool_t,
            self.last_act_t if self.last_act_t is not None else -1e9,
        )
        return now - last >= idle_pause_s

    async def enter_idle_pause(self, reason: str = "idle") -> bool:
        """Close the StreamValve for idle: 0 frames and 0 silent audio leave."""
        valve = getattr(self, "valve", None)
        if valve is None or not valve.enter_idle(reason):
            return False
        self._clear_preroll()
        now = self.s.clock.now()
        if isinstance(now, (int, float)):
            self.trace.append({"t": round(now, 3), "stream_state": StreamState.IDLE_PAUSED.value, "reason": reason})
        await self._set_backend_paused(True)
        return True

    async def enter_safety_pause(self, reason: str = "confirm") -> int:
        """Close the StreamValve for a confirmation wait and bump the epoch so
        every queued tool call captured earlier is fenced."""
        valve = getattr(self, "valve", None)
        if valve is None:
            return 0
        epoch = valve.enter_safety_pause(reason)
        self._clear_preroll()
        now = self.s.clock.now()
        if isinstance(now, (int, float)):
            self.trace.append(
                {
                    "t": round(now, 3),
                    "stream_state": StreamState.SAFETY_PAUSED.value,
                    "reason": reason,
                    "epoch": epoch,
                }
            )
        await self._set_backend_paused(True)
        return epoch

    async def exit_safety_pause(self, *, approved: bool) -> int:
        """Leave SAFETY_PAUSED after confirmation resolves; re-anchor with a
        fresh frame on resume, or stay paused when closed/stopped."""
        valve = getattr(self, "valve", None)
        if valve is None or valve.state != StreamState.SAFETY_PAUSED:
            return self.epoch
        if self.closed or self.heard_stop:
            valve.state = StreamState.IDLE_PAUSED
            valve.pause_reason = "stopped"
            return valve.epoch
        now = self.s.clock.now()
        if isinstance(now, (int, float)):
            self.last_activity_t = now
        self._reanchor_frame = True
        reason = "confirm_approved" if approved else "confirm_denied"
        epoch = valve.resume(reason)
        if isinstance(now, (int, float)):
            self.trace.append(
                {
                    "t": round(now, 3),
                    "stream_state": StreamState.STREAMING.value,
                    "reason": reason,
                    "epoch": epoch,
                }
            )
        await self._set_backend_paused(False)
        return epoch

    async def resume_stream(self, reason: str = "activity") -> int:
        """Wake from IDLE_PAUSED on speech onset, user task, or tool event."""
        now = self.s.clock.now()
        if isinstance(now, (int, float)):
            self.last_activity_t = now
        valve = getattr(self, "valve", None)
        if valve is not None and valve.state == StreamState.IDLE_PAUSED:
            self._reanchor_frame = True
            epoch = valve.resume(reason)
            if isinstance(now, (int, float)):
                self.trace.append(
                    {
                        "t": round(now, 3),
                        "stream_state": StreamState.STREAMING.value,
                        "reason": reason,
                        "epoch": epoch,
                    }
                )
            await self._set_backend_paused(False)
            return epoch
        return self.epoch

    async def start(self) -> None:
        prompt = LIVE_PROMPT
        if self.speak and self.backend.name.startswith("openai-realtime:"):
            prompt = prompt.replace(_DEFAULT_TURN, _SPOKEN_TURN)
        await self.backend.connect(prompt, TOOLS)
        self.metrics.started_t = self.s.clock.now()
        self.last_activity_t = self.metrics.started_t
        self.loops = [
            asyncio.create_task(self._events()),
            asyncio.create_task(self._frames()),
            asyncio.create_task(self._audio()),
        ]

    async def close(self) -> None:
        self.closed = True
        tools = self.cancel_tools()
        # A provider disconnect initiates shutdown from the event loop task itself.
        others = [t for t in self.loops if t is not asyncio.current_task()]
        for t in others:
            t.cancel()
            t.add_done_callback(_consume_result)
        for t in tools:
            t.add_done_callback(_consume_result)
        if waits := [*others, *tools]:
            # A cancelled tool lets go of Session.acting only when it has
            # unwound, and its cleanup may await: wait for it too, so the
            # next turn after live_stop is not refused as busy. One bound for
            # pumps and tools together: a send or a tool that never comes
            # back must not hold the stop.
            await asyncio.wait(waits, timeout=PUMP_CLOSE_WAIT_S)
        await self.backend.close()

    def cancel_tools(self, *, reply_queued: bool = False) -> list[asyncio.Task]:
        """Cancel the running tool calls and return them, so a caller can wait
        until they have let go of the session. The calling task is left
        alone: `task stop` is itself a tool and has to finish Session.stop
        and send its reply.

        `reply_queued` (a user stop, not a close): a call that has not started
        yet is not cancelled but marked, so when its task starts it runs
        nothing and answers "stopped by the user". Cancelled before its first
        step, it would end without the reply the provider waits for (public
        #3579: `task stop` then `task status` in one message)."""
        caller = asyncio.current_task()
        cancelled = [t for t in list(self.tasks) if t is not caller and not t.done()]
        for t in cancelled:
            if reply_queued and not self.closed and t in self._queued:
                self._queued[t] = True
            else:
                t.cancel()
        return cancelled

    def feed_audio(self, pcm: bytes) -> None:
        """Client mic PCM16 24 kHz. Never blocks the receive loop."""
        if not pcm:
            return
        try:
            self.audio_q.put_nowait(pcm)
        except asyncio.QueueFull:
            self.audio_overrun = True
            self.metrics.dropped_audio_chunks += 1

    # ------------------------------------------------------------------- pumps
    async def _send_failed(self, what: str, exc: Exception) -> None:
        """A backend that cannot take what we send has stopped hearing or
        seeing the user. Live stops and says why, instead of leaving the pump
        dead under a Live light: a quiet microphone with Live on reads as the
        model ignoring you, and nothing in the app can tell the difference."""
        self.metrics.errors.append(f"{what}: {type(exc).__name__}: {exc}"[:200])
        if self.s.live is self:
            await self.s.live_stop(disconnected=True, reason=f"Live stopped: {what} could not be sent")

    async def _audio(self) -> None:
        while True:
            pcm = await self.audio_q.get()
            if pcm is None:
                return
            is_voiced = voiced(pcm)
            if self.valve.state == StreamState.SAFETY_PAUSED:
                # Confirmation wait: freeze mic VAD egress completely.
                if self.audio_overrun and self.audio_q.empty():
                    self.audio_overrun = False
                continue
            if self.valve.state == StreamState.IDLE_PAUSED:
                if not is_voiced:
                    self._buffer_preroll(pcm)
                    if self.audio_overrun and self.audio_q.empty():
                        self.audio_overrun = False
                    continue
                self._buffer_preroll(pcm)
                self.last_voice_t = self.s.clock.now()
                await self.resume_stream("voice")
                chunks = list(self._preroll)
                self._clear_preroll()
                for chunk in chunks:
                    self.metrics.audio_s += len(chunk) / 2 / 24000
                    try:
                        await self.backend.send_audio(chunk, 24000)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        await self._send_failed("audio", exc)
                        return
                if self.audio_overrun and self.audio_q.empty():
                    self.audio_overrun = False
                continue
            if is_voiced:
                now = self.s.clock.now()
                self.last_voice_t = now
                self.last_activity_t = now
            elif self._is_idle_now():
                await self.enter_idle_pause("idle")
                self._buffer_preroll(pcm)
                if self.audio_overrun and self.audio_q.empty():
                    self.audio_overrun = False
                continue
            self.metrics.audio_s += len(pcm) / 2 / 24000
            try:
                await self.backend.send_audio(pcm, 24000)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._send_failed("audio", exc)
                return
            # Warn again only after the sender has cleared the backlog.
            if self.audio_overrun and self.audio_q.empty():
                self.audio_overrun = False

    def frame_gap(self) -> float:
        """Seconds between frames right now (see __init__)."""
        now = self.s.clock.now()
        fast = 1.0 / max(0.05, self.backend.max_fps)
        if self.last_act_t is not None and now - self.last_act_t < self.burst_s:
            burst = getattr(self.backend, "burst_fps", self.backend.max_fps)
            return min(fast, 1.0 / max(0.05, burst))
        busy = (
            now - self.last_voice_t < 1.0
            or now - self.last_tool_t < self.busy_hold_s
            or (bool(self.tasks) and self.valve.frames_open)
        )
        return fast if busy else max(fast, self.idle_gap_s)

    def frame_held(self, f: Frame) -> bool:
        """True while the client holds frames, or for a frame from before the
        hold cleared (Session.frame_hold): such a frame is never sent, at any
        rate. Without a session hold check, nothing counts as held."""
        hold = getattr(self.s, "frame_hold", None)
        return hold is not None and hold(f) is not None

    async def _frames(self) -> None:
        """Change-gated frames at <= the backend's fps (paced by activity);
        crops of small changes for backends that bill each image separately."""
        ring = self.s.ring
        last_seq, last_sent, prev = 0, -1e9, None
        while True:
            f = await ring.wait_for(lambda f, after=last_seq: f.seq > after, timeout=5)
            if self.valve.state == StreamState.STREAMING and self._is_idle_now():
                await self.enter_idle_pause("idle")
            if not self.valve.frames_open:
                if f is not None:
                    last_seq = f.seq
                    self.metrics.frames_skipped += 1
                continue
            if f is None:
                f = ring.newest()
                idle = getattr(self.backend, "idle_s", 0.0)
                # While the client holds frames the newest one may be stale:
                # never resend it as if it were the screen now.
                held = getattr(self.s, "frames_held", None) is not None or (f is not None and self.frame_held(f))
                if f is not None and prev is not None and idle > self.keepalive_s and not held:
                    await self.backend.send_frame(f)  # keeps the 120 s idle timer away
                continue
            if self._reanchor_frame:
                prev = None  # force a fresh full keyframe right after resume
            else:
                # Wait out the gap, but wake early when the user starts talking.
                while (wait := self.frame_gap() - (time.monotonic() - last_sent)) > 0:
                    if not self.valve.frames_open or self._reanchor_frame:
                        break
                    await asyncio.sleep(min(wait, 0.1))
                if self.valve.state == StreamState.STREAMING and self._is_idle_now():
                    await self.enter_idle_pause("idle")
                if not self.valve.frames_open:
                    f_now = ring.newest()
                    if f_now is not None:
                        last_seq = f_now.seq
                    self.metrics.frames_skipped += 1
                    continue
            f = ring.newest()
            last_seq = f.seq
            if self.frame_held(f):
                self.metrics.frames_skipped += 1
                continue
            try:
                with Image.open(BytesIO(f.jpeg)) as im:
                    img = im.convert("RGB")
            except Exception:
                continue
            frac, box = diff_box(prev, img)
            if box is None:
                self.metrics.frames_skipped += 1
                continue
            send, note = f, ""
            if self.backend.prefers_crops and prev is not None and frac < self.crop_below:
                send, note = self._crop(f, img, box)
                self.metrics.crops_sent += 1
            if not self.valve.frames_open:
                self.metrics.frames_skipped += 1
                continue
            try:
                sent = await self.backend.send_frame(send, note)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._send_failed("screen", exc)
                return
            if sent:
                self.metrics.frames_sent += 1
                self._reanchor_frame = False
                last_sent = time.monotonic()
                prev = img

    def _crop(self, f: Frame, img: Image.Image, box) -> tuple[Frame, str]:
        x0, y0, x1, y1 = box
        pad = 24
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(img.width, x1 + pad), min(img.height, y1 + pad)
        buf = BytesIO()
        img.crop((x0, y0, x1, y1)).save(buf, "JPEG", quality=75)
        note = f"Screen update: only the region x={x0} y={y0} w={x1 - x0} h={y1 - y0} of the {img.width}x{img.height} screen changed; this image is that region."
        return Frame(
            buf.getvalue(), x1 - x0, y1 - y0, f.t, seq=f.seq, meta=dict(f.meta, crop=[x0, y0, x1 - x0, y1 - y0])
        ), note

    async def _events(self) -> None:
        async for ev in self.backend.events():
            try:
                await self._on_event(ev)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.metrics.errors.append(describe_error(exc, 200))
            if ev.kind == "closed":
                if self.s.live is self:
                    await self.s.live_stop(disconnected=True)
                return

    async def _on_event(self, ev: LiveEvent) -> None:
        after_echo = self._after_echo or self.echo_turn  # a speech start clears echo_turn
        await self._handle_event(ev)
        # After the event was handled, so a call held for the verdict
        # (VERDICT_WAIT_S) resumes only once an echo or a held tail has
        # cancelled it. An event that failed to be handled leaves the wait
        # running: it ends refused.
        if ev.kind == "activity" and ev.active:
            self._after_echo = after_echo
            future = asyncio.get_running_loop().create_future()
            self._due.append((ev.args.get("item_id") or None, self.s.clock.now(), future))
        elif ev.kind == "transcript_failed":
            self._settle_speech(ev.args.get("item_id"), "failed")
        elif ev.kind == "transcript_in" and ev.final:
            if self.echo_turn:
                # An echo or a held tail: refused here too, as a call held
                # for it may have started before a later speech start and
                # be out of reach of the echo's cancel.
                outcome = "echo"
                self._echo_t = self.s.clock.now()
            elif not word_count(ev.text):
                outcome = "empty"
            else:
                recent = self.s.clock.now() - self._echo_t <= self.echo.window
                short = word_count(ev.text) < VERDICT_MIN_WORDS
                outcome = "short" if self._after_echo and recent and short else "judged"
                self._after_echo = False  # the user's own words, however short
            self._settle_speech(ev.args.get("item_id"), outcome)

    def _settle_speech(self, item_id: str | None, outcome: str) -> None:
        """The speech `item_id` names gives `outcome`; without ids (a backend
        that sends none), the oldest one still due. A transcript for no speech
        due, or for an id none of them has, settles nothing."""
        self._prune_due()
        if not self._due:
            return
        if item_id and any(item for item, _, _ in self._due):
            i = next((i for i, (item, _, _) in enumerate(self._due) if item == item_id), None)
            if i is None:
                return
        else:
            i = 0
        _, _, future = self._due.pop(i)
        if not future.done():
            future.set_result(outcome)

    def _prune_due(self) -> None:
        """Drop speeches due longer than VERDICT_STALE_S: they get no transcript."""
        now = self.s.clock.now()
        while self._due and now - self._due[0][1] > VERDICT_STALE_S:
            _, _, future = self._due.pop(0)
            if not future.done():
                future.set_result("lost")

    async def _handle_event(self, ev: LiveEvent) -> None:
        s = self.s
        if ev.kind == "tool_call" and self.closed:
            # close() waits only PUMP_CLOSE_WAIT_S for the event pump: one
            # left behind must never start a tool, so nothing acts after
            # Live is off.
            self.trace.append({"t": round(s.clock.now(), 3), "after_close": ev.name})
            return
        if ev.kind == "tool_call":
            if ev.call_id and (ev.call_id in self._tool_tasks or ev.call_id in self._answered):
                # The same call again (a reconnect that resends it): never a
                # second click. A running call answers when it finishes.
                self.repeated_calls += 1
                self.trace.append({"t": round(s.clock.now(), 3), "repeated_call": ev.name})
                if ev.call_id in self._answered:
                    await self._reply(ev, self._answered[ev.call_id])
                return
            if self.heard_stop:
                self.trace.append({"t": round(s.clock.now(), 3), "refused_after_stop": ev.name})
                await self._reply(ev, {"ok": False, "error": HEARD_STOP})
                return
            if self.echo_turn:
                self.trace.append({"t": round(s.clock.now(), 3), "refused_echo": ev.name})
                await self._reply(ev, {"ok": False, "error": self.echo_error})
                return
            state = self.stream_state
            if state == StreamState.IDLE_PAUSED:
                await self.resume_stream("tool_call")
            elif state == StreamState.STREAMING:
                self.last_activity_t = s.clock.now()
            # A tool call arriving before or during a safety-confirm pause
            # belongs to the pre-resume epoch and is fenced once confirmation
            # finishes (even when approved).
            call_epoch = self.epoch - 1 if state == StreamState.SAFETY_PAUSED else self.epoch
            # What the call waits for is read now, not when its task first
            # runs: a transcript handled in between would be missed.
            t = asyncio.create_task(self._tool(ev, self._verdict_due()))
            self.tasks.add(t)
            epochs = getattr(self, "_call_epochs", None)
            if epochs is not None:
                epochs[t] = call_epoch
            if ev.call_id:
                self._tool_tasks[ev.call_id] = t
                self._tool_start[ev.call_id] = s.clock.now()
                self._queued[t] = False

            def _done(task: asyncio.Task, cid: str = ev.call_id) -> None:
                self.tasks.discard(task)
                self._queued.pop(task, None)
                if (ep := getattr(self, "_call_epochs", None)) is not None:
                    ep.pop(task, None)
                if cid:
                    self._cancelled_calls.discard(cid)
                    self._barged.discard(cid)
                    self._echoed.discard(cid)
                    self._tool_start.pop(cid, None)
                    # Cancelled before it answered: still never run again.
                    self._answered.setdefault(cid, {"ok": False, "error": "cancelled"})
                    if self._tool_tasks.get(cid) is task:
                        self._tool_tasks.pop(cid, None)

            t.add_done_callback(_done)
        elif ev.kind == "tool_cancel":
            for cid in ev.args.get("ids") or ():
                cid_str = str(cid)
                task = self._tool_tasks.get(cid_str)
                if task is not None and not task.done():
                    self._cancelled_calls.add(cid_str)
                    task.cancel()
        elif ev.kind == "transcript_in":
            text = (self.user_text + ev.text) if not ev.final else ev.text
            # A final transcript is the whole utterance, so the next partial
            # starts a new caption, even with no speech start in between.
            self.user_text = "" if ev.final else text
            verdict = self.echo.verdict(ev.text, s.clock.now()) if ev.final else "user"
            if verdict == "echo":
                await self._heard_echo(ev.text)
                return
            if ev.final:
                self.echo_turn = False
            self.trace.append({"t": round(s.clock.now(), 3), "user": text[-200:]})
            await s.emit("live.transcript", role="user", text=text[-400:], final=ev.final)
            if verdict == "tail":
                await self._held_tail(ev.text)
            # The whole utterance, or its last piece ("wait, " + "stop"): a
            # backend that sends the utterance in pieces gives it as args["last"].
            if ev.final and self.duplex and (is_stop(ev.text) or is_stop(ev.args.get("last") or "")):
                await self._spoken_stop()
        elif ev.kind == "transcript_out":
            if self.heard_stop:
                return
            self.agent_text += ev.text
            await s.emit("live.transcript", role="agent", text=self.agent_text[-400:], final=False)
        elif ev.kind == "audio_out":
            if self.speak and not self.heard_stop:
                now = s.clock.now()
                self.playing_until = max(now, self.playing_until) + len(ev.audio) / 2 / OUT_RATE
                self._reply_played = True
                await s.emit_media(3, ev.audio)
                self.voice_out_t = now
        elif ev.kind == "activity":
            self.metrics.speech_events.append((s.clock.now(), ev.active))
            self.trace.append({"t": round(s.clock.now(), 3), "vad": "start" if ev.active else "end"})
            if ev.active:
                self.user_text = ""
                self.echo_turn = False
                self.speech_start_t = s.clock.now()
                if self.stream_state == StreamState.IDLE_PAUSED:
                    await self.resume_stream("vad")
                else:
                    self.last_activity_t = self.speech_start_t
                if self.duplex:
                    self.heard_stop = False
                    await self._barge_in()
            await s.emit("live.activity", who="user", active=ev.active)
        elif ev.kind == "interrupted":
            # Discard the partial reply before either turn_complete or the next reply arrives.
            # What was already said can still come back as an echo, also
            # after a barge-in: the speech that cut it may be that echo.
            self.echo.note(self.agent_text, s.clock.now(), played=self._reply_played)
            self._reply_played = False
            self.agent_text = ""
            self.playing_until = NOT_PLAYING
            self.metrics.interrupts += 1
            await s.emit("live.activity", who="agent", active=False, interrupted=True)
        elif ev.kind == "turn_complete":
            if ev.text and not self.heard_stop:
                self.agent_text = ev.text
            if self.agent_text.strip():
                self.echo.note(self.agent_text, s.clock.now(), played=self._reply_played)
                self.trace.append({"t": round(s.clock.now(), 3), "agent": self.agent_text[-200:]})
                await s.emit("live.transcript", role="agent", text=self.agent_text[-400:], final=True)
            self.agent_text = ""
            self._reply_played = False
        elif ev.kind == "usage" and ev.usage:
            self.metrics.usage.add(ev.usage)
        elif ev.kind == "error":
            self.metrics.errors.append(ev.text[:200])

    async def _barge_in(self) -> None:
        """The user started talking on a full-duplex backend, which sends no
        `interrupted` and cancels nothing itself: tool calls still running
        stop before their next line and answer that the user talked over
        them, and while the agent's voice is still playing the client is
        told to drop it (`interrupted`), as the server does on other models."""
        s = self.s
        for cid, task in list(self._tool_tasks.items()):
            if not task.done():
                self._barged.add(cid)
                task.cancel()
        if s.clock.now() < self.playing_until + PLAYBACK_SLACK_S:
            self.playing_until = NOT_PLAYING
            # What already played can still come back as an echo. The speech
            # that started this barge-in may be that echo, so it is not taken
            # as the user talking over the reply.
            self.echo.note(self.agent_text, s.clock.now(), played=self._reply_played)
            self.agent_text = ""
            self._reply_played = False
            self.metrics.interrupts += 1
            self.trace.append({"t": round(s.clock.now(), 3), "barge_in": True})
            await s.emit("live.activity", who="agent", active=False, interrupted=True)

    async def _heard_echo(self, text: str) -> None:
        """A final user transcript that is Freefall's own recent words: not
        shown as the user, tool calls started since that speech began are
        cancelled, and new ones are refused until the user speaks again."""
        s = self.s
        self.echoes_dropped += 1
        self.trace.append({"t": round(s.clock.now(), 3), "echo_dropped": text[-200:]})
        self._refuse_turn(HEARD_ECHO)

    async def _held_tail(self, text: str) -> None:
        """A final user transcript made only of a question Freefall just
        played, without its first words: "delete the old invoices" after
        "Should I delete the old invoices?". It is shown as the user, since
        it is word for word their answer, but it is also how that question
        sounds coming back cut, so tool calls from that turn are refused
        until the user speaks again (public #3309). Not used when nothing
        played (speak off) or the user talked over the reply."""
        self.tails_held += 1
        self.trace.append({"t": round(self.s.clock.now(), 3), "tail_held": text[-200:]})
        self._refuse_turn(HEARD_TAIL)

    def _refuse_turn(self, error: str) -> None:
        """Refuse tool calls until the user speaks again, and cancel those
        started since this speech began."""
        self.echo_turn = True
        self.echo_error = error
        for cid, task in list(self._tool_tasks.items()):
            if not task.done() and self._tool_start.get(cid, NOT_PLAYING) >= self.speech_start_t:
                self._echoed.add(cid)
                task.cancel()

    async def _spoken_stop(self) -> None:
        """The user's whole utterance was a stop word ("stop", "arrête"...):
        stop like Esc twice (tools, a delegated job), drop the agent's queued
        voice, and refuse its tool calls until the user speaks again."""
        s = self.s
        self.heard_stop = True
        self.playing_until = NOT_PLAYING
        self.agent_text = ""
        self.trace.append({"t": round(s.clock.now(), 3), "spoken_stop": True})
        await self.enter_idle_pause("stop")
        await s.emit("live.activity", who="agent", active=False, interrupted=True)
        await s.stop()

    def _verdict_due(self) -> list[asyncio.Future[str]]:
        """The verdicts a tool call now waits for (VERDICT_WAIT_S): those of
        the speeches still due, when the backend sends final transcripts on
        their own schedule and the speech may be an echo (Freefall's voice
        played within the echo window, or the turn before was an echo).
        Voice plays until `playing_until`: a long reply arrives well before
        it ends. Empty: nothing to wait for."""
        self._prune_due()
        if not self._due or getattr(self.backend, "late_user_transcripts", False) is not True:
            return []
        played = max(self.voice_out_t, self.playing_until)
        voiced = self.speak and self.s.clock.now() - played <= self.echo.window
        return [future for _, _, future in self._due] if voiced or self._after_echo else []

    async def _wait_verdict(self, ev: LiveEvent, due: list[asyncio.Future[str]]) -> str | None:
        """Hold this call until every speech it may come from (`due`, read
        when the call arrived) is judged. None: nothing to wait for, or all
        judged the user's own words. Else why it is refused: a speech was an
        echo or a held tail; it was too short right after an echo; or it got
        no final transcript within VERDICT_WAIT_S, an empty or a failed one."""
        if ev.name in VERDICT_FREE_TOOLS or (
            ev.name == "task" and ev.args.get("op", "status") in VERDICT_FREE_TASK_OPS
        ):
            return None
        if not due:
            return None
        self.calls_held += 1
        self.trace.append({"t": round(self.s.clock.now(), 3), "held_for_verdict": ev.name})
        try:
            async with asyncio.timeout(VERDICT_WAIT_S):  # never wait_for: see tests/test_no_wait_for.py
                await asyncio.gather(*map(asyncio.shield, due))
        except TimeoutError:
            pass
        outcomes = {f.result() if f.done() else "timeout" for f in due}
        if outcomes == {"judged"}:
            return None
        self.calls_unheard += 1
        self.trace.append({"t": round(self.s.clock.now(), 3), "unheard": ev.name, "why": sorted(outcomes)})
        if "echo" in outcomes:
            # A held tail (when the turn has one) names its own reason.
            return getattr(self, "echo_error", HEARD_ECHO)
        return UNCLEAR if "short" in outcomes else UNHEARD

    # ------------------------------------------------------------------- tools
    async def _tool(self, ev: LiveEvent, due: list[asyncio.Future[str]] | None = None) -> None:
        t0 = self.s.clock.now()
        self.last_tool_t = t0
        self.last_activity_t = t0
        handler = {
            "act": self.tool_act,
            "find": self.tool_find,
            "check": self.tool_check,
            "say": self.tool_say,
            "task": self.tool_task,
            "draw": self.tool_draw,
        }.get(ev.name)
        task = asyncio.current_task()
        try:
            if task is not None and self._queued.pop(task, False):
                # A stop came before this call started (cancel_tools): it
                # never runs, and answers as a cancelled call does below.
                raise asyncio.CancelledError
            refused = await self._wait_verdict(ev, due or [])
            if self.closed:
                # Live closed before this call ran: it never acts.
                result = {"ok": False, "error": "stopped: Live is off"}
            elif refused:
                result = {"ok": False, "error": refused}
            elif self.heard_stop:
                result = {"ok": False, "error": HEARD_STOP}  # said while this call waited
            elif handler:
                result = await handler(**ev.args)
            else:
                result = {"ok": False, "error": f"unknown tool {ev.name}"}
        except asyncio.CancelledError:
            if ev.call_id in self._cancelled_calls:
                self._cancelled_calls.discard(ev.call_id)
                raise
            barged = ev.call_id in self._barged
            echoed = ev.call_id in self._echoed
            self._barged.discard(ev.call_id)
            self._echoed.discard(ev.call_id)
            # A user stop (Esc twice, the stop key) asks for no new reply.
            result = (
                {"ok": False, "error": self.echo_error}
                if echoed
                else {"ok": False, "error": BARGED_IN}
                if barged
                else {"ok": False, "cancelled": True, "error": "stopped by the user"}
            )
            await self._reply(ev, result)
            raise
        except TypeError as exc:
            result = {"ok": False, "error": f"bad arguments: {exc}"[:200]}
        except Exception as exc:
            result = {"ok": False, "error": describe_error(exc, 200)}
        finally:
            if task is not None and (epochs := getattr(self, "_call_epochs", None)) is not None:
                epochs.pop(task, None)
        done = self.s.clock.now()
        self.last_tool_t = done
        self.metrics.tool_calls.append(
            {"t": t0, "done_t": done, "name": ev.name, "args": ev.args, "ok": bool(result.get("ok", True))}
        )
        self.trace.append(
            {"t": round(t0, 3), "ms": round((done - t0) * 1000), "tool": ev.name, "args": ev.args, "result": result}
        )
        # The brain console (brain.log) shows each Live tool call and how it
        # ended (public #1359): never its arguments, which can hold typed text.
        # An error can quote the line (`type "..." (denied: ...)`): quoted text is left out.
        err = re.sub(r'"[^"]*"', '"..."', str(result.get("error", "")))[:160]
        outcome = "ok" if result.get("ok", True) else f"error: {err}"
        print(f"live tool {ev.name}: {outcome} ({round((done - t0) * 1000)} ms)", flush=True)
        await self._reply(ev, result)

    async def _reply(self, ev: LiveEvent, result: dict) -> None:
        if ev.call_id:
            self._answered[ev.call_id] = result
            while len(self._answered) > 64:
                self._answered.pop(next(iter(self._answered)))
        try:
            await self.backend.send_tool_result(ev.call_id, ev.name, result)
        except Exception as exc:
            self.metrics.errors.append(f"tool reply: {exc}"[:200])

    def _ref(self, found: Found) -> str:
        key = f"t{len(self.refs) + 1}"
        self.refs[key] = found
        return key

    async def tool_find(self, target: str = "") -> dict:
        f = await self.resolver.find(target, wait_s=0.6)
        if f is None:
            return {"ok": True, "found": False, "target": target}
        await self.s.emit(
            "ink.draw",
            shape="circle",
            params={"x": f.x - 14, "y": f.y - 14, "w": 28, "h": 28},
            color="#4285ff",
            ttl_ms=900,
        )
        return {"ok": True, "found": True, "ref": self._ref(f), "label": f.label, "via": f.via}

    async def _resolve_line(self, line: str) -> tuple[str | None, str | None]:
        """Replace @"target" / @tN with coordinates. Returns (line, error)."""
        m_verb = _VERB.match(line)
        verb = VERB_ALIASES.get(m_verb.group(1).lower(), m_verb.group(1).lower()) if m_verb else ""
        resolved = line
        if verb in REF_VERBS and REF.search(resolved):
            parts: list[str] = []
            pos = 0
            target_at = len(line) - len(line[m_verb.end() :].lstrip())
            for m in REF.finditer(resolved):
                if verb == "point" and m.start() != target_at:
                    continue
                parts.append(resolved[pos : m.start()])
                desc = m.group(1) or m.group(2)
                if desc:
                    f = await self.resolver.find(desc)
                    if f is None:
                        return None, f"could not find {desc!r} on screen"
                    self._ref(f)
                else:
                    f = self.refs.get(m.group(3))
                    if f is None:
                        return None, f"unknown ref {m.group(3)}"
                parts.append(f"{f.x} {f.y}")
                pos = m.end()
            parts.append(resolved[pos:])
            resolved = "".join(parts)
        frame = self.s.ring.newest()
        p = parse_line(resolved, width=frame.width if frame else None, height=frame.height if frame else None)
        if isinstance(p, Rejected):
            return None, f"bad line {line!r}: {p.reason}"
        if p is None:
            return None, f"not a command: {line!r}"
        if p.verb in POINTER:
            pts = (
                [(p.args["x1"], p.args["y1"]), (p.args["x2"], p.args["y2"])]
                if p.verb == "drag"
                else [(p.args["x"], p.args["y"])]
            )
            for x, y in pts:
                near = any(
                    abs(f.x - x) <= RAW_TOLERANCE_PX and abs(f.y - y) <= RAW_TOLERANCE_PX for f in self.refs.values()
                )
                if not near:
                    return None, f'{line!r}: use @"description" or a find ref, not raw coordinates'
        return resolved, None

    async def tool_act(self, lines: list[str] | str = ()) -> dict:
        if isinstance(lines, str):
            lines = [l for l in lines.splitlines() if l.strip()]
        if not lines:
            return {"ok": False, "error": "no lines"}
        # Refuse an oversized batch before taking the turn or sending a line.
        # Running only its first lines and reporting success would make the
        # model retry the whole batch and repeat the part that already ran.
        if len(lines) > ACT_LINE_LIMIT:
            return {"ok": False, "done": [], "error": f"act accepts at most {ACT_LINE_LIMIT} lines. No lines ran."}
        batch = tuple(lines)  # the checked batch, unchanged across awaits
        done: list[str] = []
        denials = self.denials
        call_epoch = self._current_call_epoch()
        async with self.act_lock:
            if self.denials != denials:
                return {"ok": False, "done": done, "error": QUEUED_AFTER_DENY}
            if call_epoch < self.epoch:
                return {"ok": False, "done": done, "error": QUEUED_AFTER_CONFIRM}
            # One turn for the whole batch: a typed request, an instant
            # command or a delegated task cannot start between two lines
            # (while the next target is looked up) and act in the middle.
            with self.s.live_turn() as held:
                if not held:
                    return {
                        "ok": False,
                        "done": done,
                        "error": "busy: another action is running (task stop to cancel it)",
                    }
                for line in batch:
                    if self.closed:
                        return {"ok": False, "done": done, "error": "stopped: Live is off"}
                    try:
                        resolved, err = await self._resolve_line(line.strip())
                    except Exception as exc:
                        # Keep the lines that already ran: a retry of the
                        # rest must not type them again (public #3551).
                        return {"ok": False, "done": done, "error": describe_error(exc, 200)}
                    if err:
                        return {"ok": False, "done": done, "error": err}
                    out = await self.s.live_act([resolved])
                    status = out[-1] if out else "no result"
                    done.append(status)
                    self.last_act_t = self.s.clock.now()
                    if act_unverified(status):
                        # Stop here: a Return or Send after it must not run on
                        # text nobody saw arrive. Not a failure: the line ran.
                        return {
                            "ok": True,
                            "verified": False,
                            "done": done,
                            "not_run": list(batch[len(done) :]),
                            "note": ACT_UNVERIFIED_NOTE,
                        }
                    if act_failed(status):
                        if act_denied(status):
                            self.denials += 1
                        return {"ok": False, "done": done, "error": status}
        return {"ok": True, "done": done}

    async def tool_draw(self, lines: list[str] | str = ()) -> dict:
        """Draw lines only (draw.py), through the same path as act: the brain's
        draw limits, the client's checks. @"target" becomes its centre."""
        if isinstance(lines, str):
            lines = [l for l in lines.splitlines() if l.strip()]
        if not lines:
            return {"ok": False, "error": "no lines"}
        # Refuse an oversized batch before any target is looked up or the
        # turn is taken: drawing only the first lines and reporting success
        # would tell the model it drew everything.
        if len(lines) > DRAW_LINE_LIMIT:
            return {"ok": False, "done": [], "error": f"draw accepts at most {DRAW_LINE_LIMIT} lines. No lines ran."}
        frame = self.s.ring.newest()
        ready: list[str] = []
        for line in lines:
            line = line.strip()
            while m := REF.search(line):
                desc = m.group(1) or m.group(2)
                f = await self.resolver.find(desc) if desc else self.refs.get(m.group(3))
                if f is None:
                    return {"ok": False, "error": f"could not find {desc or m.group(3)!r} on screen"}
                if desc:
                    self._ref(f)
                line = line[: m.start()] + f"{f.x} {f.y}" + line[m.end() :]
            p = parse_line(line, width=frame.width if frame else None, height=frame.height if frame else None)
            if not isinstance(p, Command) or p.verb not in draw.ALL_DRAW_VERBS:
                reason = p.reason if isinstance(p, Rejected) else "not a draw line"
                return {"ok": False, "error": f"{line!r}: {reason}"}
            ready.append(p.raw)
        denials = self.denials
        call_epoch = self._current_call_epoch()
        async with self.act_lock:
            if self.denials != denials:
                return {"ok": False, "done": [], "error": QUEUED_AFTER_DENY}
            if call_epoch < self.epoch:
                return {"ok": False, "done": [], "error": QUEUED_AFTER_CONFIRM}
            if self.closed:
                return {"ok": False, "done": [], "error": "stopped: Live is off"}
            out = await self.s.live_act(ready)
            if any(act_denied(o) for o in out):
                self.denials += 1
        failed = any(o.startswith("busy") or "denied" in o or "error" in o or "not drawn" in o for o in out)
        return {"ok": not failed, "done": out}

    async def tool_check(self, question: str = "") -> dict:
        if self.last_act_t is not None:
            # look at a frame taken after the last action
            await self.s.ring.wait_for(lambda f: f.t > self.last_act_t + 0.15, timeout=1.2)
        frame = self.s.ring.newest()
        if frame is None:
            return {"ok": False, "error": "no screen frame"}
        q = Question(name="check", kind="predicate", instructions=question or "Is the task done?")
        async with asyncio.timeout(8):
            answers = await self.decider.decide([q], images=[frame])
        self.metrics.decisions += 1
        p = answers[0].probability if answers else None
        if p is None:
            return {"ok": False, "error": "no answer"}
        return {"ok": True, "answer": "yes" if p >= 0.5 else "no", "probability": round(p, 2)}

    async def tool_say(self, text: str = "") -> dict:
        self.echo.note(text[:300], self.s.clock.now(), played=self.speak)
        await self.s.emit("say", text=text[:300])
        return {"ok": True}

    async def tool_task(self, op: str = "status", text: str = "") -> dict:
        s = self.s
        if op in ("delegate", "add"):
            if op == "delegate" and not text.strip():
                return {"ok": False, "error": "delegate needs text"}
            if self.closed:
                return {"ok": False, "error": "stopped: Live is off"}
            denials = self.denials
            call_epoch = self._current_call_epoch()
            task = asyncio.current_task()
            in_tool = task is not None and task in getattr(self, "_call_epochs", {})
            if not in_tool and self.act_lock.locked():
                if self.stream_state == StreamState.SAFETY_PAUSED or call_epoch < self.epoch:
                    return {"ok": False, "error": QUEUED_AFTER_CONFIRM}
                return {"ok": False, "error": "busy: another action is running (task stop to cancel it)"}
            async with self.act_lock:
                if self.closed:
                    return {"ok": False, "error": "stopped: Live is off"}
                if self.denials != denials:
                    return {"ok": False, "error": QUEUED_AFTER_DENY}
                if call_epoch < self.epoch:
                    return {"ok": False, "error": QUEUED_AFTER_CONFIRM}
                if op == "delegate":
                    try:
                        # The live model wrote this text: never a user task for memory.
                        t = await s.start(text, user=False)
                    except ValueError as exc:
                        return {"ok": False, "error": str(exc)}
                    watcher = asyncio.create_task(self._watch_delegate(t["task_id"], t.get("list")))
                    self.tasks.add(watcher)
                    watcher.add_done_callback(self.tasks.discard)
                    return {
                        "ok": True,
                        "task_id": t["task_id"],
                        "state": t["state"],
                        **({"list": t["list"]} if t.get("list") else {}),  # a task list: every task id, in order
                        "note": "the planner is working; you will get a note when it ends",
                    }
                t = s.tasks.add(text)
                await s.publish_tasks()
                return {"ok": True, "task_id": t.id}
        if op == "stop":
            await s.stop(reason="The live conversation stopped the task")
            return {"ok": True}
        return {"ok": True, "tasks": [s.describe(t) for t in s.tasks.recent(8)]}

    async def _watch_delegate(self, task_id: int, listed: list[int] | None = None) -> None:
        """Wait for the delegated task, or the whole task list it started;
        cancelled (Live closed, its tools stopped), it stops them too."""
        s = self.s
        job = s.job
        if not listed:
            if job is not None:
                await asyncio.gather(job, return_exceptions=True)  # a cancel here cancels the job
            d = s.describe(s.tasks.get(task_id))
            note = (d.get("notes") or [""])[-1]
            await self.backend.send_text(
                f"[Freefall note] Delegated task #{task_id} ended ({d['state']}): {note}"[:500]
            )
            return
        runner = s.list_job
        try:
            if runner is not None:
                await asyncio.shield(runner)
        except asyncio.CancelledError:
            # The list first (so no next task starts), then the task it runs:
            # every task of it ends stopped, as for a single delegated task.
            if runner is not None and not runner.done():
                runner.cancel()
            if s.list_job is runner and s.job is not None and not s.job.done():
                s.job.cancel()
            raise
        except Exception:
            pass  # the list reports its own failure
        parts = []
        for tid in listed:
            if (t := s.tasks.get(tid)) is None:
                continue
            d = s.describe(t)
            note = (d.get("notes") or [""])[-1]
            parts.append(f"#{tid} {d['state']}" + (f": {note}" if note else ""))
        await self.backend.send_text(("[Freefall note] Delegated task list ended. " + "; ".join(parts))[:500])

    # ----------------------------------------------------------------- report
    def summary(self) -> dict[str, Any]:
        m = self.metrics
        mins = max(1e-6, (self.s.clock.now() - m.started_t) / 60)
        errors = m.errors[-5:]
        if dropped := m.dropped_audio_chunks:
            unit = "chunk" if dropped == 1 else "chunks"
            errors.append(f"Live audio queue full. Dropped {dropped} {unit}.")
        return {
            "provider": self.backend.name,
            "frames_sent": m.frames_sent,
            "frames_per_min": round(m.frames_sent / mins, 1),
            "crops_sent": m.crops_sent,
            "audio_s": round(m.audio_s, 1),
            "tool_calls": len(m.tool_calls),
            "usage": json.loads(json.dumps(m.usage.__dict__)),
            "cost_usd": round(m.usage.cost(self.backend.model) + mins * PER_MINUTE.get(self.backend.model, 0.0), 5),
            "resolver": dict(self.resolver.stats),
            "decisions": m.decisions,
            "interrupts": m.interrupts,
            "errors": errors[-5:],
        }
