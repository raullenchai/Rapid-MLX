"""Shared types for always-on live sessions.

A live backend is one persistent realtime session with a multimodal model:
mic audio and screen frames go in continuously, and events come out (user and
agent transcripts, agent audio, function calls, barge-in, usage). The
`LiveAgent` (agent.py) turns function calls into Freefall line commands.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol, Sequence

from ..types import Frame, ToolSpec

# $ per 1M tokens, from research/08-pricing.md (paid tier, 2026-12-14).
# Keys: in_text, in_audio, in_image, out_text, out_audio.
PRICES: dict[str, dict[str, float]] = {
    "gemini-live-1": dict(in_text=0.75, in_audio=3.00, in_image=1.00, out_text=4.50, out_audio=12.00),
    "gemini-4-live": dict(in_text=0.75, in_audio=3.00, in_image=1.00, out_text=4.50, out_audio=12.00),
    # Duplex bills session minutes (PER_MINUTE); tokens are its thinking only.
    "gemini-live-duplex-1": dict(in_text=1.50, in_audio=0, in_image=0, out_text=7.50, out_audio=0),
    "gpt-realtime-2.1": dict(in_text=4.00, in_audio=32.00, in_image=5.00, out_text=24.00, out_audio=64.00),
    "gpt-realtime-2.1-mini": dict(in_text=0.60, in_audio=10.00, in_image=0.80, out_text=2.40, out_audio=20.00),
    "qwen3.8-omni-flash-realtime": dict(in_text=0.23, in_audio=0.93, in_image=0.23, out_text=0.70, out_audio=1.87),
    # planner and helper models
    "gemini-3.5-flash-lite": dict(in_text=0.30, in_audio=0.30, in_image=0.30, out_text=2.50, out_audio=2.50),
    "gemini-3.1-flash-lite": dict(in_text=0.25, in_audio=0.50, in_image=0.25, out_text=1.50, out_audio=1.50),
    "gpt-6-luna": dict(in_text=0.10, in_audio=0.10, in_image=0.10, out_text=0.50, out_audio=0.50),
}
# $ per session minute for models billed by time (paid tier, 2026-12-17):
# gemini-live-duplex-1 is $0.09 audio + $0.015 for 1 fps video.
PER_MINUTE: dict[str, float] = {"gemini-live-duplex-1": 0.105}
DECISIONS_PER_M_INPUT = 0.10  # OpenAI Decisions API, output free
STT_PER_MIN = {"gpt-4o-mini-transcribe": 0.003, "gpt-4o-transcribe": 0.006}


@dataclass
class Usage:
    """Token counts by modality, summed over a session."""

    in_text: int = 0
    in_audio: int = 0
    in_image: int = 0
    out_text: int = 0
    out_audio: int = 0

    def add(self, other: "Usage") -> None:
        for k in self.__dataclass_fields__:
            setattr(self, k, getattr(self, k) + getattr(other, k))

    def cost(self, model: str) -> float:
        p = PRICES.get(model)
        if p is None:
            return 0.0
        return sum(getattr(self, k) * p[k] for k in p) / 1e6

    def total(self) -> int:
        return sum(getattr(self, k) for k in self.__dataclass_fields__)


@dataclass
class LiveEvent:
    """One thing that happened in the live session.

    kind: transcript_in | transcript_out | audio_out | tool_call | tool_cancel |
          interrupted | activity | turn_complete | usage | error | closed |
          transcript_failed (no final transcript is coming for a speech)

    args["item_id"], when a backend sends it on an `activity` start and on a
    final `transcript_in` or `transcript_failed`, ties the transcript to its
    speech.
    """

    kind: str
    text: str = ""
    final: bool = False
    call_id: str = ""
    name: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    audio: bytes = b""
    active: bool = False
    usage: Usage | None = None


class LiveBackend(Protocol):
    name: str  # "gemini-live:gemini-4-live"
    model: str
    max_fps: float  # frames per second the provider accepts
    # Optional `burst_fps`: changed frames per second for `LiveAgent.burst_s`
    # after an act (default max_fps); never above what the provider accepts.
    audio_rate: int  # PCM16 sample rate the provider wants (we resample if needed)
    prefers_crops: bool  # each image is a separate, costly item: send changed regions

    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None: ...
    async def send_audio(self, pcm: bytes, rate: int) -> None: ...
    async def send_frame(self, frame: Frame, note: str = "") -> bool: ...
    async def send_text(self, text: str) -> None: ...
    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None: ...
    def events(self) -> AsyncIterator[LiveEvent]: ...
    async def close(self) -> None: ...


def resample_pcm16(pcm: bytes, src: int, dst: int) -> bytes:
    """Linear resample of mono PCM16LE. Cheap and good enough for speech."""
    if src == dst or not pcm:
        return pcm
    import array

    a = array.array("h")
    a.frombytes(pcm[: len(pcm) // 2 * 2])
    n = len(a)
    m = max(1, int(n * dst / src))
    out = array.array("h", bytes(2 * m))
    ratio = src / dst
    for i in range(m):
        x = i * ratio
        j = int(x)
        f = x - j
        s0 = a[j] if j < n else a[-1]
        s1 = a[j + 1] if j + 1 < n else s0
        out[i] = int(s0 + (s1 - s0) * f)
    return out.tobytes()
