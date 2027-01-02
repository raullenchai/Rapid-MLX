"""Gemini Live backend for the always-on session (default: gemini-live-1).

Audio and video go in through `realtimeInput`, function calls come back as
`toolCall` and are answered with `toolResponse`. Built on
`providers.gemini_live.GeminiLiveSession`, which handles the 1 fps video cap,
context window compression (past the 2-minute audio+video cap) and session
resumption (past the 10-minute socket cap and the 120 s idle close).
"""

from __future__ import annotations

import base64
from typing import Any, AsyncIterator, Sequence

from ..providers.gemini_live import (
    DEFAULT_BASE_URL,
    GeminiLiveSession,
    LiveSessionConfig,
    ProviderError,
)
from ..providers.gemini import stream_error_text
from ..redact import redact
from ..types import Frame, ToolSpec
from .base import LiveEvent, Usage, resample_pcm16


def usage_from(meta: dict[str, Any]) -> Usage:
    """`usageMetadata` -> Usage. Each turn bills the whole context window."""
    u = Usage()
    for d in meta.get("promptTokensDetails") or []:
        n = int(d.get("tokenCount") or 0)
        m = d.get("modality")
        if m == "AUDIO":
            u.in_audio += n
        elif m in ("IMAGE", "VIDEO"):
            u.in_image += n
        else:
            u.in_text += n
    if not meta.get("promptTokensDetails"):
        u.in_text += int(meta.get("promptTokenCount") or 0)
    for d in meta.get("responseTokensDetails") or []:
        n = int(d.get("tokenCount") or 0)
        if d.get("modality") == "AUDIO":
            u.out_audio += n
        else:
            u.out_text += n
    if not meta.get("responseTokensDetails"):
        u.out_text += int(meta.get("responseTokenCount") or 0)
    u.out_text += int(meta.get("thoughtsTokenCount") or 0)
    return u


class GeminiLiveBackend:
    max_fps = 1.0
    # Gemini Live accepts at most 1 frame per second (docs/providers-gemini.md);
    # faster frames are dropped by the session, so no faster burst after an act.
    burst_fps = 1.0
    audio_rate = 16_000  # native rate; the API also resamples other rates
    prefers_crops = False  # frames are a video stream: keep them whole

    def __init__(
        self,
        model: str = "gemini-4-live",
        *,
        api_key: str | None,
        base_url: str = DEFAULT_BASE_URL,
        silence_ms: int | None = 300,
        proactive_video: bool = False,
        thinking_level: str | None = None,
        media_resolution: str | None = "MEDIA_RESOLUTION_LOW",
    ):
        if not api_key:
            raise ProviderError("no Gemini API key (set GEMINI_API_KEY)")
        self.model = model.removeprefix("models/")
        self.name = f"gemini-live:{self.model}"
        self._key = api_key
        self.base_url = base_url
        self.config = LiveSessionConfig(
            input_audio_transcription=True,
            silence_duration_ms=silence_ms,
            proactive_video=proactive_video,
            thinking_level=thinking_level,
            media_resolution=media_resolution,
            max_reconnects=1_000_000,
        )
        self.session: GeminiLiveSession | None = None
        self.frames_sent = 0
        self._paused = False

    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        self.session = GeminiLiveSession(
            model=self.model,
            api_key=self._key,
            base_url=self.base_url,
            config=self.config,
            system_instruction=system,
            tools=tools,
        )
        await self.session.connect()

    @property
    def reconnects(self) -> int:
        return self.session.state.reconnect_count if self.session else 0

    @property
    def idle_s(self) -> float:
        s = self.session
        if s is None or s.last_send_at is None:
            return 0.0
        return s._clock() - s.last_send_at

    @property
    def paused(self) -> bool:
        return self._paused

    async def set_paused(self, paused: bool) -> None:
        """Pause or resume media egress; flush server VAD with audioStreamEnd on pause."""
        want = bool(paused)
        was = self._paused
        self._paused = want
        if want and not was and self.session is not None:
            try:
                await self.session.send_audio_end()
            except Exception:
                pass

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        if self._paused:
            return
        chunk = resample_pcm16(pcm, rate, self.audio_rate)
        await self.session.send_audio(chunk, sample_rate=self.audio_rate)

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        if self._paused:
            return False
        ok = await self.session.send_frame(frame, wait=False)
        if ok:
            self.frames_sent += 1
        return ok

    async def send_text(self, text: str) -> None:
        await self.session.send_text(text)

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        await self.session.send_tool_response([{"id": call_id, "name": name, "response": result}])

    async def events(self) -> AsyncIterator[LiveEvent]:
        s = self.session
        # Gemini sends the user's words in pieces, and `finished` marks the last
        # piece, not the whole utterance. LiveEvent's final transcript is the
        # whole utterance (as OpenAI Realtime sends it), so the pieces are kept
        # here until the last one arrives (#1807). Only `finished` and
        # ACTIVITY_START end them, never turnComplete: input transcription has
        # no guaranteed ordering with the other server messages, so talking
        # over the model, the first words can come before the turnComplete
        # of the turn they interrupt. The final also carries the last piece
        # with words in it (args["last"]): LiveAgent checks it for a spoken
        # stop too, so "wait, stop" still stops as its last piece did before.
        heard = last = ""
        while True:
            try:
                msg = await s.recv_message()
            except ProviderError as exc:
                yield LiveEvent("error", text=str(exc))
                yield LiveEvent("closed")
                return
            if "error" in msg:
                err = msg["error"]
                yield LiveEvent("error", text=redact(stream_error_text(err), (self._key,)))
                continue
            call = msg.get("toolCall")
            if isinstance(call, dict):
                for fc in call.get("functionCalls") or []:
                    yield LiveEvent(
                        "tool_call", call_id=str(fc.get("id", "")), name=fc.get("name", ""), args=fc.get("args") or {}
                    )
            cancel = msg.get("toolCallCancellation") or msg.get("tool_call_cancellation")
            if isinstance(cancel, dict):
                ids = [str(i) for i in (cancel.get("ids") or [])]
                if ids:
                    yield LiveEvent("tool_cancel", args={"ids": ids})
            va = msg.get("voiceActivity")
            if isinstance(va, dict):
                if va.get("type") == "ACTIVITY_START":
                    heard = last = ""
                yield LiveEvent("activity", active=va.get("type") == "ACTIVITY_START")
            sc = msg.get("serverContent")
            if isinstance(sc, dict):
                tx = sc.get("inputTranscription")
                if isinstance(tx, dict):
                    piece = tx.get("text") or ""
                    heard += piece
                    last = piece if piece.strip() else last
                    if tx.get("finished"):
                        if heard:
                            yield LiveEvent("transcript_in", text=heard, final=True, args={"last": last})
                        heard = last = ""
                    elif piece:
                        yield LiveEvent("transcript_in", text=piece)
                # Text riding on the interrupted message is the tail of the
                # reply just cut off. LiveAgent clears its reply on
                # "interrupted", so yielding that tail after it would open the
                # next reply with it. Display only: audio is left as it was.
                interrupted = bool(sc.get("interrupted"))
                if interrupted:
                    yield LiveEvent("interrupted")
                turn = sc.get("modelTurn")
                if isinstance(turn, dict):
                    for part in turn.get("parts") or []:
                        if not isinstance(part, dict) or part.get("thought"):
                            continue
                        inline = part.get("inlineData")
                        if isinstance(inline, dict) and inline.get("data"):
                            yield LiveEvent("audio_out", audio=base64.b64decode(inline["data"]))
                        if part.get("text") and not interrupted:
                            yield LiveEvent("transcript_out", text=part["text"])
                out = sc.get("outputTranscription")
                if isinstance(out, dict) and out.get("text") and not interrupted:
                    yield LiveEvent("transcript_out", text=out["text"])
                if sc.get("turnComplete") and sc.get("interactionStatus") != "IN_PROGRESS":
                    yield LiveEvent("turn_complete")
            meta = msg.get("usageMetadata")
            if isinstance(meta, dict):
                yield LiveEvent("usage", usage=usage_from(meta))

    async def close(self) -> None:
        if self.session is not None:
            await self.session.close()


def create(model: str, config, **kw) -> GeminiLiveBackend:
    return GeminiLiveBackend(
        model or "gemini-live-1",
        api_key=config.api_key("gemini"),
        base_url=config.base_url("gemini") or DEFAULT_BASE_URL,
        **kw,
    )
