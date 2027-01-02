"""Google Gemini Live API provider (bidirectional WebSocket).

Streams raw 16 kHz mono PCM16LE mic audio chunks and change-gated JPEG screen
frames (strictly capped at <= 1 fps) over `BidiGenerateContent`, yields text
deltas as they arrive (via `outputAudioTranscription` for native-audio models
like `gemini-4-live`, plus any non-thought text parts), supports VAD and
explicit client barge-in cancellation, and configures both
`contextWindowCompression` and `sessionResumption` so audio+video sessions
survive past the 2-minute uncompressed limit and 10-minute socket lifetime.
"""

from __future__ import annotations

import asyncio
import base64
import json
import ssl
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Mapping, Sequence
from urllib.parse import urlparse

import certifi
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from ..config import ws_proxy
from ..redact import redact
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec

DEFAULT_MODEL = "gemini-4-live"
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
# What a turn with images and no prompt asks.
DEFAULT_PROMPT = "Describe what is on screen and suggest the next step."
DEFAULT_AUDIO_SAMPLE_RATE = 16_000
MAX_VIDEO_FPS = 1.0
RESUMPTION_HANDLE_TTL_S = 2 * 60 * 60  # 2 hours per Gemini Live API docs
DEFAULT_RECV_TIMEOUT_S = 60.0


def build_ws_url(base_url: str = DEFAULT_BASE_URL) -> str:
    """Build the BidiGenerateContent WebSocket URL from a Gemini REST base URL."""
    parsed = urlparse(base_url or DEFAULT_BASE_URL)
    if parsed.scheme in {"ws", "wss"} and "BidiGenerateContent" in parsed.path:
        return base_url
    scheme = "ws" if parsed.scheme in {"http", "ws"} else "wss"
    host = parsed.netloc or "generativelanguage.googleapis.com"
    segments = [s for s in parsed.path.split("/") if s]
    version = segments[0] if segments and segments[0].startswith("v") else "v1beta"
    return f"{scheme}://{host}/ws/google.ai.generativelanguage.{version}.GenerativeService.BidiGenerateContent"


def _decode_ws_message(raw: str | bytes | bytearray) -> dict[str, Any]:
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ProviderError("Gemini Live sent a non-object WebSocket payload")
    return data


@dataclass
class LiveSessionConfig:
    """Configuration for a Gemini Live API session."""

    response_modalities: tuple[str, ...] = ("AUDIO",)
    output_audio_transcription: bool = True
    input_audio_transcription: bool = False
    audio_sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE
    max_fps: float = MAX_VIDEO_FPS
    # Context window compression keeps audio+video sessions running past 2 min.
    enable_context_compression: bool = True
    compression_trigger_tokens: int | None = None
    compression_target_tokens: int | None = None
    # Session resumption carries state across ~10 min WebSocket rotations.
    enable_session_resumption: bool = True
    # Barge-in: START_OF_ACTIVITY_INTERRUPTS cancels generation when user speaks.
    activity_handling: str = "START_OF_ACTIVITY_INTERRUPTS"
    disable_automatic_vad: bool = False
    silence_duration_ms: int | None = None
    prefix_padding_ms: int | None = None
    turn_coverage: str | None = None
    media_resolution: str | None = None
    thinking_level: str | None = None
    proactive_video: bool = False
    max_reconnects: int = 3
    recv_timeout_s: float = DEFAULT_RECV_TIMEOUT_S

    def clamped_min_frame_interval(self) -> float:
        fps = min(max(self.max_fps, 0.05), MAX_VIDEO_FPS)
        return 1.0 / fps


def build_setup_message(
    model: str,
    cfg: LiveSessionConfig,
    *,
    system_instruction: str = "",
    tools: Sequence[ToolSpec] = (),
    max_tokens: int | None = None,
    resumption_handle: str | None = None,
) -> dict[str, Any]:
    """Construct the initial `BidiGenerateContentSetup` client message."""
    model_resource = model if model.startswith("models/") else f"models/{model}"
    gen_cfg: dict[str, Any] = {
        "responseModalities": list(cfg.response_modalities),
    }
    if max_tokens is not None and max_tokens > 0:
        gen_cfg["maxOutputTokens"] = max_tokens
    if cfg.media_resolution:
        gen_cfg["mediaResolution"] = cfg.media_resolution
    if cfg.thinking_level:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": cfg.thinking_level}

    setup: dict[str, Any] = {
        "model": model_resource,
        "generationConfig": gen_cfg,
    }
    if system_instruction:
        setup["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    if tools:
        # Deeper thinking on gemini-4-live (LOW/MEDIUM/HIGH) requires NON_BLOCKING declarations.
        non_blocking = bool(cfg.thinking_level and cfg.thinking_level.strip().upper() in {"LOW", "MEDIUM", "HIGH"})
        setup["tools"] = [
            {
                "functionDeclarations": [
                    {
                        "name": t.name,
                        "description": t.description,
                        **({"parameters": t.parameters} if t.parameters else {}),
                        **({"behavior": "NON_BLOCKING"} if non_blocking else {}),
                    }
                    for t in tools
                ]
            }
        ]
    if cfg.output_audio_transcription:
        setup["outputAudioTranscription"] = {}
    if cfg.input_audio_transcription:
        setup["inputAudioTranscription"] = {}

    # Realtime input & barge-in configuration.
    rt_cfg: dict[str, Any] = {"activityHandling": cfg.activity_handling}
    aad: dict[str, Any] = {}
    if cfg.disable_automatic_vad:
        aad["disabled"] = True
    if cfg.silence_duration_ms is not None:
        aad["silenceDurationMs"] = int(cfg.silence_duration_ms)
    if cfg.prefix_padding_ms is not None:
        aad["prefixPaddingMs"] = int(cfg.prefix_padding_ms)
    if aad:
        rt_cfg["automaticActivityDetection"] = aad
    if cfg.turn_coverage:
        rt_cfg["turnCoverage"] = cfg.turn_coverage
    setup["realtimeInputConfig"] = rt_cfg

    if cfg.enable_context_compression:
        sliding: dict[str, Any] = {}
        if cfg.compression_target_tokens is not None:
            sliding["targetTokens"] = str(int(cfg.compression_target_tokens))
        comp: dict[str, Any] = {"slidingWindow": sliding}
        if cfg.compression_trigger_tokens is not None:
            comp["triggerTokens"] = str(int(cfg.compression_trigger_tokens))
        setup["contextWindowCompression"] = comp

    if cfg.enable_session_resumption:
        resumption: dict[str, Any] = {}
        if resumption_handle:
            resumption["handle"] = resumption_handle
        setup["sessionResumption"] = resumption

    if cfg.proactive_video:
        setup["proactivity"] = {"proactiveAudio": True, "proactiveVideo": True}

    return {"setup": setup}


@dataclass
class LiveSessionState:
    """Observable session state for resumption, GoAway, and barge-in tracking."""

    resumption_handle: str | None = None
    resumption_handle_at: float | None = None
    resumable: bool = False
    go_away_received: bool = False
    go_away_time_left: str | None = None
    reconnect_count: int = 0
    interrupted_count: int = 0
    frames_sent: int = 0
    frames_dropped_rate_limit: int = 0
    audio_bytes_sent: int = 0
    cancelled_tool_ids: list[str] = field(default_factory=list)

    def valid_handle(self, now: float | None = None) -> str | None:
        if not self.resumption_handle or self.resumption_handle_at is None:
            return None
        ts = time.monotonic() if now is None else now
        if (ts - self.resumption_handle_at) >= RESUMPTION_HANDLE_TTL_S:
            return None
        return self.resumption_handle


class GeminiLiveSession:
    """Managed persistent Gemini Live WebSocket session with 1 fps cap,
    barge-in cancel, context compression, and automatic session resumption.
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        config: LiveSessionConfig | None = None,
        system_instruction: str = "",
        tools: Sequence[ToolSpec] = (),
        max_tokens: int | None = None,
        state: LiveSessionState | None = None,
        on_audio: Callable[[bytes], None] | None = None,
        on_input_transcription: Callable[[str], None] | None = None,
        on_interrupt: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model = model.removeprefix("models/")
        self._key = api_key
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.config = config or LiveSessionConfig()
        self.system_instruction = system_instruction
        self.tools = tuple(tools)
        self.max_tokens = max_tokens
        self.state = state if state is not None else LiveSessionState()
        self.on_audio = on_audio
        self.on_input_transcription = on_input_transcription
        self.on_interrupt = on_interrupt
        self._clock = clock

        self._ws_cm: Any = None
        self._ws: Any = None
        self._send_lock = asyncio.Lock()
        self._last_frame_at: float | None = None
        self._cancel_event = asyncio.Event()
        self._closed = False
        self.last_send_at: float | None = None

    async def __aenter__(self) -> GeminiLiveSession:
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def connect(self, timing: StreamTiming | None = None) -> None:
        """Open the WebSocket, send `setup`, and wait for `setupComplete`."""
        self._closed = False
        url = build_ws_url(self.base_url)
        ssl_ctx = ssl.create_default_context(cafile=certifi.where()) if url.startswith("wss://") else None
        self._ws_cm = connect(
            url,
            ssl=ssl_ctx,
            additional_headers={"x-goog-api-key": self._key},
            proxy=ws_proxy(url),
        )
        self._ws = await self._ws_cm.__aenter__()
        try:
            if timing is not None:
                timing.mark_headers()

            setup_msg = build_setup_message(
                self.model,
                self.config,
                system_instruction=self.system_instruction,
                tools=self.tools,
                max_tokens=self.max_tokens,
                resumption_handle=self.state.valid_handle(self._clock()),
            )
            await self._send_json(setup_msg)
            await self._await_setup_complete()
        except BaseException:
            # A socket that never finished setup is closed, not left in self._ws.
            await self.close()
            raise

    def _ws_closed_error(self, exc: ConnectionClosed) -> ProviderError:
        close = exc.rcvd or exc.sent
        code = close.code if close is not None else 1006
        reason = redact((close.reason or "").strip(), (self._key,)) if close is not None else ""
        detail = f"code={code}, reason={reason}" if reason else f"code={code}"
        return ProviderError(f"Gemini Live WebSocket closed ({detail})")

    async def _await_setup_complete(self) -> None:
        deadline = self._clock() + self.config.recv_timeout_s
        while True:
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise ProviderError("Gemini Live setup timed out")
            try:
                # asyncio.timeout, not wait_for: on Python 3.11 wait_for drops
                # a cancel that lands as a message arrives.
                async with asyncio.timeout(remaining):
                    raw = await self._ws.recv()
            except TimeoutError as exc:
                raise ProviderError("Gemini Live setup timed out") from exc
            except ConnectionClosed as exc:
                raise self._ws_closed_error(exc) from exc
            msg = _decode_ws_message(raw)
            self._handle_control_fields(msg)
            if "error" in msg:
                status = msg["error"].get("status") or msg["error"].get("code") or "unknown"
                raise ProviderError(f"Gemini Live setup error: {redact(str(status), (self._key,))}")
            if "setupComplete" in msg or "setup_complete" in msg:
                return

    async def close(self) -> None:
        self._closed = True
        cm = self._ws_cm
        self._ws_cm = None
        self._ws = None
        if cm is not None:
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                pass

    async def reconnect(self, timing: StreamTiming | None = None) -> bool:
        """Reconnect using the latest valid session resumption handle."""
        if not self.config.enable_session_resumption:
            return False
        if self.state.reconnect_count >= self.config.max_reconnects:
            return False
        if not self.state.valid_handle(self._clock()):
            return False
        await self.close()
        self.state.reconnect_count += 1
        self.state.go_away_received = False
        await self.connect(timing=timing)
        return True

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self._ws is None and not self._closed:
            # A socket rotation (goAway or drop) is in progress: wait for it.
            for _ in range(50):
                await asyncio.sleep(0.1)
                if self._ws is not None or self._closed:
                    break
        if self._ws is None:
            raise ProviderError("Gemini Live WebSocket is not connected")
        async with self._send_lock:
            await self._ws.send(json.dumps(payload))
        self.last_send_at = self._clock()

    async def send_tool_response(self, responses: Sequence[Mapping[str, Any]]) -> None:
        """Answer `toolCall.functionCalls` (each: id, name, response)."""
        await self._send_json({"toolResponse": {"functionResponses": [dict(r) for r in responses]}})

    async def recv_message(self) -> dict[str, Any]:
        """Next server message for an always-on session (no turn boundaries).

        Reconnects with the saved resumption handle when the socket drops, and
        rotates proactively after `goAway` so the 10-minute socket cap never
        ends the session.
        """
        while True:
            if self.state.go_away_received and self.state.valid_handle(self._clock()):
                if not await self._rotate():
                    raise ProviderError("Gemini Live WebSocket rotation failed")
            ws = self._ws
            if ws is None:
                raise ProviderError("Gemini Live WebSocket is not connected")
            try:
                raw = await ws.recv()
            except ConnectionClosed as exc:
                if not self._closed and self.state.valid_handle(self._clock()) and await self._rotate():
                    continue
                raise self._ws_closed_error(exc) from exc
            msg = _decode_ws_message(raw)
            self._handle_control_fields(msg)
            return msg

    async def _rotate(self) -> bool:
        """Open a new socket with the resumption handle (no reconnect budget)."""
        cm = self._ws_cm
        self._ws_cm = None
        self._ws = None
        if cm is not None:
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                pass
        self.state.reconnect_count += 1
        self.state.go_away_received = False
        try:
            await self.connect()
        except Exception:
            return False
        return True

    async def send_audio(self, pcm_chunk: bytes, *, sample_rate: int | None = None) -> None:
        """Send one raw 16-bit little-endian mono PCM audio chunk."""
        if not pcm_chunk:
            return
        rate = sample_rate or self.config.audio_sample_rate
        self.state.audio_bytes_sent += len(pcm_chunk)
        await self._send_json(
            {
                "realtimeInput": {
                    "audio": {
                        "mimeType": f"audio/pcm;rate={rate}",
                        "data": base64.b64encode(pcm_chunk).decode("ascii"),
                    }
                }
            }
        )

    async def send_audio_end(self) -> None:
        """Flush cached server audio at end of utterance or mic pause."""
        await self._send_json({"realtimeInput": {"audioStreamEnd": True}})

    async def send_frame(self, frame: Frame, *, wait: bool = False) -> bool:
        """Send a JPEG screen frame, enforcing Gemini Live's <= 1 fps cap.

        Returns True if the frame was sent, False if dropped due to rate cap.
        When `wait=True`, sleeps until the next 1 fps slot instead of dropping.
        """
        min_interval = self.config.clamped_min_frame_interval()
        now = self._clock()
        if self._last_frame_at is not None:
            elapsed = now - self._last_frame_at
            if elapsed < min_interval:
                if not wait:
                    self.state.frames_dropped_rate_limit += 1
                    return False
                await asyncio.sleep(min_interval - elapsed)
                now = self._clock()

        self._last_frame_at = now
        self.state.frames_sent += 1
        await self._send_json(
            {
                "realtimeInput": {
                    "video": {
                        "mimeType": frame.mime,
                        "data": frame.b64(),
                    }
                }
            }
        )
        return True

    async def send_text(self, text: str) -> None:
        """Send realtime text input."""
        if not text:
            return
        await self._send_json({"realtimeInput": {"text": text}})

    async def send_client_content(
        self, messages: Sequence[Message], *, turn_complete: bool = True, images: Sequence[Frame] = ()
    ) -> None:
        """Send structured conversation turns via `clientContent`. `images` go
        as inlineData parts before the text of the last user turn (a new user
        turn when there is none), in order, so the turn is answered with them."""
        turns: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                continue
            role = "model" if m.role == "assistant" else "user"
            turns.append({"role": role, "parts": [{"text": m.content}]})
        if images:
            last = next((t for t in reversed(turns) if t["role"] == "user"), None)
            if last is None:
                last = {"role": "user", "parts": []}
                turns.append(last)
            inline = [{"inlineData": {"mimeType": f.mime, "data": f.b64()}} for f in images]
            last["parts"] = inline + last["parts"]
            self.state.frames_sent += len(images)
        if not turns and not turn_complete:
            return
        await self._send_json({"clientContent": {"turns": turns, "turnComplete": turn_complete}})

    async def cancel(self) -> None:
        """Barge-in cancel: stop yielding the active turn and interrupt server generation."""
        self._cancel_event.set()
        if self.on_interrupt is not None:
            self.on_interrupt()
        if self._ws is not None and not self._closed:
            try:
                if self.config.disable_automatic_vad:
                    await self._send_json({"realtimeInput": {"activityStart": {}}})
                else:
                    # Per BidiGenerateContentClientContent docs, a clientContent message
                    # interrupts any in-flight model generation.
                    await self._send_json({"clientContent": {"turns": [], "turnComplete": False}})
            except Exception:
                pass

    def reset_cancel(self) -> None:
        self._cancel_event.clear()

    def _handle_control_fields(self, msg: Mapping[str, Any]) -> None:
        update = msg.get("sessionResumptionUpdate") or msg.get("session_resumption_update")
        if isinstance(update, Mapping):
            self.state.resumable = bool(update.get("resumable", False))
            handle = update.get("newHandle") or update.get("new_handle")
            if isinstance(handle, str) and handle:
                self.state.resumption_handle = handle
                self.state.resumption_handle_at = self._clock()

        go_away = msg.get("goAway") or msg.get("go_away")
        if isinstance(go_away, Mapping):
            self.state.go_away_received = True
            tl = go_away.get("timeLeft") or go_away.get("time_left")
            if tl is not None:
                self.state.go_away_time_left = str(tl)

        tool_cancel = msg.get("toolCallCancellation") or msg.get("tool_call_cancellation")
        if isinstance(tool_cancel, Mapping):
            ids = tool_cancel.get("ids")
            if isinstance(ids, list):
                self.state.cancelled_tool_ids.extend(str(i) for i in ids)

    async def receive_turn(self, *, timing: StreamTiming | None = None) -> AsyncIterator[str]:
        """Yield text deltas for the active model turn until complete or cancelled.

        Automatically reconnects with the saved session resumption handle if the
        server rotates the WebSocket (`goAway` or connection drop).
        """
        self._cancel_event.clear()
        while True:
            if self._cancel_event.is_set():
                return

            try:
                recv_task = asyncio.create_task(self._ws.recv())
                cancel_task = asyncio.create_task(self._cancel_event.wait())
                done, pending = await asyncio.wait(
                    {recv_task, cancel_task},
                    timeout=self.config.recv_timeout_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                    try:
                        await task
                    except BaseException:
                        pass
                if not done:
                    raise ProviderError("Gemini Live receive timed out")
                if cancel_task in done and self._cancel_event.is_set():
                    return
                raw = recv_task.result()
            except ConnectionClosed as exc:
                if await self.reconnect(timing=timing):
                    continue
                raise self._ws_closed_error(exc) from exc

            msg = _decode_ws_message(raw)
            self._handle_control_fields(msg)

            if "error" in msg:
                status = msg["error"].get("status") or msg["error"].get("code") or "unknown"
                raise ProviderError(f"Gemini Live error: {status}")

            usage = msg.get("usageMetadata") or msg.get("usage_metadata")
            if isinstance(usage, Mapping) and timing is not None:
                if usage.get("promptTokenCount") is not None:
                    timing.input_tokens = usage.get("promptTokenCount")
                if usage.get("responseTokenCount") is not None:
                    timing.output_tokens = usage.get("responseTokenCount")

            server_content = msg.get("serverContent") or msg.get("server_content")
            if not isinstance(server_content, Mapping):
                # Reconnect proactively on GoAway if we are between turns and have a handle.
                if self.state.go_away_received and self.state.resumable and self.state.valid_handle(self._clock()):
                    if await self.reconnect(timing=timing):
                        continue
                continue

            in_tx = server_content.get("inputTranscription") or server_content.get("input_transcription")
            if isinstance(in_tx, Mapping):
                in_text = in_tx.get("text")
                if isinstance(in_text, str) and in_text and self.on_input_transcription is not None:
                    self.on_input_transcription(in_text)

            if server_content.get("interrupted"):
                self.state.interrupted_count += 1
                if self.on_interrupt is not None:
                    self.on_interrupt()
                # Generation was cancelled by barge-in; stop yielding the interrupted turn.
                return

            model_turn = server_content.get("modelTurn") or server_content.get("model_turn")
            if isinstance(model_turn, Mapping):
                for part in model_turn.get("parts", ()):
                    if not isinstance(part, Mapping) or part.get("thought"):
                        continue
                    inline = part.get("inlineData") or part.get("inline_data")
                    if isinstance(inline, Mapping) and self.on_audio is not None:
                        b64 = inline.get("data")
                        if isinstance(b64, str) and b64:
                            self.on_audio(base64.b64decode(b64))
                    text = part.get("text")
                    if isinstance(text, str) and text:
                        if timing is not None:
                            timing.mark_token()
                        yield text

            out_tx = server_content.get("outputTranscription") or server_content.get("output_transcription")
            if isinstance(out_tx, Mapping):
                tx_text = out_tx.get("text")
                if isinstance(tx_text, str) and tx_text:
                    if timing is not None:
                        timing.mark_token()
                    yield tx_text

            turn_complete = bool(server_content.get("turnComplete") or server_content.get("turn_complete"))
            interaction_status = server_content.get("interactionStatus") or server_content.get("interaction_status")
            if turn_complete and interaction_status != "IN_PROGRESS":
                if timing is not None:
                    timing.mark_done()
                return


class GeminiLiveProvider:
    """`Provider` adapter for the Gemini Live API (WebSocket)."""

    supports_images = True
    supports_audio_in = True
    coordinate_space = "norm1000"  # Gemini models point on a 0-1000 grid

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        *,
        config: LiveSessionConfig | None = None,
        persist_resumption: bool = True,
        on_audio: Callable[[bytes], None] | None = None,
        on_input_transcription: Callable[[str], None] | None = None,
        on_interrupt: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model = (model or DEFAULT_MODEL).removeprefix("models/")
        self.name = f"gemini-live:{self.model}"
        self._key = api_key
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.config = config or LiveSessionConfig()
        self.persist_resumption = persist_resumption
        self.on_audio = on_audio
        self.on_input_transcription = on_input_transcription
        self.on_interrupt = on_interrupt
        self._clock = clock
        self.state = LiveSessionState()
        self.timing = StreamTiming()
        self._active_session: GeminiLiveSession | None = None

    def open_session(
        self,
        *,
        system_instruction: str = "",
        tools: Sequence[ToolSpec] = (),
        max_tokens: int | None = None,
    ) -> GeminiLiveSession:
        """Create a persistent `GeminiLiveSession` async context manager."""
        if not self._key:
            raise ProviderError("no Gemini API key (set GEMINI_API_KEY)")
        session_state = self.state if self.persist_resumption else LiveSessionState()
        return GeminiLiveSession(
            model=self.model,
            api_key=self._key,
            base_url=self.base_url,
            config=self.config,
            system_instruction=system_instruction,
            tools=tools,
            max_tokens=max_tokens,
            state=session_state,
            on_audio=self.on_audio,
            on_input_transcription=self.on_input_transcription,
            on_interrupt=self.on_interrupt,
            clock=self._clock,
        )

    async def cancel(self) -> None:
        """Cancel the currently active `stream()` turn (barge-in)."""
        if self._active_session is not None:
            await self._active_session.cancel()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
        audio: AsyncIterator[bytes] | None = None,
        frames: AsyncIterator[Frame] | None = None,
        pace_images: bool | None = None,
    ) -> AsyncIterator[str]:
        """Run one Live turn: send screen frames (<= 1 fps), messages, and optional
        mic PCM audio chunks, yielding text deltas as soon as they arrive.
        """
        if not self._key:
            raise ProviderError("no Gemini API key (set GEMINI_API_KEY)")

        self.timing = StreamTiming()
        system_instruction = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
        non_system = [m for m in messages if m.role != "system"]

        session = self.open_session(
            system_instruction=system_instruction,
            tools=tools,
            max_tokens=max_tokens,
        )
        self._active_session = session
        frame_task: asyncio.Task[None] | None = None
        try:
            await session.connect(timing=self.timing)

            # A typed turn carries its images inside the clientContent user
            # turn. Sent as realtime video they were not used: Google's docs
            # say realtime input is "optimized for responsiveness at the
            # expense of deterministic ordering", and on gemini-4-live and
            # gemini-3.8-live 0 of 4 typed turns pointed at the right control
            # (also 0 of 4 with the question as realtime text after the
            # frame); inline, 4 of 4. Same Frame objects the planner sends any
            # provider, so the same frame hold, masking and Private mode
            # checks applied. A voice turn keeps realtime video with its audio.
            inline = audio is None and bool(images)
            if inline:
                if not non_system:
                    non_system = [Message("user", DEFAULT_PROMPT)]
            else:
                # Planner prompts reference images by position. Wait for each
                # slot unless that would delay live audio or video.
                if pace_images is None:
                    pace_images = audio is None and frames is None
                for frame in images:
                    await session.send_frame(frame, wait=pace_images)

            # Stream concurrent live screen frames if caller supplied an async iterator.
            if frames is not None:

                async def _pump_frames() -> None:
                    async for frame in frames:
                        await session.send_frame(frame, wait=False)

                frame_task = asyncio.create_task(_pump_frames())

            # Stream mic PCM audio chunks if provided.
            sent_audio = False
            if audio is not None:
                if non_system:
                    await session.send_client_content(non_system, turn_complete=False)
                async for chunk in audio:
                    if chunk:
                        sent_audio = True
                        await session.send_audio(chunk)
                if sent_audio:
                    await session.send_audio_end()
                elif non_system:
                    await session.send_client_content([], turn_complete=True)
            elif non_system:
                await session.send_client_content(non_system, turn_complete=True, images=images if inline else ())
            else:
                await session.send_text(DEFAULT_PROMPT)

            async for delta in session.receive_turn(timing=self.timing):
                yield delta
        finally:
            if frame_task is not None:
                frame_task.cancel()
                try:
                    await frame_task
                except BaseException:
                    pass
            self._active_session = None
            await session.close()


def create(model: str, config: Any) -> GeminiLiveProvider:
    return GeminiLiveProvider(
        model=model or DEFAULT_MODEL,
        api_key=config.api_key("gemini"),
        base_url=config.base_url("gemini") or DEFAULT_BASE_URL,
    )
