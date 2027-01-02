"""Google Gemini `streamGenerateContent` (SSE) over httpx."""

from __future__ import annotations

import base64
import re
from io import BytesIO
from typing import Any, AsyncIterator, Mapping, Sequence

from .planner_tools import commands, has_planner_tools
from ..redact import redact_provider_text
from ._http import sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec

# Error text shown to the user is cut here (after scrubbing, never before).
ERROR_TEXT_LIMIT = 400
# Google's whole message when a field value is refused without saying which
# one. The thinking setting is the only model-specific field we send, so this
# one is treated as a thinking rejection too.
_GENERIC_INVALID_ARGUMENT = "request contains an invalid argument"


def _model_version(model: str) -> tuple[int, int]:
    """(major, minor) of a Gemini model ID. Gemini 4 models may be named
    without a number (`gemini-helium`): an ID with no digit at all after
    `gemini-` is read as the current generation, 4. An ID that has digits but
    no `gemini-N` version (`gemini-robotics-er-2-preview`) and a non-Gemini ID
    read as 2, as before."""
    low = model.lower()
    m = re.search(r"gemini-(\d+)(?:\.(\d+))?", low)
    if m:
        return int(m.group(1)), int(m.group(2)) if m.group(2) is not None else 0
    name = low.rpartition("gemini-")[2] if "gemini-" in low else ""
    if name and not any(ch.isdigit() for ch in name):
        return 4, 0
    return 2, 0


def supports_temperature(model: str) -> bool:
    """False for models that deprecate `temperature`: Gemini 3.5 Flash and
    Flash-Lite, 3.6, 3.7 and 3.8 Flash, and every Gemini 4 model. They ignore
    it today (HTTP 200) and Google says later models may reject it with HTTP
    400. Google lists only Flash and Flash-Lite at 3.5 and later 3.x versions,
    so Gemini 3.x Pro models keep it, as do 3.1, 3.0 and 2.x."""
    major, minor = _model_version(model)
    if major >= 4:
        return False
    if major == 3 and minor >= 5:
        return "flash" not in model.lower()
    return True


def default_thinking(model: str) -> dict | None:
    """Lowest-latency thinking setting for a control loop.

    Gemini 2.x Flash takes `thinkingBudget: 0`; Gemini 3.x Flash (except 3.8)
    uses `thinkingLevel: minimal`; Gemini 4 models (including IDs named
    without a number, such as `gemini-helium`) and `gemini-3.8-flash` reject
    `minimal` and support `low` as their lowest level. Gemini 2/3 Pro models
    keep defaults.
    """
    low = model.lower()
    major, minor = _model_version(model)
    if major >= 4:
        if any(tag in low for tag in ("live", "image", "tts", "embedding", "decision")):
            return None
        return {"thinkingLevel": "low"}
    if "flash" not in low:
        return None
    if major < 3:
        return {"thinkingBudget": 0}
    if major == 3 and minor >= 8:
        return {"thinkingLevel": "low"}
    return {"thinkingLevel": "minimal"}


def stream_error_text(err: Any) -> str:
    """`STATUS: message` for an error object Gemini sends inside a stream (or
    a Live session), scrubbed of keys and cut to ERROR_TEXT_LIMIT."""
    if not isinstance(err, Mapping):
        return redact_provider_text(str(err))[:ERROR_TEXT_LIMIT]
    status = str(err.get("status") or err.get("code") or "unknown")
    message = str(err.get("message") or "").strip()
    text = f"{status}: {message}" if message and status not in message else (message or status)
    return redact_provider_text(text)[:ERROR_TEXT_LIMIT]


def is_thinking_rejection(exc: Exception) -> bool:
    """True when an HTTP 400 is about the thinking setting: its message names
    thinking (thinkingLevel, thinkingBudget, thinking_config ...) or is
    Google's generic invalid-argument message. A bad key, an unsupported
    region or any other 400 is not retried."""
    text = str(exc)
    if "HTTP 400" not in text:
        return False
    lower = text.lower()
    # The HTTP error text ends with the body's code when it has one: "... (400)".
    lower = re.sub(r"\s*\([^()]*\)\s*$", "", lower.rstrip())
    return "think" in lower or lower.rstrip().rstrip(".").endswith(_GENERIC_INVALID_ARGUMENT)


# Gemini counts thinking tokens against maxOutputTokens: gemini-4-hydrogen at
# thinkingLevel low spent 53 to 183 of them on one planner turn, and with a
# budget below that it returned no text (finishReason MAX_TOKENS). A model
# that may think gets this much room on top of the turn's own max_tokens;
# unused room costs nothing.
THINKING_HEADROOM = 2048
# The lowest output cap among current models (gemini-4-argon and -carbon).
MAX_OUTPUT_CAP = 32768


def output_budget(max_tokens: int, thinking: dict | None) -> int:
    """maxOutputTokens for a turn of `max_tokens` visible tokens. No headroom
    when thinking is off (thinkingBudget 0) or minimal; otherwise the model
    may think, at the level asked or at its own default."""
    if thinking and (thinking.get("thinkingBudget") == 0 or thinking.get("thinkingLevel") == "minimal"):
        return max_tokens
    return max(max_tokens, min(max_tokens + THINKING_HEADROOM, MAX_OUTPUT_CAP))


# Gemini 3.5 and 3.6 models quantize frames with aspect ratios in ~1.536..1.575
# (all notched MacBooks at max_edge=1280: 1280x827..1280x832) into a 41x26 patch
# grid instead of 41x27, shifting norm1000 Y coordinates upward by ~26/27 (-3.7%).
# Nudging height into the center of the 41x27 bucket (~1.524, e.g. 1280x832 ->
# 1280x840, +0.96%) leaves 0-1000 coordinates invariant and removes the shift.
_PATCH_CLIFF_MIN_RATIO = 1.535
_PATCH_CLIFF_MAX_RATIO = 1.575
_PATCH_CLIFF_MIN_WIDTH = 640
_SAFE_ASPECT_RATIO = 1280 / 840


def _has_patch_cliff(model: str) -> bool:
    name = model.strip().lower().rsplit("/", 1)[-1]
    return name == "gemini-flash-lite-latest" or (
        name.startswith("gemini-") and _model_version(name) in ((3, 5), (3, 6))
    )


def gemini_frame_image(frame: Frame, model: str = "") -> tuple[str, str]:
    """(mime type, base64 data) of a frame for a Gemini request, nudging
    affected 3.5/3.6 frames out of the 41x26 patch-grid cliff while keeping
    0-1000 coordinates unchanged. A nudged frame is always re-encoded as JPEG,
    so its mime type is image/jpeg whatever the frame carried."""
    unchanged = (frame.mime, frame.b64())
    if not model or not _has_patch_cliff(model):
        return unchanged
    w, h = frame.width, frame.height
    if w < _PATCH_CLIFF_MIN_WIDTH or h <= 0:
        return unchanged
    ratio = w / h
    if not (_PATCH_CLIFF_MIN_RATIO <= ratio <= _PATCH_CLIFF_MAX_RATIO):
        return unchanged
    target_h = max(int(w / 1.530) + 1, round(w / _SAFE_ASPECT_RATIO / 8) * 8)
    try:
        from PIL import Image

        with Image.open(BytesIO(frame.jpeg)) as src:
            if src.size != (w, h):
                return unchanged
            im = src if src.mode in ("RGB", "L") else src.convert("RGB")
            buf = BytesIO()
            im.resize((w, target_h), Image.Resampling.BILINEAR).save(buf, "JPEG", quality=80)
            return "image/jpeg", base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return unchanged


def _inline_image(frame: Frame, model: str) -> dict[str, dict[str, str]]:
    mime, data = gemini_frame_image(frame, model)
    return {"inline_data": {"mime_type": mime, "data": data}}


def build_payload(
    messages: list[Message],
    images: Sequence[Frame],
    max_tokens: int,
    thinking: dict | None,
    *,
    model: str = "",
) -> dict:
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    contents: list[dict] = []
    for m in messages:
        if m.role == "system":
            continue
        role = "model" if m.role == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": m.content}]})
    if images:
        if not contents or contents[-1]["role"] != "user":
            contents.append({"role": "user", "parts": []})
        parts = [_inline_image(f, model) for f in images]
        contents[-1]["parts"] = parts + contents[-1]["parts"]
    gen: dict = {"maxOutputTokens": output_budget(max_tokens, thinking)}
    # No model given (older callers): keep the old payload.
    if not model or supports_temperature(model):
        gen["temperature"] = 0.2
    if thinking:
        gen["thinkingConfig"] = dict(thinking)
    payload: dict = {"contents": contents, "generationConfig": gen}
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    return payload


def _drop_thinking_for_retry(payload: dict, exc: ProviderError) -> bool:
    """Retry a bad request once, reusing the frames encoded for this turn."""
    # Only the prefix comes from the HTTP status. The error body or an SSE
    # error on a successful response can also mention "HTTP 400".
    if not str(exc).startswith("HTTP 400 from "):
        return False
    return payload["generationConfig"].pop("thinkingConfig", None) is not None


class GeminiProvider:
    planner_tools = True
    supports_images = True
    supports_audio_in = True  # via inline audio parts; the MVP streams text only
    # Gemini writes points on a 0-1000 grid whatever the prompt asks; the brain
    # converts them to the frame's pixels (commands.grid_to_frame).
    coordinate_space = "norm1000"

    def __init__(self, model: str, api_key: str | None, base_url: str, thinking: dict | None | str = "auto"):
        self.model = model.removeprefix("models/")
        self.name = f"gemini:{self.model}"
        self._key = api_key
        self.base_url = base_url
        # Flash models think by default; for a control loop latency matters more.
        self.thinking = default_thinking(self.model) if thinking == "auto" else thinking
        self.timing = StreamTiming()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        if not self._key:
            raise ProviderError("no Gemini API key (set GEMINI_API_KEY)")
        url = f"{self.base_url}/models/{self.model}:streamGenerateContent?alt=sse"
        headers = {"x-goog-api-key": self._key, "content-type": "application/json"}
        self.timing = StreamTiming()
        payload = build_payload(messages, images, max_tokens, self.thinking, model=self.model)
        planner = has_planner_tools(tools)
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {"name": t.name, "description": t.description, "parametersJsonSchema": t.parameters}
                        for t in tools
                    ]
                }
            ]
        if planner:
            payload["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}
        retried = False
        while True:
            yielded = False
            calls = []
            finished = False
            try:
                async for ev in sse_json(
                    url,
                    headers=headers,
                    payload=payload,
                    timing=self.timing,
                    base_url=self.base_url,
                    model_spec=self.name,
                ):
                    if "error" in ev:
                        raise ProviderError(f"Gemini error: {stream_error_text(ev['error'])}")
                    for cand in ev.get("candidates", []):
                        for part in cand.get("content", {}).get("parts", []):
                            if planner:
                                if "functionCall" in part and not part.get("thought"):
                                    call = part["functionCall"]
                                    calls.append((call.get("name"), call.get("args")))
                                    self.timing.mark_token()
                                    yielded = True
                                continue
                            text = part.get("text")
                            if text and not part.get("thought"):
                                self.timing.mark_token()
                                # Any output rules out retrying the first request.
                                # Only a nonblank reply confirms the fallback.
                                if not yielded:
                                    yielded = not retried or not text.isspace()
                                yield text
                        if cand.get("finishReason"):
                            finished = cand["finishReason"] == "STOP"
                        if cand.get("finishReason") == "MAX_TOKENS":
                            self.timing.truncated = True
                    usage = ev.get("usageMetadata")
                    if usage:
                        self.timing.input_tokens = usage.get("promptTokenCount")
                        self.timing.output_tokens = usage.get("candidatesTokenCount")
                        cached = usage.get("cachedContentTokenCount")
                        if isinstance(cached, int) and not isinstance(cached, bool) and cached >= 0:
                            self.timing.cached_tokens = cached
            except ProviderError as exc:
                # Some models reject a thinking setting with HTTP 400: drop it
                # once and retry, reusing the frames encoded for this turn.
                if (
                    not yielded
                    and not retried
                    and is_thinking_rejection(exc)
                    and _drop_thinking_for_retry(payload, exc)
                ):
                    retried = True
                    self.timing = StreamTiming()
                    continue
                raise
            # An empty or blocked reply yields nothing: the loop ends the turn
            # with "the planner returned no text" (public #1064, #1165).
            if retried and yielded:
                self.thinking = None
            self.timing.mark_done()
            if planner:
                yield commands(calls, finished and not self.timing.truncated)
            return


def create(model: str, config) -> GeminiProvider:
    return GeminiProvider(model, config.api_key("gemini"), config.base_url("gemini"))
