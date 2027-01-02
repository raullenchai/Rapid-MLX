"""Google Gemini Computer Use provider (`streamGenerateContent` SSE over httpx).

Calls a Gemini computer-use model (default `gemini-3.5-flash-lite`) with the native
`computerUse` tool enabled for `ENVIRONMENT_DESKTOP`, maps the model's
normalized 0-999 grid coordinates into screenshot pixel space, and streams
Freefall line commands as each action arrives.

Unknown or unsupported actions (and blocked/unconfirmed safety decisions)
become `say "..."` lines and are never silently dropped.
"""

from __future__ import annotations

import math
import sys
from typing import Any, AsyncIterator, Mapping, Sequence

from ..act.keys import normalize_key
from ..commands import MAX_TYPE_CHARS, MAX_WAIT_MS
from ._http import sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec
from .gemini import (
    _drop_thinking_for_retry,
    default_thinking,
    gemini_frame_image,
    is_thinking_rejection,
    output_budget,
    stream_error_text,
)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_ENVIRONMENT = "ENVIRONMENT_DESKTOP"
GRID_SIZE = 1000
DEFAULT_SCROLL_MAGNITUDE = 300

# Extra key aliases emitted by Gemini Computer Use (X11 / Playwright / W3C names)
# mapped into canonical `freefall.act.keys` names.
_GEMINI_KEY_ALIASES: dict[str, str] = {
    "control_l": "control",
    "control_r": "rightcontrol",
    "ctrl_l": "control",
    "ctrl_r": "rightcontrol",
    "shift_l": "shift",
    "shift_r": "rightshift",
    "alt_l": "option",
    "alt_r": "rightoption",
    "option_l": "option",
    "option_r": "rightoption",
    "super_l": "cmd",
    "super_r": "rightcmd",
    "meta_l": "cmd",
    "meta_r": "rightcmd",
    "command_l": "cmd",
    "command_r": "rightcmd",
    "caps_lock": "capslock",
    "arrow_left": "left",
    "arrow_right": "right",
    "arrow_up": "up",
    "arrow_down": "down",
    "kp_enter": "return",
    "linefeed": "return",
    "prior": "pageup",
    "next": "pagedown",
    "bracketleft": "[",
    "bracketright": "]",
    "apostrophe": "'",
    "grave": "`",
    "audio_raise_volume": "volumeup",
    "audio_lower_volume": "volumedown",
    "audio_mute": "mute",
}


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def quote_arg(text: str) -> str:
    """Encode text as a double-quoted single-line argument for `commands.py`."""
    escaped = (
        _normalize_newlines(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")
    )
    return f'"{escaped}"'


def format_say(text: str) -> str:
    cleaned = " ".join(text.strip().split())
    return f"say {quote_arg(cleaned or 'action noted')}"


def denormalize_coord(value: int | float, size: int) -> int:
    """Map a normalized 0-999 coordinate to `[0, size - 1]` screenshot pixels."""
    if size <= 0:
        raise ValueError(f"screenshot dimension must be positive, got {size}")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"invalid coordinate: {value!r}")
    clamped = max(0.0, min(float(GRID_SIZE - 1), float(value)))
    px = int((clamped / float(GRID_SIZE)) * size)
    return max(0, min(size - 1, px))


def denormalize_point(x: int | float, y: int | float, width: int, height: int) -> tuple[int, int]:
    """Map a normalized `(x, y)` pair on the 0-999 grid to screenshot pixels."""
    return denormalize_coord(x, width), denormalize_coord(y, height)


def denormalize_magnitude(magnitude: int | float, axis_size: int) -> int:
    """Map a 0-999 scroll magnitude into positive screenshot pixels."""
    if axis_size <= 0:
        raise ValueError(f"axis dimension must be positive, got {axis_size}")
    if isinstance(magnitude, bool) or not isinstance(magnitude, (int, float)) or not math.isfinite(magnitude):
        raise ValueError(f"invalid scroll magnitude: {magnitude!r}")
    clamped = max(0.0, min(float(GRID_SIZE), abs(float(magnitude))))
    return max(1, int(round((clamped / float(GRID_SIZE)) * axis_size)))


def normalize_gemini_key(raw: str) -> str | None:
    """Normalize a Gemini Computer Use key name to `freefall.act.keys`."""
    if not isinstance(raw, str):
        return None
    if raw == " ":
        return "space"
    token = raw.strip().lower()
    if not token:
        return None
    if token == "delete":
        # X11 / Playwright `Delete` is forward delete; macOS Backspace is `BackSpace`.
        return "forwarddelete"
    token = _GEMINI_KEY_ALIASES.get(token, token)
    key = normalize_key(token)
    # The adapter emits a command line that the parser will normalize again.
    return "backspace" if sys.platform == "win32" and key == "delete" else key


def _line_key(key: str) -> str:
    """Spell a normalized key the way a command line needs it.

    The line parser splits arguments on commas, so a bare `,` leaves `press`,
    `hold` and `release` with no key. Its key name `comma` parses back to `,`.
    """
    return "comma" if key == "," else key


def _extract_xy(
    args: Mapping[str, Any], width: int, height: int, x_key: str = "x", y_key: str = "y"
) -> tuple[int, int] | None:
    if x_key not in args or y_key not in args:
        return None
    try:
        return denormalize_point(args[x_key], args[y_key], width, height)
    except ValueError:
        return None


def _unsupported_say(name: str, args: Mapping[str, Any], detail: str = "") -> str:
    bits: list[str] = [f"Unsupported Gemini action {name}"]
    if detail:
        bits.append(detail)
    intent = args.get("intent")
    if isinstance(intent, str) and intent.strip():
        bits.append(f"intent: {intent.strip()}")
    return format_say("; ".join(bits))


def action_to_lines(
    name: str,
    args: Mapping[str, Any] | None,
    *,
    width: int,
    height: int,
    require_confirmation_blocks: bool = True,
) -> list[str]:
    """Convert one Gemini Computer Use function call into Freefall command lines.

    Every returned line conforms to the command grammar and parses
    cleanly with `freefall.commands.parse_line(..., width=width, height=height)`.
    """
    action = (name or "").strip().lower()
    data: Mapping[str, Any] = args if isinstance(args, Mapping) else {}

    # Honor Gemini Computer Use safety decisions before emitting any action.
    safety = data.get("safety_decision")
    if isinstance(safety, Mapping):
        decision = str(safety.get("decision", "")).strip().lower()
        explanation = str(safety.get("explanation") or "").strip()
        if decision == "blocked":
            msg = f"Blocked action {action}: {explanation}" if explanation else f"Blocked action {action}"
            return [format_say(msg)]
        if decision == "require_confirmation" and require_confirmation_blocks:
            msg = (
                f"Confirmation required for {action}: {explanation}"
                if explanation
                else f"Confirmation required for {action}"
            )
            return [format_say(msg)]

    if action in {"click", "click_at"}:
        pt = _extract_xy(data, width, height)
        if pt is None:
            return [_unsupported_say(action, data, "missing or invalid x/y")]
        return [f"click {pt[0]} {pt[1]}"]

    if action == "double_click":
        pt = _extract_xy(data, width, height)
        if pt is None:
            return [_unsupported_say(action, data, "missing or invalid x/y")]
        return [f"double {pt[0]} {pt[1]}"]

    if action == "triple_click":
        pt = _extract_xy(data, width, height)
        if pt is None:
            return [_unsupported_say(action, data, "missing or invalid x/y")]
        return [f"click {pt[0]} {pt[1]} left x3"]

    if action == "right_click":
        pt = _extract_xy(data, width, height)
        if pt is None:
            return [_unsupported_say(action, data, "missing or invalid x/y")]
        return [f"click {pt[0]} {pt[1]} right"]

    if action == "middle_click":
        pt = _extract_xy(data, width, height)
        if pt is None:
            return [_unsupported_say(action, data, "missing or invalid x/y")]
        return [f"click {pt[0]} {pt[1]} middle"]

    if action in {"move", "hover_at"}:
        pt = _extract_xy(data, width, height)
        if pt is None:
            return [_unsupported_say(action, data, "missing or invalid x/y")]
        return [f"move {pt[0]} {pt[1]}"]

    if action == "drag_and_drop":
        start = _extract_xy(data, width, height, "start_x", "start_y")
        if start is None:
            start = _extract_xy(data, width, height, "x", "y")
        end = _extract_xy(data, width, height, "end_x", "end_y")
        if end is None:
            end = _extract_xy(data, width, height, "destination_x", "destination_y")
        if start is None or end is None:
            return [_unsupported_say(action, data, "missing or invalid drag coordinates")]
        return [f"drag {start[0]} {start[1]} {end[0]} {end[1]}"]

    if action in {"scroll", "scroll_at", "scroll_document"}:
        if action == "scroll_document" and "x" not in data and "y" not in data:
            pt = denormalize_point(500, 500, width, height)
        else:
            pt = _extract_xy(data, width, height)
            if pt is None:
                pt = denormalize_point(500, 500, width, height)
        direction = str(data.get("direction", "down")).strip().lower()
        raw_mag = data.get("magnitude_in_pixels", data.get("magnitude", DEFAULT_SCROLL_MAGNITUDE))
        try:
            if direction == "down":
                dx, dy = 0, denormalize_magnitude(raw_mag, height)
            elif direction == "up":
                dx, dy = 0, -denormalize_magnitude(raw_mag, height)
            elif direction == "right":
                dx, dy = denormalize_magnitude(raw_mag, width), 0
            elif direction == "left":
                dx, dy = -denormalize_magnitude(raw_mag, width), 0
            else:
                return [_unsupported_say(action, data, f"unknown scroll direction {direction!r}")]
        except ValueError as exc:
            return [_unsupported_say(action, data, str(exc))]
        return [f"scroll {pt[0]} {pt[1]} {dx} {dy}"]

    if action in {"type", "type_text_at"}:
        lines: list[str] = []
        if "x" in data and "y" in data:
            pt = _extract_xy(data, width, height)
            if pt is None:
                return [_unsupported_say(action, data, "invalid x/y for type")]
            lines.append(f"click {pt[0]} {pt[1]}")
        if data.get("clear_before_typing"):
            lines.append("press ctrl+a" if sys.platform == "win32" else "press cmd+a")
            lines.append("press delete")
        text = data.get("text")
        if isinstance(text, str) and text:
            # Normalize before splitting: a CRLF cut between two commands would
            # otherwise be quoted as two line breaks.
            text = _normalize_newlines(text)
            for idx in range(0, len(text), MAX_TYPE_CHARS):
                lines.append(f"type {quote_arg(text[idx : idx + MAX_TYPE_CHARS])}")
        if data.get("press_enter"):
            lines.append("press return")
        if not lines:
            return [_unsupported_say(action, data, "empty type text")]
        return lines

    if action == "press_key":
        raw_key = data.get("key")
        norm = normalize_gemini_key(raw_key) if isinstance(raw_key, str) else None
        if norm is None:
            return [_unsupported_say(action, data, f"unknown key {raw_key!r}")]
        return [f"press {_line_key(norm)}"]

    if action in {"hotkey", "key_combination"}:
        raw_keys = data.get("keys")
        if isinstance(raw_keys, str):
            parts = [p for p in raw_keys.split("+") if p]
        elif isinstance(raw_keys, list):
            parts = [str(p) for p in raw_keys]
        else:
            parts = []
        if not parts:
            return [_unsupported_say(action, data, "missing keys")]
        normalized: list[str] = []
        for p in parts:
            norm = normalize_gemini_key(p)
            if norm is None:
                return [_unsupported_say(action, data, f"unknown key {p!r} in {raw_keys!r}")]
            normalized.append(norm)
        return [f"press {'+'.join(_line_key(k) for k in normalized)}"]

    if action == "key_down":
        raw_key = data.get("key")
        norm = normalize_gemini_key(raw_key) if isinstance(raw_key, str) else None
        if norm is None:
            return [_unsupported_say(action, data, f"unknown key {raw_key!r}")]
        return [f"hold {_line_key(norm)}"]

    if action == "key_up":
        raw_key = data.get("key")
        norm = normalize_gemini_key(raw_key) if isinstance(raw_key, str) else None
        if norm is None:
            return [_unsupported_say(action, data, f"unknown key {raw_key!r}")]
        return [f"release {_line_key(norm)}"]

    if action in {"wait", "wait_5_seconds"}:
        raw_sec = 5 if action == "wait_5_seconds" else data.get("seconds", 1)
        if isinstance(raw_sec, bool) or not isinstance(raw_sec, (int, float)) or not math.isfinite(raw_sec):
            return [_unsupported_say(action, data, f"invalid seconds {raw_sec!r}")]
        ms = max(0, min(MAX_WAIT_MS, int(round(float(raw_sec) * 1000.0))))
        return [f"wait {ms}"]

    if action in {"mouse_down", "mouse_up"}:
        # Map onto `hold mouse` / `release mouse`, moving first when Gemini gives a point
        # (a move while the button is held becomes a drag in the executor).
        button = str(data.get("button", "left")).strip().lower()
        if button not in {"left", "right", "middle"}:
            button = "left"
        lines = []
        if "x" in data or "y" in data:
            pt = _extract_xy(data, width, height)
            if pt is None:
                return [_unsupported_say(action, data, "invalid x/y")]
            lines.append(f"move {pt[0]} {pt[1]}")
        lines.append(f"hold mouse {button}" if action == "mouse_down" else "release mouse")
        return lines

    # Known Gemini actions without a direct command grammar equivalent, plus any unknown action:
    # always produce a `say` line so nothing is silently dropped.
    detail_parts: list[str] = []
    if action == "long_press":
        pt = _extract_xy(data, width, height)
        if pt is not None:
            detail_parts.append(f"at ({pt[0]}, {pt[1]})")
    elif action == "navigate" and isinstance(data.get("url"), str):
        detail_parts.append(f"url={data['url']}")
    elif action == "open_app" and isinstance(data.get("app_name"), str):
        detail_parts.append(f"app={data['app_name']}")
    return [_unsupported_say(action or "unknown", data, ", ".join(detail_parts))]


def build_payload(
    messages: list[Message],
    images: Sequence[Frame],
    *,
    tools: Sequence[ToolSpec] = (),
    max_tokens: int = 800,
    environment: str = DEFAULT_ENVIRONMENT,
    excluded_predefined_functions: Sequence[str] = (),
    enable_prompt_injection_detection: bool | None = None,
    thinking_level: str | None = None,
    model: str = "",
) -> dict[str, Any]:
    """Build a `streamGenerateContent` request body with the `computerUse` tool."""
    system_parts = [m.content for m in messages if m.role == "system" and m.content]
    contents: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            continue
        role = "model" if m.role == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": m.content}]})

    if images:
        if not contents or contents[-1]["role"] != "user":
            contents.append({"role": "user", "parts": []})
        image_parts = []
        for f in images:
            mime, data = gemini_frame_image(f, model)
            image_parts.append({"inlineData": {"mimeType": mime, "data": data}})
        contents[-1]["parts"] = image_parts + contents[-1]["parts"]

    if not contents:
        contents.append({"role": "user", "parts": [{"text": "Inspect the screen and choose the next action."}]})

    cu_cfg: dict[str, Any] = {"environment": environment}
    if excluded_predefined_functions:
        cu_cfg["excludedPredefinedFunctions"] = list(excluded_predefined_functions)
    if enable_prompt_injection_detection is not None:
        cu_cfg["enablePromptInjectionDetection"] = bool(enable_prompt_injection_detection)

    request_tools: list[dict[str, Any]] = [{"computerUse": cu_cfg}]
    if tools:
        decls = [
            {
                "name": t.name,
                "description": t.description,
                **({"parameters": t.parameters} if t.parameters else {}),
            }
            for t in tools
        ]
        request_tools.append({"functionDeclarations": decls})

    # Thinking counts against maxOutputTokens (providers/gemini.output_budget).
    level = {"thinkingLevel": thinking_level} if thinking_level else None
    gen_cfg: dict[str, Any] = {"maxOutputTokens": output_budget(max_tokens, level)}
    if thinking_level:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}

    payload: dict[str, Any] = {
        "contents": contents,
        "tools": request_tools,
        "generationConfig": gen_cfg,
    }
    if system_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
    return payload


class GeminiComputerUseProvider:
    """Provider that drives a Gemini Computer Use model and emits command lines."""

    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"  # denormalizes the 0-999 grid itself before emitting lines

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        *,
        environment: str = DEFAULT_ENVIRONMENT,
        default_width: int = 1280,
        default_height: int = 800,
        excluded_predefined_functions: Sequence[str] = (),
        enable_prompt_injection_detection: bool | None = None,
        thinking_level: str | None = "auto",
        require_confirmation_blocks: bool = True,
    ) -> None:
        self.model = (model or DEFAULT_MODEL).removeprefix("models/")
        self.name = f"gemini-computer-use:{self.model}"
        self._key = api_key
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.environment = environment
        self.default_width = default_width
        self.default_height = default_height
        self.excluded_predefined_functions = tuple(excluded_predefined_functions)
        self.enable_prompt_injection_detection = enable_prompt_injection_detection
        if thinking_level == "auto":
            default = default_thinking(self.model)
            self.thinking_level: str | None = default.get("thinkingLevel") if default else None
        else:
            self.thinking_level = thinking_level
        self.require_confirmation_blocks = require_confirmation_blocks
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

        width = images[-1].width if images else self.default_width
        height = images[-1].height if images else self.default_height
        url = f"{self.base_url}/models/{self.model}:streamGenerateContent?alt=sse"
        headers = {"x-goog-api-key": self._key, "content-type": "application/json"}

        self.timing = StreamTiming()
        payload = build_payload(
            messages,
            images,
            tools=tools,
            max_tokens=max_tokens,
            environment=self.environment,
            excluded_predefined_functions=self.excluded_predefined_functions,
            enable_prompt_injection_detection=self.enable_prompt_injection_detection,
            thinking_level=self.thinking_level,
            model=self.model,
        )
        retried = False
        while True:
            text_buffer: list[str] = []
            yielded = False

            # This attempt's buffer, bound here: each retry gets a new one.
            def flush_text_buffer(buf: list[str] = text_buffer) -> str | None:
                if not buf:
                    return None
                combined = "".join(buf).strip()
                buf.clear()
                if not combined:
                    return None
                return format_say(combined) + "\n"

            try:
                async for event in sse_json(
                    url,
                    headers=headers,
                    payload=payload,
                    timing=self.timing,
                    base_url=self.base_url,
                    model_spec=self.name,
                ):
                    if "error" in event:
                        raise ProviderError(f"Gemini Computer Use error: {stream_error_text(event['error'])}")

                    usage = event.get("usageMetadata")
                    if isinstance(usage, Mapping):
                        if usage.get("promptTokenCount") is not None:
                            self.timing.input_tokens = usage.get("promptTokenCount")
                        if usage.get("candidatesTokenCount") is not None:
                            self.timing.output_tokens = usage.get("candidatesTokenCount")

                    for cand in event.get("candidates", ()):
                        parts = cand.get("content", {}).get("parts", ())
                        for part in parts:
                            if part.get("thought"):
                                continue
                            fc = part.get("functionCall") or part.get("function_call")
                            if isinstance(fc, Mapping):
                                pending = flush_text_buffer()
                                if pending is not None:
                                    self.timing.mark_token()
                                    yielded = True
                                    yield pending
                                lines = action_to_lines(
                                    str(fc.get("name", "")),
                                    fc.get("args"),
                                    width=width,
                                    height=height,
                                    require_confirmation_blocks=self.require_confirmation_blocks,
                                )
                                for line in lines:
                                    self.timing.mark_token()
                                    yielded = True
                                    yield line + "\n"
                                continue
                            text = part.get("text")
                            if isinstance(text, str) and text:
                                text_buffer.append(text)
                                if "\n" in text:
                                    pending = flush_text_buffer()
                                    if pending is not None:
                                        self.timing.mark_token()
                                        yielded = True
                                        yield pending
            except ProviderError as exc:
                # Some models reject a thinkingLevel with HTTP 400: drop it once
                # and retry, reusing the frames encoded for this turn.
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

            pending = flush_text_buffer()
            if pending is not None:
                self.timing.mark_token()
                yielded = True
                yield pending
            if retried and yielded:
                self.thinking_level = None
            self.timing.mark_done()
            return


def create(model: str, config: Any) -> GeminiComputerUseProvider:
    return GeminiComputerUseProvider(
        model=model or DEFAULT_MODEL,
        api_key=config.api_key("gemini"),
        base_url=config.base_url("gemini") or DEFAULT_BASE_URL,
    )
