"""dexter-server wire format (protocol 106): msgpack maps over one WebSocket.

Client to server: config, view, warmup, session_begin, instruction, obs,
session_end, keepalive. Server to client: server_config, view_set,
view_refused, warmup_done, session_ready, obs_ack, actions, session_ended.
Every map carries "type". Decoding is strict: anything malformed raises
WireError, so a bad or hostile server cannot inject odd values.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import msgpack

PROTOCOL_VERSION = 106
STATE_WIDTH = ROW_WIDTH = 5  # x, y (0..1 of the capture), left, right, scroll
ROW_FIELDS = ("x", "y", "left", "right", "scroll")
SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
STEP_STATUSES = {"none", "complete", "impossible"}
MAX_ROWS = 64
# A step's scroll is a level times the gain. Past this one step stops being a
# gesture: the client posts the count as Int32 wheel lines.
MAX_SCROLL_GAIN = 100.0


class WireError(ValueError):
    """The server sent something this client does not accept."""


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def to_map(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}


@dataclass(frozen=True)
class ServerConfig:
    control_hz: int
    request_stride: int
    images_per_request: int
    image_stride: int
    image_on_every_capture: bool
    button_threshold: float
    cursor_deadzone: float
    scroll_threshold: float
    scroll_gain: float
    combine: str
    model: str | None


@dataclass(frozen=True)
class Actions:
    session_id: str
    rows: tuple[tuple[float, float, float, float, float], ...]
    first_frame_id: int
    read_frame_id: int
    inference_ms: float
    step_status: str | None


# ------------------------------------------------------------------- encode
def pack(kind: str, **fields: Any) -> bytes:
    return msgpack.packb({"type": kind, **fields}, use_bin_type=True)


def config(package_version: str) -> bytes:
    return pack(
        "config", protocol_version=PROTOCOL_VERSION, package_version=package_version, platform="macos", features=[]
    )


def view(display: Rect, wanted: Rect) -> bytes:
    return pack("view", display=display.to_map(), wanted=wanted.to_map())


def warmup(jpeg: bytes) -> bytes:
    return pack("warmup", frame=jpeg)


def session(kind: str, session_id: str) -> bytes:
    if kind not in ("session_begin", "session_end") or not SESSION_ID.match(session_id):
        raise ValueError("bad session message")
    return pack(kind, session_id=session_id)


def instruction(session_id: str, text: str, frame_id: int) -> bytes:
    if not text.strip():
        raise ValueError("blank instruction")
    return pack("instruction", session_id=session_id, text=text, frame_id=frame_id)


def obs(session_id: str, jpeg: bytes, state: tuple[float, ...], frame_id: int, t: float, request: bool) -> bytes:
    if len(state) != STATE_WIDTH:
        raise ValueError("state needs 5 values")
    return pack(
        "obs",
        session_id=session_id,
        frame=jpeg,
        state=[float(v) for v in state],
        frame_id=frame_id,
        t=float(t),
        request=bool(request),
    )


def keepalive() -> bytes:
    return pack("keepalive")


# ------------------------------------------------------------------- decode
def _field(raw: Any, name: str, kind: type | tuple) -> Any:
    if not isinstance(raw, dict) or name not in raw:
        raise WireError(f"missing field {name!r}")
    value = raw[name]
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise WireError(f"field {name!r} has the wrong type")
    return value


def _int(raw: Any, name: str, low: int = -(2**53), high: int = 2**53) -> int:
    value = _field(raw, name, int)
    if not low <= value <= high:
        raise WireError(f"field {name!r} out of range")
    return value


def _num(raw: Any, name: str) -> float:
    value = _field(raw, name, (int, float))
    if isinstance(value, bool) or not math.isfinite(value):
        raise WireError(f"field {name!r} must be a finite number")
    return float(value)


def _level(value: Any, name: str) -> float:
    """A 0..1 level: a place in the capture or a button level. The scroll level
    is signed (+ up, - down, gestures.Gesture.ticks), so it is -1..1."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise WireError(f"field {name!r} must be a finite number")
    low = -1.0 if name == "scroll" else 0.0
    if not low <= float(value) <= 1.0:
        raise WireError(f"field {name!r} must be {low:g}..1, not {value!r}")
    return float(value)


def _unit(raw: Any, name: str) -> float:
    return _level(_num(raw, name), name)


def _gain(raw: Any, name: str) -> float:
    value = _num(raw, name)
    if not 0.0 <= value <= MAX_SCROLL_GAIN:
        raise WireError(f"field {name!r} must be 0..{MAX_SCROLL_GAIN:g}, not {value!r}")
    return value


def _rect(raw: Any) -> Rect:
    r = Rect(*(_int(raw, k, -(2**20), 2**20) for k in ("x", "y", "w", "h")))
    if r.w < 1 or r.h < 1:
        raise WireError("rect needs a positive size")
    return r


def _session_id(raw: Any) -> str:
    sid = _field(raw, "session_id", str)
    if not SESSION_ID.match(sid):
        raise WireError("bad session id")
    return sid


def decode(data: Any) -> tuple[str, Any]:
    """(type, value) for one server message. Raises WireError."""
    if not isinstance(data, bytes):
        raise WireError("expected a binary message")
    try:
        raw = msgpack.unpackb(data, raw=False, strict_map_key=True)
    except Exception as exc:
        raise WireError("not msgpack") from exc
    kind = _field(raw, "type", str)
    if kind == "server_config":
        if raw.get("protocol_version") != PROTOCOL_VERSION or isinstance(raw.get("protocol_version"), bool):
            raise WireError(f"server speaks protocol {raw.get('protocol_version')!r}, this client {PROTOCOL_VERSION}")
        sched, play, combine = (_field(raw, k, dict) for k in ("image_schedule", "play", "combine"))
        model = raw.get("model")
        return kind, ServerConfig(
            control_hz=_int(raw, "control_hz", 1, 240),
            request_stride=_int(sched, "request_stride", 1, 1000),
            images_per_request=_int(sched, "images_per_request", 1, 1000),
            image_stride=_int(sched, "image_stride", 1, 1000),
            image_on_every_capture=_field(sched, "image_on_every_capture", bool),
            button_threshold=_unit(play, "button_threshold"),
            cursor_deadzone=_unit(play, "cursor_deadzone"),
            scroll_threshold=_unit(play, "scroll_threshold"),
            scroll_gain=_gain(play, "scroll_gain"),
            combine=_field(combine, "name", str),
            model=model if isinstance(model, str) else None,
        )
    if kind == "view_set":
        return kind, _rect(_field(raw, "capture", dict))
    if kind == "view_refused":
        return kind, _field(raw, "reason", str)[:300]
    if kind in ("warmup_done", "keepalive"):
        return kind, None
    if kind in ("session_ready", "session_ended"):
        return kind, _session_id(raw)
    if kind == "obs_ack":
        return kind, (_session_id(raw), _int(raw, "frame_id"))
    if kind == "actions":
        rows = _field(raw, "rows", list)
        if not 1 <= len(rows) <= MAX_ROWS:
            raise WireError("actions need 1 to 64 rows")
        parsed = []
        for row in rows:
            if not isinstance(row, list) or len(row) != ROW_WIDTH:
                raise WireError("an action row needs 5 values")
            parsed.append(tuple(_level(v, name) for v, name in zip(row, ROW_FIELDS, strict=True)))
        status = raw.get("step_status")
        # A non-string status (list, map, ...) is unhashable and would raise
        # TypeError; check the type so every malformed message stays a WireError.
        if status is not None and (not isinstance(status, str) or status not in STEP_STATUSES):
            raise WireError(f"unknown step_status {status!r}")
        out = Actions(
            session_id=_session_id(raw),
            rows=tuple(parsed),
            first_frame_id=_int(raw, "first_frame_id"),
            read_frame_id=_int(raw, "read_frame_id"),
            inference_ms=_num(raw, "inference_ms"),
            step_status=status,
        )
        if out.first_frame_id <= out.read_frame_id:
            raise WireError("first_frame_id must be after read_frame_id")
        return kind, out
    raise WireError(f"unexpected message {kind!r}")
