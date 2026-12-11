# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible video jobs backed by MLX-native video pipelines."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import importlib
import json
import logging
import math
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import uuid
import warnings
import weakref
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from ..middleware.auth import verify_api_key, verify_api_key_for_scope
from ..model_aliases import resolve_profile

router = APIRouter()
logger = logging.getLogger(__name__)

_MAX_REFERENCE_BYTES = 20 * 1024 * 1024
_MAX_REFERENCE_VIDEO_BYTES = 100 * 1024 * 1024
_FLEX_REQUEST_BYTES = (
    3 * _MAX_REFERENCE_VIDEO_BYTES + 9 * _MAX_REFERENCE_BYTES + 1024 * 1024
)
_VIDEO_REQUEST_BYTES = _MAX_REFERENCE_BYTES + 1024 * 1024
_MAX_JOBS = 100
_MAX_PIXEL_FRAMES = 768 * 512 * 97
_H3_MAX_PIXEL_FRAMES = 768 * 512 * 345
_HUNYUAN_MAX_PIXEL_FRAMES = 848 * 480 * 121
_MAX_EXTEND_PIXEL_FRAMES = 24_000_000
_MAX_EXTEND_OUTPUT_FRAMES = 97
_MAX_REFERENCE_PIXELS = 16_777_216
_VIDEO_JOB_SCHEMA_VERSION = 1
_VIDEO_JOB_METADATA = "job.json"
_MAX_VIDEO_JOB_METADATA_BYTES = 64 * 1024
_VIDEO_ID_RE = re.compile(r"video_[0-9a-f]{32}\Z")
# The registered Community Benchmark uses Wan's common 480p landscape target.
# Wan renders through a 64-aligned working canvas and crops/scales to the
# requested output, just like the OpenAI-compatible 720p exceptions below.
_WAN_STANDARD_OUTPUT_SIZE = (832, 480)
_jobs_lock = threading.Lock()
_ephemeral_jobs_roots = {Path(tempfile.mkdtemp(prefix="rapid-mlx-videos-"))}
_jobs_root = next(iter(_ephemeral_jobs_roots))
_jobs_are_persistent = False


@dataclass
class _VideoJob:
    id: str
    model: str
    prompt: str
    seconds: str
    size: str
    frames: int | None = None
    fps: int | None = None
    status: str = "queued"
    progress: int = 0
    created_at: int = 0
    completed_at: int | None = None
    error: dict[str, str] | None = None
    output_path: str | None = None
    generation_finished: bool = False
    phase: str | None = None
    cancel_requested: bool = False

    def public(self) -> dict:
        value = asdict(self)
        value.pop("output_path")
        value.pop("generation_finished")
        if value["frames"] is None:
            value.pop("frames")
        if value["fps"] is None:
            value.pop("fps")
        if not value["cancel_requested"]:
            value.pop("cancel_requested")
        # Phase describes in-progress work only; never leak it on terminal jobs.
        if value["phase"] is None or value["status"] != "in_progress":
            value.pop("phase")
        value["object"] = "video"
        return value


_jobs: dict[str, _VideoJob] = {}
_extension_uploads: set[str] = set()


def _active_video_admissions_locked() -> int:
    """Count running/queued jobs and reserved uploads with _jobs_lock held."""
    return len(_extension_uploads) + sum(
        not (job.status in {"completed", "failed"} and job.generation_finished)
        for job in _jobs.values()
    )


def _touch_activity() -> None:
    """Restart the server idle clock when background video work starts or ends."""
    from ..middleware.activity import activity_tracker

    activity_tracker.touch()


def active_video_jobs() -> int:
    """Running or queued video work, which outlives its creating request."""
    with _jobs_lock:
        return _active_video_admissions_locked()


_tasks: dict[str, asyncio.Task] = {}
# Values are rapid_mlx.video.cancel.VideoCancelToken; imported lazily so that
# importing the server does not load the optional video lane.
_cancel_tokens: dict[str, Any] = {}
_cleanup_tasks: set[asyncio.Task] = set()
_generation_threads: set[threading.Thread] = set()
_persistence_threads: set[threading.Thread] = set()
_accepting_jobs = True
_generation_gates: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, asyncio.Lock
] = weakref.WeakKeyDictionary()
_generation_gates_lock = threading.Lock()


class _VideoBodyTooLargeError(Exception):
    """Internal ASGI sentinel for a streamed multipart body over the cap."""


class VideoBodyLimitMiddleware:
    """Authenticate and cap video multipart bodies before FastAPI parses them."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or scope.get("path") not in {"/v1/videos", "/v1/videos/extend"}
        ):
            return await self.app(scope, receive, send)

        try:
            await verify_api_key_for_scope(scope)
        except HTTPException as exc:
            response = JSONResponse(
                status_code=exc.status_code, content={"detail": exc.detail}
            )
            return await response(scope, receive, send)

        request_limit = _VIDEO_REQUEST_BYTES
        if scope.get("path") == "/v1/videos":
            with contextlib.suppress(HTTPException):
                if _supports_references(_video_engine()):
                    request_limit = _FLEX_REQUEST_BYTES
        limit_detail = f"video request body exceeds {request_limit // (1024 * 1024)} MB"
        headers = {name.lower(): value for name, value in scope.get("headers", ())}
        advertised = headers.get(b"content-length")
        if advertised is not None:
            try:
                advertised_bytes = int(advertised.decode("ascii"))
            except (UnicodeDecodeError, ValueError):
                advertised_bytes = None
            if advertised_bytes is not None and advertised_bytes > request_limit:
                response = JSONResponse(
                    status_code=413,
                    content={"detail": limit_detail},
                )
                return await response(scope, receive, send)

        total = 0
        limit_tripped = False
        replacement_sent = False
        downstream_started = False
        downstream_completed = False

        async def bounded_receive():
            nonlocal total, limit_tripped
            message = await receive()
            if message.get("type") == "http.request":
                chunk = message.get("body", b"") or b""
                total += len(chunk)
                if total > request_limit:
                    limit_tripped = True
                    raise _VideoBodyTooLargeError
            return message

        async def guarded_send(message):
            nonlocal replacement_sent, downstream_started, downstream_completed
            if limit_tripped:
                # Starlette's ServerErrorMiddleware catches the receive
                # sentinel and attempts to emit a 500 before re-raising it.
                # Replace that response at the same ASGI boundary, and swallow
                # its remaining frames, so the client sees exactly one 413.
                if not downstream_started and not replacement_sent:
                    response = JSONResponse(
                        status_code=413,
                        content={"detail": limit_detail},
                    )
                    await response(scope, receive, send)
                    replacement_sent = True
                return

            message_type = message.get("type")
            if message_type == "http.response.start":
                downstream_started = True
            elif message_type == "http.response.body" and not message.get(
                "more_body", False
            ):
                downstream_completed = True
            await send(message)

        try:
            await self.app(scope, bounded_receive, guarded_send)
        except _VideoBodyTooLargeError:
            if replacement_sent or downstream_completed:
                return
            if downstream_started:
                # The video route parses its multipart body before entering the
                # handler, so this should be unreachable. If a future handler
                # starts a response first, it is too late to change the status;
                # terminate the stream instead of emitting a second response.
                await send(
                    {"type": "http.response.body", "body": b"", "more_body": False}
                )
                return
            response = JSONResponse(
                status_code=413,
                content={"detail": limit_detail},
            )
            await response(scope, receive, send)


def install_video_body_limit_middleware(app) -> None:
    app.add_middleware(VideoBodyLimitMiddleware)


def _generation_gate_for_current_loop() -> asyncio.Lock:
    """Return the serial generation gate owned by the active event loop."""
    loop = asyncio.get_running_loop()
    with _generation_gates_lock:
        gate = _generation_gates.get(loop)
        if gate is None:
            gate = asyncio.Lock()
            _generation_gates[loop] = gate
        return gate


def _cleanup_jobs() -> None:
    for root in tuple(_ephemeral_jobs_roots):
        shutil.rmtree(root, ignore_errors=True)


atexit.register(_cleanup_jobs)


def configure_video_jobs(output_dir: str | Path | None) -> Path:
    """Select the job store before the server lifecycle starts.

    ``None`` preserves the historical process-temporary behavior. An explicit
    directory opts into completed-job persistence; the directory is resolved
    once so a later working-directory change cannot redirect cleanup or writes.
    """
    global _jobs_are_persistent, _jobs_root

    persistent = output_dir is not None
    if persistent:
        raw_output_dir = str(output_dir).strip()
        if not raw_output_dir:
            raise ValueError("video output directory must not be empty")
        root = Path(raw_output_dir).expanduser().resolve(strict=False)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Fail before a large model download when the selected store cannot be
        # written. NamedTemporaryFile uses 0600 and removes the probe on close.
        with tempfile.NamedTemporaryFile(prefix=".rapid-mlx-write-", dir=root):
            pass
    else:
        root = Path(tempfile.mkdtemp(prefix="rapid-mlx-videos-"))
        _ephemeral_jobs_roots.add(root)

    with _jobs_lock:
        active_tasks = [task for task in _tasks.values() if not task.done()]
        active_cleanup = [task for task in _cleanup_tasks if not task.done()]
        if (
            active_tasks
            or active_cleanup
            or _generation_threads
            or _persistence_threads
            or _extension_uploads
        ):
            raise RuntimeError("cannot reconfigure the video job store while jobs run")
        _jobs.clear()
        _tasks.clear()
        _jobs_root = root
        _jobs_are_persistent = persistent
    return root


def _completed_job_record(job: _VideoJob) -> dict:
    public = job.public()
    public.pop("cancel_requested", None)
    return {
        "schema_version": _VIDEO_JOB_SCHEMA_VERSION,
        **public,
    }


def _video_directory_open_flags() -> int:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    directory = getattr(os, "O_DIRECTORY", None)
    if nofollow is None or directory is None:  # pragma: no cover - POSIX guard
        raise OSError("secure video directory access is unavailable")
    return int(os.O_RDONLY | nofollow | directory | getattr(os, "O_CLOEXEC", 0))


def _open_video_job_directory(video_id: str) -> tuple[int, int]:
    """Open the configured root and one owned job directory without links."""
    root_fd = os.open(_jobs_root, _video_directory_open_flags())
    try:
        job_fd = os.open(
            video_id,
            _video_directory_open_flags(),
            dir_fd=root_fd,
        )
    except BaseException:
        os.close(root_fd)
        raise
    return root_fd, job_fd


def _open_video_output(job_fd: int) -> int:
    """Open and validate a non-empty regular MP4 relative to its job dir."""
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:  # pragma: no cover - POSIX guard
        raise OSError("secure video output access is unavailable")
    output_fd = os.open(
        "output.mp4",
        os.O_RDONLY
        | nofollow
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0),
        dir_fd=job_fd,
    )
    try:
        output_stat = os.fstat(output_fd)
        if not stat.S_ISREG(output_stat.st_mode) or output_stat.st_size <= 0:
            raise OSError("video output is not a non-empty regular file")
    except BaseException:
        os.close(output_fd)
        raise
    return output_fd


def _persist_completed_job(job: _VideoJob) -> None:
    """Durably commit one completed MP4 and its atomic manifest."""
    root_fd, job_fd = _open_video_job_directory(job.id)
    temporary_name = f".job-{uuid.uuid4().hex}.json.tmp"
    try:
        output_fd = _open_video_output(job_fd)
        try:
            os.fsync(output_fd)
        finally:
            os.close(output_fd)

        temporary_fd = os.open(
            temporary_name,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            0o600,
            dir_fd=job_fd,
        )
        with os.fdopen(temporary_fd, "w", encoding="utf-8") as temporary:
            json.dump(
                _completed_job_record(job),
                temporary,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(
            temporary_name,
            _VIDEO_JOB_METADATA,
            src_dir_fd=job_fd,
            dst_dir_fd=job_fd,
        )
        # Persist the output/manifest entries, then the job directory's entry
        # in the configured root. Only after both barriers may the API expose
        # the job as completed.
        os.fsync(job_fd)
        os.fsync(root_fd)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary_name, dir_fd=job_fd)
        os.close(job_fd)
        os.close(root_fd)


def _load_completed_job(job_dir: Path) -> _VideoJob | None:
    if not _VIDEO_ID_RE.fullmatch(job_dir.name):
        return None
    output_path = job_dir / "output.mp4"
    root_fd = job_fd = metadata_fd = output_fd = None
    try:
        root_fd, job_fd = _open_video_job_directory(job_dir.name)
        metadata_fd = os.open(
            _VIDEO_JOB_METADATA,
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NONBLOCK", 0),
            dir_fd=job_fd,
        )
        metadata_stat = os.fstat(metadata_fd)
        if (
            not stat.S_ISREG(metadata_stat.st_mode)
            or metadata_stat.st_size > _MAX_VIDEO_JOB_METADATA_BYTES
        ):
            return None
        with os.fdopen(metadata_fd, "rb") as metadata_source:
            metadata_fd = None
            raw_metadata = metadata_source.read(_MAX_VIDEO_JOB_METADATA_BYTES + 1)
        if len(raw_metadata) > _MAX_VIDEO_JOB_METADATA_BYTES:
            return None
        value = json.loads(raw_metadata.decode("utf-8"))
        output_fd = _open_video_output(job_fd)
    except (OSError, UnicodeError, json.JSONDecodeError):
        logger.warning("Ignoring unreadable video job record: %s", job_dir.name)
        return None
    finally:
        if output_fd is not None:
            os.close(output_fd)
        if metadata_fd is not None:
            os.close(metadata_fd)
        if job_fd is not None:
            os.close(job_fd)
        if root_fd is not None:
            os.close(root_fd)

    if not isinstance(value, dict):
        return None
    if value.get("schema_version") != _VIDEO_JOB_SCHEMA_VERSION:
        return None
    if value.get("object") != "video" or value.get("id") != job_dir.name:
        return None
    if value.get("status") != "completed" or value.get("progress") != 100:
        return None
    if value.get("error") is not None:
        return None

    model = value.get("model")
    prompt = value.get("prompt")
    seconds = value.get("seconds")
    size = value.get("size")
    created_at = value.get("created_at")
    completed_at = value.get("completed_at")
    frames = value.get("frames")
    fps = value.get("fps")
    if (
        not isinstance(model, str)
        or not model
        or len(model) > 2048
        or not isinstance(prompt, str)
        or not prompt
        or len(prompt) > 4096
        or not isinstance(seconds, str)
        or not seconds
        or len(seconds) > 32
        or not isinstance(size, str)
        or not size
        or len(size) > 64
        or type(created_at) is not int
        or type(completed_at) is not int
        or created_at < 0
        or completed_at < created_at
        or (frames is not None and (type(frames) is not int or frames < 1))
        or (fps is not None and (type(fps) is not int or fps < 1))
    ):
        return None

    return _VideoJob(
        id=job_dir.name,
        model=model,
        prompt=prompt,
        seconds=seconds,
        size=size,
        frames=frames,
        fps=fps,
        status="completed",
        progress=100,
        created_at=created_at,
        completed_at=completed_at,
        output_path=str(output_path),
        generation_finished=True,
    )


def _restore_completed_jobs() -> list[_VideoJob]:
    try:
        candidates = list(_jobs_root.iterdir())
    except OSError:
        logger.exception("Unable to scan the video job store")
        return []

    restored = [job for path in candidates if (job := _load_completed_job(path))]
    restored.sort(key=lambda item: (item.created_at, item.id), reverse=True)
    for expired in restored[_MAX_JOBS:]:
        shutil.rmtree(_jobs_root / expired.id, ignore_errors=True)
    return restored[:_MAX_JOBS]


def start_video_jobs() -> None:
    """Reset the route lifecycle when an application instance starts."""
    global _accepting_jobs
    restored = _restore_completed_jobs() if _jobs_are_persistent else []
    with _jobs_lock:
        _accepting_jobs = True
        if _jobs_are_persistent:
            # A lifespan restart must reflect the validated disk snapshot, not
            # merge it with stale failed/partial entries or artifacts removed
            # while the server was stopped.
            _jobs.clear()
            _jobs.update((job.id, job) for job in restored)


async def shutdown_video_jobs(timeout: float = 30.0) -> None:
    """Stop admission and drain video jobs within a bounded shutdown budget.

    Active jobs stop cooperatively at their next step or stage boundary.
    Queued jobs are cancelled immediately; active jobs get ``timeout``
    seconds to drain. Generation itself runs on a daemon thread, so exceeding
    the budget cannot keep the Python process alive indefinitely.
    """
    global _accepting_jobs
    loop = asyncio.get_running_loop()
    with _jobs_lock:
        _accepting_jobs = False
        cancelled_job_ids: list[str] = []
        current_tasks = [
            task
            for task in _tasks.values()
            if not task.done() and task.get_loop() is loop
        ]
        for job_id, task in list(_tasks.items()):
            job = _jobs.get(job_id)
            if task in current_tasks and job_id in _cancel_tokens:
                _cancel_tokens[job_id].cancel()
            if task in current_tasks and job is not None and job.status == "queued":
                job.status = "failed"
                job.error = {
                    "code": "video_server_shutdown",
                    "message": "Video generation was cancelled during server shutdown.",
                }
                job.generation_finished = True
                _touch_activity()
                cancelled_job_ids.append(job_id)
                task.cancel()

    if current_tasks:
        _, pending = await asyncio.wait(current_tasks, timeout=max(0.0, timeout))
        if pending:
            logger.warning(
                "Video shutdown budget expired with %d active generation job(s); "
                "detaching daemon MLX worker(s)",
                len(pending),
            )
            with _jobs_lock:
                pending_set = set(pending)
                for job_id, task in _tasks.items():
                    if task in pending_set:
                        job = _jobs.get(job_id)
                        if job is not None and not (
                            job.generation_finished and job.output_path is not None
                        ):
                            job.status = "failed"
                            job.error = {
                                "code": "video_server_shutdown",
                                "message": (
                                    "Video generation was cancelled during "
                                    "server shutdown."
                                ),
                            }
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
    for job_id in cancelled_job_ids:
        await asyncio.to_thread(shutil.rmtree, _jobs_root / job_id, ignore_errors=True)


async def _persist_completed_job_in_daemon_thread(job: _VideoJob) -> None:
    """Persist a manifest without allowing slow storage to block shutdown.

    Unlike generation, manifest persistence is safe to detach after the MP4 is
    complete: the atomic temporary-file protocol leaves either the previous
    complete record or no record. A daemon thread lets the server honor its
    shutdown deadline even when an external volume stalls in ``fsync`` or
    ``replace``.
    """
    loop = asyncio.get_running_loop()
    completed = loop.create_future()
    store_root = _jobs_root

    def finish(result: BaseException | None) -> None:
        if completed.done():  # pragma: no cover - defensive duplicate callback
            return
        if result is None:
            completed.set_result(None)
        else:
            completed.set_exception(result)

    def target() -> None:
        result: BaseException | None
        try:
            _persist_completed_job(job)
        except Exception as exc:  # noqa: BLE001
            result = exc
        except BaseException:  # pragma: no cover - defensive thread boundary
            result = RuntimeError("video job metadata worker terminated unexpectedly")
        else:
            result = None
        finally:
            with _jobs_lock:
                _persistence_threads.discard(thread)
        expired_id: str | None = None
        if result is None:
            with _jobs_lock:
                if (
                    _jobs_are_persistent
                    and _jobs_root == store_root
                    and _accepting_jobs
                ):
                    # A new lifespan may have scanned while this detached write
                    # was still blocked. Register the now-durable result into
                    # that current registry instead of requiring another
                    # process restart to discover it.
                    _jobs[job.id] = replace(job)
                    if len(_jobs) > _MAX_JOBS:
                        oldest = min(
                            _jobs.values(), key=lambda item: (item.created_at, item.id)
                        )
                        _jobs.pop(oldest.id, None)
                        expired_id = oldest.id
        if expired_id is not None:
            shutil.rmtree(store_root / expired_id, ignore_errors=True)
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(finish, result)

    thread = threading.Thread(
        target=target, name="rapid-mlx-video-persistence", daemon=True
    )
    with _jobs_lock:
        _persistence_threads.add(thread)
    try:
        thread.start()
    except BaseException:
        with _jobs_lock:
            _persistence_threads.discard(thread)
        raise
    try:
        await asyncio.shield(completed)
    except asyncio.CancelledError:
        # If the server abandons this best-effort write at its shutdown
        # deadline, consume a late worker exception without holding shutdown.
        def consume_outcome(done: asyncio.Future) -> None:
            if not done.cancelled():
                done.exception()

        completed.add_done_callback(consume_outcome)
        raise


async def _run_in_generation_thread(function, /, **kwargs) -> None:
    """Run uncancellable MLX work without owning a non-daemon executor thread."""
    loop = asyncio.get_running_loop()
    completed = loop.create_future()

    def finish(result: BaseException | None) -> None:
        if completed.done():
            return
        if result is None:
            completed.set_result(None)
        else:
            completed.set_exception(result)

    def target() -> None:
        try:
            function(**kwargs)
        except Exception as exc:  # noqa: BLE001
            result = exc
        except BaseException:  # pragma: no cover - defensive thread boundary
            result = RuntimeError("video generation worker terminated unexpectedly")
        else:
            result = None
        finally:
            with _jobs_lock:
                _generation_threads.discard(thread)
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(finish, result)

    thread = threading.Thread(
        target=target, name="rapid-mlx-video-generation", daemon=True
    )
    with _jobs_lock:
        _generation_threads.add(thread)
    thread.start()
    await completed


def _video_engine(
    *,
    caller_agent: str | None = None,
    caller_client: str | None = None,
):
    from ..config import get_config

    engine = get_config().engine
    if engine is None or not getattr(engine, "is_video_gen", False):
        from rapid_mlx.telemetry.inference import (
            emit_capability_rejected,
            model_type_token,
        )

        emit_capability_rejected(
            "video_generation_unavailable",
            model_type=model_type_token(engine),
            caller_agent=caller_agent,
            caller_client=caller_client,
        )
        raise HTTPException(
            status_code=409,
            detail={
                "error": {
                    "message": (
                        "This server is not running a video model. Start it with "
                        "`rapid-mlx serve ltx-2.3-mlx-q4`."
                    ),
                    "type": "invalid_request_error",
                    "code": "video_model_not_loaded",
                    "param": "model",
                }
            },
        )
    return engine


def _parse_size(
    value: str,
    *,
    multiple: int = 64,
    also_supported: set[tuple[int, int]] | None = None,
) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in value.lower().split("x", 1))
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=400, detail="size must be WIDTHxHEIGHT"
        ) from exc
    exceptional_sizes = {(1280, 720), (720, 1280)}
    exceptional_sizes.update(also_supported or ())
    is_model_aligned = width % multiple == 0 and height % multiple == 0
    if not (
        256 <= width <= 1920
        and 256 <= height <= 1920
        and (is_model_aligned or (width, height) in exceptional_sizes)
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                f"video width/height must be 256..1920 and divisible by {multiple}, "
                "or use 1280x720 / 720x1280"
            ),
        )
    return width, height


def _frame_count(seconds: int, fps: int = 24) -> int:
    requested = seconds * fps
    return max(9, round((requested - 1) / 8) * 8 + 1)


def _video_capabilities(engine) -> dict:
    """Describe the live video model using the route's validation contract."""
    family = getattr(engine, "video_family", "ltx-2.3")
    native_fps = 5 if family == "cogvideox-fun" else getattr(engine, "native_fps", 24)
    model_type = None
    max_area = None
    if family == "wan":
        wan_engine = getattr(engine, "_wan_engine", None)
        model_type = getattr(wan_engine, "model_type", None)
        max_area = getattr(wan_engine, "max_area", None)

    if family == "cogvideox-fun":
        modes = ["text-to-video"]
        size: dict[str, Any] = {"type": "fixed", "values": ["672x384"]}
        seconds = {"minimum": 1, "maximum": 1, "default": 1}
        frames = {"minimum": 5, "maximum": 1201, "step": 4, "offset": 1}
    elif family == "wan":
        modes = {
            "t2v": ["text-to-video"],
            "i2v": ["image-to-video"],
            "ti2v": ["text-to-video", "image-to-video"],
        }.get(model_type, ["text-to-video", "image-to-video"])
        openai_sizes = [(1280, 720), (720, 1280), _WAN_STANDARD_OUTPUT_SIZE]
        supported_openai_sizes = [
            f"{width}x{height}"
            for width, height in openai_sizes
            if max_area is None
            or ((width + 63) // 64) * 64 * (((height + 63) // 64) * 64) <= max_area
        ]
        size = {
            "type": "range",
            "width": {"minimum": 256, "maximum": 1920, "multiple_of": 64},
            "height": {"minimum": 256, "maximum": 1920, "multiple_of": 64},
            "maximum_area": max_area,
            "also_supported": supported_openai_sizes,
        }
        seconds = {"minimum": 1, "maximum": 20, "default": 4}
        frames = {"minimum": 5, "maximum": 1201, "step": 4, "offset": 1}
    elif family == "hunyuan-video-1.5":
        modes = ["text-to-video"]
        size = {
            "type": "range",
            "default": "848x480",
            "width": {"minimum": 256, "maximum": 848, "multiple_of": 16},
            "height": {"minimum": 256, "maximum": 848, "multiple_of": 16},
            "maximum_short_edge": 480,
        }
        seconds = {"minimum": 1, "maximum": 5, "default": 5}
        frames = {"minimum": 5, "maximum": 121, "step": 4, "offset": 1, "default": 121}
    elif family == "minimax-h3":
        modes = ["text-to-video", "image-to-video"]
        size = {
            "type": "range",
            "width": {"minimum": 256, "maximum": 1920, "multiple_of": 32},
            "height": {"minimum": 256, "maximum": 1920, "multiple_of": 32},
            "also_supported": ["1280x720", "720x1280"],
        }
        seconds = {"minimum": 5, "maximum": 15, "default": 5}
        frames = {"minimum": 124, "maximum": 345, "step": 17, "offset": 5}
    elif family == "ltx-2.5":
        modes = ["text-to-video", "image-to-video"]
        size = {
            "type": "range",
            "width": {"minimum": 256, "maximum": 1920, "multiple_of": 32},
            "height": {"minimum": 256, "maximum": 1920, "multiple_of": 32},
            "also_supported": ["1280x720", "720x1280"],
        }
        seconds = {"minimum": 1, "maximum": 20, "default": 4}
        frames = {"minimum": 9, "maximum": 1201, "step": 8, "offset": 1}
    else:
        modes = ["text-to-video", "image-to-video"]
        size = {
            "type": "range",
            "width": {"minimum": 256, "maximum": 1920, "multiple_of": 64},
            "height": {"minimum": 256, "maximum": 1920, "multiple_of": 64},
            "also_supported": ["1280x720", "720x1280"],
        }
        seconds = {"minimum": 1, "maximum": 20, "default": 4}
        frames = {"minimum": 9, "maximum": 1201, "step": 8, "offset": 1}

    capabilities = {
        "object": "video.capabilities",
        "model": engine.model_name,
        "modality": "video-gen",
        "family": family,
        "modes": modes,
        "limits": {
            "size": size,
            "seconds": seconds,
            "fps": {
                "minimum": native_fps
                if family in ("wan", "minimax-h3", "hunyuan-video-1.5")
                else 1,
                "maximum": native_fps
                if family in ("wan", "minimax-h3", "hunyuan-video-1.5")
                else 60,
                "default": native_fps,
                "fixed": family in ("wan", "minimax-h3", "hunyuan-video-1.5"),
            },
            "frames": frames,
            "workload": {
                "metric": "pixel_frames",
                "maximum": (
                    _HUNYUAN_MAX_PIXEL_FRAMES
                    if family == "hunyuan-video-1.5"
                    else _H3_MAX_PIXEL_FRAMES
                    if family == "minimax-h3"
                    else _MAX_PIXEL_FRAMES
                ),
                "dimension_rounding": (
                    "none"
                    if family == "cogvideox-fun"
                    else (
                        "ceil_to_16"
                        if family == "hunyuan-video-1.5"
                        else "ceil_to_32"
                        if family in ("ltx-2.5", "minimax-h3")
                        else "ceil_to_64"
                    )
                ),
            },
            "input_reference": {
                "maximum_bytes": _MAX_REFERENCE_BYTES,
                "maximum_pixels": _MAX_REFERENCE_PIXELS,
                "formats": ["jpeg", "png", "webp"],
            },
            "video_extension": (
                {
                    "endpoint": "/v1/videos/extend",
                    "input_format": "mp4",
                    "input_fps": 24,
                    "maximum_input_bytes": _MAX_REFERENCE_BYTES,
                    "added_frames": {"minimum": 8, "maximum": 48, "multiple_of": 8},
                    "maximum_output_frames": _MAX_EXTEND_OUTPUT_FRAMES,
                    "maximum_pixel_frames": _MAX_EXTEND_PIXEL_FRAMES,
                }
                if family == "ltx-2.5"
                else None
            ),
        },
        "controls": {
            "guidance_scale": (
                None if family == "ltx-2.5" else {"minimum": 1.0, "maximum": 30.0}
            ),
            "conditioning_strength": (
                {"minimum": 0.0, "maximum": 1.0}
                if family in {"ltx-2.3", "ltx-2.5"}
                else None
            ),
            "negative_prompt": family != "ltx-2.5",
        },
    }

    if _supports_last_frame(engine):
        capabilities["limits"]["last_frame"] = dict(
            capabilities["limits"]["input_reference"]
        )
    if _supports_references(engine):
        capabilities["modes"].append("reference-to-video")
        capabilities["limits"]["references"] = {
            "field": "references",
            "maximum_total": 12,
            "image": {
                "maximum": 9,
                "maximum_bytes": _MAX_REFERENCE_BYTES,
                "formats": ["jpeg", "png", "webp"],
            },
            "video": {
                "maximum": 3,
                "maximum_bytes": _MAX_REFERENCE_VIDEO_BYTES,
                "formats": ["mp4", "mov", "webm", "mkv"],
                "duration_seconds": {"minimum": 2, "maximum": 15},
            },
            "audio": {
                "maximum": 3,
                "maximum_bytes": _MAX_REFERENCE_BYTES,
                "formats": ["wav", "mp3", "m4a", "aac", "flac", "ogg"],
                "duration_seconds": {"minimum": 2, "maximum": 15},
            },
            "total_duration_seconds_per_kind": 15,
            "requires_visual": True,
            "exclusive_with": ["input_reference", "last_frame"],
        }
        available = _reference_decoder_kinds()
        for kind in ("video", "audio"):
            if kind not in available:
                del capabilities["limits"]["references"][kind]
    capabilities["cancellation"] = {"queued": True, "in_progress": True}
    return capabilities


@lru_cache(maxsize=1)
def _ffmpeg_decodable_codecs() -> frozenset[str]:
    """Return codec names supported by the PATH FFmpeg, failing closed."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return frozenset()
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-codecs"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return frozenset(
            parts[1]
            for line in result.stdout.splitlines()
            if len(parts := line.split()) >= 2
            and len(parts[0]) == 6
            and parts[0][0] == "D"
            and parts[1] != "="
        )
    except (OSError, subprocess.SubprocessError):
        return frozenset()


@lru_cache(maxsize=1)
def _reference_decoder_kinds() -> frozenset[str]:
    """Advertise H3 decoding with PATH tools and pinned audio dependencies."""
    if not shutil.which("ffprobe"):
        return frozenset()
    codecs = _ffmpeg_decodable_codecs()
    available = {"video"} if "h264" in codecs else set()
    if "aac" in codecs:
        try:
            for module in ("miniaudio", "mlx_audio.audio_io"):
                importlib.import_module(module)
        except (ImportError, OSError):
            pass
        else:
            available.add("audio")
    return frozenset(available)


def _supports_references(engine) -> bool:
    return bool(
        getattr(getattr(engine, "_minimax_engine", None), "supports_references", False)
    )


def _supports_last_frame(engine) -> bool:
    return bool(
        getattr(getattr(engine, "_minimax_engine", None), "supports_last_frame", False)
    )


def _validate_reference_image(
    path: Path,
    *,
    telemetry_model: str | None = None,
    caller_agent: str | None = None,
    caller_client: str | None = None,
) -> None:
    try:
        from PIL import Image
    except ImportError as exc:
        from rapid_mlx.runtime.optional_runtime import optional_extra_install_hint
        from rapid_mlx.telemetry.inference import emit_capability_rejected

        emit_capability_rejected(
            "runtime_extra_missing",
            model_type="video-gen",
            model=telemetry_model,
            caller_agent=caller_agent,
            caller_client=caller_client,
        )
        raise HTTPException(
            status_code=503,
            detail=(
                "image-to-video requires Pillow. "
                + optional_extra_install_hint("video", include_paths=False)
            ),
        ) from exc

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                width, height = image.size
                image_format = image.format
                if width <= 0 or height <= 0 or width * height > _MAX_REFERENCE_PIXELS:
                    raise ValueError("reference image exceeds 16 megapixels")
                if image_format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("reference image must be JPEG, PNG, or WebP")
                image.verify()
    except (OSError, ValueError, Image.DecompressionBombError, Warning) as exc:
        logger.debug("Invalid reference image", exc_info=True)
        message = (
            str(exc)
            if str(exc)
            in {
                "reference image exceeds 16 megapixels",
                "reference image must be JPEG, PNG, or WebP",
            }
            else "not a supported image"
        )
        raise HTTPException(
            status_code=400, detail=f"invalid input_reference: {message}"
        ) from exc


async def _store_reference(upload, path: Path, field: str, telemetry_model) -> Path:
    total = 0
    target = await asyncio.to_thread(path.open, "xb")
    try:
        while chunk := await upload.read(1024 * 1024):
            total += len(chunk)
            if total > _MAX_REFERENCE_BYTES:
                raise HTTPException(status_code=413, detail=f"{field} exceeds 20 MB")
            await asyncio.to_thread(target.write, chunk)
    finally:
        await asyncio.to_thread(target.close)
    try:
        await asyncio.to_thread(
            _validate_reference_image, path, telemetry_model=telemetry_model
        )
    except HTTPException as exc:
        if field != "input_reference" and isinstance(exc.detail, str):
            exc.detail = exc.detail.replace("input_reference", field)
        raise
    return path


def _finite_float(value) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def _probe_packed_reference(path: Path, field: str) -> tuple[str, str, float]:
    """Detect media from bytes, restricting demuxers and all external protocols."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise HTTPException(status_code=503, detail="references require ffprobe")
    try:
        result = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                "mov,matroska,webm,wav,mp3,aac,flac,ogg",
                "-show_entries",
                "stream=codec_type,codec_name,width,height,duration:stream_disposition=attached_pic"
                ":format=format_name,duration",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        details = json.loads(result.stdout)
        streams = details["streams"]
        # Cover art in audio files is an attached picture, not a video track.
        videos = [
            stream
            for stream in streams
            if stream.get("codec_type") == "video"
            and not stream.get("disposition", {}).get("attached_pic")
        ]
        audios = [stream for stream in streams if stream.get("codec_type") == "audio"]
        formats = set(details["format"]["format_name"].split(","))
        if videos and formats & {"mov", "mp4", "matroska", "webm"}:
            kind = "video"
            extension = "webm" if formats & {"matroska", "webm"} else "mp4"
            stream = videos[0]
            width, height = int(stream["width"]), int(stream["height"])
            if (
                min(width, height) <= 0
                or max(width, height) > 3840
                or min(width, height) > 2160
            ):
                raise HTTPException(
                    status_code=400, detail=f"{field}: video exceeds 3840x2160 pixels"
                )
            if width > 4 * height or height > 4 * width:
                raise HTTPException(
                    status_code=400,
                    detail=f"{field}: video aspect ratio must be within 1:4 and 4:1",
                )
        elif (
            not videos
            and audios
            and formats & {"wav", "mp3", "mov", "mp4", "aac", "flac", "ogg"}
        ):
            kind = "audio"
            extension = next(
                (fmt for fmt in ("wav", "mp3", "aac", "flac", "ogg") if fmt in formats),
                "m4a",
            )
            stream = audios[0]
        else:
            raise ValueError("unsupported streams")
        checked_streams = [(stream, kind)]
        if kind == "video" and audios:
            checked_streams.append((audios[0], "audio"))
        for checked_stream, stream_kind in checked_streams:
            codec = checked_stream.get("codec_name")
            if not codec:
                raise HTTPException(
                    status_code=400,
                    detail=f"{field}: unknown {stream_kind} codec is not supported by this runtime",
                )
            if codec not in _ffmpeg_decodable_codecs():
                raise HTTPException(
                    status_code=400,
                    detail=f"{field}: {codec} {stream_kind} is not supported by this runtime",
                )
        duration = _finite_float(stream.get("duration"))
        if duration is None:
            duration = _finite_float(details["format"].get("duration"))
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        logger.debug("Invalid uploaded reference media", exc_info=True)
        raise HTTPException(
            status_code=400, detail=f"{field}: unsupported file type"
        ) from exc
    if duration is None or not 2 - 1e-6 <= duration <= 15 + 1e-6:
        raise HTTPException(
            status_code=400, detail=f"{field}: {kind} duration must be 2..15 seconds"
        )
    return kind, extension, duration


async def _store_packed_reference(upload, job_dir: Path, index: int, telemetry_model):
    from PIL import Image, UnidentifiedImageError

    field = f"references[{index}]"
    path = job_dir / f"ref-{index:02d}.upload"
    total = 0
    # Classification requires the complete container. Bound spooling by the
    # largest allowed kind, then enforce the detected kind's smaller cap.
    target = await asyncio.to_thread(path.open, "xb")
    try:
        while chunk := await upload.read(1024 * 1024):
            total += len(chunk)
            if total > _MAX_REFERENCE_VIDEO_BYTES:
                raise HTTPException(status_code=413, detail=f"{field} exceeds 100 MB")
            await asyncio.to_thread(target.write, chunk)
    finally:
        await asyncio.to_thread(target.close)

    def classify():
        try:
            with Image.open(path) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"}:
                    raise HTTPException(
                        status_code=400, detail=f"{field}: unsupported file type"
                    )
                if total > _MAX_REFERENCE_BYTES:
                    raise HTTPException(
                        status_code=413, detail=f"{field} exceeds 20 MB"
                    )
        except UnidentifiedImageError:
            return _probe_packed_reference(path, field)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(
                status_code=400, detail=f"{field}: unsupported file type"
            ) from exc
        try:
            _validate_reference_image(path, telemetry_model=telemetry_model)
        except HTTPException as exc:
            if exc.status_code == 400:
                exc.detail = f"{field}: {exc.detail}"
            raise
        return "image", "img", None

    kind, extension, duration = await asyncio.to_thread(classify)
    if kind != "image" and kind not in _reference_decoder_kinds():
        raise HTTPException(
            status_code=503, detail=f"{kind} references require media decoders"
        )
    if kind != "video" and total > _MAX_REFERENCE_BYTES:
        raise HTTPException(status_code=413, detail=f"{field} exceeds 20 MB")
    destination = path.with_suffix(f".{extension}")
    await asyncio.to_thread(path.rename, destination)
    return kind, destination, duration


def _probe_extension_video(path: Path) -> tuple[int, int, int]:
    """Return a bounded MP4's width, height and exact decoded frame count."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise HTTPException(status_code=503, detail="video extension requires ffprobe")
    try:
        command = [
            ffprobe,
            "-v",
            "error",
            # Uploaded bytes must not select a playlist demuxer or fetch
            # network resources while we determine whether they are MP4.
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov",
        ]
        result = subprocess.run(
            [
                *command,
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames:format=format_name,duration:format_tags=major_brand,compatible_brands",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        details = json.loads(result.stdout)
        stream = details["streams"][0]
        width = int(stream["width"])
        height = int(stream["height"])
        frame_rate = Fraction(stream["avg_frame_rate"])
        runtime_frame_rate = Fraction(stream["r_frame_rate"])
        formats = details["format"]["format_name"].split(",")
        major_brand = details["format"].get("tags", {}).get("major_brand", "").strip()
        compatible_brands = (
            details["format"].get("tags", {}).get("compatible_brands", "")
        )
        # Match the pinned runtime's metadata count, including its duration
        # fallback, so inference and the API agree on the source workload.
        # A missing count falls back to duration; a literal "N/A" is invalid
        # in that runtime's int() conversion and must be rejected here too.
        declared_frames = int(stream.get("nb_frames", 0))
        if declared_frames == 0:
            declared_frames = int(
                float(details["format"].get("duration", 0)) * float(runtime_frame_rate)
            )
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        ZeroDivisionError,
        TypeError,
        OverflowError,
        subprocess.SubprocessError,
    ) as exc:
        raise HTTPException(status_code=400, detail="invalid input_video") from exc
    # The MOV demuxer names several containers, even when the input is a
    # QuickTime file. Its concrete brand must identify an MP4 container.
    mp4_brands = {"isom", "mp41", "mp42", "avc1", "dash", "M4V", "MSNV"}
    mp4_brands.update(f"iso{version}" for version in range(2, 10))
    brands = {major_brand} | {
        compatible_brands[offset : offset + 4].strip()
        for offset in range(0, len(compatible_brands), 4)
    }
    if (
        "mp4" not in formats
        or major_brand == "qt"
        or major_brand.startswith("3g")
        or not brands.intersection(mp4_brands)
    ):
        raise HTTPException(status_code=400, detail="input_video must be MP4")
    # The pinned runtime reads r_frame_rate. Checking only the average
    # permits variable-rate inputs whose generated output is not 24 fps.
    if frame_rate != 24 or runtime_frame_rate != 24:
        raise HTTPException(status_code=400, detail="input_video must be 24 fps")
    if not (256 <= width <= 1920 and 256 <= height <= 1920):
        raise HTTPException(
            status_code=400, detail="input_video dimensions are unsupported"
        )
    if width % 32 or height % 32:
        raise HTTPException(
            status_code=400, detail="input_video dimensions must be multiples of 32"
        )
    # Every extension adds at least eight frames. Stop one frame beyond
    # the largest admissible source instead of decoding an entire long clip.
    max_source_frames = min(
        _MAX_EXTEND_OUTPUT_FRAMES - 8,
        _MAX_EXTEND_PIXEL_FRAMES // (width * height) - 8,
    )
    if max_source_frames < 9 or declared_frames > max_source_frames:
        raise HTTPException(
            status_code=400, detail="video extension exceeds the supported workload"
        )
    if declared_frames < 9 or declared_frames % 8 != 1:
        raise HTTPException(
            status_code=400, detail="input_video must contain 8n+1 frames"
        )
    # Reject unsafe dimensions before decoding any frames. A small upload
    # can describe a very large image and exhaust the probe's memory.
    try:
        result = subprocess.run(
            [
                *command,
                "-read_intervals",
                f"%+#{max_source_frames + 1}",
                "-count_frames",
                "-count_packets",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames,nb_read_packets",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        stream = json.loads(result.stdout)["streams"][0]
        frames = int(stream["nb_read_frames"])
        packets = int(stream["nb_read_packets"])
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        raise HTTPException(status_code=400, detail="invalid input_video") from exc
    if packets > max_source_frames or frames > max_source_frames:
        raise HTTPException(
            status_code=400, detail="video extension exceeds the supported workload"
        )
    # ffprobe can return zero even when decoding corrupt packets. Only
    # accept an error-free count that agrees with the runtime metadata and
    # ends before the packet cap, proving we reached the end of the source.
    if result.stderr.strip() or frames != declared_frames:
        raise HTTPException(status_code=400, detail="invalid input_video")
    return width, height, frames


def _emit_video_completed(engine) -> None:
    """Count a finished video as a successful request, like every other lane.

    Without it a Mac that only generates video never records an active day.
    The job outlives its HTTP request, so no caller headers are available.
    """
    try:
        from rapid_mlx.telemetry import inference as _telemetry_inference
        from rapid_mlx.telemetry.model_id import engine_telemetry_id

        _telemetry_inference.emit_completed_request(
            model=engine_telemetry_id(engine),
            endpoint="/v1/videos",
            caller_agent=None,
            caller_client=None,
            result="ok",
        )
    except Exception:  # noqa: BLE001 - telemetry must never fail a finished job
        logger.debug("video completion telemetry failed", exc_info=True)


async def _run_job(
    job: _VideoJob,
    *,
    engine,
    width: int,
    height: int,
    num_frames: int,
    fps: int,
    seed: int,
    image_path: Path | None,
    negative_prompt: str | None,
    guidance_scale: float | None,
    conditioning_strength: float | None,
    last_image_path: Path | None = None,
    references: list[tuple[str, Path]] | None = None,
    source_video: Path | None = None,
    extend_frames: int | None = None,
) -> None:
    from ..video.cancel import VideoCancelToken, VideoGenerationCancelled

    with _jobs_lock:
        cancel_token = _cancel_tokens.setdefault(job.id, VideoCancelToken())

    def on_progress(phase, done, total):
        with _jobs_lock:
            if job.status == "in_progress":
                progress = max(job.progress, min(20, 1 + 19 * done // max(1, total)))
                if job.phase != phase or job.progress != progress:
                    job.phase = phase
                    job.progress = progress

    started = False
    generation_completed = False
    completed_job: _VideoJob | None = None
    output = _jobs_root / job.id / "output.mp4"
    generation_gate = _generation_gate_for_current_loop()
    is_cogvideox = getattr(engine, "video_family", "") == "cogvideox-fun"
    alignment = (
        16
        if getattr(engine, "video_family", "") == "hunyuan-video-1.5"
        else (
            32
            if getattr(engine, "video_family", "") in ("ltx-2.5", "minimax-h3")
            else 64
        )
    )
    generation_width = (
        width if is_cogvideox else ((width + alignment - 1) // alignment) * alignment
    )
    generation_height = (
        height if is_cogvideox else ((height + alignment - 1) // alignment) * alignment
    )

    async def generate_under_gate() -> bool:
        nonlocal started
        # This inner task owns the gate, so cancellation of the request-facing
        # job never releases it while an uncancellable MLX thread is running.
        async with generation_gate:
            with _jobs_lock:
                if job.status == "failed":
                    return False
                started = True
                job.status = "in_progress"
                job.progress = 1
            if source_video is None:
                await _run_in_generation_thread(
                    engine.generate,
                    on_progress=on_progress,
                    cancel_token=cancel_token,
                    prompt=job.prompt,
                    output_path=output,
                    width=generation_width,
                    height=generation_height,
                    num_frames=num_frames,
                    fps=fps,
                    seed=seed,
                    image=image_path,
                    **({"references": references} if references else {}),
                    **(
                        {"last_image": last_image_path}
                        if last_image_path is not None
                        else {}
                    ),
                    negative_prompt=negative_prompt,
                    guidance_scale=guidance_scale,
                    conditioning_strength=conditioning_strength,
                    output_width=width,
                    output_height=height,
                )
            else:
                assert extend_frames is not None
                await _run_in_generation_thread(
                    engine.extend,
                    cancel_token=cancel_token,
                    prompt=job.prompt,
                    source_video=source_video,
                    output_path=output,
                    extend_frames=extend_frames,
                    seed=seed,
                )
                await asyncio.to_thread(source_video.unlink)
            return True

    runner = asyncio.create_task(generate_under_gate())
    try:
        generated = await asyncio.shield(runner)
        if not generated:
            return
        # A successful backend return wins a concurrent cancellation: keep the video.
        completed_job = replace(
            job,
            status="completed",
            cancel_requested=False,
            phase=None,
            progress=100,
            completed_at=int(time.time()),
            output_path=str(output),
            generation_finished=True,
        )
        with _jobs_lock:
            # Keep the job in progress until its atomic manifest commit
            # finishes. That prevents normal retention from evicting its
            # directory while the persistence thread still owns it.
            job.output_path = completed_job.output_path
            job.generation_finished = completed_job.generation_finished
        generation_completed = True
        _emit_video_completed(engine)
        if _jobs_are_persistent:
            try:
                await _persist_completed_job_in_daemon_thread(completed_job)
            except (OSError, RuntimeError):
                # The MP4 is already complete and remains downloadable for this
                # process. Keep that user result available while making the
                # durability loss visible to operators.
                logger.exception(
                    "Unable to persist completed video job metadata for %s", job.id
                )
        with _jobs_lock:
            job.cancel_requested = False
            job.phase = None
            job.status = completed_job.status
            job.progress = completed_job.progress
            job.completed_at = completed_job.completed_at
            _touch_activity()
    except asyncio.CancelledError:
        if generation_completed:
            # The completed MP4 remains valid. Metadata persistence is atomic
            # and may finish in its detached daemon thread after shutdown.
            assert completed_job is not None
            with _jobs_lock:
                job.cancel_requested = False
                job.phase = None
                job.status = completed_job.status
                job.progress = completed_job.progress
                job.completed_at = completed_job.completed_at
                _touch_activity()
            raise
        with _jobs_lock:
            if job.status != "failed":
                job.status = "failed"
                job.error = {
                    "code": "video_generation_cancelled",
                    "message": "Video generation was cancelled.",
                }
        if not started:
            runner.cancel()

        async def reap_cancelled_job() -> None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await runner
            with _jobs_lock:
                job.generation_finished = True
                _touch_activity()
            await asyncio.to_thread(
                shutil.rmtree, _jobs_root / job.id, ignore_errors=True
            )

        cleanup = asyncio.create_task(reap_cancelled_job())
        _cleanup_tasks.add(cleanup)
        cleanup.add_done_callback(_cleanup_tasks.discard)
        raise
    except Exception as exc:  # noqa: BLE001
        from ..runtime.video_lane import VideoRuntimeError

        cancelled = isinstance(exc, VideoGenerationCancelled) or cancel_token.cancelled
        if not cancelled:
            logger.exception("Video generation job %s failed", job.id)
        elif not isinstance(exc, VideoGenerationCancelled):
            # A user-requested stop wins the terminal state, but an unrelated
            # failure raised while stopping must stay visible in the logs.
            logger.warning(
                "Video generation job %s raised while cancelling", job.id, exc_info=exc
            )
        message = (
            str(exc)
            if isinstance(exc, VideoRuntimeError)
            else "Video generation failed; check the server logs for details."
        )
        try:
            # Remove partial artifacts BEFORE publishing the terminal state: a
            # client that observes ``failed`` must not still find them. The
            # generation thread has already returned, so nothing else writes
            # here; ``finally`` still publishes ``failed`` if cleanup is
            # interrupted (e.g. shutdown cancels this task mid-rmtree).
            await asyncio.to_thread(
                shutil.rmtree, _jobs_root / job.id, ignore_errors=True
            )
        finally:
            with _jobs_lock:
                job.status = "failed"
                job.error = {
                    "code": "video_generation_cancelled"
                    if cancelled
                    else "video_generation_failed",
                    "message": "Video generation was cancelled."
                    if cancelled
                    else message,
                }
                job.generation_finished = True
                _touch_activity()
    finally:
        with _jobs_lock:
            job.phase = None
            _cancel_tokens.pop(job.id, None)


@router.post("/v1/videos", dependencies=[Depends(verify_api_key)])
async def create_video(
    prompt: str = Form(..., min_length=1, max_length=4096),
    model: str = Form("ltx-2.3-mlx-q4"),
    seconds: str | None = Form(None),
    size: Annotated[str | None, Form()] = None,
    seed: int = Form(42),
    fps: Annotated[int | None, Form()] = None,
    frames: Annotated[int | None, Form()] = None,
    guidance_scale: Annotated[float | None, Form()] = None,
    conditioning_strength: Annotated[float | None, Form()] = None,
    negative_prompt: Annotated[str | None, Form(max_length=4096)] = None,
    input_reference: UploadFile | None = File(None),
    last_frame: Annotated[UploadFile | None, File()] = None,
    references: Annotated[list[UploadFile] | None, File()] = None,
):
    from rapid_mlx.telemetry.model_id import engine_telemetry_id

    engine = _video_engine()
    telemetry_model = engine_telemetry_id(engine)
    is_cogvideox = getattr(engine, "video_family", "") == "cogvideox-fun"
    is_wan = getattr(engine, "video_family", "") == "wan"
    is_ltx25 = getattr(engine, "video_family", "") == "ltx-2.5"
    is_h3 = getattr(engine, "video_family", "") == "minimax-h3"
    is_hunyuan = getattr(engine, "video_family", "") == "hunyuan-video-1.5"
    if size is None:
        size = "848x480" if is_hunyuan else "768x512"
    if is_hunyuan and input_reference is not None:
        raise HTTPException(
            status_code=400,
            detail="HunyuanVideo 1.5 currently supports text-to-video only",
        )
    if references:
        if not _supports_references(engine):
            raise HTTPException(
                status_code=400, detail="references are not supported by this model"
            )
        if input_reference is not None or last_frame is not None:
            raise HTTPException(
                status_code=400,
                detail="references cannot be combined with input_reference or last_frame",
            )
        if len(references) > 12:
            raise HTTPException(
                status_code=400, detail="references maximum total is 12"
            )
    supports_last_frame = _supports_last_frame(engine)
    if last_frame is not None and not supports_last_frame:
        raise HTTPException(
            status_code=400, detail="last_frame is not supported by this model"
        )
    if seconds is None:
        seconds = "5" if (is_h3 or is_hunyuan) else "4"
    with _jobs_lock:
        if not _accepting_jobs:
            raise HTTPException(status_code=503, detail="video server is shutting down")
    prompt = prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt must not be blank")
    allowed_models = {engine.model_name}
    profile = resolve_profile(model)
    if profile is not None and profile.hf_path == engine.model_name:
        allowed_models.add(model)
    if not (is_cogvideox or is_wan or is_ltx25 or is_h3 or is_hunyuan):
        allowed_models.add("ltx-2.3-mlx-q4")
    if model not in allowed_models:
        raise HTTPException(
            status_code=400,
            detail=f"model must match the served video model ({engine.model_name})",
        )
    if frames is None:
        try:
            seconds_int = int(seconds)
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail="seconds must be an integer"
            ) from exc
        if is_cogvideox and seconds_int != 1:
            raise HTTPException(
                status_code=400,
                detail="CogVideoX-Fun MVP currently supports seconds=1 only",
            )
        if not 1 <= seconds_int <= 20:
            raise HTTPException(
                status_code=400, detail="seconds must be between 1 and 20"
            )
    else:
        # An explicit frame count is the temporal source of truth. Derive the
        # public duration after request FPS validation below.
        seconds_int = 1
    if is_cogvideox:
        if size != "672x384":
            raise HTTPException(
                status_code=400,
                detail="CogVideoX-Fun MVP currently supports size=672x384 only",
            )
        width, height = 672, 384
    else:
        width, height = _parse_size(
            size,
            multiple=16 if is_hunyuan else (32 if (is_ltx25 or is_h3) else 64),
            also_supported={_WAN_STANDARD_OUTPUT_SIZE} if is_wan else None,
        )
    native_fps = 5 if is_cogvideox else getattr(engine, "native_fps", 24)
    request_fps = native_fps if fps is None else fps
    if not 1 <= request_fps <= 60:
        raise HTTPException(status_code=400, detail="fps must be between 1 and 60")
    if is_hunyuan and request_fps != 24:
        raise HTTPException(
            status_code=400, detail="HunyuanVideo 1.5 output fps is fixed at 24"
        )
    if is_h3 and request_fps != 24:
        raise HTTPException(
            status_code=400, detail="MiniMax-H3 output fps is fixed at 24"
        )
    if is_h3 and frames is None and not 5 <= seconds_int <= 15:
        raise HTTPException(
            status_code=400, detail="MiniMax-H3 seconds must be between 5 and 15"
        )
    if is_wan and request_fps != native_fps:
        raise HTTPException(
            status_code=400,
            detail=f"Wan output fps is fixed by this checkpoint at {native_fps}",
        )
    if frames is not None and not 1 <= frames <= 1201:
        raise HTTPException(status_code=400, detail="frames must be between 1 and 1201")
    if frames is not None:
        seconds_int = max(1, (frames + request_fps - 1) // request_fps)
    if guidance_scale is not None and not 1.0 <= guidance_scale <= 30.0:
        raise HTTPException(
            status_code=400,
            detail="guidance_scale must be between 1 and 30",
        )
    if conditioning_strength is not None:
        if not 0.0 <= conditioning_strength <= 1.0:
            raise HTTPException(
                status_code=400,
                detail="conditioning_strength must be between 0 and 1",
            )
        if is_cogvideox or is_wan or is_h3 or is_hunyuan:
            raise HTTPException(
                status_code=400,
                detail="conditioning_strength is currently supported by LTX only",
            )
        if input_reference is None:
            raise HTTPException(
                status_code=400,
                detail="conditioning_strength requires input_reference",
            )
    if negative_prompt is not None:
        negative_prompt = negative_prompt.strip() or None
    if is_h3 and (negative_prompt or guidance_scale is not None):
        raise HTTPException(
            status_code=400,
            detail="MiniMax-H3 does not support negative_prompt or guidance_scale",
        )
    if is_ltx25 and (negative_prompt or guidance_scale is not None):
        from rapid_mlx.telemetry.inference import emit_capability_rejected

        emit_capability_rejected(
            "video_generation_unavailable",
            model_type="video-gen",
            model=telemetry_model,
        )
        raise HTTPException(
            status_code=400,
            detail=(
                "LTX-2.5 distilled generation does not support negative_prompt "
                "or guidance_scale"
            ),
        )
    alignment = 16 if is_hunyuan else (32 if (is_ltx25 or is_h3) else 64)
    generation_width = ((width + alignment - 1) // alignment) * alignment
    generation_height = ((height + alignment - 1) // alignment) * alignment
    if frames is not None:
        request_frames = frames
    elif is_cogvideox:
        request_frames = 5
    elif is_hunyuan:
        request_frames = min(121, max(5, round((seconds_int * 24 - 1) / 4) * 4 + 1))
    elif supports_last_frame:
        from ..video.pika_h3_flex import align_frames

        request_frames = align_frames(seconds_int)
    elif is_h3:
        request_frames = min(345, max(124, round((seconds_int * 24 - 5) / 17) * 17 + 5))
    else:
        # Normalize seconds × fps to the temporal shape the diffusion
        # backends require. Only an explicitly supplied frame count should
        # ever reach the validation below unnormalized.
        request_frames = _frame_count(
            seconds_int, native_fps if is_wan else request_fps
        )
    if is_cogvideox and request_frames < 5:
        raise HTTPException(
            status_code=400, detail="CogVideoX-Fun frames must be at least 5"
        )
    if is_cogvideox and request_frames % 4 != 1:
        raise HTTPException(
            status_code=400,
            detail="CogVideoX-Fun frames must be 4n+1 (for example 5, 9, 13)",
        )
    if is_wan and (request_frames < 5 or request_frames % 4 != 1):
        raise HTTPException(
            status_code=400,
            detail="Wan frames must be 4n+1 and at least 5 (for example 5, 9, 13)",
        )
    if is_h3 and (not 120 <= request_frames <= 360 or (request_frames - 5) % 17):
        raise HTTPException(
            status_code=400,
            detail="MiniMax-H3 frames must be 17n+5 and between 120 and 360",
        )
    if not (is_cogvideox or is_wan or is_h3 or is_hunyuan):
        if request_frames < 9 or request_frames % 8 != 1:
            raise HTTPException(
                status_code=400,
                detail="LTX frames must be 8n+1 and at least 9 (for example 9, 17, 25)",
            )
    if is_hunyuan:
        from ..video.hunyuan_video15 import validate_request

        if frames is None and seconds_int > 5:
            raise HTTPException(
                status_code=400,
                detail="HunyuanVideo 1.5 seconds must be between 1 and 5",
            )
        try:
            validate_request(width=width, height=height, num_frames=request_frames)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    workload_width = width if is_cogvideox else generation_width
    workload_height = height if is_cogvideox else generation_height
    if workload_width * workload_height * request_frames > (
        _HUNYUAN_MAX_PIXEL_FRAMES
        if is_hunyuan
        else (_H3_MAX_PIXEL_FRAMES if is_h3 else _MAX_PIXEL_FRAMES)
    ):
        family = (
            "CogVideoX-Fun"
            if is_cogvideox
            else ("Wan" if is_wan else ("LTX-2.5 Q8" if is_ltx25 else "LTX-2.3 Q4"))
        )
        raise HTTPException(
            status_code=400,
            detail=(
                f"requested video exceeds the safe {family} workload limit; "
                "reduce size or duration"
            ),
        )

    job_id = f"video_{uuid.uuid4().hex}"
    job_dir = _jobs_root / job_id
    job_dir.mkdir(mode=0o700)
    image_path = None
    last_image_path = None
    stored_references = []
    enqueued = False
    evicted_id: str | None = None
    task: asyncio.Task | None = None
    try:
        if is_cogvideox and input_reference is not None:
            raise HTTPException(
                status_code=400,
                detail="CogVideoX-Fun MVP currently supports text-to-video only",
            )
        if input_reference is not None:
            image_path = await _store_reference(
                input_reference,
                job_dir / "reference.img",
                "input_reference",
                telemetry_model,
            )
        if last_frame is not None:
            last_image_path = await _store_reference(
                last_frame,
                job_dir / "last_reference.img",
                "last_frame",
                telemetry_model,
            )

        if references:
            from ..video.pika_h3_flex import (
                validate_reference_counts,
                validate_reference_durations,
            )

            durations = []
            for index, upload in enumerate(references):
                kind, path, duration = await _store_packed_reference(
                    upload, job_dir, index, telemetry_model
                )
                stored_references.append((kind, path))
                if duration is not None:
                    durations.append((kind, duration))
                try:
                    validate_reference_counts(
                        [kind for kind, _ in stored_references], require_visual=False
                    )
                    validate_reference_durations(durations)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
            try:
                validate_reference_counts([kind for kind, _ in stored_references])
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        num_frames = request_frames
        if is_wan:
            from ..runtime.video_lane import validate_video_request

            try:
                validate_video_request(
                    engine,
                    width=generation_width,
                    height=generation_height,
                    num_frames=num_frames,
                    image=image_path,
                )
            except ValueError as exc:
                from ..video.wan import WanRequestError

                if not isinstance(exc, WanRequestError):
                    raise
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        job = _VideoJob(
            id=job_id,
            model=model
            if (is_cogvideox or is_wan or is_ltx25 or is_h3 or is_hunyuan)
            else "ltx-2.3-mlx-q4",
            prompt=prompt,
            seconds=str(seconds_int),
            size=f"{width}x{height}",
            frames=request_frames,
            fps=request_fps,
            created_at=int(time.time()),
        )
        with _jobs_lock:
            if not _accepting_jobs:
                raise HTTPException(
                    status_code=503, detail="video server is shutting down"
                )
            if _active_video_admissions_locked() >= _MAX_JOBS:
                raise HTTPException(status_code=429, detail="video job queue is full")
            if len(_jobs) >= _MAX_JOBS:
                finished = [
                    item
                    for item in _jobs.values()
                    if item.status in {"completed", "failed"}
                    and item.generation_finished
                ]
                if not finished:
                    raise HTTPException(
                        status_code=429, detail="video job queue is full"
                    )
                oldest = min(finished, key=lambda item: item.created_at)
                _jobs.pop(oldest.id, None)
                evicted_id = oldest.id
            _jobs[job.id] = job
            task = asyncio.create_task(
                _run_job(
                    job,
                    engine=engine,
                    width=width,
                    height=height,
                    num_frames=num_frames,
                    fps=request_fps,
                    seed=seed,
                    image_path=image_path,
                    last_image_path=last_image_path,
                    references=stored_references,
                    negative_prompt=negative_prompt,
                    guidance_scale=guidance_scale,
                    conditioning_strength=conditioning_strength,
                )
            )
            _tasks[job.id] = task
            enqueued = True
    finally:
        if not enqueued:
            await asyncio.to_thread(shutil.rmtree, job_dir, ignore_errors=True)
    assert task is not None

    def discard_task(done: asyncio.Task) -> None:
        if _tasks.get(job.id) is done:
            _tasks.pop(job.id, None)

    task.add_done_callback(discard_task)
    if evicted_id is not None:
        await asyncio.to_thread(
            shutil.rmtree, _jobs_root / evicted_id, ignore_errors=True
        )
    return job.public()


@router.post("/v1/videos/extend", dependencies=[Depends(verify_api_key)])
async def extend_video(
    prompt: str = Form(..., min_length=1, max_length=4096),
    model: str = Form("ltx-2.5-mlx-q8"),
    extend_frames: int = Form(...),
    seed: int = Form(42),
    input_video: UploadFile = File(...),
):
    """Extend a short LTX-2.5 MP4 with its existing frames as context."""
    engine = _video_engine()
    if getattr(engine, "video_family", "") != "ltx-2.5":
        raise HTTPException(status_code=400, detail="video extension requires LTX-2.5")
    allowed_models = {engine.model_name}
    profile = resolve_profile(model)
    if profile is not None and profile.hf_path == engine.model_name:
        allowed_models.add(model)
    if model not in allowed_models:
        raise HTTPException(
            status_code=400,
            detail=f"model must match the served video model ({engine.model_name})",
        )
    prompt = prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt must not be blank")
    if extend_frames < 8 or extend_frames > 48 or extend_frames % 8:
        raise HTTPException(
            status_code=400, detail="extend_frames must be 8, 16, 24, 32, 40, or 48"
        )
    job_id = f"video_{uuid.uuid4().hex}"
    with _jobs_lock:
        if not _accepting_jobs:
            raise HTTPException(status_code=503, detail="video server is shutting down")
        if _active_video_admissions_locked() >= _MAX_JOBS:
            raise HTTPException(status_code=429, detail="video job queue is full")
        _extension_uploads.add(job_id)
    job_dir = _jobs_root / job_id
    source_video = job_dir / "source.mp4"
    enqueued = False
    evicted_id: str | None = None
    task: asyncio.Task | None = None
    try:
        job_dir.mkdir(mode=0o700)
        total_bytes = 0
        target = await asyncio.to_thread(source_video.open, "xb")
        try:
            while chunk := await input_video.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > _MAX_REFERENCE_BYTES:
                    raise HTTPException(
                        status_code=413, detail="input_video exceeds 20 MB"
                    )
                await asyncio.to_thread(target.write, chunk)
        finally:
            await asyncio.to_thread(target.close)

        width, height, source_frames = await asyncio.to_thread(
            _probe_extension_video, source_video
        )
        output_frames = source_frames + extend_frames
        if (
            output_frames > _MAX_EXTEND_OUTPUT_FRAMES
            or width * height * output_frames > _MAX_EXTEND_PIXEL_FRAMES
        ):
            raise HTTPException(
                status_code=400,
                detail="video extension exceeds the supported workload; reduce size or duration",
            )
        job = _VideoJob(
            id=job_id,
            model=model,
            prompt=prompt,
            seconds=str((output_frames + 23) // 24),
            size=f"{width}x{height}",
            frames=output_frames,
            fps=24,
            created_at=int(time.time()),
        )
        with _jobs_lock:
            if not _accepting_jobs:
                raise HTTPException(
                    status_code=503, detail="video server is shutting down"
                )
            if len(_jobs) >= _MAX_JOBS:
                finished = [
                    item
                    for item in _jobs.values()
                    if item.status in {"completed", "failed"}
                    and item.generation_finished
                ]
                # This upload still owns an admission slot: a full retained
                # registry must therefore contain at least one finished job.
                oldest = min(finished, key=lambda item: item.created_at)
                _jobs.pop(oldest.id, None)
                evicted_id = oldest.id
            _extension_uploads.discard(job.id)
            _jobs[job.id] = job
            task = asyncio.create_task(
                _run_job(
                    job,
                    engine=engine,
                    width=width,
                    height=height,
                    num_frames=output_frames,
                    fps=24,
                    seed=seed,
                    image_path=None,
                    negative_prompt=None,
                    guidance_scale=None,
                    conditioning_strength=None,
                    source_video=source_video,
                    extend_frames=extend_frames,
                )
            )
            _tasks[job.id] = task
            enqueued = True
    finally:
        try:
            if not enqueued:
                await asyncio.to_thread(shutil.rmtree, job_dir, ignore_errors=True)
        finally:
            with _jobs_lock:
                _extension_uploads.discard(job_id)
    assert task is not None

    def discard_task(done: asyncio.Task) -> None:
        if _tasks.get(job.id) is done:
            _tasks.pop(job.id, None)

    task.add_done_callback(discard_task)
    if evicted_id is not None:
        await asyncio.to_thread(
            shutil.rmtree, _jobs_root / evicted_id, ignore_errors=True
        )
    return job.public()


@router.get("/v1/videos/capabilities", dependencies=[Depends(verify_api_key)])
async def video_capabilities():
    """Return machine-readable limits for the currently served video model."""
    return _video_capabilities(_video_engine())


def _get_job(video_id: str) -> _VideoJob:
    with _jobs_lock:
        job = _jobs.get(video_id)
        snapshot = replace(job) if job is not None else None
    if snapshot is None:
        raise HTTPException(status_code=404, detail="video job not found")
    return snapshot


@router.get("/v1/videos/{video_id}", dependencies=[Depends(verify_api_key)])
async def retrieve_video(video_id: str):
    return _get_job(video_id).public()


@router.get("/v1/videos/{video_id}/content", dependencies=[Depends(verify_api_key)])
async def retrieve_video_content(video_id: str):
    job = _get_job(video_id)
    if job.status != "completed" or job.output_path is None:
        raise HTTPException(status_code=409, detail="video is not completed")
    # Open relative to no-follow directory descriptors. This prevents a local
    # process with access to the operator-owned store from swapping either the
    # restored job directory or output file for a symlink between startup
    # validation and download. O_NONBLOCK also prevents a substituted FIFO
    # from stalling the event loop before fstat can reject it.
    root_fd = job_fd = output_fd = None
    try:
        root_fd, job_fd = _open_video_job_directory(job.id)
        output_fd = _open_video_output(job_fd)
        source = os.fdopen(output_fd, "rb")
        output_fd = None
    except OSError as exc:
        raise HTTPException(
            status_code=410, detail="video content has expired"
        ) from exc
    finally:
        if output_fd is not None:
            os.close(output_fd)
        if job_fd is not None:
            os.close(job_fd)
        if root_fd is not None:
            os.close(root_fd)

    def chunks():
        try:
            while data := source.read(1024 * 1024):
                yield data
        finally:
            source.close()

    return StreamingResponse(
        chunks(),
        media_type="video/mp4",
        headers={"Content-Disposition": f'attachment; filename="{job.id}.mp4"'},
    )


@router.get("/v1/videos", dependencies=[Depends(verify_api_key)])
async def list_videos(limit: int = Query(20, ge=1, le=100)):
    with _jobs_lock:
        data = [
            replace(job)
            for job in sorted(
                _jobs.values(), key=lambda item: item.created_at, reverse=True
            )[:limit]
        ]
    return {"object": "list", "data": [job.public() for job in data]}


@router.delete("/v1/videos/{video_id}", dependencies=[Depends(verify_api_key)])
async def delete_video(video_id: str):
    with _jobs_lock:
        job = _jobs.get(video_id)
        if job is not None and job.status == "in_progress":
            from ..video.cancel import VideoCancelToken

            # Register the token here when the worker has not yet, so the
            # acknowledged stop always reaches the job once it starts running.
            _cancel_tokens.setdefault(video_id, VideoCancelToken()).cancel()
            job.cancel_requested = True
            return JSONResponse(status_code=202, content=job.public())
        task = _tasks.get(video_id) if job is not None else None
        if job is not None and job.status == "queued":
            job.status = "failed"
            job.error = {
                "code": "video_generation_cancelled",
                "message": "Video generation was cancelled.",
            }
        if job is not None and job.status != "queued":
            _jobs.pop(video_id, None)
    if job is None:
        raise HTTPException(status_code=404, detail="video job not found")
    if task is not None:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        with _jobs_lock:
            _jobs.pop(video_id, None)
    await asyncio.to_thread(shutil.rmtree, _jobs_root / video_id, ignore_errors=True)
    response = job.public()
    response["deleted"] = True
    return response
