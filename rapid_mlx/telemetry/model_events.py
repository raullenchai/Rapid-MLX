# SPDX-License-Identifier: Apache-2.0
"""Privacy-safe builders for telemetry v2 model lifecycle events."""

from __future__ import annotations

import errno
import fcntl
import functools
import json
import logging
import math
import os
import re
import socket
import stat
import subprocess
import threading
import time
import urllib.error
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import ParamSpec, TypeAlias

from rapid_mlx.runtime.optional_runtime import (
    MissingServingExtraError,
    OptionalRuntimeMissing,
)

_serve_failure_lock = threading.Lock()
_serve_failure_claimed = False
_P = ParamSpec("_P")
_LedgerKeyPart: TypeAlias = str | bool | None
_EXCEPTION_CHAIN_LIMIT = 32
SERVE_FAILED_DEDUPE_SECONDS = 600
_SERVE_FAILED_MAX_KEYS = 64
_SERVE_FAILED_MAX_BYTES = 64 * 1024
_SERVE_FAILED_LOCK_WAIT_SECONDS = 0.25
_SERVE_FAILED_LOCK_SLEEP_SECONDS = 0.01
_serve_failed_clock = time.time

logger = logging.getLogger(__name__)


def _closed_failure_stage(value: object) -> str | None:
    """Return ``value`` when it is a registry-known failure stage, else ``None``.

    The closed set lives with the server-start emitter (single source, same
    enum as ``server_start_state``). Anything else is dropped rather than
    guessed: an invalid stage must be omitted, not leak a free string.
    """
    if not isinstance(value, str) or not value:
        return None
    from rapid_mlx.telemetry.server_start import _FAILURE_STAGES

    return value if value in _FAILURE_STAGES else None


def _never_raise(func: Callable[_P, None]) -> Callable[_P, None]:
    """Keep observability from changing a host command's result or output."""

    @functools.wraps(func)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> None:
        try:
            func(*args, **kwargs)
        except Exception:
            return

    return wrapped


def _byom_props(model_ref: object, *, failed: bool) -> dict[str, object]:
    """Closed BYOM funnel props for this invocation's model (see byom_funnel)."""
    from rapid_mlx.telemetry.byom_funnel import props_for

    return props_for(model_ref, failed=failed)


def _note_emitted(
    props: dict[str, object], accepted: object, *, passthrough: bool = False
) -> object:
    """Let the BYOM funnel consume a suggestion only for an accepted event."""
    from rapid_mlx.telemetry.byom_funnel import note_emitted

    note_emitted(props, accepted)
    return accepted if passthrough else None


def size_bucket(size_bytes: int | None) -> str:
    """Map checkpoint bytes to the registry's closed GiB scale."""
    if (
        not isinstance(size_bytes, int)
        or isinstance(size_bytes, bool)
        or size_bytes < 0
    ):
        return "unknown"
    gib = 1024**3
    for upper, token in (
        (gib, "lt_1gb"),
        (2 * gib, "1_2gb"),
        (4 * gib, "2_4gb"),
        (8 * gib, "4_8gb"),
        (16 * gib, "8_16gb"),
        (32 * gib, "16_32gb"),
        (64 * gib, "32_64gb"),
    ):
        if size_bytes < upper:
            return token
    return "64gb_plus"


def _exception_text(exc: BaseException) -> str:
    """Return exception text without allowing a hostile ``__str__`` to escape."""
    try:
        return str(exc)
    except BaseException:
        return ""


_PULL_PREFLIGHT_CLASSES = frozenset({"unsupported_format", "unsupported_architecture"})


def _pull_exception_chain(
    exc: BaseException, *, follow_context: bool = False
) -> Iterator[BaseException]:
    """Follow causes, optionally including unsuppressed context for telemetry."""
    current: BaseException | None = exc
    seen: set[int] = set()
    for _ in range(_EXCEPTION_CHAIN_LIMIT):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        yield current
        try:
            cause = current.__cause__
            current = (
                current.__context__
                if cause is None and follow_context and not current.__suppress_context__
                else cause
            )
        except BaseException:
            break


def pull_failure_subtype(exc: BaseException) -> str:
    """Refine ``other`` pull failures using only types and closed status ranges.

    No message, URL, model reference, or arbitrary preflight value is emitted.
    """
    from huggingface_hub.errors import HfHubHTTPError, HFValidationError

    from rapid_mlx._mirror import MirrorOnlyPullError, ResumableDownloadError
    from rapid_mlx.byom.preflight import PreflightRejectedError

    for current in _pull_exception_chain(exc, follow_context=True):
        if isinstance(current, PreflightRejectedError):
            return (
                "insufficient_memory"
                if current.failure_class == "insufficient_memory"
                else "preflight_rejected"
            )
        if isinstance(current, HFValidationError):
            return "invalid_model_ref"
        if isinstance(current, MirrorOnlyPullError):
            return "mirror_only"
        if isinstance(current, ResumableDownloadError):
            return "resumable_download"
        status = None
        if isinstance(current, HfHubHTTPError):
            status = getattr(current.response, "status_code", None)
        elif isinstance(current, urllib.error.HTTPError):
            status = current.code
        else:
            continue
        if isinstance(status, int):
            if 500 <= status < 600:
                return "http_server_error"
            if 400 <= status < 500:
                return "http_client_error"
        return "http_error"
    return "unknown"


def pull_error_class(exc: BaseException, *, follow_context: bool = False) -> str:
    """Classify a pull exception without putting its message on the wire.

    An ``HfHubHTTPError`` for a 401/403 response is ``gated``; other HTTP
    responses, including 5xx, are ``other`` because the server answered.
    ``network`` is reserved for failures to obtain a response.
    Behavioral callers follow explicit causes only; telemetry may opt into
    unsuppressed context with ``follow_context=True``.
    """
    import httpx
    from huggingface_hub.errors import HfHubHTTPError, OfflineModeIsEnabled
    from huggingface_hub.utils import (
        GatedRepoError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
    )
    from requests import exceptions as requests_exceptions

    from rapid_mlx.byom.preflight import PreflightRejectedError

    for current in _pull_exception_chain(exc, follow_context=follow_context):
        if isinstance(current, PreflightRejectedError) and (
            current is exc or follow_context
        ):
            return (
                current.failure_class
                if current.failure_class in _PULL_PREFLIGHT_CLASSES
                else "other"
            )
        if isinstance(current, GatedRepoError):
            return "gated"
        if isinstance(current, HfHubHTTPError) and getattr(
            current.response, "status_code", None
        ) in (401, 403):
            return "gated"
        if isinstance(current, urllib.error.HTTPError):
            if current.code in (401, 403):
                return "gated"
            if current.code == 404:
                return "not_found"
            return "other"
        if isinstance(current, RepositoryNotFoundError):
            return "not_found"
        if isinstance(current, OSError) and current.errno == errno.ENOSPC:
            return "disk_full"
        if isinstance(
            current,
            (
                LocalEntryNotFoundError,
                OfflineModeIsEnabled,
                requests_exceptions.ConnectionError,
                requests_exceptions.ConnectTimeout,
                requests_exceptions.ReadTimeout,
                httpx.TransportError,
                socket.gaierror,
                urllib.error.URLError,
                TimeoutError,
            ),
        ):
            return "network"
    return "other"


def find_optional_runtime_missing(
    exc: BaseException,
) -> OptionalRuntimeMissing | None:
    """Find a typed optional-runtime failure on the explicit cause chain."""
    current: BaseException | None = exc
    seen: set[int] = set()
    for _ in range(_EXCEPTION_CHAIN_LIMIT):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        if isinstance(current, OptionalRuntimeMissing):
            return current
        try:
            current = current.__cause__
        except BaseException:
            break
    return None


def _typed_lane_backend_classes() -> tuple[type[BaseException], ...]:
    """Typed generative-lane backend failures, resolved lazily and fail-soft.

    The video lanes raise their own backend errors while the engine object is
    being constructed (config validation, pinned-revision checks), which is a
    real serve failure — but none of them is an ``OptionalRuntimeMissing`` (a
    missing extra preflights earlier and types itself) or a load boundary.
    Import lazily so the no-MLX unit lane never pulls video modules.
    """
    classes: list[type[BaseException]] = []
    try:
        from rapid_mlx.video.engine import VideoBackendUnavailableError

        classes.append(VideoBackendUnavailableError)
    except Exception:  # noqa: BLE001 - classification must never raise
        pass
    try:
        from rapid_mlx.video.wan import WanBackendError

        classes.append(WanBackendError)
    except Exception:  # noqa: BLE001 - classification must never raise
        pass
    try:
        from rapid_mlx.video.ltx25 import LTX25BackendError

        classes.append(LTX25BackendError)
    except Exception:  # noqa: BLE001 - classification must never raise
        pass
    return tuple(classes)


def serve_error_class(exc: BaseException, *, model_ref: object = None) -> str:
    """Reduce loader failures to the registry's closed serve categories."""
    try:
        from rapid_mlx.byom.preflight import PreflightRejectedError

        if isinstance(exc, PreflightRejectedError):
            # Closed by construction: unsupported_format,
            # unsupported_architecture or insufficient_memory.
            return exc.failure_class
        if find_optional_runtime_missing(exc) is not None:
            return "missing_extra"
        from huggingface_hub.errors import (
            EntryNotFoundError,
            HfHubHTTPError,
            HFValidationError,
            LocalEntryNotFoundError,
        )
        from huggingface_hub.utils import RepositoryNotFoundError

        from rapid_mlx.memory_budget import MetalPreflightError
        from rapid_mlx.model_aliases import DraftModelNotServableError
        from rapid_mlx.model_load_errors import (
            IncompatibleWeights,
            IncompleteCheckpoint,
            InvalidModelConfig,
            QuantizationMismatch,
            TokenizerLoadFailed,
        )
        from rapid_mlx.request import (
            ENGINE_ABORT_CODE_INSUFFICIENT_MEMORY,
            classify_engine_abort,
        )

        chain: list[BaseException] = []
        current: BaseException | None = exc
        seen: set[int] = set()
        for _ in range(_EXCEPTION_CHAIN_LIMIT):
            if current is None:
                break
            if id(current) in seen:
                break
            seen.add(id(current))
            chain.append(current)
            current = current.__cause__

        # Explicit load-boundary types are authoritative across the
        # cause chain. A generic outer wrapper may mention memory or corruption
        # while merely relaying one of these more precise failures.
        for current in chain:
            if isinstance(current, PreflightRejectedError):
                return current.failure_class
            if isinstance(current, MissingServingExtraError):
                return "missing_extra"
            if isinstance(current, MetalPreflightError):
                return "insufficient_memory"
            if isinstance(current, InvalidModelConfig):
                return "invalid_config"
            if isinstance(current, TokenizerLoadFailed):
                return "tokenizer_load_failed"
            if isinstance(current, IncompleteCheckpoint):
                # Missing shards/tensors in the download itself, not a
                # model/weights mismatch.
                return "corrupt_weights"
            if isinstance(current, IncompatibleWeights):
                from rapid_mlx.local_serve_diagnostics import local_serve_diagnostic

                local_detail = local_serve_diagnostic(exc, model_ref)
                if (
                    local_detail is not None
                    and local_detail[0] == "quantization_mismatch"
                ):
                    return "quantization_mismatch"
                return "incompatible_weights"
            if isinstance(current, QuantizationMismatch):
                return "quantization_mismatch"
            if isinstance(current, DraftModelNotServableError):
                # A draft-only checkpoint cannot be a primary under any
                # mlx-lm: its dedicated MTP model_type is unsupported there.
                return "unsupported_architecture"

        # Existing typed availability failures are authoritative too. Inspect
        # the full explicit cause chain before consulting message text so an
        # outer relay that happens to mention memory or corruption cannot
        # overwrite the concrete Hub/file failure beneath it. An
        # ``EntryNotFoundError`` is a missing FILE inside an existing repo:
        # same availability outcome. ``LocalEntryNotFoundError`` is excluded —
        # it is also a ``FileNotFoundError`` and must keep origin/main's
        # local-path decision below (``local_path_missing`` for a local ref).
        if any(
            isinstance(
                current,
                (
                    HfHubHTTPError,
                    RepositoryNotFoundError,
                    EntryNotFoundError,
                ),
            )
            and not isinstance(current, LocalEntryNotFoundError)
            for current in chain
        ):
            return "download_failed"
        # A malformed model reference can never resolve: name it instead of
        # letting the generic ValueError text markers miss it.
        if any(isinstance(current, HFValidationError) for current in chain):
            return "invalid_model_ref"
        if any(isinstance(current, _typed_lane_backend_classes()) for current in chain):
            return "backend_load_failed"
        for current in chain:
            # A missing Hub shard is an availability failure; a missing path or
            # shard under a user-supplied local model is not a download failure.
            # ModuleNotFoundError is handled separately below because mlx-lm
            # uses it for an unknown architecture module.
            if (
                isinstance(current, NotADirectoryError)
                and isinstance(model_ref, str)
                and Path(model_ref).suffix == ".safetensors"
                and isinstance(current.filename, str)
                and Path(current.filename).expanduser().absolute()
                == Path(model_ref).expanduser().absolute() / "config.json"
            ):
                # Preserve the existing single-file loader classification.
                # The new preflight uses the file itself as filename instead.
                return "corrupt_weights"
            if isinstance(
                current, (FileNotFoundError, NotADirectoryError)
            ) and not isinstance(current, ModuleNotFoundError):
                from rapid_mlx.local_model_path import is_local_model_ref

                if is_local_model_ref(model_ref):
                    return "local_path_missing"
                return "download_failed"
            if isinstance(current, ModuleNotFoundError):
                missing = current.name or ""
                if missing.startswith("mlx_lm.models."):
                    return "unsupported_architecture"
                text = _exception_text(current)
                if re.fullmatch(
                    r"No module named ['\"]mlx_lm\.models\.[^'\"]+['\"]", text
                ):
                    return "unsupported_architecture"

        # Text markers are deliberately last: they are less precise than the
        # typed load, Hub, and file boundaries above.
        for current in chain:
            if classify_engine_abort(current) == ENGINE_ABORT_CODE_INSUFFICIENT_MEMORY:
                return "insufficient_memory"
            text = _exception_text(current)
            if isinstance(current, ValueError):
                # mlx-lm/utils.py::_get_classes translates the module import failure
                # to exactly ``ValueError: Model type <X> not supported.``.
                if re.fullmatch(r"Model type .+ not supported\.?", text):
                    return "unsupported_architecture"
                if "does not recognize this architecture" in text:
                    return "unsupported_architecture"
            name = type(current).__name__.lower()
            if isinstance(current, RuntimeError) and re.fullmatch(
                r"\[read\] Unable to read \d+ bytes from file\.", text
            ):
                from rapid_mlx.local_serve_diagnostics import truncated_local_weights

                if truncated_local_weights(model_ref):
                    return "corrupt_weights"
            if isinstance(current, RuntimeError) and re.search(
                r"\bMetal (?:device|command buffer|library|allocation)\b",
                text,
                re.IGNORECASE,
            ):
                return "backend_load_failed"
            if isinstance(current, RuntimeError) and re.fullmatch(
                r"\[safetensor\] unsupported dtype .+", text
            ):
                # A tensor dtype this backend cannot hold, not a damaged file.
                return "incompatible_weights"
            if "safetensor" in name or any(
                marker in text.lower()
                for marker in ("safetensor", "corrupt", "checksum", "size mismatch")
            ):
                return "corrupt_weights"
        from rapid_mlx.local_serve_diagnostics import local_serve_diagnostic

        local_detail = local_serve_diagnostic(exc, model_ref)
        if local_detail is not None:
            return local_detail[0]
    except BaseException:
        return "other"
    return "other"


# Fixed identities are matched across the MRO so optional packages need not be
# imported by telemetry. Neither arbitrary class names nor messages are emitted.
_STARTUP_EXCEPTION_SUBTYPES = {
    ("jinja2.exceptions", "TemplateError"): "template_error",
    ("safetensors_rust", "SafetensorError"): "safetensors_error",
    ("safetensors._safetensors_rust", "SafetensorError"): "safetensors_error",
    ("huggingface_hub.errors", "HfHubHTTPError"): "hub_error",
    ("huggingface_hub.utils._errors", "HfHubHTTPError"): "hub_error",
    ("httpx", "TimeoutException"): "timeout_error",
    ("httpx", "HTTPError"): "network_error",
    ("requests.exceptions", "Timeout"): "timeout_error",
    ("requests.exceptions", "RequestException"): "network_error",
    ("rapid_mlx.errors", "PagedCacheUnsupportedLayoutError"): "cache_layout",
    ("concurrent.futures._base", "CancelledError"): "cancelled_error",
    ("asyncio.exceptions", "CancelledError"): "cancelled_error",
}


def _explicit_cause_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = exc
    seen: set[int] = set()
    for _ in range(_EXCEPTION_CHAIN_LIMIT):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        chain.append(current)
        try:
            current = current.__cause__
        except BaseException:
            break
    return chain


def serve_failure_subtype(exc: BaseException) -> str:
    """Classify an unclassified serve failure by boundary, then exception type.

    Prefer an explicitly recorded startup boundary over the exception type.
    Never inspect messages, filenames, model references, or traceback frames.
    """
    chain = _explicit_cause_chain(exc)

    from rapid_mlx.engine_startup_errors import startup_boundary_for

    for cause in chain:
        if boundary := startup_boundary_for(cause):
            return boundary
    return _exception_subtype(chain)


def serve_failure_exception(exc: BaseException) -> str | None:
    """Exception-type token for a failure whose subtype is a startup boundary.

    A boundary such as ``cache_setup`` names the step that failed but hides
    whether it was a bad value, an unsupported cache layout or the runtime
    giving up. Returns ``None`` when the subtype already is the exception type.
    """
    chain = _explicit_cause_chain(exc)
    from rapid_mlx.engine_startup_errors import startup_boundary_for

    if not any(startup_boundary_for(cause) for cause in chain):
        return None
    return _exception_subtype(chain)


def _exception_subtype(chain: list[BaseException]) -> str:
    for cause in chain:
        for cls in type(cause).__mro__:
            subtype = _STARTUP_EXCEPTION_SUBTYPES.get(
                (cls.__module__, cls.__qualname__)
            )
            if subtype is not None:
                return subtype

    for failure_type, subtype in (
        (json.JSONDecodeError, "config_parse"),
        (subprocess.TimeoutExpired, "timeout_error"),
        (TimeoutError, "timeout_error"),
        (subprocess.SubprocessError, "subprocess_error"),
        (NotImplementedError, "not_implemented"),
        (SystemExit, "system_exit"),
        (ImportError, "import_error"),
        (OSError, "io_error"),
        (TypeError, "type_error"),
        (MemoryError, "memory_error"),
        (KeyError, "key_error"),
        (AttributeError, "attribute_error"),
        (AssertionError, "assertion_error"),
        (ValueError, "value_error"),
        (RuntimeError, "runtime_error"),
    ):
        if any(isinstance(cause, failure_type) for cause in chain):
            return subtype
    return "unknown"


def model_type(alias_or_path: object) -> str:
    """Derive the registry model type from catalog modality metadata."""
    if not isinstance(alias_or_path, str):
        return "other"
    try:
        from rapid_mlx.model_aliases import resolve_profile

        profile = resolve_profile(alias_or_path)
        if profile is None:
            from rapid_mlx.audio.registry import resolve_audio_alias

            return (
                "audio" if resolve_audio_alias(alias_or_path) is not None else "other"
            )
        modality = profile.modality
        if modality == "text":
            return "vlm" if profile.supports_image_input else "llm"
        closed_modalities = {
            "embedding": "embedding",
            "image-gen": "image-gen",
            "video-gen": "video-gen",
            "text-diffusion": "text-diffusion",
        }
        return closed_modalities.get(modality, "other")
    except Exception:
        pass
    return "other"


@_never_raise
def emit_model_ref_checked(result: dict, *, ref_form: str | None) -> None:
    """Report a completed metadata check using only registry-approved values."""
    from rapid_mlx.telemetry.consent_runtime import is_desktop_sidecar
    from rapid_mlx.telemetry.model_id import telemetry_model_id
    from rapid_mlx.telemetry.track import track

    verdict = result["verdict"]
    preflight = (
        "refused"
        if verdict in {"unsupported", "too_big"}
        else "cached"
        if result["cached"]
        else "passed"
        if verdict == "ok"
        else "no_verdict"
    )
    props = {
        "model": telemetry_model_id(result["repo"]),
        "preflight": preflight,
        "verdict": verdict,
        "in_catalog": result["in_catalog"],
        "request_surface": "desktop" if is_desktop_sidecar() else "cli",
    }
    if result["reason"] is not None:
        props["reason"] = result["reason"]
    if ref_form in {"alias", "repo_id", "hf_url"}:
        props["ref_form"] = ref_form
    track("model_ref_checked", props)


@_never_raise
def emit_model_pulled(
    model_ref: object, source: object, size_bytes: int | None
) -> None:
    from rapid_mlx.telemetry.model_id import telemetry_model_id
    from rapid_mlx.telemetry.track import track

    if source not in ("mirror", "hf"):
        return
    props: dict[str, object] = {
        "model": telemetry_model_id(model_ref),
        "model_type": model_type(model_ref),
        "source": source,
    }
    if size_bytes is not None:
        props["size_bucket"] = size_bucket(size_bytes)
    props.update(_byom_props(model_ref, failed=False))
    _note_emitted(props, track("model_pulled", props))


@_never_raise
def emit_model_pull_failed(
    exc: BaseException,
    *,
    model_ref: object = None,
    source: object = None,
    size_bytes: int | None = None,
) -> None:
    from rapid_mlx.telemetry.model_id import telemetry_model_id
    from rapid_mlx.telemetry.track import track

    error_class = pull_error_class(exc, follow_context=True)
    props: dict[str, object] = {"error_class": error_class}
    if error_class == "other":
        props["failure_subtype"] = pull_failure_subtype(exc)
    if model_ref is not None:
        props["model"] = telemetry_model_id(model_ref)
        props["model_type"] = model_type(model_ref)
    if source in ("mirror", "hf"):
        props["source"] = source
    if size_bytes is not None:
        props["size_bucket"] = size_bucket(size_bytes)
    if model_ref is not None:
        props.update(_byom_props(model_ref, failed=True))
    _note_emitted(props, track("model_pull_failed", props))


def _import_props(source: object, bits: object) -> dict[str, object]:
    from rapid_mlx.telemetry.model_id import telemetry_model_id
    from rapid_mlx.telemetry.quant import quant_token

    props: dict[str, object] = {}
    if source is not None:
        # The SOURCE's identity under the model_id policy, never the import's
        # own (user-chosen) name.
        props["model"] = telemetry_model_id(source)
    if isinstance(bits, int) and not isinstance(bits, bool):
        quant = quant_token(f"{bits}bit")
        if quant != "unknown":
            props["quant"] = quant
    return props


@_never_raise
def emit_model_imported(source: object, bits: object) -> None:
    from rapid_mlx.telemetry.track import track

    props = _import_props(source, bits)
    if "model" in props and "quant" in props:
        track("model_imported", props)


@_never_raise
def emit_model_import_failed(error_class: object, source: object, bits: object) -> None:
    from rapid_mlx.telemetry.registry import load_registry
    from rapid_mlx.telemetry.track import track

    allowed = load_registry()["enums"]["import_error_class"]["values"]
    props = _import_props(source, bits)
    props["error_class"] = error_class if error_class in allowed else "other"
    track("model_import_failed", props)


def _quant_for_ref(alias_or_path: object) -> str:
    from rapid_mlx.telemetry.quant import quant_token

    quant_ref = alias_or_path if isinstance(alias_or_path, str) else ""
    if quant_ref:
        try:
            from rapid_mlx.model_aliases import resolve_profile

            profile = resolve_profile(quant_ref)
            if profile is not None and profile.hf_path:
                resolved_quant = quant_token(profile.hf_path)
                if resolved_quant != "unknown":
                    quant_ref = profile.hf_path
        except Exception:
            pass

    return quant_token(quant_ref)


def _serve_props(
    engine: object, alias_or_path: object, auto_selected: bool
) -> dict[str, object]:
    from rapid_mlx.telemetry.model_id import engine_telemetry_id, telemetry_model_id

    props = {
        "model": (
            engine_telemetry_id(engine)
            if engine is not None
            else telemetry_model_id(alias_or_path)
        ),
        "model_type": model_type(alias_or_path),
        "auto_selected": bool(auto_selected),
        "quant": _quant_for_ref(alias_or_path),
        **_byom_props(alias_or_path, failed=False),
    }
    # Closed note for an optional startup step the engine skipped (#6098).
    fallback = getattr(engine, "startup_fallback", None)
    if isinstance(fallback, str) and fallback in ("draft_attach", "cache_setup"):
        props["startup_fallback"] = fallback
    return props


def _record_model_served(
    engine: object,
    alias_or_path: object,
    auto_selected: bool,
    on_complete: Callable[[bool], None] | None,
) -> None:
    """Perform the complete served-model capture on the telemetry daemon."""
    accepted = False
    try:
        from rapid_mlx.telemetry import store, track

        if track._upload_allowed():
            props = _serve_props(engine, alias_or_path, auto_selected)
            nth = store.note_model_served(str(props["model"]))
            accepted = track.track("model_served", props, nth_model_served=nth or None)
            _note_emitted(props, accepted)
    except Exception:
        pass
    finally:
        if on_complete is not None:
            try:
                on_complete(accepted)
            except Exception:
                pass


def _submit_model_served(callback: Callable[[], None]) -> bool:
    from rapid_mlx.telemetry.inference import _submit

    return bool(_submit(callback))


def emit_model_served(
    engine: object,
    alias_or_path: object,
    auto_selected: bool,
    *,
    on_complete: Callable[[bool], None] | None = None,
) -> bool:
    """Enqueue a complete served-model capture without blocking the caller."""
    try:
        return _submit_model_served(
            functools.partial(
                _record_model_served,
                engine,
                alias_or_path,
                auto_selected,
                on_complete,
            )
        )
    except Exception:
        return False


def _serve_failed_recent_path() -> Path:
    from rapid_mlx.telemetry.state import _default_telemetry_dir

    return _default_telemetry_dir() / "state" / "serve-failed-recent.json"


def _read_serve_failed_recent(path: Path) -> dict[str, float]:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return {}
    try:
        file_stat = os.fstat(fd)
        if (
            not stat.S_ISREG(file_stat.st_mode)
            or file_stat.st_size > _SERVE_FAILED_MAX_BYTES
        ):
            return {}
        payload = bytearray()
        while len(payload) <= _SERVE_FAILED_MAX_BYTES:
            chunk = os.read(
                fd,
                min(4096, _SERVE_FAILED_MAX_BYTES + 1 - len(payload)),
            )
            if not chunk:
                break
            payload.extend(chunk)
        if len(payload) > _SERVE_FAILED_MAX_BYTES:
            return {}
    finally:
        os.close(fd)
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        return {}
    if not isinstance(value, dict):
        return {}
    return {
        key: float(timestamp)
        for key, timestamp in value.items()
        if isinstance(key, str)
        and isinstance(timestamp, (int, float))
        and not isinstance(timestamp, bool)
        and math.isfinite(timestamp)
    }


def _acquire_serve_failed_lock(dir_fd: int) -> bool:
    """Acquire the ledger lock within its bounded wait budget."""
    deadline = time.monotonic() + _SERVE_FAILED_LOCK_WAIT_SECONDS
    while True:
        try:
            fcntl.flock(dir_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(_SERVE_FAILED_LOCK_SLEEP_SECONDS, remaining))


def _ledger_claim_is_fresh(
    recent: dict[str, float],
    encoded_key: str,
    current: float,
    window_seconds: float,
) -> bool:
    previous = recent.get(encoded_key)
    return (
        previous is not None
        and current >= previous
        and current - previous < window_seconds
    )


def _claim_ledger_key(
    resolve_path: Callable[[], Path],
    key: tuple[_LedgerKeyPart, ...],
    *,
    window_seconds: float,
    now: float | None = None,
    would_accept: Callable[[], bool] | None = None,
    on_claim: Callable[[], object] | None = None,
) -> bool:
    """Accept then claim a cross-process dedupe key and enqueue after unlock.

    This is the shared durable-claim machinery introduced for
    ``model_serve_failed`` (mode-0600 ledger, atomic claim, bounded lock wait,
    fail-open contention path). Other emitters reuse it with their own ledger
    path and window; the ledger format and lock discipline stay identical.
    ``resolve_path`` is evaluated inside the guarded body so an unavailable
    state root fails open exactly like the other storage failures.
    """
    decision: bool | None = None

    def accepted() -> bool:
        nonlocal decision
        if decision is None:
            decision = would_accept is None or would_accept() is True
        return decision

    def enqueue_accepted() -> bool:
        try:
            is_accepted = accepted()
        except BaseException:
            logger.debug("telemetry acceptance check raised; event was dropped")
            return False
        if not is_accepted:
            return False
        if on_claim is not None:
            try:
                enqueue_result = on_claim()
            except BaseException:
                logger.debug(
                    "telemetry enqueue raised; any durable dedupe claim was left intact"
                )
            else:
                if enqueue_result is False:
                    logger.debug(
                        "telemetry enqueue was rejected; any durable dedupe claim "
                        "was left intact"
                    )
        return True

    try:
        from rapid_mlx.telemetry.server_start import (
            _atomic_write_marker,
            _prepare_state_dir,
        )

        encoded_key = json.dumps(key, separators=(",", ":"))
        path = resolve_path()
        if not _prepare_state_dir(path.parent):
            return enqueue_accepted()
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        flags |= getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        dir_fd = os.open(path.parent, flags)
    except BaseException:
        return enqueue_accepted()

    should_enqueue = False
    try:
        try:
            acquired = _acquire_serve_failed_lock(dir_fd)
            # Sample only after the bounded acquisition attempt. A waiter that
            # sampled before blocking could observe a lock winner's newer
            # claim as future-dated, discard it as clock rollback, and emit a
            # duplicate. Successful acquisitions keep the sample and read in
            # the same critical section.
            current = _serve_failed_clock() if now is None else now
            if not math.isfinite(current):
                should_enqueue = True
            elif not acquired:
                # Ledger replacement is atomic, so an unlocked read is a
                # consistent snapshot. The lock winner may already have
                # published this key even though our bounded wait expired.
                # The 250 ms bound ensures telemetry can never delay ``serve``
                # startup longer than that for this local mode-0600 ledger.
                # After the bound, fail open: a duplicate is preferable to a
                # blocked startup. The worst case is N duplicates, and only if
                # N processes simultaneously hit >250 ms contention on the
                # local file; the unlocked re-read handles the common case.
                recent = _read_serve_failed_recent(path)
                if _ledger_claim_is_fresh(recent, encoded_key, current, window_seconds):
                    return False
                should_enqueue = True
            else:
                recent = _read_serve_failed_recent(path)
                # A wall-clock rollback makes claims written by the previous
                # clock appear to be in the future. They cannot provide a
                # meaningful freshness bound and must not crowd a claim from
                # the current clock out of the bounded ledger.
                recent = {
                    stored_key: timestamp
                    for stored_key, timestamp in recent.items()
                    if timestamp <= current
                }
                if _ledger_claim_is_fresh(recent, encoded_key, current, window_seconds):
                    return False
                if not accepted():
                    return False
                # Persisting the claim before enqueue is deliberate: it gives all
                # processes exactly one event per key per window. The rejected
                # enqueue-then-claim alternative lets lock-contention losers emit
                # duplicates. A process death or defensive enqueue rejection can
                # instead lose at most this <=10-minute window, matching the
                # sender's batch-loss profile; do not roll the durable claim back.
                recent[encoded_key] = current
                if len(recent) > _SERVE_FAILED_MAX_KEYS:
                    recent = dict(
                        sorted(
                            recent.items(),
                            key=lambda item: item[1],
                            reverse=True,
                        )[:_SERVE_FAILED_MAX_KEYS]
                    )
                _atomic_write_marker(path, value=recent)
                should_enqueue = True
        except BaseException:
            should_enqueue = True
    finally:
        try:
            os.close(dir_fd)
        except BaseException:
            pass
    return enqueue_accepted() if should_enqueue else False


def _claim_serve_failure_key(
    key: tuple[str, str, str, str],
    *,
    now: float | None = None,
    would_accept: Callable[[], bool] | None = None,
    on_claim: Callable[[], object] | None = None,
) -> bool:
    """Claim one ``model_serve_failed`` key in its shared ledger window."""
    return _claim_ledger_key(
        _serve_failed_recent_path,
        key,
        window_seconds=SERVE_FAILED_DEDUPE_SECONDS,
        now=now,
        would_accept=would_accept,
        on_claim=on_claim,
    )


def _clear_ledger(path: Path) -> None:
    """Best-effort locked clear of one dedupe ledger; never raises.

    Used when a loop finally reaches ``ready``: the failure window ends with
    the success, so a recurrence is new information again. Failing to take the
    bounded lock keeps the existing claims (conservative suppression); any
    other error is swallowed because telemetry must never affect the host.
    """
    try:
        from rapid_mlx.telemetry.server_start import (
            _atomic_write_marker,
            _prepare_state_dir,
        )

        if not path.exists():
            return
        if not _prepare_state_dir(path.parent):
            return
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        flags |= getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        dir_fd = os.open(path.parent, flags)
    except BaseException:
        return
    try:
        if not _acquire_serve_failed_lock(dir_fd):
            return
        _atomic_write_marker(path, value={})
    except BaseException:
        return
    finally:
        try:
            os.close(dir_fd)
        except BaseException:
            pass


@_never_raise
def emit_model_serve_failed(
    exc: BaseException,
    *,
    engine: object = None,
    alias_or_path: object = None,
    auto_selected: bool = False,
    extra_recovery: object = None,
    failure_stage: object = None,
) -> None:
    """Claim and emit at most one logical serve failure per process."""
    global _serve_failure_claimed
    with _serve_failure_lock:
        if _serve_failure_claimed:
            return

    from rapid_mlx.telemetry import track as track_module
    from rapid_mlx.telemetry.model_id import engine_telemetry_id, telemetry_model_id

    optional_runtime_missing = find_optional_runtime_missing(exc)
    error_class = (
        "missing_extra"
        if optional_runtime_missing is not None
        else serve_error_class(exc, model_ref=alias_or_path)
    )
    props: dict[str, object] = {"error_class": error_class}
    if error_class == "other":
        props["failure_subtype"] = serve_failure_subtype(exc)
        failure_exception = serve_failure_exception(exc)
        if failure_exception is not None:
            props["failure_exception"] = failure_exception
    stage = _closed_failure_stage(failure_stage)
    if stage is not None:
        props["failure_stage"] = stage
    if optional_runtime_missing is not None:
        props["extra"] = optional_runtime_missing.extra
        if extra_recovery is not None:
            props["extra_recovery"] = extra_recovery
    if engine is not None:
        props["model"] = engine_telemetry_id(engine)
    elif alias_or_path is not None:
        props["model"] = telemetry_model_id(alias_or_path)
    if alias_or_path is not None:
        props["model_type"] = model_type(alias_or_path)
        props["auto_selected"] = bool(auto_selected)
        props["quant"] = _quant_for_ref(alias_or_path)
        props.update(_byom_props(alias_or_path, failed=True))
    # Build and validate every potentially-failing property before claiming the
    # one-shot latch. A rejected event must not suppress a later valid failure
    # event from this process.
    accepted = track_module.would_accept("model_serve_failed", props)
    if accepted is None:
        return
    with _serve_failure_lock:
        if _serve_failure_claimed:
            return
        _serve_failure_claimed = True
    model = props.get("model")
    served_type = props.get("model_type")
    extra = props.get("extra")
    key = (
        model if isinstance(model, str) else "",
        served_type if isinstance(served_type, str) else "",
        error_class,
        extra if isinstance(extra, str) else "",
    )
    _claim_serve_failure_key(
        key,
        # Consent may change after this decision, just as it may while an
        # already-queued event waits for the sender thread. Do not re-decide.
        on_claim=lambda: _note_emitted(
            props, track_module._enqueue_accepted(accepted), passthrough=True
        ),
    )


def _reset_for_tests() -> None:
    global _serve_failure_claimed
    with _serve_failure_lock:
        _serve_failure_claimed = False
