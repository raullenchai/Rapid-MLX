# SPDX-License-Identifier: Apache-2.0
"""Local-only startup diagnostics; no checkpoint details enter telemetry."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path


def _missing_path_alias(root: Path) -> str | None:
    """Resolve a catalog alias when a stale path points inside the HF cache."""
    from rapid_mlx.model_aliases import catalog_alias_for

    for part in root.parts:
        if not part.startswith("models--"):
            continue
        repo = part.removeprefix("models--").replace("--", "/", 1)
        alias = catalog_alias_for(repo)
        if alias:
            return alias
    return None


@contextlib.contextmanager
def _state_lock(base: Path):
    """Serialize the read-increment-replace across concurrent CLI processes."""
    base.mkdir(parents=True, exist_ok=True)
    fd = os.open(
        str(base / ".last-missing-model-path.lock"),
        os.O_RDWR | os.O_CREAT,
        0o600,
    )
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _record_missing_path_repeat(root: Path, *, state_dir: Path | None = None) -> int:
    """Track consecutive missing-path failures for the same path on this install."""
    base = state_dir if state_dir is not None else Path.home() / ".rapid-mlx"
    try:
        with _state_lock(base):
            return _record_missing_path_repeat_locked(root, base)
    except OSError:
        return 1


def _record_missing_path_repeat_locked(root: Path, base: Path) -> int:
    digest = hashlib.sha256(str(root).encode("utf-8")).hexdigest()
    state_file = base / ".last-missing-model-path.json"
    count = 1
    try:
        if state_file.is_file():
            prev = json.loads(state_file.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and prev.get("path_hash") == digest:
                prev_count = prev.get("count", 1)
                if (
                    isinstance(prev_count, int)
                    and not isinstance(prev_count, bool)
                    and prev_count >= 1
                ):
                    count = prev_count + 1
    except (OSError, ValueError, UnicodeError):
        # Treat malformed or unreadable state as empty and overwrite below.
        count = 1

    payload = json.dumps({"path_hash": digest, "count": count}).encode("utf-8")
    tmp_path: str | None = None
    try:
        base.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=str(base),
            prefix=".last-missing-model-path.",
            suffix=".tmp",
        )
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as handle:
                fd = -1
                handle.write(payload)
        finally:
            if fd != -1:
                os.close(fd)
        os.replace(tmp_path, state_file)
        tmp_path = None
    except OSError:
        return 1
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return count


def missing_local_path_lines(
    model_ref: str,
    *,
    track_repeat: bool = False,
    state_dir: Path | None = None,
) -> tuple[str, str]:
    """Build a single-line missing-path diagnostic with both fixes and repeat dedupe."""
    root = Path(model_ref).expanduser().absolute()
    alias = _missing_path_alias(root)
    if alias:
        cause = (
            f"Local model path {root} does not exist — "
            f"re-pull the alias (`rapid-mlx pull {alias}`) or correct the path."
        )
        step = (
            f"Run `rapid-mlx pull {alias}` then `rapid-mlx serve {alias}`, "
            "or pass the corrected path."
        )
    else:
        cause = (
            f"Local model path {root} does not exist — "
            "re-pull a catalog alias (`rapid-mlx pull <alias>`) or correct the path."
        )
        step = (
            "Re-pull a catalog alias (`rapid-mlx pull <alias>`) "
            "or run `rapid-mlx serve /path/to/model` with the corrected path."
        )
    if not track_repeat:
        return cause, step
    count = _record_missing_path_repeat(root, state_dir=state_dir)
    if count == 1:
        return cause, step
    if count == 2:
        return (
            f"Local model path {root} still does not exist (repeated failure; "
            "further hints suppressed) — re-pull the alias or correct the path.",
            "",
        )
    return f"Local model path {root} does not exist.", ""


def _local_config(model_ref: object) -> tuple[Path, dict] | None:
    if not isinstance(model_ref, str):
        return None
    root = Path(model_ref).expanduser()
    try:
        path = root / "config.json"
        if not root.is_dir() or path.stat().st_size > 1024 * 1024:
            return None
        config = json.loads(path.read_text(encoding="utf-8"))
        return (root, config) if isinstance(config, dict) else None
    except (OSError, UnicodeError, ValueError):
        return None


def _chain(exc: BaseException):
    seen: set[int] = set()
    for _ in range(32):
        if id(exc) in seen:
            break
        seen.add(id(exc))
        yield exc
        if exc.__cause__ is None:
            break
        exc = exc.__cause__


def _same_local_path(value: object, expected: Path) -> bool:
    return isinstance(value, str) and Path(value).expanduser().resolve(
        strict=False
    ) == expected.resolve(strict=False)


def truncated_local_weights(model_ref: object) -> bool:
    """A read failure belongs to a checkpoint only with local weight evidence."""
    if not isinstance(model_ref, str):
        return False
    root = Path(model_ref).expanduser()
    if not root.is_dir():
        return False
    from .local_model_path import validate_local_model_for_serve
    from .model_load_errors import InvalidModelConfig

    try:
        validate_local_model_for_serve(str(root))
    except (OSError, InvalidModelConfig):
        return False
    try:
        return any(
            path.is_file() and os.access(path, os.R_OK)
            for path in root.rglob("*.safetensors")
        )
    except OSError:
        return False


def malformed_numeric_config(exc: BaseException, model_ref: object) -> str | None:
    """Find the numeric field named by our independent config validator."""
    from .model_load_errors import InvalidModelConfig

    local = _local_config(model_ref)
    if local is None:
        return None
    messages = [
        str(error) for error in _chain(exc) if isinstance(error, InvalidModelConfig)
    ]
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
    ):
        value = local[1].get(key)
        if (
            any(f"{key} must be an integer" in message for message in messages)
            and value is not None
            and (isinstance(value, bool) or not isinstance(value, int))
        ):
            return key
    return None


def local_serve_diagnostic(
    exc: BaseException, model_ref: object
) -> tuple[str, str, str] | None:
    """Return an existing serve class and two safe CLI lines when attributable.

    Only an existing local directory is inspected. Exact loader shapes and
    files constrain the diagnosis so unrelated programming errors stay other.
    """
    local = _local_config(model_ref)
    if local is None:
        return None
    root, config = local
    try:
        errors = list(_chain(exc))
        texts = [str(error) for error in errors]
    except BaseException:
        return None

    model_type = config.get("model_type")
    if field := malformed_numeric_config(exc, model_ref):
        return (
            "invalid_config",
            f"config.json has a nonnumeric {field} value.",
            f"Correct {field} in config.json, then retry `rapid-mlx serve /path/to/model`.",
        )
    if (
        isinstance(model_type, str)
        and re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", model_type)
        and any(
            isinstance(error, (ValueError, ModuleNotFoundError))
            and re.fullmatch(r"Model type .+ not supported\.?", message)
            for error, message in zip(errors, texts)
        )
    ):
        return (
            "unsupported_architecture",
            f"config.json requests unsupported model_type '{model_type}'.",
            "Use a supported model such as `rapid-mlx serve qwen3-0.6b-4bit`.",
        )

    if (
        any(
            isinstance(error, TypeError) and "TextConfig.__init__() missing" in message
            for error, message in zip(errors, texts)
        )
        and isinstance(model_type, str)
        and model_type.endswith("_vl")
    ):
        return (
            "invalid_config",
            "config.json is missing required VLM text_config fields.",
            "Copy a complete config.json from the matching VLM checkpoint.",
        )

    from rapid_mlx.model_load_errors import IncompatibleWeights

    quant = config.get("quantization")
    if (
        isinstance(quant, dict)
        and quant.get("mode") == "mxfp4"
        and any(isinstance(error, IncompatibleWeights) for error in errors)
        and any(
            re.search(
                r"Expected shape .+ received shape .+ for parameter "
                r".+\.(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight",
                message,
            )
            for message in texts
        )
    ):
        return (
            "quantization_mismatch",
            "config.json declares MXFP4, but the checkpoint weight layout differs.",
            "Use matching MLX MXFP4 weights or correct the quantization metadata.",
        )

    if any(
        isinstance(error, ValueError)
        and message.startswith("Cannot use apply_chat_template because")
        for error, message in zip(errors, texts)
    ) or any(type(error).__name__ == "TemplateSyntaxError" for error in errors):
        return (
            "invalid_config",
            "The model's chat template is missing or invalid.",
            "Fix tokenizer_config.json or chat_template.jinja for this checkpoint.",
        )

    from rapid_mlx.model_load_errors import TokenizerLoadFailed

    tokenizer_files = (
        "tokenizer.json",
        "tokenizer.model",
        "vocab.json",
        "vocab.txt",
        "merges.txt",
        "spiece.model",
        "tiktoken.model",
    )
    if (
        any(isinstance(error, TokenizerLoadFailed) for error in errors)
        and not any((root / name).is_file() for name in tokenizer_files)
        and not any(root.glob("*.tiktoken"))
    ):
        return (
            "tokenizer_load_failed",
            "The local model directory has no tokenizer files.",
            "Copy tokenizer.json or tokenizer.model and tokenizer_config.json from the matching checkpoint.",
        )

    if (
        isinstance(model_type, str)
        and model_type.endswith("_vl")
        and not (root / "preprocessor_config.json").is_file()
        and any(
            isinstance(error, OSError)
            and message.startswith("Can't load image processor for")
            and "preprocessor_config.json" in message
            for error, message in zip(errors, texts)
        )
    ):
        return (
            "local_path_missing",
            "The VLM directory is missing preprocessor_config.json.",
            "Copy preprocessor_config.json from the matching VLM checkpoint.",
        )

    return None


_startup_lines_shown = False


def note_startup_lines_shown() -> None:
    """Record that this start already printed its cause and next step."""
    global _startup_lines_shown
    _startup_lines_shown = True


def startup_lines_shown() -> bool:
    return _startup_lines_shown


def startup_error_lines(
    exc: BaseException, model_ref: object
) -> tuple[str, str] | None:
    """Present specific local causes plus the existing memory remedy."""
    from rapid_mlx.telemetry.model_events import serve_error_class

    error_class = serve_error_class(exc, model_ref=model_ref)
    detail = _startup_only_diagnostic(exc, model_ref, error_class)
    if detail is not None:
        return detail[1:]
    detail = local_serve_diagnostic(exc, model_ref)
    if detail is not None and detail[0] == error_class:
        return detail[1:]
    fallback = _weights_class_fallback(exc, model_ref, error_class)
    if fallback is not None:
        return fallback
    if error_class == "insufficient_memory":
        from rapid_mlx.recommendations import memory_tier_recommendation

        alias = (
            memory_tier_recommendation(exclude=model_ref)
            if isinstance(model_ref, str) and model_ref
            else None
        )
        if alias:
            return (
                "The model ran out of memory while loading weights.",
                f"Free memory, then run `rapid-mlx serve {alias}` for a smaller model that fits this Mac.",
            )
        return (
            "The model ran out of memory while loading weights.",
            "Free memory, or choose a smaller model with `rapid-mlx models`.",
        )
    if error_class == "backend_load_failed":
        return (
            "The MLX or Metal backend could not start.",
            "Run `rapid-mlx doctor`, then retry the model after resolving the reported runtime issue.",
        )
    return None


def _weights_class_fallback(
    exc: BaseException, model_ref: object, error_class: str
) -> tuple[str, str] | None:
    """Lines for stable mlx messages whose class has no local-file evidence."""
    try:
        errors = list(_chain(exc))
        if error_class == "incompatible_weights" and any(
            isinstance(error, RuntimeError)
            and str(error).startswith("[safetensor] unsupported dtype ")
            for error in errors
        ):
            return (
                "A weight tensor uses a data type this MLX backend cannot load.",
                "Use a bf16, fp16 or MLX-quantized export of the same model, then retry.",
            )
        if error_class == "quantization_mismatch" and any(
            isinstance(error.__cause__, ValueError)
            and str(error.__cause__).startswith("[quantize] ")
            for error in errors
        ):
            return (
                "The checkpoint's quantization (bits, group size or mode) does not fit its tensors.",
                "Re-export with a group size and bits this model supports, or fix the "
                "`quantization` block in config.json to match the weights.",
            )
        if error_class == "corrupt_weights" and any(
            isinstance(error, RuntimeError)
            and str(error).startswith("[load_safetensors] ")
            and "Perhaps an incomplete download" in str(error)
            for error in errors
        ):
            return (
                "A model safetensors file is corrupt, incomplete or unreadable.",
                _redownload_step(model_ref),
            )
    except BaseException:
        return None
    return None


# An optional serving mode the loaded model cannot use. The model itself is
# fine: the start succeeds once the option is dropped, so say that instead of
# leaving the refusal inside a traceback. Matched by name so this module does
# not import the MLX-only modules that define the errors.
_OPTION_REFUSALS: dict[tuple[str, str], tuple[str, str]] = {
    ("rapid_mlx.kv_cache_dtype", "KVCacheQuantizationUnsupportedError"): (
        "This model cannot use a quantized KV cache.",
        "Remove `--kv-cache-dtype` / `--kv-cache-quantization` and start again; "
        "the default cache works with every model.",
    ),
    ("rapid_mlx.errors", "PagedCacheUnsupportedLayoutError"): (
        "This model cannot use the paged KV cache.",
        "Remove `--use-paged-cache` and start again; the default prefix cache "
        "works with this model.",
    ),
    ("rapid_mlx.disk_stream_patch", "UnsupportedModelTypeError"): (
        "This model cannot stream its weights from disk.",
        "Remove `--disk-stream` and start again.",
    ),
}


def _startup_only_diagnostic(
    exc: BaseException, model_ref: object, error_class: str
) -> tuple[str, str, str] | None:
    """Diagnose observed loader shapes for display without changing event classes."""
    try:
        errors = list(_chain(exc))
        if (
            error_class == "corrupt_weights"
            and truncated_local_weights(model_ref)
            and any(
                isinstance(error, RuntimeError)
                and re.fullmatch(
                    r"\[read\] Unable to read \d+ bytes from file\.", str(error)
                )
                for error in errors
            )
        ):
            return (
                "incomplete_weights",
                "A model safetensors file is incomplete or unreadable.",
                "Re-download or re-export the matching model weights, then retry.",
            )
        incomplete = _incomplete_checkpoint_diagnostic(errors, model_ref, error_class)
        if incomplete is not None:
            return incomplete
        if error_class == "other":
            for error in errors:
                for cls in type(error).__mro__:
                    refusal = _OPTION_REFUSALS.get((cls.__module__, cls.__qualname__))
                    if refusal is not None:
                        return ("option_unsupported", *refusal)
        if error_class == "other" and any(
            isinstance(error, OSError) and error.errno == errno.ENOSPC
            for error in errors
        ):
            return (
                "disk_full",
                "The model could not be prepared because the disk is full.",
                "Free disk space and retry the model load.",
            )
        if not isinstance(model_ref, str):
            return None
        root = Path(model_ref).expanduser().absolute()
        if error_class == "local_path_missing" and not root.exists():
            cause, step = missing_local_path_lines(model_ref)
            return ("missing_local_path", cause, step)
        if (
            error_class == "corrupt_weights"
            and root.is_file()
            and root.suffix == ".safetensors"
            and any(
                isinstance(error, NotADirectoryError)
                and _same_local_path(error.filename, root / "config.json")
                for error in errors
            )
        ):
            return (
                "single_weight_file",
                "A safetensors file was supplied where a model directory is required.",
                "Serve its parent model directory containing config.json and the matching weights.",
            )
        if not root.is_dir():
            return None
        config_path = root / "config.json"
        if any(
            isinstance(error, PermissionError)
            and error.filename is not None
            and Path(error.filename)
            .expanduser()
            .resolve(strict=False)
            .is_relative_to(root.resolve(strict=False))
            for error in errors
        ) or any(
            isinstance(error, RuntimeError)
            and str(error).startswith("[load_safetensors] Failed to open file ")
            and _same_local_path(
                str(error).removeprefix("[load_safetensors] Failed to open file "),
                weight,
            )
            and weight.is_file()
            and not os.access(weight, os.R_OK)
            for weight in root.glob("model*.safetensors")
            for error in errors
        ):
            return (
                "unreadable_model_file",
                "Rapid-MLX cannot read a file in the local model directory.",
                "Grant your user read access to the model files, then retry.",
            )
        if (
            error_class == "local_path_missing"
            and not config_path.is_file()
            and any(
                isinstance(error, FileNotFoundError)
                and _same_local_path(error.filename, config_path)
                for error in errors
            )
        ):
            return (
                "missing_config",
                "The local model directory is missing config.json.",
                "Copy config.json from the same checkpoint as the model weights.",
            )
        if (
            error_class == "local_path_missing"
            and config_path.is_file()
            and any(
                isinstance(error, FileNotFoundError)
                and str(error).startswith("No safetensors found in ")
                and _same_local_path(
                    str(error).removeprefix("No safetensors found in "), root
                )
                for error in errors
            )
        ):
            return (
                "missing_weights",
                "The local model directory has no readable model safetensors files.",
                "Complete the model download or export its MLX safetensors weights into this directory.",
            )
        if (
            error_class in ("other", "corrupt_weights")
            and truncated_local_weights(model_ref)
            and any(
                isinstance(error, RuntimeError)
                and re.fullmatch(
                    r"\[read\] Unable to read \d+ bytes from file\.", str(error)
                )
                for error in errors
            )
        ):
            return (
                "incomplete_weights",
                "A model safetensors file is incomplete or unreadable.",
                "Re-download or re-export the matching model weights, then retry.",
            )
    except BaseException:
        return None
    return None


def _redownload_step(model_ref: object) -> str:
    """Next step for a checkpoint whose own files are incomplete."""
    from rapid_mlx.local_model_path import is_local_model_ref

    if isinstance(model_ref, str) and not is_local_model_ref(model_ref):
        return (
            f"Remove the cached copy (all revisions) with `rapid-mlx rm {model_ref}`, "
            f"download it again with `rapid-mlx pull {model_ref}`, then retry."
        )
    return (
        "Re-download or re-export the complete checkpoint into this "
        "directory, then retry."
    )


def _incomplete_checkpoint_diagnostic(
    errors: list[BaseException], model_ref: object, error_class: str
) -> tuple[str, str, str] | None:
    """Name missing checkpoint data: absent shards/tensors or truncated files."""
    from rapid_mlx.model_load_errors import IncompatibleWeights, IncompleteCheckpoint

    for error in errors:
        if isinstance(error, IncompleteCheckpoint):
            return ("incomplete_checkpoint", str(error), _redownload_step(model_ref))

    if error_class == "incompatible_weights":
        from rapid_mlx.models.mllm import (
            _parse_missing_count,
            _parse_missing_param_names,
        )

        for error in errors:
            if isinstance(error, IncompatibleWeights):
                names = _parse_missing_param_names(str(error))
                if names and _parse_missing_count(str(error)) == len(names):
                    return (
                        "missing_parameters",
                        f"The checkpoint is missing {len(names)} weights this "
                        f"model needs (for example {names[0]}).",
                        "Re-download the complete checkpoint, or use the "
                        "config.json that matches these weights.",
                    )
                if isinstance(error.__cause__, ValueError) and re.match(
                    r"(?:Received \d+ parameters? not in model:|Expected shape .+ but received shape )",
                    str(error.__cause__),
                ):
                    return (
                        "incompatible_weights",
                        "The checkpoint's tensor names or shapes do not match the model Rapid-MLX loaded.",
                        "Use a compatible MLX conversion of the same model, or run "
                        "`rapid-mlx models` to find a supported build.",
                    )

    if (
        error_class == "corrupt_weights"
        and isinstance(model_ref, str)
        and not any(
            isinstance(error, PermissionError)
            or str(error).startswith("[load_safetensors] Failed to open file ")
            for error in errors
        )
    ):
        from rapid_mlx.checkpoint_integrity import incomplete_checkpoint_reason

        reason = incomplete_checkpoint_reason(Path(model_ref).expanduser())
        if reason is not None:
            return (
                "incomplete_checkpoint",
                f"The model checkpoint is incomplete: {reason}.",
                _redownload_step(model_ref),
            )
    return None
