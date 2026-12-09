# SPDX-License-Identifier: Apache-2.0
"""Model-event invariants and loopback wire contract."""

from __future__ import annotations

import ast
import errno
import http.client
import importlib
import json
import os
import stat
import sys
import threading
import urllib.error
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import requests

import rapid_mlx
from rapid_mlx.model_load_errors import (
    IncompatibleWeights,
    InvalidModelConfig,
    QuantizationMismatch,
    TokenizerLoadFailed,
    load_mlx_lm_checked,
    load_model_checked,
    load_tokenizer_checked,
    load_weights_checked,
    quantize_checked,
    typed_quantization_boundary,
    typed_weight_boundary,
    validate_model_config_file,
)
from rapid_mlx.runtime.optional_runtime import OptionalRuntimeMissing
from rapid_mlx.telemetry import (
    consent_runtime,
    envelope,
    model_events,
    model_id,
    posthog_sender,
    registry,
    state,
    store,
)
from rapid_mlx.telemetry import track as track_module
from rapid_mlx.telemetry.build_gate import ReleaseStamp
from rapid_mlx.telemetry.common_props import PlatformFacts

STAMP = ReleaseStamp(channel="stable", posthog_key="phc_" + "a" * 32)
INSTALL_ID = "6f1b1d3e-4a2b-4c9d-8e7f-0a1b2c3d4e5f"
SESSION_ID = "0a1b2c3d-4e5f-6071-8293-a4b5c6d7e8f9"
ITEM_ID = uuid.UUID("12345678-1234-5678-9234-567812345678")
FACTS = PlatformFacts(
    os="darwin",
    os_version="25.3",
    arch="arm64",
    chip="m3-ultra",
    memory_gb=64,
    python_version="3.11",
)


def _capture_accepted_events(
    monkeypatch,
    callback: Callable[[str, dict[str, object]], None],
) -> None:
    def enqueue(accepted) -> bool:
        assert isinstance(accepted, track_module._AcceptedEvent)
        callback(accepted.event, dict(accepted.props))
        return True

    monkeypatch.setattr(track_module, "_enqueue_accepted", enqueue)


@pytest.fixture(autouse=True)
def isolated_model_events(monkeypatch, tmp_path):
    for name in (state.ENV_VAR, state.DO_NOT_TRACK_ENV, *state.CI_ENV_VARS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(rapid_mlx, "__version__", "0.15.1")
    monkeypatch.setattr(track_module.common_props, "read_platform_facts", lambda: FACTS)
    monkeypatch.setattr(state, "get_or_create_client_id", lambda: INSTALL_ID)
    monkeypatch.setattr(state, "session_id", lambda: SESSION_ID)
    monkeypatch.setattr(track_module.build_gate, "official_build", lambda: STAMP)
    monkeypatch.setattr(posthog_sender.build_gate, "official_build", lambda: STAMP)
    monkeypatch.setattr(consent_runtime, "upload_allowed", lambda: True)
    monkeypatch.setattr(
        model_events,
        "_submit_model_served",
        lambda callback: (callback(), True)[1],
    )
    monkeypatch.setattr(
        track_module.store, "days_since_first_run_bucket", lambda: "7-29"
    )
    track_module._reset_for_tests()
    model_events._reset_for_tests()
    posthog_sender._reset_for_tests()
    state.set_cli_kill_switch(False)
    yield
    posthog_sender._reset_for_tests()
    track_module._reset_for_tests()
    model_events._reset_for_tests()
    state.set_cli_kill_switch(False)


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (None, "unknown"),
        (-1, "unknown"),
        (0, "lt_1gb"),
        (1024**3, "1_2gb"),
        (64 * 1024**3, "64gb_plus"),
    ],
)
def test_size_bucket_is_closed_and_half_open(size, expected):
    assert model_events.size_bucket(size) == expected


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (json.JSONDecodeError("/private/path", "{}", 0), "config_parse"),
        (ModuleNotFoundError("/private/path"), "import_error"),
        (OSError("/private/path"), "io_error"),
        (TypeError("/private/path"), "type_error"),
        (RuntimeError("/private/path"), "runtime_error"),
        (MemoryError("/private/path"), "memory_error"),
        (KeyError("/private/path"), "key_error"),
        (AttributeError("/private/path"), "attribute_error"),
        (AssertionError("/private/path"), "assertion_error"),
        (ValueError("/private/path"), "value_error"),
        (Exception("/private/path"), "unknown"),
    ],
)
def test_serve_failure_subtype_uses_only_exception_types(failure, expected):
    assert model_events.serve_failure_subtype(failure) == expected
    assert (
        expected in registry.load_registry()["enums"]["serve_failure_subtype"]["values"]
    )


def test_serve_failure_subtype_prefers_specific_cause_and_terminates_on_cycle():
    outer = RuntimeError("private outer")
    inner = ImportError("private inner")
    outer.__cause__ = inner
    inner.__cause__ = outer
    assert model_events.serve_failure_subtype(outer) == "import_error"


def test_serve_failure_subtype_ignores_implicit_context():
    outer = RuntimeError("private outer")
    outer.__context__ = ImportError("private inner")
    assert model_events.serve_failure_subtype(outer) == "runtime_error"


def test_serve_failure_subtype_tolerates_hostile_cause(monkeypatch):
    class HostileCauseError(RuntimeError):
        def __getattribute__(self, name):
            if name == "__cause__":
                raise ValueError("private failure")
            return super().__getattribute__(name)

    failure = HostileCauseError("private failure")
    assert model_events.serve_failure_subtype(failure) == "runtime_error"
    calls = []
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))
    model_events.emit_model_serve_failed(failure)
    assert calls == [{"error_class": "other", "failure_subtype": "runtime_error"}]


def test_serve_failure_subtype_schema_is_closed_and_conditional():
    values = registry.load_registry()["enums"]["serve_failure_subtype"]["values"]
    assert len(values) == 31
    assert {"weights_load", "draft_attach"} <= set(values)
    assert registry.validate(
        "model_serve_failed", {"error_class": "other", "failure_subtype": "unknown"}
    ) == {"error_class": "other", "failure_subtype": "unknown"}
    assert (
        registry.validate(
            "model_serve_failed",
            {"error_class": "other", "failure_subtype": "/private/path"},
        )
        is None
    )
    assert (
        registry.validate(
            "model_serve_failed",
            {"error_class": "invalid_config", "failure_subtype": "unknown"},
        )
        is None
    )


def test_model_served_submission_failure_is_contained(monkeypatch):
    monkeypatch.setattr(
        model_events,
        "_submit_model_served",
        lambda _callback: (_ for _ in ()).throw(RuntimeError("submit failed")),
    )
    assert model_events.emit_model_served(None, "sdxl-base", False) is False


def test_pull_error_classes_are_type_based():
    from huggingface_hub.errors import HfHubHTTPError
    from huggingface_hub.utils import (
        GatedRepoError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
    )

    response = httpx.Response(
        404, request=httpx.Request("GET", "https://huggingface.co/org/model")
    )
    server_error = httpx.Response(
        503, request=httpx.Request("GET", "https://huggingface.co/org/model")
    )
    assert (
        model_events.pull_error_class(RepositoryNotFoundError("x", response=response))
        == "not_found"
    )
    assert (
        model_events.pull_error_class(GatedRepoError("x", response=response)) == "gated"
    )
    assert model_events.pull_error_class(OSError(errno.ENOSPC, "x")) == "disk_full"
    assert model_events.pull_error_class(urllib.error.URLError("x")) == "network"
    assert model_events.pull_error_class(TimeoutError()) == "network"
    assert (
        model_events.pull_error_class(HfHubHTTPError("x", response=server_error))
        == "other"
    )
    for exc in (
        LocalEntryNotFoundError("no cached snapshot"),
        requests.ConnectionError("private detail"),
        requests.ConnectTimeout("private detail"),
        requests.ReadTimeout("private detail"),
        httpx.ConnectError("private detail"),
    ):
        assert model_events.pull_error_class(exc) == "network"
    wrapped = RuntimeError("outer private detail")
    wrapped.__cause__ = requests.ConnectionError("inner private detail")
    assert model_events.pull_error_class(wrapped) == "network"
    contextual = RuntimeError("outer private detail")
    contextual.__context__ = requests.ReadTimeout("inner private detail")
    assert model_events.pull_error_class(contextual) == "other"
    assert model_events.pull_error_class(contextual, follow_context=True) == "network"
    cyclic = RuntimeError("cycle")
    cyclic.__cause__ = cyclic
    assert model_events.pull_error_class(cyclic) == "other"
    assert model_events.pull_error_class(ValueError("x")) == "other"


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [(401, "gated"), (404, "not_found"), (500, "other")],
)
def test_pull_error_class_classifies_urllib_http_errors(status_code, expected):
    failure = urllib.error.HTTPError(
        "https://huggingface.co/org/model", status_code, "private", {}, None
    )

    assert model_events.pull_error_class(failure) == expected


def test_pull_error_class_treats_httpx_read_error_as_network():
    assert model_events.pull_error_class(httpx.ReadError("private detail")) == "network"


def test_pull_error_class_chain_regression():
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

    response = httpx.Response(
        404, request=httpx.Request("GET", "https://huggingface.co/org/model")
    )
    outer = RuntimeError("loader wrapper")
    outer.__context__ = RepositoryNotFoundError("context", response=response)
    middle = RuntimeError("explicit wrapper")
    outer.__cause__ = middle
    middle.__cause__ = GatedRepoError("cause", response=response)

    # Only the explicit cause chain participates; the stale context is ignored.
    assert model_events.pull_error_class(outer) == "gated"


def test_pull_error_event_never_sends_exception_text(monkeypatch):
    calls = []
    monkeypatch.setattr(
        track_module,
        "track",
        lambda event, props: calls.append((event, props)),
    )
    model_events.emit_model_pull_failed(
        requests.ConnectionError("token=secret-hostname"), model_ref="tmax-9b"
    )
    assert calls[0][1]["error_class"] == "network"
    assert "secret" not in json.dumps(calls)


def test_model_type_uses_only_profile_modality(monkeypatch):
    profiles = iter(
        (
            SimpleNamespace(modality="text", supports_image_input=False),
            SimpleNamespace(modality="text", supports_image_input=True),
            SimpleNamespace(modality="image-gen", supports_image_input=False),
            SimpleNamespace(modality="rogue", supports_image_input=False),
            None,
        )
    )
    monkeypatch.setattr(
        "rapid_mlx.model_aliases.resolve_profile", lambda _name: next(profiles)
    )
    assert model_events.model_type("a") == "llm"
    assert model_events.model_type("b") == "vlm"
    assert model_events.model_type("c") == "image-gen"
    assert model_events.model_type("d") == "other"
    assert model_events.model_type("e") == "other"
    assert model_events.model_type(None) == "other"


@pytest.mark.parametrize(
    ("model", "expected"),
    [("kokoro", "audio"), ("cogvideox-fun-5b-q4", "video-gen")],
)
def test_model_type_reaches_registered_non_text_modalities(model, expected):
    assert model_events.model_type(model) == expected


def test_model_served_preserves_image_alias_modality(monkeypatch):
    calls = []
    monkeypatch.setattr(store, "note_model_served", lambda _model: 1)
    monkeypatch.setattr(
        track_module,
        "track",
        lambda event, props, **kwargs: calls.append((event, props, kwargs)),
    )

    model_events.emit_model_served(object(), "sdxl-base", False)

    assert calls[0][0] == "model_served"
    assert calls[0][1]["model_type"] == "image-gen"


def test_model_pulled_registry_requires_infallible_model_type():
    registry = json.loads(
        (Path(rapid_mlx.__file__).parent / "telemetry" / "events.json").read_text()
    )
    props = registry["events"]["model_pulled"]["props"]
    assert props["model_type"]["required"] is True
    assert props["size_bucket"]["required"] is False


def test_model_type_fails_closed_on_bad_profile(monkeypatch):
    monkeypatch.setattr(
        "rapid_mlx.model_aliases.resolve_profile",
        lambda _name: (_ for _ in ()).throw(ValueError("bad registry")),
    )
    assert model_events.model_type("catalog-entry") == "other"


def _serve_exception(error_class):
    typed = {
        "invalid_config": InvalidModelConfig,
        "tokenizer_load_failed": TokenizerLoadFailed,
        "incompatible_weights": IncompatibleWeights,
        "quantization_mismatch": QuantizationMismatch,
    }
    if error_class in typed:
        return typed[error_class]("typed loader failure")
    if error_class == "insufficient_memory":
        return MemoryError()
    if error_class == "download_failed":
        return FileNotFoundError("model-00001-of-00002.safetensors")
    if error_class == "unsupported_architecture":
        return ValueError("Model type future_arch not supported.")
    if error_class == "corrupt_weights":
        return RuntimeError("size mismatch for shard")
    return RuntimeError("unclassified")


def _chain_serve_exception(inner, shape):
    if shape == "bare":
        return inner
    if shape == "cause":
        outer = RuntimeError("loader wrapper")
        outer.__cause__ = inner
        return outer
    outer = RuntimeError("loader wrapper")
    middle = RuntimeError("second loader wrapper")
    outer.__cause__ = middle
    middle.__cause__ = inner
    return outer


@pytest.mark.parametrize(
    "error_class",
    [
        "insufficient_memory",
        "download_failed",
        "unsupported_architecture",
        "corrupt_weights",
        "invalid_config",
        "tokenizer_load_failed",
        "incompatible_weights",
        "quantization_mismatch",
        "other",
    ],
)
@pytest.mark.parametrize("shape", ["bare", "cause", "two_levels_deep"])
def test_serve_error_classes_across_exception_chain(error_class, shape):
    exc = _chain_serve_exception(_serve_exception(error_class), shape)

    assert model_events.serve_error_class(exc) == error_class


def test_serve_error_class_ignores_implicit_context():
    try:
        raise FileNotFoundError("optional tokenizer probe")
    except FileNotFoundError:
        try:
            raise ValueError("malformed tokenizer config")
        except ValueError as terminal:
            exc = terminal

    assert exc.__suppress_context__ is False
    assert model_events.serve_error_class(exc) == "other"


@pytest.mark.parametrize(
    "error_class",
    [
        "insufficient_memory",
        "download_failed",
        "unsupported_architecture",
        "corrupt_weights",
        "invalid_config",
        "tokenizer_load_failed",
        "incompatible_weights",
        "quantization_mismatch",
        "other",
    ],
)
def test_serve_error_class_terminates_on_cycles(error_class):
    outer = RuntimeError("loader wrapper")
    inner = _serve_exception(error_class)
    outer.__cause__ = inner
    inner.__cause__ = outer

    assert model_events.serve_error_class(outer) == error_class


@pytest.mark.parametrize(
    ("outer_class", "inner_class", "expected"),
    [
        ("insufficient_memory", "corrupt_weights", "insufficient_memory"),
        ("download_failed", "insufficient_memory", "download_failed"),
        ("unsupported_architecture", "download_failed", "download_failed"),
        ("corrupt_weights", "unsupported_architecture", "corrupt_weights"),
    ],
)
def test_serve_error_class_typed_precedence_then_outermost(
    outer_class, inner_class, expected
):
    outer = _serve_exception(outer_class)
    middle = RuntimeError("second loader wrapper")
    outer.__cause__ = middle
    middle.__cause__ = _serve_exception(inner_class)

    assert model_events.serve_error_class(outer) == expected


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), SystemExit(), GeneratorExit()])
def test_serve_error_class_base_exceptions_are_other(exc):
    assert model_events.serve_error_class(exc) == "other"


def test_serve_error_class_handles_hostile_exception_text():
    class HostileError(Exception):
        def __str__(self):
            raise KeyboardInterrupt

    assert model_events.serve_error_class(HostileError()) == "other"


def test_serve_error_class_stops_at_chain_bound():
    outer = RuntimeError("loader wrapper 0")
    current = outer
    for index in range(40):
        cause = RuntimeError(f"loader wrapper {index + 1}")
        current.__cause__ = cause
        current = cause
    current.__cause__ = MemoryError()

    assert model_events.serve_error_class(outer) == "other"


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (
            ModuleNotFoundError(
                "No module named 'mlx_lm.models.future_arch'",
                name="mlx_lm.models.future_arch",
            ),
            "unsupported_architecture",
        ),
        (
            ModuleNotFoundError("No module named 'mlx_lm.models.future_arch'"),
            "unsupported_architecture",
        ),
        (ModuleNotFoundError("No module named 'optional_accelerator'"), "other"),
        (RuntimeError("corrupt safetensor header"), "corrupt_weights"),
    ],
)
def test_serve_error_class_preserves_existing_variants(exc, expected):
    assert model_events.serve_error_class(exc) == expected


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (
            ValueError(
                "The checkpoint you are trying to load has model type `future_arch` "
                "but Transformers does not recognize this architecture."
            ),
            "unsupported_architecture",
        ),
        (
            RuntimeError("scoped_pymalloc(): could not allocate 4096 bytes of memory!"),
            "insufficient_memory",
        ),
    ],
)
def test_serve_error_class_recognizes_engine_start_wording(exc, expected):
    assert model_events.serve_error_class(exc) == expected


@pytest.mark.parametrize("shape", ["bare", "cause", "two_levels_deep"])
def test_missing_file_inside_existing_repo_is_download_failed(shape):
    from huggingface_hub.errors import EntryNotFoundError

    inner = EntryNotFoundError("model.safetensors missing from owner/repo")
    if shape == "bare":
        exc = inner
    else:
        exc = RuntimeError("loader wrapper")
        if shape == "two_levels_deep":
            middle = RuntimeError("second loader wrapper")
            middle.__cause__ = inner
            inner = middle
        exc.__cause__ = inner

    assert model_events.serve_error_class(exc, model_ref="owner/repo") == (
        "download_failed"
    )


def test_local_entry_not_found_keeps_the_local_path_decision(tmp_path):
    """LocalEntryNotFoundError is both an EntryNotFoundError and a
    FileNotFoundError: a local ref must stay local_path_missing (origin/main),
    while a Hub ref stays download_failed."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    exc = LocalEntryNotFoundError("config.json missing")
    assert (
        model_events.serve_error_class(exc, model_ref=str(tmp_path / "my-model"))
        == "local_path_missing"
    )
    assert model_events.serve_error_class(exc, model_ref="owner/repo") == (
        "download_failed"
    )


@pytest.mark.parametrize("shape", ["bare", "cause"])
def test_malformed_model_reference_gets_its_own_class(shape):
    from huggingface_hub.errors import HFValidationError

    inner = HFValidationError(
        "Repo id must be in the form 'repo_name' or 'namespace/repo_name':"
        " 'qwen3.5--4bit'."
    )
    if shape == "bare":
        exc = inner
    else:
        exc = RuntimeError("loader wrapper")
        exc.__cause__ = inner

    assert model_events.serve_error_class(exc, model_ref="qwen3.5--4bit") == (
        "invalid_model_ref"
    )


@pytest.mark.parametrize(
    "backend_error",
    [
        "rapid_mlx.video.engine:VideoBackendUnavailableError",
        "rapid_mlx.video.wan:WanBackendError",
        "rapid_mlx.video.ltx25:LTX25BackendError",
    ],
)
@pytest.mark.parametrize("shape", ["bare", "cause"])
def test_typed_lane_backend_failures_are_not_other(backend_error, shape):
    module_name, class_name = backend_error.split(":")
    error_class = getattr(importlib.import_module(module_name), class_name)
    inner = error_class("the lane backend refused to prepare this checkpoint")
    if shape == "bare":
        exc = inner
    else:
        exc = RuntimeError("loader wrapper")
        exc.__cause__ = inner

    assert model_events.serve_error_class(exc, model_ref="wan2.2-ti2v-5b-q8") == (
        "backend_load_failed"
    )


def test_draft_gate_refusal_is_unsupported_architecture():
    from rapid_mlx.model_aliases import DraftModelNotServableError

    failure = DraftModelNotServableError(
        "'qwen3.6-35b-mtp-4bit' is a speculative-decoding draft checkpoint"
    )
    assert model_events.serve_error_class(failure) == "unsupported_architecture"


def test_typed_quantization_beats_memory_wording():
    typed = QuantizationMismatch(
        "[quantized_matmul] out of memory while checking uint32 weights"
    )
    outer = RuntimeError("scoped_pymalloc(): could not allocate 4096 bytes")
    outer.__cause__ = typed

    assert model_events.serve_error_class(outer) == "quantization_mismatch"


@pytest.mark.parametrize(
    "failure_type", [InvalidModelConfig, IncompatibleWeights, QuantizationMismatch]
)
def test_value_error_load_failures_remain_value_error_compatible(failure_type):
    failure = failure_type("load failed")

    with pytest.raises(ValueError) as raised:
        raise failure

    assert raised.value is failure


def test_could_not_allocate_is_not_a_generic_oom_marker():
    exc = RuntimeError("plugin could not allocate tokenizer ID 7")

    assert model_events.serve_error_class(exc) == "other"


def test_typed_download_failure_beats_memory_wording():
    outer = RuntimeError("scoped_pymalloc(): could not allocate 4096 bytes")
    outer.__cause__ = FileNotFoundError("missing shard")

    assert model_events.serve_error_class(outer) == "download_failed"


def test_typed_hub_failure_beats_memory_wording():
    from huggingface_hub.errors import HfHubHTTPError

    response = httpx.Response(
        503, request=httpx.Request("GET", "https://huggingface.co/org/model")
    )
    outer = RuntimeError("scoped_pymalloc(): could not allocate 4096 bytes")
    outer.__cause__ = HfHubHTTPError("unavailable", response=response)

    assert model_events.serve_error_class(outer) == "download_failed"


def test_invalid_config_boundary_is_classified(tmp_path, monkeypatch):
    from rapid_mlx.utils import tokenizer

    model_dir = tmp_path / "bad-config"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":', encoding="utf-8")
    monkeypatch.setattr(tokenizer, "_resolve_subfolder_checkpoint", lambda value: value)
    monkeypatch.setattr(tokenizer, "_local_snapshot_if_cached", lambda value: value)
    monkeypatch.setattr(tokenizer, "_resolve_model_path", lambda _value: None)

    with pytest.raises(InvalidModelConfig) as raised:
        tokenizer.load_model_with_fallback(str(model_dir))

    assert isinstance(raised.value.__cause__, json.JSONDecodeError)
    assert model_events.serve_error_class(raised.value) == "invalid_config"


def test_config_boundary_handles_non_model_paths_and_invalid_shapes(tmp_path):
    assert validate_model_config_file(tmp_path / "remote-repo-id") is None
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert validate_model_config_file(empty_dir) is None

    config_path = empty_dir / "config.json"
    config_path.write_text("[]", encoding="utf-8")
    with pytest.raises(InvalidModelConfig, match="top-level value"):
        validate_model_config_file(empty_dir)

    config_path.write_text(json.dumps({"model_type": ""}), encoding="utf-8")
    with pytest.raises(InvalidModelConfig, match="non-empty string"):
        validate_model_config_file(empty_dir)

    config_path.write_text(json.dumps({"model_file": ""}), encoding="utf-8")
    with pytest.raises(InvalidModelConfig, match="model_file must be"):
        validate_model_config_file(empty_dir)


def test_config_boundary_preserves_existing_typed_failure(tmp_path, monkeypatch):
    model_dir = tmp_path / "typed-config"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    failure = InvalidModelConfig("already classified")
    monkeypatch.setattr(json, "load", lambda _file: (_ for _ in ()).throw(failure))

    with pytest.raises(InvalidModelConfig) as raised:
        validate_model_config_file(model_dir)

    assert raised.value is failure


def test_tokenizer_load_boundary_is_classified():
    def load_invalid_tokenizer():
        raise ValueError("tokenizer.json has an invalid model section")

    with pytest.raises(TokenizerLoadFailed) as raised:
        load_tokenizer_checked(load_invalid_tokenizer)

    assert isinstance(raised.value.__cause__, ValueError)
    assert model_events.serve_error_class(raised.value) == "tokenizer_load_failed"


def test_tokenizer_wrapper_classifies_local_file_failure():
    missing = FileNotFoundError("tokenizer.json")

    def load_missing_tokenizer():
        raise missing

    with pytest.raises(TokenizerLoadFailed) as raised:
        load_tokenizer_checked(load_missing_tokenizer)

    assert raised.value.__cause__ is missing
    assert model_events.serve_error_class(raised.value) == "tokenizer_load_failed"


@pytest.mark.parametrize(
    "failure",
    [
        ModuleNotFoundError("missing runtime"),
        OptionalRuntimeMissing(
            extra="audio",
            install_hint="pip install rapid-mlx[audio]",
            detail="audio runtime is missing",
            status="absent",
        ),
    ],
)
def test_tokenizer_wrapper_preserves_runtime_availability_failures(failure):
    def fail():
        raise failure

    with pytest.raises(type(failure)) as raised:
        load_tokenizer_checked(fail)

    assert raised.value is failure


def test_tokenizer_wrapper_preserves_remote_hub_failure():
    from huggingface_hub.utils import RepositoryNotFoundError

    response = httpx.Response(
        404, request=httpx.Request("GET", "https://huggingface.co/org/missing")
    )
    failure = RepositoryNotFoundError("missing", response=response)

    with pytest.raises(RepositoryNotFoundError) as raised:
        load_tokenizer_checked(lambda: (_ for _ in ()).throw(failure))

    assert raised.value is failure


@pytest.mark.parametrize(
    "boundary,failure",
    [
        (typed_weight_boundary, IncompatibleWeights("already typed")),
        (typed_quantization_boundary, QuantizationMismatch("already typed")),
    ],
)
def test_typed_model_boundaries_preserve_existing_failure(boundary, failure):
    with pytest.raises(type(failure)) as raised, boundary():
        raise failure

    assert raised.value is failure


@pytest.mark.parametrize(
    "boundary", [typed_weight_boundary, typed_quantization_boundary]
)
def test_model_boundaries_do_not_swallow_optional_runtime(boundary):
    failure = OptionalRuntimeMissing(
        extra="vision",
        install_hint="pip install 'rapid-mlx[vision]'",
        detail="mlx-vlm unavailable",
        status="absent",
    )

    with pytest.raises(OptionalRuntimeMissing) as raised, boundary():
        raise failure

    assert raised.value is failure


def test_weight_load_boundary_is_classified():
    class ShapeCheckingModel:
        def load_weights(self, weights, *, strict):
            assert strict is True
            shape = dict(weights)["model.embed_tokens.weight"]["shape"]
            if shape != (32, 16):
                raise ValueError(f"expected shape (32, 16), got {shape}")

    bad_weights = {"model.embed_tokens.weight": {"shape": (31, 16)}}
    model = ShapeCheckingModel()

    with pytest.raises(IncompatibleWeights) as raised:
        load_weights_checked(model, bad_weights, strict=True)

    assert isinstance(raised.value.__cause__, ValueError)
    assert model_events.serve_error_class(raised.value) == "incompatible_weights"
    load_weights_checked(
        model,
        {"model.embed_tokens.weight": {"shape": (32, 16)}},
        strict=True,
    )


def test_quantization_boundary_is_classified():
    def apply_quantization(config):
        if (config["bits"], config["group_size"], config["dtype"]) != (
            4,
            64,
            "uint32",
        ):
            raise ValueError("quantized weight metadata does not match the model")

    with pytest.raises(QuantizationMismatch) as raised:
        quantize_checked(
            apply_quantization,
            {"bits": 8, "group_size": 128, "dtype": "bfloat16"},
        )

    assert isinstance(raised.value.__cause__, ValueError)
    assert model_events.serve_error_class(raised.value) == "quantization_mismatch"
    assert (
        quantize_checked(
            lambda config: config["bits"],
            {"bits": 4, "group_size": 64, "dtype": "uint32"},
        )
        == 4
    )


def _fp8_config(tmp_path):
    model_path = tmp_path / "fp8"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        '{"model_type":"synthetic","quantization_config":'
        '{"quant_method":"fp8","fmt":"e4m3","scale_fmt":"ue8m0",'
        '"weight_block_size":[128,128]}}',
        encoding="utf-8",
    )
    return model_path


def _install_fp8_skeleton(monkeypatch, fp8_repack, model):
    class ModelArgs:
        @classmethod
        def from_dict(cls, _config):
            return cls()

    monkeypatch.setattr(
        fp8_repack.importlib,
        "import_module",
        lambda _name: SimpleNamespace(Model=model, ModelArgs=ModelArgs),
    )
    monkeypatch.setattr(fp8_repack, "_open_shards", lambda _path: ({}, {}))


def test_fp8_direct_quantize_valueerror_is_typed(tmp_path, monkeypatch):
    pytest.importorskip("mlx.core")
    from rapid_mlx import fp8_repack

    model_path = _fp8_config(tmp_path)

    class Model:
        def __init__(self, _args):
            pass

    _install_fp8_skeleton(monkeypatch, fp8_repack, Model)

    def fail_quantize(*_args, **_kwargs):
        raise ValueError("Invalid quantization mode 'mxfp8'")

    monkeypatch.setattr(fp8_repack.nn, "quantize", fail_quantize)

    with pytest.raises(QuantizationMismatch):
        fp8_repack.load_fp8_model_online(model_path)


def test_fp8_direct_load_weights_valueerror_is_typed(tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from rapid_mlx import fp8_repack

    model_path = _fp8_config(tmp_path)

    class Model(nn.Module):
        def __init__(self, _args):
            super().__init__()
            self.weight = mx.zeros((8, 8))

    _install_fp8_skeleton(monkeypatch, fp8_repack, Model)
    monkeypatch.setattr(fp8_repack.nn, "quantize", lambda *_args, **_kwargs: None)

    with pytest.raises(IncompatibleWeights):
        fp8_repack.load_fp8_model_online(model_path)


def test_fp8_lm_head_quantize_valueerror_is_typed(tmp_path, monkeypatch):
    nn = pytest.importorskip("mlx.nn")
    from rapid_mlx import fp8_repack

    model_path = _fp8_config(tmp_path)

    class Model:
        def __init__(self, _args):
            self.lm_head = nn.Linear(8, 8)

        def load_weights(self, _weights, *, strict):
            assert strict is True

        def parameters(self):
            return []

        def eval(self):
            return self

    _install_fp8_skeleton(monkeypatch, fp8_repack, Model)
    calls = 0

    def quantize(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("lm_head affine quantization is incompatible")

    monkeypatch.setattr(fp8_repack.nn, "quantize", quantize)
    monkeypatch.setenv("RAPID_MLX_FP8_LM_HEAD_AFFINE8", "1")

    with pytest.raises(QuantizationMismatch):
        fp8_repack.load_fp8_model_online(model_path)


def test_qwen4_ple_direct_load_model_valueerror_is_typed(tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from mlx_lm import utils as mlx_lm_utils

    from rapid_mlx.models import qwen4_ple_nvme

    model_path = tmp_path / "model"
    sidecar_path = tmp_path / "sidecar"
    model_path.mkdir()
    sidecar_path.mkdir()
    monkeypatch.setattr(qwen4_ple_nvme, "validate_artifact", lambda *_args: None)

    @contextmanager
    def bound(_path):
        yield

    monkeypatch.setattr(qwen4_ple_nvme, "_bound_load_source", bound)

    def fail_load_model(*_args, **_kwargs):
        class BrokenModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = mx.zeros((8, 8))

        BrokenModel().load_weights([], strict=True)

    monkeypatch.setattr(mlx_lm_utils, "load_model", fail_load_model)

    with pytest.raises(IncompatibleWeights):
        qwen4_ple_nvme.load_file_backed_qwen4(model_path, sidecar_path)


def test_prism_direct_load_weights_valueerror_is_typed(tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from mlx_vlm import utils as mlx_vlm_utils
    from mlx_vlm.models import qwen3_5

    from rapid_mlx.models import prism_hadamard_qwen35 as prism

    class ModelConfig:
        @classmethod
        def from_dict(cls, _config):
            return cls()

    class Model(nn.Module):
        def __init__(self, _config):
            super().__init__()
            self.language_model = object()
            self.weight = mx.zeros((8, 8))

    monkeypatch.setattr(qwen3_5, "Model", Model)
    monkeypatch.setattr(qwen3_5, "ModelConfig", ModelConfig)
    monkeypatch.setattr(mlx_vlm_utils, "get_model_path", lambda _path: tmp_path)
    monkeypatch.setattr(prism, "_install_packed", lambda *_args: None)
    monkeypatch.setattr(prism.mx, "load", lambda _path: {})
    config = {
        "schema_version": 2,
        "model_type": "prism_hadamard_qwen35",
        "base_model_type": "qwen3_5",
        "tensor_namespace": "mlx-vlm-qwen3_5",
        "gdn_activation_layout": "grouped",
        "components": {"text": True, "vision": True, "mtp": False},
        "quantization": {"bits": 2, "group_size": 128, "mode": "affine"},
    }

    with pytest.raises(IncompatibleWeights):
        prism.load(tmp_path, config)


def test_direct_per_model_loaders_do_not_bypass_typed_boundaries():
    package_root = Path(__file__).parents[1] / "rapid_mlx"
    boundary_helper_module = "model_load_errors.py"
    offenders = []

    class LoadBoundaryVisitor(ast.NodeVisitor):
        def __init__(self, relative_path):
            self.relative_path = relative_path
            self.functions = []
            self.boundary_depth = 0

        def visit_FunctionDef(self, node):
            self.functions.append(node.name)
            self.generic_visit(node)
            self.functions.pop()

        def visit_AsyncFunctionDef(self, node):  # noqa: N802 - ast API
            self.visit_FunctionDef(node)

        def visit_With(self, node):
            guarded = any(
                isinstance(item.context_expr, ast.Call)
                and (
                    (
                        isinstance(item.context_expr.func, ast.Name)
                        and item.context_expr.func.id == "typed_mlx_load_boundaries"
                    )
                    or (
                        isinstance(item.context_expr.func, ast.Attribute)
                        and item.context_expr.func.attr == "typed_mlx_load_boundaries"
                    )
                )
                for item in node.items
            )
            self.boundary_depth += int(guarded)
            self.generic_visit(node)
            self.boundary_depth -= int(guarded)

        def visit_AsyncWith(self, node):  # noqa: N802 - ast API
            self.visit_With(node)

        def visit_Call(self, node):
            kind = None
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "load_weights"
            ):
                kind = "load_weights"
            elif (isinstance(node.func, ast.Name) and node.func.id == "quantize") or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "quantize"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "nn"
            ):
                kind = "quantize"
            elif (isinstance(node.func, ast.Name) and node.func.id == "load_model") or (
                isinstance(node.func, ast.Attribute) and node.func.attr == "load_model"
            ):
                kind = "load_model"

            if kind and self.functions and not self.boundary_depth:
                offenders.append(f"{self.relative_path}:{node.lineno} ({kind})")
            self.generic_visit(node)

    for source_path in package_root.rglob("*.py"):
        relative_path = source_path.relative_to(package_root).as_posix()
        model_relative_path = relative_path.removeprefix("models/")
        is_direct_loader_module = relative_path == "fp8_repack.py" or (
            relative_path.startswith("models/")
            and (
                "/" not in model_relative_path
                or model_relative_path.endswith("/load.py")
            )
        )
        if relative_path == boundary_helper_module or not is_direct_loader_module:
            continue
        tree = ast.parse(
            source_path.read_text(encoding="utf-8"), filename=relative_path
        )
        LoadBoundaryVisitor(relative_path).visit(tree)

    assert not offenders, (
        "direct per-model loaders must use the shared typed MLX load boundary: "
        + ", ".join(offenders)
    )


def test_generic_model_loader_types_quantization_boundary(tmp_path, monkeypatch):
    model_dir = tmp_path / "bad-quantization"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "synthetic"}), encoding="utf-8"
    )

    nn = ModuleType("mlx.nn")

    class Module:
        def load_weights(self, *_args, **_kwargs):
            return None

    def quantize():
        raise ValueError("group_size does not divide the weight shape")

    nn.Module = Module
    nn.quantize = quantize
    mlx = ModuleType("mlx")
    mlx.nn = nn
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.nn", nn)

    def loader(_model_path):
        nn.quantize()

    with pytest.raises(QuantizationMismatch) as raised:
        load_model_checked(loader, model_dir)

    assert model_events.serve_error_class(raised.value) == "quantization_mismatch"


def test_generic_model_loader_preserves_unclassified_value_error(tmp_path):
    model_dir = tmp_path / "unsupported-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "future_arch"}), encoding="utf-8"
    )

    def loader(_model_path):
        raise ValueError("Model type future_arch not supported.")

    with pytest.raises(ValueError, match="not supported") as raised:
        load_model_checked(loader, model_dir)

    assert model_events.serve_error_class(raised.value) == "unsupported_architecture"


def test_traceback_name_does_not_relabel_unrelated_runtime(tmp_path):
    model_dir = tmp_path / "remote-model-hook"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "synthetic"}), encoding="utf-8"
    )

    def loader(_model_path):
        def load_weights():
            raise RuntimeError("remote model hook crashed")

        load_weights()

    with pytest.raises(RuntimeError) as raised:
        load_model_checked(loader, model_dir)

    assert type(raised.value) is RuntimeError


def test_generic_eager_loader_separates_tokenizer_boundary(tmp_path, monkeypatch):
    model_dir = tmp_path / "generic-loader"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "synthetic"}), encoding="utf-8"
    )
    model = object()
    tokenizer = object()
    utils = ModuleType("mlx_lm.utils")
    utils._download = lambda _name: (_ for _ in ()).throw(
        AssertionError("local checkpoints must not be sent to the Hub downloader")
    )
    utils.load_model = lambda _path, **_kwargs: (model, {"eos_token_id": [1, 2]})

    def load_tokenizer(_path, _config, *, eos_token_ids):
        assert eos_token_ids == [1, 2]
        return tokenizer

    utils.load_tokenizer = load_tokenizer
    mlx_lm = ModuleType("mlx_lm")
    mlx_lm.utils = utils
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", utils)

    assert load_mlx_lm_checked(str(model_dir), {"legacy": False}) == (
        model,
        tokenizer,
    )


def test_generic_eager_loader_normalizes_missing_tokenizer_config(
    tmp_path, monkeypatch
):
    model_dir = tmp_path / "generic-loader"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "synthetic"}), encoding="utf-8"
    )
    model = object()
    tokenizer = object()
    utils = ModuleType("mlx_lm.utils")
    utils._download = lambda _name: model_dir
    utils.load_model = lambda _path, **_kwargs: (model, {})

    def load_tokenizer(_path, config, *, eos_token_ids):
        assert config == {"trust_remote_code": False}
        assert eos_token_ids is None
        return tokenizer

    utils.load_tokenizer = load_tokenizer
    mlx_lm = ModuleType("mlx_lm")
    mlx_lm.utils = utils
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", utils)

    assert load_mlx_lm_checked(str(model_dir)) == (model, tokenizer)


def _prepare_generic_tokenizer_dispatch(monkeypatch):
    from rapid_mlx.utils import tokenizer

    mlx_lm = ModuleType("mlx_lm")
    mlx_lm.load = lambda *_args, **_kwargs: None
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    gemma = ModuleType("rapid_mlx.models.gemma4_text")
    gemma.gemma4_load_plan = lambda _name: (None, False)
    monkeypatch.setitem(sys.modules, "rapid_mlx.models.gemma4_text", gemma)
    monkeypatch.setattr(tokenizer, "_register_vendored_archs", lambda: None)
    monkeypatch.setattr(tokenizer, "_needs_tokenizer_fallback", lambda _name: False)
    monkeypatch.setattr(tokenizer, "_is_vendored_arch_model", lambda _name: False)
    monkeypatch.setattr(
        tokenizer, "_neutralize_unbundled_template_types", lambda _name, cfg: cfg
    )
    return tokenizer


def test_generic_tokenizer_dispatch_uses_typed_eager_loader(monkeypatch):
    tokenizer = _prepare_generic_tokenizer_dispatch(monkeypatch)
    model = object()
    loaded_tokenizer = SimpleNamespace(chat_template="template")
    monkeypatch.setattr(
        tokenizer,
        "load_mlx_lm_checked",
        lambda *_args, **_kwargs: (model, loaded_tokenizer),
    )
    monkeypatch.setattr(tokenizer, "_try_inject_mtp_post_load", lambda *_args: None)
    monkeypatch.setattr(
        tokenizer, "augment_eos_token_ids_from_generation_config", lambda *_args: None
    )
    monkeypatch.setattr(tokenizer, "repair_byte_level_decoder", lambda *_args: None)

    assert tokenizer._load_model_with_fallback_impl("org/model", {}) == (
        model,
        loaded_tokenizer,
    )


@pytest.mark.parametrize(
    ("failure", "fallback_name"),
    [
        (
            TokenizerLoadFailed("tokenizer failed"),
            "tokenizer",
        ),
        (
            IncompatibleWeights("weights failed"),
            "weights",
        ),
    ],
)
def test_generic_tokenizer_dispatch_preserves_existing_fallbacks(
    monkeypatch, failure, fallback_name
):
    tokenizer = _prepare_generic_tokenizer_dispatch(monkeypatch)
    cause = ValueError(
        "Tokenizer class is unavailable"
        if fallback_name == "tokenizer"
        else "Received 1 parameters not in model: \nvision_tower.proj.weight."
    )
    failure.__cause__ = cause

    def fail_load(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(tokenizer, "load_mlx_lm_checked", fail_load)
    monkeypatch.setattr(
        tokenizer,
        "_load_with_tokenizer_fallback",
        lambda *_args, **_kwargs: ("fallback-model", "fallback-tokenizer"),
    )
    monkeypatch.setattr(
        tokenizer,
        "_load_strict_false",
        lambda *_args, **_kwargs: ("loose-model", "loose-tokenizer"),
    )

    expected = (
        ("fallback-model", "fallback-tokenizer")
        if fallback_name == "tokenizer"
        else ("loose-model", "loose-tokenizer")
    )
    assert tokenizer._load_model_with_fallback_impl("org/model", {}) == expected


def test_strict_false_loader_uses_typed_boundaries(tmp_path, monkeypatch):
    from rapid_mlx.utils import tokenizer

    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "synthetic"}), encoding="utf-8"
    )
    model = object()
    loaded_tokenizer = object()
    utils = ModuleType("mlx_lm.utils")
    utils.load_model = lambda _path, **_kwargs: (model, {"eos_token_id": 7})
    utils.load_tokenizer = lambda *_args, **_kwargs: loaded_tokenizer
    mlx_lm = ModuleType("mlx_lm")
    mlx_lm.utils = utils
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", utils)
    monkeypatch.setattr(tokenizer, "_try_inject_mtp", lambda *_args: None)
    monkeypatch.setattr(tokenizer, "_apply_chat_template_sidecar", lambda *_args: None)
    monkeypatch.setattr(
        tokenizer, "augment_eos_token_ids_from_generation_config", lambda *_args: None
    )
    monkeypatch.setattr(tokenizer, "repair_byte_level_decoder", lambda *_args: None)

    assert tokenizer._load_strict_false(str(tmp_path), {}) == (
        model,
        loaded_tokenizer,
    )


@pytest.mark.parametrize("model_type", ["synthetic", "hy_v4_flash"])
def test_raw_tokenizer_fallback_uses_typed_boundaries(
    tmp_path, monkeypatch, model_type
):
    from rapid_mlx.utils import tokenizer

    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": model_type}), encoding="utf-8"
    )
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    model = object()
    loaded_tokenizer = SimpleNamespace(chat_template=None)
    utils = ModuleType("mlx_lm.utils")
    utils.load_model = Mock(return_value=(model, {}))
    mlx_lm = ModuleType("mlx_lm")
    mlx_lm.utils = utils
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", utils)
    fp8 = ModuleType("rapid_mlx.fp8_repack")
    fp8.is_fp8_block_checkpoint = Mock(return_value=False)
    fp8.load_fp8_model_online = Mock()
    monkeypatch.setitem(sys.modules, "rapid_mlx.fp8_repack", fp8)
    hy4 = ModuleType("rapid_mlx.models.hy_v4_flash_load")
    hy4.load = Mock(return_value=(model, {}))
    monkeypatch.setitem(sys.modules, "rapid_mlx.models.hy_v4_flash_load", hy4)
    tokenizers = ModuleType("tokenizers")
    tokenizers.Tokenizer = SimpleNamespace(from_file=lambda _path: object())
    monkeypatch.setitem(sys.modules, "tokenizers", tokenizers)
    transformers = ModuleType("transformers")
    tokenizer_kwargs = []

    def build_tokenizer(**kwargs):
        tokenizer_kwargs.append(kwargs)
        return loaded_tokenizer

    transformers.PreTrainedTokenizerFast = build_tokenizer
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(tokenizer, "_register_vendored_archs", lambda: None)
    monkeypatch.setattr(
        tokenizer,
        "_deepseek_v4_quantization_override",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(tokenizer, "_uses_rapid_owned_runtime", lambda _path: False)
    monkeypatch.setattr(tokenizer, "_apply_chat_template_sidecar", lambda *_args: False)
    monkeypatch.setattr(tokenizer, "_needs_tokenizer_fallback", lambda _name: False)
    monkeypatch.setattr(tokenizer, "repair_byte_level_decoder", lambda *_args: None)
    monkeypatch.setattr(
        tokenizer, "augment_eos_token_ids_from_generation_config", lambda *_args: None
    )

    assert tokenizer._load_with_tokenizer_fallback(str(tmp_path)) == (
        model,
        loaded_tokenizer,
    )
    if model_type == "hy_v4_flash":
        hy4.load.assert_called_once_with(tmp_path)
        utils.load_model.assert_not_called()
        fp8.is_fp8_block_checkpoint.assert_not_called()
    else:
        hy4.load.assert_not_called()
        utils.load_model.assert_called_once()
        fp8.is_fp8_block_checkpoint.assert_called_once_with(tmp_path)
    fp8.load_fp8_model_online.assert_not_called()

    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<bos>",
                "eos_token": {"content": "<eos>"},
                "unk_token": "<unknown>",
                "pad_token": "<padding>",
                "chat_template": "{{ messages }}",
            }
        ),
        encoding="utf-8",
    )
    assert tokenizer._load_with_tokenizer_fallback(str(tmp_path)) == (
        model,
        loaded_tokenizer,
    )
    assert tokenizer_kwargs[-1] == {
        "tokenizer_object": tokenizer_kwargs[-1]["tokenizer_object"],
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "unk_token": "<unknown>",
        "pad_token": "<padding>",
    }
    assert loaded_tokenizer.chat_template == "{{ messages }}"

    (tmp_path / "tokenizer_config.json").write_text("[]", encoding="utf-8")
    with pytest.raises(TokenizerLoadFailed, match="must contain an object"):
        tokenizer._load_with_tokenizer_fallback(str(tmp_path))

    (tmp_path / "tokenizer_config.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(TokenizerLoadFailed) as raised:
        tokenizer._load_with_tokenizer_fallback(str(tmp_path))
    assert isinstance(raised.value.__cause__, json.JSONDecodeError)


def test_serve_download_error_class():
    from huggingface_hub.errors import HfHubHTTPError

    response = httpx.Response(
        500, request=httpx.Request("GET", "https://huggingface.co/org/model")
    )
    assert (
        model_events.serve_error_class(HfHubHTTPError("x", response=response))
        == "download_failed"
    )


def test_pull_failed_includes_optional_size_bucket(monkeypatch):
    calls: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        track_module,
        "track",
        lambda event, props: calls.append((event, props)),
    )
    model_events.emit_model_pull_failed(TimeoutError(), size_bytes=1024**3)
    assert calls == [
        (
            "model_pull_failed",
            {"error_class": "network", "size_bucket": "1_2gb"},
        )
    ]


def test_model_pulled_omits_unknown_snapshot_size(monkeypatch):
    calls = []
    monkeypatch.setattr(
        track_module,
        "track",
        lambda event, props: calls.append((event, props)),
    )

    model_events.emit_model_pulled("tmax-9b", "hf", None)

    assert calls == [
        (
            "model_pulled",
            {
                "model": "tmax-9b",
                "model_type": "llm",
                "source": "hf",
            },
        )
    ]


def test_model_served_is_only_note_site_and_maps_zero_to_none(monkeypatch):
    calls: list[tuple[str, dict[str, object], int | None]] = []
    alias_or_path = "/Users/secret/acme-internal-ft"
    monkeypatch.setattr(model_id, "engine_telemetry_id", lambda _engine: "<local>")
    monkeypatch.setattr(
        model_events,
        "model_type",
        lambda name: "llm" if name == alias_or_path else "other",
    )
    noted_models = []

    def note_model_served(model):
        noted_models.append(model)
        return 0

    monkeypatch.setattr(store, "note_model_served", note_model_served)
    monkeypatch.setattr(
        track_module,
        "track",
        lambda event, props, *, nth_model_served=None: calls.append(
            (event, props, nth_model_served)
        ),
    )
    model_events.emit_model_served(object(), alias_or_path, True)
    assert noted_models == ["<local>"]
    assert calls == [
        (
            "model_served",
            {
                "model": "<local>",
                "model_type": "llm",
                "auto_selected": True,
                "quant": "unknown",
            },
            None,
        )
    ]


@pytest.mark.parametrize("official", [False, True])
def test_model_served_ineligible_process_never_creates_store(
    monkeypatch, tmp_path, official
):
    monkeypatch.setattr(
        track_module.build_gate,
        "official_build",
        (lambda: STAMP) if official else (lambda: None),
    )
    monkeypatch.setattr(consent_runtime, "upload_allowed", lambda: not official)

    model_events.emit_model_served(None, "tmax-9b", False)

    assert not store.db_path().exists()


def test_served_quant_prefers_resolved_hf_path(monkeypatch):
    calls = []
    monkeypatch.setattr(model_id, "engine_telemetry_id", lambda _engine: "tmax-9b")
    monkeypatch.setattr(store, "note_model_served", lambda _model: 1)
    monkeypatch.setattr(
        track_module,
        "track",
        lambda event, props, **kwargs: calls.append((event, props, kwargs)),
    )

    model_events.emit_model_served(object(), "tmax-9b", False)

    assert calls[0][1]["quant"] == "4bit"


def test_served_quant_falls_back_to_alias_when_profile_resolution_fails(monkeypatch):
    monkeypatch.setattr(
        "rapid_mlx.model_aliases.resolve_profile",
        lambda _name: (_ for _ in ()).throw(RuntimeError("catalog unavailable")),
    )
    assert model_events._quant_for_ref("qwen3.5-4b-4bit") == "4bit"


@pytest.mark.parametrize("auto_selected", [False, True])
def test_auto_selected_is_not_hardcoded_on_success(monkeypatch, auto_selected):
    calls = []
    monkeypatch.setattr(model_id, "engine_telemetry_id", lambda _engine: "<custom>")
    monkeypatch.setattr(store, "note_model_served", lambda _model: 1)
    monkeypatch.setattr(
        track_module,
        "track",
        lambda _event, props, **_kwargs: calls.append(props),
    )
    model_events.emit_model_served(object(), "unknown", auto_selected)
    assert calls[0]["auto_selected"] is auto_selected


@pytest.mark.parametrize("auto_selected", [False, True])
def test_auto_selected_is_not_hardcoded_on_failure(monkeypatch, auto_selected):
    calls = []
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))
    model_events.emit_model_serve_failed(
        RuntimeError("load"), alias_or_path="unknown", auto_selected=auto_selected
    )
    assert calls[0]["auto_selected"] is auto_selected
    model_events._reset_for_tests()


def test_failure_uses_only_privacy_reduced_model_on_wire(monkeypatch, tmp_path):
    hostile = str(tmp_path / "alice-secret" / "weights")
    calls = []
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))
    model_events.emit_model_serve_failed(RuntimeError("load"), alias_or_path=hostile)
    assert calls[0]["model"] == "<local>"
    assert hostile not in repr(calls)


def test_failure_prefers_engine_telemetry_identity(monkeypatch):
    calls = []
    engine = object()
    monkeypatch.setattr(model_id, "engine_telemetry_id", lambda value: "tmax-9b")
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))
    model_events.emit_model_serve_failed(RuntimeError("load"), engine=engine)
    assert calls == [
        {"error_class": "other", "failure_subtype": "runtime_error", "model": "tmax-9b"}
    ]


@pytest.mark.parametrize(
    ("failure_stage", "expected"),
    [
        ("resolve", "resolve"),
        ("download", "download"),
        ("preflight", "preflight"),
        ("prepare", "prepare"),
        ("engine_start", "engine_start"),
        ("bind", "bind"),
    ],
)
def test_failure_stage_is_emitted_when_declared(monkeypatch, failure_stage, expected):
    calls = []
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))
    model_events.emit_model_serve_failed(
        RuntimeError("load"), alias_or_path="unknown", failure_stage=failure_stage
    )
    assert calls[0]["failure_stage"] == expected


@pytest.mark.parametrize("failure_stage", [None, "", "load", "middle", 7])
def test_failure_stage_outside_the_closed_enum_is_omitted(monkeypatch, failure_stage):
    calls = []
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))
    model_events.emit_model_serve_failed(
        RuntimeError("load"), alias_or_path="unknown", failure_stage=failure_stage
    )
    assert "failure_stage" not in calls[0]
    # The rest of the event stays valid: a dropped stage never drops the event.
    assert calls[0]["error_class"] == "other"


def test_optional_runtime_failure_class_and_extra_are_structured(monkeypatch):
    from rapid_mlx.runtime.optional_runtime import OptionalRuntimeMissing

    calls = []
    failure = OptionalRuntimeMissing(
        extra="vision",
        install_hint="pip install 'rapid-mlx[vision]'",
        detail="private diagnostic detail",
        status="broken",
    )
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))

    model_events.emit_model_serve_failed(failure)

    assert model_events.serve_error_class(failure) == "missing_extra"
    assert calls == [{"error_class": "missing_extra", "extra": "vision"}]
    assert "failure_subtype" not in calls[0]
    assert "private diagnostic detail" not in repr(calls)


def test_wrapped_optional_runtime_failure_preserves_class_and_extra(monkeypatch):
    from rapid_mlx.runtime.optional_runtime import OptionalRuntimeMissing

    calls = []
    missing = OptionalRuntimeMissing(
        extra="vision",
        install_hint="pip install 'rapid-mlx[vision]'",
        detail="private diagnostic detail",
        status="absent",
    )
    wrapped = RuntimeError("outer")
    wrapped.__cause__ = missing
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))

    model_events.emit_model_serve_failed(wrapped)

    assert model_events.serve_error_class(wrapped) == "missing_extra"
    assert calls == [{"error_class": "missing_extra", "extra": "vision"}]
    assert "private diagnostic detail" not in repr(calls)


def test_optional_runtime_lookup_tolerates_hostile_cause_access():
    class HostileCauseError(RuntimeError):
        def __getattribute__(self, name):
            if name == "__cause__":
                raise KeyboardInterrupt
            return super().__getattribute__(name)

    assert model_events.find_optional_runtime_missing(HostileCauseError()) is None


def test_failure_loses_race_after_payload_build_without_emitting(monkeypatch):
    calls = []

    def claim_during_build(_value):
        model_events._serve_failure_claimed = True
        return "other"

    monkeypatch.setattr(model_events, "model_type", claim_during_build)
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))
    model_events.emit_model_serve_failed(RuntimeError("load"), alias_or_path="unknown")
    assert calls == []


def test_pull_source_is_argument_driven_and_closed(monkeypatch):
    calls = []
    monkeypatch.setenv("RAPID_MLX_MODEL_MIRROR", "hf")
    monkeypatch.setattr(track_module, "track", lambda event, props: calls.append(props))
    model_events.emit_model_pulled("qwen3.5-4b-4bit", "mirror", 1)
    model_events.emit_model_pulled("qwen3.5-4b-4bit", "environment", 1)
    assert [props["source"] for props in calls] == ["mirror"]


class _UnprintableError(Exception):
    def __str__(self):
        raise RuntimeError("string conversion exploded")


def test_emitters_never_raise_and_failed_latch_is_not_burned(monkeypatch):
    calls = []
    monkeypatch.setattr(
        track_module, "track", lambda event, props, **kw: calls.append(event)
    )
    _capture_accepted_events(monkeypatch, lambda event, _props: calls.append(event))
    monkeypatch.setattr(
        model_id,
        "telemetry_model_id",
        lambda value: (
            (_ for _ in ()).throw(_UnprintableError())
            if value == "poison"
            else "<custom>"
        ),
    )
    monkeypatch.setattr(
        model_id,
        "engine_telemetry_id",
        lambda engine: (
            (_ for _ in ()).throw(_UnprintableError())
            if engine == "poison"
            else "<custom>"
        ),
    )

    model_events.emit_model_pulled("poison", "hf", 1)
    model_events.emit_model_pull_failed(RuntimeError("x"), model_ref="poison")
    model_events.emit_model_served("poison", "unknown", False)
    model_events.emit_model_serve_failed(_UnprintableError(), alias_or_path="unknown")
    model_events.emit_model_serve_failed(RuntimeError("valid"), alias_or_path="unknown")

    assert calls == ["model_serve_failed"]


def test_serve_failure_latch_claims_before_building(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        model_events,
        "serve_error_class",
        lambda _exc, *, model_ref=None: calls.append("classify") or "other",
    )
    _capture_accepted_events(monkeypatch, lambda event, _props: calls.append(event))
    model_events.emit_model_serve_failed(RuntimeError("first"))
    model_events.emit_model_serve_failed(RuntimeError("second"))
    assert calls == ["classify", "model_serve_failed"]


def _emit_failure_from_fresh_process(
    exc: BaseException,
    *,
    alias_or_path: object = None,
) -> None:
    model_events._reset_for_tests()
    model_events.emit_model_serve_failed(exc, alias_or_path=alias_or_path)


def test_identical_serve_failures_within_window_emit_once(monkeypatch):
    calls: list[dict[str, object]] = []
    now = iter((1000.0, 1599.0))
    monkeypatch.setattr(model_events, "_serve_failed_clock", lambda: next(now))
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))

    _emit_failure_from_fresh_process(RuntimeError("first"), alias_or_path="unknown")
    _emit_failure_from_fresh_process(RuntimeError("second"), alias_or_path="unknown")

    assert len(calls) == 1


def test_identical_serve_failures_after_window_emit_twice(monkeypatch):
    calls: list[dict[str, object]] = []
    now = iter((1000.0, 1600.0))
    monkeypatch.setattr(model_events, "_serve_failed_clock", lambda: next(now))
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))

    _emit_failure_from_fresh_process(RuntimeError("first"), alias_or_path="unknown")
    _emit_failure_from_fresh_process(RuntimeError("second"), alias_or_path="unknown")

    assert len(calls) == 2


@pytest.mark.parametrize("enqueue_raises", [False, True], ids=["rejected", "raised"])
def test_failed_enqueue_keeps_durable_serve_failure_claim(
    monkeypatch, tmp_path, caplog, enqueue_raises
):
    calls: list[track_module._AcceptedEvent] = []

    def fail_enqueue(accepted):
        calls.append(accepted)
        if enqueue_raises:
            raise RuntimeError("defensive enqueue failure")
        return False

    monkeypatch.setattr(track_module, "_enqueue_accepted", fail_enqueue)
    monkeypatch.setattr(model_events, "_serve_failed_clock", lambda: 1000.0)
    caplog.set_level("DEBUG", logger=model_events.__name__)

    _emit_failure_from_fresh_process(RuntimeError("first"), alias_or_path="unknown")
    _emit_failure_from_fresh_process(RuntimeError("second"), alias_or_path="unknown")

    path = tmp_path / ".rapid-mlx" / "state" / "serve-failed-recent.json"
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 1
    assert len(calls) == 1
    assert "any durable dedupe claim was left intact" in caplog.text


def test_different_serve_failure_key_is_not_suppressed(monkeypatch):
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(model_events, "_serve_failed_clock", lambda: 1000.0)
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))

    _emit_failure_from_fresh_process(RuntimeError("first"), alias_or_path="unknown")
    _emit_failure_from_fresh_process(RuntimeError("second"), alias_or_path="sdxl-base")

    assert len(calls) == 2


@pytest.mark.parametrize(
    ("failure_mode", "expected_emissions"),
    [("unwritable", 2), ("corrupt", 1), ("clock-backwards", 2)],
)
def test_serve_failure_dedupe_storage_failures_and_backwards_clock_fail_open(
    monkeypatch, tmp_path, failure_mode, expected_emissions
):
    calls: list[dict[str, object]] = []
    state_dir = tmp_path / ".rapid-mlx" / "state"
    if failure_mode == "unwritable":
        state_dir.parent.mkdir(parents=True)
        state_dir.write_text("not a directory", encoding="utf-8")
        times = iter((1000.0, 1001.0))
    elif failure_mode == "corrupt":
        state_dir.mkdir(parents=True)
        (state_dir / "serve-failed-recent.json").write_text(
            "{not-json", encoding="utf-8"
        )
        times = iter((1000.0, 1001.0))
    else:
        times = iter((1000.0, 999.0))
    monkeypatch.setattr(model_events, "_serve_failed_clock", lambda: next(times))
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))

    _emit_failure_from_fresh_process(RuntimeError("first"), alias_or_path="unknown")
    _emit_failure_from_fresh_process(RuntimeError("second"), alias_or_path="unknown")

    assert len(calls) == expected_emissions


def test_serve_failure_recent_file_is_private_and_evicts_oldest(monkeypatch, tmp_path):
    monkeypatch.setattr(model_events, "_serve_failed_clock", lambda: 1000.0)

    for index in range(65):
        key = (f"model-{index}", "llm", "other", "")
        assert model_events._claim_serve_failure_key(key, now=float(index)) is True

    path = tmp_path / ".rapid-mlx" / "state" / "serve-failed-recent.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert len(record) == 64
    assert (
        json.dumps(["model-0", "llm", "other", ""], separators=(",", ":")) not in record
    )
    assert json.dumps(["model-64", "llm", "other", ""], separators=(",", ":")) in record
    assert path.stat().st_mode & 0o777 == 0o600


def test_future_dated_claims_do_not_evict_current_claim(tmp_path):
    path = tmp_path / ".rapid-mlx" / "state" / "serve-failed-recent.json"
    path.parent.mkdir(parents=True)
    future = {
        json.dumps(
            [f"future-{index}", "llm", "other", ""], separators=(",", ":")
        ): 2000.0 + index
        for index in range(64)
    }
    path.write_text(json.dumps(future), encoding="utf-8")
    key = ("current", "llm", "other", "")
    encoded_key = json.dumps(key, separators=(",", ":"))

    assert model_events._claim_serve_failure_key(key, now=1000.0) is True

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record == {encoded_key: 1000.0}
    assert model_events._claim_serve_failure_key(key, now=1001.0) is False


def test_serve_failure_recent_reader_rejects_oversize_and_non_mapping(
    monkeypatch, tmp_path
):
    path = tmp_path / "serve-failed-recent.json"
    path.write_text("[]", encoding="utf-8")
    assert model_events._read_serve_failed_recent(path) == {}

    monkeypatch.setattr(model_events, "_SERVE_FAILED_MAX_BYTES", 1)
    assert model_events._read_serve_failed_recent(path) == {}


def test_serve_failure_recent_reader_bounds_file_growth(monkeypatch, tmp_path):
    path = tmp_path / "serve-failed-recent.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(model_events, "_SERVE_FAILED_MAX_BYTES", 1)
    monkeypatch.setattr(
        model_events.os,
        "fstat",
        lambda _fd: SimpleNamespace(st_mode=0o100600, st_size=0),
    )

    assert model_events._read_serve_failed_recent(path) == {}


def test_serve_failure_claim_nonfinite_clock_and_lock_contention_fail_open(
    monkeypatch,
):
    key = ("model", "llm", "other", "")
    assert model_events._claim_serve_failure_key(key, now=float("nan")) is True
    assert (
        model_events._claim_serve_failure_key(
            key,
            now=float("nan"),
            would_accept=lambda: False,
            on_claim=lambda: pytest.fail("rejected event reached enqueue"),
        )
        is False
    )
    assert (
        model_events._claim_serve_failure_key(
            key,
            now=1000.0,
            would_accept=lambda: False,
            on_claim=lambda: pytest.fail("rejected event reached enqueue"),
        )
        is False
    )
    monkeypatch.setattr(
        model_events.fcntl,
        "flock",
        lambda *_args: (_ for _ in ()).throw(BlockingIOError()),
    )
    monkeypatch.setattr(model_events, "_SERVE_FAILED_LOCK_WAIT_SECONDS", 0)
    assert model_events._claim_serve_failure_key(key, now=1000.0) is True
    monkeypatch.setattr(
        model_events.fcntl,
        "flock",
        lambda *_args: (_ for _ in ()).throw(PermissionError()),
    )
    assert model_events._claim_serve_failure_key(key, now=1000.0) is True
    monkeypatch.setattr(
        model_events,
        "_serve_failed_recent_path",
        lambda: (_ for _ in ()).throw(OSError("path unavailable")),
    )
    assert model_events._claim_serve_failure_key(key, now=1000.0) is True


def test_serve_failure_lock_contention_retries_then_rereads(monkeypatch):
    key = ("model", "llm", "other", "")
    encoded_key = json.dumps(key, separators=(",", ":"))
    attempts = iter((BlockingIOError(), None))
    sleeps: list[float] = []

    def flock(*_args):
        outcome = next(attempts)
        if outcome is not None:
            raise outcome

    monkeypatch.setattr(model_events.fcntl, "flock", flock)
    monkeypatch.setattr(model_events.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(model_events.time, "sleep", sleeps.append)
    monkeypatch.setattr(
        model_events,
        "_read_serve_failed_recent",
        lambda _path: {encoded_key: 999.0},
    )

    assert model_events._claim_serve_failure_key(key, now=1000.0) is False
    assert sleeps == [model_events._SERVE_FAILED_LOCK_SLEEP_SECONDS]


@pytest.mark.parametrize(
    ("recent", "expected", "expected_calls"),
    [
        ({"matching": 999.0}, False, 0),
        ({}, True, 1),
    ],
)
def test_serve_failure_lock_timeout_rereads_before_failing_open(
    monkeypatch, recent, expected, expected_calls
):
    key = ("model", "llm", "other", "")
    encoded_key = json.dumps(key, separators=(",", ":"))
    stored = {encoded_key: recent["matching"]} if "matching" in recent else {}
    calls: list[None] = []
    monkeypatch.setattr(
        model_events.fcntl,
        "flock",
        lambda *_args: (_ for _ in ()).throw(BlockingIOError()),
    )
    monkeypatch.setattr(model_events, "_SERVE_FAILED_LOCK_WAIT_SECONDS", 0)
    monkeypatch.setattr(model_events, "_read_serve_failed_recent", lambda _path: stored)

    result = model_events._claim_serve_failure_key(
        key,
        now=1000.0,
        on_claim=lambda: (calls.append(None), True)[1],
    )

    assert result is expected
    assert len(calls) == expected_calls


def test_slow_serve_failure_enqueue_does_not_hold_ledger_lock(monkeypatch):
    key = ("model", "llm", "other", "")
    enqueue_started = threading.Event()
    release_enqueue = threading.Event()
    calls: list[None] = []
    results: list[bool] = []
    unlocked: list[bool] = []

    def claim() -> None:
        def slow_track() -> bool:
            calls.append(None)
            # A separate descriptor must acquire the actual OS lock while the
            # callback is blocked. A fresh-ledger timeout reread alone cannot
            # prove that enqueue released the lock.
            fd = os.open(model_events._serve_failed_recent_path().parent, os.O_RDONLY)
            try:
                try:
                    model_events.fcntl.flock(
                        fd, model_events.fcntl.LOCK_EX | model_events.fcntl.LOCK_NB
                    )
                except BlockingIOError:
                    unlocked.append(False)
                else:
                    unlocked.append(True)
            finally:
                os.close(fd)
            enqueue_started.set()
            release_enqueue.wait(5.0)
            return True

        results.append(
            model_events._claim_serve_failure_key(
                key,
                now=1000.0,
                would_accept=lambda: True,
                on_claim=slow_track,
            )
        )

    threads = [threading.Thread(target=claim) for _ in range(8)]
    threads[0].start()
    try:
        assert enqueue_started.wait(5.0)
        # Start contenders after the winner's durable claim. This isolates
        # enqueue lock lifetime from the intentional slow-storage fail-open
        # behaviour before a claim is written.
        for thread in threads[1:]:
            thread.start()
        for thread in threads[1:]:
            thread.join(timeout=2.0)
        assert all(not thread.is_alive() for thread in threads[1:])
    finally:
        release_enqueue.set()
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=2.0)

    assert all(not thread.is_alive() for thread in threads)
    assert calls == [None]
    assert unlocked == [True]
    assert results.count(True) == 1
    assert results.count(False) == 7


@pytest.mark.skipif(
    not hasattr(os, "chflags") or not hasattr(stat, "UF_IMMUTABLE"),
    reason="requires BSD immutable flags",
)
def test_immutable_ledger_after_claim_keeps_legitimate_claim(tmp_path):
    key = ("model", "llm", "other", "")
    path = tmp_path / ".rapid-mlx" / "state" / "serve-failed-recent.json"
    emissions: list[float] = []

    def emit_and_freeze() -> None:
        emissions.append(1000.0)
        os.chflags(path, stat.UF_IMMUTABLE)

    try:
        assert model_events._claim_serve_failure_key(
            key,
            now=1000.0,
            would_accept=lambda: True,
            on_claim=emit_and_freeze,
        )
        assert not model_events._claim_serve_failure_key(
            key,
            now=1001.0,
            would_accept=lambda: True,
            on_claim=lambda: emissions.append(1001.0),
        )
        assert model_events._claim_serve_failure_key(
            key,
            now=1600.0,
            would_accept=lambda: True,
            on_claim=lambda: emissions.append(1600.0),
        )
        assert emissions == [1000.0, 1600.0]
    finally:
        if path.exists():
            os.chflags(path, 0)


def test_invalid_optional_extra_writes_no_dedupe_file_or_event(monkeypatch, tmp_path):
    calls: list[tuple[str, dict[str, object]]] = []
    secret = "/Users/alice/private-extra"
    failure = OptionalRuntimeMissing(
        extra=secret,  # type: ignore[arg-type]
        install_hint="private install hint",
        detail="private detail",
        status="broken",
    )
    props = {
        "error_class": "missing_extra",
        "extra": secret,
        "model": "<custom>",
        "model_type": "other",
        "auto_selected": False,
        "quant": "unknown",
    }
    assert registry.validate("model_serve_failed", props) is None
    _capture_accepted_events(
        monkeypatch, lambda event, values: calls.append((event, values))
    )

    model_events.emit_model_serve_failed(failure, alias_or_path="acme/private-model")

    path = tmp_path / ".rapid-mlx" / "state" / "serve-failed-recent.json"
    assert not path.exists()
    assert calls == []


@pytest.mark.parametrize("invalid_field", ["model", "model_type"])
def test_invalid_serve_failure_props_write_no_file_or_event(
    monkeypatch, tmp_path, invalid_field
):
    if invalid_field == "model":
        monkeypatch.setattr(
            model_id, "telemetry_model_id", lambda _value: "private/model/path"
        )
    else:
        monkeypatch.setattr(model_events, "model_type", lambda _value: "invalid")
    _capture_accepted_events(
        monkeypatch,
        lambda _event, _props: pytest.fail("invalid event reached enqueue"),
    )

    model_events.emit_model_serve_failed(
        RuntimeError("private failure"), alias_or_path="unknown"
    )

    assert not (tmp_path / ".rapid-mlx" / "state" / "serve-failed-recent.json").exists()


def test_rejected_first_serve_failure_does_not_consume_process_latch(
    monkeypatch, tmp_path
):
    identities = iter(("private/model/path", "<custom>"))
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(model_id, "telemetry_model_id", lambda _value: next(identities))
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))

    model_events.emit_model_serve_failed(
        RuntimeError("first invalid"), alias_or_path="unknown"
    )

    path = tmp_path / ".rapid-mlx" / "state" / "serve-failed-recent.json"
    assert calls == []
    assert not path.exists()
    assert model_events._serve_failure_claimed is False

    model_events.emit_model_serve_failed(
        RuntimeError("second valid"), alias_or_path="unknown"
    )

    assert calls == [
        {
            "error_class": "other",
            "failure_subtype": "runtime_error",
            "model": "<custom>",
            "model_type": "other",
            "auto_selected": False,
            "quant": "unknown",
        }
    ]
    assert path.exists()
    assert model_events._serve_failure_claimed is True


def test_valid_serve_failure_wins_race_with_rejected_failure(monkeypatch, tmp_path):
    invalid_is_validating = threading.Event()
    valid_is_validating = threading.Event()
    calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        model_id,
        "telemetry_model_id",
        lambda value: "private/model/path" if value == "invalid" else "<custom>",
    )

    real_accepted_props = track_module._accepted_props

    def decide(event, props):
        if props["model"] == "private/model/path":
            invalid_is_validating.set()
            valid_is_validating.wait(timeout=1.0)
        else:
            valid_is_validating.set()
        return real_accepted_props(event, props)

    monkeypatch.setattr(track_module, "_accepted_props", decide)
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))

    invalid = threading.Thread(
        target=model_events.emit_model_serve_failed,
        args=(RuntimeError("invalid"),),
        kwargs={"alias_or_path": "invalid"},
    )
    valid = threading.Thread(
        target=model_events.emit_model_serve_failed,
        args=(RuntimeError("valid"),),
        kwargs={"alias_or_path": "valid"},
    )
    invalid.start()
    assert invalid_is_validating.wait(timeout=1.0)
    valid.start()
    invalid.join(timeout=2.0)
    valid.join(timeout=2.0)

    assert not invalid.is_alive()
    assert not valid.is_alive()
    assert [props["model"] for props in calls] == ["<custom>"]
    path = tmp_path / ".rapid-mlx" / "state" / "serve-failed-recent.json"
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 1
    assert model_events._serve_failure_claimed is True


def test_opted_out_serve_failure_writes_no_dedupe_file(monkeypatch, tmp_path):
    monkeypatch.setattr(consent_runtime, "upload_allowed", lambda: False)
    _capture_accepted_events(
        monkeypatch,
        lambda _event, _props: pytest.fail("opted-out event reached enqueue"),
    )

    model_events.emit_model_serve_failed(
        RuntimeError("private failure"), alias_or_path="unknown"
    )

    assert not (tmp_path / ".rapid-mlx" / "state" / "serve-failed-recent.json").exists()


def test_consent_revoked_after_decision_enqueues_and_keeps_claim(monkeypatch, tmp_path):
    accepted: list[dict[str, object]] = []
    allowed = True
    real_would_accept = track_module.would_accept

    def decide_then_revoke(event, props):
        nonlocal allowed
        decision = real_would_accept(event, props)
        allowed = False
        return decision

    monkeypatch.setattr(track_module, "_upload_allowed", lambda: allowed)
    monkeypatch.setattr(track_module, "would_accept", decide_then_revoke)
    monkeypatch.setattr(
        posthog_sender,
        "get_sender",
        lambda: SimpleNamespace(
            capture=lambda item: (accepted.append(dict(item)), True)[1]
        ),
    )

    model_events.emit_model_serve_failed(RuntimeError("first"), alias_or_path="unknown")

    path = tmp_path / ".rapid-mlx" / "state" / "serve-failed-recent.json"
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 1
    assert len(accepted) == 1

    allowed = True
    model_events._reset_for_tests()
    model_events.emit_model_serve_failed(
        RuntimeError("second"), alias_or_path="unknown"
    )

    assert len(accepted) == 1
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 1


class _CaptureHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        self.server.bodies.append(self.rfile.read(length))  # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, _format: str, *_args: object) -> None:
        pass


def test_all_four_model_events_reach_exact_loopback_json(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _CaptureHandler)
    server.bodies = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv(
        posthog_sender.POSTHOG_URL_ENV,
        f"http://127.0.0.1:{server.server_port}/batch/",
    )

    def loopback_post(_url: str, body: bytes, timeout: float) -> int:
        connection = http.client.HTTPConnection(
            "127.0.0.1", server.server_port, timeout=timeout
        )
        try:
            connection.request(
                "POST",
                "/batch/",
                body=body,
                headers={"Content-Type": "application/json"},
            )
            return connection.getresponse().status
        finally:
            connection.close()

    sender = posthog_sender.PostHogSender(
        post=loopback_post, gate=lambda: STAMP, allowed=lambda: True
    )
    monkeypatch.setattr(posthog_sender, "get_sender", lambda: sender)
    monkeypatch.setattr(envelope.uuid, "uuid4", lambda: ITEM_ID)

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 9, 21, 12, 34, 56, tzinfo=timezone.utc)

    monkeypatch.setattr(envelope, "datetime", _FixedDatetime)
    monkeypatch.setattr(
        model_id, "engine_telemetry_id", lambda _engine: "qwen3.5-4b-4bit"
    )
    monkeypatch.setattr(
        model_events,
        "model_type",
        lambda name: "llm" if name == "qwen3.5-4b-4bit" else "other",
    )
    monkeypatch.setattr(store, "note_model_served", lambda _model: 2)

    model_events.emit_model_pulled("qwen3.5-4b-4bit", "mirror", 3 * 1024**3)
    model_events.emit_model_pull_failed(
        TimeoutError(), model_ref="qwen3.5-4b-4bit", source="hf"
    )
    model_events.emit_model_served(object(), "qwen3.5-4b-4bit", True)
    hostile_path = "/Users/alice/private-checkout/weights"
    model_events.emit_model_serve_failed(
        ValueError("private failure"), alias_or_path=hostile_path
    )
    sender.flush()
    server.shutdown()
    thread.join(timeout=2)
    server.server_close()

    bodies = server.bodies  # type: ignore[attr-defined]
    events = [item for body in bodies for item in json.loads(body)["batch"]]
    common = {
        "app_version": "0.15.1",
        "surface": "cli",
        "os": "darwin",
        "os_version": "25.3",
        "arch": "arm64",
        "chip": "m3-ultra",
        "memory_gb": 64,
        "python_version": "3.11",
        "install_id": INSTALL_ID,
        "session_id": SESSION_ID,
        "channel": "stable",
        "days_since_first_run_bucket": "7-29",
        "$geoip_disable": True,
        "$process_person_profile": False,
    }
    expected_props = [
        {
            **common,
            "model": "qwen3.5-4b-4bit",
            "model_type": "llm",
            "source": "mirror",
            "size_bucket": "2_4gb",
        },
        {
            **common,
            "model": "qwen3.5-4b-4bit",
            "model_type": "llm",
            "source": "hf",
            "error_class": "network",
        },
        {
            **common,
            "nth_model_served": 2,
            "model": "qwen3.5-4b-4bit",
            "model_type": "llm",
            "auto_selected": True,
            "quant": "4bit",
        },
        {
            **common,
            "model": "<local>",
            "model_type": "other",
            "auto_selected": False,
            "quant": "unknown",
            "error_class": "other",
            "failure_subtype": "value_error",
        },
    ]
    assert events == [
        {
            "uuid": str(ITEM_ID),
            "event": name,
            "distinct_id": INSTALL_ID,
            "timestamp": "2026-09-21T12:34:56Z",
            "properties": props,
        }
        for name, props in zip(
            (
                "model_pulled",
                "model_pull_failed",
                "model_served",
                "model_serve_failed",
            ),
            expected_props,
            strict=True,
        )
    ]
    assert hostile_path not in repr(events)


def test_lane_backend_classes_fail_soft_when_the_video_lane_is_absent(monkeypatch):
    """A slim build without the video package must still classify: the lazy
    imports degrade to an empty tuple instead of raising."""
    import sys

    for name in (
        "rapid_mlx.video.engine",
        "rapid_mlx.video.wan",
        "rapid_mlx.video.ltx25",
    ):
        monkeypatch.setitem(sys.modules, name, None)

    assert model_events._typed_lane_backend_classes() == ()


def test_typed_lane_backend_fail_soft_tolerates_any_import_error(monkeypatch):
    """The fail-soft arms catch Exception, not just ImportError."""
    import sys
    import types

    class _Hostile(types.ModuleType):
        def __getattr__(self, name):
            raise RuntimeError("broken lazy module")

    for name in (
        "rapid_mlx.video.engine",
        "rapid_mlx.video.wan",
        "rapid_mlx.video.ltx25",
    ):
        monkeypatch.setitem(sys.modules, name, _Hostile(name))

    assert model_events._typed_lane_backend_classes() == ()


def test_incomplete_checkpoint_uses_closed_corrupt_weights_class():
    from rapid_mlx.model_load_errors import IncompatibleWeights, IncompleteCheckpoint
    from rapid_mlx.telemetry.model_events import serve_error_class

    failure = IncompleteCheckpoint("private checkpoint shard is missing")
    assert isinstance(failure, IncompatibleWeights)
    assert serve_error_class(failure) == "corrupt_weights"
    wrapper = RuntimeError("startup failed")
    wrapper.__cause__ = failure
    assert serve_error_class(wrapper) == "corrupt_weights"


def test_serve_failure_subtype_prefers_key_error_cause():
    outer = RuntimeError()
    outer.__cause__ = KeyError("private")
    assert model_events.serve_failure_subtype(outer) == "key_error"


@pytest.mark.parametrize(
    "message",
    [
        "[metal::malloc] Resource limit (499000) exceeded",
        "[metal::malloc] Attempting to allocate 21474836480 bytes which is greater than the maximum allowed buffer size",
        "Command buffer execution failed: kIOGPUCommandBufferCallbackErrorOutOfMemory",
        "scoped_pymalloc(): could not allocate 4096 bytes",
    ],
)
@pytest.mark.parametrize("wrapped", [False, True])
def test_mlx_oom_uses_existing_closed_memory_class(monkeypatch, message, wrapped):
    failure = RuntimeError(message + " /private/user-model secret-user-text")
    if wrapped:
        outer = RuntimeError("private wrapper")
        outer.__cause__ = failure
        failure = outer
    assert model_events.serve_error_class(failure) == "insufficient_memory"
    calls = []
    _capture_accepted_events(
        monkeypatch, lambda event, props: calls.append((event, props))
    )
    model_events.emit_model_serve_failed(failure)
    assert calls == [("model_serve_failed", {"error_class": "insufficient_memory"})]


@pytest.mark.parametrize("boundary", ["weights_load", "draft_attach"])
@pytest.mark.parametrize("memory", [False, True])
def test_startup_boundary_emission_is_closed_and_preserves_memory_class(
    monkeypatch, boundary, memory
):
    from rapid_mlx.engine_startup_errors import startup_failure_boundary

    failure = MemoryError() if memory else RuntimeError("private /model user text")
    with pytest.raises(type(failure)), startup_failure_boundary(boundary):
        raise failure
    calls = []
    _capture_accepted_events(monkeypatch, lambda _event, props: calls.append(props))
    model_events.emit_model_serve_failed(failure, failure_stage="engine_start")
    expected = {"failure_stage": "engine_start"}
    if memory:
        expected["error_class"] = "insufficient_memory"
    else:
        expected.update(
            error_class="other",
            failure_subtype=boundary,
            failure_exception="runtime_error",
        )
    assert calls == [expected]


@pytest.mark.parametrize("stage", ["resolve", "prepare", "engine_start"])
@pytest.mark.parametrize(
    "boundary",
    [
        "config_load",
        "tokenizer_load",
        "chat_template",
        "vision_load",
        "cache_setup",
        "warmup",
        "checkpoint_resolve",
        "model_prepare",
        "weights_load",
        "draft_attach",
    ],
)
def test_emitted_properties_contain_only_closed_diagnostics(
    monkeypatch, stage, boundary
):
    from rapid_mlx.engine_startup_errors import startup_failure_boundary

    captured = []
    _capture_accepted_events(
        monkeypatch, lambda event, props: captured.append((event, props))
    )
    error = Exception("private/model /secret/path prompt")
    with pytest.raises(Exception), startup_failure_boundary(boundary):
        raise error
    model_events.emit_model_serve_failed(error, failure_stage=stage)
    assert captured == [
        (
            "model_serve_failed",
            {
                "error_class": "other",
                "failure_subtype": boundary,
                "failure_exception": "unknown",
                "failure_stage": stage,
            },
        )
    ]
    assert registry.validate(*captured[0]) == captured[0][1]


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (ValueError("private"), "value_error"),
        (OSError("private"), "io_error"),
        (RuntimeError("private"), "runtime_error"),
    ],
)
def test_boundary_failure_also_reports_its_exception_type(
    monkeypatch, failure, expected
):
    # ``cache_setup`` alone cannot tell a rejected option from the runtime
    # giving up; the exception type can, and it is still a closed token.
    from rapid_mlx.engine_startup_errors import startup_failure_boundary

    captured = []
    _capture_accepted_events(
        monkeypatch, lambda event, props: captured.append((event, props))
    )
    with pytest.raises(type(failure)), startup_failure_boundary("cache_setup"):
        raise failure
    model_events.emit_model_serve_failed(failure, failure_stage="engine_start")
    assert captured[0][1] == {
        "error_class": "other",
        "failure_subtype": "cache_setup",
        "failure_exception": expected,
        "failure_stage": "engine_start",
    }
    assert registry.validate(*captured[0]) == captured[0][1]


def test_failure_without_a_boundary_has_no_separate_exception_field():
    assert model_events.serve_failure_exception(ValueError("private")) is None
    assert model_events.serve_failure_subtype(ValueError("private")) == "value_error"


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("hub_500", "http_server_error"),
        ("hub_429", "http_client_error"),
        ("hub_302", "http_error"),
        ("urllib_503", "http_server_error"),
        ("urllib_429", "http_client_error"),
        ("urllib_302", "http_error"),
        ("invalid_ref", "invalid_model_ref"),
        ("mirror", "mirror_only"),
        ("resume", "resumable_download"),
        ("memory", "insufficient_memory"),
        ("preflight", "preflight_rejected"),
        ("unknown", "unknown"),
    ],
)
@pytest.mark.parametrize("wrapper", [None, "__cause__", "__context__"])
def test_pull_failure_subtypes_are_closed_and_emitted(
    monkeypatch, kind, expected, wrapper
):
    from huggingface_hub.errors import HfHubHTTPError, HFValidationError

    from rapid_mlx._mirror import MirrorOnlyPullError, ResumableDownloadError
    from rapid_mlx.byom.preflight import PreflightRejectedError

    private = "https://private.example/org/repo?token=secret /private/path"
    if kind.startswith("hub_"):
        code = kind.split("_")[1]
        response = httpx.Response(int(code), request=httpx.Request("GET", private))
        failure = HfHubHTTPError(private, response=response)
    elif kind.startswith("urllib_"):
        failure = urllib.error.HTTPError(
            private, int(kind.split("_")[1]), private, {}, None
        )
    else:
        failure = {
            "invalid_ref": HFValidationError(private),
            "mirror": MirrorOnlyPullError(private),
            "resume": ResumableDownloadError(private),
            "memory": PreflightRejectedError("insufficient_memory"),
            "preflight": PreflightRejectedError(private),
            "unknown": RuntimeError(private),
        }[kind]
    if wrapper:
        outer = RuntimeError(private)
        setattr(outer, wrapper, failure)
        failure = outer
    assert model_events.pull_error_class(failure) == "other"
    assert model_events.pull_failure_subtype(failure) == expected
    calls = []
    monkeypatch.setattr(
        track_module, "track", lambda event, props: calls.append((event, props))
    )
    model_events.emit_model_pull_failed(failure)
    props = {"error_class": "other", "failure_subtype": expected}
    assert calls == [("model_pull_failed", props)]
    assert registry.validate("model_pull_failed", props) == props
    assert "secret" not in json.dumps(calls)


@pytest.mark.parametrize("link", ["__cause__", "__context__"])
def test_pull_chain_is_bounded_and_cycle_safe(link):
    failure = RuntimeError("private")
    setattr(failure, link, failure)
    assert model_events.pull_error_class(failure) == "other"
    assert model_events.pull_error_class(failure, follow_context=True) == "other"
    assert model_events.pull_failure_subtype(failure) == "unknown"
    failure = TimeoutError("private")
    for _ in range(model_events._EXCEPTION_CHAIN_LIMIT):
        outer = RuntimeError("private")
        setattr(outer, link, failure)
        failure = outer
    assert model_events.pull_error_class(failure) == "other"
    assert model_events.pull_error_class(failure, follow_context=True) == "other"
    assert model_events.pull_failure_subtype(failure) == "unknown"


@pytest.mark.parametrize("reason", ["unsupported_format", "unsupported_architecture"])
@pytest.mark.parametrize("link", ["__cause__", "__context__"])
def test_wrapped_pull_preflight_only_refines_telemetry(reason, link):
    from rapid_mlx.byom.preflight import PreflightRejectedError

    failure = RuntimeError("private")
    setattr(failure, link, PreflightRejectedError(reason))
    assert model_events.pull_error_class(failure) == "other"
    assert model_events.pull_error_class(failure, follow_context=True) == reason


@pytest.mark.parametrize("link", ["__cause__", "__context__"])
@pytest.mark.parametrize("suppress_context", [False, True])
@pytest.mark.parametrize("kind", ["timeout", "invalid_ref"])
def test_pull_telemetry_follows_visible_chains(
    monkeypatch, link, suppress_context, kind
):
    from huggingface_hub.errors import HFValidationError

    inner = (
        TimeoutError("private") if kind == "timeout" else HFValidationError("private")
    )
    failure = RuntimeError("wrapper")
    setattr(failure, link, inner)
    failure.__suppress_context__ = suppress_context
    visible = link == "__cause__" or not suppress_context
    error_class = "network" if kind == "timeout" and visible else "other"
    subtype = "invalid_model_ref" if kind == "invalid_ref" and visible else "unknown"

    assert model_events.pull_error_class(failure, follow_context=True) == error_class
    assert model_events.pull_failure_subtype(failure) == subtype
    calls = []
    monkeypatch.setattr(
        track_module, "track", lambda event, props: calls.append((event, props))
    )
    model_events.emit_model_pull_failed(failure)
    props = {"error_class": error_class}
    if error_class == "other":
        props["failure_subtype"] = subtype
    assert calls == [("model_pull_failed", props)]
    assert registry.validate("model_pull_failed", props) == props


def test_pull_exception_chain_stops_when_cause_access_raises():
    class HostileCauseError(Exception):
        @property
        def __cause__(self):  # type: ignore[override]
            raise RuntimeError("hostile")

    failure = HostileCauseError()
    assert list(model_events._pull_exception_chain(failure)) == [failure]


@pytest.mark.parametrize(
    "fallback,expected",
    [
        ("draft_attach", "draft_attach"),
        ("cache_setup", "cache_setup"),
        (None, None),
        ("/Users/secret/model", None),
        (["draft_attach"], None),
    ],
)
def test_model_served_carries_only_closed_startup_fallback(
    monkeypatch, fallback, expected
):
    monkeypatch.setattr(model_id, "engine_telemetry_id", lambda _engine: "<local>")
    monkeypatch.setattr(model_events, "model_type", lambda _name: "llm")
    engine = SimpleNamespace(startup_fallback=fallback)
    props = model_events._serve_props(engine, "/Users/secret/model", False)
    assert props.get("startup_fallback") == expected
    assert ("startup_fallback" in props) is (expected is not None)
    assert registry.validate("model_served", props) == props
    assert (
        registry.validate("model_served", {**props, "startup_fallback": "private text"})
        is None
    )
