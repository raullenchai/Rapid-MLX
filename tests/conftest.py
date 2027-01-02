# SPDX-License-Identifier: Apache-2.0
"""Pytest configuration and shared fixtures."""

import argparse
import contextlib
import copy
import importlib
import importlib.machinery
import importlib.util
import ipaddress
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import BuiltinFunctionType, ModuleType, SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _aaa_isolate_logging_state():
    """Keep logging configuration test-local without importing optional stacks.

    Run before other function fixtures so their setup/teardown is covered too.
    New application loggers stay registered (modules may retain references),
    but return to the stdlib defaults. Never normalize state before the test:
    import/setup bugs must remain observable in the test that triggers them.
    """

    def application_loggers():
        return [logging.root] + [
            logger
            for name, logger in logging.root.manager.loggerDict.copy().items()
            if (name == "rapid_mlx" or name.startswith("rapid_mlx."))
            and isinstance(logger, logging.Logger)
        ]

    loggers = application_loggers()
    saved = {
        logger: (
            logger.level,
            logger.propagate,
            logger.disabled,
            logger.handlers[:],
            logger.filters[:],
        )
        for logger in loggers
    }
    handlers = {
        handler: (handler.level, handler.filters[:])
        for logger in loggers
        for handler in logger.handlers
    }
    disabled = logging.root.manager.disable
    try:
        yield
    finally:
        for logger in application_loggers():
            level, propagate, is_disabled, attached, filters = saved.get(
                logger, (logging.NOTSET, True, False, [], [])
            )
            if logger.level != level:
                logger.setLevel(level)
            logger.propagate = propagate
            logger.disabled = is_disabled
            logger.handlers[:] = attached
            logger.filters[:] = filters
        for handler, (level, filters) in handlers.items():
            handler.setLevel(level)
            handler.filters[:] = filters
        if logging.root.manager.disable != disabled:
            logging.disable(disabled)


# Pytest updates PYTEST_CURRENT_TEST itself. The other names are set on first
# import by cv2, mflux and rapid_mlx.benchmark, mlx_lm, mlx_vlm, mlx_audio,
# mlx_video and torchvision; this was found by importing every installed package
# in a fresh interpreter and diffing os.environ. On Linux, cv2 also sets the
# QT_QPA_* names and rewrites an existing LD_LIBRARY_PATH. These names are always
# restored but never reported because which test triggers the first import
# depends on scheduling. OPENCV_FFMPEG_CAPTURE_OPTIONS is set by
# rapid_mlx.video_capture on every video open.
_IMPORT_SIDE_EFFECT_ENV_VARS = frozenset(
    {
        "LD_LIBRARY_PATH",
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "PYTEST_CURRENT_TEST",
        "QT_QPA_FONTDIR",
        "QT_QPA_PLATFORM_PLUGIN_PATH",
        "TOKENIZERS_PARALLELISM",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRANSFORMERS_NO_ADVISORY_WARNINGS",
        "TRANSFORMERS_VERBOSITY",
    }
)


@pytest.fixture(autouse=True)
def _aaa_env_leak_guard(request):
    """Restore the environment after all function-scoped fixtures tear down."""
    before = dict(os.environ)
    yield
    after = dict(os.environ)
    before.pop("PYTEST_CURRENT_TEST", None)
    after.pop("PYTEST_CURRENT_TEST", None)
    added = sorted(after.keys() - before.keys())
    removed = sorted(before.keys() - after.keys())
    changed = sorted(
        key for key in before.keys() & after.keys() if before[key] != after[key]
    )
    for key in added:
        del os.environ[key]
    for key in removed + changed:
        os.environ[key] = before[key]
    reported_added = [key for key in added if key not in _IMPORT_SIDE_EFFECT_ENV_VARS]
    reported_removed = [
        key for key in removed if key not in _IMPORT_SIDE_EFFECT_ENV_VARS
    ]
    reported_changed = [
        key for key in changed if key not in _IMPORT_SIDE_EFFECT_ENV_VARS
    ]
    if (
        reported_added or reported_removed or reported_changed
    ) and not request.node.get_closest_marker("allow_env_leak"):
        pytest.fail(
            f"Environment leak: added={reported_added}, "
            f"removed={reported_removed}, changed={reported_changed}",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def _restore_hf_progress_bar_states():
    """Keep Hugging Face's process-global progress settings test-local."""
    env_before = os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS")
    try:
        tqdm_module = importlib.import_module("huggingface_hub.utils.tqdm")
        states = getattr(tqdm_module, "progress_bar_states", None)
    except ImportError:
        states = None
    before = dict(states) if states is not None else None
    yield
    if states is not None:
        states.clear()
        states.update(before)
    if env_before is None:
        os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
    else:
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = env_before


@pytest.fixture(autouse=True)
def _disable_catalog_memory_preflight(request, monkeypatch):
    """Disable the host-dependent check unless a test opts in.

    The check reads physical RAM, and the hermetic HF cache makes every catalog
    model uncached. Tests exercising it opt in with the marker.
    """
    if request.node.get_closest_marker("catalog_memory_preflight") is None:
        from rapid_mlx.byom import preflight

        monkeypatch.setattr(preflight, "_check_catalog_memory_fit", lambda args: None)


@pytest.fixture(autouse=True)
def _reset_startup_lines_shown(monkeypatch):
    """Start every test with the "cause already printed" flag cleared.

    The flag is process-wide by design (one server start per process). A test
    that drives a diagnosed startup failure sets it, and a later test in the
    same worker would then see the generic exit message suppressed.
    """
    from rapid_mlx import local_serve_diagnostics

    monkeypatch.setattr(local_serve_diagnostics, "_startup_lines_shown", False)


@pytest.fixture(autouse=True)
def _reset_video_admission(monkeypatch):
    """Start every test with the video routes accepting jobs.

    Server shutdown closes admission for the rest of the process. A test that
    runs the server lifespan would otherwise leave later video tests in the
    same worker with "video server is shutting down".
    """
    video = sys.modules.get("rapid_mlx.routes.video")
    if video is not None:
        monkeypatch.setattr(video, "_accepting_jobs", True)


@pytest.fixture(autouse=True)
def _benchmark_host_memory(request, monkeypatch):
    if "bench" in request.node.path.name:
        from rapid_mlx.community_bench import local_runner

        monkeypatch.setattr(local_runner, "physical_ram_bytes", lambda: 1 << 40)
        monkeypatch.setattr(
            local_runner, "mlx_recommended_working_set_bytes", lambda: None
        )


@pytest.fixture(autouse=True)
def _no_hub_sibling_listing(monkeypatch):
    """Mocked pull journeys have no Hub: report no sibling quant folders.

    ``pull`` lists the repo to skip per-quantization folders and fails closed
    when it cannot; tests covering that listing call the helper directly.
    """
    monkeypatch.setattr("rapid_mlx.cli._nested_checkpoint_ignore", lambda *_a: None)


@pytest.fixture(autouse=True)
def _isolate_agent_config_env(monkeypatch):
    """Agent config paths honor these variables; a host that exports them
    must not let tests that only redirect ``HOME`` write the real config."""
    for name in ("OPENCODE_CONFIG", "OPENCODE_CONFIG_DIR", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def ample_pull_disk_space(monkeypatch):
    """Keep mocked pull journeys independent of the runner's free disk.

    Offline pulls can still price large payloads from packaged manifests.
    Keep the real disk gate active with explicit capacity; admission tests
    supply their own capacity instead. RAM is isolated separately above.
    """
    monkeypatch.setattr(
        "rapid_mlx._mirror._cache_disk_space", lambda: ("test cache", 1 << 50)
    )


_HUB_GUIDANCE_CLI_MODULES: set[object] = set()


_REAL_SIGNAL = signal.signal
_REAL_GETSIGNAL = signal.getsignal
_REAL_SIGMASK = getattr(signal, "pthread_sigmask", None)
_TRACKED_SIGNALS = tuple(
    getattr(signal, name)
    for name in (
        "SIGINT",
        "SIGTERM",
        "SIGHUP",
        "SIGQUIT",
        "SIGUSR1",
        "SIGUSR2",
        "SIGALRM",
        "SIGCHLD",
        "SIGPIPE",
    )
    if hasattr(signal, name)
)


def _normalize_inherited_signal_dispositions():
    """Give tests the interactive-shell baseline regardless of how pytest was launched.

    POSIX preserves ignored dispositions across exec, and CPython skips its
    KeyboardInterrupt handler when SIGINT starts ignored (CI, validator, or
    background launches can all inherit this state).
    """
    if threading.current_thread() is not threading.main_thread():
        return
    signals = []
    for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT"):
        signum = getattr(signal, name, None)
        if signum is None:
            continue
        signals.append(signum)
        if signal.getsignal(signum) == signal.SIG_IGN:
            signal.signal(
                signum,
                signal.default_int_handler if name == "SIGINT" else signal.SIG_DFL,
            )
    if hasattr(signal, "pthread_sigmask"):
        signal.pthread_sigmask(signal.SIG_UNBLOCK, signals)


def _snapshot_signal_state():
    snapshot = {signum: _REAL_GETSIGNAL(signum) for signum in _TRACKED_SIGNALS}
    if _REAL_SIGMASK is not None:
        snapshot["mask"] = _REAL_SIGMASK(signal.SIG_BLOCK, [])
    return snapshot


def _restore_signal_state(snapshot):
    if threading.current_thread() is not threading.main_thread():
        return
    observability = sys.modules.get("rapid_mlx._signal_observability")
    if observability is not None and observability._get_installed_handlers():
        observability._reset_for_tests()
    for signum in _TRACKED_SIGNALS:
        try:
            saved = snapshot[signum]
            if saved is not None and _REAL_GETSIGNAL(signum) != saved:
                _REAL_SIGNAL(signum, saved)
        except (OSError, ValueError):
            pass
    if _REAL_SIGMASK is not None and "mask" in snapshot:
        try:
            if _REAL_SIGMASK(signal.SIG_BLOCK, []) != snapshot["mask"]:
                _REAL_SIGMASK(signal.SIG_SETMASK, snapshot["mask"])
        except (OSError, ValueError):
            pass


def _snapshot_stdlib_callables():
    targets = (
        (shutil, "which"),
        (subprocess, "run"),
        (subprocess, "Popen"),
        (subprocess, "check_output"),
        (subprocess, "check_call"),
        (os, "kill"),
        (os, "killpg"),
        (time, "sleep"),
    )
    return [
        (module, name, getattr(module, name))
        for module, name in targets
        if hasattr(module, name)
    ]


def _restore_stdlib_callables(snapshot):
    for module, name, saved in snapshot:
        if getattr(module, name, None) is not saved:
            setattr(module, name, saved)


@pytest.fixture(autouse=True)
def _isolate_process_global_state():
    """Prevent signal dispositions, masks, crash tees, and stdlib patches leaking."""
    signal_snapshot = _snapshot_signal_state()
    stdlib_snapshot = _snapshot_stdlib_callables()
    yield
    _restore_signal_state(signal_snapshot)
    _restore_stdlib_callables(stdlib_snapshot)


@pytest.fixture
def stub_serve_port_resolution(monkeypatch):
    """Keep non-collision serve tests independent of host port availability."""
    from rapid_mlx import cli

    def resolve_requested_port(
        _host,
        port,
        *,
        model,
        listen_fd=None,
        port_explicit=None,
        scan_base=cli.DEFAULT_SERVE_PORT,
        scan_count=cli.DEFAULT_SERVE_PORT_CANDIDATES,
    ):
        del model, listen_fd, port_explicit, scan_count
        return scan_base if port is None else port

    monkeypatch.setattr(cli, "_resolve_serve_port", resolve_requested_port)


def _assert_no_uninjected_posthog_posts(calls: list[str]) -> None:
    """Check that the session transport guard observed no production calls."""
    assert calls == [], f"uninjected PostHog calls reached default_post: {calls!r}"


@pytest.fixture
def _posthog_transport_guard_assertion():
    """Expose the session guard assertion for its self-check."""
    return _assert_no_uninjected_posthog_posts


# Launch configuration assigned by the CLI, standalone main, and their helpers.
# Keep this explicit: the AST guard test makes new launch settings opt in here.
# Engine/manager instances and task ownership are left to lifecycle fixtures;
# the telemetry latches already have a dedicated reset below.
_SERVER_SERVE_CONFIG_GLOBALS = (
    "_alias_recommended_sampling",
    "_api_key",
    "_audio_lane_idle_ttl",
    "_body_receive_timeout_seconds",
    "_context_length",
    "_dashboard_enabled",
    "_default_frequency_penalty",
    "_default_max_tokens",
    "_default_max_tokens_is_explicit",
    "_default_min_p",
    "_default_presence_penalty",
    "_default_reasoning_effort",
    "_default_repetition_penalty",
    "_default_temperature",
    "_default_timeout",
    "_default_top_k",
    "_default_top_p",
    "_embedding_max_inputs",
    "_embedding_max_length",
    "_embedding_model_locked",
    "_embedding_overflow_policy",
    "_enable_audio_lane",
    "_enable_auto_tool_choice",
    "_enable_tool_logits_bias",
    "_gc_control",
    "_generation_config_sampling",
    "_last_resolved_cors_policy",
    "_max_prompt_tokens",
    "_max_request_bytes",
    "_mcp_config_path",
    "_model_alias",
    "_model_name",
    "_model_path",
    "_no_thinking",
    "_pin_system_prompt",
    "_primary_idle_unload_seconds",
    "_primary_lazy_load",
    "_rate_limiter",
    "_reasoning_parser",
    "_reasoning_parser_name",
    "_relocate_mid_conversation_system",
    "_rerank_max_documents",
    "_rerank_model_locked",
    "_resident_gpu_memory_utilization",
    "_resident_idle_ttl_seconds",
    "_resident_memory_limit_bytes",
    "_served_model_name_set",
    "_sse_keepalive_seconds",
    "_standalone_start_model",
    "_telemetry_auto_selected",
    "_tool_call_parser",
    "_tool_parser_instance",
)


@pytest.fixture(autouse=True)
def _isolate_server_serve_config():
    """Restore launch settings without importing the optional server stack.

    If a test first imports the server, observe its normal source loader and
    snapshot immediately after module execution, before the importer can call
    serve/main. This also works in pytest-only CI: no server import is forced.
    Deep-copy builtin containers and restore mutable containers in place so
    aliases are restored too; keep other values by reference.
    The shared rate limiter also needs its in-place configuration restored.
    """
    missing = object()
    snapshots = []

    def snapshot(module):
        values = {}
        for name in _SERVER_SERVE_CONFIG_GLOBALS:
            value = getattr(module, name, missing)
            values[name] = (
                value,
                copy.deepcopy(value)
                if isinstance(value, (dict, list, set, tuple))
                else value,
            )
        limiter = getattr(module, "_rate_limiter", None)
        limiter_config = {
            name: getattr(limiter, name)
            for name in ("requests_per_minute", "enabled")
            if hasattr(limiter, name)
        }
        snapshots.append(
            (
                module,
                values,
                limiter,
                limiter_config,
            )
        )

    class ServerImportObserver:
        def find_spec(self, fullname, path, target=None):
            if fullname != "rapid_mlx.server":
                return None
            for finder in sys.meta_path[sys.meta_path.index(self) + 1 :]:
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is not None:
                    spec = find_spec(fullname, path, target)
                    if spec is not None:
                        break
            else:
                return None
            if spec.loader is None:
                return None
            execute = spec.loader.exec_module

            def execute_and_snapshot(module):
                # Do not retain this test's snapshot closure on module.__loader__.
                spec.loader.exec_module = execute
                execute(module)
                snapshot(module)

            spec.loader.exec_module = execute_and_snapshot
            return spec

    server_module = sys.modules.get("rapid_mlx.server")
    if server_module is not None:
        snapshot(server_module)
    observer = ServerImportObserver()
    sys.meta_path.insert(0, observer)
    try:
        yield
    finally:
        if observer in sys.meta_path:
            sys.meta_path.remove(observer)
        for module, values, limiter, limiter_config in reversed(snapshots):
            for name, (original, value) in values.items():
                if original is missing:
                    module.__dict__.pop(name, None)
                else:
                    if isinstance(original, (dict, set)):
                        original.clear()
                        original.update(copy.deepcopy(value))
                        value = original
                    elif isinstance(original, list):
                        original[:] = copy.deepcopy(value)
                        value = original
                    setattr(module, name, value)
            for name, value in limiter_config.items():
                setattr(limiter, name, value)


@pytest.fixture
def isolated_server_model_state(monkeypatch):
    """Restore real load_model calls, including their in-place singleton writes.

    Opt in only where the real server loader runs: importing here keeps the
    optional server stack out of conftest import and unrelated unit tests.
    """
    from rapid_mlx import response_cache, server
    from rapid_mlx.routes.audio import _AUDIO_REGISTRATION_SENTINEL

    # Every global assigned by load_model, even on a partially failed load.
    for name in (
        "_engine",
        "_model_alias",
        "_model_name",
        "_model_path",
        "_served_model_name_set",
        "_default_max_tokens",
        "_default_max_tokens_is_explicit",
        "_tool_parser_instance",
        "_alias_recommended_sampling",
        "_generation_config_sampling",
        # Serving entrypoints/lifespan can also publish residency state.
        "_resident_memory_limit_bytes",
        "_resident_idle_ttl_seconds",
        "_resident_gpu_memory_utilization",
        "_primary_lazy_load",
        "_primary_idle_unload_seconds",
        "_prefix_cache_load_task",
        "_telemetry_model_served_state",
        "_telemetry_audio_model_served_state",
        "_telemetry_embedding_model_served_state",
        "_telemetry_rerank_model_served_state",
    ):
        monkeypatch.setattr(server, name, getattr(server, name))

    # Saving references alone cannot undo registry.add() or manager/lifecycle
    # mutations. Give the test its own registry and no pre-existing owners.
    monkeypatch.setattr(server, "_model_registry", type(server._model_registry)())
    monkeypatch.setattr(server, "_residency_manager", None)
    monkeypatch.setattr(server, "_primary_model_lifecycle", None)

    # _sync_config and the runtime-config publication overwrite fields on the
    # existing config object; preserve those fields without copying engines.
    cfg = server.get_config()
    for name, value in vars(cfg).items():
        monkeypatch.setattr(cfg, name, value)
    monkeypatch.setattr(cfg, "model_registry", server._model_registry)
    monkeypatch.setattr(cfg, "residency_manager", None)
    monkeypatch.setattr(cfg, "primary_model_lifecycle", None)
    monkeypatch.setattr(
        response_cache, "_response_cache", response_cache.ResponseCache(capacity=0)
    )

    # The loader's audio registration hook can append routes and stamp the app.
    monkeypatch.setattr(server.app.router, "routes", list(server.app.router.routes))
    monkeypatch.setattr(
        server.app,
        _AUDIO_REGISTRATION_SENTINEL,
        getattr(server.app, _AUDIO_REGISTRATION_SENTINEL, False),
        raising=False,
    )


@pytest.fixture(autouse=True)
def _isolate_admission_context():
    """A reservation made by a test must not enter the next test's ASGI task.

    Direct admission tests can intentionally leave a reservation outstanding.
    Restore both request-local ContextVars, including on assertion failure.
    Avoid importing the MLX engine in the pure-Python test lane.
    """
    engine_module = sys.modules.get("rapid_mlx.engine.batched")
    tokens = []
    if engine_module is not None:
        tokens = [
            (context, context.set(None))
            for context in (
                engine_module._admission_engine_context,
                engine_module._admission_token_context,
            )
        ]
    try:
        yield
    finally:
        for context, token in tokens:
            context.reset(token)
        # The engine may have been imported for the first time by this test;
        # then there was no prior value to restore, so clear it explicitly.
        engine_module = sys.modules.get("rapid_mlx.engine.batched")
        if engine_module is not None and not tokens:
            engine_module._admission_engine_context.set(None)
            engine_module._admission_token_context.set(None)


def _mlx_default_device_guard():
    """Undo ``mx.set_default_device`` so CPU-pinned code cannot leak to peers."""
    loaded = sys.modules.get("mlx.core")
    get_device = getattr(loaded, "default_device", None)
    before = get_device() if callable(get_device) else None
    yield
    mx = sys.modules.get("mlx.core")
    if mx is None or not callable(getattr(mx, "default_device", None)):
        return
    if not callable(getattr(mx, "set_default_device", None)):
        return
    if before is None:
        before = mx.gpu if mx.metal.is_available() else mx.cpu
    if mx.default_device() != before:
        mx.set_default_device(before)


@pytest.fixture(autouse=True)
def _idle_startup_progress():
    """Leave the process-wide startup tracker idle after every test.

    Lifespan tests can begin startup without reaching ``ready``; a live
    tracker would make later checked loads take the progress path.
    """
    yield
    from rapid_mlx.startup_progress import startup_progress

    startup_progress.__init__()


@pytest.fixture(autouse=True, scope="module")
def _restore_mlx_default_device_per_module():
    """Also cover module-scoped fixtures, which the per-test guard sees as baseline."""
    yield from _mlx_default_device_guard()


@pytest.fixture(autouse=True)
def _restore_mlx_default_device():
    yield from _mlx_default_device_guard()


@pytest.fixture(autouse=True)
def _reset_hub_guidance_latch():
    """Keep process-wide Hub guidance state isolated between every test."""
    try:
        from rapid_mlx import cli
    except ImportError:
        cli = None

    if cli is not None:
        _HUB_GUIDANCE_CLI_MODULES.add(cli)
    for loaded_cli in _HUB_GUIDANCE_CLI_MODULES:
        loaded_cli._hub_guidance_rendered = False
    yield
    for loaded_cli in _HUB_GUIDANCE_CLI_MODULES:
        loaded_cli._hub_guidance_rendered = False


@pytest.fixture(scope="session", autouse=True)
def _forbid_uninjected_posthog_default_post():
    """Fail the suite if a test sender reaches the production transport seam."""
    try:
        from rapid_mlx.telemetry import posthog_sender
    except ImportError:
        yield
        return

    calls: list[str] = []

    def forbidden(url: str, body: bytes, timeout: float) -> int:
        calls.append(url)
        raise AssertionError("tests must inject PostHogSender(post=...)")

    posthog_sender.default_post = forbidden
    yield
    _assert_no_uninjected_posthog_posts(calls)


def _reset_server_telemetry_latches() -> None:
    """Return the server's one-shot lifecycle telemetry latches to idle."""
    server_module = sys.modules.get("rapid_mlx.server")
    if server_module is None:
        return
    for name in (
        "_telemetry_model_served_state",
        "_telemetry_audio_model_served_state",
        "_telemetry_embedding_model_served_state",
        "_telemetry_rerank_model_served_state",
    ):
        setattr(server_module, name, "idle")


@pytest.fixture(autouse=True)
def _isolate_v2_telemetry_process_state(monkeypatch, tmp_path):
    """Keep telemetry state and lifecycle singletons isolated per test."""
    try:
        from rapid_mlx.telemetry import (
            build_gate,
            byom_funnel,
            consent_runtime,
            model_events,
            posthog_sender,
            server_start,
            state,
            track,
        )
    except ImportError:
        yield
        return

    process_home = Path.home()

    def telemetry_dir():
        # Module-local telemetry fixtures and individual tests sometimes use
        # HOME to exercise a specific filesystem shape. Preserve those
        # explicit overrides while keeping every other test away from the
        # process's real telemetry state.
        current_home = Path.home()
        if current_home != process_home:
            return current_home / ".rapid-mlx"
        return tmp_path / ".rapid-mlx"

    monkeypatch.setattr(state, "_default_telemetry_dir", telemetry_dir)
    posthog_sender._reset_for_tests()
    build_gate._reset_for_tests()
    track._reset_for_tests()
    model_events._reset_for_tests()
    server_start._reset_for_tests()
    consent_runtime._reset_runtime_state_for_tests()
    # The BYOM funnel context (ref_form, preflight) is a process singleton too.
    byom_funnel._reset_for_tests()
    # Server lane latches are process singletons too: a pending/emitted model
    # event from one test must not suppress the next test's lifecycle event.
    _reset_server_telemetry_latches()
    monkeypatch.setattr(posthog_sender, "install_atexit", lambda: None)
    yield
    # Reset explicitly (not via monkeypatch restore) so a latch set by this
    # test — even when it first imported the server — never outlives it.
    _reset_server_telemetry_latches()
    posthog_sender._reset_for_tests()
    track._reset_for_tests()
    model_events._reset_for_tests()
    server_start._reset_for_tests()
    consent_runtime._reset_runtime_state_for_tests()
    byom_funnel._reset_for_tests()


# One-time availability probe for the Apple-only ``mlx`` runtime. Nothing
# outside the standard library and pytest is imported at module scope because
# this file is also loaded by minimal CI jobs that install pytest alone.
#
# Snapshot the installed package before collection can place test doubles in
# ``sys.modules``. ``find_spec`` avoids importing mlx and keeps the minimal CI
# environment dependency-free.
_HAS_MLX = importlib.util.find_spec("mlx") is not None


# Environment variables that point at the host's real, machine-specific HF
# cache. Every non-opted-in test gets these redirected to a fresh ``tmp_path``
# so a developer machine's real ``~/.cache/huggingface`` (possibly hundreds of
# GB, or entirely empty) can never leak into, or be mutated by, a test. This is
# the core of the hermetic-cache guarantee: a host with a 400 GB cache and a
# host with none must produce identical results for every test that did not
# explicitly opt in. See the ``_hermetic_hf_and_config_dirs`` fixture.
#
# ``HF_HUB_OFFLINE`` is deliberately NOT listed here: it is a network-access
# toggle, not a cache-location knob. It is handled separately by the
# network-off half of the same fixture (``_install_hf_offline``), and tests
# such as ``tests/test_cli_offline_serve.py`` that exercise both values still
# win because a test-body ``monkeypatch`` call runs after the autouse fixture.
_HF_CACHE_ENV_VARS = ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE")

# Marker that opts a test back INTO network access (#2518). Every other test
# runs network-off: the Hugging Face hub is pinned offline and any socket
# connect to a non-loopback address fails immediately. ``real_hf_cache`` alone
# does NOT grant network access — a test that needs both marks both.
_NETWORK_OPT_IN_MARKER = "requires_network"


@pytest.fixture(scope="session")
def _pr_validate_gpu_tmp_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("pr-validate-gpu")


@pytest.fixture(autouse=True)
def _isolate_pr_validate_step_opt_outs(monkeypatch, _pr_validate_gpu_tmp_dir):
    """Isolate pr_validate operator settings from every test (#4984).

    ``PR_VALIDATE_NO_STRESS=1`` and friends are documented for the person
    running the validator, so they are inherited by its ``full_unit`` pytest
    subprocess. Tests that exercise the runner must see the default pipeline;
    a test that wants an opt-out sets it explicitly with ``monkeypatch``.
    Mocked ``StressE2EBenchStep().run`` calls must never block on or create
    the operator's shared GPU lock or write the real per-clone GPU cache.
    Tests needing other values can override these with ``monkeypatch``.
    """
    monkeypatch.setenv(
        "PR_VALIDATE_GPU_LOCK", str(_pr_validate_gpu_tmp_dir / "gpu.lock")
    )
    monkeypatch.setenv(
        "PR_VALIDATE_GPU_CACHE_DIR", str(_pr_validate_gpu_tmp_dir / "gpu-cache")
    )
    monkeypatch.delenv("PR_VALIDATE_NO_GPU_CACHE", raising=False)
    try:
        from scripts.pr_validate.context import STEP_OPT_OUT_ENV_VARS
    except ImportError:
        return
    for name in STEP_OPT_OUT_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _isolate_model_performance_registry():
    """Keep process-owned per-model ledgers isolated between unit tests."""
    try:
        from rapid_mlx.runtime.model_performance import (
            _reset_model_performance_registry_for_tests,
        )
    except ImportError:
        yield
        return

    _reset_model_performance_registry_for_tests()
    yield
    _reset_model_performance_registry_for_tests()


class HermeticNetworkAccessError(RuntimeError):
    """A hermetic (non-``requires_network``) test tried to reach the network.

    Deliberately NOT an ``OSError`` subclass: ``urllib3``/``httpcore``/
    ``asyncio`` retry or translate socket ``OSError``s, which would turn the
    guard into a slow, mislabelled ``ConnectionError``. A ``RuntimeError``
    passes straight through to the test with the offending address in it.
    """


def _is_local_address(address) -> bool:
    """True for loopback / unspecified IPs, ``localhost`` and AF_UNIX paths.

    Loopback is allowed because the unit suite legitimately starts in-process
    servers and connects to them; everything else is off-box by definition.
    """
    if not isinstance(address, tuple) or not address:
        # AF_UNIX path (str/bytes) or an exotic family — local IPC.
        return True
    host = address[0]
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if not isinstance(host, str):
        return True
    if host == "" or host.lower().rstrip(".") == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False  # any other hostname resolves off-box
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback or ip.is_unspecified


def _install_network_guard(monkeypatch, nodeid: str) -> None:
    """Fail fast on any non-loopback ``socket.connect`` for the current test.

    Same shape as pytest-socket's ``--allow-hosts=127.0.0.1`` mode, kept
    in-tree so the no-MLX CI lane needs no extra plugin. Patching the class
    attribute covers plain sockets, ``ssl.SSLSocket`` (it calls
    ``super().connect``), ``socket.create_connection`` (urllib / urllib3 /
    httpcore) and asyncio's ``sock_connect`` — i.e. every HTTP client the
    product uses, including the model mirror's ``urllib`` round-trips.
    """
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def _refuse(address) -> None:
        where = (
            f"{address[0]}:{address[1]}"
            if isinstance(address, tuple) and len(address) >= 2
            else repr(address)
        )
        raise HermeticNetworkAccessError(
            f"{nodeid} attempted a network connection to {where}. Unit tests "
            "are network-off by default (tests/conftest.py, #2518): stub the "
            "download / HTTP call, or mark the test "
            f"@pytest.mark.{_NETWORK_OPT_IN_MARKER} if it genuinely needs the "
            "network."
        )

    def _guarded_connect(self, address):
        if not _is_local_address(address):
            _refuse(address)
        return real_connect(self, address)

    def _guarded_connect_ex(self, address):
        if not _is_local_address(address):
            _refuse(address)
        return real_connect_ex(self, address)

    _guarded_connect._hermetic_network_guard = True
    _guarded_connect_ex._hermetic_network_guard = True
    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_connect_ex)


def _hf_offline_from_env() -> bool:
    """``huggingface_hub.constants._is_true`` semantics for the offline switches."""
    raw = os.environ.get("HF_HUB_OFFLINE") or os.environ.get("TRANSFORMERS_OFFLINE")
    return raw is not None and raw.lower() in {"1", "on", "yes", "true"}


# Capture before any test can import the hub under a patched environment.
_ORIGINAL_HF_OFFLINE_ENV = os.environ.get("HF_HUB_OFFLINE")
_ORIGINAL_HF_OFFLINE = _hf_offline_from_env()
if importlib.util.find_spec("huggingface_hub") is not None:
    from huggingface_hub.constants import HF_HUB_CACHE as _ORIGINAL_HF_CACHE
else:
    _ORIGINAL_HF_CACHE = None


@pytest.fixture(scope="module")
def original_hf_settings():
    """Process-original hub settings for module-scoped tokenizer loading."""
    return _ORIGINAL_HF_OFFLINE_ENV, _ORIGINAL_HF_OFFLINE, _ORIGINAL_HF_CACHE


def _reset_hf_sessions() -> None:
    """Drop huggingface_hub's cached HTTP session(s), if the hub is loaded.

    huggingface_hub < 1.0 binds its ``OfflineAdapter`` when a (per-thread,
    cached) ``requests`` session is created, so flipping the offline constant
    only takes effect on a fresh session. 1.x checks the constant on every
    request instead and has no ``reset_sessions``; nothing to do there.
    """
    hf_http = sys.modules.get("huggingface_hub.utils._http")
    reset = getattr(hf_http, "reset_sessions", None)
    if reset is not None:
        reset()


def _install_hf_offline(monkeypatch, request) -> None:
    """Pin the Hugging Face hub offline for the current test.

    Two layers, because ``huggingface_hub.constants`` snapshots
    ``HF_HUB_OFFLINE`` from the environment ONCE at import time (see
    ``scripts/kv_quant_quality_gate.py::_enable_hf_offline`` for the same
    fix in the product tooling):

    * ``HF_HUB_OFFLINE=1`` in the environment — read by the product's own
      offline switch (``cli._offline_hub_mode_active``) and by a hub imported
      for the first time during the test.
    * ``huggingface_hub.constants.HF_HUB_OFFLINE = True`` when the hub is
      already imported — ``is_offline_mode()`` reads it at request time, so
      every hub HTTP call raises ``OfflineModeIsEnabled`` and
      ``snapshot_download`` / ``hf_hub_download`` of an uncached repo raise
      ``LocalEntryNotFoundError`` immediately instead of downloading.
    """
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    hf_constants = sys.modules.get("huggingface_hub.constants")
    if hf_constants is not None and hasattr(hf_constants, "HF_HUB_OFFLINE"):
        monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)
    _reset_hf_sessions()
    # Run before ``monkeypatch`` undoes the constant, so no offline-bound
    # session (hub < 1.0) outlives this test.
    request.addfinalizer(_reset_hf_sessions)


def _sync_hf_offline_with_env(monkeypatch) -> None:
    """For ``requires_network`` tests: make the hub constant mirror the env.

    A previous hermetic test may have been the first to import the hub while
    ``HF_HUB_OFFLINE=1`` was set, freezing the constant to ``True`` for the
    whole session. Re-derive it from the (unpatched) environment so an opted-in
    test sees the host's real offline setting.
    """
    hf_constants = sys.modules.get("huggingface_hub.constants")
    if hf_constants is not None and hasattr(hf_constants, "HF_HUB_OFFLINE"):
        monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", _hf_offline_from_env())
    _reset_hf_sessions()


# RAPID_MLX_* env vars that name a config/data directory on the real host.
# Isolating them alongside the HF cache keeps state that lives in the user's
# home (``~/.rapid-mlx/``, community-bench roots, the DDTree draft mirror)
# out of the test run. All are already allowlisted as non-routing config knobs
# in ``tests/test_no_out_of_band_routing.py`` (``ALLOWED_RAPID_MLX_ENV_VARS``);
# this fixture only *points* them at a temp dir, it never selects a route.
#
# Readers, for reference (all read ``os.environ`` at call time, so a run-time
# override takes effect):
#   * ``RAPID_MLX_STATE_DIR``  — ``rapid_mlx/first_run.py::_state_dir``
#   * ``RAPID_MLX_HOME``       — ``rapid_mlx/community_bench/*``
#   * ``RAPID_MLX_DDTREE_PATCH_CACHE`` — ``rapid_mlx/speculative/ddtree/runtime.py``
#   * ``RAPID_MLX_CONFIG_HOME`` — allowlisted; no current reader, kept for parity
_RAPID_MLX_DIR_ENV_VARS = (
    "RAPID_MLX_STATE_DIR",
    "RAPID_MLX_HOME",
    "RAPID_MLX_DDTREE_PATCH_CACHE",
    "RAPID_MLX_CONFIG_HOME",
)

_AGENT_CONFIG_HOME_ENV_VARS = ("CODEX_HOME", "HERMES_HOME", "DSH_HOME")


@pytest.fixture(autouse=True)
def _isolate_user_aliases(tmp_path, monkeypatch):
    """Start with no user aliases, regardless of the inherited environment.

    Alias tests can select their own file after this fixture runs. Leave the
    default absent so reads exercise the real empty-store behavior.
    """
    monkeypatch.setenv(
        "RAPID_MLX_USER_ALIASES_FILE", str(tmp_path / "user-aliases.json")
    )


@pytest.fixture(autouse=True)
def _isolate_mcp_config_env(monkeypatch):
    """Server lifespans must not initialize the operator's MCP connectors."""
    monkeypatch.delenv("RAPID_MLX_MCP_CONFIG", raising=False)
    monkeypatch.delenv("VLLM_MLX_MCP_CONFIG", raising=False)


@pytest.fixture(autouse=True)
def _isolate_version_check_cache(tmp_path, monkeypatch):
    """Serve notices must not depend on the operator's cached update status."""
    from rapid_mlx import _version_check

    monkeypatch.setattr(
        _version_check, "_cache_path", lambda: tmp_path / "version_check.json"
    )


@pytest.fixture(autouse=True)
def _isolate_agent_profile_registry(tmp_path, monkeypatch):
    """Keep lazy profile loads and explicit reloads off the real user overlay.

    Patch only the registry's Path constructor: changing HOME globally would
    interfere with explicit real-cache tests and lazy HF imports. Tests with
    a temporary HOME still exercise user-profile discovery at their own path.
    This also covers load_profiles imported by tests during collection.
    Minimal-dependency CI lanes run without PyYAML; there is no registry to
    isolate in that environment.
    """
    try:
        from rapid_mlx import agents
    except ImportError:
        return

    user_profiles = Path.home() / ".rapid-mlx" / "agents"

    def isolated_path(value):
        path = Path(value)
        return tmp_path / "agent-profiles" if path == user_profiles else path

    monkeypatch.setattr(agents, "_PROFILES", {})
    monkeypatch.setattr(agents, "_LOADED", False)
    monkeypatch.setattr(agents, "Path", isolated_path)


@pytest.fixture(autouse=True)
def _hermetic_hf_and_config_dirs(tmp_path, monkeypatch, request):
    """Isolate every test from the host's real HF cache and config dirs.

    Sets ``HF_HOME`` / ``HF_HUB_CACHE`` / ``TRANSFORMERS_CACHE`` and the
    machine-specific ``RAPID_MLX_*`` data dirs to a fresh per-test ``tmp_path``
    so no test accidentally reads (or writes) the host's real cache or state
    unless it deliberately opts in. This makes the no-MLX unit suite
    deterministic across machines: a box with a 400 GB ``~/.cache/huggingface``
    and a fresh Linux CI runner with none now run every non-opted-in test
    against the same empty cache.

    Network-off by default (#2518): an empty per-test cache turned every
    latent ``load_model`` / ``snapshot_download`` into a real download — on
    hosted CI that pulled ``Qwen3.5-9B-4bit`` once per leaking test and kept
    the no-MLX lane busy for ~20 min. So the same fixture also pins the
    Hugging Face hub offline (``HF_HUB_OFFLINE=1`` plus the already-imported
    ``huggingface_hub.constants.HF_HUB_OFFLINE``) and fails any non-loopback
    ``socket.connect`` immediately with ``HermeticNetworkAccessError`` naming
    the test and the address. See ``_install_hf_offline`` /
    ``_install_network_guard``.

    Opt-ins (registered below, both must be reviewed):
      * ``@pytest.mark.real_hf_cache`` — use the host's real cache. A handful
        of integration tests legitimately probe it (scan the repo index for a
        real ``models--*`` layout, load real weights for a tokenizer/grammar
        file). It does NOT grant network access: a cached checkpoint loads
        fine offline, and an uncached one fails fast instead of downloading.
      * ``@pytest.mark.requires_network`` — disarm the network guard. Nothing
        in the unit suite needs it today; a test that genuinely does must
        say so here rather than depend on the runner's connectivity.
    Every OTHER test — including one that used to read the real cache
    (``test_doctor_env_health.py::test_huge_hf_cache_marks_warn``, made hermetic
    by mocking ``_hf_cache_dir`` / ``_dir_size_gb``) — is hermetic by default.

    Compatibility:
      * Tests that already manipulate these vars via ``monkeypatch`` in their
        own body simply override this fixture (test-body calls win; ``tmp_path``
        and the autouse fixture's values are torn down together). That includes
        ``HF_HUB_OFFLINE``: ``tests/test_cli_offline_serve.py`` sets it to
        ``"1"`` / ``""`` per test to drive the product's offline switch either
        way, and a test that mocks the downloader and wants the product's
        ONLINE path simply ``delenv``s it — the socket guard still stands.
      * The existing ``scheduler_config_stub`` fixture (NOT autouse) and the
        ``_reset_global_parser_state_after_each_test`` autouse fixture are
        unaffected — they never read HF / RAPID_MLX dirs.
      * Legacy ``HUGGINGFACE_HUB_CACHE`` (pre-``HF_HUB_CACHE`` spelling) is left
        alone; no codebase reader uses it and ``test_release_check_random.py``
        toggles it itself.
      * Loopback / AF_UNIX sockets stay open: in-process test servers, uvicorn
        on ``127.0.0.1``, asyncio self-pipes and ``HF_ENDPOINT=http://127.0.0.1``
        stubs all keep working.
    """
    if request.node.get_closest_marker(_NETWORK_OPT_IN_MARKER) is not None:
        _sync_hf_offline_with_env(monkeypatch)
    else:
        _install_hf_offline(monkeypatch, request)
        _install_network_guard(monkeypatch, request.node.nodeid)

    # Application state is independent of the HF cache opt-in. A test that
    # reads real cached weights must still never read or mutate the developer's
    # first-run/config/bench state under ~/.rapid-mlx. Telemetry's shared state
    # root is isolated by ``_isolate_v2_telemetry_process_state`` above without
    # changing HOME, so lazy HF/Transformers imports keep the documented real
    # cache when a test opts in with ``real_hf_cache``.
    for var in _RAPID_MLX_DIR_ENV_VARS:
        monkeypatch.setenv(var, str(tmp_path / var.lower()))

    for var in _AGENT_CONFIG_HOME_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    if request.node.get_closest_marker("real_hf_cache"):
        yield
        return

    # NB: do NOT ``mkdir`` the target. Several tests assert their ``tmp_path``
    # is left empty (e.g. ``test_community_bench_upload.py`` asserts
    # ``not list(tmp_path.glob("*"))``), and every reader resolves the cache
    # path lazily and tolerates a non-existent dir. Pointing the env at a
    # not-yet-created path is exactly right for hermeticity.
    #
    # Real huggingface hub layout: ``HF_HOME`` is the base, and the download
    # cache lives at ``<HF_HOME>/hub``. Pointing both at the SAME dir is wrong
    # (the hub looks for ``<HF_HUB_CACHE>/models--*`` nested under it), so we
    # mirror the real ``HF_HOME=<base>`` + ``HF_HUB_CACHE=<base>/hub`` split.
    hf_home = tmp_path / "hf-home"
    hf_hub_cache = hf_home / "hub"
    for var in _HF_CACHE_ENV_VARS:
        if var == "HF_HOME":
            monkeypatch.setenv(var, str(hf_home))
        elif var == "HF_HUB_CACHE":
            monkeypatch.setenv(var, str(hf_hub_cache))
        else:  # TRANSFORMERS_CACHE
            monkeypatch.setenv(var, str(hf_hub_cache))

    # Hermeticity for hub *readers*, not just env readers. huggingface_hub
    # snapshots several of these paths into module constants at import time
    # (``huggingface_hub.constants.HF_HUB_CACHE`` / ``HF_HOME`` and
    # ``huggingface_hub.file_download.HF_HUB_CACHE``) and many callers
    # (``scan_cache_dir``, ``snapshot_download``, ``try_to_load_from_cache``,
    # and every default ``cache_dir=...`` path) read those constants — NOT
    # ``os.environ`` — so a bare ``setenv`` still leaks the host cache to them.
    # Patch the constants in place so the whole huggingface_hub surface sees the
    # same temp layout. Guard by ``sys.modules.get`` because ``mock_hf_env`` /
    # network markers import hub lazily and ``huggingface_hub`` may not be
    # loaded yet for a given test.
    for modname in (
        "huggingface_hub",
        "huggingface_hub.constants",
        "huggingface_hub.file_download",
    ):
        mod = sys.modules.get(modname)
        if mod is None:
            continue
        for attr, val in (
            ("HF_HOME", str(hf_home)),
            ("HF_HUB_CACHE", str(hf_hub_cache)),
            ("HUGGINGFACE_HUB_CACHE", str(hf_hub_cache)),
        ):
            if hasattr(mod, attr):
                monkeypatch.setattr(mod, attr, val)

    yield


@pytest.fixture
def hub_online_env(monkeypatch):
    """Simulate the product's ONLINE hub mode for a test that mocks the fetch.

    The hermetic default exports ``HF_HUB_OFFLINE=1``, which the product's own
    switch (``cli._offline_hub_mode_active``) honours: ``_ensure_model_downloaded``
    and the ``chat`` / ``/model`` gates then refuse an uncached model up front
    instead of walking the download path. A test that asserts on that path
    (disk gate called, resolved sha pinned, confirm prompt shown, ...) with the
    downloader stubbed requests this fixture so it keeps testing what it says.

    The network guard is NOT disarmed: the hub constant stays offline and
    non-loopback sockets still fail fast, so every real fetch must be stubbed.
    Use ``@pytest.mark.requires_network`` for genuine network access instead.
    """
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)


@pytest.fixture
def hub_pinned_snapshot_stub(monkeypatch):
    """Keep a mocked Hub snapshot test on its Hub path, without R2 traffic."""
    monkeypatch.setattr(
        "rapid_mlx._mirror.download_with_mirror_fallback",
        lambda *_args, **_kwargs: False,
    )


_SCRIPT_ONLY_MODULES = {"regression_suite.py"}
"""Files inside ``tests/`` that define ``test_*`` symbols but are
actually standalone scripts invoked by the doctor harness via
subprocess against a live server (see
``rapid_mlx/doctor/checks/api.py``). pytest must not run them as
unit tests — every call would fail with ``URLError`` and the
diff-aware ``targeted_tests`` step in ``scripts/pr_validate``
would flag any newly-added test in such a file as a regression.

The marker lives in conftest (loaded only by pytest) so the
script modules themselves don't take a runtime ``import pytest``
dependency (pytest is dev-only; codex R3 closure)."""


@pytest.fixture
def scheduler_config_stub(monkeypatch):
    """Exercise scheduler wiring without importing the Apple-only runtime."""
    import importlib.machinery
    import importlib.util
    import sys
    import types

    turboquant_was_loaded = "rapid_mlx.turboquant" in sys.modules
    if importlib.util.find_spec("mlx") is None:
        # Import the server/tool-parser surface before installing the narrow
        # array shim, otherwise optional-dependency discovery could mistake
        # the shim for a complete MLX runtime.
        import numpy as np

        import rapid_mlx.server  # noqa: F401

        mlx = types.ModuleType("mlx")
        mlx.__path__ = []
        mlx.__spec__ = importlib.machinery.ModuleSpec("mlx", loader=None)
        mlx_core = types.ModuleType("mlx.core")
        mlx_core.__spec__ = importlib.machinery.ModuleSpec("mlx.core", loader=None)
        mlx_core.array = np.array
        mlx_core.float16 = np.float16
        mlx.core = mlx_core
        monkeypatch.setitem(sys.modules, "mlx", mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", mlx_core)

    scheduler = types.ModuleType("rapid_mlx.scheduler")

    class SchedulerConfig:
        def __init__(self, **kwargs):
            self.enable_prefix_cache = True
            self.hybrid_cache_entries = 0
            self.non_trimmable_exact_prefix_reuse = False
            self.enable_mtp = False
            self.spec_decode = "none"
            self.__dict__.update(kwargs)
            if self.enable_mtp:
                self.spec_decode = "mtp"

    scheduler.SchedulerConfig = SchedulerConfig
    monkeypatch.setitem(sys.modules, "rapid_mlx.scheduler", scheduler)
    yield SchedulerConfig
    if not turboquant_was_loaded:
        sys.modules.pop("rapid_mlx.turboquant", None)


def _called_while_importing_the_server_module() -> bool:
    """True when the current call stack is ``rapid_mlx.server``'s own import."""
    import sys

    frame = sys._getframe(1)
    while frame is not None:
        if (
            frame.f_code.co_name == "<module>"
            and frame.f_globals.get("__name__") == "rapid_mlx.server"
        ):
            return True
        frame = frame.f_back
    return False


@contextlib.contextmanager
def server_app_state_isolated():
    """Undo, on exit, what the enclosed code did to Starlette app state.

    The first request through an app builds its middleware stack, after which
    ``add_middleware`` raises. On exit every middleware registered inside the
    block is removed from its app, and that app's built stack is discarded;
    the process-global ``rapid_mlx.server.app`` is always left un-started.

    What the server module installs while it is being imported is part of
    the app and is kept, including when that first import happens inside the
    block.
    """
    import sys

    try:
        from starlette.applications import Starlette
    except ImportError:  # pragma: no cover - starlette is a core dependency
        yield
        return

    added: list[tuple[object, object]] = []
    original = Starlette.add_middleware

    def _recording_add_middleware(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if not _called_while_importing_the_server_module():
            # Starlette prepends, so the new entry is the first one.
            added.append((self, self.user_middleware[0]))

    Starlette.add_middleware = _recording_add_middleware
    try:
        yield
    finally:
        Starlette.add_middleware = original
        for owner, entry in added:
            owner.user_middleware[:] = [
                m for m in owner.user_middleware if m is not entry
            ]
            # A stack built with that entry must not outlive it.
            owner.middleware_stack = None
        # Tests swap in stand-in modules and stand-in ``app`` objects; only
        # a real Starlette application has a started state to reset.
        app = getattr(sys.modules.get("rapid_mlx.server"), "app", None)
        if isinstance(app, Starlette):
            app.middleware_stack = None


@pytest.fixture(autouse=True)
def _unstart_global_server_app_after_each_test():
    """Keep the process-global FastAPI app configurable across tests.

    Without this, any test that drives the real ``serve`` path (which
    configures CORS on ``rapid_mlx.server.app``) fails whenever an earlier
    test in the same process sent a request through that app.
    """
    with server_app_state_isolated():
        yield


@pytest.fixture(autouse=True)
def _reset_global_parser_state_after_each_test():
    """Keep the process-global parser state hermetic across tests.

    Effective parser resolution reads TWO process-global sources (see
    ``rapid_mlx/routes/models.py`` ``effective_parsers_for``): the
    ``ServerConfig`` singleton (``cfg.tool_call_parser``) AND the
    ``rapid_mlx.server`` module-level ``_tool_call_parser`` fallback. Several
    suites mutate either one directly and never restore it:

    * ``test_orphan_tool_validation`` / ``test_r12_reasoning_sanitizer_required``
      do ``reset_config(); cfg.tool_call_parser = "hermes"``.
    * ``test_capabilities_field`` does ``server._tool_call_parser = "hermes"``
      by *direct assignment* (not ``monkeypatch``), so nothing restores it.

    Either leak bleeds into a later test that reads the resolved parser under a
    given collection order — most visibly
    ``test_routes.py::TestModelsRoutes::test_retrieve_unknown_id_keeps_baseline_shape``,
    whose unknown-id baseline expects the resolved ``tool_call_parser`` to be
    ``None``. Pinning ``cfg.tool_call_parser=None`` in that test is not enough:
    resolution then falls through to the ``server`` module global. That was a
    real order-dependent flake (green in isolation, red in the full suite).

    Reset BOTH sources to their module defaults after every test. Both resets
    are cheap, and every suite that needs specific parser state sets it up at
    the start of each test (or via ``monkeypatch``), so a teardown reset is
    compatible.
    """
    yield

    # Reset only the parser state a test actually loaded. Guarding on
    # ``sys.modules`` (a) skips work for a module no test imported — it cannot
    # have leaked — and (b) avoids importing ``rapid_mlx.server`` here, which
    # pulls ``uvicorn``: the lightweight "no-MLX" CI test job does not install
    # it, so an unconditional import ERRORs every test's teardown.
    import sys

    _config_mod = sys.modules.get("rapid_mlx.config.server_config")
    if _config_mod is not None:
        _config_mod.reset_config()

    _server = sys.modules.get("rapid_mlx.server")
    if _server is not None:
        _server._tool_call_parser = None
        _server._reasoning_parser = None
        _server._reasoning_parser_name = None


class _ServerURLOptIn(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.integration_server_opt_in = bool(values)


def pytest_addoption(parser):
    """Add custom command line options."""
    parser.addoption(
        "--server-url",
        action=_ServerURLOptIn,
        default="http://localhost:8000",
        help="URL of the Rapid-MLX server for integration tests",
    )
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Run slow tests that require model loading",
    )


def pytest_configure(config):
    """Configure custom markers."""
    _normalize_inherited_signal_dispositions()
    config.addinivalue_line(
        "markers", "slow: mark test as slow (requires model loading)"
    )
    config.addinivalue_line(
        "markers",
        "integration: mark test as integration test (requires running server)",
    )
    config.addinivalue_line(
        "markers",
        "property: hermetic Hypothesis property-based test (see tests/property/)",
    )
    config.addinivalue_line(
        "markers",
        "real_hf_cache: opt a test into using the host's real HF cache, "
        "bypassing the cache redirection of the hermetic autouse "
        "``_hermetic_hf_and_config_dirs`` fixture (the network guard still "
        "applies). Use only when a test genuinely needs the real cache; "
        "review every use. See that fixture's docstring.",
    )
    config.addinivalue_line(
        "markers",
        f"{_NETWORK_OPT_IN_MARKER}: opt a test into real network access, "
        "disarming the network-off guard of the hermetic autouse "
        "``_hermetic_hf_and_config_dirs`` fixture (HF_HUB_OFFLINE + "
        "non-loopback socket refusal, #2518). Use only for a genuine "
        "integration test; review every use.",
    )
    config.addinivalue_line(
        "markers",
        "requires_mlx: mark a test that imports or otherwise needs mlx; it is "
        "auto-skipped on the no-MLX CI leg (see _HAS_MLX in this module and the "
        "auto-skip in ``pytest_collection_modifyitems``). Deliberately NOT in "
        "the addopts ``-m`` default, so local dev still runs these when mlx is "
        "present.",
    )


def pytest_collection_modifyitems(config, items):
    """Skip slow tests unless --run-slow is passed."""
    if not config.getoption("--run-slow"):
        skip_slow = pytest.mark.skip(reason="Need --run-slow option to run")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)

    # Skip integration tests unless server URL is explicitly provided
    if not getattr(config.option, "integration_server_opt_in", False):
        skip_integration = pytest.mark.skip(
            reason="Integration tests require --server-url"
        )
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(skip_integration)

    # Skip items inside script-only modules (regression_suite.py etc.)
    # — see ``_SCRIPT_ONLY_MODULES`` above. ``pytest_ignore_collect`` is
    # not called when the file is named explicitly on the command line
    # (which is exactly what ``scripts/pr_validate`` does for diff-
    # adjacent files), so the skip has to happen post-collection.
    skip_script_only = pytest.mark.skip(
        reason="Standalone script — runs as subprocess via doctor harness, "
        "not pytest. See tests/conftest.py::_SCRIPT_ONLY_MODULES."
    )
    for item in items:
        if item.path.name in _SCRIPT_ONLY_MODULES:
            item.add_marker(skip_script_only)

    # The ``requires_mlx`` auto-skip: on a host where mlx is missing (the
    # Linux no-MLX CI leg), any test marked ``requires_mlx`` is skipped. This
    # is what lets a CI step run the whole suite and have mlx-bound tests drop
    # out on their own instead of being hand-curated into an exclusion roster.
    #
    # Guard on ``not _HAS_MLX`` so a dev machine WITH mlx (i.e. the current
    # host, or the Apple leg) runs these tests normally — the marker only bites
    # when mlx genuinely cannot be imported. We run this in
    # ``pytest_collection_modifyitems`` rather than an autouse fixture so the
    # collection-time marker is seen regardless of how a test is parametrized
    # or discovered, and the skip reason reads ``requires mlx``.
    #
    # NOTE: this skip only rescues tests/modules that COLLECT successfully.
    # A module that does an unguarded top-level ``import mlx`` fails at
    # collection time (before modifyitems), which a marker cannot prevent — that
    # is exactly the shape the contract test tests/test_no_mlx_marker_contract.py
    # polices on the no-MLX leg.
    if not _HAS_MLX:
        skip_no_mlx = pytest.mark.skip(
            reason="requires mlx (not installed on this host)"
        )
        for item in items:
            if "requires_mlx" in item.keywords:
                item.add_marker(skip_no_mlx)


def _is_native_mlx_stream_runtime(mx):
    """Reject import stubs and patched APIs before calling any stream function."""
    return (
        isinstance(mx, ModuleType)
        and isinstance(
            getattr(getattr(mx, "__spec__", None), "loader", None),
            importlib.machinery.ExtensionFileLoader,
        )
        and all(
            isinstance(getattr(mx, name, None), type)
            and getattr(mx, name).__module__ == "mlx.core"
            for name in ("Stream", "ThreadLocalStream")
        )
        and all(
            callable(getattr(mx, name, None))
            and (
                isinstance(getattr(mx, name), BuiltinFunctionType)
                or (
                    type(getattr(mx, name)).__module__ == "nanobind"
                    and type(getattr(mx, name)).__name__ == "nb_func"
                )
            )
            for name in (
                "default_device",
                "default_stream",
                "set_default_stream",
                "new_stream",
                "new_thread_local_stream",
                "synchronize",
            )
        )
    )


_NATIVE_MLX_STREAM_RUNTIME = None
_MLX_STREAM_APIS = (
    "Stream",
    "ThreadLocalStream",
    "default_device",
    "default_stream",
    "set_default_stream",
    "new_stream",
    "new_thread_local_stream",
    "synchronize",
)


def _capture_native_mlx_stream_runtime(module):
    """Retain extension APIs before importing tests can monkeypatch them."""
    global _NATIVE_MLX_STREAM_RUNTIME
    try:
        if _NATIVE_MLX_STREAM_RUNTIME is None and _is_native_mlx_stream_runtime(module):
            _NATIVE_MLX_STREAM_RUNTIME = SimpleNamespace(
                module=module,
                **{name: getattr(module, name) for name in _MLX_STREAM_APIS},
            )
    except Exception:
        # Import stubs may raise even during attribute lookup.
        pass


class _MlxStreamImportObserver:
    def find_spec(self, fullname, path, target=None):
        if fullname != "mlx.core" or _NATIVE_MLX_STREAM_RUNTIME is not None:
            return None
        for finder in sys.meta_path[sys.meta_path.index(self) + 1 :]:
            find_spec = getattr(finder, "find_spec", None)
            spec = find_spec(fullname, path, target) if find_spec else None
            if spec is not None:
                break
        else:
            return None
        if not isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
            return spec
        execute = spec.loader.exec_module

        def execute_and_capture(module):
            spec.loader.exec_module = execute
            execute(module)
            _capture_native_mlx_stream_runtime(module)

        spec.loader.exec_module = execute_and_capture
        return spec


# Observe collection-time imports too, without forcing MLX onto no-Metal hosts.
_capture_native_mlx_stream_runtime(sys.modules.get("mlx.core"))
sys.meta_path.insert(0, _MlxStreamImportObserver())


def _get_native_mlx_stream_runtime():
    return _NATIVE_MLX_STREAM_RUNTIME


def _repair_mlx_generation_streams():
    """Replace foreign-thread streams at test boundaries without importing MLX.

    A snapshot can already contain a dead worker's stream. Probe usability on
    this thread instead, preserving valid streams and intentional test changes.
    """

    def foreign_stream(stream):
        if not isinstance(stream, (mx.Stream, mx.ThreadLocalStream)):
            return False
        try:
            mx.synchronize(stream)
        except RuntimeError as exc:
            message = str(exc)
            return (
                message.startswith("There is no Stream")
                and "in current thread" in message
            )
        except Exception:
            # An inconclusive probe must never turn test doubles into failures.
            return False
        return False

    try:
        mx = _get_native_mlx_stream_runtime()
        if mx is None:
            return
        device = mx.default_device()
        if foreign_stream(mx.default_stream(device)):
            # set_default_stream requires Stream, not ThreadLocalStream.
            mx.set_default_stream(mx.new_stream(device))
        for name in (
            "mlx_lm.generate",
            "mlx_vlm.generate",
            "rapid_mlx.models.mlx_vlm_vendored.generate.common",
        ):
            module = sys.modules.get(name)
            if module is not None and foreign_stream(
                getattr(module, "generation_stream", None)
            ):
                module.generation_stream = mx.new_thread_local_stream(device)
    except Exception:
        # Boundary cleanup is best effort, including API lookup/allocation.
        # Tests may still have their patches installed during fixture teardown.
        return


@pytest.fixture(scope="module")
def preserve_mlx_generation_streams():
    """Repair again after dependent module executors have joined."""
    _repair_mlx_generation_streams()
    try:
        yield
    finally:
        _repair_mlx_generation_streams()


@pytest.fixture(autouse=True)
def _repair_mlx_generation_streams_per_test():
    """Repair before every test, even if an earlier module snapshot was stale."""
    _repair_mlx_generation_streams()
    try:
        yield
    finally:
        _repair_mlx_generation_streams()


@pytest.fixture(scope="session")
def server_url(request):
    """Get server URL from command line."""
    return request.config.getoption("--server-url")


@pytest.fixture
def deterministic_apc_host_memory(monkeypatch):
    """Pin the host-memory inputs that gate APC exact-cache admission.

    ``APCManager._make_room`` admits an entry only when ``_memory_headroom()``
    is large enough, and that headroom is read from live host state: free RAM
    (``_free_ram_bytes``), the Metal working set captured at construction
    (``_metal_working_set_bytes``), and the process-wide MLX active/cache
    counters. On a loaded host the real values refuse admission and unrelated
    tests fail. Tests that exercise low-memory behavior still monkeypatch their
    own values after this fixture runs, which overrides these defaults.
    """
    from rapid_mlx.models.mlx_vlm_vendored import apc

    real_mx = apc.mx

    class _PinnedMemoryMx:
        def __getattr__(self, name):
            return getattr(real_mx, name)

        @staticmethod
        def get_active_memory():
            return 0

        @staticmethod
        def get_cache_memory():
            return 0

    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 256 << 30)
    monkeypatch.setattr(apc, "_metal_working_set_bytes", lambda: 64 << 30)
    monkeypatch.setattr(apc, "mx", _PinnedMemoryMx())


@pytest.fixture
def clean_doctor_runtime_state(monkeypatch):
    """Reset every doctor runtime selection and probe cache around a test."""
    from rapid_mlx.doctor import env_health

    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr(env_health, "_SELECTED_RUNTIME", None)
    monkeypatch.setattr(env_health, "_SELECTED_SERVER_RUNTIME", False)
    monkeypatch.setattr(env_health, "_RUNTIME_SELECTION_DONE", False)
    monkeypatch.setattr(env_health, "_DOCTOR_DEADLINE", None)
    env_health._RUNTIME_CONTEXTS.clear()
    env_health._RUNTIME_DISTRIBUTION_CACHE.clear()
    env_health._RUNTIME_PROBE_CACHE.clear()
    env_health._RUNTIME_PROBE_TIMEOUTS.clear()
    env_health._RUNTIME_IMPORT_CACHE.clear()
    env_health._RUNTIME_IMPORT_OUTCOMES.clear()
    env_health._RUNTIME_IMPORT_TIMEOUTS.clear()

    yield

    env_health._RUNTIME_CONTEXTS.clear()
    env_health._RUNTIME_DISTRIBUTION_CACHE.clear()
    env_health._RUNTIME_PROBE_CACHE.clear()
    env_health._RUNTIME_PROBE_TIMEOUTS.clear()
    env_health._RUNTIME_IMPORT_CACHE.clear()
    env_health._RUNTIME_IMPORT_OUTCOMES.clear()
    env_health._RUNTIME_IMPORT_TIMEOUTS.clear()


@pytest.fixture(autouse=True)
def _telemetry_tests_run_off_the_build_machine(request, monkeypatch):
    """Telemetry tests assert the consent logic, not the machine they run on.

    The engine treats ``DO_NOT_TRACK`` and any CI marker (``CI``,
    ``GITHUB_ACTIONS``, ...) as a kill switch, so on a CI runner every
    "enabled after consent" assertion would be a false negative. Clear those
    variables for the telemetry test modules only — other tests may
    legitimately branch on ``CI``. Mirrors the Desktop test target's
    ``.pinnedTelemetryEnvironment`` trait.
    """
    if "test_telemetry" not in request.node.fspath.basename:
        return
    from rapid_mlx.telemetry.state import CI_ENV_VARS, DO_NOT_TRACK_ENV

    for name in (DO_NOT_TRACK_ENV, *CI_ENV_VARS):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def isolate_default_external_model_roots(monkeypatch):
    """Never discover the host's model folders in tests."""
    monkeypatch.setattr("rapid_mlx.model_aliases.DEFAULT_EXTERNAL_MODEL_ROOTS", ())
    monkeypatch.delenv("RAPID_MLX_EXTRA_MODEL_ROOTS", raising=False)


@pytest.fixture(autouse=True)
def _disable_update_refresh_threads(request, monkeypatch):
    if not request.node.module.__name__.endswith("test_update_refresh"):
        from rapid_mlx import update_refresh

        monkeypatch.setattr(update_refresh, "start", lambda **_kwargs: False)


@pytest.fixture(autouse=True)
def agent_discovery_defaults(request, monkeypatch):
    """Unit tests never discover host servers or probe the host's default port.

    Discovery tests opt into synthetic processes/readiness explicitly. Return
    the original scanner for tests of its parsing, with psutil patched there.
    The subprocess regression intentionally exercises the real host boundary.
    """
    if request.node.path.name == "test_agent_setup_discovery_e2e.py":
        return
    try:
        from rapid_mlx.agents import server_discovery
    except ImportError:
        # Minimal-dependency CI lanes (no PyYAML) cannot import the agents
        # package at all, so nothing there can reach discovery either.
        return

    scan_servers = server_discovery.scan_servers
    monkeypatch.setattr(server_discovery, "scan_servers", lambda: [])
    monkeypatch.setattr(
        server_discovery, "_default_endpoint_ready", lambda: (False, False)
    )
    return scan_servers


@pytest.fixture
def agent_setup_host(tmp_path, monkeypatch, agent_discovery_defaults):
    """A cold-cache, 16 GB host with no Desktop, credentials or HTTP server.

    Opt in per setup test module so memory/cache/discovery tests elsewhere
    retain their own contracts. Tests can override each boundary explicitly;
    return urlopen for the one real, test-owned HTTP server.
    """
    import urllib.request

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("RAPID_MLX_API_KEY", raising=False)
    monkeypatch.setattr("rapid_mlx.recommendations.physical_ram_gb", lambda: 16.0)
    monkeypatch.setattr("rapid_mlx._download_gate.is_repo_cached", lambda _repo: False)
    monkeypatch.setattr(
        "rapid_mlx.model_metadata.read_model_metadata", lambda _model: None
    )
    real_urlopen = urllib.request.urlopen

    def refused(*_args, **_kwargs):
        raise ConnectionRefusedError()

    monkeypatch.setattr(urllib.request, "urlopen", refused)
    return real_urlopen


@pytest.fixture(autouse=True)
def _video_jobs_reopen_after_a_server_shutdown():
    """A test that runs the whole server lifespan leaves the lane closed."""
    yield
    video = sys.modules.get("rapid_mlx.routes.video")
    if video is not None:
        video._accepting_jobs = True
