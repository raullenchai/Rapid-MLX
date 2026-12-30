#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK
# SPDX-License-Identifier: Apache-2.0
"""
CLI for rapid-mlx (package name: ``rapid_mlx``).

Commands:
    rapid-mlx serve <model> --port 8000    Start OpenAI-compatible server
    rapid-mlx bench <model>                Run benchmark
    rapid-mlx chat <model>                 Interactive chat REPL

Usage:
    rapid-mlx serve qwen3.5-4b-4bit --port 8000
    rapid-mlx bench qwen3.5-4b-4bit --num-prompts 10
    rapid-mlx chat qwen3.5-4b-4bit
"""

import argparse
import atexit
import functools
import ipaddress
import logging
import os
import shlex
import sys
import threading
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn, TypeVar

if TYPE_CHECKING:
    from rapid_mlx.speculative.serial_benchmark import SerialRuntimeHandle

from rapid_mlx._download_cancel import run_cancellable_download
from rapid_mlx._env import env_truthy
from rapid_mlx._mirror import _DOWNLOAD_DISK_HEADROOM
from rapid_mlx.cli_parser import (  # noqa: F401 - re-exported CLI API
    _add_pflash_args,
    _add_video_job_args,
    _listen_fd_arg,
    _log_level_choice,
    _port_arg,
    _PortContextArgumentParser,
    _resolve_cli_version,
    _stamp_port_explicit,
    build_parser,
    non_negative_int,
    positive_finite_float,
    positive_int,
)
from rapid_mlx.client_header import RAPID_CLIENT_CLI_CHAT
from rapid_mlx.http_auth import rapid_mlx_client_headers
from rapid_mlx.model_profile import ModelProfile
from rapid_mlx.runtime.optional_runtime import (
    OptionalRuntimeMissing,
    optional_extra_install_hint,
    optional_extra_repair_command,
)
from rapid_mlx.runtime.optional_runtime import (
    handle_optional_runtime_missing as _handle_optional_runtime_missing,
)
from rapid_mlx.serve_process import serve_subcommand_index

# Project-default mirror for ``RAPID_MLX_MODEL_MIRROR`` (consumed by
# ``_try_mirror_prefetch``). Public Cloudflare Worker → R2 bucket, with
# rate-limit + Range-request passthrough. Override with the env var
# (set to an empty string to disable the mirror and force HF Hub).
MIRROR_DEFAULT = "https://models.rapidmlx.com"

_MODEL_CONSENT_REQUIRED_MESSAGE = (
    "Model requires repository code consent. Review the repository code, "
    "then explicitly opt in with RAPID_MLX_TRUST_REMOTE_CODE=1."
)

DEFAULT_SERVE_PORT = 8000
DEFAULT_SERVE_PORT_CANDIDATES = 10
DEFAULT_SYSTEM_ONE_PORT = 8700
# Pass counts with a published default loop adapter (mlx/default_t{N}).
_DEFAULT_LOOP_ADAPTER_PASSES = (2, 3)
# Darwin's TCP_CONNECTION_INFO returns ``struct tcp_connection_info``.
# Request a full, future-tolerant buffer instead of the one byte that happens
# to contain ``tcpi_state``; kernels may reject undersized option buffers.
_DARWIN_TCP_CONNECTION_INFO_SIZE = 256

_CONSENT_MUTATION_EVENT_LIMIT = 5
_consent_mutation_event_count = 0
_consent_mutation_event_lock = threading.Lock()
_hub_guidance_rendered = False
_hub_guidance_lock = threading.Lock()


def port_explicit_for(args: argparse.Namespace) -> bool | None:
    """Return bind-port provenance for parsed or programmatic namespaces."""
    if hasattr(args, "_port_explicit"):
        stamped = args._port_explicit
        if stamped is None or isinstance(stamped, bool):
            return stamped
    derived = (
        None
        if getattr(args, "listen_fd", None) is not None
        else getattr(args, "port", None) is not None
    )
    args._port_explicit = derived
    return derived


def _run_optional_runtime_guard(
    guard: Callable[..., None],
    *args,
    alias_or_path: str,
    assume_yes: bool = False,
    **kwargs,
) -> None:
    """Route serve-time optional-runtime failures through the sole handler."""
    try:
        guard(*args, **kwargs)
    except OptionalRuntimeMissing as exc:
        _handle_optional_runtime_missing(
            exc,
            alias_or_path=alias_or_path,
            auto_selected=False,
            assume_yes=assume_yes,
        )


def _claim_consent_mutation_event() -> bool:
    """Claim a bounded slot before capture; failed captures still consume it."""
    global _consent_mutation_event_count
    with _consent_mutation_event_lock:
        if _consent_mutation_event_count >= _CONSENT_MUTATION_EVENT_LIMIT:
            return False
        _consent_mutation_event_count += 1
        return True


def _track_telemetry_opted_out() -> None:
    """Capture and drain the opt-out event before consent closes the gate."""
    if not _claim_consent_mutation_event():
        return
    try:
        from rapid_mlx.telemetry import posthog_sender
        from rapid_mlx.telemetry.track import track

        track("telemetry_opted_out", {"via": "cli"})
        posthog_sender.get_sender().flush(2.0)
    except Exception:
        pass


def _track_telemetry_opted_in() -> None:
    """Deliver any required notice, then capture the opt-in event."""
    if not _claim_consent_mutation_event():
        return
    try:
        from rapid_mlx.telemetry import consent_runtime, posthog_sender
        from rapid_mlx.telemetry.track import track

        decision = consent_runtime.refresh_decision()
        if decision.deliver_notice:
            delivered = consent_runtime.deliver_notice_if_needed(decision)
            if not delivered and not consent_runtime.notice_was_delivered():
                return
            consent_runtime.apply_write_back(decision.write_back)
        track("telemetry_opted_in", {"via": "cli"})
        posthog_sender.get_sender().flush(2.0)
    except Exception:
        pass


# NOTE: ``argcomplete`` is imported lazily inside ``main()`` instead of
# at module top. Module-level imports of ``rapid_mlx.cli`` (e.g.
# ``tests/test_harmony_parsers.py::TestServeLogLevelFlags``) run in the
# minimal-deps CI lane that doesn't pre-install argcomplete; pulling it
# at top would surface as ``ModuleNotFoundError`` during test collection.
# argcomplete is still a required runtime dep in ``pyproject.toml`` so
# real installs get tab completion out of the box.


def _configure_bootstrap_logging(log_level: str) -> None:
    """Apply the serve log level before importing diagnostic-heavy modules."""

    import logging

    from ._hf_logging import (
        quiet_hf_progress_bars_off_terminal,
        quiet_transport_loggers,
        silence_hf_unauthenticated_warning,
    )

    quiet_hf_progress_bars_off_terminal()
    normalized = _log_level_choice(log_level)
    quiet_transport_loggers(normalized)
    silence_hf_unauthenticated_warning()
    level = getattr(logging, normalized, logging.INFO)
    # Install a handler when this is a standalone CLI process. If an embedder
    # already owns the handlers, basicConfig is deliberately a no-op while the
    # explicit root level still honors the serve flag.
    logging.basicConfig(level=level)
    logging.getLogger().setLevel(level)


_SERVE_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
LOG_LEVEL_ENV_VAR = "RAPID_MLX_LOG_LEVEL"


def _resolve_serve_log_level(flag_value: str | None, default: str = "INFO") -> str:
    """Resolve the flag, environment, and finally the caller's default."""
    if flag_value is not None:
        return flag_value
    raw = os.environ.get(LOG_LEVEL_ENV_VAR, "").strip()
    if not raw:
        return default
    level = raw.upper()
    if level not in _SERVE_LOG_LEVELS:
        print(
            f"error: {LOG_LEVEL_ENV_VAR}={raw!r} is not one of "
            f"{', '.join(_SERVE_LOG_LEVELS)} (case-insensitive)",
            file=sys.stderr,
        )
        _serve_usage_exit()
    return level


def _log_disk_cache_policy(args, logger) -> None:
    """Report ``--disable-disk-caches`` and the explicit settings it overrules."""
    from rapid_mlx import disk_caches

    source = disk_caches.source()
    if source is None:
        return
    logger.info(
        "Disk caches disabled by %s: no prefix-cache snapshot, KV checkpoints "
        "or text or vision prefix-cache disk tier is written",
        source,
    )
    for setting in disk_caches.overruled_settings(
        kv_disk_checkpoint_interval=getattr(args, "kv_disk_checkpoint_interval", 0)
        or 0,
        prefix_cache_disk_gb=getattr(args, "prefix_cache_disk_gb", 0),
    ):
        logger.warning("%s ignored: disk caches disabled by %s", setting, source)


def _auth_feature_str(argv_api_key: str | None) -> str | None:
    """Banner-side renderer for the ``auth: on`` feature line.

    Returns ``"auth: on"`` when the effective API key (argv or env)
    is non-empty, else ``None`` so the banner omits the feature.

    Lives at module scope (not inline in ``serve_command``) so the
    banner gate is directly unit-testable without booting a model.
    Routes through ``server._resolve_api_key`` — the same SSOT the
    server-side enforcement reads — so a refactor of the env-var
    policy cannot drift the banner from the actual auth state.
    Pre-fix the gate was ``if args.api_key`` directly, which printed
    ``auth: off`` for env-only sidecars even though
    ``verify_api_key`` was enforcing (dogfood-v0.8.2 finding #3).
    """
    from rapid_mlx import server as _server

    if _server._resolve_api_key(argv_api_key):
        return "auth: on"
    return None


def _vision_pixel_bounds_error(min_pixels: int, max_pixels: int) -> str | None:
    if min_pixels and max_pixels and min_pixels > max_pixels:
        return "--vision-min-pixels must not exceed --vision-max-pixels"
    return None


def _apply_body_receive_timeout_env(server_mod, *, logger=None) -> None:
    """Resolve ``RAPID_MLX_BODY_RECEIVE_TIMEOUT_SECONDS`` onto
    ``server_mod._body_receive_timeout_seconds`` (H-14 / F-072
    slow-DoS gate).

    Extracted from ``serve_command`` so the
    ``tests/test_body_receive_timeout.py::test_h14_env_var_override_reduces_timeout``
    case exercises the same code path the production binary runs —
    codex round-2 BLOCKING on PR #786 spotted that an inline-only
    resolver couldn't be unit-tested without duplicating its logic,
    which would silently mask a regression that deleted the wire-up.

    Behaviour:
      * No env var (or empty after strip) → leave the existing
        ``server_mod._body_receive_timeout_seconds`` untouched (the
        module's documented 15 s default).
      * Numeric env value → clamp via ``max(0.0, float(...))`` so
        negative numbers disable the gate without crashing.
      * Non-numeric env value → log a warning and explicitly write
        the 15 s default back to ``server_mod`` (an inherited
        non-default from a prior call would otherwise leak).

    ``server_mod`` is passed in so the test can hand a fresh
    ``rapid_mlx.server`` reference each call without dragging the
    whole import-time CLI prologue along.
    """
    import os

    if logger is None:  # pragma: no cover — tests always pass a logger
        import logging as _logging

        logger = _logging.getLogger(__name__)

    _brt_env_name = "RAPID_MLX_BODY_RECEIVE_TIMEOUT_SECONDS"
    _brt_env = os.environ.get(_brt_env_name, "").strip()
    if not _brt_env:
        return
    try:
        server_mod._body_receive_timeout_seconds = max(0.0, float(_brt_env))
    except ValueError:
        # Interpolate the env-var name via ``%s`` instead of baking it
        # into the format string — same false-positive avoidance
        # pattern as the SSE-keepalive block above.
        logger.warning(
            "%s=%r is not a number; falling back to the 15 s default",
            _brt_env_name,
            _brt_env,
        )
        server_mod._body_receive_timeout_seconds = 15.0


def _wildcard_host_aliases() -> frozenset[str]:
    """Strings that name "bind on every interface" rather than a single
    address. Python's ``socket.bind(("", N))`` and ``socket.bind(("0.0.0.0",
    N))`` are equivalent for IPv4; uvicorn historically treats both the
    empty string and ``0.0.0.0`` the same way. We treat them as a single
    class for the loopback-collision pre-flight (codex round-1 MAJOR on
    PR #848: original gate only matched ``"0.0.0.0"`` so ``--host ""``
    could still re-open the dual-bind ambiguity).

    Kept as a function rather than a module constant so the test suite
    can monkey-patch it in case a future host alias (e.g. ``"::"`` once we
    grow IPv6 pre-flight) needs to land without touching every call site.
    """
    return frozenset({"0.0.0.0", ""})


def _is_ipv6_host(host: str) -> bool:
    """Detect IPv6 literal hosts (``::``, ``::1``, ``2001:db8::1`` ...).

    Codex round-1 MED #6 on PR #855: the IPv4-only preflight always
    created an ``AF_INET`` socket, so any valid uvicorn IPv6 bind
    (``--host ::1``, ``--host ::``, etc.) failed ``socket.bind`` and got
    misreported as "port already in use." Detection is colon-based:
    every IPv6 literal contains at least one ``:``, no IPv4 literal /
    DNS name does (``localhost`` is the canonical non-IPv6 with no
    colon). We deliberately keep this purely lexical — a stricter
    ``ipaddress.ip_address`` parse would reject scoped literals
    (``fe80::1%en0``) that uvicorn happily accepts.
    """
    return ":" in host


def _port_collision_host(host: str, port: int) -> str | None:
    """Return the first bind address that collides, or ``None`` if free.

    Wildcard IPv4 binds also check loopback. Specific IPv4 binds check for
    wildcard listeners when an exclusive bind fails with EADDRINUSE.
    The sockets are probes only: each is closed before this function returns.
    """
    import errno
    import socket

    wildcard = host in _wildcard_host_aliases()
    if wildcard:
        hosts_to_probe: tuple[str, ...] = (host, "127.0.0.1")
    elif sys.platform == "darwin" and not _is_ipv6_host(host):
        # Only Darwin lets a reused specific-address bind succeed under a
        # live wildcard listener. Elsewhere the wildcard probe would collide
        # with unrelated listeners on other addresses.
        hosts_to_probe = (host, "0.0.0.0")
    else:
        hosts_to_probe = (host,)

    for probe_host in hosts_to_probe:
        family = socket.AF_INET6 if _is_ipv6_host(probe_host) else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            if not wildcard and family == socket.AF_INET and probe_host == host:
                try:
                    probe.bind((probe_host, port))
                except OSError as exc:
                    if exc.errno != errno.EADDRINUSE:
                        raise
                else:
                    return None
                # Allow TIME_WAIT, but check both addresses because reused
                # specific binds can succeed under a live wildcard listener.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((probe_host, port))
            except OSError as exc:
                if exc.errno == errno.EADDRINUSE:
                    return probe_host or "0.0.0.0"
                raise
    return None


def _serve_usage_exit(code: int = 2, *, cause: BaseException | None = None) -> NoReturn:
    """Keep deliberate startup validation exits distinct from runtime errors."""
    exc = SystemExit(code)
    try:
        from rapid_mlx.telemetry.server_start import set_exit_reason

        set_exit_reason("usage_error", exc=exc)
    except BaseException:
        pass
    raise exc from cause


def _exit_for_port_collision(
    port: int, collision_host: str, *, model: str, port_explicit: bool
) -> NoReturn:
    """Emit the established preflight failure and terminate with rc 1."""

    if os.environ.get("RAPID_MLX_BACKGROUND") == "1":
        # LaunchAgent respawn: another server owns the port; exit 0 so
        # launchd (KeepAlive SuccessfulExit=false) does not restart us.
        print(f"  Port {port} already serving; background service not needed.")
        sys.exit(0)
    from rapid_mlx.control.protocol import report
    from rapid_mlx.telemetry.server_start import failed

    report("bind_failed")
    failed("bind", port_explicit=port_explicit, exit_reason="port_in_use")
    print(f"\n  Error: Port {port} is already in use on {collision_host}.")
    print(f"  Try a different port: rapid-mlx serve {model} --port {port + 1}")
    sys.exit(1)


def _exit_for_port_scan_exhaustion(scan_base: int, scan_count: int) -> NoReturn:
    """Report that the bounded implicit-port scan found no free port."""

    from rapid_mlx.telemetry.server_start import failed

    failed("bind", port_explicit=False, exit_reason="port_in_use")
    scan_end = scan_base + scan_count - 1
    print(
        f"Ports {scan_base}-{scan_end} are all in use; "
        "pass --port with a free port outside that range."
    )
    sys.exit(1)


def _exit_for_host_bind_error(host: str, exc: OSError) -> NoReturn:
    """Turn an invalid/unavailable bind address into a CLI diagnostic."""

    from rapid_mlx.control.protocol import report

    report("bind_failed")
    display_host = host or "0.0.0.0"
    print(
        f"Invalid --host {display_host!r}: could not bind that address ({exc}).",
        file=sys.stderr,
    )
    print("Use --host 127.0.0.1 for a local server.", file=sys.stderr)
    _serve_usage_exit(cause=exc)


def _port_preflight_or_die(
    host: str, port: int, *, model: str, port_explicit: bool
) -> None:
    """Probe ``(host, port)`` AND — when ``host`` is a wildcard alias —
    additionally probe ``("127.0.0.1", port)``. Print a friendly error
    and ``sys.exit(1)`` on the first collision.

    Why both: macOS / Linux let a wildcard listener (``0.0.0.0`` or
    ``""``) coexist with a more-specific loopback listener
    (``127.0.0.1``) on the same port. v0.8.2 dogfood finding #2
    reproduced the resulting PortSweep bypass: ``nc -l 127.0.0.1 11812``
    + ``rapid-mlx serve --port 11812`` BOTH succeed, and
    ``curl 127.0.0.1:11812/healthz`` returns HTTP 000 (kernel routes
    loopback to nc, not rapid-mlx). The fix is to explicitly probe the
    loopback address whenever the requested bind is wider than loopback.

    Extracted from ``serve_command`` so the legacy
    ``python -m rapid_mlx.server`` entrypoint can call it too without
    duplicating the wildcard-alias / probe-loop logic — codex round-1
    MAJOR on PR #848 (the dogfood-CLI fix had to land on both supported
    entrypoints to actually close the bypass).

    ``::1`` is intentionally NOT probed when the user binds an IPv4
    wildcard because an IPv6-only listener does not overlap IPv4. When the
    user EXPLICITLY binds an IPv6 host, we switch the probe family to
    ``AF_INET6`` so the bind doesn't spuriously fail (codex round-1
    MED #6 on PR #855 — pre-fix ``--host ::1`` raised ``OSError`` from
    the ``AF_INET`` socket and was misreported as "port already in use").
    """
    # Validate the port range up front. ``socket.bind()`` raises
    # ``OverflowError`` (NOT an ``OSError`` subclass) for a port outside
    # 0-65535, so the ``except OSError`` collision handler below would let
    # it escape as a raw traceback (dogfood #2125: ``--port 99999`` printed
    # ``OverflowError: bind(): port must be 0-65535`` instead of a friendly
    # message). Catch the typo here — before any probe — and emit the same
    # actionable style as the port-in-use path. ``0`` stays valid: it asks
    # the OS for an ephemeral port, which uvicorn binds normally.
    if not 0 <= port <= 65535:
        print(f"\n  Error: --port {port} is out of range. Ports must be 0-65535.")
        print(f"  Try a valid port: rapid-mlx serve {model} --port 8000")
        _serve_usage_exit(1)

    try:
        collision_host = _port_collision_host(host, port)
    except OSError as exc:
        _exit_for_host_bind_error(host, exc)
    if collision_host is not None:
        _exit_for_port_collision(
            port,
            collision_host,
            model=model,
            port_explicit=port_explicit,
        )


def _listener_accepting(
    sock,
    *,
    so_acceptconn: int | None,
    platform_name: str,
    enoprotoopt: int,
    tcp_connection_info: int | None,
    sol_socket: int,
    ipproto_tcp: int,
) -> bool:
    """Return whether a socket is listening, including the Darwin fallback."""

    if so_acceptconn is None:
        # A stream socket can be bound without listening. When the platform
        # exposes neither SO_ACCEPTCONN nor Darwin's TCP state, fail closed
        # instead of handing Uvicorn an unverified descriptor.
        if platform_name != "darwin" or tcp_connection_info is None:
            return False
        tcp_info = sock.getsockopt(
            ipproto_tcp,
            tcp_connection_info,
            _DARWIN_TCP_CONNECTION_INFO_SIZE,
        )
        return bool(tcp_info and tcp_info[0] == 1)
    try:
        return bool(sock.getsockopt(sol_socket, so_acceptconn))
    except OSError as exc:
        # macOS 26 exposes SO_ACCEPTCONN but returns ENOPROTOOPT for it.
        # TCP_CONNECTION_INFO reports the same kernel state; TCPS_LISTEN is 1
        # in Darwin's tcp_fsm.h.
        if (
            platform_name != "darwin"
            or exc.errno != enoprotoopt
            or tcp_connection_info is None
        ):
            raise
        tcp_info = sock.getsockopt(
            ipproto_tcp,
            tcp_connection_info,
            _DARWIN_TCP_CONNECTION_INFO_SIZE,
        )
        return bool(tcp_info and tcp_info[0] == 1)


def _listen_fd_port(listen_fd: int) -> int:
    """Read the bound TCP port without taking ownership of ``listen_fd``."""

    import errno
    import socket

    duplicated_fd = os.dup(listen_fd)
    try:
        inherited = socket.socket(fileno=duplicated_fd)
    except BaseException:
        os.close(duplicated_fd)
        raise

    with inherited:
        if inherited.family not in (socket.AF_INET, socket.AF_INET6):
            raise OSError(
                f"--listen-fd {listen_fd} is not bound to a TCP socket "
                "(expected IPv4 or IPv6)"
            )
        socket_type = inherited.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE)
        if socket_type != socket.SOCK_STREAM:
            raise OSError(
                f"--listen-fd {listen_fd} is not bound to a TCP socket "
                "(SO_TYPE is not SOCK_STREAM)"
            )
        accepting = _listener_accepting(
            inherited,
            so_acceptconn=getattr(socket, "SO_ACCEPTCONN", None),
            platform_name=sys.platform,
            enoprotoopt=errno.ENOPROTOOPT,
            tcp_connection_info=getattr(socket, "TCP_CONNECTION_INFO", None),
            sol_socket=socket.SOL_SOCKET,
            ipproto_tcp=socket.IPPROTO_TCP,
        )
        if not accepting:
            raise OSError(
                f"--listen-fd {listen_fd} is not bound to a TCP socket "
                "(SO_ACCEPTCONN is false)"
            )
        sockname = inherited.getsockname()
    if not isinstance(sockname, tuple) or len(sockname) < 2:
        raise OSError(f"--listen-fd {listen_fd} is not bound to a TCP listener")
    return int(sockname[1])


def _reject_unsupported_listen_fd_lane(
    args, *, owns_v41_product_download: bool
) -> None:
    """Reject inherited listeners for lanes whose runners bind host/port."""

    if getattr(args, "listen_fd", None) is None:
        return

    lane = None
    if owns_v41_product_download:
        lane = "DSpark K4"
    elif getattr(args, "mtp_backend", None) in {"native", "tensorfold"}:
        lane = "TensorFold MTP" if args.mtp_backend == "tensorfold" else "Native MTP"
    elif getattr(args, "enable_dflash", False):
        lane = "DFlash"
    elif getattr(args, "enable_ddtree", False):
        lane = "DDTree"

    if lane is not None:
        print(
            f"--listen-fd is not supported with the {lane} lane; "
            "omit --listen-fd or pass --host/--port.",
            file=sys.stderr,
        )
        _serve_usage_exit()


def _resolve_serve_port(
    host: str,
    port: int | None,
    *,
    model: str,
    port_explicit: bool | None,
    listen_fd: int | None = None,
    scan_base: int = DEFAULT_SERVE_PORT,
    scan_count: int = DEFAULT_SERVE_PORT_CANDIDATES,
) -> int:
    """Resolve the effective port once, before any serve-lane dispatch.

    An explicit port retains the established hard-fail behavior. The scan is
    deliberately preflight-only; the Uvicorn bind guard remains authoritative
    if another process claims the resolved port before the real bind.
    """

    if listen_fd is not None:
        try:
            return _listen_fd_port(listen_fd)
        except OSError as exc:
            print(f"Invalid --listen-fd {listen_fd}: {exc}", file=sys.stderr)
            _serve_usage_exit()

    if port is not None:
        if port_explicit is None:
            raise ValueError("port_explicit must be provided when port is set")
        _port_preflight_or_die(
            host,
            port,
            model=model,
            port_explicit=port_explicit,
        )
        return port

    first_collision_host: str | None = None
    for candidate in range(scan_base, scan_base + scan_count):
        try:
            collision_host = _port_collision_host(host, candidate)
        except OSError as exc:
            _exit_for_host_bind_error(host, exc)
        if collision_host is None:
            if candidate != scan_base:
                print(
                    f"Port {scan_base} is in use; using {candidate} instead "
                    "(pass --port to choose).",
                    file=sys.stderr,
                )
            return candidate
        if first_collision_host is None:
            first_collision_host = collision_host

    assert first_collision_host is not None
    _exit_for_port_scan_exhaustion(scan_base, scan_count)


def _resolved_serve_port(args) -> int:
    """Return the shared-entrypoint port invariant used by serve lanes."""

    port = getattr(args, "port", None)
    if not isinstance(port, int):
        raise AssertionError("serve lane received an unresolved port")
    return port


def _print_port_collision_and_exit(
    host: str, port: int, *, in_listen_fd_mode: bool
) -> None:
    """Print a Sven-style supervisor-friendly EADDRINUSE message to
    stderr and ``sys.exit(1)``. Single SSOT so both the host/port and
    ``--listen-fd`` failure paths emit a consistent operator-facing
    message and the exit code stays non-zero in both.

    In ``--listen-fd`` mode the ``host``/``port`` args don't describe
    the real bind (the supervisor owns it), so we omit the
    port-specific ``lsof -i :N`` hint and reference the inherited fd
    instead — otherwise the operator would chase a port the rapid-mlx
    process never tried to bind (codex round-1 NIT #3).
    """
    if in_listen_fd_mode:
        print(
            "\n  Error: bind() failed on the supervisor-provided "
            "--listen-fd. The inherited socket is unusable. Re-launch "
            "with a fresh socket activation or fall back to --host/--port.",
            file=sys.stderr,
        )
    else:
        display_host = host or "0.0.0.0"
        print(
            f"\n  Error: Port {port} already in use on {display_host}. "
            f"Choose a different --port or stop the existing server "
            f"(lsof -i :{port}).",
            file=sys.stderr,
        )
    sys.exit(1)


_DEFAULT_CACHE_MEMORY_PERCENT = 0.20


def _cache_memory_percent(args) -> float:
    """``--cache-memory-percent`` or the 0.20 default when it was not passed."""
    value = getattr(args, "cache_memory_percent", None)
    return _DEFAULT_CACHE_MEMORY_PERCENT if value is None else value


def _run_uvicorn(
    app,
    args,
    log_level: str,
    *,
    on_server_accepting=None,
    proxy_headers: bool = True,
) -> None:
    """Dispatch through Rapid-MLX's Uvicorn startup seam with the kwargs that match the
    current ``--listen-fd`` / ``--host``/``--port`` mode.

    Extracted so the call-site contract is unit-testable WITHOUT booting
    the heavy ``serve_command`` prologue (version check, model download,
    server import). The companion bytecode test in
    ``tests/test_serve_listen_fd.py`` pins that ``serve_command``
    actually references this helper so a future refactor that drops the
    dispatch silently is caught — that's the regression-detection codex
    round-1 PR #696 review was after.

    R13 Sven B1: also the single CLI-side chokepoint that converts a
    uvicorn-side bind failure into the friendly "Port N already in
    use…" message + ``sys.exit(1)`` the operator's supervisor (systemd,
    launchd, k8s) needs to detect failure. Three paths feed in:

      * ``OSError(EADDRINUSE)`` raised through uvicorn (older uvicorns,
        ``--listen-fd`` mode where ``socket.fromfd`` / ``create_server``
        fail before uvicorn's own except arms) — caught directly.
      * ``SystemExit(1)`` from uvicorn>=0.34: ``Server.startup`` catches
        the bind ``OSError``, ``logger.error(exc)``s it (raw
        ``ERROR: [Errno 48] …``), and ``sys.exit(1)``s before our
        ``except OSError`` can fire. The exit code is already non-zero,
        but the friendly hint is missing — so we re-detect by probing
        the same ``(host, port)`` ourselves and, if it's busy, re-emit
        the Sven-style message before propagating the same non-zero
        exit (codex round-1 BLOCKING #2).
      * Any other ``SystemExit`` from uvicorn (clean lifespan shutdown,
        TLS misconfig, etc.) is left untouched.

    ``_port_preflight_or_die`` (run earlier in ``serve_command``)
    handles the common pre-load case at zero cost — this layer is the
    TOCTOU-race / fd-mode safety net.
    """
    import errno

    from rapid_mlx._uvicorn import run_uvicorn

    if on_server_accepting is None:
        from rapid_mlx.server import print_ready_banner

        if getattr(args, "_update_notice_shown", False):
            on_server_accepting = functools.partial(
                print_ready_banner, update_notice_shown=True
            )
        else:
            on_server_accepting = print_ready_banner

    listen_fd = getattr(args, "listen_fd", None)
    try:
        if listen_fd is not None:
            # ``fd=`` overrides ``host``/``port``: uvicorn skips its own
            # ``socket.bind()`` and adopts the inherited fd directly. This
            # is the close of the bind→auth TOCTOU window — the supervisor
            # bound + validated the auth secret BEFORE execve'ing, and the
            # FastAPI ``app`` (with route auth dependencies) is fully
            # constructed at module load before this call.
            run_uvicorn(
                app,
                fd=listen_fd,
                log_level=log_level,
                timeout_keep_alive=30,
                proxy_headers=proxy_headers,
                on_server_accepting=on_server_accepting,
                port_explicit=port_explicit_for(args),
            )
        else:
            port = _resolved_serve_port(args)
            run_uvicorn(
                app,
                host=args.host,
                port=port,
                log_level=log_level,
                timeout_keep_alive=30,
                proxy_headers=proxy_headers,
                on_server_accepting=on_server_accepting,
                port_explicit=port_explicit_for(args),
            )
    except OSError as exc:
        # Direct EADDRINUSE — older uvicorn, ``--listen-fd`` mode bind
        # path. Translate to the friendly message; unrelated OSErrors
        # (e.g. EACCES on a low port) keep their original trace and
        # propagate so the failure is debuggable.
        if exc.errno == errno.EADDRINUSE:
            _print_port_collision_and_exit(
                args.host,
                _resolved_serve_port(args),
                in_listen_fd_mode=listen_fd is not None,
            )
        raise
    except SystemExit as exc:
        # Preserve Uvicorn's version-specific startup exit code. The shared
        # server subclass normally prints the bind hint; this fallback covers
        # older/mocked runners that raise before that subclass is reached.
        if (
            exc.code not in (None, 0, "0")
            and listen_fd is None
            and not getattr(exc, "rapid_mlx_bind_reported", False)
        ):
            try:
                busy = _port_is_busy(args.host, _resolved_serve_port(args))
            except BaseException:
                busy = False
            if busy:
                _print_port_collision_and_exit(
                    args.host, _resolved_serve_port(args), in_listen_fd_mode=False
                )
        raise


def _hard_exit_after_serve() -> None:
    """Terminate the ``serve`` process without interpreter finalization.

    Issue #3495: on macOS the graceful-shutdown path that lets
    ``uvicorn.run`` return flows straight into CPython interpreter
    finalization (``Py_FinalizeEx``) — module teardown, ``atexit``, GC of
    every object. Native worker threads spawned by our native deps (the
    rayon pool inside ``tokenizers``/``llguidance``, MLX/Metal internal
    threads) do NOT participate in that teardown: on some macOS dyld
    versions the TLS finalization pass then dereferences pool state the
    interpreter has already freed, and the process dies with SIGSEGV
    *after* a fully clean shutdown ("Python quit unexpectedly" crash
    dialog on every Ctrl+C).

    Which paths reach finalization depends on the uvicorn version
    (pyproject floor is ``>=0.23``; uvicorn >=0.34 re-raises every
    captured signal after the graceful shutdown). Empirically, on the
    real serve process with uvicorn 0.53:

      * SIGTERM → uvicorn re-raises it after graceful shutdown and the
        process dies by signal (exit 143) — no interpreter finalization,
        no crash, helper never runs;
      * SIGINT (Ctrl+C) → ``uvicorn.run`` RETURNS and the pre-fix process
        walked into finalization — exactly the #3495 crash path this
        helper closes;
      * uvicorn <0.34 returns for both signals → both paths flow through
        here.

    ``os._exit`` skips interpreter finalization altogether: the kernel
    tears down every thread atomically, so the race window cannot open.

    ``os._exit`` also skips the atexit pass, and that inventory is
    load-bearing, not best-effort: the PostHog sender drain, the vision media
    tempfile reaper (``models/mllm.py::TempFileManager``), the ephemeral video
    job-store rmtree (``routes/video.py``), and the opt-in ``RAPID_PYSAMPLE``
    report. So the atexit pass is run EXPLICITLY right before exiting — same
    hooks, same LIFO order, while the process state is still fully intact.
    Everything that must be persisted by the graceful shutdown itself (prefix
    cache, memory cache) is already flushed by the FastAPI lifespan shutdown
    handler BEFORE ``uvicorn.run`` returns.

    Only the SUCCESS path calls this. Bind failures and other
    ``SystemExit``/exception paths keep their normal propagation so
    supervisors can detect a failed boot.

    In-process test harnesses (pytest suites drive ``serve_command``
    through to ``uvicorn.run`` with everything stubbed) must NOT
    terminate the pytest process here, so the exit is skipped when BOTH
    ``pytest`` is imported in THIS process AND the pytest-owned
    ``PYTEST_CURRENT_TEST`` env var is set. Requiring both signals
    keeps the two false-positive shapes on the production path:

      * a REAL ``rapid-mlx serve`` subprocess spawned by a pytest suite
        inherits ``PYTEST_CURRENT_TEST`` but never imports ``pytest`` —
        it must hard-exit (it is exactly the process the macOS 15 fix
        protects);
      * an embedded/instrumented server that happens to import
        ``pytest`` (profiler plugin, debug REPL) without pytest driving
        the process — it must hard-exit too.

    The explicit per-suite stubs of this helper remain the primary
    defense; this is the safety net for the suite that forgets one (an
    ``os._exit(0)`` mid-suite would end the run with a green exit code
    while silently skipping every test after it).
    """
    if "pytest" in sys.modules and os.environ.get("PYTEST_CURRENT_TEST"):
        return
    # Run the atexit pass explicitly — os._exit would otherwise skip it
    # (see docstring: the hooks are load-bearing). Registered hooks are
    # idempotent and budgeted (telemetry drain caps its join; the
    # reapers are rmtree/unlink passes). ``_run_exitfuncs`` is a private
    # CPython API, but it is the exact pass interpreter finalization
    # would run and has been stable across every CPython release that
    # ships this project's floor; the BaseException guard below makes
    # the failure mode of that assumption changing safe (skip the
    # hooks, still hard-exit — the pre-#3495 crash window stays closed).
    # Catch BaseException, not Exception: a hook re-raising SystemExit
    # or KeyboardInterrupt must not skip the os._exit below, or the
    # process falls back into the exact interpreter-finalization crash
    # path this helper exists to prevent (codex round-3 BLOCKING).
    try:
        atexit._run_exitfuncs()  # noqa: SLF001 — see comment above
    except BaseException:  # noqa: BLE001 — see comment above
        pass
    # Flush failures must not be silently promoted to success: CPython's
    # own finalization reports a failed stdout/stderr flush as exit
    # status 120, so mirror that instead of always exiting 0 (codex
    # round-5 BLOCKING). BaseException, not Exception: a second SIGINT
    # landing during the flush raises KeyboardInterrupt, which must not
    # skip the os._exit below and re-enter the interpreter-finalization
    # crash path (codex round-4 BLOCKING).
    exit_code = 0
    try:
        sys.stdout.flush()
    except BaseException:  # noqa: BLE001
        exit_code = 120
    try:
        sys.stderr.flush()
    except BaseException:  # noqa: BLE001
        exit_code = 120
    os._exit(exit_code)


def _serve_startup_message(args) -> str:
    """Render the pre-bind status without importing the inference stack."""

    startup_status = (
        "standby — model loads on first request"
        if getattr(args, "lazy_load", False)
        else "warming up — this can take a few seconds"
    )
    listen_fd = getattr(args, "listen_fd", None)
    if listen_fd is not None:
        return f"  Starting server on inherited fd {listen_fd} ({startup_status})"
    host_display = "localhost" if args.host == "0.0.0.0" else args.host
    return f"  Starting server on http://{host_display}:{args.port} ({startup_status})"


def _validate_primary_lifecycle_args(args) -> None:
    """Reject invalid standby policy before model discovery or MLX imports."""

    import math

    idle_unload_seconds = getattr(args, "idle_unload_seconds", 0.0)
    if not math.isfinite(idle_unload_seconds) or idle_unload_seconds < 0:
        print("Error: --idle-unload-seconds must be finite and >= 0")
        _serve_usage_exit(1)
    audio_ttl = getattr(args, "audio_lane_idle_ttl", 0.0)
    if not math.isfinite(audio_ttl) or audio_ttl < 0:
        print("Error: --audio-lane-idle-ttl must be finite and >= 0")
        _serve_usage_exit(1)


def _port_is_busy(host: str, port: int) -> bool:
    """Best-effort probe: is ``(host, port)`` already bound by another
    process? Used by ``_run_uvicorn`` to disambiguate an uvicorn
    ``SystemExit(1)`` triggered by a bind collision from one triggered
    by an unrelated startup failure (TLS, lifespan, etc.).

    Returns True iff a fresh ``socket.bind`` fails with EADDRINUSE.
    Returns False on ANY other outcome (clean bind, ENETDOWN, EACCES,
    ``gaierror``, ``TypeError`` from a ``None`` host, etc.) so the
    caller's original ``SystemExit`` propagates untouched — codex
    round-2 BLOCKING was that a probe-side ``TypeError`` could replace
    uvicorn's ``SystemExit(1)`` with a misleading traceback. The probe
    is a HEURISTIC: a false-negative is acceptable (operator still
    gets uvicorn's diagnostic + non-zero exit, just no friendly hint),
    a probe-side raise that masks uvicorn's failure is not.
    """
    import errno
    import socket

    if not isinstance(host, str) or not host:
        # uvicorn accepts ``host=""`` as the wildcard alias, but
        # ``socket.bind(("", port))`` works on AF_INET — pre-normalize
        # to avoid a probe-side ``TypeError`` for non-string hosts
        # (sentinel values, configured-via-env edge cases).
        host = "0.0.0.0"

    try:
        family = socket.AF_INET6 if _is_ipv6_host(host) else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((host, port))
            except OSError as exc:
                return exc.errno == errno.EADDRINUSE
    except BaseException:
        # Outer guard: ANY probe-side failure (socket constructor,
        # gaierror, host normalization, etc.) MUST NOT mask the caller's
        # ``SystemExit``. Swallow and report "not busy" so the original
        # exception re-raises cleanly. ``BaseException`` is intentional
        # — even a stray ``KeyboardInterrupt`` during the probe should
        # not corrupt the supervisor-facing failure signal; the caller's
        # ``raise`` will re-deliver any interrupt on the next event loop.
        return False
    return False


def _print_unknown_model_help(name: str, *, full_path_example: str) -> None:
    """Print fuzzy suggestions + a curated popular-models hint.

    Replaces the older "Did you mean: X?" + "Run `rapid-mlx models`" pattern
    that left users empty-handed when no close fuzzy match existed
    (e.g. ``rapid-mlx chat gemma4-27b`` returned zero suggestions, told the
    user to run another command, and gave no hint of what was actually
    supported). Now: always show *something* — fuzzy matches when we have
    them, curated popular aliases when we don't.
    """
    from rapid_mlx.model_aliases import POPULAR_ALIASES, suggest_similar

    suggestions = suggest_similar(name)
    if suggestions:
        print(f"  Did you mean: {', '.join(suggestions)}?")
    else:
        print(f"  Try one of: {', '.join(POPULAR_ALIASES)}")
    # No hardcoded alias total here. ``models`` splits the registry into
    # tagged sections (chat / audio / video / image), each with its own
    # accurate per-section count, so a single grand total printed here can
    # only contradict the first header a user lands on (dogfood #2126:
    # this line said "182 aliases" while ``models`` opened with "172").
    # Let ``models`` be the single source of truth for the counts.
    print("  Run `rapid-mlx models --all` to see all available aliases,")
    print(f"  or pass a full path like: {full_path_example}")


def _alias_in_canonical_case(model: str) -> str:
    """Map ``Qwen4-35B`` to the alias ``qwen4-35b``; return anything else as is."""
    if os.path.exists(model):
        return model
    from rapid_mlx.model_aliases import alias_ignoring_case
    from rapid_mlx.user_aliases import UserAliasError

    try:
        canonical = alias_ignoring_case(model)
    except UserAliasError:
        return model  # the resolver reports a broken user alias file
    if canonical is None:
        return model
    print(f"  Note: model aliases are lowercase; using {canonical}.")
    return canonical


def _print_tag_suffix_help(name: str, *, file=None) -> bool:
    """Explain a ``name:tag`` reference; return False when ``name`` has no tag."""
    from rapid_mlx.model_aliases import list_aliases, suggest_similar
    from rapid_mlx.model_reference import tag_suffix_candidate

    candidate = tag_suffix_candidate(name)
    if candidate is None:
        return False
    print(
        f"\n  Error: '{name}' has a ':tag' suffix. "
        "Rapid-MLX model names do not use one.",
        file=file,
    )
    if "/" in candidate:
        print(f"  Use: {candidate}", file=file)
        return True
    known = list_aliases()
    exact = [a for a in (candidate, f"{candidate}-4bit") if a in known]
    similar = suggest_similar(candidate)
    if not exact:
        # No alias for that size: also offer what the typed name is closest to.
        similar += suggest_similar(name)
    suggestions = list(dict.fromkeys(exact + similar))[:4]
    if suggestions:
        print(f"  Did you mean: {', '.join(suggestions)}?", file=file)
    return True


def _print_model_load_error(args: argparse.Namespace, exc: BaseException) -> None:
    """Render local, Hub-not-found, and generic load failures consistently."""
    from huggingface_hub.utils import RepositoryNotFoundError

    from rapid_mlx.local_model_path import (
        is_local_model_ref,
        local_model_failure_message,
    )

    model_ref = getattr(args, "_original_alias", None) or args.model
    if _print_tag_suffix_help(model_ref, file=sys.stderr):
        return
    local_message = local_model_failure_message(
        model_ref, exc, include_supplied_path=True
    )
    if local_message is not None:
        print(f"\n  Error: {local_message}", file=sys.stderr)
        return
    if isinstance(exc, RepositoryNotFoundError) and is_local_model_ref(model_ref):
        # A Hub 404 while loading a local primary model belongs to an auxiliary
        # repository. Keep that typed failure instead of blaming the checkpoint.
        print(f"\n  Error loading model: {exc}")
        return
    from rapid_mlx.local_serve_diagnostics import startup_error_lines
    from rapid_mlx.telemetry.model_events import serve_error_class

    if serve_error_class(exc, model_ref=model_ref) in (
        "other",
        "corrupt_weights",
        "incompatible_weights",
        "quantization_mismatch",
        "invalid_config",
        "backend_load_failed",
        "insufficient_memory",
    ) and (detail := startup_error_lines(exc, model_ref)):
        print(f"\n  Error loading model: {exc}", file=sys.stderr)
        print(f"  Cause: {detail[0]}", file=sys.stderr)
        print(f"  Next step: {detail[1]}", file=sys.stderr)
        return
    if serve_error_class(exc, model_ref=args.model) == "unsupported_architecture":
        from rapid_mlx.byom.preflight import render_architecture_guidance

        try:
            config = _resolve_checkpoint_config(args.model, None) or {}
        except Exception:
            config = {}
        model_type = config.get("model_type")
        if not isinstance(model_type, str):
            model_type = None
        print(f"\n  Error loading model: {exc}", file=sys.stderr)
        for line in render_architecture_guidance(model_ref, config, model_type):
            print(f"  {line}", file=sys.stderr)
        return
    if (
        isinstance(exc, RepositoryNotFoundError)
        or "404" in str(exc)
        or "not found" in str(exc).lower()
    ):
        print(f"\n  Error: Model '{model_ref}' not found on HuggingFace.")
        _print_unknown_model_help(
            model_ref, full_path_example="mlx-community/Qwen3.5-9B-4bit"
        )
        return
    print(f"\n  Error loading model: {exc}")


def _embedding_not_found_exception_classes() -> tuple[type[BaseException], ...]:
    """Return the concrete exception classes the embedding loader raises
    for a missing model.

    pr_validate codex r1 NIT: matching ``"not found"`` as a substring of
    the exception text was too loose — a future ``ValueError("config
    field 'x' not found in tensor map")`` from a corrupt model could be
    mis-translated as the alias/HF-id hint, masking the real bug. Bind
    to the actual classes so the wrap-path only fires on the
    well-defined not-found shape.

    Lazy import so the base install (no ``[embeddings]`` extra, no
    ``huggingface_hub`` shadow) stays free of these imports until the
    code path actually runs. Missing classes are silently skipped — the
    caller's tuple-based ``except`` accepts an empty tuple as a no-op,
    so a sparse environment falls back to "re-raise everything", which
    is the safe default.
    """
    classes: list[type[BaseException]] = [FileNotFoundError]
    try:  # mlx_embeddings — installed via the [embeddings] extra
        from mlx_embeddings.utils import ModelNotFoundError

        classes.append(ModelNotFoundError)
    except Exception:  # pragma: no cover — defensive
        pass
    try:  # huggingface_hub — transitive of mlx_embeddings
        from huggingface_hub.errors import (
            EntryNotFoundError,
            RepositoryNotFoundError,
        )

        classes.append(RepositoryNotFoundError)
        classes.append(EntryNotFoundError)
    except Exception:  # pragma: no cover — defensive
        pass
    return tuple(classes)


def _resolve_embedding_alias(name: str) -> tuple[str, bool]:
    """Resolve a ``--embedding-model`` alias through the shared registry.

    D-EMBED-ALIAS: Sarah F-S2-1 — the positional chat-model arg goes
    through ``resolve_model`` at the CLI dispatch (cli.py ~5660), but
    the ``--embedding-model`` flag was passed verbatim to
    ``mlx_embeddings.load`` and crashed with ``ModelNotFoundError`` on
    any alias.

    Returns ``(resolved, did_resolve)``. ``did_resolve`` is True when
    the registry actually mapped ``name`` to a different HF path —
    used by the caller to log the alias hop.
    """
    from .model_aliases import resolve_model

    resolved = resolve_model(name)
    return resolved, resolved != name


def _resolve_audio_model_for_serve(model_name: str):
    """Resolve a model name to an audio registry entry, if it's audio.

    R10-C1: pre-fix ``serve_command`` had a boot guard (rc=2 when
    ``[audio]`` extra missing) but ZERO resolution logic for audio
    aliases. Short aliases like ``kokoro``/``whisper`` then fell into
    ``_ensure_model_downloaded`` and 404'd at HF, while full HF ids
    of audio models (``mlx-community/Kokoro-82M-bf16``) downloaded
    successfully but crashed in ``mlx_lm.load_model`` because they
    have no safetensors. Bo r10-R1: 0/8 audio aliases boot on 0.8.11.

    The fix routes audio names through a SEPARATE serve path that
    skips the text-model loader entirely. This helper returns the
    resolved registry entry (so the dispatcher knows the HF id, type,
    family, voice list) or ``None`` if the name isn't audio. ``None``
    falls through to the legacy text path unchanged — text-model boot
    paths must not regress.
    """
    from .audio.registry import resolve_audio_alias

    return resolve_audio_alias(model_name)


def _resolve_audio_download_alias(command: str | None, model: str) -> str | None:
    """Resolve a short audio alias to its concrete HF id for ``pull``/``rm``.

    #991: the CLI's alias resolver (``resolve_model``) only knows *text*
    aliases (``aliases.json``); audio aliases live in the separate audio
    registry and resolve via :func:`resolve_audio_alias`. ``serve`` keeps
    the short alias and resolves it at request time (see
    :func:`_resolve_audio_model_for_serve` and the route-level
    ``TTS_MODEL_ALIASES`` / ``STT_MODEL_ALIASES`` lookup), but ``pull`` and
    ``rm`` consume ``args.model`` verbatim with no request-time path:

      * ``pull`` — the R2 mirror catalog is keyed by ``hf_path``, so a bare
        alias misses the mirror and then 404s at HF
        (``snapshot_download("whisper")``).
      * ``rm`` — the HF cache is scanned by ``models--<owner>--<repo>``,
        which a bare alias can never match.

    Returns the resolved HF id when ``command`` is ``pull``/``rm`` AND
    ``model`` is a known audio alias; otherwise ``None`` — no rewrite, so
    ``serve``/``chat``/``bench`` keep the short alias and non-audio names
    fall through to the text path unchanged.
    """
    if command not in {"pull", "rm"}:
        return None
    from .audio.registry import resolve_audio_alias

    entry = resolve_audio_alias(model)
    return entry.hf_id if entry is not None else None


def _prepare_audio_runtime_requirements(model: str) -> None:
    """Prepare catalog requirements, leaving failure policy to the caller."""
    from rapid_mlx.audio.registry import runtime_requirements_for
    from rapid_mlx.audio.runtime_requirements import prepare_runtime_requirement

    for requirement in runtime_requirements_for(model):
        print(f"\n  Runtime requirement: {requirement.kind} {requirement.name}")
        prepare_runtime_requirement(requirement)


def _prepare_serve_audio_runtime_requirements(args, entry) -> None:
    """Best-effort preparation while online; keep audio engines lazy."""
    from rapid_mlx import model_downloads
    from rapid_mlx.audio.registry import runtime_requirements_for

    if model_downloads.disabled():
        return
    from huggingface_hub import constants as hf_constants

    if hf_constants.HF_HUB_OFFLINE:
        return
    if not runtime_requirements_for(entry.hf_id):
        return
    try:
        from rapid_mlx.audio.runtime_requirements import AudioRuntimePreparationError
    except ImportError:
        # The route-level 503 already explains a missing audio extra.
        return

    shown = getattr(args, "_original_alias", None) or entry.alias
    try:
        _prepare_audio_runtime_requirements(entry.hf_id)
    except AudioRuntimePreparationError as exc:
        print(
            f"  Warning: could not prepare the audio runtime for '{shown}': {exc}",
            file=sys.stderr,
        )
        print(
            "  Requests that need it will return 503 until you run "
            f"'rapid-mlx pull {shown}' while online.",
            file=sys.stderr,
        )


def _serve_audio_mode(args, entry) -> None:
    """Bind the audio-only serve path for a resolved registry entry.

    R10-C1 audio-serve-mode. Pre-fix every ``rapid-mlx serve kokoro``
    crash-looped because the text-model boot path was the ONLY path:

    1. ``_ensure_model_downloaded(args.model)`` queried HF for the
       short alias and 404'd — there's no ``hf.co/kokoro`` repo.
    2. Even when the user supplied a full HF id, ``load_model``
       (text path) called ``mlx_lm.load_model`` which expects
       safetensors. Audio repos ship npz/mlx weights, so the loader
       crashed with "no safetensors found".
    3. ``pflash.validate_model_support`` and the parser auto-detection
       both consult ``args.model`` assuming it's a text-LM alias —
       a wrong tool for audio.

    The audio-serve-mode bypasses all of the above:

    * Print the resolved alias -> HF id banner so the operator sees
      the same alias-resolution UX they get for text models.
    * Stamp the resolved HF id on ``args.model`` so the audio routes
      treat it as a known engine (``STT_MODEL_ALIASES`` /
      ``TTS_MODEL_ALIASES`` map both the short and full forms).
    * Capture the alias on ``server._model_alias`` so ``/v1/models``
      advertises it.
    * Configure server security knobs (api-key, body-size cap, CORS)
      the SAME way the text path does — audio endpoints share the
      same middleware stack.
    * Skip the text-LM loader. The audio engines are loaded LAZILY
      on the first request by the route handlers (``STTEngine.load``
      / ``TTSEngine.load``), so there's nothing to boot at startup —
      and a Kokoro/Whisper weight download mid-boot would only add
      cold-start latency without buying anything.
    * Run uvicorn with the same FastAPI ``app`` text models use; the
      ``/v1/audio/*`` routes are already mounted on it.
    """
    import sys

    # Late imports — audio mode runs on the lighter base install +
    # ``[audio]`` extra; we don't want the text-LM engine machinery to
    # boot until / unless it's actually needed.
    from . import server
    from .server import app

    uvicorn_log_level = server.configure_logging(args.log_level)

    # Stamp the resolved model id so the audio routes find the same
    # alias mapping the registry has. ``server._model_alias`` is read
    # by ``/v1/models`` to surface the operator-facing alias name;
    # ``server._model_name`` / ``server._model_path`` populate
    # ``ServerConfig.model_name`` / ``model_path`` so /v1/models lists
    # the served audio model (codex r1 HIGH #1 follow-up).
    if hasattr(args, "_original_alias") and args._original_alias is not None:
        server._model_alias = args._original_alias
    else:
        # No prior alias hop (e.g. user passed a full HF id). Use the
        # short alias from the registry so /v1/models still shows the
        # friendly name, not the bare HF path.
        server._model_alias = entry.alias
    # R11-K / task #258: honor ``--served-model-name`` on the audio
    # path, mirroring the text-mode contract at ``server.load_model``
    # (``_model_name = served_model_name or model_name``). Pre-fix the
    # audio dispatcher ignored the flag, so operators wrapping
    # ``rapid-mlx serve kokoro`` behind a gateway with a stable
    # ``model_name`` saw the raw HF id on ``/v1/models`` and the
    # gateway's model-id allowlist 404'd. The underlying HF id stays
    # on ``_model_path`` (cache dir / engine input), and the friendly
    # short alias stays on ``_model_alias`` so ``/v1/models`` lists
    # both the custom name AND the alias — same wire shape as text.
    _served_name = getattr(args, "served_model_name", None)
    server._model_name = _served_name or entry.hf_id
    server._model_path = entry.hf_id

    # Mirror the text path's security configuration. Audio routes use
    # the SAME middleware stack as chat/embeddings — the same env vars
    # and CLI flags govern auth + body-size caps + CORS. Diverging
    # here would silently weaken the deployment posture for anyone who
    # added ``--api-key`` to their ``rapid-mlx serve kokoro`` command.
    _configure_engineless_server_security(args, server)
    server._max_prompt_tokens = getattr(args, "max_prompt_tokens", None)
    server._context_length = getattr(args, "context_length", None)
    from .config import get_config

    get_config().context_length = server._context_length

    # CRITICAL: copy the just-set server globals into the
    # ServerConfig singleton the middleware actually reads.
    # ``server.load_model`` does this on the text path (calls
    # ``_sync_config`` after wiring globals); the audio path skips
    # ``load_model`` so we must call it explicitly here. Without this
    # sync the auth middleware reads ``cfg.api_key`` (still ``None``
    # because nothing populated it) instead of ``server._api_key``,
    # so ``rapid-mlx serve kokoro --api-key SECRET`` would silently
    # accept unauthenticated /v1/audio/* requests. Codex r1 HIGH #1.
    server._sync_config()

    # Task #292: register ``/v1/audio/*`` routes. ``server._model_alias``
    # / ``server._model_name`` were just stamped with the registry-known
    # audio alias above, so the registry-driven branch of
    # :func:`register_audio_routes_if_enabled` is what fires here — the
    # ``--enable-audio`` flag is for the text-mode-with-audio escape
    # hatch, not the audio-mode boot path. Skipping the call would leave
    # text-only behaviour on an audio server, with /v1/audio/* returning
    # 404 (the exact symmetric mistake the unconditional pre-fix made on
    # text-only servers). Idempotent — safe even if a future refactor
    # adds a second call site.
    server.register_audio_routes_if_enabled()
    _prepare_serve_audio_runtime_requirements(args, entry)

    # Print the resolution banner so the operator sees what loaded.
    family_tag = f"[audio:{entry.type}]"
    shown_alias = getattr(args, "_original_alias", args.model)
    print()
    print(f"  Audio mode: {shown_alias} → {entry.hf_id} {family_tag}")
    if entry.type == "tts" and entry.default_voice:
        print(f"  Default voice: {entry.default_voice}")
    if entry.type == "stt" and entry.languages:
        print(f"  Languages: {entry.languages}")
    print(
        "  Audio engines load lazily on the first /v1/audio/* request "
        "(no boot-time weight download)."
    )

    # R11-K / task #258: honor ``--embedding-model`` on the audio
    # path. The shared helper (``_load_embedding_model_or_exit``) is
    # intentionally orthogonal to the text-LM engine — it only goes
    # through ``server.load_embedding_model`` — so audio + embedding
    # compose cleanly: the audio engines stay lazy on /v1/audio/*
    # while the embeddings sidecar serves /v1/embeddings from the
    # same FastAPI app. Mirrors the text-mode call site at
    # ``serve_command`` (post-``load_model``); see the helper's
    # docstring "Audio-mode integration" note (R11-K coordination)
    # — single source of truth for the install + alias + error wrap.
    # Ordered after the banner so the operator sees the audio model
    # banner FIRST (matches the text-mode visual ordering where the
    # ``Model:`` line prints before ``Pre-loading embedding model:``).
    if getattr(args, "embedding_model", None):
        _load_embedding_model_or_exit(args, server.load_embedding_model)
    if getattr(args, "rerank_model", None):
        _load_rerank_model_or_exit(args, server.load_rerank_model)

    # Stamp the bind source-of-truth so the post-bind "Ready:" banner
    # prints the right URL. Mirrors the text-path block.
    host_display = "localhost" if args.host == "0.0.0.0" else args.host
    listen_fd = getattr(args, "listen_fd", None)

    if listen_fd is not None:
        print(
            f"  Starting server on inherited fd {listen_fd} "
            "(audio routes ready immediately)"
        )
    else:
        print(
            f"  Starting server on http://{host_display}:{args.port} "
            "(audio routes ready immediately)"
        )

    # Audio servers are often launched by launchd or another supervisor. Keep
    # the passive update notice in stderr startup logs even without a TTY.
    from rapid_mlx import update_refresh
    from rapid_mlx._version_check import (
        print_staleness_warning_if_any,  # pragma: no cover
    )
    from rapid_mlx.config import get_config  # pragma: no cover - boot-time path

    update_refresh.start(announced=print_staleness_warning_if_any(allow_non_tty=True))
    print()

    _cfg = get_config()
    _cfg.bind_host = None
    _cfg.bind_port = None
    _cfg.bind_listen_fd = None
    if listen_fd is None:
        _cfg.bind_host = host_display
        _cfg.bind_port = args.port
    else:
        _cfg.bind_listen_fd = listen_fd

    # Use sys.stdout.flush so the banner lands before uvicorn's own
    # startup logs interleave — operators expect to see the audio
    # banner FIRST.
    sys.stdout.flush()

    _run_uvicorn(app, args, uvicorn_log_level)
    _hard_exit_after_serve()


# Auth, body-size, CORS, trusted-host and rate-limit setup for serve modes
# that skip ``server.load_model`` (audio-only, retrieval-only).
def _configure_engineless_server_security(args, server) -> None:
    import os

    from .middleware.auth import configure_rate_limiter

    server._api_key = server._resolve_api_key(args.api_key)
    server._default_timeout = args.timeout

    _max_body_arg = getattr(args, "max_request_bytes", None)
    if _max_body_arg is not None:
        server._max_request_bytes = max(0, int(_max_body_arg))
    else:
        _env = os.environ.get("RAPID_MLX_MAX_REQUEST_BYTES", "").strip()
        if _env:
            try:
                server._max_request_bytes = max(0, int(_env))
            except ValueError:
                server._max_request_bytes = 8 * 1024 * 1024

    # Body-receive timeout — same env-driven hook the text path uses.
    _apply_body_receive_timeout_env(server)

    # CORS — same friendly default the text path uses.
    server.configure_cors_from_env(args.cors_origins)
    # WH-1: OPT-IN Host-header allowlist (DNS-rebinding hardening).
    server.configure_trusted_hosts(getattr(args, "trusted_hosts", None))
    if args.rate_limit > 0:
        server._rate_limiter = configure_rate_limiter(args.rate_limit, enabled=True)


def _serve_retrieval_only_mode(args) -> None:
    """Serve ``/v1/embeddings`` and/or ``/v1/rerank`` without a primary model.

    Lets scaled deployments run dedicated embedding or rerank replicas without
    a chat model on disk. Chat/completion routes answer 503 because no engine
    is loaded.
    """
    import sys

    from . import server
    from .config import get_config
    from .server import app

    uvicorn_log_level = server.configure_logging(args.log_level)
    _configure_engineless_server_security(args, server)
    server._sync_config()
    if getattr(args, "embedding_model", None):
        _load_embedding_model_or_exit(args, server.load_embedding_model)
    if getattr(args, "rerank_model", None):
        _load_rerank_model_or_exit(args, server.load_rerank_model)

    from . import update_refresh
    from ._version_check import print_staleness_warning_if_any

    announced = print_staleness_warning_if_any(allow_non_tty=True)
    update_refresh.start(announced=announced)

    print()
    print("  Retrieval-only mode: no primary model loaded.")
    host_display = "localhost" if args.host == "0.0.0.0" else args.host
    listen_fd = getattr(args, "listen_fd", None)
    cfg = get_config()
    cfg.bind_host = None
    cfg.bind_port = None
    cfg.bind_listen_fd = None
    if listen_fd is None:
        cfg.bind_host = host_display
        cfg.bind_port = args.port
        print(f"  Starting server on http://{host_display}:{args.port}")
    else:
        cfg.bind_listen_fd = listen_fd
        print(f"  Starting server on inherited fd {listen_fd}")
    print()
    sys.stdout.flush()

    _run_uvicorn(app, args, uvicorn_log_level)
    _hard_exit_after_serve()


def _load_embedding_model_or_exit(args, load_fn) -> None:
    """Pre-load ``--embedding-model`` with the H-08 install guard and
    the D-EMBED-ALIAS alias-resolution + clean error-wrapping path.

    Lifted out of ``serve_command`` so the dispatch sequence can be
    unit-tested without booting the full engine — the pr_validate
    codex r0 BLOCKING #1 noted that the in-test exercising the
    behaviour at module scope didn't actually invoke the CLI path,
    so a regression that removed the alias resolution would pass.
    Calling this helper directly gives the test surgical coverage.

    ``args`` mirrors the ``argparse.Namespace`` shape — only
    ``embedding_model`` is read and (on alias hit) mutated.
    ``load_fn`` is the embedding-loader callable
    (``rapid_mlx.server.load_embedding_model``) — passed in so tests
    can mock it without monkeypatching the server module.

    Failure modes that exit cleanly:

    * Missing ``[embeddings]`` extra → ``sys.exit(2)`` with install
      hint (H-08, ``require_mlx_embeddings_or_exit``).
    * Loader raises ``ModelNotFoundError`` / ``RepositoryNotFoundError``
      / ``FileNotFoundError`` → ``sys.exit(1)`` with an actionable
      hint pointing at the alias registry and the canonical HF id
      format. Any OTHER ``Exception`` re-raises so unrelated bugs
      surface with their real trace.

    Audio-mode integration (deferred #258 / r11-K coordination): if
    ``_serve_audio_mode`` ever needs to honour ``--embedding-model``
    (e.g. an STT lane that exposes embeddings of the transcript), the
    audio path MUST route through this helper rather than duplicate
    the guard logic. The probe + alias resolve + error-wrap are a
    single source of truth — a second copy in the audio dispatcher
    would drift on the next H-08/H-09/H-13 follow-up. The helper is
    intentionally independent of the text-LM serve path so the audio
    boot path can call it without dragging in the chat-engine
    machinery.
    """
    from .embedding import require_mlx_embeddings_or_exit
    from .embedding_backend import is_native_embedding_model

    if is_native_embedding_model(args.embedding_model):
        require_mlx_embeddings_or_exit(args.embedding_model)
    else:
        require_mlx_embeddings_or_exit()

    original_embed = args.embedding_model
    resolved_embed, did_resolve = _resolve_embedding_alias(original_embed)
    if did_resolve:
        print(f"  Embedding alias: {original_embed} → {resolved_embed}")
        args.embedding_model = resolved_embed
    print(f"Pre-loading embedding model: {args.embedding_model}")
    # Bind to the concrete not-found classes the loader can raise
    # (mlx_embeddings.utils.ModelNotFoundError +
    # huggingface_hub.errors.RepositoryNotFoundError/EntryNotFoundError
    # + stdlib FileNotFoundError for the local-path branch). Any OTHER
    # exception class falls through unchanged so unrelated bugs (corrupt
    # safetensors mid-load, Metal OOM, schema mismatch) surface with
    # their real trace — pr_validate codex r1 NIT closure (the prior
    # ``"not found"`` substring match was too loose).
    # Validate the embedding input-length setting up front so a bad value
    # is a clean usage error (exit 2), not a mid-load crash (issue #1381).
    from .embedding import normalize_max_length_setting

    try:
        max_length = normalize_max_length_setting(
            getattr(args, "embedding_max_length", "auto")
        )
    except ValueError as exc:
        print(f"error: --embedding-max-length {exc}", file=sys.stderr)
        _serve_usage_exit(cause=exc)
    overflow_policy = getattr(args, "embedding_overflow_policy", "truncate")

    not_found_exc_classes = _embedding_not_found_exception_classes()
    try:
        load_fn(
            args.embedding_model,
            lock=True,
            # /v1/embeddings answers 503 unless --embedding-model preloads a
            # locked model here (no lazy load without it), so the input cap
            # only needs to travel with this preload.
            max_inputs=getattr(args, "embedding_max_inputs", 2048),
            max_length=max_length,
            overflow_policy=overflow_policy,
        )
    except not_found_exc_classes as exc:
        print(
            f"\n  Error: --embedding-model '{original_embed}' could not "
            f"be loaded ({type(exc).__name__}: {exc})."
        )
        print(
            "  Tip: use a registered embedding alias (see "
            "``rapid-mlx ls`` for the list — e.g. "
            "``embeddinggemma-300m-6bit``) or pass the full "
            "HuggingFace id (e.g. "
            "``mlx-community/embeddinggemma-300m-6bit``).\n"
        )
        raise SystemExit(1) from exc
    print(f"Embedding model loaded: {args.embedding_model}")


def _load_rerank_model_or_exit(args, load_fn) -> None:
    """Pre-load ``--rerank-model`` (alias-resolved) or exit with a clean error.

    ``load_fn`` is ``rapid_mlx.server.load_rerank_model``, passed in so tests
    can substitute it.
    """
    from .model_aliases import resolve_model
    from .rerank import UnsupportedRerankModelError, normalize_max_length

    try:
        max_length = normalize_max_length(getattr(args, "rerank_max_length", "auto"))
    except ValueError as exc:
        print(f"error: --rerank-max-length {exc}", file=sys.stderr)
        _serve_usage_exit(cause=exc)

    original = args.rerank_model
    resolved = resolve_model(original)
    if resolved != original:
        print(f"  Rerank alias: {original} → {resolved}")
        args.rerank_model = resolved
    print(f"Pre-loading rerank model: {args.rerank_model}")
    try:
        load_fn(
            args.rerank_model,
            max_documents=getattr(args, "rerank_max_documents", 1000),
            max_length=max_length,
            overflow_policy=getattr(args, "rerank_overflow_policy", "truncate"),
            instruction=getattr(args, "rerank_instruction", None),
            prompt=getattr(args, "rerank_prompt", None),
            model_family=getattr(args, "rerank_model_family", None),
        )
    except UnsupportedRerankModelError as exc:
        print(f"\n  Error: --rerank-model {exc}\n")
        raise SystemExit(1) from exc
    except _embedding_not_found_exception_classes() as exc:
        print(
            f"\n  Error: --rerank-model '{original}' could not be loaded "
            f"({type(exc).__name__}: {exc})."
        )
        print(
            "  Tip: pass the full HuggingFace id of a supported reranker "
            "(e.g. ``mlx-community/Qwen3-Reranker-0.6B-mxfp8``) or a local "
            "model directory.\n"
        )
        raise SystemExit(1) from exc
    print(f"Rerank model loaded: {args.rerank_model}")


def _check_disk_space(
    model_name: str,
    force: bool = False,
    *,
    revision_override: str | None = None,
    allow_patterns: list[str] | None = None,
) -> None:
    """Verify there's enough disk space to download the model.

    Queries HuggingFace for the repo size and compares with available space
    on the resolved HF cache filesystem (respects ``HF_HOME`` /
    ``HF_HUB_CACHE`` rather than the hard-coded ``~/.cache/huggingface``).

    Behaviour:

    - Model is already a local path → return.
    - Files already cached for the selected Hub revision are excluded from the
      required download size. A pinned product lane may also narrow the check
      to its declared runtime files.
    - HF API call fails (offline, gated repo, etc.) → return silently. The
      loader's 404/auth handlers will surface the real error if there is one.
    - Determined size and disk is insufficient → print actionable error
      and ``sys.exit(1)``. ``force=True`` warns instead of aborting.

    The previous behaviour was to print a soft warning then continue. Users
    burned 30+ minutes downloading a 141 GB model on an 8.8 GB disk before
    HF Hub crashed with ``OSError: No space left on device``.
    """
    _check_download_disk_space(
        _missing_download_bytes(
            model_name,
            revision_override=revision_override,
            allow_patterns=allow_patterns,
        ),
        force=force,
    )


def _missing_download_bytes(
    model_name: str,
    *,
    revision_override: str | None = None,
    allow_patterns: list[str] | None = None,
) -> int:
    """Estimate uncached selected bytes; return zero when no download is needed."""
    # Skip if model is a local path that already exists.
    if os.path.exists(model_name):
        return 0

    from rapid_mlx import model_downloads

    if model_downloads.disabled() or _cache_runnability(model_name) is True:
        return 0

    from rapid_mlx.model_aliases import resolve_hub_model, resolve_revision

    catalog_revision = resolve_revision(model_name)
    if catalog_revision is not None:
        model_name = resolve_hub_model(model_name)
    revision_override = revision_override or catalog_revision
    # Image loaders consume their verified local snapshot directly once every
    # runtime-required file is present.  Check that contract before comparing
    # against the Hub's *current* revision: a repo can advance after the local
    # snapshot was downloaded, and pricing the newer remote revision here
    # would reject a perfectly runnable warm start as a huge new download.
    # Text checkpoints retain the selective-loader fast path below.
    from rapid_mlx._download_gate import mflux_missing_weights

    if (
        revision_override is None or revision_override == catalog_revision
    ) and mflux_missing_weights(model_name) == []:
        return 0

    # Which directory inside the repo this alias actually needs. Resolved
    # OUTSIDE the cache probe below: that probe is best-effort and swallows
    # its own failures, and folding the prefix into it meant one flaky
    # ``try_to_load_from_cache`` call silently reverted the size estimate to
    # the whole repo — demanding disk for eight quantizations and refusing a
    # machine with ample room for the one being fetched.
    from rapid_mlx.model_aliases import checkpoint_prefix

    _prefix = None if allow_patterns is not None else checkpoint_prefix(model_name)

    # Keep the historical fast path for ordinary text-model repositories.
    # Their loaders may intentionally fetch only one of several weight formats,
    # so treating every uncached sibling as an impending download would count
    # optional artifacts that the selected loader never requests.
    try:
        from huggingface_hub import try_to_load_from_cache

        if revision_override is None and allow_patterns is None:
            cached_config = try_to_load_from_cache(
                model_name,
                f"{_prefix}config.json",
            )
            if isinstance(cached_config, str) and os.path.exists(cached_config):
                return 0
    except Exception:
        pass

    # Query HF for the current revision and repo size + free space on the
    # actual HF cache filesystem. Component-layout repositories such as mflux
    # have no root config.json, so exclude each file already cached at the
    # current revision instead of assuming the entire snapshot is missing.
    # Only this alias's checkpoint counts — a subfolder-per-quant repo would
    # otherwise demand disk for seven quantizations nobody asked for.
    try:
        from huggingface_hub import model_info, try_to_load_from_cache

        from rapid_mlx._download_gate import (
            _HF_API_TIMEOUT_SECONDS,
            call_with_deadline,
        )
        from rapid_mlx._mirror import _packaged_digest_info
        from rapid_mlx.model_aliases import subfolder_allow_patterns

        selection = (
            allow_patterns
            if allow_patterns is not None
            else subfolder_allow_patterns(model_name)
        )
        info = (
            _packaged_digest_info(model_name, revision_override, selection)
            if revision_override is not None
            else None
        )
        if info is None:
            metadata_kwargs: dict[str, object] = {"files_metadata": True}
            if revision_override is not None:
                metadata_kwargs["revision"] = revision_override
            info = call_with_deadline(
                model_info,
                _HF_API_TIMEOUT_SECONDS,
                model_name,
                **metadata_kwargs,
            )
        revision = getattr(info, "sha", None)
        if selection is not None:
            from fnmatch import fnmatchcase

            def _selected(filename: str) -> bool:
                return any(fnmatchcase(filename, pattern) for pattern in selection)
        else:
            from rapid_mlx.byom.preflight import (
                in_nested_checkpoint,
                nested_checkpoint_dirs,
            )

            # Root checkpoint with per-quantization sibling folders: the
            # loader reads only the root, so only the root is downloaded.
            _nested = (
                ()
                if _prefix
                else nested_checkpoint_dirs(
                    s.rfilename
                    for s in (getattr(info, "siblings", None) or [])
                    if isinstance(getattr(s, "rfilename", None), str)
                )
            )

            def _selected(filename: str) -> bool:
                if _prefix:
                    return filename.startswith(_prefix)
                return not in_nested_checkpoint(filename, _nested)

        siblings = [
            sibling
            for sibling in (getattr(info, "siblings", None) or [])
            if hasattr(sibling, "size")
            and hasattr(sibling, "rfilename")
            and _selected(sibling.rfilename)
        ]
        model_size_bytes = 0
        for sibling in siblings:
            try:
                cached = try_to_load_from_cache(
                    model_name,
                    sibling.rfilename,
                    revision=revision,
                )
                is_cached = isinstance(cached, str) and os.path.exists(cached)
            except Exception:
                # A cache lookup is only an optimization. If it is unreadable,
                # retain the file in the conservative download estimate.
                is_cached = False
            if not is_cached:
                model_size_bytes += sibling.size or 0
        return model_size_bytes
    except Exception:
        # Metadata failures defer to the loader's own error handling.
        return 0


def _download_disk_space_status(
    model_size_bytes: int,
) -> tuple[bool | None, int | None, str | None]:
    """Return download admission, free cache bytes, and the refusal diagnostic."""
    if model_size_bytes == 0:
        return None, None, None  # Nothing left to download (or size unavailable).
    try:
        from rapid_mlx._mirror import _cache_disk_space

        probe, available_bytes = _cache_disk_space()
        # ~10% headroom for temp files during xet_get / move-into-place.
        required_bytes = int(model_size_bytes * (1 + _DOWNLOAD_DISK_HEADROOM))
        if available_bytes >= required_bytes:
            return True, available_bytes, None
        message = (
            "  Error: Insufficient disk space for download.\n"
            f"    Download size: {model_size_bytes / 1e9:>7.1f} GB\n"
            f"    Free space:    {available_bytes / 1e9:>7.1f} GB  ({probe})\n"
            f"    Need to free:  {(required_bytes - available_bytes) / 1e9:>7.1f} GB  "
            f"(includes {_DOWNLOAD_DISK_HEADROOM:.0%} working space for the download)"
        )
        return False, available_bytes, message
    except Exception:
        # An unavailable size or disk probe must not block the real download.
        return None, None, None


def _check_download_disk_space(model_size_bytes: int, force: bool = False) -> None:
    """Apply the download headroom and existing disk-space error policy."""
    fits, _, message = _download_disk_space_status(model_size_bytes)
    if fits is not False:
        return
    print(file=sys.stderr)
    print(message, file=sys.stderr)
    print(file=sys.stderr)
    print("  Suggestions:", file=sys.stderr)
    print(
        "    - Free disk space, or set HF_HOME to a drive with more room",
        file=sys.stderr,
    )
    print("    - Pick a smaller variant: rapid-mlx models", file=sys.stderr)
    if not force:
        print(
            "    - Bypass this check (download will likely fail mid-way): "
            "--force-disk-check",
            file=sys.stderr,
        )
        print(file=sys.stderr)
        raise SystemExit(1) from OSError("Insufficient download disk space")
    # ``force=True``: warn loudly, let the user proceed at their own risk.
    print("  --force-disk-check set — proceeding anyway.", file=sys.stderr)
    print(file=sys.stderr)


def _resolve_cached_hf_config(
    repo_id: str, pinned_revision: str | None
) -> tuple[str | None, str | None]:
    """Resolve a local config without guessing among unpinned snapshots."""
    try:
        from huggingface_hub import try_to_load_from_cache
        from huggingface_hub.constants import HF_HUB_CACHE
        from huggingface_hub.file_download import repo_folder_name

        cached = try_to_load_from_cache(
            repo_id=repo_id,
            filename="config.json",
            **({"revision": pinned_revision} if pinned_revision else {}),
        )
        if isinstance(cached, str) and os.path.isfile(cached):
            return cached, None
        repo_root = os.path.join(
            HF_HUB_CACHE, repo_folder_name(repo_id=repo_id, repo_type="model")
        )
        if not os.path.isdir(repo_root):
            return None, f"{repo_id} is not in the local cache"
        if not pinned_revision and os.path.lexists(
            os.path.join(repo_root, "refs", "main")
        ):
            return None, f"local cache for {repo_id} has no config.json at refs/main"
        revision = pinned_revision
        if not revision:
            snapshots_root = os.path.join(repo_root, "snapshots")
            snapshots = (
                [entry.name for entry in os.scandir(snapshots_root) if entry.is_dir()]
                if os.path.isdir(snapshots_root)
                else []
            )
            if len(snapshots) != 1:
                return None, (
                    f"local cache for {repo_id} has {len(snapshots)} snapshots "
                    "and no refs/main; cannot choose one"
                )
            revision = snapshots[0]
        cached = try_to_load_from_cache(
            repo_id=repo_id, filename="config.json", revision=revision
        )
        if isinstance(cached, str) and os.path.isfile(cached):
            return cached, None
        return (
            None,
            f"local cache for {repo_id} has no config.json at revision {revision}",
        )
    except Exception:
        return None, f"local cache for {repo_id} could not be inspected"


def _cached_hf_config_is_absent(repo_id: str, reason: str) -> bool:
    """Distinguish download-repairable absence from cache inspection failures."""
    return reason.endswith("is not in the local cache") or reason.startswith(
        f"local cache for {repo_id} has no config.json at "
    )


def _gather_kv_cache_dtype_inputs(model_name: str) -> tuple[dict | None, dict | None]:
    """Best-effort collect the inputs ``resolve_kv_cache_dtype`` consumes.

    R15 task #300: the safelist that downgrades int4 → bf16 for sliding-
    window and MLA models needs the HF ``config.json`` (``sliding_window``,
    ``q_lora_rank`` / ``kv_lora_rank``) plus any alias-level
    ``sliding_window`` / ``is_mla`` hints. We intentionally avoid
    network fetches here — both signals come from data that's already
    on disk (aliases.json) or that will be downloaded for the model
    load anyway (HF config). If neither is available (offline, gated
    repo, brand-new release), the substring fallback in
    :func:`rapid_mlx.kv_cache_dtype.resolve_kv_cache_dtype` still catches
    the documented families by name.

    Returns:
        A ``(hf_config, alias_metadata)`` pair. Either or both may be
        ``None`` when the inputs aren't reachable.
    """
    hf_cfg: dict | None = None
    alias_meta: dict | None = None
    pinned_revision: str | None = None

    # Alias metadata — pull straight from the loaded profile so a
    # contributor-curated override (``"sliding_window": true``) wins
    # over the substring heuristic.
    try:
        from .model_aliases import resolve_profile

        profile = resolve_profile(model_name)
        if profile is not None:
            pinned_revision = (
                profile.revision
                or getattr(profile, "tensorfold_target_revision", None)
                or getattr(profile, "dflash_target_revision", None)
            )
            alias_meta = {
                "hf_path": getattr(profile, "hf_path", None),
                # AliasProfile doesn't have ``sliding_window`` / ``is_mla``
                # fields today (R15 #300 intentionally avoids a frozen-
                # dataclass schema bump). The substring fallback covers
                # the in-tree aliases; we leave the hook here so a
                # future closed-key extension picks them up automatically.
                "sliding_window": getattr(profile, "sliding_window", False),
                "is_mla": getattr(profile, "is_mla", False),
            }
    except Exception:
        # Alias resolution must never block server start. The substring
        # fallback covers the documented families even with no profile.
        alias_meta = None

    # HF config — read from the local HF cache only. We're inside the
    # serve preflight path so a network round-trip would be cheap (the
    # model load follows immediately anyway), but staying file-local
    # keeps this helper safe to call in tests and air-gapped installs.
    try:
        import json as _json
        import os as _os

        hf_path = (alias_meta or {}).get("hf_path") or model_name
        # Local model directory (e.g. a freshly ``mlx_lm convert``-ed
        # ``-rapid`` build served by path): read its ``config.json``
        # directly. ``try_to_load_from_cache`` only resolves HF repo ids,
        # so without this a local path yields ``hf_cfg=None`` and the MTP
        # eligibility gate wrongly rejects an otherwise-eligible checkpoint.
        _local_cfg = _os.path.join(model_name, "config.json") if model_name else None
        if _local_cfg and _os.path.isfile(_local_cfg):
            with open(_local_cfg) as fh:
                hf_cfg = _json.load(fh)
        elif hf_path:
            cached, _ = _resolve_cached_hf_config(hf_path, pinned_revision)
            if cached and _os.path.exists(cached):
                with open(cached) as fh:
                    hf_cfg = _json.load(fh)
    except Exception:
        hf_cfg = None

    return hf_cfg, alias_meta


def _apply_mtp_cli_model_type_reconciliation(
    *,
    scheduler_config,
    hf_cfg_eligibility,
    logger=None,
    requested_depth: int | None = None,
    explicit_depth: bool = False,
) -> None:
    """Thread the eligibility gate's ``model_type`` down into
    ``SchedulerConfig.mtp_model_type``.

    Codex round-I BLOCKING #3 / round-K BLOCKING #2:
    ``serve_command`` reads the HF config on two paths — an early
    best-effort read that populates
    ``scheduler_config.mtp_model_type``, and a second read inside
    the MTP eligibility gate that decides accept/reject. Under a
    transient first-read failure (warm HF cache invalidated,
    filesystem hiccup, etc.), the first read returned ``None`` and
    the second read succeeded. The engine then treated the
    operator's explicit MTP speculative-config request as
    "non-CLI-vetted" and soft-skipped dispatch failures — silently
    degrading MTP to a no-op.

    This helper resolves the skew: it treats the eligibility gate's
    read as the source of truth (the gate accepted the config, so
    it MUST be correct), promotes ``model_type`` into
    ``scheduler_config.mtp_model_type``, and hard-fails at
    ``sys.exit(2)`` if the eligibility read somehow lacks a string
    ``model_type`` (should be unreachable per
    ``detect_mtp_eligibility``'s own gates, but defensive).

    Extracted so tests can drive this helper end-to-end. A
    purely-inline reconciliation block in ``serve_command`` would
    let tests still pass after the block was deleted, because
    replaying the logic inline in a test never exercises the
    production import path (round-K BLOCKING #2).

    Args:
      scheduler_config: The already-constructed ``SchedulerConfig``.
        Its ``mtp_model_type`` field is mutated in place.
      hf_cfg_eligibility: The dict returned by the eligibility
        gate's ``_gather_kv_cache_dtype_inputs`` call.
      logger: Optional ``logging.Logger``. If provided, a warning is
        emitted when the CLI-thread read disagreed with the
        eligibility read. Kept optional so tests don't have to
        conjure a real logger; the ``print`` fallback below covers
        the ``None`` case with the same operator-visible message.
    """
    _eligibility_model_type: str | None = None
    if isinstance(hf_cfg_eligibility, dict):
        _mt_from_eligibility = hf_cfg_eligibility.get("model_type")
        if isinstance(_mt_from_eligibility, str):
            _eligibility_model_type = _mt_from_eligibility
    if _eligibility_model_type is None:
        # Should be unreachable: detect_mtp_eligibility gates on a
        # dict-shaped config with a string model_type. But if some
        # detector refactor ever relaxes that invariant, we MUST
        # hard-fail rather than boot in the silent-skip state.
        print(
            "error: MTP speculative-config eligibility passed but the CLI "
            "could not extract config.json::model_type — this is a "
            "plumbing skew between detect_mtp_eligibility (accepted "
            "the config) and this CLI reconciliation block. Refusing "
            "to boot: the engine's dispatch requires the CLI-vetted "
            "model_type to hard-fail on non-attached dispatch results "
            "(round-E BLOCKER #2 contract). File an issue with the "
            'output of `python -c "import json; '
            "print(json.load(open('config.json')).get('model_type'))\" "
            "run in the model directory.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    # If the earlier best-effort read succeeded but disagreed with
    # the eligibility read, prefer the eligibility read — it drives
    # the accept/reject decision, so it MUST be the source of truth
    # for the dispatch-side CLI-vetted marker.
    _prior = getattr(scheduler_config, "mtp_model_type", None)
    if _prior is not None and _prior != _eligibility_model_type:
        _msg = (
            "[MTP] CLI-thread config read disagreed with the "
            "eligibility gate on model_type (%r vs %r); using the "
            "eligibility gate's value."
        )
        if logger is not None:
            logger.warning(_msg, _prior, _eligibility_model_type)
        else:
            print(_msg % (_prior, _eligibility_model_type), file=sys.stderr)
    scheduler_config.mtp_model_type = _eligibility_model_type
    scheduler_config.mtp_depth_explicit = explicit_depth
    if requested_depth is None:
        return
    try:
        scheduler_config.mtp_max_k = _resolve_mtp_depth_for_model(
            _eligibility_model_type,
            requested_depth,
            explicit=explicit_depth,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        _serve_usage_exit()
    if (
        _eligibility_model_type in {"qwen4_exp", "qwen4_moe"}
        and explicit_depth
        and scheduler_config.mtp_max_k == 2
    ):
        # K=2 is qualified with compact indexed-QSA verification. Make the
        # public opt-in self-contained while preserving an explicit operator
        # override for fallback/debug comparisons.
        os.environ.setdefault("RAPID_MLX_QSA_INDEXED_SPLITK", "1")


def _resolve_mtp_depth_for_model(
    model_type: str | None,
    requested: int,
    *,
    explicit: bool,
) -> int:
    """Return the validated native-MTP depth for a checkpoint family."""

    if model_type not in {"qwen4_exp", "qwen4_moe"}:
        return requested
    if not explicit:
        # Keep the production default at the previously qualified K=1.
        # K=2 is an explicit-only capability because its indexed-QSA speedup
        # is qualified at ultra-long context, not across shorter prompts.
        return 1
    if model_type == "qwen4_moe":
        # Only K=1 is qualified for Qwen4 MoE; the chained K=2 path was
        # qualified on Flash-Next's long-context indexed-QSA workload only.
        if requested != 1:
            raise ValueError(
                "Qwen4 native MTP currently supports num_speculative_tokens=1"
            )
        return requested
    if requested not in {1, 2}:
        raise ValueError(
            "Qwen3.8 Flash-Next native MTP currently supports "
            "num_speculative_tokens in [1, 2]"
        )
    return requested


def _smaller_alias_for_this_mac(user_typed: str, total_ram_gb: float) -> str | None:
    """Name a curated alias that fits this Mac, for a memory-floor refusal."""
    try:
        from .recommendations import memory_tier_recommendation

        return memory_tier_recommendation(total_ram_gb, exclude=user_typed)
    except Exception:
        return None


def _check_alias_min_memory(user_typed: str, *, stream=None) -> None:
    """Apply the alias-level unified-memory warning or hard admission floor.

    codex #1069 round 3 [NIT #3]: fires alongside (and before) the
    generic model-size / pressure check in ``_check_memory_capacity``.
    That check reads live weights + free RAM, so it can only warn AFTER
    the download completes (or from the HF file-size API, which lags).
    This one fires up front from the alias profile so a user on a 128
    GB Max sees the actionable pointer BEFORE the 166 GB
    ``hy3-preview-4bit`` download starts.

    Most aliases warn so an operator with a borderline or unusual host can
    still opt in. Profiles with ``enforce_min_memory`` fail before download or
    load because their measured peak is unsafe below the declared floor.
    Silent no-op when:
      - The alias has no ``min_memory_gb`` metadata (every model we
        ship under 100 GB weights).
      - The model has no built-in alias profile (direct HF paths that match a
        built-in profile inherit its floor through reverse-path resolution).
      - psutil is unavailable / raises.
    """
    try:
        from .model_aliases import resolve_profile

        profile = resolve_profile(user_typed)
    except Exception:
        return
    if profile is None:
        return
    from .byom.preflight import effective_memory_profile, ssd_offload_hint

    raw_profile, profile = profile, effective_memory_profile(profile)
    floor_gb = getattr(profile, "min_memory_gb", None)
    if floor_gb is None or floor_gb <= 0:
        return

    try:
        # Keep the generic alias gate independent of MLX imports. This path is
        # also exercised by Linux clients and by preflight commands that must
        # remain usable before the accelerator runtime is available.
        import psutil

        total_ram_bytes = psutil.virtual_memory().total
        total_ram_gb = total_ram_bytes / (1024**3)
    except Exception:
        return
    if total_ram_gb <= 0:
        return
    if total_ram_gb >= floor_gb:
        return  # Machine is big enough — silent.

    from .byom.preflight import _enforced_memory_floor

    if _enforced_memory_floor(profile, total_ram_bytes):
        print(
            f"\n  Error: '{user_typed}' requires at least {floor_gb:.0f} GB "
            f"of unified memory; this Mac reports {total_ram_gb:.1f} GB.\n"
            "  Rapid-MLX is refusing the load because this checkpoint is not "
            "qualified below its memory floor and an undersized host may "
            "become unresponsive.\n",
            file=sys.stderr,
        )
        if hint := ssd_offload_hint(raw_profile, user_typed, total_ram_bytes):
            print(hint, file=sys.stderr)
        # The curated picks are text models, so only offer one for a text alias.
        is_text = getattr(raw_profile, "modality", "text") == "text"
        fitting = _smaller_alias_for_this_mac(user_typed, total_ram_gb)
        if is_text and fitting:
            print(f"  A smaller model that fits this Mac: {fitting}", file=sys.stderr)
        print("  Pick a smaller model: rapid-mlx models", file=sys.stderr)
        from .memory_budget import MetalPreflightError
        from .telemetry.server_start import set_exit_reason

        exc = SystemExit(1)
        set_exit_reason("memory_refused", exc=exc)
        raise exc from MetalPreflightError()

    if stream is None:
        stream = sys.stdout
    is_tty = stream.isatty() and "NO_COLOR" not in os.environ
    YELLOW = "\x1b[33m" if is_tty else ""
    BOLD = "\x1b[1m" if is_tty else ""
    RESET = "\x1b[0m" if is_tty else ""
    print(
        f"\n{YELLOW}{BOLD}⚠  '{user_typed}' needs a Mac with at least "
        f"{floor_gb:.0f} GB of unified memory; this Mac has "
        f"{total_ram_gb:.1f} GB.{RESET}",
        file=stream,
    )
    print(
        f"{YELLOW}   It will likely run out of memory and be stopped by macOS. "
        "Pick a smaller model (`rapid-mlx models`) — proceeding anyway…"
        f"{RESET}\n",
        file=stream,
    )


def _check_memory_capacity(model_name: str, *, alias: str | None = None) -> None:
    """Pre-flight memory check — warn loudly if loading this model is
    likely to push unified memory past the danger threshold.

    On low-memory Apple Silicon (especially Mac mini M4 24 GB), loading
    a model that forces unified memory past ~85% of total can trip the
    iBoot AMCC async-abort firmware path and **kernel-panic the entire
    machine** rather than raise a userspace OOM. See issue #324.

    This check is best-effort: it warns the user, never aborts. If we
    can't read the model size (offline / gated repo), or psutil isn't
    importable, fall through silently — the existing loader paths still
    surface real failures.

    A catalogued alias uses the same complete working-set footprint shown by
    Desktop and ``rapid-mlx recipe``. Unknown models fall back to
    ``model_size * 1.5`` for a typical short chat workload — covering KV
    cache, activations, and OS reserve.
    Long-context (32k+) or high-concurrency serving pushes the
    multiplier higher; the warning under-predicts in those modes
    rather than over-predicts, so a user who configures aggressively
    may still crash. We err on the side of warning earlier than later.

    **Pressure formula uses already-used memory** rather than just
    ``working / total``. The kernel panic fires on absolute unified-
    memory pressure, so a 10 GB model on a 24 GB Mac that already has
    8 GB used by macOS + Chrome lands at projected ``(8 + 15) / 24``
    = 95.8% — kernel-panic territory. The naive formula would have
    reported only 62.5% and stayed silent.
    """
    try:
        import psutil
    except Exception:
        return

    from rapid_mlx.recommendations import (
        is_recommended_alias,
        recommendation_footprint_gb,
    )

    display_alias = alias or model_name
    catalog_working_gb = recommendation_footprint_gb(display_alias)
    catalog_profile = None
    try:
        from rapid_mlx.model_aliases import resolve_profile

        catalog_profile = resolve_profile(display_alias)
        if (
            catalog_working_gb is None
            and catalog_profile is not None
            and catalog_profile.modality == "image-gen"
        ):
            from rapid_mlx.runtime.resident_models import estimate_model_bytes

            catalog_working_gb = estimate_model_bytes(display_alias) / (1024**3)
    except Exception:
        # The preflight is best-effort. Unknown aliases retain the conservative
        # disk-derived fallback below.
        catalog_profile = None
    if catalog_profile is not None:
        from rapid_mlx.byom.preflight import effective_memory_profile

        ssd_profile = effective_memory_profile(catalog_profile)
        if ssd_profile is not catalog_profile:
            # ``serve --ssd-offload``: embedding tables stay on SSD, so the
            # working set is the measured SSD-mode resident footprint.
            catalog_profile = ssd_profile
            catalog_working_gb = ssd_profile.resident_memory_gb

    # Resolve model size in bytes — local path, then HF cache, then HF API.
    model_size_bytes = 0
    try:
        from rapid_mlx._download_gate import IMAGE_MODEL_DATA_FILES

        if model_name in IMAGE_MODEL_DATA_FILES or (
            catalog_profile is not None and catalog_profile.modality == "image-gen"
        ):
            # A vendored image backend downloads an audited allowlist, not the
            # whole Hub repository. SDXL's repository also carries fp32,
            # refiner, ONNX, and ancillary artifacts (~72 GB total) while the
            # runtime consumes only the checked-in 6.46 GB fp16 footprint.
            # Querying repo metadata here therefore creates a false memory
            # emergency before an otherwise-safe 16 GB launch.
            from rapid_mlx.model_sizes import size_bytes
            from rapid_mlx.runtime.resident_models import estimate_model_bytes

            model_size_bytes = size_bytes(model_name) or size_bytes(display_alias) or 0
            if catalog_working_gb is None:
                catalog_working_gb = estimate_model_bytes(model_name) / (1024**3)
        elif os.path.isdir(model_name):
            for root, _dirs, files in os.walk(model_name):
                for f in files:
                    try:
                        model_size_bytes += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        continue
        else:
            from huggingface_hub import model_info, try_to_load_from_cache

            from rapid_mlx.model_aliases import (
                checkpoint_prefix,
                resolve_hub_model,
                resolve_revision,
            )

            # One repo, one folder per quantization: the working set is
            # this alias's folder, not the eight-checkpoint repo. Sizing
            # the whole repo made a 1.6 GB model project a 28 GB working
            # set and fire the kernel-panic warning on a 32 GB Mac.
            prefix = checkpoint_prefix(model_name)
            revision = resolve_revision(model_name)
            if revision is not None:
                model_name = resolve_hub_model(model_name)
            revision_kwargs = {"revision": revision} if revision else {}
            cached = try_to_load_from_cache(
                model_name, f"{prefix}config.json", **revision_kwargs
            )
            if isinstance(cached, str) and os.path.exists(cached):
                # Already-downloaded model: walk the checkpoint directory.
                snapshot_dir = os.path.dirname(cached)
                for root, _dirs, files in os.walk(snapshot_dir):
                    for f in files:
                        try:
                            model_size_bytes += os.path.getsize(os.path.join(root, f))
                        except OSError:
                            continue
            else:
                info = model_info(model_name, files_metadata=True, **revision_kwargs)
                model_size_bytes = sum(
                    (s.size or 0)
                    for s in (getattr(info, "siblings", None) or [])
                    if hasattr(s, "size")
                    and (not prefix or s.rfilename.startswith(prefix))
                )
    except Exception:
        if catalog_working_gb is None:
            return  # Network / auth failure and no catalog footprint.

    if model_size_bytes <= 0 and catalog_working_gb is None:
        return

    try:
        vm = psutil.virtual_memory()
        total_ram_bytes = vm.total
        available_ram_bytes = vm.available
    except Exception:
        return

    if total_ram_bytes <= 0:
        return

    total_gb = total_ram_bytes / (1024**3)
    catalog_floor_gb = (
        float(catalog_profile.min_memory_gb)
        if catalog_profile is not None and catalog_profile.min_memory_gb is not None
        else None
    )
    host_pick = catalog_working_gb is not None and (
        is_recommended_alias(display_alias, total_gb)
        or (catalog_floor_gb is not None and total_gb >= catalog_floor_gb)
    )
    if catalog_working_gb is None and catalog_profile is not None:
        try:
            from rapid_mlx.byom.preflight import (
                catalog_memory_fit,
                mlx_recommended_working_set_bytes,
            )

            fit = catalog_memory_fit(
                display_alias,
                ram_bytes=total_ram_bytes,
                recommended_working_set_bytes=mlx_recommended_working_set_bytes(),
            )
            if fit.estimate_bytes is not None:
                catalog_working_gb = fit.estimate_bytes / (1024**3)
                host_pick = fit.fits is True
        except Exception:
            pass  # Best-effort: retain the disk-derived fallback.

    # Projected post-load pressure: already-used + estimated working set.
    # ``available`` is psutil's best estimate of "memory we can grab without
    # swapping," which on macOS includes inactive + cached pages that the
    # kernel will reclaim under pressure. ``total - available`` is therefore
    # a tighter "currently-pinned" floor than ``total - free``.
    if catalog_working_gb is not None:
        estimated_working = int(catalog_working_gb * (1024**3))
    else:
        estimated_working = int(model_size_bytes * 1.5)
    used_ram_bytes = max(0, total_ram_bytes - available_ram_bytes)
    projected_use = used_ram_bytes + estimated_working
    ratio = projected_use / total_ram_bytes
    # A measured tier pick or fitting catalog model follows Desktop's policy: remain
    # silent below 95%, advise at 95–100%, and use the blocking-strength copy
    # only beyond physical memory. Unknown models retain the earlier,
    # conservative warning bands because their disk-derived x1.5 value is the
    # only evidence available.
    warning_floor = 0.95 if host_pick else 0.65
    is_hard_warning = ratio > 1.0 if host_pick else ratio >= 0.85
    if ratio < warning_floor:
        return  # Comfortable headroom — no warning.

    from rapid_mlx.byom.preflight import _gb

    model_gb = _gb(model_size_bytes)
    working_gb = _gb(estimated_working)
    used_gb = _gb(used_ram_bytes)
    total_gb_text = _gb(total_ram_bytes)

    is_tty = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    YELLOW = "\x1b[33m" if is_tty else ""
    RED = "\x1b[31m" if is_tty else ""
    BOLD = "\x1b[1m" if is_tty else ""
    DIM = "\x1b[2m" if is_tty else ""
    RESET = "\x1b[0m" if is_tty else ""

    print()
    if is_hard_warning:
        print(
            f"  {RED}{BOLD}!! Memory pressure warning:{RESET} "
            f"this model is likely too large for your hardware."
        )
        print(
            f"  {DIM}Continuing may trigger a macOS kernel panic "
            f"(see issue #324).{RESET}"
        )
    else:
        print(
            f"  {YELLOW}{BOLD}Memory pressure note:{RESET} "
            f"this model uses a large fraction of system RAM."
        )
    print()
    if model_size_bytes > 0:
        print(f"    Model on disk:           {model_gb:>9}")
    if catalog_working_gb is not None:
        print(f"    Catalog working set:     {working_gb:>9}")
    else:
        print(
            f"    Est. working set:        {working_gb:>9}  "
            f"{DIM}(model x 1.5 — short-chat workload; long-context serving will use more){RESET}"
        )
    print(f"    Currently used by OS:    {used_gb:>9}")
    print(
        f"    Total system RAM:        {total_gb_text:>9}  "
        f"({ratio * 100:.0f}% projected utilization)"
    )
    print()
    if is_hard_warning:
        print("  Apple Silicon firmware can panic the whole system rather than")
        print("  raise an OOM error when unified-memory pressure exceeds the")
        print("  iBoot AMCC threshold. Recommended actions:")
        print()
        print("    - Close other apps to free RAM, or")
        print("    - Pick a smaller model:    rapid-mlx models")
        print(
            "    - Or lower memory headroom: "
            "rapid-mlx serve <model> --gpu-memory-utilization 0.75"
        )
    else:
        print(
            "  If you see crashes or kernel panics, try: --gpu-memory-utilization 0.85"
        )
    print()


class _StatusSpinner:
    """Animated ``⠋ <label> Ns`` spinner on stderr for a blocking phase.

    Context manager. On a TTY it spawns a daemon thread that redraws the
    label + elapsed seconds at ~10 fps; :meth:`stop` (idempotent) clears the
    line. Non-TTY / ``NO_COLOR`` → fully inert (no thread, no output) so CI
    logs and pipes stay clean. :meth:`stop` is public so a caller can retire
    the spinner mid-``with`` — e.g. from a download's ``on_pull_start`` hook,
    right before the first real progress line — while ``__exit__`` remains a
    belt-and-braces clear on every exit path.

    Mirrors the inline spinner in :func:`_wait_for_chat_server` (same frames /
    stream) so the cold-download "Resolving…" phase looks like the warm
    "loading model…" phase the REPL already shows.
    """

    _FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, label: str, *, stream=None) -> None:
        self._label = label
        self._stream = stream if stream is not None else sys.stderr
        # ``isatty`` can be absent on exotic stream stand-ins; treat missing
        # as non-TTY so we stay inert rather than crash.
        _isatty = getattr(self._stream, "isatty", None)
        self._enabled = bool(_isatty and _isatty()) and "NO_COLOR" not in os.environ
        self._done = False
        self._start = 0.0
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        # Serializes the worker's frame writes against ``stop``'s clear so the
        # clear is guaranteed to be the LAST thing written to the stream (no
        # post-clear redraw). Held only around the brief write/flush — never
        # across the inter-frame wait — so ``stop`` can grab it promptly.
        self._draw_lock = threading.Lock()

    def _run(self) -> None:
        import time

        tick = 0
        while not self._stop_event.is_set():
            with self._draw_lock:
                # Re-check under the lock: if ``stop`` set the event while we
                # waited for the lock, do not draw — otherwise this frame would
                # land AFTER stop's clear.
                if self._stop_event.is_set():
                    return
                try:
                    elapsed = int(time.monotonic() - self._start)
                    ch = self._FRAMES[tick % len(self._FRAMES)]
                    self._stream.write(
                        f"\r  \x1b[36m{ch}\x1b[0m {self._label} \x1b[2m{elapsed}s\x1b[0m"
                    )
                    self._stream.flush()
                except (ValueError, OSError):
                    return  # stream closed underneath us — stop quietly.
            tick += 1
            self._stop_event.wait(0.1)

    def __enter__(self) -> "_StatusSpinner":
        if self._enabled:
            import time

            self._start = time.monotonic()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        """Halt the spinner and clear its line. Idempotent + thread-safe."""
        with self._lock:
            if self._done:
                return
            self._done = True
        self._stop_event.set()
        if self._thread is None:
            return  # inert (non-TTY) or never entered — nothing drawn.
        self._thread.join(timeout=1.0)
        # Clear under the draw lock so the clear is the worker's final write.
        # If the worker is wedged in a blocked ``write()`` and never frees the
        # lock within the timeout, the stream is broken — skip the clear rather
        # than risk a garbled interleave or an unbounded hang (a stray frame on
        # a broken stream won't render anyway). ``acquire`` doubles as the
        # confirmation that no worker write is in flight.
        if self._draw_lock.acquire(timeout=1.0):
            try:
                # Clear the whole line; the label + " Ns" fits well within a
                # generous fixed width (ANSI codes take no display columns).
                self._stream.write("\r" + " " * (len(self._label) + 24) + "\r")
                self._stream.flush()
            except (ValueError, OSError):
                pass
            finally:
                self._draw_lock.release()

    def __exit__(self, *exc: object) -> None:
        self.stop()


def _try_mirror_prefetch(
    model_name: str,
    on_pull_start: Callable[[], None] | None = None,
    *,
    allow_patterns: list[str] | None = None,
    out: dict | None = None,
    revision: str | None = None,
) -> bool:
    """Pre-fetch a HuggingFace repo via R2-first / HF-fallback (per file).

    Delegates to :func:`rapid_mlx._mirror.download_with_mirror_fallback`.
    Returns ``True`` if the snapshot is fully populated (any mix of R2
    and HF). Returns ``False`` if the caller should fall through to the
    plain ``snapshot_download(repo_id)`` path (catalog unavailable for
    catalog-only paths, or one or more files failed both R2 and HF).

    ``on_pull_start`` is forwarded to the mirror and fired once, right before
    the first ``Pulling`` line — used to retire a "Resolving…" spinner.

    Set ``RAPID_MLX_MODEL_MIRROR=""`` to disable R2 entirely and force
    HuggingFace.

    Codex round-6 BLOCKING #2: the mirror module already returns
    ``False`` on every recoverable network/cache error, so the only
    catch worth doing here is ``ImportError`` (mirror module disabled
    or missing in a minimal install). Programmer errors propagate so
    bugs in the mirror module surface as real stack traces instead of
    silently routing to ``snapshot_download``.
    """
    from rapid_mlx.model_aliases import subfolder_allow_patterns

    # A subfolder-per-quant repo ships several quants side by side, so the
    # mirror holds ONE quant's directory (uploaded via
    # ``mirror_to_r2.py --subfolder <quant>``) and we hand the same
    # ``allow_patterns`` down so the R2 pull fetches only that directory —
    # never the whole ~20 GB quant matrix. ``None`` for the ordinary
    # one-quant-per-repo layout leaves the mirror serving the full repo.
    # (This used to hard-decline the mirror for every subfolder repo on the
    # assumption that none were mirrored; ``lfm2.5-2.6b-4bit`` is, and the
    # decline stranded its R2 copy while the HF path could hang the desktop
    # at "Starting…".)
    if allow_patterns is None:
        allow_patterns = subfolder_allow_patterns(model_name)
    try:
        from rapid_mlx._mirror import download_with_mirror_fallback
    except ImportError:
        # Mirror module not available (minimal-deps install or
        # deliberately removed). Use the legacy HF path.
        return False
    return _retry_hub_download(
        lambda: download_with_mirror_fallback(
            model_name,
            on_pull_start=on_pull_start,
            allow_patterns=allow_patterns,
            out=out,
            revision=revision,
        ),
        model_name,
    )


def _env_flag_active(raw: str | None) -> bool:
    """True when an HF/transformers offline-style env flag is enabled.

    Bounded local truth-value predicate reproducing huggingface_hub's
    ``_is_true`` semantics exactly (only ``1``/``ON``/``YES``/``TRUE`` count;
    ``0``/``false``/empty leave it off) without depending on the library's
    private ``constants._is_true`` helper, whose return type is untyped.
    """
    from rapid_mlx.model_metadata import env_flag_active

    return env_flag_active(raw)


def _offline_hub_mode_active() -> bool:
    """True when the HF/transformers offline switches pin hub access local-only.

    Reads both offline switches live (so tests monkeypatching them stay
    truthful) and treats each **independently** before OR-ing: folding them
    with ``os.environ.get(...) or os.environ.get(...)`` into one string lets a
    ``HF_HUB_OFFLINE=0`` mask ``TRANSFORMERS_OFFLINE=1`` (or vice-versa), which
    the download layer does not do.
    """
    from rapid_mlx.model_metadata import hub_offline_mode_active

    return hub_offline_mode_active()


def _offline_complete_cached_snapshot(model_name: str):
    """Resolve the unique verified local revision allowed in offline mode."""
    from rapid_mlx.model_metadata import resolve_offline_cached_snapshot

    return resolve_offline_cached_snapshot(model_name)


def _offline_uncached_error(model_name: str) -> str:
    """Render the offline + uncached refusal body (one actionable message).

    Reused verbatim by the ``main()`` confirmation gate (so the refusal fires
    BEFORE any "About to download" notice) and by ``_ensure_model_downloaded``
    (the belt-and-suspenders defense). A lane override is never recommended:
    no ``--mllm``/``--no-mllm`` flag can supply a checkpoint that is simply
    absent from the cache.
    """
    from huggingface_hub.constants import HF_HUB_CACHE

    return (
        f"\n  Error: {model_name} is not cached and the network is "
        "unavailable (offline mode is enabled).\n"
        f"  After connectivity is restored, disable offline mode "
        f"(unset HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE) and run "
        f"`rapid-mlx pull {model_name}`, then serve again.\n"
        f"  Expected cache location: {HF_HUB_CACHE}\n"
    )


def _refuse_offline_uncached(model_name: str) -> None:
    """Record the offline + uncached refusal and exit(1)."""
    from huggingface_hub.errors import OfflineModeIsEnabled

    _fail_hub_resolution(
        OfflineModeIsEnabled("offline mode is enabled"),
        model_name,
        _offline_uncached_error(model_name).strip(),
    )


def _refuse_model_download(model_name: str) -> None:
    """Exit(1) because ``model_name`` is not cached and downloads are disabled."""
    from rapid_mlx import model_downloads

    print(
        f"\n  Error: {model_name} is not cached and model downloads are "
        f"disabled by {model_downloads.source()}.\n"
        f"  Download it with `rapid-mlx pull {model_name}`, then try again.\n",
        file=sys.stderr,
    )
    from .telemetry.server_start import set_exit_reason

    exc = SystemExit(1)
    set_exit_reason("declined_download", exc=exc)
    raise exc


def _flash_1214_missing_bytes() -> int:
    from . import model_downloads
    from .models.deepseek_v41_native.artifacts_1214 import (
        FLASH_1214_ALIAS,
        flash_1214_cache_status,
    )

    missing = flash_1214_cache_status().missing_bytes
    if missing and _offline_hub_mode_active():
        _refuse_offline_uncached(FLASH_1214_ALIAS)
    if missing and model_downloads.disabled():
        _refuse_model_download(FLASH_1214_ALIAS)
    return missing


# The Flash 1214 download this process may make without asking again: the
# amount shown at the most recent download gate, then zero once the files are
# in place. None means nothing was admitted here (an internal start that never
# went through a gate).
_flash_1214_admitted_bytes: int | None = None
_FLASH_1214_ADMITTED_ENV = "RAPID_MLX_FLASH_1214_ADMITTED_BYTES"


def _admit_flash_1214_download(missing: int) -> None:
    global _flash_1214_admitted_bytes
    _flash_1214_admitted_bytes = missing
    # Every server this process starts (chat, run, bench) inherits the
    # environment and reads the amount back in main(), so none of them can
    # download more than was shown here.
    os.environ[_FLASH_1214_ADMITTED_ENV] = str(missing)


def _admit_flash_1214_switch() -> bool:
    """Download gate for an in-chat switch to Flash 1214.

    The repository gate never sees this alias, so show what is missing and
    ask, like the command-line gate, and admit that amount for the download
    that follows. False means the user declined or the download is refused.
    """
    from ._download_gate import confirm_or_abort
    from .models.deepseek_v41_native.artifacts_1214 import FLASH_1214_ALIAS

    try:
        missing = _flash_1214_missing_bytes()
        if missing:
            confirm_or_abort(FLASH_1214_ALIAS, missing, threshold_bytes=1)
    except SystemExit:
        return False
    _admit_flash_1214_download(missing)
    return True


def _prefetch_flash_1214(*, force_disk_check: bool, report_cached: bool = False):
    from .models.deepseek_v41_native.artifacts_1214 import (
        FLASH_1214_ALIAS,
        resolve_flash_1214_paths,
    )
    from .telemetry.server_start import failure_stage

    with failure_stage("download"):
        missing = _flash_1214_missing_bytes()
        admitted = _flash_1214_admitted_bytes
        if admitted is not None and missing > admitted:
            # Files that were present when the download was shown (or already
            # fetched) are gone, for example an external model folder that was
            # disconnected. Never fetch the difference without asking.
            print(
                f"Error: {FLASH_1214_ALIAS} now needs a "
                f"{_format_bytes(missing)} download, more than the "
                f"{_format_bytes(admitted)} shown before. Check that "
                "your model folder is still connected, then run the command again.",
                file=sys.stderr,
            )
            sys.exit(1)
        _check_download_disk_space(missing, force=force_disk_check)
        paths = resolve_flash_1214_paths(max_download_bytes=missing)
    _admit_flash_1214_download(0)
    if report_cached and not missing:
        print("  Flash 1214 is already available. Nothing to download.")
    return paths


def _claim_hub_guidance_render() -> bool:
    """Claim the process-wide right to print Hub network guidance."""
    global _hub_guidance_rendered
    with _hub_guidance_lock:
        if _hub_guidance_rendered:
            return False
        _hub_guidance_rendered = True
        return True


def _safe_hub_model_id(model_id: str) -> str:
    """Return a bounded, single-line model identifier for user-facing output."""
    return "".join(char if char.isprintable() else " " for char in model_id).strip()[
        :200
    ]


def _hub_http_status(exc: BaseException) -> int | None:
    """Read status from Hub SDK and direct-download HTTP errors."""
    from huggingface_hub.errors import HfHubHTTPError

    if isinstance(exc, urllib.error.HTTPError):
        return exc.code
    if isinstance(exc, HfHubHTTPError):
        return getattr(exc.response, "status_code", None)
    return None


def _is_transient_hub_error(exc: BaseException) -> bool:
    """Recognize recoverable transport failures on an explicit cause chain."""
    import http.client

    import httpx
    from huggingface_hub.errors import (
        OfflineModeIsEnabled,
        RepositoryNotFoundError,
    )
    from requests.exceptions import ChunkedEncodingError

    from rapid_mlx.telemetry.model_events import pull_error_class

    transient = pull_error_class(exc) == "network"
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (OfflineModeIsEnabled, RepositoryNotFoundError)):
            return False
        if _hub_http_status(current) in (401, 403, 404):
            return False
        if isinstance(
            current,
            (
                httpx.TransportError,
                ChunkedEncodingError,
                http.client.HTTPException,
                ConnectionError,
            ),
        ):
            transient = True
        status = _hub_http_status(current)
        if status == 429 or (status is not None and 500 <= status < 600):
            transient = True
        current = current.__cause__
    return transient


_HubResult = TypeVar("_HubResult")


def _retry_hub_download(
    operation: Callable[[], _HubResult], model_id: str
) -> _HubResult:
    """Retry transient Hub transfers against the same on-disk cache.

    Completed Hub files and mirror partials survive each attempt. Some Hub
    versions also resume their ``.incomplete`` blob; others use per-attempt
    scratch files, so an in-flight file can restart.
    """
    import time

    for attempt in range(2):
        try:
            return operation()
        except Exception as exc:
            if not _is_transient_hub_error(exc):
                raise
            delay = 2**attempt
            print(
                f"  Download interrupted for {_safe_hub_model_id(model_id)}; "
                f"retrying in {delay}s ({attempt + 2}/3), keeping cached files.",
                file=sys.stderr,
            )
            time.sleep(delay)
    return operation()


def _hub_not_found_hint(model_id: str) -> str:
    """Suggest catalog names near either an alias or a full Hub ID."""
    import difflib

    from rapid_mlx.model_aliases import (
        draft_only_conflict,
        list_builtin_aliases,
        suggest_similar,
    )

    aliases = {
        a: repo
        for a, repo in list_builtin_aliases().items()
        if draft_only_conflict(repo) is None
    }
    suggestions = suggest_similar(model_id)
    if not suggestions and "/" in model_id:
        close_ids = difflib.get_close_matches(
            model_id.lower(),
            sorted({repo.lower() for repo in aliases.values()}),
            n=3,
            cutoff=0.6,
        )
        suggestions = [
            next(alias for alias, repo in aliases.items() if repo.lower() == repo_id)
            for repo_id in close_ids
        ]
    if suggestions:
        return f"  Closest catalog aliases: {', '.join(suggestions)}.\n"
    return "  See catalog aliases with `rapid-mlx models`.\n"


def render_hub_error(
    exc: BaseException, model_id: str, *, retry_command: str | None = None
) -> str | None:
    """Render an actionable Hub failure found on an explicit cause chain.

    Matching is type-based and deliberately ignores ``__context__`` and raw
    exception text. The latter can contain request URLs, tokens, or upstream
    response bodies and must never become part of telemetry or CLI copy.
    """
    import errno
    import http.client
    import socket

    import httpx
    from huggingface_hub.errors import (
        GatedRepoError,
        HfHubHTTPError,
        LocalEntryNotFoundError,
        OfflineModeIsEnabled,
        RepositoryNotFoundError,
    )
    from requests import exceptions as requests_exceptions

    from rapid_mlx._mirror import MirrorOnlyPullError

    rendered_model_id = _safe_hub_model_id(model_id)
    retry_cmd = retry_command or f"rapid-mlx pull {shlex.quote(rendered_model_id)}"
    current: BaseException | None = exc
    seen: set[int] = set()
    for _ in range(32):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))

        if isinstance(current, MirrorOnlyPullError):
            return (
                f"  Error: the configured mirror cannot verify every file for "
                f"'{rendered_model_id}' at its pinned revision.\n"
                "  Check the packaged model digests and mirror files, "
                "or restore Hub access before retrying."
            )

        if isinstance(current, OSError) and current.errno == errno.ENOSPC:
            return (
                f"  Error: not enough disk space to finish '{rendered_model_id}'.\n"
                "  Free space in the model cache filesystem, then retry; "
                "completed files are retained."
            )

        if (
            isinstance(current, RepositoryNotFoundError)
            and getattr(current.response, "status_code", None) == 401
        ):
            return (
                f"  Error: Hugging Face returned 401 for '{rendered_model_id}'. "
                "The repo may be private, gated, or misspelled.\n"
                f"  If you have access, accept the licence or request access at "
                f"https://huggingface.co/{rendered_model_id}, then run "
                "`hf auth login` or set `HF_TOKEN`.\n"
                + _hub_not_found_hint(rendered_model_id)
            )
        if (
            (
                isinstance(current, HfHubHTTPError)
                and getattr(current.response, "status_code", None) in (401, 403)
            )
            or isinstance(current, GatedRepoError)
            or (
                isinstance(current, urllib.error.HTTPError)
                and current.code in (401, 403)
            )
        ):
            terms = ""
            if "flux-3-image-klein" in rendered_model_id.casefold():
                from rapid_mlx.image.engine import image_license_info

                metadata = image_license_info(rendered_model_id)
                terms = f"  {metadata['license']}: {metadata['license_notice']}\n"
            return (
                terms
                + f"  Error: access to '{rendered_model_id}' is gated on Hugging Face.\n"
                f"  Accept the licence or request access at "
                f"https://huggingface.co/{rendered_model_id}\n"
                "  Then run `hf auth login` or set `HF_TOKEN`, "
                "and try again."
            )
        if isinstance(current, RepositoryNotFoundError) or (
            isinstance(current, urllib.error.HTTPError) and current.code == 404
        ):
            return (
                f"  Error: model repository '{rendered_model_id}' was not found on "
                "Hugging Face.\n"
                + _hub_not_found_hint(rendered_model_id)
                + "  Use an exact `namespace/repository-name` ID, for example "
                "`mlx-community/Qwen3.5-9B-4bit`."
            )
        status = _hub_http_status(current)
        if status == 429 or (status is not None and 500 <= status < 600):
            return (
                f"  Error: Hugging Face is temporarily unavailable for "
                f"'{rendered_model_id}'.\n"
                f"  Retry `{retry_cmd}` when the service recovers; "
                "completed cached files will be reused."
            )
        if isinstance(current, urllib.error.HTTPError):
            return None
        if isinstance(current, OfflineModeIsEnabled):
            return (
                f"  Error: could not reach Hugging Face for '{rendered_model_id}' "
                "(offline mode is enabled, so no network request was made).\n"
                "  Unset `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE`, then retry "
                f"`{retry_cmd}`.\n"
                "  You can also serve an already-cached model."
            )
        if isinstance(
            current,
            (
                LocalEntryNotFoundError,
                requests_exceptions.ConnectionError,
                requests_exceptions.Timeout,
                requests_exceptions.ChunkedEncodingError,
                httpx.TransportError,
                socket.gaierror,
                http.client.HTTPException,
                ConnectionError,
                TimeoutError,
                urllib.error.URLError,
            ),
        ):
            return (
                f"  Error: could not reach Hugging Face for '{rendered_model_id}'.\n"
                "  Check your network connection and unset `HF_HUB_OFFLINE` "
                f"if offline mode is not intended, then retry `{retry_cmd}`.\n"
                "  You can also serve an already-cached model."
            )
        try:
            current = current.__cause__
        except BaseException:
            break
    return None


def _fail_hub_resolution(exc: BaseException, model_id: str, rendered: str) -> None:
    """Record and terminate a Hub resolution failure that cannot be retried."""
    from rapid_mlx.runtime.optional_runtime import format_startup_failure_marker
    from rapid_mlx.telemetry.model_events import (
        emit_model_pull_failed,
        emit_model_serve_failed,
        pull_error_class,
    )
    from rapid_mlx.telemetry.server_start import failed

    print(f"\n{rendered}\n", file=sys.stderr)
    marker_reason = {
        "not_found": "model_not_found",
        "gated": "model_gated",
        "network": "hub_offline",
    }.get(pull_error_class(exc))
    if marker_reason is not None:
        print(format_startup_failure_marker(marker_reason), file=sys.stderr)
    emit_model_pull_failed(exc, model_ref=model_id, source="hf")
    emit_model_serve_failed(exc, alias_or_path=model_id, failure_stage="resolve")
    failed("resolve", exc=exc)
    raise SystemExit(1)


def _ensure_model_downloaded(
    model_name: str, *, force_disk_check: bool = False, auto_mtp: bool = True
) -> None:
    """Provision the target and its eligible optional catalog MTP dependency."""
    from types import SimpleNamespace

    _ensure_target_model_downloaded(model_name, force_disk_check=force_disk_check)
    if auto_mtp:
        _provision_automatic_mtp_sidecar(SimpleNamespace(model=model_name))


def _ensure_target_model_downloaded(
    model_name: str, *, force_disk_check: bool = False
) -> None:
    """Pre-fetch a model in the foreground so HF's tqdm progress is visible.

    Used by ``rapid-mlx chat``: the chat REPL spawns ``serve`` as a
    subprocess with stdout/stderr redirected to a log file. If the model
    isn't cached, the user sees a silent multi-minute hang while several
    GB downloads behind the log. Calling ``snapshot_download`` here first
    surfaces the standard HF progress bars on the user's terminal, then
    the spawned server starts as a cache hit.

    No-op when the model is already cached, when ``model_name`` is a local
    path, or when the HF lookup fails (let the loader's own error paths
    handle it).
    """
    if os.path.exists(model_name):
        return
    # Hard-gated giant-model profiles must fail before every implicit download
    # entry point (chat, bench, submit, and serve). Explicit `pull` remains a
    # storage-only operation and is intentionally allowed on another machine.
    try:
        from .model_aliases import resolve_profile

        profile = resolve_profile(model_name)
    except Exception:
        profile = None
    if profile is not None and getattr(profile, "enforce_min_memory", False):
        _check_alias_min_memory(model_name)
    from .models.deepseek_v41_native.artifacts_1214 import is_flash_1214

    if is_flash_1214(model_name):
        _prefetch_flash_1214(force_disk_check=force_disk_check)
        return
    # Registered image checkpoints are immutable execution contracts. Resolve
    # the contract before probing cachedness: ``_cache_runnability`` treats a
    # pinned image repo specially and must not let a complete moving ``main``
    # snapshot hide a missing pinned snapshot.
    from rapid_mlx._download_gate import IMAGE_MODEL_REVISIONS
    from rapid_mlx.model_aliases import resolve_hub_model, resolve_revision

    catalog_revision = resolve_revision(model_name)
    if catalog_revision is not None:
        model_name = resolve_hub_model(model_name)
    pinned_image_revision = IMAGE_MODEL_REVISIONS.get(model_name)
    pinned_revision = catalog_revision or pinned_image_revision
    # Reuse the cache inventory's single runnability probe core
    # (``_cache_runnability``, the same source ``models --cached`` uses) so
    # what counts as "already cached" is identical everywhere and spans every
    # modality: text ``model*.safetensors`` (``is_repo_cached``), mflux
    # component weights, component-split video, and family-scoped Whisper
    # ``weights.npz``. A text-only ``is_repo_cached`` check would wrongly read
    # a fully-downloaded mflux / split-video model as uncached and re-download
    # on every start — a slow start at best, a hung one (SYN_SENT against a
    # poisoned address) on a hostile DNS path (codex round-3 BLOCKING #2).
    #
    # Keep the tri-state result here, not the boolean wrapper: only a
    # definitively-runnable result short-circuits the download, and only a
    # definitively-not-runnable result triggers the offline refusal. A probe
    # fault (``None``) must neither skip the download (never assume usable
    # weights we couldn't verify) nor refuse offline (never assert uncached we
    # couldn't establish) — it falls through to the normal online path.
    cachedness = _cache_runnability(model_name)
    if cachedness is True:
        return

    if (
        _offline_hub_mode_active()
        and _offline_complete_cached_snapshot(model_name) is not None
    ):
        return

    # Offline + uncached refusal (#2357): reaching this point means the model is
    # NOT cached (the probes above returned on every cached/complete shape) and
    # it is not a local path. Refuse ONLY when uncachedness is actually
    # established (``is False``) — a probe fault is inconclusive and must not
    # be refused. If the hub is pinned to offline mode, a download is
    # impossible, so refuse NOW with one actionable message instead of falling
    # through to the network attempts that each fail and let the serve
    # subprocess re-download — which duplicates "First-time download" /
    # "Pre-download skipped" and eventually ends in misleading --mllm/--no-mllm
    # lane advice when the checkpoint is simply absent. This mirrors the
    # TimeoutError / disk-space exits: refuse before server initialization.
    if _offline_hub_mode_active() and cachedness is False:
        _refuse_offline_uncached(model_name)

    from rapid_mlx import model_downloads

    if model_downloads.disabled():
        _refuse_model_download(model_name)

    from rapid_mlx.byom.preflight import inform_if_footprint_exceeds_memory

    inform_if_footprint_exceeds_memory(model_name)

    # Disk-space gate + mirror pull. Both the disk probe (HF ``model_info``)
    # and the mirror's own metadata + ``/api/models`` catalog round-trips run
    # BEFORE the first "Pulling"/"First-time download" line — up to a few
    # seconds of total silence at the most fragile first-run moment, where it
    # reads as a hang. Cover it with a "Resolving…" spinner (TTY-only; inert on
    # CI/pipe) that the mirror retires via ``on_pull_start`` the instant real
    # progress begins, and that ``__exit__`` clears on every other exit path.
    _short = model_name.split("/")[-1]
    spinner = _StatusSpinner(f"Resolving {_short} …")
    with spinner:
        # ``_check_disk_space`` queries HF for the repo size and aborts with a
        # clear message + exit(1) if there isn't enough room on the resolved
        # HF cache filesystem. Clear the spinner first on that fatal path so
        # the abort message and the shell prompt after it land on clean lines.
        try:
            if catalog_revision:
                _check_disk_space(
                    model_name,
                    force=force_disk_check,
                    revision_override=catalog_revision,
                )
            else:
                _check_disk_space(model_name, force=force_disk_check)
        except SystemExit:
            spinner.stop()
            raise

        # User-configured mirror path (R2/S3/any HTTP host). When the mirror
        # serves every file the repo declares, populate the HF cache layout
        # ourselves and skip snapshot_download. On any miss we fall through
        # to the normal HuggingFace download below.
        mirror_out: dict[str, object] = {}
        try:
            mirror_ok = run_cancellable_download(
                lambda: _try_mirror_prefetch(
                    model_name,
                    on_pull_start=spinner.stop,
                    out=mirror_out,
                    revision=pinned_revision,
                ),
                retry_hint="  Run the same command again to continue.",
            )
        except Exception as exc:
            import errno

            from rapid_mlx._mirror import MirrorOnlyPullError, ResumableDownloadError
            from rapid_mlx.telemetry.model_events import emit_model_pull_failed

            if isinstance(exc, (MirrorOnlyPullError, ResumableDownloadError)) or (
                isinstance(exc, OSError) and exc.errno == errno.ENOSPC
            ):
                emit_model_pull_failed(
                    exc, model_ref=model_name, source=mirror_out.get("source")
                )
                spinner.stop()
                retry_cmd = f"rapid-mlx pull {shlex.quote(model_name)}"
                fatal_text = render_hub_error(exc, model_name, retry_command=retry_cmd)
                if fatal_text is None:
                    # Rendered messages already carry the retry command.
                    fatal_text = f"{exc}\n  Retry: {retry_cmd}"
                print(f"\n{fatal_text}\n", file=sys.stderr)
                raise SystemExit(1) from exc
            if _is_transient_hub_error(exc):
                mirror_ok = False
                print("  Mirror connection interrupted; trying Hugging Face.")
            else:
                emit_model_pull_failed(
                    exc, model_ref=model_name, source=mirror_out.get("source")
                )
                raise
    if mirror_ok:
        if pinned_image_revision is not None:
            # Same ref transaction as the pinned HF download below: the
            # warm-cache gate reads ``refs/main``, which a SHA-addressed
            # snapshot never writes on its own.
            from rapid_mlx._download_gate import pin_main_ref

            pin_main_ref(model_name, pinned_image_revision)
        if mirror_out.get("network_fetch") is True:
            _emit_completed_model_pull(
                model_name,
                mirror_out.get("source"),
                resolve_active_snapshot=True,
            )
        return

    try:
        from huggingface_hub import model_info, snapshot_download

        from rapid_mlx._download_gate import (
            _HF_RESOLVE_TIMEOUT_SECONDS,
            call_with_deadline,
            pin_main_ref,
        )
        from rapid_mlx.model_aliases import subfolder_allow_patterns

        # Repos that ship one folder per quantization: fetch and measure
        # ONLY this alias's folder. Without the filter a 1.6 GB 4-bit pull
        # reports and downloads the repo's whole ~20 GB quant matrix.
        allow_patterns = subfolder_allow_patterns(model_name)

        # This bounded call resolves the revision ahead of the download.
        # ``snapshot_download`` otherwise resolves it through httpx with
        # an explicit ``timeout=None``, which *disables* the client timeout
        # rather than inheriting it, so that call has no deadline and hangs
        # indefinitely on a blackholed route — the desktop then sits at
        # "Starting" until its 30-minute stall window. Proving the Hub answers
        # within a deadline first turns that hang into an error.
        #
        # Pinning the resolved SHA is essential: treating this probe merely as
        # a reachability check leaves a TOCTOU window where the network can go
        # dark before snapshot_download repeats the same unbounded lookup.
        # huggingface_hub does not write refs/main for an explicit SHA, so we
        # publish that ref ourselves, atomically, only after the download wins.
        size_gb = 0.0
        resolved_sha: str | None = None
        try:
            metadata_kwargs: dict[str, object] = {"files_metadata": True}
            if pinned_revision is not None:
                metadata_kwargs["revision"] = pinned_revision
            info = _retry_hub_download(
                lambda: call_with_deadline(
                    model_info,
                    _HF_RESOLVE_TIMEOUT_SECONDS,
                    model_name,
                    **metadata_kwargs,
                ),
                model_name,
            )
            resolved_sha = getattr(info, "sha", None)
            if not resolved_sha:
                raise RuntimeError("HuggingFace metadata did not include a revision")
            from fnmatch import fnmatchcase

            size_bytes = sum(
                (s.size or 0)
                for s in (getattr(info, "siblings", None) or [])
                if hasattr(s, "size")
                and (
                    allow_patterns is None
                    or any(
                        fnmatchcase(s.rfilename, pattern) for pattern in allow_patterns
                    )
                )
            )
            size_gb = size_bytes / 1e9
        except TimeoutError as exc:
            # The Hub did not answer within the deadline. Falling through to
            # ``snapshot_download`` would re-enter the unbounded lookup and
            # hang; the desktop would sit at "Starting" until its 30-minute
            # stall window. Abort via ``sys.exit`` rather than an exception:
            # the generic handler at the bottom of this function turns any
            # non-404 exception into "Pre-download skipped; server will retry"
            # and lets the serve subprocess start, which would walk straight
            # back into the same hang. ``SystemExit`` is re-raised there, which
            # is the same escape hatch ``_check_disk_space`` already uses.
            rendered = render_hub_error(exc, model_name)
            assert rendered is not None
            _fail_hub_resolution(exc, model_name, rendered)
        except Exception as exc:
            # Any other metadata failure stays best-effort: an outage, a gated
            # repo or a missing token costs us the size quote, and the download
            # proceeds to fail (or succeed) with its own clearer error.
            rendered = render_hub_error(exc, model_name)
            if rendered is not None:
                from rapid_mlx.telemetry.model_events import pull_error_class

                if pull_error_class(exc) in {"gated", "not_found"}:
                    _fail_hub_resolution(exc, model_name, rendered)
                if _claim_hub_guidance_render():
                    print(f"\n{rendered}\n", file=sys.stderr)

        is_tty = sys.stdout.isatty() and "NO_COLOR" not in os.environ
        BOLD = "\x1b[1m" if is_tty else ""
        DIM = "\x1b[2m" if is_tty else ""
        RESET = "\x1b[0m" if is_tty else ""
        if size_gb > 0:
            print(
                f"\n  {BOLD}First-time download{RESET} — "
                f"fetching {model_name} {DIM}(~{size_gb:.1f} GB){RESET} "
                "from HuggingFace ..."
            )
        else:
            print(
                f"\n  {BOLD}First-time download{RESET} — "
                f"fetching {model_name} from HuggingFace ..."
            )

        download_revision = pinned_revision or resolved_sha
        before = _model_pull_blob_identifier(model_name)
        download_kwargs: dict[str, object] = {"revision": download_revision}
        if allow_patterns:
            download_kwargs["allow_patterns"] = allow_patterns
        snapshot_dir = run_cancellable_download(
            lambda: _retry_hub_download(
                lambda: snapshot_download(model_name, **download_kwargs), model_name
            ),
            retry_hint="  Run the same command again to continue.",
        )
        after = _model_pull_blob_identifier(model_name)
        if download_revision and catalog_revision is None:
            pin_main_ref(model_name, download_revision)
        transferred = mirror_out.get("network_fetch") is True or (
            before is not None
            and after is not None
            and not (before == after and before != ())
        )
        if transferred:
            _emit_completed_model_pull(model_name, "hf", snapshot_dir)
        print()
    except SystemExit:
        # _check_disk_space aborts via sys.exit(1) — let it through.
        raise
    except Exception as e:
        # Typed permanent failures stop here; starting a loader cannot repair
        # a missing repository or grant access to a gated one. Network and
        # offline failures retain the best-effort loader retry.
        from rapid_mlx.telemetry.model_events import (
            emit_model_pull_failed,
            pull_error_class,
        )

        rendered = render_hub_error(e, model_name)
        if rendered is not None and pull_error_class(e) in {"gated", "not_found"}:
            _fail_hub_resolution(e, model_name, rendered)

        emit_model_pull_failed(e, model_ref=model_name, source="hf")
        if rendered is not None:
            if _claim_hub_guidance_render():
                print(
                    f"\n{rendered}\n  The server will retry during startup.",
                    file=sys.stderr,
                )
            else:
                print("  The server will retry during startup.", file=sys.stderr)
        else:
            print(f"\n  Pre-download skipped ({type(e).__name__}); server will retry.")


def _build_benchmark_context(target_tokens: int) -> str:
    """Build a deterministic long-context filler for the bench command.

    Used by ``--long-prompt-tokens`` to construct repeatable long
    prompts for TTFT replication runs without depending on a real
    long-context corpus. The block is intentionally generic so the
    measurement targets prefill cost, not semantic difficulty.
    """
    if target_tokens <= 0:
        return ""
    block = (
        "Reference context for long prompt benchmarking. "
        "Rapid MLX evaluates prompt prefill latency, prefix cache behavior, "
        "tool instructions, JSON schema preservation, and model output quality. "
        "The assistant must preserve system instructions and answer only the "
        "final user request after reviewing all reference material. "
    )
    approx_block_tokens = max(1, len(block.split()))
    repeats = max(1, target_tokens // approx_block_tokens)
    return (block * repeats).strip()


def _alias_mtp_declaration(model_name) -> tuple[str | None, int | None]:
    """Return ``(mtp_draft_model, mtp_speculative_tokens)`` declared by an alias.

    ``(None, None)`` when the model is not a known alias, declares neither an
    MTP sidecar nor a native MTP head, or the registry cannot be read.
    Resolution is best-effort by design: this supplies DEFAULTS after explicit
    MTP selection or a qualified alias-owned default, so a registry problem
    must degrade to "no default" and never turn a serve into a crash of its own
    (#1998).

    ``mtp_speculative_tokens`` is returned only when it is a positive int. The
    alias schema already rejects the alternatives (``model_aliases`` requires
    ``mtp_draft_model`` alongside it), so this is belt-and-braces against a
    hand-edited registry rather than a live shape.
    """
    if not model_name:
        return None, None
    try:
        from .model_aliases import resolve_profile as _resolve_alias

        profile = _resolve_alias(model_name)
    except Exception:  # noqa: BLE001 — see docstring: never fail the serve here
        return None, None
    if profile is None:
        return None, None
    # Type-check BEFORE ``.strip()``: the value reaches us straight off a
    # profile object, and a non-str there would raise ``AttributeError`` out of
    # this helper — breaking the totality the docstring promises, in the exact
    # hand-edited-registry case it promises it for (codex nit).
    native_head = getattr(profile, "supports_native_mtp", False) is True
    raw_sidecar = getattr(
        profile,
        "native_mtp_draft_model" if native_head else "mtp_draft_model",
        None,
    )
    sidecar = raw_sidecar.strip() or None if isinstance(raw_sidecar, str) else None
    if sidecar is None and not native_head:
        # Depth without either a sidecar or a native target head is
        # meaningless, so don't hand back a lone K.
        return None, None
    depth = getattr(profile, "mtp_speculative_tokens", None)
    if not isinstance(depth, int) or isinstance(depth, bool) or depth <= 0:
        depth = None
    return sidecar, depth


def _mtp_catalog_identity(args):
    return getattr(args, "_original_alias", None) or getattr(args, "model", None)


def _local_mtp_head_file(path, *, served_folder: bool) -> str | None:
    if not os.path.isfile(path):
        if not os.path.isdir(path):
            return None
        names: tuple[str, ...] = (
            "mtp.safetensors",
            "model-mtp.safetensors",
            "mtp/model.safetensors",
        )
        if not served_folder:
            names += ("model.safetensors",)
        for name in names:
            candidate = os.path.join(path, name)
            if os.path.isfile(candidate):
                path = candidate
                break
        else:
            if not served_folder:
                from pathlib import Path

                for shard in sorted(Path(path).glob("*.safetensors")):
                    try:
                        if shard.is_file() and shard.stat().st_size > 0:
                            return str(shard)
                    except OSError:
                        continue
            return None
    # Match the injector's first-file resolution, even if that file is empty.
    try:
        return str(path) if os.path.getsize(path) > 0 else None
    except OSError:
        return None


def _drop_unavailable_mtp_head(args) -> bool:
    if getattr(args, "spec_decode", None) != "mtp" or getattr(
        args, "mtp_backend", None
    ) in ("native", "tensorfold"):
        return False
    config, _ = _gather_kv_cache_dtype_inputs(args.model)
    if not isinstance(config, dict):
        return False
    text_config = config.get("text_config")
    types = {config.get("model_type")}
    if isinstance(text_config, dict):
        types.add(text_config.get("model_type"))
    if not types.intersection({"qwen3_5", "qwen3_5_moe"}):
        return False
    sidecar = getattr(args, "mtp_sidecar", None)
    if not sidecar:
        reason = "this model has no MTP head and no MTP sidecar was given"
    elif sidecar == args.model and os.path.isdir(sidecar):
        if _local_mtp_head_file(sidecar, served_folder=True) is not None:
            return False
        reason = (
            "this local model folder has no usable MTP head "
            "(mtp/model.safetensors is missing or empty)"
        )
    elif getattr(args, "_speculative_config_explicit", False) and (
        os.path.lexists(sidecar) or sidecar.startswith(("/", "./", "../", "~"))
    ):
        if _local_mtp_head_file(sidecar, served_folder=False) is not None:
            return False
        reason = (
            f"the MTP sidecar at {sidecar} has no usable MTP weights "
            "(missing or empty .safetensors)"
        )
    elif getattr(args, "_speculative_config_explicit", False):
        if _cached_mtp_sidecar(sidecar) is not None:
            return False
        from huggingface_hub import constants

        if constants.HF_HUB_OFFLINE:
            reason = (
                f"the MTP sidecar {sidecar} is not downloaded and "
                "Hugging Face is offline (HF_HUB_OFFLINE=1)"
            )
        else:
            from .spec_decode.mtp import qwen3_5_inject

            # This preflight owns the single fallback line; suppress the
            # resolver's duplicate warning while retaining other diagnostics.
            def keep_diagnostic(record):
                return not record.getMessage().startswith(
                    "[mtp.inject] could not resolve sidecar "
                )

            qwen3_5_inject.logger.addFilter(keep_diagnostic)
            try:
                if qwen3_5_inject._resolve_sidecar_file(sidecar) is not None:
                    return False
            except Exception:  # noqa: BLE001 - unavailable sidecars are optional
                pass
            finally:
                qwen3_5_inject.logger.removeFilter(keep_diagnostic)
            reason = f"the MTP sidecar {sidecar} could not be downloaded"
    else:
        return False
    import sys

    prefix = (
        "MTP unavailable"
        if getattr(args, "_speculative_config_explicit", False)
        else "Automatic MTP skipped"
    )
    print(f"{prefix}: {reason}; using plain decode.", file=sys.stderr)
    for name, value in {
        "spec_decode": "none",
        "enable_mtp": False,
        "mtp_sidecar": None,
        "mtp_max_k": 1,
        "mtp_backend": None,
        "mtp_continuous_batching": False,
        "mtp_unquantized_cache": False,
        "mtp_allow_dynamic_membership": False,
        "_speculative_config": None,
        "speculative_config": None,
        "_speculative_config_explicit": False,
    }.items():
        setattr(args, name, value)
    return True


def _local_mtp_sidecar_for_served_model(args, sidecar):
    """Use the served directory for a sidecar from the same repository."""
    model = getattr(args, "model", None)
    if not sidecar or not model or not os.path.isdir(model):
        return sidecar
    original = getattr(args, "_original_alias", None)
    identities = set()
    if original:
        try:
            from .model_aliases import resolve_profile

            profile = resolve_profile(original)
            if profile and profile.hf_path:
                identities.add(profile.hf_path.strip().casefold())
        except Exception:  # noqa: BLE001
            pass
        if "/" in original:
            identities.add(original.strip().casefold())
    # #5395: the external model folder already contains this repository's head.
    return model if sidecar.strip().casefold() in identities else sidecar


def _cached_mtp_sidecar(sidecar: str) -> str | None:
    """Resolve an automatic sidecar locally, honoring its catalog revision.

    A sidecar can contain only the MTP head, so it need not satisfy the
    complete target-checkpoint contract. Require the weight file consumed
    by the injector, and pass the directory to prevent a later Hub lookup.
    """
    from pathlib import Path

    from .model_aliases import checkpoint_prefix
    from .model_metadata import _cached_file, resolve_unreferenced_cached_snapshot
    from .spec_decode.mtp.qwen3_5_inject import _find_mtp_weights_file

    names = (
        "mtp.safetensors",
        "model-mtp.safetensors",
        "mtp/model.safetensors",
        "model.safetensors",
    )
    try:
        prefix = checkpoint_prefix(sidecar)
        root: Path | None = None
        for name in names:
            weight = _cached_file(sidecar, f"{prefix}{name}")
            if weight is not None:
                root = (
                    weight.parent.parent if name.startswith("mtp/") else weight.parent
                )
                break
        if root is None:
            # This resolver already returns the checkpoint subfolder, and
            # enforces catalog pins without requiring refs/main.
            root = resolve_unreferenced_cached_snapshot(sidecar)
        if root is None:
            return None
        # Use exactly the injector's first existing candidate. Skipping an
        # empty/unreadable head could select trunk weights instead, and the
        # injector would still open the unusable higher-priority head.
        selected = _find_mtp_weights_file(root)
        if selected is not None and selected.is_file() and selected.stat().st_size > 0:
            return str(root)
    except OSError:
        # The injector would fail on this same probe; automatic MTP must yield
        # to plain decode rather than mask the failure with a later candidate.
        return None
    return None


def _alias_continuous_mtp_tier(model_name) -> str:
    """Return the alias's measured continuous-MTP qualification tier.

    The model runtime still proves tensor, forward, and cache compatibility at
    load.  This catalog fact answers a different question: whether the exact
    target artifact has passed paired legacy/continuous output and throughput
    gates.  Unknown paths remain available through ``--force-spec-decode`` for
    operator experiments; they are never silently promoted by family name.
    """
    if not model_name:
        return "unknown"
    try:
        from .model_aliases import resolve_profile as _resolve_alias

        profile = _resolve_alias(model_name)
    except Exception:  # noqa: BLE001 - registry failure must fail closed
        return "unknown"
    if profile is None:
        return "unknown"
    tier = getattr(profile, "mtp_continuous_batching_tier", "unknown")
    return tier if tier in {"unknown", "verified", "blocked"} else "unknown"


def _alias_mtp_default_enabled(model_name) -> bool:
    """Whether the alias ships its declared MTP preset on by default.

    Distinct from the qualification tier: ``verified`` says the continuous
    route is correct, this says the product turns it on unasked.  A registry
    failure fails closed to *off* — the plain decode path is always safe.
    """
    if not model_name:
        return False
    try:
        from .model_aliases import resolve_profile as _resolve_alias

        profile = _resolve_alias(model_name)
    except Exception:  # noqa: BLE001 - registry failure must fail closed
        return False
    if profile is None:
        return False
    return bool(getattr(profile, "mtp_default_enabled", True))


def _alias_native_mtp_capable(model_name) -> bool:
    """Whether an exact alias declares native MTP support."""
    if not model_name:
        return False
    try:
        from .model_aliases import resolve_profile as _resolve_alias

        profile = _resolve_alias(model_name)
    except Exception:  # noqa: BLE001 - registry failure must fail closed
        return False
    return bool(profile and getattr(profile, "supports_native_mtp", False) is True)


def _native_mtp_runtime_ready(model_name) -> bool:
    """Fail-closed runtime probe used only for an unasked native default.

    Explicit requests still receive the detailed preflight error below.  An
    alias-owned default, however, must preserve ordinary AR service when the
    optional native runtime is absent or structurally too old.
    """
    try:
        from .speculative.native_mtp.runtime import (
            have_glm_cache_runtime,
            have_runtime,
        )

        if not have_runtime():
            return False
        if model_name in {
            "glm5.3-flash-4bit",
            "Vontra/GLM-5.3-Flash-MLX-4bit-MTP",
        }:
            return have_glm_cache_runtime()
        return True
    except Exception:  # noqa: BLE001 - optional runtime must fail closed
        return False


def _tensorfold_product_profile(model_name: str | None):
    """Return the catalog profile only for the qualified product alias."""

    if not model_name:
        return None
    from .model_aliases import resolve_profile

    profile = resolve_profile(model_name)
    if profile is None or getattr(profile, "dflash_backend", None) != "tensorfold":
        return None
    return profile


def _tensorfold_mtp_profile(model_name: str | None):
    """Return a catalog-qualified target-only TensorFold profile (MTP or kernel)."""

    if not model_name:
        return None
    from .model_aliases import resolve_profile

    profile = resolve_profile(model_name)
    if profile is None:
        return None
    if getattr(profile, "tensorfold_mtp", False) or getattr(
        profile, "tensorfold_kernel", False
    ):
        return profile
    return None


def _reject_tensorfold_family_opt_out_or_exit(args) -> None:
    """Stop an opt-out on a profile whose alias has no ordinary serving mode."""

    from .speculative.tensorfold_families import profile_for

    family = profile_for(
        getattr(args, "_original_alias", None) or getattr(args, "model", None)
    )
    if family is None or family.ordinary_engine:
        return
    if getattr(args, "no_spec_decode", False) or getattr(args, "mllm", False):
        print(
            f"error: {family.profile_id} has no ordinary serving mode. "
            f"Use {family.fallback_model} instead.",
            file=sys.stderr,
        )
        _serve_usage_exit()


def _require_tensorfold_family_lane_or_exit(args) -> None:
    """Stop any effective configuration that leaves such a profile's lane.

    An explicit ``--speculative-config`` can select another method or backend
    for the alias, which would hand its checkpoint to the ordinary loader.
    """

    from .speculative.tensorfold_families import profile_for

    family = profile_for(
        getattr(args, "_original_alias", None) or getattr(args, "model", None)
    )
    if family is None or family.ordinary_engine:
        return
    if family.method == "dflash":
        on_lane = (
            getattr(args, "enable_dflash", False)
            and getattr(args, "dflash_backend", None) == "tensorfold"
        )
    else:
        on_lane = getattr(args, "mtp_backend", None) == "tensorfold"
    if not on_lane:
        print(
            f"error: {family.profile_id} serves only through its TensorFold "
            f"profile. Use {family.fallback_model} for other configurations.",
            file=sys.stderr,
        )
        _serve_usage_exit()


def _reject_tensorfold_lanes_off_lane_or_exit(args) -> None:
    """Refuse lane opt-ins that would otherwise be ignored by ordinary serving."""
    from .speculative.tensorfold_concurrency import (
        LANES_ENV,
        QUALIFIED_PROFILES,
        request_lanes,
    )

    explicit = getattr(args, "tensorfold_lanes", None)
    if explicit is not None:
        from .model_aliases import resolve_profile

        model = getattr(args, "_original_alias", None) or getattr(args, "model", None)
        profile = resolve_profile(model) if model else None
        config = getattr(args, "_speculative_config", None)
        qualified = next(
            (
                name
                for name in QUALIFIED_PROFILES
                if profile is not None
                and profile.hf_path == getattr(resolve_profile(name), "hf_path", None)
            ),
            None,
        )
        try:
            if qualified is None or getattr(config, "backend", None) != "tensorfold":
                raise ValueError(
                    "--tensorfold-lanes is valid only on qualified TensorFold "
                    f"profiles ({', '.join(sorted(QUALIFIED_PROFILES))})"
                )
            request_lanes(qualified, explicit)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            _serve_usage_exit(cause=exc)
        return

    config = getattr(args, "_speculative_config", None)
    if config is not None and config.backend == "tensorfold":
        return
    model = (
        getattr(args, "_original_alias", None)
        or getattr(args, "model", None)
        or getattr(args, "embedding_model", None)
        or getattr(args, "rerank_model", None)
    )
    value = os.environ.get(LANES_ENV, "1")
    profiles = ", ".join(sorted(QUALIFIED_PROFILES))
    try:
        # Validate only the value; this serving path has no TensorFold lane.
        if request_lanes(next(iter(QUALIFIED_PROFILES)), value) == 1:
            return
    except ValueError:
        message = (
            f"{LANES_ENV} must be 1, 2, 4 or 8 (got {value!r}). "
            f"It enables concurrent decoding only on qualified TensorFold profiles "
            f"({profiles}); unset it or set it to 1 for {model!r}."
        )
    else:
        message = (
            f"{LANES_ENV}={value} enables concurrent decoding only on qualified "
            f"TensorFold profiles ({profiles}); {model!r} is not served through one. "
            f"Unset {LANES_ENV} or set it to 1."
        )
    print(f"error: {message}", file=sys.stderr)
    _serve_usage_exit()


def _speculative_changes(args, before):
    """Record attributes added or replaced by normalization."""
    return {
        k: v for k, v in vars(args).items() if k not in before or before[k] is not v
    }


def _restore_speculative_changes(args, before, after):
    """Undo normalization changes that have not subsequently been replaced."""
    for key, value in after.items():
        if hasattr(args, key) and getattr(args, key) is value:
            if key in before:
                setattr(args, key, before[key])
            else:
                delattr(args, key)


def _automatic_mtp_prefetch_options(args):
    """Preserve explicit decoding choices on foreground sibling prefetches."""
    options = (
        {"auto_mtp": False}
        if (
            getattr(args, "no_spec_decode", False)
            or getattr(args, "speculative_config", None) is not None
            or getattr(args, "mllm", False)
        )
        else {}
    )
    if getattr(args, "force_disk_check", False):
        options["force_disk_check"] = True
    return options


def _automatic_mtp_sidecar_plan(args, *, allow_deferred: bool = False):
    """Resolve an optional external dependency through the serving eligibility checks."""
    from .model_aliases import (
        resolve_profile,
        resolve_revision,
        subfolder_allow_patterns,
    )

    if (
        os.path.exists(args.model)
        or getattr(args, "speculative_config", None) is not None
        or not _automatic_continuous_mtp_requested(args)
    ):
        return None
    sidecar, _ = _alias_mtp_declaration(_mtp_catalog_identity(args))
    if not sidecar:
        return None
    eligible, deferred, _ = _automatic_mtp_target_eligibility(args)
    if not eligible and not (allow_deferred and deferred):
        return None
    profile = resolve_profile(_mtp_catalog_identity(args))
    if profile is None or sidecar == profile.hf_path:
        return None
    # An explicit file plan counts missing head bytes even in config-only caches.
    return (
        sidecar,
        resolve_revision(sidecar),
        subfolder_allow_patterns(sidecar) or ["*"],
    )


def _automatic_mtp_missing_message(sidecar):
    print(
        f"Automatic MTP skipped: the MTP sidecar {sidecar} is not downloaded; "
        f"run `rapid-mlx pull {sidecar}` and restart to enable it. Using plain decode.",
        file=sys.stderr,
    )


def _provision_automatic_mtp_sidecar(
    args, *, explicit_pull: bool = False, report_missing: bool = True
):
    """Best-effort dependency pull; target provisioning must remain usable."""
    import copy

    from . import model_downloads

    try:
        plan = _automatic_mtp_sidecar_plan(args)
    except Exception:
        logging.getLogger(__name__).debug(
            "Automatic MTP planning failed", exc_info=True
        )
        return
    if plan is None:
        return
    sidecar, revision, patterns = plan
    if _cached_mtp_sidecar(sidecar) is not None:
        return
    try:
        if not _offline_hub_mode_active() and (
            explicit_pull or not model_downloads.disabled()
        ):
            dependency_args = copy.copy(args)
            dependency_args.model = sidecar
            dependency_args._original_alias = sidecar
            dependency_args.bits = None
            dependency_args.format = None
            dependency_args._emit_pull_lifecycle_event = False
            print(f"\n  Automatic MTP runtime assets: {sidecar}", flush=True)
            _pull_repository(
                dependency_args,
                revision_override=revision,
                allow_patterns_override=patterns,
            )
    except (Exception, SystemExit):
        logging.getLogger(__name__).debug(
            "Automatic MTP sidecar fetch failed", exc_info=True
        )
    if report_missing and _cached_mtp_sidecar(sidecar) is None:
        _automatic_mtp_missing_message(sidecar)


def _automatic_continuous_mtp_requested(args) -> bool:
    """The catalog-owned continuous-MTP default, shared with provisioning."""
    return (
        not getattr(args, "no_spec_decode", False)
        and not getattr(args, "mllm", False)
        and _alias_continuous_mtp_tier(_mtp_catalog_identity(args)) == "verified"
        and _alias_mtp_default_enabled(_mtp_catalog_identity(args))
    )


def _automatic_mtp_target_eligibility(args):
    """Return (eligible, defer_until_provisioned, skip_reason) for auto MTP."""
    from .model_aliases import resolve_profile
    from .spec_decode.mtp import MTPEligibility, detect_mtp_eligibility
    from .spec_decode.mtp.detect import _detect_mtp_eligibility_verbose

    deferred = False
    reason = None
    hf_cfg, _ = _gather_kv_cache_dtype_inputs(args.model)
    if detect_mtp_eligibility(hf_cfg, has_external_sidecar=True) is MTPEligibility.NONE:
        if hf_cfg is None:
            profile = resolve_profile(_mtp_catalog_identity(args))
            pin = (
                profile.revision
                or getattr(profile, "tensorfold_target_revision", None)
                or getattr(profile, "dflash_target_revision", None)
            )
            _, reason = _resolve_cached_hf_config(profile.hf_path, pin)
            reason = reason or "cached target config could not be read"
            if not getattr(
                args, "_auto_mtp_retry", False
            ) and _cached_hf_config_is_absent(profile.hf_path, reason):
                deferred = True
                reason = None
        else:
            reason = _detect_mtp_eligibility_verbose(
                hf_cfg, has_external_sidecar=True
            ).reason
        return False, deferred, reason
    return True, False, None


def _normalize_speculative_config_or_exit(args):
    """Parse ``--speculative-config`` and map methods to runtime fields."""
    import json
    import sys

    from .spec_decode.config import (
        SpeculativeConfigError,
        parse_speculative_config,
        require_migrated_speculative_config,
    )

    _reject_tensorfold_family_opt_out_or_exit(args)
    raw_config = getattr(args, "speculative_config", None)
    raw_config_was_explicit = raw_config is not None
    args._speculative_config_explicit = False
    config = None

    def _fill_runtime_defaults(*, overwrite: bool) -> None:
        defaults = {
            "enable_ddtree": False,
            "enable_dflash": False,
            "spec_decode": "none",
            "dflash_drafter_path": "",
            "enable_mtp": False,
            "mtp_num_draft_tokens": 1,
            "mtp_optimistic": False,
            "mtp_sidecar": None,
            "mtp_max_k": 1,
            "mtp_disable_auto_k": False,
            "mtp_backend": None,
            "mtp_continuous_batching": False,
            "mtp_unquantized_cache": False,
            "mtp_allow_dynamic_membership": False,
            "suffix_decoding": False,
        }
        for name, value in defaults.items():
            if overwrite or not hasattr(args, name) or getattr(args, name) is None:
                setattr(args, name, value)

    def _reject_no_spec_decode_runtime_conflicts() -> None:
        if not getattr(args, "no_spec_decode", False):
            return
        conflicts = []
        if getattr(args, "enable_ddtree", False):
            conflicts.append("enable_ddtree")
        if getattr(args, "enable_dflash", False):
            conflicts.append("enable_dflash")
        spec_decode = getattr(args, "spec_decode", "none")
        if spec_decode not in (None, "none"):
            conflicts.append(f"spec_decode={spec_decode}")
        if (getattr(args, "dflash_drafter_path", "") or "").strip():
            conflicts.append("dflash_drafter_path")
        if getattr(args, "enable_mtp", False):
            conflicts.append("enable_mtp")
        if (getattr(args, "mtp_sidecar", None) or "").strip():
            conflicts.append("mtp_sidecar")
        # Idempotency guard: after ``_fill_runtime_defaults(overwrite=True)``
        # a disabled config normalizes to ``mtp_max_k=1``. Only flag the
        # value as a ``--no-spec-decode`` conflict when it diverges from
        # that disabled default (i.e., an explicit non-default was passed).
        if getattr(args, "mtp_max_k", None) not in (None, 1):
            conflicts.append("mtp_max_k")
        if getattr(args, "mtp_num_draft_tokens", 1) != 1:
            conflicts.append("mtp_num_draft_tokens")
        if getattr(args, "mtp_disable_auto_k", False):
            conflicts.append("mtp_disable_auto_k")
        if getattr(args, "mtp_optimistic", False):
            conflicts.append("mtp_optimistic")
        if getattr(args, "suffix_decoding", False):
            conflicts.append("suffix_decoding")
        if getattr(args, "suffix_max_draft", None) is not None:
            conflicts.append("suffix_max_draft")
        if getattr(args, "suffix_max_suffix_len", None) is not None:
            conflicts.append("suffix_max_suffix_len")
        if getattr(args, "suffix_min_confidence", None) is not None:
            conflicts.append("suffix_min_confidence")
        if getattr(args, "suffix_min_draft_len", None) is not None:
            conflicts.append("suffix_min_draft_len")
        if not conflicts:
            return
        joined = ", ".join(conflicts)
        print(
            f"error: --no-spec-decode is mutually exclusive with {joined}.",
            file=sys.stderr,
        )
        _serve_usage_exit()

    def _legacy_speculative_fields() -> list[str]:
        fields = []
        if getattr(args, "enable_ddtree", False):
            fields.append("enable_ddtree")
        if getattr(args, "enable_dflash", False):
            fields.append("enable_dflash")
        spec_decode = getattr(args, "spec_decode", "none")
        if spec_decode not in (None, "none"):
            fields.append(f"spec_decode={spec_decode}")
        if (getattr(args, "dflash_drafter_path", "") or "").strip():
            fields.append("dflash_drafter_path")
        if getattr(args, "enable_mtp", False):
            fields.append("enable_mtp")
        if (getattr(args, "mtp_sidecar", None) or "").strip():
            fields.append("mtp_sidecar")
        if getattr(args, "mtp_max_k", None) is not None:
            fields.append("mtp_max_k")
        if getattr(args, "mtp_num_draft_tokens", 1) != 1:
            fields.append("mtp_num_draft_tokens")
        if getattr(args, "mtp_disable_auto_k", False):
            fields.append("mtp_disable_auto_k")
        if getattr(args, "mtp_optimistic", False):
            fields.append("mtp_optimistic")
        if getattr(args, "suffix_decoding", False):
            fields.append("suffix_decoding")
        if getattr(args, "suffix_max_draft", None) is not None:
            fields.append("suffix_max_draft")
        if getattr(args, "suffix_max_suffix_len", None) is not None:
            fields.append("suffix_max_suffix_len")
        if getattr(args, "suffix_min_confidence", None) is not None:
            fields.append("suffix_min_confidence")
        if getattr(args, "suffix_min_draft_len", None) is not None:
            fields.append("suffix_min_draft_len")
        return fields

    def _fill_suffix_defaults() -> None:
        if getattr(args, "suffix_max_draft", None) is None:
            args.suffix_max_draft = 8
        if getattr(args, "suffix_max_suffix_len", None) is None:
            args.suffix_max_suffix_len = 4
        if getattr(args, "suffix_min_confidence", None) is None:
            args.suffix_min_confidence = 0.3
        if getattr(args, "suffix_min_draft_len", None) is None:
            args.suffix_min_draft_len = 2

    def _legacy_speculative_config_payload() -> dict | None:
        methods: list[tuple[str, dict]] = []

        def add_method(method: str, payload: dict) -> None:
            methods.append((method, payload))

        def reject_orphan(knob: str, selector: str) -> None:
            print(
                f"error: legacy speculative decoding knob {knob} requires {selector}.",
                file=sys.stderr,
            )
            _serve_usage_exit()

        spec_decode = getattr(args, "spec_decode", "none")
        dflash_model = (getattr(args, "dflash_drafter_path", "") or "").strip()
        if getattr(args, "enable_ddtree", False):
            add_method("ddtree", {"method": "ddtree"})
        dflash_requested = (
            getattr(args, "enable_dflash", False) or spec_decode == "dflash"
        )
        if dflash_model and not dflash_requested:
            reject_orphan("dflash_drafter_path", "enable_dflash or spec_decode=dflash")
        if dflash_requested:
            payload = {"method": "dflash"}
            if dflash_model:
                payload["model"] = dflash_model
            add_method("dflash", payload)

        mtp_payload = {"method": "mtp"}
        mtp_requested = getattr(args, "enable_mtp", False) or spec_decode == "mtp"
        sidecar = (getattr(args, "mtp_sidecar", None) or "").strip()
        if sidecar:
            if not mtp_requested:
                reject_orphan("mtp_sidecar", "enable_mtp or spec_decode=mtp")
            mtp_payload["model"] = sidecar
        mtp_max_k = getattr(args, "mtp_max_k", None)
        if mtp_max_k is not None:
            if not mtp_requested:
                reject_orphan("mtp_max_k", "enable_mtp or spec_decode=mtp")
            mtp_payload["num_speculative_tokens"] = mtp_max_k
        mtp_num_draft_tokens = getattr(args, "mtp_num_draft_tokens", 1)
        if (
            mtp_max_k is not None
            and mtp_num_draft_tokens != 1
            and mtp_max_k != mtp_num_draft_tokens
        ):
            print(
                "error: legacy MTP aliases mtp_max_k and mtp_num_draft_tokens "
                "conflict; pass only one token-count value.",
                file=sys.stderr,
            )
            _serve_usage_exit()
        if mtp_num_draft_tokens != 1:
            if not mtp_requested:
                reject_orphan("mtp_num_draft_tokens", "enable_mtp or spec_decode=mtp")
            mtp_payload["num_speculative_tokens"] = mtp_num_draft_tokens
        if getattr(args, "mtp_disable_auto_k", False):
            if not mtp_requested:
                reject_orphan("mtp_disable_auto_k", "enable_mtp or spec_decode=mtp")
            mtp_payload["disable_auto_k"] = True
        if getattr(args, "mtp_optimistic", False):
            if not mtp_requested:
                reject_orphan("mtp_optimistic", "enable_mtp or spec_decode=mtp")
            # Unified spec-decode interface (PR #1050): even legacy
            # ``--enable-mtp`` normalizes to ``spec_decode="mtp"`` and
            # installs the vendored MTP runtime, which does not honour
            # ``mtp_optimistic``. Hard-reject the flag on every entry
            # point so behavior stays consistent (fail loud > silent
            # ignore).
            from .telemetry.inference import emit_capability_rejected

            emit_capability_rejected("speculative_decoding_unsupported")
            print(
                "error: legacy speculative decoding knob mtp_optimistic "
                "is not supported under the unified spec-decode "
                "interface; the vendored MTP installer does not "
                "implement optimistic mode. Remove --mtp-optimistic.",
                file=sys.stderr,
            )
            _serve_usage_exit()
        if mtp_requested:
            add_method("mtp", mtp_payload)

        suffix_payload = {"method": "suffix"}
        suffix_requested = getattr(args, "suffix_decoding", False)
        suffix_fields = (
            ("suffix_max_draft", "num_speculative_tokens"),
            ("suffix_max_suffix_len", "max_suffix_len"),
            ("suffix_min_confidence", "min_confidence"),
            ("suffix_min_draft_len", "min_draft_len"),
        )
        for attr, key in suffix_fields:
            value = getattr(args, attr, None)
            if value is not None:
                if not suffix_requested:
                    reject_orphan(attr, "suffix_decoding")
                suffix_payload[key] = value
        if suffix_requested:
            add_method("suffix", suffix_payload)

        if not methods:
            return None
        distinct = {method for method, _payload in methods}
        if len(distinct) > 1:
            joined = ", ".join(method for method, _payload in methods)
            print(
                "error: legacy speculative decoding aliases select multiple "
                f"methods ({joined}); use one --speculative-config payload.",
                file=sys.stderr,
            )
            _serve_usage_exit()
        return methods[0][1]

    legacy_payload = None
    legacy_enable_mtp_requested = raw_config is None and getattr(
        args, "enable_mtp", False
    )
    legacy_mtp_optimistic_requested = raw_config is None and getattr(
        args, "mtp_optimistic", False
    )
    if raw_config_was_explicit:
        legacy_fields = _legacy_speculative_fields()
        if legacy_fields:
            joined = ", ".join(legacy_fields)
            print(
                "error: --speculative-config is mutually exclusive with "
                f"legacy speculative decoding aliases: {joined}.",
                file=sys.stderr,
            )
            _serve_usage_exit()

    if raw_config is None:
        _reject_no_spec_decode_runtime_conflicts()
        legacy_payload = _legacy_speculative_config_payload()
        if legacy_payload is not None:
            raw_config = json.dumps(legacy_payload, separators=(",", ":"))
            args.speculative_config = raw_config
        elif (
            not getattr(args, "no_spec_decode", False)
            and not getattr(args, "mllm", False)
            and (
                target_only := _tensorfold_mtp_profile(
                    getattr(args, "_original_alias", None)
                    or getattr(args, "model", None)
                )
            )
            is not None
        ):
            raw_config = (
                '{"method":"suffix","backend":"tensorfold"}'
                if getattr(target_only, "tensorfold_kernel", False)
                else '{"method":"mtp","backend":"tensorfold"}'
            )
            args.speculative_config = raw_config
        elif (
            not getattr(args, "no_spec_decode", False)
            and not getattr(args, "mllm", False)
            and (
                profile := _tensorfold_product_profile(
                    getattr(args, "_original_alias", None)
                    or getattr(args, "model", None)
                )
            )
            is not None
        ):
            raw_config = json.dumps(
                {
                    "method": "dflash",
                    "backend": "tensorfold",
                    "model": profile.dflash_draft_model,
                },
                separators=(",", ":"),
            )
            args.speculative_config = raw_config
        elif (
            not getattr(args, "no_spec_decode", False)
            # An explicit modality request outranks an alias-owned performance
            # default.  The MLLM lane cannot honour speculative decoding, so
            # injecting MTP here would silently undo ``--mllm`` later in the
            # shared lane resolver.  Explicit speculative requests are
            # rejected below instead of being dropped.
            and not getattr(args, "mllm", False)
            and _alias_native_mtp_capable(_mtp_catalog_identity(args))
            and _alias_mtp_default_enabled(_mtp_catalog_identity(args))
            and (
                _alias_mtp_declaration(_mtp_catalog_identity(args))[0] is None
                or _native_mtp_runtime_ready(_mtp_catalog_identity(args))
            )
        ):
            # Embedded heads use the ordinary engine's MTP injector. Only
            # a declared external native drafter selects the serial backend.
            raw_config = (
                '{"method":"mtp"}'
                if _alias_mtp_declaration(_mtp_catalog_identity(args))[0] is None
                else '{"method":"mtp","backend":"native"}'
            )
            args.speculative_config = raw_config
        elif _automatic_continuous_mtp_requested(args):
            # Exact artifacts that passed the mixed-workload qualification
            # select their declared MTP preset by default, unless the catalog
            # ships them default-off (#3115: qwen3.5-4b-4bit measured -25%..-37%
            # single-stream on M2 Pro / M3 Ultra).  The alias registry remains
            # the single source of truth, and --no-spec-decode stays the
            # explicit user escape hatch on every surface.

            eligible, deferred, reason = _automatic_mtp_target_eligibility(args)
            if not eligible:
                if deferred:
                    args._auto_mtp_deferred = True
                if reason is not None:
                    print(
                        f"Automatic MTP skipped: {reason}; using plain decode.",
                        file=sys.stderr,
                    )
            else:
                sidecar, _ = _alias_mtp_declaration(_mtp_catalog_identity(args))
                # #5395: a matching external model folder is already local.
                local_sidecar = _local_mtp_sidecar_for_served_model(args, sidecar)
                cached_sidecar = (
                    local_sidecar
                    if local_sidecar != sidecar
                    else _cached_mtp_sidecar(sidecar)
                    if sidecar
                    else None
                )
                if (
                    local_sidecar != sidecar
                    and _local_mtp_head_file(local_sidecar, served_folder=True) is None
                ):
                    print(
                        "Automatic MTP skipped: this local model folder has no usable MTP head "
                        "(mtp/model.safetensors is missing or empty); using plain decode.",
                        file=sys.stderr,
                    )
                elif sidecar and cached_sidecar is None:
                    if not os.path.exists(args.model) and not getattr(
                        args, "_auto_mtp_retry", False
                    ):
                        # Retry after provisioning either an external sidecar or a same-repo head.
                        args._auto_mtp_deferred = True
                    else:
                        # Local folders bypass automatic provisioning, so
                        # report the missing dependency on the first pass.
                        _automatic_mtp_missing_message(sidecar)
                else:
                    raw_config = json.dumps({"method": "mtp", "model": cached_sidecar})
                    args.speculative_config = raw_config

    if raw_config is None:
        _fill_runtime_defaults(overwrite=False)
        # A derived MTP cache policy never outlives the MTP selection.
        args.mtp_unquantized_cache = False
        args._speculative_config = None
        _fill_suffix_defaults()
        return

    if raw_config is not None:
        try:
            config = parse_speculative_config(raw_config)
            if config is not None:
                require_migrated_speculative_config(config)
        except SpeculativeConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            _serve_usage_exit()
        if (
            config is not None
            and config.method == "dspark"
            and config.model is None
            and getattr(args, "model", None) == "LiquidAI/LFM2.5-VL-3B"
        ):
            # The exact BF16 target has one catalog-recommended companion.
            # This target-identity branch is intentionally narrow: method-only
            # DSpark on DeepSeek/local checkpoints retains embedded legacy
            # semantics and never gains an external model implicitly.
            from dataclasses import replace

            from .spec_decode.dspark.eligibility import LFM25_VL_3B

            config = replace(
                config,
                model=LFM25_VL_3B.drafter_repo,
                num_speculative_tokens=(
                    config.num_speculative_tokens
                    if config.num_speculative_tokens is not None
                    else LFM25_VL_3B.num_speculative_tokens
                ),
            )
        companion_dspark = bool(
            config is not None and config.method == "dspark" and config.model
        )
        if config is not None and getattr(args, "mllm", False) and not companion_dspark:
            from .telemetry.inference import emit_capability_rejected

            emit_capability_rejected(
                "speculative_decoding_unsupported", model_type="vlm"
            )
            print(
                "error: --mllm is mutually exclusive with an explicit "
                "speculative-decoding request because the vision lane cannot "
                "honour speculative decoding. Remove the speculative option "
                "to serve images, or remove --mllm to use the accelerated "
                "text lane.",
                file=sys.stderr,
            )
            _serve_usage_exit()
        if getattr(args, "no_spec_decode", False):
            print(
                "error: --speculative-config is mutually exclusive with "
                "--no-spec-decode.",
                file=sys.stderr,
            )
            _serve_usage_exit()

    if config is None:
        _fill_runtime_defaults(overwrite=True)
        args._speculative_config = None
        _fill_suffix_defaults()
        return

    args._speculative_config_explicit = (
        raw_config_was_explicit or legacy_payload is not None
    )
    _fill_runtime_defaults(overwrite=True)
    args._speculative_config = config
    if config.method == "ddtree":
        args.enable_ddtree = True
    elif config.method == "dflash":
        args.enable_dflash = True
        args.dflash_backend = config.backend
        if config.model:
            args.dflash_drafter_path = config.model
    elif config.method == "dspark":
        args.spec_decode = "dspark"
        # External companion DSpark is a separate, qualified serial runtime.
        # Seven public proposals map to mlx-vlm's width-eight block (which
        # includes the anchor). The embedded DeepSeek path keeps K=5.
        args.dspark_num_speculative_tokens = config.num_speculative_tokens or (
            7 if config.model else 5
        )
    elif config.method == "mtp":
        args.spec_decode = "mtp"
        args.mtp_backend = config.backend
        continuous_tier = _alias_continuous_mtp_tier(_mtp_catalog_identity(args))
        args.mtp_continuous_batching_tier = continuous_tier
        continuous_was_explicit = config.continuous_batching is not None
        # Concurrent requests batch through the ordinary decode path: the
        # singleton verifier keeps MTP for a lone request and yields to
        # waiting requests at a token boundary.  Measured on an M4 Pro, a
        # batched MTP verify of K+1 rows per lane costs more than the drafts
        # save once two or more lanes share the forward (quantized matmuls
        # cost ~linearly per row up to the 32-row tile), so the continuous
        # cohort is an explicit opt-in rather than the verified default.
        args.mtp_continuous_batching = config.continuous_batching is True
        # The verified artifacts keep the unquantized BF16 cache contract
        # their qualification measured, independent of the batching route.
        args.mtp_unquantized_cache = args.mtp_continuous_batching or (
            config.continuous_batching is None and continuous_tier == "verified"
        )
        # K=0 is a same-generator serial validation baseline, not a positive
        # speculative depth, and keeps the ordinary cache defaults.
        if config.num_speculative_tokens == 0:
            args.mtp_continuous_batching = False
            args.mtp_unquantized_cache = False
        args.mtp_allow_dynamic_membership = config.allow_dynamic_membership
        if (
            continuous_was_explicit
            and args.mtp_continuous_batching
            and continuous_tier != "verified"
            and not getattr(args, "force_spec_decode", False)
        ):
            state = (
                "failed continuous-MTP qualification"
                if continuous_tier == "blocked"
                else "has not completed continuous-MTP qualification"
            )
            print(
                "error: continuous MTP is not verified for "
                f"{args.model!r}: this target {state}. Use ordinary MTP, or "
                "pass --force-spec-decode only for an operator-controlled "
                "experiment. (Qualification tiers are recorded per catalog "
                "alias; unknown local paths or repo ids remain unqualified "
                "unless they resolve to a catalog profile.)",
                file=sys.stderr,
            )
            _serve_usage_exit()
        if legacy_enable_mtp_requested:
            args.enable_mtp = True
            if config.num_speculative_tokens is not None:
                args.mtp_num_draft_tokens = config.num_speculative_tokens
            if legacy_mtp_optimistic_requested:
                args.mtp_optimistic = True
        # #1998: an alias may DECLARE its own MTP sidecar and draft depth
        # (``mtp_draft_model`` / ``mtp_speculative_tokens``). Those were
        # rendered by ``rapid-mlx models`` as ``✓ MTP  MTP@<repo>@<k>`` and
        # then read NOWHERE on the serve path, so the command that listing
        # implies — ``serve <alias> --speculative-config '{"method":"mtp"}'``
        # — reached the injector with ``sidecar=None`` and hard-failed at
        # boot, quoting an unrelated model in the remedy. Fill ONLY what the
        # request left unset; an explicit ``model`` /
        # ``num_speculative_tokens`` in the JSON always wins.
        alias_sidecar, alias_k = _alias_mtp_declaration(_mtp_catalog_identity(args))
        args.mtp_sidecar = config.model or alias_sidecar
        # #5395: native and tensorfold backends require repository IDs.
        if config.backend not in ("native", "tensorfold"):
            args.mtp_sidecar = _local_mtp_sidecar_for_served_model(
                args, args.mtp_sidecar
            )
        if config.num_speculative_tokens is not None:
            args.mtp_max_k = config.num_speculative_tokens
        elif alias_k is not None:
            # A depth the alias declares for THIS checkpoint beats the generic
            # --force-spec-decode fallback below: it is the more specific fact.
            args.mtp_max_k = alias_k
        elif getattr(args, "force_spec_decode", False):
            # User explicitly opted into spec-decode via --force-spec-decode
            # but didn't pin a draft depth. K=1 chain-of-1 carries draft
            # overhead with no net speedup; default to K=3 (the EV auto-K
            # controller's intended default) so MTP actually accelerates.
            #
            # Only two draft-depth sources exist for the mtp method and
            # neither is set here: (a) ``num_speculative_tokens`` in the JSON
            # is handled by the branch above; (b) the legacy ``--mtp-max-k``
            # flag CANNOT co-occur with ``--speculative-config`` — the
            # mutual-exclusion guard (`_legacy_speculative_fields` lists
            # ``mtp_max_k``) exits with code 2 before we reach this branch.
            # So K=3 here never overwrites a user-pinned depth.
            args.mtp_max_k = 3
        if config.disable_auto_k is not None:
            args.mtp_disable_auto_k = config.disable_auto_k
    elif config.method == "suffix" and config.backend == "tensorfold":
        # A kernel profile's suffix lookup lives inside the TensorFold runtime,
        # so it shares the target-only lane instead of Rapid's suffix decoder.
        args.mtp_backend = "tensorfold"
    elif config.method == "suffix":
        args.suffix_decoding = True
        if config.num_speculative_tokens is not None:
            args.suffix_max_draft = config.num_speculative_tokens
        if config.max_suffix_len is not None:
            args.suffix_max_suffix_len = config.max_suffix_len
        if config.min_confidence is not None:
            args.suffix_min_confidence = config.min_confidence
        if config.min_draft_len is not None:
            args.suffix_min_draft_len = config.min_draft_len

    _fill_suffix_defaults()


def _preflight_native_mtp_or_exit(args):
    """Validate explicit native MTP before any target or sidecar download."""
    if getattr(args, "mtp_backend", None) != "native":
        return None

    unsupported = []
    if getattr(args, "mcp_config", None):
        unsupported.append("--mcp-config")
    if getattr(args, "embedding_model", None):
        unsupported.append("--embedding-model")
    if getattr(args, "rerank_model", None):
        unsupported.append("--rerank-model")
    if getattr(args, "enable_disk_stream", False):
        unsupported.append("--disk-stream")
    if getattr(args, "mllm", False):
        unsupported.append("--mllm")
    if getattr(args, "mtp_continuous_batching", False):
        unsupported.append("continuous MTP")
    if unsupported:
        from .telemetry.inference import emit_capability_rejected

        emit_capability_rejected("speculative_decoding_unsupported")
        print(
            "error: native MTP uses a text-only serial server and does not "
            f"support: {', '.join(unsupported)}",
            file=sys.stderr,
        )
        _serve_usage_exit()

    from .model_aliases import resolve_profile
    from .speculative.native_mtp import (
        NativeMTPUnavailableError,
        resolve_native_mtp_pair,
    )

    alias_name = getattr(args, "_original_alias", None) or args.model
    profile = resolve_profile(alias_name)
    try:
        pair = resolve_native_mtp_pair(
            alias=alias_name,
            target_repo=profile.hf_path if profile is not None else args.model,
            drafter_repo=getattr(args, "mtp_sidecar", None),
            draft_tokens=getattr(args, "mtp_max_k", 1),
        )
    except NativeMTPUnavailableError as exc:
        print(f"error: {exc}", file=sys.stderr)
        _serve_usage_exit(cause=exc)

    from .speculative.native_mtp.runtime import (
        QUALIFIED_MLX_VLM_VERSION,
        have_glm_cache_runtime,
        have_runtime,
    )

    if not have_runtime():
        print(
            "\n  Error: native MTP requires the qualified "
            f"mlx-vlm {QUALIFIED_MLX_VLM_VERSION} runtime.\n\n"
            f"  {optional_extra_install_hint('mtp')}\n",
            file=sys.stderr,
        )
        from .runtime.optional_runtime import MissingServingExtraError

        raise SystemExit(1) from MissingServingExtraError()
    if pair.drafter_model_type == "glm5_next_mtp" and not have_glm_cache_runtime():
        print(
            "\n  Error: GLM-5.3 native MTP requires the complete cache-owned "
            "GLM runtime; the installed mlx-vlm build is structurally "
            "incompatible.\n",
            file=sys.stderr,
        )
        _serve_usage_exit(1)

    args._native_mtp_pair = pair
    return pair


def _prepare_native_mtp_checks(args, pair=None):
    if pair is None:
        pair = getattr(args, "_native_mtp_pair", None) or _preflight_native_mtp_or_exit(
            args
        )
    alias_name = getattr(args, "_original_alias", None) or args.model
    _check_disk_space(pair.target_repo, force=getattr(args, "force_disk_check", False))
    _check_disk_space(pair.drafter_repo, force=getattr(args, "force_disk_check", False))
    _check_memory_capacity(pair.target_repo, alias=alias_name)
    return pair


def _native_mtp_prefill(args, alias_name):
    return _resolve_prefill_step_size(
        model_name=alias_name,
        configured=args.prefill_step_size,
        user_set_explicit=bool(getattr(args, "_prefill_step_size_explicit", False)),
    )


def _serve_native_mtp_if_requested(
    args,
    *,
    server_module,
    effective_max_tokens: int,
    cors_origins: list[str],
    uvicorn_log_level: str,
) -> bool:
    """Run the explicit qualified native-MTP server, or return ``False``."""

    if getattr(args, "mtp_backend", None) != "native":
        return False

    pair = getattr(args, "_native_mtp_pair", None)
    if pair is None:
        pair = _preflight_native_mtp_or_exit(args)

    from .speculative.native_mtp.server import run_native_mtp_server

    pair = _prepare_native_mtp_checks(args, pair=pair)
    alias_name = getattr(args, "_original_alias", None) or args.model
    server_module._sync_config()
    prefill_step_size = _native_mtp_prefill(args, alias_name)
    run_native_mtp_server(
        pair=pair,
        host=args.host,
        port=_resolved_serve_port(args),
        port_explicit=port_explicit_for(args),
        served_model_name=args.served_model_name or alias_name,
        default_max_tokens=effective_max_tokens,
        cors_origins=cors_origins,
        uvicorn_log_level=uvicorn_log_level,
        no_thinking=args.no_thinking,
        api_key=server_module._api_key,
        rate_limit=args.rate_limit,
        max_request_bytes=server_module._max_request_bytes,
        body_receive_timeout_seconds=server_module._body_receive_timeout_seconds,
        default_timeout=server_module._default_timeout,
        max_concurrent_requests=args.max_concurrent_requests,
        cors_policy=server_module.get_resolved_cors_policy(),
        tool_call_parser=(
            args.tool_call_parser if args.enable_auto_tool_choice else None
        ),
        reasoning_parser_name=args.reasoning_parser,
        prefill_step_size=prefill_step_size,
        default_reasoning_effort=getattr(args, "default_reasoning_effort", None),
    )
    return True


def _serve_tensorfold_mtp_if_requested(
    args,
    *,
    server_module,
    effective_max_tokens: int,
    cors_origins: list[str],
    uvicorn_log_level: str,
) -> bool:
    """Run a catalog-qualified target-only TensorFold MTP profile."""

    if getattr(args, "mtp_backend", None) != "tensorfold":
        return False
    alias_name = getattr(args, "_original_alias", None) or args.model
    profile = _tensorfold_mtp_profile(alias_name)
    requested = getattr(getattr(args, "_speculative_config", None), "method", None)
    qualified = (
        None
        if profile is None
        else "suffix"
        if getattr(profile, "tensorfold_kernel", False)
        else "mtp"
    )
    if qualified is None or requested not in (None, qualified):
        print(
            "error: backend='tensorfold' requires a catalog alias qualified for "
            "that method",
            file=sys.stderr,
        )
        raise SystemExit(2)

    from .speculative.tensorfold_families import (
        profile_for,
        run_tensorfold_family_server,
    )
    from .speculative.tensorfold_glm53 import run_tensorfold_glm53_server

    family = profile_for(alias_name)
    run_server = (
        functools.partial(run_tensorfold_family_server, family)
        if family is not None
        else run_tensorfold_glm53_server
    )
    _check_disk_space(args.model, force=getattr(args, "force_disk_check", False))
    _check_memory_capacity(args.model, alias=alias_name)
    server_module._sync_config()
    run_server(
        main_model_repo=args.model,
        main_model_revision=None,
        drafter_repo=getattr(args, "_tensorfold_head_path", ""),
        drafter_revision=None,
        host=args.host,
        port=_resolved_serve_port(args),
        port_explicit=port_explicit_for(args),
        served_model_name=args.served_model_name or alias_name,
        default_max_tokens=effective_max_tokens,
        cors_origins=cors_origins,
        uvicorn_log_level=uvicorn_log_level,
        no_thinking=args.no_thinking,
        api_key=server_module._api_key,
        rate_limit=args.rate_limit,
        max_request_bytes=server_module._max_request_bytes,
        body_receive_timeout_seconds=server_module._body_receive_timeout_seconds,
        default_timeout=server_module._default_timeout,
        max_concurrent_requests=args.max_concurrent_requests,
        cors_policy=server_module.get_resolved_cors_policy(),
        tool_call_parser=None,
        reasoning_parser_name=args.reasoning_parser,
        default_reasoning_effort=getattr(args, "default_reasoning_effort", None),
        tensorfold_lanes=getattr(args, "tensorfold_lanes", None),
    )
    return True


def _preflight_companion_dspark_or_exit(args):
    """Resolve the exact companion pair before downloads or lane selection."""

    config = getattr(args, "_speculative_config", None)
    if config is None or config.method != "dspark" or not config.model:
        args._companion_dspark_pair = None
        return None

    from .spec_decode.dspark.eligibility import (
        CompanionDSparkError,
        resolve_companion_dspark_pair,
    )
    from .spec_decode.dspark.runtime import (
        QUALIFIED_MLX_VLM_VERSION,
        have_runtime,
    )

    try:
        pair = resolve_companion_dspark_pair(
            target_repo=args.model,
            drafter_repo=config.model,
            num_speculative_tokens=getattr(args, "dspark_num_speculative_tokens", 7),
        )
    except CompanionDSparkError as exc:
        print(f"error: {exc}", file=sys.stderr)
        _serve_usage_exit(cause=exc)

    unsupported = []
    if getattr(args, "no_mllm", False):
        unsupported.append("--no-mllm")
    if getattr(args, "mcp_config", None):
        unsupported.append("--mcp-config")
    if getattr(args, "embedding_model", None):
        unsupported.append("--embedding-model")
    if getattr(args, "rerank_model", None):
        unsupported.append("--rerank-model")
    if getattr(args, "enable_auto_tool_choice", False):
        unsupported.append("--enable-auto-tool-choice")
    if unsupported:
        joined = ", ".join(unsupported)
        print(
            "error: the qualified companion DSpark serial server does not "
            f"support {joined}.",
            file=sys.stderr,
        )
        _serve_usage_exit()
    if not have_runtime():
        print(
            "error: LFM companion DSpark requires exactly mlx-vlm "
            f"{QUALIFIED_MLX_VLM_VERSION}; install the qualified vision runtime.",
            file=sys.stderr,
        )
        from .runtime.optional_runtime import MissingServingExtraError

        raise SystemExit(1) from MissingServingExtraError()

    args._companion_dspark_pair = pair
    return pair


def _download_tensorfold_artifacts(args):
    if (
        getattr(args, "dflash_backend", None) == "tensorfold"
        and (
            _tf_profile := _tensorfold_product_profile(
                getattr(args, "_original_alias", None) or args.model
            )
        )
        is not None
    ):
        from rapid_mlx.telemetry.server_start import failure_stage

        from .speculative.tensorfold_families import (
            download_qualified_artifacts,
            profile_for,
        )
        from .speculative.tensorfold_qwen27 import download_qualified_pair

        _tf_family = profile_for(getattr(args, "_original_alias", None) or args.model)
        with failure_stage("download"):
            _check_disk_space(
                _tf_profile.hf_path,
                force=getattr(args, "force_disk_check", False),
                revision_override=_tf_profile.dflash_target_revision,
            )
            _check_disk_space(
                _tf_profile.dflash_draft_model,
                force=getattr(args, "force_disk_check", False),
                revision_override=_tf_profile.dflash_draft_revision,
            )
            _tf_artifacts = (
                download_qualified_artifacts(_tf_family)
                if _tf_family is not None
                else download_qualified_pair()
            )
        args.model = _tf_artifacts.target_path
        args._dflash_drafter_repo = _tf_artifacts.drafter_path
        return True
    elif (
        getattr(args, "mtp_backend", None) == "tensorfold"
        and (
            _tf_profile := _tensorfold_mtp_profile(
                getattr(args, "_original_alias", None) or args.model
            )
        )
        is not None
    ):
        from rapid_mlx.telemetry.server_start import failure_stage

        from .speculative.tensorfold_families import (
            download_qualified_artifacts,
            profile_for,
        )
        from .speculative.tensorfold_glm53 import download_qualified_target

        _tf_family = profile_for(getattr(args, "_original_alias", None) or args.model)
        with failure_stage("download"):
            _check_disk_space(
                _tf_profile.hf_path,
                force=getattr(args, "force_disk_check", False),
                revision_override=_tf_profile.tensorfold_target_revision,
            )
            if _tf_family is None:
                args.model = download_qualified_target()
            else:
                # A pinned head is checked after the target lands, so the check
                # sees the space the target took.
                _tf_artifacts = download_qualified_artifacts(
                    _tf_family,
                    before_drafter=functools.partial(
                        _check_disk_space,
                        _tf_family.drafter,
                        force=getattr(args, "force_disk_check", False),
                        revision_override=_tf_family.drafter_revision,
                    ),
                )
                args.model = _tf_artifacts.target_path
                # A draft head the profile pins rides along with its target.
                args._tensorfold_head_path = _tf_artifacts.drafter_path
        return True
    return False


def _download_companion_dspark_artifacts(args, pair):
    from rapid_mlx.telemetry.server_start import failure_stage

    from .spec_decode.dspark.artifacts import download_companion_artifacts

    with failure_stage("download"):
        _check_disk_space(
            pair.target_repo,
            force=getattr(args, "force_disk_check", False),
            revision_override=pair.target_revision,
        )
        _check_disk_space(
            pair.drafter_repo,
            force=getattr(args, "force_disk_check", False),
            revision_override=pair.drafter_revision,
        )
        args._companion_dspark_artifacts = download_companion_artifacts(pair)
    return args._companion_dspark_artifacts


def _serve_companion_dspark_if_requested(
    args,
    *,
    server_module,
    effective_max_tokens: int,
    cors_origins: list[str],
    uvicorn_log_level: str,
) -> bool:
    """Run the qualified companion DSpark serial server when selected."""

    pair = getattr(args, "_companion_dspark_pair", None)
    if pair is None:
        return False

    from .spec_decode.dspark.server import run_companion_dspark_server

    alias_name = getattr(args, "_original_alias", None) or args.model
    _check_memory_capacity(args.model, alias=alias_name)
    server_module._sync_config()
    run_companion_dspark_server(
        pair=pair,
        artifacts=getattr(args, "_companion_dspark_artifacts", None),
        host=args.host,
        port=args.port,
        port_explicit=port_explicit_for(args),
        served_model_name=args.served_model_name or alias_name,
        default_max_tokens=effective_max_tokens,
        cors_origins=cors_origins,
        uvicorn_log_level=uvicorn_log_level,
        no_thinking=args.no_thinking,
        api_key=server_module._api_key,
        rate_limit=args.rate_limit,
        max_request_bytes=server_module._max_request_bytes,
        body_receive_timeout_seconds=server_module._body_receive_timeout_seconds,
        default_timeout=server_module._default_timeout,
        max_concurrent_requests=args.max_concurrent_requests,
        cors_policy=server_module.get_resolved_cors_policy(),
        reasoning_parser_name=args.reasoning_parser,
    )
    return True


def _resolve_dflash_launch_or_exit(args):
    from .model_aliases import resolve_profile
    from .model_profile import ModelProfile
    from .speculative.dflash import DFlashUnavailable, check
    from .speculative.dflash.eligibility import report as dflash_report

    # ``have_runtime()`` validated at the top-of-function boot-guard
    # tier — see the 0.9.2 dogfood comment near the audio probe.
    _alias_name = getattr(args, "_original_alias", None) or args.model
    _profile = resolve_profile(_alias_name)
    if _profile is None:
        _profile = ModelProfile(hf_path=args.model)
    _drafter = _resolve_dflash_drafter_repo(args, _profile)
    try:
        _assessment = dflash_report(
            _profile,
            alias=_alias_name,
            explicit=True,
            drafter_model=_drafter,
        )
        check(
            _profile,
            alias=_alias_name,
            explicit=True,
            drafter_model=_drafter,
        )
    except DFlashUnavailable as e:
        print(f"\n  Error: {e}\n")
        _serve_usage_exit(1)
    if _assessment.warnings:
        warnings = "; ".join(dict.fromkeys(_assessment.warnings))
        print(f"\n  ⚠ Experimental DFlash: {warnings}.\n")
        args._dflash_warning_shown = True
    args._dflash_profile = _profile
    args._dflash_drafter_repo = _drafter
    args._dflash_experimental = _assessment.recommendation != "verified"


def _resolve_dflash_drafter_repo(args, profile) -> str | None:
    """Return the effective DFlash drafter repo for normalized CLI args."""

    spec_config = getattr(args, "_speculative_config", None)
    if spec_config is not None and spec_config.method == "dflash" and spec_config.model:
        return spec_config.model
    # Only verified aliases may inherit a curated registry default. An
    # experimental pair is enabled by the operator explicitly naming its
    # drafter, never by stale/residual profile metadata.
    if profile.supports_dflash:
        return profile.dflash_draft_model
    return None


def _resolve_dflash_expected_algorithm(profile, drafter_repo: str | None) -> str | None:
    """Return a registry receipt only for the exact declared pairing.

    Explicit operator overrides remain experimental and are identified from
    the loaded config instead of inheriting an unrelated alias expectation.
    """
    if profile is None or not drafter_repo:
        return None
    if getattr(profile, "dflash_draft_model", None) != drafter_repo:
        return None
    return getattr(profile, "dflash_algorithm", None)


def _resolve_dflash_revisions(
    profile, drafter_repo: str | None
) -> tuple[str | None, str | None]:
    """Return immutable target/drafter pins for the exact registry pair."""

    if profile is None or not drafter_repo:
        return None, None
    if getattr(profile, "dflash_draft_model", None) != drafter_repo:
        return getattr(profile, "dflash_target_revision", None), None
    return (
        getattr(profile, "dflash_target_revision", None),
        getattr(profile, "dflash_draft_revision", None),
    )


def _preflight_dflash_mutexes_or_exit(args) -> None:
    """Reject DFlash flag combinations before optional-runtime probes."""

    if not getattr(args, "enable_dflash", False):
        return

    import sys

    spec_config = getattr(args, "_speculative_config", None)
    if spec_config is not None and getattr(spec_config, "method", None) == "dflash":
        if getattr(args, "suffix_decoding", False):
            print(
                "\n  Error: DFlash cannot combine with other spec-decode methods. "
                "DFlash runs a dedicated single-user server that bypasses "
                "BatchedEngine; other spec-decode methods only apply to the "
                "BatchedEngine path.\n"
            )
            _serve_usage_exit(1)
        return

    if (
        getattr(args, "suffix_decoding", False)
        or getattr(args, "enable_mtp", False)
        or getattr(args, "spec_decode", "none") != "none"
    ):
        print(
            "\n  Error: DFlash cannot combine with other spec-decode methods. "
            "DFlash runs a dedicated single-user server that bypasses "
            "BatchedEngine; other spec-decode methods only apply to the "
            "BatchedEngine path.\n"
        )
        _serve_usage_exit(1)
    if getattr(args, "no_spec_decode", False):
        print(
            "error: DFlash and --no-spec-decode are mutually exclusive "
            "— DFlash is a speculative-decode mode.",
            file=sys.stderr,
        )
        _serve_usage_exit()


def tensorfold_profile_issue(args=None) -> str | None:
    """Return the qualified TensorFold runtime diagnostic, if unavailable."""

    alias_name = (
        (getattr(args, "_original_alias", None) or getattr(args, "model", None))
        if args is not None
        else None
    )
    profile = _tensorfold_mtp_profile(alias_name)
    runtime_probe: Callable[[], None]
    environment_probe: Callable[[], None]
    from .speculative.tensorfold_families import profile_for

    family = profile_for(alias_name)
    if family is not None:
        from .speculative.tensorfold_families import require_memory
        from .speculative.tensorfold_qwen27 import (
            INSTALL_HINT,
            TensorFoldUnavailable,
            require_environment,
            require_runtime,
        )

        def _family_environment() -> None:
            require_environment()
            require_memory(family)

        install_hint = INSTALL_HINT
        label = family.label.removeprefix("TensorFold ")
        runtime_probe = require_runtime
        environment_probe = _family_environment
    elif profile is not None:
        from .speculative.tensorfold_glm53 import (
            INSTALL_HINT,
            TensorFoldUnavailable,
        )
        from .speculative.tensorfold_glm53 import (
            require_environment as require_glm_environment,
        )
        from .speculative.tensorfold_glm53 import (
            require_runtime as require_glm_runtime,
        )

        install_hint = INSTALL_HINT
        label = "GLM-5.3-Flash"
        runtime_probe = require_glm_runtime
        environment_probe = require_glm_environment
    else:
        from .speculative.tensorfold_qwen27 import (
            INSTALL_HINT,
            TensorFoldUnavailable,
        )
        from .speculative.tensorfold_qwen27 import (
            require_environment as require_qwen_environment,
        )
        from .speculative.tensorfold_qwen27 import (
            require_runtime as require_qwen_runtime,
        )

        install_hint = INSTALL_HINT
        label = "Qwen 27B"
        runtime_probe = require_qwen_runtime
        environment_probe = require_qwen_environment

    try:
        runtime_probe()
        environment_probe()
    except TensorFoldUnavailable as exc:
        return (
            f"the TensorFold {label} profile is unavailable: {exc}.\n\n  {install_hint}"
        )
    return None


def _preflight_tensorfold_qwen27_or_exit(args=None) -> None:
    """Reject an unusable qualified TensorFold runtime before downloads."""
    issue = tensorfold_profile_issue(args)
    if issue is not None:
        print(f"\n  Error: {issue}\n", file=sys.stderr)
        raise SystemExit(1)


def _preflight_ddtree_or_exit(args):
    """Validate DDTree flag/alias/runtime gates and cache the profile."""
    import sys

    spec_config = getattr(args, "_speculative_config", None)
    if spec_config is None or spec_config.method != "ddtree":
        print(
            'error: DDTree requires --speculative-config \'{"method":"ddtree"}\'.',
            file=sys.stderr,
        )
        _serve_usage_exit()

    if getattr(args, "enable_dflash", False):
        print(
            "\n  Error: DDTree cannot combine with DFlash. Pick one "
            "block-diffusion speculative-decoding server.\n"
        )
        sys.exit(1)
    if (
        getattr(args, "suffix_decoding", False)
        or getattr(args, "spec_decode", "none") != "none"
    ):
        print(
            "\n  Error: DDTree cannot combine with other spec-decode methods. "
            "DDTree runs a dedicated single-user server that bypasses "
            "BatchedEngine; other spec-decode methods only apply to the "
            "BatchedEngine path.\n"
        )
        sys.exit(1)
    if getattr(args, "no_spec_decode", False):
        print(
            "error: DDTree and --no-spec-decode are mutually "
            "exclusive — DDTree is a speculative-decode mode.",
            file=sys.stderr,
        )
        _serve_usage_exit()

    from .model_aliases import resolve_profile
    from .model_profile import ModelProfile
    from .speculative.ddtree import DDTreeUnavailable, check
    from .speculative.ddtree.eligibility import (
        have_runtime,
        runtime_probe_error,
    )
    from .speculative.ddtree.eligibility import (
        report as ddtree_report,
    )

    alias_name = getattr(args, "_original_alias", None) or args.model
    profile = resolve_profile(alias_name)
    if profile is None:
        profile = ModelProfile(hf_path=args.model)
    if profile.supports_ddtree:
        drafter = spec_config.model or profile.ddtree_draft_model
        speculative_tokens = (
            spec_config.num_speculative_tokens
            if spec_config.num_speculative_tokens is not None
            else profile.ddtree_speculative_tokens
        )
        tree_budget = (
            spec_config.tree_budget
            if spec_config.tree_budget is not None
            else profile.ddtree_tree_budget
        )
    else:
        # Experimental profiles never inherit residual registry metadata:
        # explicit opt-in means the operator supplies the whole pair.
        drafter = spec_config.model
        speculative_tokens = spec_config.num_speculative_tokens
        tree_budget = spec_config.tree_budget
    try:
        assessment = ddtree_report(
            profile,
            alias=alias_name,
            explicit=True,
            drafter_model=drafter,
            speculative_tokens=speculative_tokens,
            tree_budget=tree_budget,
        )
        check(
            profile,
            alias=alias_name,
            explicit=True,
            drafter_model=drafter,
            speculative_tokens=speculative_tokens,
            tree_budget=tree_budget,
        )
    except DDTreeUnavailable as e:
        print(f"\n  Error: {e}\n")
        _serve_usage_exit(1, cause=e)
    if not have_runtime():
        from rapid_mlx.speculative.ddtree.runtime import DDTREE_INSTALL_COMMAND

        probe_error = runtime_probe_error()
        detail = f" Probe failure: {probe_error}." if probe_error else ""
        print(
            "\n  Error: DDTree requires the experimental dtree-mlx "
            f"runtime. Install with: `{DDTREE_INSTALL_COMMAND}`.{detail}\n"
        )
        from .runtime.optional_runtime import MissingServingExtraError

        raise SystemExit(1) from MissingServingExtraError()

    if assessment.warnings:
        warnings = "; ".join(dict.fromkeys(assessment.warnings))
        print(f"\n  ⚠ Experimental DDTree: {warnings}.\n")

    args._ddtree_alias_name = alias_name
    args._ddtree_profile = profile
    # Like model_downloads.snapshot_download, catalog pins follow repo identity: explicit matches pin; other repos do not.
    args._ddtree_drafter_revision = (
        profile.ddtree_draft_revision if drafter == profile.ddtree_draft_model else None
    )
    args._ddtree_drafter_repo = drafter
    args._ddtree_speculative_tokens = speculative_tokens
    args._ddtree_tree_budget = tree_budget
    return alias_name, profile


_DEFAULT_HYBRID_CACHE_ENTRIES = 8
_DEFAULT_RECURRENT_PREFILL_STEP_SIZE = 512


def _resolve_hybrid_cache_entries(
    *,
    enable_prefix_cache: bool,
    explicit_value: int,
    user_set_explicit: bool,
    model_name: str,
    model_config: ModelProfile | None = None,
) -> int:
    """Return the effective ``hybrid_cache_entries`` value.

    Auto-defaults to 8 when prefix cache is enabled for a hybrid model
    and the user did NOT explicitly pass ``--hybrid-cache-entries``.
    Without this, ``--enable-prefix-cache`` has no effect on hybrid
    models (#1122).
    """
    import logging as _logging

    if not enable_prefix_cache or explicit_value != 0 or user_set_explicit:
        return explicit_value

    needs_bounded_reuse = _needs_bounded_trim_free_reuse(
        model_name, model_config=model_config
    )
    if needs_bounded_reuse:
        _logging.getLogger(__name__).info(
            "Non-trimmable model cache detected with --enable-prefix-cache: "
            "auto-setting --hybrid-cache-entries=%d "
            "(pass --hybrid-cache-entries 0 to disable)",
            _DEFAULT_HYBRID_CACHE_ENTRIES,
        )
        return _DEFAULT_HYBRID_CACHE_ENTRIES
    return explicit_value


def _legacy_prefix_cache_dropped_flags(args, argv: list[str]) -> list[str]:
    """Return warnings for cache settings the legacy prefix cache does not apply.

    Two serve flags configure the prefix-cache backend through
    ``MemoryAwarePrefixCache``. The legacy branch of ``Scheduler.__init__``
    builds a bare ``PrefixCacheManager(model, max_entries)`` that applies
    neither:

    * ``--hybrid-cache-entries`` bounds the live-stored, evictable
      non-trimmable (recurrent-state) entries the memory-aware cache keeps.
      The entry-count cache keeps such entries under the global
      ``--prefix-cache-size`` instead, so a typed quota is silently replaced
      by that limit. The value is not dead: the batched engine still reads it
      as the message-boundary snapshot signal, which is why only an
      explicitly typed request is reported and the auto-derived hybrid
      default is left alone.
    * ``--prefix-cache-index`` selects the memory-aware cache's lookup index
      (``RadixPrefixIndex`` for ``radix``). The entry-count cache always uses
      its own token trie and never constructs that index. The flag defaults
      to ``radix``, so only a typed value is a dropped expectation.

    Returns one human-readable line per dropped flag; empty when the legacy
    branch is not taken (memory-aware or paged cache, or prefix cache off).
    """
    if not getattr(args, "no_memory_aware_cache", False):
        return []
    if getattr(args, "use_paged_cache", False):
        return []
    enable_prefix_cache = getattr(args, "enable_prefix_cache", False) and not getattr(
        args, "disable_prefix_cache", False
    )
    if not enable_prefix_cache:
        return []

    def _explicit(flag: str) -> bool:
        return flag in argv or any(a.startswith(f"{flag}=") for a in argv)

    dropped: list[str] = []
    hybrid_entries = int(getattr(args, "hybrid_cache_entries", 0) or 0)
    # An explicit 0 is a dropped expectation too: the memory-aware cache
    # honours 0 by not retaining hybrid entries at all, the legacy cache keeps
    # them under --prefix-cache-size regardless.
    if _explicit("--hybrid-cache-entries"):
        dropped.append(
            f"--hybrid-cache-entries={hybrid_entries} is a memory-aware cache "
            "quota; the legacy entry-count cache keeps hybrid entries under "
            f"--prefix-cache-size={getattr(args, 'prefix_cache_size', None)} instead"
        )
    if _explicit("--prefix-cache-index"):
        dropped.append(
            f"--prefix-cache-index={getattr(args, 'prefix_cache_index', None)} is not "
            "read by the legacy entry-count cache, which always uses its own token "
            "trie (RadixPrefixIndex is built only for the memory-aware cache)"
        )
    return dropped


def _config_declares_recurrent_state(config: dict | None) -> bool:
    """True if the checkpoint config lists convolution or recurrent layers.

    Their state cannot be rewound, so a conversation is only kept through the
    bounded trim-free path, like the sliding-window families below. Read from
    ``layer_types`` so that a checkpoint without an ``is_hybrid`` alias entry,
    or a bare local path, does not read the whole conversation every turn. The
    language config of a VLM is judged first and alone when it lists layers.
    """
    if not isinstance(config, dict):
        return False
    for level in (config.get("text_config"), config):
        listed = level.get("layer_types") if isinstance(level, dict) else None
        if listed:
            kinds = ("conv", "linear_attention", "mamba", "recurrent")
            return any(
                kind in layer
                for layer in listed
                if isinstance(layer, str)
                for kind in kinds
            )
    return False


def _config_declares_sliding_window(config: dict | None) -> bool:
    """True if the checkpoint config declares sliding-window (local) attention.

    Gemma-2/3/4 and other local-attention families run their sliding layers on
    ``RotatingKVCache``, which reports ``is_trimmable() == False`` once the ring
    has rotated past its window (the front is overwritten, so a trim-then-
    continue would reconstruct wrong KV — see ``memory_cache`` ``_layer_forbids_
    trim``). Such a cache is non-trimmable but still REUSABLE at an exact token
    boundary, so these models need the bounded trim-free snapshot path — exactly
    like the recurrent-state families — or every agentic turn re-prefills the
    whole accumulated context (#2061).

    The signal is read straight off the checkpoint config so it is
    architecture-driven rather than a name list: it covers the whole sliding-
    window family, future additions, and bare local paths that resolve to no
    alias.

    The LANGUAGE backbone's attention config is authoritative — VLM checkpoints
    nest it under ``text_config``, so that is judged first and alone when it
    carries a signal (a top-level ``sliding_window`` scalar on such a checkpoint
    is often a vision/default value unrelated to the LM's attention). Within the
    chosen config, ``layer_types`` (Gemma-3/4's explicit per-layer attention
    kinds) is authoritative: a config listing only ``full_attention`` is NOT
    sliding even if it also carries a leftover ``sliding_window`` value (that
    field is inert without a sliding layer to apply it). A bare positive
    ``sliding_window`` is consulted only as the fallback for older configs that
    omit ``layer_types``. Only if the nested language config carries no signal
    at all does the top level get a look, for checkpoints that place attention
    fields at the root.
    """
    if not isinstance(config, dict):
        return False

    def _level_signal(cfg: object) -> bool | None:
        """True/False if ``cfg`` declares sliding-window state, None if it
        carries no attention signal at all (so the caller may look elsewhere)."""
        if not isinstance(cfg, dict):
            return None
        layer_types = [
            lt for lt in (cfg.get("layer_types") or []) if isinstance(lt, str)
        ]
        if layer_types:
            return any("sliding" in lt for lt in layer_types)
        # Qwen2 / Mistral carry a ``sliding_window`` scalar but gate it behind an
        # explicit ``use_sliding_window`` flag — a positive scalar with the flag
        # off is inert, so honour the disable before the legacy scalar. Treating
        # it as active would auto-allocate bounded snapshots and regress memory.
        if cfg.get("use_sliding_window") is False:
            return False
        sliding_window = cfg.get("sliding_window")
        if isinstance(sliding_window, int):
            return sliding_window > 0
        return None

    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        nested = _level_signal(text_config)
        if nested is not None:
            return nested
    return bool(_level_signal(config))


def _resolve_checkpoint_config(model_name: str, profile) -> dict | None:
    """Read the checkpoint ``config.json`` for ``model_name`` offline.

    Works for a bare local path or HF repo id directly, and for a registered
    alias by resolving it to its ``hf_path`` (the alias name itself is not a
    readable checkpoint dir). Never touches the network — mirrors the offline
    metadata probes ``is_mllm_model`` already relies on.
    """
    from .api.utils import read_model_metadata

    metadata = read_model_metadata(model_name)
    if metadata is not None and metadata.config:
        return metadata.config
    hf_path = getattr(profile, "hf_path", None) if profile is not None else None
    if isinstance(hf_path, str) and hf_path and hf_path != model_name:
        metadata = read_model_metadata(hf_path)
        if metadata is not None and metadata.config:
            return metadata.config
    return None


def _config_declares_linear_attention(config: dict | None) -> bool:
    """Whether the language backbone declares recurrent/linear attention.

    Keep the checkpoint signals aligned with ``mllm_backbone_is_hybrid``: this
    variant accepts an already-resolved config so aliases and bare local paths
    can share the serve prefill policy without another metadata lookup.
    """
    from .model_auto_config import config_declares_linear_attention

    return config_declares_linear_attention(config)


def _prefers_recurrent_prefill_chunks(model_name: str) -> bool:
    """Whether this model profile has a bench-verified smaller chunk.

    Do not infer this from recurrent/hybrid architecture.  Qwen3.5 4B/9B keeps
    throughput while reducing memory at 512, but repeated measurements found
    6--16% regressions on Bonsai, LFM2.5, and Qwen3.5 MoE.  Keep this explicit
    and separate from ``_needs_bounded_trim_free_reuse``.
    """
    from .model_aliases import resolve_profile as _resolve_alias

    profile = _resolve_alias(model_name)
    return bool(
        profile is not None
        and getattr(profile, "recommended_prefill_step_size", None) is not None
    )


def _resolve_prefill_step_size(
    *, model_name: str, configured: int, user_set_explicit: bool
) -> int:
    """Resolve the architecture-aware serve prefill chunk size."""
    import logging as _logging

    if user_set_explicit or not _prefers_recurrent_prefill_chunks(model_name):
        return configured
    from .model_aliases import resolve_profile as _resolve_alias

    profile = _resolve_alias(model_name)
    recommendation = getattr(profile, "recommended_prefill_step_size", None)
    resolved = min(configured, recommendation or _DEFAULT_RECURRENT_PREFILL_STEP_SIZE)
    if resolved != configured:
        _logging.getLogger(__name__).info(
            "Bench-verified model profile: auto-setting "
            "--prefill-step-size=%d (pass --prefill-step-size explicitly to override)",
            resolved,
        )
    return resolved


def _resolve_cli_effective_runtime_config(
    *,
    args,
    prefill_step_size: int,
    prefill_user_set_explicit: bool,
    enable_prefix_cache: bool,
    kv_cache_decision,
    kv_quant_explicit: bool,
    argv: tuple[str, ...] | list[str] | None = None,
):
    """Resolve the shared launch fields and retain their CLI provenance."""
    from .runtime.config_adapter import (
        DEFAULT_RUNTIME_LAUNCH_VALUES,
        RuntimeLaunchValues,
        resolve_with_legacy_parity,
    )
    from .runtime.effective_config import (
        RuntimeConfigOverride,
        RuntimeConstraint,
        RuntimeField,
        RuntimeProfileValue,
        RuntimeReasonCode,
        RuntimeValueSource,
    )

    profile_values = []
    overrides = []
    constraints = []
    if prefill_user_set_explicit:
        overrides.append(
            RuntimeConfigOverride(
                RuntimeField.PREFILL_STEP_SIZE,
                prefill_step_size,
                "cli:--prefill-step-size",
            )
        )
    elif prefill_step_size != DEFAULT_RUNTIME_LAUNCH_VALUES.prefill_step_size:
        profile_values.append(
            RuntimeProfileValue(
                RuntimeField.PREFILL_STEP_SIZE,
                prefill_step_size,
                f"model-profile:{getattr(args, '_original_alias', None) or args.model}",
            )
        )

    launch_argv = sys.argv if argv is None else argv

    def argv_has_runtime_option(option: str) -> bool:
        return option in launch_argv or any(
            value.startswith(f"{option}=") for value in launch_argv
        )

    for field, value, option, source_id in (
        (
            RuntimeField.MAX_NUM_SEQS,
            args.max_num_seqs,
            "--max-num-seqs",
            "cli:--max-num-seqs",
        ),
        (
            RuntimeField.GPU_MEMORY_UTILIZATION,
            args.gpu_memory_utilization,
            "--gpu-memory-utilization",
            "cli:--gpu-memory-utilization",
        ),
    ):
        if argv_has_runtime_option(option):
            overrides.append(RuntimeConfigOverride(field, value, source_id))
        elif value != DEFAULT_RUNTIME_LAUNCH_VALUES.value_for(field):
            profile_values.append(
                RuntimeProfileValue(field, value, "auto-config:hardware-profile")
            )

    prefix_explicit = argv_has_runtime_option(
        "--enable-prefix-cache"
    ) or argv_has_runtime_option("--disable-prefix-cache")
    if prefix_explicit:
        overrides.append(
            RuntimeConfigOverride(
                RuntimeField.ENABLE_PREFIX_CACHE,
                enable_prefix_cache,
                "cli:prefix-cache-flag",
            )
        )
    elif enable_prefix_cache != DEFAULT_RUNTIME_LAUNCH_VALUES.enable_prefix_cache:
        profile_values.append(
            RuntimeProfileValue(
                RuntimeField.ENABLE_PREFIX_CACHE,
                enable_prefix_cache,
                "auto-config:runtime-profile",
            )
        )

    legacy_kv_dtype = (
        kv_cache_decision.dtype if kv_cache_decision is not None else "bf16"
    )
    if kv_cache_decision is not None:
        requested_kv_dtype = kv_cache_decision.requested
        if kv_quant_explicit:
            overrides.append(
                RuntimeConfigOverride(
                    RuntimeField.KV_CACHE_DTYPE,
                    requested_kv_dtype,
                    "cli:kv-cache-flag",
                )
            )
        elif requested_kv_dtype != DEFAULT_RUNTIME_LAUNCH_VALUES.kv_cache_dtype:
            profile_values.append(
                RuntimeProfileValue(
                    RuntimeField.KV_CACHE_DTYPE,
                    requested_kv_dtype,
                    "model-profile:kv-cache",
                )
            )
        if legacy_kv_dtype != requested_kv_dtype:
            safety_fallback = bool(args.reasoning)
            constraints.append(
                RuntimeConstraint(
                    RuntimeField.KV_CACHE_DTYPE,
                    legacy_kv_dtype,
                    RuntimeValueSource.SAFETY
                    if safety_fallback
                    else RuntimeValueSource.COMPATIBILITY,
                    "workload:reasoning-quality-floor"
                    if safety_fallback
                    else "model:kv-cache-compatibility",
                    RuntimeReasonCode.SAFETY_FALLBACK
                    if safety_fallback
                    else RuntimeReasonCode.COMPATIBILITY_FALLBACK,
                )
            )

    legacy_values = RuntimeLaunchValues(
        prefill_step_size=prefill_step_size,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_cache=enable_prefix_cache,
        kv_cache_dtype=legacy_kv_dtype,
    )
    return resolve_with_legacy_parity(
        surface="cli",
        legacy=legacy_values,
        defaults=DEFAULT_RUNTIME_LAUNCH_VALUES.as_defaults("runtime-defaults:v1"),
        profile_values=tuple(profile_values),
        overrides=tuple(overrides),
        constraints=tuple(constraints),
    )


def _resolve_vision_prefill_token_budget(
    *,
    configured: int | None,
    prefill_step_size: int,
    prefill_user_set_explicit: bool,
    mllm_default: int = 8192,
) -> int:
    """Resolve the independent MLLM vision admission budget."""
    if configured is not None:
        return configured
    if prefill_user_set_explicit:
        return prefill_step_size
    return max(prefill_step_size, mllm_default)


def _needs_bounded_trim_free_reuse(
    model_name: str, *, model_config: ModelProfile | None = None
) -> bool:
    """Whether this model's cache can reuse prefixes but not trim exact hits."""
    from .model_aliases import resolve_profile as _resolve_alias
    from .utils.deepseek_v4_0731 import is_deepseek_v4_0731

    profile = model_config if model_config is not None else _resolve_alias(model_name)
    if profile is not None:
        if profile.is_hybrid:
            return True
        # Dense GatedDeltaNet models (Qwen3.5 / Qwen3.6 4B/9B/27B,
        # Ternary-Bonsai) are deliberately pinned ``is_hybrid=False`` to keep
        # them OFF the hybrid scheduler — the r6-A R6-C1 metal::malloc (499000)
        # wedge fires when their dense recurrent weights hit the hybrid
        # allocation path. But architecturally they DO carry non-trimmable
        # ArraysCache / GatedDeltaNet recurrent layers, so their state can only
        # be reused through the bounded snapshot path (``hybrid_cache_entries``),
        # never the ordinary *trimmable* prefix cache. The
        # ``is_hybrid_explicit=True`` + ``is_hybrid=False`` pinning uniquely
        # identifies that "recurrent but routed non-hybrid" set (the explicit
        # flag is only ever set to suppress the boot-time ArraysCache promotion,
        # i.e. it implies the model has ArraysCache layers). Without this branch
        # #1122's auto-default never fires for them, so ``--enable-prefix-cache``
        # is a silent no-op: every agent turn re-prefills the full accumulated
        # context (measured turn-2 TTFT ~22s with reuse off vs ~0.85s on for
        # qwen3.5-9b-4bit). This does NOT touch routing — is_hybrid stays False,
        # so no throttle, no snapshot path, no wedge.
        if profile.is_hybrid_explicit and not profile.is_hybrid:
            return True

    # Sliding-window attention families (Gemma-2/3/4, …) carry RotatingKVCache
    # local-attention layers that go non-trimmable once the ring rotates past
    # their window, so — like the recurrent families above — they can only
    # reuse a prefix through the bounded snapshot path, never the ordinary
    # trimmable prefix cache. Without this, --enable-prefix-cache is a silent
    # no-op for them and every agentic turn re-prefills the whole accumulated
    # context (#2061). Detected from the checkpoint config (architecture-driven,
    # so it also covers a bare local path that resolves to no alias, which is
    # exactly how #2061 was served). This does NOT touch routing — is_hybrid is
    # untouched, so no throttle and no hybrid allocation path / wedge.
    config = _resolve_checkpoint_config(model_name, profile)
    if _config_declares_sliding_window(config) or _config_declares_recurrent_state(
        config
    ):
        return True

    return is_deepseek_v4_0731(model_name)


def _reject_embedding_alias_serve(profile, model_name: str) -> None:
    """Exit 2 when ``serve`` is pointed at a sentence-embedding alias.

    embeddinggemma has no chat surface; loading it on the text lane boots a
    server whose every chat request fails. Point the operator at
    ``--embedding-model``, which is how the engine actually serves it (#3116).
    """
    if profile is None or getattr(profile, "modality", "text") != "embedding":
        return
    from .telemetry.inference import emit_capability_rejected

    emit_capability_rejected("embeddings_unavailable", model_type="embedding")
    print(
        f"error: '{model_name}' is a sentence-embedding alias and has no chat "
        "surface, so it cannot be served as the main model.\n"
        "Serve it as the embeddings backend instead, alone or next to a chat model:\n"
        f"    rapid-mlx serve --embedding-model {model_name}\n"
        f"    rapid-mlx serve <chat-alias> --embedding-model {model_name}",
        file=sys.stderr,
    )
    _serve_usage_exit()


def _serve_will_run_on_mllm_lane(args) -> bool:
    """Whether ``serve`` will actually run this model on the MLLM/VLM
    continuous-batching lane — the ONLY lane that needs the optional
    ``mlx-vlm`` runtime (shipped behind the ``[vision]`` extra).

    Delegates to #1178's :func:`resolve_serving_lane` so the boot-time
    ``[vision]``-required guard agrees with the load-time routing decision.
    A multimodal alias whose LANGUAGE backbone is hybrid/linear-attention
    (Qwen3.6 GatedDeltaNet) auto-downgrades to the text-only mlx-lm lane and
    never touches mlx-vlm, so it must NOT be pushed into a ~1 GB ``[vision]``
    install. A genuine VLM whose backbone the text lane cannot load (Bonsai 2's
    ``prism_hadamard_qwen35``) stays on the MLLM lane and still needs it; one
    whose backbone mlx-lm loads (gemma4, qwen3_vl, …) degrades to the text
    lane on a base wheel instead. ``--mllm`` / ``--no-mllm`` are honoured via
    ``resolve_serving_lane``'s explicit-flag short-circuits, and a requested
    speculative decoder / MTP short-circuits before the degrade probe (the
    decoder is honoured by the text lane, whose routing the resolver already
    decided — the degrade never answers those requests).

    The probe reads the cached checkpoint config offline (no network, no
    weight load). ``is_mllm_model`` promotes a checkpoint only on positive
    weight evidence, so on a first-time uncached start every VLM alias probes
    "text_checkpoint" and the guard used to stay silent until the full
    download failed at load (#3113). For that evidence-free verdict only,
    fall back to the curated alias profile
    (:func:`_alias_needs_vision_runtime_without_weights`).
    """
    from .api.utils import resolve_serving_lane
    from .models.media_backend import native_media_model_type

    requested_spec_decode = getattr(args, "spec_decode", "none") or "none"
    if requested_spec_decode == "none" and getattr(args, "enable_mtp", False):
        requested_spec_decode = "mtp"
    elif requested_spec_decode == "none" and getattr(args, "force_spec_decode", False):
        requested_spec_decode = "auto"
    force_text = getattr(args, "no_mllm", False)
    from .model_aliases import resolve_profile
    from .models.mllm import VisionRuntimeStatus, vision_runtime_status

    profile = resolve_profile(args.model)
    if (
        not force_text
        and requested_spec_decode == "none"
        and _alias_modality(args.model) != "text-diffusion"
        and native_media_model_type(args.model)
    ):
        return True
    if (
        profile is not None
        and getattr(profile, "modality", "text") == "text"
        and getattr(profile, "vision_min_memory_gb", None) is not None
        and not getattr(profile, "is_text_only", False)
        and not force_text
        and requested_spec_decode in (None, "none")
    ):
        runtime_status, _ = vision_runtime_status()
        if runtime_status in {
            VisionRuntimeStatus.BROKEN,
            VisionRuntimeStatus.INCOMPATIBLE,
        }:
            return True
    is_mllm_lane, auto_text_fallback = resolve_serving_lane(
        args.model,
        force_mllm=getattr(args, "mllm", False),
        force_text=force_text,
        requested_spec_decode=requested_spec_decode,
    )
    if is_mllm_lane:
        return True
    if _alias_modality(args.model) == "text-diffusion":
        # DiffusionGemma runs on the mlx-vlm diffusion runtime whatever lane
        # flags say: --no-mllm / spec-decode cannot route it to mlx-lm.
        return True
    if force_text or auto_text_fallback:
        # Explicit --no-mllm, or a deliberate downgrade (spec-decode, hybrid
        # cache/runtime, memory): the checkpoint was inspected and routed to
        # the text lane on purpose. Only the evidence-free "text_checkpoint"
        # verdict (#3113: no weights cached yet) may fall back to the
        # curated alias profile.
        return False
    if requested_spec_decode not in (None, "none"):
        # A requested speculative decoder (or MTP via the flag shorthands) is
        # routed to the text lane by ``resolve_serving_lane`` on its own —
        # the decoder is only honoured there. The degrade below decides the
        # PLAIN automatic path and must never answer a spec-decode request:
        # short-circuit before consulting it so the predicate cannot flip a
        # spec-decode serve's lane in either direction.
        return False
    if not _alias_needs_vision_runtime_without_weights(
        args.model,
        force_text=force_text,
        requested_spec_decode=requested_spec_decode,
    ):
        return False
    # A fresh install whose checkpoint will land on the vision lane once its
    # weights arrive still boots text-only from the base wheel when the
    # vision runtime is ABSENT and the backbone is text-lane loadable — the
    # same degrade the engine resolves with after the pull. Anything else
    # (broken runtime, unloadable backbone, no config) keeps the guard.
    from .api.utils import checkpoint_serves_text_without_vision
    from .model_aliases import resolve_profile

    profile = resolve_profile(args.model)
    degrade_model = profile.hf_path if profile is not None else args.model
    return not checkpoint_serves_text_without_vision(degrade_model)


def _alias_modality(model_name: str) -> str | None:
    """Curated modality of ``model_name`` (alias or hf_path), else ``None``."""
    from .model_aliases import resolve_profile

    profile = resolve_profile(model_name)
    return None if profile is None else profile.modality


def _alias_text_degrades_without_vision(profile, *, args=None) -> bool:
    """Whether an absent vision extra leaves this checkpoint text-capable.

    ``profile`` is the catalog alias profile; ``None`` means ``serve`` was
    given a direct Hugging Face repo id (or local path), which degrades only
    on the resolver's own positive evidence for ``args.model``.
    """
    if profile is None:
        return args is not None and _direct_ref_text_degrades_without_vision(args)
    if profile.modality != "text" or profile.is_text_only:
        return False
    from .models.mllm import VisionRuntimeStatus, vision_runtime_status

    if args is not None:
        requested_spec_decode = getattr(args, "spec_decode", "none") or "none"
        if (
            getattr(args, "mllm", False)
            or getattr(args, "no_mllm", False)
            or requested_spec_decode not in (None, "none")
            or getattr(args, "enable_mtp", False)
            or getattr(args, "force_spec_decode", False)
        ):
            return False
    if vision_runtime_status()[0] is not VisionRuntimeStatus.ABSENT:
        return False
    from .api.utils import (
        checkpoint_serves_text_without_vision,
        resolve_serving_lane_decision,
    )

    if args is not None:
        # The serve guard owns the cold-cache metadata prefetch. Run that same
        # resolver path first so the warning does not fall back to using a
        # memory floor as a proxy for text-capable vision degradation.
        _serve_will_run_on_mllm_lane(args)
    model_name = profile.hf_path
    decision = resolve_serving_lane_decision(
        model_name,
        force_mllm=bool(args is not None and getattr(args, "mllm", False)),
        force_text=bool(args is not None and getattr(args, "no_mllm", False)),
        vision_min_memory_gb=profile.vision_min_memory_gb,
        requested_spec_decode=(
            getattr(args, "spec_decode", "none") if args is not None else "none"
        ),
    )
    if decision.auto_text_fallback:
        return True
    if decision.is_mllm:
        # Warm evidence still routes the vision lane while the runtime is
        # ABSENT — only possible when the backbone is NOT text-lane loadable
        # (the resolver owns that contract). The guard's own error is the
        # message; never print a degrade warning against a lane that runs.
        return False
    # No positive lane evidence yet: a fresh install probes "text_checkpoint"
    # on an empty cache. Decide from the SAME profile + config chain the boot
    # guard uses — if the checkpoint would land on the vision lane once its
    # weights arrive and the backbone is text-lane loadable, the serve
    # degrades to text-only instead of failing.
    return _alias_needs_vision_runtime_without_weights(
        model_name,
        force_text=bool(args is not None and getattr(args, "no_mllm", False)),
        requested_spec_decode=(
            getattr(args, "spec_decode", "none") if args is not None else "none"
        ),
    ) and checkpoint_serves_text_without_vision(model_name)


def _direct_ref_text_degrades_without_vision(args) -> bool:
    """Degrade verdict for a ``serve`` ref with no catalog alias profile.

    Without a curated profile there is no pre-weights fallback chain: the
    warning fires only when the (cache-only) resolver itself routes
    ``args.model`` to the text lane with the absent-runtime degrade — the
    same decision the boot guard and the engine act on.
    """
    requested_spec_decode = getattr(args, "spec_decode", "none") or "none"
    if (
        getattr(args, "mllm", False)
        or getattr(args, "no_mllm", False)
        or requested_spec_decode not in (None, "none")
        or getattr(args, "enable_mtp", False)
        or getattr(args, "force_spec_decode", False)
    ):
        return False
    from .models.mllm import VisionRuntimeStatus, vision_runtime_status

    if vision_runtime_status()[0] is not VisionRuntimeStatus.ABSENT:
        return False
    from .api.utils import resolve_serving_lane_decision

    decision = resolve_serving_lane_decision(args.model)
    return decision.auto_text_fallback and decision.reason == "vision_runtime_absent"


def _warn_vision_text_only_degrade(profile, *, args=None) -> bool:
    """Print the single recovery line for an absent-runtime text fallback."""
    if not _alias_text_degrades_without_vision(profile, args=args):
        return False
    from .runtime.optional_runtime import _running_in_desktop_sidecar

    if _running_in_desktop_sidecar():
        return False
    print(
        "warning: vision runtime absent; serving this text-capable checkpoint "
        "text-only (image and video input unavailable). Restore the vision "
        "runtime with: " + optional_extra_repair_command("vision"),
        file=sys.stderr,
    )
    return True


def _prefetch_config_for_lane_guard(hf_path: str) -> None:
    """Pull only ``config.json`` (a few KB) so the pre-download guard can read
    the backbone layout before ``snapshot_download`` commits to the weights.

    Honours the Hub offline switches and swallows every failure: a network
    error here means the full pull would fail moments later with its own,
    better error, so the guard simply has nothing to say.
    """
    from .model_metadata import hub_offline_mode_active

    if hub_offline_mode_active():
        return
    try:
        from rapid_mlx.model_downloads import hf_hub_download

        hf_hub_download(hf_path, "config.json")
    except Exception:  # noqa: BLE001 - best-effort probe, never fatal
        return


def _alias_needs_vision_runtime_without_weights(
    model_name: str, *, force_text: bool, requested_spec_decode: str
) -> bool:
    """Pre-download ``[vision]`` verdict from the alias profile plus config.

    ``is_mllm_model`` promotes a checkpoint to the MLLM lane only on
    positive WEIGHT evidence (a cached safetensors index naming a vision
    tower) and deliberately never on an inconclusive probe. That is the
    right engine-side contract — it runs after the pull — but the boot guard
    runs BEFORE the pull, so on a fresh install every genuine VLM alias
    probed "text checkpoint", the guard stayed silent, and a base-wheel user
    downloaded 15 GB of Gemma 4 before learning it needs ``mlx-vlm`` (#3113).

    When the cache holds no weight evidence for the alias (nothing cached, or
    config/tokenizer only), decide from what the catalog declares plus the
    checkpoint config (fetched on its own when nothing is cached yet):

    * ``modality == "text-diffusion"`` runs on the mlx-vlm DiffusionGemma
      runtime regardless of ``--no-mllm`` or speculative decoding — the
      modality dispatch in ``server.py`` does not consult either.
    * a ``supports_image_input`` alias whose config declares a vision tower
      will land on the MLLM lane once its weights arrive, unless
      ``--no-mllm`` or a requested speculative decoder already routes it to
      the text lane exactly as ``resolve_serving_lane_decision`` would.
    * a hybrid/recurrent backbone (Qwen3.5 GatedDeltaNet, Mamba, …) or an
      architecture whose text backbone we vendor auto-downgrades to the text
      lane on the base wheel — the same fallbacks
      ``resolve_serving_lane_decision`` applies after the pull — so those
      stay exempt and keep booting without ``mlx-vlm``.
    * no config at all (offline, or the Hub is unreachable) is not evidence:
      the guard stays silent and the pull reports its own error.

    Once weight evidence exists the engine-side verdict is authoritative and
    this helper returns ``False`` so the two never disagree.

    Resolution is by repository path, exactly like ``is_mllm_model`` and
    ``read_model_metadata`` on the engine side: ``serve`` has no revision or
    subfolder selector, so the snapshot this helper inspects is the snapshot
    the engine classifies after the pull.
    """
    from .model_aliases import resolve_profile

    profile = resolve_profile(model_name)
    if profile is None or profile.is_text_only:
        return False
    if profile.modality == "text-diffusion":
        return True
    if force_text or requested_spec_decode not in (None, "none"):
        return False
    if not profile.supports_image_input or profile.is_hybrid:
        return False
    from .api.utils import (
        mllm_arch_unsupported_but_text_vendored,
        mllm_backbone_cache_mode,
    )
    from .model_metadata import (
        checkpoint_has_multimodal_weights,
        config_indicates_multimodal,
        read_model_metadata,
    )

    hf_path = profile.hf_path or model_name
    metadata = read_model_metadata(hf_path)
    if metadata is None or metadata.config is None:
        _prefetch_config_for_lane_guard(hf_path)
        metadata = read_model_metadata(hf_path)
    if metadata is None or not isinstance(metadata.config, dict):
        return False
    verdict = checkpoint_has_multimodal_weights(metadata.snapshot_dir, metadata.config)
    if verdict is not None:
        return False
    if not config_indicates_multimodal(metadata.config):
        return False
    if mllm_backbone_cache_mode(hf_path) in ("arrays", "other"):
        return False
    if mllm_arch_unsupported_but_text_vendored(hf_path):
        return False
    return True


def kv_cache_flag_conflict(args) -> str | None:
    """Return the operator-facing reason the KV-cache flags conflict, else None.

    Pure predicate over the parsed args — no I/O, no model resolution, no
    process exit. ``serve_command`` prints the returned message and exits 1.

    Extracted from ``serve_command`` because the rejections were only
    reachable by spawning a real ``serve``, and the test that covered them
    did exactly that: it ran ``serve <alias> --reasoning
    --kv-cache-quantization --kv-cache-quantization-bits 4`` in a subprocess
    with a 30 s timeout and asserted a non-zero exit. Alias resolution and
    the weight download run *before* this point, so on a machine without the
    fixture model cached the child spent the whole budget downloading and the
    test timed out — it passed or failed on local Hugging Face cache state
    rather than on whether the rejection still fired. A guard whose colour is
    decided by something other than the behaviour it guards is not a guard.

    The three checks and their messages are unchanged; only their location is.
    """
    # Mutual exclusion: turboquant (any mode) vs standard quantization.
    # The argparse layer normalizes the flag to either ``None`` (off),
    # ``"v4"``, or ``"k8v4"``. Anything truthy means TurboQuant is on.
    if args.kv_cache_turboquant and args.kv_cache_quantization:
        return (
            "--kv-cache-turboquant and --kv-cache-quantization are "
            "mutually exclusive. Choose one."
        )

    if not args.kv_cache_quantization:
        return None

    # codex r1 BLOCKING #1: ``--reasoning`` must override the legacy
    # ``--kv-cache-quantization`` flag too — otherwise ``rapid-mlx serve
    # --reasoning --kv-cache-quantization --kv-cache-quantization-bits 4``
    # silently resolves to int4 and the operator who deliberately asked for
    # the reasoning profile gets the AIME-class quality cliff. Reject the
    # conflicting combo explicitly: silently flipping the legacy bits to 8
    # would hide the misconfiguration. bits=8 is equivalent to
    # ``--reasoning``'s int8 pin and is harmless; only bits=4 conflicts.
    if args.reasoning and args.kv_cache_quantization_bits == 4:
        return (
            "--reasoning is incompatible with --kv-cache-quantization "
            "--kv-cache-quantization-bits 4. The reasoning profile pins KV "
            "cache to int8 because sub-4-bit drops -20pt on AIME-class math. "
            "Either drop --reasoning or drop --kv-cache-quantization-bits 4 "
            "(or both; use --kv-cache-dtype int8 instead)."
        )

    # codex r2 BLOCKING #1: argparse pins ``--kv-cache-quantization-bits`` to
    # ``choices={4,8}``, but programmatic callers (tests, library users that
    # bypass argparse) can land an out-of-range bits value here. The old
    # ``"int4" if bits == 4 else "int8"`` silently labeled every non-4 value
    # as ``int8`` even when KV would actually be quantized at the requested
    # bit width. Fail fast instead so the gauge / banner / SchedulerConfig
    # never lie about the active dtype.
    if args.kv_cache_quantization_bits not in (4, 8):
        return (
            f"--kv-cache-quantization-bits must be 4 or 8 "
            f"(got {args.kv_cache_quantization_bits}). Use --kv-cache-dtype "
            f"for the canonical knob."
        )

    return None


def continuous_mtp_cache_conflict(args) -> str | None:
    """Return an operator-facing continuous-MTP/cache conflict, if any.

    The continuous coordinator's capability descriptor deliberately attests
    ``quantized_cache=False``: target and draft lanes share transactional
    trim/restore state that the quantized cache implementations do not expose.
    Alias-driven cache defaults are not operator intent and are suppressed by
    :func:`serve_command`; explicit requests fail here before model loading so
    the engine never advertises continuous MTP and then silently falls back.
    """
    if not getattr(args, "mtp_continuous_batching", False):
        return None
    turboquant = getattr(args, "kv_cache_turboquant", None)
    if turboquant not in (None, "none"):
        return (
            "continuous MTP requires an unquantized BF16 KV cache; "
            f"--kv-cache-turboquant {turboquant} is incompatible. Remove the "
            "TurboQuant flag or use ordinary MTP."
        )
    if getattr(args, "kv_cache_quantization", False):
        return (
            "continuous MTP requires an unquantized BF16 KV cache; "
            "--kv-cache-quantization is incompatible. Remove the cache "
            "quantization flag or use ordinary MTP."
        )
    cache_dtype = getattr(args, "kv_cache_dtype", "bf16")
    if cache_dtype != "bf16":
        return (
            "continuous MTP requires an unquantized BF16 KV cache; "
            f"--kv-cache-dtype {cache_dtype} is incompatible. Use "
            "--kv-cache-dtype bf16 or ordinary MTP."
        )
    return None


def _resolve_turboquant_with_mtp_policy(
    args, *, model_name: str, **detection
) -> str | None:
    """Resolve TurboQuant after applying the speculative cache contract."""
    if (
        getattr(args, "mtp_continuous_batching", False)
        or getattr(args, "mtp_unquantized_cache", False)
    ) and getattr(args, "kv_cache_turboquant", None) is None:
        # Alias metadata is an automatic default, not operator intent.
        return None
    from .turboquant import resolve_turboquant_mode_default

    return resolve_turboquant_mode_default(args, model_name=model_name, **detection)


def _auto_config_lookup_key(config_identity: str) -> str:
    """Return the key ``detect_model_config`` should resolve for ``serve``.

    A curated alias (or its ``hf_path``) resolves its profile by name, and
    the profile is the single source of truth for parser/cache defaults.
    Joining the catalog subfolder onto the cached snapshot first (#2558)
    produced a local ``…/snapshots/<sha>/<subfolder>`` path that no profile
    matches, so the only subfolder alias (``lfm2.5-2.6b-4bit``) silently
    lost its ``tool_call_parser``/``reasoning_parser`` (#3114). Only a
    profile-less identity — a bare multi-variant repo selected via
    ``pull --bits/--format`` — needs the concrete checkpoint directory so
    the metadata fallback reads a real ``config.json`` instead of the
    config-less repository root.
    """
    from .model_aliases import resolve_profile

    if resolve_profile(config_identity) is not None:
        return config_identity
    from .utils.tokenizer import _resolve_subfolder_checkpoint

    return _resolve_subfolder_checkpoint(config_identity)


def _resolve_v41_serve_max_tokens(requested, profile) -> tuple[int, bool]:
    """Return the explicit value or the V4.1 catalog-qualified default."""
    if requested is not None:
        return requested, True
    profile_default = getattr(profile, "default_max_tokens", None)
    return (profile_default if profile_default is not None else 32768), False


def _validate_v41_product_spec_flags(args, *, owns_runtime: bool) -> None:
    """Reject controls that would falsely imply the fixed K4 lane is optional."""
    if not owns_runtime:
        return
    if getattr(args, "_speculative_config", None) is not None or getattr(
        args, "no_spec_decode", False
    ):
        print(
            "error: the DeepSeek V4.1 product lane always uses its qualified "
            "DSpark K4 runtime; do not pass --speculative-config or "
            "--no-spec-decode.",
            file=sys.stderr,
        )
        _serve_usage_exit()


def _resolve_system_one_backend(model: str, requested: str) -> str:
    if requested != "auto":
        return requested
    model_key = model.lower()
    if model_key in {"clm", "clm-8b", "clm-latest"} or model_key.startswith(
        "contrastive-lm/"
    ):
        return "clm"
    if model_key in {"clef", "clef-flash", "cloudflare/clef", "cloudflare/clef-flash"}:
        return "clef"
    if model_key in {
        "clef-mlx",
        "clef-flash-mlx",
        "nativ-community/clef-mlx-mxfp4",
        "nativ-community/clef-flash-mlx-mxfp4",
    }:
        return "clef-mlx"
    if model_key in {"decider-2b", "nativ-community/decider-2b"}:
        return "decider"
    if model_key in {"openjev", "openjev/openjev-mlx"}:
        return "openjev"
    return "laya"


def system_one_command(args) -> None:
    """Start the dedicated typed-decision API without a generative model."""
    from .server import _resolve_api_key
    from .server_exposure import normalize_bind_host, validate_server_exposure

    args.host = normalize_bind_host(args.host)
    api_key = _resolve_api_key(args.api_key)
    try:
        validate_server_exposure(
            host=args.host,
            api_key=api_key,
            allow_unauthenticated_public=getattr(
                args, "allow_unauthenticated_public", False
            ),
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None

    from rapid_mlx._uvicorn import run_uvicorn
    from rapid_mlx.system_one.backends import (
        ClefBackend,
        ClefMLXBackend,
        CLMBackend,
        DeciderBackend,
        DecisionBackend,
        LayaBackend,
        OpenJevBackend,
    )
    from rapid_mlx.system_one.server import create_app

    backend_name = _resolve_system_one_backend(args.model, args.backend)
    if backend_name == "clm":
        if not args.head:
            raise SystemExit(
                "error: CLM requires --head DIR containing converted "
                "config.json and model.safetensors"
            )
    elif args.head:
        raise SystemExit("error: --head is only valid with --backend clm")
    # Fail before model download or initialization when the listener cannot
    # start. Cheap argument validation above still wins for invalid commands.
    port_explicit = port_explicit_for(args)
    assert port_explicit is not None
    args.port = DEFAULT_SYSTEM_ONE_PORT if args.port is None else args.port
    _port_preflight_or_die(
        args.host,
        args.port,
        model=args.model,
        port_explicit=port_explicit,
    )
    backend: DecisionBackend
    if backend_name == "clm":
        backend = CLMBackend(
            args.encoder,
            args.head,
            model_name=args.model,
            device=args.device,
            cache_entries=args.cache_entries,
            max_tokens=args.max_tokens,
            max_work_tokens=args.max_work_tokens,
        )
    elif backend_name == "clef":
        backend = ClefBackend(args.model, device=args.device)
    elif backend_name == "clef-mlx":
        backend = ClefMLXBackend(args.model, device=args.device)
    elif backend_name == "decider":
        backend = DeciderBackend(args.model, device=args.device)
    elif backend_name == "openjev":
        backend = OpenJevBackend(args.model, device=args.device)
        print(f"Note: {OpenJevBackend.LICENSE_NOTICE}")
    else:
        backend = LayaBackend(
            args.model,
            device=args.device,
            dtype=args.dtype,
            batch_size=args.batch_size,
        )
    app = create_app(
        backend,
        api_key=api_key,
        max_concurrent_requests=args.max_concurrent_requests,
    )
    print(
        f"System One ready: http://{args.host}:{args.port}/v1/systemone "
        f"({backend_name}, {backend.default_model})"
    )
    run_uvicorn(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level.lower(),
        timeout_keep_alive=30,
        port_explicit=port_explicit,
    )


def _cua_only_incompatible_options(args) -> list[str]:
    """Return model/lane options that cannot apply to a CUA-only server."""

    checks = {
        "model": getattr(args, "model", None),
        "served-model-name": getattr(args, "served_model_name", None),
        "embedding-model": getattr(args, "embedding_model", None),
        "rerank-model": getattr(args, "rerank_model", None),
        "enable-audio": getattr(args, "enable_audio", False),
        "mcp-config": getattr(args, "mcp_config", None),
        "video-output-dir": getattr(args, "video_output_dir", None),
        "image-weight-precision": getattr(args, "image_weight_precision", None),
        "mllm": getattr(args, "mllm", False),
        "no-mllm": getattr(args, "no_mllm", False),
        "lazy-load": getattr(args, "lazy_load", False),
        "audio-lane-idle-ttl": getattr(args, "audio_lane_idle_ttl", 0),
        "idle-unload-seconds": getattr(args, "idle_unload_seconds", 0),
        "disk-stream": getattr(args, "disk_stream", False),
        "enable-dflash": getattr(args, "enable_dflash", False),
        "enable-ddtree": getattr(args, "enable_ddtree", False),
        "speculative-config": getattr(args, "speculative_config", None),
        "mtp-sidecar": getattr(args, "mtp_sidecar", None),
    }
    return [f"--{name}" for name, value in checks.items() if value]


def _retrieval_only_incompatible_options(args) -> list[str]:
    """Return primary-model options that cannot apply to a retrieval-only server."""

    explicit = getattr(args, "_serve_explicit_options", None)
    if explicit is not None:
        shared = {
            "--yes",
            "--host",
            "--port",
            "--listen-fd",
            "--log-level",
            "--log-file",
            "--watchdog-ppid",
            "--api-key",
            "--timeout",
            "--max-request-bytes",
            "--cors-origins",
            "--trusted-hosts",
            "--rate-limit",
            "--embedding-model",
            "--embedding-max-inputs",
            "--embedding-max-length",
            "--embedding-overflow-policy",
            "--rerank-model",
            "--rerank-model-family",
            "--rerank-max-documents",
            "--rerank-max-length",
            "--rerank-overflow-policy",
            "--rerank-instruction",
            "--rerank-prompt",
            "--disable-disk-caches",
            "--disable-model-downloads",
        }
        return [flag for flag in explicit if flag not in shared]

    def provided(name: str) -> bool:
        return getattr(args, name, None) is not None

    checks = {
        "served-model-name": provided("served_model_name"),
        "max-tokens": provided("max_tokens"),
        "context-length": provided("context_length"),
        "max-prompt-tokens": provided("max_prompt_tokens"),
        "tool-call-parser": provided("tool_call_parser"),
        "enable-auto-tool-choice": getattr(args, "enable_auto_tool_choice", False),
        "reasoning-parser": provided("reasoning_parser"),
        "enable-audio": getattr(args, "enable_audio", False),
        "mcp-config": provided("mcp_config"),
        "video-output-dir": provided("video_output_dir"),
        "image-weight-precision": provided("image_weight_precision"),
        "mllm": getattr(args, "mllm", False),
        "no-mllm": getattr(args, "no_mllm", False),
        "lazy-load": getattr(args, "lazy_load", False),
        "audio-lane-idle-ttl": getattr(args, "audio_lane_idle_ttl", 0),
        "idle-unload-seconds": getattr(args, "idle_unload_seconds", 0)
        or getattr(args, "_idle_unload_seconds_explicit", False),
        "disk-stream": getattr(args, "disk_stream", False),
        "enable-dflash": getattr(args, "enable_dflash", False),
        "enable-ddtree": getattr(args, "enable_ddtree", False),
        "speculative-config": provided("speculative_config"),
        "mtp-sidecar": provided("mtp_sidecar"),
    }
    return [f"--{name}" for name, value in checks.items() if value]


def _serve_cua_only_mode(args) -> None:
    """Start the authenticated CUA control plane without a model engine."""

    import os
    import sys

    from .server import _resolve_api_key

    configured_api_key = _resolve_api_key(args.api_key)
    if not configured_api_key:
        print(
            "rapid-mlx serve --cua-only requires an API key via --api-key or "
            "RAPID_MLX_API_KEY.",
            file=sys.stderr,
        )
        _serve_usage_exit()

    from .config import get_config
    from .cua.server import app, configure_cua_server
    from .middleware.auth import configure_rate_limiter

    incompatible = _cua_only_incompatible_options(args)
    if incompatible:
        print(
            "rapid-mlx serve --cua-only cannot be combined with "
            + ", ".join(incompatible),
            file=sys.stderr,
        )
        _serve_usage_exit()

    args.port = _resolve_serve_port(
        getattr(args, "host", "127.0.0.1"),
        getattr(args, "port", None),
        model="cua-only",
        port_explicit=port_explicit_for(args),
        listen_fd=getattr(args, "listen_fd", None),
    )
    uvicorn_log_level = args.log_level.lower()
    cfg = get_config()
    cfg.engine = None
    cfg.model_name = None
    cfg.model_alias = None
    cfg.model_path = None
    cfg.enable_audio_lane = False
    cfg.api_key = configured_api_key
    cfg.default_timeout = args.timeout

    max_body = getattr(args, "max_request_bytes", None)
    if max_body is not None:
        cfg.max_request_bytes = max(0, int(max_body))
    else:
        raw_max_body = os.environ.get("RAPID_MLX_MAX_REQUEST_BYTES", "").strip()
        if raw_max_body:
            try:
                cfg.max_request_bytes = max(0, int(raw_max_body))
            except ValueError:
                cfg.max_request_bytes = 8 * 1024 * 1024

    raw_body_timeout = os.environ.get(
        "RAPID_MLX_BODY_RECEIVE_TIMEOUT_SECONDS", ""
    ).strip()
    if raw_body_timeout:
        try:
            cfg.body_receive_timeout_seconds = max(0.0, float(raw_body_timeout))
        except ValueError:
            cfg.body_receive_timeout_seconds = 15.0

    cors_origins = configure_cua_server(
        cors_origins=args.cors_origins,
        trusted_hosts=getattr(args, "trusted_hosts", None),
    )
    if args.rate_limit > 0:
        configure_rate_limiter(args.rate_limit, enabled=True)

    cfg.bind_host = None
    cfg.bind_port = None
    cfg.bind_listen_fd = None
    cfg.cua_permission_requests_enabled = False
    listen_fd = getattr(args, "listen_fd", None)
    if listen_fd is None:
        cfg.bind_host = "localhost" if args.host == "0.0.0.0" else args.host
        cfg.bind_port = args.port
        try:
            cfg.cua_permission_requests_enabled = (
                args.host == "localhost" or ipaddress.ip_address(args.host).is_loopback
            )
        except ValueError:
            cfg.cua_permission_requests_enabled = False
    else:
        cfg.bind_listen_fd = listen_fd

    from . import update_refresh
    from ._version_check import print_staleness_warning_if_any

    announced = print_staleness_warning_if_any(allow_non_tty=True)
    update_refresh.start(announced=announced)

    print()
    print("  🐆 Rapid-MLX CUA server")
    print("  Model-free control plane; no model will be resolved or downloaded.")
    features = ["cua-only", "auth: on"]
    if args.rate_limit > 0:
        features.append(f"rate-limit: {args.rate_limit}/min")
    if cors_origins:
        features.append(f"cors: {', '.join(cors_origins)}")
    print(f"  Features: {', '.join(features)}")
    if listen_fd is None:
        print(f"  Starting server on http://{cfg.bind_host}:{args.port}")
    else:
        print(f"  Starting server on inherited fd {listen_fd}")
    sys.stdout.flush()

    _run_uvicorn(
        app,
        args,
        uvicorn_log_level,
        on_server_accepting=lambda: None,
        # Permission prompting relies on request.client being the TCP peer.
        # The helper has no proxy use case; never let X-Forwarded-For rewrite it.
        proxy_headers=False,
    )
    _hard_exit_after_serve()


def _validate_local_search_exposure_or_exit(args) -> None:
    from .local_search_runtime import validate_exposure
    from .server_exposure import _resolve_api_key

    try:
        validate_exposure(
            enabled=getattr(args, "enable_local_search", False),
            host=getattr(args, "host", "127.0.0.1"),
            api_key=_resolve_api_key(getattr(args, "api_key", None)),
            inherited_listener=getattr(args, "listen_fd", None) is not None,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        _serve_usage_exit(cause=exc)


@dataclass(frozen=True)
class DedicatedRuntimeLaunch:
    lane: str
    load: Callable[[], "SerialRuntimeHandle"] | None
    refusal: str | None


def _dflash_load_kwargs(args):
    from .model_aliases import resolve_profile

    alias = getattr(args, "_original_alias", None) or args.model
    profile = getattr(args, "_dflash_profile", None) or resolve_profile(alias)
    drafter = getattr(
        args, "_dflash_drafter_repo", None
    ) or _resolve_dflash_drafter_repo(args, profile)
    tensorfold = getattr(args, "dflash_backend", None) == "tensorfold"
    target_rev, draft_rev = (
        (None, None) if tensorfold else _resolve_dflash_revisions(profile, drafter)
    )
    return dict(
        main_model_repo=args.model if tensorfold or not profile else profile.hf_path,
        main_model_revision=target_rev,
        drafter_repo=drafter,
        drafter_revision=draft_rev,
        experimental_opt_in=getattr(args, "_dflash_experimental", False),
        experimental_warning_shown=getattr(args, "_dflash_warning_shown", False),
        expected_algorithm=_resolve_dflash_expected_algorithm(profile, drafter),
    )


def prepare_dedicated_runtime(args) -> DedicatedRuntimeLaunch:
    lane = serve_runtime_lane(args)
    if lane == "engine":
        raise ValueError("engine is not a dedicated runtime")
    if lane == "ddtree":
        return DedicatedRuntimeLaunch(
            lane,
            None,
            "serve runs DDTree as a non-streaming runtime, so time to first token cannot be measured; re-run with --baseline or --no-spec-decode.",
        )
    alias = getattr(args, "_original_alias", None) or args.model
    if lane.startswith("tensorfold_"):
        from .speculative.tensorfold_concurrency import request_lanes
        from .speculative.tensorfold_families import (
            profile_for,
            tensorfold_family_server_kwargs,
        )
        from .speculative.tensorfold_glm53 import tensorfold_glm53_server_kwargs

        family = profile_for(alias)
        profile_id = (
            family.profile_id
            if family
            else "glm5.3-flash-tensorfold"
            if lane == "tensorfold_mtp"
            else "qwen3.8-27b-tensorfold"
        )
        try:
            lanes = request_lanes(profile_id, getattr(args, "tensorfold_lanes", None))
        except ValueError as exc:
            from .community_bench.acceleration import AccelerationConfigError

            raise AccelerationConfigError(str(exc)) from exc
        _preflight_tensorfold_qwen27_or_exit(args)
        _download_tensorfold_artifacts(args)
        _check_disk_space(args.model, force=getattr(args, "force_disk_check", False))
        _check_memory_capacity(args.model, alias=alias)
        options = (
            tensorfold_family_server_kwargs(family)
            if family
            else tensorfold_glm53_server_kwargs()
            if lane == "tensorfold_mtp"
            else {}
        )
        draft_path = (
            getattr(args, "_dflash_drafter_repo", "")
            if lane == "tensorfold_dflash"
            else getattr(args, "_tensorfold_head_path", "")
        )

        def load():
            from .speculative.serial_benchmark import (
                tensorfold_live_max_draft,
                tensorfold_runtime_handle,
            )
            from .speculative.tensorfold_qwen27_server import load_tensorfold_backend

            backend, provider = load_tensorfold_backend(
                main_model_repo=args.model,
                drafter_repo=draft_path,
                served_model_name=getattr(args, "served_model_name", None) or alias,
                default_max_tokens=getattr(args, "max_tokens", None) or 2048,
                enable_prefix_cache=False,
                tensorfold_lanes=lanes,
                **options,
            )
            try:
                k = tensorfold_live_max_draft(backend)
            except RuntimeError as exc:
                from .community_bench.acceleration import AccelerationConfigError

                backend.close()
                raise AccelerationConfigError(str(exc)) from exc
            return tensorfold_runtime_handle(
                backend,
                provider,
                lane=lane,
                method=options.get("method", "dflash"),
                algorithm=options.get("algorithm", "dflash2"),
                draft_repo=options.get("paired_repository") if draft_path else None,
                draft_revision=options.get("paired_revision"),
                draft_path=draft_path,
                target_path=args.model,
                max_draft_tokens=k,
                lanes=lanes,
            )

        return DedicatedRuntimeLaunch(lane, load, None)
    if lane == "dflash":
        _resolve_dflash_launch_or_exit(args)
        _check_disk_space(args.model, force=getattr(args, "force_disk_check", False))
        _check_memory_capacity(args.model, alias=alias)
        kwargs = _dflash_load_kwargs(args)

        def load():
            from .speculative.dflash.server import load_dflash_runtime
            from .speculative.serial_benchmark import (
                cached_snapshot_path,
                dflash_runtime_handle,
            )

            model, processor, runtime = load_dflash_runtime(**kwargs)
            return dflash_runtime_handle(
                model,
                processor,
                runtime,
                drafter_repo=kwargs["drafter_repo"],
                drafter_revision=kwargs["drafter_revision"],
                target_path=cached_snapshot_path(
                    kwargs["main_model_repo"], kwargs["main_model_revision"]
                ),
            )
    elif lane == "native_mtp":
        pair = _prepare_native_mtp_checks(args)
        prefill = _native_mtp_prefill(args, alias)

        def load():
            from .speculative.native_mtp.server import load_native_mtp_runtime
            from .speculative.serial_benchmark import (
                cached_snapshot_path,
                native_mtp_runtime_handle,
            )

            model, processor, runtime, generation = load_native_mtp_runtime(
                pair, prefill_step_size=prefill
            )
            return native_mtp_runtime_handle(
                model,
                processor,
                runtime,
                generation,
                pair=pair,
                target_path=cached_snapshot_path(
                    pair.target_repo, pair.target_revision
                ),
            )
    else:
        pair = args._companion_dspark_pair
        artifacts = _download_companion_dspark_artifacts(args, pair)
        _check_memory_capacity(args.model, alias=alias)

        def load():
            from .spec_decode.dspark.server import load_companion_dspark_runtime
            from .speculative.serial_benchmark import companion_dspark_runtime_handle

            model, processor, runtime, generation = load_companion_dspark_runtime(
                pair, artifacts
            )
            return companion_dspark_runtime_handle(
                model, processor, runtime, generation, pair=pair, artifacts=artifacts
            )

    return DedicatedRuntimeLaunch(lane, load, None)


def serve_runtime_lane(args) -> str:
    if getattr(args, "_companion_dspark_pair", None) is not None:
        return "companion_dspark"
    if getattr(args, "mtp_backend", None) == "native":
        return "native_mtp"
    if getattr(args, "mtp_backend", None) == "tensorfold":
        return "tensorfold_mtp"
    if getattr(args, "enable_dflash", False):
        return (
            "tensorfold_dflash"
            if getattr(args, "dflash_backend", None) == "tensorfold"
            else "dflash"
        )
    if getattr(args, "enable_ddtree", False):
        return "ddtree"
    return "engine"


def resolve_serve_pflash_config(args, *, resolve_auto_config):
    from .api.utils import resolve_serving_lane
    from .pflash import resolve_pflash_config, validate_model_support

    _requested_spec_decode = getattr(args, "spec_decode", "none") or "none"
    if _requested_spec_decode == "none" and getattr(args, "force_spec_decode", False):
        _requested_spec_decode = "auto"
    _serve_is_mllm, _ = resolve_serving_lane(
        args.model,
        force_mllm=getattr(args, "mllm", False),
        force_text=getattr(args, "no_mllm", False),
        requested_spec_decode=_requested_spec_decode,
    )
    # Resolve BOTH PFlash defaults (mode + per-alias keep_ratio, e.g.
    # bonsai-27b-2bit explicit opt-in → 0.50) and build the config in one shared
    # helper; an explicit --pflash / --pflash-keep-ratio still wins inside.
    try:
        pflash_detection = {}
        if args.pflash is None or args.pflash_keep_ratio is None:
            pflash_detection["_detected_config"] = resolve_auto_config(non_fatal=False)
        pflash_config = resolve_pflash_config(
            args,
            model_name=args.model,
            is_multimodal=_serve_is_mllm,
            **pflash_detection,
        )
        validate_model_support(
            pflash_config,
            model_name=args.model,
            is_mllm=_serve_is_mllm,
        )
    except ValueError as e:
        print(f"Error: {e}")
        _serve_usage_exit(1)

    return pflash_config, _serve_is_mllm


def resolve_serve_kv_cache(
    args,
    *,
    auto_config,
    auto_config_resolved,
    resolve_auto_config,
    generative_media_lane=False,
):
    turboquant_detection = {}
    if auto_config_resolved:
        turboquant_detection["_detected_config"] = auto_config
    elif getattr(args, "kv_cache_turboquant", None) is None and not getattr(
        args, "kv_cache_quantization", False
    ):
        turboquant_detection["_detected_config"] = resolve_auto_config(non_fatal=False)
    _continuous_cache_conflict = continuous_mtp_cache_conflict(args)
    if _continuous_cache_conflict is not None:
        print(f"\n  Error: {_continuous_cache_conflict}\n")
        _serve_usage_exit()

    # The alias's TurboQuant tier is an automatic serving default, not an
    # operator request. Continuous MTP's stricter cache capability takes
    # precedence; an explicit incompatible mode was rejected above.
    args.kv_cache_turboquant = _resolve_turboquant_with_mtp_policy(
        args, model_name=args.model, **turboquant_detection
    )

    # Reject conflicting KV-cache flag combinations before anything else in
    # this block reads them. Extracted so the rejection can be tested without
    # spawning ``serve`` — see ``kv_cache_flag_conflict``.
    _kv_conflict = kv_cache_flag_conflict(args)
    if _kv_conflict is not None:
        print(f"\n  Error: {_kv_conflict}\n")
        _serve_usage_exit(1)

    # R15 #300: resolve --kv-cache-dtype + --reasoning + safelist BEFORE
    # the legacy --kv-cache-quantization flag wins. When --kv-cache-
    # turboquant is on, leave the kv-cache-dtype path alone — TurboQuant
    # owns the V cache and would conflict with QuantizedKVCache. When
    # the legacy --kv-cache-quantization flag is passed, honor it
    # verbatim for backwards compatibility; the new dtype flag only
    # takes effect on operators who haven't pinned the legacy bool.
    # Operator-explicit quantization (either CLI shape), computed BEFORE
    # the branch below mutates ``args.kv_cache_quantization`` (#78).
    _kv_quant_explicit = bool(args.kv_cache_quantization) or (
        args.kv_cache_dtype != "bf16"
    )
    # The typed rejection must be importable at the point the
    # scheduler/MLLM-lane backstop raises it during load_model, regardless
    # of which KV branch ran above (#78). Imported into this function scope
    # so the ``except`` clause below always resolves the name.

    kv_cache_decision = None
    if not args.kv_cache_turboquant and not args.kv_cache_quantization:
        from .kv_cache_dtype import (
            KVCacheQuantizationUnsupportedError,
            dtype_to_quantization_bits,
            log_kv_cache_decision,
            resolve_kv_cache_dtype,
        )

        hf_cfg, alias_meta = _gather_kv_cache_dtype_inputs(args.model)
        _continuous_mtp = getattr(args, "mtp_continuous_batching", False) or getattr(
            args, "mtp_unquantized_cache", False
        )
        try:
            kv_cache_decision = resolve_kv_cache_dtype(
                args.kv_cache_dtype,
                # BF16 is at least as quality-preserving as the reasoning
                # profile's int8 cache. Continuous MTP requires the unquantized
                # transactional cache, so the method-specific capability wins.
                reasoning=args.reasoning and not _continuous_mtp,
                explicit=_kv_quant_explicit,
                model_name=args.model,
                hf_path=(alias_meta or {}).get("hf_path"),
                hf_config=hf_cfg,
                alias_metadata=alias_meta,
            )
        except KVCacheQuantizationUnsupportedError as e:
            print(f"\n  Error: {e}\n")
            _serve_usage_exit()
        if _continuous_mtp and args.reasoning:
            logging.getLogger(__name__).info(
                "MTP cache policy: keeping BF16 KV cache; the reasoning "
                "profile's int8 memory optimization is not applied to the "
                "artifact's qualified MTP cache contract."
            )
        if not generative_media_lane:
            log_kv_cache_decision(kv_cache_decision, model_name=args.model)
        quant, bits = dtype_to_quantization_bits(kv_cache_decision.dtype)
        # Mutate args so the existing SchedulerConfig wiring picks up
        # the resolved values without a second code path.
        args.kv_cache_quantization = quant
        args.kv_cache_quantization_bits = bits
        # Stash on the shared ServerConfig so /metrics surfaces the
        # effective dtype during the pre-engine load window — operator
        # uptime dashboards scrape within ms of process start.
        try:
            from rapid_mlx.config import get_config as _get_config

            _get_config().kv_cache_dtype = kv_cache_decision.dtype
        except Exception:
            # ServerConfig is best-effort observability; never block
            # serve start on a metrics-only side effect.
            pass
    elif args.kv_cache_quantization:
        # Legacy flag took precedence — synthesize a decision so
        # observability still has a single source of truth.
        from .kv_cache_dtype import (
            REASONING_KV_CACHE_DTYPE,
            KVCacheDtypeDecision,
            KVCacheQuantizationUnsupportedError,
            resolve_kv_cache_dtype,
        )

        # The two rejections that used to live here (``--reasoning`` +
        # bits=4, and an out-of-range bits value) moved into
        # ``kv_cache_flag_conflict`` and already fired above, so anything
        # reaching this point has a legal bits value.
        legacy_dtype = "int4" if args.kv_cache_quantization_bits == 4 else "int8"
        # The legacy flag is equally operator-explicit, so it goes through
        # the same resolver gate as --kv-cache-dtype (#78).
        _legacy_hf_cfg, _legacy_alias_meta = _gather_kv_cache_dtype_inputs(args.model)
        try:
            resolve_kv_cache_dtype(
                legacy_dtype,
                explicit=True,
                model_name=args.model,
                hf_path=(_legacy_alias_meta or {}).get("hf_path"),
                hf_config=_legacy_hf_cfg,
                alias_metadata=_legacy_alias_meta,
            )
        except KVCacheQuantizationUnsupportedError as e:
            print(f"\n  Error: {e}\n")
            _serve_usage_exit()
        # When --reasoning is set alongside the (compatible) bits=8
        # legacy flag, the operator-facing reason should still
        # advertise the reasoning profile so the startup banner is
        # consistent across the two CLI shapes.
        if args.reasoning:
            assert legacy_dtype == REASONING_KV_CACHE_DTYPE  # by the guard above
            reason = (
                f"legacy --kv-cache-quantization flag + --reasoning — "
                f"resolved to {REASONING_KV_CACHE_DTYPE} (reasoning profile "
                f"pin matches legacy bits=8)"
            )
        else:
            reason = (
                f"legacy --kv-cache-quantization flag (bits="
                f"{args.kv_cache_quantization_bits}) — equivalent to "
                f"--kv-cache-dtype {legacy_dtype}"
            )
        kv_cache_decision = KVCacheDtypeDecision(
            dtype=legacy_dtype,
            reason=reason,
            downgraded=False,
            requested=legacy_dtype,
        )
        try:
            from rapid_mlx.config import get_config as _get_config  # pragma: no cover

            _get_config().kv_cache_dtype = legacy_dtype
        except Exception:
            pass

    return kv_cache_decision, _kv_quant_explicit


def resolve_serve_mtp_model_type(args) -> str | None:
    _cli_mtp_model_type: str | None = None
    if getattr(args, "spec_decode", "none") == "mtp":
        try:
            _hf_cfg_for_mtype, _ = _gather_kv_cache_dtype_inputs(args.model)
            if isinstance(_hf_cfg_for_mtype, dict):
                _mt = _hf_cfg_for_mtype.get("model_type")
                if isinstance(_mt, str):
                    _cli_mtp_model_type = _mt
        except Exception:  # pragma: no cover — best-effort
            _cli_mtp_model_type = None

    return _cli_mtp_model_type


def serve_acceleration_scheduler_kwargs(
    args,
    *,
    prefill_step_size,
    kv_cache_dtype,
    kv_quant_explicit,
    pflash_config,
    mtp_model_type,
) -> dict:
    from .turboquant import turboquant_scheduler_kwargs

    return {
        "prefill_step_size": prefill_step_size,
        "enable_mtp": getattr(args, "enable_mtp", False),
        "mtp_num_draft_tokens": getattr(args, "mtp_num_draft_tokens", 1),
        "mtp_optimistic": getattr(args, "mtp_optimistic", False),
        "spec_decode": getattr(args, "spec_decode", "none"),
        "dspark_num_speculative_tokens": getattr(
            args, "dspark_num_speculative_tokens", 5
        ),
        "dflash_drafter_path": getattr(args, "dflash_drafter_path", "") or "",
        "mtp_sidecar": getattr(args, "mtp_sidecar", None),
        "mtp_model_type": mtp_model_type,
        "mtp_max_k": getattr(args, "mtp_max_k", 3),
        "mtp_disable_auto_k": getattr(args, "mtp_disable_auto_k", False),
        "mtp_continuous_batching": getattr(args, "mtp_continuous_batching", False),
        "mtp_allow_dynamic_membership": getattr(
            args, "mtp_allow_dynamic_membership", False
        ),
        "enable_suffix_decoding": args.suffix_decoding,
        "suffix_max_draft": args.suffix_max_draft,
        "suffix_max_suffix_len": args.suffix_max_suffix_len,
        "suffix_min_confidence": args.suffix_min_confidence,
        "suffix_min_draft_len": args.suffix_min_draft_len,
        "kv_cache_dtype": kv_cache_dtype,
        "kv_cache_quantization": args.kv_cache_quantization,
        "kv_cache_quantization_bits": args.kv_cache_quantization_bits,
        "kv_cache_quantization_group_size": args.kv_cache_quantization_group_size,
        "kv_cache_min_quantize_tokens": args.kv_cache_min_quantize_tokens,
        "kv_cache_dtype_explicit": kv_quant_explicit,
        **turboquant_scheduler_kwargs(args),
        "pflash_config": pflash_config,
    }


@dataclass(frozen=True)
class ServeAccelerationPlan:
    lane: str
    scheduler_kwargs: dict
    is_mllm: bool
    prefill_step_size: int | None
    kv_cache_decision: object | None


def serve_acceleration_preflights(args) -> None:
    _normalize_speculative_config_or_exit(args)
    _require_tensorfold_family_lane_or_exit(args)
    _reject_tensorfold_lanes_off_lane_or_exit(args)
    _preflight_native_mtp_or_exit(args)
    _preflight_companion_dspark_or_exit(args)
    if getattr(args, "enable_ddtree", False):
        _preflight_ddtree_or_exit(args)

    if getattr(args, "enable_dflash", False):
        _preflight_dflash_mutexes_or_exit(args)

    # DFlash depends on the optional ``mlx-vlm`` bridge that ships in
    # the ``[dflash]`` extra. Pre-0.9.3 the missing-runtime error only
    # surfaced ~50 lines into serve_command, AFTER:
    #   - alias profile resolved (logged twice via pflash)
    #   - tool/reasoning parsers auto-configured
    #   - CORS allow-origin warning printed
    # so the operator saw five INFO lines and a banner before the
    # actionable optional-extra install instructions,
    # matching Diego's earlier ``[embeddings]`` regression shape exactly.
    # Hoist the cheap ``have_runtime()`` probe to the same boot-guard tier
    # as the other extras so the error lands FIRST. ``importlib.util.
    # find_spec("mlx_vlm")`` doesn't trigger a load — safe to run on the
    # hot CLI path.
    _spec_config = getattr(args, "_speculative_config", None)
    _wants_tensorfold = (
        _spec_config is not None and _spec_config.backend == "tensorfold"
    )
    if _spec_config is not None and _spec_config.backend == "tensorfold":
        from .speculative.tensorfold_families import profile_for as _tf_family_for

        if _spec_config.method == "mtp" or _tf_family_for(
            getattr(args, "_original_alias", None) or getattr(args, "model", None)
        ):
            _preflight_tensorfold_qwen27_or_exit(args)
        else:
            _preflight_tensorfold_qwen27_or_exit()
    _wants_dflash = getattr(args, "enable_dflash", False) and not _wants_tensorfold
    if _wants_dflash:
        from .speculative.dflash.eligibility import have_runtime

        if not have_runtime():
            print(
                "\n  Error: DFlash speculative decoding "
                '(--speculative-config \'{"method":"dflash"}\') requires '
                "mlx-vlm 0.5.0+ for the DFlash drafter hooks.\n"
                f"\n  {optional_extra_install_hint('dflash')}\n"
            )
            from .runtime.optional_runtime import MissingServingExtraError

            raise SystemExit(1) from MissingServingExtraError()


def resolve_serve_acceleration(args) -> ServeAccelerationPlan:
    serve_acceleration_preflights(args)
    lane = serve_runtime_lane(args)
    if lane != "engine":
        return ServeAccelerationPlan(lane, {}, False, None, None)

    auto_config = None
    auto_config_resolved = False

    def resolve_auto_config(*, non_fatal: bool):
        nonlocal auto_config, auto_config_resolved
        if auto_config_resolved:
            return auto_config
        try:
            from .model_auto_config import detect_model_config
        except ImportError:
            auto_config_resolved = True
            return None
        try:
            identity = getattr(args, "_original_alias", None) or args.model
            auto_config = detect_model_config(_auto_config_lookup_key(identity))
        except Exception as e:
            if not non_fatal:
                raise
            logging.getLogger(__name__).debug(f"Auto-detection failed (non-fatal): {e}")
            return None
        auto_config_resolved = True
        return auto_config

    pflash_config, is_mllm = resolve_serve_pflash_config(
        args, resolve_auto_config=resolve_auto_config
    )
    decision, explicit = resolve_serve_kv_cache(
        args,
        auto_config=auto_config,
        auto_config_resolved=auto_config_resolved,
        resolve_auto_config=resolve_auto_config,
    )
    prefill = _resolve_prefill_step_size(
        model_name=getattr(args, "_original_alias", None) or args.model,
        configured=args.prefill_step_size,
        user_set_explicit=bool(getattr(args, "_prefill_step_size_explicit", False)),
    )
    from .runtime.config_adapter import RuntimeLaunchValues

    effective = _resolve_cli_effective_runtime_config(
        args=args,
        prefill_step_size=prefill,
        prefill_user_set_explicit=bool(
            getattr(args, "_prefill_step_size_explicit", False)
        ),
        enable_prefix_cache=args.enable_prefix_cache and not args.disable_prefix_cache,
        kv_cache_decision=decision,
        kv_quant_explicit=explicit,
    )
    values = RuntimeLaunchValues.from_effective(effective)
    mtp_type = resolve_serve_mtp_model_type(args)
    kwargs = serve_acceleration_scheduler_kwargs(
        args,
        prefill_step_size=values.prefill_step_size,
        kv_cache_dtype=values.kv_cache_dtype,
        kv_quant_explicit=explicit,
        pflash_config=pflash_config,
        mtp_model_type=mtp_type,
    )
    return ServeAccelerationPlan(lane, kwargs, is_mllm, prefill, decision)


def _print_text_lane_runtime_summary(args, enable_prefix_cache, generative_media_lane):
    if generative_media_lane:
        return
    print(f"Stream interval: {args.stream_interval} tokens")
    if args.use_paged_cache:
        # Echo the REQUEST, not an active cache: lane and layout capability
        # are validated at engine startup and fail closed (#2955), so this
        # line must not read as a running paged cache.
        print(
            f"Paged cache requested: block_size={args.paged_cache_block_size}, "
            f"max_blocks={args.max_cache_blocks} (validated at engine startup)"
        )
    elif enable_prefix_cache and not args.no_memory_aware_cache:
        cache_info = (
            f"{args.cache_memory_mb}MB"
            if args.cache_memory_mb
            else f"{_cache_memory_percent(args) * 100:.0f}% of RAM"
        )
        index_choice = getattr(args, "prefix_cache_index", "radix")
        print(f"Memory-aware cache: {cache_info} (index={index_choice})")
        if args.kv_cache_turboquant:
            mode = args.kv_cache_turboquant
            if mode == "k8v4":
                print(
                    f"TurboQuant K8V4: K=8-bit Walsh-Hadamard, V=4-bit Lloyd-Max, "
                    f"group_size={args.kv_cache_turboquant_group_size}"
                )
            else:
                bits_str = (
                    str(args.kv_cache_turboquant_bits)
                    if args.kv_cache_turboquant_bits
                    else "auto"
                )
                print(
                    f"TurboQuant V-cache ({mode}): {bits_str}-bit, "
                    f"group_size={args.kv_cache_turboquant_group_size} (K stays FP16)"
                )
        elif args.kv_cache_quantization:
            print(
                f"KV cache quantization: {args.kv_cache_quantization_bits}-bit, "
                f"group_size={args.kv_cache_quantization_group_size}"
            )
    elif enable_prefix_cache:
        print(f"Prefix cache: max_entries={args.prefix_cache_size}")


def serve_command(args):
    """Start the OpenAI-compatible server."""
    import logging
    import os
    import sys

    from rapid_mlx import disk_caches, log_file
    from rapid_mlx.runtime import optional_runtime

    from .models.deepseek_v41_native.lanes import serve_lanes

    raw_loop = getattr(args, "loop", None)
    allow_bundled_loop = raw_loop is None
    loop_passes = 1 if raw_loop is None else raw_loop
    loop_adapter = getattr(args, "loop_adapter", None)
    loop_adaptive = getattr(args, "loop_adaptive", None)
    if (
        loop_passes < 1
        or (loop_passes == 1 and loop_adapter is not None)
        or (raw_loop == 1 and loop_adaptive is not None)
    ):
        print(
            "error: --loop requires N >= 1 and --loop-adapter/--loop-adaptive require N > 1",
            file=sys.stderr,
        )
        _serve_usage_exit()
    if (
        loop_passes > 1
        and loop_adapter is None
        and loop_passes not in _DEFAULT_LOOP_ADAPTER_PASSES
    ):
        supported = ", ".join(f"--loop {n}" for n in _DEFAULT_LOOP_ADAPTER_PASSES)
        print(
            f"error: --loop {loop_passes} has no published loop adapter; "
            f"use {supported}, or pass your own with --loop-adapter",
            file=sys.stderr,
        )
        _serve_usage_exit()
    if loop_passes > 1:
        from .api.utils import _prefetch_config_for_degrade_probe
        from .model_aliases import resolve_model, resolve_revision
        from .model_metadata import read_model_metadata

        model_ref = args.model
        alias = getattr(args, "_original_alias", None)
        if model_ref:
            model_ref = (
                alias
                if alias and not os.path.isdir(model_ref) and resolve_revision(alias)
                else resolve_model(model_ref)
            )
            _prefetch_config_for_degrade_probe(model_ref)
        metadata = read_model_metadata(model_ref) if model_ref else None
        from .models.qwen4_loop import LOOP_MODEL_TYPES

        if (
            metadata is None
            or (metadata.config or {}).get("model_type") not in LOOP_MODEL_TYPES
        ):
            print(
                "error: --loop requires a model with model_type qwen4_exp",
                file=sys.stderr,
            )
            _serve_usage_exit()
        if getattr(args, "mllm", False) or getattr(args, "force_spec_decode", False):
            print(
                "error: --loop requires text-only serving without speculative decoding",
                file=sys.stderr,
            )
            _serve_usage_exit()
        args.no_mllm = args.no_spec_decode = args.disable_prefix_cache = True
        args.use_paged_cache = False
        args.pflash = "off"

    try:
        args.dsv41_lanes = serve_lanes(
            getattr(args, "dsv41_lanes", 1), getattr(args, "model", None)
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        _serve_usage_exit(cause=exc)

    from .lora_adapter import prepare_adapter_cli

    try:
        prepare_adapter_cli(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        _serve_usage_exit(cause=exc)

    args.log_level = _resolve_serve_log_level(getattr(args, "log_level", None))
    try:
        log_target, log_source = log_file.resolve_validated(
            getattr(args, "log_file", None)
        )
        if log_target is not None and log_source is not None:
            log_file.apply(log_target, log_source)
    except log_file.LogFileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        _serve_usage_exit(cause=exc)
    from rapid_mlx.local_models import flush_serve_startup_notes

    flush_serve_startup_notes(args)
    disk_caches.configure(
        getattr(args, "disable_disk_caches", False) or loop_passes > 1
    )
    from .server import _resolve_api_key
    from .server_exposure import normalize_bind_host, validate_server_exposure

    args.host = normalize_bind_host(getattr(args, "host", "127.0.0.1"))
    _validate_local_search_exposure_or_exit(args)
    try:
        validate_server_exposure(
            host=getattr(args, "host", "127.0.0.1"),
            api_key=_resolve_api_key(getattr(args, "api_key", None)),
            allow_unauthenticated_public=getattr(
                args, "allow_unauthenticated_public", False
            ),
            listen_fd=getattr(args, "listen_fd", None),
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        _serve_usage_exit(cause=exc)

    from .local_search_runtime import configure as configure_local_search

    configure_local_search(
        getattr(args, "enable_local_search", False),
        getattr(args, "local_search_dir", None),
    )

    optional_runtime.set_assume_yes(getattr(args, "yes", False))

    if getattr(args, "cua_only", False):
        from ._parent_watchdog import install_parent_watchdog, resolve_expected_ppid

        install_parent_watchdog(
            resolve_expected_ppid(getattr(args, "watchdog_ppid", None))
        )
        _serve_cua_only_mode(args)
        return

    retrieval_only = not getattr(args, "model", None) and bool(
        getattr(args, "embedding_model", None) or getattr(args, "rerank_model", None)
    )
    if retrieval_only:
        incompatible = _retrieval_only_incompatible_options(args)
        if incompatible:
            print(
                "rapid-mlx serve without a model (retrieval-only) cannot be "
                "combined with " + ", ".join(incompatible),
                file=sys.stderr,
            )
            _serve_usage_exit()

    _validate_primary_lifecycle_args(args)
    from . import server as audio_lifecycle_server

    audio_lifecycle_server._audio_lane_idle_ttl = getattr(
        args, "audio_lane_idle_ttl", 0.0
    )

    if bounds_error := _vision_pixel_bounds_error(
        getattr(args, "vision_min_pixels", 0),
        getattr(args, "vision_max_pixels", 0),
    ):
        print(f"error: {bounds_error}", file=sys.stderr)
        _serve_usage_exit()

    if os.environ.get("RAPID_PYSAMPLE"):
        from ._pysample import install as _pysample_install

        _pysample_install()

    # Validate the opt-in artifact store before dependency probes or a large
    # video-model download. The route owns path resolution and writeability so
    # the unified and standalone server entrypoints cannot drift.
    from .routes.video import configure_video_jobs

    try:
        configure_video_jobs(getattr(args, "video_output_dir", None))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: cannot configure video output directory: {exc}", file=sys.stderr)
        _serve_usage_exit(cause=exc)

    # Parent-PID watchdog (rapid-desktop issue #449): if the supervisor
    # passed its own PID via ``--watchdog-ppid`` or
    # ``$RAPID_MLX_WATCHDOG_PPID``, spawn a daemon thread that polls
    # ``os.getppid()`` every 2 s. When the parent dies (re-parented to
    # launchd / init), the watchdog sends SIGTERM to ourselves so the
    # FastAPI lifespan can flush + release the model — falling back to
    # SIGKILL after a 5 s grace. Installed at the top of serve_command
    # so it covers BOTH the text-LM path and the audio-mode fork below,
    # AND so it arms before the (potentially multi-minute) model
    # download — an operator who kills the desktop mid-download still
    # gets a clean reap on the sidecar. No-op when no supervisor PID
    # was passed (default).
    from ._parent_watchdog import install_parent_watchdog, resolve_expected_ppid

    install_parent_watchdog(resolve_expected_ppid(getattr(args, "watchdog_ppid", None)))

    if retrieval_only:
        _reject_tensorfold_lanes_off_lane_or_exit(args)
        served = " ".join(
            f"--{flag} {value}"
            for flag, value in (
                ("embedding-model", getattr(args, "embedding_model", None)),
                ("rerank-model", getattr(args, "rerank_model", None)),
            )
            if value
        )
        args.port = _resolve_serve_port(
            getattr(args, "host", "127.0.0.1"),
            getattr(args, "port", None),
            model=served,
            port_explicit=port_explicit_for(args),
            listen_fd=getattr(args, "listen_fd", None),
        )
        _serve_retrieval_only_mode(args)
        return

    _arg_max_tokens = getattr(args, "max_tokens", None)
    _max_tokens_is_explicit = _arg_max_tokens is not None
    effective_max_tokens = _arg_max_tokens if _arg_max_tokens is not None else 32768

    # Video aliases use a dedicated MLX-native runtime. Check the optional
    # package and ffmpeg before version prompts or a 22+ GB model download.
    from .model_aliases import resolve_profile as _resolve_serve_profile

    _serve_profile = _resolve_serve_profile(
        getattr(args, "_original_alias", None) or getattr(args, "model", "")
    )
    _generative_media_lane = _serve_profile is not None and _serve_profile.modality in (
        "image-gen",
        "video-gen",
    )
    if _serve_profile is not None and (
        _serve_profile.modality == "image-gen"
        or getattr(_serve_profile, "enforce_min_memory", False)
    ):
        _check_alias_min_memory(
            getattr(args, "_original_alias", None) or getattr(args, "model", "")
        )
    _is_wan_video = False
    _reject_embedding_alias_serve(
        _serve_profile, getattr(args, "_original_alias", None) or args.model
    )
    from ._download_gate import IMAGE_MODEL_DATA_FILES

    _owns_pinned_image_download = bool(
        _serve_profile is not None and _serve_profile.hf_path in IMAGE_MODEL_DATA_FILES
    )
    from .models.deepseek_v41_native.artifacts import (
        REAP,
        is_product_target,
        local_product_path,
        product_artifact,
        require_pins,
        resolve_product_paths,
    )
    from .models.deepseek_v41_native.artifacts_1214 import is_flash_1214

    _v41_artifact = product_artifact(args.model)
    _v41_flash_1214 = is_flash_1214(args.model)
    # The qualification override only applies to the co-located product lane;
    # it must never affect any other model, including the original V4.1 lane.
    _v41_local = (
        local_product_path(_v41_artifact)
        if _v41_artifact is not None and _v41_artifact.draft_subfolder
        else None
    )
    _owns_v41_product_download = _v41_flash_1214 or is_product_target(args.model)
    if _v41_artifact is not None and _v41_local is None:
        require_pins(_v41_artifact)
    if _owns_v41_product_download:
        # This qualified lane intentionally carries a lower output cap than
        # the generic server. Keep the override local to this model so the PR
        # does not change defaults for unrelated aliases.
        effective_max_tokens, _max_tokens_is_explicit = _resolve_v41_serve_max_tokens(
            _arg_max_tokens, _serve_profile
        )
    if _owns_v41_product_download and not 1 <= effective_max_tokens <= 4096:
        print(
            "error: the experimental DeepSeek V4.1 DSpark K4 server "
            "currently supports 1 <= --max-tokens <= 4096.",
            file=sys.stderr,
        )
        _serve_usage_exit()
    if _serve_profile is not None and _serve_profile.modality == "video-gen":
        from .runtime.video_lane import require_video_runtime_or_exit
        from .video.wan import is_wan_model

        # Used by the generic model-prefetch guard later in this function;
        # Wan owns its own revision-pinned download path.
        _is_wan_video = is_wan_model(args.model)
        _run_optional_runtime_guard(
            require_video_runtime_or_exit,
            args.model,
            alias_or_path=getattr(args, "_original_alias", None) or args.model,
            assume_yes=bool(getattr(args, "yes", False)),
        )
    if _serve_profile is not None and _serve_profile.modality == "image-gen":
        from .runtime.image_lane import require_image_runtime_or_exit

        _run_optional_runtime_guard(
            require_image_runtime_or_exit,
            args.model,
            alias_or_path=getattr(args, "_original_alias", None) or args.model,
            assume_yes=bool(getattr(args, "yes", False)),
        )

    # F-H08-INCOMPLETE: the ``[embeddings]`` extra-required guard MUST
    # fire first thing in ``serve_command`` — before
    # ``prompt_upgrade_if_available`` (which may exit 0 on user
    # decline), before ``_ensure_model_downloaded`` (which can take
    # minutes on a cold cache), and well before the startup banner
    # gets printed. Pre-fix the check lived deeper in the function so
    # the operator saw the alias-resolved log line, the startup banner,
    # the feature list, AND the model id BEFORE the
    # "requires the [embeddings] extra" error and ``sys.exit(2)``,
    # which read as a successful boot followed by a mysterious failure
    # — Diego logged this as a warning-and-fall-through bug because
    # the banner masked the actual exit. Hoisting the probe to the
    # very top of ``serve_command`` puts the error first, with no
    # banner output before it. ``mlx_embeddings`` import stays lazy so
    # the base install (no ``[embeddings]`` extra) keeps booting.
    if getattr(args, "embedding_model", None):
        from .embedding import require_mlx_embeddings_or_exit
        from .embedding_backend import is_native_embedding_model

        if is_native_embedding_model(args.embedding_model):
            require_mlx_embeddings_or_exit(args.embedding_model)
        else:
            require_mlx_embeddings_or_exit()

    # Resolve speculative intent before selecting the final serving lane.
    # This lets an explicit --mllm suppress an alias-owned MTP default while
    # rejecting an explicit MLLM/speculative conflict before optional-runtime
    # checks or model downloads can obscure the actionable error.
    if getattr(args, "enable_mongrel_kv_dir", None) is not None:
        if (
            getattr(args, "enable_dflash", False)
            or getattr(args, "enable_ddtree", False)
            or getattr(args, "force_spec_decode", False)
            or (getattr(args, "spec_decode", "none") or "none") != "none"
            or getattr(args, "speculative_config", None) is not None
            or getattr(args, "enable_suffix_decoding", False)
        ):
            print(
                "error: --enable-mongrel-kv-dir cannot be combined with speculative decoding",
                file=sys.stderr,
            )
            _serve_usage_exit()
        args.no_spec_decode = True
    _spec_before = dict(vars(args))
    _normalize_speculative_config_or_exit(args)
    _spec_after = _speculative_changes(args, _spec_before)
    _require_tensorfold_family_lane_or_exit(args)
    _reject_tensorfold_lanes_off_lane_or_exit(args)
    _reject_unsupported_listen_fd_lane(
        args, owns_v41_product_download=_owns_v41_product_download
    )
    _preflight_native_mtp_or_exit(args)
    _companion_dspark_pair = _preflight_companion_dspark_or_exit(args)

    # R6-H4 (Eva 0.8.7 dogfood): same boot-guard shape for audio aliases.
    # ``mlx-audio`` lives behind the ``[audio]`` extra; pre-fix
    # ``rapid-mlx serve kokoro`` (or whisper/parakeet/chatterbox/...) on
    # a base install printed the startup banner, opened the port, and
    # only crashed on the first audio request (the in-route lane probe).
    # That looked like "successful boot, broken inference" instead of
    # the obvious "you need the [audio] extra". Probe at flag-parse
    # time so the operator sees an actionable hint with rc=2 before
    # any download / banner output, mirroring r5-C's UI-TARS guard.
    #
    # Recognition is alias-substring based (``whisper``, ``parakeet``,
    # ``kokoro``, ``chatterbox``, ``vibevoice``, ``voxcpm``) so the
    # quantised variants (``kokoro-4bit``) and HF-style ids
    # (``mlx-community/Kokoro-82M-bf16``) trip it the same way bare
    # aliases do. A model name that doesn't match an audio token falls
    # through unchanged — text/vision/embedding models never see this
    # probe.
    from .audio.probe import is_audio_model_alias, require_audio_or_exit
    from .audio.registry import (
        register_served_local_audio_entry,
        resolve_local_audio_folder,
    )

    local_audio_entry = resolve_local_audio_folder(getattr(args, "model", None))
    if local_audio_entry is not None:
        register_served_local_audio_entry(local_audio_entry, args.model)
        args._original_alias = args.model
    if local_audio_entry is not None or is_audio_model_alias(
        getattr(args, "model", None)
    ):
        _run_optional_runtime_guard(
            require_audio_or_exit,
            args.model,
            alias_or_path=getattr(args, "_original_alias", None) or args.model,
            assume_yes=bool(getattr(args, "yes", False)),
        )

    _validate_v41_product_spec_flags(args, owns_runtime=_owns_v41_product_download)
    if _owns_v41_product_download and args.mcp_config:
        from .telemetry.inference import emit_capability_rejected

        emit_capability_rejected("mcp_unsupported", model_type="llm")
        message = "error: MCP is not supported by the experimental DeepSeek V4.1 DSpark K4 serial server."
        print(message, file=sys.stderr)
        _serve_usage_exit()
    # DDTree has an external experimental runtime and its validated target
    # can be multi-GB. Fail the cheap config/alias/runtime gates before the
    # version prompt and before any model prefetch so a missing dtree-mlx
    # install doesn't start a large download first.
    if getattr(args, "enable_ddtree", False):
        _preflight_ddtree_or_exit(args)

    if getattr(args, "enable_dflash", False):
        _preflight_dflash_mutexes_or_exit(args)

    # DFlash depends on the optional ``mlx-vlm`` bridge that ships in
    # the ``[dflash]`` extra. Pre-0.9.3 the missing-runtime error only
    # surfaced ~50 lines into serve_command, AFTER:
    #   - alias profile resolved (logged twice via pflash)
    #   - tool/reasoning parsers auto-configured
    #   - CORS allow-origin warning printed
    # so the operator saw five INFO lines and a banner before the
    # actionable optional-extra install instructions,
    # matching Diego's earlier ``[embeddings]`` regression shape exactly.
    # Hoist the cheap ``have_runtime()`` probe to the same boot-guard tier
    # as the other extras so the error lands FIRST. ``importlib.util.
    # find_spec("mlx_vlm")`` doesn't trigger a load — safe to run on the
    # hot CLI path.
    _spec_config = getattr(args, "_speculative_config", None)
    _wants_tensorfold = (
        _spec_config is not None and _spec_config.backend == "tensorfold"
    )
    if _wants_tensorfold:
        from .speculative.tensorfold_families import profile_for as _tf_family_for

        if _spec_config.method == "mtp" or _tf_family_for(
            getattr(args, "_original_alias", None) or getattr(args, "model", None)
        ):
            _preflight_tensorfold_qwen27_or_exit(args)
        else:
            _preflight_tensorfold_qwen27_or_exit()
    _wants_dflash = getattr(args, "enable_dflash", False) and not _wants_tensorfold
    if _wants_dflash:
        from .speculative.dflash.eligibility import have_runtime

        if not have_runtime():
            print(
                "\n  Error: DFlash speculative decoding "
                '(--speculative-config \'{"method":"dflash"}\') requires '
                "mlx-vlm 0.5.0+ for the DFlash drafter hooks.\n"
                f"\n  {optional_extra_install_hint('dflash')}\n"
            )
            from .runtime.optional_runtime import MissingServingExtraError

            raise SystemExit(1) from MissingServingExtraError()

    # R10-C1: AUDIO-SERVE-MODE FORK. The boot guard above only checks
    # that the ``[audio]`` extra is installed — it doesn't route the
    # alias anywhere. Pre-R10 every short alias (``kokoro``, ``whisper``,
    # ``parakeet``...) fell through to ``_ensure_model_downloaded``
    # and 404'd at HF, while full HF ids of audio models downloaded
    # successfully but then crashed inside ``mlx_lm.load_model``
    # because audio repos don't ship safetensors. Bo r10-R1: 0/8 audio
    # aliases boot on 0.8.11 (codex r8-A r3 predicted this exact shape).
    #
    # The fix is a clean fork: if the registry resolves the model to
    # an audio entry, route to ``_serve_audio_mode`` (which skips
    # ``_ensure_model_downloaded``, the text loader, pflash, parser
    # detection, etc.) and return. Everything below this block remains
    # untouched for the text path so text-model boot does NOT regress.
    audio_entry = local_audio_entry or _resolve_audio_model_for_serve(
        getattr(args, "model", None)
    )
    if audio_entry is not None:
        # Stamp the alias hop so /v1/models, telemetry, and the banner
        # all show the same name pair. ``_original_alias`` is set by
        # the main() alias resolver for text models; we mirror that
        # contract here for audio.
        if not hasattr(args, "_original_alias") or args._original_alias is None:
            args._original_alias = args.model
        # Replace the alias on args.model with the resolved HF id so
        # any downstream code that reads ``args.model`` (eg. session
        # telemetry, ps_command) sees a real repo path. The audio
        # routes still accept both forms because the registry's
        # reverse HF-id index covers full ids too.
        args.model = audio_entry.hf_id
        # Offline + uncached audio (#2357): refuse BEFORE the audio-mode
        # fork. The main() B2 gate only fires for ids containing '/', so a
        # short audio alias (``serve whisper``) never reaches it — and
        # ``_serve_audio_mode`` loads weights lazily on first request, so
        # without this the server would boot and only fail mid-request.
        # Judge runnability with the SAME probe core (which family-scopes the
        # Whisper ``weights.npz`` probe). The offline-refusal decision uses the
        # tri-state ``is False`` so a probe fault (``None``) does not refuse.
        if (
            not os.path.isdir(audio_entry.hf_id)
            and _offline_hub_mode_active()
            and _cache_runnability(audio_entry.hf_id) is False
        ):
            _refuse_offline_uncached(audio_entry.hf_id)
        from rapid_mlx import model_downloads

        if (
            not os.path.isdir(audio_entry.hf_id)
            and model_downloads.disabled()
            and _cache_runnability(audio_entry.hf_id) is not True
        ):
            _refuse_model_download(audio_entry.hf_id)
    if audio_entry is not None:
        # Audio loads on demand, so resolve its listener immediately before
        # dispatch. Offline uncached aliases have already failed above.
        args.port = _resolve_serve_port(
            getattr(args, "host", "127.0.0.1"),
            getattr(args, "port", None),
            model=args.model,
            port_explicit=port_explicit_for(args),
            listen_fd=getattr(args, "listen_fd", None),
        )
        _serve_audio_mode(args, audio_entry)
        return

    # R-10 (PyPI 0.8.6 dogfood): same boot-guard shape for vision /
    # multimodal aliases. ``mlx-vlm`` lives behind the ``[vision]``
    # extra, but ``rapid-mlx serve ui-tars-1.5-7b-4bit`` on a fresh
    # ``pip install rapid-mlx`` previously fell into the engine load
    # path BEFORE the missing-dep error surfaced (deep ImportError
    # after weight download + alias resolution). Probe here so the
    # operator sees an actionable hint before the long download starts.
    #
    # 0.10.16 dogfood follow-up (④): consult the SAME resolved-lane signal
    # the engine uses (#1178 ``resolve_serving_lane`` + ``_auto_text_
    # fallback``) instead of the raw ``is_mllm_model`` classification. A
    # multimodal alias whose LANGUAGE backbone is hybrid/linear-attention
    # (Qwen3.6 GatedDeltaNet) auto-downgrades to the text-only mlx-lm lane
    # and NEVER touches mlx-vlm — forcing a base-wheel user into a ~1 GB
    # ``[vision]`` install for a model that then serves text-only was the
    # dogfood pain point. ``_serve_will_run_on_mllm_lane`` is True only when
    # the model will actually run on the MLLM lane, so:
    #   * genuine VLM (qwen3-vl, non-hybrid backbone) → still requires it,
    #   * hybrid-backbone VLM (qwen3.6) → boots text-only from the base wheel,
    #   * ``--mllm`` force-on / ``--no-mllm`` escape hatch → honoured by
    #     ``resolve_serving_lane``, matching the engine-side semantics.
    # An uncached checkpoint (config not yet materialized) probes "not
    # hybrid" and keeps the SAFE ``[vision]``-required default; the guard's
    # message points at ``--no-mllm`` for a text-capable backbone. For the
    # degrade probes below (CACHE-ONLY per the resolver's offline contract)
    # the boot guard materializes config.json ONCE, under the shared Hub
    # deadline, so a fresh install classifies instead of failing closed —
    # and repeated probes never refetch. Skipped when a degrade could not
    # be consulted anyway (explicit --mllm / --no-mllm / spec-decode).
    from .api.utils import _prefetch_config_for_degrade_probe
    from .model_aliases import resolve_revision
    from .models.media_backend import native_media_model_type

    _native_probe_path = (
        args.model
        if resolve_revision(args.model) is not None
        else ((_serve_profile.hf_path or args.model) if _serve_profile else args.model)
    )
    _spec_mode = getattr(args, "spec_decode", "none") or "none"
    if (
        not getattr(args, "no_mllm", False)
        and _spec_mode == "none"
        and not getattr(args, "enable_mtp", False)
        and not getattr(args, "force_spec_decode", False)
        and (
            _serve_profile is None
            or (_serve_profile.supports_image_input and not _serve_profile.is_text_only)
            or _serve_profile.modality != "text"
            or getattr(args, "mllm", False)
        )
    ):
        _prefetch_config_for_degrade_probe(_native_probe_path)
    _native_media = (
        _spec_mode == "none"
        and not getattr(args, "enable_mtp", False)
        and not getattr(args, "force_spec_decode", False)
        and bool(native_media_model_type(_native_probe_path))
    )
    if not _native_media:
        _warn_vision_text_only_degrade(_serve_profile, args=args)

    def require_final_lane_vision_runtime() -> None:
        if not _serve_will_run_on_mllm_lane(args):
            return
        from .models.mllm import require_mlx_vlm_or_exit

        _run_optional_runtime_guard(
            require_mlx_vlm_or_exit,
            args.model,
            alias_or_path=getattr(args, "_original_alias", None) or args.model,
            assume_yes=bool(getattr(args, "yes", False)),
            text_diffusion=_alias_modality(args.model) == "text-diffusion",
        )

    # Automatic MTP can select the text lane only after the target arrives.
    # Check dependencies after that decision, rather than the provisional lane.
    _defer_vision_guard = getattr(args, "_auto_mtp_deferred", False)
    if not _defer_vision_guard:
        require_final_lane_vision_runtime()

    # Interactive auto-upgrade prompt — when serve runs interactively and a
    # newer release is available, ask once before booting the model. Honors
    # RAPID_MLX_DISABLE_VERSION_CHECK, CI=1, and non-TTY stdin. Cached
    # piggy-backs on the existing staleness check's cache (24h TTL).
    from rapid_mlx._version_check import prompt_upgrade_if_available

    if prompt_upgrade_if_available():
        sys.exit(0)

    # Finding ⑥ (0.10.16 dogfood): a "weightless stub" cache — config.json
    # present but ``model*.safetensors`` absent (a warm cache commonly holds
    # ~20 Gemma-4 repos in exactly this state, from a metadata-only config
    # probe or an interrupted pull) — LOOKS cached, so ``serve`` eats a
    # surprise multi-GB download with no upfront signal. Surface a one-line
    # notice BEFORE the prefetch. Purely informational and unconditional
    # (fires even in non-TTY / RAPID_MLX_AUTO_PULL=1 runs where the B2
    # confirmation gate self-skips); it does NOT gate or change the download
    # (that stays with ``_ensure_model_downloaded``). Best-effort — a
    # diagnostic must never break serve.
    try:
        from rapid_mlx._download_gate import weightless_stub_notice
        from rapid_mlx.model_aliases import resolve_model as _resolve_model

        # Canonicalize alias → ``org/repo`` BEFORE probing the cache. A
        # shorthand alias (``gemma-4-12b``) has its config-only stub on disk
        # under the RESOLVED HF id, so probing the raw alias string would
        # miss the cache dir and the notice would silently no-op for the
        # common naive-user invocation. ``resolve_model`` is idempotent for
        # already-resolved ids / local paths, and mirrors the resolution the
        # download path (``_ensure_model_downloaded`` on ``args.model``)
        # relies on.
        _probe_model = _resolve_model(args.model)
        _stub_notice = None if _v41_flash_1214 else weightless_stub_notice(_probe_model)
        if _stub_notice:
            # stderr + flush: in the exact non-TTY / RAPID_MLX_AUTO_PULL=1
            # case this notice targets, block-buffered stdout may never
            # flush before the multi-GB download + server lifetime, leaving
            # the warning invisible. stderr is line-buffered/unbuffered and
            # is the correct stream for an operational warning anyway.
            print(_stub_notice, file=sys.stderr, flush=True)
    except Exception:
        pass

    # Resolve the listener after all cheap alias/runtime/offline checks but
    # before any path can download model weights. A busy explicit port or an
    # exhausted default range must fail in milliseconds, not after a multi-GB
    # pull. Audio has already returned through its equivalent early gate.
    args.port = _resolve_serve_port(
        getattr(args, "host", "127.0.0.1"),
        getattr(args, "port", None),
        model=args.model,
        port_explicit=port_explicit_for(args),
        listen_fd=getattr(args, "listen_fd", None),
    )

    # Pre-fetch the model via the R2 mirror (with HF fallback) BEFORE the
    # heavy server boot. Without this, ``serve`` falls into
    # ``mlx_lm.load`` → ``huggingface_hub.snapshot_download`` directly and
    # skips the mirror entirely (#651). ``_ensure_model_downloaded`` is a
    # no-op on local paths and on fully-cached repos, so this is free on
    # the warm path.
    # WanVideoEngine resolves registered repositories at an audited pinned
    # revision (or uses RAPID_MLX_WAN_MODEL_DIR). The generic prefetch has no
    # revision parameter and could otherwise download repository HEAD first,
    # duplicating tens of gigabytes before the pinned snapshot is loaded.
    # Vendored image backends own a revision-pinned, data-file-only pull in
    # ImageEngine. The
    # generic prefetch resolves repository HEAD and downloads every file,
    # including unreviewed scripts and samples, before that guarded path runs.
    _flash_1214_paths = None
    if _v41_flash_1214:
        _configure_bootstrap_logging(args.log_level)
        _flash_1214_paths = _prefetch_flash_1214(
            force_disk_check=getattr(args, "force_disk_check", False)
        )
    elif _owns_v41_product_download and _v41_artifact != REAP:
        from rapid_mlx.telemetry.server_start import failure_stage

        assert _v41_artifact is not None
        with failure_stage("download"):
            if _v41_local is None:
                _check_disk_space(
                    _v41_artifact.target_repo,
                    force=getattr(args, "force_disk_check", False),
                    revision_override=_v41_artifact.target_revision,
                )
            resolve_product_paths(_v41_artifact)
    elif _owns_v41_product_download:
        from rapid_mlx.telemetry.server_start import failure_stage

        from .models.deepseek_v41_native.artifacts import (
            MTP_ALLOW_PATTERNS,
            MTP_REPO,
            MTP_REVISION,
            TARGET_REVISION,
            download_mtp_snapshot,
            download_target_snapshot,
        )

        with failure_stage("download"):
            _check_disk_space(
                args.model,
                force=getattr(args, "force_disk_check", False),
                revision_override=TARGET_REVISION,
            )
            download_target_snapshot()
            _check_disk_space(
                MTP_REPO,
                force=getattr(args, "force_disk_check", False),
                revision_override=MTP_REVISION,
                allow_patterns=list(MTP_ALLOW_PATTERNS),
            )
            download_mtp_snapshot()
    elif _companion_dspark_pair is not None:
        _download_companion_dspark_artifacts(args, _companion_dspark_pair)
    elif _owns_pinned_image_download:
        # Preserve the normal first-run disk guard even though the generic
        # downloader is intentionally bypassed. A complete pinned snapshot is
        # a warm no-op; cold/partial caches are checked before the multi-GB
        # pull begins inside ImageEngine.
        from ._download_gate import mflux_missing_weights as _image_missing

        if _image_missing(args.model) != []:
            _check_disk_space(
                args.model, force=getattr(args, "force_disk_check", False)
            )
    elif _download_tensorfold_artifacts(args):
        pass
    elif not _is_wan_video:
        if getattr(args, "force_disk_check", False):
            _ensure_model_downloaded(args.model, force_disk_check=True, auto_mtp=False)
        else:
            # Serve provisions optional assets below with its actual decoding
            # options, rather than the shared helper's catalog defaults.
            _ensure_model_downloaded(args.model, auto_mtp=False)

    _provision_automatic_mtp_sidecar(args, report_missing=False)

    if getattr(args, "_auto_mtp_deferred", False):
        from . import model_downloads
        from .model_aliases import checkpoint_prefix, resolve_profile

        identity = _mtp_catalog_identity(args)
        profile = resolve_profile(identity)
        sidecar, _ = _alias_mtp_declaration(identity)
        if (
            sidecar == profile.hf_path
            and _cached_mtp_sidecar(sidecar) is None
            and not _offline_hub_mode_active()
            and not model_downloads.disabled()
        ):
            # Fetch only head assets; target runnability does not require them.
            prefix = checkpoint_prefix(identity)
            print(
                f"  Fetching the MTP speculative-decoding head for {identity}…",
                flush=True,
            )
            try:
                run_cancellable_download(
                    lambda: model_downloads.snapshot_download(
                        sidecar,
                        revision=profile.revision,
                        allow_patterns=[
                            f"{prefix}{name}"
                            for name in (
                                "mtp.safetensors",
                                "model-mtp.safetensors",
                                "mtp/*",
                                "mtplx_runtime.json",
                            )
                        ],
                    ),
                    retry_hint="  Run the same command again to continue.",
                )
            except Exception:
                logging.getLogger(__name__).debug(
                    "Deferred MTP head fetch failed", exc_info=True
                )
        _restore_speculative_changes(args, _spec_before, _spec_after)
        args._auto_mtp_retry = True
        try:
            _normalize_speculative_config_or_exit(args)
        finally:
            args._auto_mtp_retry = False
        args._auto_mtp_deferred = False
        _require_tensorfold_family_lane_or_exit(args)
        _reject_tensorfold_lanes_off_lane_or_exit(args)
        _preflight_native_mtp_or_exit(args)

    _drop_unavailable_mtp_head(args)

    if _defer_vision_guard:
        require_final_lane_vision_runtime()

    # The prefetch above swallows transport errors on purpose ("server will
    # retry"), which is right for a text model — the loader retries and raises
    # something legible. An mflux checkpoint has no such backstop: it loads
    # whatever shards arrived and renders noise, so a pull that ended early
    # would boot a server whose only possible output is garbage. Refuse here
    # instead, while the operator is still watching the command they typed.
    if _serve_profile is not None and _serve_profile.modality == "image-gen":
        from ._download_gate import mflux_missing_weights

        _missing = mflux_missing_weights(args.model)
        if _missing:
            _shown = getattr(args, "_original_alias", None) or args.model
            print(
                f"\n  Error: {_shown} is only partially downloaded — "
                f"{len(_missing)} required file(s) missing, starting with "
                f"{_missing[0]}.\n"
                f"  Finish the download with `rapid-mlx pull {_shown}`, "
                "then serve again.\n",
                file=sys.stderr,
            )
            from .model_load_errors import IncompleteCheckpoint

            raise SystemExit(1) from IncompleteCheckpoint("Missing image weights")

    # Importing the unified server also imports scheduler modules that report
    # optional kernel installation at INFO. Apply the parsed level first so a
    # WARNING/ERROR serve does not leak those lines before configure_logging()
    # gets a chance to run.
    if not _v41_flash_1214:
        _configure_bootstrap_logging(args.log_level)

    # Import unified server
    from . import server
    from .middleware.auth import configure_rate_limiter
    from .scheduler import SchedulerConfig
    from .server import app, load_model

    logger = logging.getLogger(__name__)
    uvicorn_log_level = server.configure_logging(args.log_level)
    # Hub repo IDs can also set _original_alias when their spelling is normalized.
    original_alias = getattr(args, "_original_alias", None)
    if (
        original_alias
        and "/" not in original_alias
        and getattr(args, "default_reasoning_effort", None) is None
        and _serve_profile is not None
        and _serve_profile.default_reasoning_effort is not None
    ):
        args.default_reasoning_effort = _serve_profile.default_reasoning_effort
        logger.info(
            "Default reasoning effort: %s (from model catalog; "
            "override with --default-reasoning-effort)",
            args.default_reasoning_effort,
        )
    _log_disk_cache_policy(args, logger)

    # Validate tool calling arguments
    if args.enable_auto_tool_choice and not args.tool_call_parser:
        print("Error: --enable-auto-tool-choice requires --tool-call-parser")
        print("Example: --enable-auto-tool-choice --tool-call-parser mistral")
        _serve_usage_exit(1)

    # Validate --tool-call-parser against the live registry (not the
    # stale argparse choices list). v0.6.63 onboarding sweep finding #1.
    if args.tool_call_parser:
        # Narrow the catch: only swallow import-time / attribute access
        # failures (broken install, missing module file). Anything else
        # — a corrupt registry that's loaded but malformed, a TypeError
        # from a buggy parser's __init_subclass__, etc. — is a real bug
        # we want to surface, not paper over with "validation skipped".
        # Codex follow-up to PR #433.
        valid: list[str] | None = None
        try:
            from .tool_parsers import ToolParserManager

            valid = sorted(ToolParserManager.tool_parsers.keys())
        except (ImportError, AttributeError) as e:
            print(
                "warning: --tool-call-parser validation skipped — "
                f"tool_parsers registry unavailable ({type(e).__name__}: {e}). "
                "Proceeding without input check.",
                file=sys.stderr,
            )
        # Treat an empty registry (degenerate install) the same as a
        # failed import — skip validation rather than reject every input.
        # Without this guard, a successful import with zero registered
        # parsers would hard-fail every CLI invocation; DeepSeek
        # follow-up to PR #434.
        if valid and args.tool_call_parser not in valid:
            print(
                f"error: argument --tool-call-parser: invalid choice: "
                f"{args.tool_call_parser!r} "
                f"(choose from: {', '.join(valid)})",
                file=sys.stderr,
            )
            _serve_usage_exit()

    # Validate gpu-memory-utilization range (None = auto budgeting, #2858)
    if args.gpu_memory_utilization is not None and not (
        0.0 < args.gpu_memory_utilization <= 1.0
    ):
        print(
            "Error: --gpu-memory-utilization must be between 0.0 (exclusive) and 1.0 (inclusive)"
        )
        _serve_usage_exit(1)
    if getattr(args, "resident_memory_limit_gb", 0.0) < 0:
        print("Error: --resident-memory-limit-gb must be >= 0")
        _serve_usage_exit(1)
    if getattr(args, "resident_model_idle_ttl", 0.0) < 0:
        print("Error: --resident-model-idle-ttl must be >= 0")
        _serve_usage_exit(1)
    import math

    disk_gb = getattr(args, "prefix_cache_disk_gb", None)
    if disk_gb is not None and not 0 <= disk_gb < math.inf:
        print("Error: --prefix-cache-disk-gb must be finite and >= 0")
        _serve_usage_exit(1)

    idle_cache_clear_seconds = getattr(args, "idle_cache_clear_seconds", None)
    if idle_cache_clear_seconds is not None:
        if not math.isfinite(idle_cache_clear_seconds) or idle_cache_clear_seconds < 0:
            print("Error: --idle-cache-clear-seconds must be finite and >= 0")
            _serve_usage_exit(1)

    # Validate PFlash config and reject unsupported model combinations
    # at startup. Done here (not lazily in the scheduler) so a typo in
    # --pflash-keep-ratio doesn't surface as a model-load failure
    # after a multi-minute weight download. See #287.
    #
    # ``resolve_pflash_mode_default`` runs before ``config_from_args``
    # so the default (``"off"`` for every alias since #4092) is materialized into
    # ``args.pflash``. The resolved value then flows through the same
    # validation path the user-explicit case takes.
    from .api.utils import resolve_serving_lane  # noqa: F401
    from .pflash import resolve_pflash_config, validate_model_support  # noqa: F401

    # Lazily resolve checkpoint/profile metadata at most once for the serve-time
    # defaults below. Fully explicit startup must not inspect metadata at all.
    # PFlash/TurboQuant historically propagate inspection failures (while a
    # missing import degrades to no default); parser/cache detection is
    # non-fatal. The first consumer keeps its established error policy.
    auto_config = None
    auto_config_resolved = False

    def resolve_auto_config(*, non_fatal: bool):
        nonlocal auto_config, auto_config_resolved
        if auto_config_resolved:  # pragma: no cover - callers guard resolved state
            return auto_config
        try:
            from .model_auto_config import detect_model_config
        except ImportError:
            auto_config_resolved = True
            return None
        try:
            # ``pull --bits/--format`` records the selected subfolder for a
            # bare multi-variant repo. Read defaults from that concrete
            # checkpoint, not the config-less repository root. Preserve an
            # explicit alias because its catalog subfolder outranks a repo
            # marker by contract.
            config_identity = getattr(args, "_original_alias", None) or args.model
            auto_config = detect_model_config(_auto_config_lookup_key(config_identity))
        except Exception as e:
            if not non_fatal:
                raise
            logger.debug(f"Auto-detection failed (non-fatal): {e}")
            return None
        auto_config_resolved = True
        return auto_config

    # Resolve the FINAL serving lane ONCE (the model is already downloaded by
    # ``_ensure_model_downloaded`` above, so the offline probes have real
    # evidence). PFlash defaulting and ``validate_model_support`` must both see
    # the effective lane, NOT the raw multimodal classification: a hybrid VLM
    # that auto-downgrades to the text-only lane is PFlash-capable there,
    # exactly as an explicit ``--text-only`` run would be (#352 dogfood P1-②).
    if not _v41_flash_1214 and serve_runtime_lane(args) in {"engine", "ddtree"}:
        pflash_config, _serve_is_mllm = resolve_serve_pflash_config(
            args, resolve_auto_config=resolve_auto_config
        )

    # Auto-detect parser config from model name when not explicitly set.
    # --no-tool-call-parser / --no-reasoning-parser are escape hatches
    # (SOP §10): if the user opts out, do NOT let the AliasProfile auto-
    # populate args.tool_call_parser / args.reasoning_parser. Past
    # incidents: #393-class (auto-detect false positive with no opt-out).
    _opt_out_tool = getattr(args, "no_tool_call_parser", False)
    _opt_out_reasoning = getattr(args, "no_reasoning_parser", False)
    if args.tool_call_parser and _opt_out_tool:
        print(
            "error: --tool-call-parser and --no-tool-call-parser are "
            "mutually exclusive — pick one to override auto-detection.",
            file=sys.stderr,
        )
        _serve_usage_exit()
    if args.reasoning_parser and _opt_out_reasoning:
        print(
            "error: --reasoning-parser and --no-reasoning-parser are "
            "mutually exclusive — pick one to override auto-detection.",
            file=sys.stderr,
        )
        _serve_usage_exit()
    # R12-S1: snapshot whether the user explicitly passed
    # ``--tool-call-parser`` BEFORE auto-detect mutates ``args``. The
    # misbind warning below only consults this snapshot — auto-detected
    # bindings are guaranteed to match the model family by construction
    # (the auto path picks the same parser the helper would suggest), so
    # warning on them would be a contradictory "drop the flag" nudge
    # against a flag the user never passed. (Codex r4 NIT — keeps the
    # warning grounded in user intent even if a helper-side regression
    # ever started flagging in-spec cases.)
    _user_explicit_tool_call_parser = bool(args.tool_call_parser)
    if not auto_config_resolved and (
        not args.tool_call_parser or not args.reasoning_parser
    ):
        resolve_auto_config(non_fatal=True)
    if auto_config:
        if (
            not args.tool_call_parser
            and not _opt_out_tool
            and auto_config.tool_call_parser
        ):
            args.tool_call_parser = auto_config.tool_call_parser
            args.enable_auto_tool_choice = True
            logger.info(
                f"Auto-configured --tool-call-parser {auto_config.tool_call_parser}"
            )
        if (
            not args.reasoning_parser
            and not _opt_out_reasoning
            and not args.no_thinking
            and auto_config.reasoning_parser
        ):
            args.reasoning_parser = auto_config.reasoning_parser
            logger.info(
                f"Auto-configured --reasoning-parser {auto_config.reasoning_parser}"
            )
    if _opt_out_tool:
        logger.info(
            "Tool-call parser auto-detection disabled via --no-tool-call-parser"
        )
    if _opt_out_reasoning:
        logger.info(
            "Reasoning parser auto-detection disabled via --no-reasoning-parser"
        )

    # R12-S1: surface a startup warning when ``args.tool_call_parser``
    # is a ``deepseek_v3`` / ``deepseek_v31`` / ``deepseek_r1_0528``
    # binding but the model can't emit the matching V3 fenced-JSON wire
    # shape. See Sven r12 dogfood HIGH-1: forcing ``--tool-call-parser
    # deepseek_v3`` on ``DeepSeek-R1-Distill-Qwen-1.5B-4bit`` lands tool
    # calls with ``arguments="{}"`` because the parser correctly refuses
    # to parse the non-V3 prose the model emits.
    #
    # Runs on BOTH explicit overrides AND auto-detected bindings,
    # because ``detect_model_config`` still scans the full path — a
    # parent dir like ``/models/DeepSeek-V3/qwen-model`` can fool
    # auto-detect into ``deepseek_v3`` even though the tail model name
    # is out-of-lineage (pr-validate codex r7 BLOCKING). The helper's
    # canonical model-name classification catches that mis-pick that
    # auto-detect missed. Whether the user explicitly bound the flag is
    # tracked in ``_user_explicit_tool_call_parser`` and threaded into
    # the warning so the operator can tell who to blame: a misbound
    # flag (user error) vs. a fooled auto-detect (regex needs
    # tightening — tracked as follow-up so this PR stays scoped).
    try:
        from .model_auto_config import warn_misbound_deepseek_v3_parser

        misbind_warning = warn_misbound_deepseek_v3_parser(
            args.model, args.tool_call_parser
        )
        if misbind_warning:
            # ``logger.warning`` so the message lands in any structured
            # log sink AND surfaces in the terminal at the default
            # ``WARNING`` level (no stderr-print needed).
            # ``stacklevel=2`` so log frameworks attribute the call
            # site to the CLI entry rather than the helper module.
            logger.warning(misbind_warning, stacklevel=2)
            if not _user_explicit_tool_call_parser:
                # Auto-detect mis-pick. Emit a second WARNING line so
                # the operator knows the user didn't bind anything —
                # the ``detect_model_config`` regex was fooled by the
                # path. Forces the user to add an explicit
                # ``--tool-call-parser hermes`` (or similar) to recover
                # tool-call capability, which is the actually-correct
                # action for an out-of-lineage checkpoint.
                logger.warning(
                    "  Auto-detect note: this binding came from "
                    "AUTO-DETECT, not an explicit --tool-call-parser "
                    "flag. The detect_model_config() regex was fooled "
                    "by the path. Override with --tool-call-parser "
                    "hermes (or whatever your checkpoint actually "
                    "emits) to recover tool-call capability."
                )
    except Exception as e:  # noqa: BLE001
        logger.debug(f"deepseek_v3 misbind check failed (non-fatal): {e}")

    # Pass alias info to server (for /v1/models)
    server._model_alias = getattr(args, "_original_alias", None)
    server._telemetry_auto_selected = bool(
        getattr(args, "_telemetry_auto_selected", False)
    )

    # Task #292: forward the ``--enable-audio`` opt-in to the server
    # module BEFORE ``load_model`` runs — the post-load hook in
    # ``load_model`` calls ``register_audio_routes_if_enabled``, which
    # reads ``server._enable_audio_lane`` to decide whether to mount
    # the audio router on a text-only server. Setting it after
    # ``load_model`` would leave the router unmounted on the very boot
    # that asked for it.
    #
    # Codex r2 NIT #2: assign from the parsed value directly so a second
    # in-process ``serve_command`` call (test harness, embedded usage)
    # without ``--enable-audio`` clears any stale ``True`` from a prior
    # run — the singleton ``server`` module persists across calls in
    # the same process.
    server._enable_audio_lane = bool(getattr(args, "enable_audio", False))

    # Configure server security settings. ``RAPID_MLX_API_KEY`` env var
    # is the secret-friendly form ``rapid-mlx share`` uses to avoid
    # exposing the key in argv; inline ``--api-key`` overrides it for
    # backwards-compat with existing scripts. ``_resolve_api_key`` is
    # the single SSOT — both this entrypoint and the ``rapid_mlx.server``
    # ``python -m`` entry call into it, so a future policy tweak (e.g.
    # a deprecation warning when argv is used) lands in one place.
    server._api_key = server._resolve_api_key(args.api_key)
    server._default_timeout = args.timeout
    server._max_prompt_tokens = getattr(args, "max_prompt_tokens", None)
    server._context_length = getattr(args, "context_length", None)

    from .config import get_config

    get_config().context_length = server._context_length

    # Per-request body-size cap. Resolution order:
    #   1. ``--max-request-bytes`` (explicit CLI flag, including 0 to disable)
    #   2. ``RAPID_MLX_MAX_REQUEST_BYTES`` env var
    #   3. ``ServerConfig`` dataclass default (8 MiB)
    # See rapid_mlx/middleware/body_size.py for the DoS rationale.
    _max_body_arg = getattr(args, "max_request_bytes", None)
    if _max_body_arg is not None:
        server._max_request_bytes = max(0, int(_max_body_arg))
    else:
        _env_name = "RAPID_MLX_MAX_REQUEST_BYTES"
        _env = os.environ.get(_env_name, "").strip()
        if _env:
            try:
                server._max_request_bytes = max(0, int(_env))
            except ValueError:
                # Explicit reset (codex round-2 NIT): without this,
                # an in-process callsite that mutated ``_max_request_bytes``
                # before serve_command runs would silently leak a stale
                # value past a malformed env var, which is the worst
                # possible failure shape — bigger cap than the operator
                # intended. Fall back to the documented 8 MiB default
                # explicitly.
                server._max_request_bytes = 8 * 1024 * 1024
                logger.warning(
                    "%s=%r is not an integer; falling back to the 8 MiB default",
                    _env_name,
                    _env,
                )

    # SSE keepalive interval (F-070). Env-only (no CLI flag yet — keep
    # the surface small until operators ask for it). 0 disables. The
    # value lands on ``server._sse_keepalive_seconds`` so ``_sync_config``
    # propagates it into the live ``ServerConfig`` after ``load_model``;
    # writing the config singleton directly here would be clobbered by
    # the subsequent ``_sync_config`` (mirrors the ``_max_request_bytes``
    # pattern just above).
    _sse_env_name = "RAPID_MLX_SSE_KEEPALIVE_SECONDS"
    _sse_env = os.environ.get(_sse_env_name, "").strip()
    if _sse_env:
        try:
            server._sse_keepalive_seconds = max(0.0, float(_sse_env))
        except ValueError:
            # NOTE: the env-var name is interpolated via ``%s`` (not baked
            # into the format string) so the
            # ``tests/test_no_out_of_band_routing.py`` constant scan
            # doesn't see the literal ``RAPID_MLX_…=%r is not a number``
            # as a stand-alone string and false-positive on a routing
            # match. Same pattern the body-receive timeout block below
            # uses.
            logger.warning(
                "%s=%r is not a number; falling back to the 20 s default",
                _sse_env_name,
                _sse_env,
            )
            server._sse_keepalive_seconds = 20.0

    # Body-receive idle timeout (F-072 / H-14 slow-DoS gate). Env-only.
    # 0 disables. Same ``_sync_config``-then-route-handler ordering
    # rationale as the SSE keepalive above. Extracted into
    # :func:`_apply_body_receive_timeout_env` so tests can call the
    # SAME resolver the production binary uses — codex round-2 BLOCKING
    # on PR #786 flagged that an inline-only resolver couldn't be
    # exercised by a unit test without duplicating its logic, which
    # would mask a regression that deleted the wire-up entirely.
    _apply_body_receive_timeout_env(server, logger=logger)

    # Browser access is opt-in. Native and same-origin clients work by
    # default; browser frontends on another origin must set --cors-origins
    # or RAPID_MLX_CORS_ALLOW_ORIGINS explicitly.
    # The full env-var family (METHODS / HEADERS / MAX_AGE /
    # ALLOW_CREDENTIALS) still applies; see
    # ``rapid_mlx/server.py::configure_cors_from_env``.
    #
    # Wildcard + credentials is spec-invalid (Fetch spec rejects the
    # combination), so the resolver forces ``allow_credentials=False``
    # when ``*`` is in the origin list. Operators who need cookie /
    # ``Authorization`` auto-forwarding must pin to specific origins.
    cors_origins = server.configure_cors_from_env(args.cors_origins)

    # WH-1: OPT-IN Host-header allowlist (DNS-rebinding hardening).
    server.configure_trusted_hosts(getattr(args, "trusted_hosts", None))

    # Request logging middleware — installed AFTER CORS so it is the
    # outermost layer (Starlette prepends, so last install runs first).
    from rapid_mlx.middleware.request_logging import install_request_logging_middleware

    install_request_logging_middleware(server.app)

    if args.rate_limit > 0:
        server._rate_limiter = configure_rate_limiter(args.rate_limit, enabled=True)

    # Configure GC control
    gc_control = args.gc_control and not args.no_gc_control
    server._gc_control = gc_control

    # Configure --no-thinking: suppress chain-of-thought in chat template
    server._no_thinking = args.no_thinking
    # #3714 --default-reasoning-effort: server-wide effort for requests
    # that carry no reasoning knob (see maybe_apply_default_reasoning_effort)
    server._default_reasoning_effort = getattr(args, "default_reasoning_effort", None)

    # Configure system prompt pinning
    server._pin_system_prompt = args.pin_system_prompt
    mongrel_kv_dir = getattr(args, "enable_mongrel_kv_dir", None)
    if mongrel_kv_dir is not None:
        from pathlib import Path

        try:
            resolved_mk_dir = Path(mongrel_kv_dir).expanduser().resolve(strict=True)
        except OSError as exc:
            raise SystemExit(
                f"Invalid --enable-mongrel-kv-dir: directory does not exist: {mongrel_kv_dir}"
            ) from exc
        if not resolved_mk_dir.is_dir():
            raise SystemExit(
                f"Invalid --enable-mongrel-kv-dir: path is not a directory: {mongrel_kv_dir}"
            )
        server._mongrel_kv_dir = str(resolved_mk_dir)
    else:
        server._mongrel_kv_dir = None
    from .mongrelkv import resolve_mongrel_kv_hmac_key

    try:
        server._mongrel_kv_hmac_key = resolve_mongrel_kv_hmac_key(
            key_str=getattr(args, "mongrel_kv_hmac_key", None),
            key_file=getattr(args, "mongrel_kv_hmac_key_file", None),
        )
    except ValueError as exc:
        raise SystemExit(f"Invalid MongrelKV HMAC configuration: {exc}") from exc
    server._relocate_mid_conversation_system = getattr(
        args, "relocate_mid_conversation_system", False
    )

    # Configure tool calling
    if args.enable_auto_tool_choice and args.tool_call_parser:
        server._enable_auto_tool_choice = True
        server._tool_call_parser = args.tool_call_parser
        server._enable_tool_logits_bias = getattr(
            args, "enable_tool_logits_bias", False
        )
    else:
        server._enable_auto_tool_choice = False
        server._tool_call_parser = None
        server._enable_tool_logits_bias = False

    # Configure generation defaults
    if args.default_temperature is not None:
        server._default_temperature = args.default_temperature
    if args.default_top_p is not None:
        server._default_top_p = args.default_top_p
    if args.default_top_k is not None:
        server._default_top_k = args.default_top_k
    if args.default_min_p is not None:
        server._default_min_p = args.default_min_p
    if args.default_repetition_penalty is not None:
        server._default_repetition_penalty = args.default_repetition_penalty
    if args.default_presence_penalty is not None:
        server._default_presence_penalty = args.default_presence_penalty
    if args.default_frequency_penalty is not None:
        server._default_frequency_penalty = args.default_frequency_penalty

    # Configure reasoning parser
    if args.reasoning_parser:
        try:
            from .reasoning import get_parser

            parser_cls = get_parser(args.reasoning_parser)
            server._reasoning_parser = parser_cls()
            server._reasoning_parser_name = args.reasoning_parser
            logger.info(f"Reasoning parser enabled: {args.reasoning_parser}")
        except KeyError as e:
            print(f"Error: {e}")
            _serve_usage_exit(1)
        except ImportError as e:
            print(f"Error: Failed to import reasoning module: {e}")
            print("Run `rapid-mlx doctor` to check this installation.")
            raise SystemExit(1) from e
        except Exception as e:
            print(
                f"Error: Failed to initialize reasoning parser "
                f"'{args.reasoning_parser}': {e}"
            )
            print("Retry without --reasoning-parser, or run `rapid-mlx doctor`.")
            raise SystemExit(1) from e
    else:
        server._reasoning_parser = None

    # DFlash eligibility gate fires here, BEFORE the startup banner —
    # so the user sees a clean error rather than an optimistic "DFlash
    # enabled" feature line followed by an exit. Cheap (just reads
    # aliases.json + checks the module spec); no model load yet.
    if args.enable_dflash and not _wants_tensorfold:
        _resolve_dflash_launch_or_exit(args)
        # ``have_runtime()`` is already validated by the boot-guard tier
        # at the top of ``serve_command`` — see the 0.9.2 dogfood comment
        # there. We keep the import + the deeper DFlashUnavailable / alias
        # check here because they need the resolved profile, but the
        # extras-not-installed branch is unreachable by the time control
        # reaches this point.

        # Warn about flags that BatchedEngine honours but the DFlash
        # server doesn't — better to surface this once at startup than
        # to let users wonder why their tuning has no effect. Inspected
        # against the actual argparse Namespace so we only mention flags
        # the user explicitly set away from their default.
        _GPU_MEM_DEFAULT = 0.90  # keep in sync with the serve_parser default
        _dflash_ignored: list[str] = []
        # Prefix caching is enabled by default in the shared serve parser,
        # so it is not evidence that the user explicitly requested it.
        # DFlash already documents its no-prefix-cache limitation; avoid a
        # warning on every normal DFlash startup.
        if getattr(args, "kv_cache_quantization", None):
            _dflash_ignored.append("--kv-cache-quantization")
        if getattr(args, "kv_cache_turboquant", None):
            _dflash_ignored.append("--kv-cache-turboquant")
        if getattr(args, "pflash", None) not in (None, "auto"):
            _dflash_ignored.append("--pflash")
        # gpu-memory-utilization defaults to None (auto, #2858) in the
        # serve parser; only warn when the user explicitly tuned it away
        # from the historical 0.90. Tolerate float-equality slack.
        _gpu_mem = getattr(args, "gpu_memory_utilization", _GPU_MEM_DEFAULT)
        if _gpu_mem is not None and abs(_gpu_mem - _GPU_MEM_DEFAULT) > 1e-6:
            _dflash_ignored.append("--gpu-memory-utilization")
        if getattr(args, "enable_tool_logits_bias", False):
            _dflash_ignored.append("--enable-tool-logits-bias")
        if getattr(args, "embedding_model", None):
            _dflash_ignored.append("--embedding-model")
        if getattr(args, "rerank_model", None):
            _dflash_ignored.append("--rerank-model")
        if getattr(args, "mcp_config", None):
            _dflash_ignored.append("--mcp-config")
        if _dflash_ignored:
            print(
                "\n  ⚠ The following flags are ignored under DFlash"
                "\n    (DFlash uses a dedicated single-user server that bypasses"
                "\n    BatchedEngine):"
                f"\n      {', '.join(_dflash_ignored)}"
                "\n    Drop them from your serve command, or run without DFlash"
                "\n    if you need them.\n"
            )

    # DDTree eligibility gate mirrors DFlash: cheap alias/runtime checks
    # before the startup banner and before any model load.
    if args.enable_ddtree:
        _GPU_MEM_DEFAULT = 0.90
        _ddtree_ignored: list[str] = []
        if getattr(args, "enable_prefix_cache", False):
            _ddtree_ignored.append("--enable-prefix-cache")
        if getattr(args, "kv_cache_quantization", None):
            _ddtree_ignored.append("--kv-cache-quantization")
        _gpu_mem = getattr(args, "gpu_memory_utilization", _GPU_MEM_DEFAULT)
        if _gpu_mem is not None and abs(_gpu_mem - _GPU_MEM_DEFAULT) > 1e-6:
            _ddtree_ignored.append("--gpu-memory-utilization")
        if getattr(args, "enable_auto_tool_choice", False):
            _ddtree_ignored.append("--enable-auto-tool-choice")
        if getattr(args, "tool_call_parser", None):
            _ddtree_ignored.append("--tool-call-parser")
        if getattr(args, "reasoning_parser", None):
            _ddtree_ignored.append("--reasoning-parser")
        if getattr(args, "embedding_model", None):
            _ddtree_ignored.append("--embedding-model")
        if getattr(args, "rerank_model", None):
            _ddtree_ignored.append("--rerank-model")
        if getattr(args, "mcp_config", None):
            _ddtree_ignored.append("--mcp-config")
        if _ddtree_ignored:
            print(
                "\n  ⚠ The following flags are ignored under DDTree mode"
                "\n    (DDTree uses a dedicated experimental single-user "
                "server that bypasses BatchedEngine):"
                f"\n      {', '.join(_ddtree_ignored)}"
                "\n    Drop them from your serve command, or run without"
                "\n    DDTree if you need them.\n"
            )

    # Startup summary
    print()
    print("  🐆 Rapid-MLX")
    print("  ─────────")
    features = []
    if args.enable_auto_tool_choice:
        bias_info = (
            " + logits bias" if getattr(args, "enable_tool_logits_bias", False) else ""
        )
        features.append(f"tools: {args.tool_call_parser}{bias_info}")
    if args.reasoning_parser:
        features.append(f"reasoning: {args.reasoning_parser}")
    # Banner mirrors the effective auth state via ``_auth_feature_str``
    # so the test can call the same function. Pre-fix the gate said
    # ``if args.api_key`` directly — a sidecar that set env-only saw
    # ``auth: off`` printed even though ``verify_api_key`` was
    # enforcing. ``_auth_feature_str`` keeps the banner and the actual
    # enforcement aligned and is directly unit-testable.
    auth_feature = _auth_feature_str(args.api_key)
    if auth_feature:
        features.append(auth_feature)
    if args.rate_limit > 0:
        features.append(f"rate-limit: {args.rate_limit}/min")
    if gc_control and not args.enable_dflash:
        features.append("gc-control")
    if args.pin_system_prompt and not args.enable_dflash:
        features.append("pin-system-prompt")
    # Show CORS in the startup banner when CLI flag or env-var-driven
    # config produced an origin list (``configure_cors_from_env`` is what
    # actually resolved it — see the call site earlier in this function).
    if cors_origins:
        features.append(f"cors: {', '.join(cors_origins)}")
    if args.enable_dflash:
        features.append("dflash: single-user")
    if args.enable_ddtree:
        features.append("ddtree: experimental single-user")
    if _owns_v41_product_download:
        features.append("dspark-k4: experimental single-user")
    if _companion_dspark_pair is not None:
        features.append("lfm-dspark-7-proposals: single-user")
    if features:
        print(f"  Features: {', '.join(features)}")
    print(f"  Model: {args.model}")
    # Store MCP config path for FastAPI startup
    if (
        args.mcp_config
        and not args.enable_dflash
        and not _owns_v41_product_download
        and _companion_dspark_pair is None
    ):
        print(f"MCP config: {args.mcp_config}")
        os.environ["RAPID_MLX_MCP_CONFIG"] = args.mcp_config

    if _owns_v41_product_download:
        from .models.deepseek_v41_native.server import run_server as run_v41_server

        server._sync_config()
        run_v41_server(
            lanes=args.dsv41_lanes,
            model_name=args.model,
            host=args.host,
            port=_resolved_serve_port(args),
            port_explicit=port_explicit_for(args),
            served_model_name=(
                args.served_model_name
                or getattr(args, "_original_alias", None)
                or args.model
            ),
            default_max_tokens=effective_max_tokens,
            cors_origins=cors_origins,
            uvicorn_log_level=uvicorn_log_level,
            no_thinking=args.no_thinking,
            default_reasoning_effort=getattr(args, "default_reasoning_effort", None),
            api_key=server._api_key,
            rate_limit=args.rate_limit,
            max_request_bytes=server._max_request_bytes,
            body_receive_timeout_seconds=server._body_receive_timeout_seconds,
            default_timeout=server._default_timeout,
            max_concurrent_requests=args.max_concurrent_requests,
            cors_policy=server.get_resolved_cors_policy(),
            reasoning_parser_name=args.reasoning_parser,
            **(
                {
                    "flash_1214_paths": _flash_1214_paths,
                    "tool_call_parser": (
                        args.tool_call_parser if args.enable_auto_tool_choice else None
                    ),
                }
                if _v41_flash_1214
                else {}
            ),
        )
        return

    if _serve_companion_dspark_if_requested(
        args,
        server_module=server,
        effective_max_tokens=effective_max_tokens,
        cors_origins=cors_origins,
        uvicorn_log_level=uvicorn_log_level,
    ):
        return  # pragma: no cover - exercised by real-model HTTP qualification

    # The qualified native-MTP path intentionally owns a serial,
    # thread-affine API boundary. It is explicit because that path does not
    # expose the full BatchedEngine feature surface.
    if _serve_native_mtp_if_requested(
        args,
        server_module=server,
        effective_max_tokens=effective_max_tokens,
        cors_origins=cors_origins,
        uvicorn_log_level=uvicorn_log_level,
    ):
        return  # pragma: no cover - exercised by the real-model HTTP dogfood

    if _serve_tensorfold_mtp_if_requested(
        args,
        server_module=server,
        effective_max_tokens=effective_max_tokens,
        cors_origins=cors_origins,
        uvicorn_log_level=uvicorn_log_level,
    ):
        return  # pragma: no cover - exercised by real-model HTTP qualification

    # DFlash owns a dedicated single-user runtime. Fork before constructing
    # BatchedEngine-only cache/TurboQuant/PFlash state so startup output and
    # initialization describe capabilities that actually apply.
    if args.enable_dflash:
        from .model_aliases import resolve_profile

        _dflash_backend = getattr(args, "dflash_backend", None)
        if _dflash_backend == "tensorfold":
            from .speculative.tensorfold_qwen27_server import (
                run_tensorfold_qwen27_server,
            )
        else:
            from .speculative.dflash.server import run_dflash_server

        _alias_name = getattr(args, "_original_alias", None) or args.model
        _profile = getattr(args, "_dflash_profile", None) or resolve_profile(
            _alias_name
        )

        _check_disk_space(args.model, force=getattr(args, "force_disk_check", False))
        _check_memory_capacity(args.model, alias=_alias_name)
        server._sync_config()
        _load_kwargs = _dflash_load_kwargs(args)
        _drafter_repo = _load_kwargs["drafter_repo"]
        _target_revision = _load_kwargs["main_model_revision"]
        _drafter_revision = _load_kwargs["drafter_revision"]
        _dflash_kwargs = dict(
            main_model_repo=(
                args.model
                if _dflash_backend == "tensorfold"
                else (_profile.hf_path if _profile else args.model)
            ),
            main_model_revision=_target_revision,
            drafter_repo=_drafter_repo,
            drafter_revision=_drafter_revision,
            host=args.host,
            port=_resolved_serve_port(args),
            port_explicit=port_explicit_for(args),
            served_model_name=args.served_model_name or _alias_name,
            default_max_tokens=effective_max_tokens,
            cors_origins=cors_origins,
            uvicorn_log_level=uvicorn_log_level,
            no_thinking=args.no_thinking,
            api_key=server._api_key,
            rate_limit=args.rate_limit,
            max_request_bytes=server._max_request_bytes,
            body_receive_timeout_seconds=server._body_receive_timeout_seconds,
            default_timeout=server._default_timeout,
            max_concurrent_requests=args.max_concurrent_requests,
            cors_policy=server.get_resolved_cors_policy(),
            tool_call_parser=(
                args.tool_call_parser if args.enable_auto_tool_choice else None
            ),
            reasoning_parser_name=args.reasoning_parser,
            default_reasoning_effort=getattr(args, "default_reasoning_effort", None),
            experimental_opt_in=getattr(args, "_dflash_experimental", False),
            expected_algorithm=(
                _resolve_dflash_expected_algorithm(_profile, _drafter_repo)
            ),
        )
        if _dflash_backend == "tensorfold":
            from .speculative.tensorfold_families import (
                profile_for,
                run_tensorfold_family_server,
            )

            _dflash_kwargs["tensorfold_lanes"] = getattr(args, "tensorfold_lanes", None)
            _tf_family = profile_for(_alias_name)
            if _tf_family is not None:
                run_tensorfold_family_server(_tf_family, **_dflash_kwargs)
            else:
                run_tensorfold_qwen27_server(
                    enable_prefix_cache=not args.disable_prefix_cache,
                    **_dflash_kwargs,
                )
            return
        run_dflash_server(
            **_load_kwargs,
            host=args.host,
            port=_resolved_serve_port(args),
            port_explicit=port_explicit_for(args),
            served_model_name=args.served_model_name or _alias_name,
            default_max_tokens=effective_max_tokens,
            cors_origins=cors_origins,
            uvicorn_log_level=uvicorn_log_level,
            no_thinking=args.no_thinking,
            api_key=server._api_key,
            rate_limit=args.rate_limit,
            max_request_bytes=server._max_request_bytes,
            body_receive_timeout_seconds=server._body_receive_timeout_seconds,
            default_timeout=server._default_timeout,
            max_concurrent_requests=args.max_concurrent_requests,
            cors_policy=server.get_resolved_cors_policy(),
            tool_call_parser=(
                args.tool_call_parser if args.enable_auto_tool_choice else None
            ),
            reasoning_parser_name=args.reasoning_parser,
            default_reasoning_effort=getattr(args, "default_reasoning_effort", None),
        )
        return

    # Pre-load embedding model if specified.
    #
    # H-08 install guard + D-EMBED-ALIAS alias-resolution + clean
    # ModelNotFoundError wrapping all live in the shared helper so the
    # standalone ``python -m rapid_mlx.server`` entry behaves identically.
    # See :func:`_load_embedding_model_or_exit` for the full contract;
    # F-H08-INCOMPLETE / D-CAPABILITIES already pre-flighted
    # ``require_mlx_embeddings_or_exit`` at the top of ``serve_command``
    # but the helper re-probes defensively so any caller that
    # synthesizes an ``args`` namespace and jumps into the load path
    # still gets the install-hint exit instead of a raw
    # ``ModuleNotFoundError``.
    if args.embedding_model:
        _load_embedding_model_or_exit(args, server.load_embedding_model)
    if getattr(args, "rerank_model", None):
        _load_rerank_model_or_exit(args, server.load_rerank_model)

    # Resolve per-alias TurboQuant default before the mutual-exclusion
    # check below — operator-explicit values still win. The
    # ``turboquant_scheduler_kwargs`` helper is the shared invariant
    # (#969) — ``python -m rapid_mlx.server`` calls the same helper so
    # the two entrypoints can't drift.
    from .turboquant import (
        turboquant_scheduler_kwargs as _turboquant_scheduler_kwargs,  # noqa: F401
    )

    kv_cache_decision, _kv_quant_explicit = resolve_serve_kv_cache(
        args,
        auto_config=auto_config,
        auto_config_resolved=auto_config_resolved,
        resolve_auto_config=resolve_auto_config,
        generative_media_lane=_generative_media_lane,
    )

    from .kv_cache_dtype import KVCacheQuantizationUnsupportedError

    # Build scheduler config
    enable_prefix_cache = args.enable_prefix_cache and not args.disable_prefix_cache

    # #1122: when prefix cache is enabled for a hybrid model and the user
    # did NOT explicitly pass --hybrid-cache-entries, auto-default to 8 so
    # the cache actually stores entries instead of silently dropping them.
    hybrid_cache_user_explicit = "--hybrid-cache-entries" in sys.argv or any(
        a.startswith("--hybrid-cache-entries=") for a in sys.argv
    )
    hybrid_cache_explicit_value = getattr(args, "hybrid_cache_entries", 0)
    if (
        not auto_config_resolved
        and enable_prefix_cache
        and hybrid_cache_explicit_value == 0
        and not hybrid_cache_user_explicit
    ):
        resolve_auto_config(non_fatal=True)
    _hybrid_cache_entries = _resolve_hybrid_cache_entries(
        enable_prefix_cache=enable_prefix_cache,
        explicit_value=hybrid_cache_explicit_value,
        user_set_explicit=hybrid_cache_user_explicit,
        model_name=getattr(args, "_original_alias", None) or args.model,
        model_config=auto_config,
    )
    for _dropped_flag in _legacy_prefix_cache_dropped_flags(args, sys.argv):
        print(f"  Warning: with --no-memory-aware-cache, {_dropped_flag}")
    _prefill_user_set_explicit = bool(
        getattr(args, "_prefill_step_size_explicit", False)
    )
    _prefill_step_size = _resolve_prefill_step_size(
        model_name=getattr(args, "_original_alias", None) or args.model,
        configured=args.prefill_step_size,
        user_set_explicit=_prefill_user_set_explicit,
    )

    # Migration 002 production cutover. The existing policy code above still
    # computes the comparison value during this release; the central resolver
    # records where each value came from and proves exact parity before load.
    _effective_runtime_config = _resolve_cli_effective_runtime_config(
        args=args,
        prefill_step_size=_prefill_step_size,
        prefill_user_set_explicit=_prefill_user_set_explicit,
        enable_prefix_cache=enable_prefix_cache,
        kv_cache_decision=kv_cache_decision,
        kv_quant_explicit=_kv_quant_explicit,
    )
    from .runtime.config_adapter import RuntimeLaunchValues

    _effective_runtime_values = RuntimeLaunchValues.from_effective(
        _effective_runtime_config
    )
    _vision_prefill_token_budget = _resolve_vision_prefill_token_budget(
        configured=getattr(args, "vision_prefill_token_budget", None),
        prefill_step_size=_prefill_step_size,
        prefill_user_set_explicit=_prefill_user_set_explicit,
    )

    # 0.9.13 PR-A codex round-E blocker #2: resolve model_type on the
    # CLI's asyncio thread and thread it down through SchedulerConfig
    # so the engine's model-load-executor dispatch step does not need
    # to re-read ``config.json`` (offline HF cache races vs. the CLI's
    # own read were being collapsed into a silent MTP no-op). Only
    # runs when the operator explicitly asked for MTP through
    # ``--speculative-config``; for the "none" path the field stays
    # None and the engine takes the pre-0.9.13 fallback branch that
    # best-effort re-reads the config on the executor.
    _cli_mtp_model_type = resolve_serve_mtp_model_type(args)

    scheduler_config = SchedulerConfig(
        max_num_seqs=_effective_runtime_values.max_num_seqs,
        max_concurrent_requests=args.max_concurrent_requests,
        mllm_singleton_fastpath=args.mllm_singleton_fastpath,
        mllm_media_prefix_cache=args.mllm_media_prefix_cache,
        prefill_batch_size=args.prefill_batch_size,
        completion_batch_size=args.completion_batch_size,
        scheduling_policy=args.scheduling_policy,
        scheduling_max_deferrals=args.scheduling_max_deferrals,
        shared_prefix_wait_tokens=args.shared_prefix_wait_tokens,
        decode_stall_target_ms=args.decode_stall_target_ms,
        enable_prefix_cache=_effective_runtime_values.enable_prefix_cache,
        prefix_cache_size=args.prefix_cache_size,
        # R15-P1 (task #303): radix-tree prefix-cache index.
        prefix_cache_index=getattr(args, "prefix_cache_index", "radix"),
        prefix_cache_disk_gb=getattr(args, "prefix_cache_disk_gb", 0),
        # Memory-aware cache options
        use_memory_aware_cache=not args.no_memory_aware_cache,
        cache_memory_mb=args.cache_memory_mb,
        cache_memory_percent=_cache_memory_percent(args),
        cache_memory_percent_explicit=args.cache_memory_percent is not None,
        idle_cache_clear_seconds=getattr(args, "idle_cache_clear_seconds", None),
        # #1103/#1122: bounded trim-free hybrid (recurrent-state) prefix reuse.
        # Auto-defaulted to 8 for hybrid models when prefix cache is enabled.
        hybrid_cache_entries=_hybrid_cache_entries,
        # Operator override for the D-METAL-CAP projection; 0 keeps the
        # architecture-aware auto-derivation. Needed by quantized-KV
        # deployments, whose real footprint the fp16 estimate over-states.
        metal_cap_kv_bytes_per_token=getattr(args, "metal_cap_kv_bytes_per_token", 0),
        non_trimmable_exact_prefix_reuse=(
            _hybrid_cache_entries > 0
            and _needs_bounded_trim_free_reuse(
                getattr(args, "_original_alias", None) or args.model,
                model_config=auto_config,
            )
        ),
        # Opt-in prompt-deterministic response cache (exact-match short-circuit).
        response_cache_entries=getattr(args, "response_cache_entries", 0),
        # Paged cache options
        use_paged_cache=args.use_paged_cache,
        paged_cache_block_size=args.paged_cache_block_size,
        max_cache_blocks=args.max_cache_blocks,
        # Prefill step size (chunk size). Must be plumbed here — BatchedEngine
        # reads it off scheduler_config only; the legacy load_model kwarg was
        # accepted but never used. See #400 and the CLI ↔ Config fidelity
        # audit at scripts/audit_cli_config_fidelity.py.
        **serve_acceleration_scheduler_kwargs(
            args,
            prefill_step_size=_effective_runtime_values.prefill_step_size,
            kv_cache_dtype=_effective_runtime_values.kv_cache_dtype,
            kv_quant_explicit=_kv_quant_explicit,
            pflash_config=pflash_config,
            mtp_model_type=_cli_mtp_model_type,
        ),
        vision_prefill_token_budget=_vision_prefill_token_budget,
        vision_min_pixels=getattr(args, "vision_min_pixels", 0),
        vision_max_pixels=getattr(args, "vision_max_pixels", 0),
        # R15-P1 (task #296): disk-backed KV checkpointing. ``0``
        # (default) disables; each snapshot blocks the decode thread for
        # O(context) so the feature is opt-in (#1853). The runtime module
        # guards every hot-path call with ``should_checkpoint`` so the
        # cost when off is one int comparison.
        kv_disk_checkpoint_interval=getattr(args, "kv_disk_checkpoint_interval", 0),
        # D-METAL-CAP: thread the user's --gpu-memory-utilization into
        # SchedulerConfig so the admission gate enforces the same cap
        # that ``mx.set_memory_limit`` only treats as a guideline. The
        # CLI ↔ Config fidelity audit blocks merges where this kwarg
        # exists on SchedulerConfig but is missing at the construction
        # site — without this line, ``--gpu-memory-utilization 0.45``
        # would still set the soft Metal hint but the admission-time
        # check would stay disabled (SchedulerConfig default 0.0),
        # silently recreating the D-METAL-CAP regression. ``None``
        # (auto, #2858) maps to 0.0 here: BatchedEngine resolves the
        # per-model budget after load and engine_core's D-METAL-CAP
        # propagation fills the scheduler config with the RESOLVED
        # utilization, so both enforcement points share one cap.
        gpu_memory_utilization=(
            _effective_runtime_values.gpu_memory_utilization or 0.0
        ),
        allow_context_overcommit=(
            getattr(args, "context_length", None) is not None
            and args.gpu_memory_utilization is None
        ),
    )

    if not _generative_media_lane:
        print("Mode: Continuous batching (for multiple concurrent users)")
    if getattr(args, "spec_decode", "none") == "mtp":
        print(
            (
                "MTP: enabled via --speculative-config, "
                if getattr(args, "_speculative_config_explicit", False)
                else "MTP: enabled automatically for this model, "
            )
            + f"max_k={getattr(args, 'mtp_max_k', 1)}"
            + (
                ""
                if getattr(args, "_speculative_config_explicit", False)
                else " (turn off with --no-spec-decode)"
            )
        )
    if getattr(args, "spec_decode", "none") == "dspark":
        from rapid_mlx.spec_decode.dspark import (
            detect_dspark_metadata,  # pragma: no cover
        )

        metadata = detect_dspark_metadata(args.model)
        if metadata is None:
            print(
                "error: DSpark requires a complete DeepSeek V4 DSpark "
                "checkpoint (3 mtp stages plus Markov heads).",
                file=sys.stderr,
            )
            _serve_usage_exit()
        requested_k = getattr(args, "dspark_num_speculative_tokens", 5)
        if requested_k != metadata.block_size:
            print(
                "error: requested DSpark num_speculative_tokens="
                f"{requested_k} does not match checkpoint block_size="
                f"{metadata.block_size}. Rapid-MLX currently requires the "
                "checkpoint's complete DSpark block.",
                file=sys.stderr,
            )
            _serve_usage_exit()
        print(
            (
                "DSpark: enabled via --speculative-config, "
                if getattr(args, "_speculative_config_explicit", False)
                else "DSpark: enabled automatically for this model, "
            )
            + f"max_k={requested_k}, checkpoint_k={metadata.block_size}"
        )
    # Native Qwen3.5/3.6 MTP via vendored mlx-lm PR #990. The
    # config-only entrypoint is ``--speculative-config '{"method":"mtp"}'``.
    # Boot-time eligibility check fires here so misuse bounces with a clear
    # error instead of discovering the mismatch mid-generation.
    if getattr(args, "spec_decode", "none") == "mtp":
        from rapid_mlx.spec_decode.mtp import (  # pragma: no cover - boot-time path
            MTPEligibility,
            detect_mtp_eligibility,
        )

        # ``_gather_kv_cache_dtype_inputs`` already reads
        # ``config.json`` for the same model the operator passed in;
        # reuse it so a side-loaded HF path or alias path both work.
        try:
            hf_cfg_eligibility, _ = _gather_kv_cache_dtype_inputs(args.model)
        except Exception:  # pragma: no cover — best-effort
            hf_cfg_eligibility = None
        has_sidecar = bool(getattr(args, "mtp_sidecar", None))
        eligibility = detect_mtp_eligibility(
            hf_cfg_eligibility, has_external_sidecar=has_sidecar
        )
        if eligibility is MTPEligibility.NONE:
            if has_sidecar:
                print(
                    "error: MTP speculative-config sidecar is not supported "
                    "for this checkpoint architecture. Native-MTP targets "
                    "must advertise an MTP head in config.json; external "
                    "assistant sidecars are accepted only for explicitly "
                    "qualified target families.",
                    file=sys.stderr,
                )
            else:
                print(
                    "error: MTP speculative-config requires a supported "
                    "checkpoint with mtp_num_hidden_layers >= 1 in "
                    "config.json. Assistant sidecars are not currently "
                    "supported. The loaded model does not qualify.",
                    file=sys.stderr,
                )
            _serve_usage_exit()

        # Codex round-I BLOCKING #3 / round-K BLOCKING #2:
        # reconcile the earlier best-effort CLI-thread config read
        # with the eligibility gate's own read, and thread the
        # resulting model_type down into
        # ``scheduler_config.mtp_model_type``. Extracted into
        # :func:`_apply_mtp_cli_model_type_reconciliation` so a
        # regression test can drive the helper directly instead of
        # reimplementing the logic in the test body (round-K
        # BLOCKING #2 called out that a purely-inline reconciliation
        # block cannot be exercised without spinning up
        # ``serve_command``, which lets the test pass even if the
        # production block is later deleted).
        _apply_mtp_cli_model_type_reconciliation(  # pragma: no cover - serve boundary
            scheduler_config=scheduler_config,
            hf_cfg_eligibility=hf_cfg_eligibility,
            logger=logger,
            requested_depth=int(getattr(scheduler_config, "mtp_max_k", 1)),
            explicit_depth=(
                getattr(
                    getattr(args, "_speculative_config", None),
                    "num_speculative_tokens",
                    None,
                )
                is not None
            ),
        )
        args.mtp_max_k = scheduler_config.mtp_max_k  # pragma: no cover - serve boundary

        sidecar_note = (
            f" +sidecar={getattr(args, 'mtp_sidecar', None)}" if has_sidecar else ""
        )
        print(f"Spec-decode: mtp ({eligibility.value}){sidecar_note}")

    # DFlash is normalized from ``--speculative-config`` near the top of
    # serve_command. By the time we reach here, args.spec_decode is
    # "none" for dflash callers. The speculative.dflash gate at the
    # start of serve_command runs the actual eligibility +
    # drafter-binding checks via the prod bridge.
    if args.suffix_decoding:
        print(
            f"SuffixDecoding: enabled, max_draft={args.suffix_max_draft}, "
            f"max_suffix={args.suffix_max_suffix_len}, "
            f"min_conf={args.suffix_min_confidence}"
        )
    _print_text_lane_runtime_summary(args, enable_prefix_cache, _generative_media_lane)

    # Alias-level unified-memory floor (codex #1069 round 3 [NIT #3]).
    # Fires BEFORE _check_disk_space so the user sees the actionable
    # memory floor warning before downloading the model.
    if _serve_profile is None or _serve_profile.modality != "image-gen":
        _check_alias_min_memory(args.model)

    # Check disk space before downloading model
    _check_disk_space(args.model, force=getattr(args, "force_disk_check", False))

    # Pre-flight memory check — warn (don't abort) if model + working set
    # would push unified memory past the kernel-panic threshold (issue #324).
    _check_memory_capacity(
        args.model,
        alias=getattr(args, "_original_alias", None) or args.model,
    )

    # DDTree fork: same blast-radius boundary as DFlash. It is a
    # speculative-decode mode, but the MVP runs through the external
    # dtree-mlx runtime rather than BatchedEngine.
    if args.enable_ddtree:
        from .speculative.ddtree.server import run_ddtree_server

        _alias_name = getattr(args, "_ddtree_alias_name", None)
        _profile = getattr(args, "_ddtree_profile", None)
        if _alias_name is None or _profile is None:
            _alias_name, _profile = _preflight_ddtree_or_exit(args)
        _drafter_repo = (
            getattr(args, "_ddtree_drafter_repo", None) or _profile.ddtree_draft_model
        )
        _drafter_revision = (
            getattr(args, "_ddtree_drafter_revision", None)
            if getattr(args, "_ddtree_drafter_repo", None) == _drafter_repo
            else None
        ) or (
            _profile.ddtree_draft_revision
            if _drafter_repo == _profile.ddtree_draft_model
            else None
        )
        run_ddtree_server(
            main_model_repo=_profile.hf_path or args.model,
            drafter_repo=_drafter_repo,
            drafter_revision=_drafter_revision,
            speculative_tokens=getattr(args, "_ddtree_speculative_tokens", None)
            or _profile.ddtree_speculative_tokens,
            tree_budget=getattr(args, "_ddtree_tree_budget", None)
            or _profile.ddtree_tree_budget,
            host=args.host,
            port=_resolved_serve_port(args),
            port_explicit=port_explicit_for(args),
            served_model_name=args.served_model_name or _alias_name,
            default_max_tokens=args.max_tokens,
            cors_origins=cors_origins,
            uvicorn_log_level=uvicorn_log_level,
            no_thinking=args.no_thinking,
            api_key=server._api_key,
        )
        return

    # Load model with unified server
    if args.mllm and args.no_mllm:
        print(
            "error: --mllm and --no-mllm are mutually exclusive — "
            "pick one to override auto-detection.",
            file=sys.stderr,
        )
        _serve_usage_exit()
    if getattr(args, "force_hybrid", False) and getattr(args, "no_hybrid", False):
        print(
            "error: --force-hybrid and --no-hybrid are mutually exclusive — "
            "pick one to override auto-detection.",
            file=sys.stderr,
        )
        _serve_usage_exit()
    if getattr(args, "force_spec_decode", False) and getattr(
        args, "no_spec_decode", False
    ):
        print(
            "error: --force-spec-decode and --no-spec-decode are mutually "
            "exclusive — pick one to override auto-detection.",
            file=sys.stderr,
        )
        _serve_usage_exit()
    if getattr(args, "force_openai_harmony_streaming", False) and getattr(
        args, "no_openai_harmony_streaming", False
    ):
        print(
            "error: --force-openai-harmony-streaming and "
            "--no-openai-harmony-streaming are mutually exclusive — pick one "
            "to override the HarmonyStreamingRouter auto-upgrade gate (#516).",
            file=sys.stderr,
        )
        _serve_usage_exit()
    server.configure_model_residency(
        memory_limit_gb=getattr(args, "resident_memory_limit_gb", 0.0),
        idle_ttl_seconds=getattr(args, "resident_model_idle_ttl", 0.0),
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    server.configure_primary_model_lifecycle(
        lazy_load=bool(getattr(args, "lazy_load", False)),
        idle_unload_seconds=getattr(args, "idle_unload_seconds", 0.0),
    )
    try:
        load_model(
            args.model,
            scheduler_config=scheduler_config,
            stream_interval=args.stream_interval,
            max_tokens=effective_max_tokens,
            max_tokens_is_explicit=_max_tokens_is_explicit,
            force_mllm=args.mllm,
            force_text=args.no_mllm,
            gpu_memory_utilization=args.gpu_memory_utilization,
            served_model_name=args.served_model_name,
            force_hybrid=getattr(args, "force_hybrid", False),
            no_hybrid=getattr(args, "no_hybrid", False),
            force_spec_decode=getattr(args, "force_spec_decode", False),
            no_spec_decode=getattr(args, "no_spec_decode", False),
            force_openai_harmony_streaming=getattr(
                args, "force_openai_harmony_streaming", False
            ),
            no_openai_harmony_streaming=getattr(
                args, "no_openai_harmony_streaming", False
            ),
            enable_disk_stream=getattr(args, "disk_stream", False),
            disk_stream_cache_gb=getattr(args, "disk_stream_cache_gb", 1.0),
            adapter_path=getattr(args, "adapter", None),
            loop=(loop_passes, loop_adapter) if loop_passes > 1 else None,
            allow_bundled_loop=allow_bundled_loop,
            loop_adaptive=loop_adaptive,
            effective_runtime_config=_effective_runtime_config,
        )
    except OptionalRuntimeMissing:
        # All optional-runtime failures converge at the serve dispatch below.
        raise
    except KVCacheQuantizationUnsupportedError as e:
        from rapid_mlx.telemetry.server_start import failed

        failed("prepare", exit_reason="usage_error", exc=e)
        # The scheduler/MLLM-lane backstop (#78) rejects an explicit
        # quantized-KV request that the CLI-time resolver could not see (a
        # freshly-downloaded model whose config wasn't readable yet surfaces
        # only once weights load). Surface the SAME actionable error and exit
        # code (2) as the CLI resolver so every serving lane reports the dtype
        # contract identically instead of a generic model-load failure.
        print(f"\n  Error: {e}\n")
        _serve_usage_exit()
    except Exception as e:
        from rapid_mlx.telemetry.server_start import failed

        failed("prepare", exc=e)
        from rapid_mlx.telemetry.model_events import emit_model_serve_failed

        emit_model_serve_failed(
            e,
            engine=getattr(server, "_engine", None),
            alias_or_path=getattr(args, "_original_alias", None) or args.model,
            auto_selected=bool(getattr(args, "_telemetry_auto_selected", False)),
            failure_stage="prepare",
        )
        _print_model_load_error(args, e)
        sys.exit(1)

    # Task #292 / codex r1 BLOCKING defense-in-depth: ``load_model``
    # already invokes ``register_audio_routes_if_enabled`` at its tail.
    # Calling it AGAIN here makes the wire-up explicit at the CLI
    # surface — a future refactor that moves the hook out of
    # ``load_model`` (e.g. into a lifespan event) won't silently drop
    # ``--enable-audio`` for the ``rapid-mlx serve`` path. The helper
    # is idempotent (app-local sentinel) so the second call is a
    # cheap attribute read.
    server.register_audio_routes_if_enabled()

    # Start server
    # Note: Metal shader warmup runs in the FastAPI lifespan hook (server.py).
    # The "Ready:" banner is printed by the Uvicorn startup seam after warmup
    # and bind both complete — printing it here would lie to users who
    # curl immediately and get connection-refused while shaders compile.
    print()
    host_display = "localhost" if args.host == "0.0.0.0" else args.host
    listen_fd = getattr(args, "listen_fd", None)
    print(_serve_startup_message(args))
    # Long-lived launchd/daemon servers have no interactive prompt. Preserve
    # the explicit opt-outs, but leave the passive notice in startup logs.
    from rapid_mlx import update_refresh
    from rapid_mlx._version_check import print_staleness_warning_if_any

    announced = print_staleness_warning_if_any(allow_non_tty=True)
    update_refresh.start(announced=announced)
    print()

    # Stash the source of truth for the post-bind "Ready:" banner —
    # which shape depends on the bind mode:
    #
    #   * Default (host+port): stamp ``bind_host``/``bind_port`` so the
    #     SSOT banner prints ``Ready: http://host:port`` (base URL; the
    #     OpenAI/Anthropic paths are separate rows).
    #   * ``--listen-fd``: stamp ``bind_listen_fd`` instead. The
    #     supervisor's ``getsockname`` is the only honest source for the
    #     address — stamping ``args.host``/``args.port`` here would lie
    #     to log readers (the supervisor might have bound to a different
    #     address). Codex rounds 1+3 PR #696 review.
    from rapid_mlx.config import get_config

    # Always reset BOTH source-of-truth fields before stamping the
    # active branch — the singleton config persists across in-process
    # ``serve_command`` invocations (test harnesses, embedded usage), so
    # a prior host/port stash would otherwise take precedence over a
    # subsequent fd stash (and vice-versa) and the Ready banner would
    # lie about which listener is live. Codex round-4 PR #696 review.
    _cfg = get_config()
    _cfg.bind_host = None
    _cfg.bind_port = None
    _cfg.bind_listen_fd = None
    if listen_fd is None:
        _cfg.bind_host = host_display
        _cfg.bind_port = args.port
    else:
        _cfg.bind_listen_fd = listen_fd

    args._update_notice_shown = announced is not None
    _run_uvicorn(app, args, uvicorn_log_level)
    _hard_exit_after_serve()


def _refuse_bench_submit(args) -> NoReturn:
    """``bench --submit`` no longer uploads anything.

    The legacy board (``/api/benchmarks``) is closed; its old runs are folded
    into the community leaderboard, which only takes ``benchmark run`` +
    ``benchmark share`` results. Like other unsupported flag uses, this is a
    usage error (exit 2) on stderr, before any benchmark work or network call.
    """
    # main() rewrites a catalog alias into its HF path and keeps what the
    # user typed in _original_alias; `benchmark run` takes the alias.
    model = (
        getattr(args, "_original_alias", None)
        or getattr(args, "model", None)
        or "<alias>"
    )
    print(
        "`rapid-mlx bench --submit` no longer submits results; nothing was run "
        "or sent.\n"
        "Share a benchmark with the community benchmark instead:\n"
        f"  rapid-mlx benchmark run {model}\n"
        "  rapid-mlx benchmark share <run-id>\n"
        "Results appear on https://rapidmlx.com/leaderboard",
        file=sys.stderr,
    )
    raise SystemExit(2)


def _run_tier_submit_flow(args) -> int:
    """``rapid-mlx bench <model> --tier <T> --submit`` — PR #5 unification.

    Three-phase pipeline:

    1. Run the requested tier's smoke / harness work through the
       existing HTTP-server-backed dispatcher (``run_tier`` with
       ``return_results=True``). For ``tier='all'`` we pass
       ``skip_speed=True`` because phase 2 will produce the comparable
       speed numbers directly from the engine; running the lightweight
       HTTP-speed probe too would just double-cost the bench AND
       produce a second set of non-comparable numbers next to it.
       For ``tier='speed'`` phase 1 is a no-op — straight to phase 2.
    2. Run the locked B=1 ``run_standardized_bench`` against the same
       model so the schema-required ``buckets`` field carries the
       comparable numbers the community-benchmarks corpus expects.
       This phase IS what plain ``--submit`` (no ``--tier``) has
       always done; the tier kwargs just decorate the payload.
    3. Build the schema-v2 payload and run the standard interactive
       submit flow (consent → write → commit → push → gh pr create).

    Tier-failure handling: if phase 1's smoke probe FAILS, abort
    before phase 2 — there's no point benching a model that can't
    answer "what is 2+2?". A phase 1 harness failure does NOT abort:
    submitting a failure row IS the point of the harness tier (the
    aggregator wants visibility into "this combo doesn't pass the
    gauntlet"), so we proceed and let the payload carry the per-
    adapter failure flags.
    """
    tier = args.tier
    # Validate the tier even though argparse's ``choices=`` should
    # have rejected anything else — a programmatic Namespace (e.g.
    # someone constructing args directly) could bypass argparse, and
    # the previous ``assert`` would be stripped under ``python -O``
    # (Codex PR #623 raised in review). Explicit guard returns 2 with a
    # readable error rather than blowing up later inside the submit
    # flow with a less targeted traceback.
    if tier not in ("smoke", "speed", "harness", "all"):
        print(
            f"  Error: unknown tier {tier!r}; expected one of "
            "smoke / speed / harness / all",
            file=sys.stderr,
        )
        return 2

    # Reject --base-url for the --submit combo (Codex PR #623
    # BLOCKING-1). The community-bench corpus aggregates by
    # (chip, model, version) — every submission MUST reflect the
    # contributor's actual hardware booting their actual model. Two
    # gaps if we allowed --base-url:
    #
    # 1. ``smoke_result.boot_time_ms`` is meaningless when the
    #    server was already up (we didn't measure the user's boot);
    #    the producer would have to invent a ``0.0`` placeholder
    #    that downstream consumers can't distinguish from "machine
    #    boots the model in zero ms" — a misleading row in the DB.
    # 2. Phase 2 runs ``run_standardized_bench`` IN PROCESS against
    #    a freshly-loaded engine, so the buckets numbers would NOT
    #    match the server the user pointed at. We'd publish a
    #    payload labelling itself as the user's setup while the
    #    speed numbers came from a separate engine init.
    #
    # The narrow --tier (no --submit) --base-url path is still
    # supported — that's the gauntlet/release_check use case where
    # we WANT to validate against an already-running server.
    # Belt-and-braces: an active ``RAPID_MLX_HARNESS_PROFILES_FILTER``
    # produces a partial harness payload (only the filtered keys), which
    # would fail the schema-v2 ``required`` set at submission time
    # downstream. The G12 gauntlet path only sets this env when calling
    # ``--tier harness --base-url`` (no --submit) — but a future caller
    # combining ``--submit`` with the filter would silently break here.
    # Refuse loudly instead.
    if os.environ.get("RAPID_MLX_HARNESS_PROFILES_FILTER"):
        print(
            "  Error: --submit is incompatible with "
            "RAPID_MLX_HARNESS_PROFILES_FILTER. The filter scopes the "
            "sweep to a subset of harnesses, producing a payload that "
            "would fail the community-bench schema's required-keys check "
            "(all 5 harnesses must be present). Unset the env var or "
            "drop --submit.",
            file=sys.stderr,
        )
        return 2

    if getattr(args, "base_url", None):
        print(
            "  Error: --base-url is incompatible with --submit. "
            "Community-bench submissions must reflect a fresh boot of "
            "your model on your hardware — smoke_result.boot_time_ms "
            "and the standardized B=1 buckets are both measured "
            "in-process. Drop --base-url and let bench --tier "
            "--submit boot the server itself.",
            file=sys.stderr,
        )
        return 2

    # tier='speed' --submit is the historical --submit path with a
    # new ``tier='speed'`` tag on the payload. No phase 1 needed.
    if tier == "speed":
        return _run_submit_flow(args, tier="speed")

    # Phase 1: run the tier dispatcher to capture smoke/harness data.
    # Speed bucket is intentionally skipped (see docstring); ``run_tier``
    # only honours ``skip_speed`` when tier=='all'.
    from .bench.tier_runner import run_tier

    rc, tier_results = run_tier(
        model=args.model,
        tier=tier,
        base_url=getattr(args, "base_url", None),
        sampled=getattr(args, "sampled", False),
        return_results=True,
        skip_speed=True,
    )
    smoke_result = tier_results.get("smoke_result")
    harness_result = tier_results.get("harness_result")

    # Abort gating. The smoke probe is a hard prerequisite for ANY
    # submission: if the model can't say "4" the speed numbers we'd
    # collect in phase 2 would be misleading at best and a fork-and-
    # burn of the user's compute at worst. Harness failures are
    # surfaced THROUGH the payload (the schema's per-adapter
    # ``passed: false`` carries the signal); we DON'T abort there.
    if tier in ("smoke", "all") and smoke_result is not None:
        if not smoke_result.get("first_prompt_ok", False):
            print(
                "\n  Submission aborted: smoke probe failed. The model "
                "couldn't answer the boot prompt cleanly — submitting "
                "speed/harness numbers from this run would be "
                "misleading. Re-check the model + environment with "
                "`rapid-mlx bench <model> --tier smoke` first.",
                file=sys.stderr,
            )
            return 1

    if tier == "smoke" and smoke_result is None:
        # Phase 1 errored before producing smoke_result (e.g. server
        # boot failure). The exit code from ``run_tier`` is already
        # the right thing to return — don't try to phase 2 without
        # the required smoke_result data.
        print(
            "\n  Submission aborted: smoke phase did not produce a "
            "result (server boot likely failed). Nothing was sent.",
            file=sys.stderr,
        )
        return rc or 1
    if tier == "harness" and harness_result is None:
        print(
            "\n  Submission aborted: harness phase did not produce a "
            "result. Nothing was sent.",
            file=sys.stderr,
        )
        return rc or 1
    if tier == "all" and (smoke_result is None or harness_result is None):
        print(
            "\n  Submission aborted: --tier all did not produce both "
            "smoke and harness results. Nothing was sent.",
            file=sys.stderr,
        )
        return rc or 1

    # Phase 2 + 3 reuse the existing standardized + submit path; the
    # tier kwargs decorate the payload built inside ``_run_submit_flow``.
    return _run_submit_flow(
        args,
        tier=tier,
        smoke_result=smoke_result,
        harness_result=harness_result,
    )


def _run_submit_flow(
    args,
    *,
    tier: str | None = None,
    smoke_result: dict | None = None,
    harness_result: dict | None = None,
) -> int:
    """Execute the standardized B=1 community-bench + PR-open flow.

    Routed-to from ``bench_command`` whenever ``--submit`` is set.
    Kept as a separate function so the freeform bench path stays
    completely untouched — the standardized path imports its own
    deps lazily so that users who never touch ``--submit`` don't pay
    the import cost of the community_bench module.

    PR #5 added the schema-v2 tier-tagging kwargs:

    - ``tier`` — string copied verbatim into the ``tier`` field of the
      payload (``"speed"`` | ``"smoke"`` | ``"harness"`` | ``"all"``).
      ``None`` (the default, used by ``--submit`` without ``--tier``)
      omits the field, preserving byte-for-byte equivalence with the
      v1 ``--submit`` payload shape.
    - ``smoke_result`` / ``harness_result`` — schema-v2 sub-objects
      from the tier dispatcher. The builder enforces the
      tier↔result coupling so passing the wrong combo here ``ValueError``s
      at the payload-build line rather than landing a half-shaped row
      in the submissions corpus.
    """
    import asyncio
    import logging
    from pathlib import Path

    from huggingface_hub.utils import RepositoryNotFoundError

    from .community_bench.hardware import collect as collect_hw
    from .community_bench.hardware import is_apple_silicon
    from .community_bench.local_runner import (
        _ServingBenchmarkAdapter,
        _text_loader_needs_serving_fallback,
        _uses_serving_benchmark_engine,
    )
    from .community_bench.runner import run_standardized_bench
    from .community_bench.submission import (
        build_submission_payload,
        submit_interactive,
    )
    from .engine_core import AsyncEngineCore, EngineConfig
    from .model_aliases import resolve_profile
    from .scheduler import SchedulerConfig

    # Same gemma4 routing fix as ``bench_command``: ``mlx_lm.load`` cannot
    # construct ``gemma4_unified``, so every ``gemma-4-12b-*`` alias failed
    # to load here and could never be submitted to the community corpus.
    from .utils.tokenizer import load_model_with_fallback as load

    logger = logging.getLogger(__name__)

    if not is_apple_silicon():
        print(
            "  Error: --submit only runs on Apple Silicon (arm64 Darwin). "
            "The community database is Apple-Silicon-specific."
        )
        return 2

    # Whitelist gate. ``model.alias`` in the payload is the bucketing
    # key, so we require the user to type the canonical alias *key*
    # rather than a raw HF path — accepting both forms would let a
    # contributor's typo silently shift their submission into a
    # different bucket via the reverse-lookup. (Codex PR #582 BLOCKING:
    # silent alias coercion bypasses the intended "must be a whitelist
    # key" contract.) The GHA validator re-checks the alias against
    # aliases.json, so this guard is layered. ``args._original_alias``
    # holds the user-typed value when the dispatcher resolved an alias
    # to an HF path; if it's absent (HF path passed directly, or any
    # other no-resolution case) we fall back to ``args.model``, which
    # this guard then re-checks for the ``/`` HF-path signature.
    user_typed = getattr(args, "_original_alias", None) or args.model
    if "/" in user_typed:
        print(
            f"  Error: --submit requires the canonical alias key "
            f"(e.g. 'qwen3.5-9b-4bit'), not the resolved HF path "
            f"'{user_typed}'. Run `rapid-mlx models --all` for the whitelist."
        )
        return 2
    profile = resolve_profile(user_typed)
    if profile is None:
        print(
            f"  Error: '{user_typed}' is not a registered alias. "
            f"Only models listed in rapid_mlx/aliases.json can be submitted "
            f"(this keeps the comparison apples-to-apples)."
        )
        print("  Run `rapid-mlx models` to see the full whitelist.")
        return 2
    alias = user_typed
    hf_path = profile.hf_path

    from .community_bench.workspace import benchmark_runtime_readiness

    runtime = benchmark_runtime_readiness(alias, "text_generation")
    if runtime.get("status") == "unavailable":
        print(f"  Error: {runtime.get('message') or 'benchmark runtime unavailable'}")
        return 2

    notes = args.notes or None
    if notes is not None:
        if len(notes) > 200:
            print("  Error: --notes must be <= 200 chars (schema cap).")
            return 2
        # Reject control characters in --notes. Newlines/CR/terminal
        # escapes would land in the PR body, the JSON file, and any
        # future renderer — the schema's free-form ``notes`` field
        # invites contributor commentary, but it does not invite
        # ``\x1b]0;owned\x07`` terminal-title-set sequences.
        # (Codex PR #582 round-7 NIT.)
        if any(ord(c) < 0x20 or ord(c) == 0x7F for c in notes):
            print(
                "  Error: --notes contains control characters; only "
                "printable ASCII/UTF-8 is permitted."
            )
            return 2

    _check_disk_space(hf_path, force=getattr(args, "force_disk_check", False))
    _check_memory_capacity(hf_path, alias=alias)

    # Pre-fetch the model via the R2 mirror (with HF fallback) BEFORE the
    # thread executor spins up. Without this, ``mlx_lm.load`` runs inside
    # the executor and delegates to ``huggingface_hub.snapshot_download``
    # directly, skipping the mirror entirely (bug: --submit diverged from
    # ``serve``/``chat``/``pull`` which all prefetch via the
    # mirror first). Running this in the main thread — before the executor
    # is created — surfaces the mirror's per-file progress lines to the
    # contributor's terminal; if we deferred to the executor, the tqdm
    # bars from a warm cache-miss would race the ``Loading model …`` print
    # below. ``_ensure_model_downloaded`` is a no-op on local paths and on
    # fully-cached repos, and swallows mirror errors gracefully so
    # ``mlx_lm.load`` still falls through to HF when the mirror is
    # unreachable.
    _ensure_model_downloaded(hf_path)

    # ``--sampled`` runs a SECOND submission (with sampling="sampled")
    # in addition to the always-on greedy run. The README contract is
    # "two rows when --sampled is set, one row otherwise" — a previous
    # version replaced greedy with sampled, breaking that contract and
    # silently losing the greedy comparison line. (Codex PR #582
    # round-7 BLOCKING.) Greedy goes first so the contributor can
    # still cancel the sampled half during its consent prompt.
    sampling_modes: list[str] = ["greedy"]
    if getattr(args, "sampled", False):
        sampling_modes.append("sampled")

    async def _run() -> int:
        import concurrent.futures

        from .engine.batched import BatchedEngine
        from .engine_core import _init_mlx_step_thread

        # Load model on the future mlx-step worker thread (#170). mlx-lm
        # 0.31.3+ binds module-level ``generation_stream`` and any
        # auto-default stream to the thread that triggers them. If the
        # model weights or ``mx.compile``-cached graphs are touched on
        # the asyncio loop thread first, every later eval on the step
        # worker raises "There is no Stream(gpu, N) in current thread."
        # Spinning the worker BEFORE load and reusing it for
        # AsyncEngineCore keeps every MLX op on a single owning thread.
        # Mirrors the pattern in ``BatchedEngine._start_llm`` (which is
        # why ``rapid-mlx serve`` works but the unfixed ``bench`` path
        # doesn't).
        print(f"  Loading model {alias} ({hf_path})…")
        use_serving_engine = _uses_serving_benchmark_engine(hf_path)
        model_load_executor = None
        serving_engine = None

        async def stop_serving_engine_safely(engine, context: str) -> None:
            if engine is None:
                return
            try:
                await engine.stop()
            except Exception:
                logger.warning("%s", context, exc_info=True)

        async def start_serving_engine():
            # Architecture-owned text backbones must use the same loader and
            # scheduler as serve/Desktop.
            serving_scheduler = SchedulerConfig(
                max_num_seqs=1,
                max_concurrent_requests=1,
                prefill_batch_size=1,
                completion_batch_size=1,
                enable_prefix_cache=False,
                spec_decode="none",
            )
            candidate = BatchedEngine(
                hf_path,
                scheduler_config=serving_scheduler,
                force_mllm=True,
                profile_name=alias,
            )
            try:
                await candidate.start()
                tokenizer = candidate.tokenizer
            except BaseException:
                await stop_serving_engine_safely(
                    candidate,
                    "failed legacy benchmark cleanup after startup error",
                )
                raise
            return candidate, tokenizer

        try:
            if use_serving_engine:
                serving_engine, tokenizer = await start_serving_engine()
            else:
                model_load_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="mlx-step",
                    initializer=_init_mlx_step_thread,
                )
                try:
                    model, tokenizer = model_load_executor.submit(
                        load, hf_path
                    ).result()
                except (ValueError, ModuleNotFoundError) as exc:
                    if not _text_loader_needs_serving_fallback(exc):
                        raise
                    model_load_executor.shutdown(wait=False, cancel_futures=True)
                    model_load_executor = None
                    serving_engine, tokenizer = await start_serving_engine()
        except (ValueError, ModuleNotFoundError) as e:
            # mlx-lm raises ``ValueError: Model type X not supported`` plus an
            # internal ``ModuleNotFoundError: No module named 'mlx_lm.models.X'``
            # for any architecture it can't import. The Gemma 4 family lives
            # in mlx-vlm (the model classes are vision-aware even for the
            # text-only checkpoints), so a bare ``pip install rapid-mlx``
            # without the ``[vision]`` extras hits this every time. The
            # ``gemma-4-*`` aliases are still in the served catalog (no
            # recommendation surface points at them anymore, but
            # ``rapid-mlx models`` lists them), so anyone picking one on
            # a base install would otherwise see a raw traceback and
            # conclude the model is broken — translate to an actionable
            # hint. Placed BEFORE
            # the broader ``OSError`` clause so a future maintainer can't
            # accidentally make the broad branch swallow it (Codex PR
            # #600 round-1 BLOCKING).
            msg = str(e)
            needs_vision = (
                "gemma4_unified" in msg
                or "gemma4" in msg
                or "mlx_vlm" in msg
                or "mlx-vlm" in msg
            )
            if needs_vision:
                print()
                print(
                    "  Error: this model needs the vision runtime (Gemma 4 "
                    "architecture classes live in mlx-vlm), which ships with "
                    "rapid-mlx but is missing from this environment."
                )
                print("  Repair the install and re-run:")
                print()
                print("   ", optional_extra_repair_command("vision"))
                print()
                print(
                    "  Or restore only the model classes (text inference, "
                    "no torch/cv2):"
                )
                # Match the validated runtime used by the vision extra and
                # packaged app so every recovery path installs the same lane.
                from rapid_mlx.connect import package_install_command

                print("   ", package_install_command("mlx-vlm==0.7.2", no_deps=True))
                print()
            else:
                print(f"  Error loading model: {e}")
            if model_load_executor is not None:
                model_load_executor.shutdown(wait=False)
            await stop_serving_engine_safely(
                serving_engine,
                "failed legacy benchmark cleanup after model load error",
            )
            return 2
        except (RepositoryNotFoundError, OSError, RuntimeError) as e:
            print(f"  Error loading model: {e}")
            if model_load_executor is not None:
                model_load_executor.shutdown(wait=False)
            await stop_serving_engine_safely(
                serving_engine,
                "failed legacy benchmark cleanup after model load error",
            )
            return 2

        # Standardized config: B=1, no batching, prefix-cache off so the
        # numbers reflect cold prefill on each round (which is what the
        # tg/pp metrics are supposed to measure).
        # The spec-decode arm is the ONE comparability knob --submit lets the
        # caller move, because the whole point of the A/B is to measure it.
        # Everything else stays locked.
        _arm = getattr(args, "spec_decode", "none") or "none"
        scheduler_config = SchedulerConfig(
            max_num_seqs=1,
            max_concurrent_requests=1,
            prefill_batch_size=1,
            completion_batch_size=1,
            enable_prefix_cache=False,
            spec_decode=_arm,
        )
        engine_config = EngineConfig(
            model_name=hf_path,
            scheduler_config=scheduler_config,
        )
        _spec_payload = (
            None
            if _arm == "none"
            else {
                "method": _arm,
                "num_speculative_tokens": getattr(scheduler_config, "mtp_max_k", None),
            }
        )
        import re as _re

        _run_group = getattr(args, "run_group", None) or None
        if _run_group is not None and not _re.fullmatch(r"[0-9a-f]{12}", _run_group):
            print(
                "  Error: --run-group must be exactly 12 lowercase hex chars "
                f"(got {_run_group!r}). Generate one with: "
                "python3 -c 'import secrets;print(secrets.token_hex(6))'"
            )
            return 2

        print("  Collecting hardware fingerprint…")
        hardware, software = collect_hw()
        print(
            f"    chip={hardware.chip}, ram={hardware.ram_gb} GB, "
            f"cpu_cores={hardware.cpu_cores}, gpu_cores={hardware.gpu_cores}"
        )
        print(
            f"    macos={software.macos}, rapid_mlx={software.rapid_mlx}, "
            f"mlx={software.mlx}, python={software.python}"
        )

        repo_root = Path(args.repo_root) if args.repo_root else Path.cwd()
        # Pass the EXISTING executor to AsyncEngineCore so the engine
        # loop, BatchGenerator construction, and every forward pass run
        # on the same thread that owns the model weights.
        engine_context = (
            _ServingBenchmarkAdapter(serving_engine)
            if serving_engine is not None
            else AsyncEngineCore(
                model, tokenizer, engine_config, executor=model_load_executor
            )
        )
        try:
            async with engine_context as engine:
                for mode in sampling_modes:
                    print(
                        f"  Running standardized bench "
                        f"(sampling={mode}, 2 buckets × 5 rounds + 1 warmup)…"
                    )
                    try:
                        bench = await run_standardized_bench(
                            engine, tokenizer, sampling=mode
                        )
                    except RuntimeError as exc:
                        # Friendly surface for the bench's "exactly N tokens"
                        # guard. As of #567's fix this branch is engine-bug
                        # territory (sampling sets ``ignore_eos=True`` so the
                        # model's EOS shouldn't fire); previously it blamed
                        # the user's model alias. Print a clear summary so
                        # contributors aren't dumped into a raw traceback.
                        msg = str(exc)
                        if "standardized bench requires exactly" in msg:
                            print()
                            print(
                                "  Bench round aborted (engine bug — NOT your model's fault):"
                            )
                            for line in msg.split(". "):
                                line = line.strip()
                                if line:
                                    print(f"    {line}")
                            print()
                            return 1
                        raise

                    print(
                        f"    short: decode={bench.short.decode_stat['median']:.2f} tok/s, "
                        f"prefill={bench.short.prefill_stat['median']:.2f} tok/s, "
                        f"ttft={bench.short.ttft_stat['median']:.1f} ms"
                    )
                    print(
                        f"    long:  decode={bench.long.decode_stat['median']:.2f} tok/s, "
                        f"prefill={bench.long.prefill_stat['median']:.2f} tok/s, "
                        f"ttft={bench.long.ttft_stat['median']:.1f} ms"
                    )

                    payload = build_submission_payload(
                        hardware=hardware,
                        software=software,
                        alias=alias,
                        hf_path=hf_path,
                        bench=bench,
                        notes=notes,
                        # v2 tier-tagging: pass through only when the caller
                        # supplied them. The builder validates the tier ↔
                        # smoke_result/harness_result coupling — passing
                        # ``smoke_result`` for ``tier=speed`` would
                        # ``ValueError`` here rather than land a half-shaped
                        # row in the corpus.
                        tier=tier,
                        smoke_result=smoke_result,
                        harness_result=harness_result,
                        spec_decode=_spec_payload,
                        run_group=_run_group,
                    )
                    rc = submit_interactive(payload, repo_root)
                    if rc != 0:
                        # Setup error (not a "user said no") — bail out
                        # before kicking off the second submission so the
                        # contributor sees the failure clearly.
                        return rc
        finally:
            await stop_serving_engine_safely(
                serving_engine,
                "legacy benchmark serving-engine shutdown failed",
            )
        return 0

    return asyncio.run(_run())


def bench_command(args):
    """Run benchmark."""
    import asyncio
    import time

    # First thing, before the compat shim, the staleness check and any
    # benchmark or network work.
    if getattr(args, "submit", False):
        _refuse_bench_submit(args)

    # Install the MLX hardware-compat shim BEFORE `from mlx_lm import load`.
    # `mlx_lm/__init__.py` re-exports from `mlx_lm.generate`, which captures
    # `mx.new_thread_local_stream(mx.default_device())` at module-import time;
    # on M5 single-stream GPUs that stream is unusable (#404). Bench is a
    # separate entry point from `serve` so it doesn't inherit the
    # scheduler-side install — wire the shim here directly. Idempotent, no-op
    # on hardware where the original API works.
    from . import _mlx_compat as _mlx_compat

    _mlx_compat.install()

    # Always surface the staleness nudge before any bench work, matching
    # the serve/models pattern. bench has no ``--json`` form, so there is
    # no machine-readable mode whose stderr must stay clean (the models
    # ``--json`` skip lives in its own call site above).
    if not getattr(args, "json", False):
        from rapid_mlx._version_check import print_staleness_warning_if_any

        print_staleness_warning_if_any()

    # --tier routes through the user-facing tier dispatcher (PR #2 of
    # the bench-consolidation series). PR #5 unified --tier with
    # --submit: when both flags are set the dispatcher runs the
    # requested smoke/harness work for the schema-v2 sub-objects and
    # ALSO runs the locked B=1 ``run_standardized_bench`` so the
    # required ``buckets`` field carries comparable numbers (the
    # lightweight tier-speed probe is NEVER submitted — its results
    # aren't apples-to-apples with the community DB).
    if getattr(args, "tier", None) and not getattr(args, "base_url", None):
        from .models.deepseek_v41_native.artifacts_1214 import is_flash_1214

        if is_flash_1214(args.model):
            # Tier runs start a server per stage and restart it after a
            # failure. Fetch here, once, so the admitted download is spent in
            # this process and every server it starts is admitted nothing.
            _prefetch_flash_1214(
                force_disk_check=getattr(args, "force_disk_check", False)
            )

    if getattr(args, "tier", None) and getattr(args, "submit", False):
        sys.exit(_run_tier_submit_flow(args))

    if getattr(args, "tier", None):
        from .bench.tier_runner import run_tier

        sys.exit(
            run_tier(
                model=args.model,
                tier=args.tier,
                base_url=getattr(args, "base_url", None),
                sampled=getattr(args, "sampled", False),
            )
        )

    # --submit routes through the standardized community-bench runner,
    # which locks the comparability knobs the freeform path exposes.
    # Keep the branch high in this function so the rest of bench_command
    # doesn't accidentally read --submit-only args.
    if getattr(args, "submit", False):
        sys.exit(_run_submit_flow(args))

    # Use the SAME loader ``serve`` uses, not the bare ``mlx_lm.load``.
    # ``mlx_lm`` has no ``gemma4_unified`` architecture (the model classes
    # live in mlx-vlm), so a bare ``load`` raises "Model type
    # gemma4_unified not supported" for EVERY ``gemma-4-12b-*`` alias and
    # bench can never run them — even though ``serve`` runs them fine.
    # ``load_model_with_fallback`` carries the gemma4 router (plus the
    # vendored-arch and tokenizer-fallback routes) and calls
    # ``validate_local_model_file`` internally.
    from .engine_core import AsyncEngineCore, EngineConfig
    from .pflash import resolve_pflash_config as _pflash_resolve_config
    from .pflash import validate_model_support as _bench_pflash_validate
    from .request import SamplingParams
    from .scheduler import SchedulerConfig
    from .utils.model_file_guard import validate_local_model_file
    from .utils.tokenizer import load_model_with_fallback as load

    _check_disk_space(args.model, force=getattr(args, "force_disk_check", False))
    _check_memory_capacity(
        args.model,
        alias=getattr(args, "_original_alias", None) or args.model,
    )

    # Pre-fetch the model via the R2 mirror (with HF fallback) BEFORE the
    # heavy bench boot. Without this, ``bench`` falls into ``mlx_lm.load``
    # → ``huggingface_hub.snapshot_download`` directly and skips the
    # mirror entirely, wasting the user's bandwidth and hitting HF rate
    # limits (bug: bench diverged from ``serve``/``chat``/``pull``
    # which all prefetch via the mirror first).
    # ``_ensure_model_downloaded`` is a no-op on local paths and on
    # fully-cached repos and swallows mirror errors gracefully (mlx_lm.load
    # falls through to HF), so this is safe on the warm path and when
    # the mirror is unreachable.
    _ensure_model_downloaded(
        args.model,
        **_automatic_mtp_prefetch_options(args),
    )

    # Handle prefix cache flags
    enable_prefix_cache = args.enable_prefix_cache and not args.disable_prefix_cache

    # PFlash for the bench command — same default as serve: ``off`` for
    # every alias unless the user explicitly opts in. Resolves before
    # config_from_args so the
    # validate path sees the final mode, then runs the MLLM-rejection
    # gate ``serve``/``server.py`` already enforce (codex r3 BLOCKING:
    # bench previously skipped this check, so ``rapid-mlx bench
    # --pflash always <mllm-alias>`` would admit a combo PFlash
    # explicitly rejects elsewhere).
    # ``bench`` has no MLLM/continuous-batching lane: it ALWAYS loads the text
    # model via ``mlx_lm.load`` and drives ``AsyncEngineCore`` with it (see
    # ``run_benchmark`` below — there is no ``force_text``/``force_mllm`` engine
    # surface here the way ``serve``'s ``BatchedEngine`` has). So the effective
    # bench lane is text for EVERY model, hybrid or not — there is no MLLM lane
    # here for which PFlash would be unavailable. PFlash defaulting AND
    # validation therefore use ``is_mllm=False`` unconditionally: an ordinary
    # (non-hybrid) VLM resolves to ``is_mllm=True`` on the serve path, but here
    # that would wrongly reject PFlash options as if an MLLM lane were in use
    # (#352 dogfood P1-②; codex NIT #1178). We still resolve the lane to surface
    # the hybrid auto-downgrade for lane attribution, and to keep a future
    # reader from "fixing" this by wiring an MLLM lane that would crash on the
    # hybrid backbone (GatedDeltaNet vs BatchKVCache, GH #352).
    from .api.utils import resolve_serving_lane as _bench_resolve_serving_lane

    _, _bench_auto_text_fallback = _bench_resolve_serving_lane(
        args.model,
        force_mllm=getattr(args, "mllm", False),
        force_text=getattr(args, "no_mllm", False),
    )
    if _bench_auto_text_fallback:
        print(
            f"Note: {args.model!r} is a hybrid VLM — benching on the text-only "
            "mlx-lm lane, matching 'serve' auto-downgrade (#352)."
        )
    # Same shared wiring as serve: resolve mode + per-alias keep_ratio override
    # and build the config, so bench measures the SAME effective PFlash config
    # serve would run. is_multimodal=False — bench has no MLLM lane (see above).
    try:
        bench_pflash_config = _pflash_resolve_config(
            args, model_name=args.model, is_multimodal=False
        )
        _bench_pflash_validate(
            bench_pflash_config,
            model_name=args.model,
            is_mllm=False,
        )
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    async def run_benchmark():
        print(f"Loading model: {args.model}")
        try:
            validate_local_model_file(args.model)
            # Load the weights ON the mlx-step worker (created + explained at
            # the ``bench_command`` call site below) and reuse that worker for
            # AsyncEngineCore. mlx-lm 0.31.3+ binds the generation stream to
            # whichever thread first touches MLX, so loading here — on the same
            # worker the engine later steps on — is what keeps the first batch
            # step from raising "There is no Stream(gpu, N) in current thread"
            # (which aborts every request and reports 0.00 tok/s).
            if getattr(args, "disk_stream", False):
                # --disk-stream: load lazily (routed-expert weights never
                # materialized) and patch the MoE blocks to stream them
                # from disk before this model reaches AsyncEngineCore.
                # Same helper `serve` uses, run on this SAME mlx-step
                # worker (#170 stream-ownership requirement above).
                from .engine.batched import _load_lazy_and_install_disk_stream

                model, tokenizer = model_load_executor.submit(
                    _load_lazy_and_install_disk_stream,
                    args.model,
                    {},
                    getattr(args, "disk_stream_cache_gb", 1.0),
                ).result()
            else:
                model, tokenizer = model_load_executor.submit(load, args.model).result()
        except Exception as e:
            from rapid_mlx.telemetry.model_events import emit_model_serve_failed

            emit_model_serve_failed(
                e,
                alias_or_path=getattr(args, "_original_alias", None) or args.model,
                auto_selected=bool(getattr(args, "_telemetry_auto_selected", False)),
                failure_stage="prepare",
            )
            _print_model_load_error(args, e)
            sys.exit(1)

        from rapid_mlx.telemetry.model_events import emit_model_served

        emit_model_served(
            None,
            getattr(args, "_original_alias", None) or args.model,
            bool(getattr(args, "_telemetry_auto_selected", False)),
        )

        scheduler_config = SchedulerConfig(
            max_num_seqs=args.max_num_seqs,
            max_concurrent_requests=getattr(args, "max_concurrent_requests", 256),
            prefill_batch_size=args.prefill_batch_size,
            completion_batch_size=args.completion_batch_size,
            enable_prefix_cache=enable_prefix_cache,
            prefix_cache_size=args.prefix_cache_size,
            # R15-P1 (task #303): radix-tree prefix-cache index. Same
            # default as the main serve path so benches reflect the
            # production index choice.
            prefix_cache_index=getattr(args, "prefix_cache_index", "radix"),
            # Memory-aware cache options
            use_memory_aware_cache=not args.no_memory_aware_cache,
            cache_memory_mb=args.cache_memory_mb,
            cache_memory_percent=_cache_memory_percent(args),
            cache_memory_percent_explicit=args.cache_memory_percent is not None,
            # #1103: bounded trim-free hybrid (recurrent-state) prefix reuse.
            # Bench path mirrors serve so hybrid-reuse effects show up in
            # `rapid-mlx bench` numbers too.
            hybrid_cache_entries=getattr(args, "hybrid_cache_entries", 0),
            # The prompt-deterministic response cache is a chat/serve
            # feature — its lookup/store logic lives only in the chat route
            # (rapid_mlx/routes/chat.py), and `rapid-mlx bench` never consumes
            # it. The bench parser therefore does not expose
            # --response-cache-entries; SchedulerConfig defaults it to 0 here,
            # leaving bench semantics unchanged.
            # Paged cache options
            use_paged_cache=args.use_paged_cache,
            paged_cache_block_size=args.paged_cache_block_size,
            max_cache_blocks=args.max_cache_blocks,
            # KV cache quantization
            kv_cache_quantization=args.kv_cache_quantization,
            kv_cache_quantization_bits=args.kv_cache_quantization_bits,
            kv_cache_quantization_group_size=args.kv_cache_quantization_group_size,
            kv_cache_min_quantize_tokens=args.kv_cache_min_quantize_tokens,
            # R15-P1 (task #296): disk-backed KV checkpointing. Bench
            # path mirrors serve (0 = off by default, #1853) so a
            # regression in the boundary trigger surfaces in
            # `rapid-mlx bench` numbers too.
            kv_disk_checkpoint_interval=getattr(args, "kv_disk_checkpoint_interval", 0),
            # PFlash long-prompt compression (#287)
            pflash_config=bench_pflash_config,
        )
        engine_config = EngineConfig(
            model_name=args.model,
            scheduler_config=scheduler_config,
        )

        if args.use_paged_cache:
            print(
                f"Paged cache requested: block_size={args.paged_cache_block_size}, "
                f"max_blocks={args.max_cache_blocks} (validated at engine startup)"
            )

        # Generate prompts
        prompts = [
            f"Write a short poem about {topic}."
            for topic in [
                "nature",
                "love",
                "technology",
                "space",
                "music",
                "art",
                "science",
                "history",
                "food",
                "travel",
            ][: args.num_prompts]
        ]
        # Prepend a deterministic long context when the user asks for
        # one — primarily for PFlash TTFT replication runs (#287).
        long_prompt_tokens = getattr(args, "long_prompt_tokens", 0)
        long_context = _build_benchmark_context(long_prompt_tokens)
        if long_context:
            prompts = [
                f"{long_context}\n\nUser request:\n{prompt}" for prompt in prompts
            ]

        params = SamplingParams(
            max_tokens=args.max_tokens,
            temperature=0.7,
        )

        print(
            f"\nRunning benchmark with {len(prompts)} prompts, max_tokens={args.max_tokens}"
        )
        if long_prompt_tokens > 0:
            print(f"Long prompt target: ~{long_prompt_tokens} tokens")
        print("-" * 50)

        total_prompt_tokens = 0
        total_completion_tokens = 0

        # Reuse the model-load worker as the engine's mlx-step thread so
        # weights + forward passes + cache state stay on one owning thread
        # (see the load-executor comment above).
        async with AsyncEngineCore(
            model, tokenizer, engine_config, executor=model_load_executor
        ) as engine:
            await asyncio.sleep(0.1)  # Warm up

            start_time = time.perf_counter()

            # Add all requests
            request_ids = []
            for prompt in prompts:
                rid = await engine.add_request(prompt, params)
                request_ids.append(rid)

            # Collect all outputs
            async def get_output(rid):
                async for out in engine.stream_outputs(rid, timeout=120):
                    if out.finished:
                        return out
                return None

            results = await asyncio.gather(*[get_output(r) for r in request_ids])

            total_time = time.perf_counter() - start_time

        # Calculate stats
        for r in results:
            if r:
                total_prompt_tokens += r.prompt_tokens
                total_completion_tokens += r.completion_tokens

        total_tokens = total_prompt_tokens + total_completion_tokens

        print("\nResults:")
        print(f"  Total time: {total_time:.2f}s")
        print(f"  Prompts: {len(prompts)}")
        print(f"  Prompts/second: {len(prompts) / total_time:.2f}")
        print(f"  Total prompt tokens: {total_prompt_tokens}")
        print(f"  Total completion tokens: {total_completion_tokens}")
        print(f"  Total tokens: {total_tokens}")
        print(f"  Tokens/second: {total_completion_tokens / total_time:.2f}")
        print(f"  Throughput: {total_tokens / total_time:.2f} tok/s")

    import concurrent.futures

    from .engine_core import _init_mlx_step_thread

    # Create the single mlx-step worker BEFORE loading weights and reuse it
    # for AsyncEngineCore so weights + forward passes + cache state all live
    # on one owning thread (#170). mlx-lm 0.31.3+ binds the module-level
    # generation stream to whichever thread first touches MLX; loading on the
    # main thread and generating on the engine worker raises "There is no
    # Stream(gpu, N) in current thread" on the first batch step → every
    # request aborts → the run silently reports 0.00 tok/s (the app's "Speed
    # on this Mac" card then shows a confident, wrong zero). Mirrors the
    # proven ``bench --submit`` path (``_run``) and ``BatchedEngine._start_llm``
    # — the exact reason ``serve``/``chat`` work and this freeform path did not.
    model_load_executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="mlx-step",
        initializer=_init_mlx_step_thread,
    )
    interrupted = False
    try:
        asyncio.run(run_benchmark())
    except KeyboardInterrupt:
        interrupted = True
        raise
    finally:
        # Caller-supplied executors are NOT owned or shut down by
        # AsyncEngineCore.stop(), so reap the worker here on every exit path.
        # On a normal or load-error (sys.exit) exit the worker is idle — the
        # engine closed its BatchGenerator on it during stop(), or the load
        # future already finished — so this join returns immediately.
        # ``cancel_futures`` drops any still-queued (never-started) work.
        #
        # Ctrl-C landing INSIDE the native ``load`` (an uninterruptible mlx
        # weight read) is a known, inherent limitation, NOT a regression from
        # this change: pre-PR this path loaded on the MAIN thread, equally
        # uninterruptible, so exit already blocked until the read finished.
        # ``wait=False`` here just avoids re-blocking in this ``finally``;
        # concurrent.futures' atexit hook still joins the non-daemon worker at
        # interpreter shutdown, so the wall-clock is unchanged either way and
        # no GPU work ever escapes the process. Truly aborting a native load
        # mid-read would need ``os._exit`` and risk leaving Metal state dirty
        # — not worth it for a benchmark command.
        model_load_executor.shutdown(wait=not interrupted, cancel_futures=True)


def _format_bytes(n: int) -> str:
    """Render decimal byte sizes matching the catalog and download gate.

    Returns ``"0 B"`` for zero or negative values.
    """
    if n <= 0:
        return "0 B"
    from rapid_mlx._download_gate import _format_size

    return _format_size(n)


def _dir_size_bytes(path: str) -> int:
    """Bytes of the distinct files under ``path``, each counted once.

    The HF cache keeps one copy of every model file under
    ``blobs/<sha>`` and references it from ``snapshots/<rev>/<file>``.
    Counting both sides tallies the same bytes twice, plus once more for
    every extra cached revision, so a 7.9 GB model was reported as
    15.9 GiB in ``ls --cached`` and in the macOS app's Settings → Models
    panel. That number is what tells a user how much disk deleting the
    model would free, so being 2x off is a lie — and it disagreed with
    ``rapid-mlx rm``, which gets its figure from
    ``huggingface_hub``'s own (correct) ``size_on_disk``.

    Two rules keep the count honest:

    * Only regular files are measured. Symlinks found during the walk
      are skipped, not followed: their bytes live somewhere else and a
      snapshot link is just a second name for a blob already counted.
      A dangling link therefore costs nothing and raises nothing, and
      a link cannot be descended into, so the walk neither loops nor
      leaves the tree it was pointed at.
    * One exception: a direct child of ``<repo>/blobs/`` that links into
      the hub-wide shared store (``<hub>/blobs/<xx>/<sha256>``, used by
      huggingface_hub 1.x to deduplicate Xet files across repos) is
      followed and counted, because that store is where the repo's bytes
      actually live. Skipping it made ``ls`` report Kokoro as 38 KB.
      Like ``CachedRepoInfo.size_on_disk``, a shared blob is attributed
      to every repo that references it. Any other link stays skipped.
    * Files are deduped by ``(st_dev, st_ino)``, so a hardlinked layout
      (``cp -al`` cache clones, restored CI caches, older hub versions)
      and a blob shared by several revisions each contribute once. When
      the hub genuinely *copies* a blob into a snapshot instead of
      linking it, the two copies have distinct inodes and are counted
      twice — which is right, because they really do occupy twice the
      disk.

    Deduping by identity rather than by the ``blobs``/``snapshots``
    directory names is deliberate: the name-based shortcut breaks on
    hardlinked caches and on directories holding several revisions.
    ``HFCacheByteMonitor.directoryByteCount`` in the macOS app takes the
    same approach via ``fileResourceIdentifierKey``, so the two agree on
    the same directory up to allocation granularity: this sums logical
    ``st_size``, the Swift side sums allocated blocks, so every file
    differs a little through block rounding and sparse or compressed
    files can differ a lot (model weights are neither). ``st_size`` is
    also the quantity ``huggingface_hub`` reports as
    ``CachedRepoInfo.size_on_disk``, which is what ``rapid-mlx rm``
    already prints — matching it makes the two surfaces agree.

    ``path`` itself is resolved through symlinks before the walk starts:
    it names the directory the caller wants measured, so a relocated
    cache entry reports its real contents rather than 0, which would be
    a fresh lie in the same column. Callers pass a
    ``models--<org>--<repo>`` cache root (or any plain directory of real
    files), never a bare ``snapshots/<rev>`` — that subtree owns no
    bytes of its own, and sizing one is ``_snapshot_size_bytes``' job.

    Missing or unreadable paths report 0 rather than raising: this feeds
    a listing, not a decision. For the same reason the walk is not
    hardened against another process swapping a subdirectory for a
    symlink between the moment it is queued and the moment it is
    scanned. Racing that window inflates a number in a table the user
    asked for about their own cache; anyone able to run it can rewrite
    the weights outright. Descriptor-relative traversal
    (``O_DIRECTORY | O_NOFOLLOW`` plus ``dir_fd``) would close it and is
    not worth the fd bookkeeping here.
    """
    import re

    total = 0
    seen: set[tuple[int, int]] = set()
    # Resolve once, up front, so the walk starts inside a real directory
    # and every subdirectory below is reached without crossing a link.
    try:
        root = os.path.realpath(path)
        shared_stores = {
            os.path.realpath(os.path.join(os.path.dirname(repo_root), "blobs"))
            for repo_root in (root, os.path.abspath(path))
        }
    except OSError:
        return 0
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            # Vanished mid-walk, or a directory we may not read.
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
                    continue
                shared_blob = False
                if current == os.path.join(root, "blobs") and entry.is_symlink():
                    target = os.path.realpath(entry.path)
                    name = os.path.basename(target)
                    prefix = os.path.dirname(target)
                    shared_blob = (
                        re.fullmatch(r"[0-9a-f]{64}", name) is not None
                        and os.path.basename(prefix) == name[:2]
                        and os.path.dirname(prefix) in shared_stores
                    )
                if not entry.is_file(follow_symlinks=shared_blob):
                    continue
                st = entry.stat(follow_symlinks=shared_blob)
            except OSError:
                continue
            # A few network/FUSE mounts report ``st_ino == 0`` for every
            # file. Deduping on that would collapse the whole tree into
            # a single file, so fall back to counting each entry.
            if st.st_ino:
                key = (st.st_dev, st.st_ino)
                if key in seen:
                    continue
                seen.add(key)
            total += st.st_size
    return total


_RELOCATED_CACHE_SCAN_TIMEOUT_SECONDS = 2.0


def _scan_relocated_hf_cache_entries(
    entries: list[tuple[int, str, str]],
) -> dict[int, tuple[str, int, float]]:
    """Inspect relocated HF cache entries without letting a bad mount hang ``ls``.

    A cache root symlink is a supported way to keep large models on an external
    volume, so healthy links must still report their real size.  ``stat`` and
    ``scandir`` have no useful Python-level timeout, though: an unavailable USB,
    network, or FUSE mount can otherwise block ``rapid-mlx models --cached`` and
    the desktop app's model inventory forever.

    Run all relocated roots concurrently under one shared deadline.  Workers are
    daemon threads because a kernel-blocked filesystem call cannot be cancelled;
    this matches the bounded-call strategy used by ``_download_gate``.  Entries
    that miss the deadline are omitted from this inventory pass, rather than
    retained with a fake zero-byte size (or probed again by the runnability
    check).  Plain local cache directories stay on the exact synchronous path.
    """
    import logging
    import threading
    import time

    jobs: list[tuple[int, str, threading.Event, list[tuple[str, int, float]]]] = []

    def inspect(
        repo: str,
        full: str,
        done: threading.Event,
        result: list[tuple[str, int, float]],
    ) -> None:
        try:
            try:
                mtime = os.path.getmtime(full)
            except OSError:
                mtime = 0.0
            result.append((repo, _dir_size_bytes(full), mtime))
        finally:
            done.set()

    for index, repo, full in entries:
        done = threading.Event()
        result: list[tuple[str, int, float]] = []
        jobs.append((index, repo, done, result))
        threading.Thread(
            target=inspect,
            args=(repo, full, done, result),
            name=f"rapid-mlx-cache-scan-{index}",
            daemon=True,
        ).start()

    deadline = time.monotonic() + _RELOCATED_CACHE_SCAN_TIMEOUT_SECONDS
    for _index, _repo, done, _result in jobs:
        done.wait(max(0.0, deadline - time.monotonic()))

    completed: dict[int, tuple[str, int, float]] = {}
    skipped: list[str] = []
    for index, repo, done, result in jobs:
        if done.is_set() and result:
            completed[index] = result[0]
        else:
            skipped.append(repo)
    if skipped:
        logging.getLogger(__name__).warning(
            "Skipped %d relocated cache entr%s that did not respond within %.1fs: %s",
            len(skipped),
            "y" if len(skipped) == 1 else "ies",
            _RELOCATED_CACHE_SCAN_TIMEOUT_SECONDS,
            ", ".join(skipped),
        )
    return completed


def _scan_hf_cache_models() -> list[tuple[str, int, float]]:
    """Return ``[(hf_repo, size_bytes, last_modified_epoch), ...]`` for every
    ``models--<org>--<name>`` directory in the HF cache.

    Empty list when the cache dir doesn't exist (fresh install) or has no
    model entries (e.g. only datasets were downloaded). Datasets/spaces
    (``datasets--*``, ``spaces--*``) are deliberately skipped.
    """
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except Exception:
        HF_HUB_CACHE = os.path.expanduser("~/.cache/huggingface/hub")
    # isdir() suppresses EPERM/EACCES, which makes denied removable-volume
    # access look like an empty cache to Desktop. Enumerate directly so callers
    # can surface permission failures; only a missing/non-directory cache is empty.
    try:
        names = os.listdir(HF_HUB_CACHE)
    except (FileNotFoundError, NotADirectoryError):
        return []
    rows_by_index: dict[int, tuple[str, int, float]] = {}
    relocated: list[tuple[int, str, str]] = []
    for name in names:
        if not name.startswith("models--"):
            continue
        # ``models--org--name`` → ``org/name``. Some legacy entries are
        # ``models--name`` (no org) for single-segment repos; pass those
        # through unchanged so the user still sees them in the listing.
        parts = name[len("models--") :].split("--", 1)
        repo = "/".join(parts) if len(parts) == 2 else parts[0]
        full = os.path.join(HF_HUB_CACHE, name)
        index = len(rows_by_index) + len(relocated)
        if os.path.islink(full):
            relocated.append((index, repo, full))
            continue
        try:
            mtime = os.path.getmtime(full)
        except OSError:
            mtime = 0.0
        size = _dir_size_bytes(full)
        rows_by_index[index] = (repo, size, mtime)
    rows_by_index.update(_scan_relocated_hf_cache_entries(relocated))
    return [rows_by_index[index] for index in sorted(rows_by_index)]


def _external_model_roots() -> list[str]:
    """Existing configured roots and another MLX app's default model folders."""
    from rapid_mlx.model_aliases import external_model_root_paths

    return external_model_root_paths()


def _scan_external_model_dirs(
    roots: list[str] | None = None,
) -> list[tuple[str, int, float]]:
    """Find MLX-servable models sitting outside the HF hub cache.

    Other MLX runtimes write ``<root>/<publisher>/<repo>/`` rather than
    the hub's ``models--<org>--<name>/snapshots/<sha>/``, so
    :func:`_scan_hf_cache_models` cannot see them and a user who already
    has the weights is asked to download them again — on a machine where
    disk is usually the scarce resource.

    Returns the same ``(repo, size_bytes, mtime)`` triples as the hub
    scanner so both feed one renderer.

    What counts as a model is decided by
    :func:`rapid_mlx._download_gate._snapshot_is_complete`, the same check
    ``serve`` uses. That matters for two reasons: it mirrors mlx-lm's
    actual loader glob (``model*.safetensors``), so we never advertise a
    directory the loader would then refuse; and it excludes GGUF
    structurally rather than by blacklist — mlx-lm can *export* GGUF but
    has no load path for it, so listing one would offer a model that
    fails on start.

    Depth is capped at two levels (``<root>/<a>/<b>``). Every MLX tool
    lays models out as publisher/repo, and an uncapped walk over a
    directory the user pointed at could descend into an entire home
    folder.
    """
    from rapid_mlx._download_gate import _snapshot_is_complete
    from rapid_mlx.model_aliases import (
        _external_model_identifier_parts,
        _external_model_tree_is_contained,
    )

    if roots is None:
        roots = _external_model_roots()

    out: list[tuple[str, int, float]] = []
    seen_paths: set[str] = set()
    seen_repos: set[str] = set()

    def _complete(directory: str) -> bool:
        try:
            return _snapshot_is_complete(directory)
        except OSError:
            return False

    def _looks_like_model_root(directory: str) -> bool:
        try:
            with os.scandir(directory) as entries:
                return any(
                    entry.name == "model.safetensors.index.json"
                    or (
                        entry.name.startswith("model")
                        and entry.name.endswith(".safetensors")
                    )
                    for entry in entries
                )
        except OSError:
            return False

    canonical_roots = [os.path.realpath(root) for root in roots]

    def _record(directory: str, repo: str, canonical_root: str) -> None:
        real = os.path.realpath(directory)
        try:
            if os.path.commonpath((canonical_root, real)) != canonical_root:
                return
        except (OSError, ValueError):
            return
        # Ordered root precedence: the first configured occurrence of a repo
        # wins.  Dedup by both identity and display/launch identifier so two
        # separate roots cannot print duplicate rows or double-count bytes.
        if real in seen_paths or repo in seen_repos:
            return
        try:
            # The loader probe is root-only and bounded. Run it before the
            # recursive symlink audit/size walk so a broad selected folder
            # does not turn every ordinary directory into a deep traversal.
            if not _looks_like_model_root(real):
                return
            if not _external_model_tree_is_contained(real, canonical_roots):
                return
            if not _complete(real):
                return
            mtime = os.path.getmtime(real)
        except OSError:
            return
        try:
            size = _external_tree_size_bytes(real)
        except OSError:
            # External trees are owned by another process and may disappear,
            # lose permission, or contain a broken link while we scan. One
            # racy entry must not take down the entire ``rapid-mlx ls`` view.
            return
        seen_paths.add(real)
        seen_repos.add(repo)
        out.append((repo, size, mtime))

    for root in roots:
        canonical_root = os.path.realpath(root)

        def _contained(path: str, *, _root: str = canonical_root) -> bool:
            try:
                return os.path.commonpath((_root, os.path.realpath(path))) == _root
            except (OSError, ValueError):
                return False

        try:
            first_level = sorted(os.listdir(root))
        except OSError:
            continue
        for publisher in first_level:
            if _external_model_identifier_parts(publisher) is None:
                continue
            # Skip the hub layout: those belong to the hub scanner, and
            # listing them twice would double-count disk usage.
            if publisher.startswith(("models--", "datasets--", "spaces--")):
                continue
            pub_dir = os.path.join(root, publisher)
            if not os.path.isdir(pub_dir):
                continue

            # A model may sit directly at <root>/<name>/ as well as at
            # <root>/<publisher>/<name>/ — accept both.
            if _contained(pub_dir):
                _record(pub_dir, publisher, canonical_root)
                if publisher in seen_repos:
                    continue

            try:
                second_level = sorted(os.listdir(pub_dir))
            except OSError:
                continue
            for name in second_level:
                repo = f"{publisher}/{name}"
                if _external_model_identifier_parts(repo) is None:
                    continue
                model_dir = os.path.join(pub_dir, name)
                if os.path.isdir(model_dir) and _contained(model_dir):
                    _record(model_dir, repo, canonical_root)

    return out


def _cache_runnability(repo: str) -> bool | None:
    """Tri-state cache runnability: ``True`` runnable, ``False`` definitively
    not, ``None`` = inconclusive (a probe fault masked a real verdict).

    This is the probe-level core. A probe fault — cache-dir permission,
    malformed index/header — does NOT tell us whether the checkpoint is
    cached (it may well be). Callers must decide what ``None`` means:

      * Skip-download / inventory callers (``_ensure_model_downloaded``,
        ``models --cached``) treat ``None`` as **not runnable** (via
        :func:`_cache_entry_is_runnable`, which collapses ``None`` to
        ``False``) — they must never skip a download or show a checkmark on
        a checkpoint whose cachedness could not be verified.
      * Offline-refusal callers treat ``None`` as **do not refuse** (they
        compare ``is False`` directly) — offline refuses only when
        uncachedness is actually established, never on a probe fault.

    Unexpected exceptions are genuine bugs and still propagate.
    """
    try:
        from rapid_mlx._download_gate import (
            IMAGE_MODEL_REVISIONS,
            _snapshot_is_complete_audio_model,
            _snapshot_is_complete_ltx25_model,
            _snapshot_is_complete_mflux_model,
            _snapshot_is_complete_split_model,
            _snapshot_is_complete_wan_model,
            is_repo_cached,
        )
        from rapid_mlx.audio.registry import resolve_audio_alias
        from rapid_mlx.model_aliases import resolve_hub_model
        from rapid_mlx.model_metadata import (
            resolve_offline_cached_snapshot,
            resolve_unreferenced_cached_snapshot,
        )
        from rapid_mlx.video.wan import WAN_REVISIONS

        repo = resolve_hub_model(repo)
        audio_entry = resolve_audio_alias(repo)
        if audio_entry is not None and audio_entry.family in ("whisper", "kokoro"):
            # Audio repos don't share the text ``model*.safetensors`` layout;
            # judge whisper/kokoro by their family-appropriate VERIFIED weight
            # file (Whisper ``weights.npz``/``weights.safetensors``, Kokoro
            # ``kokoro-v1_0.safetensors``) just like a text cache. Other audio
            # families fall through to the generic cache probes below — their
            # layout is not pinned here, so never claim them non-runnable.
            return _snapshot_is_complete_audio_model(repo, audio_entry.family)
        if repo in WAN_REVISIONS:
            # Wan snapshots are authoritative: they are pinned to an exact
            # commit with a strict verified-filename contract (config +
            # t5_encoder + vae + transformer), so the generic text probe (which
            # matches a lone ``model.safetensors``) must NOT mark an incomplete
            # Wan snapshot runnable. Complete -> runnable; incomplete -> not.
            return _snapshot_is_complete_wan_model(repo)
        if repo in IMAGE_MODEL_REVISIONS:
            # A generic complete ``refs/main`` is not interchangeable with a
            # registered image checkpoint's pinned commit. The mflux probe
            # resolves ``snapshots/<pinned revision>`` directly and validates
            # all component indexes/shards there, so only that exact snapshot
            # can suppress the foreground download.
            return _snapshot_is_complete_mflux_model(repo)
        if repo == "MrMofer/ltx-2.5-mlx-q8":
            return _snapshot_is_complete_ltx25_model(repo)
        return (
            is_repo_cached(repo)
            or _snapshot_is_complete_split_model(repo)
            or _snapshot_is_complete_mflux_model(repo)
            or _snapshot_is_complete_wan_model(repo)
            or resolve_unreferenced_cached_snapshot(repo) is not None
            or resolve_offline_cached_snapshot(repo) is not None
        )
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        import logging

        logging.getLogger(__name__).warning(
            "Could not probe cachedness of %r: %s", repo, exc
        )
        return None


def _cache_entry_is_runnable(repo: str) -> bool:
    """Whether a cache directory contains a complete runnable snapshot.

    A Hugging Face repo directory appears as soon as metadata starts
    downloading.  Treating directory presence as "cached" made interrupted
    downloads (config/tokenizer only, no weights) look ready in ``ls`` and in
    the desktop model picker. Reuse the serve download gate's authoritative
    completeness checks for both text and component-split video layouts.

    ``resolve_unreferenced_cached_snapshot`` closes the #2351 gap: a complete,
    unambiguous SINGLE snapshot with no ``refs/main`` (a commit-pinned
    ``snapshot_download`` / manual pull) is loadable by the routing & loader
    contract — the inventory must report it available, not ``(incomplete)``,
    so ``models --cached`` and the serve gate agree with the loader. Multiple
    snapshots are ambiguous and stay unresolved there.

    A probe fault (see :func:`_cache_runnability`) collapses to ``False``
    here: skip-download and inventory callers must not treat a checkpoint
    whose cachedness could not be established as runnable. The offline-refusal
    callers use the tri-state core directly (``is False``) so that a probe
    fault does not make them refuse.
    """
    return _cache_runnability(repo) is True


def _cached_repository_is_runnable(repo: str) -> bool:
    """Probe a scanned repository without interpreting its name as an alias."""
    from rapid_mlx.model_aliases import (
        cached_repository_collides,
        cached_repository_launch_path,
    )

    if cached_repository_collides(repo):
        return cached_repository_launch_path(repo, external=False) is not None
    return _cache_entry_is_runnable(repo)


def _cached_catalog_profiles() -> dict[str, ModelProfile]:
    """Join all catalog sections without changing launch alias precedence."""
    from rapid_mlx.audio.registry import list_audio_aliases
    from rapid_mlx.model_aliases import AliasProfile, list_profiles

    profiles = dict(list_profiles())
    for entry in list_audio_aliases():
        profiles.setdefault(entry.alias, AliasProfile(hf_path=entry.hf_id))
    return profiles


def _runtime_asset_owners() -> dict[str, list[str]]:
    """Map companion repo IDs to the catalog aliases that need them offline."""
    try:
        from rapid_mlx._download_gate import IMAGE_MODEL_RUNTIME_ASSETS
        from rapid_mlx.audio.registry import list_audio_aliases, runtime_assets_for
        from rapid_mlx.video.minimax_h3 import REPO, TURBO_REPO
        from rapid_mlx.video.pika_h3_flex import REPO as FLEX_REPO

        owners: dict[str, set[str]] = {}
        for entry in list_audio_aliases():
            for asset in runtime_assets_for(entry.alias):
                if asset.repo_id.lower() != entry.hf_id.lower():
                    owners.setdefault(asset.repo_id.lower(), set()).add(entry.alias)
        profiles = _cached_catalog_profiles()
        dependencies = {
            primary: [asset_repo for asset_repo, _, _ in assets]
            for primary, assets in IMAGE_MODEL_RUNTIME_ASSETS.items()
        }
        dependencies.setdefault(REPO, []).append(TURBO_REPO)
        dependencies.setdefault(FLEX_REPO, []).append(REPO)
        for primary, assets in dependencies.items():
            aliases = {
                alias
                for alias, profile in profiles.items()
                if profile.hf_path.lower() == primary.lower()
            } or {primary}
            for asset_repo in assets:
                owners.setdefault(asset_repo.lower(), set()).update(aliases)
        return {repo: sorted(aliases) for repo, aliases in owners.items()}
    except Exception:
        return {}


def _runtime_asset_is_interrupted(repo: str) -> bool:
    """Partial blobs or snapshots without any files still mean incomplete."""
    root = _hf_cache_root(repo)
    if root is None:
        return True
    try:
        return any((root / "blobs").glob("*.incomplete")) or not any(
            path.is_file() for path in (root / "snapshots").glob("*/**/*")
        )
    except OSError:
        return True


def _print_cached_models() -> None:
    """Render the ``--cached`` view: locally-downloaded HF cache entries
    cross-referenced against the alias registry.

    Each row: ``Alias | HF repo | Size on disk | Last modified``. Models
    not in the alias registry are shown with alias=``(unmapped)`` so the
    user still sees what's eating disk space. Empty cache prints a hint
    pointing at ``pull`` / ``chat``.
    """
    import time as _time

    rows = _scan_hf_cache_models()
    external_rows = _scan_external_model_dirs()
    # A RUNNABLE hub copy wins because it is managed by Rapid. Keep an
    # incomplete same-named hub row alongside the external copy: it is a real,
    # independently removable cache entry, and hiding it makes `rm <repo>` look
    # like it targets the read-only external row.
    runnable_hub_repos = {
        repo for repo, _, _ in rows if _cached_repository_is_runnable(repo)
    }
    external_rows = [r for r in external_rows if r[0] not in runnable_hub_repos]
    tagged_rows = [(*row, False) for row in rows] + [
        (*row, True) for row in external_rows
    ]
    print()
    if not tagged_rows:
        print(
            "  No models cached yet. Run 'rapid-mlx pull <alias>' or "
            "'rapid-mlx chat <alias>' to download one."
        )
        print()
        return

    # Reverse-map HF repo path → alias name so the alias column matches the
    # user's mental model (``qwen3.5-4b-4bit`` not ``mlx-community/Qwen3.5-4B...``).
    profiles = _cached_catalog_profiles()
    hf_to_alias: dict[str, str] = {}
    for alias, p in profiles.items():
        if p.subfolder is not None:
            if (
                _cached_subfolder_size(p.hf_path, p.subfolder, catalog_alias=alias)
                is None
            ):
                continue
        elif getattr(
            p, "revision", None
        ) is not None and not _cached_repository_is_runnable(p.hf_path):
            continue
        hf_to_alias.setdefault(p.hf_path, alias)

    cols = (
        ("Alias", 22),
        ("HF repo", 50),
        # Width is presentation only. Rows use an explicit two-space
        # delimiter below because the desktop parser splits on 2+ spaces;
        # padding alone cannot guarantee that invariant for a value that
        # exactly fills (or exceeds) its field.
        ("Size", 10),
        ("Modified", 12),
    )
    width = sum(w for _, w in cols) + 2 * (len(cols) - 1)
    sep = "  " + "─" * width
    header = "  " + "  ".join(f"{name:<{w}}" for name, w in cols)
    print(f"  Cached models ({len(tagged_rows)} on disk)")
    print(sep)
    print(header)
    print(sep)

    now = _time.time()
    total_bytes = 0
    asset_owners = _runtime_asset_owners()
    runtime_rows: dict[str, list[str]] = {}
    # Sort by size descending so the biggest-disk-hog row is first — the
    # most useful ordering for "what do I rm to free space?".
    for repo, size, mtime, is_external_row in sorted(
        tagged_rows, key=lambda row: -row[1]
    ):
        total_bytes += size
        alias = hf_to_alias.get(repo, "(unmapped)")
        # Models found outside the hub cache are listed but never labelled
        # with an alias, and the desktop parser drops every parenthesized
        # alias except ``(unmapped)``. That is deliberate: ``rm`` and the
        # app's delete path both rebuild a target as
        # ``<hub-root>/models--<repo>``, which is not where these live.
        # Advertising one as deletable would either miss (nothing at that
        # path) or, worse, delete an unrelated hub entry that happens to
        # share the name. Read-only is the honest state — we did not
        # download them and we cannot manage them.
        if is_external_row:
            alias = "(external)"
        # Keep partial directories visible for disk cleanup, but never label
        # one as downloaded/runnable. This includes unmapped audio repos: the
        # desktop joins those to its audio registry by HF id, so leaving a
        # partial row as `(unmapped)` gives it a green checkmark and Start.
        # The desktop deliberately rejects `(incomplete)` status rows.
        elif not _cached_repository_is_runnable(repo):
            alias = "(incomplete)"
            if repo.lower() in asset_owners and not _runtime_asset_is_interrupted(repo):
                alias = "(runtime-files)"
                runtime_rows[repo] = asset_owners[repo.lower()]
        # Render modified as a human delta: "2 days ago" beats raw epoch.
        if mtime <= 0:
            mod = "?"
        else:
            delta = max(0, int(now - mtime))
            if delta < 3600:
                mod = f"{delta // 60}m ago"
            elif delta < 86400:
                mod = f"{delta // 3600}h ago"
            else:
                mod = f"{delta // 86400}d ago"
        # Truncate over-long HF paths so the row doesn't wrap on a
        # narrow terminal; the alias column carries the canonical name.
        # External identifiers are machine-consumed by the desktop and must
        # remain byte-for-byte launchable. Hub rows may still be truncated for
        # interactive display because their registered alias is the canonical
        # launch identity; external rows have no independent alias channel.
        repo_disp = repo if is_external_row or len(repo) <= 50 else (repo[:47] + "...")
        from rapid_mlx.model_aliases import draft_only_conflict

        if guidance := draft_only_conflict(repo):
            alias = "(draft sidecar)"
            print(f"  {guidance}")
        print(f"  {alias:<22}  {repo_disp:<50}  {_format_bytes(size):<10}  {mod:<12}")
    print(sep)
    print(f"  Total: {_format_bytes(total_bytes)}")
    if runtime_rows:
        print("  Note: (runtime-files) rows hold files that other models need offline:")
        for repo, owners in sorted(runtime_rows.items()):
            print(f"        {repo} -> {', '.join(owners)}")
        print("        Removing them breaks those models until you pull them again.")
    if external_rows:
        print(
            "  Note: total is logical model size; shared external weights may repeat."
        )
    print()
    if external_rows:
        print("  Tip: `rapid-mlx rm` only removes Rapid-managed cache entries.")
        print("       Remove external models in the app that downloaded them.")
    else:
        print("  Tip: `rapid-mlx rm <hf-repo>` to free disk space")
    print()


def _annotate_recipe_picks(
    payload: dict, cache_rows: list[tuple[str, int, float]] | None = None
) -> dict:
    """Add cache, download-size and disk-fit facts to a recommendation payload.

    Shared by ``rapid-mlx recipe`` and the bare-command front door so both
    surfaces show the same picks with the same numbers. Offline: sizes come
    from the checked-in manifest, cache state from the local HF cache scan
    (pass ``cache_rows`` to reuse a scan the caller already did).
    """
    import math

    from rapid_mlx.model_aliases import resolve_profile
    from rapid_mlx.model_sizes import size_bytes

    if cache_rows is None:
        cache_rows = _scan_hf_cache_models()
    cached_repos = {repo.casefold() for repo, _, _ in cache_rows}
    free_disk_gb = _recipe_free_disk_gb()
    # Free space rounds DOWN while required space below rounds UP for display.
    # Fit itself still compares the unrounded measurements: presentation must
    # not reject a download that really has enough room. Two directed decimal
    # places ensure a failing boundary cannot render as equal values.
    payload["free_disk_gb"] = (
        None if free_disk_gb is None else math.floor(free_disk_gb * 100) / 100
    )
    for pick in payload["picks"]:
        try:
            profile = resolve_profile(pick["alias"])
            hf_path = profile.hf_path if profile is not None else None
        except ValueError:
            hf_path = None
        pick["hf_path"] = hf_path
        pick["cached"] = bool(
            hf_path
            and hf_path.casefold() in cached_repos
            and _cache_entry_is_runnable(hf_path)
        )
        # ``footprint_gb`` is measured 8K peak RAM, not bytes on disk. Use the
        # checked-in download-size manifest that powers ``rapid-mlx models``;
        # this keeps recipe offline and prevents a 20 GB RAM peak from being
        # misreported as a 20 GB download. Match the live download gate's 10%
        # headroom for xet temporary files and the final cache move.
        download_bytes = 0 if pick["cached"] else size_bytes(hf_path or "")
        required_disk_gb = (
            None if download_bytes is None else (download_bytes * 1.1) / 1e9
        )
        pick["download_size_gb"] = (
            None if download_bytes is None else round(download_bytes / 1e9, 1)
        )
        pick["required_disk_gb"] = (
            None
            if required_disk_gb is None
            else math.ceil(required_disk_gb * 100) / 100
        )
        pick["disk_fit"] = (
            None
            if free_disk_gb is None or required_disk_gb is None
            else free_disk_gb >= required_disk_gb
        )
    return payload


def recipe_command(args) -> None:
    """Recommend exactly two curated models for this Mac's RAM tier.

    Recommendations stay anchored to the shared, curated RAM-tier SSOT. Disk
    pressure is presentation state, not a reason to silently substitute a
    lower-quality model: an unavailable pick remains visible, but we do not
    print a copy-paste ``serve`` command that is known to fail mid-download.
    """
    import json

    from rapid_mlx.recommendations import (
        parameter_label,
        physical_ram_gb,
        recommendation_payload,
    )

    ram_gb = (
        float(args.max_ram)
        if getattr(args, "max_ram", None) is not None
        else physical_ram_gb()
    )
    if ram_gb <= 0:
        raise SystemExit("Could not detect physical RAM. Pass --max-ram GB explicitly.")
    from rapid_mlx.decode_expectations import detected_chip

    payload = recommendation_payload(ram_gb, chip=detected_chip())
    _annotate_recipe_picks(payload)

    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    print(
        f"Recommended for this {payload['physical_ram_gb']:.1f} GB Mac "
        f"({payload['tier_floor_gb']} GB tier)"
    )
    labels = {"smart": "Smart", "fast": "Fast"}
    for index, pick in enumerate(payload["picks"], start=1):
        # Label the footprint as RAM: it is measured 8K peak memory, a
        # different axis from the on-disk ``required_disk_gb`` shown in the
        # won't-fit line below. Without the label the two GB numbers read as
        # contradictory (e.g. "20.0 GB" then "needs ~16.72 GB").
        stats = [f"{pick['footprint_gb']:.1f} GB RAM"]
        if label := parameter_label(
            pick.get("total_params_b"), pick.get("active_params_b")
        ):
            stats.append(label)
        if pick.get("caveat"):
            stats.append(pick["caveat"])
        else:
            stats.append(f"{pick['capability_pct']}% capability")
        if pick.get("tokens_per_sec") is not None:
            stats.append(f"~{round(pick['tokens_per_sec'])} tok/s")
        cache_badge = " · cached" if pick["cached"] else ""
        print(f"\n{index}. {labels[pick['role']]} — {pick['alias']}{cache_badge}")
        print(f"   {' · '.join(stats)}")
        if pick["disk_fit"] is False:
            print(
                f"   ⚠ won't fit: needs ~{pick['required_disk_gb']:.2f} GB "
                f"including download headroom; {payload['free_disk_gb']:.2f} GB free"
            )
            print("   Free disk space or set HF_HOME/HF_HUB_CACHE to another drive.")
            continue
        command = f"rapid-mlx serve {pick['alias']}"
        if pick["launch_flags"]:
            command += " " + " ".join(pick["launch_flags"])
        print(f"   {command}")

    from rapid_mlx.leaderboard_links import LEADERBOARD_URL, this_mac_url

    # With --max-ram the recipe describes a hypothetical Mac, so linking this
    # host's row would contradict the header above; point at the board.
    link = (
        LEADERBOARD_URL
        if getattr(args, "max_ram", None) is not None
        else this_mac_url(round(ram_gb))
    )
    print(f"\nMeasured speeds on Macs like this one: {link}")
    from rapid_mlx.first_run import offer_first_chat, start_here_hint

    if hint := start_here_hint():
        print()
        print(hint)
        offer_first_chat()


def _recipe_free_disk_gb() -> float | None:
    """Return free decimal GB on the filesystem that receives HF downloads.

    ``HF_HUB_CACHE`` can name a directory that does not exist yet, including
    one on an external volume. Walk to its nearest existing ancestor before
    probing, matching the real download gate rather than assuming ``$HOME``.
    Unknown disk state is deliberately ``None``: recipe then preserves its
    historical output instead of claiming that a model fits.
    """
    import shutil
    from pathlib import Path

    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except Exception:
        HF_HUB_CACHE = str(Path.home() / ".cache" / "huggingface" / "hub")
    try:
        probe = Path(HF_HUB_CACHE).expanduser().absolute()
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        if not probe.exists():
            return None
        return shutil.disk_usage(probe).free / 1e9
    except (OSError, TypeError, ValueError):
        return None


def _cached_subfolder_size(
    repo_id: str, subfolder: str, *, catalog_alias: str | None = None
) -> int | None:
    """Logical bytes for one complete checkpoint subfolder in the pinned cache.

    A Hub repo can retain several independently runnable quantizations. The
    repo-level cache probe intentionally follows the currently selected
    variant, so inventory needs this exact-artifact probe instead.
    """
    import os

    from huggingface_hub.constants import HF_HUB_CACHE

    from rapid_mlx._download_gate import (
        _resolved_snapshot_sha,
        _snapshot_is_complete,
        _valid_variant_subfolder,
    )
    from rapid_mlx.model_metadata import resolve_unreferenced_cached_subfolder

    if not _valid_variant_subfolder(subfolder):
        return None
    from rapid_mlx.model_aliases import resolve_hub_model, resolve_revision

    revision = resolve_revision(catalog_alias or repo_id)
    if revision is not None:
        repo_id = resolve_hub_model(catalog_alias or repo_id)
    repo_root = os.path.join(
        HF_HUB_CACHE,
        f"models--{repo_id.replace('/', '--')}",
    )
    sha = revision or _resolved_snapshot_sha(repo_root)
    if sha is not None:
        snapshot = os.path.join(repo_root, "snapshots", sha)
        checkpoint = os.path.join(snapshot, *subfolder.split("/"))
        snapshot_real = os.path.realpath(snapshot)
        checkpoint_real = os.path.realpath(checkpoint)
        if not checkpoint_real.startswith(snapshot_real + os.sep):
            return None
        if not _snapshot_is_complete(checkpoint):
            return None
    else:
        unreferenced = resolve_unreferenced_cached_subfolder(repo_id, subfolder)
        if unreferenced is None:
            return None
        checkpoint = str(unreferenced)

    total = 0
    try:
        for directory, _, filenames in os.walk(checkpoint, followlinks=False):
            for filename in filenames:
                path = os.path.join(directory, filename)
                if os.path.isfile(path):
                    total += os.path.getsize(path)
    except OSError:
        return None
    return total if total > 0 else None


def _cached_models_json_payload() -> dict:
    """Structured form of the ``models --cached`` view — the same rows the
    text table renders, with stable keys instead of fixed-width columns.
    Also retain certified external collision fallbacks with explicit paths.

    Sizes are raw bytes; ``subfolder`` is the exact catalog checkpoint folder
    for mapped aliases (``None`` means repository root); ``state`` is one of
    ``ok`` / ``unmapped`` /
    ``incomplete`` / ``external`` mirroring the alias column's parenthesized
    tags; ``alias`` is ``None`` for any non-``ok`` row (those are not
    launchable by alias). Sorted biggest-first, like the table. ``chat_ready``
    is the shared discovery verdict for a root checkpoint addressable by this
    row's repo/alias, including memory fit. Unjudged artifacts have a null
    verdict; false rejects a judged root. Neither is positive chat evidence.
    The optional chat fit/native fields let Desktop rank uncataloged choices
    without repeating checkpoint inspection or guessing size from repo names.
    """
    import time as _time

    from rapid_mlx.local_models import discover_runnable_chat_models
    from rapid_mlx.model_aliases import (
        cached_repository_collides,
        draft_only_conflict,
        resolve_subfolder,
    )

    chat_models = {
        (
            model.repo,
            model.external,
            resolve_subfolder(model.alias) if model.alias else None,
        ): model
        for model in discover_runnable_chat_models()
        # Ordinary rows launch by repo; collision rows carry an explicit path.
        # Other shadowed external copies cannot supply a repo launch verdict.
        if model.model in (model.repo, model.alias)
        or (model.alias is None and cached_repository_collides(model.repo))
    }
    rows = _scan_hf_cache_models()
    external_rows = _scan_external_model_dirs()
    runnable_hub_repos = {
        repo for repo, _, _ in rows if _cached_repository_is_runnable(repo)
    }

    profiles = _cached_catalog_profiles()
    representative_subfolders: dict[str, str | None] = {}
    repo_artifacts: dict[str, list[tuple[str, str | None]]] = {}
    for alias, p in profiles.items():
        representative_subfolders.setdefault(p.hf_path, p.subfolder)
        artifact = (alias, p.subfolder)
        if artifact not in repo_artifacts.setdefault(p.hf_path, []):
            repo_artifacts[p.hf_path].append(artifact)

    now = _time.time()
    tagged = [(*row, False) for row in rows] + [(*row, True) for row in external_rows]
    collision_paths = {
        (model.repo, model.external): model.model
        for model in chat_models.values()
        if model.alias is None and cached_repository_collides(model.repo)
    }
    # Completeness is an inventory property, not chat certification. A
    # rejected managed collision must not hide a certified external copy:
    # its explicit path can launch independently of the managed snapshot.
    tagged = [
        row
        for row in tagged
        if not row[3]
        or row[0] not in runnable_hub_repos
        or (row[0], True) in collision_paths
    ]
    models = []
    total_bytes = 0
    for repo, size, mtime, is_external in tagged:
        total_bytes += size
        if is_external:
            artifacts: list[tuple[str | None, str | None, int, str]] = [
                (None, None, size, "external")
            ]
        else:
            artifacts = []
            seen_artifacts: set[tuple[str, str | None, str | None]] = set()
            for alias, subfolder in repo_artifacts.get(repo, []):
                revision = getattr(profiles[alias], "revision", None)
                key = (repo, revision, subfolder)
                # Subfolder completeness below resolves the exact alias pin.
                # A second alias probe can reinterpret a colliding repo name.
                if key in seen_artifacts:
                    continue
                if subfolder is None:
                    # A root alias is runnable only when repo-level resolution
                    # also means root. A multi-variant repo's current/default
                    # subfolder must not masquerade as its root artifact.
                    artifact_size = (
                        size
                        if resolve_subfolder(alias) is None
                        and _cached_repository_is_runnable(repo)
                        else None
                    )
                else:
                    # The alias came from an exact repo match above. Do not
                    # let a colliding repo name choose a different pin.
                    artifact_size = (
                        _cached_subfolder_size(repo, subfolder, catalog_alias=alias)
                        if revision is not None or cached_repository_collides(repo)
                        else _cached_subfolder_size(repo, subfolder)
                    )
                if artifact_size is not None:
                    artifacts.append((alias, subfolder, artifact_size, "ok"))
                    seen_artifacts.add(key)
            if not artifacts:
                state = (
                    "unmapped" if _cached_repository_is_runnable(repo) else "incomplete"
                )
                artifacts = [(None, None, size, state)]

        for alias, subfolder, artifact_size, state in artifacts:
            chat = chat_models.get((repo, is_external, subfolder))
            # Discovery judges repo-level resolution, not every sibling
            # checkpoint in a multi-artifact catalog repository.
            chat_ready = (
                (chat is not None and state != "incomplete")
                if subfolder is None and representative_subfolders.get(repo) is None
                else None
            )
            models.append(
                {
                    "alias": alias,
                    "standalone": draft_only_conflict(repo) is None,
                    "launch_path": collision_paths.get((repo, is_external)),
                    "repo": repo,
                    "subfolder": subfolder,
                    "size_bytes": int(artifact_size),
                    "age_seconds": int(max(0, now - mtime))
                    if mtime and mtime > 0
                    else None,
                    "state": state,
                    "external": is_external,
                    "modified_epoch": int(mtime) if mtime and mtime > 0 else None,
                    "chat_ready": chat_ready,
                    "chat_fit": chat.fit if chat is not None and chat_ready else None,
                    "chat_mlx_native": chat.mlx_native
                    if chat is not None and chat_ready
                    else None,
                }
            )
    models.sort(key=lambda m: -m["size_bytes"])
    return {"cached": models, "count": len(models), "total_bytes": int(total_bytes)}


def _video_alias_runtime_ready(model_name: str) -> bool:
    """Whether a video alias can run here, per the shared runtime preflight."""
    from rapid_mlx.runtime.video_lane import video_alias_runtime_ready

    return video_alias_runtime_ready(model_name)


def _available_models_json_payload() -> dict:
    """Structured form of the default ``models`` view: every alias with the
    profile facts the table shows, split by modality (text / audio / video /
    image) exactly as the text sections are. Sizes are download bytes from the
    checked-in manifest (``None`` when unknown); no per-invocation HF I/O.
    """
    from rapid_mlx.decode_expectations import detected_chip, expectation
    from rapid_mlx.model_aliases import (
        draft_only_conflict,
        list_builtin_aliases,
        list_profiles,
    )
    from rapid_mlx.model_sizes import size_bytes
    from rapid_mlx.recommendations import physical_ram_gb

    decode_chip, decode_ram = detected_chip(), physical_ram_gb()
    all_profiles = list_profiles()
    builtin_aliases = set(list_builtin_aliases())

    def _modality(p) -> str:
        return getattr(p, "modality", "text") or "text"

    def _profile_dict(alias, p) -> dict:
        raw = None
        try:
            raw = size_bytes(p.hf_path)
        except Exception:
            raw = None  # pragma: no cover - defensive
        modality = _modality(p)
        default_steps = None
        image_metadata = {}
        if modality == "image-gen":
            from rapid_mlx.image.engine import (
                default_steps_for_model,
                image_license_info,
                max_reference_images_for_model,
            )

            default_steps = default_steps_for_model(p.hf_path)
            image_metadata = {
                "max_reference_images": max_reference_images_for_model(p.hf_path),
                **image_license_info(p.hf_path),
            }
        return {
            "alias": alias,
            "expected_decode": expectation(
                alias, decode_chip, decode_ram, repo_id=p.hf_path
            ),
            "standalone": draft_only_conflict(p.hf_path) is None,
            "hf_path": p.hf_path,
            **({"revision": p.revision} if p.revision is not None else {}),
            "size_bytes": int(raw) if isinstance(raw, int) and raw > 0 else None,
            "tool_call_parser": p.tool_call_parser,
            "reasoning_parser": p.reasoning_parser,
            "is_hybrid": bool(getattr(p, "is_hybrid", False)),
            "is_moe": bool(getattr(p, "is_moe", False)),
            "total_params_b": p.total_params_b,
            "active_params_b": p.active_params_b,
            "supports_spec_decode": bool(getattr(p, "supports_spec_decode", False)),
            "supports_native_mtp": bool(getattr(p, "supports_native_mtp", False)),
            "native_mtp_draft_model": getattr(p, "native_mtp_draft_model", None),
            "mtp_draft_model": getattr(p, "mtp_draft_model", None),
            "mtp_speculative_tokens": getattr(p, "mtp_speculative_tokens", None),
            "mtp_continuous_batching_tier": getattr(
                p, "mtp_continuous_batching_tier", "unknown"
            ),
            "mtp_default_enabled": bool(getattr(p, "mtp_default_enabled", True)),
            # Advertise the standard DFlash2 preset to Desktop.
            **(
                {
                    "supports_dflash": True,
                    "dflash_draft_model": p.dflash_draft_model,
                    "dflash_algorithm": p.dflash_algorithm,
                }
                if p.supports_dflash
                and p.dflash_algorithm == "dflash2"
                and p.dflash_backend is None
                else {}
            ),
            "tensorfold_mtp": bool(getattr(p, "tensorfold_mtp", False)),
            "tensorfold_kernel": bool(getattr(p, "tensorfold_kernel", False)),
            "tensorfold_target_revision": getattr(
                p, "tensorfold_target_revision", None
            ),
            "tensorfold_runtime_revision": getattr(
                p, "tensorfold_runtime_revision", None
            ),
            "tensorfold_backend": "tensorfold"
            if getattr(p, "tensorfold_mtp", False)
            or getattr(p, "tensorfold_kernel", False)
            else None,
            "modality": modality,
            "video_modes": list(p.video_modes or ()),
            "min_memory_gb": p.min_memory_gb,
            "default_steps": default_steps,
            **image_metadata,
            # Video aliases are only launchable when this host's actual video
            # runtime preflight passes. The check is side-effect free and
            # reuses the serve/pull gate, so there is no separate capability
            # matrix to keep in sync. Desktop parses known keys only.
            **(
                {
                    "runtime_ready": _video_alias_runtime_ready(alias),
                }
                if modality == "video-gen"
                else {}
            ),
            # Desktop consumes these as a launch-safety contract. Only
            # curated aliases may opt into eager MLLM loading, and an
            # explicit text-only pin always wins over name inference.
            "is_builtin": alias in builtin_aliases,
            "is_text_only": bool(getattr(p, "is_text_only", False)),
            "supports_image_input": bool(getattr(p, "supports_image_input", False)),
        }

    text, video, image = {}, {}, {}
    for alias, p in all_profiles.items():
        bucket = {"video-gen": video, "image-gen": image}.get(_modality(p), text)
        bucket[alias] = p

    payload = {
        "text": [_profile_dict(a, text[a]) for a in sorted(text)],
        "video": [_profile_dict(a, video[a]) for a in sorted(video)],
        "image": [_profile_dict(a, image[a]) for a in sorted(image)],
        "audio": [],
    }
    try:
        from rapid_mlx.audio.registry import list_audio_aliases

        payload["audio"] = [
            {
                "alias": e.alias,
                "hf_id": e.hf_id,
                "kind": e.type,
                "family": e.family,
                "modality": "audio",
            }
            for e in list_audio_aliases()
        ]
    except Exception:
        payload["audio"] = []
    # Atomic catalog shadow. Existing bucket keys remain byte-compatible for
    # older Desktop builds; new consumers read this joined model/alias graph.
    # It is deliberately read-only: legacy registries still resolve launches
    # until the migration report stays clean through a release window.
    try:
        from rapid_mlx.catalog import build_catalog_bundle

        payload["atomic"] = build_catalog_bundle()
    except Exception:
        # Shadow data must never take the legacy discovery surface down. CI
        # validates every checked-in registry; an installed optional/corrupt
        # audio registry still degrades exactly as it did before atomic mode.
        pass
    return payload


def models_command(args):
    """List available model aliases with their per-model profile capabilities.

    Default view pulls from ``list_profiles()`` so every alias's
    ``tool_call_parser`` / ``reasoning_parser`` / ``is_hybrid`` /
    ``supports_spec_decode`` / ``suffix_decoding_tier`` shows up — letting
    users pick a model on capabilities, not just on name.

    ``--cached`` swaps to a disk-only view: scans the HuggingFace cache,
    cross-references against the alias registry, and renders
    ``Alias | HF repo | Size on disk | Last modified``. Also reachable as
    the top-level ``rapid-mlx ls`` alias.
    """
    if paths := getattr(args, "inspect_local", None):
        from rapid_mlx.local_checkpoints import (
            MAX_LOCAL_CHECKPOINTS,
            inspect_local_checkpoints,
        )

        if (
            not getattr(args, "json", False)
            or getattr(args, "cached", False)
            or getattr(args, "search", None)
            or getattr(args, "modality", None)
            or len(paths) > MAX_LOCAL_CHECKPOINTS
        ):
            print(
                "models --inspect-local requires --json, accepts at most 32 directories, "
                "and cannot be combined with --cached/--search/--modality",
                file=sys.stderr,
            )
            raise SystemExit(2)
        import json

        print(
            json.dumps(
                {"schema": 1, "local_checkpoints": inspect_local_checkpoints(paths)}
            )
        )
        return

    from rapid_mlx._version_check import print_staleness_warning_if_any
    from rapid_mlx.model_aliases import draft_only_conflict, list_profiles
    from rapid_mlx.model_sizes import format_size

    search_display = (getattr(args, "search", None) or "").strip()
    search_term = search_display.casefold()
    search_active = bool(search_term)
    modality = getattr(args, "modality", None)

    # The narrowing contract currently targets the human available-models
    # catalog.  Do not silently accept the flags on the cached or stable JSON
    # surfaces and then return an unfiltered payload: that looks successful to
    # scripts while doing the opposite of what the caller requested.
    if (search_active or modality) and (
        getattr(args, "json", False) or getattr(args, "cached", False)
    ):
        print(
            "rapid-mlx models: --search/--modality cannot be combined with "
            "--json or --cached",
            file=sys.stderr,
        )
        raise SystemExit(2)

    # JSON mode emits ONLY the payload on stdout — no staleness banner, no
    # table — so a caller can pipe it straight into a parser.
    if getattr(args, "all", False) and getattr(args, "cached", False):
        print(
            "rapid-mlx models: --all lists the catalog and cannot be combined "
            "with --cached",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if getattr(args, "json", False):
        import json as _json

        if getattr(args, "cached", False):
            print(_json.dumps(_cached_models_json_payload()))
        else:
            print(_json.dumps(_available_models_json_payload()))
        return

    print_staleness_warning_if_any()

    from rapid_mlx.models_view import short_view_lines, wants_short_view

    if wants_short_view(args):
        from rapid_mlx.decode_expectations import detected_chip
        from rapid_mlx.recommendations import physical_ram_gb

        try:
            from rapid_mlx.first_run import start_here_hint

            short = short_view_lines(
                physical_ram_gb(), chip=detected_chip(), start_hint=start_here_hint()
            )
        except Exception:
            short = None  # any policy problem falls back to the full table
        if short is not None:
            print("\n".join(short))
            from rapid_mlx.first_run import offer_first_chat

            offer_first_chat()
            return

    if getattr(args, "cached", False):
        _print_cached_models()
        from rapid_mlx.byom.imports import print_imports_section

        print_imports_section()
        _print_next_step()
        return

    all_profiles = {
        a: p
        for a, p in list_profiles().items()
        if draft_only_conflict(p.hf_path) is None
    }
    # Video-generation aliases are not chat models: they have no
    # tokenizer and no ``stream_chat``, so ``/v1/chat/completions`` on one
    # is an AttributeError, and ``serve`` exits 2 before binding a port
    # when the video extras are absent. Listing them inline in the text
    # table is how a GUI catalog consumer ends up offering a 64 GiB
    # download that can never chat (#1603). Split them into their own
    # tagged section, exactly as audio aliases already are, so a consumer
    # can tell the two kinds apart without hardcoding alias names.
    video_profiles = {
        alias: p
        for alias, p in all_profiles.items()
        if getattr(p, "modality", "text") == "video-gen"
    }
    # Image-generation aliases (mflux FLUX / Qwen-Image) are likewise not chat
    # models — ``/v1/chat/completions`` on one is unrouted. Split them into
    # their own ``[image:gen]``-tagged section for the same catalog-integrity
    # reason as video (#1603): a GUI consumer must be able to tell an image
    # model from a chat model without hardcoding alias names, or it will offer
    # a multi-GB image checkpoint as a chat model that dead-ends on first send.
    image_profiles = {
        alias: p
        for alias, p in all_profiles.items()
        if getattr(p, "modality", "text") == "image-gen"
    }
    profiles = {
        a: p
        for a, p in all_profiles.items()
        if a not in video_profiles and a not in image_profiles
    }

    # #2355: narrow the 200+-line catalog so a new user isn't forced to
    # grep it externally. ``--search`` is a case-insensitive substring match
    # on the alias name; ``--modality`` restricts to a single tagged section
    # (text chat, video-gen, image-gen, or audio). When a modality/scoped
    # search is requested the OTHER sections are suppressed so the terminal
    # settles on exactly the requested slice. The default (no flags) keeps
    # the full catalog + the existing recommendation pointer.
    # The title shows the stripped original (user-facing case preserved) so
    # ``--search " qwen "`` doesn't claim it matched the literal ``' qwen '``
    # while actually matching ``qwen`` (codex r6 NIT).

    def _matches_search(alias: str) -> bool:
        return not search_active or search_term in alias.casefold()

    if modality == "text":
        # ``--modality text``: show ONLY the text chat table — blank every
        # tagged section (video / image / audio) so the view really is
        # text-only, unlike the default full catalog. (codex review #1)
        profiles = {a: p for a, p in profiles.items() if _matches_search(a)}
        video_profiles = {}
        image_profiles = {}
    elif modality in ("video-gen", "image-gen", "audio"):
        # A non-text modality request: blank every OTHER section (text chat
        # table + the other tagged sections) and show only the requested one
        # below (search applies within it).
        profiles = {}
        if modality == "video-gen":
            video_profiles = {
                a: p for a, p in video_profiles.items() if _matches_search(a)
            }
            image_profiles = {}
        elif modality == "image-gen":
            video_profiles = {}
            image_profiles = {
                a: p for a, p in image_profiles.items() if _matches_search(a)
            }
        else:  # audio
            video_profiles = {}
            image_profiles = {}
    else:
        # No modality filter (full catalog): apply search to the chat table
        # and, if a search is active, to the tagged sections too
        # (whole-catalog grep).
        profiles = {a: p for a, p in profiles.items() if _matches_search(a)}
        if search_active:
            video_profiles = {
                a: p for a, p in video_profiles.items() if _matches_search(a)
            }
            image_profiles = {
                a: p for a, p in image_profiles.items() if _matches_search(a)
            }

    # Load + filter the audio registry ONCE so the title count and the
    # rendered section (below) share the same snapshot (codex r4 NIT) — a
    # broken/missing registry degrades to [] (never a crash), a non-audio
    # modality request blanks it, and a search filters it, exactly like the
    # video/image sections above. Audio aliases live in their own registry
    # (``rapid_mlx/audio/aliases.json``), separate from the text profiles.
    #
    # Catch only the expectable "registry unavailable / malformed" failures
    # (absent optional module or attribute, missing/unreadable aliases.json,
    # malformed JSON). A genuine bug in ``list_audio_aliases`` itself (e.g. a
    # TypeError) must surface loudly rather than silently render an empty
    # audio catalog (codex r5 NIT). ``ImportError`` also covers the bare-module
    # monkeypatch used by the broken-registry coverage test.
    try:
        from rapid_mlx.audio.registry import list_audio_aliases
    except (ImportError, ModuleNotFoundError):
        _all_audio = []
    else:
        try:
            _all_audio = list_audio_aliases()
        except (FileNotFoundError, OSError, ValueError):
            _all_audio = []
    if modality and modality != "audio":
        audio_entries = []
    elif search_active:
        audio_entries = [e for e in _all_audio if search_term in e.alias.casefold()]
    else:
        audio_entries = _all_audio

    from rapid_mlx.first_run import start_here_hint

    hint = start_here_hint()
    if hint:
        print()
        print(hint)

    print()
    title = "Available models"
    if modality:
        title = f"Models [{modality}]"
    if search_active:
        title += f" matching '{search_display}'"
    # The count reflects the section actually shown (a modality view empties
    # the text ``profiles`` but presents its own tagged section). (codex #3)
    if modality == "video-gen":
        shown = len(video_profiles)
    elif modality == "image-gen":
        shown = len(image_profiles)
    elif modality == "audio":
        shown = len(audio_entries)
    else:
        shown = len(profiles)
        if search_active:
            # Whole-catalog ``--search`` shows the text table AND any tagged
            # sections (video / image / audio) with matching entries. The
            # title count must reflect every matching section — counting just
            # the text table would print a misleading "(0 aliases)" for a
            # search that matches only, say, a video model. (codex r3 BLOCKING)
            # The default (no search) keeps the legacy contract: the top title
            # counts the main text table and each tagged section carries its
            # own ``(N aliases)`` sub-count.
            shown = shown + len(video_profiles) + len(image_profiles)
            shown += len(audio_entries)
    print(f"  {title} ({shown} aliases)")

    if not modality or modality == "text":
        # Alias width is computed from the actual registry so new long names
        # (e.g. ``deepseek-coder-v2-lite-16b-4bit``, 31 chars) don't push the
        # rest of their row out of column alignment. 24 is the historical
        # floor — never shrink below it so short rows still feel padded.
        # Other widths sized to fit values currently in aliases.json:
        # tool 16 (qwen3_coder_xml + 1 pad), reasoning 12 (deepseek_r1 + 1),
        # spec 10 ("✗ hybrid"), tier 11, dflash 7, ddtree 7, preset 8.
        alias_width = max(24, max((len(a) for a in profiles), default=0) + 2)
        # Size ("438.3 GiB" is the widest current value) comes right after the
        # alias so the "how big before I pull?" answer is the first thing a user
        # sees next to the name (issue #1286). Values come from the checked-in
        # model_sizes.json manifest — no per-invocation HuggingFace round-trip.
        # Tools and Reasoning carry parser keys whose length is unbounded
        # (``deepseek_r1_distill`` is 19 chars, wider than the old fixed 12).
        # Size them to the data like the alias column so a long value never
        # overflows and shifts every field to its right out of the header's
        # columns (#1999). Preset is last, so its long ``MTP@…`` values can
        # overrun harmlessly and stay unbounded.
        tools_width = max(
            16,
            max((len(p.tool_call_parser or "—") for p in profiles.values()), default=0),
        )
        reasoning_width = max(
            12,
            max((len(p.reasoning_parser or "—") for p in profiles.values()), default=0),
        )
        preset_width = max(
            8,
            max(
                (
                    len(f"MTP@{p.mtp_draft_model}@{p.mtp_speculative_tokens}")
                    if p.mtp_draft_model
                    else len("MTP@native@99")
                    for p in profiles.values()
                ),
                default=8,
            ),
        )
        cols = (
            ("Alias", alias_width),
            ("Size", 10),
            ("Tools", tools_width),
            ("Reasoning", reasoning_width),
            ("Spec-Decode", 11),
            ("Suffix Tier", 11),
            ("DFlash", 9),
            ("DDTree", 9),
            ("Preset", preset_width),
            ("Default decode reference", 42),
        )
        width = sum(w for _, w in cols) + len(cols) - 1
        sep = "  " + "─" * width
        header = "  " + " ".join(f"{name:<{w}}" for name, w in cols)
        from rapid_mlx.decode_expectations import (
            detected_chip,
            expectation,
            snapshot,
            summary,
        )
        from rapid_mlx.recommendations import physical_ram_gb

        from .spec_decode.capability import assess_method

        decode_chip, decode_ram = detected_chip(), physical_ram_gb()
        print(
            f"  Decode references: {decode_chip or 'unknown chip'} · {decode_ram:g} GB RAM · snapshot {snapshot()['refreshed_at']}"
        )
        print(
            "  Catalog defaults; measured interquartile ranges. Sample scope: rapid-mlx models --json"
        )
        print(sep)
        print(header)
        print(sep)
        for alias in sorted(profiles.keys()):
            p = profiles[alias]
            tools = p.tool_call_parser or "—"
            reasoning = p.reasoning_parser or "—"
            if getattr(p, "supports_native_mtp", False):
                spec = "✓ MTP"
                tier = "n/a"
                preset = f"MTP@native@{p.mtp_speculative_tokens}"
            elif p.mtp_draft_model:
                spec = "✓ MTP"
                tier = "n/a"
                preset = f"MTP@{p.mtp_draft_model}@{p.mtp_speculative_tokens}"
            elif p.is_hybrid:
                # Hybrid models cannot use spec-decode or suffix-decode regardless
                # of the supports_spec_decode flag (mlx-lm BatchGenerator gate).
                spec = "✗ hybrid"
                tier = "n/a"
            else:
                spec = "✓" if p.supports_spec_decode else "✗"
                tier = p.suffix_decoding_tier
                preset = "Suffix" if p.supports_spec_decode else "—"
            if (
                p.is_hybrid
                and not p.mtp_draft_model
                and not getattr(p, "supports_native_mtp", False)
            ):
                preset = "—"

            # DFlash column — eligible aliases show ✓, everything else "—" so
            # the visual scan immediately surfaces what supports it. We don't
            # re-run the eligibility gate here (which would also check that
            # mlx-vlm 0.5.0+ is installed) — that's a runtime concern; the
            # registry column is pure declarative state.
            def _tier_mark(profile, method: str) -> str:
                assessment = assess_method(profile, method)
                if assessment.recommendation == "verified":
                    return "verified"
                if assessment.recommendation == "incompatible":
                    return "✗"
                return "exp"

            dflash = _tier_mark(p, "dflash")
            ddtree = _tier_mark(p, "ddtree")
            size = format_size(p.hf_path)
            row = (
                f"  {alias:<{alias_width}} {size:<10} {tools:<{tools_width}} "
                f"{reasoning:<{reasoning_width}} "
                f"{spec:<11} {tier:<11} {dflash:<9} {ddtree:<9} {preset:<{preset_width}} "
                f"{summary(expectation(alias, decode_chip, decode_ram, repo_id=p.hf_path), compact=True)}"
            )
            print(row)

        print(sep)
        print(
            "  Spec tiers: verified = curated; exp = explicit opt-in; ✗ = incompatible"
        )

    # R10-C1: audio alias section. Pre-R10 ``rapid-mlx models`` listed
    # zero audio aliases because they don't live in ``aliases.json``
    # (which only carries text-LM profiles). Users had no in-tool way
    # to discover ``kokoro`` / ``whisper-large-v3`` / ``parakeet`` —
    # they had to read the docs site. Now the audio registry
    # (rapid_mlx/audio/aliases.json) feeds the same table so
    # ``rapid-mlx models`` is the canonical "what can I serve?" view
    # across every lane. ``audio_entries`` is already loaded + gated up
    # above (before the title count) so the count and this table agree on
    # the same snapshot (codex r4 NIT); nothing to re-load here.

    if audio_entries:
        audio_alias_width = max(
            24, max((len(e.alias) for e in audio_entries), default=0) + 2
        )
        print()
        if modality != "audio":
            print(f"  Audio models ({len(audio_entries)} aliases)")
        kind_width = max(
            len("Kind"), max(len(f"[audio:{e.type}]") for e in audio_entries)
        )
        family_width = max(len("Family"), max(len(e.family) for e in audio_entries))
        audio_header = (
            f"  {'Alias':<{audio_alias_width}} {'Size':<10} {'Kind':<{kind_width}} "
            f"{'Family':<{family_width}} {'HF id':<40}"
        )
        # Size the rule to THIS table's header, not the text table's width —
        # the text table's Tools/Reasoning columns are data-sized now (#1999),
        # so reusing its width would stretch every secondary rule.
        audio_sep = "  " + "─" * (len(audio_header) - 2)
        print(audio_sep)
        print(audio_header)
        print(audio_sep)
        for entry in audio_entries:
            kind_tag = f"[audio:{entry.type}]"
            print(
                f"  {entry.alias:<{audio_alias_width}} "
                f"{format_size(entry.hf_id):<10} {kind_tag:<{kind_width}} "
                f"{entry.family:<{family_width}} {entry.hf_id:<40}"
            )
        print(audio_sep)

    # Video-generation aliases, in their own tagged section for the same
    # reason audio has one: they are not chat models, and a catalog
    # consumer must be able to tell that from the output rather than by
    # hardcoding names (#1603). The ``[video:gen]`` Kind tag mirrors
    # ``[audio:tts]`` / ``[audio:stt]``.
    if video_profiles:
        video_alias_width = max(
            24, max((len(a) for a in video_profiles), default=0) + 2
        )
        print()
        if modality != "video-gen":
            print(f"  Video models ({len(video_profiles)} aliases)")
        video_header = (
            f"  {'Alias':<{video_alias_width}} {'Size':<10} {'Kind':<11} "
            f"{'Runtime':<13} {'HF id':<40}"
        )
        video_sep = "  " + "─" * (len(video_header) - 2)
        print(video_sep)
        print(video_header)
        print(video_sep)
        for alias in sorted(video_profiles):
            p = video_profiles[alias]
            runtime = "ready" if _video_alias_runtime_ready(alias) else "needs setup"
            print(
                f"  {alias:<{video_alias_width}} "
                f"{format_size(p.hf_path):<10} {'[video:gen]':<11} "
                f"{runtime:<13} {p.hf_path:<40}"
            )
        print(video_sep)

    # Image aliases carry an operation tag: text-to-image checkpoints use
    # ``[image:gen]`` and instruction-edit checkpoints use ``[image:edit]``;
    # FLUX.2 Klein and Qwen-Image 2.1 accept both request shapes and use
    # ``[image:both]``; the distilled Qwen-Image 2.1 Turbo is text-to-image only.
    # Besides keeping both out of chat catalogs, this lets GUI consumers expose
    # the right request shape without guessing capability from the alias.
    if image_profiles:
        from rapid_mlx.image.precision import is_qwen_image_21_turbo

        image_alias_width = max(
            24, max((len(a) for a in image_profiles), default=0) + 2
        )
        print()
        if modality != "image-gen":
            print(f"  Image models ({len(image_profiles)} aliases)")
        image_kinds = {}
        for alias, profile in image_profiles.items():
            folded_path = profile.hf_path.casefold().replace("_", "-")
            if (
                "flux2" in folded_path
                or "flux.2" in folded_path
                or "klein" in folded_path
                or (
                    "qwen-image-2.1" in folded_path
                    and not is_qwen_image_21_turbo(profile.hf_path)
                )
            ):
                image_kinds[alias] = "[image:both]"
            elif "qwen-image-edit" in folded_path:
                image_kinds[alias] = "[image:edit]"
            else:
                image_kinds[alias] = "[image:gen]"
        image_kind_width = max(len("Kind"), max(map(len, image_kinds.values())))
        image_header = f"  {'Alias':<{image_alias_width}} {'Size':<10} {'Kind':<{image_kind_width}} {'HF id':<40}"
        image_sep = "  " + "─" * (len(image_header) - 2)
        print(image_sep)
        print(image_header)
        print(image_sep)
        for alias in sorted(image_profiles):
            p = image_profiles[alias]
            kind_tag = image_kinds[alias]
            print(
                f"  {alias:<{image_alias_width}} "
                f"{format_size(p.hf_path):<10} {kind_tag:<{image_kind_width}} "
                f"{p.hf_path:<40}"
            )
        print(image_sep)

    print()
    print(
        "  Size is an approximate download footprint (weight+tokenizer); "
        "“—” = unknown. The exact size is confirmed at pull time."
    )
    print("  Narrow: `rapid-mlx models --search <term>` (alias match)")
    print("          `rapid-mlx models --modality text|audio|video-gen|image-gen`")
    print("  Pick a model: run `rapid-mlx recipe` for RAM-fit recommendations")
    print("  Tip: `rapid-mlx info <alias>` for the full per-model profile")
    print("       `rapid-mlx pull <alias>` to download")
    if modality not in ("audio", "video-gen", "image-gen"):
        print("       `rapid-mlx chat <alias>` for an interactive REPL")
    print("       `rapid-mlx serve <alias>` for an OpenAI-compatible server")
    if audio_entries:
        print("       `rapid-mlx serve kokoro|whisper-large-v3|parakeet` for audio")
    # User mappings are rendered explicitly so support output never makes a
    # private nickname look like an immutable catalog alias.
    from rapid_mlx.model_aliases import list_builtin_aliases, user_alias_reserved_names
    from rapid_mlx.user_aliases import validated_user_aliases

    user_aliases = validated_user_aliases(
        list_builtin_aliases(), user_alias_reserved_names()
    )
    if user_aliases:
        print()
        print(f"  User aliases ({len(user_aliases)})")
        for name, target in sorted(user_aliases.items()):
            print(f"  {name} -> {target}")
    print()
    if hint:
        print(hint)
    else:
        _print_next_step()


def _format_pull_duration(seconds: float) -> str:
    """Render a duration as ``Xs`` (< 60s) or ``Xm Ys`` (>= 60s).

    Sub-minute keeps one decimal so a 4.2s pull doesn't read as ``4s``;
    once we cross a minute the decimals are noise. ``round`` (not
    ``int``) on the whole-second branch means ``119.9s`` reads as
    ``2m 0s`` instead of ``1m 59s``.
    """
    if seconds < 0:
        seconds = 0.0
    if seconds < 60:
        return f"{seconds:.1f}s"
    total = int(round(seconds))
    minutes, secs = divmod(total, 60)
    return f"{minutes}m {secs}s"


def _snapshot_size_bytes(path) -> int | None:
    """Sum one snapshot's unique file payloads without revision double-counts.

    The HF cache stores ``snapshots/<rev>/<file>`` as symlinks into
    ``blobs/<sha>``. When a repository root is the fallback input, select its
    active revision rather than walking blobs plus every historical snapshot.
    Inspect entries without following links, then count each resolved payload
    inode once so duplicate snapshot links cannot inflate the total.
    Quietly tolerates partial / missing trees so the summary line is
    a print, not a crash, in degenerate cache states.
    """
    import os as _os
    from pathlib import Path

    root = Path(path)
    if not root.exists():
        return None
    snapshots = root / "snapshots"
    if snapshots.is_dir():
        revision = None
        try:
            revision = (root / "refs" / "main").read_text().strip()
        except Exception:
            pass
        if revision and (snapshots / revision).is_dir():
            root = snapshots / revision
        else:
            try:
                revisions = sorted(p for p in snapshots.iterdir() if p.is_dir())
            except OSError:
                revisions = []
            if not revisions:
                return None
            root = revisions[-1]
    total = 0
    seen_payloads: set[tuple[int, int]] = set()
    try:
        for entry in root.rglob("*"):
            try:
                link_stat = entry.stat(follow_symlinks=False)
                if _os.path.islink(entry):
                    payload_stat = entry.stat()
                elif entry.is_file():
                    payload_stat = link_stat
                else:
                    continue
                identity = (payload_stat.st_dev, payload_stat.st_ino)
                if identity not in seen_payloads:
                    seen_payloads.add(identity)
                    total += payload_stat.st_size
            except OSError:
                continue
    except OSError:
        pass
    return total or None


def _external_tree_size_bytes(path: str) -> int:
    """Logical external-tree bytes, following shared files only once."""
    total = 0
    seen: set[tuple[int, int]] = set()

    def inaccessible(error: OSError) -> None:
        raise error

    for current, _directories, files in os.walk(
        path, followlinks=False, onerror=inaccessible
    ):
        for name in files:
            stat = os.stat(os.path.join(current, name), follow_symlinks=True)
            identity = (stat.st_dev, stat.st_ino)
            if identity in seen:
                continue
            seen.add(identity)
            total += stat.st_size
    return total


def _narrow_to_subfolder(repo_id: str, snapshot_dir):
    """Narrow a snapshot root to the catalog subfolder a filtered pull serves.

    A repo that ships one folder per quantization holds far more on disk than
    any single alias needs; sizing or fingerprinting the ROOT would include
    sibling quant folders left by earlier pulls. Returns the subfolder path
    when ``repo_id`` is a catalog alias with one, else the root unchanged.
    Shared by the transfer account and the pull summary so both key on the
    same directory.
    """
    import os as _os

    from rapid_mlx.model_aliases import resolve_subfolder

    _sub = resolve_subfolder(repo_id)
    if _sub:
        _candidate = _os.path.join(str(snapshot_dir), _sub)
        if _os.path.isdir(_candidate):
            return _candidate
    return snapshot_dir


def _model_snapshot_size_bytes(repo_id: str, snapshot_dir) -> int | None:
    """Best-effort size of exactly the catalog-selected checkpoint tree."""
    try:
        return _snapshot_size_bytes(_narrow_to_subfolder(repo_id, snapshot_dir))
    except Exception:
        return None


def _hf_cache_root(repo_id: str):
    """HF cache ``models--<id>`` dir for ``repo_id``, or None.

    Pure path computation from the hub cache (no network). Handles BOTH
    ``owner/repo`` and single-component repo ids (Codex #2392 #2): ``owner/repo``
    maps to ``models--owner--repo``; a bare ``repo`` (no ``/``) maps to
    ``models--repo`` — HF's real layout. Prefers HF's own ``repo_name_to_id``
    when the installed version exposes it, else reconstructs locally.
    """
    from pathlib import Path

    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except Exception:
        return None
    try:
        from huggingface_hub.utils import repo_name_to_id  # type: ignore[attr-defined]

        _cache_id = repo_name_to_id(repo_id)
    except Exception:
        _cache_id = repo_id.replace("/", "--")
    return Path(HF_HUB_CACHE) / f"models--{_cache_id}"


def _active_hf_snapshot_path(repo_id: str):
    """Resolve the active local snapshot written by the mirror, if readable."""
    from rapid_mlx.model_aliases import resolve_hub_model, resolve_revision

    revision = resolve_revision(repo_id)
    if revision is not None:
        repo_id = resolve_hub_model(repo_id)
    root = _hf_cache_root(repo_id)
    if root is None:
        return None
    if revision is not None:
        snapshot = root / "snapshots" / revision
        return snapshot if snapshot.is_dir() else None
    try:
        revision = (root / "refs" / "main").read_text().strip()
        snapshot = root / "snapshots" / revision
        return snapshot if revision and snapshot.is_dir() else root
    except Exception:
        return root


def _emit_completed_model_pull(
    repo_id: object,
    source: object,
    snapshot_dir=None,
    *,
    resolve_active_snapshot: bool = False,
) -> None:
    """Emit one successful transfer without allowing sizing to affect the pull."""
    from rapid_mlx.telemetry.model_events import emit_model_pulled

    try:
        if resolve_active_snapshot:
            snapshot_dir = _active_hf_snapshot_path(str(repo_id))
        size = (
            _model_snapshot_size_bytes(str(repo_id), snapshot_dir)
            if snapshot_dir is not None
            else None
        )
    except Exception:
        size = None
    emit_model_pulled(repo_id, source, size)


def _nested_checkpoint_ignore(repo_id: str, revision: str | None) -> list[str] | None:
    """``ignore_patterns`` for sibling quantization folders.

    Fails closed through the Hub retry path: silently fetching every variant
    would break the disk budget the size check approved for the root only.
    Offline pulls download nothing, so they skip the listing.
    """
    if _offline_hub_mode_active():
        return None
    from huggingface_hub import list_repo_files

    from rapid_mlx.byom.preflight import nested_checkpoint_ignore_patterns

    return nested_checkpoint_ignore_patterns(
        _retry_hub_download(
            lambda: list_repo_files(repo_id, revision=revision), repo_id
        )
    )


def _blob_identifier(repo_root) -> tuple[tuple[str, int, int], ...]:
    """Sorted ``(name, size, mtime_ns)`` for every real blob under ``blobs/``.

    The stable transfer signal for the pull account (Codex #2392): a NEW or
    MODIFIED blob is the only thing that means bytes crossed the wire. A warm
    pull that merely re-links snapshot symlinks to already-present blobs
    leaves ``blobs/`` untouched (identical fingerprint => cached); a genuine
    fetch creates a new blob (changed); a repair of a corrupt/truncated blob
    changes its size/mtime (changed). This is robust to ``main`` moving to a
    snapshot assembled entirely from blobs already present locally — which
    transfers NOTHING and must be reported cached, whereas comparing the
    snapshot TREE (changed paths) would falsely report a download (Codex #2392).

    ``.incomplete*`` scratch files are excluded — HF prunes/creates them as
    churn that has nothing to do with this pull's outcome. ``repo_root`` may
    be None (no cache entry yet) -> empty fingerprint.
    """
    import os as _os

    if not repo_root:
        return ()
    blob_dir = repo_root / "blobs"
    if not blob_dir.is_dir():
        return ()
    rows: list[tuple[str, int, int]] = []
    try:
        names = _os.listdir(blob_dir)
    except OSError:
        return ()
    for name in names:
        if name.startswith(".incomplete"):
            continue
        p = blob_dir / name
        try:
            if p.is_file():
                st = p.stat()
                rows.append((name, st.st_size, st.st_mtime_ns))
        except OSError:
            continue
    return tuple(sorted(rows))


def _model_pull_blob_identifier(
    repo_id: str,
) -> tuple[tuple[str, int, int], ...] | None:
    """Best-effort blob fingerprint for telemetry transfer accounting.

    ``None`` leaves transfer status unknown, so callers suppress the success
    event: without both fingerprints, they cannot distinguish a warm cache
    from a download.
    """
    try:
        return _blob_identifier(_hf_cache_root(repo_id))
    except Exception:
        return None


def _print_pull_summary(
    repo_id: str,
    snapshot_dir,
    elapsed: float,
    *,
    was_cached: bool | None = None,
    allow_patterns: list[str] | None = None,
) -> None:
    """Emit the one-line ``Downloaded ... — <size> in <duration>`` summary.

    ``was_cached`` is the downloader's authoritative "nothing was transferred
    this pull" verdict (issue #2349):
    * ``True``  — the mirror/HF transfer account proves zero bytes were
      fetched -> "Already cached ... verified (nothing to download)".
    * ``False`` — the downloader reports it fetched bytes -> "Downloaded".
    * ``None``  — unknown (e.g. the HF-fallback's downloader could not prove
      either way) -> "Downloaded", never a false cache claim.
    For the HF-fallback path the account is the on-disk snapshot file
    inventory before vs after the pull (a stable seam, Codex #2392) — never
    huggingface_hub's tqdm progress internals. A moved ``main`` that fetches
    new blobs changes the inventory and reports a real download.
    """
    # A filtered pull fetched one folder, but the snapshot root may also
    # hold quant folders left by earlier pulls of a sibling alias. Sizing
    # the root would report those as part of THIS download.
    if allow_patterns is None:
        size = _model_snapshot_size_bytes(repo_id, snapshot_dir)
    else:
        import fnmatch
        from pathlib import Path

        try:
            root = Path(snapshot_dir)
            size = sum(
                path.stat().st_size
                for path in root.rglob("*")
                if path.is_file()
                and any(
                    fnmatch.fnmatchcase(path.relative_to(root).as_posix(), pattern)
                    for pattern in allow_patterns
                )
            )
        except OSError:
            size = None
    size_text = _format_bytes(size) if size is not None else "unknown size"
    # "Already cached" only on a proven no-transfer (``was_cached is True``);
    # ``None`` (unknown) falls through to "Downloaded" rather than a false
    # cache claim.
    if was_cached is True:
        print(
            f"  Already cached {repo_id} — {size_text} verified (nothing to download)"
        )
    else:
        print(
            f"  Downloaded {repo_id} — {size_text} in {_format_pull_duration(elapsed)}"
        )


_pending_model_pull_event: tuple[object, object, object, bool] | None = None


def _emit_pull_activation() -> None:
    """Record one successful v2 model pull after all runtime assets complete."""

    if _pending_model_pull_event is not None:
        repo_id, source, snapshot_dir, transferred = _pending_model_pull_event
        if transferred:
            _emit_completed_model_pull(repo_id, source, snapshot_dir)


def _escape_glob_literal(name: str) -> str:
    """Make ``name`` match literally in a fnmatch ``allow_patterns`` string.

    ``snapshot_download``'s ``allow_patterns`` are fnmatch-style globs, so a
    folder whose name happens to contain a glob metacharacter (``[``, ``]``,
    ``*``, ``?``) would otherwise broaden the match to other folders. Wrapping
    each metacharacter in a one-character character class (``[[]`` matches a
    literal ``[``) pins the pattern to exactly that folder. Real quant names
    (``4bit``, ``mxfp4``) never hit this, but the selector claims to handle
    arbitrary multi-variant repos, so it must not corrupt their folder names.
    """
    from ._download_gate import _escape_variant_glob_literal

    return _escape_variant_glob_literal(name)


def _resolve_variant_allow_patterns(
    repo_id: str, bits: str | None, fmt: str | None, revision: str | None = None
) -> list[str] | None:
    """Map ``--bits``/``--format`` to ``snapshot_download`` patterns.

    A multi-variant repo ships every quantization side by side as TOP-LEVEL
    folders (``LiquidAI/LFM2.5-2.6B-MLX`` holds ``4bit/ 5bit/ 6bit/ 8bit/
    bf16/ mxfp4/ mxfp8/ nvfp4/``). ``--bits N`` or ``--format F`` selects the
    ``<N>bit`` / ``<F>`` folder so a constrained Mac fetches only that
    variant instead of all of them (~20 GB in the LFM case).

    Returns ``[f"{folder}/*"]`` for the requested variant, or ``None`` when no
    selector was given (caller keeps the existing catalog-driven narrowing).
    Raises ``VariantNotFoundError`` with the available folders when the
    requested variant does not exist — so we fail clearly and cheaply (a file
    listing, not a download) before touching any weights. The enumeration uses
    the same top-level ``list_repo_tree`` read the mirror/catalog already rely
    on; only folder names are inspected, never file bytes.

    ``--bits`` and ``--format`` select the SAME dimension (a single variant
    folder), so the CLI exposes them as a mutually exclusive group; this helper
    rejects both being set as a defensive guard for programmatic callers.
    """
    if bits is None and fmt is None:
        return None
    if bits and fmt:
        raise ValueError("--bits and --format are mutually exclusive; pick one")
    # An explicit-but-empty selector (e.g. ``--format ""``) is a user error, not
    # "no selector" — reject it instead of silently doing an unrestricted pull.
    if bits == "" or fmt == "":
        raise ValueError(
            "--bits/--format was supplied but is empty; pass a value or drop the flag"
        )
    from rapid_mlx.byom.preflight import GGUF_FORMAT_MESSAGE, gguf_format_requested

    if gguf_format_requested(fmt):
        raise ValueError(GGUF_FORMAT_MESSAGE)
    from huggingface_hub import HfApi, RepoFolder
    from huggingface_hub.errors import RepositoryNotFoundError

    # At this point exactly one of bits/fmt is a truthy non-empty value (the
    # None/empty/both cases all returned or raised above), so ``requested`` is
    # a real folder name string.
    requested = f"{bits}bit" if bits else (fmt or "")
    pattern = f"{_escape_glob_literal(requested)}/*"
    if revision:
        from rapid_mlx._mirror import _packaged_digest_info

        if _packaged_digest_info(repo_id, revision, [pattern]) is not None:
            return [pattern]
    try:
        tree = list(
            HfApi().list_repo_tree(
                repo_id, recursive=False, **({"revision": revision} if revision else {})
            )
        )
    except RepositoryNotFoundError:
        raise
    folders = sorted(e.path for e in tree if isinstance(e, RepoFolder))
    if requested not in folders:
        raise VariantNotFoundError(repo_id, requested, available=folders)
    # The folder is validated to exist literally; escape glob metacharacters so
    # a weird folder name can't broaden the match to other siblings.
    return [pattern]


class VariantNotFoundError(Exception):
    """The user asked for a variant a multi-variant repo does not ship."""

    def __init__(self, repo_id: str, requested: str, available: list[str]):
        self.repo_id = repo_id
        self.requested = requested
        self.available = available
        super().__init__(f"no '{requested}' variant in {repo_id}")


def _sync_pulled_variant_marker(repo_id: str, variant: str | None) -> None:
    """Commit the serving choice that corresponds to a successful pull.

    Every downloader success path must make the same metadata transition:
    an explicit ``--bits/--format`` pull records its selected subfolder, while
    an ordinary pull clears an older selection.  Keeping this after-download
    transaction in one helper prevents the mirror early-return and the
    HuggingFace fallback from drifting apart again.

    Marker I/O is best-effort because the checkpoint download has already
    completed.  A failed explicit update is still surfaced: without that
    warning, a later bare-repository ``serve`` could silently reuse an older
    or default checkpoint.
    """
    if variant is not None:
        marker_updated = False
        try:
            from rapid_mlx._download_gate import persist_pulled_variant

            marker_updated = persist_pulled_variant(repo_id, variant)
        except Exception:
            pass
        if not marker_updated:
            print(
                f"  Warning: downloaded {variant}/, but could not "
                "record that serving choice in the model cache. "
                f"`rapid-mlx serve {repo_id}` may select an older or "
                "default checkpoint. Fix the cache permissions and "
                "re-run this pull."
            )
        return

    try:
        from rapid_mlx._download_gate import clear_pulled_variant

        clear_pulled_variant(repo_id)
    except Exception:
        pass


def _pull_retry_command(args) -> str:
    model = getattr(args, "_original_alias", None) or args.model
    parts = ["rapid-mlx", "pull", shlex.quote(model)]
    if getattr(args, "bits", None):
        parts += ["--bits", shlex.quote(str(args.bits))]
    if getattr(args, "format", None):
        parts += ["--format", shlex.quote(str(args.format))]
    return " ".join(parts)


def _verify_pulled_snapshot(repo_id, snapshot_path, *, retry_hint, **kwargs):
    """Verify a pull, repairing only corrupt files once at the same commit."""
    from pathlib import Path

    from rapid_mlx._download_gate import _is_repo_blob
    from rapid_mlx.model_downloads import hf_hub_download
    from rapid_mlx.model_integrity import ModelIntegrityError, verify_snapshot

    try:
        verify_snapshot(repo_id, snapshot_path, **kwargs)
        return False
    except ModelIntegrityError as exc:
        if not exc.corrupt_files:
            raise
        corrupt_files = exc.corrupt_files

    snapshot = Path(snapshot_path)
    repo_root = _hf_cache_root(repo_id)
    try:
        if kwargs.get("local_files_only"):
            raise ModelIntegrityError("Repair requires an online pull")
        for name in corrupt_files:
            file = snapshot / name
            # Reuse the cache ownership check, including its two-hop shared
            # store validation. Never follow a link into another repository.
            if not file.parent.resolve().is_relative_to(snapshot.resolve()):
                raise ModelIntegrityError(f"Unsafe snapshot path: {name}")
            if file.is_symlink():
                if repo_root is None or not _is_repo_blob(str(file), str(repo_root)):
                    raise ModelIntegrityError(f"Unsafe blob link: {name}")
                file.resolve().unlink()
            file.unlink()
            run_cancellable_download(
                lambda name=name: _retry_hub_download(
                    lambda: hf_hub_download(
                        repo_id, name, revision=snapshot.name, force_download=True
                    ),
                    repo_id,
                ),
                retry_hint=retry_hint,
            )
        verify_snapshot(repo_id, snapshot_path, **kwargs)
    except (ModelIntegrityError, OSError) as exc:
        print(
            f"  Error: Download is corrupt: {', '.join(corrupt_files)} ({exc})",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
    return True


def _pull_repository(
    args,
    *,
    allow_patterns_override: list[str] | None = None,
    revision_override: str | None = None,
    emit_lifecycle_event: bool = True,
):
    """Download one repository through the normal mirror/HF pipeline."""
    import time

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HFValidationError
    from huggingface_hub.utils import RepositoryNotFoundError

    repo_id = args.model  # already alias-resolved by main()
    emit_lifecycle_event = emit_lifecycle_event and bool(
        getattr(args, "_emit_pull_lifecycle_event", True)
    )
    t0 = time.monotonic()

    # Surface the staleness nudge up front. pull has no ``--json`` form,
    # so there is no machine-readable mode whose stderr must stay clean.
    if not getattr(args, "json", False):
        from rapid_mlx._version_check import print_staleness_warning_if_any

        print_staleness_warning_if_any()

    # #2145: resolve an explicit ``--bits``/``--format`` variant up front via a
    # cheap file listing (no weight download). A requested variant that the
    # repo does not ship fails here with the available folders listed, before
    # any weights are touched.
    _bits = getattr(args, "bits", None)
    _fmt = getattr(args, "format", None)
    try:
        variant_allow = (
            list(allow_patterns_override)
            if allow_patterns_override is not None
            else _retry_hub_download(
                lambda: _resolve_variant_allow_patterns(
                    repo_id,
                    _bits,
                    _fmt,
                    **({"revision": revision_override} if revision_override else {}),
                ),
                repo_id,
            )
        )
    except ValueError as e:
        print(f"\n  Error: {e}", file=sys.stderr)
        sys.exit(1)
    except VariantNotFoundError as e:
        shown = getattr(args, "_original_alias", repo_id)
        print(f"\n  Error: '{shown}' has no '{e.requested}' variant.", file=sys.stderr)
        if e.available:
            print(
                "  Available variant folder(s): " + ", ".join(e.available) + ".",
                file=sys.stderr,
            )
        else:
            print(
                "  The repo exposes no variant folders — it is a single-variant repo.",
                file=sys.stderr,
            )
        print(
            "  Pick one with --bits <N> or --format <name>, or pull the repo without a selector.",
            file=sys.stderr,
        )
        sys.exit(1)
    except Exception as exc:
        rendered = render_hub_error(exc, repo_id)
        if rendered is not None:
            print(f"\n{rendered}\n", file=sys.stderr)
            raise SystemExit(1) from None
        raise

    # Only a primary model pull owns serving-choice metadata. Runtime asset
    # allow-pattern overrides select dependency files, not a checkpoint, and
    # therefore leave any model variant marker untouched.
    _owns_variant_marker = allow_patterns_override is None
    _selected_variant = (
        None if _bits is None and _fmt is None else (f"{_bits}bit" if _bits else _fmt)
    )

    # The pull summary says "already cached / nothing to download" only from
    # the DOWNLOADER's own transfer account (mirror/HF bytes fetched), never
    # from a filesystem guess. ``_was_cached`` is threaded to the summary.
    _was_cached: bool | None = None
    _mirror_out: dict = {}

    # Reclaim abandoned per-attempt scratch files for this repo. The helper
    # keeps resumable ``<etag>.incomplete`` files, regardless of age.
    try:
        from rapid_mlx._download_gate import _format_size, reap_orphan_incomplete_blobs

        _reaped, _bytes = reap_orphan_incomplete_blobs(repo_id)
        if _reaped:
            print(
                f"  Cleaned up {_reaped} abandoned download file(s) "
                f"from earlier interrupted pulls ({_format_size(_bytes)})."
            )
    except Exception:
        pass

    # R2-first / HuggingFace-fallback per file. Default mirror is
    # ``https://models.rapidmlx.com``; set ``RAPID_MLX_MODEL_MIRROR=""``
    # to force HF only. The function prints its own progress + summary.
    if _cache_runnability(repo_id) is not True:
        from rapid_mlx.byom.preflight import inform_if_footprint_exceeds_memory

        inform_if_footprint_exceeds_memory(
            repo_id, original_alias=getattr(args, "_original_alias", None)
        )
    try:
        # A pinned revision goes through the mirror too: the mirror accepts a
        # file for an exact commit only when its bytes are proven identical
        # to that commit, and falls back to HF per file otherwise.
        mirror_ok = run_cancellable_download(
            lambda: (
                _try_mirror_prefetch(
                    repo_id,
                    allow_patterns=variant_allow,
                    out=_mirror_out,
                    revision=revision_override,
                )
                if revision_override
                else _try_mirror_prefetch(
                    repo_id, allow_patterns=variant_allow, out=_mirror_out
                )
            ),
            retry_hint="  Retry: "
            + (getattr(args, "_pull_retry_command", None) or _pull_retry_command(args)),
        )
    except Exception as exc:
        import errno

        from rapid_mlx._mirror import MirrorOnlyPullError, ResumableDownloadError
        from rapid_mlx.telemetry.model_events import emit_model_pull_failed

        if isinstance(exc, (MirrorOnlyPullError, ResumableDownloadError)) or (
            isinstance(exc, OSError) and exc.errno == errno.ENOSPC
        ):
            if emit_lifecycle_event:
                emit_model_pull_failed(
                    exc, model_ref=repo_id, source=_mirror_out.get("source")
                )
            print(f"\n{render_hub_error(exc, repo_id) or str(exc)}\n", file=sys.stderr)
            retry = getattr(args, "_pull_retry_command", None) or _pull_retry_command(
                args
            )
            print(f"  Retry: {retry}", file=sys.stderr)
            raise SystemExit(1) from None
        if _is_transient_hub_error(exc):
            mirror_ok = False
            print("  Mirror connection interrupted; trying Hugging Face.")
        else:
            if emit_lifecycle_event:
                emit_model_pull_failed(
                    exc, model_ref=repo_id, source=_mirror_out.get("source")
                )
            raise
    if mirror_ok:
        from pathlib import Path

        try:
            from huggingface_hub.constants import HF_HUB_CACHE

            cache_root = Path(HF_HUB_CACHE)
        except Exception:
            cache_root = Path.home() / ".cache" / "huggingface" / "hub"
        owner, _, repo = repo_id.partition("/")
        repo_root = cache_root / f"models--{owner}--{repo}"
        try:
            # A pinned pull lands in ``snapshots/<sha>`` and writes no ref.
            rev = (
                revision_override
                if revision_override and revision_override != "main"
                else (repo_root / "refs" / "main").read_text().strip()
            )
            snapshot_dir = repo_root / "snapshots" / rev
            print(f"  Cached at: {snapshot_dir}")
        except OSError:
            snapshot_dir = repo_root
            print(f"  Cached at: {repo_root}")
        from rapid_mlx.model_aliases import resolve_subfolder

        integrity_allow = variant_allow
        if integrity_allow is None:
            from rapid_mlx.model_aliases import subfolder_allow_patterns

            integrity_allow = subfolder_allow_patterns(repo_id)
        repaired = _verify_pulled_snapshot(
            repo_id,
            snapshot_dir,
            retry_hint="  Retry: "
            + (getattr(args, "_pull_retry_command", None) or _pull_retry_command(args)),
            revision=revision_override or snapshot_dir.name,
            allow_patterns=integrity_allow,
            local_files_only=_offline_hub_mode_active(),
        )
        # ``network_fetch`` is the mirror's authoritative "any bytes fetched
        # this pull" verdict (covers a fetched zero-byte file, codex #4).
        _was_cached = not repaired and not _mirror_out.get("network_fetch", True)
        # Commit the same pulled-variant transition as the HF fallback before
        # taking this early return.  The default mirror is the common path, so
        # dropping the selection here would make a successful ``pull --bits``
        # impossible to recover from a later bare-repository ``serve``.
        if _owns_variant_marker:
            _sync_pulled_variant_marker(repo_id, _selected_variant)
        args._telemetry_pull_source = _mirror_out.get("source")
        args._telemetry_pull_snapshot_dir = snapshot_dir
        args._telemetry_pull_transferred = _was_cached is not True
        _print_pull_summary(
            repo_id,
            snapshot_dir,
            time.monotonic() - t0,
            was_cached=_was_cached,
            **(
                {"allow_patterns": allow_patterns_override}
                if allow_patterns_override is not None
                else {}
            ),
        )
        return
    # Mirror returned False — fall through to plain snapshot_download.
    # Either the catalog was unreachable, the alias isn't catalog-listed,
    # or one or more files failed both R2 and HF in the per-file pool.
    # snapshot_download will retry from HF with its own (more robust)
    # error reporting.
    # The Hub reuses completed blobs. In-flight files may resume or restart,
    # depending on the installed Hub version and server Range support.
    print(f"\n  Pulling {repo_id} from HuggingFace ...")
    print("  Completed files stay cached; an in-flight file may restart.")
    try:
        from rapid_mlx.model_aliases import resolve_subfolder

        # A repo that ships one folder per quantization holds many times
        # more than any one alias needs — unfiltered, this fetches all
        # eight LFM2.5-2.6B checkpoints (~20 GB) to serve 1.6 GB of them.
        #
        # The narrowing applies even when the operator typed the bare repo
        # id rather than the alias, because every other consumer already
        # keys on the repo id and reaches inside: the download gate sizes
        # the subfolder, ``is_repo_cached`` probes the subfolder, and the
        # loader opens the subfolder. Pulling the whole repo here would
        # make the gate's "1.5 GiB" quote a lie and leave seven
        # checkpoints on disk that nothing can serve. It is announced
        # rather than silent so ``pull <repo-id>`` never quietly does
        # something narrower than it was asked.
        # An explicit --bits/--format selection (variant_allow) always wins over
        # the catalog-driven subfolder narrowing; otherwise fall back to the
        # catalog subfolder (one checkpoint per quantization).
        if allow_patterns_override is not None:
            _allow = variant_allow
            print("  Fetching only the runtime data files declared by Rapid-MLX.")
        elif variant_allow is not None:
            _allow = variant_allow
            # Literal folder name the user asked for (e.g. "4bit"). Derived
            # from the raw selectors, NOT from the (glob-escaped) pattern, so
            # user-facing messages and catalog comparison show the real name
            # even when it contains glob metacharacters.
            _variant_name = f"{_bits}bit" if _bits else (_fmt or "")
            # The explicit --bits/--format selection wins over any catalog
            # alias narrowing (resolve_subfolder); say so so the override is
            # visible rather than silent.
            _alias_subfolder = resolve_subfolder(repo_id)
            if _alias_subfolder and _alias_subfolder != _variant_name:
                print(
                    f"  User --bits/--format '{_variant_name}' overrides the "
                    f"catalog's '{_alias_subfolder}/' alias narrowing."
                )
            print(
                f"  Fetching only the {_variant_name}/ variant "
                f"(selected with --bits/--format)."
            )
        else:
            _subfolder = resolve_subfolder(repo_id)
            if _subfolder:
                print(
                    f"  This repo ships one checkpoint per quantization; "
                    f"fetching only {_subfolder}/ (the folder rapid-mlx serves)."
                )
            from rapid_mlx.model_aliases import subfolder_allow_patterns

            _allow = subfolder_allow_patterns(repo_id)
        # HF-fallback runs only after a mirror miss — but a cached HF no-op is
        # still possible and must be labelled "Already cached", so account the
        # TRANSFER from the BLOB store (Codex #2392), never huggingface_hub's
        # tqdm progress internals and never the snapshot tree: a NEW/MODIFIED
        # blob is the only thing meaning bytes crossed the wire. Capture the
        # repo's ``blobs/`` inventory BEFORE the pull then AFTER. Identical =>
        # zero bytes crossed this pull (cache hit) — even if ``main`` moved to
        # a snapshot assembled from blobs already present locally, or a warm
        # re-link recreated snapshot symlinks; any changed blob (new file, or
        # a repaired corrupt/truncated blob whose size/mtime changed) => a real
        # download. ``_hf_cache_root`` resolves the cache entry (no network).
        # The mirror may have ALREADY fetched some blobs before it returned
        # False (a partial/failed attempt). Those bytes must still count: honor
        # whatever the mirror reported on ANY exit path (Codex #2353). The R5
        # per-file aggregation sets ``_mirror_out["network_fetch"]`` on the
        # mirror's success AND partial-miss returns, so a partial mirror
        # transfer forces "Downloaded" even when the snapshot_download that
        # follows is a no-op.
        _mirror_fetched = _mirror_out.get("network_fetch", False)
        _cache_root = _hf_cache_root(repo_id)
        _before = _blob_identifier(_cache_root)
        download_kwargs: dict[str, object] = (
            {"revision": revision_override} if revision_override else {}
        )
        _ignore = (
            None if _allow else _nested_checkpoint_ignore(repo_id, revision_override)
        )
        if _allow:
            download_kwargs["allow_patterns"] = _allow
        elif _ignore:
            # A root checkpoint published alongside one folder per
            # quantization: fetch the root the loader serves, not every copy.
            print(
                "  This repo also ships "
                + ", ".join(p[:-2] for p in _ignore)
                + " variant folders; fetching only the root checkpoint."
            )
            download_kwargs["ignore_patterns"] = _ignore
        path = run_cancellable_download(
            lambda: _retry_hub_download(
                lambda: snapshot_download(repo_id, **download_kwargs), repo_id
            ),
            retry_hint="  Retry: "
            + (getattr(args, "_pull_retry_command", None) or _pull_retry_command(args)),
        )
        _verify_pulled_snapshot(
            repo_id,
            path,
            retry_hint="  Retry: "
            + (getattr(args, "_pull_retry_command", None) or _pull_retry_command(args)),
            revision=revision_override,
            allow_patterns=_allow,
            ignore_patterns=_ignore,
            local_files_only=_offline_hub_mode_active(),
        )
        _after = _blob_identifier(_cache_root)
        _was_cached = (_before == _after and _before != ()) and not _mirror_fetched
        # #2340: apply the identical successful-pull metadata transaction on
        # both download paths. A runtime-asset allow-pattern does not own model
        # serving-choice metadata and therefore performs no marker transition.
        if _owns_variant_marker:
            _sync_pulled_variant_marker(repo_id, _selected_variant)
        # A snapshot retry may recover only missing metadata after the mirror
        # already transferred every weight. Keep that weight-origin verdict.
        args._telemetry_pull_source = _mirror_out.get("source", "hf")
        args._telemetry_pull_snapshot_dir = path
        args._telemetry_pull_transferred = _was_cached is not True
    except HFValidationError as exc:
        if emit_lifecycle_event:
            from rapid_mlx.telemetry.model_events import emit_model_pull_failed

            emit_model_pull_failed(exc, model_ref=repo_id, source="hf")
        # Malformed HF repo id (e.g. ``foo/bar/baz``) — surface the same
        # friendly "unknown model" hint the alias path uses instead of a
        # raw stack trace.
        shown = getattr(args, "_original_alias", repo_id)
        print(
            f"\n  Error: '{shown}' is not a valid HuggingFace repo id "
            "(expected ``namespace/name``).",
            file=sys.stderr,
        )
        _print_unknown_model_help(
            shown, full_path_example="mlx-community/Qwen3.5-9B-4bit"
        )
        sys.exit(1)
    except Exception as e:
        if emit_lifecycle_event:
            from rapid_mlx.telemetry.model_events import emit_model_pull_failed

            emit_model_pull_failed(e, model_ref=repo_id, source="hf")
        from rapid_mlx.telemetry.model_events import pull_error_class

        error_class = pull_error_class(e)
        retry = getattr(args, "_pull_retry_command", None) or _pull_retry_command(args)
        rendered = render_hub_error(e, repo_id, retry_command=retry)
        if rendered is not None and error_class != "not_found":
            print(f"\n{rendered}\n", file=sys.stderr)
            if retry not in rendered:
                print(f"  Retry: {retry}", file=sys.stderr)
            raise SystemExit(1) from None
        is_404 = isinstance(e, RepositoryNotFoundError) or (
            "404" in str(e) or "not found" in str(e).lower()
        )
        if is_404:
            shown = getattr(args, "_original_alias", repo_id)
            print(
                f"\n  Error: Model '{shown}' not found on HuggingFace.", file=sys.stderr
            )
            print(_hub_not_found_hint(shown), end="")
            print(
                "  Use an exact `namespace/repository-name` ID, for example "
                "`mlx-community/Qwen3.5-9B-4bit`."
            )
            sys.exit(1)
        raise
    print(f"  Cached at: {path}")
    _print_pull_summary(
        repo_id,
        path,
        time.monotonic() - t0,
        was_cached=_was_cached,
        **(
            {"allow_patterns": allow_patterns_override}
            if allow_patterns_override is not None
            else {}
        ),
    )


def _pinned_checkpoint_revision(repo_id: str) -> str | None:
    """Catalog or image/video checkpoint commit, or ``None``."""
    from rapid_mlx._download_gate import IMAGE_MODEL_REVISIONS
    from rapid_mlx.model_aliases import resolve_revision
    from rapid_mlx.video.wan import WAN_REVISIONS

    return (
        resolve_revision(repo_id)
        or IMAGE_MODEL_REVISIONS.get(repo_id)
        or WAN_REVISIONS.get(repo_id)
    )


# Commands that download into or delete from the Hugging Face cache. They
# operate on the Hub repo id, never on a model found in an external folder.
_HF_CACHE_COMMANDS = frozenset({"pull", "rm"})


def pull_command(args):
    """Download a model and prepare every catalog-declared requirement."""
    if getattr(args, "check", False):
        from rapid_mlx.byom.reference_check import check_command

        check_command(args)
        return

    import copy

    from ._hf_logging import quiet_hf_progress_bars_off_terminal

    quiet_hf_progress_bars_off_terminal()

    # Every nested runtime-asset pull retries the user's original request,
    # preserving its selected variant and pinned dependency set.
    args._pull_retry_command = _pull_retry_command(args)

    from rapid_mlx._download_gate import (
        IMAGE_MODEL_DATA_FILES,
        IMAGE_MODEL_REVISIONS,
        SD35_REPO,
        image_runtime_assets_for,
    )
    from rapid_mlx.audio.registry import runtime_assets_for
    from rapid_mlx.audio.runtime_requirements import AudioRuntimePreparationError

    primary_repo = args.model
    primary_args = args
    # ``main()`` normally resolves aliases before dispatch, but keep this
    # data-only security boundary fail-closed for direct/internal calls too.
    from rapid_mlx.model_aliases import (
        resolve_hub_model,
        resolve_profile,
        resolve_revision,
    )

    resolved_primary = resolve_hub_model(primary_repo)
    if resolved_primary != primary_repo and (
        resolved_primary in IMAGE_MODEL_DATA_FILES
        or resolve_revision(primary_repo) is not None
    ):
        primary_args = copy.copy(args)
        primary_args._original_alias = (
            getattr(args, "_original_alias", None) or primary_repo
        )
        primary_args.model = resolved_primary
        primary_repo = resolved_primary

    if getattr(args, "with_ref2va", False) and primary_repo != "Pika-Labs/Pika-H3-Flex":
        raise ValueError("--with-ref2va is only supported for Pika H3 Flex")

    from rapid_mlx.byom.preflight import _check_catalog_memory_fit

    memory_args = copy.copy(primary_args)
    memory_args.command = "pull"
    _check_catalog_memory_fit(memory_args)

    # Run the same video runtime preflight as ``serve`` BEFORE downloading
    # multi-gigabyte weights. A host that cannot run the alias must fail here,
    # not after a long pull and a second failed launch.
    profile = resolve_profile(primary_repo)
    if profile is not None and (
        (getattr(profile, "modality", "text") or "text") == "video-gen"
    ):
        from rapid_mlx.runtime.video_lane import video_runtime_issue

        issue = video_runtime_issue(profile.hf_path, provision=True)
        if issue is not None:
            print(issue.detail, end="")
            print(f"  {issue.install_hint}")
            raise SystemExit(2)

    if primary_repo == SD35_REPO:
        print(
            "\n  Model terms: Stable Diffusion 3.5 weights are subject to the "
            "Stability AI Community License and Acceptable Use Policy. Review "
            "https://stability.ai/license before commercial or hosted use."
        )

    from rapid_mlx.models.deepseek_v41_native.artifacts import (
        MTP_ALLOW_PATTERNS,
        MTP_REPO,
        MTP_REVISION,
        TARGET_REPO,
        TARGET_REVISION,
        verify_mtp_snapshot,
    )

    from .models.deepseek_v41_native.artifacts import (
        product_artifact,
        require_pins,
        resolve_product_paths,
    )
    from .models.deepseek_v41_native.artifacts_1214 import is_flash_1214

    if is_flash_1214(primary_repo):
        _prefetch_flash_1214(
            force_disk_check=getattr(args, "force_disk_check", False),
            report_cached=True,
        )
        _print_pull_next_step(primary_args, primary_repo, profile)
        return
    artifact = product_artifact(primary_repo)
    if artifact is not None and artifact.draft_subfolder:
        require_pins(artifact)  # Pull never accepts a local qualification override.
        _check_disk_space(
            artifact.target_repo,
            force=getattr(args, "force_disk_check", False),
            revision_override=artifact.target_revision,
        )
        resolve_product_paths(artifact, allow_local=False)
        _print_pull_next_step(primary_args, primary_repo, profile)
        return

    mtp_plan = _automatic_mtp_sidecar_plan(primary_args, allow_deferred=True)
    if mtp_plan is not None:
        sidecar, revision, patterns = mtp_plan
        sidecar_bytes = _missing_download_bytes(
            sidecar, revision_override=revision, allow_patterns=patterns
        )
        print(
            f"  Optional automatic MTP file plan: {sidecar} "
            f"({_format_bytes(sidecar_bytes)} uncached)"
        )

    # These lanes have no existing pre-download disk gate. Price all runtime
    # payloads together; unavailable metadata contributes zero, as in serve.
    if (
        primary_repo != TARGET_REPO and not getattr(args, "with_ref2va", False)
    ) or mtp_plan is not None:
        from rapid_mlx.video.minimax_h3 import video_payloads

        payloads = video_payloads(primary_repo)
        if not payloads:
            bits = getattr(primary_args, "bits", None)
            fmt = getattr(primary_args, "format", None)
            variant = f"{bits}bit" if bits else fmt
            patterns = (
                list(IMAGE_MODEL_DATA_FILES[primary_repo])
                if primary_repo in IMAGE_MODEL_DATA_FILES
                else [_escape_glob_literal(variant) + "/*"]
                if variant
                else None
            )
            payloads = (
                (primary_repo, _pinned_checkpoint_revision(primary_repo), patterns),
            )
        payloads = (
            *payloads,
            *image_runtime_assets_for(primary_repo),
            *(
                (a.repo_id, a.revision, a.allow_patterns)
                for a in runtime_assets_for(primary_repo)
                if a.repo_id != primary_repo
            ),
        )
        if mtp_plan is not None:
            payloads = (*payloads, mtp_plan)
        try:
            _check_download_disk_space(
                sum(
                    _missing_download_bytes(
                        repo,
                        revision_override=rev,
                        allow_patterns=list(files) if files is not None else None,
                    )
                    for repo, rev, files in payloads
                ),
                force=getattr(args, "force_disk_check", False),
            )
        except SystemExit:
            print("  Nothing was downloaded.", file=sys.stderr)
            raise

    if primary_repo == TARGET_REPO:
        _check_disk_space(
            TARGET_REPO,
            force=getattr(args, "force_disk_check", False),
            revision_override=TARGET_REVISION,
        )
        _pull_repository(primary_args, revision_override=TARGET_REVISION)
    elif primary_repo in IMAGE_MODEL_DATA_FILES:
        _pull_repository(
            primary_args,
            allow_patterns_override=list(IMAGE_MODEL_DATA_FILES[primary_repo]),
            revision_override=IMAGE_MODEL_REVISIONS[primary_repo],
        )
    elif primary_repo in ("MiniMaxAI/MiniMax-H3", "Pika-Labs/Pika-H3-Flex"):
        from rapid_mlx.video.minimax_h3 import video_payloads

        if getattr(primary_args, "bits", None) or getattr(primary_args, "format", None):
            label = (
                "MiniMax-H3"
                if primary_repo == "MiniMaxAI/MiniMax-H3"
                else "Pika H3 Flex"
            )
            raise ValueError(
                f"{label} does not support quantization or format variants"
            )
        payloads = video_payloads(primary_repo)
        if getattr(args, "with_ref2va", False):
            from rapid_mlx.video.pika_h3_flex import REF2VA_PAYLOADS

            _check_download_disk_space(
                sum(
                    _missing_download_bytes(
                        repo, revision_override=rev, allow_patterns=list(files)
                    )
                    for repo, rev, files in (*payloads, *REF2VA_PAYLOADS)
                ),
                force=getattr(args, "force_disk_check", False),
            )
        _, revision, files = payloads[0]
        _pull_repository(
            primary_args,
            allow_patterns_override=list(files),
            revision_override=revision,
        )
    elif (pinned_revision := _pinned_checkpoint_revision(primary_repo)) is not None:
        # Image and video checkpoints are served from their pinned commit, so
        # pull exactly that commit (mirror first, proven per file) rather
        # than moving ``main``, which a later serve would not use.
        _pull_repository(primary_args, revision_override=pinned_revision)
    else:
        _pull_repository(primary_args)
    _provision_automatic_mtp_sidecar(primary_args, explicit_pull=True)
    if primary_repo == TARGET_REPO:
        print(f"\n  Runtime assets: {MTP_REPO}")
        _check_disk_space(
            MTP_REPO,
            force=getattr(args, "force_disk_check", False),
            revision_override=MTP_REVISION,
            allow_patterns=list(MTP_ALLOW_PATTERNS),
        )
        dependency_args = copy.copy(args)
        dependency_args.model = MTP_REPO
        dependency_args._original_alias = MTP_REPO
        dependency_args.bits = None
        dependency_args.format = None
        dependency_args._emit_pull_lifecycle_event = False
        path = _pull_repository(
            dependency_args,
            allow_patterns_override=list(MTP_ALLOW_PATTERNS),
            revision_override=MTP_REVISION,
        )
        # _pull_repository is primarily a CLI renderer and historically
        # returned None. Resolve the pinned local snapshot through the Hub CAS
        # after the pull and verify it before claiming activation readiness.
        from huggingface_hub import snapshot_download

        del path
        sidecar = snapshot_download(
            MTP_REPO,
            revision=MTP_REVISION,
            allow_patterns=list(MTP_ALLOW_PATTERNS),
            local_files_only=True,
        )
        verify_mtp_snapshot(sidecar)
    assets = image_runtime_assets_for(primary_repo)
    from rapid_mlx.video.minimax_h3 import video_payloads

    if payloads := video_payloads(primary_repo):
        assets = (*assets, *payloads[1:])
    if getattr(args, "with_ref2va", False):
        from rapid_mlx.video.pika_h3_flex import REF2VA_PAYLOADS

        assets = (*assets, *REF2VA_PAYLOADS)
    for asset_repo, revision, allow_patterns in assets:
        print(f"\n  Runtime assets: {asset_repo}")
        dependency_args = copy.copy(args)
        dependency_args.model = asset_repo
        dependency_args._original_alias = asset_repo
        dependency_args.bits = None
        dependency_args.format = None
        dependency_args._emit_pull_lifecycle_event = False
        _pull_repository(
            dependency_args,
            allow_patterns_override=list(allow_patterns),
            revision_override=revision,
        )
    for asset in runtime_assets_for(primary_repo):
        if asset.repo_id == primary_repo:
            continue
        print(f"\n  Runtime assets: {asset.repo_id}")
        dependency_args = copy.copy(args)
        dependency_args.model = asset.repo_id
        dependency_args._original_alias = asset.repo_id
        dependency_args.bits = None
        dependency_args.format = None
        dependency_args._emit_pull_lifecycle_event = False
        _pull_repository(
            dependency_args,
            allow_patterns_override=list(asset.allow_patterns),
            revision_override=asset.revision,
        )
    try:
        _prepare_audio_runtime_requirements(primary_repo)
    except AudioRuntimePreparationError as exc:
        shown = getattr(args, "_original_alias", primary_repo)
        print(
            f"\n  Error: Could not prepare audio runtime for '{shown}'.",
            file=sys.stderr,
        )
        print(f"  {exc}", file=sys.stderr)
        print(
            "  Install 'rapid-mlx[audio]' in this environment, then rerun "
            f"'rapid-mlx pull {shown}'.",
            file=sys.stderr,
        )
        sys.exit(1)
    global _pending_model_pull_event
    _pending_model_pull_event = (
        getattr(primary_args, "_original_alias", None) or primary_repo,
        getattr(primary_args, "_telemetry_pull_source", None),
        getattr(primary_args, "_telemetry_pull_snapshot_dir", None),
        bool(getattr(primary_args, "_telemetry_pull_transferred", False)),
    )
    _emit_pull_activation()
    from rapid_mlx.model_aliases import draft_only_conflict

    if guidance := draft_only_conflict(primary_repo):
        print(f"\n  Download complete. {guidance}")
    else:
        _print_pull_next_step(primary_args, primary_repo, profile)


def _print_pull_next_step(primary_args, primary_repo: str, profile) -> None:
    """Print the one follow-up command after pulling a catalog chat model.

    Only built-in text aliases qualify: a user alias or bare repo can point
    at an embedding, audio, or draft model that ``chat`` cannot run.
    """
    try:
        if not sys.stdout.isatty():
            return
        from rapid_mlx.model_aliases import draft_only_conflict, list_profiles

        display_name = getattr(primary_args, "_original_alias", None) or primary_repo
        catalog_profile = list_profiles().get(display_name)
        if (
            catalog_profile is None
            or (getattr(catalog_profile, "modality", "text") or "text") != "text"
            or draft_only_conflict(primary_repo)
        ):
            return
    except Exception:
        return
    print(f"\nNext: rapid-mlx chat {display_name}")


_ROOT_CHECKPOINT_SUFFIXES = frozenset({".safetensors", ".gguf", ".npz", ".bin"})


def _cached_variant_removal(repo, subfolder):
    """Plan a subfolder removal, preserving references across all snapshots.

    Treat every sibling directory containing cached files as retained data,
    including partial downloads. Only unreferenced blobs inside this repo are
    eligible for removal; root config/tokenizer files stay with the siblings.
    """
    from pathlib import Path

    snapshots = repo.repo_path / "snapshots"
    selected = []
    retained = []
    remaining = set()
    for path in snapshots.rglob("*"):
        if not path.is_symlink() and not path.is_file():
            continue
        relative = path.relative_to(snapshots)
        checkpoint_path = Path(*relative.parts[1:])
        if checkpoint_path.is_relative_to(subfolder):
            selected.append(path)
        else:
            retained.append(path)
            if len(relative.parts) > 2:
                remaining.add(relative.parts[1])
            elif path.suffix in _ROOT_CHECKPOINT_SUFFIXES:
                # Root-level weights are a separate cached model, unlike the
                # shared config/tokenizer files that sit beside subfolders.
                remaining.add("(repository root)")
    references = {path.resolve() for path in retained}
    blobs = {
        path.resolve()
        for path in selected
        if path.is_symlink()
        and path.resolve().is_relative_to((repo.repo_path / "blobs").resolve())
    } - references
    files = {path for path in selected if not path.is_symlink()} | blobs
    return selected, files, sorted(remaining)


def _remove_emptied_snapshot(repo_path, snapshot_path):
    """Drop a snapshot left without files and the refs naming it.

    The cache scanner treats an empty snapshot directory as corruption.
    """
    import shutil

    if any(p.is_file() or p.is_symlink() for p in snapshot_path.rglob("*")):
        return
    shutil.rmtree(snapshot_path, ignore_errors=True)
    refs = repo_path / "refs"
    if refs.is_dir():
        for ref in refs.rglob("*"):
            if ref.is_file() and ref.read_text().strip() == snapshot_path.name:
                ref.unlink()


def rm_command(args):
    """Remove a model from the HuggingFace cache.

    Default flow prompts for confirmation, defaulting to N — a real user
    typo (``rapid-mlx rm qwn3.5-9b-4bit`` → matches a 6 GB model) could
    silently nuke gigabytes of weights pre-0.9.7. EOF (non-TTY pipe,
    ctrl-D) also cancels rather than being treated as accept-by-default.
    ``-y/--yes`` skips the prompt for scripts.
    """
    from rapid_mlx.byom.imports import remove_import

    if remove_import(args.model, assume_yes=getattr(args, "yes", False)):
        return

    from huggingface_hub import scan_cache_dir

    from rapid_mlx.model_aliases import resolve_hub_model, resolve_subfolder

    identity = getattr(args, "_original_alias", args.model)
    repo_id = resolve_hub_model(args.model)
    subfolder = resolve_subfolder(identity)
    cache = scan_cache_dir()
    # Filter by repo_type=="model" — same repo_id can refer to a dataset or
    # space, and we don't want ``rapid-mlx rm foo`` deleting a dataset.
    matching = [
        r for r in cache.repos if r.repo_id == repo_id and r.repo_type == "model"
    ]
    if not matching:
        print(f"\n  '{repo_id}' is not in the HuggingFace cache.")
        print("  Nothing to remove.")
        sys.exit(1)

    repo = matching[0]
    selected, files, remaining = [], set(), []
    if subfolder:
        selected, files, remaining = _cached_variant_removal(repo, subfolder)
        if not selected:
            print(
                f"\n  Variant {repo_id}/{subfolder} is not cached. Nothing to remove."
            )
            sys.exit(1)
    partial = bool(subfolder and remaining)
    size = sum(path.stat().st_size for path in files) if partial else repo.size_on_disk
    size_str = _format_bytes(size)
    target = f"{repo_id}/{subfolder}" if subfolder else repo_id
    if partial:
        print(f"  Removing variant {subfolder}; keeping: {', '.join(remaining)}")

    if not getattr(args, "yes", False):
        try:
            response = input(f"Remove {target} ({size_str})? [y/N] ").strip().lower()
        except EOFError:
            # Non-TTY (piped stdin, ctrl-D) — treat as cancel, never as
            # silent-yes. Matches ``apt`` / ``brew`` muscle memory.
            print("Aborted.")
            sys.exit(0)
        if response not in ("y", "yes"):
            print("Aborted.")
            sys.exit(0)

    if subfolder:
        # Re-plan after the prompt: the cache may have changed meanwhile.
        selected, files, remaining = _cached_variant_removal(repo, subfolder)
        partial = bool(remaining)
        if partial:
            size_str = _format_bytes(sum(path.stat().st_size for path in files))
    if partial:
        import shutil

        for path in selected:
            path.unlink()
        for path in files:
            if path.exists():
                path.unlink()
        snapshots = repo.repo_path / "snapshots"
        # Derive touched snapshots from the refreshed plan, which can include
        # revisions created while the prompt was open.
        touched = {snapshots / p.relative_to(snapshots).parts[0] for p in selected}
        for snapshot in sorted(touched):
            shutil.rmtree(snapshot / subfolder, ignore_errors=True)
            _remove_emptied_snapshot(repo.repo_path, snapshot)
        print(f"  Removed variant {subfolder}; remaining: {', '.join(remaining)}")
    else:
        revisions = [rev.commit_hash for rev in repo.revisions]
        strategy = cache.delete_revisions(*revisions)
        strategy.execute()
    print(f"Freed {size_str}")


def alias_command(args) -> None:
    """Create, remove, or list user-owned model aliases."""
    from rapid_mlx.model_aliases import list_builtin_aliases, user_alias_reserved_names
    from rapid_mlx.user_aliases import (
        UserAliasError,
        remove_user_alias,
        set_user_alias,
        validated_user_aliases,
    )

    builtins = list_builtin_aliases()
    reserved = user_alias_reserved_names()
    try:
        if args.alias_action == "set":
            from rapid_mlx.byom.imports import imported_model_path

            if imported_model_path(args.name) is not None:
                raise UserAliasError(
                    f"'{args.name}' is an imported model (rapid-mlx import); "
                    "pick another alias name."
                )
            set_user_alias(args.name, args.target, builtins, reserved)
            print(f"  User alias: {args.name} -> {args.target}")
        elif args.alias_action == "remove":
            if not remove_user_alias(args.name, builtins, reserved):
                print(f"  User alias {args.name!r} does not exist.", file=sys.stderr)
                raise SystemExit(1)
            print(
                f"  Removed user alias {args.name!r}; cached weights were not changed."
            )
        else:
            aliases = validated_user_aliases(builtins, reserved)
            if not aliases:
                print("  No user aliases configured.")
            else:
                for name, target in sorted(aliases.items()):
                    print(f"  {name} -> {target}")
    except UserAliasError as exc:
        print(f"\n  Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


def _elide_front(text: str, width: int) -> str:
    """Trim ``text`` to at most ``width`` chars, keeping the TAIL.

    For a served model that is a filesystem path, the tail (the model name) is
    the distinctive part, so the head is what gets replaced by a leading ``…``.
    The result never exceeds ``width`` (widths <= 1 leave no room for the ``…``).
    """
    if len(text) <= width:
        return text
    if width <= 0:
        return ""
    if width == 1:
        return text[-1:]
    return "…" + text[-(width - 1) :]


def _scan_running_servers(
    *, states: list[dict] | None = None
) -> list[tuple[int, str, str, str]]:
    """``[(pid, port, model, uptime), ...]`` for running ``rapid-mlx serve``
    processes, found by a local process scan (no network).

    Shared by ``rapid-mlx ps`` and the bare-command front door.
    Supplying ``states`` additionally collects JSON metadata and probes readiness.
    """
    import time

    import psutil

    from rapid_mlx.control.protocol import discover

    instances = discover()
    supervisors = {item.get("supervisor_pid") for item in instances}
    runners = {item["runner"]["pid"]: item for item in instances}
    rows: list[tuple[int, str, str, str]] = []
    for proc in psutil.process_iter(["pid", "cmdline", "create_time"]):
        try:
            cmd = proc.info["cmdline"] or []
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        serve_index = serve_subcommand_index(cmd)
        if serve_index is None:
            continue
        if proc.info["pid"] in supervisors:
            continue
        instance = runners.get(proc.info["pid"])

        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO

        from rapid_mlx.cli_parser import build_parser

        parser = next(
            action
            for action in build_parser()._actions
            if isinstance(action, argparse._SubParsersAction)
        ).choices["serve"]
        argv = cmd[serve_index + 1 :]
        # Collect every occurrence, including overwritten keys. Parsing is
        # solely argparse's job; this pass only identifies values to hide
        # if a credential is repeated in a model, host, or log target.
        credentials = []
        for index, token in enumerate(argv):
            if token.startswith("--api-key="):
                credentials.append(token.split("=", 1)[1])
            elif token == "--api-key" and index + 1 < len(argv):
                credentials.append(argv[index + 1])
        options = None
        # Never print argparse diagnostics: invalid values can be credentials.
        # Unknown options can also make their values look like positionals, so
        # discard all argv metadata unless the entire invocation is understood.
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            try:
                parsed, unknown = parser.parse_known_args(argv)
                if not unknown:
                    options = {
                        "--" + name.replace("_", "-"): value
                        for name, value in vars(parsed).items()
                    }
            except (SystemExit, argparse.ArgumentError, ValueError):
                pass

        model = "(unknown)"
        port = "8000"
        served = None
        if options is not None:
            model = _ps_redact(options.get("--model") or model, credentials)
            served = _ps_redact(options.get("--served-model-name"), credentials)
            port = str(8000 if options["--port"] is None else options["--port"])

        if instance is not None:
            port = str(instance["port"])
            if options is not None:
                options["--port"] = instance["port"]

        if states is not None:
            states.append(
                _ps_server_state(
                    proc, options, served or model, credentials=credentials
                )
            )

        # #2353: a user sets --served-model-name to choose the API model
        # identity; the process surface should lead with that identity and
        # may show the requested alias/checkpoint in parentheses after it.
        if served and served != model:
            model = f"{served} ({model})"

        uptime_s = max(0, int(time.time() - proc.info["create_time"]))
        h, m = uptime_s // 3600, (uptime_s % 3600) // 60
        uptime = f"{h}h{m:02d}m" if h else f"{m}m{uptime_s % 60:02d}s"
        rows.append((proc.info["pid"], port, model, uptime))

    return rows


def _ps_ready(base_url: str) -> bool | None:
    """Probe readiness without credentials, proxies, or redirects."""
    import requests

    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.get(
                f"{base_url}/health/ready", timeout=0.25, allow_redirects=False
            )
            if response.status_code == 200:
                return True
            if response.status_code == 503:
                return False
    except requests.RequestException:
        pass
    return None


def _ps_redact(value, credentials):
    if isinstance(value, str):
        for credential in sorted(set(credentials), key=len, reverse=True):
            if credential:
                value = value.replace(credential, "[redacted]")
    return value


def _ps_server_state(proc, options: dict | None, model: str, *, credentials=()) -> dict:
    import psutil

    parsed = options is not None
    options = options or {}
    host = options.get("--host", "127.0.0.1")
    port = int(8000 if options.get("--port") is None else options["--port"])
    try:
        listeners = [
            c.laddr
            for c in proc.net_connections(kind="inet")
            if c.status == psutil.CONN_LISTEN and c.laddr
        ]
        matching = [a for a in listeners if a.port == port]
        if matching or len(listeners) == 1:
            address = (matching or listeners)[0]
            host, port = address.ip, address.port
    except (psutil.AccessDenied, psutil.NoSuchProcess):
        pass
    # Wildcard binds are reachable through loopback. IPv6 URL literals need brackets.
    connect_host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    authority = f"[{connect_host}]" if ":" in connect_host else connect_host
    base_url = f"http://{authority}:{port}" if port else None
    try:
        env = proc.environ()
    except (psutil.AccessDenied, psutil.NoSuchProcess):
        env = None
    auth: bool | None = bool(options.get("--api-key"))
    if not auth:
        auth = bool(env.get("RAPID_MLX_API_KEY")) if env is not None else None
    if not parsed:
        auth = None
    credentials = [*credentials, options.get("--api-key") or ""]
    if env is not None:
        credentials.append(env.get("RAPID_MLX_API_KEY", ""))
    state = {
        "pid": proc.info["pid"],
        "bind_host": host,
        "port": port or None,
        "base_url": base_url,
        "model_ids": [] if model == "(unknown)" else [model],
        "auth_required": auth,
        "ready": _ps_ready(base_url) if base_url else None,
        "started_at": proc.info.get("create_time"),
        "log_path": options.get("--log-file")
        or (env.get("RAPID_MLX_LOG_FILE") if env is not None else None),
    }
    state["model_ids"] = [
        _ps_redact(model_id, credentials) for model_id in state["model_ids"]
    ]
    return {key: _ps_redact(value, credentials) for key, value in state.items()}


def ps_command(_args):
    """List running rapid-mlx servers (process scan)."""
    if getattr(_args, "json", False):
        import json

        states: list[dict] = []
        _scan_running_servers(states=states)
        print(json.dumps({"schema_version": 1, "servers": states}))
        return
    if not getattr(_args, "json", False):
        from rapid_mlx._version_check import print_staleness_warning_if_any

        print_staleness_warning_if_any()

    rows = _scan_running_servers()

    if not rows:
        print("\n  No rapid-mlx servers running.")
        return

    print()
    print(f"  {'PID':<8}{'PORT':<8}{'MODEL':<40}{'UPTIME':<10}")
    print(f"  {'-' * 66}")
    # Serving a local path (not an alias) is the normal case for a converted
    # model, and those paths routinely exceed the 40-char column — the old
    # code let them run straight into UPTIME with no gap (#1999). Elide from
    # the FRONT so the distinctive tail (the model name) survives, capped at 38
    # so the ``<40`` pad always leaves at least two spaces before UPTIME.
    # Sort numerically by port — string sort would put "10000" before "8000".
    for pid, port, model, uptime in sorted(rows, key=lambda r: int(r[1])):
        print(f"  {pid:<8}{port:<8}{_elide_front(model, 38):<40}{uptime:<10}")
    print()


_telemetry_chat_auto_selected = False


def _spawn_chat_server(
    model: str,
    log_path: str,
    served_name: str | None = None,
    *,
    register_in: list | None = None,
    log_handle=None,
    disable_prefix_cache: bool = False,
    context_length: int | None = None,
    disable_disk_caches: bool = False,
    disable_model_downloads: bool = False,
    force_disk_check: bool = False,
    no_preflight: bool = False,
    log_target: str | None = None,
) -> tuple[object, str]:
    """Spawn a `serve` subprocess on an ephemeral port for chat REPL use.

    Returns (Popen handle, base_url).

    With ``log_target`` (``--log-file`` / ``RAPID_MLX_LOG_FILE``) the server
    writes its own output there and inherits this terminal; ``log_path`` stays
    empty and is removed at teardown.

    ``register_in`` is an optional list (typically the chat REPL's
    ``_active_procs``). When provided, the new ``Popen`` is appended to it
    *immediately* after construction — narrowing the SIGTERM-orphan race
    that exists between ``Popen()`` returning and the caller registering
    the handle. Caller-side ``register_in.append(proc)`` would still leave
    one Python statement of unprotected window; doing it inside this
    function closes that window for the caller.

    ``log_handle`` is the ``managed_tempfile_path`` context-manager handle
    that owns ``log_path``. When provided, ownership is transferred to the
    proc inside a SIGTERM/SIGINT-masked critical section that also performs
    the ``register_in`` append and the ``_rapid_mlx_log*`` attribute set.
    Without the mask + atomic transfer, a signal landing between
    ``_active_procs.append`` and the caller's later ``handle.release()``
    could fire ``_teardown_proc`` (which intentionally keeps non-empty
    logs for post-mortem) — then the ``with`` block's ``finally`` would
    unlink the kept log anyway, violating the keep-non-empty-log policy
    documented on ``_teardown_proc``. Codex round-1 BLOCKING #1.

    If ``served_name`` is given, it is passed via ``--served-model-name`` so
    the spawned server exposes the alias as the API model name (e.g. user
    typed ``qwen3.5-4b-4bit`` → API requests use ``qwen3.5-4b-4bit`` rather than the
    expanded HF path).
    """
    import signal as _signal
    import socket
    import subprocess

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        sys.executable,
        "-m",
        "rapid_mlx.cli",
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    # The REPL owns the terminal, so the server is quiet unless the operator
    # chose a level through RAPID_MLX_LOG_LEVEL.
    if not os.environ.get(LOG_LEVEL_ENV_VAR, "").strip():
        cmd.extend(["--log-level", "WARNING"])
    if served_name and served_name != model:
        cmd.extend(["--served-model-name", served_name])
    if disable_prefix_cache:
        cmd.append("--disable-prefix-cache")
    if disable_disk_caches:
        cmd.append("--disable-disk-caches")
    if disable_model_downloads:
        cmd.append("--disable-model-downloads")
    if force_disk_check:
        cmd.append("--force-disk-check")
    if no_preflight:
        # ``chat --no-preflight`` must reach the spawned server too: the
        # child re-runs the catalog admission gate for ``serve``, and
        # without the flag it would refuse an enforced-floor alias the
        # parent already let through.
        cmd.append("--no-preflight")
    if context_length is not None:
        cmd.extend(["--context-length", str(context_length)])
    log = open(log_path, "w") if log_target is None else None  # noqa: SIM115 — kept open for proc lifetime
    # Tell the child main() that the parent already gated (or that this is
    # an internal spawn, where prompting would deadlock anyway because the
    # child stdin is not a TTY). Without this, the child's B2 gate would
    # see a stdin pipe and re-evaluate against a potentially-stale cache.
    child_env = os.environ.copy()
    child_env["RAPID_MLX_CHAT_SPAWN"] = "1"
    child_env.pop("RAPID_MLX_AUTO_SELECTED", None)
    if _telemetry_chat_auto_selected:
        child_env["RAPID_MLX_AUTO_SELECTED"] = "1"
    # Parent-PID watchdog (rapid-desktop #449 sibling fix). The
    # SIGTERM-handler + atexit pair installed below cannot fire under
    # SIGKILL of the chat REPL — the spawned ``serve`` would otherwise
    # outlive ``rapid-mlx chat`` and keep the model + port locked. The
    # watchdog inside the child polls ``os.getppid()`` every 2 s and
    # self-terminates the moment the live PPID stops matching this
    # stamp.
    #
    # Direct assignment (NOT setdefault). Codex r2 MAJOR: if the chat
    # REPL itself was launched under a supervisor that already exported
    # ``RAPID_MLX_WATCHDOG_PPID=<grandparent_pid>``, ``setdefault``
    # would carry the grandparent's PID into the child env. The
    # watchdog would then compare ``os.getppid()`` (= chat REPL's PID,
    # the IMMEDIATE parent) against the grandparent PID, mismatch on
    # first poll, and self-terminate the freshly-booted server. The
    # spawner owns the watchdog relationship for the spawn it just
    # created — overwrite is correct.
    child_env["RAPID_MLX_WATCHDOG_PPID"] = str(os.getpid())
    if log_target is not None:
        from rapid_mlx import log_file

        child_env[log_file.ENV_VAR] = log_target
    # Atomic critical section: block SIGTERM/SIGINT delivery around
    # the whole ``Popen()`` + register + attribute-set + ``release()``
    # sequence. We use ``pthread_sigmask(SIG_BLOCK, ...)`` so the
    # parent thread's mask blocks the signals (queued, delivered when
    # restored).
    #
    # POSIX caveat (codex pr_validate round-3 BLOCKING): both the
    # signal mask AND the signal disposition are inherited across
    # ``fork`` + ``execve``. If we Popen() while the mask blocks
    # SIGTERM/SIGINT, the child server inherits the block and won't
    # honour normal shutdown. The fix is a ``preexec_fn`` that
    # explicitly UNBLOCKS the signals in the child between ``fork``
    # and ``exec`` so the child starts with a clean mask.
    #
    # ``preexec_fn`` runs in the child after fork, before exec, and
    # is exactly the right hook for this. There is no async-signal-
    # safety concern because we are still pre-exec; the child has
    # not yet been replaced with a new image.
    #
    # On platforms without ``pthread_sigmask`` (Windows), fall back
    # to the ``SIG_IGN`` shape — Windows ``subprocess`` doesn't have
    # the same fork/exec model, and the chat REPL is not a Windows
    # feature anyway.
    has_pthread_sigmask = hasattr(_signal, "pthread_sigmask")
    sigset = {_signal.SIGTERM, _signal.SIGINT}
    _prev_mask = None
    _prev_term = _prev_int = None

    def _child_unblock_signals():
        """preexec_fn: clear inherited SIGTERM/SIGINT mask in the child
        so it starts with default mask + default disposition.
        """
        try:
            _signal.pthread_sigmask(_signal.SIG_UNBLOCK, sigset)
        except (ValueError, OSError):
            pass

    try:
        if has_pthread_sigmask:
            try:
                _prev_mask = _signal.pthread_sigmask(_signal.SIG_BLOCK, sigset)
            except (ValueError, OSError):
                _prev_mask = None
        else:
            try:
                _prev_term = _signal.signal(_signal.SIGTERM, _signal.SIG_IGN)
            except (ValueError, OSError):
                pass
            try:
                _prev_int = _signal.signal(_signal.SIGINT, _signal.SIG_IGN)
            except (ValueError, OSError):
                pass
        try:
            proc = subprocess.Popen(  # noqa: S603
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT if log is not None else None,
                start_new_session=True,
                env=child_env,
                # Codex pr_validate r3 BLOCKING: clear the inherited
                # signal mask in the child so it can be terminated
                # normally. ``preexec_fn`` is the documented hook for
                # post-fork / pre-exec setup; the child cannot reach
                # ``exec`` until this runs.
                preexec_fn=_child_unblock_signals if has_pthread_sigmask else None,
            )
        except (OSError, ValueError):
            # Popen raised before constructing the child — the log handle
            # would otherwise leak. Re-raise after closing. The ``finally``
            # below still restores the signal mask / handlers.
            if log is not None:
                log.close()
            raise
        # Register first so a SIGTERM landing between here and the caller's
        # next statement still tears the child down.
        if register_in is not None:
            register_in.append(proc)
        # Stash the log handle and path on the proc object so the chat REPL
        # can close+unlink them when the proc is torn down (fixes the file
        # descriptor + tempfile leak across `/model` swaps).
        proc._rapid_mlx_log = log
        proc._rapid_mlx_log_path = log_path
        # Hand the tempfile path off to ``_teardown_proc`` BEFORE we
        # leave the masked section. Once released, the ``with`` block's
        # ``finally`` in the caller is a no-op for this path.
        if log_handle is not None:
            log_handle.release()
    finally:
        # Best-effort restore so post-spawn signals route normally. Any
        # SIGTERM/SIGINT that landed while blocked is delivered HERE
        # (kernel-queued, exactly the desired behaviour: the chat's
        # installed handler now sees the proc in ``_active_procs``).
        if has_pthread_sigmask:
            if _prev_mask is not None:
                try:
                    _signal.pthread_sigmask(_signal.SIG_SETMASK, _prev_mask)
                except (ValueError, OSError):
                    pass
        else:
            for signum, prev in (
                (_signal.SIGTERM, _prev_term),
                (_signal.SIGINT, _prev_int),
            ):
                if prev is not None:
                    try:
                        _signal.signal(signum, prev)
                    except (ValueError, OSError):
                        pass
    return proc, base_url


def _chat_startup_frame(status: dict, *, elapsed: int, tick: int, width: int) -> str:
    """Format one startup frame, keeping it inside the terminal's last column."""
    from rich.cells import cell_len, set_cell_size

    width = max(0, width - 1)
    progress = status.get("progress")
    if isinstance(progress, dict):
        done, total = progress.get("done"), progress.get("total")
        if (
            not isinstance(done, int)
            or isinstance(done, bool)
            or not isinstance(total, int)
            or isinstance(total, bool)
            or not 0 < total <= 2**63 - 1
            or not 0 <= done <= total
        ):
            progress = None
    else:
        progress = None
    if progress is not None and isinstance(done, int) and isinstance(total, int):
        percent = done * 100 // total
        if width < 59:
            return f"{percent}%"[:width]
        model = status.get("model", "model")
        # Readiness may come from an older or remote server. Never allow its
        # model name to inject terminal controls, newlines, or bidi overrides.
        import unicodedata

        model = (
            "".join(ch for ch in model if not unicodedata.category(ch).startswith("C"))
            if isinstance(model, str)
            else "model"
        )
        suffix = f" {percent:3d}%"
        if progress.get("unit") == "bytes":
            suffix += f" {done / 1e9:.1f}/{total / 1e9:.1f} GB"
        suffix += f" {elapsed}s"
        label = f"Loading {model}"
        label_width = max(0, width - cell_len(suffix) - 11)
        if cell_len(label) > label_width:
            label = set_cell_size(label, max(0, label_width - 1)) + "…"
        bar_width = min(24, max(1, width - cell_len(label) - cell_len(suffix) - 2))
        filled, remainder = divmod(done * bar_width, total)
        bar = "━" * filled
        if remainder:
            bar += "╸"
        bar += "─" * (bar_width - len(bar))
        return f"{label}  {bar}{suffix}"

    phase = status.get("phase")
    label = {
        "starting": "Starting…",
        "resolving": "Resolving model…",
        "loading_weights": "Loading model…",
        "warming_up": "Warming up…",
        "initializing": "Initializing…",
    }.get(phase if isinstance(phase, str) else "", "Loading model…")
    spinner = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    frame = f"{spinner[tick % len(spinner)]} {label} {elapsed}s"
    return str(set_cell_size(frame, min(width, cell_len(frame))))


def _wait_for_chat_server(base_url: str, proc, timeout_s: int | None = 600) -> None:
    """Wait for readiness, displaying measured load progress only on a TTY.

    Startup phases without a measured total use a spinner. The line is erased
    on success and every failure path before the caller prints its next line.
    """
    import shutil
    import time

    import requests

    is_tty = sys.stderr.isatty()
    start = time.monotonic()
    deadline = start + timeout_s if timeout_s is not None else float("inf")
    tick = 0
    status = {"phase": "starting"}

    def _draw():
        if not is_tty:
            return
        frame = _chat_startup_frame(
            status,
            elapsed=int(time.monotonic() - start),
            tick=tick,
            width=shutil.get_terminal_size((80, 24)).columns,
        )
        sys.stderr.write("\r\x1b[2K" + frame)
        sys.stderr.flush()

    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"server exited early (code {proc.returncode}); "
                    "see chat-server.log for details"
                )
            # Animate at 10 fps; poll readiness only once per ten frames.
            if tick % 10 == 0:
                try:
                    r = requests.get(
                        f"{base_url}/health/ready",
                        headers=rapid_mlx_client_headers(RAPID_CLIENT_CLI_CHAT),
                        timeout=2,
                    )
                    if r.status_code == 200:
                        return
                    if r.status_code == 503:
                        try:
                            payload = r.json()
                        except ValueError:
                            payload = {}
                        status = payload if isinstance(payload, dict) else {}
                        if status.get("reason") == "model_code_consent_required":
                            message = status.get("message")
                            raise RuntimeError(
                                message
                                if isinstance(message, str) and message
                                else _MODEL_CONSENT_REQUIRED_MESSAGE
                            )
                except requests.RequestException:
                    pass
            _draw()
            time.sleep(0.1)
            tick += 1
    finally:
        if is_tty:
            sys.stderr.write("\r\x1b[2K")
            sys.stderr.flush()
    raise TimeoutError(
        f"server did not become ready within {timeout_s}s "
        "(large models can take longer — pass --ready-timeout)"
    )


def _has_short_pattern_dominating_suffix(
    text: str,
    *,
    window: int = 600,
    max_period: int = 300,
) -> bool:
    """Return True if the trailing ``window`` chars of ``text`` are
    periodic with a cycle length ≤``max_period``.

    Catches the degenerate-model cases the rolling whitespace-token
    counter in ``_stream_chat_response`` misses:

    - ``"BarleyBarleyBarley..."`` (no whitespace separator) — the entire
      suffix collapses to a single ``str.split()`` token whose count
      never increments. Real qwen3.5-4b-4bit regression surfaced in the
      0.6.28 onboarding test.
    - Long-cycle phrase loops, e.g. a ~280-char clause that repeats
      verbatim until ``max_tokens``. Surfaced when asked "describe the
      entire history of the Roman Empire in one long unbroken sentence".

    Implementation: compute the KMP failure function over the trailing
    window. The smallest period of the *entire* window is
    ``len(s) - fail[-1]``; a short period (≤``max_period``) means the
    window is dominated by that repetition starting from offset 0.

    Note: KMP itself does NOT detect periods that begin mid-window
    (rotated patterns). Mid-window degeneracy gets caught because this
    helper is invoked after every streaming chunk — once the model has
    been looping long enough to fill the window, the rolling 600-char
    suffix aligns with the pattern and the smallest-period check fires.
    A pure end-of-stream check would miss rotated cases.

    Cost is ``O(window)`` time and memory per call regardless of
    pattern length (the failure-function array is allocated each
    invocation) — much cheaper than the prior
    ``O(window * pattern_max_len)`` anchored scan, and cheap enough
    to run on every streaming chunk.

    The defaults (window=600, max_period=300) leave room for legitimate
    repetitive content like ``[0, 0, 0, ...]`` lists shorter than the
    window. *Long* lists of truly identical values the user explicitly
    asked for will get cut — a user hitting that false positive can
    ``/reset`` and rephrase. The cost of NOT cutting genuine model
    degeneracy (2000+ tokens of garbage) is far higher.
    """
    if len(text) < window:
        return False
    tail = text[-window:]
    n = len(tail)
    # KMP failure function: ``fail[i]`` = longest proper prefix of
    # ``tail[: i + 1]`` that is also a suffix.
    fail = [0] * n
    for i in range(1, n):
        j = fail[i - 1]
        while j > 0 and tail[i] != tail[j]:
            j = fail[j - 1]
        if tail[i] == tail[j]:
            j += 1
        fail[i] = j
    # Smallest period of ``tail``. Always >= 1 (fail[-1] <= n-1, since
    # ``fail`` is the longest *proper* prefix-suffix). ``period == n``
    # means no nontrivial period — the entire window is its own only
    # period and content is aperiodic. Defaults guarantee
    # ``max_period < window`` so this case never trips, but a caller
    # with ``max_period >= window`` would otherwise see aperiodic
    # strings flagged. Explicit ``period < n`` guard locks the contract.
    period = n - fail[-1]
    return period < n and period <= max_period


def _accumulate_tool_call_deltas(
    parts: dict[int, dict],
    deltas: list,
) -> None:
    """Merge one chunk's ``delta.tool_calls`` into an index-keyed accumulator.

    Streaming tool calls arrive split across chunks: the first carries ``id``
    and ``function.name``, later ones append ``function.arguments`` fragments
    that are only valid JSON once concatenated. ``index`` — not ``id``, which
    later fragments omit — is the field that ties the fragments together, so
    it is the accumulator key.

    A server that streams several calls interleaves their indices, which is
    why fragments are appended per index rather than to a single buffer.
    """

    import json

    for delta in deltas:
        if not isinstance(delta, dict):
            continue
        # Fall back to positional order for servers that omit ``index`` when
        # only one call is in flight.
        index = delta.get("index")
        if not isinstance(index, int):
            index = 0
        part = parts.setdefault(index, {"id": None, "name": None, "arguments": ""})

        if delta.get("id"):
            part["id"] = str(delta["id"])
        function = delta.get("function")
        if not isinstance(function, dict):
            continue
        if function.get("name"):
            part["name"] = str(function["name"])
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            part["arguments"] += arguments
        elif arguments is not None:
            # Some servers send the whole object once instead of fragments.
            part["arguments"] = json.dumps(arguments, ensure_ascii=False)


def _finalize_tool_calls(parts: dict[int, dict]) -> list[dict]:
    """Render the accumulator into OpenAI-shape tool calls, in index order."""

    finalized = []
    for position, index in enumerate(sorted(parts)):
        part = parts[index]
        if not part["name"]:
            # No function name ever arrived — there is nothing to dispatch,
            # and forwarding it would only produce an "unknown tool" round
            # trip.
            continue
        finalized.append(
            {
                "id": part["id"] or f"call_{position}",
                "type": "function",
                "function": {
                    "name": part["name"],
                    "arguments": part["arguments"] or "{}",
                },
            }
        )
    return finalized


def _stream_chat_response(
    base_url: str,
    payload: dict,
    timeout_s: int,
    metrics: dict | None = None,
    tool_calls: list | None = None,
) -> str:
    """POST /v1/chat/completions with stream=True and print tokens as they
    arrive. Returns the full assistant content (concatenated content deltas).

    Reasoning-content deltas (Qwen3, DeepSeek-R1, etc.) are streamed to stdout
    in dim ANSI unless the payload disables thinking, but excluded from the
    returned string — chat history stores only the final answer, matching the
    OpenAI-compat split between ``content`` and ``reasoning_content``.

    Interactive terminals show a one-line incremental preview, then replace it
    with one correct Rich Markdown render containing structured headings,
    lists, links, tables, and code. Pipes, CI, dumb terminals, and
    ``NO_COLOR`` retain byte-for-byte plain streaming.

    When *tool_calls* is a list, streamed ``delta.tool_calls`` fragments are
    accumulated and the assembled calls are appended to it. This is what lets
    the MCP agent loop stream: the tool round is no longer a reason to fall
    back to a blocking request.
    """
    import json

    import requests

    from .chat_render import StreamingMarkdownRenderer, supports_rich_output

    DIM = "\x1b[2m"
    RESET = "\x1b[0m"
    MAGENTA = "\x1b[35m"
    is_tty = supports_rich_output(sys.stdout)
    in_reasoning = False
    full = ""
    full_reasoning = ""
    tool_call_parts: dict[int, dict] = {}

    # ----- Repetition guard ----------------------------------------------
    # Models occasionally degenerate into the same token repeated until
    # max_tokens — filling the screen with "Barley Barley Barley...".
    # Two complementary checks run per delta:
    #
    # 1. Whitespace-token-consecutive: the SAME whitespace-split token
    #    repeats ≥``REPEAT_LIMIT`` times in a row. O(1) rolling counter.
    #    Catches the common form ``"Barley Barley Barley..."``. Earlier
    #    guards used "≤2 unique in last 30" but fired on legit content
    #    like ``[0, 0, 0, ...]`` and markdown table separators, so the
    #    bar is now stricter.
    #
    # 2. Character-level pattern check (``_has_short_pattern_dominating_
    #    suffix``): the trailing window is dominated by a short repeating
    #    pattern. Catches the form ``"BarleyBarleyBarley..."`` (no
    #    whitespace separator), where ``piece.split()`` produces one
    #    giant token whose count never increments — this was a real
    #    qwen3.5-4b-4bit regression in 0.6.28 (issue surfaced post-release).
    REPEAT_LIMIT = 25
    repeat_last: str | None = None
    repeat_run = 0
    repetition_aborted = False

    with (
        requests.post(
            f"{base_url}/v1/chat/completions",
            json=payload,
            headers=rapid_mlx_client_headers(RAPID_CLIENT_CLI_CHAT),
            stream=True,
            timeout=timeout_s,
        ) as resp,
        StreamingMarkdownRenderer() as renderer,
    ):
        if resp.status_code != 200:
            # With stream=True the body may still be partial / mid-chunk when
            # the server closed the socket; read defensively so we surface a
            # useful HTTP code instead of a ChunkedEncodingError.
            try:
                body = resp.text[:500]
            except Exception:
                body = "(no body)"
            raise RuntimeError(f"HTTP {resp.status_code}: {body}")
        for line in resp.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            # When the caller passes ``stream_options.include_usage``,
            # the server emits a final chunk with empty choices and a
            # populated ``usage`` block. Capture it for the speed line.
            usage = chunk.get("usage")
            if usage and metrics is not None:
                metrics["completion_tokens"] = usage.get("completion_tokens")
                metrics["prompt_tokens"] = usage.get("prompt_tokens")
            # The usage-only final chunk has ``choices=[]``; guard
            # against an IndexError there.
            choices = chunk.get("choices") or []
            delta = choices[0].get("delta", {}) if choices else {}
            # ``finish_reason`` arrives on the last token chunk (after
            # which the server may still emit a usage-only chunk).
            # Capture the most recent non-null value so the caller can
            # surface a "length" warning if the answer was truncated.
            if choices and metrics is not None:
                fr = choices[0].get("finish_reason")
                if fr is not None:
                    metrics["finish_reason"] = fr
            reasoning = delta.get("reasoning_content")
            piece = delta.get("content")
            if tool_calls is not None:
                streamed_calls = delta.get("tool_calls")
                if isinstance(streamed_calls, list):
                    _accumulate_tool_call_deltas(tool_call_parts, streamed_calls)
            if reasoning:
                full_reasoning += reasoning
            # Some templates always reason even when thinking is disabled.
            # Preserve reasoning for tool history while honoring the display preference.
            if reasoning and payload.get("enable_thinking") is not False:
                if not in_reasoning:
                    if is_tty:
                        sys.stdout.write(f"{MAGENTA}[thinking]{RESET} {DIM}")
                    else:
                        sys.stdout.write("[thinking] ")
                    in_reasoning = True
                sys.stdout.write(reasoning)
                sys.stdout.flush()
            if piece:
                if in_reasoning:
                    sys.stdout.write(f"{RESET}\n" if is_tty else "\n")
                    in_reasoning = False
                # Detect repetition BEFORE emitting. If a single coalesced
                # delta contains the cutoff inside it (server batched many
                # repeated tokens into one chunk), find the position and
                # only emit the prefix up to that token — otherwise the
                # user sees the full degenerate dump before the abort
                # message lands.
                #
                # Rolling counter: each new whitespace-separated token in
                # this delta either extends the current consecutive run
                # or resets it. Aborts only on a single token repeated
                # ``REPEAT_LIMIT`` times in a row, not on diverse-but-
                # repetitive content like ``[0, 0, 0, ...]`` or markdown
                # tables.
                cutoff_idx: int | None = None
                tokens = piece.split()
                for i, tok in enumerate(tokens):
                    if tok == repeat_last:
                        repeat_run += 1
                    else:
                        repeat_last = tok
                        repeat_run = 1
                    if repeat_run >= REPEAT_LIMIT:
                        repetition_aborted = True
                        cutoff_idx = i
                        break
                if cutoff_idx is not None:
                    # Find the byte position in ``piece`` corresponding to
                    # the start of the cutoff token, so we can emit only
                    # the prefix. ``str.split()`` collapses runs of
                    # whitespace, so we walk the original text token-by-
                    # token to recover the offset.
                    pos = 0
                    seen = 0
                    while seen < cutoff_idx and pos < len(piece):
                        # Skip leading whitespace.
                        while pos < len(piece) and piece[pos].isspace():
                            pos += 1
                        # Skip the token itself.
                        while pos < len(piece) and not piece[pos].isspace():
                            pos += 1
                        seen += 1
                    prefix = piece[:pos]
                    if prefix:
                        renderer.write(prefix)
                        full += prefix
                else:
                    renderer.write(piece)
                    full += piece
                # Char-level guard: catches no-whitespace degenerate
                # output like ``"BarleyBarleyBarley..."`` that the
                # whitespace-token counter misses (the entire chunk
                # collapses to one giant token whose consecutive count
                # never climbs). Cheap enough to run on every chunk.
                #
                # Trade-off: runs *after* the chunk is already emitted,
                # so the user sees one extra chunk of garbage before
                # the abort message lands. We accept this — slicing
                # mid-chunk would require re-running KMP per byte (or
                # binary search) on every delta, and degenerate chunks
                # are typically small (≤64 chars) since servers stream
                # token-by-token.
                if not repetition_aborted and _has_short_pattern_dominating_suffix(
                    full
                ):
                    repetition_aborted = True
                if repetition_aborted:
                    break
    if in_reasoning and is_tty:
        sys.stdout.write(RESET)
        sys.stdout.flush()
    if tool_calls is not None:
        tool_calls.extend(_finalize_tool_calls(tool_call_parts))
    if metrics is not None and full_reasoning:
        metrics["reasoning_content"] = full_reasoning
    if repetition_aborted:
        msg = (
            f"\n\n  {DIM}(response cut: model began repeating itself — "
            f"try /reset or a larger model){RESET}"
            if is_tty
            else "\n\n(response cut: repetition detected)"
        )
        sys.stdout.write(msg)
        sys.stdout.flush()
    return full


def _complete_chat_with_mcp(
    base_url: str,
    payload: dict,
    mcp_runtime,
    timeout_s: int,
    *,
    max_rounds: int = 8,
    on_tool_event=None,
) -> tuple[str, dict]:
    """Run the chat agent loop with MCP tools, streaming every round.

    vLLM and SGLang use the same loop shape: expose MCP tools as ordinary
    function tools, append the assistant tool call and matching tool output,
    then ask the model again.  MCP transport and execution stay inside the
    chat runtime; the inference server only sees standard Chat Completions
    messages.

    Every round streams, including the ones that end in a tool call. The
    blocking variant this replaced left the screen empty for the whole
    multi-round turn, which on a local model is the slowest part of the
    session and the part the user most needs feedback during.
    """
    import json

    messages = payload["messages"]
    request_payload = {
        **payload,
        "stream": True,
        "stream_options": {"include_usage": True},
        "tools": mcp_runtime.tools,
        "tool_choice": "auto",
    }
    total_usage: dict[str, int | float] = {}

    for round_index in range(max_rounds + 1):
        round_metrics: dict = {}
        streamed_calls: list[dict] = []
        content = _stream_chat_response(
            base_url,
            request_payload,
            timeout_s=timeout_s,
            metrics=round_metrics,
            tool_calls=streamed_calls,
        )

        for name in ("prompt_tokens", "completion_tokens"):
            value = round_metrics.get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                total_usage[name] = total_usage.get(name, 0) + value

        if not streamed_calls:
            metrics = dict(total_usage)
            metrics["finish_reason"] = round_metrics.get("finish_reason")
            return content, metrics
        if round_index == max_rounds:
            # Budget exhausted. The tool results already in ``messages`` are
            # real work — the model read files, ran commands — so raising here
            # would send the caller down ``_recover_failed_chat_turn`` and
            # delete all of it. Return instead, with the partial content the
            # model did produce and a finish_reason the caller can report.
            # The assistant message requesting this round's calls is
            # deliberately not appended: unanswered ``tool_calls`` in history
            # make the next request malformed.
            metrics = dict(total_usage)
            metrics["finish_reason"] = "tool_call_limit"
            metrics["tool_rounds_exhausted"] = max_rounds
            return content, metrics

        normalized_calls = []
        for position, tool_call in enumerate(streamed_calls):
            function = tool_call["function"]
            normalized_calls.append(
                {
                    "id": str(tool_call.get("id") or f"call_{round_index}_{position}"),
                    "type": "function",
                    "function": {
                        "name": str(function.get("name") or ""),
                        "arguments": function.get("arguments") or "{}",
                    },
                }
            )

        assistant_message = {
            "role": "assistant",
            "content": content or None,
            "tool_calls": normalized_calls,
        }
        if round_metrics.get("reasoning_content"):
            assistant_message["reasoning_content"] = round_metrics["reasoning_content"]
        messages.append(assistant_message)
        completed_messages = {}

        def _handle_tool_event(event, completed=completed_messages):
            if event.phase == "finish" and event.message is not None:
                completed[event.call_id] = event.message
            if on_tool_event is not None:
                on_tool_event(event)

        try:
            messages.extend(
                mcp_runtime.execute_tool_calls(
                    normalized_calls,
                    on_event=_handle_tool_event,
                )
            )
        except BaseException:
            for pending_call in normalized_calls:
                messages.append(
                    completed_messages.get(pending_call["id"])
                    or {
                        "role": "tool",
                        "tool_call_id": pending_call["id"],
                        "content": json.dumps(
                            {"error": "Tool execution interrupted"},
                            ensure_ascii=False,
                        ),
                    }
                )
            raise

    # Unreachable: the ``round_index == max_rounds`` branch returns on the
    # final iteration. Kept so the function has no implicit ``None`` return.
    raise AssertionError("MCP tool loop exited without a result")


def _recover_failed_chat_turn(messages: list[dict], turn_start: int) -> None:
    """Keep completed tool side effects in history; otherwise roll back."""

    import json

    tool_succeeded = False
    for message in messages[turn_start + 1 :]:
        if message.get("role") != "tool":
            continue
        try:
            result = json.loads(message.get("content") or "")
        except (TypeError, ValueError):
            continue
        if (
            isinstance(result, dict)
            and "error" not in result
            and result.get("isError") is not True
        ):
            tool_succeeded = True
            break

    if tool_succeeded:
        messages.append(
            {
                "role": "assistant",
                "content": "Tool execution completed, but the follow-up response failed.",
            }
        )
    else:
        del messages[turn_start:]


def _chat_server_log_target(args) -> str | None:
    """The validated ``--log-file`` target for the server ``chat`` spawns.

    Attaching to a running server (``--base-url`` / ``--port``) starts none,
    so an unusable target is ignored there instead of ending the session.
    """
    from rapid_mlx import log_file

    try:
        target, _ = log_file.resolve_validated(getattr(args, "log_file", None))
    except log_file.LogFileError as exc:
        if getattr(args, "base_url", None) or getattr(args, "port", None) is not None:
            return None
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
    return target


def _preflight_chat_harness() -> None:
    """Fail before starting inference when the chat runtime is unavailable."""
    import importlib

    try:
        for module in ("pydantic_ai", "prompt_toolkit", "httpx", "openai"):
            importlib.import_module(module)
    except ImportError:
        print(
            "Error: --harness requires the chat dependencies. Repair with "
            "python -m pip install rapid-mlx.",
            file=sys.stderr,
        )
        raise SystemExit(2) from None


def chat_command(args):
    """Interactive REPL chat with a model.

    Spawns a local `serve` on an ephemeral port (or connects to an existing
    server via --base-url / --port), then loops stdin → /v1/chat/completions
    (streaming) → stdout. Maintains multi-turn history; `/reset` clears it.
    Exits cleanly on Ctrl-D, Ctrl-C, or `exit` / `quit`.
    """
    import atexit
    import signal
    import subprocess

    from rapid_mlx import log_file
    from rapid_mlx._tempfile_safe import managed_tempfile_path
    from rapid_mlx.chat_render import supports_rich_output, terminal_safe_text

    use_harness = (
        getattr(args, "harness", False)
        or os.environ.get("RAPID_MLX_CHAT_HARNESS") == "1"
    )
    if use_harness:
        _preflight_chat_harness()

    base_url: str
    proc = None
    log_path: str | None = None
    mcp_runtime = None
    server_log_target = _chat_server_log_target(args)
    server_spawn_kwargs: dict[str, Any] = {}
    if getattr(args, "force_disk_check", False):
        server_spawn_kwargs["force_disk_check"] = True
    if getattr(args, "disable_disk_caches", False):
        server_spawn_kwargs["disable_disk_caches"] = True
    if getattr(args, "disable_model_downloads", False):
        server_spawn_kwargs["disable_model_downloads"] = True
    if getattr(args, "no_preflight", False):
        server_spawn_kwargs["no_preflight"] = True
    if server_log_target is not None:
        server_spawn_kwargs["log_target"] = server_log_target
    # Tracks every spawned server (initial + every /model candidate) so
    # the SIGTERM/atexit cleanup tears down in-flight candidates too —
    # not just the bound ``proc``. A SIGTERM landing while a /model
    # swap is mid-spawn would otherwise orphan the candidate server.
    _active_procs: list[subprocess.Popen] = []

    # ANSI palette only when the output supports interactive formatting.
    _is_tty = supports_rich_output(sys.stdout)
    BOLD = "\x1b[1m" if _is_tty else ""
    DIM = "\x1b[2m" if _is_tty else ""
    GREEN = "\x1b[32m" if _is_tty else ""
    CYAN = "\x1b[36m" if _is_tty else ""
    YELLOW = "\x1b[33m" if _is_tty else ""
    RED = "\x1b[31m" if _is_tty else ""
    RESET = "\x1b[0m" if _is_tty else ""

    # P0-3 (first-run guide): did the user see real value this session — i.e.
    # at least one completed, non-empty response? Gates the one-time agent-
    # connect tip printed on exit, so a load-then-immediate-/exit run neither
    # nags the user nor burns the one-time marker.
    _generated_any = False

    def _teardown_proc(p) -> None:
        """Terminate a spawned chat server and free its log file.

        Used by `_cleanup` (process exit) and `_switch_model` (mid-
        session swap). Idempotent — safe to call when the proc has
        already exited or never existed. Also reaps the killed child
        with wait(timeout=1) so repeated /model swaps don't leave
        zombies until the parent exits.
        """
        if p is None:
            return
        try:
            if p.poll() is None:
                try:
                    p.terminate()
                    p.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    try:
                        p.kill()
                        # Reap the SIGKILL'd child — without this,
                        # repeated /model swaps stack zombie entries.
                        try:
                            p.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            pass
                    except (ProcessLookupError, OSError):
                        pass
                except (ProcessLookupError, OSError):
                    pass
        finally:
            # Drop from the tracked set so a subsequent _cleanup walk
            # doesn't double-tear it down.
            try:
                _active_procs.remove(p)
            except ValueError:
                pass
            # Close the log handle and reap the tempfile so /model
            # swaps don't leak FDs. Both attributes set by
            # _spawn_chat_server.
            #
            # Log file unlink policy: zero-byte logs (no server output
            # ever flushed — typical for a clean spawn that never logged
            # a warning) are unlinked; non-empty logs are LEFT IN PLACE
            # so a user investigating a crash or post-mortem error still
            # has the server's stderr to look at. Previously every log
            # was unlinked, which scrubbed useful debugging breadcrumbs
            # along with the noise.
            fh = getattr(p, "_rapid_mlx_log", None)
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
            lp = getattr(p, "_rapid_mlx_log_path", None)
            if lp:
                try:
                    size = os.path.getsize(lp)
                except OSError:
                    size = -1  # treat unknown as "leave alone"
                if size == 0:
                    try:
                        os.unlink(lp)
                    except FileNotFoundError:
                        pass
                    except OSError:
                        pass

    # Guard against re-entry: ``_cleanup`` is registered once with
    # ``atexit`` AND fired from the SIGTERM handler. Without an idempotent
    # check, a SIGTERM during shutdown would walk ``_active_procs``,
    # _teardown_proc would empty it, then atexit's invocation would walk
    # an empty list — harmless today, but the explicit flag keeps the
    # contract obvious and survives future helpers that read the list
    # before iterating.
    _cleanup_state = {"done": False}

    def _cleanup():
        # Walk every tracked proc — covers the active server and any
        # in-flight /model candidate. Iterate over a snapshot since
        # _teardown_proc mutates _active_procs. Idempotent: a second call
        # short-circuits so atexit + SIGTERM-handler ordering doesn't
        # matter.
        if _cleanup_state["done"]:
            return
        # Mask BOTH SIGTERM and SIGINT for the duration of the loop.
        # Codex round-3 BLOCKING #1: with only SIGTERM masked, a SIGINT
        # landing mid-teardown raises KeyboardInterrupt, unwinds the
        # for-loop, the surrounding ``finally`` issues ``sys.exit(143)``,
        # and atexit's later call sees ``done=True`` (set at function
        # entry, original implementation) → procs after the interrupted
        # one get orphaned. Move the ``done`` flag to AFTER the loop AND
        # mask SIGINT so a Ctrl-C-during-cleanup can't kill the unwind.
        _prev_term = _prev_int = None
        try:
            _prev_term = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        except (ValueError, OSError):
            pass
        try:
            _prev_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
        except (ValueError, OSError):
            pass
        try:
            mcp_close_error = None
            if mcp_runtime is not None:
                try:
                    mcp_runtime.close()
                except Exception as exc:
                    mcp_close_error = exc
            for p in list(_active_procs):
                _teardown_proc(p)
            if mcp_close_error is not None:
                raise RuntimeError(
                    f"Failed to close MCP runtime: {mcp_close_error}"
                ) from mcp_close_error
            _cleanup_state["done"] = True
        finally:
            # Best-effort restore so post-cleanup signals route normally.
            # If restore raises, swallow — we're about to exit anyway.
            for signum, prev in (
                (signal.SIGTERM, _prev_term),
                (signal.SIGINT, _prev_int),
            ):
                if prev is not None:
                    try:
                        signal.signal(signum, prev)
                    except (ValueError, OSError):
                        pass

    # Install SIGTERM handler + atexit BEFORE any spawn. Otherwise a
    # SIGTERM landing in the window between `Popen()` and `signal.signal`
    # uses Python's default handler (calls `_exit`, skips atexit) and
    # orphans the spawned server. SIGINT is *deliberately* left on the
    # default handler so Ctrl-C unblocks ``input()`` via the natural
    # KeyboardInterrupt path, the REPL loop's ``except
    # KeyboardInterrupt: break`` fires, and atexit runs ``_cleanup``.
    # On non-tty stdin (piped input) the SIGINT path is never exercised,
    # so the SIGTERM + atexit pair is what reaps the spawned server.
    #
    # Re-entry: a second SIGTERM landing mid-cleanup (common from process
    # supervisors that escalate after a short grace period) would
    # otherwise call _cleanup again — _teardown_proc's
    # ``proc.terminate() + proc.wait(timeout=5)`` would block while the
    # outer cleanup is still mid-wait, leaving the child orphaned.
    # ``_cleanup`` masks both SIGTERM and SIGINT internally for the
    # duration of its teardown loop (Codex round-3 BLOCKING #1), so the
    # handler here only needs to drive the lifecycle: cleanup → exit.
    # The try/finally guarantees sys.exit fires even if _teardown_proc
    # raises (rare — only on the secondary proc.kill() escalation).
    def _sigterm_handler(*_):
        try:
            _cleanup()
        finally:
            sys.exit(143)

    try:
        signal.signal(signal.SIGTERM, _sigterm_handler)
    except (ValueError, OSError):
        pass
    atexit.register(_cleanup)

    attached_to_existing = bool(args.base_url or args.port is not None)
    if attached_to_existing and getattr(args, "context_length", None) is not None:
        print(
            "Error: --context-length configures a server started by chat; "
            "set it on the existing rapid-mlx serve command instead.",
            file=sys.stderr,
        )
        sys.exit(2)

    if args.base_url:
        base_url = args.base_url.rstrip("/")
        if base_url.endswith("/v1"):
            base_url = base_url[:-3]
    elif args.port is not None:
        # Pre-flight probe: a valid-range but unbound port previously
        # dropped the user into the REPL and only failed on the first
        # message with a raw HTTPConnectionPool stack trace. Probe once
        # with a 1 s timeout so the failure is friendly + actionable.
        import socket as _socket

        try:
            with _socket.create_connection(("127.0.0.1", args.port), timeout=1):
                pass
        except OSError:
            # OSError covers ConnectionRefusedError + socket.timeout
            # (which is an alias for ``TimeoutError`` in Python 3.10+).
            print(
                f"\n  {RED}Error:{RESET} no rapid-mlx server reachable at "
                f"127.0.0.1:{args.port}."
            )
            print(f"    Start one with: rapid-mlx serve <alias> --port {args.port}")
            print("    Or omit --port to spawn one automatically.")
            sys.exit(1)
        base_url = f"http://127.0.0.1:{args.port}"
    else:
        # Pre-download in the foreground so the HF tqdm progress bar lands
        # in the user's terminal. Otherwise the serve subprocess swallows
        # the bar into the log file and `rapid-mlx chat` looks frozen for
        # several minutes on first run with a fresh model.
        _ensure_model_downloaded(
            args.model,
            **_automatic_mtp_prefetch_options(args),
        )

        # GH #719: ``NamedTemporaryFile(...).name`` leaked one zero-byte
        # log per invocation if ANYTHING raised between path creation
        # and the proc being appended to ``_active_procs`` (where
        # ``_teardown_proc`` would otherwise reap it). The
        # ``managed_tempfile_path`` helper registers an atexit unlink
        # the moment the path exists, so the race window is closed:
        # cleanup runs on context exit, on ``sys.exit``, or via atexit
        # if the body propagates. The handle is passed through to
        # ``_spawn_chat_server`` which performs the
        # register/attribute-set/release as a single SIGTERM-masked
        # critical section, so ``_teardown_proc``'s keep-non-empty-log
        # policy cannot be undone by a signal during the handoff
        # (codex round-1 BLOCKING #1).
        with managed_tempfile_path(
            prefix="rapid-mlx-chat-", suffix=".log"
        ) as _log_handle:
            log_path = _log_handle.path
            _shown_log = (
                log_file.describe(server_log_target)
                if server_log_target is not None
                else log_path
            )
            print(f"\n  Starting server {DIM}(log: {_shown_log}){RESET} ...")
            # If main() resolved an alias, expose the alias as the API model name
            # so the chat request body matches what the user typed.
            original = getattr(args, "_original_alias", None)
            privacy_kwargs: dict[str, Any] = (
                {"disable_prefix_cache": True}
                if getattr(args, "disable_prefix_cache", False)
                else {}
            )
            global _telemetry_chat_auto_selected
            _telemetry_chat_auto_selected = not getattr(
                args, "_model_was_explicit", True
            )
            try:
                context_length = getattr(args, "context_length", None)
                if use_harness:
                    from .chat_runtime.context_limits import startup_context_limit

                    context_length = startup_context_limit(args.model, context_length)
                proc, base_url = _spawn_chat_server(
                    args.model,
                    log_path,
                    served_name=original,
                    register_in=_active_procs,
                    log_handle=_log_handle,
                    **(
                        {"context_length": context_length}
                        if context_length is not None
                        else {}
                    ),
                    **privacy_kwargs,
                    **server_spawn_kwargs,
                )
            finally:
                _telemetry_chat_auto_selected = False

        try:
            _wait_for_chat_server(base_url, proc, timeout_s=args.ready_timeout)
        except (RuntimeError, TimeoutError) as e:
            print(f"\n  {RED}Failed to start server:{RESET} {e}")
            sys.exit(1)
        import contextlib

        # The first-run hint marker must never break a chat.
        with contextlib.suppress(Exception):
            from rapid_mlx.onboarding import record_serve_success
            from rapid_mlx.runtime.optional_runtime import (
                _running_in_desktop_sidecar,
            )

            if not _running_in_desktop_sidecar():
                record_serve_success()
        print(f"  {GREEN}✓ Ready.{RESET}\n")

    # When attaching without an explicit model, trust the server's advertised
    # model instead of the client's independently configured starter alias.
    # The latter commonly differs from a manually started server and turns the
    # very first request into an avoidable 404. Direct callers predating this
    # marker are treated as explicit to preserve their existing behavior.
    if attached_to_existing and not getattr(args, "_model_was_explicit", True):
        try:
            import requests

            response = requests.get(
                f"{base_url}/v1/models",
                headers=rapid_mlx_client_headers(RAPID_CLIENT_CLI_CHAT),
                timeout=2,
            )
            response.raise_for_status()
            payload = response.json()
            models = payload.get("data", []) if isinstance(payload, dict) else []
            discovered = next(
                (
                    item.get("id")
                    for item in models
                    if isinstance(item, dict)
                    and isinstance(item.get("id"), str)
                    and item["id"].strip()
                ),
                None,
            )
        except (requests.RequestException, ValueError, TypeError):
            discovered = None
        if discovered:
            args.model = discovered
            if hasattr(args, "_original_alias"):
                delattr(args, "_original_alias")
            print(f"  Connected model: {discovered} (discovered from server)")

    from rapid_mlx._version_check import print_staleness_warning_if_any

    print_staleness_warning_if_any()

    if use_harness:
        from rapid_mlx.chat_client import run_chat

        try:
            return run_chat(
                args, base_url, getattr(args, "_original_alias", args.model)
            )
        finally:
            _cleanup()

    # An explicit budget always wins. Otherwise always-reasoning templates
    # need the same room for reasoning + answer as an explicit --think.
    user_passed_max_tokens = args.max_tokens is not None
    always_reasoning = False
    if not user_passed_max_tokens and not args.think:
        import requests

        try:
            response = requests.get(
                f"{base_url}/v1/models",
                headers=rapid_mlx_client_headers(RAPID_CLIENT_CLI_CHAT),
                timeout=2,
            )
            response.raise_for_status()
            payload = response.json()
            models = payload.get("data", []) if isinstance(payload, dict) else []
            served_name = getattr(args, "_original_alias", args.model)
            always_reasoning = any(
                isinstance(item, dict)
                and item.get("id") == served_name
                and item.get("always_reasoning") is True
                for item in models
            )
        except (requests.RequestException, ValueError, TypeError):
            pass  # Older/unavailable servers keep the ordinary default.
    if args.max_tokens is None:
        args.max_tokens = 4096 if args.think or always_reasoning else 2048
    if (args.think or always_reasoning) and not user_passed_max_tokens:
        reason = "--think on" if args.think else "this model always reasons"
        print(
            f"  {DIM}({reason}; raised --max-tokens to {args.max_tokens} — "
            f"pass --max-tokens to override){RESET}"
        )

    print(
        f"  🐆 {BOLD}Chat{RESET} — "
        f"{DIM}type {RESET}{BOLD}/help{RESET}{DIM} for commands, "
        f"Ctrl-D to exit.{RESET}"
    )
    # A single blank line before the prompt keeps the layout consistent.
    # The "connect your agent" nudge that used to live here (a start-of-chat
    # agents/codex banner) moved to a one-time tip printed after the user's
    # FIRST successful chat exit — see the P0-3 block at the end of this
    # function and ``rapid_mlx/first_run.py``. Nudging once, after value has
    # landed, beats nudging on every cold start.
    print()

    served_name = getattr(args, "_original_alias", args.model)
    messages: list[dict] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    # The rapid-mlx server's ChatCompletionRequest exposes a top-level
    # ``enable_thinking`` field — ``chat_template_kwargs`` is not a recognized
    # request field and would be silently dropped.
    #
    # Default thinking OFF in the REPL. Reasoning models (Qwen3.5/3.6, etc.)
    # otherwise emit raw chain-of-thought to stdout AND, on the default
    # qwen3.5-4b-4bit model, degenerate into infinite repetition until max-tokens
    # truncates the response — producing zero usable output for a brand-new
    # user. ``--think`` opts back in for users who explicitly want to see
    # reasoning traces; ``--no-think`` is preserved as the legacy form.
    #
    # ``--think`` sends an explicit True: with the field omitted the server
    # treats a plain chat turn as having no thinking preference and turns
    # reasoning off itself, so the flag would do nothing.
    extra: dict = {"enable_thinking": bool(args.think)}

    import time

    import requests

    # Importing ``readline`` upgrades the built-in ``input()`` so that
    # the arrow keys recall earlier prompts (and Ctrl-A/E/U/R work).
    # The module is stdlib on macOS/Linux; on Windows it doesn't exist
    # and we fall back to plain input(). When readline IS available we
    # need to wrap the colored prompt's ANSI escapes in \001/\002 so
    # readline's column counter doesn't include the invisible bytes —
    # otherwise long history entries wrap incorrectly and Ctrl-A jumps
    # to the wrong column (especially on libedit-backed Apple system
    # python). The wrappers are no-op on a terminal, so it's safe to
    # always emit them when readline is loaded.
    have_readline = False
    try:
        import readline  # noqa: F401 — side-effect import

        have_readline = True
    except ImportError:
        pass

    def _wrap_invisible(esc: str) -> str:
        if have_readline and esc:
            return "\001" + esc + "\002"
        return esc

    if _is_tty:
        prompt = _wrap_invisible(BOLD + CYAN) + ">" + _wrap_invisible(RESET) + " "
        cont_prompt = _wrap_invisible(DIM) + "…" + _wrap_invisible(RESET) + " "
    else:
        prompt = "> "
        cont_prompt = "… "

    def _print_help():
        print(
            f"\n  {BOLD}Slash commands{RESET}\n"
            f"    {BOLD}/help{RESET}, {BOLD}/?{RESET}          show this help\n"
            f"    {BOLD}/reset{RESET}, {BOLD}/clear{RESET}     clear conversation history\n"
            f"    {BOLD}/model <alias>{RESET}     switch model "
            f"{DIM}(restarts the server, resets history){RESET}\n"
            f"    {BOLD}/save <path>{RESET}       save conversation to a markdown file\n"
            f"    {BOLD}/exit{RESET}, {BOLD}/quit{RESET}, {BOLD}/bye{RESET}    "
            f"exit chat {DIM}(or Ctrl-D){RESET}\n"
            f"\n  {BOLD}Multi-line input{RESET}\n"
            f'    type {BOLD}"""{RESET} on its own line to start, again to end '
            f"{DIM}(paste code blocks){RESET}\n"
            f"\n  {BOLD}Keys{RESET}\n"
            f"    {BOLD}Ctrl-C{RESET}             cancel the current response, "
            f"or exit at empty prompt\n"
            f"    {BOLD}Ctrl-D{RESET}             exit\n"
        )

    def _save_conversation(path_arg: str):
        # Refuse early on an empty conversation — otherwise we create a
        # near-empty file then lock the user out of the same path on
        # the next try (since exclusive-mode open refuses overwrite).
        non_system = [m for m in messages if m.get("role") != "system"]
        if not non_system:
            print(
                f"  {YELLOW}Nothing to save yet.{RESET} "
                f"{DIM}(send a chat turn first){RESET}\n"
            )
            return
        path = os.path.expanduser(path_arg)
        # Auto-create parent directories; otherwise users see a confusing
        # "No such file or directory" for /save logs/2026-05/convo.md.
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            try:
                os.makedirs(parent, exist_ok=True)
            except OSError as exc:
                print(f"  {RED}Save failed:{RESET} cannot create {parent}: {exc}\n")
                return
        try:
            # Mode "x" (O_CREAT | O_EXCL) is atomic — refuses if the path
            # already exists, with no TOCTOU window between exists() and
            # open() that an exists()-then-open("w") check has. Also
            # naturally rejects existing symlinks pointing elsewhere.
            with open(path, "x", encoding="utf-8") as f:
                f.write(f"# rapid-mlx chat — {served_name}\n\n")
                for m in messages:
                    if m["role"] == "system":
                        continue
                    f.write(f"## {m['role'].capitalize()}\n\n{m['content']}\n\n")
            print(f"  {GREEN}✓{RESET} Saved {len(messages)} messages to {path}\n")
        except FileExistsError:
            print(
                f"  {YELLOW}{path} already exists.{RESET} "
                f"{DIM}(/save won't overwrite — pick a different path){RESET}\n"
            )
        except IsADirectoryError:
            print(
                f"  {RED}Save failed:{RESET} {path} is a directory — "
                f"{DIM}give a file path, not a directory{RESET}\n"
            )
        except OSError as exc:
            print(f"  {RED}Save failed:{RESET} {exc}\n")

    def _read_multiline() -> str:
        lines: list[str] = []
        while True:
            try:
                more = input(cont_prompt)
            except (EOFError, KeyboardInterrupt):
                # Tell the user how many lines they're losing — silent
                # discard on Ctrl-C/Ctrl-D mid-paste is hostile.
                if lines:
                    print(
                        f"\n  {YELLOW}(multi-line cancelled — "
                        f"{len(lines)} line{'' if len(lines) == 1 else 's'} "
                        f"discarded){RESET}\n"
                    )
                else:
                    print(f"\n  {YELLOW}(multi-line cancelled){RESET}\n")
                return ""
            if more.rstrip() == '"""':
                # Preserve leading/trailing whitespace verbatim — the
                # heredoc is meant for code paste, where stripping
                # indentation actively corrupts the input.
                return "\n".join(lines)
            lines.append(more)

    def _switch_model(new_alias: str) -> None:
        """Hot-swap the spawned chat server to a new model alias.

        Order matters: validate + pre-download the new model BEFORE
        terminating the old one. If anything fails (bogus alias, disk
        gate, network), the old server stays running and the REPL is
        usable. Only when the new model is on-disk and the new server is
        spawn-ready do we tear down the old proc and rebind.
        """
        nonlocal proc, base_url, log_path, served_name, messages
        if proc is None:
            print(
                f"  {YELLOW}/model is only available when chat spawns its "
                f"own server (not with --base-url / --port).{RESET}\n"
            )
            return
        from rapid_mlx.model_aliases import resolve_model

        resolved = resolve_model(new_alias) or new_alias
        print(f"  {DIM}Preparing {new_alias} → {resolved} ...{RESET}")

        # Reject draft-only checkpoints before the confirm/download path. The
        # top-level main() gate covers the initial chat model, but /model is a
        # fresh in-process resolution. Keep an existing local resolution
        # authoritative (including RAPID_MLX_EXTRA_MODEL_ROOTS), matching the
        # initial-command contract.
        if not os.path.exists(resolved):
            from rapid_mlx.model_aliases import (
                DraftModelNotServableError,
                raise_if_draft_only_model,
            )

            try:
                raise_if_draft_only_model(new_alias)
                raise_if_draft_only_model(resolved)
            except DraftModelNotServableError as exc:
                print(f"  {RED}Model switch aborted:{RESET} {exc}")
                print(f"  {DIM}(previous server still running){RESET}\n")
                return

        # 1a. Gate before download: the main() entry-point gate only
        #     fires on the CLI invocation, so an uncached /model swap
        #     would otherwise start a 40+ GB pull with no prompt.
        #     Mirror main()'s cheap env/TTY short-circuit so we don't
        #     pay the 5-second HF metadata round-trip on every /model
        #     swap when the user opted into AUTO_PULL or is on non-TTY
        #     stdin. ``confirm_or_abort`` self-skips again internally
        #     but skipping ``estimate_repo_size_bytes`` saves the wait.
        from .models.deepseek_v41_native.artifacts_1214 import is_flash_1214

        if is_flash_1214(resolved):
            if not _admit_flash_1214_switch():
                print(
                    f"  {YELLOW}Model switch cancelled{RESET} "
                    f"{DIM}(previous server still running).{RESET}\n"
                )
                return
        elif "/" in resolved and not os.path.exists(resolved):
            _auto_yes = env_truthy("RAPID_MLX_AUTO_PULL")
            _interactive = sys.stdin.isatty()
            if not _auto_yes and _interactive:
                from rapid_mlx._download_gate import (
                    confirm_or_abort,
                    estimate_download_size_bytes,
                    is_repo_cached,
                )

                if (
                    not is_repo_cached(resolved)
                    and _offline_complete_cached_snapshot(resolved) is None
                ):
                    # Offline + uncached (/model swap): refuse BEFORE the size
                    # estimate + confirm, so the user sees the one actionable
                    # offline reason instead of an "About to download" notice
                    # or a confirm they can cancel without learning why
                    # (#2357). Mirrors the main() serve gate; the Wan dir
                    # override exemption is likewise scoped to video-gen.
                    # Only print + return (stay in the REPL), not sys.exit —
                    # a failed /model must never kill the chat session.
                    if (
                        _offline_hub_mode_active()
                        and _cache_runnability(resolved) is False
                    ):
                        print(_offline_uncached_error(resolved), file=sys.stderr)
                        return
                    try:
                        confirm_or_abort(
                            resolved,
                            estimate_download_size_bytes(resolved),
                        )
                    except SystemExit:
                        # User said no — keep the current server up.
                        print(
                            f"  {YELLOW}Model switch cancelled{RESET} "
                            f"{DIM}(previous server still running).{RESET}\n"
                        )
                        return

        # 1. Pre-download the new model (this also runs the disk-space gate
        #    and the offline+uncached refusal). The current server keeps
        #    running while we do this so a download failure leaves the user
        #    where they were.
        try:
            _ensure_model_downloaded(
                resolved,
                **_automatic_mtp_prefetch_options(args),
            )
        except SystemExit:
            # A fatal pre-download condition aborted via sys.exit(1) — disk
            # gate, offline+uncached, or resolve timeout. Each path printed
            # its own specific reason to stderr, so this summary deliberately
            # does NOT re-attribute it as the disk gate (#2357). Old server
            # is untouched.
            print(
                f"  {RED}Model switch aborted{RESET} "
                f"{DIM}(reason above); previous server still running.{RESET}\n"
            )
            return
        except RuntimeError as exc:
            # Definitive 404 from HF; old server stays.
            print(
                f"  {RED}Model switch aborted:{RESET} {exc}  "
                f"{DIM}(previous server still running){RESET}\n"
            )
            return

        # 2. Allocate a new log file and spawn the new server. We don't
        #    tear down the old one yet; we want a working candidate
        #    before we commit. ``managed_tempfile_path`` (GH #719)
        #    guarantees the log path is unlinked if the spawn raises
        #    before the proc is registered onto ``_active_procs`` —
        #    the leak window in the original ``NamedTemporaryFile(...).name``
        #    pattern. The handle is passed into ``_spawn_chat_server``
        #    so the register/attribute-set/release happens under one
        #    SIGTERM/SIGINT mask, preserving ``_teardown_proc``'s
        #    keep-non-empty-log policy on signal-during-handoff (codex
        #    round-1 BLOCKING #1).
        with managed_tempfile_path(
            prefix="rapid-mlx-chat-", suffix=".log"
        ) as _new_log_handle:
            new_log_path = _new_log_handle.path
            _shown_log = (
                log_file.describe(server_log_target)
                if server_log_target is not None
                else new_log_path
            )
            print(f"  Starting server {DIM}(log: {_shown_log}){RESET} ...")
            # ``register_in=_active_procs`` makes the candidate visible to
            # ``_cleanup`` *inside* ``_spawn_chat_server`` — before the
            # readiness wait, before any further Python statement runs in
            # this scope. A SIGTERM/Ctrl-C during the (possibly multi-second)
            # load tears the child down via the cleanup walk.
            privacy_kwargs: dict[str, Any] = (
                {"disable_prefix_cache": True}
                if getattr(args, "disable_prefix_cache", False)
                else {}
            )
            new_proc, new_base_url = _spawn_chat_server(
                resolved,
                new_log_path,
                served_name=new_alias,
                register_in=_active_procs,
                log_handle=_new_log_handle,
                **(
                    {"context_length": args.context_length}
                    if getattr(args, "context_length", None) is not None
                    else {}
                ),
                **privacy_kwargs,
                **server_spawn_kwargs,
            )
        try:
            _wait_for_chat_server(new_base_url, new_proc, timeout_s=args.ready_timeout)
        except (RuntimeError, TimeoutError) as exc:
            print(
                f"  {RED}Failed to start new server:{RESET} {exc}  "
                f"{DIM}(previous server still running){RESET}\n"
            )
            # Roll back: tear down the half-spawned new proc + free its
            # log file. The old proc/base_url/log_path stay bound.
            _teardown_proc(new_proc)
            return

        # 3. New server is healthy — commit. Rebind ``proc`` BEFORE
        #    tearing down the old one so a SIGTERM during teardown
        #    walks the new (still-running) proc, not just a freshly
        #    killed corpse.
        old_proc = proc
        proc = new_proc
        base_url = new_base_url
        log_path = new_log_path
        served_name = new_alias
        messages = [{"role": "system", "content": args.system}] if args.system else []
        _teardown_proc(old_proc)
        print(
            f"  {GREEN}✓ Switched to {new_alias}.{RESET} "
            f"{DIM}(history cleared){RESET}\n"
        )

    try:
        if getattr(args, "mcp_config", None):
            from rapid_mlx.chat_mcp import ChatMCPRuntime

            try:
                mcp_runtime = ChatMCPRuntime(args.mcp_config)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                print(f"\n  {RED}Failed to start MCP:{RESET} {exc}")
                _cleanup()
                sys.exit(1)
            ready_line = (
                f"  {GREEN}✓ MCP ready:{RESET} "
                f"{len(mcp_runtime.tools)} tool(s) from "
                f"{mcp_runtime.server_count} server(s)."
            )
            if mcp_runtime.server_log_path:
                ready_line += (
                    f"\n  {DIM}server logs → {mcp_runtime.server_log_path}{RESET}"
                )
            print(ready_line)
            for server_name, error in sorted(mcp_runtime.connection_errors.items()):
                print(f"  {YELLOW}MCP server {server_name} unavailable:{RESET} {error}")

        while True:
            try:
                line = input(prompt).rstrip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            # Heredoc-pasted content must NEVER be dispatched as a slash
            # command — a markdown doc whose first line starts with `/path`
            # or whose content includes `/save` would otherwise be silently
            # eaten by the slash dispatcher. Track the source so we know.
            is_heredoc = False
            if line == '"""':
                line = _read_multiline()
                if not line:
                    continue
                is_heredoc = True
            if not is_heredoc:
                # Parse the leading word as the command and dispatch on
                # *exact* match. ``startswith("/save")`` would otherwise treat
                # ``/savefoo`` as ``/save`` (with arg ``foo``), silently
                # writing a file from a typo. Same for ``/modelfoo``.
                # ``str.split(maxsplit=1)`` (no separator arg) splits on any
                # whitespace, so ``/save\tpath.md`` works the same as
                # ``/save path.md``.
                parts = line.split(maxsplit=1)
                cmd = parts[0] if parts else ""
                rest = parts[1].strip() if len(parts) > 1 else ""
                # ``/bye`` is an Ollama-muscle-memory alias for ``/exit`` /
                # ``/quit``. ``/?`` mirrors ``/help`` and was already
                # supported; both alias sets are advertised in ``/help``.
                if cmd in ("exit", "quit", "/exit", "/quit", "/bye"):
                    break
                if cmd in ("/help", "/?"):
                    _print_help()
                    continue
                if cmd in ("/reset", "/clear"):
                    messages = (
                        [{"role": "system", "content": args.system}]
                        if args.system
                        else []
                    )
                    print(f"  {DIM}(history cleared){RESET}\n")
                    continue
                if cmd == "/save":
                    if not rest:
                        print(f"  {YELLOW}Usage: /save <path>{RESET}\n")
                    else:
                        _save_conversation(rest)
                    continue
                if cmd == "/model":
                    if not rest:
                        print(
                            f"  {YELLOW}Usage: /model <alias>{RESET}  "
                            f"{DIM}(see `rapid-mlx models`){RESET}\n"
                        )
                    else:
                        _switch_model(rest)
                    continue
                if cmd.startswith("/"):
                    print(
                        f"  {YELLOW}Unknown command: {cmd}{RESET}  "
                        f"{DIM}(type /help){RESET}\n"
                    )
                    continue

            turn_start = len(messages)
            messages.append({"role": "user", "content": line})
            payload = {
                "model": served_name,
                "messages": messages,
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "stream": True,
                "stream_options": {"include_usage": True},
                **extra,
            }
            # Claude-Code-style turn marker: a colored bullet introduces the
            # assistant's response so the user can visually scan turn
            # boundaries when scrolling back through long conversations.
            sys.stdout.write(f"\n  {CYAN}●{RESET}\n")
            sys.stdout.flush()
            metrics: dict = {}
            start_t = time.monotonic()
            try:
                if mcp_runtime is None:
                    assistant = _stream_chat_response(
                        base_url,
                        payload,
                        timeout_s=args.response_timeout,
                        metrics=metrics,
                    )
                else:

                    def _show_mcp_tool_event(event) -> None:
                        display_name = terminal_safe_text(event.name).replace(
                            "__", ".", 1
                        )
                        if event.phase == "start":
                            text = f"{DIM}using {display_name}…{RESET}"
                        else:
                            elapsed = event.elapsed_seconds or 0
                            if event.is_error:
                                text = f"{RED}✗ {display_name} ({elapsed:.2f}s){RESET}"
                            else:
                                text = (
                                    f"{GREEN}✓ {display_name} ({elapsed:.2f}s){RESET}"
                                )
                        sys.stdout.write(f"  {text}\n")
                        sys.stdout.flush()

                    assistant, metrics = _complete_chat_with_mcp(
                        base_url,
                        payload,
                        mcp_runtime,
                        timeout_s=args.response_timeout,
                        max_rounds=getattr(args, "mcp_max_rounds", 8),
                        on_tool_event=_show_mcp_tool_event,
                    )
                    # No re-render here: every round streamed its own tokens
                    # (reasoning included) through the same renderer the
                    # non-MCP path uses, so rendering again would print the
                    # final answer twice.
            except KeyboardInterrupt:
                print(f"\n  {YELLOW}(response interrupted){RESET}\n")
                _recover_failed_chat_turn(messages, turn_start)
                continue
            except RuntimeError as e:
                print(f"\n  {RED}{e}{RESET}\n")
                _recover_failed_chat_turn(messages, turn_start)
                continue
            except requests.RequestException as e:
                # Connection refused, timeout, dropped midstream — keep the REPL
                # alive and roll back the failed user turn so the next request
                # doesn't carry a dangling user role with no assistant reply.
                print(f"\n  {RED}Request failed:{RESET} {e}\n")
                _recover_failed_chat_turn(messages, turn_start)
                continue
            elapsed = time.monotonic() - start_t
            # Speed line: prefer server-reported usage, fall back to a rough
            # 4-chars-per-token estimate when the server doesn't ship usage
            # in the stream.
            tokens = metrics.get("completion_tokens")
            if not tokens:
                tokens = max(1, len(assistant) // 4)
                tokens_label = f"~{tokens}"
            else:
                tokens_label = str(tokens)
            if assistant and elapsed > 0:
                tps = tokens / elapsed
                print(
                    f"\n  {DIM}{tokens_label} tok · {elapsed:.1f}s · "
                    f"{tps:.0f} tok/s{RESET}\n"
                )
            else:
                print()
            # Length-cut + empty-content warning. When the server stops
            # because ``finish_reason == "length"`` AND no visible content
            # was streamed (only reasoning), the user otherwise sees an
            # empty bullet and has no signal that the budget was the
            # problem. This is the round-1 ``--think`` regression: 2048-
            # token budget filled by reasoning on small models, zero answer.
            if metrics.get("finish_reason") == "length" and not assistant:
                print(
                    f"  {YELLOW}(reasoning consumed the full --max-tokens "
                    f"budget; bump --max-tokens for a final answer){RESET}\n"
                )
            # The turn stopped because the tool budget ran out, not because the
            # model was done. Say so — the tool results are kept in history, so
            # the user can simply ask it to continue.
            if metrics.get("finish_reason") == "tool_call_limit":
                exhausted = metrics.get("tool_rounds_exhausted")
                print(
                    f"  {YELLOW}(stopped after {exhausted} tool rounds; "
                    f"tool results are kept — ask it to continue, or raise "
                    f"--mcp-max-rounds){RESET}\n"
                )
            if assistant:
                messages.append({"role": "assistant", "content": assistant})
                # A non-empty response reached the user → the session
                # delivered value. Arms the one-time exit tip (P0-3).
                _generated_any = True
            else:
                _recover_failed_chat_turn(messages, turn_start)
    finally:
        # Do not defer MCP shutdown to ``atexit``. The official SDK owns helper
        # threads for stdio sessions, and Python waits for non-daemon threads
        # before running atexit callbacks. Closing here avoids that shutdown
        # ordering deadlock and also tears down a spawned model server promptly.
        _cleanup()

    # P0-3 (first-run guide): after the user's FIRST session that actually
    # produced a response, print a one-line nudge to connect their coding
    # agent — the highest-retention next step, offered only once value has
    # landed. Fires at most once per machine (a marker under ~/.rapid-mlx/),
    # interactive terminals only, and never on a crash (an uncaught exception
    # propagates through ``finally`` before reaching here). Fail-silent.
    if _generated_any and _is_tty:
        try:
            from rapid_mlx.first_run import chat_agent_tip_text, claim_chat_agent_tip

            # Build the tip text (which runs agent detection) BEFORE claiming
            # the marker, so a detection error can't burn the one-time chance
            # without ever showing the tip. The atomic claim is last, so only
            # the process that wins the exclusive-create prints — concurrent
            # first sessions can't both show it.
            _tip = chat_agent_tip_text()
            if claim_chat_agent_tip():
                print(f"\n  {DIM}{_tip}{RESET}")
        except Exception:
            pass


def info_command(args):
    """Print the per-model profile for a model name or alias.

    Stage 1 (regex match) only — does NOT load the model, so this is fast
    and works without weights. Stage 2 (ArraysCache probe) is skipped.
    """
    from rapid_mlx.model_aliases import resolve_model, resolve_profile
    from rapid_mlx.model_auto_config import (
        detect_model_config,
        format_profile_table,
    )

    # Surface the staleness nudge up front. info has no ``--json`` form, so
    # there is no machine-readable mode whose stderr must stay clean.
    if not getattr(args, "json", False):
        from rapid_mlx._version_check import print_staleness_warning_if_any

        print_staleness_warning_if_any()

    # ``main()`` (cli.py:~3400) pre-resolves ``args.model`` from alias →
    # HF path before dispatch, stashing the user-typed alias on
    # ``args._original_alias``. Pull from that first so DFlash
    # eligibility (alias-keyed) and the start-command hint render with
    # the alias the user actually typed, not the resolved HF repo.
    original_alias = getattr(args, "_original_alias", None) or args.model
    name = args.model
    resolved = (
        resolve_model(name) if not getattr(args, "_original_alias", None) else None
    )
    if resolved and resolved != name:
        print(f"  alias: {name} → {resolved}")
        name = resolved

    from rapid_mlx.models.deepseek_v41_native.artifacts import is_product_target
    from rapid_mlx.models.deepseek_v41_native.artifacts_1214 import (
        flash_1214_cache_status,
        is_flash_1214,
    )

    flash_1214 = is_flash_1214(name)
    is_v41_product = is_product_target(name) or flash_1214
    cfg = None if is_v41_product else detect_model_config(name)
    print()
    if is_v41_product:
        print(_format_v41_product_info(name))
    else:
        print(format_profile_table(name, cfg))
    print()

    # Download footprint (issue #1286). Manifest-first so known aliases print
    # instantly and offline. Fall back to a live 5s-capped HF probe ONLY for a
    # raw hf_path the registry doesn't carry — a manifest entry that is present
    # but null means "already known to be unresolvable", so we must NOT re-probe
    # it live (that would reintroduce the network wait the manifest exists to
    # avoid). ``~`` marks the value as an estimate.
    from rapid_mlx._download_gate import _format_size, estimate_repo_size_bytes
    from rapid_mlx.model_sizes import is_listed, size_bytes

    if flash_1214:
        dl_size = flash_1214_cache_status().missing_bytes
    else:
        dl_size = size_bytes(name)
        if dl_size is None and not is_listed(name):
            dl_size = estimate_repo_size_bytes(name)
    if dl_size is not None:
        estimate = "" if flash_1214 else "~"
        print(f"  Download size: {estimate}{_format_size(dl_size)}")
        print()

    # DFlash eligibility — render the report so users can see which
    # gates pass/fail without consulting the docs. Skipped for unknown
    # models since AliasProfile is alias-keyed.
    profile = resolve_profile(original_alias)
    if profile is not None and not is_v41_product:
        _print_dflash_status(original_alias, profile)
        _print_ddtree_status(original_alias, profile)

    if cfg is None and not is_v41_product:
        print("  No pattern matched — runtime probe will run when the model loads.")
        print()
    if not getattr(args, "json", False):
        from rapid_mlx.first_run import offer_first_chat, start_here_hint

        if hint := start_here_hint():
            print(hint)
            offer_first_chat()
        else:
            _print_next_step(original_alias)


def _print_next_step(alias: str | None = None) -> None:
    """Append a copyable serve command only to terminal-facing output."""
    if not sys.stdout.isatty():
        return

    from rapid_mlx.recommendations import physical_ram_gb, recommendation_tier

    ram_gb = physical_ram_gb()
    selected = recommendation_tier(ram_gb, validate_catalog=False).picks[0].alias
    if alias and "/" not in alias:
        from rapid_mlx.model_aliases import resolve_profile
        from rapid_mlx.model_sizes import size_bytes
        from rapid_mlx.recommendations import (
            is_recommended_alias,
            recommendation_footprint_gb,
        )

        profile = resolve_profile(alias)
        if profile is not None and profile.modality == "text":
            footprint = recommendation_footprint_gb(alias)
            policy_fit = footprint is None or is_recommended_alias(alias, ram_gb)
            if footprint is None:
                size = size_bytes(profile.hf_path)
                footprint = size * 1.5 / (1024**3) if size is not None else None
            floor = profile.min_memory_gb or 0
            if (
                footprint is not None
                and policy_fit
                and ram_gb >= floor
                and footprint <= ram_gb
            ):
                selected = alias
    print(f"Next: rapid-mlx serve {selected}")


def _format_v41_product_info(model_name: str) -> str:
    """Render the truthful contract for the dedicated V4.1 product lane."""
    from .models.deepseek_v41_native.artifacts_1214 import (
        FLASH_1214_MIN_MEMORY_GB,
        is_flash_1214,
    )
    from .models.deepseek_v41_native.http_1214 import MAX_INPUT_TOKENS

    flash_1214 = is_flash_1214(model_name)
    input_limit = MAX_INPUT_TOKENS if flash_1214 else 8192
    floor = FLASH_1214_MIN_MEMORY_GB if flash_1214 else 224
    hardware = "Apple Silicon" if flash_1214 else "256 GB Apple Silicon"
    tools = (
        "tool calling supported; MCP not qualified" if flash_1214 else "not qualified"
    )
    inner = 60

    def _row(text: str) -> str:
        return f"│ {text:<{inner}} │"

    return "\n".join(
        [
            "┌" + "─" * (inner + 2) + "┐",
            _row(f"Model: {model_name}"),
            _row("─" * inner),
            _row(f"Status       : ⚠ experimental; {hardware}"),
            _row("Architecture : DeepSeek V4.1 MoE; native MLX runtime"),
            _row("Decode       : target-authoritative DSpark K4; greedy"),
            _row("Serving      : single-worker serial OpenAI chat"),
            _row(f"Limits       : {input_limit:,} input / 4,096 output tokens"),
            _row(f"Memory gate  : hard refusal below {floor} GiB unified memory"),
            _row(f"Tools / MCP  : {tools}"),
            "└" + "─" * (inner + 2) + "┘",
        ]
    )


def _print_dflash_status(alias: str, profile) -> None:
    """Render the DFlash status block for ``rapid-mlx info <alias>``.

    Shows qualification, target precision, declared pairing, and runtime
    identity so an explicit experiment cannot be mistaken for a recommendation.
    """
    from rapid_mlx.spec_decode.capability import assess_method, profile_looks_like_4bit
    from rapid_mlx.speculative.dflash.eligibility import (
        have_runtime,
    )

    inner = 60
    sep = "─" * inner

    def _row(text: str) -> str:
        return f"│ {text:<{inner}} │"

    def _yes(ok: bool, msg_ok: str, msg_no: str) -> str:
        return ("✓ " + msg_ok) if ok else ("✗ " + msg_no)

    quantized_target = profile_looks_like_4bit(profile)
    if not quantized_target:
        precision_status = "✓ 8-bit or higher"
    elif (
        profile.supports_dflash
        and profile.dflash_algorithm == "dflash2"
        and profile.dflash_target_revision
        and profile.dflash_draft_revision
    ):
        precision_status = "✓ 4-bit (exact pair qualified)"
    else:
        precision_status = "⚠ 4-bit (experimental pair)"

    rows = [
        (
            "Declared support",
            _yes(profile.supports_dflash, "yes (supports_dflash=true)", "no"),
        ),
        ("Not MoE", _yes(not profile.is_moe, "yes (dense)", "no (MoE)")),
        (
            "Target precision",
            precision_status,
        ),
        (
            "Drafter algorithm",
            profile.dflash_algorithm or "unknown (load-time detection only)",
        ),
        (
            "Drafter declared",
            _yes(
                bool(profile.dflash_draft_model),
                profile.dflash_draft_model or "yes",
                "no (dflash_draft_model unset)",
            ),
        ),
        (
            "mlx-vlm 0.5.0+",
            _yes(have_runtime(), "installed", "missing (reinstall rapid-mlx)"),
        ),
    ]

    shared = assess_method(profile, "dflash")
    capable = shared.recommendation != "incompatible"
    verified = shared.recommendation == "verified"
    runtime_available = have_runtime()
    eligible = verified and runtime_available
    if not capable:
        summary = "✗ incompatible"
    elif verified and runtime_available:
        summary = "✓ recommended / verified"
    elif verified:
        summary = "⚠ verified pair; runtime unavailable"
    elif not runtime_available:
        summary = "⚠ experimental; runtime unavailable"
    else:
        summary = "⚠ experimental (explicit drafter required)"

    top = "┌" + "─" * (inner + 2) + "┐"
    bot = "└" + "─" * (inner + 2) + "┘"

    body = [top, _row(f"DFlash eligibility: {summary}"), _row(sep)]
    for k, v in rows:
        body.append(_row(f"{k:<18}: {v}"))
    body.append(bot)
    print("\n".join(body))
    print()
    if eligible:
        print(
            f"  Start with: rapid-mlx serve {alias} "
            """--speculative-config '{"method":"dflash"}'"""
        )
        print()
    elif capable:
        drafter_hint = profile.dflash_draft_model or "<drafter>"
        print(
            f"  Experimental opt-in: rapid-mlx serve {alias} "
            "--speculative-config "
            f'\'{{"method":"dflash","model":"{drafter_hint}"}}\''
        )
        print("  Performance and output quality are not Rapid-MLX recommendations.")
        print()


def _print_ddtree_status(alias: str, profile) -> None:
    """Render DDTree status for ``rapid-mlx info <alias>``."""
    from rapid_mlx.spec_decode.capability import assess_method, profile_looks_like_4bit
    from rapid_mlx.speculative.ddtree.eligibility import have_runtime

    inner = 60
    sep = "─" * inner

    def _row(text: str) -> str:
        return f"│ {text:<{inner}} │"

    def _yes(ok: bool, msg_ok: str, msg_no: str) -> str:
        return ("✓ " + msg_ok) if ok else ("✗ " + msg_no)

    rows = [
        (
            "Declared support",
            _yes(profile.supports_ddtree, "yes (supports_ddtree=true)", "no"),
        ),
        ("Not MoE", _yes(not profile.is_moe, "yes (dense)", "no (MoE)")),
        (
            "Precision ≥8-bit",
            _yes(
                not profile_looks_like_4bit(profile),
                "yes",
                "no (4-bit/mxfp4/nvfp4)",
            ),
        ),
        (
            "Drafter declared",
            _yes(
                bool(profile.ddtree_draft_model),
                profile.ddtree_draft_model or "yes",
                "no (ddtree_draft_model unset)",
            ),
        ),
        (
            "Spec tokens",
            _yes(
                profile.ddtree_speculative_tokens is not None,
                str(profile.ddtree_speculative_tokens),
                "missing",
            ),
        ),
        (
            "Tree budget",
            _yes(
                profile.ddtree_tree_budget is not None,
                str(profile.ddtree_tree_budget),
                "missing",
            ),
        ),
        (
            "dtree-mlx runtime",
            _yes(
                have_runtime(),
                "installed",
                "missing/import-broken",
            ),
        ),
    ]

    shared = assess_method(profile, "ddtree")
    capable = shared.recommendation != "incompatible"
    verified = shared.recommendation == "verified"
    runtime_available = have_runtime()
    eligible = verified and runtime_available
    if not capable:
        summary = "✗ incompatible"
    elif verified and runtime_available:
        summary = "✓ recommended / verified"
    elif verified:
        summary = "⚠ verified pair; runtime unavailable"
    elif not runtime_available:
        summary = "⚠ experimental; runtime unavailable"
    else:
        summary = "⚠ experimental (explicit metadata required)"
    top = "┌" + "─" * (inner + 2) + "┐"
    bot = "└" + "─" * (inner + 2) + "┘"
    body = [top, _row(f"DDTree eligibility: {summary}"), _row(sep)]
    for k, v in rows:
        body.append(_row(f"{k:<18}: {v}"))
    body.append(bot)
    print("\n".join(body))
    print()
    if eligible:
        print(
            f"  Start with: rapid-mlx serve {alias} "
            """--speculative-config '{"method":"ddtree"}'"""
        )
        print()
    elif capable:
        print(
            f"  Experimental opt-in: rapid-mlx serve {alias} "
            "--speculative-config "
            '\'{"method":"ddtree","model":"<drafter>",'
            '"num_speculative_tokens":16,"tree_budget":24}\''
        )
        print("  Performance and output quality are not Rapid-MLX recommendations.")
        print()


def _agent_setup_retry_command(args, agent_name: str, base_url: str) -> str:
    parts = ["rapid-mlx", "agents", agent_name, "--setup", "--yes"]
    model = getattr(args, "_original_alias", None) or args.model
    if model:
        parts += ["--model", shlex.quote(model)]
    if getattr(args, "port", None) is not None:
        parts += ["--port", str(args.port)]
    elif base_url != "http://localhost:8000/v1":
        parts += ["--base-url", shlex.quote(base_url)]
    if args.agent_version:
        parts += ["--agent-version", shlex.quote(args.agent_version)]
    return " ".join(parts)


def _background_after_setup(requested_model, base_url, model_id) -> None:
    """Install the local background service only for a loopback setup URL."""
    from urllib.parse import urlparse

    from rapid_mlx.background_agent import after_setup

    try:
        parsed = urlparse(base_url or "")
        host, port = parsed.hostname, parsed.port
    except ValueError:
        return
    if host not in ("localhost", "127.0.0.1", "::1"):
        return
    final = model_id if model_id not in (None, "", "default") else None
    after_setup(requested_model or final, port or 8000, print)


def background_command(args) -> None:
    import json

    from rapid_mlx.background_agent import describe, status, stop

    if args.background_action == "status":
        info = status()
        if args.json:
            print(json.dumps(info))
        else:
            print("\n".join(describe(info)))
        return
    print(stop())


def agents_command(args):
    """List, configure, and test agent integrations."""
    from rapid_mlx.agents import get_profile, list_profiles
    from rapid_mlx.agents.adapter import get_setup_instructions, setup_agent_config

    agent_name = args.agent_name
    base_url = (
        args.base_url
        if args.base_url is not None
        else f"http://localhost:{getattr(args, 'port', None) or 8000}/v1"
    )
    # The CLI's shared alias resolver replaces --model with its HF repository
    # before dispatch. Agent configs and commands must use the server's public
    # alias when one was supplied, especially clients that validate model IDs.
    requested_model = getattr(args, "_original_alias", None) or getattr(
        args, "model", None
    )

    # No agent specified → list all profiles. `list`/`ls` are accepted as the
    # roster too: the help says this command lists agents, so users try them.
    if not agent_name or (agent_name in ("list", "ls") and not get_profile(agent_name)):
        profiles = list_profiles()
        # Size the name column to the widest alias so a name that meets or
        # exceeds the old hardcoded 15 (e.g. "deepseek-harness", 16 chars)
        # can't eat its own separator space and shift every later column
        # right on that one row. Floor at 15 so short rosters keep the
        # familiar layout.
        name_w = max(15, max((len(p.name) for p in profiles), default=15))
        print()
        print("  Supported AI Agents")
        print(
            f"  {'name':<{name_w}} {'client':<20} {'GitHub':>6}  "
            f"{'tools':<5}  recommended models"
        )
        # Grow the divider in step with the name column so it doesn't fall
        # short of the header once a long alias widens the table.
        print("  " + "─" * (78 + name_w - 15))
        for p in profiles:
            tools = "FC" if p.needs_function_calling else "—"
            stars = f"{p.stars // 1000}K" if p.stars and p.stars >= 1000 else ""
            if p.recommended_models:
                shown = p.recommended_models[:3]
                models = ", ".join(shown)
                if len(p.recommended_models) > 3:
                    models += f" +{len(p.recommended_models) - 3}"
            else:
                models = ""
            print(
                f"  {p.name:<{name_w}} {p.display_name:<20} "
                f"{stars:>6}  {tools:<5}  {models}"
            )
        print("  FC = function calling")
        print()
        # Frameworks (langchain, pydanticai, smolagents) are libraries
        # you build agents with, not agents themselves — count them
        # separately so "N agents" stays honest (#2082).
        framework_count = sum(1 for p in profiles if p.kind == "framework")
        agent_count = len(profiles) - framework_count
        agents_label = "agent" if agent_count == 1 else "agents"
        frameworks_label = "framework" if framework_count == 1 else "frameworks"
        if framework_count:
            print(
                f"  {agent_count} {agents_label} + "
                f"{framework_count} {frameworks_label} supported"
            )
        else:
            print(f"  {agent_count} {agents_label} supported")
        print(
            "  Usage: rapid-mlx launch <agent>         Start a private local coding agent"
        )
        print("         rapid-mlx agents <name>          Show manual setup guide")
        print("         rapid-mlx agents <name> --setup   Configure other integrations")
        print("         rapid-mlx agents <name> --test    Run integration tests")
        print()
        return

    # Get profile
    profile = get_profile(agent_name)
    if not profile:
        print(f"  Unknown agent: {agent_name}")
        print("  Run 'rapid-mlx agents' to see available agents.")
        sys.exit(1)  # pragma: no cover - CLI error path

    saved_endpoint = None
    if args.test and profile.name == "codex" and args.base_url is None:
        from rapid_mlx.agents.adapter import saved_codex_base_url

        saved_endpoint = saved_codex_base_url(profile, args.agent_version)
        if saved_endpoint is not None:
            base_url = saved_endpoint

    # Share Codex's API base across discovery, setup, and integration tests.
    try:
        base_url = profile.normalize_base_url(base_url)
    except ValueError as exc:
        print(f"  Invalid base URL: {exc}")
        sys.exit(1)

    # --test: run integration tests
    if args.test:
        from rapid_mlx.agents.adapter import _redact_endpoint

        display_url = _redact_endpoint(base_url)
        if saved_endpoint is not None:
            print(f"  Using saved Codex endpoint: {display_url}")
        from rapid_mlx.agents.testing import AgentTestRunner  # pragma: no cover

        model_id = requested_model or None
        runner = AgentTestRunner(
            profile,
            base_url=base_url,
            model_id=model_id,
            agent_version=args.agent_version,
        )
        if not runner._server_available():
            print(f"\n  Server not running at {display_url}")
            print("  Start it first: rapid-mlx serve <model>")
            sys.exit(1)

        report = runner.run()
        success = report.print_summary()
        sys.exit(0 if success else 1)  # pragma: no cover - CLI error path

    # --setup: auto-configure agent
    if args.setup:
        from rapid_mlx.agents.adapter import (
            _detect_running_model,
        )
        from rapid_mlx.agents.context_budget import agent_context_budget

        def setup_context_budget(model_id, *, offline=False):
            try:
                return agent_context_budget(
                    profile.name,
                    base_url,
                    model_id,
                    **({"offline": True} if offline else {}),
                )
            except ValueError as exc:
                print(f"\n  {profile.display_name} setup failed: {exc}")
                sys.exit(1)

        # Detect model + context window from running server.
        # Only query the server when the profile template uses
        # {context_length} — avoids a 2-second timeout regression
        # for profiles that don't need it.
        model_id = requested_model or "default"
        context_length = None
        cfg = profile.get_config_for_version(args.agent_version)
        needs_ctx = bool(cfg.template and "{context_length}" in cfg.template)
        # These profiles write their model window in the setup plan.
        if profile.name in {"claude-code", "continue"}:
            needs_ctx = True

        offline = False
        advertised = None
        from rapid_mlx.agents.setup import FIRST_CLASS_SETUP_AGENTS

        # Env-var-only profiles print instructions and never needed a server;
        # only profiles that write a file resolve and wait for one.
        wait_for_live_server = (
            (cfg.type != "env" or profile.name in FIRST_CLASS_SETUP_AGENTS)
            and not args.dry_run
            and not args.no_check
        )
        if not wait_for_live_server:
            # Previews, --no-check and env-only profiles still use the best
            # metadata a running server offers, without waiting for one.
            if model_id == "default":
                detected_model, _detected_ctx = _detect_running_model(base_url)
                if detected_model:
                    model_id = detected_model
            if needs_ctx:
                # Served memory-fitted window, else the offline memory fit.
                context_length = setup_context_budget(model_id)

        if wait_for_live_server:
            from rapid_mlx.agents.server_discovery import Endpoint, resolve_endpoint
            from rapid_mlx.agents.server_hint import (
                ServerNotRunningError,
            )
            from rapid_mlx.agents.setup import wait_for_server

            endpoint = None
            try:
                endpoint = (
                    resolve_endpoint(requested_model, agent=profile.name)
                    if args.base_url is None and getattr(args, "port", None) is None
                    else Endpoint(base_url)
                )
                base_url = profile.normalize_base_url(endpoint.base_url)
                advertised = wait_for_server(
                    base_url,
                    model_id,
                    agent=profile.name,
                    endpoint=endpoint,
                    timeout=getattr(args, "ready_timeout", 600),
                )
                base_url = profile.normalize_base_url(endpoint.base_url)
            except KeyboardInterrupt:
                print("\n  Setup cancelled; nothing was written.")
                sys.exit(130)
            except ServerNotRunningError:
                if (
                    not requested_model
                    and endpoint is not None
                    and (endpoint.skipped_auth or endpoint.skipped_non_chat)
                ):
                    # Discovery already printed the precise key/model recovery
                    # instruction. An inaccessible server is not an offline Mac.
                    from rapid_mlx.agents.telemetry import track_agent_configure_failed

                    track_agent_configure_failed(
                        "server_not_running", profile.name, "connection_refused"
                    )
                    print(
                        "  No Rapid-MLX server accessible for this agent; follow the instruction above."
                    )
                    sys.exit(1)
                # Configuration is useful before serve starts. Select exactly
                # the same memory-fit model as start, without downloading it.
                from rapid_mlx.run.cli import _select_model

                offline = True
                if endpoint is not None:
                    base_url = profile.normalize_base_url(endpoint.base_url)
                model_id = requested_model or _select_model(
                    explicit=None, profile=profile, no_download=False, quiet=True
                )
                if not model_id:
                    # Some profiles only list large models. Reuse the shared
                    # coding-agent recommendations for smaller Macs as well.
                    model_id = _select_model(
                        explicit=None,
                        profile=get_profile("claude-code"),
                        no_download=False,
                        quiet=True,
                    )
                if not model_id:
                    print("  No recommended model fits this Mac. Choose a model:")
                    print(
                        f"  {_agent_setup_retry_command(args, profile.name, base_url)} --model <model>"
                    )
                    sys.exit(1)
                if needs_ctx:
                    context_length = setup_context_budget(model_id, offline=True)
            except RuntimeError as exc:
                from rapid_mlx.agents.chat_models import NonChatModelError
                from rapid_mlx.agents.setup import ServerAuthenticationError

                if isinstance(exc, NonChatModelError):
                    print(f"\n  {profile.display_name} setup failed: {exc.message}")
                    print(f"  {exc.recovery_hint(agent_version=args.agent_version)}\n")
                    sys.exit(1)

                if endpoint is not None:
                    base_url = profile.normalize_base_url(endpoint.base_url)
                print(f"\n  {profile.display_name} setup failed: {exc}")
                retry = _agent_setup_retry_command(args, profile.name, base_url)
                if isinstance(exc, ServerAuthenticationError):
                    print(
                        "  Copy the API key from Rapid-MLX Desktop's "
                        "Agent > Connection details > API key."
                    )
                    api_key_env = "RAPID_MLX_API_KEY"
                    retry = f"{api_key_env}=<key> {retry}"
                print(f"  Retry: {retry}\n")
                sys.exit(1)
            if not offline:
                if model_id == "default":
                    model_id = advertised
                if needs_ctx:
                    context_length = setup_context_budget(model_id)

        # Cline, Claude Code, Continue, DSH, pi and Qwen Code have first-class setup
        # flows. They verify server readiness, preview an exact diff, require
        # consent, back up existing config, and write atomically. The generic
        # profile writer below honours --dry-run without a consent prompt.
        if profile.name in FIRST_CLASS_SETUP_AGENTS:
            from rapid_mlx.agents.setup import (
                apply_setup_plan,
                build_setup_plan,
                confirm_plan,
            )
            from rapid_mlx.agents.telemetry import track_agent_configured

            # DSH renders a reasoning-effort control from what we write, so
            # it needs the model's real capability, not a blanket claim.
            # Scoped to the one profile that consumes it — the other
            # first-class flows don't, and this is a second HTTP round trip.
            supports_reasoning = None
            if profile.name == "deepseek-harness" and not offline:
                from rapid_mlx.agents.adapter import (
                    fetch_reasoning_support,  # pragma: no cover
                )

                supports_reasoning = fetch_reasoning_support(base_url, model_id)

            from rapid_mlx.launch._common import ConfigMergeError

            try:
                plan = build_setup_plan(
                    profile.name,
                    base_url,
                    model_id,
                    context_length=context_length,
                    supports_reasoning=supports_reasoning,
                    emit_telemetry=not args.dry_run,
                    agent_version=args.agent_version,
                )
            except ConfigMergeError as exc:
                print(f"  {exc}")
                sys.exit(1)
            except (OSError, ValueError) as exc:
                print(f"\n  {profile.display_name} setup failed: {exc}")
                print(
                    f"  Retry: {_agent_setup_retry_command(args, profile.name, base_url)}\n"
                )
                sys.exit(1)

            print(f"\n  {profile.display_name} configuration: {plan.path}")
            if plan.changed:
                print(plan.diff())
            else:
                print("  Already configured; no file changes needed.")

            if args.dry_run:
                print("\n  Dry run only; nothing was written.\n")
                return
            if plan.changed and not args.yes and not confirm_plan(plan):
                print("\n  Setup cancelled; nothing was written.\n")
                return
            if plan.changed:
                try:
                    apply_setup_plan(plan)
                except (OSError, RuntimeError) as exc:
                    print(f"\n  {profile.display_name} setup failed: {exc}")
                    print(
                        f"  Retry: {_agent_setup_retry_command(args, profile.name, base_url)}\n"
                    )
                    sys.exit(1)
                print(f"\n  Configured {profile.display_name} at {plan.path}.")
            if offline:
                from rapid_mlx.agents.server_hint import not_running_lines

                print("\n".join(not_running_lines(profile, base_url, model_id)))
            elif not args.no_check:
                print(f"  Connection check passed (model: {advertised}).")
            if plan.changed:
                # A configured event means a config mutation completed and
                # verification passed, was skipped with --no-check, or was
                # deferred because no server was running yet.
                track_agent_configured(
                    plan.agent, **({"server_state": "not_running"} if offline else {})
                )
            if profile.name == "cline":
                from rapid_mlx.launch import cline

                for note in cline.post_setup_notes(
                    base_url,
                    model_id,
                    os.environ.get("RAPID_MLX_API_KEY"),
                ):
                    print(f"  {note}")
            _background_after_setup(requested_model, base_url, model_id)
            print()
            return

        # Both writers use the model and endpoint resolved above; an absent
        # local server defers verification rather than blocking configuration.
        summary = setup_agent_config(
            profile,
            base_url,
            model_id,
            agent_version=args.agent_version,
            context_length=context_length,
            dry_run=args.dry_run,
            **({"server_state": "not_running"} if offline else {}),
        )
        if summary.startswith("Cannot configure OpenCode:"):
            print(f"  {summary}")
            sys.exit(1)
        if summary.startswith("Cannot"):
            print(f"\n  {profile.display_name} setup failed.")
            print(f"  {summary}")
            print(
                f"  Retry: {_agent_setup_retry_command(args, profile.name, base_url)}"
            )
            print()
            sys.exit(1)
        if args.dry_run:
            print(f"\n  {summary}")
            print("\n  Dry run only; nothing was written.\n")
            return
        report = None
        if profile.name == "codex" and cfg.type == "toml" and cfg.path:
            from rapid_mlx.agents.adapter import codex_setup_report

            try:
                report = codex_setup_report(profile, args.agent_version)
            except (OSError, ValueError) as exc:
                print(
                    f"\n  Configuration was saved, but Codex config verification failed: {exc}\n"
                )
                print(
                    f"  Retry: {_agent_setup_retry_command(args, profile.name, base_url)}"
                )
                sys.exit(1)
        if summary.startswith("Already configured"):
            print(f"\n  {profile.display_name} is already configured.")
        else:
            print(f"\n  {profile.display_name} configured!")
        print(f"  {summary}")
        if report:
            print(f"  {report}")
            if args.no_check:
                print(
                    "  Connection check skipped (--no-check); no live model was verified."
                )
            elif not offline:
                print(f"  Connection check passed (advertised model: {advertised}).")
        if offline:
            from rapid_mlx.agents.server_hint import not_running_lines

            print("\n".join(not_running_lines(profile, base_url, model_id)))
        _background_after_setup(requested_model, base_url, model_id)
        print()
        return

    # Default: show setup instructions
    # Pass "default" to trigger auto-detection of running model + context
    model_id = args.model or "default"
    instructions = get_setup_instructions(
        profile,
        base_url,
        model_id,
        agent_version=args.agent_version,
    )
    print()
    print(instructions)
    print()  # pragma: no cover - CLI error path


def connect_command(args):
    """Show server connection info and wire up a tool (SSOT-backed).

    Renders from :mod:`rapid_mlx.connect` — the same source the serve
    lifespan banner uses — so ``ready``/``openai``/``anthropic`` and the
    machine form can never drift from what a running server prints.
    """
    from rapid_mlx.connect import (
        _parse_base_url,
        probe_server_alive,
        render_banner,
        resolve_endpoints,
    )

    # ``--base-url`` is the explicit way to pass the *live* server instance
    # context across process boundaries (#2348): the serve banner advertises
    # ``connect openai-python --base-url <url>`` pointing at the real server,
    # and a standalone ``connect`` derives host/port from it instead of falling
    # back to the localhost:8000 default. Parse the base URL first, then let an
    # explicit ``--host``/``--port`` override its respective coordinate only
    # when that flag is actually supplied (independent overrides, codex #2348).
    host = args.host
    port = args.port
    base_url = getattr(args, "base_url", None)
    if base_url is not None:
        try:
            base_host, base_port = _parse_base_url(base_url)
        except ValueError:
            print(f"  connect: invalid --base-url: {base_url}")
            sys.exit(1)
        if args.host is None:
            host = base_host
        if args.port is None:
            port = base_port

    from urllib.parse import urlsplit

    from rapid_mlx.connect import allows_api_key

    scheme = (urlsplit(base_url).scheme or "http") if base_url else "http"
    allow_insecure = getattr(args, "allow_insecure_api_key", False)
    eps = resolve_endpoints(
        host=host,
        port=port,
        model=args.model,
        scheme=scheme,
        allow_insecure_api_key=allow_insecure,
    )
    if os.environ.get("RAPID_MLX_API_KEY") and not allows_api_key(
        eps.host, eps.scheme, allow_insecure
    ):
        print(
            "  RAPID_MLX_API_KEY is withheld: remote HTTP sends credentials "
            "unencrypted. Use HTTPS or explicitly opt in with --allow-insecure-api-key.",
            file=sys.stderr,
        )

    # Per-target "how to connect" cheat sheet.
    if args.target:
        _connect_target(args, eps)
        return

    if args.json:
        print(eps.to_json())
        return

    # Don't announce "Ready:" for a server that isn't there (#1999): probe the
    # target first so a stopped server reads as "no server", not "warming up".
    running = eps.listen_fd is not None or probe_server_alive(
        eps.host, eps.port, scheme=eps.scheme
    )
    print(render_banner(eps, running=running), end="")


def _connect_target(args, eps):
    """Print the exact command / snippet for ``rapid-mlx connect <target>``.

    The ``claude-code`` / ``continue`` entries point at the first-class safe
    setup flow (`rapid-mlx agents <agent> --setup`) rather than re-implementing
    the config writer here — that keeps a single owner for each tool's config
    shape while ``connect`` stays the one place a user learns "how do I point
    this tool at the server?"
    """
    target = args.target

    if target in {"openai", "openai-python", "python"}:
        model = eps.model or "<detected-model>"
        print()
        print(f"  Python (OpenAI SDK)  →  {eps.openai_url}")
        print()
        from rapid_mlx.connect import allows_api_key, client_sdk_install_hint

        key_allowed = allows_api_key(
            eps.host, eps.scheme, getattr(args, "allow_insecure_api_key", False)
        )
        print("  Install the SDK in your project's Python environment:")
        print("     ", client_sdk_install_hint("openai"))
        print()
        if key_allowed:
            print(
                "  If authentication is enabled, set RAPID_MLX_API_KEY to the server key:"
            )
            print("      export RAPID_MLX_API_KEY='<server-api-key>'")
        else:
            print(
                "  This snippet omits your API key because remote HTTP is unencrypted. "
                "For authentication, rerun with an HTTPS URL or --allow-insecure-api-key."
            )
        print()
        print("      import os")
        print("      from openai import OpenAI")
        key_expr = (
            'os.environ.get("RAPID_MLX_API_KEY") or "sk-noop"'
            if key_allowed
            else '"sk-noop"'
        )
        print(f"      client = OpenAI(base_url={eps.openai_url!r}, api_key={key_expr})")
        print("      resp = client.chat.completions.create(")
        print(f"          model={model!r},")
        print('          messages=[{"role": "user", "content": "Hello!"}],')
        print("      )")
        print()
        return

    if target in {"claude", "claude-code"}:
        # The setup command is rendered by ``agents`` via ``--base-url``. All
        # agents CLIs uniformly accept the OpenAI-style ``/v1`` base URL (the
        # adapter strips ``/v1`` for Claude's profile), so we always hand it
        # the OpenAI endpoint — never the bare Anthropic base.
        _print_point_command(
            "Claude Code", "agents claude-code --setup", eps.openai_url
        )
        return
    if target in {"continue", "continue-dev"}:
        _print_point_command("Continue.dev", "agents continue --setup", eps.openai_url)
        return

    print(f"  Unknown connect target: {args.target}")
    print("  Supported: claude-code, continue, openai-python")
    sys.exit(1)


def _print_point_command(app: str, setup_verb: str, url: str) -> None:
    """Print the canonical setup command for a first-class agent target.

    ``setup_verb`` is like ``agents claude-code --setup`` and ``url`` is the
    endpoint that tool should target (OpenAI-style ``/v1`` base). We append
    ``--base-url`` so the suggested command carries the requested host/port —
    otherwise the agent would default to localhost:8000 and write a config
    that silently points at the wrong server.
    """
    print()
    print(f"  {app}  →  {url}")
    print()
    print(f"      rapid-mlx {setup_verb} \\")
    print(f"        --base-url {shlex.quote(url)}")
    print()
    print("  This writes your tool's config to point at the running server")
    print("  (previews a diff, requires consent, verifies the connection).")
    print()


def upgrade_command(args):
    """Detect install method and (optionally) run the right upgrade command."""
    from rapid_mlx import _version_check as vc
    from rapid_mlx._upgrade_runner import run_upgrade_command

    current = vc._installed_version() or "dev"
    print()
    print(f"  Current:  rapid-mlx {current}")

    info = vc.detect_install_method()
    release = vc.get_release_info(force_refresh=True, need_brew=info.method == "brew")
    if release is None:
        print("  Latest:   (could not reach GitHub — check your network)\n")
        sys.exit(1)
    latest = release.latest
    print(f"  Latest:   rapid-mlx {latest}")

    cur = vc._parse_version(current)
    lat = vc._parse_version(latest)
    if cur is not None and lat is not None and cur >= lat:
        print("\n  ✓ Already up to date.\n")
        return

    block = vc._upgrade_block(current, release, info)
    if block == "brew_lag":
        print(
            f"  rapid-mlx {latest} is released, but Homebrew has not published it yet (formula: {release.brew_stable})."
        )
        print("  Run `brew upgrade rapid-mlx` once it appears — usually within a day.")
        if getattr(args, "dry_run", False):
            return
        sys.exit(1)
    target = latest
    stable = vc._parse_version(release.brew_stable) if release.brew_stable else None
    if (
        info.method == "brew"
        and stable is not None
        and lat is not None
        and stable < lat
    ):
        target = release.brew_stable
        print(
            f"  Homebrew offers {target} now; {latest} will follow once the formula is updated."
        )
    print(
        f"  Install:  {vc.install_method_label(info)} ({info.binary_path or sys.executable})"
    )
    print(f"  Command:  {info.upgrade_command}")
    print()

    if block == "python":
        print(
            f"  rapid-mlx {latest} requires Python {release.requires_python}; this install runs Python {sys.version_info.major}.{sys.version_info.minor} ({sys.executable})."
        )
        print(
            f"  `{info.upgrade_command}` cannot install {latest} on this Python. To move to {latest}:"
        )
        for line in vc.python_upgrade_instructions(info, release.requires_python):
            print(f"  {line}")
        if getattr(args, "dry_run", False):
            return
        if info.method not in {"pip", "uv", "pipx"}:
            sys.exit(1)

    if info.method == "unknown":
        print(
            "  Could not auto-detect install method — run the command above manually.\n"
        )
        return

    if getattr(args, "dry_run", False):
        print("  (dry-run — not executed; rerun without --dry-run to apply.)\n")
        return

    if args.yes:
        confirmed = True
    else:
        # Default Y — the user already typed the upgrade command;
        # punishing the Enter key with a no-op skip is bad UX. EOF on
        # stdin is treated as Enter (proceed), mirroring the download
        # gate. Ctrl-C is the only "skip" path — it returns silently
        # without ``sys.exit`` because upgrade is a leaf operation, so
        # there's nothing downstream to abort; cf. the gate, which
        # exits 1 because it's gatekeeping a multi-GB download.
        try:
            answer = input("  Run now? [Y/n] ").strip().lower()
        except EOFError:
            answer = ""
        except KeyboardInterrupt:
            print()
            return
        confirmed = answer not in {"n", "no"}

    if not confirmed:
        print("  Skipped — run the command above when ready.\n")
        return

    def run_upgrade():
        """Run the selected command and probe the installed version on success."""
        try:
            # Use argv form so paths cannot be interpreted as shell syntax.
            returncode = run_upgrade_command(info.upgrade_argv)
        except FileNotFoundError as exc:
            missing = exc.filename or info.upgrade_argv[0]
            print(
                f"\n  Upgrade command not found: {missing}\n"
                f"  Reinstall {info.method} or run the command above manually.\n"
            )
            return 1, None
        except KeyboardInterrupt:
            print("\n  Interrupted.\n")
            sys.exit(130)
        print()
        if returncode:
            return returncode, None
        return 0, vc.installed_version_in_fresh_process(info)

    print()
    returncode, verified = run_upgrade()
    if block == "python":
        if returncode:
            print("  Upgrade command failed.")
            sys.exit(returncode)
        parsed_verified = vc._parse_version(verified) if verified else None
        if parsed_verified is None or cur is None:
            print(
                "  Could not confirm the installed version; run `rapid-mlx --version` to check."
            )
            sys.exit(1)
        if parsed_verified > cur:
            print(
                f"  ✓ rapid-mlx is now {verified}, the newest release this Python could install. "
                f"{latest} needs Python {release.requires_python}; follow the steps above to move to it."
            )
            sys.exit(0)
        print("  This Python already has the newest release it can run.")
        sys.exit(1)
    if returncode:
        sys.exit(returncode)
    if verified is None:
        print(
            "  Could not confirm the installed version; run `rapid-mlx --version` to check."
        )
        sys.exit(1)
    elif vc._version_satisfies_target(verified, target):
        print(f"  ✓ rapid-mlx is now {verified}.")
    else:
        print(
            f"  ✗ The upgrade command finished, but rapid-mlx is still {verified} (latest is {target})."
        )
        if info.method == "brew":
            print(
                f"  Homebrew may not offer {target} yet. Run `brew update && brew upgrade rapid-mlx`, or try again later."
            )
        else:
            print(
                "  Your package index or a version pin may be holding it back. Check the output above."
            )
            if release.requires_python and not vc._python_supports(
                release.requires_python
            ):
                for line in vc.python_upgrade_instructions(
                    info, release.requires_python
                ):
                    print(f"  {line}")
        sys.exit(1)
    sys.exit(0)


# The community Discord invite — the same one the README badge and
# rapidmlx.com already link to. One constant so the CLI, the docs and
# the desktop app cannot drift apart.
FEEDBACK_URL = "https://discord.gg/nZcXkUjY5R"

# Environment markers that mean "there is no browser on this machine, or
# opening one would land on the wrong screen": an SSH session and the
# usual CI runners. Deliberately a local tuple rather than an import from
# ``rapid_mlx.telemetry.state`` — ``feedback`` reads no telemetry state
# at all, and that independence is the point of the command.
_FEEDBACK_NO_BROWSER_ENV = (
    "SSH_CONNECTION",
    "SSH_CLIENT",
    "SSH_TTY",
    "CI",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "CIRCLECI",
    "TRAVIS",
    "BUILDKITE",
    "JENKINS_URL",
    "TEAMCITY_VERSION",
)


def _feedback_should_open_browser() -> bool:
    """True only for a human at a local terminal.

    A redirected stdout (``rapid-mlx feedback > url.txt``), an SSH
    session, or a CI runner gets the printed URL and nothing else —
    spawning a browser there is either impossible or lands on somebody
    else's screen.
    """
    import os

    if any(os.environ.get(name) for name in _FEEDBACK_NO_BROWSER_ENV):
        return False
    try:
        return bool(sys.stdout.isatty())
    except (AttributeError, ValueError, OSError):
        # A closed or exotic stdout — treat it as non-interactive.
        return False


def feedback_command(args) -> None:
    """Open the community Discord — the project's voice channel.

    Deliberately inert: it reads no telemetry state, attaches nothing,
    and sends nothing. It behaves identically whether telemetry is on,
    off, or has never been asked about. Telemetry can only ever say
    *what* people do; this is where they get to say *why*.
    """
    # ASCII only, deliberately: this text is printed before the URL, and a
    # terminal whose stdout encoding is ASCII (LC_ALL=C, a `python -X utf8=0`
    # pipe, some CI runners) raises UnicodeEncodeError on a single em dash --
    # which would exit 1 without ever showing the invite link, i.e. the one
    # thing the command exists to do. Same rule as the consent copy.
    print()
    print("  Tell us what you want from Rapid-MLX -- which models, which")
    print("  integrations, what broke. We read every message.")
    print()
    print(f"  {FEEDBACK_URL}")
    print()

    if getattr(args, "no_open", False) or not _feedback_should_open_browser():
        return

    # Best-effort convenience on top of the printed URL, never a
    # requirement: a machine with no browser, a broken ``BROWSER`` env
    # var, or a sandbox that blocks the launch must not turn asking for
    # the invite link into a non-zero exit.
    import webbrowser

    try:
        webbrowser.open(FEEDBACK_URL)
    except Exception:
        pass


def telemetry_command(args) -> None:
    """Inspect or change anonymous usage telemetry.

    ``reset`` emits no event by owner decision. It deletes the stored
    preference, which makes the next run a fresh install under the 0.15.0
    default-on policy.
    """
    import json
    import uuid

    import yaml

    from rapid_mlx import __version__ as rapid_mlx_version
    from rapid_mlx.telemetry import (
        build_gate,
        common_props,
        consent_runtime,
        envelope,
        get_or_create_client_id,
        record_consent,
        state,
    )
    from rapid_mlx.telemetry.posthog_sender import POSTHOG_BATCH_URL
    from rapid_mlx.telemetry.state import (
        client_id_path,
        consent_path,
    )

    action = getattr(args, "telemetry_action", None) or "status"
    cli_no = getattr(args, "no_telemetry", False)

    if action == "desktop-opened":
        from rapid_mlx.telemetry.desktop_opened import report

        report(args.trigger)
        return

    if action == "status":
        decision = consent_runtime.resolve()
        stamp = build_gate.official_build()
        reporting = decision.upload_now and not cli_no
        upload = stamp is not None and consent_runtime.upload_allowed() and not cli_no
        install_id = state.read_client_id()
        build = (
            f"official ({stamp.channel})"
            if stamp is not None
            else "unofficial build — never transmits"
        )
        reason = decision.reason
        if reason == "kill_switch":
            reason = f"{reason} ({state.consent_source(cli_no_telemetry=cli_no)})"
        print()
        print(f"  Reporting:  {'ON' if reporting else 'OFF'}")
        print(f"  Reason:     {reason}")
        print(f"  Upload:     {'allowed' if upload else 'blocked'}")
        print(f"  Build:      {build}")
        shown_install_id = f"{install_id[:4]}…" if install_id else "(not created)"
        print(f"  Install ID: {shown_install_id}")
        print(
            "  Sent to:    PostHog Cloud (US). No IP, no location, no per-person profile."
        )
        print(
            "  Turn off:   rapid-mlx telemetry off | RAPID_MLX_TELEMETRY=0 | "
            "DO_NOT_TRACK=1"
        )
        print(f"  Files:      {consent_path()}, {client_id_path()}")
        print("  Rotate ID:  rapid-mlx telemetry reset-id")
        print("  Details:    https://rapidmlx.com/docs/telemetry")
        print()
        return

    if action in ("on", "enable"):
        try:
            record_consent(True, rapid_mlx_version=rapid_mlx_version)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            print(
                f"rapid-mlx: could not save telemetry preference: {exc}",
                file=sys.stderr,
            )
            raise SystemExit(1) from None
        _track_telemetry_opted_in()
        # Generate the client_id eagerly so `preview` immediately after
        # has a real id to show.
        get_or_create_client_id()
        print()
        print("  Telemetry: ENABLED. Thanks for helping us prioritise.")
        print("  Turn off anytime with `rapid-mlx telemetry off`.")
        print("  Preview what we'd send: `rapid-mlx telemetry preview`.")
        print()
        return

    if action in ("off", "disable"):
        _track_telemetry_opted_out()
        try:
            record_consent(False, rapid_mlx_version=rapid_mlx_version)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            print(
                f"rapid-mlx: could not save telemetry preference: {exc}",
                file=sys.stderr,
            )
            raise SystemExit(1) from None
        print()
        print("  Telemetry: disabled. No data will be sent.")
        print("  Turn it on again with `rapid-mlx telemetry on`.")
        print()
        return

    if action == "preview":
        stamp = build_gate.official_build()
        upload = stamp is not None and consent_runtime.upload_allowed() and not cli_no
        cid = (
            get_or_create_client_id()
            if upload
            else (state.read_client_id() or str(uuid.uuid4()))
        )
        common = common_props.build_common_props(
            surface="cli",
            install_id=cid,
            session_id=state.session_id(),
            app_version=rapid_mlx_version,
            channel=stamp.channel if stamp is not None else "stable",
            nth_model_served=None,
            days_since_first_run_bucket=None,
        )
        sample = (
            envelope.build_batch_item("app_opened", {}, common)
            if common is not None
            else None
        )
        print()
        print(f"  POST {POSTHOG_BATCH_URL}")
        print("  Sample v2 app_opened batch item (nothing is sent by this command):")
        print(json.dumps(sample, indent=2, sort_keys=True))
        print()
        return

    if action == "reset-id":
        try:
            state.rotate_client_id()
        except OSError as exc:
            print(
                f"rapid-mlx: could not rotate telemetry identity: {exc}",
                file=sys.stderr,
            )
            raise SystemExit(1) from None
        print()
        print("  Telemetry client ID rotated. Consent is unchanged.")
        print()
        return

    if action == "reset":
        result = state.reset_state()
        print()
        if result.incomplete:
            labels = (
                ("consent file", result.consent_file),
                ("consent lock", result.consent_lock),
                ("client ID", result.client_id),
                ("BYOM suggestion ledger", result.byom_suggestion_ledger),
            )
            problems = [
                f"{label} ({'/'.join(item.error_types)})"
                for label, item in labels
                if item.existed and not item.succeeded
            ]
            marker_error_types = tuple(
                dict.fromkeys(
                    error_type
                    for item in result.activation_markers
                    if item.existed and not item.succeeded
                    for error_type in item.error_types
                )
            )
            if marker_error_types:
                problems.append(
                    f"activation marker(s) ({'/'.join(marker_error_types)})"
                )
            remained = ", ".join(problems)
            if remained:
                print(f"  Reset incomplete: {remained} remained.")
            if not result.activation_marker_scan.succeeded:
                errors = "/".join(result.activation_marker_scan.error_types)
                print(f"  Activation marker scan ({errors}) failed.")
            if result.client_id_rotation_errors:
                errors = "/".join(result.client_id_rotation_errors)
                print(f"  Client ID rotation ({errors}) failed.")
            print("  This command emits no telemetry event.")
            print()
            raise SystemExit(1)
        if not result.found_state:
            print("  Reset complete: no stored preference or client ID found.")
            print("  This command emits no telemetry event.")
            print()
            return
        print("  `reset` deletes your stored preference; client ID rotated.")
        print(
            "  The desktop clears its answer; the next run is treated as a new install."
        )
        print("  This command emits no telemetry event.")
        print()
        return

    # Unknown action — argparse choices=[] would have caught this earlier
    # in normal flow; defensive guard for future maintainers.
    print(f"  Unknown telemetry action: {action!r}")
    sys.exit(1)


def _parse_args_with_share_passthrough(
    parser: argparse.ArgumentParser, raw_argv: list[str]
) -> argparse.Namespace:
    """Parse ``raw_argv`` with the fully-registered top-level ``parser``,
    applying ``share``'s ``--`` end-of-options passthrough split.

    ``rapid-mlx share <model> -- <serve flags…>`` forwards everything after
    the literal ``--`` verbatim to the ``rapid-mlx serve`` that ``share``
    spawns (stored on ``args._passthrough``). Splitting on ``--`` up front is
    what keeps a value-taking serve flag such as
    ``--speculative-config '{"method":"mtp"}'`` from having its JSON value
    swallowed by share's required ``model`` positional — the passthrough
    tokens never reach share's parser, so option/value grouping is preserved
    exactly as typed. Every other subcommand (and ``share`` with no ``--``)
    keeps argparse's native behavior, including hard errors on unrecognized
    flags and native ``--`` end-of-options handling.

    Factored out of ``main`` so tests can drive the real parser + split with
    representative argv orderings (see tests/test_share_cli.py) — the crux
    being that ``share`` must not corrupt ``model`` or the passthrough list.
    """
    # A ``--`` is only the passthrough separator when it comes AFTER a
    # COMPLETE ``share <model>`` head. A ``--`` positioned BEFORE the model
    # (``share -- MODEL``) or before the subcommand (``-- share MODEL``) is
    # argparse's native end-of-options marker and must keep its native
    # meaning — splitting there would strip the required positional and break
    # those valid forms. So we only split when the tokens to the left of the
    # first ``--`` STRICTLY parse as ``share`` WITH a model.
    #
    # ``normal`` invocations (no ``--`` at all — the overwhelming majority)
    # skip this block entirely and hit the single ``parse_args`` below, so no
    # converter/action runs twice on the common path.
    if "--" in raw_argv:
        import contextlib
        import io

        sep = raw_argv.index("--")
        head_argv, passthrough_argv = raw_argv[:sep], raw_argv[sep + 1 :]
        # Cheap gate before the probe: the passthrough split only ever applies
        # to ``share``, so only probe when ``share`` is the SELECTED subcommand.
        # The selected subcommand is the first non-option token in the head —
        # the top-level parser's only pre-subcommand options (``--version`` /
        # ``-V`` / ``-h`` / ``--no-telemetry``) are all valueless, so no earlier
        # token can be an option *value* masquerading as the command. Checking
        # the command token structurally (rather than ``"share" in head_argv``)
        # excludes a positional value that merely equals "share" — e.g. a model
        # named "share" after another subcommand (``serve share …``) — so NO
        # non-share invocation is ever parsed twice (which would rerun argparse
        # type converters / custom actions). A ``--`` before the command
        # (``-- share MODEL``, empty head → ``cmd_token is None``) also skips the
        # probe and keeps argparse's native end-of-options meaning.
        cmd_token = next((t for t in head_argv if not t.startswith("-")), None)
        if cmd_token == "share":
            # Strict probe: does the head fully resolve to a ``share`` command
            # with a model? A STRICT ``parse_args`` (not ``parse_known_args``)
            # means an incomplete head (``share`` alone, i.e. ``share -- MODEL``)
            # or a typo'd share flag makes the probe exit with a NON-ZERO code —
            # in which case this ``--`` is NOT a passthrough separator and we
            # fall through to native parsing. stderr is muted so the probe's
            # would-be usage error never reaches the user (the fall-through
            # re-parses and either succeeds or emits the real error itself).
            #
            # A ZERO exit is different: the probe already ran a terminal argparse
            # *action* — ``--help`` / ``--version`` printed to stdout and called
            # ``parser.exit(0)``. Swallowing that would make the fall-through
            # parse print the SAME message a second time, so re-raise instead:
            # the text prints exactly once and the process exits cleanly.
            probed = None
            with contextlib.redirect_stderr(io.StringIO()):
                try:
                    probed = parser.parse_args(head_argv)
                except SystemExit as exc:
                    if exc.code not in (None, 0):
                        probed = None
                    else:
                        raise
            if (
                probed is not None
                and getattr(probed, "command", None) == "share"
                and getattr(probed, "model", None) is not None
            ):
                # Head is a complete share command; the tokens after ``--`` are
                # verbatim serve-flag passthrough. ``probed`` already holds
                # share's authoritative parsed args (model + share flags); the
                # denylist in share.cli then vets the passthrough.
                probed._passthrough = passthrough_argv
                probed._prefill_step_size_explicit = _argv_sets_prefill_step_size(
                    head_argv
                )
                return probed

    # Everything else — non-share commands, ``share`` with no passthrough
    # ``--``, and the ``share -- MODEL`` / ``-- share MODEL`` native forms —
    # keeps argparse's native behavior, including native ``--`` handling and
    # hard errors on unrecognized flags.
    args = parser.parse_args(raw_argv)
    args._passthrough = []
    args._prefill_step_size_explicit = _argv_sets_prefill_step_size(raw_argv)
    _apply_ssd_offload_flag(args)
    return args


def _apply_ssd_offload_flag(args) -> None:
    """Turn ``serve --ssd-offload`` into the loader switch before any check.

    The environment carries the choice into memory admission, the model
    loader, and spawned runner processes alike. Absent the flag, nothing
    changes: SSD mode is never chosen automatically.
    """
    if getattr(args, "ssd_offload", False):
        from .byom.preflight import SSD_OFFLOAD_ENV

        os.environ[SSD_OFFLOAD_ENV] = "1"


def _argv_sets_prefill_step_size(raw_argv: list[str]) -> bool:
    """Whether the argv actually parsed an explicit prefill chunk size."""

    return "--prefill-step-size" in raw_argv or any(
        value.startswith("--prefill-step-size=") for value in raw_argv
    )


def _start_v2_lifecycle(command: str | None) -> None:
    """Start v2 lifecycle telemetry after consent startup has completed."""
    try:
        if command is None or command in ("telemetry", "feedback"):
            return

        from rapid_mlx.telemetry import consent_runtime
        from rapid_mlx.telemetry import track as telemetry_v2
        from rapid_mlx.telemetry.consent_decision import ProcessRole

        role = consent_runtime.detect_role()
        if telemetry_v2.set_surface_for_role(role) or role is ProcessRole.SIDECAR:
            return

        telemetry_v2.start_lifecycle("server" if command == "serve" else "cli", command)
    except Exception:
        # Telemetry cannot alter the host command's exit code or output.
        return


def _help_or_version_flag(raw_argv: list[str]) -> str | None:
    """``help`` / ``version`` for the -h / -V flag action argparse ran first."""
    head = raw_argv[: raw_argv.index("--")] if "--" in raw_argv else raw_argv
    for token in head:
        if token in ("-h", "--help"):
            return "help"
        if token in ("-V", "--version"):
            return "version"
    return None


def _argv_disables_telemetry(raw_argv: list[str]) -> bool:
    """Whether argv opts out, including argparse's unique-prefix spellings
    (``--no-t``). Over-matching only ever suppresses telemetry."""
    return any(
        len(token) > len("--no-") and "--no-telemetry".startswith(token)
        for token in raw_argv
    )


def _start_quiet_lifecycle(command: str, *, no_telemetry: bool) -> None:
    """Lifecycle for entry points that must stay free of the disclosure.

    Bare ``rapid-mlx`` and the ``--help`` / ``--version`` flags never print
    the telemetry notice (that stays with the first real command, unchanged)
    nor consent diagnostics. They therefore report ``app_opened`` only when
    the notice was already delivered on an earlier run; until then they send
    nothing.
    """
    try:
        from rapid_mlx.telemetry import consent_runtime
        from rapid_mlx.telemetry.state import set_cli_kill_switch

        set_cli_kill_switch(no_telemetry)
        # An unreadable consent record logs a warning while resolving; keep
        # these output-clean paths byte-identical (the record then blocks
        # uploads anyway, and the next real command surfaces it).
        import logging
        import threading

        caller = threading.get_ident()

        def _quiet(record: logging.LogRecord) -> bool:
            # Drop only this thread's consent records, only for this call.
            return bool(record.thread != caller)

        consent_logger = consent_runtime.logger
        consent_logger.addFilter(_quiet)
        try:
            if consent_runtime.resolve().deliver_notice:
                return
            consent_runtime.startup()
        finally:
            consent_logger.removeFilter(_quiet)
        _start_v2_lifecycle(command)
    except Exception:
        return


def _print_unhandled_start_failure(exc: BaseException) -> None:
    """Give an otherwise unhandled startup traceback a recovery step."""
    from rapid_mlx.telemetry.server_start import exit_reason_for, startup_in_progress

    if not startup_in_progress():
        return
    if isinstance(exc, Exception):
        print(f"\n  Error: Server startup failed: {exc}", file=sys.stderr)
        print(
            "  Next step: run `rapid-mlx doctor` to check this installation. "
            "If it passes, report this failure with the traceback below.",
            file=sys.stderr,
        )
    elif (
        isinstance(exc, SystemExit)
        and exc.code not in (None, 0)
        and exc.__cause__ is None
        and exit_reason_for(exc) == "exception"
    ):
        from rapid_mlx.local_serve_diagnostics import startup_lines_shown

        if startup_lines_shown():
            # The cause and its next step are already on screen.
            return
        print(
            f"\n  Error: Server startup exited before listening (exit {exc.code}).",
            file=sys.stderr,
        )
        print(
            "  Next step: run `rapid-mlx doctor` to check this installation. "
            "If it passes, report the startup output.",
            file=sys.stderr,
        )


def _capture_start_failures(func: Callable):
    """Lazy exception guard so importing the CLI needs no telemetry deps."""

    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except BaseException as exc:
            from rapid_mlx.control.protocol import report_startup_failure

            report_startup_failure(type(exc).__name__)
            try:
                from rapid_mlx.telemetry.server_start import fail_current

                _print_unhandled_start_failure(exc)
                fail_current(exc)
            except BaseException:
                pass
            raise

    return wrapped


def _dispatch_serve_control(args):
    """Decide before runtime setup; fallback continues in this same process."""
    try:
        from rapid_mlx.control import PARENT_ENV, RUNNER_ENV
        from rapid_mlx.control.modes import supervised_mode

        mode = supervised_mode(args)
        if mode is not None:
            from rapid_mlx.control.supervisor import supervise
            from rapid_mlx.server_exposure import normalize_bind_host

            # The runner owns explicit-port validation after its telemetry
            # lifecycle begins. The parent only selects automatic ports once
            # so restarts keep the same listener address.
            port = args.port
            if port is None or getattr(args, "listen_fd", None) is not None:
                port = _resolve_serve_port(
                    normalize_bind_host(args.host),
                    args.port,
                    model=args.model or "retrieval",
                    port_explicit=port_explicit_for(args),
                    listen_fd=getattr(args, "listen_fd", None),
                )
    except Exception as exc:
        from rapid_mlx.local_models import serve_startup_note

        serve_startup_note(
            args,
            f"Control plane setup failed ({type(exc).__name__}); "
            "serving in single process.",
        )
        return
    if mode is not None:
        import subprocess

        # Preserve interpreter flags such as -u, -X, -W for the runner,
        # the same way multiprocessing does for its children.
        interpreter_flags = subprocess._args_from_interpreter_flags()
        code = supervise(
            [
                sys.executable,
                *interpreter_flags,
                # ``-m rapid_mlx`` imports rapid_mlx.cli and calls the console
                # entry point; running cli itself as __main__ would create a
                # second module and bypass its startup instrumentation. Process
                # discovery (``rapid-mlx ps``) recognises this form.
                "-m",
                "rapid_mlx",
                *sys.argv[1:],
            ],
            port=port,
            mode=mode,
            listen_fd=getattr(args, "listen_fd", None),
        )
        if code is not None:
            raise SystemExit(code)
        return
    if (
        RUNNER_ENV not in os.environ
        and "RAPID_MLX_WATCHDOG_PPID" not in os.environ
        and getattr(args, "watchdog_ppid", None) is None
        and os.environ.get("RAPID_MLX_SINGLE_PROCESS") != "1"
    ):
        # Continue directly into the exact legacy path, preserving argv,
        # environment, watchdog ownership and inherited descriptors.
        from rapid_mlx.local_models import serve_startup_note

        serve_startup_note(args, "Control functionality is unavailable in this mode.")
    elif os.environ.get(RUNNER_ENV) == "1":
        from rapid_mlx._parent_watchdog import install_parent_watchdog
        from rapid_mlx.control.process_tree import (
            start_orphan_tracking,
            supervised_on_orphan,
        )
        from rapid_mlx.control.protocol import install_startup_report

        raw_parent = os.environ.get(PARENT_ENV)
        if raw_parent is not None:
            start_orphan_tracking()
            install_parent_watchdog(
                int(raw_parent), interval=0.5, on_orphan=supervised_on_orphan
            )
        install_startup_report()


@_capture_start_failures
def main(*, _supervise=False):
    """Dispatch in process; only the console entry point owns supervision."""
    from ._hf_logging import (
        quiet_hf_progress_bars_off_terminal,
        quiet_transport_loggers,
        silence_hf_unauthenticated_warning,
    )

    silence_hf_unauthenticated_warning()
    quiet_hf_progress_bars_off_terminal()
    quiet_transport_loggers("INFO")
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure) and not sys.stdout.isatty():
        try:
            reconfigure(line_buffering=True)
        except (ValueError, OSError, AttributeError):
            pass
    parser = build_parser()
    _version = _resolve_cli_version()
    # The subcommand help printer below needs the subparsers action;
    # recover it from the parser rather than keeping it as a shared
    # local across the build/parse split.
    subparsers = next(
        a for a in parser._actions if isinstance(a, argparse._SubParsersAction)
    )

    # Shell tab completion via argcomplete. Must fire before parse_args:
    # when the shell completion handler invokes us with the
    # ``_ARGCOMPLETE`` env var set, this function short-circuits before
    # any heavy import paths or model resolution runs, so the user gets
    # snappy ``rapid-mlx chat gemma-4-<TAB>`` even on a cold shell.
    #
    # ``_action_conflicts`` and ``_seen_non_default_actions`` are
    # populated by argcomplete inside ``IntrospectiveArgumentParser._
    # parse_known_args`` — but option completion (``finders.py:_
    # action_allowed``) reads them before parsing has run on a
    # subparser, raising ``AttributeError`` on the first Tab. We
    # pre-walk the parser tree and seed empty containers so completion
    # works at the very first keystroke. Issue tracked upstream at
    # kislyuk/argcomplete (no mutex groups → conflict set is just
    # empty; this is the documented null-init).
    def _preinit_argcomplete_state(p: argparse.ArgumentParser) -> None:
        if not hasattr(p, "_action_conflicts"):
            p._action_conflicts = {}  # type: ignore[attr-defined]
        if not hasattr(p, "_seen_non_default_actions"):
            p._seen_non_default_actions = set()  # type: ignore[attr-defined]
        if not hasattr(p, "active_actions"):
            p.active_actions = []  # type: ignore[attr-defined]
        for action in p._actions:
            if isinstance(action, argparse._SubParsersAction):
                for sub in action.choices.values():
                    if isinstance(sub, argparse.ArgumentParser):
                        _preinit_argcomplete_state(sub)

    _preinit_argcomplete_state(parser)
    try:
        import argcomplete
    except ModuleNotFoundError as exc:
        # Best-effort: tab completion silently no-ops if argcomplete is
        # missing. Listed as a required dep in ``pyproject.toml`` so
        # this path only fires in minimal test envs or stripped images.
        # Narrow the swallow to the top-level argcomplete package — if a
        # transitive import inside argcomplete is missing we want that
        # to surface, not get mistaken for "argcomplete not installed".
        if exc.name != "argcomplete":
            raise
    else:
        argcomplete.autocomplete(parser)

    # Systematic serve-flag passthrough for ``share`` via the standard ``--``
    # end-of-options separator — see ``_parse_args_with_share_passthrough``.
    try:
        args = _parse_args_with_share_passthrough(parser, sys.argv[1:])
    except SystemExit as exc:
        if exc.code == 2:
            # argparse usage errors exit 2; bind the reason here, at the
            # parsing boundary, rather than inferring it from the exit code.
            from rapid_mlx.telemetry.server_start import set_exit_reason

            set_exit_reason("usage_error", exc=exc)
        # ``-h`` / ``--help`` / ``-V`` / ``--version`` exit 0 inside argparse.
        flag = _help_or_version_flag(sys.argv[1:]) if exc.code in (0, None) else None
        if flag is not None:
            _start_quiet_lifecycle(
                flag, no_telemetry=_argv_disables_telemetry(sys.argv[1:])
            )
            if flag == "help" and not any(
                token in subparsers.choices for token in sys.argv[1:]
            ):
                from rapid_mlx.first_run import start_here_hint

                if hint := start_here_hint():
                    print()
                    print(hint)
                else:
                    _print_next_step()
        raise
    if args.command == "jobs":
        from rapid_mlx.control.protocol import jobs_command

        raise SystemExit(jobs_command(args))
    if args.command == "log":
        from rapid_mlx.control.protocol import log_command

        raise SystemExit(log_command(args))
    if args.command == "status":
        from rapid_mlx.control.protocol import status_command

        raise SystemExit(status_command(args))
    if args.command == "serve":
        if getattr(args, "enable_local_search", False):
            _validate_local_search_exposure_or_exit(args)
        if _supervise:
            _dispatch_serve_control(args)
    if args.command == "top":
        from rapid_mlx.top import top_command

        top_command(args)
        return
    if args.command == "pull":
        if getattr(args, "json", False) and not getattr(args, "check", False):
            parser.error("pull --json requires --check")
        if getattr(args, "check", False) and any(
            getattr(args, flag, False)
            for flag in ("no_preflight", "request", "bits", "format", "with_ref2va")
        ):
            parser.error(
                "pull --check cannot be combined with download selectors, --request or --no-preflight"
            )
    if getattr(args, "model", None):
        from rapid_mlx.model_reference import reference_form

        args._ref_form = reference_form(args.model)
    # Normalize browser links before model telemetry, local-path validation,
    # and shared alias resolution. Never retain the raw URL as an alias.
    if (
        getattr(args, "model", None)
        and not (args.command == "pull" and getattr(args, "check", False))
        and args.command not in ("doctor", "service", "system-one", "finetune", "lora")
    ):
        from rapid_mlx.model_reference import normalize_model_reference

        try:
            args.model = normalize_model_reference(
                args.model, notice=lambda line: print(f"  {line}", file=sys.stderr)
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            raise SystemExit(2) from None

    quiet_transport_loggers(
        _resolve_serve_log_level(getattr(args, "log_level", None))
        if hasattr(args, "log_level")
        else "INFO"
    )
    from rapid_mlx import model_downloads

    model_downloads.configure(getattr(args, "disable_model_downloads", False))
    if getattr(args, "disable_version_check", False):
        # The environment carries the opt-out to every server this command starts.
        os.environ["RAPID_MLX_DISABLE_VERSION_CHECK"] = "1"
    if getattr(args, "json", False):
        from rapid_mlx import log_file

        _log_target, _log_source = log_file.resolve(getattr(args, "log_file", None))
        if _log_target == log_file.STDOUT:
            print(
                f"error: {_log_source}=- sends log output to stdout, which "
                "--json reserves for its JSON output. Use a file path or "
                "/dev/stderr instead.",
                file=sys.stderr,
            )
            sys.exit(2)
    # A missing required positional normally makes argparse print the entire
    # serve help (dozens of expert flags) before its one actionable error.
    # Keep the positional optional at parse time so this first-run mistake gets
    # a short recovery path. Explicit ``serve --help`` still exits from
    # argparse above and retains the complete reference.
    if (
        getattr(args, "command", None) == "serve"
        and not args.model
        and not getattr(args, "cua_only", False)
        and not getattr(args, "embedding_model", None)
        and not getattr(args, "rerank_model", None)
    ):
        from rapid_mlx.local_models import (
            select_default_local_model,
            serve_startup_note,
        )

        chosen = select_default_local_model()
        if chosen is not None:
            args.model = chosen.model
            args._serve_default_selected = True
            serve_startup_note(
                args,
                f"  No model specified — starting {chosen.model} "
                "(already on this Mac).",
            )
            if not chosen.cataloged:
                serve_startup_note(
                    args,
                    f"  Note: {chosen.repo} is not in the Rapid-MLX catalog, "
                    "so it has not been catalog-tested here.",
                )
            serve_startup_note(args, "  Override: rapid-mlx serve <model>")
        else:
            print("rapid-mlx serve: a model is required.", file=sys.stderr)
            print("  Pick one for this Mac:  rapid-mlx recipe", file=sys.stderr)
            print(
                "  Or start a small one:   rapid-mlx serve qwen3.5-4b-4bit",
                file=sys.stderr,
            )
            _serve_usage_exit()

    # ``bench --submit`` is a removed invocation. Reject it at the parse
    # boundary so global model resolution and the auto-pull gate cannot do
    # work (including Hub metadata requests) before the usage error. Keep the
    # same guard in ``bench_command`` for direct/programmatic callers.
    if getattr(args, "command", None) == "bench" and getattr(args, "submit", False):
        _refuse_bench_submit(args)

    if getattr(args, "command", None) in ("chat", "run"):
        args._model_was_explicit = getattr(args, "model", None) is not None
        args._telemetry_auto_selected = not args._model_was_explicit
    elif getattr(args, "command", None) == "serve":
        # Auto-selection is telemetry context, separate from the established
        # internal-spawn marker whose only valid value remains ``"1"``.
        args._telemetry_auto_selected = os.environ.pop(
            "RAPID_MLX_AUTO_SELECTED", ""
        ) == "1" or getattr(args, "_serve_default_selected", False)

    # Cheetah launch banner. Interactive only — stdout must be a real
    # terminal, not a pipe/redirect, and none of the machine-facing opt-outs
    # may be set. Rationale per cue:
    #   - stdout.isatty(): the banner is decorative; a script parsing
    #     ``rapid-mlx`` output (e.g. ``rapid-mlx models | jq`` / a NIX
    #     wrapper) must see bytes it can depend on. Non-TTY stays byte-clean.
    #   - --json: ``models/recipe/connect --json`` emit machine-readable
    #     payloads on stdout; a banner in front would corrupt them.
    #   - --no-banner / RAPID_MLX_NO_BANNER: explicit user opt-out.
    #   - NO_COLOR: the art's ROSETTE spots and TEAR marks are painted with
    #     ANSI; under NO_COLOR we keep the (already monochrome) glyphs but
    #     drop all escapes — suppressing them entirely would be wrong, since
    #     the mono cheetah is still legible and tasteful.
    # ``--help`` / ``--version`` (``-V``) are handled by argparse during
    # parse and exit before this point, so they stay byte-clean; the
    # equivalent ``help`` / ``version`` SUBCOMMANDS do reach here, and
    # ``should_show_banner`` suppresses them by name (see
    # ``_BYTE_CLEAN_SUBCOMMANDS``) so a ``rapid-mlx version`` contract stays
    # greppable. Only the bare launcher and machine-facing-clean interactive
    # subcommands show the banner.
    try:
        from rapid_mlx._banner import render_banner, should_show_banner

        _no_banner = getattr(args, "no_banner", False) or env_truthy(
            "RAPID_MLX_NO_BANNER"
        )
        if should_show_banner(
            command=getattr(args, "command", None),
            json_output=getattr(args, "json", False),
            no_banner=_no_banner,
            stdout_isatty=sys.stdout.isatty(),
            stdin_isatty=sys.stdin.isatty(),
        ):
            # The launch handoff crosses terminal applications. Keep its logo
            # free of ANSI redraw sequences so the next app cannot expose
            # partial color frames above the banner.
            color = "NO_COLOR" not in os.environ and args.command != "launch"
            truecolor = os.environ.get("COLORTERM", "").lower() in {
                "truecolor",
                "24bit",
            }
            print(render_banner(_version, color=color, truecolor=truecolor))
            print()
    except Exception:
        # The banner is decorative; never let a rendering hiccup block the
        # user's actual command.
        pass

    # Resolve the v2 default-on decision and deliver any required disclosure
    # before heavy subcommand work or the first lifecycle event.
    if getattr(args, "command", None) is not None:
        from rapid_mlx.telemetry import consent_runtime
        from rapid_mlx.telemetry.state import set_cli_kill_switch

        # ``--no-telemetry`` is a per-run override; thread it into the
        # process-level kill switch so every emit site sees it without
        # having to plumb the flag through every signature.
        set_cli_kill_switch(getattr(args, "no_telemetry", False))

        consent_runtime.startup(long_lived=getattr(args, "command", None) == "serve")
        _start_v2_lifecycle(getattr(args, "command", None))
        if getattr(args, "command", None) == "serve":
            from rapid_mlx.telemetry.server_start import attempted, load_policy

            selected_model = getattr(args, "model", None)
            policy = load_policy(
                selected_model,
                lazy_load=bool(getattr(args, "lazy_load", False)),
            )
            attempted(selected_model, load_policy=policy)
    else:
        # Bare ``rapid-mlx``: report the launch without ever printing the
        # disclosure from here (see ``_start_quiet_lifecycle``).
        _start_quiet_lifecycle(
            "bare", no_telemetry=bool(getattr(args, "no_telemetry", False))
        )

    if args.command in ("finetune", "lora"):
        from rapid_mlx.finetune import finetune_command

        raise SystemExit(finetune_command(args))

    if args.command == "pull" and getattr(args, "check", False):
        from rapid_mlx.byom.reference_check import check_command

        check_command(args)
        return

    # First-run auto-select: ``chat`` / ``run`` invoked with no model arg.
    # Select a complete, policy-ranked chat model before normal resolution.
    if (
        getattr(args, "command", None) in ("chat", "run")
        and getattr(args, "model", None) is None
    ):
        from rapid_mlx.first_run import (
            FIRST_RUN_MODEL,
            FIRST_RUN_MODEL_SIZE,
            select_chat_default,
        )

        _cmd = getattr(args, "command", "chat")
        if args.base_url or args.port is not None:
            # Attaching retains the historical starter identity without discovery.
            _sel_alias, _starter_cached = FIRST_RUN_MODEL, False
        else:
            _sel_alias, _starter_cached = select_chat_default()
        args.model = _sel_alias
        if sys.stdin.isatty() and not (args.base_url or args.port is not None):
            if _starter_cached:
                _where = (
                    "already downloaded"
                    if _sel_alias == FIRST_RUN_MODEL
                    else "already on this Mac"
                )
                print(f"  No model specified — using {_sel_alias} ({_where}).")
                from rapid_mlx.model_aliases import list_profiles

                if _sel_alias not in list_profiles():
                    print(
                        f"  Note: {_sel_alias} is not in the Rapid-MLX catalog, "
                        "so it has not been catalog-tested here."
                    )
            else:
                print(
                    f"  No model specified — using {_sel_alias} "
                    f"({FIRST_RUN_MODEL_SIZE}, one-time download)."
                )
            print(f"  Browse: rapid-mlx models · Override: rapid-mlx {_cmd} <model>")
            print()
        # Local selection uses the ordinary resolution and download gates.
        # Discovery is a fail-silent hint, so it must not bypass the gate's
        # authoritative is_repo_cached check or confirmation thresholds.
        # Complete cached choices normally pass without downloading; the
        # cold-cache starter (~1.6 GB) remains below the 10 GiB confirmation
        # threshold. A cache that changes after discovery is rechecked by the
        # existing gate, just as for an explicitly named model.
        # Non-interactive sessions keep the notice TTY-only and retain the
        # existing download and exit behavior.

    # An explicit image precision selects a concrete curated alias BEFORE the
    # ordinary alias/download gates run. That ordering makes the 15.98 GB bf16
    # download visible to the existing confirmation and disk-space checks; a
    # late engine-only switch would silently gate the 4.6 GB q4 source and then
    # download a much larger checkpoint on first generation.
    _image_weight_precision = getattr(args, "image_weight_precision", None)
    if _image_weight_precision is not None:
        from rapid_mlx.image.precision import resolve_image_weight_precision

        try:
            args.model = resolve_image_weight_precision(
                getattr(args, "model", ""), _image_weight_precision
            )
        except ValueError as exc:
            print(f"\n  Error: {exc}", file=sys.stderr)
            raise SystemExit(2) from None

    from .audio.registry import resolve_local_audio_folder

    _local_audio = (
        resolve_local_audio_folder(getattr(args, "model", None))
        if getattr(args, "command", None) == "serve"
        else None
    )

    # Resolve model aliases before dispatch.
    #
    # The doctor subcommand is exempt for historical reasons (and as a
    # belt-and-suspenders guard now that doctor doesn't take ``--model``):
    # an env-health probe should never trigger an alias→path lookup.
    # ``service`` is exempt for the same class of reason: it embeds the
    # model string verbatim into the plist and runs its own (dry-run safe,
    # unit-testable) validation — it must not hard-fail here on an unknown
    # alias nor swallow the user's spelling under a resolved HF path.
    # ``system-one`` also owns its model namespace: names such as
    # ``clm-latest`` identify a converted decision head, not a generative
    # Hugging Face model or Rapid-MLX alias.
    if (
        hasattr(args, "model")
        and args.model
        and _local_audio is None
        and getattr(args, "command", None) not in ("doctor", "service", "system-one")
    ):
        from rapid_mlx.local_model_path import (
            local_model_failure_message,
            local_serve_preflight_lines,
            raise_if_missing_local_model,
            resolved_model_ref,
            validate_local_model_for_serve,
        )
        from rapid_mlx.model_aliases import (
            RetiredModelAliasError,
            resolve_hub_model,
            resolve_model,
        )
        from rapid_mlx.model_load_errors import InvalidModelConfig
        from rapid_mlx.user_aliases import UserAliasError

        args.model = _alias_in_canonical_case(args.model)

        resolved = args.model
        validating_local_model = False
        try:
            supplied_model = args.model
            if getattr(args, "command", None) == "serve":
                args.model = resolved_model_ref(args.model)
                resolved = args.model
            raise_if_missing_local_model(args.model)
            if getattr(args, "command", None) in _HF_CACHE_COMMANDS:
                resolved = resolve_hub_model(args.model)
            else:
                resolved = resolve_model(args.model)
            if getattr(args, "command", None) == "serve":
                validating_local_model = True
                validate_local_model_for_serve(resolved)
        except (OSError, InvalidModelConfig) as exc:
            if not validating_local_model and not isinstance(
                exc, (FileNotFoundError, NotADirectoryError, PermissionError)
            ):
                print(f"\n  Error: Model resolution failed: {exc}", file=sys.stderr)
                raise SystemExit(1) from exc
            if getattr(args, "command", None) == "serve":
                from rapid_mlx.telemetry.model_events import emit_model_serve_failed

                emit_model_serve_failed(
                    exc, alias_or_path=resolved, failure_stage="resolve"
                )
            if getattr(args, "command", None) == "serve":
                from rapid_mlx import log_file

                try:
                    target, source = log_file.resolve_validated(
                        getattr(args, "log_file", None)
                    )
                    if target is not None and source is not None:
                        log_file.apply(target, source)
                except log_file.LogFileError as log_exc:
                    print(f"error: {log_exc}", file=sys.stderr)
                    _serve_usage_exit(cause=log_exc)
                from rapid_mlx.local_models import flush_serve_startup_notes

                flush_serve_startup_notes(args)
                if _print_tag_suffix_help(supplied_model, file=sys.stderr):
                    raise SystemExit(1) from exc
                if isinstance(exc, InvalidModelConfig):
                    from rapid_mlx.local_serve_diagnostics import startup_error_lines

                    manifest_name = next(
                        (
                            name
                            for name in (
                                "model_index.json",
                                "split_model.json",
                                "params.json",
                            )
                            if f"Invalid model manifest: {name}" in str(exc)
                        ),
                        None,
                    )
                    if manifest_name is not None:
                        cause, step = (
                            f"Local {manifest_name} is invalid.",
                            f"Restore {manifest_name} from the complete checkpoint, then retry `rapid-mlx serve {shlex.quote(resolved)}`.",
                        )
                    else:
                        cause, step = startup_error_lines(exc, resolved) or (
                            "Local config.json is invalid.",
                            "Correct config.json, then retry `rapid-mlx serve /path/to/model`.",
                        )
                else:
                    cause, step = local_serve_preflight_lines(
                        resolved, exc, track_repeat=True
                    )
                if step:
                    print(f"\n  Cause: {cause}\n  Next step: {step}", file=sys.stderr)
                else:
                    print(f"\n  Cause: {cause}", file=sys.stderr)
            elif not _print_tag_suffix_help(supplied_model, file=sys.stderr):
                message = local_model_failure_message(
                    supplied_model, exc, include_supplied_path=True
                )
                print(f"\n  Error: {message}", file=sys.stderr)
            raise SystemExit(1) from exc
        except (RetiredModelAliasError, UserAliasError) as exc:
            print(f"\n  Error: {exc}", file=sys.stderr)
            from huggingface_hub.errors import HFValidationError

            _serve_usage_exit(1, cause=HFValidationError("Invalid model alias"))
        if resolved != args.model:
            from rapid_mlx.model_aliases import local_dir_shadows_alias

            if local_dir_shadows_alias(args.model):
                print(
                    f"  Note: ./{args.model} is not a model folder; using the "
                    f"catalog alias (pass ./{args.model} to force the local path)."
                )
            # ``chat --base-url``/``--port`` without a model talks to whatever
            # the running server serves; naming the starter alias here would
            # announce a model that this session never uses.
            attaches_with_default_model = getattr(
                args, "_model_was_explicit", True
            ) is False and bool(
                getattr(args, "base_url", None)
                or getattr(args, "port", None) is not None
            )
            if not attaches_with_default_model:
                print(f"  Alias: {args.model} → {resolved}")
            args._original_alias = args.model
            args.model = resolved
        elif "/" not in args.model and not os.path.exists(args.model):
            # R8-M5 (Bo 0.8.9 dogfood): short audio aliases (``kokoro``,
            # ``whisper``, ``parakeet``, ``chatterbox``, ``vibevoice``,
            # ``voxcpm``) and their full-form siblings (``kokoro-82m-
            # 8bit``) are NOT in ``aliases.json`` — the resolver returns
            # them unchanged, then this fail-fast branch trips with
            # "is not a known alias or HuggingFace path" BEFORE
            # ``serve_command`` can run the audio boot guard. On a
            # fresh ``pip install rapid-mlx`` (no ``[audio]`` extra)
            # that means the operator sees a generic "unknown alias"
            # instead of the actionable "install rapid-mlx[audio]"
            # hint, and on a healthy install with ``[audio]`` the
            # short alias resolves at request time inside the audio
            # routes (``TTS_MODEL_ALIASES`` / ``STT_MODEL_ALIASES``)
            # but the CLI exits before serve_command ever runs.
            #
            # Skip the fail-fast for audio aliases so:
            #   - missing-extra installs reach the audio boot guard
            #     in ``serve_command`` (rc=2 + install hint).
            #   - healthy installs reach the audio routes' alias
            #     resolution and serve correctly.
            # The substring check matches the same alias surface the
            # serve-command boot guard uses (``_AUDIO_ALIAS_TOKENS``)
            # so a name that trips one trips the other — no risk of a
            # text/vision alias accidentally bypassing the fail-fast.
            from .audio.probe import is_audio_model_alias

            # QuickSilver catalog ids are intentionally distinct from local
            # serve aliases. Let that mode translate a known catalog id
            # instead of rejecting it before ``share_command`` can run.
            quicksilver_catalog = False
            if args.command == "share" and getattr(args, "quicksilver", False):
                from rapid_mlx.share.quicksilver import CATALOG_DEFAULT_ALIAS

                quicksilver_catalog = args.model in CATALOG_DEFAULT_ALIAS

            if not is_audio_model_alias(args.model) and not quicksilver_catalog:
                # Not an alias, not a HuggingFace org/name path, not a
                # local directory, not an audio alias — fail fast with
                # suggestions instead of letting the request hit
                # HuggingFace and 404 with a 30-line stack trace.
                out = sys.stderr if args.command == "pull" else sys.stdout
                if not _print_tag_suffix_help(args.model, file=out):
                    print(
                        f"\n  Error: '{args.model}' is not a known alias or HuggingFace path.",
                        file=out,
                    )
                    _print_unknown_model_help(
                        args.model, full_path_example="mlx-community/Qwen3.5-9B-4bit"
                    )
                from huggingface_hub.errors import HFValidationError

                _serve_usage_exit(1, cause=HFValidationError("Unknown model alias"))
            else:
                # #991: it IS an audio alias. ``serve`` keeps the short
                # alias for request-time resolution, but ``pull``/``rm``
                # consume ``args.model`` directly and would miss the R2
                # mirror (catalog keyed by ``hf_path``) then 404 at HF.
                # Stamp the concrete HF id up front for those two commands
                # only, mirroring the text-alias banner above.
                _audio_hf_id = _resolve_audio_download_alias(
                    getattr(args, "command", None), args.model
                )
                if _audio_hf_id is not None:
                    print(f"  Alias: {args.model} → {_audio_hf_id}")
                    args._original_alias = args.model
                    args.model = _audio_hf_id
        if getattr(args, "command", None) in (
            "serve",
            "bench",
            "chat",
            "run",
        ) and not (
            getattr(args, "base_url", None)
            or (
                getattr(args, "command", None) in ("bench", "chat", "run")
                and getattr(args, "port", None) is not None
            )
        ):
            # A draft-only checkpoint cannot be a primary model: gate it at
            # resolve with the precise remedy instead of a mid-load
            # "unsupported architecture" crash after the download. Runs for
            # local serve/bench/chat/run only — ``pull`` must stay able to
            # pre-warm the sidecar, and attached clients target a remote
            # server whose model is not meant to be local (codex #2357-P1).
            from rapid_mlx.model_aliases import (
                DraftModelNotServableError,
                raise_if_draft_only_model,
            )

            try:
                # Check what the user typed AND what it resolved to: a user
                # alias (``my-draft -> qwen3.6-35b-mtp-4bit``) reaches the
                # draft only through its resolved HF path. Once resolution
                # produced an existing local path, however, that directory is
                # the source of truth even if its external-catalog name happens
                # to match a draft alias.
                if not os.path.exists(args.model):
                    raise_if_draft_only_model(
                        getattr(args, "_original_alias", None) or args.model
                    )
                    raise_if_draft_only_model(args.model)
            except DraftModelNotServableError as exc:
                from rapid_mlx.telemetry.model_events import (
                    emit_model_serve_failed,
                )

                emit_model_serve_failed(
                    exc,
                    alias_or_path=(
                        getattr(args, "_original_alias", None) or args.model
                    ),
                    failure_stage="resolve",
                )
                print(f"\n  Error: {exc}", file=sys.stderr)
                exit_exc = SystemExit(1)
                # This boundary already reported the failure with the original
                # alias. The outer startup guard must only record its state.
                exit_exc._rapid_mlx_serve_failure_reported = True  # type: ignore[attr-defined]
                raise exit_exc from exc

    from .models.deepseek_v41_native.artifacts_1214 import (
        FLASH_1214_ALIAS,
        is_flash_1214,
    )

    _v41_flash_1214 = is_flash_1214(getattr(args, "model", None))

    # Bring-your-own-model preflight: an uncataloged repo or local path that
    # provably cannot run here (GGUF/.bin-only, unsupported architecture, too
    # big for this Mac) stops BEFORE the size gate and any download. Silent for
    # cached and unreadable models; uncached catalog text models also receive a
    # memory-fit check. See rapid_mlx/byom/preflight.py.
    if getattr(args, "command", None) in ("serve", "pull") and _local_audio is None:
        from rapid_mlx.byom.preflight import run_cli_preflight

        run_cli_preflight(args, spinner_factory=_StatusSpinner)
    # --- BEGIN B2: auto-pull confirmation gate -------------------------
    # For subcommands that may trigger a first-time download of a large
    # repo (chat/run/serve/pull/bench), warn the user before kicking off
    # a multi-GB transfer. Cached repos and small downloads pass through
    # invisibly. Env override: RAPID_MLX_AUTO_PULL=1. See
    # ``rapid_mlx/_download_gate.py`` for the policy.
    #
    # Codex round 1 surfaced two ordering issues:
    #   (a) the chat REPL spawns its own ``serve`` subprocess after the
    #       parent already gated; without RAPID_MLX_CHAT_SPAWN=1 in the
    #       child env, the second main() would re-prompt (or worse,
    #       deadlock on a non-TTY child stdin path that doesn't reach
    #       the early-return).
    #   (b) the env / TTY checks belong *before* the 5-second HF
    #       metadata fetch — otherwise every CI run that sets
    #       RAPID_MLX_AUTO_PULL=1 still pays the network round-trip.
    # Single-use marker: pop the env var as soon as we observe it so a
    # grandchild ``rapid-mlx`` spawn (e.g. a nested invocation from a
    # user hook, a doctor self-probe, or some future hub helper) does
    # NOT inherit the bypass. Codex round-2 BLOCKING #2.
    _chat_spawn_child = os.environ.pop("RAPID_MLX_CHAT_SPAWN", "") == "1"
    _parent_admitted_flash_1214 = os.environ.pop(_FLASH_1214_ADMITTED_ENV, "")

    _GATED_COMMANDS = {"chat", "run", "serve", "pull", "bench"}
    # Attached client (chat/bench pointed at an existing server via
    # --base-url/--port): the named model lives remotely and is NOT meant to
    # be downloaded into the local HF cache, so neither the confirm gate nor
    # the offline+uncached refusal applies (codex #2357-P1). --port on a
    # top-level serve means "bind here", not "attach", so only the
    # client-capable commands are exempted.
    _attached_remote = getattr(args, "command", None) in {"chat", "run", "bench"} and (
        getattr(args, "base_url", None) or getattr(args, "port", None) is not None
    )
    # Catalog memory admission BEFORE the download consent gate (#6222):
    # chat/run/bench can trigger a first-time download of a large catalog
    # model, so a Mac that cannot load the alias must be refused before the
    # user is asked to consent to the transfer — not after. Attached-client
    # invocations (--base-url/--port) name a remote model and are exempt,
    # mirroring the consent gate below; a chat invocation with no explicit
    # model picks a locally-fitting one and is handled inside
    # ``_check_catalog_memory_fit``.
    if (
        getattr(args, "command", None) in ("chat", "run", "bench")
        and not _attached_remote
        and not _chat_spawn_child
    ):
        from rapid_mlx.byom.preflight import _check_catalog_memory_fit

        _check_catalog_memory_fit(args)
    if args.command in _GATED_COMMANDS and _v41_flash_1214 and not _attached_remote:
        from ._download_gate import confirm_or_abort

        missing = _flash_1214_missing_bytes()
        if missing and not _chat_spawn_child:
            confirm_or_abort(
                FLASH_1214_ALIAS,
                missing,
                threshold_bytes=1,
                suggest_pull=args.command != "pull",
            )
        if _parent_admitted_flash_1214.isdigit():
            # Started by a command that already showed the download: its
            # amount stands, whatever this process measures now.
            _admit_flash_1214_download(int(_parent_admitted_flash_1214))
        elif not _chat_spawn_child:
            _admit_flash_1214_download(missing)
    elif (
        getattr(args, "command", None) in _GATED_COMMANDS
        and hasattr(args, "model")
        and args.model
        and "/" in args.model  # only HF-style repo ids; local paths skip
        and not os.path.exists(args.model)
        and not _chat_spawn_child
        and not _attached_remote
    ):
        # Cheap checks first: env override and non-TTY both short-circuit
        # without touching the HF API. ``confirm_or_abort`` re-checks
        # both internally; we mirror them here so we can skip the size
        # estimate as well.
        _auto_yes = env_truthy("RAPID_MLX_AUTO_PULL")
        _interactive = sys.stdin.isatty()
        if not _auto_yes and _interactive:
            from rapid_mlx._download_gate import (
                ExternalCacheProbeError,
                confirm_or_abort,
                estimate_download_size_bytes,
                require_repo_cache_probe,
            )

            try:
                _repo_cached = require_repo_cache_probe(args.model)
            except ExternalCacheProbeError as exc:
                print(f"\n  Error: {exc.user_message()}", file=sys.stderr)
                _serve_usage_exit(cause=exc)

            if (
                not _repo_cached
                and _offline_complete_cached_snapshot(args.model) is None
            ):
                # Offline + uncached (#2357): short-circuit BEFORE the size
                # estimate + ``confirm_or_abort``. ``estimate_repo_size_bytes``
                # makes a silent HF ``model_info`` round-trip that returns None
                # under offline mode, which ``confirm_or_abort`` treats as
                # "about to download … proceed" — so without this, the user
                # would see a contradictory "About to download / Proceeding
                # anyway" pair right before the refusal below. Refuse once here,
                # identically to ``_ensure_model_downloaded``. Scope the refusal
                # on the SAME runnability predicate (``_cache_entry_is_runnable``)
                # rather than ``is_repo_cached`` alone: a fully-cached mflux or
                # split-video checkpoint has no root ``model*.safetensors``, so a
                # text-only check would wrongly refuse a model that IS cached
                # (codex #2357-P1). Also skip when a lane-local source makes the
                # model available offline even with an empty HF cache — Wan's
                # ``RAPID_MLX_WAN_MODEL_DIR`` override (its own download path
                # never goes through ``_ensure_model_downloaded``) (codex #2357-P1).
                # The exemption is scoped to the video-gen lane so a stray env
                # var can't exempt an unrelated text model from the refusal.
                _is_wane_exempt = False
                if os.environ.get("RAPID_MLX_WAN_MODEL_DIR"):
                    from rapid_mlx.model_aliases import resolve_profile as _rp

                    _rp_entry = _rp(args.model)
                    _is_wane_exempt = (
                        _rp_entry is not None
                        and _rp_entry.modality == "video-gen"
                        and os.path.isdir(os.environ.get("RAPID_MLX_WAN_MODEL_DIR", ""))
                    )
                if (
                    _offline_hub_mode_active()
                    and _cache_runnability(args.model) is False
                    and not _is_wane_exempt
                ):
                    _refuse_offline_uncached(args.model)
                if (
                    args.command != "pull"
                    and model_downloads.disabled()
                    and _cache_runnability(args.model) is not True
                    and not _is_wane_exempt
                ):
                    _refuse_model_download(args.model)
                # The size estimate is a silent HF ``model_info`` round-trip
                # (up to 5s). Cover it with a "Resolving…" spinner so the
                # first-run cold start doesn't read as a hang here — the same
                # treatment the download prep gets in ``_ensure_model_
                # downloaded``. The spinner clears BEFORE ``confirm_or_abort``
                # so a genuine confirm prompt (large uncached model) lands on a
                # clean line. We keep the real size-based gate for EVERY model,
                # including the auto-selected starter: it is an unpinned HF repo
                # whose declared size we must actually verify, never assume,
                # before waiving consent.
                #
                # ``estimate_download_size_bytes`` (not the raw
                # ``estimate_repo_size_bytes``) so a catalog model's checked-in
                # footprint still gates when the Hub can't be reached offline
                # (issue #2350).
                _short = args.model.split("/")[-1]
                with _StatusSpinner(f"Resolving {_short} …"):
                    _size = estimate_download_size_bytes(args.model)
                confirm_or_abort(args.model, _size, suggest_pull=args.command != "pull")
    # --- END B2 --------------------------------------------------------

    if args.command == "system-one":
        system_one_command(args)
        return
    if args.command == "cua":
        from rapid_mlx.cua.cli import main as cua_main

        return cua_main(args.cua_args)
    if args.command == "serve":
        from rapid_mlx.telemetry.server_start import set_failure_stage

        set_failure_stage("preflight")
        try:
            serve_command(args)
        except OptionalRuntimeMissing as exc:
            from rapid_mlx import server

            _handle_optional_runtime_missing(
                exc,
                engine=getattr(server, "_engine", None),
                alias_or_path=getattr(args, "_original_alias", None) or args.model,
                auto_selected=bool(getattr(args, "_telemetry_auto_selected", False)),
                assume_yes=bool(getattr(args, "yes", False)),
            )
        except BaseException as exc:
            try:
                from rapid_mlx.telemetry import model_events, server_start

                ref = getattr(args, "_original_alias", None) or args.model
                if (
                    not isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit))
                    and server_start.current_failure_stage() == "preflight"
                    and not server_start.terminal_recorded()
                    and model_events.serve_error_class(exc, model_ref=ref) != "other"
                ):
                    model_events.emit_model_serve_failed(
                        exc, alias_or_path=ref, failure_stage="preflight"
                    )
            except BaseException:  # pragma: no cover - defensive telemetry boundary
                pass
            raise
    elif args.command == "bench":
        bench_command(args)
    elif args.command == "benchmark":
        from rapid_mlx.community_bench.cli import (
            benchmark_command as community_benchmark_command,
        )

        raise SystemExit(community_benchmark_command(args))
    elif args.command == "models":
        models_command(args)
    elif args.command == "recipe":
        recipe_command(args)
    elif args.command == "ls":
        # `ls` is a top-level alias for `models --cached`. Synthesize the
        # missing flag so models_command's branch fires without having to
        # know which command name it was invoked under.
        args.cached = True
        models_command(args)
    elif args.command == "version":
        print(f"rapid-mlx {_version}")
    elif args.command == "help":
        target = getattr(args, "subcommand", None)
        if not target:
            parser.print_help()
            from rapid_mlx.first_run import start_here_hint

            if hint := start_here_hint():
                print()
                print(hint)
            else:
                _print_next_step()
        elif target in subparsers.choices:
            subparsers.choices[target].print_help()
        else:
            import difflib

            print(f"Unknown subcommand: {target}")
            matches = difflib.get_close_matches(
                target, list(subparsers.choices.keys()), n=3, cutoff=0.6
            )
            if matches:
                print(f"  Did you mean: {', '.join(matches)}?")
            print("Run `rapid-mlx help` for the list of subcommands.")
            sys.exit(1)
    elif args.command == "pull":
        try:
            pull_command(args)
        except KeyboardInterrupt:
            print(
                "\n  Download cancelled. Completed files stay cached.", file=sys.stderr
            )
            print(f"  Retry: {_pull_retry_command(args)}", file=sys.stderr)
            raise SystemExit(130) from None
    elif args.command == "rm":
        rm_command(args)
    elif args.command == "import":
        from rapid_mlx.byom.imports import import_command

        import_command(args, spinner_factory=_StatusSpinner)
    elif args.command == "alias":
        alias_command(args)
    elif args.command == "ps":
        ps_command(args)
    elif args.command in ("upgrade", "update"):
        # ``update`` is exposed as a subparser alias for muscle-memory
        # parity; argparse routes via ``aliases=`` but reports the
        # user-typed name on ``args.command``. Both names land here.
        upgrade_command(args)
    elif args.command in ("chat", "run"):
        # ``run`` is exposed as a subparser alias for Ollama compatibility;
        # argparse routes via ``aliases=`` but reports the user-typed name
        # on ``args.command``. Both names land here.
        if not (getattr(args, "base_url", None) or getattr(args, "port", None)):
            # Remembered for the bare-command front door's "last used" line.
            from rapid_mlx.first_run import record_last_model

            record_last_model(getattr(args, "_original_alias", None))
        chat_command(args)
    elif args.command == "info":
        info_command(args)
    elif args.command == "agents":
        agents_command(args)
    elif args.command == "start":
        from rapid_mlx.run.cli import start_command

        code = start_command(args)
        if code:
            raise SystemExit(code)
    elif args.command == "connect":
        connect_command(args)
    elif args.command == "doctor":
        from rapid_mlx.doctor.cli import doctor_command  # pragma: no cover

        doctor_command(args)
    elif args.command == "background":
        background_command(args)
    elif args.command == "telemetry":
        telemetry_command(args)
    elif args.command == "feedback":
        feedback_command(args)
    elif args.command == "share":
        from rapid_mlx.share.cli import share_command

        share_command(args)
    elif args.command == "launch":
        from rapid_mlx.launch.cli import launch_command  # pragma: no cover

        launch_command(args)
    elif args.command == "service":  # pragma: no cover - dispatch boundary
        from rapid_mlx.headless_service.cli import service_command

        service_command(args)
    elif getattr(args, "command", None) is None:
        # Bare ``rapid-mlx`` = the front door (rapid_mlx/front_door.py): an
        # interactive one-screen menu on a terminal, or a short deterministic
        # recipe on stderr (exit 1, unchanged for scripts) otherwise.
        sys.exit(_run_front_door(parser, args, _version))
    else:
        parser.print_help()
        sys.exit(1)


def _dispatch_in_process(argv: list[str]) -> None:
    """Run one CLI invocation through ``main()`` as if the user typed it."""
    saved = sys.argv
    sys.argv = [saved[0] if saved else "rapid-mlx", *argv]
    try:
        main()
    finally:
        sys.argv = saved


def _run_front_door(parser, args, version: str) -> int:
    """Bare-command front door; falls back to the plain help if it cannot
    render. Errors from the command an action runs propagate unchanged."""
    from rapid_mlx import front_door

    flags = ["--no-telemetry"] if getattr(args, "no_telemetry", False) else []
    try:
        return front_door.run_bare(
            version=version, top_level_flags=flags, dispatch=_dispatch_in_process
        )
    except front_door.FrontDoorUnavailableError:
        parser.print_help()
        _print_next_step()
        return 1


def cli_entrypoint() -> None:
    """Console entry point with normal Unix broken-pipe semantics."""
    try:
        main(_supervise=True)
    except BrokenPipeError:
        # Unix consumers commonly stop reading early (for example,
        # ``rapid-mlx models | head``).  Treat EPIPE as normal completion
        # instead of printing a traceback from the CLI entry point.
        try:
            sys.stdout.close()
        finally:
            sys.exit(0)


if __name__ == "__main__":
    cli_entrypoint()
