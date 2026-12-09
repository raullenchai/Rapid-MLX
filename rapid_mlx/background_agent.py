# SPDX-License-Identifier: Apache-2.0
"""Per-user LaunchAgent that keeps the local API up after ``agents --setup``.

The agent runs ``serve <model> --lazy-load --idle-unload-seconds 900`` so the
endpoint exists after login while holding ~0 model memory until first use.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from rapid_mlx.headless_service.install import _port_busy
from rapid_mlx.headless_service.plist import (
    parse_plist,
    serialize_plist,
    serve_argv,
)

LABEL = "com.rapidmlx.background"
IDLE_UNLOAD_SECONDS = 900
SERVICE_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
_ALLOW_IN_TESTS = False  # tests opt in; otherwise never touch real LaunchAgents
STOP_HINT = "Stop it any time: rapid-mlx background stop"


def _guarded() -> bool:
    return bool(os.environ.get("PYTEST_CURRENT_TEST")) and not _ALLOW_IN_TESTS


def plist_path(home: Path | None = None) -> Path:
    return (home or Path.home()) / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def resolve_launcher(home: Path) -> str | None:
    """Stable launcher: ~/.local/bin/rapid-mlx, else rapid-mlx on PATH."""
    candidate = home / ".local" / "bin" / "rapid-mlx"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return shutil.which("rapid-mlx")


def build_plist(
    executable: str | list[str], model: str, port: int, home: Path, log_dir: Path
) -> bytes:
    argv = serve_argv(
        executable,
        model,
        port=port,
        serve_args=(
            "--lazy-load",
            "--idle-unload-seconds",
            str(IDLE_UNLOAD_SECONDS),
        ),
    )
    return serialize_plist(
        {
            "Label": LABEL,
            "ProgramArguments": argv,
            "EnvironmentVariables": {
                "HOME": str(home),
                "PATH": SERVICE_PATH,
                "RAPID_MLX_BACKGROUND": "1",
            },
            "RunAtLoad": True,
            "KeepAlive": {"SuccessfulExit": False},
            "ThrottleInterval": 30,
            "StandardOutPath": str(log_dir / "background.out.log"),
            "StandardErrorPath": str(log_dir / "background.err.log"),
        }
    )


def _is_ours(path: Path) -> bool:
    try:
        return parse_plist(path.read_bytes()).get("Label") == LABEL
    except Exception:
        return False


def install(model: str | None, port: int, *, runner=subprocess.run) -> str:
    """Install or refresh the LaunchAgent; returns a one-line status."""
    if _guarded():
        return "Background service skipped: test run."
    if sys.platform != "darwin":
        return "Background service skipped: macOS only."
    if not model:
        return "Background service skipped: no model selected."
    home = Path.home()
    path = plist_path(home)
    if _port_busy("127.0.0.1", port) and not _is_ours(path):
        return f"Background service skipped: port {port} is already serving."
    launcher = resolve_launcher(home)
    if launcher is None:
        return "Background service skipped: no stable rapid-mlx launcher found."
    log_dir = home / ".rapid-mlx" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    domain = f"gui/{os.getuid()}"
    target = f"{domain}/{LABEL}"
    body = build_plist(launcher, model, port, home, log_dir)
    # Setting up another agent against the same service must not restart it:
    # a restart drops the running server in the middle of that setup.
    if path.exists() and path.read_bytes() == body and _running(target, runner):
        return f"Background service already running: {model} on port {port}."
    tmp = path.with_suffix(".plist.tmp")
    tmp.write_bytes(body)
    os.replace(tmp, path)
    runner(["launchctl", "bootout", target], capture_output=True)
    # A bootstrap issued before the old job is gone fails; retry once.
    _wait_unloaded(target, runner)
    bootstrap = ["launchctl", "bootstrap", domain, str(path)]
    done = runner(bootstrap, capture_output=True)
    if done.returncode != 0:
        _sleep(1.0)
        done = runner(bootstrap, capture_output=True)
    if done.returncode != 0:
        return (
            "Background service installed but not loaded "
            "(launchctl bootstrap failed); it starts at next login."
        )
    return (
        f"Background service installed: {model} on port {port} "
        "(starts on the first request; no need to run `rapid-mlx serve`)."
    )


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _running(target: str, runner) -> bool:
    """Loaded and its process is up (a crash-looping job is not)."""
    try:
        done = runner(
            ["launchctl", "print", target], capture_output=True, text=True, timeout=3
        )
    except Exception:
        return False
    return done.returncode == 0 and "state = running" in (done.stdout or "")


def _wait_unloaded(target: str, runner) -> None:
    """bootout returns before launchd finishes tearing the job down."""
    for _ in range(20):
        if not _loaded(target, runner):
            break
        _sleep(0.25)


def _loaded(target: str, runner) -> bool:
    try:
        done = runner(["launchctl", "print", target], capture_output=True, timeout=3)
    except Exception:
        return False
    return bool(done.returncode == 0)


def stop(*, runner=subprocess.run) -> str:
    """Unload and remove the LaunchAgent; idempotent."""
    if _guarded():
        return "Background service not installed."
    path = plist_path()
    if sys.platform == "darwin":
        target = f"gui/{os.getuid()}/{LABEL}"
        runner(["launchctl", "bootout", target], capture_output=True)
        # Return only once the port is free and status reports it stopped.
        _wait_unloaded(target, runner)
    existed = path.exists()
    path.unlink(missing_ok=True)
    return (
        "Background service stopped."
        if existed
        else "Background service not installed."
    )


def _read_serve_args(path: Path) -> tuple[str | None, int | None]:
    """Model and port from our plist's argv; (None, None) if unreadable."""
    try:
        argv = parse_plist(path.read_bytes())["ProgramArguments"]
        return argv[argv.index("serve") + 1], int(argv[argv.index("--port") + 1])
    except Exception:
        return None, None


def status(*, runner=subprocess.run) -> dict:
    """Read-only service state; never raises."""
    path = plist_path()
    info: dict = {
        "installed": path.exists(),
        "model": None,
        "port": None,
        "loaded": False,
        "listening": False,
    }
    if info["installed"]:
        info["model"], info["port"] = _read_serve_args(path)
    if info["installed"] and sys.platform == "darwin" and not _guarded():
        try:
            done = runner(
                ["launchctl", "print", f"gui/{os.getuid()}/{LABEL}"],
                capture_output=True,
                timeout=3,
            )
            info["loaded"] = done.returncode == 0
        except Exception:
            pass
    if info["port"] is not None:
        try:
            info["listening"] = bool(_port_busy("127.0.0.1", info["port"]))
        except Exception:
            pass
    return info


def describe(info: dict) -> list[str]:
    """Human lines for ``background status`` / doctor."""
    if not info["installed"]:
        return ["Background service: not installed"]
    if not info["loaded"]:
        return ["Background service: installed but not loaded", STOP_HINT]
    what = f"{info['model'] or 'unknown model'} on port {info['port'] or '?'}"
    return [
        f"Background service: running — {what} "
        f"(loads on first use, frees memory after {IDLE_UNLOAD_SECONDS // 60} idle min)",
        STOP_HINT,
    ]


def after_setup(model: str | None, port: int, emit: Callable[[str], None]) -> None:
    """Setup hook: never raises, so a failure cannot fail ``--setup``."""
    try:
        emit(f"  {install(model, port)}")
        emit(f"  {STOP_HINT}")
    except Exception as exc:
        emit(f"  Background service not installed: {exc}")
