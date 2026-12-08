# SPDX-License-Identifier: Apache-2.0
"""Per-user background LaunchAgent installed by ``agents --setup``."""

from __future__ import annotations

import os
import plistlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rapid_mlx import background_agent as bg


class FakeRunner:
    def __init__(self, rc=0):
        self.calls = []
        self.rc = rc

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        return SimpleNamespace(returncode=self.rc)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(bg, "_port_busy", lambda host, port: False)
    return tmp_path


def test_build_plist_content(tmp_path):
    data = plistlib.loads(
        bg.build_plist("/x/rapid-mlx", "qwen3.5-4b", 8000, tmp_path, tmp_path / "l")
    )
    argv = data["ProgramArguments"]
    assert argv[:2] == ["/x/rapid-mlx", "serve"]
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert "--lazy-load" in argv
    assert argv[argv.index("--idle-unload-seconds") + 1] == "900"
    assert data["KeepAlive"] is True and data["RunAtLoad"] is True
    assert data["ThrottleInterval"] == 10
    assert data["EnvironmentVariables"] == {"HOME": str(tmp_path)}
    assert data["StandardOutPath"].endswith("background.out.log")


def test_resolve_launcher(tmp_path):
    assert bg.resolve_launcher(tmp_path) == [sys.executable, "-m", "rapid_mlx"]
    exe = tmp_path / ".local" / "bin" / "rapid-mlx"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    assert bg.resolve_launcher(tmp_path) == str(exe)


def test_install_bootout_then_bootstrap(home):
    runner = FakeRunner()
    msg = bg.install("qwen3.5-4b", 8000, runner=runner)
    domain = f"gui/{os.getuid()}"
    assert runner.calls[0] == ["launchctl", "bootout", f"{domain}/{bg.LABEL}"]
    assert runner.calls[1][:3] == ["launchctl", "bootstrap", domain]
    assert bg.plist_path(home).exists()
    assert "installed" in msg


def test_install_bootstrap_failure(home):
    assert "could not be started" in bg.install("m", 8000, runner=FakeRunner(rc=5))


def test_install_skips(home, monkeypatch):
    runner = FakeRunner()
    assert "no model" in bg.install(None, 8000, runner=runner)
    assert "no model" in bg.install("", 8000, runner=runner)
    monkeypatch.setattr(bg, "_port_busy", lambda host, port: True)
    assert "already serving" in bg.install("m", 8000, runner=runner)
    monkeypatch.setattr(sys, "platform", "linux")
    assert "macOS only" in bg.install("m", 8000, runner=runner)
    assert runner.calls == [] and not bg.plist_path(home).exists()


def test_install_refreshes_own_plist_when_port_busy(home, monkeypatch):
    runner = FakeRunner()
    bg.install("a", 8000, runner=runner)
    monkeypatch.setattr(bg, "_port_busy", lambda host, port: True)
    assert "installed" in bg.install("b", 8000, runner=runner)
    assert "b" in plistlib.loads(bg.plist_path(home).read_bytes())["ProgramArguments"]


def test_is_ours_false_for_garbage(home):
    path = bg.plist_path(home)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a plist")
    assert not bg._is_ours(path)


def test_stop_idempotent(home):
    runner = FakeRunner()
    bg.install("m", 8000, runner=runner)
    runner.calls.clear()
    assert bg.stop(runner=runner) == "Background service stopped."
    assert bg.stop(runner=runner) == "Background service not installed."
    assert not bg.plist_path(home).exists()
    assert runner.calls[0][:2] == ["launchctl", "bootout"]


def test_stop_non_darwin_skips_launchctl(home, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    runner = FakeRunner()
    bg.stop(runner=runner)
    assert runner.calls == []


def test_after_setup_swallows_exceptions(monkeypatch):
    out = []
    monkeypatch.setattr(bg, "install", lambda m, p: "ok line")
    bg.after_setup("m", 8000, out.append)
    assert out == ["  ok line", f"  {bg.STOP_HINT}"]

    def boom(m, p):
        raise OSError("denied")

    out.clear()
    monkeypatch.setattr(bg, "install", boom)
    bg.after_setup("m", 8000, out.append)
    assert out == ["  Background service not installed: denied"]


def test_background_stop_dispatch(monkeypatch, capsys):
    import rapid_mlx.cli as cli

    monkeypatch.setattr(bg, "stop", lambda: "stopped!")
    monkeypatch.setattr(sys, "argv", ["rapid-mlx", "background", "stop"])
    cli.main()
    assert "stopped!" in capsys.readouterr().out


def test_setup_hook_called_after_setup_not_dry_run(monkeypatch, capsys):
    import rapid_mlx.cli as cli

    seen = []
    monkeypatch.setattr(bg, "after_setup", lambda m, p, emit: seen.append((m, p)))
    cli._background_after_setup("qwen3.5-4b", SimpleNamespace(port=None))
    assert seen == [("qwen3.5-4b", 8000)]


def _codex_args(**kw):
    from tests.test_codex_setup_report import _args

    return _args(**kw)


@pytest.mark.parametrize("dry_run", [False, True])
def test_agents_setup_hook_runs_only_when_written(
    tmp_path, monkeypatch, capsys, dry_run
):
    from rapid_mlx.cli import agents_command

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setattr(
        "rapid_mlx.agents.adapter.fetch_context_window", lambda *_: 32768
    )
    monkeypatch.setattr(
        "rapid_mlx.agents.setup.verify_server", lambda *a, **k: "local-qwen"
    )
    seen = []
    monkeypatch.setattr(bg, "after_setup", lambda m, p, emit: seen.append((m, p)))
    agents_command(_codex_args(dry_run=dry_run, model="local-qwen"))
    assert seen == ([] if dry_run else [("local-qwen", 8000)])
