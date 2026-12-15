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
    """rc for every call; optional per-verb queues (e.g. print=[0, 113])."""

    def __init__(self, rc=0, stdout="\tstate = running\n", **queues):
        self.calls = []
        self.rc = rc
        self.stdout = stdout
        self.queues = {k: list(v) for k, v in queues.items()}

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        queue = self.queues.get(argv[1]) if len(argv) > 1 else None
        rc = queue.pop(0) if queue else self.rc
        return SimpleNamespace(returncode=rc, stdout=self.stdout)

    def verbs(self):
        return [argv[1] for argv in self.calls]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(bg, "_port_busy", lambda host, port: False)
    monkeypatch.setattr(bg, "_ALLOW_IN_TESTS", True)
    monkeypatch.setattr(bg.shutil, "which", lambda name: "/opt/bin/rapid-mlx")
    monkeypatch.setattr(bg, "_sleep", lambda s: None)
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
    assert data["KeepAlive"] == {"SuccessfulExit": False}
    assert data["RunAtLoad"] is True
    assert data["ThrottleInterval"] == 30
    assert data["EnvironmentVariables"] == {
        "HOME": str(tmp_path),
        "PATH": bg.SERVICE_PATH,
        "RAPID_MLX_BACKGROUND": "1",
    }
    assert data["StandardOutPath"].endswith("background.out.log")


def test_resolve_launcher(tmp_path, monkeypatch):
    monkeypatch.setattr(bg.shutil, "which", lambda name: None)
    assert bg.resolve_launcher(tmp_path) is None
    monkeypatch.setattr(bg.shutil, "which", lambda name: "/opt/bin/rapid-mlx")
    assert bg.resolve_launcher(tmp_path) == "/opt/bin/rapid-mlx"
    exe = tmp_path / ".local" / "bin" / "rapid-mlx"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    assert bg.resolve_launcher(tmp_path) == str(exe)


def test_install_bootout_then_bootstrap(home):
    runner = FakeRunner(print=[113])
    msg = bg.install("qwen3.5-4b", 8000, runner=runner)
    domain = f"gui/{os.getuid()}"
    assert runner.calls[0] == ["launchctl", "bootout", f"{domain}/{bg.LABEL}"]
    assert runner.verbs() == ["bootout", "print", "bootstrap"]
    assert runner.calls[-1][:3] == ["launchctl", "bootstrap", domain]
    assert bg.plist_path(home).exists()
    assert "installed" in msg and "no need to run `rapid-mlx serve`" in msg


def test_install_waits_for_unload_before_bootstrap(home):
    runner = FakeRunner(print=[0, 0, 113])
    assert "installed:" in bg.install("m", 8000, runner=runner)
    assert runner.verbs() == ["bootout", "print", "print", "print", "bootstrap"]


def test_install_retries_bootstrap_once(home):
    runner = FakeRunner(print=[113], bootstrap=[5, 0])
    assert "installed:" in bg.install("m", 8000, runner=runner)
    assert runner.verbs()[-2:] == ["bootstrap", "bootstrap"]


def test_install_bootstrap_failure(home):
    runner = FakeRunner(rc=5)
    msg = bg.install("m", 8000, runner=runner)
    assert "installed but not loaded" in msg and "next login" in msg
    assert runner.verbs().count("bootstrap") == 2


def test_install_same_config_while_running_is_a_noop(home, monkeypatch):
    bg.install("m", 8000, runner=FakeRunner(print=[113]))
    monkeypatch.setattr(bg, "_port_busy", lambda host, port: True)
    runner = FakeRunner()
    msg = bg.install("m", 8000, runner=runner)
    assert msg == "Background service already running: m on port 8000."
    assert runner.verbs() == ["print"]


def test_launchctl_probes_fail_closed_and_sleep():
    def boom(argv, **kw):
        raise OSError("launchctl hung")

    assert bg._running("gui/1/x", boom) is False
    assert bg._loaded("gui/1/x", boom) is False
    bg._sleep(0)


def test_install_same_config_crash_looping_restarts(home):
    bg.install("m", 8000, runner=FakeRunner(print=[113]))
    runner = FakeRunner(stdout="\tstate = not running\n", print=[0, 113])
    assert "installed:" in bg.install("m", 8000, runner=runner)
    assert runner.verbs() == ["print", "bootout", "print", "bootstrap"]


def test_install_changed_model_restarts_running_service(home):
    bg.install("a", 8000, runner=FakeRunner(print=[113]))
    runner = FakeRunner(print=[113])
    assert "installed: b" in bg.install("b", 8000, runner=runner)
    assert runner.verbs() == ["bootout", "print", "bootstrap"]


def test_install_bootstraps_after_unload_wait_caps(home):
    runner = FakeRunner()
    bg.install("m", 8000, runner=runner)
    assert runner.verbs().count("print") == 20
    assert runner.verbs()[-1] == "bootstrap"


def test_install_same_config_not_loaded_reloads(home):
    bg.install("m", 8000, runner=FakeRunner(print=[113]))
    runner = FakeRunner(print=[113, 113])
    assert "installed:" in bg.install("m", 8000, runner=runner)
    assert runner.verbs() == ["print", "bootout", "print", "bootstrap"]


def test_install_skips_without_launcher(home, monkeypatch):
    monkeypatch.setattr(bg.shutil, "which", lambda name: None)
    runner = FakeRunner()
    assert "no stable rapid-mlx launcher" in bg.install("m", 8000, runner=runner)
    assert runner.calls == []


def test_guard_noops_under_pytest(home, monkeypatch):
    monkeypatch.setattr(bg, "_ALLOW_IN_TESTS", False)
    runner = FakeRunner()
    assert "test run" in bg.install("m", 8000, runner=runner)
    assert bg.stop(runner=runner) == "Background service not installed."
    assert runner.calls == [] and not bg.plist_path(home).exists()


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


def test_stop_waits_for_unload(home):
    runner = FakeRunner(print=[0, 0, 113])
    bg.plist_path(home).parent.mkdir(parents=True)
    bg.plist_path(home).write_bytes(b"x")
    assert bg.stop(runner=runner) == "Background service stopped."
    assert runner.verbs() == ["bootout", "print", "print", "print"]


def test_stop_never_installed_polls_once(home):
    runner = FakeRunner(print=[113])
    assert bg.stop(runner=runner) == "Background service not installed."
    assert runner.verbs() == ["bootout", "print"]


def test_stop_unload_wait_is_capped(home):
    runner = FakeRunner()  # print keeps succeeding: a job that never unloads
    assert bg.stop(runner=runner) == "Background service not installed."
    assert runner.verbs().count("print") == 20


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


@pytest.mark.parametrize(
    ("req", "base", "mid", "expected"),
    [
        ("m", "http://localhost:8000/v1", "x", [("m", 8000)]),
        (None, "http://127.0.0.1:9000/v1", "final", [("final", 9000)]),
        (None, "http://[::1]/v1", "default", [(None, 8000)]),
        (None, "http://127.0.0.1:1/v1", "", [(None, 1)]),
        ("m", "https://example.com/v1", "x", []),
        ("m", None, "x", []),
        ("m", "http://localhost:99999/v1", "x", []),
    ],
)
def test_setup_hook_loopback_and_model(monkeypatch, req, base, mid, expected):
    import rapid_mlx.cli as cli

    seen = []
    monkeypatch.setattr(bg, "after_setup", lambda m, p, emit: seen.append((m, p)))
    cli._background_after_setup(req, base, mid)
    assert seen == expected


def test_port_collision_exits_zero_under_launchd(monkeypatch, capsys):
    import rapid_mlx.cli as cli

    monkeypatch.setenv("RAPID_MLX_BACKGROUND", "1")
    with pytest.raises(SystemExit) as exc:
        cli._exit_for_port_collision(8000, "127.0.0.1", model="m", port_explicit=True)
    assert exc.value.code == 0
    assert "already serving" in capsys.readouterr().out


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
    assert seen == ([] if dry_run else [("local-qwen", 18872)])


def test_first_class_setup_hook_runs(tmp_path, monkeypatch):
    from rapid_mlx.cli import agents_command

    monkeypatch.setenv("CLINE_DATA_DIR", str(tmp_path / "cline-data"))
    monkeypatch.delenv("CLINE_PROVIDER_SETTINGS_PATH", raising=False)
    seen = []
    monkeypatch.setattr(bg, "after_setup", lambda m, p, emit: seen.append((m, p)))
    agents_command(
        SimpleNamespace(
            agent_name="cline",
            base_url="http://127.0.0.1:18730/v1",
            test=False,
            setup=True,
            model="local-model",
            agent_version=None,
            dry_run=False,
            yes=True,
            no_check=True,
        )
    )
    assert seen == [("local-model", 18730)]


def test_status_not_installed(home):
    runner = FakeRunner(rc=1)
    info = bg.status(runner=runner)
    assert info == {
        "installed": False,
        "model": None,
        "port": None,
        "loaded": False,
        "listening": False,
    }
    assert bg.describe(info) == ["Background service: not installed"]


def test_status_running(home, monkeypatch):
    bg.install("qwen3.5-4b", 8123, runner=FakeRunner())
    monkeypatch.setattr(bg, "_port_busy", lambda host, port: port == 8123)
    runner = FakeRunner()
    info = bg.status(runner=runner)
    assert info["installed"] and info["loaded"] and info["listening"]
    assert (info["model"], info["port"]) == ("qwen3.5-4b", 8123)
    assert runner.calls == [["launchctl", "print", f"gui/{os.getuid()}/{bg.LABEL}"]]
    lines = bg.describe(info)
    assert "running — qwen3.5-4b on port 8123" in lines[0]
    assert "15 idle min" in lines[0] and lines[1] == bg.STOP_HINT


def test_status_installed_not_loaded(home):
    bg.install("m", 8000, runner=FakeRunner())
    info = bg.status(runner=FakeRunner(rc=113))
    assert info["installed"] and not info["loaded"]
    assert bg.describe(info) == [
        "Background service: installed but not loaded",
        bg.STOP_HINT,
    ]


def test_status_corrupt_plist(home):
    path = bg.plist_path(home)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"garbage")
    info = bg.status(runner=FakeRunner())
    assert info["installed"] and info["model"] is None and info["port"] is None
    assert not info["listening"]
    assert "unknown model on port ?" in bg.describe(info)[0]


def test_status_never_raises_and_skips_off_darwin(home, monkeypatch):
    def boom(argv, **kw):
        raise OSError("no launchctl")

    bg.install("m", 8000, runner=FakeRunner())
    assert bg.status(runner=boom)["loaded"] is False
    monkeypatch.setattr(sys, "platform", "linux")
    runner = FakeRunner()
    bg.status(runner=runner)
    assert runner.calls == []


def test_status_skips_launchctl_when_not_installed(home):
    runner = FakeRunner()
    assert bg.status(runner=runner)["installed"] is False
    assert runner.calls == []


def test_status_port_probe_failure_is_isolated(home, monkeypatch):
    bg.install("m", 8000, runner=FakeRunner())

    def broken(host, port):
        raise OSError("probe")

    monkeypatch.setattr(bg, "_port_busy", broken)
    info = bg.status(runner=FakeRunner())
    assert info["loaded"] is True and info["listening"] is False


def test_status_guard_skips_launchctl(home, monkeypatch):
    bg.install("m", 8000, runner=FakeRunner())
    monkeypatch.setattr(bg, "_ALLOW_IN_TESTS", False)
    runner = FakeRunner()
    assert bg.status(runner=runner)["loaded"] is False
    assert runner.calls == []


def test_background_status_cli(monkeypatch, capsys):
    import json

    import rapid_mlx.cli as cli

    info = {
        "installed": True,
        "model": "m",
        "port": 8000,
        "loaded": True,
        "listening": False,
    }
    monkeypatch.setattr(bg, "status", lambda: info)
    monkeypatch.setattr(sys, "argv", ["rapid-mlx", "background", "status"])
    cli.main()
    out = capsys.readouterr().out
    assert "running — m on port 8000" in out and bg.STOP_HINT in out
    monkeypatch.setattr(sys, "argv", ["rapid-mlx", "background", "status", "--json"])
    cli.main()
    assert json.loads(capsys.readouterr().out) == info


def test_doctor_background_info_line(monkeypatch, capsys):
    from rapid_mlx.doctor.cli import _print_background_info

    monkeypatch.setattr(bg, "status", lambda: {"installed": False})
    _print_background_info()
    assert capsys.readouterr().out == ""

    monkeypatch.setattr(
        bg,
        "status",
        lambda: {"installed": True, "loaded": False, "model": "m", "port": 8000},
    )
    _print_background_info()
    assert capsys.readouterr().out == "Background service: installed but not loaded\n"

    def boom():
        raise RuntimeError

    monkeypatch.setattr(bg, "status", boom)
    _print_background_info()
    assert capsys.readouterr().out == ""


def test_doctor_command_prints_background_line(monkeypatch, capsys):
    from rapid_mlx.doctor import cli as dcli

    class R:
        exit_code = 0

    monkeypatch.setattr(dcli, "run_all", lambda **kw: R())
    monkeypatch.setattr(dcli, "render", lambda report, verbose=False: None)
    monkeypatch.setattr(dcli, "_print_background_info", lambda: print("BGLINE"))
    with pytest.raises(SystemExit):
        dcli.doctor_command(SimpleNamespace())
    assert "BGLINE" in capsys.readouterr().out


def test_record_serve_success_noop_in_background(tmp_path, monkeypatch):
    from rapid_mlx import onboarding

    monkeypatch.setattr(onboarding, "_state_dir", lambda: tmp_path)
    monkeypatch.setenv("RAPID_MLX_BACKGROUND", "1")
    onboarding.record_serve_success()
    assert not (tmp_path / "first_serve_success").exists()
    monkeypatch.delenv("RAPID_MLX_BACKGROUND")
    onboarding.record_serve_success()
    assert (tmp_path / "first_serve_success").exists()
