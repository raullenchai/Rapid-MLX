# SPDX-License-Identifier: Apache-2.0
"""Tests for the first-run "start here" hint and ``pull`` next-step line."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rapid_mlx import cli, onboarding
from rapid_mlx import first_run as fr
from rapid_mlx.doctor import cli as doctor_cli
from rapid_mlx.doctor.env_health import Check, CheckStatus, Report, Section

EXPECTED_HINT = (
    "  New here? Start with:  rapid-mlx chat\n"
    f"  It downloads a small starter model ({fr.FIRST_RUN_MODEL_SIZE}) "
    "and opens a chat."
)


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def _sample_doctor_report() -> Report:
    return Report(
        sections=[
            Section(
                "Environment",
                [Check("Apple Silicon", CheckStatus.OK, id="env.chip")],
                id="env",
            )
        ]
    )


# ----------------------------------------------------------------------
# has_started_a_model() and start_here_hint()
# ----------------------------------------------------------------------


def test_has_started_a_model_false_on_fresh_state_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path / "fresh"))
    assert fr.has_started_a_model() is False


@pytest.mark.parametrize(
    "marker",
    [
        "first_serve_success",
        "serve_next_tip_shown",
        "chat_agent_tip_shown",
    ],
)
def test_has_started_a_model_true_for_existing_markers(monkeypatch, tmp_path, marker):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / marker).write_text("", encoding="utf-8")
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(state_dir))
    monkeypatch.setattr(sys, "stdout", _Terminal())
    assert fr.has_started_a_model() is True
    assert fr.start_here_hint() is None


def test_has_started_a_model_after_record_serve_success(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path / "state"))
    assert fr.has_started_a_model() is False
    onboarding.record_serve_success()
    assert fr.has_started_a_model() is True


def test_has_started_a_model_fails_safe_on_state_dir_error(monkeypatch):
    def _boom():
        raise PermissionError("state dir unreadable")

    monkeypatch.setattr(fr, "_state_dir", _boom)
    monkeypatch.setattr(sys, "stdout", _Terminal())
    assert fr.has_started_a_model() is True
    assert fr.start_here_hint() is None


def test_has_started_a_model_fails_safe_on_exists_error(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path / "state"))

    def _boom(_self):
        raise OSError("io failure")

    monkeypatch.setattr(Path, "exists", _boom)
    monkeypatch.setattr(sys, "stdout", _Terminal())
    assert fr.has_started_a_model() is True
    assert fr.start_here_hint() is None


def test_start_here_hint_exact_text_and_suppression(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path / "fresh"))

    monkeypatch.setattr(sys, "stdout", _Terminal())
    hint = fr.start_here_hint()
    assert hint == EXPECTED_HINT
    assert hint is not None
    assert hint.isascii()
    assert len(hint.splitlines()) == 2
    assert fr.FIRST_RUN_MODEL_SIZE in hint

    assert fr.start_here_hint(machine_readable=True) is None

    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert fr.start_here_hint() is None

    class _BrokenStdout:
        def isatty(self) -> bool:
            raise OSError("broken tty")

    monkeypatch.setattr(sys, "stdout", _BrokenStdout())
    assert fr.start_here_hint() is None


# ----------------------------------------------------------------------
# Command call sites: models, info, recipe, doctor, top-level --help
# ----------------------------------------------------------------------


def test_models_hint_top_and_bottom_and_suppression(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path / "fresh"))
    monkeypatch.setattr(
        "rapid_mlx._version_check.print_staleness_warning_if_any", lambda: None
    )

    # Fresh + TTY: printed at the top (before table) and again at the bottom.
    out = _Terminal()
    with patch.object(sys, "stdout", out):
        cli.models_command(SimpleNamespace(cached=False, json=False, all=True))
    text = out.getvalue()
    assert text.count(EXPECTED_HINT) == 2
    assert text.index(EXPECTED_HINT) < text.index("Available models")
    assert text.rstrip().endswith(EXPECTED_HINT)

    # Non-TTY: suppressed.
    out = io.StringIO()
    with patch.object(sys, "stdout", out):
        cli.models_command(SimpleNamespace(cached=False, json=False, all=True))
    assert EXPECTED_HINT not in out.getvalue()

    # --json on TTY: valid JSON and suppressed.
    out = _Terminal()
    with patch.object(sys, "stdout", out):
        cli.models_command(SimpleNamespace(cached=False, json=True))
    assert isinstance(json.loads(out.getvalue()), (list, dict))
    assert EXPECTED_HINT not in out.getvalue()

    # --cached (ls) on TTY: suppressed.
    out = _Terminal()
    monkeypatch.setattr(cli, "_print_cached_models", lambda: print("Cached"))
    monkeypatch.setattr("rapid_mlx.byom.imports.print_imports_section", lambda: None)
    with patch.object(sys, "stdout", out):
        cli.models_command(SimpleNamespace(cached=True, json=False))
    assert EXPECTED_HINT not in out.getvalue()

    # After a model has started: suppressed.
    onboarding.record_serve_success()
    out = _Terminal()
    with patch.object(sys, "stdout", out):
        cli.models_command(SimpleNamespace(cached=False, json=False))
    assert EXPECTED_HINT not in out.getvalue()


def test_info_hint_and_suppression(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path / "fresh"))
    monkeypatch.setattr(
        "rapid_mlx._version_check.print_staleness_warning_if_any", lambda: None
    )
    monkeypatch.setattr(
        "rapid_mlx._download_gate.estimate_repo_size_bytes", lambda *_a: None
    )
    monkeypatch.setattr(cli, "_print_dflash_status", lambda *_a: None)
    monkeypatch.setattr(cli, "_print_ddtree_status", lambda *_a: None)

    # Fresh + TTY: hint is the last two lines.
    out = _Terminal()
    with patch.object(sys, "stdout", out):
        cli.info_command(SimpleNamespace(model="qwen3.5-4b-4bit"))
    text = out.getvalue()
    assert text.count(EXPECTED_HINT) == 1
    assert text.rstrip().endswith(EXPECTED_HINT)

    # Non-TTY: suppressed.
    out = io.StringIO()
    with patch.object(sys, "stdout", out):
        cli.info_command(SimpleNamespace(model="qwen3.5-4b-4bit"))
    assert EXPECTED_HINT not in out.getvalue()

    # json=True on TTY: suppressed.
    out = _Terminal()
    with patch.object(sys, "stdout", out):
        cli.info_command(SimpleNamespace(model="qwen3.5-4b-4bit", json=True))
    assert EXPECTED_HINT not in out.getvalue()

    # After a model has started: suppressed.
    onboarding.record_serve_success()
    out = _Terminal()
    with patch.object(sys, "stdout", out):
        cli.info_command(SimpleNamespace(model="qwen3.5-4b-4bit"))
    assert EXPECTED_HINT not in out.getvalue()


def test_recipe_hint_and_suppression(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path / "fresh"))
    monkeypatch.setattr(cli, "_scan_hf_cache_models", lambda: [])
    monkeypatch.setattr(cli, "_recipe_free_disk_gb", lambda: 100.0)

    # Fresh + TTY: hint is the last two lines.
    out = _Terminal()
    with patch.object(sys, "stdout", out):
        cli.recipe_command(SimpleNamespace(max_ram=16, json=False))
    text = out.getvalue()
    assert text.count(EXPECTED_HINT) == 1
    assert text.rstrip().endswith(EXPECTED_HINT)

    # Non-TTY: suppressed.
    out = io.StringIO()
    with patch.object(sys, "stdout", out):
        cli.recipe_command(SimpleNamespace(max_ram=16, json=False))
    assert EXPECTED_HINT not in out.getvalue()

    # --json on TTY: valid JSON and suppressed.
    out = _Terminal()
    with patch.object(sys, "stdout", out):
        cli.recipe_command(SimpleNamespace(max_ram=16, json=True))
    assert isinstance(json.loads(out.getvalue()), dict)
    assert EXPECTED_HINT not in out.getvalue()

    # After a model has started: suppressed.
    onboarding.record_serve_success()
    out = _Terminal()
    with patch.object(sys, "stdout", out):
        cli.recipe_command(SimpleNamespace(max_ram=16, json=False))
    assert EXPECTED_HINT not in out.getvalue()


def test_doctor_hint_and_suppression(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path / "fresh"))
    report = _sample_doctor_report()
    monkeypatch.setattr(doctor_cli, "run_all", lambda **_kw: report)
    monkeypatch.setattr(doctor_cli, "_collect_report_isolated", lambda **_kw: report)
    monkeypatch.setattr(doctor_cli, "_print_background_info", lambda: None)

    def _run_doctor(args, stream):
        with patch.object(sys, "stdout", stream), pytest.raises(SystemExit) as exc:
            doctor_cli.doctor_command(args)
        assert exc.value.code == 0
        return stream.getvalue()

    # Fresh + TTY: hint is the last two lines.
    text = _run_doctor(SimpleNamespace(json=False, summary=False), _Terminal())
    assert text.count(EXPECTED_HINT) == 1
    assert text.rstrip().endswith(EXPECTED_HINT)

    # Non-TTY: suppressed.
    text = _run_doctor(SimpleNamespace(json=False, summary=False), io.StringIO())
    assert EXPECTED_HINT not in text

    # --json on TTY: valid JSON and suppressed.
    text = _run_doctor(SimpleNamespace(json=True, summary=False), _Terminal())
    assert isinstance(json.loads(text), dict)
    assert EXPECTED_HINT not in text

    # --summary on TTY: suppressed (single-line summary mode).
    text = _run_doctor(SimpleNamespace(json=False, summary=True), _Terminal())
    assert EXPECTED_HINT not in text

    # After a model has started: suppressed.
    onboarding.record_serve_success()
    text = _run_doctor(SimpleNamespace(json=False, summary=False), _Terminal())
    assert EXPECTED_HINT not in text


def test_top_level_help_hint_and_suppression(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path / "fresh"))
    monkeypatch.setattr(cli, "_start_quiet_lifecycle", lambda *_a, **_kw: None)

    def _run_main(argv, stream):
        monkeypatch.setattr(sys, "argv", ["rapid-mlx", *argv])
        monkeypatch.setattr(sys, "stdout", stream)
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 0
        return stream.getvalue()

    # Fresh + TTY top-level --help: hint is last, after epilog.
    text = _run_main(["--help"], _Terminal())
    assert text.count(EXPECTED_HINT) == 1
    assert text.index("Community:") < text.index(EXPECTED_HINT)
    assert text.rstrip().endswith(EXPECTED_HINT)

    # The ``help`` subcommand carries the same hint.
    monkeypatch.setattr(sys, "argv", ["rapid-mlx", "help"])
    stream = _Terminal()
    monkeypatch.setattr(sys, "stdout", stream)
    cli.main()
    assert stream.getvalue().rstrip().endswith(EXPECTED_HINT)

    # Non-TTY top-level --help: suppressed.
    text = _run_main(["--help"], io.StringIO())
    assert EXPECTED_HINT not in text

    # Subcommand --help on TTY: suppressed.
    text = _run_main(["models", "--help"], _Terminal())
    assert EXPECTED_HINT not in text

    # --version on TTY: suppressed.
    text = _run_main(["--version"], _Terminal())
    assert EXPECTED_HINT not in text

    # After a model has started: suppressed.
    onboarding.record_serve_success()
    text = _run_main(["--help"], _Terminal())
    assert EXPECTED_HINT not in text


# ----------------------------------------------------------------------
# pull <alias>: Next: rapid-mlx chat <alias>
# ----------------------------------------------------------------------


def _stub_pull_io(monkeypatch):
    def _fake_pull_repo(args, **_kwargs):
        print(f"  Cached at: /tmp/fake/{args.model}")

    monkeypatch.setattr(cli, "_pull_repository", _fake_pull_repo)
    monkeypatch.setattr(cli, "_check_download_disk_space", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_missing_download_bytes", lambda *_a, **_kw: 0)
    monkeypatch.setattr(cli, "_automatic_mtp_sidecar_plan", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        cli, "_provision_automatic_mtp_sidecar", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(
        cli, "_prepare_audio_runtime_requirements", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(cli, "_emit_pull_activation", lambda: None)
    monkeypatch.setattr(
        "rapid_mlx.byom.preflight._check_catalog_memory_fit", lambda *_a, **_kw: None
    )


@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize(
    "args_kwargs,expected_alias",
    [
        (
            {
                "model": "mlx-community/Qwen3.5-4B-MLX-4bit",
                "_original_alias": "qwen3.5-4b-4bit",
            },
            "qwen3.5-4b-4bit",
        ),
        ({"model": "qwen3.5-4b-4bit"}, "qwen3.5-4b-4bit"),
    ],
)
def test_pull_text_chat_alias_ends_with_next_chat(
    monkeypatch, tmp_path, started, args_kwargs, expected_alias
):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path / "state"))
    if started:
        onboarding.record_serve_success()
    _stub_pull_io(monkeypatch)

    out = _Terminal()
    with patch.object(sys, "stdout", out):
        cli.pull_command(SimpleNamespace(**args_kwargs))
    assert out.getvalue().rstrip().endswith(f"Next: rapid-mlx chat {expected_alias}")


@pytest.mark.parametrize(
    "model_alias",
    [
        "embeddinggemma-300m-8bit",
        "minimax-h3-image",
        "mlx-community/Qwen3.5-4B-MLX-4bit",  # bare repo, not a catalog alias
        "some-org/unknown-embedding-model",
    ],
)
def test_pull_non_chat_models_do_not_print_next_chat(
    monkeypatch, tmp_path, model_alias
):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path / "state"))
    _stub_pull_io(monkeypatch)

    out = _Terminal()
    with patch.object(sys, "stdout", out):
        cli.pull_command(SimpleNamespace(model=model_alias))
    assert "Next: rapid-mlx chat" not in out.getvalue()


def test_pull_next_chat_is_not_written_to_piped_output(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path / "state"))
    _stub_pull_io(monkeypatch)

    out = io.StringIO()
    with patch.object(sys, "stdout", out):
        cli.pull_command(SimpleNamespace(model="qwen3.5-4b-4bit"))
    assert "Next: rapid-mlx chat" not in out.getvalue()


def test_cancelled_first_chat_does_not_hide_the_hint(monkeypatch, tmp_path):
    """``last_chat_model`` is written before the model boots, so it proves nothing."""
    state = tmp_path / "state"
    state.mkdir()
    (state / "last_chat_model").write_text("lfm2.5-2.6b-4bit")
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(state))
    assert fr.has_started_a_model() is False


def test_pull_next_chat_never_breaks_a_finished_download(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path / "state"))
    _stub_pull_io(monkeypatch)

    def _boom():
        raise ValueError("catalog unreadable")

    monkeypatch.setattr("rapid_mlx.model_aliases.list_profiles", _boom)
    out = _Terminal()
    with patch.object(sys, "stdout", out):
        cli._print_pull_next_step(SimpleNamespace(), "qwen3.5-4b-4bit", None)
    assert out.getvalue() == ""


# ---------------------------------------------------------------------------
# offer_first_chat()
# ---------------------------------------------------------------------------


def _offer(monkeypatch, tmp_path, answer, *, tty=True, env=None):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(fr.sys, "stdin", _Terminal() if tty else io.StringIO())
    monkeypatch.setattr(fr.sys, "stdout", _Terminal())
    calls = []

    def fake_input(prompt):
        calls.append("ask")
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr(fr, "_run_chat_child", lambda: calls.append("run"))
    fr.offer_first_chat()
    return calls


@pytest.mark.parametrize("answer", ["", "y", "YES "])
def test_offer_first_chat_yes_runs_chat(monkeypatch, tmp_path, answer):
    assert _offer(monkeypatch, tmp_path, answer) == ["ask", "run"]


@pytest.mark.parametrize("answer", ["n", "later", EOFError(), KeyboardInterrupt()])
def test_offer_first_chat_no_returns_without_running(monkeypatch, tmp_path, answer):
    assert _offer(monkeypatch, tmp_path, answer) == ["ask"]


def test_offer_first_chat_asks_once_per_install(monkeypatch, tmp_path):
    assert _offer(monkeypatch, tmp_path, "n") == ["ask"]
    assert _offer(monkeypatch, tmp_path, "") == []


@pytest.mark.parametrize("env", [{"CI": "1"}, {"TERM": "dumb"}])
def test_offer_first_chat_silent_in_automation(monkeypatch, tmp_path, env):
    assert _offer(monkeypatch, tmp_path, "", env=env) == []
    assert not (tmp_path / "first_chat_offered").exists()


def test_offer_first_chat_silent_without_terminal_or_after_a_model(
    monkeypatch, tmp_path
):
    assert _offer(monkeypatch, tmp_path, "", tty=False) == []
    (tmp_path / "first_serve_success").touch()
    assert _offer(monkeypatch, tmp_path, "") == []


def test_offer_first_chat_silent_when_state_dir_is_unusable(monkeypatch, tmp_path):
    blocker = tmp_path / "file"
    blocker.touch()
    assert _offer(monkeypatch, blocker / "state", "") == []


def test_chat_child_survives_ctrl_c_and_restores_the_handler(monkeypatch):
    import signal
    import subprocess

    seen = {}

    class _Child:
        def __init__(self, argv, preexec_fn):
            seen["argv"] = argv[1:]
            seen["parent_ignores"] = signal.getsignal(signal.SIGINT) is signal.SIG_IGN
            seen["child_resets"] = callable(preexec_fn)

        def wait(self):
            return 0

    before = signal.getsignal(signal.SIGINT)
    monkeypatch.setattr(subprocess, "Popen", _Child)
    fr._run_chat_child()
    assert seen == {
        "argv": ["-m", "rapid_mlx", "chat"],
        "parent_ignores": True,
        "child_resets": True,
    }
    assert signal.getsignal(signal.SIGINT) is before

    from rapid_mlx.telemetry import state as telemetry_state

    monkeypatch.setattr(telemetry_state, "_cli_kill_switch_active", True)
    fr._run_chat_child()
    assert seen["argv"] == ["-m", "rapid_mlx", "--no-telemetry", "chat"]

    def _missing(argv, preexec_fn):
        raise OSError("no interpreter")

    monkeypatch.setattr(subprocess, "Popen", _missing)
    fr._run_chat_child()
    assert signal.getsignal(signal.SIGINT) is before
