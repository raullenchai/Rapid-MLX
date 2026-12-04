# SPDX-License-Identifier: Apache-2.0

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import psutil
import pytest

from rapid_mlx.cli_parser import build_parser
from rapid_mlx.doctor import speed
from rapid_mlx.doctor.cli import doctor_command

_FIXTURES = Path(__file__).parent / "fixtures"
_CHIP = "Apple M5 Pro"
_REPO = "mlx-community/Qwen3.5-9B-4bit"


@pytest.fixture
def rows():
    return json.loads((_FIXTURES / "doctor_speed_summary.json").read_text())["rows"]


def doctor(*flags):
    args = build_parser().parse_args(["doctor", "--speed", *flags])
    with pytest.raises(SystemExit) as exc:
        doctor_command(args)
    return exc.value.code


@pytest.fixture(autouse=True)
def mock_process_scan(monkeypatch):
    monkeypatch.setattr("rapid_mlx.control.protocol.discover", lambda: [])
    process_iter = Mock(return_value=[])
    monkeypatch.setattr(psutil, "process_iter", process_iter)
    return process_iter


@pytest.fixture
def benchmark_child(monkeypatch):
    child = MagicMock()
    monkeypatch.setattr(speed.subprocess, "Popen", child)

    def setup(run, *, stderr=(), status=0):
        child.return_value.__enter__.return_value = Mock(
            stdout=io.StringIO(json.dumps(run)),
            stderr=stderr,
            wait=Mock(return_value=status),
        )
        return child

    return setup


@pytest.mark.parametrize("json_output", [False, True])
@pytest.mark.parametrize("state", ["lan", "starting", "uninspectable", "unknown_port"])
def test_serve_process_blocks_measurement(
    monkeypatch, capsys, mock_process_scan, state, json_output
):
    host = "192.168.1.4" if state == "lan" else "127.0.0.1"
    port = 0 if state == "unknown_port" else 8002
    argv = ["rapid-mlx", "serve", "running-model", "--host", host, "--port", str(port)]
    proc = Mock(pid=42, info={"pid": 42, "cmdline": argv, "create_time": 1234.5})
    proc.net_connections.return_value = []
    if state == "lan":
        proc.net_connections.return_value = [
            SimpleNamespace(
                status=psutil.CONN_LISTEN, laddr=SimpleNamespace(ip=host, port=port)
            )
        ]
    elif state == "uninspectable":
        argv.append("--future-option")
        proc.net_connections.side_effect = psutil.AccessDenied(42)
    mock_process_scan.return_value = [proc]
    measure = Mock(
        side_effect=AssertionError("benchmark started with a running server")
    )
    monkeypatch.setattr(speed, "_measure", measure)
    flags = ("--json", "--model", "other") if json_output else ()
    assert doctor(*flags) == 2

    captured = capsys.readouterr()
    unknown_details = state in ("uninspectable", "unknown_port")
    message = (
        "A Rapid-MLX server process (pid 42) is running."
        if unknown_details
        else "A Rapid-MLX server is running running-model, configured for port 8002."
    )
    if json_output:
        expected = dict(schema_version=1, error="server_running")
        if unknown_details:
            expected.update(pid=42, message=message)
        else:
            expected.update(model="running-model", port=8002)
        assert json.loads(captured.out) == expected
    else:
        assert captured.err.startswith(f"{message}\n")
        assert "Stop it first, then run: rapid-mlx doctor --speed" in captured.err
        if not unknown_details:
            assert captured.err.endswith(" --model running-model\n")
    measure.assert_not_called()
    proc.net_connections.assert_not_called()


def test_compare_prefers_method_and_falls_back(rows):
    mtp = dict(rows[4], execution={"speculative_method": "mtp"})
    rows.append(dict(mtp, contributor_decode=[{"key": "a", "median": 80}]))
    community, alternatives = speed._compare(rows, _CHIP, 48, _REPO, 10, "mtp")
    assert (community["median"], community["n_contributors"]) == (18.5, 2)
    assert community["match"] == "same_chip_and_memory"
    assert community["speculative_methods"] == ["mtp"]
    assert not community["method_fallback"]
    fallback, matched = alternatives
    assert fallback["model"] == "qwen3.5-4b-4bit" and fallback["method_fallback"]
    assert fallback["speculative_methods"] == ["none"]
    assert matched["model"] == "qwen3.6-35b-4bit" and not matched["method_fallback"]
    assert matched["median"] == 80
    community, _ = speed._compare(rows, _CHIP, 48, _REPO, 10, "none")
    assert (community["match"], community["median"]) == ("same_chip", 90)
    community, _ = speed._compare(rows, _CHIP, 96, _REPO, 10, "dflash")
    assert community["speculative_methods"] == ["mtp", "none"]
    assert community["method_fallback"] and community["median"] == 20


def test_stats_skips_invalid_contributors():
    rows = [
        {"contributor_decode": {}},
        {
            "contributor_decode": [
                None,
                {"median": 100},
                {"key": "bool", "median": True},
                {"key": "missing"},
                {"key": "valid", "median": 20.5},
            ]
        },
    ]
    stats = speed._stats(rows, "none")
    assert (stats["n_contributors"], stats["median"]) == (1, 20.5)


def test_resolve_falls_back_when_alias_has_no_plan(monkeypatch):
    requested = "qwen3.5-4b-4bit"
    plan = Mock(side_effect=[ValueError, {"model": {"repo_id": _REPO}}])
    monkeypatch.setattr(speed, "plan_for_alias", plan)
    alias, repo, note = speed._resolve(requested)
    assert (alias, repo) == ("qwen3.5-9b-4bit", _REPO)
    assert requested in note
    assert [call.args for call in plan.call_args_list] == [(requested,), (alias,)]


@pytest.mark.parametrize("source", ["offline", "available", "unavailable"])
def test_summary(monkeypatch, rows, source):
    monkeypatch.setattr(speed, "hub_offline_mode_active", lambda: source == "offline")
    fetch = Mock(return_value=io.StringIO(json.dumps({"rows": rows})))
    monkeypatch.setattr(speed, "urlopen", fetch)
    if source == "offline":
        assert speed._summary() == ([], "Offline. Showing your measurement only.")
        fetch.assert_not_called()
    elif source == "available":
        assert speed._summary() == (rows, None)
        fetch.assert_called_once_with(speed._SUMMARY_URL, timeout=5)
    else:
        fetch.side_effect = OSError
        assert speed._summary() == (
            [],
            "Community measurements are unavailable. Showing your measurement only.",
        )


@pytest.mark.parametrize("json_output", [False, True])
def test_speed_report(monkeypatch, capsys, rows, json_output, benchmark_child):
    run = json.loads((_FIXTURES / "community_bench_cached_run.json").read_text())
    run["execution"]["task"]["language"].pop("speculative_decoding")
    machine = run["machine"]
    machine["profile"].update(chip=_CHIP, memory_gib=48)
    machine["conditions_before"].update(low_power_mode=True, power_source="battery")
    machine["conditions_after"].update(
        thermal_state="serious", memory_pressure="warning"
    )
    for sample in run["measurements"]:
        sample["decode_duration_ms"] = 51_100
    monkeypatch.setattr(speed, "_summary", lambda: (rows[:2] + rows[4:], None))

    def stderr():
        yield "\x1eWarming up\n"
        assert "Warming up" in capsys.readouterr().err
        yield '\x1e{"event":"case_started"}\n'

    child = benchmark_child(run, stderr=() if json_output else stderr())
    flags = ("--json", "--model", "unregistered") if json_output else ()
    assert doctor(*flags) == 0
    command = child.call_args.args[0]
    assert command[3:7] == ["benchmark", "run", "qwen3.5-9b-4bit", "--json"]
    assert command[7:] == ([] if json_output else ["--progress"])
    out = capsys.readouterr()
    assert not out.err
    if json_output:
        report = json.loads(out.out)
        assert report["run_id"] == run["run_id"] and report["decode_tps"] == 10
        assert report["verdict"] == "slower" and report["community"]["method_fallback"]
        assert report["conditions_before"] == machine["conditions_before"]
        assert report["conditions_after"] == machine["conditions_after"]
        assert "unregistered" in report["model_note"]
    else:
        for line in (
            "Community runs used mtp; yours used none",
            "Low Power Mode is on → System Settings › Battery › Low Power Mode: Off",
            "Mac was serious (thermal throttling) → let it cool, keep vents clear",
            "Memory pressure was warning → close other apps or use a smaller model",
            "Running on battery → plug in",
        ):
            assert line in out.out


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        (10, "Normal speed for this model"),
        (5, "About 100% faster"),
        (
            None,
            "You'd be the first M5 Pro on this model. Add this run to the community leaderboard.",
        ),
    ],
)
def test_speed_report_peer_verdict(monkeypatch, capsys, rows, reference, message):
    run = json.loads((_FIXTURES / "community_bench_cached_run.json").read_text())
    run["machine"]["profile"].update(chip=_CHIP, memory_gib=48)
    for sample in run["measurements"]:
        sample["decode_duration_ms"] = 51_100
    peer = dict(rows[0], contributor_decode=[{"key": "peer", "median": reference}])
    monkeypatch.setattr(speed, "_summary", lambda: ([peer] if reference else [], None))
    monkeypatch.setattr(speed, "_measure", Mock(return_value=run))
    assert doctor() == 0
    assert message in capsys.readouterr().out


@pytest.fixture
def share_io(monkeypatch, benchmark_child):
    run = json.loads((_FIXTURES / "community_bench_cached_run.json").read_text())
    run["run_id"] = "run with spaces; echo example"
    command = "rapid-mlx benchmark share 'run with spaces; echo example'"
    benchmark_child(run)
    summary = Mock(return_value=([], None))
    monkeypatch.setattr(speed, "_summary", summary)

    prompt = Mock(return_value="")
    share = Mock(return_value=SimpleNamespace(returncode=7))
    monkeypatch.setattr("builtins.input", prompt)
    monkeypatch.setattr(speed.subprocess, "run", share)

    def invoke(*flags, stdin_tty=True, stdout_tty=True):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: stdin_tty)
        monkeypatch.setattr(sys.stdout, "isatty", lambda: stdout_tty)
        return doctor(*flags)

    return SimpleNamespace(
        run_id=run["run_id"],
        command=command,
        summary=summary,
        invoke=invoke,
        prompt=prompt,
        share=share,
    )


def test_speed_share_yes(capsys, share_io):
    share_io.prompt.return_value = " YES "
    assert share_io.invoke() == 0

    share_io.prompt.assert_called_once_with(
        "Share it? You'll see exactly what is sent first. [y/N] "
    )
    share_io.share.assert_called_once_with(
        [sys.executable, "-m", "rapid_mlx", "benchmark", "share", share_io.run_id],
        check=False,
    )
    assert "Not shared." not in capsys.readouterr().out


@pytest.mark.parametrize("answer", ["n", "", EOFError, KeyboardInterrupt])
def test_speed_share_declined(capsys, share_io, answer):
    if isinstance(answer, str):
        share_io.prompt.return_value = answer
    else:
        share_io.prompt.side_effect = answer
    assert share_io.invoke() == 0
    share_io.prompt.assert_called_once()
    share_io.share.assert_not_called()
    assert capsys.readouterr().out.endswith(
        f"Not shared. Share later: {share_io.command}\n"
    )


@pytest.mark.parametrize(
    ("stdin_tty", "stdout_tty", "note"),
    [
        (False, True, "Offline. Showing your measurement only."),
        (
            True,
            False,
            "Community measurements are unavailable. Showing your measurement only.",
        ),
    ],
)
def test_speed_share_noninteractive(capsys, share_io, stdin_tty, stdout_tty, note):
    share_io.summary.return_value = ([], note)
    assert share_io.invoke(stdin_tty=stdin_tty, stdout_tty=stdout_tty) == 0
    share_io.prompt.assert_not_called()
    share_io.share.assert_not_called()
    out = capsys.readouterr().out
    assert note in out
    assert out.endswith(
        "\n\nHelp people with a Mac like yours: add this run to the community leaderboard.\n"
        f"Share it: {share_io.command}\n"
    )


def test_speed_share_json(capsys, share_io):
    assert share_io.invoke("--json") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == 1
    assert report["share_command"] == share_io.command
    assert "Your result is the baseline for now." in report["community_note"]
    share_io.prompt.assert_not_called()
    share_io.share.assert_not_called()


def test_no_adverse_conditions(capsys):
    nominal = dict(thermal_state="nominal", memory_pressure="normal", power_source="ac")
    speed._render_conditions(nominal, {"thermal_state": "unknown"})
    assert capsys.readouterr().out.strip() == "No obvious cause found on this Mac."


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ((), "rapid-mlx doctor --speed --model 'evil; touch /tmp/x'"),
        (
            ("--model", "qwen3.5-4b-4bit"),
            "rapid-mlx doctor --speed --model qwen3.5-4b-4bit",
        ),
    ],
)
def test_retry_command_is_quoted_and_keeps_requested_model(
    monkeypatch, capsys, flags, expected
):
    monkeypatch.setattr(
        "rapid_mlx.cli._scan_running_servers",
        lambda: [(42, "8002", "evil; touch /tmp/x", None)],
    )
    monkeypatch.setattr(speed, "_measure", Mock(side_effect=AssertionError))
    assert doctor(*flags) == 2
    assert capsys.readouterr().err.endswith(f"Stop it first, then run: {expected}\n")


@pytest.mark.parametrize("run", [[], {"measurements": None}, {"measurements": [1]}])
def test_malformed_benchmark_json_is_a_controlled_failure(capsys, benchmark_child, run):
    benchmark_child(run)
    assert doctor("--json") == 1
    assert "error" in json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(
    ("status", "stderr", "message"),
    [
        (
            1,
            (
                '{"error": "earlier failure"}\n',
                '{"error": "benchmark failed"}\n',
                '{"error": 42}\n',
                "[]\n",
                "cleanup finished\n",
            ),
            "benchmark failed",
        ),
        (2, ("  unexpected benchmark output\n", "\n"), "unexpected benchmark output"),
        (2, (), "benchmark exited with status 2"),
        (0, (), "No completed pp2048-tg512 decode measurements"),
    ],
)
def test_speed_failure_on_stderr(capsys, benchmark_child, status, stderr, message):
    benchmark_child({"measurements": []}, stderr=stderr, status=status)
    assert doctor() == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.endswith(f"Speed check failed: {message}\n")


@pytest.mark.parametrize(
    "flag", [("--deep",), ("--summary",), ("--only", "system"), ("--dry-run",)]
)
def test_speed_rejects_other_doctor_modes(capsys, flag, benchmark_child):
    child = benchmark_child({"measurements": []})
    assert doctor(*flag) == 2
    assert f"--speed cannot be combined with {flag[0]}" in capsys.readouterr().err
    child.assert_not_called()
