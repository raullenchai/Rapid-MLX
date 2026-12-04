# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import psutil
import pytest

from rapid_mlx.cli_parser import build_parser
from rapid_mlx.doctor import env_health as eh
from rapid_mlx.doctor.cli import doctor_command, report_document


@pytest.fixture
def probes(monkeypatch):
    snapshot = Mock(return_value={})
    processes = Mock(return_value=[])
    monkeypatch.setattr(eh.hardware, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(eh.hardware, "run_conditions", snapshot)
    monkeypatch.setattr(psutil, "process_iter", processes)
    return snapshot, processes


def process(name, *argv):
    return SimpleNamespace(info={"name": name, "cmdline": argv or None})


@pytest.mark.parametrize("thermal", ["serious", "critical"])
@pytest.mark.parametrize("pressure", ["warning", "critical"])
def test_adverse_speed_conditions(probes, capsys, thermal, pressure):
    snapshot, processes = probes
    snapshot.return_value = dict(
        low_power_mode=True,
        thermal_state=thermal,
        memory_pressure=pressure,
        power_source="battery",
    )
    processes.return_value = [
        process("ollama"),
        process("LM Studio"),
        process(None, "/Users/private/bin/lms"),
        process("llama-server"),
        process("llama.cpp"),
        process("mlx_lm.server"),
        process("python", "/Users/private/bin/vllm", "secret-argument"),
        process("exo"),
    ]
    args = build_parser().parse_args(["doctor", "--only", "speed"])
    with pytest.raises(SystemExit) as result:
        doctor_command(args)
    assert result.value.code == 0
    output = capsys.readouterr().out
    assert "◆ Speed conditions" in output
    for label in (
        "Low Power Mode is on → System Settings › Battery › Low Power Mode: Off",
        f"Mac is {thermal} (thermal throttling) → let it cool, keep vents clear",
        f"Memory pressure is {pressure} → close other apps or use a smaller model",
        "Running on battery → plug in",
        "Other local inference engines: LM Studio, Ollama, exo, llama.cpp, mlx_lm.server, vLLM"
        " → they share GPU memory and bandwidth; quit them for best speed",
    ):
        assert f"  ⚠ {label}\n" in output
    assert "/Users/private" not in output and "secret-argument" not in output
    snapshot.assert_called_once_with(command_timeout_s=0.15)


def test_healthy_speed_conditions_and_section_filter(probes):
    snapshot, processes = probes
    snapshot.return_value = dict(
        low_power_mode=False,
        thermal_state="nominal",
        memory_pressure="normal",
        power_source="ac",
    )
    processes.return_value = [
        process("rapid-mlx", "/bin/rapid-mlx", "serve", "ollama"),
        process("vllm-mlx", "/bin/vllm"),
        process("ollama-helper"),
        process("python", "/bin/python", "-m", "http.server"),
        process("python3", "/bin/python3", "-m"),
        process(None),
    ]
    report = eh.run_all(only={"speed"})
    (section,) = report_document(report)["sections"]
    assert section["id"] == "speed"
    assert section["checks"][-1]["summary"].endswith("None detected")
    assert [check["status"] for check in section["checks"]] == ["ok"] * 5
    args = build_parser().parse_args(["doctor", "--only", "speed", "--skip", "speed"])
    assert not eh.run_all(only=set(args.only), skip=set(args.skip)).sections
    snapshot.assert_called_once()
    processes.assert_called_once()


def test_speed_probe_errors_are_skipped(probes):
    snapshot, processes = probes
    snapshot.side_effect = OSError("private snapshot error")
    processes.side_effect = psutil.AccessDenied()
    section = eh.section_speed()
    assert len(section.checks) == 5
    assert all(check.status is eh.CheckStatus.SKIPPED for check in section.checks)
    assert all(check.label.endswith("Unknown") for check in section.checks)


def test_speed_process_scan_stops_at_deadline(probes):
    _, processes = probes
    processes.return_value = [process("ollama")]
    assert eh._other_inference_engines(0) is None


def test_other_platform_skips_speed_probes(probes, monkeypatch):
    snapshot, processes = probes
    monkeypatch.setattr(eh.hardware, "is_apple_silicon", lambda: False)
    assert all(
        check.status is eh.CheckStatus.SKIPPED for check in eh.section_speed().checks
    )
    snapshot.assert_not_called()
    processes.assert_not_called()


def test_fair_thermal_state_is_not_a_warning(probes):
    snapshot, _ = probes
    snapshot.return_value = dict(thermal_state="fair")
    checks = {check.id: check for check in eh.section_speed().checks}
    assert checks["speed.thermal_state"].label == "Thermal state: Fair"
    assert checks["speed.thermal_state"].status == eh.CheckStatus.OK


@pytest.mark.parametrize(
    ("argv", "engine"),
    [
        (
            ("/usr/bin/python3", "-m", "mlx_lm.server", "--port", "8080"),
            "mlx_lm.server",
        ),
        (("python3.12", "-m", "vllm.entrypoints.openai.api_server"), "vLLM"),
        (("/opt/py/bin/python", "-m", "llama_cpp.server"), "llama.cpp"),
    ],
)
def test_python_module_launches_are_detected(probes, argv, engine):
    _, processes = probes
    processes.return_value = [process("Python", *argv)]
    assert eh._other_inference_engines(float("inf")) == {engine}
