# SPDX-License-Identifier: Apache-2.0
"""CPU-only workgroup contracts, plus an isolated macOS thread-exit regression."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from rapid_mlx import lattice
from rapid_mlx.lattice import scheduling
from rapid_mlx.runtime import perf_workgroup as perf


@pytest.fixture
def native(monkeypatch):
    monkeypatch.delenv("RAPID_MLX_BENCHMARK_KNOBS", raising=False)
    monkeypatch.setattr(lattice, "overlay_profile", lambda: lattice.defaults.Profile())
    monkeypatch.setattr(
        scheduling,
        "_runtime_device_info",
        lambda: {"device_name": "Apple M3 Ultra", "architecture": "applegpu_g15d"},
    )
    monkeypatch.setattr(perf.sys, "platform", "darwin")
    monkeypatch.delenv("RAPID_MLX_STEP_WORKGROUP", raising=False)
    audio = SimpleNamespace(AudioWorkIntervalCreate=Mock(return_value=123))
    system = SimpleNamespace(
        **{
            name: Mock(return_value=0)
            for name in (
                "os_workgroup_join",
                "os_workgroup_leave",
                "os_workgroup_interval_start",
                "os_workgroup_interval_finish",
            )
        },
        mach_absolute_time=Mock(return_value=100),
        pthread_self=Mock(return_value=456),
        pthread_set_qos_class_self_np=Mock(return_value=0),
    )

    def get_qos(thread, qos_cls, rel_prio):
        qos_cls._obj.value = 0x15
        rel_prio._obj.value = 0
        return 0

    system.pthread_get_qos_class_np = Mock(side_effect=get_qos)
    monkeypatch.setattr(perf.time, "CLOCK_THREAD_CPUTIME_ID", 16, raising=False)
    monkeypatch.setattr(perf.time, "perf_counter_ns", Mock(return_value=0))
    monkeypatch.setattr(
        perf.time,
        "clock_gettime_ns",
        Mock(return_value=0),
        raising=False,
    )

    def timebase(ptr):
        ptr._obj.numer = 125
        ptr._obj.denom = 3
        return 0

    system.mach_timebase_info = Mock(side_effect=timebase)
    loader = Mock(side_effect=[audio, system])
    monkeypatch.setattr(perf.ctypes, "CDLL", loader)
    return SimpleNamespace(audio=audio, system=system, loader=loader)


@pytest.mark.parametrize("reason", ["platform", "environment", "symbol", "library"])
def test_unavailable_is_lazy_noop(native, monkeypatch, reason):
    if reason == "platform":
        monkeypatch.setattr(perf.sys, "platform", "linux")
    elif reason == "environment":
        monkeypatch.setenv("RAPID_MLX_STEP_WORKGROUP", "0")
    elif reason == "symbol":
        del native.system.os_workgroup_interval_finish
    else:
        native.loader.side_effect = OSError("unavailable")
    wg = perf.StepWorkgroup()
    native.loader.assert_not_called()
    for _ in range(2):
        with wg.interval():
            pass
    native.audio.AudioWorkIntervalCreate.assert_not_called()
    if reason in ("platform", "environment"):
        native.loader.assert_not_called()


@pytest.mark.parametrize(
    ("failure", "raises"),
    [
        (name, raises)
        for name in ("create", "join", "timebase", "start", "finish")
        for raises in (False, True)
    ]
    + [("leave", True), ("clock", True)],
)
def test_native_failure_disables_without_raising(native, failure, raises, caplog):
    caplog.set_level("DEBUG", logger=perf.__name__)
    target = {
        "create": native.audio.AudioWorkIntervalCreate,
        "join": native.system.os_workgroup_join,
        "timebase": native.system.mach_timebase_info,
        "start": native.system.os_workgroup_interval_start,
        "finish": native.system.os_workgroup_interval_finish,
        "leave": native.system.os_workgroup_leave,
        "clock": native.system.mach_absolute_time,
    }[failure]
    target.side_effect = RuntimeError("native failure") if raises else None
    target.return_value = 0 if failure == "create" else 1
    wg = perf.StepWorkgroup()
    for _ in range(2):
        with wg.interval():
            pass
    assert target.call_count == 1
    assert sum("Step workgroup unavailable" in r.message for r in caplog.records) == 1
    assert native.system.os_workgroup_interval_finish.call_count == (
        1 if failure in ("finish", "leave") else 0
    )
    assert native.system.os_workgroup_leave.call_count == (
        1 if failure in ("start", "finish", "leave", "clock") else 0
    )
    if native.system.os_workgroup_leave.called:
        assert (
            native.system.os_workgroup_leave.call_args.args[1]
            is native.system.os_workgroup_join.call_args.args[1]
        )


def test_pairing_deadline_and_exception(native):
    wg = perf.StepWorkgroup()
    for fail in (False, True):
        try:
            with wg.interval():
                if fail:
                    raise ValueError("step failed")
        except ValueError as exc:
            assert str(exc) == "step failed"
    native.audio.AudioWorkIntervalCreate.assert_called_once()
    assert native.system.os_workgroup_join.call_count == 2
    assert native.system.os_workgroup_interval_start.call_count == 2
    assert native.system.os_workgroup_interval_finish.call_count == 2
    native.system.os_workgroup_interval_start.assert_called_with(
        123, 100, 100 + 50_000_000 * 3 // 125, None
    )
    joins = native.system.os_workgroup_join.call_args_list
    leaves = native.system.os_workgroup_leave.call_args_list
    assert len(leaves) == len(joins) == 2
    for join, leave in zip(joins, leaves, strict=True):
        assert join.args[0] == leave.args[0] == 123
        assert join.args[1] is leave.args[1]
    assert joins[0].args[1] is not joins[1].args[1]


@pytest.mark.parametrize("start_fails", [False, True])
@pytest.mark.parametrize("error", [ValueError, SystemExit, KeyboardInterrupt])
def test_step_exception_always_leaves(native, start_fails, error):
    wg = perf.StepWorkgroup()
    native.system.os_workgroup_interval_start.return_value = int(start_fails)
    with pytest.raises(error), wg.interval():
        raise error("step failed")
    native.system.os_workgroup_leave.assert_called_once()
    assert native.system.os_workgroup_interval_finish.call_count == int(not start_fails)
    assert not wg._lock.locked()


def test_idle_does_not_join(native):
    with perf.StepWorkgroup().interval(has_work=False):
        pass
    native.loader.assert_not_called()


def test_concurrent_use_skips_without_blocking(native):
    wg = perf.StepWorkgroup()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with wg.interval():

            def worker():
                with wg.interval():
                    return threading.get_ident()

            assert pool.submit(worker).result(timeout=5) != threading.get_ident()
            native.system.os_workgroup_join.assert_called_once()
            native.system.os_workgroup_leave.assert_not_called()
        pool.submit(worker).result(timeout=5)
    native.audio.AudioWorkIntervalCreate.assert_called_once()
    assert native.system.os_workgroup_join.call_count == 2
    assert native.system.os_workgroup_leave.call_count == 2


def test_initialization_contention_skips_and_failure_disables_all_threads(native):
    wg = perf.StepWorkgroup()
    creating = threading.Event()
    resume = threading.Event()

    def create(*_):
        creating.set()
        assert resume.wait(timeout=5)
        return 0

    native.audio.AudioWorkIntervalCreate.side_effect = create

    def worker():
        with wg.interval():
            pass

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(worker)
        try:
            assert creating.wait(timeout=5)
            worker()  # Must skip immediately, even while initialization is underway.
            native.audio.AudioWorkIntervalCreate.assert_called_once()
            native.system.os_workgroup_join.assert_not_called()
        finally:
            resume.set()
        future.result(timeout=5)
        worker()  # A different thread sees the process-wide disabled state.
    native.audio.AudioWorkIntervalCreate.assert_called_once()
    native.system.os_workgroup_join.assert_not_called()


def test_nested_use_skips(native):
    wg = perf.StepWorkgroup()
    with wg.interval(), wg.interval():
        native.system.os_workgroup_join.assert_called_once()
    native.system.os_workgroup_leave.assert_called_once()


@pytest.fixture
def engine(native):
    # Extract only the real tensor-free step methods for CPU-only CI.
    source = Path(__file__).parents[1] / "rapid_mlx" / "engine_core.py"
    tree = ast.parse(source.read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EngineCore"
    )
    cls.body = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"_step_once", "_step_coalesced", "generate_batch_sync"}
    ]
    # ``__package__`` resolves generate_batch_sync's ``from .request import``.
    namespace = {"step_workgroup": perf.StepWorkgroup(), "__package__": "rapid_mlx"}
    exec(
        compile(ast.Module(body=[cls], type_ignores=[]), str(source), "exec"), namespace
    )
    return namespace["EngineCore"]()


@pytest.mark.parametrize("method", ["_step_once", "_step_coalesced"])
@pytest.mark.parametrize("fail", [False, True])
def test_engine_brackets_each_step(native, engine, method, fail):
    events = []
    for name, event in (
        ("os_workgroup_join", "join"),
        ("os_workgroup_interval_start", "start"),
        ("os_workgroup_interval_finish", "finish"),
        ("os_workgroup_leave", "leave"),
    ):
        getattr(native.system, name).side_effect = lambda *_, event=event: (
            events.append(event) or 0
        )
    calls = 0

    def step():
        nonlocal calls
        calls += 1
        events.append("step")
        if fail and calls == (2 if method == "_step_coalesced" else 1):
            raise ValueError("step failed")
        return SimpleNamespace(finished_request_ids=[], has_work=True)

    engine.scheduler = SimpleNamespace(get_num_waiting=lambda: 0, step=step)
    if method == "_step_once":
        if fail:
            with pytest.raises(ValueError, match="step failed"):
                engine._step_once()
        else:
            assert engine._step_once().has_work
        count = 1
    else:
        outputs, error = engine._step_coalesced(3)
        count = 2 if fail else 3
        assert len(outputs) == (1 if fail else 3)
        assert isinstance(error, ValueError) if fail else error is None
    assert events == ["join", "start", "step", "finish", "leave"] * count


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS workgroup ABI")
def test_native_short_lived_thread_exits_in_subprocess():
    code = """
import ctypes
import threading
from rapid_mlx.runtime.perf_workgroup import StepWorkgroup
try:
    audio = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
    system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    getattr(audio, "AudioWorkIntervalCreate")
    for name in ("os_workgroup_join", "os_workgroup_leave",
                 "os_workgroup_interval_start", "os_workgroup_interval_finish",
                 "mach_absolute_time", "mach_timebase_info", "pthread_self",
                 "pthread_get_qos_class_np", "pthread_set_qos_class_self_np"):
        getattr(system, name)
except (OSError, AttributeError):
    raise SystemExit(77)
wg = StepWorkgroup()
completed = []
def worker():
    for use_workgroup in (True, False, True, False):
        wg._use_workgroup = use_workgroup
        with wg.interval():
            assert not wg._disabled
            completed.append(True)
thread = threading.Thread(target=worker)
thread.start()
thread.join(timeout=10)
assert not thread.is_alive()
assert len(completed) == 4
assert wg._wg and not wg._disabled
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[1],
        env={**os.environ, "RAPID_MLX_STEP_WORKGROUP": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode == 77:
        pytest.skip("native workgroup library or symbol unavailable")
    assert result.returncode == 0, result.stdout + result.stderr


def test_generate_batch_sync_brackets_each_step(native, engine):
    from rapid_mlx.request import SamplingParams

    events = []
    native.system.os_workgroup_join.side_effect = lambda *_: events.append("join") or 0
    native.system.os_workgroup_leave.side_effect = lambda *_: events.append("leave")
    pending = []

    def add_request(request):
        pending.append(request.request_id)

    def step():
        events.append("step")
        rid = pending.pop(0)
        done = SimpleNamespace(request_id=rid, finished=True)
        return SimpleNamespace(outputs=[done])

    engine.scheduler = SimpleNamespace(
        add_request=add_request,
        has_requests=lambda: bool(pending),
        step=step,
        remove_finished_request=lambda rid: None,
    )
    outputs = engine.generate_batch_sync([[1], [2]], SamplingParams(max_tokens=1))
    assert [o.finished for o in outputs] == [True, True]
    assert events == ["join", "step", "leave"] * 2


def sampled_step(wg, monkeypatch, wall_ns, cpu_ns):
    monkeypatch.setattr(perf.time, "perf_counter_ns", Mock(side_effect=[0, wall_ns]))
    monkeypatch.setattr(perf.time, "clock_gettime_ns", Mock(side_effect=[0, cpu_ns]))
    with wg.interval():
        pass
    perf.time.clock_gettime_ns.assert_has_calls(
        [call(wg._thread_clock), call(wg._thread_clock)]
    )


def test_duty_transitions_and_hysteresis(native, monkeypatch):
    wg = perf.StepWorkgroup()
    for _ in range(20):
        sampled_step(wg, monkeypatch, 20_000_000, 14_000_000)
        assert wg._use_workgroup
    for _ in range(20):
        sampled_step(wg, monkeypatch, 20_000_000, 20_000_000)
    assert not wg._use_workgroup
    assert native.system.pthread_set_qos_class_self_np.called
    joins = native.system.os_workgroup_join.call_count
    for _ in range(20):
        sampled_step(wg, monkeypatch, 20_000_000, 14_000_000)
        assert not wg._use_workgroup
    assert native.system.os_workgroup_join.call_count == joins
    for _ in range(20):
        sampled_step(wg, monkeypatch, 20_000_000, 2_000_000)
    assert wg._use_workgroup
    assert native.system.os_workgroup_join.call_count > joins


@pytest.mark.parametrize(
    ("use_workgroup", "cpu_ns"), [(True, 16_000_000), (False, 12_000_000)]
)
def test_duty_threshold_is_inclusive(use_workgroup, cpu_ns):
    wg = perf.StepWorkgroup()
    wg._use_workgroup = use_workgroup
    wg._ema_cpu_ns = float(cpu_ns)
    wg._update_duty(20_000_000, cpu_ns)
    assert wg._use_workgroup is not use_workgroup


def test_mtp_tiny_cpu_drain_steps_do_not_dominate(native, monkeypatch):
    wg = perf.StepWorkgroup()
    for _ in range(30):
        sampled_step(wg, monkeypatch, 20_000_000, 2_000_000)
        for _ in range(3):
            sampled_step(wg, monkeypatch, 240_000, 240_000)
            assert wg._use_workgroup
    native.system.pthread_set_qos_class_self_np.assert_not_called()


@pytest.mark.parametrize(
    ("wall_ns", "cpu_ns", "sample_wall", "sample_cpu"),
    [
        (200_000_000, 40_000_000, 50_000_000, 10_000_000),
        (20_000_000, -1, 20_000_000, 0),
        (20_000_000, 30_000_000, 20_000_000, 20_000_000),
        (200_000_000, 300_000_000, 50_000_000, 50_000_000),
    ],
)
def test_duty_sample_cap_and_cpu_clamp(wall_ns, cpu_ns, sample_wall, sample_cpu):
    wg = perf.StepWorkgroup()
    wg._update_duty(wall_ns, cpu_ns)
    assert wg._ema_wall_ns == 0.75 * 20_000_000 + 0.25 * sample_wall
    assert wg._ema_cpu_ns == 0.75 * 10_000_000 + 0.25 * sample_cpu


@pytest.mark.parametrize("wall_ns", [0, -1])
def test_nonpositive_wall_is_noop(wall_ns):
    wg = perf.StepWorkgroup()
    wg._update_duty(wall_ns, 100)
    assert (wg._ema_wall_ns, wg._ema_cpu_ns, wg._use_workgroup) == (
        20_000_000.0,
        10_000_000.0,
        True,
    )


@pytest.mark.parametrize(
    ("qos", "priority", "restored"),
    [
        (0x15, -3, (0x15, -3)),
        (0x00, -2, (0x15, 0)),
        (0x21, 0, None),
        (0x21, -1, (0x21, -1)),
    ],
)
@pytest.mark.parametrize("error", [None, ValueError, SystemExit, KeyboardInterrupt])
def test_qos_saved_and_restored(native, qos, priority, restored, error):
    def get_qos(thread, qos_cls, rel_prio):
        assert thread == 456
        qos_cls._obj.value = qos
        rel_prio._obj.value = priority
        return 0

    native.system.pthread_get_qos_class_np.side_effect = get_qos
    wg = perf.StepWorkgroup()
    wg._use_workgroup = False

    def step():
        with wg.interval():
            if error:
                raise error("step failed")

    if error:
        with pytest.raises(error, match="step failed"):
            step()
    else:
        step()
    expected = [] if restored is None else [call(0x21, 0), call(*restored)]
    assert native.system.pthread_set_qos_class_self_np.call_args_list == expected
    native.system.os_workgroup_join.assert_not_called()
    assert not wg._disabled
    assert not wg._lock.locked()
    assert wg._ema_wall_ns == 20_000_000.0


@pytest.mark.parametrize("failure", ["get", "set", "restore"])
@pytest.mark.parametrize("raises", [False, True])
def test_qos_failure_disables(native, failure, raises):
    wg = perf.StepWorkgroup()
    wg._use_workgroup = False
    result = RuntimeError("qos failure") if raises else 1
    target = (
        native.system.pthread_get_qos_class_np
        if failure == "get"
        else native.system.pthread_set_qos_class_self_np
    )
    target.side_effect = [0, result] if failure == "restore" else [result]
    for _ in range(2):
        with wg.interval():
            pass
    assert wg._disabled
    assert not wg._lock.locked()
    assert target.call_count == (2 if failure == "restore" else 1)


@pytest.mark.parametrize("use_workgroup", [True, False])
@pytest.mark.parametrize("clock", ["perf_counter_ns", "clock_gettime_ns"])
@pytest.mark.parametrize("at_end", [False, True])
def test_sampling_failure_still_cleans_up(
    native, monkeypatch, use_workgroup, clock, at_end
):
    wg = perf.StepWorkgroup()
    wg._use_workgroup = use_workgroup
    failure = RuntimeError("clock failed")
    monkeypatch.setattr(
        perf.time, clock, Mock(side_effect=[0, failure] if at_end else [failure])
    )
    with wg.interval():
        pass
    assert wg._disabled
    assert not wg._lock.locked()
    assert native.system.os_workgroup_interval_finish.call_count == int(use_workgroup)
    assert native.system.os_workgroup_leave.call_count == int(use_workgroup)
    if not use_workgroup:
        assert native.system.pthread_set_qos_class_self_np.call_args_list == [
            call(0x21, 0),
            call(0x15, 0),
        ]


@pytest.mark.parametrize(
    "missing",
    [
        "pthread_self",
        "pthread_get_qos_class_np",
        "pthread_set_qos_class_self_np",
        "CLOCK_THREAD_CPUTIME_ID",
    ],
)
def test_missing_qos_or_thread_clock_disables(native, monkeypatch, missing):
    if missing == "CLOCK_THREAD_CPUTIME_ID":
        monkeypatch.delattr(perf.time, missing)
    else:
        delattr(native.system, missing)
    wg = perf.StepWorkgroup()
    with wg.interval():
        pass
    assert wg._disabled
    native.audio.AudioWorkIntervalCreate.assert_not_called()


@pytest.mark.parametrize(
    "chip,adaptive",
    [
        ("M3 Ultra", True),
        ("M4 Pro", False),
        ("M5 Max", False),
        ("M3 Max", False),
        ("unknown", False),
    ],
)
def test_chip_placement_policy(native, monkeypatch, chip, adaptive):
    monkeypatch.setattr(
        scheduling, "_runtime_device_info", lambda: {"device_name": f"Apple {chip}"}
    )
    wg = perf.StepWorkgroup()
    for _ in range(20):
        monkeypatch.setattr(
            perf.time, "perf_counter_ns", Mock(side_effect=[0, 20_000_000])
        )
        monkeypatch.setattr(
            perf.time, "clock_gettime_ns", Mock(side_effect=[0, 20_000_000])
        )
        with wg.interval():
            pass
        if not adaptive:
            perf.time.clock_gettime_ns.assert_not_called()
    assert wg._duty_switch_enabled is adaptive
    assert wg._use_workgroup is not adaptive
    assert wg._mode_switches == int(adaptive)
    if adaptive:
        assert wg._qos_time_ns > 0
        for _ in range(20):
            sampled_step(wg, monkeypatch, 20_000_000, 0)
        assert wg._use_workgroup
        assert wg._mode_switches == 2
    else:
        native.system.pthread_set_qos_class_self_np.assert_not_called()
        assert wg._workgroup_time_ns == 400_000_000
        assert wg._qos_time_ns == 0


@pytest.mark.parametrize("info", [{"device_name": "Apple M3 Ultra"}, {}, None, []])
@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("raw", ["Apple M4 Pro", ""])
def test_runtime_device_info(monkeypatch, info, fails, raw):
    from rapid_mlx import chip_tier

    device_info = (
        Mock(side_effect=RuntimeError("MLX unavailable"))
        if fails
        else Mock(return_value=info)
    )
    core = SimpleNamespace(device_info=device_info)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    fallback = Mock(return_value=SimpleNamespace(raw=raw))
    monkeypatch.setattr(chip_tier, "detect_chip_tier", fallback)
    result = scheduling._runtime_device_info()
    if not fails and isinstance(info, dict) and info:
        assert result == info
        assert result is not info
        fallback.assert_not_called()
    else:
        assert result == ({"device_name": raw} if raw else {})
        fallback.assert_called_once()


def test_policy_resolution_failure_is_safe(monkeypatch, caplog):
    monkeypatch.setattr(
        scheduling, "resolve", Mock(side_effect=RuntimeError("bad profile"))
    )
    with caplog.at_level("DEBUG", logger=scheduling.__name__):
        assert scheduling.step_workgroup_duty_switch_enabled({}) is False
    assert "Step workgroup duty policy unavailable" in caplog.text
    assert "bad profile" in caplog.text


@pytest.mark.parametrize("chip,enabled", [("M4 Pro", True), ("M3 Ultra", False)])
def test_benchmark_policy_override(native, monkeypatch, chip, enabled):
    import json

    monkeypatch.setattr(
        scheduling, "_runtime_device_info", lambda: {"device_name": f"Apple {chip}"}
    )
    monkeypatch.setenv(
        "RAPID_MLX_BENCHMARK_KNOBS", json.dumps({"step_workgroup_duty_switch": enabled})
    )
    wg = perf.StepWorkgroup()
    with wg.interval():
        pass
    assert wg._duty_switch_enabled is enabled


@pytest.mark.parametrize("adaptive", [False, True])
def test_stats_accounting_and_rate_limit(native, monkeypatch, adaptive):
    monkeypatch.setattr(perf, "step_workgroup_duty_switch_enabled", lambda: adaptive)
    debug = Mock()
    monkeypatch.setattr(perf.logger, "debug", debug)
    wg = perf.StepWorkgroup()
    tick = perf._OBSERVABILITY_LOG_INTERVAL_NS

    def step(start):
        monkeypatch.setattr(
            perf.time, "perf_counter_ns", Mock(side_effect=[start, start + 20_000_000])
        )
        monkeypatch.setattr(
            perf.time, "clock_gettime_ns", Mock(side_effect=[0, 20_000_000])
        )
        with wg.interval():
            pass

    step(0)
    debug.assert_not_called()
    # Put the EMA at the threshold so this step switches only its successor.
    wg._ema_cpu_ns = 16_000_000
    step(tick)
    assert debug.call_count == 1
    assert wg._workgroup_time_ns == 40_000_000
    assert wg._qos_time_ns == 0
    assert wg._mode_switches == int(adaptive)
    args = debug.call_args.args
    assert args[1:6] == (
        "adaptive" if adaptive else "workgroup",
        "qos" if adaptive else "workgroup",
        int(adaptive),
        40.0,
        0.0,
    )
    step(tick + 1)
    assert debug.call_count == 1
    step(2 * tick)
    assert debug.call_count == 2
    assert wg._workgroup_time_ns == (40_000_000 if adaptive else 80_000_000)
    assert wg._qos_time_ns == (40_000_000 if adaptive else 0)
    if adaptive:
        for _ in range(20):
            sampled_step(wg, monkeypatch, 20_000_000, 0)
        assert wg._mode_switches == 2
        assert wg._use_workgroup
