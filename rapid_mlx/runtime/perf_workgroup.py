# SPDX-License-Identifier: Apache-2.0
"""Best-effort macOS performance-core scheduling for individual decode steps.

Where enabled by Lattice, a time-weighted CPU duty cycle selects AudioWorkInterval for GPU-waiting steps
and elevated thread QoS for CPU-bound steps, with hysteresis. Membership and QoS
changes are scoped to each step. Concurrent steps skip without waiting, and
frameworks are loaded lazily.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

from ..lattice.scheduling import step_workgroup_duty_switch_enabled

logger = logging.getLogger(__name__)

# Scheduling hint, not a timeout: roughly one decode round, including GPU wait.
STEP_DEADLINE_MS = 50
_OS_CLOCK_MACH_ABSOLUTE_TIME = 32
_QOS_CLASS_USER_INTERACTIVE = 0x21
_QOS_CLASS_DEFAULT = 0x15
_QOS_CLASS_UNSPECIFIED = 0x00
_DUTY_EMA_ALPHA = 0.25
_DUTY_SAMPLE_CAP_NS = STEP_DEADLINE_MS * 1_000_000
_DUTY_INIT_WALL_NS = 20_000_000.0
_DUTY_INIT_CPU_NS = 10_000_000.0
_CPU_BOUND_ENTER_DUTY = 0.80
_CPU_BOUND_EXIT_DUTY = 0.60
_OBSERVABILITY_LOG_INTERVAL_NS = 60 * 1_000_000_000

# Measured Qwen4-35B-A3B served decode tok/s (E2E random prompts, 2 reps):
# - M3 Ultra: main 139/77.5 (512/4k) -> adaptive 156/100.8 (large win)
# - M5 Max:   neutral (126/111 vs 127/110; MTP 49.5 vs 49.5)
# - M4 Pro:   512 neutral (92.2 vs 91.8), 4k regresses 83.2/79.8 vs
#             87.9/87.6 (-5..-9%)
# Thus Lattice's step_workgroup_duty_switch enables adaptive placement by
# default only on M3 Ultra-class hardware; other chips keep plain workgroup.


class _Timebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


class StepWorkgroup:
    """Best-effort interval guard; the module singleton owns the shared group."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._attempted = False
        self._disabled = False
        self._wg: int | None = None
        self._deadline_ticks = 0
        self._system: ctypes.CDLL | None = None
        self._thread_clock = 0
        self._use_workgroup = True
        self._duty_switch_enabled = False
        self._mode_switches = 0
        self._workgroup_time_ns = 0
        self._qos_time_ns = 0
        self._last_stats_log_ns: int | None = None
        self._ema_wall_ns = _DUTY_INIT_WALL_NS
        self._ema_cpu_ns = _DUTY_INIT_CPU_NS

    def _disable(self, error: object) -> None:
        if not self._disabled:
            logger.debug("Step workgroup unavailable: %s", error)
        self._disabled = True

    def _initialize(self) -> None:
        self._attempted = True
        if (
            sys.platform != "darwin"
            or os.environ.get("RAPID_MLX_STEP_WORKGROUP") == "0"
        ):
            self._disabled = True
            return
        self._duty_switch_enabled = step_workgroup_duty_switch_enabled()
        try:
            audio = ctypes.CDLL(
                "/System/Library/Frameworks/CoreAudio.framework/CoreAudio"
            )
            system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            # Resolve every symbol before creating anything (older macOS: no-op).
            audio.AudioWorkIntervalCreate.argtypes = [
                ctypes.c_char_p,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            audio.AudioWorkIntervalCreate.restype = ctypes.c_void_p
            for name, args, result in (
                ("os_workgroup_join", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int),
                ("os_workgroup_leave", [ctypes.c_void_p, ctypes.c_void_p], None),
                (
                    "os_workgroup_interval_start",
                    [
                        ctypes.c_void_p,
                        ctypes.c_uint64,
                        ctypes.c_uint64,
                        ctypes.c_void_p,
                    ],
                    ctypes.c_int,
                ),
                (
                    "os_workgroup_interval_finish",
                    [ctypes.c_void_p, ctypes.c_void_p],
                    ctypes.c_int,
                ),
                ("pthread_self", [], ctypes.c_void_p),
                (
                    "pthread_get_qos_class_np",
                    [
                        ctypes.c_void_p,
                        ctypes.POINTER(ctypes.c_uint32),
                        ctypes.POINTER(ctypes.c_int),
                    ],
                    ctypes.c_int,
                ),
                (
                    "pthread_set_qos_class_self_np",
                    [ctypes.c_uint32, ctypes.c_int],
                    ctypes.c_int,
                ),
                ("mach_absolute_time", [], ctypes.c_uint64),
                ("mach_timebase_info", [ctypes.POINTER(_Timebase)], ctypes.c_int),
            ):
                func = getattr(system, name)
                func.argtypes = args
                func.restype = result
            self._thread_clock = int(getattr(time, "CLOCK_THREAD_CPUTIME_ID"))  # noqa: B009
            self._system = system
            timebase = _Timebase()
            if system.mach_timebase_info(ctypes.byref(timebase)) != 0 or not (
                timebase.numer and timebase.denom
            ):
                raise RuntimeError("mach_timebase_info failed")
            self._deadline_ticks = max(
                1, STEP_DEADLINE_MS * 1_000_000 * timebase.denom // timebase.numer
            )
            self._wg = audio.AudioWorkIntervalCreate(
                b"rapid-mlx-step", _OS_CLOCK_MACH_ABSOLUTE_TIME, None
            )
            if not self._wg:
                raise RuntimeError("AudioWorkIntervalCreate failed")
        except Exception as exc:
            self._disable(exc)

    def _elevate_qos(self, system: ctypes.CDLL) -> tuple[int, int] | None:
        qos_cls = ctypes.c_uint32()
        rel_prio = ctypes.c_int()
        if (
            system.pthread_get_qos_class_np(
                system.pthread_self(), ctypes.byref(qos_cls), ctypes.byref(rel_prio)
            )
            != 0
        ):
            raise RuntimeError("pthread_get_qos_class_np failed")
        if (qos_cls.value, rel_prio.value) == (_QOS_CLASS_USER_INTERACTIVE, 0):
            return None
        if system.pthread_set_qos_class_self_np(_QOS_CLASS_USER_INTERACTIVE, 0) != 0:
            raise RuntimeError("pthread_set_qos_class_self_np failed")
        return int(qos_cls.value), int(rel_prio.value)

    def _restore_qos(self, system: ctypes.CDLL, qos_cls: int, rel_prio: int) -> None:
        try:
            if qos_cls == _QOS_CLASS_UNSPECIFIED:
                qos_cls, rel_prio = _QOS_CLASS_DEFAULT, 0
            if system.pthread_set_qos_class_self_np(qos_cls, rel_prio) != 0:
                raise RuntimeError("pthread_set_qos_class_self_np restore failed")
        except Exception as exc:
            self._disable(exc)

    def _update_duty(self, wall_ns: int, cpu_ns: int) -> None:
        if wall_ns <= 0:
            return
        clamped_cpu = min(max(cpu_ns, 0), wall_ns)
        if wall_ns > _DUTY_SAMPLE_CAP_NS:
            scale = _DUTY_SAMPLE_CAP_NS / wall_ns
            sample_wall = float(_DUTY_SAMPLE_CAP_NS)
            sample_cpu = clamped_cpu * scale
        else:
            sample_wall = float(wall_ns)
            sample_cpu = float(clamped_cpu)
        keep = 1.0 - _DUTY_EMA_ALPHA
        self._ema_wall_ns = keep * self._ema_wall_ns + _DUTY_EMA_ALPHA * sample_wall
        self._ema_cpu_ns = keep * self._ema_cpu_ns + _DUTY_EMA_ALPHA * sample_cpu
        duty = self._ema_cpu_ns / self._ema_wall_ns
        if self._use_workgroup and duty >= _CPU_BOUND_ENTER_DUTY:
            self._use_workgroup = False
            self._mode_switches += 1
        elif not self._use_workgroup and duty <= _CPU_BOUND_EXIT_DUTY:
            self._use_workgroup = True
            self._mode_switches += 1

    def _maybe_log_stats(self, now_ns: int) -> None:
        if self._last_stats_log_ns is None:
            self._last_stats_log_ns = now_ns
            return
        if now_ns - self._last_stats_log_ns >= _OBSERVABILITY_LOG_INTERVAL_NS:
            self._last_stats_log_ns = now_ns
            logger.debug(
                "Step workgroup policy=%s mode=%s switches=%d "
                "workgroup_ms=%.3f qos_ms=%.3f duty=%.3f",
                "adaptive" if self._duty_switch_enabled else "workgroup",
                "workgroup" if self._use_workgroup else "qos",
                self._mode_switches,
                self._workgroup_time_ns / 1_000_000,
                self._qos_time_ns / 1_000_000,
                self._ema_cpu_ns / self._ema_wall_ns,
            )

    @contextmanager
    def interval(self, *, has_work: bool = True) -> Iterator[None]:
        if not has_work or self._disabled or not self._lock.acquire(blocking=False):
            yield
            return
        joined = False
        started = False
        step_ok = False
        prior_qos = None
        wall_t0 = None
        cpu_t0 = 0
        try:
            try:
                token = ctypes.create_string_buffer(256)  # opaque, per-call token
                if not self._attempted:
                    self._initialize()
                if not self._disabled and self._system is not None:
                    step_used_workgroup = self._use_workgroup
                    if step_used_workgroup:
                        if self._system.os_workgroup_join(self._wg, token) != 0:
                            raise RuntimeError("os_workgroup_join failed")
                        joined = True
                        now = self._system.mach_absolute_time()
                        if (
                            self._system.os_workgroup_interval_start(
                                self._wg, now, now + self._deadline_ticks, None
                            )
                            != 0
                        ):
                            raise RuntimeError("os_workgroup_interval_start failed")
                        started = True
                    else:
                        prior_qos = self._elevate_qos(self._system)
                    wall_t0 = time.perf_counter_ns()
                    if self._duty_switch_enabled:
                        cpu_t0 = time.clock_gettime_ns(self._thread_clock)
            except Exception as exc:
                self._disable(exc)
            yield
            step_ok = True
        finally:
            # Leave even when start fails, finish fails, or the step raises.
            try:
                if step_ok and wall_t0 is not None and not self._disabled:
                    try:
                        wall_t1 = time.perf_counter_ns()
                        wall_ns = wall_t1 - wall_t0
                        if wall_ns > 0:
                            if step_used_workgroup:
                                self._workgroup_time_ns += wall_ns
                            else:
                                self._qos_time_ns += wall_ns
                        if self._duty_switch_enabled:
                            self._update_duty(
                                wall_ns,
                                time.clock_gettime_ns(self._thread_clock) - cpu_t0,
                            )
                        self._maybe_log_stats(wall_t1)
                    except Exception as exc:
                        self._disable(exc)
                try:
                    if started and self._system is not None:
                        if (
                            self._system.os_workgroup_interval_finish(self._wg, None)
                            != 0
                        ):
                            raise RuntimeError("os_workgroup_interval_finish failed")
                except Exception as exc:
                    self._disable(exc)
                finally:
                    try:
                        if joined and self._system is not None:
                            self._system.os_workgroup_leave(self._wg, token)
                    except Exception as exc:
                        self._disable(exc)
                if prior_qos is not None and self._system is not None:
                    self._restore_qos(self._system, *prior_qos)
            finally:
                self._lock.release()


step_workgroup = StepWorkgroup()
