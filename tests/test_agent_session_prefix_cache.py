# SPDX-License-Identifier: Apache-2.0
"""Agent-session prefix reuse on 16-32 GB Macs.

Measured failure (M3 Pro 18 GB, Qwen3.5-9B-4bit, Claude-Code-like session with
a ~23k-token system+tools prefix): every turn re-prefilled the whole prompt
(~70 s TTFT) because

1. the prefix-cache budget was 20% of *currently available* RAM, measured after
   the weights were resident (~0.8 GB), below one ~1 GB session entry, so the
   entry was dropped at store ("Cache entry too large");
2. when a boot happened to measure a budget the entry fit (~1.1 GB), the
   cache-self pressure trigger (90% of that budget) evicted the only entry
   right after the store;
3. a hybrid (recurrent-state) request stored BOTH its message-boundary
   snapshot and an N-token prompt entry that no later turn can use, and the
   second store LRU-evicted the first;
4. the shutdown save predicted ~6.4 s for a ~1 GB entry from a fixed 150 MB/s
   floor and skipped it under the 3.5 s SIGTERM budget.

Each test below pins one of those policies.
"""

from __future__ import annotations

import threading
from unittest.mock import MagicMock

import pytest

pytest.importorskip("mlx")
pytestmark = pytest.mark.requires_mlx

from rapid_mlx import memory_cache as mc
from rapid_mlx.memory_cache import (
    MemoryAwarePrefixCache,
    MemoryCacheConfig,
    session_floor_bytes,
)
from rapid_mlx.request import Request, SamplingParams
from rapid_mlx.scheduler import Scheduler, SchedulerConfig

GB = 1024**3
MB = 1024**2


class _MockArray:
    def __init__(self, nbytes: int):
        self.nbytes = nbytes


class _KVLayer:
    """Stands in for KVCache (trimmable attention layer)."""

    def __init__(self, nbytes: int):
        self.keys = _MockArray(nbytes // 2)
        self.values = _MockArray(nbytes // 2)
        self.offset = 0

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        return n


class _RecurrentLayer(_KVLayer):
    """Stands in for ArraysCache (GatedDeltaNet state, not trimmable)."""

    def is_trimmable(self) -> bool:
        return False


def _hybrid_cache(total_bytes: int) -> list:
    """Qwen3.5 layout: 1 attention layer per 3 recurrent layers."""
    per_layer = total_bytes // 4
    return [_KVLayer(per_layer)] + [_RecurrentLayer(per_layer) for _ in range(3)]


# --------------------------------------------------------------------------
# Budget: session floor from Metal headroom
# --------------------------------------------------------------------------


class TestSessionFloor:
    def test_floor_is_a_third_of_headroom_after_weights(self):
        # The measured 18 GB Mac: auto cap 11.6 GB, 5.2 GB resident weights.
        cap, resident = int(11.6 * GB), int(5.2 * GB)
        assert session_floor_bytes(cap, resident) == int((cap - resident) / 3)

    def test_floor_holds_one_23k_token_session_on_16_and_18_gb(self):
        # ~1 GB per 23k-token Qwen3.5-9B entry (958 MB measured). A 16 GB Mac
        # has a ~10.7 GB working set -> 0.9 x 10.7 = 9.6 GB auto cap.
        entry = 960 * MB
        assert session_floor_bytes(int(9.6 * GB), int(5.2 * GB)) > entry
        assert session_floor_bytes(int(11.6 * GB), int(5.2 * GB)) > entry

    def test_floor_is_capped_for_large_hosts(self):
        assert session_floor_bytes(200 * GB, 20 * GB) == 4 * GB

    @pytest.mark.parametrize(
        ("cap", "resident"), [(0, 0), (-1, 0), (8 * GB, 8 * GB), (8 * GB, 9 * GB)]
    )
    def test_no_floor_without_a_cap_or_headroom(self, cap, resident):
        assert session_floor_bytes(cap, resident) == 0


class TestComputeMemoryLimit:
    @pytest.fixture(autouse=True)
    def _no_env_override(self, monkeypatch):
        monkeypatch.delenv(mc.PREFIX_CACHE_MAX_BYTES_ENV, raising=False)

    def test_floor_raises_the_percent_of_available_budget(self, monkeypatch):
        monkeypatch.setattr(mc, "_get_available_memory", lambda: 4 * GB)
        cfg = MemoryCacheConfig(min_memory_bytes=2 * GB)
        assert cfg.compute_memory_limit() == 2 * GB

    def test_floor_never_lowers_the_percent_budget(self, monkeypatch):
        monkeypatch.setattr(mc, "_get_available_memory", lambda: 100 * GB)
        cfg = MemoryCacheConfig(min_memory_bytes=2 * GB)
        assert cfg.compute_memory_limit() == int(100 * GB * 0.20)

    def test_floor_applies_to_the_no_psutil_fallback(self, monkeypatch):
        monkeypatch.setattr(mc, "_get_available_memory", lambda: 0)
        assert MemoryCacheConfig(min_memory_bytes=3 * GB).compute_memory_limit() == (
            3 * GB
        )
        assert MemoryCacheConfig().compute_memory_limit() == int(8 * GB * 0.20)

    def test_explicit_budget_and_env_override_ignore_the_floor(self, monkeypatch):
        monkeypatch.setattr(mc, "_get_available_memory", lambda: 4 * GB)
        cfg = MemoryCacheConfig(max_memory_mb=256, min_memory_bytes=2 * GB)
        assert cfg.compute_memory_limit() == 256 * MB
        monkeypatch.setenv(mc.PREFIX_CACHE_MAX_BYTES_ENV, str(300 * MB))
        assert MemoryCacheConfig(min_memory_bytes=2 * GB).compute_memory_limit() == (
            300 * MB
        )

    def test_negative_floor_is_rejected(self):
        with pytest.raises(ValueError, match="min_memory_bytes"):
            MemoryCacheConfig(min_memory_bytes=-1)


# --------------------------------------------------------------------------
# Scheduler wiring + pressure / admission policy
# --------------------------------------------------------------------------

CAP = int(11.6 * GB)
RESIDENT = int(5.2 * GB)
FLOOR = session_floor_bytes(CAP, RESIDENT)


def _scheduler(monkeypatch, *, active: int = RESIDENT, **config_overrides) -> Scheduler:
    """Memory-aware scheduler on the measured 18 GB shape (small free RAM)."""
    active_box = [active]
    monkeypatch.delenv(mc.PREFIX_CACHE_MAX_BYTES_ENV, raising=False)
    monkeypatch.setattr(mc, "_get_available_memory", lambda: int(4.07 * GB))
    monkeypatch.setattr(Scheduler, "_resolve_metal_cap_bytes", lambda self: CAP)
    monkeypatch.setattr(
        Scheduler, "_current_metal_active_bytes", lambda self: active_box[0]
    )
    config = SchedulerConfig(
        enable_prefix_cache=True,
        use_memory_aware_cache=True,
        use_paged_cache=False,
        gpu_memory_utilization=0.9,
        hybrid_cache_entries=8,
        **config_overrides,
    )
    tokenizer = MagicMock()
    tokenizer.encode = lambda s: list(range(len(s)))
    sched = Scheduler(model=MagicMock(), tokenizer=tokenizer, config=config)
    sched._test_active = active_box  # lets a test move Metal active memory
    return sched


def test_scheduler_budget_uses_the_session_floor(monkeypatch):
    sched = _scheduler(monkeypatch)
    # 20% of 4.07 GB available is the 0.81 GB the 18 GB Mac measured; the
    # floor lifts it to a third of the 6.4 GB Metal headroom.
    assert int(4.07 * GB * 0.20) < 900 * MB
    assert sched.memory_aware_cache._max_memory == FLOOR
    assert sched._prefix_cache_session_floor_bytes() == FLOOR


def test_explicit_cache_percent_below_the_floor_is_kept_with_a_warning(
    monkeypatch, caplog
):
    import logging

    with caplog.at_level(logging.WARNING, logger="rapid_mlx.scheduler"):
        sched = _scheduler(
            monkeypatch, cache_memory_percent=0.05, cache_memory_percent_explicit=True
        )
    assert sched.memory_aware_cache._max_memory == int(4.07 * GB * 0.05)
    warnings = [
        r.getMessage() for r in caplog.records if "agent-session floor" in r.message
    ]
    assert len(warnings) == 1
    assert f"{FLOOR / MB:.1f} MB" in warnings[0]
    assert "0.05" in warnings[0]


def test_default_cache_percent_gets_the_floor_without_a_warning(monkeypatch, caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="rapid_mlx.scheduler"):
        sched = _scheduler(monkeypatch)
    assert sched.memory_aware_cache._max_memory == FLOOR
    assert not [r for r in caplog.records if "agent-session floor" in r.message]


def test_explicit_cache_percent_without_a_cap_logs_nothing(monkeypatch, caplog):
    import logging

    monkeypatch.setattr(Scheduler, "_prefix_cache_session_floor_bytes", lambda s: 0)
    with caplog.at_level(logging.WARNING, logger="rapid_mlx.scheduler"):
        sched = _scheduler(
            monkeypatch, cache_memory_percent=0.05, cache_memory_percent_explicit=True
        )
    assert sched.memory_aware_cache._max_memory == int(4.07 * GB * 0.05)
    assert not [r for r in caplog.records if "agent-session floor" in r.message]


def test_cli_distinguishes_an_explicit_cache_percent():
    from types import SimpleNamespace

    from rapid_mlx import cli

    assert cli._cache_memory_percent(SimpleNamespace(cache_memory_percent=None)) == 0.20
    assert cli._cache_memory_percent(SimpleNamespace()) == 0.20
    assert cli._cache_memory_percent(SimpleNamespace(cache_memory_percent=0.05)) == 0.05


def test_turn_two_extending_turn_one_hits_under_a_small_budget(monkeypatch):
    """Regression: the measured failure end to end at the cache layer."""
    sched = _scheduler(monkeypatch)
    cache = sched.memory_aware_cache
    system_and_tools = list(range(23_000))
    turn_1_boundary = system_and_tools + [1, 2, 3]
    entry_bytes = int(FLOOR * 0.95)  # above the 90% cache-self threshold

    assert cache.store(
        turn_1_boundary, _hybrid_cache(entry_bytes), message_boundary=True
    )
    # Engine-loop pressure tick right after the store (the pre-fix evictor
    # dropped the only entry here).
    assert sched.evict_prefix_cache_under_pressure() == 0
    assert tuple(turn_1_boundary) in cache._entries

    turn_2 = turn_1_boundary + [7, 8, 9, 10]
    result, remaining = cache.fetch(turn_2)
    assert result is not None
    assert remaining == [7, 8, 9, 10]


def test_cache_self_pressure_trims_older_entries_but_keeps_the_newest(monkeypatch):
    sched = _scheduler(monkeypatch)
    cache = sched.memory_aware_cache
    cache.store([1, 2, 3], _hybrid_cache(int(FLOOR * 0.04)))
    cache.store(list(range(100, 200)), _hybrid_cache(int(FLOOR * 0.9)))

    assert sched.evict_prefix_cache_under_pressure() == 1
    assert list(cache._entries) == [tuple(range(100, 200))]


def test_soft_metal_pressure_trims_older_entries_but_keeps_the_newest(monkeypatch):
    sched = _scheduler(monkeypatch)
    cache = sched.memory_aware_cache
    cache.store([1, 2, 3], _hybrid_cache(int(FLOOR * 0.04)))
    cache.store(list(range(100)), _hybrid_cache(int(FLOOR * 0.5)))
    # Between 90% of the cap and the cap: the finishing request's transient
    # state (measured 9.3 of a 9.6 GB cap on a hit turn).
    sched._test_active[0] = int(CAP * 0.97)

    assert sched.evict_prefix_cache_under_pressure() == 1
    assert list(cache._entries) == [tuple(range(100))]


def test_metal_pressure_at_the_cap_evicts_the_newest_entry(monkeypatch):
    sched = _scheduler(monkeypatch)
    cache = sched.memory_aware_cache
    cache.store(list(range(100)), _hybrid_cache(int(FLOOR * 0.95)))
    sched._test_active[0] = CAP  # real unified-memory pressure

    assert sched.evict_prefix_cache_under_pressure() >= 1
    assert len(cache._entries) == 0


def _request(rid: str, prompt_len: int) -> Request:
    return Request(
        request_id=rid,
        prompt="ignored",
        prompt_token_ids=list(range(prompt_len)),
        sampling_params=SamplingParams(max_tokens=16),
    )


def test_admission_evicts_prefix_cache_before_rejecting(monkeypatch):
    sched = _scheduler(monkeypatch)
    cache = sched.memory_aware_cache
    cache.store([1, 2], _hybrid_cache(64 * MB))
    cache.store(list(range(10, 20)), _hybrid_cache(64 * MB))
    # Over cap until the prefix cache yields; each eviction frees 1 GB here.
    sched._test_active[0] = CAP + GB // 2

    def _evict(
        keep_mru: bool = False,
        *,
        spill=False,
        _orig=sched._evict_one_prefix_cache_entry,
    ):
        evicted = _orig(keep_mru=keep_mru)
        if evicted:
            sched._test_active[0] -= GB
        return evicted

    monkeypatch.setattr(sched, "_evict_one_prefix_cache_entry", _evict)
    monkeypatch.setattr(sched, "_estimate_request_kv_bytes", lambda _r: 0)
    before = sched.num_prefix_cache_pressure_evictions

    sched._enforce_metal_cap_at_admission(_request("admit-after-evict", 8))

    assert len(cache._entries) == 1  # only the LRU entry had to go
    assert sched.num_prefix_cache_pressure_evictions == before + 1
    assert sched.num_metal_cap_violations == 0


def test_admission_still_rejects_when_the_cache_cannot_free_enough(monkeypatch):
    from rapid_mlx.scheduler import BackpressureError

    sched = _scheduler(monkeypatch)
    cache = sched.memory_aware_cache
    cache.store([1, 2], _hybrid_cache(64 * MB))
    sched._test_active[0] = CAP * 2  # evicting 64 MB cannot fix this
    monkeypatch.setattr(sched, "_estimate_request_kv_bytes", lambda _r: 0)

    with pytest.raises(BackpressureError):
        sched._enforce_metal_cap_at_admission(_request("reject", 8))
    assert len(cache._entries) == 0
    assert sched.num_metal_cap_violations == 1


# --------------------------------------------------------------------------
# Prompt-entry policy for hybrid (non-trimmable) caches
# --------------------------------------------------------------------------


def _register(sched: Scheduler, uid: int, prompt_len: int) -> Request:
    req = _request(f"req-{uid}", prompt_len)
    sched.requests[req.request_id] = req
    sched.uid_to_request_id[uid] = req.request_id
    sched.request_id_to_uid[req.request_id] = uid
    return req


@pytest.mark.parametrize("tail", [1, 16, 64])
def test_restored_boundary_keeps_both_documents_under_pressure(monkeypatch, tail):
    sched = _scheduler(monkeypatch)
    cache = sched.memory_aware_cache
    cache._max_memory = 10 * MB
    first = list(range(128))
    second = list(range(500, 628))
    assert cache.store(first, _hybrid_cache(4 * MB), message_boundary=True)
    assert cache.store(second, _hybrid_cache(4 * MB), message_boundary=True)
    req = _register(sched, 71, 128 + tail)
    req.prompt_token_ids = first + list(range(1000, 1000 + tail))
    req.prefix_boundary = 128

    sched._fetch_memory_aware_prefix(req)
    sched._resolve_snapshot_boundary(req)

    assert req.cached_tokens == 128
    assert req._cache_snapshot_boundary == 128
    assert req._cache_snapshot_stored
    assert req._boundary_snapshot_taken
    sched._prompt_cache_save_cb(71, _hybrid_cache(4 * MB))
    assert set(cache._entries) == {tuple(first), tuple(second)}
    req.output_token_ids = [7, 8]
    req._extracted_cache = _hybrid_cache(4 * MB)
    sched.running[req.request_id] = req
    sched._cleanup_finished({req.request_id})
    assert set(cache._entries) == {tuple(first), tuple(second)}


@pytest.mark.parametrize(
    "case",
    [
        "long_tail",
        "unmarked",
        "dense",
        "new_boundary",
        "internal",
        "invalid",
        "earlier",
    ],
)
def test_restored_boundary_retention_is_narrow(monkeypatch, case):
    sched = _scheduler(monkeypatch)
    cache = sched.memory_aware_cache
    boundary = list(range(128))
    layers = [_KVLayer(4 * MB)] if case == "dense" else _hybrid_cache(4 * MB)
    assert cache.store(boundary, layers, message_boundary=case != "unmarked")
    tail = 65 if case == "long_tail" else 64 if case == "new_boundary" else 16
    req = _register(sched, 72, 128 + tail)
    req.prompt_token_ids = boundary + list(range(1000, 1000 + tail))
    req.prefix_boundary = 128
    if case == "new_boundary":
        req.prefix_boundary = 160
    elif case == "internal":
        req.prefix_boundary = 0
    elif case == "invalid":
        req.prefix_boundary = len(req.prompt_token_ids)
    elif case == "earlier":
        req.prefix_boundary = 127

    sched._fetch_memory_aware_prefix(req)
    sched._resolve_snapshot_boundary(req)

    assert req.cached_tokens == 128
    assert not getattr(req, "_cache_snapshot_stored", False)


def test_restored_boundary_retention_uses_prefill_tile_alignment(monkeypatch):
    sched = _scheduler(monkeypatch)
    sched._prefill_tile_rows_cached = 32
    boundary = list(range(128))
    assert sched.memory_aware_cache.store(
        boundary, _hybrid_cache(4 * MB), message_boundary=True
    )
    req = _register(sched, 73, 144)
    req.prefix_boundary = 129

    sched._fetch_memory_aware_prefix(req)
    assert sched._resolve_snapshot_boundary(req) == 0

    assert req.cached_tokens == 128
    assert req.prefix_boundary == 129
    assert req._cache_snapshot_boundary == 128
    assert req._cache_snapshot_stored


def test_restored_boundary_evicted_before_split_planning_is_not_retained(monkeypatch):
    sched = _scheduler(monkeypatch)
    assert sched.memory_aware_cache.store(
        list(range(128)), _hybrid_cache(4 * MB), message_boundary=True
    )
    req = _register(sched, 74, 144)
    req.prefix_boundary = 128
    sched._fetch_memory_aware_prefix(req)
    sched.memory_aware_cache.clear()

    sched._resolve_snapshot_boundary(req)

    assert req.cached_tokens == 128
    assert not getattr(req, "_cache_snapshot_stored", False)


def test_restored_boundary_evicted_after_planning_keeps_prompt_fallback(monkeypatch):
    sched = _scheduler(monkeypatch)
    cache = sched.memory_aware_cache
    cache._max_memory = 10 * MB
    assert cache.store(list(range(128)), _hybrid_cache(4 * MB), message_boundary=True)
    req = _register(sched, 75, 144)
    req.prefix_boundary = 128
    sched._fetch_memory_aware_prefix(req)
    sched._resolve_snapshot_boundary(req)
    assert req._cache_snapshot_stored
    cache.clear()

    sched._prompt_cache_save_cb(75, _hybrid_cache(4 * MB))

    assert tuple(req.prompt_token_ids) in cache._entries
    req.output_token_ids = [7, 8]
    req._extracted_cache = _hybrid_cache(4 * MB)
    sched.running[req.request_id] = req
    sched._cleanup_finished({req.request_id})
    # The prompt entry remains usable by an extension with a different suffix.
    restored, remaining = cache.fetch(req.prompt_token_ids + [999])
    assert restored is not None
    assert remaining == [999]


@pytest.mark.parametrize("defer_cold", [False, True])
def test_restored_boundary_insert_failure_rearms_cold_snapshot(monkeypatch, defer_cold):
    sched = _scheduler(monkeypatch)
    sched._prefill_tile_rows_cached = 32
    assert sched.memory_aware_cache.store(
        list(range(128)), _hybrid_cache(4 * MB), message_boundary=True
    )
    req = _register(sched, 76, 144)
    req.prefix_boundary = 129
    sched._fetch_memory_aware_prefix(req)
    sched.waiting.append(req)
    generator = MagicMock()
    generator.insert.side_effect = RuntimeError("cached insert rejected")
    generator.insert_segments.return_value = [101]
    sched.batch_generator = generator
    monkeypatch.setattr(sched, "_ensure_batch_generator", MagicMock(return_value=True))
    monkeypatch.setattr(sched, "_get_request_sampler", lambda _r: MagicMock())
    monkeypatch.setattr(sched, "_register_uid_processors", MagicMock())
    monkeypatch.setattr(sched, "_validate_cache", lambda _c: True)

    if defer_cold:
        # The warm request fits, but its rejected cache makes cold admission
        # too expensive for this cohort. Reset retention before deferring it.
        monkeypatch.setattr(
            sched, "_prefill_cohort_fits", lambda request: request.cached_tokens > 0
        )
        assert sched._schedule_waiting() == []
        assert req in sched.waiting
        generator.insert_segments.assert_not_called()
        assert req.cached_tokens == 0
        assert not req._cache_snapshot_restored
        assert not req._cache_snapshot_stored
        assert not req._boundary_snapshot_taken
        assert req._cache_snapshot_boundary == 128
        monkeypatch.setattr(sched, "_prefill_cohort_fits", lambda request: True)

    assert sched._schedule_waiting() == [req]

    generator.insert.assert_called_once()
    assert generator.insert_segments.call_args.kwargs["caches"] is None
    assert generator.insert_segments.call_args.args[0] == [
        [list(range(128)), list(range(128, 144))]
    ]
    assert req.cached_tokens == 0
    assert not req._cache_snapshot_restored
    assert not req._cache_snapshot_stored
    assert not req._boundary_snapshot_taken
    assert req._cache_snapshot_boundary == 128


@pytest.mark.parametrize("lost", ["metadata", "backend"])
def test_restored_retention_without_its_boundary_preserves_fallback(monkeypatch, lost):
    sched = _scheduler(monkeypatch)
    cache = sched.memory_aware_cache
    cache._max_memory = 10 * MB
    assert cache.store(list(range(128)), _hybrid_cache(4 * MB), message_boundary=True)
    req = _register(sched, 78, 144)
    req.prefix_boundary = 128
    sched._fetch_memory_aware_prefix(req)
    sched._resolve_snapshot_boundary(req)
    layers = _hybrid_cache(4 * MB)
    assert sched._boundary_snapshot_supersedes(req, layers, 144)

    if lost == "backend":
        sched.memory_aware_cache = None
        assert not sched._boundary_snapshot_supersedes(req, layers, 144)
        return

    del req._cache_snapshot_boundary
    sched._prompt_cache_save_cb(78, layers)
    assert tuple(req.prompt_token_ids) in cache._entries
    req.output_token_ids = [7, 8]
    req._extracted_cache = _hybrid_cache(4 * MB)
    sched.running[req.request_id] = req
    sched._cleanup_finished({req.request_id})
    # Missing restored metadata must not suppress the completion under pressure.
    assert tuple(req.prompt_token_ids + req.output_token_ids) in cache._entries


def test_restored_boundary_completion_decision_blocks_concurrent_eviction(monkeypatch):
    from rapid_mlx import scheduler as scheduler_module

    sched = _scheduler(monkeypatch)
    cache = sched.memory_aware_cache
    cache._max_memory = 10 * MB
    key = tuple(range(128))
    assert cache.store(list(key), _hybrid_cache(4 * MB), message_boundary=True)
    assert cache.store(list(range(500, 628)), _hybrid_cache(4 * MB))
    req = _register(sched, 77, 144)
    req.prefix_boundary = 128
    sched._fetch_memory_aware_prefix(req)
    sched._resolve_snapshot_boundary(req)
    attempted = threading.Event()
    outcome = {}

    def evict_if_possible():
        acquired = cache._lock.acquire(blocking=False)
        outcome["evicted"] = acquired
        if acquired:
            try:
                cache._evict_entry_locked(key, "pressure")
            finally:
                cache._lock.release()
        attempted.set()

    def estimate_with_concurrent_pressure(_layers):
        worker = threading.Thread(target=evict_if_possible)
        worker.start()
        worker.join(timeout=2)
        assert attempted.is_set(), "eviction attempt did not finish"
        return 4 * MB

    monkeypatch.setattr(
        scheduler_module, "estimate_kv_cache_memory", estimate_with_concurrent_pressure
    )

    assert not sched._protect_boundary_behind_completion(req, _hybrid_cache(4 * MB))
    assert not outcome["evicted"]
    assert key in cache._entries


def test_hybrid_prompt_entry_skipped_after_a_stored_boundary(monkeypatch):
    sched = _scheduler(monkeypatch)
    req = _register(sched, 7, 40)
    req.prefix_boundary = 30
    req._cache_snapshot_stored = True
    sched.memory_aware_cache.store = MagicMock(return_value=True)

    sched._prompt_cache_save_cb(7, _hybrid_cache(4 * MB))

    sched.memory_aware_cache.store.assert_not_called()


def test_hybrid_prompt_entry_kept_when_no_boundary_was_stored(monkeypatch):
    sched = _scheduler(monkeypatch)
    _register(sched, 8, 40)
    sched.memory_aware_cache.store = MagicMock(return_value=True)
    layers = _hybrid_cache(4 * MB)

    sched._prompt_cache_save_cb(8, layers)

    sched.memory_aware_cache.store.assert_called_once_with(
        list(range(40)), layers, evict_prefixes=False
    )


def test_trimmable_prompt_entry_kept_after_a_stored_boundary(monkeypatch):
    sched = _scheduler(monkeypatch)
    req = _register(sched, 9, 40)
    req._cache_snapshot_stored = True
    sched.memory_aware_cache.store = MagicMock(return_value=True)
    layers = [_KVLayer(4 * MB)]

    sched._prompt_cache_save_cb(9, layers)

    sched.memory_aware_cache.store.assert_called_once_with(
        list(range(40)), layers, evict_prefixes=False
    )


# --------------------------------------------------------------------------
# Shutdown save: measured throughput instead of the fixed 150 MB/s floor
# --------------------------------------------------------------------------


def test_throughput_probe_measures_and_cleans_up(tmp_path):
    bps = mc._probe_write_bytes_per_sec(str(tmp_path))
    assert bps > 0
    assert list(tmp_path.iterdir()) == []


def test_throughput_probe_reports_zero_on_an_unwritable_dir(tmp_path):
    assert mc._probe_write_bytes_per_sec(str(tmp_path / "missing")) == 0.0


def _saved_entry_count(tmp_path, probe_bps: float, monkeypatch) -> int:
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    monkeypatch.setattr(mc, "_probe_write_bytes_per_sec", lambda _d: probe_bps)
    cache = MemoryAwarePrefixCache(MagicMock(), MemoryCacheConfig(max_memory_mb=64))
    layer = KVCache()
    keys = mx.ones((1, 2, 64, 8), dtype=mx.float32)
    layer.update_and_fetch(keys, keys)
    cache.store(list(range(64)), [layer])
    entry_bytes = next(iter(cache._entries.values())).memory_bytes
    # Budget that fits the entry at >= 500 MB/s but not at the 150 MB/s floor.
    budget_sec = entry_bytes / (500 * MB)
    snap = tmp_path / "snap"
    cache.save_to_disk(
        str(snap), should_abort=lambda predicted_sec=0.0: predicted_sec > budget_sec
    )
    loaded = MemoryAwarePrefixCache(MagicMock(), MemoryCacheConfig(max_memory_mb=64))
    return loaded.load_from_disk(str(snap)) if snap.exists() else 0


def test_budgeted_save_uses_measured_throughput(tmp_path, monkeypatch):
    assert _saved_entry_count(tmp_path, 1024 * MB, monkeypatch) == 1


def test_budgeted_save_keeps_the_floor_on_a_slow_disk(tmp_path, monkeypatch):
    assert _saved_entry_count(tmp_path, 10 * MB, monkeypatch) == 0


def test_hybrid_prompt_entry_kept_when_the_boundary_is_far_back(monkeypatch):
    # Fallback (dummy-LCP) boundaries can sit before a long last message; the
    # N-token entry then saves more than the bounded gap, so keep it.
    sched = _scheduler(monkeypatch)
    req = _register(sched, 10, 400)
    req.prefix_boundary = 100
    req._cache_snapshot_stored = True
    sched.memory_aware_cache.store = MagicMock(return_value=True)
    layers = _hybrid_cache(4 * MB)

    sched._prompt_cache_save_cb(10, layers)

    sched.memory_aware_cache.store.assert_called_once_with(
        list(range(400)), layers, evict_prefixes=False
    )


def test_internal_snapshot_is_not_a_message_boundary(monkeypatch):
    sched = _scheduler(monkeypatch)
    req = _register(sched, 11, 40)
    req._cache_snapshot_boundary = 39
    req._cache_snapshot_is_internal = True
    req._cache_snapshot_stored = True
    layers = _hybrid_cache(4 * MB)
    assert sched._boundary_snapshot_supersedes(req, layers, 40) is False
    assert sched._protect_boundary_behind_completion(req, layers) is True
    sched._touch_boundary_entry(req)  # no-op, must not raise


# --------------------------------------------------------------------------
# Completion (prompt + output) entry never displaces the boundary entry
# --------------------------------------------------------------------------


def _finish_with_completion(sched, uid, prompt_len, boundary, cache_bytes, output):
    req = _register(sched, uid, prompt_len)
    req.prefix_boundary = boundary
    req._cache_snapshot_stored = True
    req.output_token_ids = list(output)
    sched.running[req.request_id] = req
    boundary_tokens = list(range(boundary))
    assert sched.memory_aware_cache.store(
        boundary_tokens, _hybrid_cache(cache_bytes), message_boundary=True
    )
    req._extracted_cache = _hybrid_cache(cache_bytes)
    sched._cleanup_finished({req.request_id})
    return tuple(boundary_tokens), tuple(list(range(prompt_len)) + list(output))


def test_completion_entry_skipped_when_it_would_evict_the_boundary(monkeypatch):
    # 16 GB shape: one ~entry fits the floor, two do not.
    sched = _scheduler(monkeypatch)
    entry = int(FLOOR * 0.6)
    boundary_key, completion_key = _finish_with_completion(
        sched, 20, 500, 490, entry, [900, 901, 902]
    )
    assert list(sched.memory_aware_cache._entries) == [boundary_key]
    assert completion_key not in sched.memory_aware_cache._entries


def test_completion_entry_stored_behind_the_boundary_when_both_fit(monkeypatch):
    sched = _scheduler(monkeypatch)
    entry = int(FLOOR * 0.3)
    boundary_key, completion_key = _finish_with_completion(
        sched, 21, 500, 490, entry, [900, 901, 902]
    )
    # Boundary is most-recently-used, so any trim takes the completion first.
    assert list(sched.memory_aware_cache._entries) == [completion_key, boundary_key]


def test_trimmable_completion_entry_is_stored_normally(monkeypatch):
    sched = _scheduler(monkeypatch)
    req = _register(sched, 22, 50)
    req._cache_snapshot_stored = True
    req.prefix_boundary = 45
    req.output_token_ids = [7, 8]
    sched.running[req.request_id] = req
    req._extracted_cache = [_KVLayer(int(FLOOR * 2))]  # would not fit: no gate
    assert sched._protect_boundary_behind_completion(req, req._extracted_cache)


# --------------------------------------------------------------------------
# Long prefill reclaims the cache before its transient peak
# --------------------------------------------------------------------------


def _long_request(rid: str, tokens: int) -> Request:
    req = _request(rid, tokens)
    req.num_prompt_tokens = tokens
    return req


def test_cold_prefill_reclaims_the_cache_on_a_16gb_class_cap(monkeypatch):
    cap_16 = int(9.6 * GB)
    sched = _scheduler(monkeypatch)
    monkeypatch.setattr(sched, "_resolve_metal_cap_bytes", lambda: cap_16)
    monkeypatch.setattr(sched, "_resolve_kv_bytes_per_token", lambda: 32 * 1024)
    monkeypatch.setattr(sched, "_resolve_kv_fixed_baseline_bytes", lambda: 50 * MB)
    monkeypatch.setattr(sched, "_estimate_request_kv_bytes", lambda _r: int(0.75 * GB))
    cache = sched.memory_aware_cache
    cache.store(list(range(50_000, 50_100)), _hybrid_cache(GB))  # other session
    freed_by_evict = sched._test_active

    def _evict(
        keep_mru: bool = False,
        *,
        spill=False,
        _orig=sched._evict_one_prefix_cache_entry,
    ):
        ok = _orig(keep_mru=keep_mru)
        if ok:
            freed_by_evict[0] -= GB
        return ok

    monkeypatch.setattr(sched, "_evict_one_prefix_cache_entry", _evict)
    sched._test_active[0] = RESIDENT + GB

    req = _long_request("cold", 22_800)
    sched.add_request(req)

    assert req.remaining_tokens == req.prompt_token_ids  # cold miss
    assert len(cache._entries) == 0
    assert sched.num_metal_cap_violations == 0


def test_short_remaining_prefill_keeps_the_cache(monkeypatch):
    sched = _hybrid_reclaim_scheduler(monkeypatch)
    cache = sched.memory_aware_cache
    cache.store(list(range(100)), _hybrid_cache(64 * MB))
    req = _long_request("short", 50)
    req.remaining_tokens = list(range(50))
    assert sched._reclaim_prefix_cache_for_prefill(req) == 0
    assert len(cache._entries) == 1


def test_prefill_reclaim_is_a_no_op_without_a_cap_or_entries(monkeypatch):
    sched = _scheduler(monkeypatch)
    req = _long_request("empty", 10)
    assert sched._reclaim_prefix_cache_for_prefill(req) == 0  # no entries
    sched.memory_aware_cache.store(list(range(10)), _hybrid_cache(MB))
    monkeypatch.setattr(sched, "_resolve_metal_cap_bytes", lambda: 0)
    assert sched._reclaim_prefix_cache_for_prefill(req) == 0


def _hybrid_reclaim_scheduler(monkeypatch):
    sched = _scheduler(monkeypatch)
    monkeypatch.setattr(sched, "_resolve_kv_bytes_per_token", lambda: 32 * 1024)
    monkeypatch.setattr(sched, "_estimate_request_kv_bytes", lambda _r: 0)
    monkeypatch.setattr(sched, "_resolve_kv_fixed_baseline_bytes", lambda: 50 * MB)
    return sched


def test_prefill_reclaim_stops_when_an_eviction_frees_nothing(monkeypatch):
    # Lazily loaded entries (or buffers the request still shares) free no
    # Metal memory: one futile eviction must not flush the whole cache.
    sched = _hybrid_reclaim_scheduler(monkeypatch)
    sched.memory_aware_cache.store(list(range(10)), _hybrid_cache(MB))
    sched.memory_aware_cache.store(list(range(20, 30)), _hybrid_cache(MB))
    sched._test_active[0] = CAP * 2  # over the threshold regardless
    req = _long_request("futile", 10)
    req.remaining_tokens = list(range(10))
    assert sched._reclaim_prefix_cache_for_prefill(req) == 1
    assert len(sched.memory_aware_cache._entries) == 1


def test_prefill_reclaim_flushes_allocator_before_measuring_freed_memory(monkeypatch):
    import mlx.core as mx

    sched = _hybrid_reclaim_scheduler(monkeypatch)
    sched.memory_aware_cache.store(list(range(10)), _hybrid_cache(MB))
    sched.memory_aware_cache.store(list(range(20, 30)), _hybrid_cache(MB))
    sched._test_active[0] = CAP * 2
    clear_calls = 0

    def _clear_cache():
        nonlocal clear_calls
        clear_calls += 1
        sched._test_active[0] -= CAP

    monkeypatch.setattr(mx, "clear_cache", _clear_cache)

    req = _long_request("allocator-cache", 10)
    req.remaining_tokens = list(range(10))
    assert sched._reclaim_prefix_cache_for_prefill(req) == 2
    assert clear_calls == 2
    assert len(sched.memory_aware_cache._entries) == 0


def test_prefill_reclaim_leaves_dense_models_to_the_admission_gate(monkeypatch):
    sched = _hybrid_reclaim_scheduler(monkeypatch)
    monkeypatch.setattr(sched, "_resolve_kv_fixed_baseline_bytes", lambda: 0)
    sched.memory_aware_cache.store(list(range(10)), _hybrid_cache(MB))
    sched._test_active[0] = CAP * 2
    req = _long_request("dense", 10)
    req.remaining_tokens = list(range(10))
    assert sched._reclaim_prefix_cache_for_prefill(req) == 0
    assert len(sched.memory_aware_cache._entries) == 1


def test_completion_entry_skipped_when_the_hybrid_bound_is_one(monkeypatch):
    sched = _scheduler(monkeypatch)
    req = _register(sched, 23, 50)
    req._cache_snapshot_stored = True
    req.prefix_boundary = 45
    object.__setattr__(
        sched.memory_aware_cache,
        "_config",
        MemoryCacheConfig(max_memory_mb=64, hybrid_reuse_max_entries=1),
    )
    assert not sched._protect_boundary_behind_completion(req, _hybrid_cache(MB))


# --------------------------------------------------------------------------
# Hybrid checkpoints survive a restart
# --------------------------------------------------------------------------


def _hybrid_entry(
    length: int,
    checkpoints: tuple[int, ...],
    *,
    anchor_position: int | None = None,
):
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache

    from rapid_mlx.hybrid_state_checkpoints import CHECKPOINT_ATTR, StateCheckpoints

    kv = KVCache()
    kv.keys = mx.zeros((1, 2, length, 8))
    kv.values = mx.zeros((1, 2, length, 8))
    kv.offset = length
    rec = ArraysCache(2)
    rec.cache = [mx.full((1, 3, 4), length), mx.full((1, 2, 2), length)]
    setattr(
        rec,
        CHECKPOINT_ATTR,
        StateCheckpoints(
            (
                (pos, (mx.full((1, 3, 4), pos), mx.full((1, 2, 2), pos)))
                for pos in checkpoints
            ),
            anchor_position=anchor_position,
        ),
    )
    return [kv, rec]


def _hybrid_cache_store():
    return MemoryAwarePrefixCache(
        MagicMock(),
        MemoryCacheConfig(max_memory_mb=64, max_entries=16, hybrid_reuse_max_entries=4),
    )


def _save_and_reload(tmp_path, entry_tokens, entry):
    cache = _hybrid_cache_store()
    assert cache.store(entry_tokens, entry, message_boundary=True)
    snap = tmp_path / "snap"
    assert cache.save_to_disk(str(snap), should_abort=lambda _s=0.0: False)
    restored = _hybrid_cache_store()
    assert restored.load_from_disk(str(snap)) == 1
    return snap, restored


def test_replayed_first_turn_snaps_to_a_restored_checkpoint(tmp_path):
    """After a restart, a session replayed from turn 1 (a strict prefix of
    the saved deepest boundary) resumes from the newest persisted checkpoint
    instead of re-prefilling the whole prompt."""
    from rapid_mlx.hybrid_state_checkpoints import layer_checkpoints

    stored = list(range(1000, 7000))
    snap, restored = _save_and_reload(
        tmp_path, stored, _hybrid_entry(6000, (2048, 4096))
    )
    assert (snap / "entry_0_ckpt.safetensors").exists()
    entry = next(iter(restored._entries.values()))
    assert layer_checkpoints(entry.cache[1]).positions == (2048, 4096)

    turn_1 = stored[:5000] + [1, 2, 3]
    result, remaining = restored.fetch(turn_1)

    assert result is not None
    assert remaining == turn_1[4096:]
    assert result[1].cache[0][0, 0, 0].item() == 4096


def test_boundary_anchor_survives_save_load_and_later_thinning(tmp_path):
    from rapid_mlx.hybrid_state_checkpoints import layer_checkpoints

    stored = list(range(40_000))
    _, restored = _save_and_reload(
        tmp_path,
        stored,
        _hybrid_entry(
            len(stored),
            (22_819, 26_624, 30_720, 34_816),
            anchor_position=22_819,
        ),
    )
    entry = next(iter(restored._entries.values()))
    holder = layer_checkpoints(entry.cache[1])
    assert holder.anchor_position == 22_819

    holder = holder.with_checkpoint(
        38_912,
        (entry.cache[1].cache[0], entry.cache[1].cache[1]),
        max_count=4,
        stride=1,
    )
    assert len(holder) == 4
    assert 22_819 in holder.positions
    assert holder.positions[-1] == 38_912


def test_entry_without_checkpoints_writes_no_sidecar(tmp_path):
    snap, restored = _save_and_reload(tmp_path, list(range(50)), _hybrid_entry(50, ()))
    assert not (snap / "entry_0_ckpt.safetensors").exists()
    assert restored.fetch(list(range(40)) + [9])[0] is None


@pytest.mark.parametrize(
    "tamper",
    [
        "truncate",
        "wrong_shape",
        "outside_entry",
        "not_recurrent",
        "missing_slot",
        "missing_layer",
    ],
)
def test_bad_sidecar_drops_checkpoints_but_keeps_the_entry(tmp_path, tamper):
    import mlx.core as mx

    stored = list(range(1000, 7000))
    cache = _hybrid_cache_store()
    assert cache.store(stored, _hybrid_entry(6000, (2048, 4096)))
    snap = tmp_path / "snap"
    assert cache.save_to_disk(str(snap), should_abort=lambda _s=0.0: False)
    sidecar = snap / "entry_0_ckpt.safetensors"
    good = {
        "1.2048.0": mx.full((1, 3, 4), 2048),
        "1.2048.1": mx.full((1, 2, 2), 2048),
    }
    if tamper == "truncate":
        data = sidecar.read_bytes()
        sidecar.write_bytes(data[: len(data) - 16])
    else:
        bad = dict(good)
        if tamper == "wrong_shape":
            bad["1.2048.1"] = mx.full((1, 2, 3), 2048)
        elif tamper == "outside_entry":
            bad = {k.replace("2048", "9000"): v for k, v in good.items()}
        elif tamper == "not_recurrent":
            bad = {k.replace("1.", "0.", 1): v for k, v in good.items()}
        elif tamper == "missing_layer":
            bad = {}
        else:
            del bad["1.2048.1"]
        mx.save_safetensors(str(sidecar), bad)

    restored = _hybrid_cache_store()
    assert restored.load_from_disk(str(snap)) == 1
    result, _ = restored.fetch(stored[:5000] + [1, 2, 3])
    assert result is None  # no checkpoint to snap to, but no crash either
    assert restored.fetch(stored + [5])[0] is not None  # exact extension still hits


def test_checkpoint_sidecar_write_failure_keeps_the_entry(tmp_path, monkeypatch):
    import mlx.core as mx

    def _boom(*_a, **_k):
        raise OSError("disk full")

    cache = _hybrid_cache_store()
    stored = list(range(1000, 7000))
    assert cache.store(stored, _hybrid_entry(6000, (2048,)))
    monkeypatch.setattr(mx, "save_safetensors", _boom)
    assert (
        mc._save_checkpoints_sidecar(
            str(tmp_path / "x_ckpt.safetensors"),
            next(iter(cache._entries.values())).cache,
        )
        is False
    )
    assert not (tmp_path / "x_ckpt.safetensors").exists()


def test_prefill_reclaim_empties_the_cache_when_every_eviction_helps(monkeypatch):
    sched = _hybrid_reclaim_scheduler(monkeypatch)
    sched.memory_aware_cache.store(list(range(10)), _hybrid_cache(MB))
    sched.memory_aware_cache.store(list(range(20, 30)), _hybrid_cache(MB))
    sched._test_active[0] = CAP * 2

    def _evict(
        keep_mru: bool = False,
        *,
        spill=False,
        _orig=sched._evict_one_prefix_cache_entry,
    ):
        ok = _orig(keep_mru=keep_mru)
        if ok:
            sched._test_active[0] -= MB
        return ok

    monkeypatch.setattr(sched, "_evict_one_prefix_cache_entry", _evict)
    req = _long_request("still-over", 10)
    req.remaining_tokens = list(range(10))
    assert sched._reclaim_prefix_cache_for_prefill(req) == 2
    assert len(sched.memory_aware_cache._entries) == 0


# The Qwen3.5-9B text tower as mlx-lm loads it: dims live on ``model.args``,
# there is no ``model.config`` (the config-only KV resolver reads 0 there).
_QWEN35_9B = {
    "model_type": "qwen3_5",
    "text_config": {
        "model_type": "qwen3_5_text",
        "dtype": "bfloat16",
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 32,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "full_attention_interval": 4,
        "layer_types": ["linear_attention"] * 3 * 8 + ["full_attention"] * 8,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "vocab_size": 248320,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 262144,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        },
    },
}


def _mlx_lm_shaped_model():
    from types import SimpleNamespace

    from mlx_lm.models import qwen3_5

    text = dict(_QWEN35_9B["text_config"])
    # Interleave as the real config does (3 linear, then 1 full attention).
    text["layer_types"] = ["linear_attention"] * 3 + ["full_attention"]
    text["layer_types"] = text["layer_types"] * 8
    return SimpleNamespace(
        args=qwen3_5.ModelArgs.from_dict(dict(_QWEN35_9B, text_config=text))
    )


def test_prefill_reclaim_reads_mlx_lm_model_args(monkeypatch):
    """Round-3 review repro: with a real mlx-lm model object the reclaim
    must resolve the hybrid footprint from ``.args`` and fire."""
    model = _mlx_lm_shaped_model()
    assert getattr(model, "config", None) is None
    sched = _scheduler(monkeypatch)
    sched.model = model
    assert sched._resolve_kv_bytes_per_token() == 8 * 2 * 4 * 256 * 2
    per_tok, fixed = sched._prefill_reclaim_footprint()
    assert per_tok == 8 * 2 * 4 * 256 * 2  # 8 full-attention layers, bf16
    assert fixed > 0

    cap_16 = int(9.6 * GB)
    monkeypatch.setattr(sched, "_resolve_metal_cap_bytes", lambda: cap_16)
    cache = sched.memory_aware_cache
    entry = int(1.3 * GB)
    cache.store(list(range(50_000, 50_100)), _hybrid_cache(entry))
    sched._test_active[0] = RESIDENT + entry

    def _evict(
        keep_mru: bool = False,
        *,
        spill=False,
        _orig=sched._evict_one_prefix_cache_entry,
    ):
        ok = _orig(keep_mru=keep_mru)
        if ok:
            sched._test_active[0] -= entry
        return ok

    monkeypatch.setattr(sched, "_evict_one_prefix_cache_entry", _evict)
    req = _long_request("cold-real", 22_800)
    sched.add_request(req)
    assert len(cache._entries) == 0


def test_prefill_reclaim_has_no_footprint_for_an_unknown_model(monkeypatch):
    sched = _scheduler(monkeypatch)
    sched.model = object()
    assert sched._prefill_reclaim_footprint() is None


def test_context_ceiling_shares_the_model_dims_footprint(monkeypatch):
    # ``projected_memory_max_context`` now routes its ``.args`` fallback
    # through the same helper as the prefill reclaim.
    sched = _scheduler(monkeypatch)
    sched.model = object()
    assert sched.projected_memory_max_context(262_144) is None
    sched.model = _mlx_lm_shaped_model()
    calls = []
    orig = sched._footprint_from_model_dims

    def _spy():
        calls.append(1)
        return orig()

    monkeypatch.setattr(sched, "_footprint_from_model_dims", _spy)
    sched.projected_memory_max_context(262_144)
    assert calls


def test_free_disk_admission_counts_the_checkpoint_sidecar(tmp_path, monkeypatch):
    """The checkpoint sidecar is part of what an entry puts on disk, so the
    free-disk reserve is checked against it too: room for the cache arrays
    alone does not admit a checkpointed entry."""
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache

    from rapid_mlx.hybrid_state_checkpoints import CHECKPOINT_ATTR, StateCheckpoints

    def build(with_checkpoints: bool) -> list:
        kv = KVCache()
        kv.keys = mx.zeros((1, 2, 64, 8))
        kv.values = mx.zeros((1, 2, 64, 8))
        kv.offset = 64
        rec = ArraysCache(2)
        rec.cache = [mx.zeros((1, 3, 4)), mx.zeros((1, 2, 2))]
        if with_checkpoints:
            # Far larger than the fixed per-entry allowance, so the sidecar
            # cannot hide inside it.
            states = ((pos, (mx.zeros((1, 512, 1024)),)) for pos in (16, 32))
            setattr(rec, CHECKPOINT_ATTR, StateCheckpoints(states))
        return [kv, rec]

    tokens = list(range(64))
    entry = build(with_checkpoints=True)
    persist_bytes = mc._persist_entry_disk_bytes(entry, len(tokens))
    bare_bytes = mc._persist_entry_disk_bytes(build(with_checkpoints=False), 64)

    def save(free_bytes: int | None, reserve: int, name: str):
        monkeypatch.setenv(mc.PREFIX_CACHE_MIN_FREE_DISK_BYTES_ENV, str(reserve))
        monkeypatch.setattr(mc, "_free_disk_bytes", lambda _d: free_bytes)
        cache = _hybrid_cache_store()
        assert cache.store(tokens, entry, message_boundary=True)
        snap = tmp_path / name
        return cache.save_to_disk(str(snap)), snap

    saved, snap = save(None, 0, "unchecked")
    assert saved is True
    sidecar_bytes = (snap / "entry_0_ckpt.safetensors").stat().st_size
    assert sidecar_bytes > mc._PERSIST_ENTRY_OVERHEAD_BYTES
    assert (
        persist_bytes - bare_bytes >= sidecar_bytes - mc._PERSIST_ENTRY_OVERHEAD_BYTES
    )
    written = sum(p.stat().st_size for p in snap.iterdir() if p.name != "index.json")
    assert written <= persist_bytes

    reserve = 1000
    # Room for everything except the sidecar: skipped.
    saved, snap = save(reserve + bare_bytes, reserve, "tight")
    assert saved is False
    assert not (snap / "entry_0_ckpt.safetensors").exists()
    # 4 KiB on top covers the entry's own ``index.json`` row.
    saved, snap = save(reserve + persist_bytes + 4096, reserve, "roomy")
    assert saved is True
    assert (snap / "entry_0_ckpt.safetensors").exists()


@pytest.mark.parametrize(
    "threshold,length,cached,split",
    [
        (None, 73, 0, 58),
        (0, 73, 0, 58),
        (128, 73, 0, None),
        (128, 128, 0, 58),
        (128, 200, 150, None),
    ],
)
def test_prefix_boundary_min_tokens_scheduling(
    monkeypatch, threshold, length, cached, split
):
    from types import SimpleNamespace

    if threshold is None:
        monkeypatch.delenv("RAPID_MLX_PREFIX_BOUNDARY_MIN_TOKENS", raising=False)
    else:
        monkeypatch.setenv("RAPID_MLX_PREFIX_BOUNDARY_MIN_TOKENS", str(threshold))
    sched = _scheduler(monkeypatch, non_trimmable_exact_prefix_reuse=True)
    req = _register(sched, 201, length)
    req.prefix_boundary = 58 if not cached else 175
    req.exact_prefix_boundary = True
    req.cached_tokens = cached
    req.remaining_tokens = req.prompt_token_ids[cached:]
    if cached:
        req.prompt_cache = _hybrid_cache(MB)
    sched.waiting.append(req)
    generator = MagicMock()
    generator.insert.return_value = [201]
    generator.insert_segments.return_value = [201]
    sched.batch_generator = generator
    monkeypatch.setattr(sched, "_ensure_batch_generator", lambda *_: True)
    monkeypatch.setattr(sched, "_get_request_sampler", lambda _r: MagicMock())
    monkeypatch.setattr(sched, "_register_uid_processors", MagicMock())
    monkeypatch.setattr(sched, "_validate_cache", lambda _c: True)
    assert sched._schedule_waiting() == [req]
    if split is None:
        generator.insert.assert_called_once()
        generator.insert_segments.assert_not_called()
        assert generator.insert.call_args.args[0] == [req.prompt_token_ids[cached:]]
    else:
        generator.insert.assert_not_called()
        assert generator.insert_segments.call_args.args[0] == [
            [req.prompt_token_ids[:split], req.prompt_token_ids[split:]]
        ]
    sched.memory_aware_cache.store = MagicMock(return_value=True)
    response = SimpleNamespace(
        uid=201,
        progress=(req.prefix_boundary - cached, length - cached),
        end_of_segment=True,
        end_of_prompt=False,
    )
    layers = _hybrid_cache(MB)
    generator.extract_cache.return_value = {201: (layers, [])}
    monkeypatch.setattr(sched, "_extract_cache_states", lambda _: [1])
    monkeypatch.setattr(sched, "_reconstruct_cache_from_states", lambda _: layers)
    sched._snapshot_boundary_segments([response])
    assert sched.memory_aware_cache.store.call_count == (0 if split is None else 1)
    # Completion storage remains available when the boundary was skipped.
    if split is None:
        req.output_token_ids = [999]
        req._extracted_cache = _hybrid_cache(MB)
        sched.running[req.request_id] = req
        sched._cleanup_finished({req.request_id})
        assert sched.memory_aware_cache.store.call_args.args[
            0
        ] == req.prompt_token_ids + [999]


@pytest.mark.parametrize("threshold", [0, 128])
def test_prefix_threshold_cached_insert_failure_rechecks_cold_length(
    monkeypatch, threshold
):
    monkeypatch.setenv("RAPID_MLX_PREFIX_BOUNDARY_MIN_TOKENS", str(threshold))
    sched = _scheduler(monkeypatch, non_trimmable_exact_prefix_reuse=True)
    req = _register(sched, 202, 200)
    req.prefix_boundary = 175
    req.exact_prefix_boundary = True
    req.cached_tokens = 150
    req.prompt_cache = _hybrid_cache(MB)
    req.remaining_tokens = req.prompt_token_ids[150:]
    sched.waiting.append(req)
    generator = MagicMock()
    generator.insert.return_value = [202]
    generator.insert_segments.return_value = [202]
    if threshold:
        generator.insert.side_effect = RuntimeError("reject cached insert")
    else:
        generator.insert_segments.side_effect = [
            RuntimeError("reject cached segments"),
            [202],
        ]
    sched.batch_generator = generator
    monkeypatch.setattr(sched, "_ensure_batch_generator", lambda *_: True)
    monkeypatch.setattr(sched, "_get_request_sampler", lambda _r: MagicMock())
    monkeypatch.setattr(sched, "_register_uid_processors", MagicMock())
    monkeypatch.setattr(sched, "_validate_cache", lambda _: True)
    assert sched._schedule_waiting() == [req]
    assert req.cached_tokens == 0
    assert getattr(req, "_cache_snapshot_boundary", req.prefix_boundary) == 175
    assert generator.insert_segments.call_args.args[0] == [
        [list(range(175)), list(range(175, 200))]
    ]
    assert generator.insert_segments.call_args.kwargs["caches"] is None


def test_prefix_threshold_leaves_trimmable_policy_unchanged(monkeypatch):
    monkeypatch.setenv("RAPID_MLX_PREFIX_BOUNDARY_MIN_TOKENS", "512")
    sched = _scheduler(monkeypatch)
    req = _register(sched, 203, 73)
    req.prefix_boundary = 58
    req.exact_prefix_boundary = True
    assert sched._resolve_snapshot_boundary(req) == 58
    assert not hasattr(req, "_cache_snapshot_boundary")


def test_prefix_threshold_preserves_fetch_for_a_short_warm_tail(monkeypatch):
    monkeypatch.setenv("RAPID_MLX_PREFIX_BOUNDARY_MIN_TOKENS", "128")
    sched = _scheduler(monkeypatch, non_trimmable_exact_prefix_reuse=True)
    prefix = list(range(150))
    assert sched.memory_aware_cache.store(
        prefix, _hybrid_cache(MB), message_boundary=True
    )
    req = _register(sched, 204, 200)
    req.prefix_boundary = 175
    req.exact_prefix_boundary = True
    sched._fetch_memory_aware_prefix(req)
    assert req.cached_tokens == 150
    assert req.remaining_tokens == list(range(150, 200))
    assert req.prompt_cache is not None
    assert sched._resolve_snapshot_boundary(req) == 0
    assert tuple(prefix) in sched.memory_aware_cache._entries
