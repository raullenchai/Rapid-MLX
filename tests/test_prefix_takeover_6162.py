# SPDX-License-Identifier: Apache-2.0
"""A request under the Metal cap resumes from its cached prefix (#6162).

Measured failure (27B hybrid model, 41.8k-token conversation, cap ~1.5 GB
above the idle footprint): the follow-up turn's projection charged the whole
prompt as new KV on top of memory that already held the stored prefix, so
admission evicted the only prefix entry (the one the turn would resume from)
and the turn re-prefilled all 41.8k tokens (164 s instead of 4 s).

A normal hit clones the stored entry, so the prefix exists twice. These tests
pin the alternative: when the request fits once the matched tokens are not
allocated again, admission keeps the entry and the fetch moves it to the
request without a copy.
"""

from __future__ import annotations

import dataclasses
from unittest.mock import MagicMock

import pytest

pytest.importorskip("mlx")
pytestmark = pytest.mark.requires_mlx

from rapid_mlx import memory_cache as mc  # noqa: E402
from rapid_mlx.errors import MemoryContextExceededError  # noqa: E402
from rapid_mlx.memory_cache import (  # noqa: E402
    MemoryAwarePrefixCache,
    MemoryCacheConfig,
    PrefixProbe,
)
from rapid_mlx.request import Request, SamplingParams  # noqa: E402
from rapid_mlx.scheduler import (  # noqa: E402
    BackpressureError,
    Scheduler,
    SchedulerConfig,
)

GB = 1024**3
MB = 1024**2
CAP = 20 * GB
PER_TOKEN = MB  # 1 MB of KV per token keeps the arithmetic readable


class _Array:
    def __init__(self, nbytes: int) -> None:
        self.nbytes = nbytes


class _KV:
    """Trimmable attention layer double."""

    def __init__(self, nbytes: int = 1000) -> None:
        self.keys = _Array(nbytes // 2)
        self.values = _Array(nbytes // 2)
        self.offset = 0

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        return n


class _Recurrent(_KV):
    """Recurrent-state layer double: cannot be trimmed."""

    def is_trimmable(self) -> bool:
        return False


def _cache(**overrides) -> MemoryAwarePrefixCache:
    config = dict(max_memory_mb=64, max_entries=10, hybrid_reuse_max_entries=10)
    config.update(overrides)
    return MemoryAwarePrefixCache(MagicMock(), MemoryCacheConfig(**config))


# --------------------------------------------------------------------------
# MemoryAwarePrefixCache.take
# --------------------------------------------------------------------------


class TestTake:
    def test_prefix_match_is_moved_out_without_a_copy(self):
        cache = _cache()
        stored = [_KV()]
        cache.store([1, 2, 3], stored)
        cache.store([9, 9], [_KV()])
        evictions = cache._stats.evictions

        taken = cache.take([1, 2, 3, 4, 5])

        assert taken is not None
        state, remaining, match_type = taken
        assert state is stored  # the stored object itself, not a clone
        assert remaining == [4, 5]
        assert match_type == "prefix"
        assert list(cache._entries) == [(9, 9)]
        assert cache.probe([1, 2, 3, 4, 5]) == PrefixProbe(0, "miss")
        # Counted as a hit, never as an eviction.
        assert cache._stats.hits == 1
        assert cache._stats.tokens_saved == 3
        assert cache._stats.evictions == evictions
        assert cache._last_match_type == "prefix"

    def test_memory_ledger_is_released(self):
        cache = _cache()
        cache.store([1, 2, 3], [_KV(4096)])
        assert cache._current_memory > 0

        assert cache.take([1, 2, 3, 4]) is not None

        assert cache._current_memory == 0
        assert cache._stats.entry_count == 0

    def test_exact_match_on_a_trimmable_entry(self):
        cache = _cache()
        stored = [_KV()]
        cache.store([1, 2, 3], stored)

        state, remaining, match_type = cache.take([1, 2, 3])

        assert state is stored
        assert remaining == []
        assert match_type == "exact"
        assert not cache._entries

    def test_unusable_exact_entry_yields_the_shorter_boundary_entry(self):
        # A non-trimmable exact entry cannot seed generation; ``fetch`` resumes
        # from the stored boundary instead, and so does ``take``.
        cache = _cache()
        boundary = [_Recurrent()]
        cache.store([1, 2], boundary, message_boundary=True)
        cache.store([1, 2, 3], [_Recurrent()], evict_prefixes=False)

        state, remaining, match_type = cache.take([1, 2, 3])

        assert state is boundary
        assert remaining == [3]
        assert match_type == "prefix"
        assert list(cache._entries) == [(1, 2, 3)]

    def test_miss_and_empty_prompt_leave_the_cache_alone(self):
        cache = _cache()
        cache.store([1, 2, 3], [_KV()])

        assert cache.take([7, 8]) is None
        assert cache.take([]) is None
        assert list(cache._entries) == [(1, 2, 3)]
        assert cache._stats.hits == 0

    def test_protected_entry_is_not_taken(self):
        cache = _cache()
        cache.store([1, 2, 3], [_KV()])
        cache._entries[(1, 2, 3)].protected = True

        assert cache.probe([1, 2, 3, 4]).takeable is False
        assert cache.take([1, 2, 3, 4]) is None
        assert list(cache._entries) == [(1, 2, 3)]

    @pytest.mark.parametrize("flag", ["kv_quantize", "kv_turboquant"])
    def test_compressed_entries_are_not_taken(self, monkeypatch, flag):
        # Without a live cache in the same packed format a compressed entry
        # has to be expanded into new arrays, so a hand-over would not be
        # copy-free; it keeps going through ``fetch``.
        cache = _cache()
        cache.store([1, 2, 3], [_KV()])
        monkeypatch.setattr(
            cache, "_config", dataclasses.replace(cache._config, **{flag: True})
        )

        assert cache.probe([1, 2, 3, 4]).takeable is False
        assert cache.take([1, 2, 3, 4]) is None
        assert list(cache._entries) == [(1, 2, 3)]

    def test_quantized_entry_is_taken_packed_by_a_matching_live_cache(self):
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache, QuantizedKVCache

        layer = KVCache()
        layer.keys = mx.ones((1, 2, 3, 64), dtype=mx.bfloat16)
        layer.values = mx.ones((1, 2, 3, 64), dtype=mx.bfloat16)
        layer.offset = 3
        cache = _cache(kv_quantize=True, kv_bits=4, kv_min_quantize_tokens=0)
        cache.store([1, 2, 3], [layer])
        stored = cache._entries[(1, 2, 3)].cache
        assert type(stored[0]) is QuantizedKVCache

        # Live KV in full precision, or packed differently: not copy-free.
        assert cache.probe([1, 2, 3, 4]).takeable is False
        cache.live_quantization = (64, 8)
        assert cache.probe([1, 2, 3, 4]).takeable is False
        assert cache.take([1, 2, 3, 4]) is None

        cache.live_quantization = (64, 4)
        assert cache.probe([1, 2, 3, 4]).takeable is True
        taken, remaining, _ = cache.take([1, 2, 3, 4])

        assert taken is stored and type(taken[0]) is QuantizedKVCache
        assert remaining == [4]
        assert len(cache._entries) == 0

    def test_turboquant_entry_is_not_taken_even_with_a_quantized_live_cache(
        self, monkeypatch
    ):
        cache = _cache()
        cache.store([1, 2, 3], [_KV()])
        cache.live_quantization = (64, 4)
        monkeypatch.setattr(
            cache,
            "_config",
            dataclasses.replace(cache._config, kv_quantize=True, kv_turboquant=True),
        )

        assert cache.probe([1, 2, 3, 4]).takeable is False

    def test_disk_restored_entry_is_not_taken(self):
        # Restored arrays load lazily: they are not resident yet, so admitting
        # a request as if they were would under-count what it allocates.
        cache = _cache()
        cache.store([1, 2, 3], [_KV()])
        cache._entries[(1, 2, 3)].from_disk = True

        assert cache.probe([1, 2, 3, 4]).takeable is False
        assert cache.take([1, 2, 3, 4]) is None

    def test_takeable_does_not_change_probe_equality(self):
        cache = _cache()
        cache.store([1, 2, 3], [_KV()])

        probe = cache.probe([1, 2, 3, 4])

        assert probe.takeable is True
        assert probe == PrefixProbe(3, "prefix")
        assert cache.probe([7]).takeable is False


# --------------------------------------------------------------------------
# Admission: keep the entry the request resumes from
# --------------------------------------------------------------------------


def _scheduler(monkeypatch, *, active: int) -> Scheduler:
    active_box = [active]
    monkeypatch.delenv(mc.PREFIX_CACHE_MAX_BYTES_ENV, raising=False)
    monkeypatch.setattr(mc, "_get_available_memory", lambda: 8 * GB)
    monkeypatch.setattr(Scheduler, "_resolve_metal_cap_bytes", lambda self: CAP)
    monkeypatch.setattr(
        Scheduler, "_current_metal_active_bytes", lambda self: active_box[0]
    )
    monkeypatch.setattr(
        Scheduler, "_resolve_kv_bytes_per_token", lambda self: PER_TOKEN
    )
    monkeypatch.setattr(Scheduler, "_reclaim_unreachable_metal", lambda self: False)
    tokenizer = MagicMock()
    tokenizer.encode = lambda s: list(range(len(s)))
    sched = Scheduler(
        model=MagicMock(),
        tokenizer=tokenizer,
        config=SchedulerConfig(
            enable_prefix_cache=True,
            use_memory_aware_cache=True,
            use_paged_cache=False,
            gpu_memory_utilization=0.9,
            hybrid_cache_entries=8,
        ),
    )
    sched._test_active = active_box
    # Each eviction frees 1 GB so the eviction path can be told apart.
    original = sched._evict_one_prefix_cache_entry

    def _evict(keep_mru: bool = False):
        evicted = original(keep_mru=keep_mru)
        if evicted:
            active_box[0] -= GB
        return evicted

    monkeypatch.setattr(sched, "_evict_one_prefix_cache_entry", _evict)
    return sched


def _request(tokens: list[int], rid: str = "follow-up") -> Request:
    return Request(
        request_id=rid,
        prompt="ignored",
        prompt_token_ids=list(tokens),
        sampling_params=SamplingParams(max_tokens=16),
    )


PREFIX = list(range(1000))
FOLLOW_UP = PREFIX + list(range(5000, 5020))


class TestAdmissionTakeover:
    def test_request_fitting_without_a_second_copy_keeps_its_entry(
        self, monkeypatch, caplog
    ):
        # 0.5 GB of headroom; the projection charges ~1 GB for the prompt, of
        # which 1000 MB is the prefix that is already resident.
        sched = _scheduler(monkeypatch, active=CAP - GB // 2)
        cache = sched.memory_aware_cache
        cache.store(PREFIX, [_KV()])
        monkeypatch.setattr(
            sched, "_estimate_request_kv_bytes", lambda _r: 1040 * PER_TOKEN
        )
        request = _request(FOLLOW_UP)

        with caplog.at_level("INFO", logger="rapid_mlx.scheduler"):
            sched._enforce_metal_cap_at_admission(request)

        assert list(cache._entries) == [tuple(PREFIX)]
        assert request.take_prefix_entry is True
        assert sched.num_prefix_cache_pressure_evictions == 0
        assert sched.num_metal_cap_violations == 0
        assert "[D-METAL-CAP-takeover]" in caplog.text

    def test_request_that_still_does_not_fit_evicts_as_before(self, monkeypatch):
        # The uncached remainder alone (2 GB) exceeds the 0.5 GB of headroom.
        sched = _scheduler(monkeypatch, active=CAP - GB // 2)
        cache = sched.memory_aware_cache
        cache.store(PREFIX, [_KV()])
        monkeypatch.setattr(
            sched, "_estimate_request_kv_bytes", lambda _r: 3 * GB + GB // 4
        )
        request = _request(FOLLOW_UP)

        with pytest.raises((BackpressureError, MemoryContextExceededError)):
            sched._enforce_metal_cap_at_admission(request)

        assert not cache._entries
        assert not request.take_prefix_entry

    def test_unrelated_prompt_evicts_as_before(self, monkeypatch):
        sched = _scheduler(monkeypatch, active=CAP - GB // 2)
        cache = sched.memory_aware_cache
        cache.store(PREFIX, [_KV()])
        monkeypatch.setattr(
            sched, "_estimate_request_kv_bytes", lambda _r: 1040 * PER_TOKEN
        )
        request = _request(list(range(7000, 8020)), rid="other")

        sched._enforce_metal_cap_at_admission(request)

        assert not cache._entries
        assert sched.num_prefix_cache_pressure_evictions == 1
        assert not request.take_prefix_entry

    def test_request_that_fits_outright_is_not_marked(self, monkeypatch):
        sched = _scheduler(monkeypatch, active=CAP - 4 * GB)
        cache = sched.memory_aware_cache
        cache.store(PREFIX, [_KV()])
        monkeypatch.setattr(
            sched, "_estimate_request_kv_bytes", lambda _r: 1040 * PER_TOKEN
        )
        request = _request(FOLLOW_UP)

        sched._enforce_metal_cap_at_admission(request)

        assert not request.take_prefix_entry
        assert list(cache._entries) == [tuple(PREFIX)]

    def _plan(self, sched, request) -> bool:
        return sched._plan_prefix_takeover(
            request, CAP - GB // 2, CAP, 1040 * PER_TOKEN
        )

    def test_not_planned_while_other_requests_are_queued_or_running(self, monkeypatch):
        # An entry pinned on a waiting request cannot yield to the work ahead
        # of it, so the eviction path keeps handling a busy server.
        sched = _scheduler(monkeypatch, active=CAP - GB // 2)
        sched.memory_aware_cache.store(PREFIX, [_KV()])
        assert self._plan(sched, _request(FOLLOW_UP, rid="alone"))
        sched.waiting.append(_request(list(range(7000, 7010)), rid="other"))

        request = _request(FOLLOW_UP)
        assert not self._plan(sched, request)
        assert not request.take_prefix_entry

    def test_not_planned_for_requests_that_skip_the_prefix_lookup(self, monkeypatch):
        sched = _scheduler(monkeypatch, active=CAP - GB // 2)
        sched.memory_aware_cache.store(PREFIX, [_KV()])
        logprobs = _request(FOLLOW_UP, rid="logprobs")
        logprobs.sampling_params.prompt_logprobs = 5
        assert not self._plan(sched, logprobs)

        monkeypatch.setattr(
            sched.config,
            "pflash_config",
            dataclasses.replace(sched.config.pflash_config, mode="auto"),
        )
        assert not self._plan(sched, _request(FOLLOW_UP, rid="compressed"))

    def test_failing_probe_falls_back_to_the_eviction_path(self, monkeypatch):
        sched = _scheduler(monkeypatch, active=CAP - GB // 2)
        cache = sched.memory_aware_cache
        cache.store(PREFIX, [_KV()])
        monkeypatch.setattr(cache, "probe", MagicMock(side_effect=RuntimeError))

        assert not self._plan(sched, _request(FOLLOW_UP))

    def test_active_at_the_cap_never_plans_a_takeover(self, monkeypatch):
        sched = _scheduler(monkeypatch, active=CAP)
        sched.memory_aware_cache.store(PREFIX, [_KV()])
        request = _request(FOLLOW_UP)

        assert not sched._plan_prefix_takeover(request, CAP, CAP, 1040 * PER_TOKEN)
        assert not request.take_prefix_entry


class TestFetchTakeover:
    def test_marked_request_receives_the_stored_state_itself(self, monkeypatch):
        sched = _scheduler(monkeypatch, active=CAP - 4 * GB)
        cache = sched.memory_aware_cache
        stored = [_KV()]
        cache.store(PREFIX, stored)
        request = _request(FOLLOW_UP)
        request.take_prefix_entry = True

        sched._fetch_memory_aware_prefix(request)

        assert request.prompt_cache is stored
        assert request.cached_tokens == len(PREFIX)
        assert request.remaining_tokens == FOLLOW_UP[len(PREFIX) :]
        assert request.cache_hit_type == "prefix"
        assert not cache._entries

    def test_second_lookup_keeps_the_taken_state_and_takes_nothing_more(
        self, monkeypatch
    ):
        # A request released from a shared-prefix wait is looked up again.
        sched = _scheduler(monkeypatch, active=CAP - 4 * GB)
        cache = sched.memory_aware_cache
        stored = [_KV()]
        cache.store(PREFIX, stored)
        request = _request(FOLLOW_UP)
        request.take_prefix_entry = True
        sched._fetch_memory_aware_prefix(request)
        other = [_KV()]
        cache.store(PREFIX[:500], other)

        sched._fetch_memory_aware_prefix(request)

        assert request.prompt_cache is stored
        assert request.cached_tokens == len(PREFIX)
        assert request.remaining_tokens == FOLLOW_UP[len(PREFIX) :]
        assert cache._entries[tuple(PREFIX[:500])].cache is other
        assert cache._stats.hits == 1  # decided from a probe: no second fetch

    def test_discarded_taken_state_is_looked_up_again(self, monkeypatch):
        # A failed resume drops the state; the cold retry must use the cache.
        sched = _scheduler(monkeypatch, active=CAP - 4 * GB)
        cache = sched.memory_aware_cache
        cache.store(PREFIX, [_KV()])
        request = _request(FOLLOW_UP)
        request.take_prefix_entry = True
        sched._fetch_memory_aware_prefix(request)
        sched._discard_prefill_cache(request)
        cache.store(PREFIX[:500], [_KV()])

        sched._fetch_memory_aware_prefix(request)

        assert request.cached_tokens == 500
        assert request.prompt_cache is not None

    def test_second_lookup_adopts_a_longer_entry_as_a_copy(self, monkeypatch):
        sched = _scheduler(monkeypatch, active=CAP - 4 * GB)
        cache = sched.memory_aware_cache
        cache.store(PREFIX, [_KV()])
        request = _request(FOLLOW_UP)
        request.take_prefix_entry = True
        sched._fetch_memory_aware_prefix(request)
        longer = [_KV()]
        cache.store(FOLLOW_UP[:1010], longer)

        sched._fetch_memory_aware_prefix(request)

        assert request.cached_tokens == 1010
        assert request.prompt_cache is not longer
        assert list(cache._entries) == [tuple(FOLLOW_UP[:1010])]

    def test_unmarked_request_gets_a_copy_and_the_entry_stays(self, monkeypatch):
        sched = _scheduler(monkeypatch, active=CAP - 4 * GB)
        cache = sched.memory_aware_cache
        stored = [_KV()]
        cache.store(PREFIX, stored)
        request = _request(FOLLOW_UP)

        sched._fetch_memory_aware_prefix(request)

        assert request.cached_tokens == len(PREFIX)
        assert request.prompt_cache is not stored
        assert list(cache._entries) == [tuple(PREFIX)]

    def test_marked_request_falls_back_when_the_entry_is_gone(self, monkeypatch):
        sched = _scheduler(monkeypatch, active=CAP - 4 * GB)
        cache = sched.memory_aware_cache
        cache.store(PREFIX, [_KV()])
        request = _request(FOLLOW_UP)
        request.take_prefix_entry = True
        cache.clear()

        sched._fetch_memory_aware_prefix(request)

        assert request.prompt_cache is None
        assert request.cached_tokens == 0
        assert request.cache_hit_type == "miss"
