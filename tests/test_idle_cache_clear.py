"""Focused tests for idle prefix-cache release configuration and behavior."""

import asyncio
import time

import pytest

pytest.importorskip("mlx")
pytestmark = pytest.mark.requires_mlx


from types import SimpleNamespace
from unittest.mock import patch

from rapid_mlx.engine_core import EngineCore
from rapid_mlx.memory_cache import (
    CacheStats,
    MemoryAwarePrefixCache,
    MemoryCacheConfig,
)
from rapid_mlx.paged_cache import PagedCacheManager
from rapid_mlx.prefix_cache import BlockAwarePrefixCache
from rapid_mlx.scheduler import Scheduler, SchedulerConfig


def test_idle_cache_clear_seconds_is_opt_in_and_validated():
    assert SchedulerConfig().idle_cache_clear_seconds is None
    assert SchedulerConfig(idle_cache_clear_seconds=600).idle_cache_clear_seconds == 600

    try:
        SchedulerConfig(idle_cache_clear_seconds=-1)
    except ValueError as exc:
        assert "idle_cache_clear_seconds" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("negative idle-cache interval was accepted")

    for invalid in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            SchedulerConfig(idle_cache_clear_seconds=invalid)


def test_idle_clear_preserves_cumulative_cache_counters():
    cache = MemoryAwarePrefixCache(
        model=object(),
        config=MemoryCacheConfig(max_memory_mb=1, max_entries=10),
    )
    cache._stats = CacheStats(
        hits=7,
        misses=3,
        evictions=2,
        tokens_saved=123,
        max_memory_bytes=cache._max_memory,
    )

    cache.clear(reset_stats=False)

    stats = cache.get_stats()
    assert stats["hits"] == 7
    assert stats["misses"] == 3
    assert stats["tokens_saved"] == 123
    assert stats["current_memory_bytes"] == 0
    assert stats["entry_count"] == 0


def test_engine_idle_clear_runs_scheduler_clear_on_worker():
    calls: list[bool] = []
    engine = EngineCore.__new__(EngineCore)
    engine.scheduler = SimpleNamespace(
        clear_prefix_cache=lambda *, reset_stats: calls.append(reset_stats) or True
    )

    with patch("rapid_mlx.engine_core.mx.clear_cache") as clear_cache:
        assert engine._clear_prefix_cache_on_worker() is True

    assert calls == [False]
    clear_cache.assert_called_once_with()


def test_scheduler_refuses_clear_while_request_is_active():
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.has_requests = lambda: True

    try:
        scheduler.clear_prefix_cache(reset_stats=False)
    except RuntimeError as exc:
        assert "requests are active" in str(exc)
    else:
        raise AssertionError("active scheduler cache clear was accepted")


def test_idle_clear_preserves_block_cache_cumulative_counters():
    manager = PagedCacheManager(block_size=4, max_blocks=8)
    cache = BlockAwarePrefixCache(object(), manager)
    cache._hits = 5
    cache._misses = 2
    cache._tokens_saved = 40
    manager.stats.cache_hits = 5
    manager.stats.cache_misses = 2
    manager.stats.cow_copies = 1
    manager.stats.evictions = 3

    cache.clear(reset_stats=False)

    stats = cache.get_stats()
    assert stats["hits"] == 5
    assert stats["misses"] == 2
    assert stats["tokens_saved"] == 40
    assert manager.stats.cache_hits == 5
    assert manager.stats.cache_misses == 2
    assert manager.stats.cow_copies == 1
    assert manager.stats.evictions == 3


def _idle_mllm_scheduler(idle_seconds: float):
    import collections
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import MagicMock

    from rapid_mlx.mllm_scheduler import MLLMScheduler

    scheduler = MLLMScheduler.__new__(MLLMScheduler)
    scheduler.running = {}
    scheduler.waiting = collections.deque()
    scheduler.batch_generator = MagicMock()
    scheduler._step_executor = ThreadPoolExecutor(max_workers=1)
    scheduler._idle_cache_clear_seconds = idle_seconds
    scheduler._last_request_activity = time.monotonic() - 60
    return scheduler


def test_vision_lane_releases_kv_once_per_idle_spell():
    scheduler = _idle_mllm_scheduler(30)
    clear = scheduler.batch_generator.clear_prefix_cache

    async def run():
        await scheduler._clear_prefix_cache_if_idle()
        await scheduler._clear_prefix_cache_if_idle()

    asyncio.run(run())
    clear.assert_called_once_with(reset_stats=False)
    scheduler._step_executor.shutdown()


@pytest.mark.parametrize(
    ("idle_seconds", "busy"), [(0, False), (90, False), (30, True)]
)
def test_vision_lane_keeps_kv_when_disabled_recent_or_busy(idle_seconds, busy):
    scheduler = _idle_mllm_scheduler(idle_seconds)
    if busy:
        scheduler.waiting.append(object())
    asyncio.run(scheduler._clear_prefix_cache_if_idle())
    scheduler.batch_generator.clear_prefix_cache.assert_not_called()
    scheduler._step_executor.shutdown()
