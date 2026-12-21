# SPDX-License-Identifier: Apache-2.0
"""Exercise the text prefix disk tier with synthetic MLX cache layers."""

import asyncio
import weakref
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from rapid_mlx import disk_caches
from rapid_mlx.memory_cache import MemoryAwarePrefixCache, MemoryCacheConfig

mx = pytest.importorskip("mlx.core")
KVCache = pytest.importorskip("mlx_lm.models.cache").KVCache


def make_cache(directory: Path, gb=0.01):
    return MemoryAwarePrefixCache(
        None, MemoryCacheConfig(max_entries=1, disk_gb=gb), disk_dir=directory
    )


def store(cache, token, length=2048):
    # A lazy graph belonging to the producer stream cannot be evaluated for
    # the first time by the spill worker.
    with mx.stream(mx.new_thread_local_stream(mx.default_device())):
        keys = mx.full((1, 1, length, 4), token, dtype=mx.float32)
        values = keys + 1
        layer = KVCache()
        layer.update_and_fetch(keys, values)
        assert cache.store([token] * length, [layer])
    return keys, values


def drain(cache):
    worker = cache._disk_tier._worker
    if worker is not None:
        worker.join(timeout=10)
        assert not worker.is_alive()


@pytest.fixture
def open_engine(tmp_path, request):
    from rapid_mlx.engine_core import EngineConfig, EngineCore
    from rapid_mlx.scheduler import SchedulerConfig

    def open_one(*, resolved=True):
        config = EngineConfig(
            scheduler_config=SchedulerConfig(
                model_name="example",
                cache_memory_mb=1,
                prefix_cache_disk_gb=0.01,
                prefix_cache_snapshot_dir=str(tmp_path / "model") if resolved else None,
            )
        )
        model = SimpleNamespace()
        tokenizer = SimpleNamespace(eos_token_id=2)
        engine = EngineCore(model, tokenizer, config)
        request.addfinalizer(engine.close)
        cache = engine.scheduler.memory_aware_cache
        cache._config = replace(cache._config, max_entries=1)
        return engine

    return open_one


def test_tier_uses_loaded_engine_snapshot_directory(tmp_path, monkeypatch):
    from rapid_mlx.engine import batched
    from rapid_mlx.engine_core import EngineCore
    from rapid_mlx.runtime import cache as persistence
    from rapid_mlx.scheduler import SchedulerConfig

    monkeypatch.setenv("HOME", str(tmp_path))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    monkeypatch.setattr(
        "rapid_mlx.utils.tokenizer.load_model_with_fallback",
        lambda *a, **kw: (
            SimpleNamespace(),
            SimpleNamespace(eos_token_id=2),
            str(checkpoint),
        ),
    )
    monkeypatch.setattr(
        batched.BatchedEngine, "_install_resolved_metal_budget", lambda self: None
    )
    monkeypatch.setattr(
        batched.BatchedEngine, "_run_metal_admission_preflight", lambda self: None
    )

    async def skip_start(self, **kwargs):
        pass

    monkeypatch.setattr(EngineCore, "start", skip_start)
    cfg = SimpleNamespace(engine=None, model_path="served/example", model_name="public")
    monkeypatch.setattr(persistence, "get_config", lambda: cfg)
    dirs = []
    for law in (None, "lane-matmul-exact"):
        monkeypatch.setattr(
            "rapid_mlx.kernels.lane_matmul.install_lane_matmul",
            lambda model, law=law: {"law_id": law} if law else None,
        )
        engine = batched.BatchedEngine(
            "loaded/example",
            force_text=True,
            prefix_cache_model_name=cfg.model_path,
            scheduler_config=SchedulerConfig(
                cache_memory_mb=1, prefix_cache_disk_gb=0.01
            ),
        )
        try:
            asyncio.run(engine._start_llm())
            cfg.engine = engine
            tier = engine._engine.engine.scheduler.memory_aware_cache._disk_tier
            dirs.append((tier.directory, Path(persistence.get_cache_dir())))
        finally:
            if engine._engine is not None:
                engine._engine.engine.close()
            engine._model_load_executor.shutdown(wait=True)
    (stock_tier, _), (exact_tier, _) = dirs
    assert stock_tier != exact_tier
    for tier_dir, snapshot_dir in dirs:
        assert snapshot_dir.name.startswith("served--example--")
        assert tier_dir == snapshot_dir.with_name(snapshot_dir.name + ".tier-v2")


def test_unresolved_snapshot_directory_disables_tier(open_engine):
    assert open_engine(resolved=False).scheduler.memory_aware_cache._disk_tier is None


def test_legacy_tier_is_ignored_even_when_the_snapshot_leaf_matches(
    open_engine, tmp_path
):
    old_tier = make_cache(tmp_path / "model.tier")
    store(old_tier, 1)
    store(old_tier, 2)
    drain(old_tier)
    assert old_tier.get_stats()["disk_tier_entries"] == 1
    old_tier.close_disk_tier()

    cache = open_engine().scheduler.memory_aware_cache
    assert cache.fetch([1] * 2048) == (None, [1] * 2048)


def test_pressure_eviction_does_not_spill(open_engine):
    scheduler = open_engine().scheduler
    cache = scheduler.memory_aware_cache
    store(cache, 1)

    assert scheduler._evict_one_prefix_cache_entry()
    drain(cache)
    assert cache.get_stats()["disk_spills"] == 0


def test_pressure_eviction_drops_queued_spill(open_engine, monkeypatch):
    from rapid_mlx import prefix_cache_disk

    scheduler = open_engine().scheduler
    cache = scheduler.memory_aware_cache
    tier = cache._disk_tier
    writing, resume = Event(), Event()
    write = prefix_cache_disk._write_persisted_entry

    def pause_write(*args):
        writing.set()
        assert resume.wait(timeout=10)
        return write(*args)

    monkeypatch.setattr(prefix_cache_disk, "_write_persisted_entry", pause_write)
    store(cache, 1)
    store(cache, 2)
    try:
        assert writing.wait(timeout=5)
        queued = weakref.ref(next(iter(cache._entries.values())).cache[0])
        store(cache, 3)
        assert queued() is not None
        resident = weakref.ref(next(iter(cache._entries.values())).cache[0])

        assert scheduler._evict_one_prefix_cache_entry()
        assert queued() is None
        assert resident() is None
        assert list(tier._pending) == [(1,) * 2048]
    finally:
        resume.set()
        drain(cache)

    assert cache.get_stats()["disk_spills"] == 1
    assert list(tier._index) == [(1,) * 2048]


def test_engine_close_preserves_spills_for_in_process_reload(open_engine):
    engine = open_engine()
    cache = engine.scheduler.memory_aware_cache
    keys, values = store(cache, 1)
    store(cache, 2)
    drain(cache)
    (path,) = cache._disk_tier.directory.glob("*.entry")

    engine.close()
    assert len(cache) == 0
    assert path.is_dir()
    assert cache._disk_tier is None

    reopened = open_engine().scheduler.memory_aware_cache
    assert reopened.get_stats()["disk_tier_entries"] == 1
    loaded, remaining = reopened.fetch([1] * 2048 + [3])
    assert remaining == [3]
    assert mx.array_equal(loaded[0].keys, keys).item()
    assert mx.array_equal(loaded[0].values, values).item()


def test_close_releases_owner_with_a_spill_in_progress(open_engine, monkeypatch):
    from rapid_mlx import prefix_cache_disk

    engine = open_engine()
    cache = engine.scheduler.memory_aware_cache
    tier = cache._disk_tier
    store(cache, 1)
    store(cache, 2)
    drain(cache)
    (committed,) = tier.directory.glob("*.entry")
    with pytest.raises(BlockingIOError):
        prefix_cache_disk.PrefixCacheDiskTier(tier.directory, tier.config)

    writing, resume = Event(), Event()
    writes = []
    write = prefix_cache_disk._write_persisted_entry

    def pause_write(cache_file, tokens_file, layers, tokens, uuid):
        writes.append(tokens[0])
        result = write(cache_file, tokens_file, layers, tokens, uuid)
        writing.set()
        assert resume.wait(timeout=10)
        return result

    monkeypatch.setattr(prefix_cache_disk, "_write_persisted_entry", pause_write)
    store(cache, 3)
    worker = tier._worker
    try:
        assert writing.wait(timeout=5)
        store(cache, 4)  # Queue a second spill behind the paused write.
        engine.close()
        assert worker.daemon and worker.is_alive()
        reopened = open_engine().scheduler.memory_aware_cache
        assert reopened.get_stats()["disk_tier_entries"] == 1
    finally:
        resume.set()
        worker.join(timeout=10)

    assert not worker.is_alive()
    assert writes == [2]
    assert list(tier.directory.glob("*.entry")) == [committed]
    assert not list(tier.directory.glob(".spill-*"))


def test_reset_keeps_disk_tier_open_on_reused_scheduler(open_engine):
    scheduler = open_engine().scheduler
    cache = scheduler.memory_aware_cache
    tier = cache._disk_tier
    store(cache, 1)
    store(cache, 2)
    drain(cache)

    scheduler.reset()
    assert len(cache) == 0
    assert cache._disk_tier is tier
    assert cache.fetch([1] * 2048 + [3])[1] == [3]
    store(cache, 3)
    store(cache, 4)
    drain(cache)
    assert cache.get_stats()["disk_spills"] == 2


@pytest.mark.parametrize(
    "invalidate", ["clear_prefix_cache", "_recover_from_cache_error"]
)
def test_scheduler_invalidation_deletes_spills(open_engine, invalidate):
    scheduler = open_engine().scheduler
    cache = scheduler.memory_aware_cache
    tier = cache._disk_tier
    store(cache, 1)
    store(cache, 2)
    drain(cache)
    assert list(tier.directory.glob("*.entry"))

    getattr(scheduler, invalidate)()
    assert len(cache) == 0
    assert not list(tier.directory.glob("*.entry"))
    assert cache._disk_tier is tier
    assert cache.get_stats()["disk_tier_entries"] == 0


def test_evicted_prefix_restores_and_keeps_disk_copy(tmp_path):
    cache = make_cache(tmp_path / "tier")
    keys, values = store(cache, 1)
    store(cache, 2)
    drain(cache)
    assert cache.get_stats()["disk_spills"] == 1
    store(cache, 1, length=1024)
    drain(cache)
    assert cache.fetch([1] * 1024 + [3])[1] == [3]
    assert cache.get_stats()["disk_restores"] == 0
    loaded, remaining = cache.fetch([1] * 2048 + [3])
    assert remaining == [3]
    assert mx.array_equal(loaded[0].keys, keys).item()
    assert mx.array_equal(loaded[0].values, values).item()
    drain(cache)
    store(cache, 3)
    drain(cache)
    assert cache.get_stats()["disk_spills"] == 2
    assert cache.get_stats()["disk_restores"] == 1


def test_cap_evicts_oldest_spill(tmp_path):
    cache = make_cache(tmp_path / "tier", gb=0.00015)
    for token in range(1, 5):
        store(cache, token)
        drain(cache)
    stats = cache.get_stats()
    assert stats["disk_spills"] == 3
    assert stats["disk_tier_entries"] == 2
    assert stats["disk_tier_bytes"] <= int(0.00015 * 1024**3)
    assert cache.fetch([1] * 2048)[0] is None
    assert cache.fetch([2] * 2048)[0] is not None


def test_corrupt_spill_is_removed(tmp_path):
    directory = tmp_path / "tier"
    cache = make_cache(directory)
    store(cache, 1)
    store(cache, 2)
    drain(cache)
    (path,) = directory.glob("*.entry")
    (path / "entry_0.safetensors").write_bytes(b"truncated")
    assert cache.fetch([1] * 2048) == (None, [1] * 2048)
    assert not path.exists()
    assert cache.get_stats()["disk_restore_failures"] == 1
    assert cache.get_stats()["disk_tier_entries"] == 0


def test_disk_cache_switch_overrules_tier(tmp_path, monkeypatch):
    from rapid_mlx.cli import build_parser

    args = build_parser().parse_args(
        ["serve", "example", "--prefix-cache-disk-gb", "0.01", "--disable-disk-caches"]
    )
    assert disk_caches.overruled_settings(
        prefix_cache_disk_gb=args.prefix_cache_disk_gb
    ) == ["--prefix-cache-disk-gb 0.01"]
    directory = tmp_path / "tier"
    cache = make_cache(directory, args.prefix_cache_disk_gb)
    store(cache, 1)
    store(cache, 2)
    drain(cache)
    monkeypatch.setattr(disk_caches, "_cli_disabled", args.disable_disk_caches)
    assert cache.fetch([1] * 2048)[0] is None
    store(cache, 3)
    drain(cache)
    assert cache.get_stats()["disk_spills"] == 1
    assert (
        make_cache(tmp_path / "disabled", args.prefix_cache_disk_gb)._disk_tier is None
    )
    assert not (tmp_path / "disabled").exists()


def test_startup_rescan_ignores_foreign_model_and_partial_write(tmp_path):
    directory = tmp_path / "tier"
    cache = make_cache(directory)
    store(cache, 1)
    store(cache, 2)
    drain(cache)
    cache.close_disk_tier()
    (directory / ".spill-crashed").mkdir()
    restarted = make_cache(directory)
    assert restarted.get_stats()["disk_tier_entries"] == 1
    assert restarted.fetch([1] * 2048 + [2])[1] == [2]
    assert not (directory / ".spill-crashed").exists()
    restarted.close_disk_tier()
    foreign = tmp_path / "other-model"
    directory.rename(foreign)
    assert make_cache(foreign).get_stats()["disk_tier_entries"] == 0


def test_cache_budget_trim_spills(open_engine, monkeypatch):
    """A trim for the cache's own budget, with Metal below its threshold, is
    not a memory emergency: the victim goes to the disk tier."""
    scheduler = open_engine().scheduler
    cache = scheduler.memory_aware_cache
    cache._config = replace(cache._config, max_entries=2)
    store(cache, 1)
    store(cache, 2)
    over_budget = iter([2, 0])
    monkeypatch.setattr(scheduler, "_current_metal_active_bytes", lambda: 0)
    monkeypatch.setattr(scheduler, "_cache_self_pressure_threshold_bytes", lambda: 1)
    monkeypatch.setattr(
        scheduler, "_cache_self_pressure_current_bytes", lambda: next(over_budget)
    )

    assert scheduler.evict_prefix_cache_under_pressure() == 1
    drain(cache)
    assert cache.get_stats()["disk_spills"] == 1
    assert list(cache._disk_tier._index) == [(1,) * 2048]


def test_non_persistent_store_invalidates_spilled_copy(tmp_path):
    cache = make_cache(tmp_path / "tier")
    store(cache, 1)
    store(cache, 2)
    drain(cache)
    assert list(cache._disk_tier._index) == [(1,) * 2048]

    layer = KVCache()
    keys = mx.full((1, 1, 2048, 4), 1, dtype=mx.float32)
    layer.update_and_fetch(keys, keys + 1)
    assert cache.store([1] * 2048, [layer], cache_persist=False)
    drain(cache)

    # Storing key 1 again evicted key 2, which is the only copy left on disk.
    assert list(cache._disk_tier._index) == [(2,) * 2048]
    assert len(list((tmp_path / "tier").glob("*.entry"))) == 1


def test_non_persistent_store_beats_concurrent_eviction(tmp_path):
    cache = make_cache(tmp_path / "tier")
    tier = cache._disk_tier
    forget, prepare, held, raced = tier.forget, tier.prepare, [], []

    def racing_forget(key=None):
        held.append(cache._lock.locked())
        return forget(key)

    def racing_prepare(entry):
        prepare(entry)
        if raced:
            return
        # Another store inserts a persistent copy of the same key and it is
        # evicted to the spill queue while this store is outside the lock.
        raced.append(True)
        store(cache, 1)
        with cache._lock:
            cache._evict_lru(spill=True)
        raced.append((1,) * 2048 in tier._pending or (1,) * 2048 in tier._index)

    tier.prepare, tier.forget = racing_prepare, racing_forget
    layer = KVCache()
    keys = mx.full((1, 1, 2048, 4), 1, dtype=mx.float32)
    layer.update_and_fetch(keys, keys + 1)
    assert cache.store([1] * 2048, [layer], cache_persist=False)
    drain(cache)

    assert raced == [True, True]
    assert held == [True]
    assert not tier._index
    assert not list((tmp_path / "tier").glob("*.entry"))


def test_non_persistent_store_drops_copy_of_restored_entry(tmp_path):
    cache = make_cache(tmp_path / "tier")
    store(cache, 1)
    store(cache, 2)
    drain(cache)
    assert cache.fetch([1] * 2048)[0] is not None
    drain(cache)
    assert (1,) * 2048 in cache._entries and (1,) * 2048 in cache._disk_tier._index

    layer = KVCache()
    keys = mx.full((1, 1, 2048, 4), 1, dtype=mx.float32)
    layer.update_and_fetch(keys, keys + 1)
    assert cache.store([1] * 2048, [layer], cache_persist=False)

    assert (1,) * 2048 not in cache._disk_tier._index
