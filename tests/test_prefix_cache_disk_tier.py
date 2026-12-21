# SPDX-License-Identifier: Apache-2.0
"""Exercise the text prefix disk tier with synthetic MLX cache layers."""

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
def open_engine(tmp_path, monkeypatch, request):
    from rapid_mlx.engine_core import EngineConfig, EngineCore
    from rapid_mlx.scheduler import SchedulerConfig

    monkeypatch.setattr(
        "rapid_mlx.runtime.cache.get_cache_dir", lambda cfg: str(tmp_path / "model")
    )
    config = EngineConfig(
        scheduler_config=SchedulerConfig(
            model_name="example", cache_memory_mb=1, prefix_cache_disk_gb=0.01
        )
    )

    def open_one():
        model = SimpleNamespace()
        tokenizer = SimpleNamespace(eos_token_id=2)
        engine = EngineCore(model, tokenizer, config)
        request.addfinalizer(engine.close)
        cache = engine.scheduler.memory_aware_cache
        cache._config = replace(cache._config, max_entries=1)
        return engine

    return open_one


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
