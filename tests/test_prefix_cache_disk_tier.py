# SPDX-License-Identifier: Apache-2.0
"""Exercise the text prefix disk tier with synthetic MLX cache layers."""

import asyncio
import fcntl
import json
import os
import time
import weakref
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from rapid_mlx import disk_caches, memory_cache, prefix_cache_disk
from rapid_mlx.fair_share import FairShare
from rapid_mlx.hybrid_state_checkpoints import (
    StateCheckpoints,
    attach_checkpoints,
    layer_checkpoints,
)
from rapid_mlx.memory_cache import MemoryAwarePrefixCache, MemoryCacheConfig

mx = pytest.importorskip("mlx.core")
KVCache = pytest.importorskip("mlx_lm.models.cache").KVCache


def make_cache(directory: Path, gb=0.01):
    return MemoryAwarePrefixCache(
        None, MemoryCacheConfig(max_entries=1, disk_gb=gb), disk_dir=directory
    )


def store(cache, token, length=2048, *, suffix=()):
    tokens = [token] * length + list(suffix)
    # A lazy graph belonging to the producer stream cannot be evaluated for
    # the first time by the spill worker.
    with mx.stream(mx.new_thread_local_stream(mx.default_device())):
        keys = mx.full((1, 1, len(tokens), 4), token, dtype=mx.float32)
        values = keys + 1
        layer = KVCache()
        layer.update_and_fetch(keys, values)
        assert cache.store(tokens, [layer])
    return keys, values


def drain(cache):
    worker = cache._disk_tier._worker
    if worker is not None:
        worker.join(timeout=10)
        assert not worker.is_alive()


@pytest.fixture
def disk_cache(tmp_path, request):
    def create(*, gb=0.01):
        cache = make_cache(tmp_path / "tier", gb)
        request.addfinalizer(cache.close_disk_tier)
        return cache

    return create


@pytest.fixture
def spilled_cache(disk_cache):
    cache = disk_cache()
    store(cache, 1)
    store(cache, 2)
    drain(cache)
    (path,) = cache._disk_tier.directory.glob("*.entry")
    return cache, path


@pytest.fixture
def spilled_conversation(disk_cache):
    cache = disk_cache()
    store(cache, 1, suffix=(2, 3))
    store(cache, 1, length=16)
    drain(cache)
    prefix = [1] * 2048
    assert tuple(prefix + [2, 3]) in cache._disk_tier._index
    return cache, prefix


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


@pytest.mark.parametrize("keep_resident", [False, True])
def test_pressure_eviction_drops_queued_spill(open_engine, monkeypatch, keep_resident):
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
        store(cache, 4)  # The active write and queued spill occupy both slots.
        assert cache.get_stats()["disk_spill_drops"] == 1
        assert list(tier._pending) == [(1,) * 2048, (2,) * 2048]
        resident = weakref.ref(next(iter(cache._entries.values())).cache[0])

        if keep_resident:
            release = scheduler.retain_prefix_cache(keep_recent=1)
            assert release["entries_freed"] == release["bytes_freed"] == 0
            assert release["entries_kept"] == 1
            assert cache.probe([4] * 2048).match_type == "exact"
        else:
            assert scheduler._evict_one_prefix_cache_entry()
            assert resident() is None
        assert queued() is None
        assert list(tier._pending) == [(1,) * 2048]
    finally:
        resume.set()
        drain(cache)

    assert cache.get_stats()["disk_spills"] == 1
    assert cache.get_stats()["disk_spill_drops"] == 2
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
    tier.close()  # Repeated shutdown is safe even after another owner opened the tier.
    assert not tier._make_room(tier.cap)
    assert tier.stats()["disk_tier_entries"] == 0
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
    assert cache.probe([1] * 2048 + [3]).takeable
    assert cache.take([1] * 2048 + [3]) is None
    assert cache.probe([1] * 1024).match_type == "exact"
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

    assert cache.take([3] * 2048)[1:] == ([], "exact")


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
    tier = cache._disk_tier
    ((key, record),) = tier._index.items()
    monkeypatch.setattr(disk_caches, "_cli_disabled", args.disable_disk_caches)
    assert cache.fetch([1] * 2048)[0] is None
    assert tier.load(key, record) is None
    assert record.path.is_dir()
    assert tier.stats()["disk_restore_failures"] == 0
    store(cache, 3)
    drain(cache)
    assert cache.get_stats()["disk_spills"] == 1
    assert (
        make_cache(tmp_path / "disabled", args.prefix_cache_disk_gb)._disk_tier is None
    )
    assert not (tmp_path / "disabled").exists()

    cache.close_disk_tier()
    reopened = prefix_cache_disk.PrefixCacheDiskTier(directory, tier.config)
    try:
        assert reopened.stats()["disk_tier_entries"] == 0
        assert record.path.is_dir()
    finally:
        reopened.close()


@pytest.mark.parametrize("gb", [-1.0, float("inf"), float("nan")])
def test_disk_capacity_must_be_finite_and_nonnegative(gb):
    with pytest.raises(ValueError, match="capacity must be finite and nonnegative"):
        MemoryCacheConfig(disk_gb=gb)


def test_occupied_disk_tier_falls_back_to_ram(spilled_cache, caplog):
    original, path = spilled_cache
    fallback = make_cache(path.parent)
    assert fallback._disk_tier is None
    assert "cannot open tier" in caplog.text
    assert fallback.fetch([1] * 2048) == (None, [1] * 2048)
    store(fallback, 3)
    assert fallback.fetch([3] * 2048)[0] is not None
    assert original.get_stats()["disk_tier_entries"] == 1
    assert path.is_dir()


@pytest.mark.parametrize("damage", ["index", "uuid", "tokens", "symlink"])
def test_startup_discards_invalid_spills(spilled_cache, disk_cache, tmp_path, damage):
    cache, path = spilled_cache
    cache.close_disk_tier()
    index_path = path / "index.json"
    index = json.loads(index_path.read_text())
    if damage == "index":
        index["entries"] = []
        index_path.write_text(json.dumps(index))
    elif damage == "uuid":
        del index["save_uuid"]
        index_path.write_text(json.dumps(index))
    elif damage == "tokens":
        (path / "entry_0_tokens.bin").write_bytes(b"truncated")
    else:
        target = tmp_path / "outside-tier"
        path.rename(target)
        path.symlink_to(target, target_is_directory=True)

    reopened = disk_cache()
    stats = reopened.get_stats()
    assert stats["disk_restore_failures"] == 1
    assert stats["disk_tier_entries"] == stats["disk_tier_bytes"] == 0
    assert reopened.fetch([1] * 2048) == (None, [1] * 2048)
    assert not path.exists() and not path.is_symlink()
    if damage == "symlink":
        assert (target / "index.json").is_file()


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("class", "incompatible spill cache classes"),
        ("offset", "cache offset (2047) != tokens length (2048)"),
        ("empty", "empty spill cache"),
    ],
)
def test_restore_rejects_inconsistent_cache(
    spilled_cache, monkeypatch, caplog, damage, reason
):
    cache, path = spilled_cache
    if damage == "class":
        index_path = path / "index.json"
        index = json.loads(index_path.read_text())
        index["entries"][0]["cache_types"] = ["QuantizedKVCache"]
        index_path.write_text(json.dumps(index))
    else:
        load = memory_cache._load_prompt_cache_compat

        def load_damaged(entry_path):
            layers = load(entry_path)
            if damage == "empty":
                return []
            layers[0].offset -= 1
            return layers

        monkeypatch.setattr(memory_cache, "_load_prompt_cache_compat", load_damaged)

    tokens = [1] * 2048
    with caplog.at_level("DEBUG", logger=prefix_cache_disk.__name__):
        assert cache.fetch(tokens) == (None, tokens)
    assert reason in caplog.text
    assert cache.get_stats()["disk_restore_failures"] == 1
    assert cache.get_stats()["disk_restores"] == 0
    assert not path.exists()
    assert cache.fetch([2] * 2048)[0] is not None


def test_restore_admission_error_rejects_spill(spilled_cache, monkeypatch):
    cache, path = spilled_cache

    def fail_store(*args, **kwargs):
        raise RuntimeError("restore admission failed")

    monkeypatch.setattr(cache, "store", fail_store)
    tokens = [1] * 2048
    assert cache.fetch(tokens) == (None, tokens)
    assert cache.get_stats()["disk_restore_failures"] == 1
    assert not path.exists()
    assert cache.fetch([2] * 2048)[0] is not None


@pytest.mark.parametrize("load_fails", [False, True])
def test_remove_invalidates_inflight_restore(spilled_cache, monkeypatch, load_fails):
    cache, path = spilled_cache
    tokens = [1] * 2048
    load = memory_cache._load_prompt_cache_compat
    removed = []

    def remove_after_read(entry_path):
        layers = load(entry_path)
        removed.append(cache.remove(tokens))
        if load_fails:
            raise OSError("reader failed after invalidation")
        return layers

    monkeypatch.setattr(memory_cache, "_load_prompt_cache_compat", remove_after_read)
    assert cache.fetch(tokens) == (None, tokens)
    assert removed == [True]
    stats = cache.get_stats()
    assert stats["disk_restores"] == stats["disk_restore_failures"] == 0
    assert stats["disk_tier_entries"] == stats["disk_tier_bytes"] == 0
    assert not path.exists()
    assert not cache.remove(tokens)


def test_remove_detaches_spill_when_deletion_fails(spilled_cache, monkeypatch, caplog):
    cache, path = spilled_cache

    leftover = path.with_name(f".spill-{path.name}")

    def fail_delete(directory):
        assert directory == leftover
        raise PermissionError("spill directory is read-only")

    tokens = [1] * 2048
    with monkeypatch.context() as patch, caplog.at_level("WARNING"):
        patch.setattr(prefix_cache_disk.shutil, "rmtree", fail_delete)
        assert cache.remove(tokens)

    # The files could not be removed, but the entry is no longer restorable:
    # a restart must not bring the removed prefix back.
    assert leftover.is_dir() and not path.exists()
    assert "spill directory is read-only" in caplog.text
    assert cache.fetch(tokens) == (None, tokens)
    assert cache.get_stats()["disk_tier_bytes"] == 0
    cache.close_disk_tier()
    reopened = make_cache(path.parent)
    try:
        assert reopened.get_stats()["disk_tier_entries"] == 0
        assert reopened.fetch(tokens) == (None, tokens)
        assert not leftover.exists()
    finally:
        reopened.close_disk_tier()


def test_entry_larger_than_ram_budget_is_not_read_back(spilled_cache, monkeypatch):
    cache, path = spilled_cache
    tier = cache._disk_tier
    monkeypatch.setattr(tier, "load", lambda *_: pytest.fail("spill was read"))
    monkeypatch.setattr(cache, "_max_memory", 1)

    tokens = [1] * 2048
    assert cache.fetch(tokens) == (None, tokens)
    # Kept on disk: a later run with a larger budget can still use it.
    assert path.is_dir()
    assert cache.get_stats()["disk_tier_entries"] == 1
    assert cache.get_stats()["disk_restore_failures"] == 0


def test_unadmittable_spill_does_not_block_takeover(disk_cache, monkeypatch):
    cache = disk_cache()
    store(cache, 1)
    store(cache, 2)
    drain(cache)
    request = [2] * 2048 + [3]
    assert cache.probe(request).takeable

    # A longer spilled prefix that no longer fits must not suppress handing
    # over the resident match.
    tier = cache._disk_tier
    record = tier._index[(1,) * 2048]
    tier._index[tuple(request)] = record._replace(payload=2**60)
    assert cache.take(request) is not None
    assert cache.take([]) is None


def test_quota_reclaims_entry_whose_files_disappeared(spilled_cache):
    cache, path = spilled_cache
    tier = cache._disk_tier
    tier.delete([path])

    assert tier._make_room(tier.cap)
    assert cache.get_stats()["disk_tier_entries"] == 0
    assert cache.get_stats()["disk_tier_bytes"] == 0
    assert cache.fetch([1] * 2048) == (None, [1] * 2048)


def test_prepare_failure_keeps_resident_cache_usable(disk_cache, monkeypatch, caplog):
    cache = disk_cache()

    def fail_async_eval(*arrays):
        raise RuntimeError("array submission failed")

    with monkeypatch.context() as patch, caplog.at_level("DEBUG"):
        patch.setattr(mx, "async_eval", fail_async_eval)
        keys, _ = store(cache, 1)
    assert "array submission failed" in caplog.text
    loaded, remaining = cache.fetch([1] * 2048 + [3])
    assert remaining == [3]
    assert mx.array_equal(loaded[0].keys, keys).item()


def test_worker_start_failure_releases_queue_and_allows_retry(disk_cache, monkeypatch):
    cache = disk_cache()
    tier = cache._disk_tier
    store(cache, 1)
    (entry,) = cache._entries.values()

    def fail_start(self):
        assert self.name == "prefix-spill"
        raise RuntimeError("thread unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(Thread, "start", fail_start)
        store(cache, 2)
    assert tier._worker is None
    assert not tier._queue and not tier._pending
    assert cache.get_stats()["disk_spill_drops"] == 1
    assert cache.fetch([2] * 2048)[0] is not None

    tier.enqueue(entry)
    drain(cache)
    assert cache.get_stats()["disk_spills"] == 1
    assert cache.fetch([1] * 2048 + [3])[1] == [3]


@pytest.mark.parametrize("damage", ["write_error", "truncated_tensor"])
def test_bad_spill_is_never_published(disk_cache, monkeypatch, damage):
    cache = disk_cache()
    tier = cache._disk_tier
    write = prefix_cache_disk._write_persisted_entry

    def write_bad(cache_file, *args):
        checkpoints = write(cache_file, *args)
        if damage == "write_error":
            raise OSError("interrupted write")
        Path(cache_file).write_bytes(b"truncated")
        return checkpoints

    with monkeypatch.context() as patch:
        patch.setattr(prefix_cache_disk, "_write_persisted_entry", write_bad)
        store(cache, 1)
        store(cache, 2)
        drain(cache)
    assert cache.get_stats()["disk_spill_drops"] == 1
    assert not list(tier.directory.glob("*.entry"))
    assert not list(tier.directory.glob(".spill-*"))
    assert cache.fetch([1] * 2048) == (None, [1] * 2048)

    store(cache, 3)
    drain(cache)
    assert cache.get_stats()["disk_spills"] == 1
    assert cache.fetch([2] * 2048 + [3])[1] == [3]


@pytest.mark.parametrize("space_runs_out", ["before_write", "before_publish"])
def test_spill_respects_disk_reserve(disk_cache, monkeypatch, space_runs_out):
    cache = disk_cache()
    tier = cache._disk_tier
    staged = []

    def free_bytes(directory):
        staged.append(bool(list(Path(directory).glob(".spill-*"))))
        if space_runs_out == "before_write" or staged[-1]:
            return 0
        return 1 << 30

    monkeypatch.setenv(memory_cache.PREFIX_CACHE_MIN_FREE_DISK_BYTES_ENV, "1")
    monkeypatch.setattr(prefix_cache_disk, "_free_disk_bytes", free_bytes)
    store(cache, 1)
    store(cache, 2)
    drain(cache)

    # Checked before converting tensors, before staging, and before publishing.
    assert staged == (
        [False] if space_runs_out == "before_write" else [False, False, True]
    )
    assert cache.get_stats()["disk_spill_drops"] == 1
    assert cache.get_stats()["disk_tier_bytes"] == 0
    assert not list(tier.directory.glob("*.entry"))
    assert not list(tier.directory.glob(".spill-*"))
    assert cache.fetch([2] * 2048)[0] is not None


@pytest.mark.parametrize("invalidate_at", ["before_write", "before_publish"])
def test_invalidated_spill_is_never_published(disk_cache, monkeypatch, invalidate_at):
    cache = disk_cache()
    tier = cache._disk_tier
    make_room = tier._make_room
    invalidations = []
    tokens = [1] * 2048

    def make_room_then_invalidate(*args, **kwargs):
        allowed = make_room(*args, **kwargs)
        phase = (
            "before_publish"
            if list(tier.directory.glob(".spill-*"))
            else "before_write"
        )
        if phase == invalidate_at:
            cache.remove(tokens)
            invalidations.append(phase)
        return allowed

    monkeypatch.setattr(tier, "_make_room", make_room_then_invalidate)
    store(cache, 1)
    store(cache, 2)
    drain(cache)

    assert invalidations == [invalidate_at]
    assert cache.get_stats()["disk_spill_drops"] == 1
    assert not list(tier.directory.glob("*.entry"))
    assert not list(tier.directory.glob(".spill-*"))
    assert cache.fetch(tokens) == (None, tokens)
    assert cache.fetch([2] * 2048)[0] is not None


def test_lru_keep_limit_preserves_resident_entry(disk_cache):
    cache = disk_cache()
    store(cache, 1)
    with cache._lock:
        assert not cache._evict_lru(keep=1)
    assert cache.fetch([1] * 2048)[0] is not None
    assert cache.get_stats()["evictions"] == 0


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


def test_concurrent_fetches_restore_a_spill_once(spilled_cache):
    cache, _ = spilled_cache
    tier = cache._disk_tier
    load, loads, gate = tier.load, [], Event()

    def slow_load(key, record):
        loads.append(key)
        gate.wait(5)
        return load(key, record)

    tier.load = slow_load
    tokens = [1] * 2048 + [3]
    results = []
    threads = [
        Thread(target=lambda: results.append(cache.fetch(tokens))) for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    # Give the other requests time to reach the restore before it completes.
    time.sleep(0.3)
    gate.set()
    for thread in threads:
        thread.join(10)

    assert len(loads) == 1
    assert [remaining for _, remaining in results] == [[3]] * 3
    assert cache.get_stats()["disk_restores"] == 1


@pytest.mark.parametrize("suffix", [[4, 5], []], ids=["diverged", "shorter"])
def test_disk_restores_shared_prefix(spilled_conversation, suffix):
    cache, prefix = spilled_conversation
    tokens = prefix + suffix
    assert cache.probe(tokens).matched_tokens == 16

    loaded, remaining = cache.fetch(tokens)

    assert remaining == suffix
    assert loaded[0].offset == len(prefix)
    assert cache.get_stats()["disk_restores"] == 1


@pytest.mark.parametrize("ineligible", ["non_trimmable", "too_short", "no_gain"])
def test_disk_skips_unusable_shared_prefix(
    spilled_conversation, monkeypatch, ineligible
):
    cache, prefix = spilled_conversation
    tier = cache._disk_tier
    key = tuple(prefix + [2, 3])
    monkeypatch.setattr(tier, "load", lambda *_: pytest.fail("spill was read"))
    matched = 16
    if ineligible == "non_trimmable":
        tier._index[key] = tier._index[key]._replace(non_trimmable=True)
    elif ineligible == "too_short":
        prefix = prefix[:-1]
    else:
        store(cache, 1)
        matched = len(prefix)
    tokens = prefix + [4, 5]

    loaded, remaining = cache.fetch(tokens)

    assert remaining == tokens[matched:]
    assert loaded[0].offset == matched
    assert cache.get_stats()["disk_restores"] == 0


def test_disk_prefers_longest_reuse_and_exact_prefix_on_tie(disk_cache):
    cache = disk_cache()
    store(cache, 1, suffix=(2, 3))
    store(cache, 1)
    store(cache, 2)
    drain(cache)
    tier = cache._disk_tier
    prefix = (1,) * 2048
    # Strict prefixes are reusable without trimming, even for hybrid caches.
    tier._index[prefix] = tier._index[prefix]._replace(non_trimmable=True)
    assert tier.match(prefix + (4,), 0, cache._max_memory)[0] == prefix
    assert tier.match(prefix + (2, 4), 0, cache._max_memory)[0] == prefix + (2, 3)
    assert tier.match(prefix, 0, cache._max_memory)[0] == prefix + (2, 3)


def test_take_defers_to_longer_spilled_shared_prefix(spilled_conversation):
    cache, prefix = spilled_conversation
    tokens = prefix + [4, 5]
    assert cache.probe(tokens).takeable
    assert cache.take(tokens) is None
    assert cache.probe(tokens).matched_tokens == 16
    assert cache.get_stats()["disk_restores"] == 0


def test_unsuccessful_disk_rewind_is_not_read_again(spilled_conversation, monkeypatch):
    cache, prefix = spilled_conversation
    cache._config = replace(cache._config, max_entries=2)
    tier = cache._disk_tier
    load, reads = tier.load, []

    def count_read(key, record):
        reads.append(key)
        return load(key, record)

    monkeypatch.setattr(tier, "load", count_read)
    monkeypatch.setattr(memory_cache, "_rewind_feasible", lambda *_: False)
    tokens = prefix + [4, 5]
    key = tuple(prefix + [2, 3])
    assert cache.fetch(tokens)[1] == tokens[16:]
    assert reads == [key]

    assert cache.fetch(tokens)[1] == tokens[16:]
    assert reads == [key]
    assert cache.take(tokens) is not None

    cache.clear(reset_stats=False, clear_disk=False)
    assert cache.fetch(tokens) == (None, tokens)
    assert cache.fetch(list(key))[1] == []
    assert reads == [key, key]


def test_cancelled_spill_is_not_written(spilled_cache):
    cache, _ = spilled_cache
    tier = cache._disk_tier
    entry = cache._entries[(2,) * 2048]

    # Not queued (already dropped or invalidated): the worker must skip it.
    assert not tier._write(entry)
    assert not list(tier.directory.glob(".spill-*"))
    assert cache.get_stats()["disk_tier_entries"] == 1


def test_restore_makes_room_before_loading(spilled_cache):
    cache, _ = spilled_cache
    tier = cache._disk_tier
    load, resident_at_load = tier.load, []

    def spy(key, record):
        resident_at_load.append(list(cache._entries))
        return load(key, record)

    tier.load = spy
    # The budget fits the spilled entry only once the resident one is gone.
    cache._max_memory = tier._index[(1,) * 2048].size
    assert cache.fetch([1] * 2048 + [3])[1] == [3]
    drain(cache)

    assert resident_at_load == [[]]
    # The entry that made way was spilled, not lost.
    assert (2,) * 2048 in tier._index


def test_oversized_spill_is_refused_before_conversion(spilled_cache, monkeypatch):
    cache, _ = spilled_cache
    tier = cache._disk_tier
    entry = cache._entries[(2,) * 2048]
    tier._pending[entry.tokens] = entry
    monkeypatch.setattr(
        prefix_cache_disk,
        "_persistable_cache",
        lambda *_: pytest.fail("tensors were converted"),
    )

    monkeypatch.setattr(tier, "cap", entry.memory_bytes - 1)
    assert not tier._write(entry)
    monkeypatch.setattr(tier, "cap", 10**9)
    monkeypatch.setattr(
        prefix_cache_disk, "_resolve_persist_min_free_disk_bytes", lambda: 1
    )
    monkeypatch.setattr(prefix_cache_disk, "_free_disk_bytes", lambda _: 1)
    assert not tier._write(entry)


@pytest.mark.parametrize(
    ("available", "working_set", "written"),
    [(8 << 30, 8 << 30, True), (1 << 30, 8 << 30, False), (8 << 30, 1 << 30, False)],
)
def test_quantized_spill_needs_memory_for_its_expansion(
    disk_cache, monkeypatch, available, working_set, written
):
    from mlx_lm.models.cache import QuantizedKVCache

    cache = disk_cache()
    keys = mx.random.normal((1, 1, 2048, 64))
    layer = QuantizedKVCache(group_size=64, bits=4)
    layer.update_and_fetch(keys, keys + 1)
    mx.eval(layer.state)
    entry = memory_cache._CacheEntry.create([1] * 2048, [layer])
    tier = cache._disk_tier
    tier._pending[entry.tokens] = entry
    monkeypatch.setattr(prefix_cache_disk, "_get_available_memory", lambda: available)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": working_set}
    )
    assert tier._write(entry) is written
    assert bool(tier._index) is written


def test_unquantized_spill_does_not_need_expansion_memory(spilled_cache, monkeypatch):
    cache, _ = spilled_cache
    tier = cache._disk_tier
    entry = cache._entries[(2,) * 2048]
    tier._pending[entry.tokens] = entry
    monkeypatch.setattr(prefix_cache_disk, "_get_available_memory", lambda: 0)
    assert tier._write(entry)


def test_headroom_without_a_working_set_limit(monkeypatch):
    monkeypatch.setattr(prefix_cache_disk, "_get_available_memory", lambda: 3 << 30)
    monkeypatch.setattr(mx, "device_info", dict)
    assert prefix_cache_disk._expansion_headroom() == 2 << 30


@pytest.mark.parametrize(
    ("settings", "warns"),
    [
        ({}, False),
        ({"enable_prefix_cache": False}, True),
        ({"use_paged_cache": True}, True),
        ({"use_memory_aware_cache": False}, True),
        ({"use_paged_cache": True, "prefix_cache_disk_gb": 0.0}, False),
        ({"use_paged_cache": True, "prefix_cache_disk_gb": None}, False),
    ],
)
def test_text_lane_reports_inactive_disk_tier(caplog, settings, warns):
    import logging

    from rapid_mlx.engine.batched import BatchedEngine
    from rapid_mlx.scheduler import SchedulerConfig

    config = SchedulerConfig(**{"prefix_cache_disk_gb": 2.0, **settings})
    engine = BatchedEngine("unit-test/text-model", scheduler_config=config)
    engine._is_mllm = False
    with caplog.at_level(logging.WARNING, logger="rapid_mlx.engine.batched"):
        engine._warn_if_disk_tier_inactive()
    assert ("--prefix-cache-disk-gb has no effect" in caplog.text) is warns


@pytest.mark.parametrize(
    ("disk_gb", "disabled", "falls_back_to_text", "warns"),
    [
        (2.0, False, False, True),
        (0.0, False, False, False),
        (None, False, False, False),
        (2.0, True, False, False),
        (2.0, False, True, False),
    ],
)
def test_multimodal_lane_reports_inactive_disk_tier(
    monkeypatch, caplog, disk_gb, disabled, falls_back_to_text, warns
):
    import logging

    from rapid_mlx.engine.batched import BatchedEngine
    from rapid_mlx.scheduler import SchedulerConfig

    engine = BatchedEngine(
        "unit-test/mllm-model",
        force_mllm=True,
        scheduler_config=SchedulerConfig(prefix_cache_disk_gb=disk_gb),
    )

    async def start_mllm():
        engine._is_mllm = not falls_back_to_text

    monkeypatch.setattr(engine, "_start_mllm", start_mllm)
    monkeypatch.setattr(disk_caches, "disabled", lambda: disabled)

    with caplog.at_level(logging.WARNING, logger="rapid_mlx.engine.batched"):
        asyncio.run(engine._start_engine())

    assert ("--prefix-cache-disk-gb has no effect" in caplog.text) is warns


def test_flush_waits_for_writes_and_gives_up_on_a_stalled_disk(
    open_engine, monkeypatch
):
    scheduler = open_engine().scheduler
    cache = scheduler.memory_aware_cache
    store(cache, 1)
    scheduler._evict_one_prefix_cache_entry(spill=True)
    scheduler._flush_prefix_cache_spills()
    assert cache.get_stats()["disk_spills"] == 1

    resume = Event()
    write = prefix_cache_disk._write_persisted_entry

    def stalled(*args):
        assert resume.wait(timeout=10)
        return write(*args)

    monkeypatch.setattr(prefix_cache_disk, "_write_persisted_entry", stalled)
    monkeypatch.setattr("rapid_mlx.scheduler._SPILL_FLUSH_SECONDS", 0.05)
    try:
        for n in (2, 3):
            store(cache, n)
            scheduler._evict_one_prefix_cache_entry(spill=True)
        scheduler._flush_prefix_cache_spills()
        assert not cache._disk_tier._queue
    finally:
        resume.set()
        drain(cache)


def store_turns(cache, lengths):
    """Store one growing conversation, spilling each turn; return its arrays."""
    from mlx_lm.models.cache import ArraysCache, CacheList

    cache._config = replace(cache._config, hybrid_reuse_max_entries=1)
    n = lengths[-1]
    keys = mx.random.normal((1, 1, n, 4))
    tokens = list(range(n))
    for length in lengths:
        layer, inner, state = KVCache(), KVCache(), ArraysCache(1)
        layer.update_and_fetch(keys[..., :length, :], -keys[..., :length, :])
        inner.update_and_fetch(keys[..., :length, :] + 1, keys[..., :length, :])
        state[0] = mx.full((1, 4096), length)
        layers = [layer, CacheList(inner, ArraysCache(1)), state]
        layers[1].caches[1][0] = mx.full((1, 4), length)
        # The oldest checkpoint is dropped at each turn and one is added.
        held = [p for p in (100, 200, *lengths) if p <= length][-3:]
        attach_checkpoints(
            layers,
            [
                None,
                None,
                StateCheckpoints(
                    [(p, (mx.full((1, 4096), p),)) for p in held],
                    anchor_position=held[0],
                ),
            ],
        )
        mx.eval(layer.state, layers[1].state, state.state)
        assert cache.store(tokens[:length], layers, evict_prefixes=False)
        with cache._lock:
            cache._evict_lru(spill=True)
        drain(cache)
    return tokens, keys


def assert_restores(cache, tokens, keys, length, checkpoints):
    restored, remaining = cache.fetch(tokens[:length] + [-1])
    assert remaining == [-1]
    plain, nested, state = restored
    assert plain.offset == nested.caches[0].offset == length
    assert mx.array_equal(plain.state[0], keys[..., :length, :])
    assert mx.array_equal(plain.state[1], -keys[..., :length, :])
    assert mx.array_equal(nested.caches[0].state[0], keys[..., :length, :] + 1)
    assert nested.caches[1][0][0, 0].item() == state[0][0, 0].item() == length
    holder = layer_checkpoints(state)
    assert holder.positions == checkpoints
    assert holder.anchor_position == checkpoints[0]
    for p in checkpoints:
        assert holder.arrays_at(p)[0][0, 0].item() == p


def test_a_continued_conversation_writes_only_what_is_new(tmp_path):
    cache = make_cache(tmp_path / "tier")
    tokens, keys = store_turns(cache, [3000, 3100, 3200])
    tier = cache._disk_tier
    first, second, third = tier._index.values()
    # 100 more positions of four (1, 1, n, 4) float32 arrays, and one state.
    arrays = [(r.path / "entry_0.safetensors").stat().st_size for r in (first, third)]
    assert arrays[0] > 3000 * 64
    assert arrays[1] < 100 * 64 + 4096 * 4 + 4096
    # One checkpoint is new.
    assert (third.path / "entry_0_ckpt.safetensors").stat().st_size < 4096 * 4 + 1024
    assert third.payload == first.size + second.size + third.size
    assert_restores(cache, tokens, keys, 3200, (3000, 3100, 3200))
    cache.close_disk_tier()

    reopened = make_cache(tmp_path / "tier")
    reopened._config = replace(reopened._config, hybrid_reuse_max_entries=1)
    records = list(reopened._disk_tier._index.values())
    assert [r.payload for r in records] == [
        first.payload,
        second.payload,
        third.payload,
    ]
    assert_restores(reopened, tokens, keys, 3200, (3000, 3100, 3200))
    assert reopened.get_stats()["disk_restore_failures"] == 0
    reopened.close_disk_tier()


def test_a_conversation_is_evicted_from_its_end(disk_cache):
    cache = disk_cache()
    tokens, keys = store_turns(cache, [3000, 3100, 3200])
    tier = cache._disk_tier
    assert tier._make_room(tier.cap - tier._bytes + 1)
    assert [len(k) for k in tier._index] == [3000, 3100]
    # The entry a write continues is not evicted to make room for it.
    assert not tier._make_room(tier.cap, keep=tuple(tokens[:3100]))
    assert [len(k) for k in tier._index] == [3000, 3100]
    assert_restores(cache, tokens, keys, 3100, (200, 3000, 3100))


def test_entries_go_with_the_one_they_continue(disk_cache, tmp_path):
    cache = disk_cache()
    tokens, _ = store_turns(cache, [3000, 3100, 3200])
    tier = cache._disk_tier
    paths = [r.path for r in tier._index.values()]
    (paths[0] / "entry_0.safetensors").write_bytes(b"")
    assert cache.fetch(tokens[:3200] + [-1])[0] is None
    assert [len(k) for k in tier._index] == [3000, 3100]
    assert cache.remove(tokens[:3000])
    assert not tier._index
    assert tier._bytes == 0
    assert not any(path.exists() for path in paths)


def test_startup_drops_an_entry_whose_base_is_gone(tmp_path):
    cache = make_cache(tmp_path / "tier")
    store_turns(cache, [3000, 3100, 3200])
    tier = cache._disk_tier
    base, _, last = [r.path for r in tier._index.values()]
    cache.close_disk_tier()
    tier.delete([base])
    reopened = make_cache(tmp_path / "tier")
    assert not reopened._disk_tier._index
    assert not last.exists()
    reopened.close_disk_tier()


def test_a_write_is_dropped_when_its_base_leaves(disk_cache, monkeypatch):
    cache = disk_cache()
    write = prefix_cache_disk._write_persisted_entry

    def forget_base(entry, tokens_path, layers, key, uuid):
        if len(key) == 3100:
            tier.delete(tier.forget(key[:3000]))
        return write(entry, tokens_path, layers, key, uuid)

    tier = cache._disk_tier
    monkeypatch.setattr(prefix_cache_disk, "_write_persisted_entry", forget_base)
    store_turns(cache, [3000, 3100])
    assert not tier._index


def test_a_write_stops_when_its_base_was_just_evicted(disk_cache, monkeypatch):
    cache = disk_cache()
    tier = cache._disk_tier
    base_for = tier._base_for

    def evicted(key, layers):
        found = base_for(key, layers)
        if len(key) == 3100:
            tier.delete(tier.forget(key[:3000]))
        return found

    monkeypatch.setattr(tier, "_base_for", evicted)
    store_turns(cache, [3000, 3100])
    assert not tier._index


def test_checkpoints_missing_from_a_base_are_left_out(disk_cache):
    cache = disk_cache()
    tokens, keys = store_turns(cache, [3000, 3100])
    first = next(iter(cache._disk_tier._index.values()))
    (first.path / "entry_0_ckpt.safetensors").unlink()
    restored, _ = cache.fetch(tokens[:3100] + [-1])
    assert layer_checkpoints(restored[2]).positions == (3100,)


def test_a_cache_without_plain_layers_is_written_whole(disk_cache):
    from mlx_lm.models.cache import RotatingKVCache

    cache = disk_cache()
    store(cache, 1)
    drain(cache)
    tier = cache._disk_tier
    assert tier._base_for((1,) * 2100, [RotatingKVCache(64)]) == (None, [])


def test_no_room_is_made_with_disk_caches_off(disk_cache, monkeypatch):
    tier = disk_cache()._disk_tier
    monkeypatch.setattr(disk_caches, "disabled", lambda: True)
    assert not tier._make_room(tier.cap + 1)


def test_segments_that_do_not_join_are_rejected(disk_cache, monkeypatch):
    cache = disk_cache()
    tokens, _ = store_turns(cache, [3000, 3100])
    load = prefix_cache_disk._load_prompt_cache_compat

    def short(path):
        loaded = load(path)
        loaded[0].state = tuple(a[..., 1:, :] for a in loaded[0].state)
        return loaded

    monkeypatch.setattr(prefix_cache_disk, "_load_prompt_cache_compat", short)
    assert cache.fetch(tokens[:3100] + [-1])[0] is None
    assert cache.get_stats()["disk_restore_failures"] == 1


def write_tier(path, size, mtime):
    entry = path / "old.entry"
    entry.mkdir(parents=True)
    (entry / "entry_0.safetensors").write_bytes(b"x" * size)
    os.utime(path, (mtime, mtime))
    return entry


def test_serve_keeps_conversations_on_disk_by_default():
    from rapid_mlx.cli import build_parser

    args = build_parser().parse_args(["serve", "example"])
    assert args.prefix_cache_disk_gb is None
    assert disk_caches.overruled_settings(prefix_cache_disk_gb=None) == []


@pytest.mark.parametrize(
    ("free", "expected"),
    [(None, 20 << 30), (100 << 30, 20 << 30), (10 << 30, (10 << 30) + 1000 >> 1)],
)
def test_default_capacity_follows_the_free_space(tmp_path, monkeypatch, free, expected):
    monkeypatch.setattr(prefix_cache_disk, "_free_disk_bytes", lambda path: free)
    write_tier(tmp_path / "other.tier-v2", 1000, 1)
    cache = make_cache(tmp_path / "model.tier-v2", None)
    assert cache._disk_tier.cap == expected
    cache.close_disk_tier()


def test_models_share_the_capacity(tmp_path):
    cap = int(0.01 * (1 << 30))
    oldest = write_tier(tmp_path / "a.tier-v2", cap // 2, 1)
    used = write_tier(tmp_path / "b.tier-v2", cap // 2, 2)
    newest = write_tier(tmp_path / "c.tier-v2", cap // 4, 3)
    snapshot = write_tier(tmp_path / "a", cap, 1)
    with (used.parent / ".owner").open("a") as owner:
        os.utime(used.parent, (2, 2))
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache = make_cache(tmp_path / "model.tier-v2")
        # Over the capacity: the oldest goes, one that a server holds stays.
        assert [p.exists() for p in (oldest, used, newest, snapshot)] == [
            False,
            True,
            True,
            True,
        ]
        store(cache, 1)
        store(cache, 2)
        drain(cache)
        assert len(cache._disk_tier._index) == 1
        assert newest.exists()
        assert cache._disk_tier._make_room(cap // 4 + cap // 8)
        assert used.exists() and not newest.exists()
        cache.close_disk_tier()


def test_servers_take_turns_to_write(disk_cache):
    cache = disk_cache()
    tier = cache._disk_tier
    with (tier.directory.parent / ".tier.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        store(cache, 1)
        store(cache, 2)
        assert not tier.flush(0.2)
        assert not tier._index
    drain(cache)
    assert len(tier._index) == 1


def test_expanding_a_quantized_entry_counts_all_of_it(disk_cache, monkeypatch):
    cache = disk_cache()
    tier = cache._disk_tier
    store(cache, 1)
    with cache._lock:
        cache._evict_lru(spill=True)
    drain(cache)
    monkeypatch.setattr(prefix_cache_disk, "_persistable_cache", list)
    # Room for the 52 new positions, not for the whole entry.
    monkeypatch.setattr(prefix_cache_disk, "_expansion_headroom", lambda: 2100 * 32 - 1)
    store(cache, 1, length=2100)
    with cache._lock:
        cache._evict_lru(spill=True)
    drain(cache)
    assert [len(k) for k in tier._index] == [2048]


def test_restore_bytes_counts_the_entries_it_continues(disk_cache, monkeypatch):
    cache = disk_cache()
    tokens, _ = store_turns(cache, [3000, 3100])
    first, last = cache._disk_tier._index.values()
    assert cache.restore_bytes(tokens + [-1]) == first.size + last.size
    assert cache.restore_bytes([]) == cache.restore_bytes([-1] * 3000) == 0
    monkeypatch.setattr(disk_caches, "disabled", lambda: True)
    assert cache.restore_bytes(tokens + [-1]) == 0


def _restoring_scheduler(payload, active, running):
    from rapid_mlx.request import Request, SamplingParams
    from rapid_mlx.scheduler import Scheduler

    calls = []
    scheduler = Scheduler.__new__(Scheduler)
    scheduler._fair_share = FairShare()
    scheduler.running = running
    scheduler.waiting = []
    scheduler._resolve_metal_cap_bytes = lambda: 10_000
    scheduler._current_metal_active_bytes = lambda: active[0]
    scheduler.memory_aware_cache = SimpleNamespace(
        restore_bytes=lambda prompt: payload,
        fetch=lambda prompt, restore=True: calls.append(restore) or (None, prompt),
        _last_match_type="miss",
        _entries={},
    )
    scheduler._reclaim_prefix_cache_for_prefill = lambda request, cohort_need=None: (
        calls.append(cohort_need)
    )
    request = Request("r", [1, 2, 3], SamplingParams())
    request.prompt_token_ids = [1, 2, 3]
    return scheduler, request, calls


@pytest.mark.parametrize("payload", [0, 5000])
def test_room_is_made_before_a_restore(payload):
    scheduler, request, calls = _restoring_scheduler(payload, [5000], {"other": 1})
    scheduler._fetch_memory_aware_prefix(request)
    assert calls == ([payload] if payload else []) + [True, None]
    assert request._restore_needs_bytes == 0


def test_a_restore_waits_for_memory_while_others_run():
    active = [5001]
    scheduler, request, calls = _restoring_scheduler(5000, active, {"other": 1})
    scheduler._fetch_memory_aware_prefix(request)
    assert calls == [5000, False, None] and request._restore_needs_bytes == 5000
    scheduler._prefill_leader_for = lambda request: None
    calls.clear()
    scheduler.waiting = [request]
    assert scheduler._pop_waiting_for_admission() is request and calls == []
    active[0] = 5000
    scheduler.waiting = [request]
    scheduler._pop_waiting_for_admission()
    assert calls == [5000, True, None] and request._restore_needs_bytes == 0
    # Nothing running would ever free memory, so it is read instead.
    active[0] = 9000
    scheduler.running = {}
    request._restore_needs_bytes = 5000
    calls.clear()
    scheduler.waiting = [request]
    assert scheduler._pop_waiting_for_admission() is request
    assert calls == [5000, False, None] and request._restore_needs_bytes == 0


def test_an_entry_on_disk_is_loaded_only_when_allowed(disk_cache):
    cache = disk_cache()
    tokens, _ = store_turns(cache, [3000])
    cache._entries.clear()
    assert cache.fetch(tokens + [-1], restore=False)[0] is None
    assert cache._disk_tier.restores == 0


def test_space_held_by_a_running_server_counts(tmp_path):
    cache = make_cache(tmp_path / "model.tier-v2")
    tier = cache._disk_tier
    store_turns(cache, [3000])
    kept = dict(tier._index)
    assert kept
    other = tier.directory.with_name("other.tier-v2")
    (other / "a.entry").mkdir(parents=True)
    (other / "a.entry" / "x").write_bytes(b"0" * 5000)
    with (other / ".owner").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        tier.cap = 5000 + 3999
        # What it wrote after this server started leaves no room, and our own
        # entries are not given up for nothing.
        assert not tier._make_room(4000)
        assert dict(tier._index) == kept and (other / "a.entry").exists()
    tier.cap = tier._bytes + 3000
    assert tier._make_room(3000)
    assert dict(tier._index) == kept and not (other / "a.entry").exists()
    cache.close_disk_tier()


def test_joining_holds_the_pieces_of_one_layer_at_a_time(disk_cache, monkeypatch):
    cache = disk_cache()
    tokens, _ = store_turns(cache, [3000, 6000])
    tier = cache._disk_tier
    key, record = max(tier._index.items(), key=lambda item: len(item[0]))
    assert record.base is not None
    evaluated = []
    real = mx.eval
    monkeypatch.setattr(mx, "eval", lambda *a: evaluated.append(a) or real(*a))
    restored, _ = tier.load(key, record)
    pairs = [a[0] for a in evaluated if len(a) == 1 and isinstance(a[0], tuple)]
    assert restored and len(pairs) == 2  # the recurrent layer has no pieces
    assert all(keys.shape[2] == len(key) for keys, _ in pairs)
