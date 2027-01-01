# SPDX-License-Identifier: Apache-2.0
"""Disk-store regressions for request-local KV persistence policy."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")
pytestmark = pytest.mark.requires_mlx

from rapid_mlx.mllm_batch_generator import MLLMBatchRequest
from rapid_mlx.models.mlx_vlm_vendored import apc
from rapid_mlx.runtime import cache as runtime_cache
from rapid_mlx.runtime import disk_kv_checkpoint as dkc
from rapid_mlx.runtime.radix_index import RadixPrefixIndex
from tests.test_mllm_prefix_cache_persistence import generator, tensors
from tests.test_prefix_cache_persistence import fresh_cache, make_kvcache
from tests.test_scheduler_disk_kv_hook import (
    _attach_stub_batch_generator,
    _make_request,
    _make_scheduler,
)


@pytest.mark.parametrize("value", [None, False, True])
def test_text_snapshot_honors_request_policy(tmp_path, value):
    cache = fresh_cache()
    kwargs = {} if value is None else {"cache_persist": value}
    tokens = [101, 102, 103]
    assert cache.store(tokens, make_kvcache(3), **kwargs)
    assert cache.fetch(tokens)[0] is not None  # RAM reuse survives the opt-out.
    path = tmp_path / "cache"
    assert cache.save_to_disk(str(path)) is (value is not False)
    restored = fresh_cache()
    assert restored.load_from_disk(str(path)) == int(value is not False)
    assert (tokens in restored) is (value is not False)
    if value is False:
        assert not list(tmp_path.rglob("*tokens.bin"))
        assert not list(tmp_path.rglob("*.safetensors"))


def test_private_entry_stays_private_on_duplicate_and_eviction(tmp_path):
    cache = fresh_cache()
    from dataclasses import replace

    cache._config = replace(cache._config, max_entries=1)
    private = [101, 102, 103]
    public = [201, 202, 203]
    assert cache.store(private, make_kvcache(3), cache_persist=False)
    assert cache.store(private, make_kvcache(3))
    assert not cache.save_to_disk(str(tmp_path / "before"))
    assert cache.store(public, make_kvcache(3))  # Evicts the private entry.
    assert private not in cache
    assert cache.save_to_disk(str(tmp_path / "after"))
    restored = fresh_cache()
    assert restored.load_from_disk(str(tmp_path / "after")) == 1
    assert private not in restored
    assert public in restored


def test_mixed_snapshot_and_radix_exclude_private_tokens(tmp_path, monkeypatch):
    cache = fresh_cache()
    cache._radix_index = RadixPrefixIndex()
    private, public = [101, 102, 103], [201, 202, 203]
    assert cache.store(private, make_kvcache(3), cache_persist=False)
    assert cache.store(public, make_kvcache(3))
    path = tmp_path / "cache"
    assert cache.save_to_disk(str(path))
    monkeypatch.setattr(runtime_cache, "_resolve_memory_aware_cache", lambda _: cache)
    runtime_cache._save_radix_index_after_cache(object(), str(path))
    assert json.loads((path / "radix.index").read_text())["keys"] == [public]
    restored = fresh_cache()
    assert restored.load_from_disk(str(path)) == 1
    assert private not in restored
    assert public in restored
    assert private in cache  # Filtering never mutates the live store/index.


@pytest.mark.parametrize("stage", ["after_snapshot", "before_commit"])
def test_snapshot_aborts_if_entry_becomes_private(tmp_path, monkeypatch, caplog, stage):
    from rapid_mlx import memory_cache

    cache = fresh_cache()
    tokens = [101, 102, 103]
    assert cache.store(tokens, make_kvcache(3))
    hook = (
        "_resolve_persist_min_free_disk_bytes"
        if stage == "after_snapshot"
        else "_fsync_dir"
    )
    original = getattr(memory_cache, hook)

    def flip_private(*args):
        # Exercise the duplicate-store path, including its lock, during save.
        assert cache.store(tokens, make_kvcache(3), cache_persist=False)
        return original(*args)

    monkeypatch.setattr(memory_cache, hook, flip_private)
    path = tmp_path / "cache"
    assert not cache.save_to_disk(str(path))
    assert cache._last_save_outcome == "failed"
    assert cache.committed_keys(str(path)) is None
    assert not path.exists()
    assert not (tmp_path / "cache.new").exists()
    assert not list(tmp_path.rglob("*.safetensors"))
    assert not list(tmp_path.rglob("*tokens.bin"))
    if stage == "before_commit":
        assert "cache_persist" in caplog.text
        assert "aborting" in caplog.text


@pytest.mark.parametrize("restore_persist", [False, True])
def test_commit_checks_entry_reinserted_during_save(
    tmp_path, monkeypatch, restore_persist
):
    from rapid_mlx import memory_cache

    cache = fresh_cache()
    tokens = [101, 102, 103]
    assert cache.store(tokens, make_kvcache(3))
    original = memory_cache._fsync_dir

    def evict_and_restore(*args):
        # Same key, new entry object: the snapshotted object stays persistable.
        assert cache.remove(tokens)
        assert cache.store(tokens, make_kvcache(3), cache_persist=restore_persist)
        return original(*args)

    monkeypatch.setattr(memory_cache, "_fsync_dir", evict_and_restore)
    path = tmp_path / "cache"
    assert cache.save_to_disk(str(path)) is restore_persist
    assert path.exists() is restore_persist


@pytest.mark.parametrize("late_persist", [False, True])
def test_radix_uses_committed_keys_after_live_store(
    tmp_path, monkeypatch, late_persist
):
    cache = fresh_cache()
    cache._radix_index = RadixPrefixIndex()
    saved, skipped, late = [101, 102, 103], [201, 202, 203], [301, 302, 303]
    assert cache.store(saved, make_kvcache(3))
    assert cache.store(skipped, make_kvcache(3))
    path = tmp_path / "cache"
    admissions = iter([False, True])
    assert cache.save_to_disk(str(path), should_abort=lambda _: next(admissions))
    assert cache.store(late, make_kvcache(3), cache_persist=late_persist)
    monkeypatch.setattr(runtime_cache, "_resolve_memory_aware_cache", lambda _: cache)
    runtime_cache._save_radix_index_after_cache(object(), str(path))
    assert json.loads((path / "radix.index").read_text())["keys"] == [saved]
    assert cache.committed_keys(str(path)) == frozenset({tuple(saved)})
    restored = fresh_cache()
    assert restored.load_from_disk(str(path)) == 1
    assert set(restored._entries) == set(cache.committed_keys(str(path)))
    assert skipped in cache and late in cache


def test_scheduler_checkpoint_opt_out_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(dkc, "get_default_root", lambda: str(tmp_path))
    sched = _make_scheduler()
    req = _make_request(260)
    req.sampling_params.cache_persist = False
    _attach_stub_batch_generator(sched, req)
    sched._maybe_disk_checkpoint(req, SimpleNamespace())
    assert list(tmp_path.iterdir()) == []
    req.sampling_params.cache_persist = True
    sched._maybe_disk_checkpoint(req, SimpleNamespace())
    assert len(list(tmp_path.rglob("*.safetensors"))) == 1


def test_checkpoint_writer_honors_policy(tmp_path):
    assert (
        dkc.write_checkpoint(
            make_kvcache(3),
            root=str(tmp_path),
            req_hash="private",
            token_offset=3,
            cache_persist=False,
        )
        is None
    )
    assert list(tmp_path.iterdir()) == []
    assert (
        dkc.write_checkpoint(
            make_kvcache(3),
            root=str(tmp_path),
            req_hash="public",
            token_offset=3,
        )
        is not None
    )
    assert len(list(tmp_path.rglob("*.safetensors"))) == 1


def test_cached_prompts_are_private_to_the_account(tmp_path):
    (tmp_path / "default").mkdir(mode=0o755)  # as older versions created it
    for namespace in ("default", "fresh"):
        store = apc.DiskBlockStore(tmp_path, namespace)
        try:
            assert store.dir.stat().st_mode & 0o777 == 0o700
        finally:
            store.close()


@pytest.mark.usefixtures("deterministic_apc_host_memory")
@pytest.mark.parametrize("capacity", [0, 1])
@pytest.mark.parametrize("value", [None, False, True])
def test_mllm_write_through_spill_and_shutdown(tmp_path, capacity, value):
    """Capacity zero forces disk-only admission; one retains a RAM snapshot."""
    gen = generator(capacity=capacity)
    disk = apc.DiskBlockStore(tmp_path / "apc")
    gen._prefix_cache.disk = disk
    kwargs = {} if value is None else {"cache_persist": value}
    request = MLLMBatchRequest(uid=0, request_id="request", prompt="prompt", **kwargs)
    request.full_prompt_token_ids = [1, 2, 3]
    try:
        gen._store_exact_text_prefix(request, tensors(), prefix_len=3)
        disk.flush()
        if value is False:
            assert disk.num_exact_indexed == 0
        else:
            assert disk.num_exact_indexed == 1
        saved = gen.save_exact_prefix_cache_to_disk(tmp_path / "shutdown")
        assert saved is (capacity > 0 and value is not False)
        if value is False:
            assert not list(tmp_path.rglob("*.safetensors"))
    finally:
        disk.close()
