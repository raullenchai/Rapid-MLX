# SPDX-License-Identifier: Apache-2.0
"""Request propagation without model execution; real-store tests run on MLX."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from rapid_mlx.engine.batched import BatchedEngine
from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig
from rapid_mlx.request import RequestOutput


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("mllm", [False, True])
@pytest.mark.parametrize("value", [None, False, True])
async def test_engine_preserves_cache_policy(streaming, mllm, value):
    engine = BatchedEngine("test-model")
    engine._loaded = True
    engine._is_mllm = mllm
    engine._engine = MagicMock()
    engine._engine.engine.scheduler.config.max_concurrent_requests = 1
    engine._mllm_scheduler = MagicMock() if mllm else None
    if mllm:
        engine._mllm_scheduler.config.max_concurrent_requests = 1
    output = RequestOutput(
        request_id="request",
        output_token_ids=[42],
        new_token_ids=[42],
        output_text="ok",
        new_text="ok",
        finished=True,
        finish_reason="length",
        prompt_tokens=1,
        completion_tokens=1,
    )
    captured = []

    async def generate(**kwargs):
        captured.append(kwargs)
        kwargs["on_request_committed"]()
        return output

    async def add_request(**kwargs):
        await generate(**kwargs)
        return "request"

    async def stream_outputs(request_id):
        yield output

    target = engine._mllm_scheduler if mllm else engine._engine
    target.generate = generate
    target.add_request = add_request
    target.add_request_async = add_request
    target.stream_outputs = stream_outputs
    target.abort_request = AsyncMock()
    kwargs = {} if value is None else {"cache_persist": value}
    if mllm:
        kwargs["images"] = ["fixture-image"]
    if streaming:
        results = [out async for out in engine.stream_generate([1], **kwargs)]
        assert results[-1].finished
    else:
        await engine.generate([1], **kwargs)
    assert len(captured) == 1
    policy = (
        captured[0].get("cache_persist", True)
        if mllm
        else captured[0]["sampling_params"].cache_persist
    )
    assert policy is (value is not False)


@pytest.mark.parametrize("value", [None, False, True])
def test_mllm_scheduler_carries_policy_into_batch(value):
    sched = MLLMScheduler(MagicMock(), MagicMock(), MLLMSchedulerConfig())
    kwargs = {} if value is None else {"cache_persist": value}
    rid = sched.add_request(prompt="private prompt", **kwargs)
    assert sched.requests[rid].sampling_params.cache_persist is (value is not False)
    captured = []
    sched.batch_generator = SimpleNamespace(
        insert=lambda requests: captured.extend(requests) or [7],
    )
    sched._schedule_waiting()
    assert len(captured) == 1
    assert captured[0].cache_persist is (value is not False)


@pytest.mark.parametrize("value", [None, False, True])
def test_text_disk_snapshot_with_stubbed_tensor_serializer(
    tmp_path, monkeypatch, value
):
    """Exercise real snapshot/token/index IO; only tensor serialization is inert."""
    import importlib
    import json
    import struct
    from pathlib import Path

    tensor_cache = importlib.import_module("mlx_lm.models.cache")

    from rapid_mlx import memory_cache as mc
    from rapid_mlx.runtime import cache as runtime_cache
    from rapid_mlx.runtime.radix_index import RadixPrefixIndex
    from tests.test_agent_session_prefix_cache import _KVLayer

    if isinstance(tensor_cache, MagicMock):
        monkeypatch.setitem(
            tensor_cache.__dict__, "QuantizedKVCache", type("QuantizedKVCache", (), {})
        )

    def save_tensors(path, cache, metadata):
        header = json.dumps({"__metadata__": metadata}).encode()
        Path(path).write_bytes(struct.pack("<Q", len(header)) + header)

    monkeypatch.setattr(mc, "_save_prompt_cache_compat", save_tensors)
    cache = mc.MemoryAwarePrefixCache(
        object(),
        mc.MemoryCacheConfig(max_memory_mb=64, max_entries=2),
        radix_index=RadixPrefixIndex(),
    )
    private = [101, 102, 103]
    public = [201, 202, 203]
    kwargs = {} if value is None else {"cache_persist": value}
    assert cache.store(private, [_KVLayer(64)], **kwargs)
    assert cache.store(private, [_KVLayer(64)])  # Must not undo an opt-out.
    assert cache.store(public, [_KVLayer(64)])
    path = tmp_path / "snapshot"
    assert cache.save_to_disk(str(path))
    monkeypatch.setattr(runtime_cache, "_resolve_memory_aware_cache", lambda _: cache)
    runtime_cache._save_radix_index_after_cache(object(), str(path))
    expected = [public] if value is False else [private, public]
    assert sorted(json.loads((path / "radix.index").read_text())["keys"]) == expected
    index = json.loads((path / "index.json").read_text())
    stored_tokens = [
        mc._read_tokens_bin(
            str(path / f"entry_{entry['index']}_tokens.bin"),
            entry["num_tokens"],
            index["save_uuid"],
        )[0]
        for entry in index["entries"]
    ]
    assert stored_tokens == expected
    assert len(list(path.glob("*.safetensors"))) == len(expected)
    assert private in cache  # Snapshot filtering preserves in-memory reuse.
    assert cache.store([301, 302, 303], [_KVLayer(64)])  # Evicts private.
    assert private not in cache
    assert cache.save_to_disk(str(tmp_path / "after-eviction"))
    # Eviction did not spill a separate tensor file.
    assert len(list(tmp_path.rglob("*.safetensors"))) == len(expected) + 2


@pytest.mark.parametrize("value", [None, False, True])
def test_scheduler_prompt_and_completion_keep_policy(monkeypatch, value):
    from tests.test_agent_session_prefix_cache import _KVLayer, _register, _scheduler

    sched = _scheduler(monkeypatch)
    request = _register(sched, 7, 3)
    if value is not None:
        request.sampling_params.cache_persist = value
    sched._prompt_cache_save_cb(7, [_KVLayer(64)])
    prompt = tuple(request.prompt_token_ids)
    assert sched.memory_aware_cache._entries[prompt].cache_persist is (
        value is not False
    )
    request.output_token_ids = [104]
    request._extracted_cache = [_KVLayer(64)]
    sched.running[request.request_id] = request
    sched._cleanup_finished({request.request_id})
    completion = (*prompt, 104)
    assert sched.memory_aware_cache._entries[completion].cache_persist is (
        value is not False
    )
