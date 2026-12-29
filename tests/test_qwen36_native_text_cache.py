# SPDX-License-Identifier: Apache-2.0
"""Contracts for Qwen3.6 shared-weight native-cache text serving."""

from __future__ import annotations

import concurrent.futures
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx")
pytestmark = [
    pytest.mark.requires_mlx,
    pytest.mark.usefixtures("preserve_mlx_generation_streams"),
]

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, BatchKVCache, KVCache

from rapid_mlx.engine.batched import (
    BatchedEngine,
    Qwen36NativeCacheTextWrapper,
    _qwen36_text_arrays_cache_type,
    _should_start_qwen36_native_text_cache,
    _supports_qwen36_native_text_cache,
    _supports_qwen38_dense_native_text_cache,
)
from scripts.benchmark_qwen36_native_text_cache import _behavioral_pass


@pytest.mark.parametrize(
    ("name", "text"),
    [
        (
            "coding",
            "```python\ndef two_sum(nums, target): return []\n"
            "assert two_sum([], 0) == []\n"
            "assert two_sum([1], 1) == []\n"
            "assert two_sum([1, 2], 3) == [0, 1]\n```",
        ),
        ("creative", "A lighthouse song rose through the frozen ice."),
        ("reasoning", "The final price is unchanged, so there is 0% net change."),
        ("json", '{"prime": false, "explanation": "13 times 17"}'),
        (
            "tool",
            '```json\n{"name":"weather","arguments":{"location":"Kyoto"}}\n```',
        ),
    ],
)
def test_benchmark_behavioral_contract_accepts_valid_outputs(name, text):
    assert _behavioral_pass(name, text) is True


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("coding", "def two_sum(nums, target): return []"),
        ("creative", "A lighthouse stood in rain."),
        ("reasoning", "The price changes."),
        ("json", '{"prime": true, "explanation": "wrong"}'),
        ("tool", '{"name":"weather","arguments":{"location":"Osaka"}}'),
    ],
)
def test_benchmark_behavioral_contract_rejects_missing_requirements(name, text):
    assert _behavioral_pass(name, text) is False


class _LanguageModel:
    def __init__(self):
        self.layers = [
            SimpleNamespace(is_linear=True),
            SimpleNamespace(is_linear=False),
        ]

    def __call__(self, value):
        return SimpleNamespace(logits=value)


def test_wrapper_changes_only_cache_construction():
    model = _LanguageModel()
    wrapper = Qwen36NativeCacheTextWrapper(model)

    caches = wrapper.make_cache()

    assert isinstance(caches[0], ArraysCache)
    assert isinstance(caches[1], KVCache)
    assert wrapper.layers is model.layers
    assert wrapper("same-array") == "same-array"
    assert not hasattr(model, "_position_ids")
    assert not hasattr(model, "_rope_deltas")


def test_native_text_arrays_cache_owns_vlm_window_update_contract():
    from mlx_vlm.models.cache import ArraysCache as VLMCompatArraysCache

    from rapid_mlx.models.mlx_vlm_vendored.cache import (
        ArraysCache as VendoredVLMCompatArraysCache,
    )

    cache_type = _qwen36_text_arrays_cache_type()
    cache = cache_type(size=2)
    source = mx.arange(2 * 5 * 2).reshape(2, 5, 2)

    state = cache.update_window(
        0,
        source,
        2,
        lengths=mx.array([3, 2]),
    )

    assert isinstance(cache, ArraysCache)
    assert isinstance(cache, VLMCompatArraysCache)
    assert isinstance(cache, VendoredVLMCompatArraysCache)
    assert _qwen36_text_arrays_cache_type() is cache_type
    assert state.tolist() == [
        source[0, 3:5].tolist(),
        source[1, 2:4].tolist(),
    ]
    assert cache[0] is state

    extracted = cache.extract(1)
    assert type(extracted) is cache_type
    assert hasattr(extracted, "update_window")
    assert extracted[0].tolist() == [state[1].tolist()]


def test_empty_native_text_arrays_cache_survives_vlm_singleton_extraction():
    from mlx_vlm.models.cache import ArraysCache as VLMCompatArraysCache
    from mlx_vlm.models.qwen3_5.language import _extract_row_cache

    cache = _qwen36_text_arrays_cache_type()(size=2, left_padding=[0])

    extracted = _extract_row_cache(cache, 0)

    assert isinstance(extracted, VLMCompatArraysCache)
    assert extracted.cache == [None, None]
    assert extracted.make_mask(1) is None


def test_native_text_arrays_cache_rejects_invalid_window_width():
    cache = _qwen36_text_arrays_cache_type()(size=2)

    with pytest.raises(ValueError, match="Invalid causal cache window width"):
        cache.update_window(0, mx.zeros((1, 2, 3)), 3)


def test_native_text_wrapper_survives_real_linear_cache_call_contract():
    class _WindowUpdatingLanguageModel(_LanguageModel):
        def __call__(self, value, *, cache):
            cache[0].update_window(0, value, 2, lengths=cache[0].lengths)
            return SimpleNamespace(logits=value)

    wrapper = Qwen36NativeCacheTextWrapper(_WindowUpdatingLanguageModel())
    caches = wrapper.make_cache()
    value = mx.arange(6).reshape(1, 3, 2)

    assert wrapper(value, cache=caches).tolist() == value.tolist()
    assert caches[0][0].tolist() == value[:, -2:].tolist()


def test_mlx_lm_batch_builder_accepts_bridged_cache_type():
    from mlx_lm.generate import _make_cache

    wrapper = Qwen36NativeCacheTextWrapper(_LanguageModel())

    caches = _make_cache(wrapper, left_padding=[0], max_kv_size=None)

    assert isinstance(caches[0], ArraysCache)
    assert hasattr(caches[0], "update_window")
    assert isinstance(caches[1], BatchKVCache)


def test_wrapper_isolates_lane_local_mrope_state():
    class _StatefulLanguageModel(_LanguageModel):
        _position_ids = "mllm-position"
        _rope_deltas = "mllm-delta"

        def __call__(self, value):
            assert self._position_ids is None
            assert self._rope_deltas is None
            self._position_ids = "native-position"
            self._rope_deltas = "native-delta"
            return SimpleNamespace(logits=value)

    model = _StatefulLanguageModel()
    wrapper = Qwen36NativeCacheTextWrapper(model)

    assert wrapper("same-array") == "same-array"
    assert wrapper._native_position_ids == "native-position"
    assert model._position_ids == "mllm-position"
    assert model._rope_deltas == "mllm-delta"


def test_wrapper_restores_mllm_mrope_state_when_forward_fails():
    class _FailingLanguageModel(_LanguageModel):
        _position_ids = "mllm-position"
        _rope_deltas = "mllm-delta"

        def __call__(self, _value):
            self._position_ids = "native-position-before-error"
            self._rope_deltas = "native-delta-before-error"
            raise RuntimeError("forward failed")

    model = _FailingLanguageModel()
    wrapper = Qwen36NativeCacheTextWrapper(model)

    with pytest.raises(RuntimeError, match="forward failed"):
        wrapper("unused")

    assert wrapper._native_position_ids == "native-position-before-error"
    assert model._position_ids == "mllm-position"
    assert model._rope_deltas == "mllm-delta"


def test_wrapper_gives_every_text_forward_its_own_zero_mrope_deltas():
    """From the first forward on, which may continue a restored conversation."""
    import mlx.core as mx

    seen = []

    class _BatchedLanguageModel(_LanguageModel):
        _rope_deltas = "mllm-delta"

        def __call__(self, inputs, cache=None):
            seen.append(self._rope_deltas.tolist())
            return inputs

    model = _BatchedLanguageModel()
    wrapper = Qwen36NativeCacheTextWrapper(model)

    for rows in (1, 3, 4, 2):
        wrapper(mx.zeros((rows, 4), dtype=mx.int32))
        wrapper(inputs=mx.zeros((rows, 1), dtype=mx.int32))

    assert seen == [[[0]] * rows for rows in (1, 1, 3, 3, 4, 4, 2, 2)]
    assert model._rope_deltas == "mllm-delta"


def test_eligibility_is_pinned_to_qualified_qwen36_geometry():
    args = SimpleNamespace(
        model_type="qwen3_5_moe_text",
        hidden_size=2048,
        num_hidden_layers=40,
        num_experts=256,
        num_experts_per_tok=8,
        full_attention_interval=4,
        linear_num_value_heads=32,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    layers = [SimpleNamespace(is_linear=(index + 1) % 4 != 0) for index in range(40)]
    model = SimpleNamespace(args=args, layers=layers)

    assert _supports_qwen36_native_text_cache(model) is True

    args.num_experts = 128
    assert _supports_qwen36_native_text_cache(model) is False
    args.num_experts = 256
    layers[-1].is_linear = True
    assert _supports_qwen36_native_text_cache(model) is False


def test_eligibility_fails_closed_on_malformed_layer_container():
    class _MalformedModel:
        args = SimpleNamespace(
            model_type="qwen3_5_moe_text",
            hidden_size=2048,
            num_hidden_layers=40,
            num_experts=256,
            num_experts_per_tok=8,
            full_attention_interval=4,
            linear_num_value_heads=32,
            linear_num_key_heads=16,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
        )

        @property
        def layers(self):
            raise TypeError("malformed layers")

    assert _supports_qwen36_native_text_cache(_MalformedModel()) is False


def test_start_gate_rejects_spec_decode_and_no_hybrid_override():
    args = SimpleNamespace(
        model_type="qwen3_5_moe_text",
        hidden_size=2048,
        num_hidden_layers=40,
        num_experts=256,
        num_experts_per_tok=8,
        full_attention_interval=4,
        linear_num_value_heads=32,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    model = SimpleNamespace(
        args=args,
        layers=[SimpleNamespace(is_linear=(index + 1) % 4 != 0) for index in range(40)],
    )
    kwargs = {
        "config_model_type": "qwen3_5_moe",
        "arrays_cache_compat": True,
        "spec_decode": "none",
    }

    assert _should_start_qwen36_native_text_cache(model, **kwargs) is True
    assert (
        _should_start_qwen36_native_text_cache(
            model, **{**kwargs, "spec_decode": "mtp"}
        )
        is False
    )
    assert (
        _should_start_qwen36_native_text_cache(model, **kwargs, no_hybrid=True) is False
    )


def test_request_routing_keeps_media_on_mllm_and_text_on_native_engine():
    engine = BatchedEngine.__new__(BatchedEngine)
    engine._is_mllm = True
    engine._mllm_scheduler = object()
    engine._engine = object()

    assert engine._uses_mllm_request_path(None, None) is False
    assert engine._uses_mllm_request_path(["image.png"], None) is True
    assert engine._uses_mllm_request_path(None, ["video.mp4"]) is True

    engine._engine = None
    assert engine._uses_mllm_request_path(None, None) is True


def _dense_routing_engine():
    engine = BatchedEngine("fake/dense")
    engine._loaded = True
    engine._is_mllm = True
    engine._mllm_dense_singleton_fastpath = True
    media_requests = {}
    text_requests = {}
    engine._mllm_scheduler = SimpleNamespace(
        config=SimpleNamespace(max_concurrent_requests=16),
        requests=media_requests,
        request_ids_snapshot=lambda: tuple(media_requests),
    )
    text_scheduler = SimpleNamespace(
        requests=text_requests,
        request_ids_snapshot=lambda: tuple(text_requests),
    )
    engine._engine = SimpleNamespace(engine=SimpleNamespace(scheduler=text_scheduler))
    return engine, media_requests, text_requests


def test_dense_singleton_selection_requires_owned_admission():
    engine, _, _ = _dense_routing_engine()
    assert not engine._select_mllm_request_path(None, None, "unowned")
    token, _ = engine._ensure_generation_admission()
    try:
        assert engine._select_mllm_request_path(None, None, token)
        assert engine._select_mllm_request_path(None, None, token)
        assert engine._admission_tokens == {token}  # selector has no side effects
    finally:
        engine.release_admission_reservation()


def test_dense_concurrent_route_admissions_use_native_before_insertion():
    engine, _, _ = _dense_routing_engine()
    first, _ = engine._ensure_generation_admission()
    assert engine._select_mllm_request_path(None, None, first)
    engine.check_admission()
    second = engine._current_admission_token()
    try:
        assert not engine._select_mllm_request_path(None, None, second)
        assert not engine._select_mllm_request_path(None, None, first)
    finally:
        engine.release_admission_reservation()
        engine.release_admission_reservation()


@pytest.mark.parametrize("lane", ["media", "text"])
def test_dense_handoff_and_deferred_abort_keep_singleton_lane_occupied(lane):
    engine, media, text = _dense_routing_engine()
    requests = media if lane == "media" else text
    first, _ = engine._ensure_generation_admission()
    requests["first"] = object()  # insertion precedes the commit callback
    assert not engine._select_mllm_request_path(None, None, first)
    engine._transfer_admission_to_scheduler(first, clear_context=True)
    assert engine._admission_tokens == set()
    next_token, _ = engine._ensure_generation_admission()
    try:
        # A deferred abort retains scheduler ownership until actual removal.
        assert not engine._select_mllm_request_path(None, None, next_token)
        requests.clear()
        assert engine._select_mllm_request_path(None, None, next_token)
    finally:
        engine.release_admission_reservation()


def test_dense_cancelled_preparation_releases_existing_admission():
    engine, _, _ = _dense_routing_engine()
    token, _ = engine._ensure_generation_admission()
    assert engine._select_mllm_request_path(None, None, token)
    engine.release_admission_reservation()
    replacement, _ = engine._ensure_generation_admission()
    try:
        assert replacement != token
        assert engine._select_mllm_request_path(None, None, replacement)
        engine._mllm_dense_singleton_fastpath = False
        assert not engine._select_mllm_request_path(None, None, replacement)
        assert engine._select_mllm_request_path(["image"], None, replacement)
        assert engine._select_mllm_request_path(None, ["video"], replacement)
    finally:
        engine.release_admission_reservation()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("busy", [False, True])
async def test_dense_entrypoints_pin_lane_and_release_failed_submission(
    streaming, busy, monkeypatch
):
    engine, _, text = _dense_routing_engine()
    if busy:
        text["running"] = object()
    selected = []
    selector = engine._select_mllm_request_path

    def select(*args):
        decision = selector(*args)
        selected.append(decision)
        return decision

    class SubmissionFailedError(Exception):
        pass

    async def media_submit(**_kwargs):
        assert not busy
        raise SubmissionFailedError("media")

    async def text_submit(**_kwargs):
        assert busy
        raise SubmissionFailedError("text")

    monkeypatch.setattr(engine, "_select_mllm_request_path", select)
    engine._mllm_scheduler.generate = media_submit
    engine._mllm_scheduler.add_request_async = media_submit
    engine._engine.generate = text_submit
    engine._engine.add_request = text_submit
    with pytest.raises(SubmissionFailedError, match="text" if busy else "media"):
        if streaming:
            await anext(engine.stream_generate("prompt"))
        else:
            await engine.generate("prompt")
    assert selected == [not busy]
    assert engine._admission_tokens == set()
    assert engine._admission_reservations == 0


@pytest.mark.asyncio
async def test_native_text_engine_reuses_model_and_executor(monkeypatch):
    import rapid_mlx.engine_core as engine_core

    starts = []

    class _Scheduler:
        def preflight_metal_admission(self):
            return None

    class _InnerEngine:
        def __init__(self):
            self.scheduler = _Scheduler()

        async def start(self, *, executor):
            starts.append(executor)

        def close(self):
            return None

    class _AsyncEngine:
        def __init__(self, model, tokenizer, config, *, executor):
            self.model = model
            self.tokenizer = tokenizer
            self.config = config
            self.executor = executor
            self.engine = _InnerEngine()

        async def stop(self):
            return None

    monkeypatch.setattr(engine_core, "AsyncEngineCore", _AsyncEngine)

    engine = BatchedEngine.__new__(BatchedEngine)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    language_model = _LanguageModel()
    tokenizer = object()
    engine._model_load_executor = executor
    engine._model_name = "qwen-test"
    engine._profile_name = None
    engine._scheduler_config = None
    engine._stream_interval = 1
    engine._gpu_memory_utilization = None
    engine._tool_logits_processor_factory = None
    engine._force_hybrid = False
    engine._no_hybrid = False
    engine._force_spec_decode = False
    engine._no_spec_decode = False
    engine._is_mllm = True
    engine._processor = SimpleNamespace(tokenizer=tokenizer)
    engine._engine = None
    engine._mllm_native_text_engine = False

    try:
        await engine._start_qwen36_native_text_engine(language_model)
    finally:
        executor.shutdown(wait=True)

    assert engine._mllm_native_text_engine is True
    assert engine._engine.executor is executor
    assert engine._engine.model._model is language_model
    assert engine._engine.config.gpu_memory_utilization == 0.90
    assert starts == [executor]


@pytest.mark.asyncio
async def test_native_text_engine_failure_keeps_mllm_authoritative(monkeypatch):
    import rapid_mlx.engine_core as engine_core

    cleanup = []

    class _Scheduler:
        def preflight_metal_admission(self):
            raise RuntimeError("candidate rejected")

    class _InnerEngine:
        def __init__(self):
            self.scheduler = _Scheduler()

        async def start(self, *, executor):
            raise AssertionError("preflight must fail before start")

        def close(self):
            cleanup.append("close")
            raise RuntimeError("best-effort close failed")

    class _AsyncEngine:
        def __init__(self, model, tokenizer, config, *, executor):
            self.engine = _InnerEngine()

        async def stop(self):
            cleanup.append("stop")
            raise RuntimeError("best-effort stop failed")

    monkeypatch.setattr(engine_core, "AsyncEngineCore", _AsyncEngine)

    engine = BatchedEngine.__new__(BatchedEngine)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    engine._model_load_executor = executor
    engine._model_name = "qwen-test"
    engine._profile_name = None
    engine._scheduler_config = None
    engine._stream_interval = 1
    engine._gpu_memory_utilization = None
    engine._tool_logits_processor_factory = None
    engine._force_hybrid = False
    engine._no_hybrid = False
    engine._force_spec_decode = False
    engine._no_spec_decode = False
    engine._is_mllm = True
    engine._processor = SimpleNamespace(tokenizer=object())
    engine._engine = None
    engine._mllm_native_text_engine = False

    try:
        await engine._start_qwen36_native_text_engine(_LanguageModel())
    finally:
        executor.shutdown(wait=True)

    assert cleanup == ["stop", "close"]
    assert engine._engine is None
    assert engine._mllm_native_text_engine is False


@pytest.mark.asyncio
@pytest.mark.parametrize("backbone", ["moe", "dense27b", "unqualified_dense"])
@pytest.mark.parametrize(
    "spec_decode,force_spec", [("none", False), ("mtp", False), ("none", True)]
)
async def test_mllm_start_activates_native_text_lane_only_after_qualification(
    monkeypatch,
    backbone,
    spec_decode,
    force_spec,
):
    from rapid_mlx import mllm_scheduler as mllm_scheduler_module
    from rapid_mlx.engine import batched as batched_module
    from rapid_mlx.models import mllm as mllm_module
    from rapid_mlx.utils import chat_template_registry

    args = SimpleNamespace(
        model_type="qwen3_5_moe_text",
        hidden_size=2048,
        num_hidden_layers=40,
        num_experts=256,
        num_experts_per_tok=8,
        full_attention_interval=4,
        linear_num_value_heads=32,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    language_model = SimpleNamespace(
        args=args,
        layers=[SimpleNamespace(is_linear=(index + 1) % 4 != 0) for index in range(40)],
    )

    config_model_type = "qwen3_5_moe"
    if backbone != "moe":
        language_model = _dense_27b_model()
        config_model_type = "qwen3_5"
        if backbone == "unqualified_dense":
            language_model.args.hidden_size = 4096

    loader_modes = []

    class _FakeMultimodalLM:
        def __init__(self, model_name, trust_remote_code=True):
            self.model = SimpleNamespace(language_model=language_model)
            self.processor = SimpleNamespace(tokenizer=SimpleNamespace())
            self.config = {"model_type": config_model_type}

        def load(self):
            loader_modes.append(self.spec_decode)
            return None

    class _FakeMLLMScheduler:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.cooperative_prefill = False

        async def start(self):
            return None

    monkeypatch.setattr(mllm_module, "MLXMultimodalLM", _FakeMultimodalLM)
    monkeypatch.setattr(mllm_scheduler_module, "MLLMScheduler", _FakeMLLMScheduler)
    monkeypatch.setattr(
        batched_module, "_probe_mllm_cache_type", lambda _model: "ArraysCache"
    )
    monkeypatch.setattr(
        chat_template_registry, "resolve_chat_template", lambda *_args: None
    )

    engine = BatchedEngine(
        "fake/qwen36",
        force_mllm=True,
        force_spec_decode=force_spec,
        scheduler_config=SimpleNamespace(spec_decode=spec_decode),
    )
    activated = []

    async def _activate(model):
        activated.append(model)
        engine._mllm_native_text_engine = True

    monkeypatch.setattr(engine, "_start_qwen36_native_text_engine", _activate)
    try:
        await engine._start_mllm()
    finally:
        assert engine._model_load_executor is not None
        engine._model_load_executor.shutdown(wait=True)
        engine._model_load_executor = None

    assert loader_modes == ["auto" if force_spec else spec_decode]
    qualified = backbone != "unqualified_dense" and spec_decode == "none"
    assert activated == ([language_model] if qualified else [])
    assert isinstance(engine._mllm_scheduler, _FakeMLLMScheduler)
    assert engine._mllm_dense_singleton_fastpath is (
        qualified and backbone == "dense27b"
    )
    assert engine._mllm_scheduler.cooperative_prefill is qualified


@pytest.mark.asyncio
async def test_dual_lane_abort_checks_both_schedulers():
    class _MLLM:
        def __init__(self):
            self.calls = []

        def abort_request(self, request_id, *, error_kind=None):
            self.calls.append((request_id, error_kind))
            return False

    class _Text:
        def __init__(self):
            self.calls = []

        async def abort_request(self, request_id, *, error_kind=None):
            self.calls.append((request_id, error_kind))
            return True

    engine = BatchedEngine.__new__(BatchedEngine)
    engine._mllm_scheduler = _MLLM()
    engine._engine = _Text()
    engine._mllm_native_text_engine = True

    assert await engine.abort_request("text-1", error_kind="lifecycle") is True
    assert engine._mllm_scheduler.calls == [("text-1", "lifecycle")]
    assert engine._engine.calls == [("text-1", "lifecycle")]


def test_dual_lane_stats_sum_common_request_counters():
    class _MLLM:
        _step_count = 3

        def get_stats(self):
            return {"num_running": 1, "total_completion_tokens": 7}

    class _Text:
        def get_stats(self):
            return {
                "num_running": 2,
                "total_completion_tokens": 11,
                "steps_executed": 5,
            }

    engine = BatchedEngine.__new__(BatchedEngine)
    engine._model_name = "qwen-test"
    engine._is_mllm = True
    engine._loaded = True
    engine._stream_interval = 1
    engine._start_time = None
    engine._mllm_scheduler = _MLLM()
    engine._engine = _Text()

    stats = engine.get_stats()

    assert stats["num_running"] == 3
    assert stats["total_completion_tokens"] == 18
    assert stats["steps_executed"] == 8
    assert stats["text_scheduler"]["num_running"] == 2


def test_dual_lane_lifecycle_request_ids_are_unioned():
    class _Scheduler:
        def __init__(self, request_ids):
            self._request_ids = request_ids

        def request_ids_snapshot(self):
            return self._request_ids

    mllm = _Scheduler({"media-1", "shared-id"})
    text = _Scheduler({"text-1", "shared-id"})
    engine = BatchedEngine.__new__(BatchedEngine)
    engine._mllm_scheduler = mllm
    engine._engine = SimpleNamespace(engine=SimpleNamespace(scheduler=text))

    assert engine._lifecycle_schedulers() == (mllm, text)
    assert engine._lifecycle_scheduler() is mllm
    assert engine._lifecycle_request_ids() == {"media-1", "text-1", "shared-id"}


@pytest.mark.asyncio
async def test_dual_lane_stop_drains_both_before_shared_executor_shutdown():
    events = []

    class _TextInner:
        def close(self):
            events.append("text-close")

    class _Text:
        engine = _TextInner()

        async def stop(self):
            events.append("text-stop")

    class _MLLM:
        async def stop(self):
            events.append("mllm-stop")

    class _Executor:
        def shutdown(self, *, wait):
            events.append(("executor-stop", wait))

    engine = BatchedEngine.__new__(BatchedEngine)
    engine._abort_all_guided_requests = lambda: events.append("guided-stop")
    engine._engine = _Text()
    engine._mllm_scheduler = _MLLM()
    engine._is_mllm = True
    engine._model_load_executor = _Executor()
    engine._model = object()
    engine._tokenizer = object()
    engine._processor = object()
    engine._mllm_instance = object()
    engine._loaded = True
    engine._engine_started = True
    engine._mllm_native_text_engine = True
    engine._start_time = 1.0

    await engine.stop()

    assert events == [
        "guided-stop",
        "text-stop",
        "text-close",
        "mllm-stop",
        ("executor-stop", False),
    ]
    assert engine._model_load_executor is None
    assert engine._mllm_native_text_engine is False


@pytest.mark.parametrize("vision_has_chats", [True, False])
@pytest.mark.parametrize("text_has_chats", [True, False])
def test_both_lanes_keep_their_chats_across_a_restart(text_has_chats, vision_has_chats):
    calls = []
    deadline = object()

    class _Text:
        def save_cache_to_disk(self, cache_dir, should_abort=None):
            calls.append(("save text", cache_dir, should_abort))
            return text_has_chats

        def load_cache_from_disk(self, cache_dir, replace, protected_import):
            calls.append(("load text", cache_dir, replace, protected_import))
            return 2 * text_has_chats

    class _Vision:
        def save_prefix_cache_to_disk(self, cache_dir, should_abort):
            calls.append(("save vision", cache_dir, should_abort))
            return vision_has_chats

        def load_prefix_cache_from_disk(self, cache_dir):
            calls.append(("load vision", cache_dir))
            return 3 * vision_has_chats

    engine = BatchedEngine.__new__(BatchedEngine)
    engine._is_mllm = True
    engine._loaded = True
    engine._engine = _Text()
    engine._mllm_scheduler = _Vision()

    saved = engine.save_cache_to_disk("cache", should_abort=deadline)
    loaded = engine.load_cache_from_disk("cache", protected_import=False)

    assert saved is (text_has_chats or vision_has_chats)
    assert loaded == 2 * text_has_chats + 3 * vision_has_chats
    assert calls == [
        ("save text", "cache.mllm-text", deadline),
        ("save vision", "cache.mllm-exact", deadline),
        ("load text", "cache.mllm-text", False, False),
        ("load vision", "cache.mllm-exact"),
    ]


def test_text_only_engine_keeps_its_snapshot_folder():
    engine = BatchedEngine.__new__(BatchedEngine)
    engine._is_mllm = False
    assert engine._text_snapshot_dir("cache") == "cache"


def test_saved_native_cache_is_restored_as_its_own_class(tmp_path):
    import mlx.core as mx

    from rapid_mlx.memory_cache import (
        _load_prompt_cache_compat,
        _save_prompt_cache_compat,
    )

    cache_type = _qwen36_text_arrays_cache_type()
    cache = cache_type(size=2)
    cache.cache = [mx.ones((1, 3, 4)), mx.full((1, 2, 2), 2.0)]
    path = str(tmp_path / "entry.safetensors")
    _save_prompt_cache_compat(path, [cache], {"num_tokens": "3"})

    (restored,) = _load_prompt_cache_compat(path)

    # The vision language module calls ``update_window`` on it right away.
    assert type(restored) is cache_type
    assert restored.lengths is None and restored.left_padding is None
    for before, after in zip(cache.cache, restored.cache):
        assert mx.array_equal(before, after)
    restored.update_window(0, mx.zeros((1, 5, 4)), 3)
    assert restored[0].shape == (1, 3, 4)


def test_dual_lane_cache_export_stays_unsupported():
    engine = BatchedEngine.__new__(BatchedEngine)
    engine._is_mllm = True
    engine._loaded = True
    engine._engine = object()

    from rapid_mlx.cache.protocol import CachePersistenceUnsupportedError

    with pytest.raises(
        CachePersistenceUnsupportedError, match="export not supported for vision models"
    ):
        engine.save_cache_with_outcome("unused")
    with pytest.raises(
        CachePersistenceUnsupportedError, match="import not supported for vision models"
    ):
        engine.load_cache_with_result("unused")


def test_dual_lane_cache_stats_preserve_mllm_shape_and_expose_text_lane():
    engine = BatchedEngine.__new__(BatchedEngine)
    engine._mllm_scheduler = SimpleNamespace(
        get_cache_stats=lambda: {"hits": 2, "entries": 1}
    )
    engine._engine = SimpleNamespace(get_cache_stats=lambda: {"hits": 5, "entries": 3})

    assert engine.get_cache_stats() == {
        "hits": 2,
        "entries": 1,
        "text_scheduler": {"hits": 5, "entries": 3},
    }


_DENSE_27B_GEOMETRY = {
    "model_type": "qwen3_5_text",
    "hidden_size": 5120,
    "intermediate_size": 17408,
    "num_hidden_layers": 64,
    "num_attention_heads": 24,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "full_attention_interval": 4,
    "linear_conv_kernel_dim": 4,
    "linear_num_value_heads": 48,
    "linear_num_key_heads": 16,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
}

_DENSE_9B_GEOMETRY = {
    **_DENSE_27B_GEOMETRY,
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "num_hidden_layers": 32,
    "num_attention_heads": 16,
    "linear_num_value_heads": 32,
}

_DENSE_4B_GEOMETRY = {
    **_DENSE_9B_GEOMETRY,
    "hidden_size": 2560,
    "intermediate_size": 9216,
}


def _dense_27b_model():
    return SimpleNamespace(
        args=SimpleNamespace(**_DENSE_27B_GEOMETRY),
        layers=[SimpleNamespace(is_linear=(i + 1) % 4 != 0) for i in range(64)],
    )


def _dense_9b_model():
    return SimpleNamespace(
        args=SimpleNamespace(**_DENSE_9B_GEOMETRY),
        layers=[SimpleNamespace(is_linear=(i + 1) % 4 != 0) for i in range(32)],
    )


def _dense_4b_model():
    return SimpleNamespace(
        args=SimpleNamespace(**_DENSE_4B_GEOMETRY),
        layers=[SimpleNamespace(is_linear=(i + 1) % 4 != 0) for i in range(32)],
    )


def test_dense_4b_uses_shared_weight_text_scheduler():
    model = _dense_4b_model()
    assert _supports_qwen38_dense_native_text_cache(model)
    assert _should_start_qwen36_native_text_cache(
        model, config_model_type="qwen3_5", arrays_cache_compat=True, spec_decode="none"
    )
    wrapper = Qwen36NativeCacheTextWrapper(model)
    assert wrapper.layers is model.layers
    caches = wrapper.make_cache()
    assert len(caches) == 32
    assert all(
        isinstance(c, ArraysCache if i % 4 != 3 else KVCache)
        for i, c in enumerate(caches)
    )


def test_dense_9b_uses_shared_weight_text_scheduler():
    model = _dense_9b_model()
    assert _supports_qwen38_dense_native_text_cache(model)
    assert _should_start_qwen36_native_text_cache(
        model, config_model_type="qwen3_5", arrays_cache_compat=True, spec_decode="none"
    )
    wrapper = Qwen36NativeCacheTextWrapper(model)
    assert wrapper.layers is model.layers
    caches = wrapper.make_cache()
    assert len(caches) == 32
    assert all(
        isinstance(c, ArraysCache if i % 4 != 3 else KVCache)
        for i, c in enumerate(caches)
    )


@pytest.mark.parametrize("index", [0, 3], ids=["linear", "attention"])
@pytest.mark.parametrize("value", ["false", "true", 1, 0, None, [], {}])
def test_dense_qualification_rejects_non_boolean_layer_flags(index, value):
    model = _dense_27b_model()
    model.layers[index].is_linear = value
    assert not _supports_qwen38_dense_native_text_cache(model)


def test_dense_27b_uses_shared_weight_text_scheduler():
    model = _dense_27b_model()
    assert _supports_qwen38_dense_native_text_cache(model)
    assert _should_start_qwen36_native_text_cache(
        model, config_model_type="qwen3_5", arrays_cache_compat=True, spec_decode="none"
    )
    wrapper = Qwen36NativeCacheTextWrapper(model)
    assert wrapper.layers is model.layers
    caches = wrapper.make_cache()
    assert len(caches) == 64
    assert all(
        isinstance(c, ArraysCache if i % 4 != 3 else KVCache)
        for i, c in enumerate(caches)
    )


@pytest.mark.parametrize("field", list(_DENSE_27B_GEOMETRY))
def test_dense_qualification_rejects_unqualified_geometry(field):
    model = _dense_27b_model()
    delattr(model.args, field)
    assert not _supports_qwen38_dense_native_text_cache(model)
    setattr(model.args, field, "unknown" if field == "model_type" else -1)
    assert not _supports_qwen38_dense_native_text_cache(model)


@pytest.mark.parametrize("change", ["missing_layer", "wrong_kind", "malformed_layers"])
def test_dense_qualification_rejects_unqualified_layers(change):
    model = _dense_27b_model()
    if change == "missing_layer":
        model.layers.pop()
    elif change == "wrong_kind":
        model.layers[0].is_linear = False
    else:
        model.layers = None
    assert not _supports_qwen38_dense_native_text_cache(model)


@pytest.mark.parametrize(
    "overrides",
    [
        {"config_model_type": "qwen3_5_moe"},
        {"config_model_type": None},
        {"arrays_cache_compat": False},
        {"spec_decode": "mtp"},
        {"spec_decode": "dflash"},
        {"no_hybrid": True},
    ],
)
def test_dense_start_gate_respects_architecture_and_operator_overrides(overrides):
    kwargs = dict(
        config_model_type="qwen3_5", arrays_cache_compat=True, spec_decode="none"
    )
    kwargs.update(overrides)
    assert not _should_start_qwen36_native_text_cache(_dense_27b_model(), **kwargs)
