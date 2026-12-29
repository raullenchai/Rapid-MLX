# SPDX-License-Identifier: Apache-2.0
"""Contracts for text requests that share a vision model's loaded weights."""

from __future__ import annotations

import concurrent.futures
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx")
pytestmark = [
    pytest.mark.requires_mlx,
    pytest.mark.usefixtures("preserve_mlx_generation_streams"),
]

import mlx.core as mx
from mlx_lm.models.cache import (
    ArraysCache,
    BatchKVCache,
    CacheList,
    KVCache,
    RotatingKVCache,
)

from rapid_mlx.engine import batched
from rapid_mlx.engine.batched import (
    BatchedEngine,
    SharedTextModel,
    _can_share_with_text_scheduler,
    _qwen36_text_arrays_cache_type,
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


@pytest.fixture(autouse=True)
def _stand_ins_count_as_checked(monkeypatch):
    """The stand-in models below belong to no family; real ones keep the rule."""
    check = batched._rows_are_independent
    monkeypatch.setattr(
        batched,
        "_rows_are_independent",
        lambda model: type(model).__module__ in {"types", __name__} or check(model),
    )


class _LanguageModel:
    def __init__(self):
        self.layers = [
            SimpleNamespace(is_linear=True),
            SimpleNamespace(is_linear=False),
        ]

    def make_cache(self):
        from mlx_vlm.models import cache as vlm

        return [vlm.ArraysCache(size=2), vlm.KVCache()]

    def __call__(self, value):
        return SimpleNamespace(logits=value)


def test_wrapper_changes_only_cache_construction():
    model = _LanguageModel()
    wrapper = SharedTextModel(model)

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

    wrapper = SharedTextModel(_WindowUpdatingLanguageModel())
    caches = wrapper.make_cache()
    value = mx.arange(6).reshape(1, 3, 2)

    assert wrapper(value, cache=caches).tolist() == value.tolist()
    assert caches[0][0].tolist() == value[:, -2:].tolist()


def test_mlx_lm_batch_builder_accepts_bridged_cache_type():
    from mlx_lm.generate import _make_cache

    wrapper = SharedTextModel(_LanguageModel())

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
    wrapper = SharedTextModel(model)

    # The second call is another prompt: it must not see the first one's.
    assert wrapper("same-array") == "same-array"
    assert wrapper("same-array") == "same-array"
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
    wrapper = SharedTextModel(model)

    with pytest.raises(RuntimeError, match="forward failed"):
        wrapper("unused")

    assert model._position_ids == "mllm-position"
    assert model._rope_deltas == "mllm-delta"


def test_text_forward_never_sees_other_media_state():
    """Some models keep a mask or an axis delta next to the positions."""
    import mlx.core as mx
    import mlx.nn as nn

    seen = []

    class _PerceptionLanguageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self._full_attn_mask = None
            self._rope_delta = None
            self._frequencies = mx.ones((2,))

        def __call__(self, inputs, cache=None):
            seen.append((self._full_attn_mask, self._rope_delta, self._late))
            assert self._frequencies.shape == (2,)
            self._rope_delta = 7
            return inputs

    model = _PerceptionLanguageModel()
    wrapper = SharedTextModel(model)
    # A media request arrives, and a late patch adds a value of its own.
    mask, frequencies = mx.zeros((4, 4)), model._frequencies
    model._full_attn_mask, model._rope_delta, model._late = mask, 3, "kept"

    for _ in range(2):
        wrapper(mx.zeros((1, 4), dtype=mx.int32))

    assert seen == [(None, None, "kept")] * 2
    assert model._full_attn_mask is mask
    assert model._rope_delta == 3
    assert model._frequencies is frequencies


def test_language_module_tied_to_its_vision_model_is_not_shared():
    model = _LanguageModel()
    assert _can_share_with_text_scheduler(model)
    model._parent_model_ref = SimpleNamespace()
    assert not _can_share_with_text_scheduler(model)


def _of_family(family, **attributes):
    model = _LanguageModel()
    model.__class__ = type(
        "LanguageModel",
        (_LanguageModel,),
        {"__module__": f"mlx_vlm.models.{family}.language", **attributes},
    )
    return model


@pytest.mark.parametrize(
    ("family", "model_type", "shared"),
    [
        ("gemma4", "gemma4_text", True),
        ("qwen3_5_moe", "qwen3_5_moe_text", True),
        ("mistral3", "mistral", True),
        # One position for every row of a batch.
        ("mistral3", "ministral3", False),
        ("mistral3", "mistral4", False),
        ("jina_vlm", "jina_vlm", False),
        ("mllama", "mllama", False),
        ("hunyuan_vl", "hunyuan_vl", False),
        # Reads its prompt without a mask, so padding would count as text.
        ("paligemma", "gemma", False),
        # Not checked yet.
        ("a_new_family", "a_new_family", False),
    ],
)
def test_only_families_with_independent_rows_are_shared(family, model_type, shared):
    model = _of_family(family, model_type=model_type)
    assert _can_share_with_text_scheduler(model) is shared

    # A patch that puts its own subclass in front changes nothing.
    model.__class__ = type(
        "Patched", (type(model),), {"__module__": "rapid_mlx.patches.some_patch"}
    )
    assert _can_share_with_text_scheduler(model) is shared


def test_long_rope_is_not_shared():
    from mlx_vlm.models.rope_utils import initialize_rope

    def rope(scaling):
        return initialize_rope(
            4,
            base=10000.0,
            traditional=False,
            scaling_config=scaling,
            max_position_embeddings=8192,
        )

    longrope = {
        "type": "longrope",
        "short_factor": [1.0, 1.0],
        "long_factor": [8.0, 8.0],
        "original_max_position_embeddings": 4096,
    }
    for scaling, shared in ((None, True), (longrope, False)):
        parts = [rope(scaling)]
        model = _of_family("molmo_point", modules=lambda self, parts=parts: parts)
        assert _can_share_with_text_scheduler(model) is shared


def test_every_shared_family_exists():
    from importlib.util import find_spec

    places = (
        "mlx_vlm.models.{}",
        "rapid_mlx.models.{}",
        "rapid_mlx.models.mlx_vlm_vendored.models.{}",
    )
    for family in batched._ROWS_ARE_INDEPENDENT:
        assert any(find_spec(place.format(family)) for place in places), family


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
    wrapper = SharedTextModel(model)

    for rows in (1, 3, 4, 2):
        wrapper(mx.zeros((rows, 4), dtype=mx.int32))
        wrapper(inputs=mx.zeros((rows, 1), dtype=mx.int32))

    assert seen == [[[0]] * rows for rows in (1, 1, 3, 3, 4, 4, 2, 2)]
    assert model._rope_deltas == "mllm-delta"


def _vlm_namespaces():
    from mlx_vlm.models import cache as upstream

    from rapid_mlx.models.mlx_vlm_vendored import cache as vendored

    return [upstream, vendored]


@pytest.mark.parametrize("namespace", _vlm_namespaces(), ids=["upstream", "vendored"])
def test_every_common_cache_layout_gets_its_text_scheduler_container(namespace):
    caches = [
        namespace.KVCache(),
        namespace.RotatingKVCache(max_size=512, keep=0),
        namespace.ArraysCache(size=3),
    ]
    model = SimpleNamespace(make_cache=lambda: caches)

    assert _can_share_with_text_scheduler(model) is True
    plain, sliding, arrays = SharedTextModel(model).make_cache()

    assert type(plain) is KVCache
    assert type(sliding) is RotatingKVCache
    assert (sliding.max_size, sliding.keep) == (512, 0)
    assert type(arrays) is _qwen36_text_arrays_cache_type()
    assert arrays.cache == [None, None, None]


def test_a_model_that_builds_no_cache_of_its_own_uses_plain_ones():
    model = SimpleNamespace(layers=[object(), object()])

    assert _can_share_with_text_scheduler(model) is True
    assert [type(c) for c in SharedTextModel(model).make_cache()] == [KVCache] * 2


def test_an_unknown_layout_keeps_text_on_the_vision_scheduler():
    class _OwnState(KVCache):
        """A subclass may keep state the plain container would lose."""

    def fails():
        raise ValueError("no cache")

    for make_cache in (
        lambda: [KVCache(), _OwnState()],
        lambda: [CacheList(KVCache(), KVCache())],
        # The text scheduler cannot batch a window with pinned tokens.
        lambda: [RotatingKVCache(max_size=512, keep=4)],
        lambda: [],
        fails,
    ):
        model = SimpleNamespace(make_cache=make_cache)
        assert _can_share_with_text_scheduler(model) is False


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


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_a_lone_text_request_uses_the_text_scheduler(streaming):
    """Two schedulers would stall the first session while the next one reads."""

    class SubmissionFailedError(Exception):
        pass

    async def submit(**_kwargs):
        raise SubmissionFailedError

    engine = BatchedEngine("fake/dense")
    engine._loaded = True
    engine._is_mllm = True
    engine._mllm_scheduler = SimpleNamespace(
        config=SimpleNamespace(max_concurrent_requests=16),
        request_ids_snapshot=tuple,
    )
    text = SimpleNamespace(requests={}, request_ids_snapshot=tuple)
    engine._engine = SimpleNamespace(
        engine=SimpleNamespace(scheduler=text), generate=submit, add_request=submit
    )
    with pytest.raises(SubmissionFailedError):
        if streaming:
            await anext(engine.stream_generate("prompt"))
        else:
            await engine.generate("prompt")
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
        await engine._start_shared_text_engine(language_model)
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
        await engine._start_shared_text_engine(_LanguageModel())
    finally:
        executor.shutdown(wait=True)

    assert cleanup == ["stop", "close"]
    assert engine._engine is None
    assert engine._mllm_native_text_engine is False


@pytest.mark.asyncio
@pytest.mark.parametrize("layout", ["hybrid", "sliding", "unknown"])
@pytest.mark.parametrize("no_hybrid", [False, True])
@pytest.mark.parametrize(
    "spec_decode,force_spec", [("none", False), ("mtp", False), ("none", True)]
)
async def test_mllm_start_shares_text_whenever_the_cache_layout_allows(
    monkeypatch,
    layout,
    no_hybrid,
    spec_decode,
    force_spec,
):
    from mlx_vlm.models import cache as vlm

    from rapid_mlx import mllm_scheduler as mllm_scheduler_module
    from rapid_mlx.engine import batched as batched_module
    from rapid_mlx.models import mllm as mllm_module
    from rapid_mlx.utils import chat_template_registry

    caches = {
        "hybrid": lambda: [vlm.ArraysCache(size=2), vlm.KVCache()],
        "sliding": lambda: [vlm.RotatingKVCache(max_size=8), vlm.KVCache()],
        "unknown": lambda: [vlm.CacheList(vlm.KVCache())],
    }
    language_model = SimpleNamespace(make_cache=caches[layout])

    loader_modes = []

    class _FakeMultimodalLM:
        def __init__(self, model_name, trust_remote_code=True):
            self.model = SimpleNamespace(language_model=language_model)
            self.processor = SimpleNamespace(tokenizer=SimpleNamespace())
            self.config = {}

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
        batched_module,
        "_probe_mllm_cache_type",
        lambda _model: "ArraysCache" if layout == "hybrid" else None,
    )
    monkeypatch.setattr(
        chat_template_registry, "resolve_chat_template", lambda *_args: None
    )

    engine = BatchedEngine(
        "fake/qwen36",
        force_mllm=True,
        force_spec_decode=force_spec,
        no_hybrid=no_hybrid,
        scheduler_config=SimpleNamespace(spec_decode=spec_decode),
    )
    activated = []

    async def _activate(model):
        activated.append(model)
        engine._mllm_native_text_engine = True

    monkeypatch.setattr(engine, "_start_shared_text_engine", _activate)
    try:
        await engine._start_mllm()
    finally:
        assert engine._model_load_executor is not None
        engine._model_load_executor.shutdown(wait=True)
        engine._model_load_executor = None

    assert loader_modes == ["auto" if force_spec else spec_decode]
    shared = layout != "unknown" and spec_decode == "none" and not no_hybrid
    assert activated == ([language_model] if shared else [])
    assert isinstance(engine._mllm_scheduler, _FakeMLLMScheduler)
    assert engine._mllm_scheduler.cooperative_prefill is shared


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


def test_text_caches_convert_without_the_vision_library(monkeypatch):
    from mlx_lm.models import cache as text

    from rapid_mlx.engine.batched import _text_scheduler_cache

    monkeypatch.setitem(sys.modules, "mlx_vlm.models", None)
    assert type(_text_scheduler_cache(text.KVCache())) is text.KVCache
    assert _text_scheduler_cache(object()) is None
