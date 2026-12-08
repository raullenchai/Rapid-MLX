"""Exercise startup ownership seams using inert MLX imports, never Metal."""

from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from rapid_mlx.telemetry.model_events import serve_failure_subtype


@pytest.mark.asyncio
@pytest.mark.parametrize("spec_decode,mode", [("none", "plain"), ("mtp", "mtp")])
async def test_multimodal_startup_logs_resolved_lattice(
    monkeypatch, caplog, spec_decode, mode
):
    import logging
    import sys

    import mlx

    from rapid_mlx import engine_core, lattice, mllm_scheduler
    from rapid_mlx.engine import batched
    from rapid_mlx.models import mllm
    from rapid_mlx.scheduler import SchedulerConfig

    class FakeMLLM:
        model = SimpleNamespace()
        processor = SimpleNamespace(chat_template="test")
        config = {"model_type": "other", "_name_or_path": "/private/model"}

        def __init__(self, *args, **kwargs):
            pass

        def load(self):
            pass

    scheduler = SimpleNamespace(start=AsyncMock())
    monkeypatch.setattr(engine_core, "_init_mlx_step_thread", lambda: None)
    monkeypatch.setattr(mllm, "MLXMultimodalLM", FakeMLLM)
    monkeypatch.setattr(batched, "_probe_mllm_cache_type", lambda model: None)
    monkeypatch.setattr(
        batched, "_clone_mllm_worker_processor", lambda processor: processor
    )
    monkeypatch.setattr(mllm_scheduler, "MLLMScheduler", lambda **kwargs: scheduler)
    mx = ModuleType("mlx.core")
    mx.device_info = lambda: {"device_name": "unknown"}
    mx.eval = lambda *args: None
    mx.random = SimpleNamespace(state=[])
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setattr(mlx, "core", mx)
    engine = batched.BatchedEngine(
        "private",
        force_mllm=True,
        scheduler_config=SchedulerConfig(spec_decode=spec_decode),
    )
    try:
        with caplog.at_level(logging.DEBUG, logger=batched.__name__):
            await engine._start_mllm()
        scheduler.start.assert_awaited_once()
        assert engine._lattice_context.mode == mode
        records = [r for r in caplog.records if r.msg == "Resolved lattice: %s"]
        assert len(records) == 1
        assert records[0].args == lattice.dump(engine._lattice_context)
        assert "/private/model" not in records[0].getMessage()
    finally:
        if engine._model_load_executor is not None:
            engine._model_load_executor.shutdown(wait=True)


def test_text_scheduler_setup_boundary(monkeypatch):
    from rapid_mlx import engine_core

    error = Exception("private cache")

    def fail(**kwargs):
        raise error

    monkeypatch.setattr(engine_core, "Scheduler", fail)
    monkeypatch.setattr(
        engine_core,
        "get_registry",
        lambda: SimpleNamespace(acquire=lambda **kwargs: None),
    )
    with pytest.raises(Exception) as caught:
        engine_core.EngineCore(SimpleNamespace(), SimpleNamespace())
    assert caught.value is error
    assert serve_failure_subtype(error) == "cache_setup"


@pytest.mark.asyncio
@pytest.mark.parametrize("seam", ["probe", "scheduler"])
async def test_multimodal_cache_setup_boundary(monkeypatch, seam):
    from rapid_mlx import engine_core, mllm_scheduler
    from rapid_mlx.engine import batched
    from rapid_mlx.models import mllm
    from rapid_mlx.scheduler import SchedulerConfig

    error = Exception("private cache")

    def fail(*args, **kwargs):
        raise error

    class FakeMLLM:
        model = SimpleNamespace()
        processor = SimpleNamespace(chat_template="test")
        config = {}

        def __init__(self, *args, **kwargs):
            pass

        def load(self):
            pass

    monkeypatch.setattr(engine_core, "_init_mlx_step_thread", lambda: None)
    monkeypatch.setattr(mllm, "MLXMultimodalLM", FakeMLLM)
    monkeypatch.setattr(
        batched,
        "_probe_mllm_cache_type",
        fail if seam == "probe" else lambda model: None,
    )
    monkeypatch.setattr(
        batched, "_clone_mllm_worker_processor", lambda processor: processor
    )
    monkeypatch.setattr(mllm_scheduler, "MLLMScheduler", fail)
    engine = batched.BatchedEngine(
        "private", force_mllm=True, scheduler_config=SchedulerConfig()
    )
    try:
        with pytest.raises(Exception) as caught:
            await engine._start_mllm()
        assert caught.value is error
        assert serve_failure_subtype(error) == "cache_setup"
    finally:
        if engine._model_load_executor is not None:
            engine._model_load_executor.shutdown(wait=True)


@pytest.mark.parametrize("native", [True, False])
def test_multimodal_config_load_boundary(monkeypatch, native):
    import sys
    from types import ModuleType

    from rapid_mlx.models import media_backend, mllm

    error = Exception("private config")

    def fail(*args, **kwargs):
        raise error

    utils = ModuleType("mlx_lm.utils" if native else "mlx_vlm.utils")
    utils.load_config = fail
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    vlm = ModuleType("mlx_vlm")
    vlm.load = fail
    monkeypatch.setitem(sys.modules, "mlx_vlm", vlm)
    monkeypatch.setattr(
        media_backend,
        "native_media_model_type",
        lambda name: "lfm3_vl" if native else None,
    )
    monkeypatch.setattr(
        media_backend, "resolve_native_checkpoint", lambda name: "private"
    )
    monkeypatch.setattr(mllm, "_resolve_checkpoint", lambda name: "private")
    monkeypatch.setattr(mllm, "_require_mlx_vlm", lambda: None)
    for name, installer in (
        ("glm5_next_runtime", "install_glm5_next_runtime_fix"),
        ("glm5_next_processor", "install_glm5_next_processor_patch"),
        ("glm5_next_forget_gate_quant", "install_glm5_next_forget_gate_quant_fix"),
    ):
        dependency = ModuleType("rapid_mlx.patches." + name)
        setattr(dependency, installer, lambda: None)
        monkeypatch.setitem(sys.modules, dependency.__name__, dependency)
    instance = mllm.MLXMultimodalLM("private", enable_cache=False)
    with pytest.raises(Exception) as caught:
        instance.load()
    assert caught.value is error
    assert serve_failure_subtype(error) == "config_load"


def _engine_core_with_scheduler(monkeypatch, scheduler, config=None, fallback=True):
    from rapid_mlx import engine_core

    monkeypatch.setattr(engine_core, "Scheduler", scheduler)
    monkeypatch.setattr(
        engine_core,
        "get_registry",
        lambda: SimpleNamespace(acquire=lambda **kwargs: None),
    )
    engine_config = engine_core.EngineConfig(
        scheduler_config=config, prefix_cache_fallback=fallback
    )
    return engine_core.EngineCore(SimpleNamespace(), SimpleNamespace(), engine_config)


@pytest.mark.parametrize("fails", [True, False])
def test_text_cache_setup_failure_serves_the_default_cache(monkeypatch, caplog, fails):
    seen = []

    def scheduler(**kwargs):
        seen.append(kwargs["config"].enable_prefix_cache)
        if fails and kwargs["config"].enable_prefix_cache:
            raise RuntimeError("retained cache unavailable")
        return SimpleNamespace(config=kwargs["config"])

    with caplog.at_level("WARNING"):
        core = _engine_core_with_scheduler(monkeypatch, scheduler)
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert seen == ([True, False] if fails else [True])
    assert core.scheduler.config.enable_prefix_cache is not fails
    assert core.startup_fallback == ("cache_setup" if fails else None)
    assert len(warnings) == (1 if fails else 0)
    assert all("default cache" in message for message in warnings)


@pytest.mark.parametrize(
    "case",
    ["explicit_paged", "explicit_kv", "cache_off", "invalid_setting", "other_lane"],
)
def test_text_cache_setup_keeps_failing_closed_without_a_fallback(monkeypatch, case):
    from rapid_mlx.errors import PagedCacheUnsupportedLayoutError
    from rapid_mlx.kv_cache_dtype import KVCacheQuantizationUnsupportedError
    from rapid_mlx.scheduler import SchedulerConfig

    error = {
        "explicit_paged": PagedCacheUnsupportedLayoutError("explicit paged cache"),
        "explicit_kv": KVCacheQuantizationUnsupportedError(
            requested="int8", model_name="model", family_reason="unsupported"
        ),
        "cache_off": RuntimeError("unrelated"),
        "invalid_setting": ValueError("cache_memory_percent out of range"),
        "other_lane": RuntimeError("retained cache unavailable"),
    }[case]
    calls = []

    def scheduler(**kwargs):
        calls.append(kwargs["config"])
        raise error

    config = SchedulerConfig(enable_prefix_cache=case != "cache_off")
    with pytest.raises(type(error)) as caught:
        _engine_core_with_scheduler(
            monkeypatch, scheduler, config, fallback=case != "other_lane"
        )
    assert caught.value is error
    assert len(calls) == 1
    assert serve_failure_subtype(error) == "cache_setup"


def test_text_cache_setup_reports_the_first_error_when_the_retry_fails(monkeypatch):
    errors = [RuntimeError("retained cache unavailable"), RuntimeError("retry")]
    calls = []

    def scheduler(**kwargs):
        calls.append(kwargs["config"].enable_prefix_cache)
        raise errors[len(calls) - 1]

    with pytest.raises(RuntimeError) as caught:
        _engine_core_with_scheduler(monkeypatch, scheduler)
    assert caught.value is errors[0]
    assert calls == [True, False]
