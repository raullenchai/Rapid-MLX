from __future__ import annotations

import importlib.util
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import current_thread
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi import FastAPI

from rapid_mlx import _mlx_cache_limit, _uvicorn
from rapid_mlx.models import deepseek_v41_native as native
from rapid_mlx.models.deepseek_v41_native import (
    artifacts,
    artifacts_1214,
    gguf,
    gguf_load,
)

SERVER_ARGS = dict(
    host="127.0.0.1",
    port=8000,
    served_model_name="model",
    default_max_tokens=64,
    cors_origins=[],
    uvicorn_log_level="warning",
)


@pytest.fixture
def stack(monkeypatch):
    def fake(name, **attrs):
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, child = name.rpartition(".")
        if parent in sys.modules:
            monkeypatch.setattr(sys.modules[parent], child, module, raising=False)
        return module

    def load(name):
        module_name = f"{native.__name__}.{name}"
        spec = importlib.util.spec_from_file_location(
            module_name, Path(native.__file__).with_name(f"{name}.py")
        )
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, module_name, module)
        spec.loader.exec_module(module)
        return module

    fake("mlx")
    mx = fake(
        "mlx.core",
        array=np.asarray,
        gpu="gpu",
        default_device=lambda: "gpu",
        device_info=lambda: {"max_recommended_working_set_size": 200 * 1024**3},
        set_wired_limit=lambda value: None,
    )
    fake("mlx_lm")
    fake("mlx_lm.models")
    fake("mlx_lm.models.switch_layers", SwitchGLU=object)
    fake("mlx_lm.tokenizer_utils", NaiveStreamingDetokenizer=object)
    fake("transformers", PreTrainedTokenizerFast=object)
    fake("rapid_mlx._mlx_compat", install=lambda: None)
    for name, attrs in {
        "draft_kernels": {},
        "affine_route_qmv": {"affine2_route_down_qmv": None},
        "cache": {"BatchModelCache": object},
        "dspark": dict.fromkeys(
            (
                "DSpark",
                "DSparkWeights",
                "draft_attention",
                "quantize_cache",
                "rotate_positions",
            )
        ),
        "kernels": {"custom_kernels_enabled": lambda: True},
        "load": {"load": None, "supports_engram_ssd_offload": None},
        "moe": {"ClampedSwiGLU": object},
        "moe_decode": {"_packed_width": None},
    }.items():
        fake(f"{native.__name__}.{name}", **attrs)
    serving = load("serving")
    load("batch_scheduler")
    server = load("server")
    with ThreadPoolExecutor(max_workers=1) as executor:
        http = fake(
            "rapid_mlx.speculative.dflash.server",
            _dflash_executor=executor,
            BackendExecutionPolicy=lambda lanes, executor: (lanes, executor),
        )
        yield serving, server, http, mx


@pytest.fixture
def cache_limit_request(monkeypatch):
    request = Mock()
    monkeypatch.setattr(_mlx_cache_limit, "request_cache_limit", request)
    return request


@pytest.mark.parametrize(
    "failure",
    [None, "vocabulary", "materializing target", "building app", "binding"],
)
def test_gguf_runtime_lifetime(
    stack, tmp_path, monkeypatch, failure, cache_limit_request
):
    serving, server, http, _ = stack
    inventory = artifacts_1214.FLASH_1214
    paths = artifacts_1214.Flash1214Paths(
        tuple(Path(file.name) for file in inventory.target.files),
        Path("draft.gguf"),
        tmp_path,
        inventory,
        external_tokenizer=failure is None,
    )
    for file in inventory.tokenizer.files:
        (tmp_path / file.name).write_text(file.name)
    (tmp_path / "chat_template.jinja").write_text("unverified template")
    events = []
    metadata = {"tokenizer.ggml.tokens": [" hello"], "tokenizer.ggml.eot_token_id": 1}
    tensors = {"experts": SimpleNamespace(type="IQ2_XXS")}
    tokenizer = SimpleNamespace(
        backend_tokenizer=SimpleNamespace(
            id_to_token=lambda index: " hello",
            get_vocab_size=lambda with_added_tokens: 1 + (failure == "vocabulary"),
        )
    )
    weights = SimpleNamespace(config={"target_layers": [37, 38, 39]})
    model, draft = SimpleNamespace(), object()
    caller = current_thread()

    @contextmanager
    def mapping(shards):
        assert shards == paths.target_shards
        assert current_thread() is not caller
        cache_limit_request.assert_called_once_with(32 * 1024**3)
        events.append("opened")
        try:
            yield metadata, tensors
        finally:
            assert current_thread() is not caller
            events.append("closed")

    def load(meta, mapped, tables, *, draft_config):
        assert (meta, mapped, draft_config) == (metadata, tensors, weights.config)
        grid, signs = tables["IQ2_XXS"]
        assert grid.shape == (256, 8) and signs.shape == (128,)
        if failure == "materializing target":
            raise RuntimeError(failure)
        return model

    def build(**kwargs):
        assert kwargs["model"] is model and kwargs["processor"] is tokenizer
        assert kwargs["tool_call_parser"] == "deepseek_v41"
        assert kwargs["full_tool_choice"] is True
        assert kwargs["default_enable_thinking"] is True
        assert kwargs["render_prompt_fn"].__module__.endswith(".http_1214")
        assert kwargs["reasoning_parser_name"] == "deepseek_v41"
        assert kwargs["runtime"].drafter is draft
        assert kwargs["runtime"].stop_ids == {1}
        assert model.eval_interval == 2
        if failure == "building app":
            raise RuntimeError(failure)
        return object()

    def uvicorn(app, **kwargs):
        assert events == ["opened"]
        if failure == "binding":
            raise RuntimeError(failure)

    def from_pretrained(directory, *, local_files_only):
        assert local_files_only
        if paths.external_tokenizer:
            files = list(Path(directory).iterdir())
            assert {file.name for file in files} == {
                f.name for f in inventory.tokenizer.files
            }
            assert all(file.resolve() == tmp_path / file.name for file in files)
        else:
            assert directory == str(paths.tokenizer_dir)
        return tokenizer

    def draft_weights(path):
        assert path == paths.draft_path
        return weights

    def attach(target, loaded_weights):
        assert target is model and loaded_weights is weights
        return draft

    monkeypatch.setattr(server, "require_flash_1214_memory", lambda: None)
    monkeypatch.setattr(server, "resolve_flash_1214_paths", lambda: paths)
    monkeypatch.setattr(gguf, "open_gguf_shards", mapping)
    monkeypatch.setattr(gguf_load, "load_gguf", load)
    monkeypatch.setattr(serving, "DSparkWeights", draft_weights)
    monkeypatch.setattr(serving, "_attach_draft", attach)
    monkeypatch.setattr(
        serving,
        "PreTrainedTokenizerFast",
        SimpleNamespace(from_pretrained=from_pretrained),
    )
    monkeypatch.setattr(http, "_build_app", build, raising=False)
    monkeypatch.setattr(_uvicorn, "run_uvicorn", uvicorn)
    args = dict(**SERVER_ARGS, model_name=artifacts_1214.FLASH_1214_ALIAS)
    if failure is None:
        server.run_server(**args, flash_1214_paths=paths)
    else:
        error = ValueError if failure == "vocabulary" else RuntimeError
        with pytest.raises(error, match=failure):
            server.run_server(**args)
    assert events == ["opened", "closed"]
    cache_limit_request.assert_called_once_with(32 * 1024**3)


@pytest.mark.parametrize("lanes", [1, 2])
def test_1017_dispatch_and_unknown_product(
    stack, monkeypatch, lanes, cache_limit_request
):
    serving, server, http, _ = stack
    monkeypatch.setattr(http, "_build_app", lambda **kwargs: FastAPI(), raising=False)
    monkeypatch.setattr(_uvicorn, "run_uvicorn", lambda *a, **kw: None)
    monkeypatch.setattr(server, "require_product_memory", lambda product: None)
    monkeypatch.setattr(
        server,
        "take_resolved_product_paths",
        lambda product: (Path("target"), Path("mtp"), False),
    )
    calls = []
    monkeypatch.setattr(serving, "supports_engram_ssd_offload", lambda _: False)
    monkeypatch.setattr(
        serving,
        "load",
        lambda path, **kwargs: calls.append(path) or (SimpleNamespace(), None),
    )
    monkeypatch.setattr(serving, "install_target_qmv", lambda _: 0)
    monkeypatch.setattr(serving, "DSparkWeights", lambda path: calls.append(path))
    monkeypatch.setattr(serving, "_attach_draft", lambda *_: object())
    monkeypatch.setattr(
        serving, "PreTrainedTokenizerFast", SimpleNamespace(from_pretrained=Mock())
    )
    server.run_server(**SERVER_ARGS, model_name=artifacts.FLASH_1017.alias, lanes=lanes)
    with pytest.raises(ValueError, match="unknown V4.1 product artifact"):
        server.run_server(**SERVER_ARGS, model_name="unknown")
    assert calls == ["target", "mtp"]
    cache_limit_request.assert_not_called()


def test_flash_1214_memory_guard_runs_before_resolution(stack, monkeypatch):
    import psutil

    _, server, http, _ = stack
    monkeypatch.setattr(http, "_build_app", None, raising=False)
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(total=191 * 1024**3)
    )
    monkeypatch.setattr(
        server, "resolve_flash_1214_paths", lambda: pytest.fail("resolved")
    )
    with pytest.raises(RuntimeError, match="at least 192 GiB.*191.0 GiB"):
        server.run_server(**SERVER_ARGS, model_name=artifacts_1214.FLASH_1214_ALIAS)


def test_bundled_iq_tables_match_upstream_digests():
    import hashlib

    from rapid_mlx.models.deepseek_v41_native import iq_tables

    # SHA-256 of the tables produced by gguf-py 0.19.0 (gguf/quants.py).
    expected = {
        "signs": "a76742a603f8beca5212ecce0f1f02f11a4887fd2f7c8b15aca0ea3eb3380c31",
        "IQ1_S": "07540ffc1aeaf6ad4d97e96b0fcc765aae39671d4ae4a27bbd0e796fde167c6a",
        "IQ2_XXS": "05826b5d3e472a3a78f196be62ac78acf81df0f909626e12ab9fa2a5d490dd54",
        "IQ2_XS": "06e47aaca60b4dc1d9b5a3f34540437058a6b142b4d7a59d5ded769b4d1bf1de",
        "IQ2_S": "e1aa1473412b0552c2174c30ef22ab4073f6a181b85a17056e8249bd2932fd88",
        "IQ3_XXS": "46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d",
    }
    assert {
        name: hashlib.sha256(iq_tables.iq_table(name).tobytes()).hexdigest()
        for name in iq_tables._TABLES
    } == expected
