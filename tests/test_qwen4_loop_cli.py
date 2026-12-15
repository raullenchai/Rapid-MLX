# SPDX-License-Identifier: Apache-2.0
"""Qwen4 loop preflight and cache accounting without loading weights."""

import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

LOOP_COUNT_ERROR = (
    "--loop requires N >= 1 and --loop-adapter/--loop-adaptive require N > 1"
)
SPEC_ERROR = "requires text-only serving without speculative decoding"


class StartupSentinelError(Exception):
    """Stop startup before it reaches unstubbed work."""


@pytest.fixture(scope="module")
def mlx_runtime():
    pytest.importorskip("mlx.core", exc_type=ImportError)


@pytest.fixture
def loop_module(monkeypatch):
    module = SimpleNamespace(LOOP_MODEL_TYPES={"qwen4_moe"}, load_loop_adapter=Mock())
    monkeypatch.setitem(sys.modules, "rapid_mlx.models.qwen4_loop", module)
    return module


@pytest.fixture
def serve_preflight(monkeypatch):
    from rapid_mlx import cli, model_aliases, model_metadata
    from rapid_mlx.api import utils
    from rapid_mlx.cli_parser import build_parser
    from rapid_mlx.models.deepseek_v41_native import lanes

    resolved = "test/resolved-model"
    resolve = Mock(return_value=resolved)
    prefetch = Mock()
    config = {"model_type": "qwen4_moe"}
    read_metadata = Mock(return_value=SimpleNamespace(config=config))
    monkeypatch.setattr(model_aliases, "resolve_model", resolve)
    monkeypatch.setattr(utils, "_prefetch_config_for_degrade_probe", prefetch)
    monkeypatch.setattr(model_metadata, "read_model_metadata", read_metadata)
    monkeypatch.setattr(cli, "_serve_usage_exit", Mock(side_effect=SystemExit(2)))
    monkeypatch.setattr(lanes, "serve_lanes", Mock(side_effect=StartupSentinelError))

    def run(*flags):
        args = build_parser().parse_args(["serve", "test-model", *flags])
        return args, cli.serve_command

    return SimpleNamespace(
        run=run,
        config=config,
        resolve=resolve,
        prefetch=prefetch,
        read_metadata=read_metadata,
        resolved=resolved,
    )


@pytest.mark.parametrize(
    "flags",
    [
        ("--loop", "0"),
        ("--loop", "1", "--loop-adapter", "adapter"),
        ("--loop", "1", "--no-loop-adaptive"),
        ("--loop", "1", "--loop-adaptive"),
    ],
)
def test_invalid_loop_count_or_adapter(serve_preflight, capsys, flags):
    args, serve = serve_preflight.run(*flags)
    with pytest.raises(SystemExit) as exc:
        serve(args)
    assert exc.value.code == 2
    assert LOOP_COUNT_ERROR in capsys.readouterr().err
    serve_preflight.resolve.assert_not_called()
    serve_preflight.prefetch.assert_not_called()
    serve_preflight.read_metadata.assert_not_called()


@pytest.mark.parametrize("passes", ["4", "8"])
def test_loop_count_without_published_adapter(serve_preflight, capsys, passes):
    args, serve = serve_preflight.run("--loop", passes)
    with pytest.raises(SystemExit) as exc:
        serve(args)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert f"--loop {passes} has no published loop adapter" in err
    assert "--loop 2, --loop 3" in err
    assert "--loop-adapter" in err
    serve_preflight.resolve.assert_not_called()
    serve_preflight.read_metadata.assert_not_called()


def test_custom_adapter_allows_unpublished_loop_count(
    monkeypatch, serve_preflight, loop_module
):
    from rapid_mlx import disk_caches, log_file, server_exposure
    from rapid_mlx.models.deepseek_v41_native import lanes

    monkeypatch.setattr(lanes, "serve_lanes", Mock(return_value=1))
    monkeypatch.setattr(log_file, "resolve_validated", Mock(return_value=(None, None)))
    monkeypatch.setattr(disk_caches, "configure", Mock())
    monkeypatch.setattr(
        server_exposure, "normalize_bind_host", Mock(side_effect=StartupSentinelError)
    )
    args, serve = serve_preflight.run("--loop", "4", "--loop-adapter", "adapter")
    with pytest.raises(StartupSentinelError):
        serve(args)
    serve_preflight.read_metadata.assert_called_once_with(serve_preflight.resolved)


@pytest.mark.parametrize(
    ("model_type", "flags", "error"),
    [
        ("llama", (), "--loop requires a model with model_type qwen4_exp"),
        ("qwen4_moe", ("--mllm",), SPEC_ERROR),
        ("qwen4_moe", ("--force-spec-decode",), SPEC_ERROR),
    ],
)
def test_loop_rejects_incompatible_model_or_flags(
    loop_module, serve_preflight, capsys, model_type, flags, error
):
    serve_preflight.config["model_type"] = model_type
    args, serve = serve_preflight.run("--loop", "3", *flags)
    with pytest.raises(SystemExit) as exc:
        serve(args)
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


def test_qwen4_moe_loop_sets_serve_flags(monkeypatch, serve_preflight, loop_module):
    from rapid_mlx import disk_caches, log_file, server_exposure
    from rapid_mlx.models.deepseek_v41_native import lanes

    monkeypatch.setattr(lanes, "serve_lanes", Mock(return_value=1))
    monkeypatch.setattr(log_file, "resolve_validated", Mock(return_value=(None, None)))
    monkeypatch.setattr(disk_caches, "configure", Mock())
    monkeypatch.setattr(
        server_exposure, "normalize_bind_host", Mock(side_effect=StartupSentinelError)
    )
    args, serve = serve_preflight.run(
        "--loop", "3", "--use-paged-cache", "--pflash", "always"
    )
    assert args.disable_disk_caches is False
    with pytest.raises(StartupSentinelError):
        serve(args)

    serve_preflight.resolve.assert_called_once_with("test-model")
    serve_preflight.prefetch.assert_called_once_with(serve_preflight.resolved)
    serve_preflight.read_metadata.assert_called_once_with(serve_preflight.resolved)
    assert args.no_mllm is True
    assert args.no_spec_decode is True
    assert args.disable_prefix_cache is True
    assert args.use_paged_cache is False
    assert args.pflash == "off"
    disk_caches.configure.assert_called_once_with(True)


@pytest.mark.parametrize("loop_adaptive", [None, False])
def test_loop_adapter_loads_after_base_weights(monkeypatch, loop_module, loop_adaptive):
    from rapid_mlx.engine.batched import BatchedEngine
    from rapid_mlx.engine_startup_errors import startup_boundary_for
    from rapid_mlx.utils import tokenizer

    # Stub the MLX-dependent imports in the real eager startup path.
    stubs = {
        "engine_core": "AsyncEngineCore EngineConfig _init_mlx_step_thread",
        "scheduler": "SchedulerConfig",
        "moe_fusion": "fuse_gate_up",
        "qwen35_moe_router": "install_qwen35_moe_router",
        "patches.qwen35_affine4": "install_qwen35_affine4",
        "patches.gemma4_affine4": "install_gemma4_affine4",
        "patches.moe_decode_fusion": "install_moe_decode_fusion",
        "kernels.lane_matmul": "install_lane_matmul",
        "gdn_in_proj_fusion": "fuse_gdn_in_proj",
        "qwen35_fused_gdn_decode": "install_qwen35_fused_gdn_decode",
        "dense_decode_fusion": "install_dense_decode_fusion",
        "models.qwen4_exp": "install_qwen4_ple_column_tables",
    }
    for name, exports in stubs.items():
        module = SimpleNamespace(**{attr: Mock() for attr in exports.split()})
        monkeypatch.setitem(sys.modules, f"rapid_mlx.{name}", module)

    model = object()
    loader = Mock(return_value=(model, object(), "/fake/snapshot"))
    monkeypatch.setattr(tokenizer, "load_model_with_fallback", loader)
    loop_module.load_loop_adapter.side_effect = StartupSentinelError
    with ThreadPoolExecutor(max_workers=1) as executor:
        submit = Mock(wraps=executor.submit)
        monkeypatch.setattr(executor, "submit", submit)
        engine = SimpleNamespace(
            _model_name="test-model",
            _trust_remote_code=False,
            _scheduler_config=None,
            _model_load_executor=executor,
            _loop=(3, "adapter"),
            _loop_adaptive=loop_adaptive,
        )
        with pytest.raises(StartupSentinelError) as exc:
            asyncio.run(BatchedEngine._start_llm(engine))
    if loop_adaptive is None:
        submit.assert_any_call(loop_module.load_loop_adapter, model, 3, "adapter")
        loop_module.load_loop_adapter.assert_called_once_with(model, 3, "adapter")
    else:
        loop_module.load_loop_adapter.assert_called_once_with(
            model, 3, "adapter", syndrome_early_exit=False
        )
    assert startup_boundary_for(exc.value) == "weights_load"


@pytest.mark.usefixtures("isolated_server_model_state")
def test_load_model_requires_forced_text_lane_for_loop(monkeypatch, tmp_path):
    from rapid_mlx import local_model_path, server

    (tmp_path / "config.json").write_text('{"model_type": "qwen4_exp"}')
    monkeypatch.setattr(local_model_path, "validate_local_model_for_serve", Mock())
    path = str(tmp_path)
    checkpoint = server._ServingCheckpoint(path, path, False, "test")
    monkeypatch.setattr(
        server, "_resolve_serving_checkpoint", Mock(return_value=checkpoint)
    )
    monkeypatch.setattr(server, "BatchedEngine", Mock())
    with pytest.raises(ValueError, match="^--loop requires the qwen4_exp text lane$"):
        server.load_model(path, loop=(3, None))
    server.BatchedEngine.assert_not_called()


def test_loop_engine_rejects_speculative_decoding(mlx_runtime):
    from rapid_mlx.engine.batched import BatchedEngine
    from rapid_mlx.scheduler import SchedulerConfig

    config = SchedulerConfig(spec_decode="mtp")
    with pytest.raises(ValueError, match=SPEC_ERROR):
        BatchedEngine("test-model", scheduler_config=config, loop=(3, None))


def test_loop_engine_disables_prefix_cache(mlx_runtime):
    from rapid_mlx.engine.batched import BatchedEngine
    from rapid_mlx.scheduler import SchedulerConfig

    config = SchedulerConfig(spec_decode="none", enable_prefix_cache=True)
    engine = BatchedEngine("test-model", scheduler_config=config, loop=(3, None))

    assert engine._scheduler_config.enable_prefix_cache is False
    assert config.enable_prefix_cache is True


@pytest.mark.parametrize("use_loop_dict", [True, False])
def test_scheduler_estimates_admission_kv_from_loop_cache_config(
    mlx_runtime, use_loop_dict
):
    from rapid_mlx.scheduler import Scheduler

    base = dict(
        num_hidden_layers=4, num_key_value_heads=2, head_dim=16, dtype="float16"
    )
    loop = {**base, "num_hidden_layers": 8}
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.config = SimpleNamespace(metal_cap_kv_bytes_per_token=0)
    scheduler.model = SimpleNamespace(
        config=base,
        _loop_cache_config=loop if use_loop_dict else SimpleNamespace(**loop),
    )
    scheduler._kv_bytes_per_token_resolved = False
    request = SimpleNamespace(
        num_prompt_tokens=10, sampling_params=SimpleNamespace(max_tokens=5)
    )

    expected_layers = 8 if use_loop_dict else 4
    assert (
        scheduler._estimate_request_kv_bytes(request)
        == 2 * expected_layers * 2 * 16 * 2 * 15
    )


@pytest.mark.usefixtures("isolated_server_model_state")
@pytest.mark.parametrize("allow_bundled_loop", [True, False])
def test_load_model_bundled_loop_adapter_autoload(
    monkeypatch, tmp_path, allow_bundled_loop
):
    from rapid_mlx import local_model_path, server

    (tmp_path / "config.json").write_text('{"model_type": "qwen4_moe"}')
    (tmp_path / "loop_adapter_mlx.json").write_text('{"num_passes": 3}')
    (tmp_path / "loop_adapter_mlx.safetensors").write_bytes(b"")
    monkeypatch.setattr(local_model_path, "validate_local_model_for_serve", Mock())
    path = str(tmp_path)
    checkpoint = server._ServingCheckpoint(path, path, False, "test")
    monkeypatch.setattr(
        server, "_resolve_serving_checkpoint", Mock(return_value=checkpoint)
    )
    engine_cls = Mock(side_effect=StartupSentinelError)
    monkeypatch.setattr(server, "BatchedEngine", engine_cls)

    with pytest.raises(StartupSentinelError):
        server.load_model(path, allow_bundled_loop=allow_bundled_loop)

    engine_cls.assert_called_once()
    kwargs = engine_cls.call_args.kwargs
    if allow_bundled_loop:
        assert kwargs["loop"] == (3, path)
        assert kwargs["force_text"] is True
        assert kwargs["no_spec_decode"] is True
    else:
        assert "loop" not in kwargs


@pytest.mark.usefixtures("isolated_server_model_state")
def test_load_model_loop_adaptive_override_and_unlooped_rejection(
    monkeypatch, tmp_path
):
    from rapid_mlx import local_model_path, server

    (tmp_path / "config.json").write_text('{"model_type": "qwen4_moe"}')
    monkeypatch.setattr(local_model_path, "validate_local_model_for_serve", Mock())
    path = str(tmp_path)
    checkpoint = server._ServingCheckpoint(path, path, False, "test")
    monkeypatch.setattr(
        server, "_resolve_serving_checkpoint", Mock(return_value=checkpoint)
    )
    engine_cls = Mock(side_effect=StartupSentinelError)
    monkeypatch.setattr(server, "BatchedEngine", engine_cls)

    with pytest.raises(ValueError, match="requires --loop or a bundled loop adapter"):
        server.load_model(path, loop_adaptive=False)
    engine_cls.assert_not_called()

    (tmp_path / "loop_adapter_mlx.json").write_text('{"num_passes": 3}')
    (tmp_path / "loop_adapter_mlx.safetensors").write_bytes(b"")
    (tmp_path / "config.json").write_text("{corrupt-json")
    with pytest.raises(ValueError, match="requires --loop or a bundled loop adapter"):
        server.load_model(path, loop_adaptive=False)

    (tmp_path / "config.json").write_text('{"model_type": "qwen4_moe"}')
    with pytest.raises(StartupSentinelError):
        server.load_model(path, loop_adaptive=False)
    kwargs = engine_cls.call_args.kwargs
    assert kwargs["loop"] == (3, path)
    assert kwargs["loop_adaptive"] is False

    # Fail closed when incompatible flags are passed to a bundled loop checkpoint
    with pytest.raises(ValueError, match=SPEC_ERROR):
        server.load_model(path, force_spec_decode=True)


@pytest.mark.usefixtures("isolated_server_model_state")
def test_load_model_cold_cache_bundled_loop_and_effective_runtime_config(
    monkeypatch, tmp_path
):
    from rapid_mlx import server
    from rapid_mlx.runtime.effective_config import RuntimeField

    # Cold-cache HF snapshot: config.json + loop_adapter_mlx.json prefetched,
    # loop_adapter_mlx.safetensors not yet downloaded.
    snap_dir = tmp_path / "hf_snap"
    snap_dir.mkdir()
    (snap_dir / "config.json").write_text('{"model_type": "qwen4_moe"}')
    (snap_dir / "loop_adapter_mlx.json").write_text('{"num_passes": 3}')
    checkpoint = server._ServingCheckpoint(str(snap_dir), str(snap_dir), False, "test")
    monkeypatch.setattr(
        server, "_resolve_serving_checkpoint", Mock(return_value=checkpoint)
    )
    captured = {}

    def fake_engine(**kw):
        captured.update(kw)
        return SimpleNamespace(_loaded=True)

    monkeypatch.setattr(server, "BatchedEngine", fake_engine)
    monkeypatch.setattr(server, "_sync_config", Mock())
    sched_cfg = SimpleNamespace(
        prefill_step_size=2048,
        max_num_seqs=256,
        enable_prefix_cache=True,
        kv_cache_dtype="bf16",
        gpu_memory_utilization=0.0,
        spec_decode="none",
        enable_suffix_decoding=False,
        use_paged_cache=True,
    )
    server.load_model(
        "adaptive-looped-qwen4-35b-4bit",
        scheduler_config=sched_cfg,
        loop_adaptive=False,
    )
    assert captured["loop"] == (3, "adaptive-looped-qwen4-35b-4bit")
    assert captured["loop_adaptive"] is False
    assert sched_cfg.enable_prefix_cache is False
    assert sched_cfg.use_paged_cache is False
    eff = server.get_config().effective_runtime_config
    assert eff.get(RuntimeField.ENABLE_PREFIX_CACHE).value is False


def test_loop_engine_suspends_disk_and_response_caches():
    from rapid_mlx import disk_caches, response_cache
    from rapid_mlx.engine.batched import BatchedEngine

    response_cache.configure_response_cache(8)
    observed = {}
    try:

        async def fake_start_engine(self):
            observed["disk_disabled"] = disk_caches.disabled()
            observed["resp_cap"] = response_cache.get_response_cache().capacity
            raise StartupSentinelError

        async def fake_stop(self):
            if self._adapter_cache_scope is not None:
                self._adapter_cache_scope.close()
                self._adapter_cache_scope = None

        engine = SimpleNamespace(
            _loaded=False,
            _adapter=None,
            _loop=(3, "adapter"),
            _adapter_cache_scope=None,
        )
        engine._start_engine = fake_start_engine.__get__(engine, BatchedEngine)
        engine.stop = fake_stop.__get__(engine, BatchedEngine)

        with pytest.raises(StartupSentinelError):
            asyncio.run(BatchedEngine.start(engine))

        assert observed["disk_disabled"] is True
        assert observed["resp_cap"] == 0
        assert response_cache.get_response_cache().capacity == 8
        assert engine._adapter_cache_scope is None
    finally:
        response_cache.configure_response_cache(0)
