# SPDX-License-Identifier: Apache-2.0
"""Qwen4 loop preflight and cache accounting without loading weights."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

LOOP_COUNT_ERROR = "--loop requires N >= 1 and --loop-adapter requires N > 1"
SPEC_ERROR = "requires text-only serving without speculative decoding"


class PreflightCompleteError(Exception):
    """Stop serving at the first step after loop preflight."""


@pytest.fixture(scope="module")
def mlx_runtime():
    pytest.importorskip("mlx.core", exc_type=ImportError)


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
    monkeypatch.setattr(lanes, "serve_lanes", Mock(side_effect=PreflightCompleteError))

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
    "flags", [("--loop", "0"), ("--loop", "1", "--loop-adapter", "adapter")]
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


@pytest.mark.parametrize(
    ("model_type", "flags", "error"),
    [
        ("llama", (), "--loop requires a model with model_type qwen4_exp"),
        ("qwen4_moe", ("--mllm",), SPEC_ERROR),
        ("qwen4_moe", ("--force-spec-decode",), SPEC_ERROR),
    ],
)
def test_loop_rejects_incompatible_model_or_flags(
    mlx_runtime, serve_preflight, capsys, model_type, flags, error
):
    serve_preflight.config["model_type"] = model_type
    args, serve = serve_preflight.run("--loop", "3", *flags)
    with pytest.raises(SystemExit) as exc:
        serve(args)
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


def test_qwen4_moe_loop_sets_serve_flags(mlx_runtime, serve_preflight):
    args, serve = serve_preflight.run(
        "--loop", "3", "--use-paged-cache", "--pflash", "always"
    )
    with pytest.raises(PreflightCompleteError):
        serve(args)

    serve_preflight.resolve.assert_called_once_with("test-model")
    serve_preflight.prefetch.assert_called_once_with(serve_preflight.resolved)
    serve_preflight.read_metadata.assert_called_once_with(serve_preflight.resolved)
    assert args.no_mllm is True
    assert args.no_spec_decode is True
    assert args.disable_prefix_cache is True
    assert args.use_paged_cache is False
    assert args.pflash == "off"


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
