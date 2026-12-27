import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
pytestmark = pytest.mark.requires_mlx

import mlx.nn as nn
from mlx_lm.models.cache import ArraysCache, BatchKVCache, CacheList, KVCache
from mlx_lm.models.gated_delta import gated_delta_update

import rapid_mlx.models.qwen4_exp as qwen4_exp
import rapid_mlx.models.qwen4_exp_cache as qwen4_exp_cache
from rapid_mlx.kernels import qwen4_fused_gdn_decode as fused_gdn
from rapid_mlx.models.qwen4_exp import (
    GatedDeltaNet,
    GatedResidual,
    Model,
    ModelArgs,
    NGramEmbedding,
    PLELayer,
    QSAAttention,
    QSAIndexer,
    Qwen4ExpStateCache,
    ShardedEmbedding,
    SparseMoeBlock,
    TextModelArgs,
    ZeroCenteredRMSNorm,
    apply_qwen4_exp_rope,
    build_layer_multipliers,
)
from rapid_mlx.models.qwen4_exp_cache import QSAIndexCache
from scripts import qwen38_streaming_convert as converter
from scripts.qwen38_streaming_convert import quantized_tensor_names


def _args(**overrides):
    values = {
        "hidden_size": 8,
        "num_hidden_layers": 2,
        "vocab_size": 32,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "rope_parameters": {"partial_rotary_factor": 0.5},  # Two rotary dims.
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 3,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 3,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 4,
        "shared_expert_intermediate_size": 4,
        "hc_count": 4,
        "hc_lowrank": 3,
        "layer_types": ["linear_attention", "full_attention"],
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 4,
        "indexer_budget": 8,
        "indexer_compress_ratio": 2,
        "ple_layer_ids": [],
        "eos_token_id": 31,
    }
    values.update(overrides)
    return TextModelArgs(**values)


def _repair_fixture(tmp_path, shard_tensors, weight_map):
    output = tmp_path / "converted"
    output.mkdir()
    for shard_name, tensors in shard_tensors.items():
        mx.save_safetensors(str(output / shard_name), tensors)
    (output / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 8}, "weight_map": weight_map})
    )
    converter._write_sha256sums(output)
    return output


def test_config_normalizes_checkpoint_full_attention_to_qsa():
    args = _args()
    assert args.layer_types == ["linear_attention", "qwen_sparse_attention"]
    assert args.linear_num_value_heads // args.linear_num_key_heads == 3


@pytest.mark.parametrize("model_type", ["qwen4_moe", "qwen4_moe_text"])
def test_qwen4_moe_config_normalizes_indexed_attention(model_type):
    config = asdict(_args())
    config["model_type"] = "qwen4_moe_text"
    config["layer_types"] = ["linear_attention", "indexed_attention"]
    params = {"model_type": model_type, "text_config": config}
    model = Model(ModelArgs.from_dict(params))
    assert model.layers[1].is_linear is False
    assert model.language_model.args.layer_types == _args().layer_types
    assert ModelArgs.from_dict({**config, "model_type": model_type}).text_config == {
        **config,
        "model_type": model_type,
    }


def test_qwen4_moe_remapping_on_production_loader_registration():
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from rapid_mlx.utils.tokenizer import _register_vendored_archs, _VENDORED_MODEL_TYPES
_register_vendored_archs()
from mlx_lm.utils import MODEL_REMAPPING, _get_classes
import sys
module = sys.modules['mlx_lm.models.qwen4_exp']
for kind in ('qwen4_moe', 'qwen4_moe_text'):
    assert MODEL_REMAPPING[kind] == 'qwen4_exp'
    assert kind in _VENDORED_MODEL_TYPES
    assert _get_classes({'model_type': kind}) == (module.Model, module.ModelArgs)
""",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_qwen4_moe_sanitize_unstacked_experts_and_skip_non_text_weights():
    model = Model(ModelArgs(model_type="qwen4_moe", text_config=asdict(_args())))
    weights = {}
    for expert in reversed(range(4)):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            weights[
                f"model.language_model.layers.0.mlp.experts.{expert}.{projection}.weight"
            ] = mx.full((4, 8), expert)
    for prefix in (
        "model.visual.",
        "model.vision_tower.",
        "visual.",
        "vision_tower.",
        "mtp.",
        "model.mtp.",
        "model.language_model.mtp.",
    ):
        # Orphan FP8 scales in skipped towers must never be dequantized.
        weights[prefix + "weight_scale_inv"] = mx.ones((1, 1))
    sanitized = model.sanitize(weights)
    assert len(sanitized) == 3
    for projection in ("gate_proj", "up_proj", "down_proj"):
        stacked = sanitized[
            f"language_model.model.layers.0.mlp.switch_mlp.{projection}.weight"
        ]
        assert stacked.shape == (4, 4, 8)
        for expert in range(4):
            assert mx.all(stacked[expert] == expert).item()
    assert len(weights) == 19


def test_qwen4_moe_sanitize_fp8_block_scales_before_expert_stacking():
    model = Model(ModelArgs(model_type="qwen4_moe", text_config=asdict(_args())))
    weights = {}
    scales = mx.array([[1, 2], [3, 4]], dtype=mx.float32)
    for expert in range(4):
        prefix = f"model.layers.0.mlp.experts.{expert}.gate_proj"
        # E4M3 byte 0x38 is exactly 1.0, including in the partial edge blocks.
        weights[prefix + ".weight"] = mx.full((129, 130), 0x38, dtype=mx.uint8)
        weights[prefix + ".weight_scale_inv"] = scales * (expert + 1)
    sanitized = model.sanitize(weights)
    result = sanitized["language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight"]
    expected = np.repeat(
        np.repeat(np.array([[1, 2], [3, 4]]), 128, axis=0), 128, axis=1
    )[:129, :130]
    assert result.dtype == mx.bfloat16
    for expert in range(4):
        np.testing.assert_array_equal(
            np.asarray(result[expert].astype(mx.float32)), expected * (expert + 1)
        )
    assert not any(key.endswith("weight_scale_inv") for key in sanitized)


@pytest.mark.parametrize("fp8", [False, True])
def test_qwen4_moe_sanitize_ngram_weight_scale(fp8):
    model = Model(ModelArgs(model_type="qwen4_moe", text_config=asdict(_ple_args())))
    prefix = "model.layers.0.ple.ple_embedding.ngram_embedding."
    source = (
        mx.full((4, 2), 0x38, dtype=mx.uint8)
        if fp8
        else mx.ones((4, 2), dtype=mx.uint32)
    )
    weights = {
        prefix + "weight_scale": mx.array([2.0]),
        prefix + "shard_0.weight": source,
        prefix + "shard_0.scales": mx.full((4, 1), 3.0),
        prefix + "shard_0.biases": mx.full((4, 1), -1.0),
    }
    result = model.sanitize(weights)
    base = "language_model." + prefix + "shards.0."
    expected = mx.full((4, 2), 2.0) if fp8 else source
    assert mx.array_equal(result[base + "weight"], expected).item()
    assert mx.all(result[base + "scales"] == 6).item()
    assert mx.all(result[base + "biases"] == -2).item()
    assert prefix + "weight_scale" in weights
    assert len(result) == 3


def test_qwen4_moe_sanitize_converted_ple_and_fused_hc_layout():
    from mlx.utils import tree_flatten

    model = Model(ModelArgs(model_type="qwen4_moe", text_config=asdict(_ple_args())))
    embedding = model.layers[0].ple.ple_embedding
    sizes = embedding.ngram_heads_vocab_sizes.tolist()
    rows = sum(sizes)
    prefix = "model.layers.0.ple.ple_embedding."
    weights = {}
    expected = {}
    for leaf in ("weight", "scales", "biases"):
        table = mx.arange(rows * 2).reshape(rows, 2)
        offset = 0
        for head, size in enumerate(sizes):
            weights[f"{prefix}ngram_embedding.{head}.{leaf}"] = table[
                offset : offset + size
            ]
            offset += size
        total_rows = embedding.ngram_embedding.rows_per_shard * 4
        expected[leaf] = mx.pad(table, [(0, total_rows - rows), (0, 0)])
        weights[
            f"model.layers.0.attn_hyper_connection.input_mix_weight_down.{leaf}"
        ] = mx.arange(14).reshape(7, 2)
    result = model.sanitize(weights)
    for leaf, table in expected.items():
        shards = [
            result[f"language_model.{prefix}ngram_embedding.shards.{shard}.{leaf}"]
            for shard in range(4)
        ]
        assert mx.array_equal(mx.concatenate(shards), table).item()
        base = "language_model.model.layers.0.attn_hyper_connection."
        assert mx.array_equal(
            result[base + f"input_mix_weight_down.{leaf}"], mx.arange(6).reshape(3, 2)
        ).item()
        assert mx.array_equal(
            result[base + f"block_inject_weight.{leaf}"], mx.arange(6, 14).reshape(4, 2)
        ).item()
    for name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
        assert mx.array_equal(
            result["language_model." + prefix + name], getattr(embedding, name)
        ).item()
    original = dict(tree_flatten(model.parameters()))
    # Existing vendored-layout tensors are left identical by the new mapping.
    preserved = model.sanitize(original)
    assert all(preserved[key] is value for key, value in original.items())


def test_qwen4_moe_sanitize_converted_ple_without_quantization_leaves():
    model = Model(ModelArgs(model_type="qwen4_moe", text_config=asdict(_ple_args())))
    embedding = model.layers[0].ple.ple_embedding
    sizes = embedding.ngram_heads_vocab_sizes.tolist()
    prefix = "model.layers.0.ple.ple_embedding."
    weights = {
        f"{prefix}ngram_embedding.{head}.weight": mx.ones((size, 2))
        for head, size in enumerate(sizes)
    }
    result = model.sanitize(weights)
    shards = [
        key
        for key in result
        if key.startswith(f"language_model.{prefix}ngram_embedding.shards.")
    ]
    assert shards and all(key.endswith(".weight") for key in shards)


def test_qwen4_moe_sanitize_rejects_wrong_per_head_ple_rows():
    model = Model(ModelArgs(model_type="qwen4_moe", text_config=asdict(_ple_args())))
    embedding = model.layers[0].ple.ple_embedding
    weights = {
        f"model.layers.0.ple.ple_embedding.ngram_embedding.{head}.weight": mx.zeros(
            (size + 1, 1)
        )
        for head, size in enumerate(embedding.ngram_heads_vocab_sizes.tolist())
    }
    with pytest.raises(ValueError, match="per-head PLE rows"):
        model.sanitize(weights)


@pytest.mark.parametrize("model_type", ["qwen4_moe", "qwen4_exp"])
@pytest.mark.parametrize("mixed_precision", [False, True])
def test_qwen4_loader_quantization_matches_synthetic_weights(
    tmp_path, model_type, mixed_precision
):
    from mlx.utils import tree_flatten
    from mlx_lm.utils import load_model

    from rapid_mlx.utils.tokenizer import (
        _qwen4_quantization_override,
        _register_vendored_archs,
    )

    _register_vendored_archs()
    args = _ple_args(hidden_size=64, ple_embed_dim=1024)
    config = {"model_type": model_type, "text_config": asdict(args)}
    source = Model(ModelArgs.from_dict(config))
    weights = {
        path.removeprefix("language_model."): value
        for path, value in tree_flatten(source.parameters())
    }
    quantization = {"bits": 4, "group_size": 32}
    config["quantization"] = quantization

    def pack(path, bits, group_size):
        packed = mx.quantize(weights.pop(path + ".weight"), group_size, bits)
        for leaf, value in zip(("weight", "scales", "biases"), packed, strict=True):
            weights[f"{path}.{leaf}"] = value

    for path in ("model.embed_tokens", "lm_head"):
        bits = 8 if mixed_precision else 4
        pack(path, bits, 32)
        if mixed_precision:
            quantization[path] = {"bits": bits, "group_size": 32, "mode": "affine"}
    router = "model.layers.0.mlp.gate.weight"
    weights[router] = weights[router].astype(mx.bfloat16)
    pack("model.layers.0.mlp.shared_expert_gate", 4, 32)

    prefix = "model.layers.0.ple.ple_embedding.ngram_embedding"
    embedding = source.layers[0].ple.ple_embedding
    if mixed_precision:
        table = mx.concatenate(
            [weights.pop(f"{prefix}.shards.{shard}.weight") for shard in range(4)]
        )
        offset = 0
        for head, rows in enumerate(embedding.ngram_heads_vocab_sizes.tolist()):
            path = f"{prefix}.{head}"
            weights[path + ".weight"] = table[offset : offset + rows]
            pack(path, 4, 64)
            quantization[path] = {"bits": 4, "group_size": 64}
            offset += rows
    else:
        for shard in range(4):
            pack(f"{prefix}.shards.{shard}", 4, 32)
    weights["vision_tower.proj.weight"] = mx.ones((2, 2))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    (tmp_path / "config.json").write_text(json.dumps(config))

    overlay = _qwen4_quantization_override(config)
    loaded, _ = load_model(tmp_path, model_config=overlay)
    assert loaded.model.embed_tokens.bits == (8 if mixed_precision else 4)
    assert loaded.language_model.lm_head.bits == (8 if mixed_precision else 4)
    assert type(loaded.layers[0].mlp.gate) is nn.Linear
    assert loaded.layers[0].mlp.gate.weight.dtype == mx.bfloat16
    assert loaded.layers[0].mlp.shared_expert_gate.bits == 4
    for shard in loaded.layers[0].ple.ple_embedding.ngram_embedding.shards:
        assert shard.bits == 4
        assert shard.group_size == (64 if mixed_precision else 32)
    expected = source.sanitize(weights)
    actual = dict(tree_flatten(loaded.parameters()))
    assert actual.keys() == expected.keys()
    for path in actual:
        assert actual[path].dtype == expected[path].dtype, path
        assert mx.array_equal(actual[path], expected[path]).item(), path


def test_config_rejects_partial_indexer_contract():
    with pytest.raises(ValueError, match="complete indexer contract"):
        _args(indexer_budget=None)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"num_hidden_layers": 1}, "one entry per decoder layer"),
        ({"layer_types": ["linear_attention", "unknown"]}, "Unsupported"),
        ({"hc_count": 1}, "four-stream HC dimensions"),
        (
            {"linear_num_key_heads": 3, "linear_num_value_heads": 2},
            "divisible by key heads",
        ),
        ({"output_gate_type": "silu"}, "sigmoid GDN gate"),
        ({"indexer_budget": 0}, "indexer values must be positive"),
        ({"indexer_kv_heads": 2}, "one indexer KV head"),
        ({"indexer_budget": 7}, "divisible by indexer_compress_ratio"),
        (
            {"rope_parameters": {"partial_rotary_factor": 2.0}},
            "rotary dimensions must fit",
        ),
        ({"num_experts_per_tok": 5}, "within num_experts"),
        ({"ple_layer_ids": [1], "ple_embed_dim": 15}, "divide evenly"),
        ({"ple_layer_ids": [3], "ple_embed_dim": 16}, "one-indexed"),
        (
            {"ple_layer_ids": [2], "ple_embed_dim": 16},
            "only valid on linear-attention",
        ),
        (
            {"ple_layer_ids": [1], "ple_embed_dim": 16, "eos_token_id": None},
            "requires eos_token_id",
        ),
        (
            {"ple_layer_ids": [1], "ple_embed_dim": 16, "eos_token_id": []},
            "must not be empty",
        ),
    ],
)
def test_config_rejects_invalid_architecture_contracts(overrides, message):
    with pytest.raises(ValueError, match=message):
        _args(**overrides)


def test_config_synthesizes_layer_schedule_and_accepts_flat_model_args():
    args = _args(layer_types=None, full_attention_interval=2)
    assert args.layer_types == ["linear_attention", "qwen_sparse_attention"]
    flat = asdict(args)
    flat["model_type"] = "qwen4_exp"
    parsed = ModelArgs.from_dict(flat)
    assert parsed.text_config["hidden_size"] == args.hidden_size
    nested = ModelArgs.from_dict(
        {"model_type": "qwen4_exp", "text_config": asdict(_args())}
    )
    assert nested.text_config["hidden_size"] == args.hidden_size


def test_qwen4_rope_uses_reference_half_split_pairing():
    values = np.array([[[[0.25, -0.5, 0.75, 1.0]]]], dtype=np.float32)
    output = apply_qwen4_exp_rope(
        mx.array(values),
        mx.array([[39]], dtype=mx.int64),
        rotary_dim=4,
        base=10_000_000,
    )
    frequencies = 1.0 / (10_000_000 ** (np.arange(0, 4, 2, dtype=np.float32) / 4))
    angles = 39 * frequencies
    first = values[..., :2]
    second = values[..., 2:]
    expected = np.concatenate(
        [
            first * np.cos(angles) - second * np.sin(angles),
            second * np.cos(angles) + first * np.sin(angles),
        ],
        axis=-1,
    )
    np.testing.assert_allclose(np.asarray(output), expected, rtol=1e-5, atol=1e-5)


def test_rotary_fallback_guards_and_one_dimensional_positions():
    x = mx.ones((1, 2, 1, 4))
    assert (
        qwen4_exp.apply_rotary_positions(x, mx.array([0, 1]), rotary_dim=0, base=10_000)
        is x
    )
    with pytest.raises(ValueError, match="must be even"):
        qwen4_exp.apply_rotary_positions(x, mx.array([0, 1]), rotary_dim=3, base=10_000)
    output = qwen4_exp.apply_rotary_positions(
        x, mx.array([0, 1]), rotary_dim=4, base=10_000
    )
    assert output.shape == x.shape


def test_qwen4_rope_kernel_contract_and_fallback(monkeypatch):
    with pytest.raises(ValueError, match="requires 2-D position IDs"):
        qwen4_exp._qwen4_exp_rope_kernel.__wrapped__(4, 1)

    monkeypatch.setattr(qwen4_exp.mx.metal, "is_available", lambda: False)
    assert qwen4_exp._qwen4_exp_rope_kernel.__wrapped__(4, 2) is None

    monkeypatch.setattr(qwen4_exp, "_qwen4_exp_rope_kernel", lambda *_args: None)
    output = apply_qwen4_exp_rope(
        mx.ones((1, 1, 2, 4)),
        mx.array([[0, 1]], dtype=mx.int64),
        rotary_dim=4,
        base=10_000,
    )
    assert output.shape == (1, 1, 2, 4)


def test_zero_centered_grouped_rms_norm_matches_numpy():
    norm = ZeroCenteredRMSNorm(8, group_size=4, eps=1e-6)
    norm.weight = mx.array(np.linspace(-0.2, 0.2, 8, dtype=np.float32))
    x_np = np.arange(1, 17, dtype=np.float32).reshape(1, 2, 8) / 10
    out = norm(mx.array(x_np))
    grouped = x_np.reshape(1, 2, 2, 4)
    expected = grouped / np.sqrt(np.mean(grouped**2, axis=-1, keepdims=True) + 1e-6)
    expected *= (1 + np.linspace(-0.2, 0.2, 8, dtype=np.float32)).reshape(2, 4)
    np.testing.assert_allclose(
        np.array(out), expected.reshape(x_np.shape), rtol=2e-5, atol=2e-5
    )


def test_zero_centered_rms_norm_rejects_partial_group():
    with pytest.raises(ValueError, match="divide the feature width"):
        ZeroCenteredRMSNorm(7, group_size=4)
    with pytest.raises(ValueError, match="unknown fast RMSNorm mode"):
        ZeroCenteredRMSNorm(4).set_fast_rmsnorm_mode("bf16")


def test_zero_centered_fast_rms_norm_uses_fp32_and_matches_stock(monkeypatch):
    rng = np.random.default_rng(23)
    norm = ZeroCenteredRMSNorm(8, group_size=4, eps=1e-6)
    norm.weight = mx.array(rng.normal(0, 0.1, (8,)).astype(np.float32))
    inputs = mx.array(rng.normal(size=(1, 2, 8)).astype(np.float16))

    stock = norm(inputs)
    seen_dtypes = []
    original_fast_rms_norm = mx.fast.rms_norm

    def record_fast_rms_norm(x, weight, eps):
        seen_dtypes.append((x.dtype, weight))
        return original_fast_rms_norm(x, weight, eps)

    monkeypatch.setattr(mx.fast, "rms_norm", record_fast_rms_norm)
    norm.set_fast_rmsnorm_mode("fast_fp32")
    fast = norm(inputs)
    mx.eval(stock, fast)

    assert seen_dtypes == [(mx.float32, None)]
    assert fast.dtype == inputs.dtype
    assert norm.fast_rmsnorm_calls == 1
    np.testing.assert_allclose(
        np.asarray(fast), np.asarray(stock), rtol=2e-3, atol=2e-3
    )


def test_zero_centered_fast_rms_norm_declines_wide_parent_forward(monkeypatch):
    norm = ZeroCenteredRMSNorm(4)
    norm.set_fast_rmsnorm_mode("fast_fp32")

    def unexpected_fast_rms_norm(*_args, **_kwargs):
        raise AssertionError("wide prefill must remain on the stock RMSNorm path")

    monkeypatch.setattr(mx.fast, "rms_norm", unexpected_fast_rms_norm)
    output = norm(mx.ones((2, 1, 4)), sequence_length=16)
    mx.eval(output)

    assert norm.fast_rmsnorm_calls == 0
    assert norm.fast_rmsnorm_declines == 1
    assert norm.fast_rmsnorm_decline_reasons == {"sequence_too_wide": 1}


def test_zero_centered_fast_fp32_avoids_bf16_extra_rounding():
    rng = np.random.default_rng(3058)
    norm = ZeroCenteredRMSNorm(256, eps=1e-6)
    norm.weight = mx.array(
        rng.normal(0, 0.05, size=(256,)).astype(np.float32), dtype=mx.bfloat16
    )
    inputs = mx.array(
        rng.normal(size=(1, 8, 256)).astype(np.float32), dtype=mx.bfloat16
    )

    stock = norm(inputs)
    norm.set_fast_rmsnorm_mode("fast_fp32")
    candidate = norm(inputs)
    bad = (
        mx.fast.rms_norm(inputs, None, norm.eps).astype(mx.float32)
        * (1 + norm.weight.astype(mx.float32))
    ).astype(inputs.dtype)
    mx.eval(stock, candidate, bad)

    x64 = np.asarray(inputs.astype(mx.float32)).astype(np.float64)
    weight64 = np.asarray(norm.weight.astype(mx.float32)).astype(np.float64)
    reference = x64 / np.sqrt(np.mean(x64**2, axis=-1, keepdims=True) + norm.eps)
    reference *= 1 + weight64

    def rms_error(value):
        delta = np.asarray(value.astype(mx.float32)).astype(np.float64) - reference
        return float(np.sqrt(np.mean(delta**2)))

    stock_error = rms_error(stock)
    candidate_error = rms_error(candidate)
    bad_error = rms_error(bad)
    assert candidate_error / stock_error == pytest.approx(1.0, rel=1e-5)
    assert bad_error / stock_error > 1.3


def test_qwen4_fast_rms_norm_mode_and_stats_cover_all_resident_norms():
    layer = GatedResidual(_args())
    with pytest.raises(ValueError, match="unknown fast RMSNorm mode"):
        qwen4_exp.set_qwen4_fast_rmsnorm_mode(layer, "bf16")
    assert qwen4_exp.qwen4_fast_rmsnorm_mode_counts(layer) == {
        "stock": 1,
        "fast_fp32": 0,
    }
    assert qwen4_exp.set_qwen4_fast_rmsnorm_mode(layer, "fast_fp32") == 1
    layer.hc_norm(mx.ones((1, 1, 32)))
    layer.hc_norm(mx.ones((1, 9, 32)))
    assert qwen4_exp.qwen4_fast_rmsnorm_mode_counts(layer) == {
        "stock": 0,
        "fast_fp32": 1,
    }
    assert qwen4_exp.qwen4_fast_rmsnorm_stats(layer) == {
        "fast_calls": 1,
        "declines": 1,
        "decline_reasons": {"sequence_too_wide": 1},
    }


def test_gated_residual_matches_reference_equations():
    args = _args()
    layer = GatedResidual(args)
    rng = np.random.default_rng(7)
    layer.hc_norm.weight = mx.array(rng.normal(0, 0.1, (32,)).astype(np.float32))
    layer.input_mix_weight_down.weight = mx.array(
        rng.normal(0, 0.1, (3, 32)).astype(np.float32)
    )
    layer.input_mix_weight_up.weight = mx.array(
        rng.normal(0, 0.1, (32, 3)).astype(np.float32)
    )
    layer.block_inject_weight.weight = mx.array(
        rng.normal(0, 0.1, (4, 32)).astype(np.float32)
    )
    x_np = rng.normal(0, 0.2, (1, 2, 32)).astype(np.float32)
    mixed, residual, injection = layer(mx.array(x_np))

    grouped = x_np.reshape(1, 2, 4, 8)
    weight = np.array(layer.hc_norm.weight).reshape(4, 8)
    normalized = grouped / np.sqrt(np.mean(grouped**2, axis=-1, keepdims=True) + 1e-6)
    normalized *= 1 + weight
    flat = normalized.reshape(1, 2, 32)
    down = flat @ np.array(layer.input_mix_weight_down.weight).T / 4
    silu = down / (1 + np.exp(-down))
    mix = 1 / (1 + np.exp(-(silu @ np.array(layer.input_mix_weight_up.weight).T)))
    expected_mixed = np.mean(mix.reshape(1, 2, 4, 8) * normalized, axis=-2)
    expected_injection = 2 / (
        1 + np.exp(-(flat @ np.array(layer.block_inject_weight.weight).T / 4))
    )
    np.testing.assert_allclose(np.array(mixed), expected_mixed, rtol=3e-5, atol=3e-5)
    np.testing.assert_array_equal(np.array(residual), x_np)
    np.testing.assert_allclose(
        np.array(injection), expected_injection, rtol=3e-5, atol=3e-5
    )


def test_qwen4_moe_verify_rows_match_fused_projection_path():
    from rapid_mlx.moe_fusion import fuse_gate_up

    block = SparseMoeBlock(_args())
    inputs = mx.array(
        np.random.default_rng(19).normal(size=(1, 2, 8)).astype(np.float32)
    )
    expected = block(inputs)
    assert fuse_gate_up(block) == 1
    actual = block(inputs, target_verify=True)
    mx.eval(expected, actual)
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("masked", [False, True])
def test_qwen4_gdn_verify_kernel_matches_reference_and_boundaries(masked):
    from rapid_mlx.kernels.qwen4_gdn_verify import (
        gated_delta_verify_with_states,
    )

    rng = np.random.default_rng(23)
    batch, steps, key_heads, value_heads = 1, 3, 1, 2
    key_dim, value_dim = 32, 4

    def array(shape, scale=0.1):
        return mx.array((rng.normal(size=shape) * scale).astype(np.float32))

    query = array((batch, steps, key_heads, key_dim))
    key = array((batch, steps, key_heads, key_dim))
    value = array((batch, steps, value_heads, value_dim))
    alpha = array((batch, steps, value_heads))
    beta = array((batch, steps, value_heads))
    a_log = array((value_heads,), scale=0.01)
    dt_bias = array((value_heads,), scale=0.01)
    state = array((batch, value_heads, value_dim, key_dim))
    mask = mx.array([[True, False, True]]) if masked else None

    expected = gated_delta_verify_with_states(
        query,
        key,
        value,
        alpha,
        beta,
        a_log,
        dt_bias,
        state,
        mask,
        use_kernel=False,
    )
    actual = gated_delta_verify_with_states(
        query,
        key,
        value,
        alpha,
        beta,
        a_log,
        dt_bias,
        state,
        mask,
        use_kernel=True,
    )
    mx.eval(*expected, *actual)
    for expected_array, actual_array in zip(expected, actual):
        np.testing.assert_allclose(
            np.asarray(actual_array),
            np.asarray(expected_array),
            rtol=1e-5,
            atol=1e-6,
        )


def test_gated_residual_shape_guard_and_read_only_variant():
    args = _args()
    layer = GatedResidual(args, use_combine=False)
    mixed = layer(mx.zeros((1, 2, args.hc_count * args.hidden_size)))
    assert mixed.shape == (1, 2, args.hidden_size)
    with pytest.raises(ValueError, match="HC expected"):
        layer(mx.zeros((1, 2, args.hidden_size)))


def test_gdn_ratio_three_state_shapes_and_cached_decode():
    args = _args()
    layer = GatedDeltaNet(args)
    cache = ArraysCache(size=2)
    prompt = mx.zeros((1, 3, args.hidden_size), dtype=mx.float32)
    prompt_out = layer(prompt, cache=cache)
    mx.eval(prompt_out, cache.state)
    assert prompt_out.shape == (1, 3, args.hidden_size)
    assert cache[0].shape == (1, args.linear_conv_kernel_dim - 1, 20)
    assert cache[1].shape == (1, 3, 4, 4)

    token_out = layer(mx.zeros((1, 1, args.hidden_size)), cache=cache)
    mx.eval(token_out, cache.state)
    assert token_out.shape == (1, 1, args.hidden_size)
    assert cache[0].shape == (1, 2, 20)
    assert cache[1].shape == (1, 3, 4, 4)


def test_gdn_honors_mask_and_per_row_valid_lengths():
    layer = GatedDeltaNet(_args())
    cache = ArraysCache(size=2)
    cache.prepare(lengths=[1])
    output = layer(
        mx.zeros((1, 2, 8)),
        mask=mx.array([[True, False]]),
        cache=cache,
    )
    mx.eval(output, cache.state)
    assert output.shape == (1, 2, 8)


def test_sharded_embedding_preserves_global_row_identity():
    embedding = ShardedEmbedding(num_embeddings=16, dims=4, parts=4)
    for shard_id, shard in enumerate(embedding.shards):
        rows = np.arange(shard_id * 4, shard_id * 4 + 4, dtype=np.float32)
        shard.weight = mx.array(np.repeat(rows[:, None], 4, axis=1))
    ids = mx.array([[0, 3, 4, 9, 15]])
    output = embedding(ids)
    expected = np.repeat(
        np.array([[0, 3, 4, 9, 15]], dtype=np.float32)[..., None], 4, axis=-1
    )
    np.testing.assert_array_equal(np.array(output), expected)


def test_sharded_embedding_guards_and_empty_input():
    with pytest.raises(ValueError, match="divide evenly"):
        ShardedEmbedding(num_embeddings=15, dims=4, parts=4)
    embedding = ShardedEmbedding(num_embeddings=16, dims=4, parts=4)
    output = embedding(mx.array([], dtype=mx.int32).reshape(1, 0))
    assert output.shape == (1, 0, 4)
    assert qwen4_exp._is_prime(1) is False
    assert qwen4_exp._is_prime(2) is True


def test_ngram_multipliers_match_released_reference_constants():
    assert build_layer_multipliers(248320, 3, 0, 1234) == [
        23703573157769,
        20109073645365,
        8052911324071,
    ]


def _ple_args(**overrides):
    values = {
        "layer_types": ["linear_attention", "qwen_sparse_attention"],
        "ple_layer_ids": [1],
        "ple_embed_dim": 16,
        "ngram_vocab_size_base": 17,
        "make_ngram_vocab_size_divisible_by": 4,
        "split_ngram_parts": 4,
        "rope_parameters": {
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.5,
        },
    }
    values.update(overrides)
    return _args(**values)


def test_ngram_cache_matches_one_shot_across_request_chunks():
    args = _ple_args()
    embedding = NGramEmbedding(args, embedding_dim=16, ple_layer_index=0)
    one_shot = embedding.compute_ids(mx.array([[1, 2, 3, 4]]))

    cache = ArraysCache(size=4)
    first = embedding.compute_ids(mx.array([[1, 2]]), cache)
    second = embedding.compute_ids(mx.array([[3, 4]]), cache)
    mx.eval(one_shot, first, second, cache.state)
    np.testing.assert_array_equal(np.array(first), np.array(one_shot[:, :2]))
    np.testing.assert_array_equal(np.array(second), np.array(one_shot[:, 2:]))
    np.testing.assert_array_equal(np.array(cache[3]), np.array([[3, 4]]))


def test_ngram_context_resets_at_eos_boundary():
    args = _ple_args()
    embedding = NGramEmbedding(args, embedding_dim=16, ple_layer_index=0)
    with_history = embedding.compute_ids(mx.array([[7, 8, 31, 9]]))
    fresh_segment = embedding.compute_ids(mx.array([[9]]))
    mx.eval(with_history, fresh_segment)
    np.testing.assert_array_equal(
        np.array(with_history[:, -1]), np.array(fresh_segment[:, -1])
    )


def test_ngram_context_resets_at_every_declared_eos_boundary():
    args = _ple_args(eos_token_id=[31, 32])
    embedding = NGramEmbedding(args, embedding_dim=16, ple_layer_index=0)
    with_history = embedding.compute_ids(mx.array([[7, 8, 32, 9]]))
    fresh_segment = embedding.compute_ids(mx.array([[9]]))
    mx.eval(with_history, fresh_segment)
    np.testing.assert_array_equal(
        np.array(with_history[:, -1]), np.array(fresh_segment[:, -1])
    )


def test_ple_state_shapes_survive_cached_decode():
    args = _ple_args()
    ple = PLELayer(args, ple_layer_index=0)
    cache = ArraysCache(size=4)
    hidden = mx.zeros((1, 3, args.hc_count * args.hidden_size))
    output = ple(hidden, mx.array([[1, 2, 3]]), cache)
    mx.eval(output, cache.state)
    assert output.shape == hidden.shape
    assert cache[2].shape == (1, 9, args.hc_count * args.hidden_size)
    assert cache[3].shape == (1, 2)

    token_output = ple(
        mx.zeros((1, 1, args.hc_count * args.hidden_size)),
        mx.array([[4]]),
        cache,
    )
    mx.eval(token_output, cache.state)
    assert token_output.shape == (1, 1, args.hc_count * args.hidden_size)
    assert cache[2].shape == (1, 9, args.hc_count * args.hidden_size)
    np.testing.assert_array_equal(np.array(cache[3]), np.array([[3, 4]]))


def test_ple_right_padded_batch_caches_only_each_rows_valid_history():
    args = _ple_args()
    ple = PLELayer(args, ple_layer_index=0)
    batch_cache = ArraysCache(size=4)
    batch_cache.prepare(lengths=[3, 1])
    batch_ids = mx.array([[1, 2, 3], [7, 0, 0]])
    mask = mx.array([[True, True, True], [True, False, False]])
    batch_output = ple(
        mx.zeros((2, 3, args.hc_count * args.hidden_size)),
        batch_ids,
        batch_cache,
        mask,
    )

    single_cache = ArraysCache(size=4)
    single_output = ple(
        mx.zeros((1, 1, args.hc_count * args.hidden_size)),
        mx.array([[7]]),
        single_cache,
    )
    mx.eval(batch_output, single_output, batch_cache.state, single_cache.state)
    np.testing.assert_array_equal(np.array(batch_cache[3][1]), np.array([31, 7]))
    np.testing.assert_allclose(
        np.array(batch_cache[2][1]),
        np.array(single_cache[2][0]),
        rtol=1e-5,
        atol=1e-5,
    )


def test_qsa_cache_keeps_only_raw_ring_and_persistent_compressed_keys():
    cache = QSAIndexCache(compress_ratio=2)

    def transform(group, start):
        return group + start

    compressed = cache.update(mx.array([[[1.0], [3.0], [5.0], [7.0]]]), transform)
    mx.eval(compressed, cache.state)
    np.testing.assert_array_equal(np.array(compressed), np.array([[[2.0], [8.0]]]))
    assert cache.offset == 4
    assert cache.raw_ring.shape == (1, 2, 1)

    unchanged = cache.update(mx.array([[[9.0]]]), transform)
    mx.eval(unchanged, cache.state)
    np.testing.assert_array_equal(np.array(unchanged), np.array([[[2.0], [8.0]]]))
    np.testing.assert_array_equal(np.array(cache.raw_ring), np.array([[[9.0], [7.0]]]))
    assert cache.offset == 5
    assert cache.is_trimmable()

    restored = QSAIndexCache.from_state(cache.state, cache.meta_state)
    assert restored.offset == 5
    assert restored.compress_ratio == 2
    np.testing.assert_array_equal(
        np.array(restored.compressed_keys), np.array([[[2.0], [8.0]]])
    )


@pytest.mark.parametrize("length", [1, 4, 7, 8, 9])
def test_qsa_cache_vectorized_aligned_prefill_matches_scalar_update(length):
    values = mx.arange(length, dtype=mx.float32).reshape(1, length, 1)

    def transform(group, start):
        return group + start

    def transform_many(groups, starts):
        return groups + starts[None, :, None]

    scalar = QSAIndexCache(compress_ratio=4)
    vectorized = QSAIndexCache(compress_ratio=4)
    scalar.update(values, transform)
    vectorized.update(values, transform, transform_groups=transform_many)
    mx.eval(scalar.state, vectorized.state)

    assert scalar.meta_state == vectorized.meta_state
    np.testing.assert_array_equal(
        np.array(scalar.raw_ring), np.array(vectorized.raw_ring)
    )
    if scalar.compressed_keys is None:
        assert vectorized.compressed_keys is None
    else:
        np.testing.assert_array_equal(
            np.array(scalar.compressed_keys), np.array(vectorized.compressed_keys)
        )


def test_qsa_cache_vectorized_chunks_and_scalar_tail_keep_identical_state():
    def transform(group, start):
        return group + start

    def transform_many(groups, starts):
        return groups + starts[None, :, None]

    scalar = QSAIndexCache(compress_ratio=4)
    vectorized = QSAIndexCache(compress_ratio=4)
    # A small allocation step exercises initial allocation, reuse within the
    # existing capacity, and growth without constructing a synthetic 1K token
    # input solely for the production step=256 boundary.
    scalar.step = 4
    vectorized.step = 4
    for start, length in ((0, 8), (8, 8), (16, 8), (24, 7), (31, 1), (32, 5)):
        values = mx.arange(start, start + length, dtype=mx.float32).reshape(
            1, length, 1
        )
        scalar.update(values, transform)
        vectorized.update(values, transform, transform_groups=transform_many)
        mx.eval(scalar.state, vectorized.state)
        assert scalar.meta_state == vectorized.meta_state
        np.testing.assert_array_equal(
            np.array(scalar.raw_ring), np.array(vectorized.raw_ring)
        )
        np.testing.assert_array_equal(
            np.array(scalar.compressed_keys), np.array(vectorized.compressed_keys)
        )


def test_qsa_cache_materializes_vector_transform_before_persistent_write(monkeypatch):
    evaluated = []
    produced = []
    real_eval = mx.eval

    def recording_eval(*arrays):
        evaluated.append(arrays)
        return real_eval(*arrays)

    def transform(group, start):
        return group + start

    def transform_many(groups, starts):
        transformed = groups + starts[None, :, None]
        produced.append(transformed)
        return transformed

    monkeypatch.setattr(qwen4_exp_cache.mx, "eval", recording_eval)
    cache = QSAIndexCache(compress_ratio=2)
    cache.update(
        mx.arange(8, dtype=mx.float32).reshape(1, 8, 1),
        transform,
        transform_groups=transform_many,
    )

    assert len(evaluated) == 1
    assert evaluated[0][0] is produced[0]


def test_qsa_vectorized_cache_matches_architecture_reference():
    args = _args(
        indexer_budget=4,
        indexer_compress_ratio=2,
        rope_parameters={"rope_theta": 10_000_000, "partial_rotary_factor": 0.5},
    )
    attention = QSAAttention(args)
    prompt = mx.arange(9 * args.hidden_size, dtype=mx.float32).reshape(
        1, 9, args.hidden_size
    )
    projected = attention.indexer.index_qk_proj(prompt)
    query_width = args.indexer_n_heads * args.indexer_head_dim
    _, raw_keys = mx.split(projected, [query_width], axis=-1)
    raw_keys = raw_keys.reshape(1, 9, 1, args.indexer_head_dim).squeeze(2)
    pooled = mx.mean(
        raw_keys[:, :8, :].reshape(1, 4, 2, args.indexer_head_dim).astype(mx.float32),
        axis=2,
    ).astype(raw_keys.dtype)
    normalized = attention.indexer.k_layernorm(pooled)
    expected = apply_qwen4_exp_rope(
        normalized[:, None, :, :],
        mx.arange(0, 8, 2, dtype=mx.int64)[None, :],
        rotary_dim=attention.indexer.rotary_dim,
        base=attention.indexer.rope_theta,
    )[:, 0, :, :]
    mx.eval(expected, raw_keys)

    cache = QSAIndexCache(compress_ratio=2)
    attention.indexer(prompt, cache, physical_kv_length=9)
    mx.eval(expected, cache.state)

    assert cache._compressed_count == 4
    np.testing.assert_array_equal(
        np.array(cache.compressed_keys[:, :4, :]), np.array(expected)
    )
    np.testing.assert_array_equal(
        np.array(cache.raw_ring),
        np.array(mx.concatenate([raw_keys[:, 8:9, :], raw_keys[:, 7:8, :]], axis=1)),
    )


@pytest.mark.parametrize("length", [8, 9])
def test_qsa_cache_rewinds_recoverable_group_and_recomputes_divergence(length):
    def transform(group, start):
        return group + start

    original = QSAIndexCache(compress_ratio=4)
    values = np.arange(1, length + 1, dtype=np.float32)
    original.update(mx.array(values.reshape(1, -1, 1)), transform)
    assert original.trim(1) == 1
    original.update(mx.array([[[99.0]]]), transform)

    cold = QSAIndexCache(compress_ratio=4)
    expected_values = np.concatenate([values[:-1], np.array([99.0])])
    cold.update(mx.array(expected_values.reshape(1, -1, 1)), transform)
    mx.eval(original.state, cold.state)
    assert original.offset == cold.offset == length
    np.testing.assert_array_equal(np.array(original.state[1]), np.array(cold.state[1]))
    np.testing.assert_array_equal(np.array(original.raw_ring), np.array(cold.raw_ring))


def test_qsa_cache_refuses_rewind_beyond_retained_raw_group():
    cache = QSAIndexCache(compress_ratio=4)
    cache.update(
        mx.arange(9, dtype=mx.float32).reshape(1, 9, 1),
        lambda group, start: group + start,
    )
    assert cache.trim(2) == 0
    assert cache.offset == 9


def test_scheduler_rollback_preflights_qsa_cachelist_for_full_rejection():
    """A multi-token rejection cannot trim KV before QSA refuses it."""
    from rapid_mlx.cache_rollback import can_trim, trim_all

    kv = KVCache()
    keys = mx.arange(9, dtype=mx.float32).reshape(1, 1, 9, 1)
    kv.update_and_fetch(keys, -keys)
    qsa = QSAIndexCache(compress_ratio=4)
    qsa.update(
        mx.arange(9, dtype=mx.float32).reshape(1, 9, 1),
        lambda group, start: group + start,
    )
    cache = CacheList(kv, qsa)

    assert cache.is_trimmable()
    assert not can_trim(cache, 2)
    assert not trim_all([cache], 2)
    assert kv.offset == qsa.offset == 9

    assert can_trim(cache, 1)
    assert trim_all([cache], 1)
    assert kv.offset == qsa.offset == 8


def test_prompt_lookup_admits_qsa_snapshot_rollback_across_group():
    """QSA's verify snapshot admits the full PLD proposal at a boundary."""
    from rapid_mlx.spec_decode.mtp.generator import (
        _safe_prompt_lookup_draft_count,
    )

    kv = KVCache()
    keys = mx.arange(9, dtype=mx.float32).reshape(1, 1, 9, 1)
    kv.update_and_fetch(keys, -keys)
    qsa = QSAIndexCache(compress_ratio=4)
    qsa.update(
        mx.arange(9, dtype=mx.float32).reshape(1, 9, 1),
        lambda group, start: group + start,
    )
    cache = CacheList(kv, qsa)
    recurrent = Qwen4ExpStateCache(size=2)

    # At offset 9 the ordinary raw ring can undo one token, not two. Both QSA
    # and recurrent layers publish verify snapshots, so PLD may safely retain
    # the full proposal and transactionally select an accepted boundary later.
    assert _safe_prompt_lookup_draft_count([recurrent, cache], 2) == 2
    assert kv.offset == qsa.offset == 9


def test_qsa_speculative_snapshot_restores_cross_group_accepted_prefix():
    """A partial PLD rejection preserves only base + accepted QSA rows."""
    from rapid_mlx.cache_rollback import trim_all

    def transform(group, start):
        return group + start

    initial = mx.arange(9, dtype=mx.float32).reshape(1, 9, 1)
    verify = mx.array([[[90.0], [91.0], [92.0]]])
    qsa = QSAIndexCache(compress_ratio=4)
    qsa.update(initial, transform)
    kv = KVCache()
    kv.update_and_fetch(initial[:, None, :, :], -initial[:, None, :, :])

    qsa.update(verify, transform, record_rollback=True)
    kv.update_and_fetch(verify[:, None, :, :], -verify[:, None, :, :])
    assert qsa.offset == kv.offset == 12

    # Reject both drafts from [base, draft_1, draft_2], retaining base only.
    assert trim_all([CacheList(kv, qsa)], 2)
    assert qsa.offset == kv.offset == 10
    assert qsa.rollback_state is None

    cold = QSAIndexCache(compress_ratio=4)
    cold.update(mx.concatenate([initial, verify[:, :1]], axis=1), transform)
    mx.eval(qsa.state, cold.state)
    assert qsa._compressed_count == cold._compressed_count
    np.testing.assert_array_equal(np.array(qsa.raw_ring), np.array(cold.raw_ring))
    np.testing.assert_array_equal(np.array(qsa.state[1]), np.array(cold.state[1]))


def test_qsa_speculative_snapshot_rejects_padded_or_batched_verify():
    """Snapshots are deliberately limited to the audited single-row lane."""

    qsa = QSAIndexCache(compress_ratio=4, left_padding=[0, 0])
    raw = mx.zeros((2, 1, 1), dtype=mx.float32)

    with pytest.raises(ValueError, match="one unpadded request"):
        qsa.update(raw, lambda group, _start: group, record_rollback=True)


def test_qsa_speculative_snapshot_fails_closed_on_invalid_boundary():
    """Missing, incomplete, and impossible snapshot boundaries never trim."""

    qsa = QSAIndexCache(compress_ratio=4)
    with pytest.raises(AssertionError, match="no complete saved boundary"):
        qsa.restore_rollback(1, 2)

    raw = mx.arange(3, dtype=mx.float32).reshape(1, 3, 1)
    qsa.update(raw, lambda group, _start: group, record_rollback=True)
    assert qsa.trim(3) == 0
    with pytest.raises(AssertionError, match="invalid QSA rollback boundary"):
        qsa.restore_rollback(3, 3)


def test_qwen4_state_cache_implements_cache_rollback_contract():
    """``Qwen4ExpStateCache`` participates in the composite verify transaction.

    Layer B' of #2561: the draftless n-gram suffix path (and the composite
    ``cache_rollback`` transaction) rejected hybrid recurring layers because
    ``Qwen4ExpStateCache`` did not satisfy ``cache_rollback.can_trim``. It now
    exposes the same ``is_trimmable``/``can_trim``/``trim``/
    ``trim_checkpoint``/``restore_trim_checkpoint`` contract QSA already has,
    backed by the existing ``record_slot_snapshots``/``rollback_state``
    undo record. Only the spec-verify window is trimmable; the preflight and
    transactional restore must behave correctly.
    """
    from rapid_mlx.cache_rollback import can_advance, can_trim, trim_all

    recurrent = Qwen4ExpStateCache(size=2)

    # Not in a spec-verify window → nothing to roll back.
    assert not recurrent.is_trimmable()
    assert not can_trim(recurrent, 1)
    assert not can_advance(recurrent, 1)

    # Producer convention (``qwen4_exp.py`` ``record_slot_snapshots`` over
    # ``range(1, length)`` and the MTP generator's ``verify_size = k_len + 1``):
    # a 2-draft verify forward ``[committed, d_0, d_1]`` (L = 3) records L-1 = 2
    # boundaries — the state after position 1 and after position 2 — while the
    # live ``cache`` holds the state after all 3 tokens. Dropping ``n`` rejected
    # drafts keeps ``L - n`` tokens and must restore ``snapshots[L - n - 1]``.
    # Each boundary carries DISTINCT slot values so an off-by-one is caught.
    after1 = [
        mx.array([[1.0, 2.0]], dtype=mx.float32),
        mx.array([[3.0, 4.0]], dtype=mx.float32),
    ]
    after2 = [
        mx.array([[5.0, 6.0]], dtype=mx.float32),
        mx.array([[7.0, 8.0]], dtype=mx.float32),
    ]
    after3 = [
        mx.array([[9.0, 10.0]], dtype=mx.float32),
        mx.array([[11.0, 12.0]], dtype=mx.float32),
    ]
    recurrent.cache = list(after3)
    recurrent.record_slot_snapshots(0, [after1[0], after2[0]])
    recurrent.record_slot_snapshots(1, [after1[1], after2[1]], finalize=True)

    assert recurrent.is_trimmable()
    assert can_trim(recurrent, 1)
    assert can_trim(recurrent, 2)
    # Only the K = 2 drafts are droppable; the committed first token never is.
    assert not can_trim(recurrent, 3)
    assert can_advance(recurrent, 2)

    # Reject ONE draft → keep 2 tokens → the state after position 2, and the
    # undo record is consumed. The restored cache must MATCH that boundary
    # exactly, proving lossless rollback (not just a cleared record).
    assert trim_all([recurrent], 1)
    assert recurrent.rollback_state is None
    np.testing.assert_array_equal(np.array(recurrent.cache[0]), np.array(after2[0]))
    np.testing.assert_array_equal(np.array(recurrent.cache[1]), np.array(after2[1]))


def test_qwen4_state_cache_trim_matches_mtp_generator_restore():
    """``trim(n)`` must land on the same boundary as the MTP generator's call.

    ``spec_decode/mtp/generator.py`` rolls a Qwen4 cache back with
    ``restore_rollback(n_to_drop, verify_size=k_len + 1)``. The composite
    ``cache_rollback`` contract has no ``verify_size`` argument, so ``trim``
    must derive it from the undo record (``len(rollback_state) + 1``); passing
    ``len(rollback_state)`` (the QSA convention) lands one token too early and
    silently desynchronises the recurrent state from the trimmed KV cache.
    """
    k_len = 3
    boundaries = [
        [
            mx.array([[float(10 * position + 1)]], dtype=mx.float32),
            mx.array([[float(10 * position + 2)]], dtype=mx.float32),
        ]
        for position in range(1, k_len + 1)
    ]

    def fresh() -> Qwen4ExpStateCache:
        cache = Qwen4ExpStateCache(size=2)
        cache.record_slot_snapshots(0, [b[0] for b in boundaries])
        cache.record_slot_snapshots(1, [b[1] for b in boundaries], finalize=True)
        return cache

    for n_to_drop in range(1, k_len + 1):
        via_generator = fresh()
        via_generator.restore_rollback(n_to_drop, verify_size=k_len + 1)
        via_trim = fresh()
        assert via_trim.trim(n_to_drop) == n_to_drop
        for slot in range(2):
            np.testing.assert_array_equal(
                np.array(via_trim.cache[slot]), np.array(via_generator.cache[slot])
            )
        # Explicitly: keep = (k_len + 1) - n_to_drop tokens → boundary index keep-1.
        expected = boundaries[k_len - n_to_drop]
        np.testing.assert_array_equal(
            np.array(via_trim.cache[0]), np.array(expected[0])
        )

    # Dropping more than the K drafts is refused rather than aliased, and a
    # cache with no undo record (outside a verify window) refuses any trim.
    assert fresh().trim(k_len + 1) == 0
    assert Qwen4ExpStateCache(size=2).trim(1) == 0


def test_qwen4_state_cache_zero_trim_is_side_effect_free():
    """``trim(0)`` must not discard the verify undo record.

    A degenerate ``n=0`` trim previously passed ``can_trim`` and invoked
    ``restore_rollback``, rewriting ``cache`` to the last snapshot boundary and
    clearing ``rollback_state`` (throwing away the verify window) even though
    zero tokens were trimmed. ``can_trim(0)`` must be ``False`` so ``trim(0)``
    is a no-op that leaves cache and undo record untouched.
    """
    from rapid_mlx.cache_rollback import can_trim, trim_all

    recurrent = Qwen4ExpStateCache(size=2)
    b0 = [
        mx.array([[1.0, 2.0]], dtype=mx.float32),
        mx.array([[3.0, 4.0]], dtype=mx.float32),
    ]
    b1 = [
        mx.array([[5.0, 6.0]], dtype=mx.float32),
        mx.array([[7.0, 8.0]], dtype=mx.float32),
    ]
    recurrent.cache = [b1[0], b1[1]]
    recurrent.record_slot_snapshots(0, [b0[0], b1[0]])
    recurrent.record_slot_snapshots(1, [b0[1], b1[1]], finalize=True)

    assert not can_trim(recurrent, 0)
    # trim_all short-circuits n<=0 (returns True) without invoking any trim;
    # state must be left completely intact.
    assert trim_all([recurrent], 0)
    assert recurrent.rollback_state is not None
    assert len(recurrent.rollback_state) == 2
    np.testing.assert_array_equal(np.array(recurrent.cache[0]), np.array(b1[0]))
    np.testing.assert_array_equal(np.array(recurrent.cache[1]), np.array(b1[1]))


def test_qwen4_state_cache_rollback_full_rejection():
    """Rejecting every draft restores the state after the committed token."""
    from rapid_mlx.cache_rollback import trim_all

    recurrent = Qwen4ExpStateCache(size=2)
    after1 = [
        mx.array([[1.0, 2.0]], dtype=mx.float32),
        mx.array([[3.0, 4.0]], dtype=mx.float32),
    ]
    after2 = [
        mx.array([[5.0, 6.0]], dtype=mx.float32),
        mx.array([[7.0, 8.0]], dtype=mx.float32),
    ]
    after3 = [
        mx.array([[9.0, 10.0]], dtype=mx.float32),
        mx.array([[11.0, 12.0]], dtype=mx.float32),
    ]
    recurrent.cache = list(after3)
    recurrent.record_slot_snapshots(0, [after1[0], after2[0]])
    recurrent.record_slot_snapshots(1, [after1[1], after2[1]], finalize=True)

    # Reject both drafts → keep only the committed token → state after position 1.
    assert trim_all([recurrent], 2)
    assert recurrent.rollback_state is None
    np.testing.assert_array_equal(np.array(recurrent.cache[0]), np.array(after1[0]))
    np.testing.assert_array_equal(np.array(recurrent.cache[1]), np.array(after1[1]))


def test_qwen4_state_cache_rollback_via_composite_cache_list():
    """A QSA + recurrent composite now admits multi-token rollback losslessly.

    The suffix verify path preflights the WHOLE composite cache with
    ``cache_rollback.can_advance``/``trim_all``. Both leaves (QSA compressed
    keys and Qwen4 recurrent state) must roll back to the same committed
    boundary. This is the Layer B' precondition for opening the hybrid n-gram
    allowlist.
    """
    from rapid_mlx.cache_rollback import can_advance, trim_all

    def transform(group, start):
        return group + start

    initial = mx.arange(9, dtype=mx.float32).reshape(1, 9, 1)
    verify = mx.array([[[90.0], [91.0]]])

    qsa = QSAIndexCache(compress_ratio=4)
    qsa.update(initial, transform)
    # Verify forward of [base, d_0, d_1] with rollback captured.
    qsa.update(verify, transform, record_rollback=True)
    # The first rollback boundary is the committed prefix a rejected verify must
    # return to; capture it (as its own (offsets, counts, pending, raw_ring)
    # tuple) so the post-trim state can be compared against it exactly.
    qbase = qsa.rollback_state[0]

    recurrent = Qwen4ExpStateCache(size=2)
    # The QSA verify above published 2 boundaries (from a 2-token verify that
    # completed one extra compressed group), which supports dropping 1. The
    # recurrent cache saw the same [committed, d_0, d_1] forward, so its undo
    # record holds the state after position 1 and after position 2 (its live
    # ``cache`` is the state after position 3). Dropping one token must land on
    # ``after2``; DISTINCT per-boundary values catch a wrong restore.
    after1 = [
        mx.array([[1.0, 2.0]], dtype=mx.float32),
        mx.array([[3.0, 4.0]], dtype=mx.float32),
    ]
    after2 = [
        mx.array([[5.0, 6.0]], dtype=mx.float32),
        mx.array([[7.0, 8.0]], dtype=mx.float32),
    ]
    recurrent.cache = [
        mx.array([[9.0, 10.0]], dtype=mx.float32),
        mx.array([[11.0, 12.0]], dtype=mx.float32),
    ]
    recurrent.record_slot_snapshots(0, [after1[0], after2[0]])
    recurrent.record_slot_snapshots(1, [after1[1], after2[1]], finalize=True)

    composite = CacheList(qsa, recurrent)

    # Multi-token verify admissible now that BOTH leaves are trimmable.
    assert can_advance(composite, 1)
    # Reject the last draft → roll back both leaves by one to the base boundary.
    assert trim_all([composite], 1)
    assert qsa.rollback_state is None
    assert recurrent.rollback_state is None
    # QSA restored its committed-prefix (offsets, counts, pending, raw_ring)
    # boundary exactly, matching the rollback snapshot it was recorded from.
    (q_offsets, q_counts, q_pending, q_raw) = qbase
    assert qsa._offsets == list(q_offsets)
    assert qsa._compressed_counts == list(q_counts)
    assert qsa._pending_left_padding == list(q_pending)
    np.testing.assert_array_equal(np.array(qsa.raw_ring), np.array(q_raw))
    # …and the recurrent cache restored the state after the two kept tokens.
    np.testing.assert_array_equal(np.array(recurrent.cache[0]), np.array(after2[0]))
    np.testing.assert_array_equal(np.array(recurrent.cache[1]), np.array(after2[1]))


def test_qwen4_state_cache_transactional_restore_on_later_leaf_failure():
    """A failure mid-``trim_all`` atomically restores an already-trimmed leaf.

    ``trim_all`` checkpoints every leaf before trimming, then restores all of
    them if ANY leaf fails after an earlier trim already committed. Without
    this the earlier leaf would be left half-trimmed — breaking the lossless
    rollback contract. Force the failure in a later leaf and assert the
    recurrent cache returns to its exact pre-trim (verify) state, undo record
    intact.
    """
    from rapid_mlx.cache_rollback import trim_all

    class _FailingLeaf:
        def can_trim(self, n):
            return True

        def trim(self, n):
            raise RuntimeError("boom")

    recurrent = Qwen4ExpStateCache(size=2)
    rb0 = [
        mx.array([[1.0, 2.0]], dtype=mx.float32),
        mx.array([[3.0, 4.0]], dtype=mx.float32),
    ]
    rb1 = [
        mx.array([[5.0, 6.0]], dtype=mx.float32),
        mx.array([[7.0, 8.0]], dtype=mx.float32),
    ]
    # The verify advanced to boundary 1 and captured a 2-entry undo record.
    recurrent.cache = [rb1[0], rb1[1]]
    recurrent.record_slot_snapshots(0, [rb0[0], rb1[0]])
    recurrent.record_slot_snapshots(1, [rb0[1], rb1[1]], finalize=True)

    composite = CacheList(recurrent, _FailingLeaf())
    assert not trim_all([composite], 1)
    # Atomic: the earlier successful trim was rolled back, not left half-applied.
    assert recurrent.rollback_state is not None
    assert len(recurrent.rollback_state) == 2
    np.testing.assert_array_equal(np.array(recurrent.cache[0]), np.array(rb1[0]))
    np.testing.assert_array_equal(np.array(recurrent.cache[1]), np.array(rb1[1]))


def test_suffix_scheduler_falls_through_before_qsa_multitoken_verify():
    from rapid_mlx.scheduler import _install_suffix_decoding

    kv = KVCache()
    keys = mx.arange(9, dtype=mx.float32).reshape(1, 1, 9, 1)
    kv.update_and_fetch(keys, -keys)
    qsa = QSAIndexCache(compress_ratio=4)
    qsa.update(
        mx.arange(9, dtype=mx.float32).reshape(1, 9, 1),
        lambda group, start: group + start,
    )

    class GenerationBatch:
        _next_tokens = mx.array([7], dtype=mx.int32)
        uids = [11]
        logits_processors = []
        prompt_cache = [CacheList(kv, qsa)]
        tokens = [[]]
        model = None

        def __init__(self):
            self.original_calls = 0

        def _step(self):
            self.original_calls += 1
            return [7], []

        def next(self):
            return []

    class BatchGenerator:
        def __init__(self):
            self._generation_batch = GenerationBatch()

        def remove(self, _uids, return_prompt_caches=False):
            return {} if return_prompt_caches else None

    class TwoTokenDrafter:
        max_draft_tokens = 2

        def add_generated_token(self, _token):
            return None

        def get_draft(self):
            return [8, 9]

    batch_generator = BatchGenerator()
    _install_suffix_decoding(
        batch_generator,
        model=None,
        profile=None,
        max_draft=2,
        max_suffix_len=2,
        min_confidence=0.0,
        requests={},
        uid_to_request_id={},
    )
    generation_batch = batch_generator._generation_batch
    generation_batch._suffix_drafters[11] = TwoTokenDrafter()

    assert generation_batch._step() == ([7], [])
    assert generation_batch.original_calls == 1
    assert generation_batch._suffix_stats["ft_non_trimmable_cache"] == 1
    assert kv.offset == qsa.offset == 9


def test_qsa_attention_prefill_and_decode_keep_both_cache_owners_aligned():
    args = _args(
        indexer_budget=2,
        indexer_compress_ratio=2,
        rope_parameters={"rope_theta": 10_000_000, "partial_rotary_factor": 0.5},
    )
    attention = QSAAttention(args)
    cache = CacheList(KVCache(), QSAIndexCache(compress_ratio=2))
    prompt = mx.zeros((1, 5, args.hidden_size))
    prompt_output = attention(prompt, cache)
    mx.eval(prompt_output, cache.state)
    assert prompt_output.shape == (1, 5, args.hidden_size)
    assert cache[0].offset == 5
    assert cache[1].offset == 5
    assert cache[1]._compressed_count == 2

    token_output = attention(mx.zeros((1, 1, args.hidden_size)), cache)
    mx.eval(token_output, cache.state)
    assert token_output.shape == (1, 1, args.hidden_size)
    assert cache[0].offset == 6
    assert cache[1].offset == 6
    assert cache[1]._compressed_count == 3


def test_qsa_attention_uses_reference_dense_path_below_sparse_budget(monkeypatch):
    args = _args(
        indexer_budget=8,
        indexer_compress_ratio=2,
        rope_parameters={"rope_theta": 10_000_000, "partial_rotary_factor": 0.5},
    )
    attention = QSAAttention(args)
    cache = CacheList(KVCache(), QSAIndexCache(compress_ratio=2))
    observed = []

    def fake_attention(queries, keys, values, *, cache, scale, mask):
        observed.append(mask)
        return mx.zeros_like(queries)

    monkeypatch.setattr(
        "rapid_mlx.models.qwen4_exp.scaled_dot_product_attention",
        fake_attention,
    )
    output = attention(mx.zeros((1, 5, args.hidden_size)), cache)
    mx.eval(output, cache.state)

    assert observed == ["causal"]
    assert cache[0].offset == cache[1].offset == 5


def test_qsa_vectorized_mask_preserves_budget_tail_and_causality():
    args = _args(indexer_budget=8, indexer_compress_ratio=2)
    selected = QSAIndexer(args)(
        mx.zeros((1, 65, args.hidden_size)),
        QSAIndexCache(compress_ratio=2),
        physical_kv_length=65,
    )
    assert selected is not None
    dense_mask = selected.dense_mask()
    mx.eval(dense_mask)
    mask = np.array(dense_mask[0, 0])

    expected_counts = []
    for position in range(65):
        complete = (position + 1) // 2
        tail = position + 1 - complete * 2
        expected_counts.append(min(complete, 4) * 2 + tail)
    np.testing.assert_array_equal(mask.sum(axis=-1), expected_counts)
    assert mask[0, 0]
    assert mask[-1, -1]
    assert not np.any(np.triu(mask, k=1))


def test_qsa_batch_prefill_builds_mask_before_kv_update(monkeypatch):
    args = _args(indexer_budget=8, indexer_compress_ratio=2)
    attention = QSAAttention(args)
    qsa = QSAIndexCache(compress_ratio=2)
    qsa.left_padding = mx.array([0])
    cache = CacheList(BatchKVCache([0]), qsa)
    observed = []

    def fake_attention(queries, keys, values, *, cache, scale, mask):
        observed.append((keys.shape[-2], mask.shape[-1]))
        return mx.zeros_like(queries)

    monkeypatch.setattr(
        "rapid_mlx.models.qwen4_exp.scaled_dot_product_attention",
        fake_attention,
    )
    output = attention(mx.zeros((1, 5, args.hidden_size)), cache)
    mx.eval(output, cache.state)
    assert observed == [(5, 5)]


def test_qsa_prefill_synthetic_singleton_cannot_enter_fast_rms_norm():
    args = _args(indexer_budget=8, indexer_compress_ratio=2)
    indexer = QSAIndexer(args)
    qwen4_exp.set_qwen4_fast_rmsnorm_mode(indexer, "fast_fp32")
    selected = indexer(
        mx.zeros((1, 65, args.hidden_size), dtype=mx.bfloat16),
        QSAIndexCache(compress_ratio=2),
        physical_kv_length=65,
    )
    assert selected is not None
    mx.eval(selected.token_indices, selected.valid)

    stats = qwen4_exp.qwen4_fast_rmsnorm_stats(indexer)
    assert stats["fast_calls"] == 0
    assert stats["declines"] > 0
    assert stats["decline_reasons"] == {"sequence_too_wide": stats["declines"]}


def test_scheduler_mid_prefill_restores_qsa_cachelist():
    """The live restore path recognizes the same vendored QSA side-cache."""
    from rapid_mlx.scheduler import Scheduler

    scheduler = Scheduler.__new__(Scheduler)
    kv = KVCache()
    values = mx.arange(20, dtype=mx.float32).reshape(1, 1, 5, 4)
    kv.update_and_fetch(values, -values)
    qsa = QSAIndexCache(compress_ratio=2)
    qsa.update(
        mx.arange(20, dtype=mx.float32).reshape(1, 5, 4),
        lambda group, start: group + start,
    )
    original = CacheList(kv, qsa)

    restored = scheduler._reconstruct_cache_from_states(
        [
            {
                "state": original.state,
                "meta_state": original.meta_state,
                "class_ref": CacheList,
            }
        ]
    )

    assert restored is not None
    restored_qsa = restored[0].caches[1]
    assert isinstance(restored_qsa, QSAIndexCache)
    assert restored_qsa.offset == qsa.offset
    np.testing.assert_array_equal(
        np.array(restored_qsa.state[1]), np.array(qsa.state[1])
    )

    malformed = scheduler._reconstruct_cache_from_states(
        [
            {
                "state": original.state,
                "meta_state": ("missing-nested-metadata",),
                "class_ref": CacheList,
            }
        ]
    )
    assert malformed is None


def test_qsa_sparse_scores_use_one_reference_batched_matmul(monkeypatch):
    args = _args(
        indexer_budget=2,
        indexer_compress_ratio=2,
        rope_parameters={"rope_theta": 10_000_000, "partial_rotary_factor": 0.5},
    )
    indexer = QSAIndexer(args)
    cache = QSAIndexCache(compress_ratio=2)
    original = qwen4_exp.mx.matmul
    shapes = []

    def record_matmul(left, right):
        shapes.append((left.shape, right.shape))
        return original(left, right)

    monkeypatch.setattr(qwen4_exp.mx, "matmul", record_matmul)
    selected = indexer(
        mx.zeros((1, 6, args.hidden_size), dtype=mx.bfloat16),
        cache,
        physical_kv_length=6,
    )
    assert selected is not None
    mx.eval(selected.token_indices, selected.valid)
    assert shapes == [
        (
            (args.indexer_n_heads, 6, args.indexer_head_dim),
            (args.indexer_head_dim, 3),
        )
    ]
    assert qwen4_exp.qwen4_qsa_stage1_stats(indexer) == {
        "route_constructions": 0,
        "declines": 1,
        "decline_reasons": {"disabled": 1},
    }


def test_qsa_stage1_route_bypasses_reference_matmul(monkeypatch):
    args = _args(
        indexer_budget=2,
        indexer_compress_ratio=2,
        rope_parameters={"rope_theta": 10_000_000, "partial_rotary_factor": 0.5},
    )
    indexer = QSAIndexer(args)
    cache = QSAIndexCache(compress_ratio=2)
    observed = []

    monkeypatch.setattr(qwen4_exp, "qsa_stage1_decline_reason", lambda *a, **k: None)
    monkeypatch.setattr(qwen4_exp, "qsa_stage1_supported", lambda *a, **k: True)

    def fake_select(query, pooled, positions, *, block_topk, compress_ratio):
        observed.append(
            (query.shape, pooled.shape, positions.shape, block_topk, compress_ratio)
        )
        return mx.zeros((1, query.shape[1], block_topk), dtype=mx.uint32)

    monkeypatch.setattr(qwen4_exp, "qsa_stage1_select", fake_select)
    monkeypatch.setattr(
        qwen4_exp.mx,
        "matmul",
        lambda *a, **k: pytest.fail("eager score matmul must not run"),
    )
    selected = indexer(
        mx.zeros((1, 6, args.hidden_size), dtype=mx.bfloat16),
        cache,
        physical_kv_length=6,
    )
    assert selected is not None
    mx.eval(selected.token_indices, selected.valid)
    assert observed == [
        ((1, 6, 2, args.indexer_head_dim), (1, 3, args.indexer_head_dim), (1, 6), 1, 2)
    ]
    assert indexer.stage1_route_constructions == 1
    assert indexer.stage1_declines == 0
    assert qwen4_exp.qwen4_qsa_stage1_stats(indexer) == {
        "route_constructions": 1,
        "declines": 0,
        "decline_reasons": {},
    }


def test_qsa_stage1_unsupported_layout_falls_back_and_records_reason(monkeypatch):
    args = _args(
        indexer_budget=2,
        indexer_compress_ratio=2,
        rope_parameters={"rope_theta": 10_000_000, "partial_rotary_factor": 0.5},
    )
    indexer = QSAIndexer(args)
    cache = QSAIndexCache(compress_ratio=2)
    monkeypatch.setattr(qwen4_exp, "qsa_stage1_decline_reason", lambda *a, **k: None)
    monkeypatch.setattr(qwen4_exp, "qsa_stage1_supported", lambda *a, **k: False)

    selected = indexer(
        mx.zeros((1, 6, args.hidden_size), dtype=mx.bfloat16),
        cache,
        physical_kv_length=6,
    )
    assert selected is not None
    mx.eval(selected.token_indices, selected.valid)
    assert qwen4_exp.qwen4_qsa_stage1_stats(indexer) == {
        "route_constructions": 0,
        "declines": 1,
        "decline_reasons": {"unsupported layout": 1},
    }


def test_qsa_indexer_fail_closed_internal_invariants():
    args = _args(indexer_budget=8, indexer_compress_ratio=2)
    indexer = QSAIndexer(args)
    indexer.num_kv_heads = 2
    indexer.index_qk_proj = qwen4_exp.nn.Linear(
        args.hidden_size,
        indexer.num_heads * indexer.head_dim + 2 * indexer.head_dim,
        bias=False,
    )
    with pytest.raises(ValueError, match="one indexer KV head"):
        indexer(
            mx.zeros((1, 2, args.hidden_size)),
            QSAIndexCache(compress_ratio=2),
            physical_kv_length=2,
        )

    inconsistent = QSAIndexer(args)
    inconsistent.block_topk = 1
    inconsistent_cache = QSAIndexCache(compress_ratio=2)
    inconsistent_cache._offsets = [4]
    inconsistent_cache._compressed_counts = [1]
    inconsistent_cache.raw_ring = mx.zeros((1, 2, args.indexer_head_dim))
    with pytest.raises(RuntimeError, match="selection was not materialized"):
        inconsistent(
            mx.zeros((1, 1, args.hidden_size)),
            inconsistent_cache,
            physical_kv_length=5,
        )


def test_qsa_cache_uses_standard_batch_lifecycle_without_rebuilding_history():
    def transform(group, start):
        return group + start

    first = QSAIndexCache(compress_ratio=2)
    second = QSAIndexCache(compress_ratio=2)
    first.update(mx.array([[[1.0], [3.0], [5.0]]]), transform)
    second.update(mx.array([[[2.0], [4.0], [6.0], [8.0], [10.0]]]), transform)

    batch = QSAIndexCache.merge([first, second])
    assert isinstance(batch, ArraysCache)
    assert batch._offsets == [3, 5]
    assert batch._compressed_counts == [1, 2]
    np.testing.assert_array_equal(np.array(batch.left_padding), np.array([2, 0]))

    batch.update(mx.array([[[7.0]], [[12.0]]]), transform)
    mx.eval(batch.state)
    assert batch._offsets == [4, 6]
    assert batch._compressed_counts == [2, 3]

    extracted = batch.extract(0)
    assert extracted.offset == 4
    np.testing.assert_array_equal(
        np.array(extracted.compressed_keys[:, :2]), np.array([[[2.0], [8.0]]])
    )

    batch.filter(mx.array([1]))
    assert batch._offsets == [6]
    np.testing.assert_array_equal(np.array(batch.left_padding), np.array([0]))
    batch.extend(QSAIndexCache.merge([extracted]))
    assert batch._offsets == [6, 4]
    np.testing.assert_array_equal(np.array(batch.left_padding), np.array([0, 2]))


def test_qsa_cache_skips_right_padding_and_preserves_physical_alignment():
    cache = QSAIndexCache(compress_ratio=2)
    # This is the same adoption seam used by mlx-lm's _make_cache for an
    # ArraysCache subclass.
    cache.left_padding = mx.array([0, 0])
    cache.prepare(lengths=[3, 1], right_padding=[0, 2])
    cache.update(
        mx.array(
            [
                [[1.0], [3.0], [5.0]],
                [[7.0], [99.0], [99.0]],
            ]
        ),
        lambda group, start: group + start,
    )
    assert cache._offsets == [3, 1]
    assert cache._compressed_counts == [1, 0]
    cache.finalize()
    np.testing.assert_array_equal(np.array(cache.left_padding), np.array([0, 2]))


def test_qsa_cache_skips_fresh_batch_left_padding():
    cache = QSAIndexCache(compress_ratio=2)
    cache.left_padding = mx.array([2, 0])
    cache.update(
        mx.array(
            [
                [[99.0], [99.0], [1.0], [3.0], [5.0]],
                [[2.0], [4.0], [6.0], [8.0], [10.0]],
            ]
        ),
        lambda group, start: group + start,
    )
    mx.eval(cache.state)
    assert cache._offsets == [3, 5]
    assert cache._compressed_counts == [1, 2]
    np.testing.assert_array_equal(
        np.array(cache.compressed_keys[0, :1]), np.array([[2.0]])
    )


def test_qsa_attention_continuous_batch_decode_matches_cache_lengths():
    args = _args(
        indexer_budget=2,
        indexer_compress_ratio=2,
        rope_parameters={"rope_theta": 10_000_000, "partial_rotary_factor": 0.5},
    )
    attention = QSAAttention(args)
    caches = []
    for length in (3, 5):
        cache = CacheList(KVCache(), QSAIndexCache(compress_ratio=2))
        output = attention(mx.zeros((1, length, args.hidden_size)), cache)
        mx.eval(output, cache.state)
        caches.append(cache)

    batch_cache = CacheList.merge(caches)
    output = attention(mx.zeros((2, 1, args.hidden_size)), batch_cache)
    mx.eval(output, batch_cache.state)
    assert output.shape == (2, 1, args.hidden_size)
    np.testing.assert_array_equal(np.array(batch_cache[0].offset), np.array([4, 6]))
    np.testing.assert_array_equal(np.array(batch_cache[1].offset), np.array([4, 6]))


def _qsa_filter_decode_divergence(lengths, keep, steps=8):
    """Largest difference between rows kept by filter and the same rows extracted."""

    mx.random.seed(0)
    args = _args(
        indexer_budget=2,
        indexer_compress_ratio=2,
        rope_parameters={"rope_theta": 10_000_000, "partial_rotary_factor": 0.5},
    )
    attention = QSAAttention(args)
    caches = []
    for length in lengths:
        cache = CacheList(KVCache(), QSAIndexCache(compress_ratio=2))
        output = attention(mx.random.normal((1, length, args.hidden_size)), cache)
        mx.eval(output, cache.state)
        caches.append(cache)

    filtered = CacheList.merge(caches)
    singles = [filtered.extract(index) for index in keep]
    filtered.filter(mx.array(keep))
    np.testing.assert_array_equal(
        np.array(filtered[1].left_padding), np.array(filtered[0].left_padding)
    )

    worst = 0.0
    for _ in range(steps):
        step = mx.random.normal((len(keep), 1, args.hidden_size))
        batched = attention(step, filtered)
        alone = [
            attention(step[row : row + 1], single) for row, single in enumerate(singles)
        ]
        mx.eval(batched, alone, filtered.state, [single.state for single in singles])
        for row, single_output in enumerate(alone):
            worst = max(
                worst,
                float(mx.abs(batched[row : row + 1] - single_output).max().item()),
            )
    return worst, filtered


@pytest.mark.parametrize("lengths", [(3, 5), (9, 40), (40, 9)])
def test_qsa_attention_filter_follows_kv_shift_when_shorter_row_stays(lengths):
    # The longer request finishes; the shorter one keeps decoding. The KV
    # cache drops the now-unneeded left padding, and the index cache must
    # follow, or the surviving request attends to the wrong tokens.
    keep = [0] if lengths[0] < lengths[1] else [1]
    worst, filtered = _qsa_filter_decode_divergence(lengths, keep)
    np.testing.assert_array_equal(np.array(filtered[1].left_padding), np.array([0]))
    assert worst == 0.0


def test_qsa_attention_filter_keeps_relative_padding_between_survivors():
    # Rows of 5 and 9 tokens survive a 20-token row: both lose the shared
    # 11 tokens of padding and keep the 4 that still separate them.
    worst, filtered = _qsa_filter_decode_divergence((5, 9, 20), [0, 1])
    np.testing.assert_array_equal(np.array(filtered[1].left_padding), np.array([4, 0]))
    assert worst < 1e-5


def test_qsa_attention_filter_leaves_padding_when_longest_row_stays():
    worst, filtered = _qsa_filter_decode_divergence((5, 9, 20), [0, 2])
    np.testing.assert_array_equal(np.array(filtered[1].left_padding), np.array([15, 0]))
    assert worst < 1e-5


@pytest.mark.parametrize(
    "prefill, steps, drops",
    [(12, 3, [1, 3]), (40, 3, [0, 3]), (40, 2, [2, 0]), (12, 3, [2, 2])],
)
def test_qsa_attention_matches_single_requests_after_ragged_rollback(
    monkeypatch, prefill, steps, drops
):
    # Speculative decoding rejects a different number of tokens per request.
    # The KV cache then rolls the rows that dropped more to the right; the
    # index cache must track that, or those rows attend to the wrong tokens.
    import mlx_lm.models.cache as cache_module

    from rapid_mlx.spec_decode.mtp import ragged_cache as ragged

    ops = ragged._DefaultArrayOps(cache_module)
    specs, classes = ragged._patch_specs(cache_module, None, QSAIndexCache, ops)
    for cls in classes:
        monkeypatch.setattr(cls, "_rapid_ragged_ops", ops, raising=False)
    monkeypatch.setattr(
        BatchKVCache, "_rapid_ragged_batch_kv_base", BatchKVCache, raising=False
    )
    for cls, name, function in specs:
        monkeypatch.setattr(cls, name, function, raising=False)

    mx.random.seed(0)
    args = _args(
        indexer_budget=4,
        indexer_compress_ratio=4,
        rope_parameters={"rope_theta": 10_000_000, "partial_rotary_factor": 0.5},
    )
    attention = QSAAttention(args)
    rows = len(drops)
    prompts = [mx.random.normal((1, prefill, args.hidden_size)) for _ in range(rows)]
    drafted = mx.random.normal((steps, rows, 1, args.hidden_size))
    later = mx.random.normal((8, rows, 1, args.hidden_size))

    def single(row, kept):
        cache = CacheList(KVCache(), QSAIndexCache(compress_ratio=4))
        mx.eval(attention(prompts[row], cache), cache.state)
        for step in range(kept):
            mx.eval(attention(drafted[step, row : row + 1], cache), cache.state)
        return cache

    batch = CacheList.merge([single(row, 0) for row in range(rows)])
    for step in range(steps):
        mx.eval(attention(drafted[step], batch), batch.state)
    ragged.trim_ragged_cache(batch, drops, verify_size=steps)
    np.testing.assert_array_equal(
        np.array(batch[1].left_padding), np.array(batch[0].left_padding)
    )

    singles = [single(row, steps - drops[row]) for row in range(rows)]
    worst = 0.0
    for step in later:
        batched = attention(step, batch)
        alone = [
            attention(step[row : row + 1], cache) for row, cache in enumerate(singles)
        ]
        mx.eval(batched, alone, batch.state, [cache.state for cache in singles])
        for row, output in enumerate(alone):
            worst = max(
                worst, float(mx.abs(batched[row : row + 1] - output).max().item())
            )
    assert worst < 1e-5


def test_qsa_attention_fresh_left_padded_batch_aligns_with_main_kv():
    args = _args(
        indexer_budget=2,
        indexer_compress_ratio=2,
        rope_parameters={"rope_theta": 10_000_000, "partial_rotary_factor": 0.5},
    )
    attention = QSAAttention(args)
    qsa = QSAIndexCache(compress_ratio=2)
    # mlx-lm adopts an ArraysCache subclass by assigning this metadata.
    qsa.left_padding = mx.array([2, 0])
    cache = CacheList(BatchKVCache([2, 0]), qsa)
    output = attention(mx.zeros((2, 5, args.hidden_size)), cache)
    mx.eval(output, cache.state)
    assert output.shape == (2, 5, args.hidden_size)
    np.testing.assert_array_equal(np.array(cache[0].offset), np.array([3, 5]))
    np.testing.assert_array_equal(np.array(cache[1].offset), np.array([3, 5]))


def test_complete_synthetic_text_model_prefill_and_decode():
    args = _ple_args()
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))
    cache = model.make_cache()
    prompt = mx.array([[1, 2, 3]])
    logits = model(prompt, cache=cache)
    mx.eval(logits, [layer.state for layer in cache])
    assert logits.shape == (1, 3, args.vocab_size)
    assert cache[0][0].shape == (1, 2, 20)
    assert cache[0][2].shape == (1, 9, args.hc_count * args.hidden_size)
    assert cache[1][0].offset == 3
    assert cache[1][1].offset == 3

    next_logits = model(mx.array([[4]]), cache=cache)
    mx.eval(next_logits, [layer.state for layer in cache])
    assert next_logits.shape == (1, 1, args.vocab_size)
    assert cache[1][0].offset == 4
    assert cache[1][1].offset == 4


def test_return_hidden_exposes_pre_final_mixer_multistream():
    args = _ple_args()
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))
    logits, hidden = model(mx.array([[1, 2, 3]]), return_hidden=True)
    mx.eval(logits, hidden)

    assert logits.shape == (1, 3, args.vocab_size)
    assert hidden.shape == (1, 3, args.hc_count * args.hidden_size)


def test_speculative_reject_restores_gdn_ple_and_qsa_state():
    args = _ple_args()
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))
    baseline_cache = model.make_cache()
    verify_cache = model.make_cache()
    prompt = mx.array([[1, 2, 3]])
    mx.eval(model(prompt, cache=baseline_cache), model(prompt, cache=verify_cache))

    mx.eval(model(mx.array([[4]]), cache=baseline_cache))
    baseline_logits = model(mx.array([[6]]), cache=baseline_cache)

    verify_logits, verify_hidden = model(
        mx.array([[4, 5]]),
        cache=verify_cache,
        return_hidden=True,
        n_confirmed=1,
    )
    mx.eval(verify_logits, verify_hidden)
    for layer_cache in verify_cache:
        if isinstance(layer_cache, Qwen4ExpStateCache):
            layer_cache.restore_rollback(1, 2)
        elif layer_cache.is_trimmable():
            assert layer_cache.trim(1) == 1
    restored_logits = model(mx.array([[6]]), cache=verify_cache)
    mx.eval(
        baseline_logits,
        restored_logits,
        [cache.state for cache in baseline_cache],
        [cache.state for cache in verify_cache],
    )

    np.testing.assert_array_equal(
        np.array(mx.argmax(restored_logits, axis=-1)),
        np.array(mx.argmax(baseline_logits, axis=-1)),
    )
    np.testing.assert_allclose(
        np.array(restored_logits), np.array(baseline_logits), rtol=1e-5, atol=1e-6
    )
    for baseline, restored in zip(baseline_cache, verify_cache):
        if isinstance(baseline, Qwen4ExpStateCache):
            for expected, actual in zip(baseline.state, restored.state):
                np.testing.assert_allclose(
                    np.array(actual), np.array(expected), rtol=1e-5, atol=1e-6
                )
        else:
            assert baseline[0].offset == restored[0].offset
            assert baseline[1].offset == restored[1].offset


def test_qsa_snapshots_only_multi_token_verify_windows():
    """Ordinary K=1 MTP pays no QSA snapshot cost; PLD K>1 does."""
    args = _ple_args()
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))
    k1_cache = model.make_cache()
    pld_cache = model.make_cache()
    prompt = mx.array([[1, 2, 3]])
    mx.eval(model(prompt, cache=k1_cache), model(prompt, cache=pld_cache))

    mx.eval(model(mx.array([[4, 5]]), cache=k1_cache, n_confirmed=1))
    mx.eval(model(mx.array([[4, 5, 6]]), cache=pld_cache, n_confirmed=2))

    k1_qsa = next(cache[1] for cache in k1_cache if isinstance(cache, CacheList))
    pld_qsa = next(cache[1] for cache in pld_cache if isinstance(cache, CacheList))
    assert k1_qsa.rollback_state is None
    assert pld_qsa.rollback_state is not None
    assert len(pld_qsa.rollback_state) == 3


def test_qwen4_state_cache_restores_atomic_slot_boundary():
    cache = Qwen4ExpStateCache(size=2)
    cache.cache = [mx.array([1]), mx.array([2])]
    cache.record_slot_snapshots(0, [mx.array([1])])
    cache.record_slot_snapshots(1, [mx.array([2])], finalize=True)
    cache.cache = [mx.array([3]), mx.array([4])]
    cache.restore_rollback(1, 2)
    np.testing.assert_array_equal(np.array(cache.cache[0]), np.array([1]))
    np.testing.assert_array_equal(np.array(cache.cache[1]), np.array([2]))


def test_qwen4_state_cache_preserves_type_across_prefix_cache_lifecycle(tmp_path):
    """A cache hit must retain the rollback API required by native MTP."""
    from rapid_mlx.memory_cache import (
        MemoryAwarePrefixCache,
        MemoryCacheConfig,
        _load_prompt_cache_compat,
        _save_prompt_cache_compat,
    )
    from rapid_mlx.scheduler import Scheduler

    first = Qwen4ExpStateCache(size=2)
    first.cache = [mx.array([[1.0]]), mx.array([[2.0]])]
    second = Qwen4ExpStateCache(size=2)
    second.cache = [mx.array([[3.0]]), mx.array([[4.0]])]

    batched = Qwen4ExpStateCache.merge([first, second])
    batched.left_padding = mx.array([0, 3])
    batched.lengths = mx.array([5, 2])
    extracted = batched.extract(0)
    assert isinstance(extracted, Qwen4ExpStateCache)
    np.testing.assert_array_equal(np.array(extracted.left_padding), np.array([0]))
    np.testing.assert_array_equal(np.array(extracted.lengths), np.array([5]))
    extracted.record_slot_snapshots(0, [mx.array([1.0])])
    extracted.record_slot_snapshots(1, [mx.array([2.0])], finalize=True)
    extracted.rollback_state = None

    memory_cache = MemoryAwarePrefixCache(
        model=object(),
        config=MemoryCacheConfig(
            max_memory_mb=64,
            max_entries=4,
            hybrid_reuse_max_entries=4,
        ),
    )
    assert memory_cache.store([1, 2], [extracted])
    fetched, remaining = memory_cache.fetch([1, 2, 3])
    assert remaining == [3]
    assert fetched is not None
    assert isinstance(fetched[0], Qwen4ExpStateCache)

    scheduler = Scheduler.__new__(Scheduler)
    states = scheduler._extract_cache_states(fetched)
    reconstructed = scheduler._reconstruct_cache_from_states(states)
    assert reconstructed is not None
    assert isinstance(reconstructed[0], Qwen4ExpStateCache)

    path = tmp_path / "qwen4-state.safetensors"
    _save_prompt_cache_compat(str(path), reconstructed, metadata={})
    persisted = _load_prompt_cache_compat(str(path))
    assert isinstance(persisted[0], Qwen4ExpStateCache)
    persisted[0].record_slot_snapshots(0, [mx.array([1.0])])
    persisted[0].record_slot_snapshots(1, [mx.array([2.0])], finalize=True)


def test_qwen4_state_cache_rejects_incomplete_or_invalid_boundaries():
    cache = Qwen4ExpStateCache(size=2)
    cache.cache = [mx.array([1]), mx.array([2])]

    cache.record_slot_snapshots(0, [])
    cache.record_slot_snapshots(0, [mx.array([1])])
    with pytest.raises(AssertionError, match="every state slot"):
        cache.record_slot_snapshots(0, [mx.array([1])], finalize=True)

    cache._rollback_slots = None
    cache.record_slot_snapshots(0, [mx.array([1])])
    with pytest.raises(AssertionError, match="lengths diverged"):
        cache.record_slot_snapshots(
            1,
            [mx.array([2]), mx.array([3])],
            finalize=True,
        )

    cache.rollback_state = None
    with pytest.raises(AssertionError, match="no saved boundary"):
        cache.restore_rollback(1, 2)

    cache.rollback_state = [[mx.array([1]), mx.array([2])]]
    with pytest.raises(AssertionError, match="invalid Qwen4 rollback boundary"):
        cache.restore_rollback(0, 2)


def test_qwen4_verify_block_matches_tokenwise_forward():
    # Keep this numerical parity check independent of random allocations made
    # by earlier Metal tests in the full suite.
    mx.random.seed(0)
    args = _ple_args()
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))
    block_cache = model.make_cache()
    step_cache = model.make_cache()
    prompt = mx.array([[1, 2, 3]])
    mx.eval(model(prompt, cache=block_cache), model(prompt, cache=step_cache))

    verify = mx.array([[4, 5, 6]])
    block_logits = model(verify, cache=block_cache)
    step_logits = mx.concatenate(
        [model(verify[:, i : i + 1], cache=step_cache) for i in range(3)],
        axis=1,
    )
    mx.eval(block_logits, step_logits)
    np.testing.assert_array_equal(
        np.array(mx.argmax(block_logits, axis=-1)),
        np.array(mx.argmax(step_logits, axis=-1)),
    )
    np.testing.assert_allclose(
        np.array(block_logits), np.array(step_logits), rtol=1e-5, atol=2e-7
    )


@pytest.mark.parametrize("max_k", [1, 2])
def test_qwen4_mtp_target_verify_matches_forced_greedy_oracle(monkeypatch, max_k):
    import importlib

    import mlx.nn as nn
    from mlx_lm.generate import generate_step

    from rapid_mlx.spec_decode.mtp import MTPAcceptCounter, dispatch_mtp_inject
    from rapid_mlx.spec_decode.mtp.generator import mtp_generate_step

    # Earlier executor tests may leave MLX's process-global default tagged to
    # a worker-owned stream. Rebind this real-device test to the current
    # thread before its random model parameters are allocated.
    current_stream = mx.new_stream(mx.default_device())
    mx.set_default_stream(current_stream)
    importlib.import_module("mlx_lm.generate").generation_stream = current_stream
    args = _ple_args()
    args.mtp_num_hidden_layers = 1
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))
    prompt = mx.array([1, 2, 3], dtype=mx.uint32)

    def force_successor(tokens, logits):
        """Give every position a unique, architecture-independent argmax."""
        successor = (tokens[-1] + 1) % logits.shape[-1]
        vocabulary = mx.arange(logits.shape[-1], dtype=successor.dtype)
        return mx.where(vocabulary == successor, mx.zeros_like(logits), -mx.inf)

    baseline = [
        int(token)
        for token, _ in generate_step(
            prompt,
            model,
            max_tokens=12,
            logits_processors=[force_successor],
        )
    ]
    assert baseline == list(range(4, 16))

    monkeypatch.setattr(nn, "quantize", lambda *_args, **_kwargs: None)
    assert dispatch_mtp_inject(model, "qwen4_exp", allow_random_init=True) is True
    runs = []
    for _ in range(2):
        counter = MTPAcceptCounter()
        runs.append(
            [
                int(token)
                for token, _logprobs, _draft in mtp_generate_step(
                    prompt,
                    model.language_model,
                    max_tokens=12,
                    max_k=max_k,
                    disable_auto_k=True,
                    accept_counter=counter,
                    logits_processors=[force_successor],
                )
            ]
        )
        assert counter.snapshot().attempts > 0

    # The successor oracle removes architecture-dependent near-tied logits, so
    # both speculative depths must retain tokenwise greedy identity as well as
    # repeatability. Independent block-vs-token and rollback tests cover the
    # underlying state transitions with unmodified model logits.
    assert runs[0] == runs[1]
    assert runs[0] == baseline


def test_qwen4_native_mtp_dispatch_attaches_synthetic_head(monkeypatch):
    import mlx.nn as nn

    from rapid_mlx.spec_decode.mtp import dispatch_mtp_inject, dispatch_mtp_validate
    from rapid_mlx.spec_decode.mtp.dispatch import (
        _MTP_INJECT_DISPATCH,
        _MTP_VALIDATE_DISPATCH,
    )

    args = _ple_args(tie_word_embeddings=True)
    args.mtp_num_hidden_layers = 1
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))
    # The tiny fixture's hidden width is below a production q4 group. Weight
    # quantization is separately covered by the real checkpoint experiment;
    # this unit test exercises dispatch and protocol attachment only.
    monkeypatch.setattr(nn, "quantize", lambda *_args, **_kwargs: None)

    assert _MTP_INJECT_DISPATCH["qwen4_exp"] == (
        "rapid_mlx.spec_decode.mtp.qwen4_exp_inject",
        "inject_qwen4_exp_mtp_support",
    )
    assert _MTP_VALIDATE_DISPATCH["qwen4_exp"] == (
        "rapid_mlx.spec_decode.mtp.qwen4_exp_inject",
        "validate_qwen4_exp_mtp_support",
    )
    assert dispatch_mtp_inject(model, "qwen4_exp", allow_random_init=True) is True
    assert dispatch_mtp_validate(model, "qwen4_exp") is True
    assert model.mtp_max_speculative_tokens == 2

    inner = model.language_model
    cache = inner.make_mtp_cache()
    logits, hidden = inner(
        mx.array([[1]]), cache=inner.make_cache(), return_hidden=True
    )
    mtp_logits = inner.mtp_forward(hidden, mx.array([[2]]), cache)
    mx.eval(logits, mtp_logits)
    assert mtp_logits.shape == (1, 1, args.vocab_size)


def test_qwen4_mtp_checkpoint_file_discovery_and_weight_sanitize(tmp_path):
    from rapid_mlx.spec_decode.mtp import qwen4_exp_inject as inject

    direct = tmp_path / "direct.safetensors"
    direct.touch()
    assert inject._mtp_weight_files(direct) == [direct]

    with pytest.raises(FileNotFoundError, match="does not exist"):
        inject._mtp_weight_files(tmp_path / "missing")

    indexed = tmp_path / "indexed"
    indexed.mkdir()
    (indexed / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "mtp.a": "b.safetensors",
                    "mtp.b": "a.safetensors",
                    "model.c": "ignored.safetensors",
                }
            }
        )
    )
    assert inject._mtp_weight_files(indexed) == [
        indexed / "a.safetensors",
        indexed / "b.safetensors",
    ]

    single = tmp_path / "single"
    single.mkdir()
    (single / "model.safetensors").touch()
    assert inject._mtp_weight_files(single) == [single / "model.safetensors"]

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match=r"No safetensors containing mtp\.\*"):
        inject._mtp_weight_files(empty)

    gate_up = mx.arange(16).reshape(2, 4, 2)
    down = mx.ones((2, 2, 2))
    sanitized = inject._sanitize_mtp_weights(
        {
            "model.ignored": mx.zeros((1,)),
            "mtp.layers.0.mlp.experts.gate_up_proj": gate_up,
            "mtp.layers.0.mlp.experts.gate_up_proj.unknown": gate_up,
            "mtp.layers.0.mlp.experts.down_proj": down,
            "mtp.layers.0.keep": mx.ones((1,)),
        }
    )
    assert set(sanitized) == {
        "layers.0.mlp.switch_mlp.gate_proj.weight",
        "layers.0.mlp.switch_mlp.up_proj.weight",
        "layers.0.mlp.experts.gate_up_proj.unknown",
        "layers.0.mlp.switch_mlp.down_proj.weight",
        "layers.0.keep",
    }
    np.testing.assert_array_equal(
        np.asarray(sanitized["layers.0.mlp.switch_mlp.gate_proj.weight"]),
        np.asarray(gate_up[..., :2, :]),
    )


def test_qwen4_mtp_quantization_predicate_delegates_only_quantizable_modules(
    monkeypatch,
):
    import mlx.nn as nn

    from rapid_mlx.spec_decode.mtp import qwen4_exp_inject as inject

    args = _ple_args()
    args.mtp_num_hidden_layers = 1
    inner = Model(
        ModelArgs(model_type="qwen4_exp", text_config=asdict(args))
    ).language_model
    observed = []

    class Quantizable:
        to_quantized = object()

    def fake_quantize(_model, *, class_predicate, **_kwargs):
        observed.append(class_predicate("plain", object()))
        observed.append(class_predicate("quantized", Quantizable()))

    monkeypatch.setattr(nn, "quantize", fake_quantize)
    inject._build_mtp(inner)
    assert observed == [False, True]


def test_qwen4_mtp_inject_loads_complete_local_tensor_contract(tmp_path, monkeypatch):
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from rapid_mlx.spec_decode.mtp import qwen4_exp_inject as inject

    args = _ple_args()
    args.mtp_num_hidden_layers = 1
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))
    model.sanitize(dict(tree_flatten(model.parameters())))
    monkeypatch.setattr(nn, "quantize", lambda *_args, **_kwargs: None)
    expected_mtp = inject._build_mtp(model.language_model)
    checkpoint = tmp_path / "mtp.safetensors"
    mx.save_safetensors(
        str(checkpoint),
        {f"mtp.{key}": value for key, value in tree_flatten(expected_mtp.parameters())},
    )

    assert inject.inject_qwen4_exp_mtp_support(model, mtp_sidecar=checkpoint) is True
    assert inject.validate_qwen4_exp_mtp_support(model) is True
    assert model.mtp_prompt_lookup_supported is True
    policy = model.mtp_prompt_lookup_policy
    assert policy.enabled_by_default is True
    assert (policy.min_ngram, policy.max_ngram, policy.max_tokens) == (16, 64, 8)


def test_qwen4_mtp_inject_uses_admitted_backbone_norm_convention(tmp_path, monkeypatch):
    from mlx.utils import tree_flatten

    from rapid_mlx.spec_decode.mtp import qwen4_exp_inject as inject

    args = _ple_args()
    args.mtp_num_hidden_layers = 1
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))
    base_weights = dict(tree_flatten(model.parameters()))
    for path, module in model.named_modules():
        if type(module) is ZeroCenteredRMSNorm:
            base_weights[f"{path}.weight"] = mx.ones_like(module.weight)
    model.sanitize(base_weights)
    assert model.language_model.norm_convention_receipt["source_convention"] == (
        "direct_gamma"
    )

    monkeypatch.setattr(nn, "quantize", lambda *_args, **_kwargs: None)
    mtp = inject._build_mtp(model.language_model)
    mtp_weights = dict(tree_flatten(mtp.parameters()))
    for path, module in mtp.named_modules():
        if type(module) is ZeroCenteredRMSNorm:
            # A one-layer MTP cannot classify a valid learned outlier by vote.
            mtp_weights[f"{path}.weight"] = mx.full_like(module.weight, 0.7)
    checkpoint = tmp_path / "direct-gamma-norm.safetensors"
    mx.save_safetensors(
        str(checkpoint),
        {f"mtp.{key}": value for key, value in mtp_weights.items()},
    )
    assert inject.inject_qwen4_exp_mtp_support(model, mtp_sidecar=checkpoint) is True
    assert inject.validate_qwen4_exp_mtp_support(model) is True
    for _path, module in model.language_model.mtp.named_modules():
        if type(module) is ZeroCenteredRMSNorm:
            assert mx.allclose(
                module.weight, mx.array(-0.3), rtol=0.0, atol=2e-7
            ).item()
            assert mx.allclose(
                1 + module.weight, mx.array(0.7), rtol=0.0, atol=2e-7
            ).item()


def test_qwen4_mtp_inject_fails_closed_on_guards_tensor_mismatch_and_exception(
    tmp_path,
    monkeypatch,
    caplog,
):
    caplog.set_level("WARNING", logger="rapid_mlx.spec_decode.mtp.qwen4_exp_inject")
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from rapid_mlx.spec_decode.mtp import qwen4_exp_inject as inject

    assert inject._resolve_inner(object()) is None
    assert inject.validate_qwen4_exp_mtp_support(object()) is False
    direct = SimpleNamespace(model_type="qwen4_exp_text")
    assert inject._resolve_inner(direct) is direct
    assert (
        inject.inject_qwen4_exp_mtp_support(object(), allow_random_init=True) is False
    )

    args = _ple_args()
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))
    assert inject.inject_qwen4_exp_mtp_support(model, allow_random_init=True) is False

    args.mtp_num_hidden_layers = 1
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))
    assert inject.inject_qwen4_exp_mtp_support(model) is False

    model.sanitize(dict(tree_flatten(model.parameters())))
    monkeypatch.setattr(nn, "quantize", lambda *_args, **_kwargs: None)
    bad_checkpoint = tmp_path / "bad.safetensors"
    mx.save_safetensors(str(bad_checkpoint), {"mtp.unexpected": mx.ones((2,))})
    assert (
        inject.inject_qwen4_exp_mtp_support(model, mtp_sidecar=bad_checkpoint) is False
    )
    assert "tensor contract mismatch" in caplog.text

    monkeypatch.setattr(
        inject,
        "_build_mtp",
        lambda _inner: (_ for _ in ()).throw(RuntimeError("injected build failure")),
    )
    assert inject.inject_qwen4_exp_mtp_support(model, allow_random_init=True) is False
    assert "native MTP attachment failed" in caplog.text


def test_qwen4_mtp_untied_logits_and_validation_signature_failure(monkeypatch):
    import mlx.nn as nn

    from rapid_mlx.spec_decode.mtp import qwen4_exp_inject as inject

    args = _ple_args(tie_word_embeddings=False)
    args.mtp_num_hidden_layers = 1
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))
    monkeypatch.setattr(nn, "quantize", lambda *_args, **_kwargs: None)
    assert inject.inject_qwen4_exp_mtp_support(model, allow_random_init=True) is True

    inner = model.language_model
    _, hidden = inner(mx.array([[1]]), cache=inner.make_cache(), return_hidden=True)
    logits = inner.mtp_forward(hidden, mx.array([[2]]), inner.make_mtp_cache())
    mx.eval(logits)
    assert logits.shape == (1, 1, args.vocab_size)

    monkeypatch.setattr(
        inject.inspect,
        "signature",
        lambda _call: (_ for _ in ()).throw(ValueError("injected signature failure")),
    )
    assert inject.validate_qwen4_exp_mtp_support(model) is False


def test_sanitize_preserves_ple_shards_and_maps_experts_without_concat():
    args = _ple_args()
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))
    weights = {
        "model.language_model.layers.0.mlp.experts.gate_up_proj": mx.zeros((4, 8, 8)),
        "model.language_model.layers.0.mlp.experts.down_proj": mx.zeros((4, 8, 4)),
        "model.language_model.layers.0.mlp.experts.gate_up_proj.scales": mx.zeros(
            (4, 8, 1)
        ),
        "model.language_model.layers.0.mlp.experts.gate_up_proj.biases": mx.zeros(
            (4, 8, 1)
        ),
        "model.language_model.layers.0.mlp.experts.down_proj.scales": mx.zeros(
            (4, 8, 1)
        ),
        "model.language_model.layers.0.mlp.experts.down_proj.biases": mx.zeros(
            (4, 8, 1)
        ),
        "model.language_model.layers.0.linear_attn.conv1d.weight": mx.zeros((20, 1, 3)),
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_3.weight": mx.zeros(
            (32, 1)
        ),
        "model.visual.blocks.0.weight": mx.zeros((1,)),
        "mtp.layers.0.weight": mx.zeros((1,)),
    }
    sanitized = model.sanitize(weights)
    assert "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight" in sanitized
    assert "language_model.model.layers.0.mlp.switch_mlp.up_proj.weight" in sanitized
    assert "language_model.model.layers.0.mlp.switch_mlp.down_proj.weight" in sanitized
    for projection in ("gate_proj", "up_proj", "down_proj"):
        for auxiliary in ("scales", "biases"):
            assert (
                f"language_model.model.layers.0.mlp.switch_mlp."
                f"{projection}.{auxiliary}" in sanitized
            )
    conv = sanitized["language_model.model.layers.0.linear_attn.conv1d.weight"]
    assert conv.shape == (20, 3, 1)
    assert (
        "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shards.3.weight"
        in sanitized
    )
    assert all("visual" not in key and not key.startswith("mtp") for key in sanitized)


def test_converter_quantized_keys_match_loader_sanitizer_contract():
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(_ple_args())))
    ordinary = "model.language_model.layers.0.self_attn.q_proj.weight"
    assert quantized_tensor_names(ordinary) == (
        ordinary,
        "model.language_model.layers.0.self_attn.q_proj.scales",
        "model.language_model.layers.0.self_attn.q_proj.biases",
    )

    emitted = {}
    for name, shape in (
        (ordinary, (8, 8)),
        ("model.language_model.layers.0.mlp.experts.gate_up_proj", (4, 8, 8)),
        ("model.language_model.layers.0.mlp.experts.down_proj", (4, 8, 4)),
    ):
        weight, scales, biases = quantized_tensor_names(name)
        emitted[weight] = mx.zeros(shape)
        aux_shape = (*shape[:-2], shape[-2], 1)
        emitted[scales] = mx.zeros(aux_shape)
        emitted[biases] = mx.zeros(aux_shape)

    sanitized = model.sanitize(emitted)
    expected = {
        "language_model.model.layers.0.self_attn.q_proj.weight",
        "language_model.model.layers.0.self_attn.q_proj.scales",
        "language_model.model.layers.0.self_attn.q_proj.biases",
    }
    for projection in ("gate_proj", "up_proj", "down_proj"):
        expected.update(
            {
                f"language_model.model.layers.0.mlp.switch_mlp.{projection}.weight",
                f"language_model.model.layers.0.mlp.switch_mlp.{projection}.scales",
                f"language_model.model.layers.0.mlp.switch_mlp.{projection}.biases",
            }
        )
    assert set(sanitized) == expected


def test_quantized_aux_repair_preflights_cross_shard_collision(tmp_path):
    output = _repair_fixture(
        tmp_path,
        {
            "model-00001-of-00002.safetensors": {
                "layer.weight.scales": mx.array([1.0])
            },
            "model-00002-of-00002.safetensors": {"layer.scales": mx.array([2.0])},
        },
        {
            "layer.weight.scales": "model-00001-of-00002.safetensors",
            "layer.scales": "model-00002-of-00002.safetensors",
        },
    )
    before = {path.name: path.read_bytes() for path in output.iterdir()}

    with pytest.raises(RuntimeError, match="output index rename collision"):
        converter.repair_quantized_aux_names(output)

    assert {path.name: path.read_bytes() for path in output.iterdir()} == before


def test_quantized_aux_repair_commits_validated_plan(tmp_path):
    shard_name = "model-00001-of-00001.safetensors"
    output = _repair_fixture(
        tmp_path,
        {shard_name: {"layer.weight.scales": mx.array([1.0])}},
        {"layer.weight.scales": shard_name},
    )

    result = converter.repair_quantized_aux_names(output)

    assert result["changed_keys"] == result["changed_shards"] == 1
    tensors = mx.load(str(output / shard_name))
    assert set(tensors) == {"layer.scales"}
    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == {"layer.scales": shard_name}


def test_quantized_aux_repair_rolls_back_commit_failure(tmp_path, monkeypatch):
    output = _repair_fixture(
        tmp_path,
        {"model-00001-of-00001.safetensors": {"layer.weight.scales": mx.array([1.0])}},
        {"layer.weight.scales": "model-00001-of-00001.safetensors"},
    )
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    monkeypatch.setattr(
        converter,
        "_write_sha256sums",
        lambda _output: (_ for _ in ()).throw(OSError("injected checksum failure")),
    )

    with pytest.raises(OSError, match="injected checksum failure"):
        converter.repair_quantized_aux_names(output)

    assert {path.name: path.read_bytes() for path in output.iterdir()} == before


def test_converter_rejects_plain_source_symlink_escape(tmp_path):
    source = tmp_path / "model"
    source.mkdir()
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"not model data")
    (source / "model.safetensors").symlink_to(outside)

    with pytest.raises(RuntimeError, match="escapes model cache root"):
        converter._safe_source_shard(source, Path("model.safetensors"))


def test_converter_allows_standard_hf_snapshot_blob_symlink(tmp_path):
    model_root = tmp_path / "models--org--repo"
    snapshot = model_root / "snapshots" / "revision"
    blobs = model_root / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    blob = blobs / "abc123"
    blob.write_bytes(b"model data")
    (snapshot / "model.safetensors").symlink_to(blob)

    assert converter._safe_source_shard(snapshot, Path("model.safetensors")) == blob


def test_converter_failure_never_publishes_partial_output(tmp_path, monkeypatch):
    final = tmp_path / "published"

    def fail_after_partial_write(_source, staging, **_kwargs):
        (staging / "partial.safetensors").write_bytes(b"partial")
        raise OSError("injected conversion failure")

    monkeypatch.setattr(converter, "inspect_manifest", lambda _source: {"weights": 1})
    monkeypatch.setattr(converter, "_convert_into", fail_after_partial_write)
    with pytest.raises(OSError, match="injected conversion failure"):
        converter.convert(
            tmp_path / "source",
            final,
            max_shard_bytes=1024,
            min_free_bytes=0,
        )

    assert not final.exists()
    assert list(tmp_path.glob(".published.staging-*")) == []


def test_converter_validates_manifest_before_creating_staging(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"unrelated.weight": "model.safetensors"}})
    )
    shard = source / "model.safetensors"
    mx.save_safetensors(str(shard), {"unrelated.weight": mx.zeros((2, 64))})
    output = tmp_path / "new-parent" / "published"

    def unexpected_convert(*_args, **_kwargs):
        raise AssertionError("conversion must not start before manifest validation")

    monkeypatch.setattr(converter, "_convert_into", unexpected_convert)

    with pytest.raises(RuntimeError, match="checkpoint contract count mismatch"):
        converter.convert(source, output, max_shard_bytes=1024, min_free_bytes=0)

    assert not output.parent.exists()


def test_quantization_contract_uses_shape_exact_ple_groups_and_q8_routing():
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=_ple_args().__dict__))
    predicate = model.quant_predicate

    assert predicate(
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.3",
        object(),
    ) == {"group_size": 32, "bits": 4}
    assert predicate("language_model.model.layers.1.mlp.gate", object()) == {
        "group_size": 64,
        "bits": 8,
    }
    assert predicate(
        "language_model.model.layers.1.mlp.shared_expert_gate", object()
    ) == {"group_size": 64, "bits": 8}
    assert predicate("language_model.model.layers.1.self_attn.q_proj", object()) is True


def test_qsa_cache_fail_closed_guards_and_diagnostics():
    with pytest.raises(ValueError, match="compression ratio must be positive"):
        QSAIndexCache(compress_ratio=0)

    cache = QSAIndexCache(compress_ratio=2)
    cache.update(mx.ones((1, 1, 3)), lambda pooled, _position: pooled)
    with pytest.raises(ValueError, match="shape changed"):
        cache.update(mx.ones((1, 1, 4)), lambda pooled, _position: pooled)
    with pytest.raises(ValueError, match="out of range"):
        cache.keys_for_blocks(0, 1)
    assert cache.keys_for_blocks(0, 0).shape == (0, 0)
    assert cache.valid_lengths(2) == [2]
    assert cache.can_trim(-1) is False
    assert cache.can_trim(0) is True
    checkpoint = cache.trim_checkpoint()
    cache.restore_trim_checkpoint(checkpoint)
    assert cache.size() == 1
    assert cache.empty() is False
    assert cache.nbytes > 0

    batched = QSAIndexCache.merge([cache, cache.extract(0)])
    with pytest.raises(AttributeError, match="per-row compressed counts"):
        _ = batched._compressed_count
    batched.prepare(lengths=[1, 1])
    batched.filter(mx.array([1], dtype=mx.int32))
    assert batched.size() == 1

    inconsistent = QSAIndexCache(compress_ratio=2)
    inconsistent._compressed_counts = [1]
    with pytest.raises(ValueError, match="compressed cache is empty"):
        inconsistent.keys_for_blocks(0, 1)


def test_qsa_cache_rejects_invalid_batch_and_merge_contracts():
    cache = QSAIndexCache(compress_ratio=2, left_padding=[0])
    with pytest.raises(ValueError, match="batch metadata"):
        cache._ensure_batch(2)

    committed = QSAIndexCache(compress_ratio=2)
    committed.update(mx.ones((1, 1, 2)), lambda pooled, _position: pooled)
    with pytest.raises(ValueError, match="outside cache lifecycle"):
        committed._ensure_batch(2)

    with pytest.raises(ValueError, match="empty QSA cache list"):
        QSAIndexCache.merge([])
    with pytest.raises(ValueError, match="share compression ratio"):
        QSAIndexCache.merge(
            [QSAIndexCache(compress_ratio=2), QSAIndexCache(compress_ratio=4)]
        )


def test_model_wrapper_properties_sanitize_and_tied_logits():
    args = _ple_args(tie_word_embeddings=True)
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))
    assert model.model is model.language_model.model
    assert model.layers is model.language_model.layers
    assert model.cast_predicate("layers.0.A_log") is False
    assert model.cast_predicate("layers.0.weight") is True

    mapped = model.sanitize(
        {
            "model.visual.weight": mx.ones((1,)),
            "vision_tower.weight": mx.ones((1,)),
            "mtp.weight": mx.ones((1,)),
            "model.language_model.embed_tokens.weight": mx.ones((2, 2)),
            "model.norm.weight": mx.ones((2,)),
            "language_model.model.keep.weight": mx.ones((2,)),
            "language_model.model.layers.0.mlp.experts.gate_up_proj.unknown": mx.ones(
                (1, 2, 2)
            ),
        }
    )
    assert all("visual" not in key and "mtp" not in key for key in mapped)
    assert any(key.endswith("gate_up_proj.unknown") for key in mapped)

    embeddings = mx.zeros((1, 2, args.hidden_size))
    logits = model(mx.array([[1, 2]]), input_embeddings=embeddings)
    assert logits.shape == (1, 2, args.vocab_size)


def test_experimental_capability_uses_live_residency_truth(monkeypatch):
    from rapid_mlx.routes import models as models_route

    entry = SimpleNamespace(
        experimental=True,
        matches=lambda model_id: model_id == "served-flash",
    )
    registry = SimpleNamespace(get_entry=lambda _model_id: entry)
    monkeypatch.setattr(
        models_route,
        "get_config",
        lambda: SimpleNamespace(
            model_registry=registry,
            model_name=None,
            model_alias=None,
            engine=None,
        ),
    )
    assert models_route._served_experimental("served-flash") is True
    assert models_route._served_experimental("other") is False

    registry.get_entry = lambda _model_id: (_ for _ in ()).throw(KeyError("gone"))
    assert models_route._served_experimental("served-flash") is False

    monkeypatch.setattr(
        models_route,
        "get_config",
        lambda: SimpleNamespace(
            model_registry=None,
            model_name="served-flash",
            model_alias=None,
            engine=SimpleNamespace(experimental=True),
            embedding_model_locked=False,
        ),
    )
    assert models_route._served_experimental("served-flash") is True
    assert models_route._served_experimental("other") is False
    assert (
        models_route._detect_capabilities(
            "served-flash",
            profile_modality="text",
            is_text_only=True,
            profile_tool_parser=None,
            experimental=True,
        )[-1]
        == "experimental"
    )


def test_qwen4_registration_probes_native_and_fails_closed(monkeypatch, caplog):
    caplog.set_level("WARNING", logger="rapid_mlx.utils.tokenizer")
    import builtins
    import importlib.util
    import sys

    import rapid_mlx.models as model_package
    from rapid_mlx.utils import tokenizer

    module_name = "mlx_lm.models.qwen4_exp"
    monkeypatch.setattr(
        tokenizer, "_VENDORED_MODEL_TYPES", set(tokenizer._VENDORED_MODEL_TYPES)
    )
    tokenizer._register_vendored_archs()

    monkeypatch.delitem(sys.modules, module_name, raising=False)
    original_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == module_name else original_find_spec(name),
    )
    tokenizer._register_vendored_archs()
    assert "qwen4_exp" in tokenizer._VENDORED_MODEL_TYPES

    monkeypatch.delitem(sys.modules, module_name, raising=False)

    def rejecting_probe(name):
        if name == module_name:
            raise ValueError("injected missing parent")
        return original_find_spec(name)

    monkeypatch.setattr(importlib.util, "find_spec", rejecting_probe)
    tokenizer._register_vendored_archs()
    assert module_name in sys.modules

    monkeypatch.delitem(sys.modules, module_name, raising=False)
    monkeypatch.delitem(sys.modules, "rapid_mlx.models.qwen4_exp", raising=False)
    monkeypatch.delattr(model_package, "qwen4_exp", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    original_import = builtins.__import__

    def rejecting_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 2 and "qwen4_exp" in fromlist:
            raise ImportError("injected vendored import failure")
        return original_import(name, globals, locals, fromlist, level)

    tokenizer._VENDORED_MODEL_TYPES.discard("qwen4_exp")
    monkeypatch.setattr(builtins, "__import__", rejecting_import)
    tokenizer._register_vendored_archs()
    assert "qwen4_exp" not in tokenizer._VENDORED_MODEL_TYPES
    assert "failed to register" in caplog.text


def test_qwen4_gdn_verify_single_step_initializes_state_and_empty_boundaries():
    """Exercise the one-token reference edge after other GPU tests.

    MLX's shapeless compile cache can recycle a thread-local stream after a
    one-step shape, so keep this edge last in the module while still asserting
    the production fallback used outside multi-token verification.
    """
    from rapid_mlx.kernels.qwen4_gdn_verify import gated_delta_verify_with_states

    output, state, boundaries = gated_delta_verify_with_states(
        mx.ones((1, 1, 1, 4)),
        mx.ones((1, 1, 1, 4)),
        mx.ones((1, 1, 2, 3)),
        mx.zeros((1, 1, 2)),
        mx.zeros((1, 1, 2)),
        mx.zeros((2,)),
        mx.zeros((2,)),
        use_kernel=False,
    )
    mx.eval(output, state, boundaries)

    assert output.shape == (1, 1, 2, 3)
    assert state.shape == (1, 2, 3, 4)
    assert boundaries.shape == (1, 0, 2, 3, 4)


def _assert_real_metal_kernel_matches_stock(threadgroup_y):
    """Guard every BF16 boundary that the fused dispatch replaces."""
    if not mx.metal.is_available():
        pytest.skip("requires a Metal GPU")
    previous_device = mx.default_device()
    mx.set_default_device(mx.gpu)
    dtype = mx.bfloat16
    conv_weight = (
        mx.random.normal(
            (fused_gdn.CONV_DIM, fused_gdn.CONV_KERNEL, 1),
            key=mx.random.key(1),
        )
        * 0.02
    ).astype(dtype)
    a_log = (
        mx.random.normal((fused_gdn.NUM_VALUE_HEADS,), key=mx.random.key(2)) * 0.2
    ).astype(mx.float32)
    dt_bias = (
        mx.random.normal((fused_gdn.NUM_VALUE_HEADS,), key=mx.random.key(3)) * 0.2
    ).astype(dtype)
    norm_weight = (
        mx.random.normal((fused_gdn.VALUE_HEAD_DIM,), key=mx.random.key(4)) * 0.05 + 1
    ).astype(dtype)
    stock_conv = mx.zeros(
        (1, fused_gdn.CONV_KERNEL - 1, fused_gdn.CONV_DIM), dtype=dtype
    )
    fused_conv = mx.array(stock_conv)
    stock_state = mx.zeros(
        (
            1,
            fused_gdn.NUM_VALUE_HEADS,
            fused_gdn.VALUE_HEAD_DIM,
            fused_gdn.KEY_HEAD_DIM,
        ),
        dtype=mx.float32,
    )
    fused_state = mx.array(stock_state)

    try:
        for step in range(32):
            qkv = (
                mx.random.normal(
                    (1, 1, fused_gdn.CONV_DIM), key=mx.random.key(100 + step)
                )
                * 0.2
            ).astype(dtype)
            z = (
                mx.random.normal(
                    (1, 1, fused_gdn.VALUE_DIM), key=mx.random.key(200 + step)
                )
                * 0.2
            ).astype(dtype)
            beta = (
                mx.random.normal(
                    (1, 1, fused_gdn.NUM_VALUE_HEADS),
                    key=mx.random.key(300 + step),
                )
                * 0.2
            ).astype(dtype)
            alpha = (
                mx.random.normal(
                    (1, 1, fused_gdn.NUM_VALUE_HEADS),
                    key=mx.random.key(400 + step),
                )
                * 0.2
            ).astype(dtype)

            conv_input = mx.concatenate([stock_conv, qkv], axis=1)
            next_stock_conv = mx.contiguous(
                conv_input[:, -(fused_gdn.CONV_KERNEL - 1) :, :]
            )
            convolved = nn.silu(
                mx.conv1d(
                    conv_input,
                    conv_weight,
                    groups=fused_gdn.CONV_DIM,
                )
            )
            query, key, value = [
                item.reshape(1, 1, heads, dim)
                for item, heads, dim in zip(
                    mx.split(
                        convolved,
                        [fused_gdn.KEY_DIM, 2 * fused_gdn.KEY_DIM],
                        axis=-1,
                    ),
                    [
                        fused_gdn.NUM_KEY_HEADS,
                        fused_gdn.NUM_KEY_HEADS,
                        fused_gdn.NUM_VALUE_HEADS,
                    ],
                    [
                        fused_gdn.KEY_HEAD_DIM,
                        fused_gdn.KEY_HEAD_DIM,
                        fused_gdn.VALUE_HEAD_DIM,
                    ],
                )
            ]
            query = query * mx.rsqrt(
                mx.sum(mx.square(query), axis=-1, keepdims=True) + 1e-6
            )
            key = key * mx.rsqrt(mx.sum(mx.square(key), axis=-1, keepdims=True) + 1e-6)
            query = query * (fused_gdn.KEY_HEAD_DIM**-0.5)
            stock_output, next_stock_state = gated_delta_update(
                query,
                key,
                value,
                alpha,
                beta,
                a_log,
                dt_bias,
                stock_state,
                use_kernel=True,
            )
            stock_output = (
                mx.fast.rms_norm(stock_output, norm_weight, 1e-6).astype(mx.float32)
                * mx.sigmoid(
                    z.reshape(
                        1,
                        1,
                        fused_gdn.NUM_VALUE_HEADS,
                        fused_gdn.VALUE_HEAD_DIM,
                    ).astype(mx.float32)
                )
            ).astype(dtype)
            stock_output = stock_output.reshape(1, 1, fused_gdn.VALUE_DIM)

            fused_output, next_fused_conv, next_fused_state = (
                fused_gdn.qwen4_fused_gdn_decode(
                    qkv,
                    z,
                    beta,
                    alpha,
                    fused_conv,
                    conv_weight,
                    a_log,
                    dt_bias,
                    fused_state,
                    norm_weight,
                    1e-6,
                    threadgroup_y=threadgroup_y,
                )
            )
            mx.eval(
                stock_output,
                fused_output,
                next_stock_conv,
                next_fused_conv,
                next_stock_state,
                next_fused_state,
            )
            assert mx.array_equal(stock_output, fused_output).item(), step
            assert mx.array_equal(next_stock_conv, next_fused_conv).item(), step
            assert mx.array_equal(next_stock_state, next_fused_state).item(), step
            stock_conv, fused_conv = next_stock_conv, next_fused_conv
            stock_state, fused_state = next_stock_state, next_fused_state
    finally:
        mx.set_default_device(previous_device)


@pytest.mark.requires_mlx
def test_real_metal_kernel_matches_stock_for_every_supported_threadgroup():
    supported = []
    for threadgroup_y in fused_gdn._THREADGROUP_Y_CANDIDATES:
        try:
            _assert_real_metal_kernel_matches_stock(threadgroup_y)
        except ValueError as exc:
            if "threads per threadgroup" not in str(exc):
                raise
        except RuntimeError:
            # The production probe treats a Metal resource rejection as an
            # unsupported candidate and tries the next smaller threadgroup.
            continue
        else:
            supported.append(threadgroup_y)
    assert supported, "Metal rejected every fused GDN threadgroup candidate"


@pytest.mark.parametrize(
    "requested_k,refuse_trim,server_handoff,shared_controller",
    [
        (1, False, False, False),
        (2, False, False, False),
        (3, False, False, False),
        (2, True, False, False),
        (2, False, True, False),
        (2, False, False, True),
    ],
)
def test_qwen4_mtp_head_rejection_keeps_index_contents_aligned(
    monkeypatch, request, requested_k, refuse_trim, server_handoff, shared_controller
):
    """A partial accept then full rejection must rewind both head owners."""
    import importlib
    from functools import wraps

    import mlx.nn as nn
    from mlx_lm.generate import generate_step

    from rapid_mlx.spec_decode.mtp.generator import mtp_generate_step
    from rapid_mlx.spec_decode.mtp.qwen4_exp_inject import inject_qwen4_exp_mtp_support

    previous_stream = mx.default_stream(mx.default_device())
    request.addfinalizer(lambda: mx.set_default_stream(previous_stream))
    stream = mx.new_stream(mx.default_device())
    mx.set_default_stream(stream)
    monkeypatch.setattr(
        importlib.import_module("mlx_lm.generate"), "generation_stream", stream
    )
    mx.random.seed(0)
    args = _ple_args(tie_word_embeddings=True)
    args.mtp_num_hidden_layers = 1
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))
    prompt = mx.array([1, 2, 3], dtype=mx.uint32)
    baseline = [int(token) for token, _ in generate_step(prompt, model, max_tokens=12)]
    assert baseline == [3] * 12
    monkeypatch.setattr(nn, "quantize", lambda *_args, **_kwargs: None)
    assert inject_qwen4_exp_mtp_support(model, allow_random_init=True)
    inner = model.language_model
    assert not getattr(inner, "mtp_head_prefill_capture", False)
    heads = inner.make_mtp_cache()
    kv, qsa = heads[0][0], heads[0][1]
    assert qsa.max_drafts == inner.mtp_max_speculative_tokens
    monkeypatch.setattr(type(inner), "make_mtp_cache", lambda self: heads)
    original_forward = type(inner).mtp_forward
    calls = 0

    @wraps(original_forward)
    def controlled_forward(self, *args, **kwargs):
        nonlocal calls
        output = original_forward(self, *args, **kwargs)
        logits = output[0] if isinstance(output, tuple) else output
        calls += 1
        # The first call is prompt prefill. Preserve real forwards, including
        # drafter-hidden cascade; control only which proposal is accepted.
        token = 3 if calls == (1 if server_handoff else 2) else 4
        changed = mx.where(
            mx.arange(logits.shape[-1]) == token, mx.zeros_like(logits), -mx.inf
        )
        return (changed, output[1]) if isinstance(output, tuple) else changed

    monkeypatch.setattr(type(inner), "mtp_forward", controlled_forward)
    raw_history = []
    transform = None
    original_update = type(qsa).update

    def record_update(self, raw, transform_group, *args, **kwargs):
        nonlocal transform
        if self is qsa:
            raw_history.extend(mx.split(raw, raw.shape[1], axis=1))
            transform = transform_group
        return original_update(self, raw, transform_group, *args, **kwargs)

    monkeypatch.setattr(type(qsa), "update", record_update)
    original_trim = type(qsa).trim
    trims = []

    def check_trim(self, n):
        result = original_trim(self, n)
        if self is qsa:
            assert result == n
            del raw_history[-n:]
            cold = QSAIndexCache(self.compress_ratio)
            cold.update(mx.concatenate(raw_history, axis=1), transform)
            mx.eval(self.state, cold.state)
            assert self.offset == cold.offset == len(raw_history)
            assert self._compressed_count == cold._compressed_count
            np.testing.assert_allclose(np.array(self.raw_ring), np.array(cold.raw_ring))
            count = cold._compressed_count
            if count:
                np.testing.assert_allclose(
                    np.array(self.compressed_keys[:, :count]),
                    np.array(cold.compressed_keys[:, :count]),
                )
            trims.append(n)
        return result

    monkeypatch.setattr(type(qsa), "trim", check_trim)
    if shared_controller:
        from rapid_mlx.spec_decode.mtp import generator as generator_module
        from rapid_mlx.spec_decode.mtp.draft_k_controller_v2 import DepthController

        controller = DepthController(max_k=3)
        controller_choices = []

        def choose_three():
            controller_choices.append(3)
            return 3

        monkeypatch.setattr(controller, "pick_k", choose_three)
        monkeypatch.setattr(
            generator_module, "get_or_create_controller", lambda *a, **kw: controller
        )
    if server_handoff:
        from types import SimpleNamespace

        from rapid_mlx.scheduler import _install_mtp_vendored
        from tests.test_mtp_cli_wiring import _make_batch_gen_with_gb

        batch_gen, gb = _make_batch_gen_with_gb()
        gb.uids = [41]
        gb.tokens = [[1, 2, 3]]
        gb.max_tokens = [12]
        gb.prompt_cache = inner.make_cache()
        logits = inner(prompt[None], cache=gb.prompt_cache)
        mx.eval(logits)
        gb._next_tokens = mx.array([3], dtype=mx.uint32)
        last_logits = logits[0, -1]
        gb._next_logprobs = [last_logits - mx.logsumexp(last_logits)]
        request = SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))
        assert _install_mtp_vendored(
            batch_gen,
            model,
            requests={"req-41": request},
            uid_to_request_id={41: "req-41"},
            max_k=requested_k,
            disable_auto_k=True,
        )
        tokens = [gb._step()[0][0] for _ in range(12)]
        assert gb.orig_step_calls == 0
        generation = None
    else:
        generation = mtp_generate_step(
            prompt,
            inner,
            max_tokens=12,
            max_k=requested_k,
            disable_auto_k=not shared_controller,
            # Enter the sampled adaptive-controller path while retaining the
            # tiny target's unique greedy oracle for this cache regression.
            temp=1e-6 if shared_controller else 0.0,
        )
    if refuse_trim:
        monkeypatch.setattr(type(qsa), "can_trim", lambda self, n: False)
        with pytest.raises(RuntimeError, match="cannot restore the committed boundary"):
            list(generation)
        assert kv.offset == qsa.offset == 4
        assert not trims
        return
    if generation is not None:
        tokens = [int(token) for token, _, _ in generation]
    assert tokens == baseline
    assert len(trims) >= 3
    assert max(trims) <= 2
    if requested_k >= 2:
        assert trims[:2] == [1, 2]
    assert kv.offset == qsa.offset
    if shared_controller:
        assert len(controller_choices) >= 3


def test_qwen4_mtp_index_journal_is_bounded_and_restores_across_groups():
    from rapid_mlx.cache_rollback import trim_all
    from rapid_mlx.models.qwen4_exp_cache import Qwen4MTPIndexCache

    qsa = Qwen4MTPIndexCache(2)
    raw = mx.arange(18, dtype=mx.float32).reshape(1, 9, 2)
    transform = lambda group, start: group + start
    qsa.update(raw[:, :7], transform)
    assert len(qsa.rollback_state) == 3
    # Two separate draft calls straddle a group. No full history is retained.
    qsa.update(raw[:, 7:8], transform)
    qsa.update(raw[:, 8:9], transform)
    assert len(qsa.rollback_state) == 3
    kv = KVCache()
    keys = raw[:, None, :, :]
    kv.update_and_fetch(keys, -keys)
    pair = CacheList(kv, qsa)
    assert not trim_all([pair], 3)
    assert kv.offset == qsa.offset == 9
    assert trim_all([pair], 2)
    assert kv.offset == qsa.offset == 7
    np.testing.assert_array_equal(np.array(kv.keys[:, :, :7]), np.array(keys[:, :, :7]))
    np.testing.assert_array_equal(
        np.array(kv.values[:, :, :7]), np.array(-keys[:, :, :7])
    )
    cold = QSAIndexCache(2)
    cold.update(raw[:, :7], transform)
    mx.eval(qsa.state, cold.state)
    np.testing.assert_array_equal(np.array(qsa.raw_ring), np.array(cold.raw_ring))
    np.testing.assert_array_equal(
        np.array(qsa.compressed_keys[:, :3]), np.array(cold.compressed_keys[:, :3])
    )
    # Replaying after a restore must leave its retained boundary immutable.
    qsa.update(raw[:, 7:9], transform)
    assert qsa.trim(2) == 2
    np.testing.assert_array_equal(np.array(qsa.raw_ring), np.array(cold.raw_ring))


def test_qwen4_mtp_index_initial_boundary_is_reversible():
    from rapid_mlx.models.qwen4_exp_cache import Qwen4MTPIndexCache

    qsa = Qwen4MTPIndexCache(2)
    qsa.update(mx.ones((1, 1, 2)), lambda group, _start: group)
    assert qsa.trim(1) == 1
    assert qsa.offset == 0
    np.testing.assert_array_equal(np.array(qsa.raw_ring), np.zeros((1, 2, 2)))


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
def test_packed_gdn_decode_matches_legacy_recurrence_over_multiple_steps(
    dtype, request
):
    if not mx.metal.is_available():
        pytest.skip("requires a Metal GPU")
    previous_device = mx.default_device()
    request.addfinalizer(lambda: mx.set_default_device(previous_device))
    mx.set_default_device(mx.gpu)
    rng = np.random.default_rng(93)

    def values(shape, scale=0.1):
        return mx.array(rng.normal(size=shape) * scale, dtype=dtype)

    # Include batching and a three-to-one value/key head ratio.
    state = mx.zeros((2, 6, 128, 128), dtype=mx.float32)
    packed_state = mx.zeros_like(state)
    a_log = values((6,)).astype(mx.float32)
    dt_bias = values((6,))
    for _ in range(16):
        q = values((2, 1, 2, 128))
        k = values((2, 1, 2, 128))
        v = values((2, 1, 6, 128))
        alpha, beta = values((2, 1, 6)), values((2, 1, 6))
        expected, state = gated_delta_update(
            q, k, v, alpha, beta, a_log, dt_bias, state, use_kernel=True
        )
        actual, packed_state = qwen4_exp._packed_gdn_decode(
            q, k, v, alpha, beta, a_log, dt_bias, packed_state
        )
        mx.eval(expected, actual, state, packed_state)
        # The upstream explicit tree matches current simd_sum lowering; allow
        # only float accumulation error if a later Metal compiler changes it.
        np.testing.assert_allclose(
            np.array(packed_state), np.array(state), rtol=1e-5, atol=1e-6
        )
        tolerance = (
            1e-3 if dtype == mx.float16 else 8e-3 if dtype == mx.bfloat16 else 1e-5
        )
        np.testing.assert_allclose(
            np.array(actual.astype(mx.float32)),
            np.array(expected.astype(mx.float32)),
            rtol=tolerance,
            atol=1e-6,
        )


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
def test_compiled_decode_norms_keep_epsilon_and_gain_precision(dtype):
    rng = np.random.default_rng(81)
    # Tiny values distinguish epsilon after sum from epsilon after mean.
    x = mx.array(rng.normal(size=(1, 1, 2, 128)) * 1e-3, dtype=dtype)
    q, k = qwen4_exp._normalize_gdn_qk(x, x, 128**-0.5)
    values = np.array(x.astype(mx.float32)).astype(np.float64)
    expected_k = values / np.sqrt(np.sum(values**2, axis=-1, keepdims=True) + 1e-6)
    expected_q = expected_k / np.sqrt(128)
    tolerance = 3e-2 if dtype == mx.bfloat16 else 4e-3 if dtype == mx.float16 else 1e-6
    np.testing.assert_allclose(
        np.array(q.astype(mx.float32)), expected_q, rtol=tolerance, atol=1e-6
    )
    np.testing.assert_allclose(
        np.array(k.astype(mx.float32)), expected_k, rtol=tolerance, atol=1e-6
    )

    norm = ZeroCenteredRMSNorm(256, group_size=128)
    norm.weight = mx.array(rng.normal(size=(256,)) * 1e-3, dtype=mx.float32)
    actual = norm(x.reshape(1, 1, 256))
    gamma = 1 + np.array(norm.weight).astype(np.float64).reshape(2, 128)
    expected = (
        values / np.sqrt(np.mean(values**2, axis=-1, keepdims=True) + 1e-6) * gamma
    )
    np.testing.assert_allclose(
        np.array(actual.astype(mx.float32)),
        expected.reshape(1, 1, 256),
        rtol=tolerance,
        atol=1e-6,
    )


@pytest.mark.parametrize("ngram_size", [2, 3, 4])
def test_ngram_decode_rows_match_segment_oracle(ngram_size):
    """Hash only new positions without changing EOS or global shard addresses."""
    args = _args(
        ngram_size=ngram_size,
        heads_per_ngram=2,
        eos_token_id=[30, 31],
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=4,
    )
    embedding = NGramEmbedding(
        args, embedding_dim=(ngram_size - 1) * 8, ple_layer_index=0
    )
    tokens = [[1, 2, 30, 3, 4, 31, 31, 5, 6], [31, 7, 8, 9, 30, 10, 11, 12, 13]]
    mults = embedding.layer_multipliers.tolist()
    sizes = embedding.ngram_heads_vocab_sizes.tolist()
    offsets = embedding.ngram_heads_offsets.tolist()
    expected = []
    for sequence in tokens:
        row, segment = [], []
        for token in sequence:
            history = [token] + list(reversed(segment[-(ngram_size - 1) :]))
            history += [30] * (ngram_size - len(history))
            hashed, heads = token * mults[0], []
            for shift in range(1, ngram_size):
                hashed ^= history[shift] * mults[shift]
                # Signed int64 multiplication/XOR, including overflow.
                signed = (hashed + 2**63) % 2**64 - 2**63
                for head in range((shift - 1) * 2, shift * 2):
                    heads.append(signed % sizes[head] + offsets[head])
            row.append(heads)
            if token in (30, 31):
                segment = []
            else:
                segment.append(token)
        expected.append(row)
    ids = mx.array(tokens)
    whole = embedding.compute_ids(ids)
    cache = Qwen4ExpStateCache(size=4)
    # Exercise multiple compiled sequence shapes as well as single-token decode.
    chunks = [embedding.compute_ids(ids[:, :3], cache)]
    chunks.extend(
        embedding.compute_ids(ids[:, step : step + 1], cache) for step in range(3, 9)
    )
    actual = mx.concatenate(chunks, axis=1)
    mx.eval(whole, actual, cache.state)
    np.testing.assert_array_equal(np.array(whole), expected)
    np.testing.assert_array_equal(np.array(actual), expected)


def test_qsa_skips_unused_query_transform_but_keeps_index_state(monkeypatch):
    args = _args(indexer_budget=8, indexer_compress_ratio=2)
    indexer = QSAIndexer(args)
    cache = QSAIndexCache(compress_ratio=2)
    norm = indexer.q_layernorm

    def unused_query(*_args, **_kwargs):
        pytest.fail("dense attention must not normalize index queries")

    monkeypatch.setattr(indexer, "q_layernorm", unused_query)
    for step in range(5):
        assert indexer(mx.ones((1, 1, 8)), cache, physical_kv_length=step + 1) is None
    mx.eval(cache.state)
    assert cache.offset == 5
    assert cache._compressed_count == 2
    monkeypatch.setattr(indexer, "q_layernorm", norm)
    selected = indexer(mx.ones((1, 5, 8)), cache, physical_kv_length=10)
    assert selected is not None
    mx.eval(selected.token_indices, cache.state)
    assert cache.offset == 10


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_qsa_decode_gathers_selected_rows_from_allocated_cache(
    monkeypatch, batched, dtype
):
    """Multiple KV heads and left-padded rows must use allocated-buffer strides."""
    args = _args(
        num_attention_heads=4,
        num_key_value_heads=2,
        indexer_budget=2,
        indexer_compress_ratio=2,
    )
    attention = QSAAttention(args)
    attention.set_dtype(dtype)
    rng = np.random.default_rng(18)
    lengths = (7, 11) if batched else (7,)

    def prefill():
        rows = []
        for length in lengths:
            cache = CacheList(KVCache(), QSAIndexCache(2))
            prompt = mx.array(rng.normal(size=(1, length, 8)), dtype=dtype)
            result = attention(prompt, cache)
            mx.eval(result, cache.state)
            rows.append(cache)
        return CacheList.merge(rows) if batched else rows[0]

    reference_cache = prefill()
    rng = np.random.default_rng(18)
    fast_cache = prefill()
    x = mx.array(rng.normal(size=(len(lengths), 1, 8)), dtype=dtype)
    # Training mode retains the dense oracle; this attention has no dropout.
    expected = attention(x, reference_cache)
    mx.eval(expected, reference_cache.state)
    attention.eval()

    def no_dense_mask(_self):
        pytest.fail("single-token sparse decode must gather selected rows")

    monkeypatch.setattr(qwen4_exp._QSASelection, "dense_mask", no_dense_mask)
    actual = attention(x, fast_cache)
    mx.eval(actual, fast_cache.state)
    tolerance = 2e-2 if dtype == mx.bfloat16 else 2e-5
    np.testing.assert_allclose(
        np.array(actual.astype(mx.float32)),
        np.array(expected.astype(mx.float32)),
        rtol=tolerance,
        atol=tolerance,
    )
    np.testing.assert_array_equal(
        np.array(fast_cache[1].offset), np.array(reference_cache[1].offset)
    )


def test_packed_gdn_kernel_is_unavailable_without_metal(monkeypatch):
    qwen4_exp._qwen4_packed_gdn_kernel.cache_clear()
    monkeypatch.setattr(qwen4_exp.mx.metal, "is_available", lambda: False)
    try:
        assert qwen4_exp._qwen4_packed_gdn_kernel() is None
    finally:
        qwen4_exp._qwen4_packed_gdn_kernel.cache_clear()


def _packed_gdn_inputs(state_dtype=mx.float32):
    query = mx.zeros((1, 1, 2, 128))
    value = mx.zeros((1, 1, 2, 16))
    gate = mx.zeros((1, 1, 2))
    state = mx.zeros((1, 2, 16, 128), dtype=state_dtype)
    return query, query, value, gate, gate, mx.zeros((2,)), mx.zeros((2,)), state


def test_packed_gdn_decode_declines_non_fp32_state():
    assert qwen4_exp._packed_gdn_decode(*_packed_gdn_inputs(mx.float16)) is None


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")
def test_packed_gdn_decode_declines_non_fp32_decay(monkeypatch):
    monkeypatch.setattr(
        qwen4_exp, "compute_g", lambda *args: mx.zeros((1, 1, 2), dtype=mx.float16)
    )
    assert qwen4_exp._packed_gdn_decode(*_packed_gdn_inputs()) is None
