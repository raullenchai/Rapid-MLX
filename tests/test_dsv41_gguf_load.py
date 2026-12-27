"""Synthetic checkpoints for the DeepSeek V4.1 GGUF loader."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rapid_mlx.models.deepseek_v41_native import gguf_load as loader
from rapid_mlx.models.deepseek_v41_native.gguf import _TYPES, open_gguf
from rapid_mlx.models.deepseek_v41_native.gguf_quants import (
    dequantize_q2_k,
    dequantize_q5_k,
)
from rapid_mlx.models.deepseek_v41_native.iq_codebook import dequantize_iq2_xxs
from tests.test_dsv41_gguf_reader import _packed, _shard, _tensor
from tests.test_dsv41_gguf_reader import mlx_backend as mlx_backend


def test_only_exact_fp32_router_weights_restore_bf16():
    mx = SimpleNamespace(bfloat16="bf16", float32="f32")
    gate = "layers.0.ffn.gate.weight"
    exact = np.array([0.125, -0.875], dtype=np.float32)
    assert loader._dense_weight_dtype(mx, gate, "F32", exact) == mx.bfloat16
    assert (
        loader._dense_weight_dtype(mx, gate, "F32", np.nextafter(exact, np.float32(0)))
        == mx.float32
    )
    assert (
        loader._dense_weight_dtype(mx, "layers.0.hc_attn_fn", "F32", exact)
        == mx.float32
    )
    assert loader._dense_weight_dtype(mx, gate, "BF16", exact) == mx.bfloat16


def _metadata(**fields):
    return {
        "general.architecture": "deepseek41",
        "tokenizer.ggml.tokens": [str(i) for i in range(16)],
        "deepseek41.expert_gating_func": 4,
        "deepseek41.hash_layer_count": 0,
        **{f"deepseek41.{key}": value for key, value in fields.items()},
    }


def test_model_args_and_draft_layout():
    metadata = _metadata(
        embedding_length=1024,
        block_count=41,
        **{"attention.compress_ratios": [0, 4, 128]},
    )
    args = loader.model_args(metadata)
    assert (args.dim, args.n_layers, args.vocab_size) == (1024, 41, 16)
    assert args.compress_ratios == (0, 4, 128)
    assert args.engram_num_embeddings == (384006168, 384016682)
    assert args.swiglu_limit == 10.0
    assert args.dspark_target_layer_ids == ()
    draft = dict(vocab_size=16, hidden_size=1024, dspark_target_layer_ids=[37, 38, 39])
    assert loader.model_args(metadata, draft_config=draft).dspark_target_layer_ids == (
        37,
        38,
        39,
    )
    for changes in (
        {"hidden_size": 256},
        {"vocab_size": 15},
        {"dspark_target_layer_ids": [37, 38]},
        {"dspark_target_layer_ids": [37, 38, 41]},
        {"dspark_target_layer_ids": [37, 38, True]},
        {"dspark_target_layer_ids": [37, 38, 38]},
    ):
        with pytest.raises(ValueError, match="layout differs"):
            loader.model_args(metadata, draft_config=draft | changes)
    with pytest.raises(ValueError, match="expected GGUF architecture deepseek41"):
        loader.model_args(metadata | {"general.architecture": "deepseek4"})
    for key, value in (("expert_gating_func", 3), ("hash_layer_count", 1)):
        with pytest.raises(ValueError, match="sqrtsoftplus routing without hash"):
            loader.model_args(metadata | {f"deepseek41.{key}": value})


def test_mapping_reports_missing_unmapped_and_invalid_routed_tensors():
    down = "blk.0.ffn_down_exps.weight"
    target = "layers.0.ffn.experts.down_proj.weight"
    routed = {target: (256, 3, 5)}
    params = {target: (5, 3, 84), "head.weight": (4, 3)}
    for dims, kind in (((256, 3, 4), "Q2_K"), ((256, 3, 5), "F32")):
        tensors = {
            down: SimpleNamespace(dims=dims, type=kind),
            "unrecognized.weight": SimpleNamespace(),
        }
        with pytest.raises(ValueError) as exc:
            loader._plan(tensors, params, routed, (256, 40))
        message = str(exc.value)
        assert all(
            word in message for word in ("unrecognized", "head.weight", "Engram")
        )
        assert f"{down} -> {target}: expected (256, 3, 5)" in message
        assert f"got {dims} {kind}" in message


def test_mapping_accepts_grouped_output_and_folded_engram_with_routed_weights():
    down = "layers.0.ffn.experts.down_proj.weight"
    shapes = {
        down: (5, 3, 84),
        "layers.0.attn.wo_a.weight": (2, 4, 32),
        "layers.0.engram.q_weight": (2, 32),
        "layers.0.engram.k_weight": (2, 32),
    }
    tensors = {
        "blk.0.ffn_down_exps.weight": SimpleNamespace(dims=(256, 3, 5), type="Q2_K"),
        "blk.0.attn_output_a.weight": SimpleNamespace(dims=(32, 8), type="Q8_0"),
        "blk.0.engram_gate.weight": SimpleNamespace(dims=(32, 2), type="F32"),
        loader._ENGRAM: SimpleNamespace(dims=(256, 40), type="Q5_K"),
    }
    mapped, identities = loader._plan(tensors, shapes, {down: (256, 3, 5)}, (256, 40))
    assert identities == {"layers.0.engram.k_weight"}
    assert mapped.keys() == shapes.keys() - identities
    assert set(mapped.values()) == tensors.keys() - {loader._ENGRAM}


def _write_checkpoint(path, shapes):
    data, entries = bytearray(), []
    sources = list(loader._TOP) + [f"blk.0.{name}" for name in loader._LAYER]
    rng = np.random.default_rng(23)
    for source in [*sources, loader._ENGRAM]:
        shape = shapes.get(loader._parameter_name(source))
        if source == loader._ENGRAM:
            shape, code, offsets = (17, 256), 13, (0, 2)
        elif shape is None:
            continue
        elif source.endswith("ffn_gate_exps.weight"):
            code, offsets = 16, ()
        elif source.endswith("_exps.weight"):
            code, offsets = 10, (80, 82)
        elif "_shexp." in source:
            code, offsets = 13, (0, 2)
        elif source.endswith("attn_kv.weight"):
            code, offsets = 14, (208,)
        elif (
            source in ("token_embd.weight", "output.weight")
            or ".attn_output_" in source
            or ".attn_q_" in source
            and "_norm" not in source
        ):
            code, offsets = 8, (0,)
            if len(shape) == 3:
                shape = (shape[0] * shape[1], shape[2])
        else:
            code, offsets = 0, ()
        kind, block, size = _TYPES[code]
        if code:
            packed = _packed(kind, (*shape[:-1], shape[-1] // block, size))
            if code == 16:
                packed[..., :2].view("<f2")[:] = 2**-15
            for offset in offsets:
                packed[..., offset : offset + 2].view("<f2")[:] *= {
                    8: 2**-11,
                    10: 2**-17,
                    13: 2**-16,
                    14: 2**-17,
                }[code]
        else:
            packed = rng.normal(0, 0.02, shape).astype("<f4")
            if "_norm.weight" in source:
                packed.fill(1)
            if source.endswith("ffn_gate_inp.weight"):
                packed = ((packed * 256).round() / 256).astype("<f4")
        data.extend(bytes(-len(data) % 32))
        entries.append(_tensor(source, shape[::-1], code, len(data)))
        data.extend(packed.tobytes())
    path.write_bytes(_shard(entries, data=data))


def _check_packed_experts(mx, experts, tensors, grid, signs):
    dense = {}
    for source, projection in loader._EXPERT_PROJECTIONS.items():
        tensor = tensors[f"blk.0.{source}"]
        weight = getattr(experts, projection).weight
        assert weight.dtype == mx.uint8
        width, rows, count = tensor.dims
        with tensor.view() as raw:
            packed = (
                np.frombuffer(raw, dtype=np.uint8).copy().reshape(-1, tensor.row_bytes)
            )
        np.testing.assert_array_equal(weight, packed.reshape(count, rows, -1))
        values = (
            dequantize_iq2_xxs(packed, grid, signs)
            if tensor.type == "IQ2_XXS"
            else dequantize_q2_k(packed)
        )
        dense[projection] = values.reshape(count, rows, width)

    x = np.random.default_rng(81).normal(0, 2048, (2, 256)).astype(np.float32)
    ids = np.array([[1, 0], [0, 1]], dtype=np.int32)
    up = np.einsum("tsoi,ti->tso", dense["up_proj"][ids], x)
    gate = np.einsum("tsoi,ti->tso", dense["gate_proj"][ids], x)
    assert np.max(np.abs(up)) > 10 and np.max(gate) > 10
    gate = np.minimum(gate, 10)
    hidden = np.clip(up, -10, 10) * gate / (1 + np.exp(-np.maximum(gate, -80)))
    expected = np.einsum("tsoi,tsi->tso", dense["down_proj"][ids], hidden)
    actual = experts(mx.array(x), mx.array(ids))
    assert actual.dtype == mx.float32
    np.testing.assert_allclose(actual, expected, atol=2e-3, rtol=2e-4)


@pytest.mark.requires_mlx
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_tiny_gguf_affine_modules_and_logits(
    tmp_path, monkeypatch, mlx_backend, device
):
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.mla import QuantizedMultiLinear

    from rapid_mlx.models.deepseek_v41_native.model import Model

    mx = mlx_backend
    if device == "gpu" and not mx.metal.is_available():
        pytest.skip("no Metal device")
    monkeypatch.setenv("RAPID_MLX_DSV41_FUSED", "0")
    meta = _metadata(
        embedding_length=256,
        block_count=1,
        context_length=32,
        expert_count=2,
        expert_used_count=1,
        expert_feed_forward_length=512,
        embedding_length_per_layer_input=256,
        **{
            "attention.head_count": 4,
            "attention.key_length": 64,
            "attention.q_lora_rank": 256,
            "attention.output_lora_rank": 32,
            "attention.output_group_count": 2,
            "rope.dimension_count": 32,
            "ple.layers": [0],
            "ple.ngram_size": 2,
            "ple.heads_per_ngram": 1,
            "engram.vocab_size": 17,
            "engram.token_map": list(range(16)),
        },
    )
    model_args = loader.model_args

    def tiny_args(metadata, *, draft_config=None):
        return replace(
            model_args(metadata, draft_config=draft_config), engram_num_embeddings=(17,)
        )

    monkeypatch.setattr(loader, "model_args", tiny_args)
    args = tiny_args(meta)
    expert = nn.Identity()
    assert Model(args, routed_experts={0: expert}).layers[0].ffn.experts is expert
    shapes = {
        name: array.shape for name, array in tree_flatten(Model(args).parameters())
    }
    _write_checkpoint(tmp_path / "tiny.gguf", shapes)
    with mx.stream(getattr(mx, device)), open_gguf(tmp_path) as (_, tensors):
        rng = np.random.default_rng(82)
        grid = rng.integers(1, 32, (256, 8), dtype=np.uint8)
        signs = rng.integers(0, 256, 128, dtype=np.uint8)
        iq_tables = {"IQ2_XXS": (mx.array(grid), mx.array(signs))}
        table = tensors[loader._ENGRAM]
        broken = dict(
            tensors,
            unknown=table,
            **{"token_embd.weight": tensors["output_norm.weight"]},
        )
        del broken["output.weight"], broken[loader._ENGRAM]
        with pytest.raises(
            ValueError, match=r"(?s)unknown.*Engram mmap embedding.*head.weight"
        ):
            loader.load_gguf(meta, broken, iq_tables)
        with pytest.raises(ValueError, match="expected Q5_K"):
            loader.load_gguf(
                meta, tensors | {loader._ENGRAM: tensors["output.weight"]}, iq_tables
            )

        # Imported here: the module needs MLX, absent on Linux runners.
        from rapid_mlx.models.deepseek_v41_native.engram import EngramHasher

        hasher = EngramHasher(args, np.arange(16))
        with pytest.raises(ValueError, match="missing deepseek41.ple"):
            loader.load_gguf(meta, tensors, iq_tables)
        meta = meta | {
            "deepseek41.ple.layer_multipliers": hasher.multipliers.reshape(-1),
            "deepseek41.ple.head_vocab_sizes": hasher.primes.reshape(-1),
            "deepseek41.ple.head_offsets": hasher.offsets.reshape(-1),
        }
        no_map = {k: v for k, v in meta.items() if not k.endswith("engram.token_map")}
        with pytest.raises(ValueError, match="missing deepseek41.engram.token_map"):
            loader.load_gguf(no_map, tensors, iq_tables)
        with pytest.raises(ValueError, match="token map"):
            loader.load_gguf(
                meta | {"deepseek41.engram.token_map": [-1]}, tensors, iq_tables
            )
        with pytest.raises(ValueError, match="head_offsets"):
            loader.load_gguf(
                meta | {"deepseek41.ple.head_offsets": [1]}, tensors, iq_tables
            )
        with pytest.raises(ValueError, match=r"missing IQ tables: \['IQ2_XXS'\]"):
            loader.load_gguf(meta, tensors, {})
        with pytest.raises(ValueError, match="layout differs"):
            loader.load_gguf(
                meta,
                tensors,
                iq_tables,
                draft_config={
                    "hidden_size": 256,
                    "vocab_size": 16,
                    "dspark_target_layer_ids": [0, 1, 2],
                },
            )

        progress = []
        release = Mock(wraps=loader.release_pages)
        monkeypatch.setattr(loader, "release_pages", release)

        def report(done, total):
            assert done == release.call_count
            progress.append((done, total))

        model = loader.load_gguf(meta, tensors, iq_tables, report)
        total = len(tensors) - 1
        assert progress == [(i, total) for i in range(1, total + 1)]
        assert {call.args[0] for call in release.call_args_list} == set(
            tensors.values()
        ) - {table}
        block = model.layers[0]
        assert block.ffn.gate.weight.dtype == mx.bfloat16
        with monkeypatch.context() as route_env:
            route_env.setenv("RAPID_MLX_DSV41_FUSED", "1")
            _check_packed_experts(mx, block.ffn.experts, tensors, grid, signs)
        assert isinstance(model.embed, nn.QuantizedEmbedding)
        assert isinstance(block.attn.wo_a, QuantizedMultiLinear)
        assert block.attn.wo_a.weight.shape == (2, 32, 32)
        assert (
            isinstance(block.attn.wkv, nn.Linear)
            and block.attn.wkv.weight.dtype == mx.bfloat16
        )
        for module, bits in (
            (model.head, 8),
            (block.attn.wq_a, 8),
            (block.attn.wq_b, 8),
            (block.attn.wo_b, 8),
            (block.ffn.shared_experts.w1, 5),
            (block.ffn.shared_experts.w2, 5),
            (block.ffn.shared_experts.w3, 5),
        ):
            assert isinstance(module, nn.QuantizedLinear)
            assert (module.bits, module.group_size) == (bits, 32)
            assert module.weight.dtype == mx.uint32
            assert module.scales.dtype == module.biases.dtype == mx.float32

        indices = np.array([[16, 1], [0, 16]])
        with table.view() as raw:
            rows = dequantize_q5_k(np.frombuffer(raw, dtype=np.uint8).reshape(17, 176))
        np.testing.assert_array_equal(
            block.engram.embed(mx.array(indices)), rows[indices]
        )
        np.testing.assert_array_equal(
            block.engram.k_weight, np.ones((args.hc_mult, args.dim))
        )
        with pytest.raises(IndexError, match="outside GGUF table"):
            loader._engram_rows(table, np.array([17]))

        monkeypatch.setattr(loader, "_DENSE_AFFINE", {})
        reference = loader.load_gguf(meta, tensors, iq_tables)
        ids = mx.array([[1, 5]])
        np.testing.assert_array_equal(
            model.embed(ids).astype(mx.float32), reference.embed(ids).astype(mx.float32)
        )
        cache, reference_cache = model.make_cache(), reference.make_cache()
        for tokens in (ids, mx.array([[7]])):
            actual, expected = model(tokens, cache), reference(tokens, reference_cache)
            assert actual.dtype == expected.dtype == mx.float32
            np.testing.assert_allclose(actual, expected, atol=0.04, rtol=0.02)
