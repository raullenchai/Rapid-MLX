"""Synthetic checkpoints for the DeepSeek V4.1 GGUF loader."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rapid_mlx.models.deepseek_v41_native import gguf_load as loader
from rapid_mlx.models.deepseek_v41_native.config import ModelArgs
from rapid_mlx.models.deepseek_v41_native.gguf import _TYPES, open_gguf
from rapid_mlx.models.deepseek_v41_native.gguf_quants import dequantize_q5_k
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
            for offset in offsets:
                packed[..., offset : offset + 2].view("<f2")[:] *= {
                    8: 2**-11,
                    13: 2**-16,
                    14: 2**-17,
                }[code]
        else:
            packed = rng.normal(0, 0.02, shape).astype("<f4")
            if "_norm.weight" in source:
                packed.fill(1)
        data.extend(bytes(-len(data) % 32))
        entries.append(_tensor(source, shape[::-1], code, len(data)))
        data.extend(packed.tobytes())
    path.write_bytes(_shard(entries, data=data))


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
    args = ModelArgs(
        vocab_size=16,
        n_layers=1,
        dim=256,
        max_seq_len=32,
        n_heads=4,
        head_dim=64,
        rope_head_dim=32,
        q_lora_rank=256,
        o_lora_rank=32,
        o_groups=2,
        n_routed_experts=2,
        n_activated_experts=1,
        moe_inter_dim=256,
        engram_layer_ids=(0,),
        engram_num_embeddings=(17,),
        engram_vocab_size=17,
        engram_max_ngram_size=2,
        engram_n_heads=1,
        engram_head_dim=256,
    )
    expert = nn.Identity()
    assert Model(args, routed_experts={0: expert}).layers[0].ffn.experts is expert
    shapes = {
        name: array.shape for name, array in tree_flatten(Model(args).parameters())
    }
    _write_checkpoint(tmp_path / "tiny.gguf", shapes)
    with mx.stream(getattr(mx, device)), open_gguf(tmp_path) as (_, tensors):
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
            loader.load_dense_gguf(args, {}, broken)
        with pytest.raises(ValueError, match="expected Q5_K"):
            loader.load_dense_gguf(
                args, {}, tensors | {loader._ENGRAM: tensors["output.weight"]}
            )

        token_meta = {"deepseek41.engram.token_map": list(range(16))}
        # Imported here: the module needs MLX, absent on Linux runners.
        from rapid_mlx.models.deepseek_v41_native.engram import EngramHasher

        hasher = EngramHasher(args, np.arange(16))
        meta = token_meta | {
            "deepseek41.ple.layer_multipliers": hasher.multipliers.reshape(-1),
            "deepseek41.ple.head_vocab_sizes": hasher.primes.reshape(-1),
            "deepseek41.ple.head_offsets": hasher.offsets.reshape(-1),
        }
        with pytest.raises(ValueError, match="missing deepseek41.ple"):
            loader.load_dense_gguf(args, token_meta, tensors)
        with pytest.raises(ValueError, match="missing deepseek41.engram.token_map"):
            loader.load_dense_gguf(args, {}, tensors)
        with pytest.raises(ValueError, match="token map"):
            loader.load_dense_gguf(args, {"deepseek41.engram.token_map": [-1]}, tensors)
        with pytest.raises(ValueError, match="head_offsets"):
            loader.load_dense_gguf(
                args, meta | {"deepseek41.ple.head_offsets": [1]}, tensors
            )

        progress = []
        release = Mock(wraps=loader.release_pages)
        monkeypatch.setattr(loader, "release_pages", release)

        def report(done, total):
            assert done == release.call_count
            progress.append((done, total))

        model = loader.load_dense_gguf(args, meta, tensors, report)
        total = len(tensors) - 1
        assert progress == [(i, total) for i in range(1, total + 1)]
        assert {call.args[0] for call in release.call_args_list} == set(
            tensors.values()
        ) - {table}
        block = model.layers[0]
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
        reference = loader.load_dense_gguf(args, meta, tensors)
        ids = mx.array([[1, 5]])
        np.testing.assert_array_equal(
            model.embed(ids).astype(mx.float32), reference.embed(ids).astype(mx.float32)
        )
        cache, reference_cache = model.make_cache(), reference.make_cache()
        for tokens in (ids, mx.array([[7]])):
            actual, expected = model(tokens, cache), reference(tokens, reference_cache)
            assert actual.dtype == expected.dtype == mx.float32
            np.testing.assert_allclose(actual, expected, atol=0.04, rtol=0.02)
