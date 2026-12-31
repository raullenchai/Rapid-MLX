"""Synthetic checkpoints for the DeepSeek V4.1 GGUF loader."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rapid_mlx.models.deepseek_v41_native import gguf_load as loader
from rapid_mlx.models.deepseek_v41_native.config import ModelArgs
from rapid_mlx.models.deepseek_v41_native.gguf import _TYPES, open_gguf
from rapid_mlx.models.deepseek_v41_native.gguf_quants import (
    DENSE_DECODERS,
    dequantize_q5_k,
)
from rapid_mlx.models.deepseek_v41_native.iq_codebook import _FORMATS, _ROUTE_FORMATS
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


# Written out here, so that a swap in the loader's own tables fails the tests.
_ROUTED = {
    "blk.0.ffn_gate_exps.weight": "gate_proj",
    "blk.0.ffn_up_exps.weight": "up_proj",
    "blk.0.ffn_down_exps.weight": "down_proj",
}
_SHARED = {
    "blk.0.ffn_gate_shexp.weight": "w1",
    "blk.0.ffn_down_shexp.weight": "w2",
    "blk.0.ffn_up_shexp.weight": "w3",
}


def _metadata(**fields):
    defaults = {
        key: list(value) if isinstance(value, tuple) else value
        for key, name in loader._META_ARGS.items()
        for value in [getattr(ModelArgs, name)]
    }
    return {
        "general.architecture": "deepseek41",
        "tokenizer.ggml.tokens": [str(i) for i in range(16)],
        "deepseek41.expert_gating_func": 4,
        "deepseek41.hash_layer_count": 0,
        **{f"deepseek41.{key}": value for key, value in (defaults | fields).items()},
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


def test_model_args_rejects_missing_and_malformed_settings():
    metadata = _metadata()
    for key in (
        "tokenizer.ggml.tokens",
        "deepseek41.expert_gating_func",
        "deepseek41.block_count",
        "deepseek41.rope.scaling.factor",
    ):
        absent = {name: value for name, value in metadata.items() if name != key}
        with pytest.raises(ValueError, match=f"missing {key}$"):
            loader.model_args(absent)
    for key, value in (
        ("block_count", "40"),
        ("block_count", 40.5),
        ("block_count", True),
        ("block_count", float("inf")),
        ("rope.freq_base", float("nan")),
        ("rope.freq_base", None),
        ("expert_weights_norm", 1),
        ("attention.compress_ratios", 2),
        ("ple.layers", [1.5]),
    ):
        with pytest.raises(ValueError, match=f"deepseek41.{key}"):
            loader.model_args(metadata | {f"deepseek41.{key}": value})
    # Real files store this whole number as a float.
    whole = metadata | {"deepseek41.rope.scaling.yarn_beta_fast": 32.0}
    assert loader.model_args(whole).beta_fast == 32
    for used in (0, 5):
        counts = _metadata(expert_count=4, expert_used_count=used)
        with pytest.raises(ValueError, match=f"{used} experts per token but has 4"):
            loader.model_args(counts)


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


def _write_checkpoint(path, shapes, route_code):
    data, entries = bytearray(), []
    sources = list(loader._TOP) + [f"blk.0.{name}" for name in loader._LAYER]
    rng = np.random.default_rng(23)
    for source in [*sources, loader._ENGRAM]:
        shape = shapes.get(loader._parameter_name(source))
        if source == loader._ENGRAM:
            shape, code, offsets = (17, 256), 13, (0, 2)
        elif shape is None:
            continue
        elif source.endswith(("ffn_gate_exps.weight", "ffn_down_exps.weight")):
            code = route_code if "gate" in source else 10
            offsets = (80, 82) if code == 10 else ()
        elif source.endswith("ffn_up_exps.weight"):
            code = 10 if route_code == 16 else route_code
            offsets = (80, 82) if code == 10 else ()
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
            if "_up_" in source:  # Gate and up have one shape: keep them distinct.
                packed = np.roll(packed, 1, axis=0)
            if kind in _FORMATS:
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


def _packed_rows(tensor):
    with tensor.view() as raw:
        return np.frombuffer(raw, dtype=np.uint8).copy().reshape(-1, tensor.row_bytes)


def _check_packed_experts(mx, experts, tensors, iq_tables):
    dense = {}
    for source, projection in _ROUTED.items():
        tensor = tensors[source]
        weight = getattr(experts, projection).weight
        assert weight.dtype == mx.uint8
        width, rows, count = tensor.dims
        packed = _packed_rows(tensor)
        np.testing.assert_array_equal(weight, packed.reshape(count, rows, -1))
        tables = [
            np.asarray(t) for t in iq_tables.get(tensor.type, ()) if t is not None
        ]
        values = _ROUTE_FORMATS[tensor.type][2](packed, *tables)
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


def _tiny_checkpoint(tmp_path, monkeypatch, route_code):
    from mlx.utils import tree_flatten

    from rapid_mlx.models.deepseek_v41_native.model import Model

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
    shapes = {
        name: array.shape for name, array in tree_flatten(Model(args).parameters())
    }
    _write_checkpoint(tmp_path / "tiny.gguf", shapes, route_code)
    return args, meta


def _iq_tables(mx, kind):
    """Random tables with the shape and type that a route format needs."""
    if kind == "Q2_K":
        return {}
    rng = np.random.default_rng(82)
    dtype = np.int8 if kind == "IQ1_S" else np.uint8
    grid = mx.array(rng.integers(1, 32, _FORMATS[kind][1], dtype=dtype))
    signs = mx.array(rng.integers(0, 256, 128, dtype=np.uint8))
    return {kind: (grid, None if kind in ("IQ2_S", "IQ1_S") else signs)}


def _engram_layout(hasher):
    return {
        "deepseek41.ple.layer_multipliers": hasher.multipliers.reshape(-1),
        "deepseek41.ple.head_vocab_sizes": hasher.primes.reshape(-1),
        "deepseek41.ple.head_offsets": hasher.offsets.reshape(-1),
    }


@pytest.mark.requires_mlx
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_tiny_gguf_affine_modules_and_logits(
    tmp_path, monkeypatch, mlx_backend, device
):
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.mla import QuantizedMultiLinear

    mx = mlx_backend
    if device == "gpu" and not mx.metal.is_available():
        pytest.skip("no Metal device")
    monkeypatch.setenv("RAPID_MLX_DSV41_FUSED", "0")
    args, meta = _tiny_checkpoint(tmp_path, monkeypatch, route_code=16)
    with mx.stream(getattr(mx, device)), open_gguf(tmp_path) as (_, tensors):
        iq_tables = _iq_tables(mx, "IQ2_XXS")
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
        meta = meta | _engram_layout(hasher)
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
        grid, signs = iq_tables["IQ2_XXS"]
        for bad in (
            (grid[:-1], signs),
            (grid.astype(mx.int8), signs),
            (np.asarray(grid), signs),
            (grid, signs[:-1]),
            (grid, None),
        ):
            with (
                monkeypatch.context() as unread,
                pytest.raises(ValueError, match=r"invalid IQ tables: \['IQ2_XXS'\]"),
            ):
                unread.setattr(
                    loader, "_packed_matrix", lambda *_: pytest.fail("read weights")
                )
                loader.load_gguf(meta, tensors, {"IQ2_XXS": bad})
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
            _check_packed_experts(mx, block.ffn.experts, tensors, iq_tables)
        trainable = dict(tree_flatten(model.trainable_parameters()))
        assert not [name for name in trainable if ".experts." in name]
        # The packed coefficients decode to exactly the stored values.
        for source, name in _SHARED.items():
            module = getattr(block.ffn.shared_experts, name)
            decoded = mx.dequantize(
                module.weight, module.scales, module.biases, group_size=32, bits=5
            )
            expected = DENSE_DECODERS["Q5_K"](_packed_rows(tensors[source]))
            assert np.ptp(expected) > 0
            np.testing.assert_allclose(decoded, expected, rtol=1e-5, atol=1e-9)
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


@pytest.mark.requires_mlx
@pytest.mark.parametrize("code", [10, 17, 18, 19, 22])
def test_every_route_format_loads(tmp_path, monkeypatch, mlx_backend, code):
    mx = mlx_backend
    monkeypatch.setenv("RAPID_MLX_DSV41_FUSED", "0")
    args, meta = _tiny_checkpoint(tmp_path, monkeypatch, route_code=code)
    from rapid_mlx.models.deepseek_v41_native.engram import EngramHasher

    kind = _TYPES[code][0]
    iq_tables = _iq_tables(mx, kind)
    meta |= _engram_layout(EngramHasher(args, np.arange(16)))
    with mx.stream(mx.cpu), open_gguf(tmp_path) as (_, tensors):
        assert tensors["blk.0.ffn_up_exps.weight"].type == kind
        model = loader.load_gguf(meta, tensors, iq_tables)
        _check_packed_experts(mx, model.layers[0].ffn.experts, tensors, iq_tables)


@pytest.mark.requires_mlx
def test_new_token_map_keeps_the_loaded_row_offsets(mlx_backend):
    from types import SimpleNamespace as Namespace

    from rapid_mlx.models.deepseek_v41_native.engram import EngramHasher
    from rapid_mlx.models.deepseek_v41_native.model import Model

    args = ModelArgs(
        engram_layer_ids=(0,),
        engram_num_embeddings=(17,),
        engram_max_ngram_size=2,
        engram_vocab_size=17,
        engram_n_heads=1,
    )
    model = Namespace(args=args, engram_hasher=None)
    Model.set_token_map(model, np.arange(16))
    fresh = EngramHasher(args, np.arange(16)).offsets
    np.testing.assert_array_equal(model.engram_hasher.offsets, fresh)
    model.engram_hasher.offsets = fresh + 1000  # What a concatenated table does.
    Model.set_token_map(model, np.arange(16)[::-1])
    np.testing.assert_array_equal(model.engram_hasher.offsets, fresh + 1000)
    assert model.engram_hasher.token_map[0] == 15
