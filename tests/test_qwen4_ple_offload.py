"""Disk PLE parity against the same resident synthetic checkpoints."""

import copy
import gc
import json
import logging

import numpy as np
import pytest

pytestmark = pytest.mark.requires_mlx

mx = pytest.importorskip("mlx.core")
from mlx.utils import tree_flatten
from mlx_lm.utils import load_model
from tokenizers import Tokenizer, models

from rapid_mlx.models.qwen4_exp import Model, ModelArgs, ShardedEmbedding
from rapid_mlx.models.qwen4_ple_offload import (
    MemmapPLEEmbedding,
    _read_tensors,
    close_memmap_ple,
    log_ple_offload_memory,
    ple_offload_model_config,
)
from rapid_mlx.utils import tokenizer as loaders

PREFIX = "language_model.model.layers.0.ple.ple_embedding.ngram_embedding"
LAYOUTS = ["heads-q4", "shards-q4", "hf-q4", "heads-bf16", "shards-bf16"]


def checkpoint(path, layout):
    config = dict(
        model_type="qwen4_moe",
        hidden_size=64,
        num_hidden_layers=2,
        vocab_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=3,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        hc_count=4,
        hc_lowrank=8,
        layer_types=["linear_attention", "full_attention"],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=4,
        indexer_compress_ratio=2,
        ple_layer_ids=[1],
        ple_embed_dim=256,
        ngram_size=3,
        heads_per_ngram=2,
        split_ngram_parts=4,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        eos_token_id=31,
    )
    mx.random.seed(7)
    model = Model(ModelArgs.from_dict(config))
    weights = dict(tree_flatten(model.parameters()))
    embedding = model.layers[0].ple.ple_embedding
    table = embedding.ngram_embedding
    weights = {k: v for k, v in weights.items() if not k.startswith(PREFIX)}
    heads = layout.startswith("heads")
    sizes = (
        embedding.ngram_heads_vocab_sizes.tolist()
        if heads
        else [table.rows_per_shard] * 4
    )
    quantized = layout.endswith("q4")
    group = 64 if heads else 32
    quant = {"bits": 4, "group_size": group}
    # Explicit per-module quantization leaves all other fixture weights floating.
    for name, module in model.named_modules():
        if hasattr(module, "to_quantized") and not name.startswith(PREFIX):
            quant[name] = False
    for i, size in enumerate(sizes):
        stem = (
            str(i)
            if heads
            else f"shard_{i}"
            if layout.startswith("hf")
            else f"shards.{i}"
        )
        name = f"{PREFIX}.{stem}"
        weight = mx.random.normal((size, 64)).astype(mx.bfloat16)
        if quantized:
            for leaf, value in zip(
                ("weight", "scales", "biases"),
                mx.quantize(weight, group_size=group, bits=4),
            ):
                weights[f"{name}.{leaf}"] = value
            quant[name] = {"group_size": group, "bits": 4}
        else:
            weights[f"{name}.weight"] = weight
    if heads:
        for name in (
            "layer_multipliers",
            "ngram_heads_vocab_sizes",
            "ngram_heads_offsets",
        ):
            weights.pop(PREFIX.rsplit(".", 1)[0] + "." + name)
    if quantized:
        config["quantization"] = quant
    (path / "config.json").write_text(json.dumps(config))
    if layout.startswith("hf"):
        parts = [{}, {}]
        for i, (k, v) in enumerate(weights.items()):
            parts[i % 2][k] = v
        mapping = {}
        for i, part in enumerate(parts, 1):
            name = f"model-{i:05d}-of-00002.safetensors"
            mx.save_safetensors(str(path / name), part)
            mapping.update({k: name for k in part})
        (path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": mapping})
        )
    else:
        mx.save_safetensors(str(path / "model.safetensors"), weights)
    Tokenizer(models.WordLevel({"<unk>": 0, "</s>": 31}, unk_token="<unk>")).save(
        str(path / "tokenizer.json")
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "</s>"})
    )
    return config


def load(path, config, monkeypatch, enabled):
    monkeypatch.setenv("RAPID_MLX_QWEN4_PLE_OFFLOAD", str(int(enabled)))
    loaders._register_vendored_archs()
    overlay = loaders._qwen4_quantization_override(config) or {}
    overlay.update(ple_offload_model_config(path, config))
    return load_model(path, model_config=overlay)[0]


def assert_tree_equal(a, b):
    if isinstance(a, mx.array):
        assert isinstance(b, mx.array)
        assert a.dtype == b.dtype and a.shape == b.shape
        assert mx.array_equal(a, b).item()
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_tree_equal(x, y)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_tree_equal(a[k], b[k])
    else:
        assert a == b


def step(models, caches, tokens, **kwargs):
    results = [m(mx.array([tokens]), cache=c, **kwargs) for m, c in zip(models, caches)]
    mx.eval(results, [c.state for cache in caches for c in cache])
    assert_tree_equal(*results)
    assert_tree_equal(*[[c.state for c in cache] for cache in caches])
    return results[0][0] if isinstance(results[0], tuple) else results[0]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_model_parity(tmp_path, monkeypatch, caplog, layout):
    config = checkpoint(tmp_path, layout)
    resident = load(tmp_path, config, monkeypatch, False)
    before = mx.get_active_memory()
    offload = load(tmp_path, config, monkeypatch, True)
    table = offload.layers[0].ple.ple_embedding.ngram_embedding
    assert isinstance(table, MemmapPLEEmbedding) and not table.parameters()
    assert isinstance(
        resident.layers[0].ple.ple_embedding.ngram_embedding, ShardedEmbedding
    )
    assert offload._ple_offload_bytes > 0 and offload._ple_offload_layers == 1
    with caplog.at_level(logging.DEBUG):
        log_ple_offload_memory(offload, before)
    assert (
        "resident memory saved" in caplog.text and "active before/after" in caplog.text
    )
    pair = [resident, offload]
    caches = [m.make_cache() for m in pair]
    for start in range(0, 48, 16):
        step(pair, caches, [(start + i) % 30 for i in range(16)])
    token = 3
    for _ in range(5):
        logits = step(pair, caches, [token])
        token = int(mx.argmax(logits[0, -1]).item())
    for width in (2, 4):
        step(pair, caches, list(range(1, width + 1)), return_hidden=True, n_confirmed=1)
        for cache in caches:
            for layer in cache:
                if hasattr(layer, "restore_rollback"):
                    layer.restore_rollback(1, width)
                else:
                    assert layer.trim(1) == 1
        assert_tree_equal(*[[c.state for c in cache] for cache in caches])
        step(pair, caches, [7])
    snapshots = copy.deepcopy(caches)
    for suffix in ([2, 4, 6], [8, 3, 9, 1]):
        restored = copy.deepcopy(snapshots)
        step(pair, restored, suffix)
        step(pair, restored, [5])
    # Large batched gather during real full-model chunked prefill.
    caches = [m.make_cache() for m in pair]
    for start in range(0, 2048, 256):
        step(pair, caches, [(start + i) % 32 for i in range(256)])
    assert table(mx.array([], dtype=mx.int32)).shape == (0, 64)
    for ids in ([-1], [table.total_rows]):
        with pytest.raises(IndexError):
            table(mx.array(ids))
    for segment in table._segments:
        assert any(np.shares_memory(segment.weight, mm) for mm in table._mmaps.values())
        assert not segment.weight.flags.writeable
    handles = [mm._mmap for mm in table._mmaps.values()]
    close_memmap_ple(offload)
    close_memmap_ple(offload)
    assert not table._segments and not table._mmaps
    assert all(handle.closed for handle in handles)


@pytest.mark.parametrize("enabled", [None, "0", "1"])
@pytest.mark.parametrize("route", ["fallback", "public", "lazy", "strict_false"])
def test_production_loaders(tmp_path, monkeypatch, caplog, enabled, route):
    checkpoint(tmp_path, "shards-bf16")
    monkeypatch.delenv("RAPID_MLX_QWEN4_PLE_OFFLOAD", raising=False)
    if enabled is not None:
        monkeypatch.setenv("RAPID_MLX_QWEN4_PLE_OFFLOAD", enabled)
    loaders._register_vendored_archs()
    with caplog.at_level(logging.DEBUG):
        if route == "fallback":
            model, _ = loaders._load_with_tokenizer_fallback(str(tmp_path))
        elif route == "strict_false":
            model, _ = loaders._load_strict_false(str(tmp_path))
        else:
            model, _ = loaders.load_model_with_fallback(
                str(tmp_path), lazy=route == "lazy"
            )
    table = model.layers[0].ple.ple_embedding.ngram_embedding
    assert isinstance(table, MemmapPLEEmbedding if enabled == "1" else ShardedEmbedding)
    if enabled == "1":
        assert "resident memory saved" in caplog.text
    close_memmap_ple(model)


@pytest.mark.parametrize(
    "model_type", ["qwen4_exp", "qwen4_moe", "qwen4_moe_text", "other"]
)
def test_overlay_precedence(tmp_path, monkeypatch, model_type):
    monkeypatch.setenv("RAPID_MLX_QWEN4_PLE_OFFLOAD", "1")
    cfg = {"model_type": model_type}
    assert bool(ple_offload_model_config(tmp_path, cfg)) == (model_type != "other")
    monkeypatch.setenv("RAPID_MLX_QWEN4_PLE_NVME", "1")
    assert not ple_offload_model_config(tmp_path, cfg)


@pytest.mark.parametrize("value", ["", 1, False])
def test_invalid_path(value):
    with pytest.raises(ValueError, match="nonempty string"):
        ModelArgs(model_type="qwen4_exp", text_config={}, ple_offload_model_path=value)


def test_resident_memory_saved(tmp_path, monkeypatch):
    config = checkpoint(tmp_path, "shards-bf16")
    gc.collect()
    before = mx.get_active_memory()
    resident = load(tmp_path, config, monkeypatch, False)
    resident_bytes = mx.get_active_memory() - before
    del resident
    gc.collect()
    before = mx.get_active_memory()
    offload = load(tmp_path, config, monkeypatch, True)
    offloaded_bytes = mx.get_active_memory() - before
    assert resident_bytes - offloaded_bytes >= offload._ple_offload_bytes
    close_memmap_ple(offload)


@pytest.mark.parametrize("corruption", ["header", "range", "size", "escape"])
def test_invalid_safetensors(tmp_path, corruption):
    path = tmp_path / "model.safetensors"
    if corruption == "header":
        path.write_bytes((2**40).to_bytes(8, "little"))
    elif corruption == "escape":
        # The outside target exists already; this test never writes outside tmp_path.
        path.symlink_to(__file__)
    else:
        info = {
            "dtype": "F32",
            "shape": [1, 64],
            "data_offsets": [0, 256 if corruption == "range" else 4],
        }
        header = json.dumps({PREFIX + ".shards.0.weight": info}).encode()
        path.write_bytes(len(header).to_bytes(8, "little") + header + b"1234")
    with pytest.raises(ValueError):
        _read_tensors(tmp_path)


@pytest.mark.parametrize(
    "prefix", ["model.", "model.language_model.", "language_model.model."]
)
def test_raw_key_normalization(tmp_path, monkeypatch, prefix):
    config = checkpoint(tmp_path, "shards-bf16")
    path = tmp_path / "model.safetensors"
    weights = mx.load(str(path))
    renamed = {
        k.replace("language_model.model.", prefix, 1): v for k, v in weights.items()
    }
    mx.save_safetensors(str(path), renamed)
    model = load(tmp_path, config, monkeypatch, True)
    assert isinstance(
        model.layers[0].ple.ple_embedding.ngram_embedding, MemmapPLEEmbedding
    )
    close_memmap_ple(model)


def test_hf_blob_symlink(tmp_path):
    snapshot = tmp_path / "snapshots" / "revision"
    blobs = tmp_path / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    blob = blobs / "weights.safetensors"
    mx.save_safetensors(
        str(blob), {PREFIX + ".0.weight": mx.zeros((17, 64), dtype=mx.bfloat16)}
    )
    (snapshot / "model.safetensors").symlink_to(blob)
    tensors = _read_tensors(snapshot)
    assert tensors[PREFIX + ".0.weight"][0] == blob.resolve()


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32, mx.bfloat16])
def test_unquantized_gather_dtypes(tmp_path, monkeypatch, dtype):
    config = checkpoint(tmp_path, "shards-bf16")
    path = tmp_path / "model.safetensors"
    weights = mx.load(str(path))
    weights = {
        k: v.astype(dtype) if k.startswith(PREFIX) else v for k, v in weights.items()
    }
    mx.save_safetensors(str(path), weights)
    resident = load(tmp_path, config, monkeypatch, False)
    offload = load(tmp_path, config, monkeypatch, True)
    table = offload.layers[0].ple.ple_embedding.ngram_embedding
    ids = mx.array([[7, 2, 7, 44], [0, 87, 20, 3]])
    assert_tree_equal(
        resident.layers[0].ple.ple_embedding.ngram_embedding(ids), table(ids)
    )
    assert table(mx.array([], dtype=mx.int32)).dtype == dtype
    close_memmap_ple(offload)


@pytest.mark.parametrize(
    "ranges",
    [[("a", 0, 4), ("b", 5, 8)], [("a", 1, 4)], [("a", 0, 4), ("b", 2, 8)]],
)
def test_segments_must_tile_rows(ranges):
    with pytest.raises(ValueError, match="contiguous"):
        MemmapPLEEmbedding({}, ranges, 8)


def test_overlay_resolves_hub_repo_id(monkeypatch, tmp_path):
    """A repo id (lazy load path) maps to its cached snapshot, not a no-op."""
    from rapid_mlx import model_downloads
    from rapid_mlx.utils import tokenizer

    monkeypatch.setenv("RAPID_MLX_QWEN4_PLE_OFFLOAD", "1")
    monkeypatch.delenv("RAPID_MLX_QWEN4_PLE_NVME", raising=False)
    monkeypatch.setattr(
        model_downloads, "snapshot_download", lambda *_a, **_k: str(tmp_path)
    )
    overlay, _ = tokenizer._ple_offload_overlay(
        "org/qwen4-repo", {"model_type": "qwen4_moe"}
    )
    assert overlay == {"ple_offload_model_path": str(tmp_path.resolve())}


def test_no_tables_kept_on_ssd_warns(caplog):
    import types

    from rapid_mlx.models.qwen4_ple_offload import log_ple_offload_memory

    with caplog.at_level("WARNING"):
        log_ple_offload_memory(types.SimpleNamespace(), 0)
    assert "loaded fully into memory" in caplog.text


def _info(tmp_path, name, array):
    path = tmp_path / f"{name}.bin"
    data = np.ascontiguousarray(array)
    data.tofile(path)
    return (str(path), 0, data.shape, data.dtype, data.nbytes)


def _seg(tmp_path, tag, rows, *, dims=64, dtype=np.float32, scales=None, biases=None):
    tensors = {
        f"{tag}.weight": _info(tmp_path, f"{tag}w", np.zeros((rows, dims), dtype))
    }
    if scales is not None:
        tensors[f"{tag}.scales"] = _info(tmp_path, f"{tag}s", scales)
    if biases is not None:
        tensors[f"{tag}.biases"] = _info(tmp_path, f"{tag}b", biases)
    return tensors


def _q4(tmp_path, tag, rows, *, words=8, groups=2, biases=True):
    tensors = {
        f"{tag}.weight": _info(tmp_path, f"{tag}w", np.zeros((rows, words), np.uint32)),
        f"{tag}.scales": _info(
            tmp_path, f"{tag}s", np.zeros((rows, groups), np.float16)
        ),
    }
    if biases:
        b = np.zeros((rows, groups + (biases == "bad")), np.float16)
        tensors[f"{tag}.biases"] = _info(tmp_path, f"{tag}b", b)
    return tensors


@pytest.mark.parametrize(
    "case,match",
    [
        ("rows", "row count mismatch"),
        ("shape", "share shape and dtype"),
        ("quant_dims", "quantization dimensions"),
        ("biases", "biases must match"),
        ("unquantized", "invalid unquantized"),
    ],
)
def test_malformed_segments_are_rejected(tmp_path, case, match):
    if case == "rows":
        tensors, ranges = _seg(tmp_path, "a", 3), [("a", 0, 4)]
    elif case == "shape":
        tensors = {**_seg(tmp_path, "a", 4), **_seg(tmp_path, "b", 4, dims=32)}
        ranges = [("a", 0, 4), ("b", 4, 8)]
    elif case == "quant_dims":
        tensors, ranges = _q4(tmp_path, "a", 4, words=7), [("a", 0, 4)]
    elif case == "biases":
        tensors, ranges = _q4(tmp_path, "a", 4, biases="bad"), [("a", 0, 4)]
    else:
        tensors, ranges = _seg(tmp_path, "a", 4, dtype=np.int32), [("a", 0, 4)]
    with pytest.raises(ValueError, match=match):
        MemmapPLEEmbedding(tensors, ranges, 64)


def test_closed_table_refuses_lookups(tmp_path):
    table = MemmapPLEEmbedding(_seg(tmp_path, "a", 4), [("a", 0, 4)], 64)
    table.close()
    with pytest.raises(RuntimeError, match="closed"):
        table(mx.array([0]))


def test_install_skips_models_without_ple():
    import types

    from rapid_mlx.models.qwen4_ple_offload import install_memmap_ple

    model = types.SimpleNamespace(layers=[types.SimpleNamespace(ple=None)])
    weights = {"w": 1}
    assert install_memmap_ple(model, weights, "/nonexistent") is weights


def test_install_failure_closes_tables(tmp_path, monkeypatch):
    from rapid_mlx.models import qwen4_ple_offload

    config = checkpoint(tmp_path, "shards-bf16")
    model = load(tmp_path, config, monkeypatch, False)
    closed = []
    monkeypatch.setattr(qwen4_ple_offload, "close_memmap_ple", closed.append)

    def boom(*_a, **_k):
        raise ValueError("boom")

    monkeypatch.setattr(qwen4_ple_offload, "MemmapPLEEmbedding", boom)
    with pytest.raises(ValueError, match="boom"):
        qwen4_ple_offload.install_memmap_ple(model, {}, tmp_path)
    assert closed == [model]


def test_overlay_refuses_uncached_hub_repo(monkeypatch):
    from rapid_mlx import model_downloads
    from rapid_mlx.utils import tokenizer

    monkeypatch.setenv("RAPID_MLX_QWEN4_PLE_OFFLOAD", "1")

    def missing(*_a, **_k):
        raise OSError("not cached")

    monkeypatch.setattr(model_downloads, "snapshot_download", missing)
    with pytest.raises(RuntimeError, match="rapid-mlx pull org/qwen4-repo"):
        tokenizer._ple_offload_overlay("org/qwen4-repo")


def test_ssd_mode_without_tables_warns_at_load(monkeypatch, caplog):
    from rapid_mlx.utils import tokenizer

    monkeypatch.setenv("RAPID_MLX_QWEN4_PLE_OFFLOAD", "1")
    with caplog.at_level("WARNING"):
        tokenizer._log_ple_offload(object(), {}, 0)
    assert "loading fully into memory" in caplog.text
