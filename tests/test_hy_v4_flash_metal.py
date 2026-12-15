"""Native MLX checks; CPU graph tests do not substitute for these."""

import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
pytestmark = pytest.mark.requires_mlx

from rapid_mlx.models.hy_v4_flash import Model
from tests.test_hy_v4_flash import tiny


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_native_forward_chunked_decode_and_trim(dtype):
    if not mx.metal.is_available():
        pytest.skip("Metal is unavailable")
    mx.random.seed(17)
    model = Model(tiny())
    from mlx.utils import tree_flatten

    weights = {
        k: v.astype(dtype)
        if model.cast_predicate(k) and mx.issubdtype(v.dtype, mx.floating)
        else v
        for k, v in tree_flatten(model.parameters())
    }
    model.load_weights(list(model.sanitize(weights).items()))
    tolerance = 3e-5 if dtype == mx.float32 else 2e-2
    tokens = mx.array([[1, 2, 3, 4, 5]])
    whole = model(tokens)
    for split in range(1, tokens.shape[1]):
        cache = model.make_cache()
        first = model(tokens[:, :split], cache)
        second = model(tokens[:, split:], cache)
        mx.eval(whole, first, second)
        assert mx.allclose(
            mx.concatenate((first, second), axis=1), whole, atol=tolerance
        ).item()
    for layer in cache:
        layer.trim(2)
    replay = model(tokens[:, -2:], cache)
    mx.eval(replay)
    assert mx.allclose(replay, whole[:, -2:], atol=tolerance).item()


def test_native_affine_checkpoint_roundtrip(tmp_path, monkeypatch):
    import json
    import sys
    from dataclasses import asdict

    from mlx.utils import tree_flatten
    from mlx_lm.utils import load_model, quantize_model

    from rapid_mlx.models import hy_v4_flash

    args = tiny(
        hidden_size=64,
        vocab_size=128,
        intermediate_size=64,
        q_lora_rank=64,
        kv_lora_rank=64,
        routed_expert_hidden_size=64,
        moe_intermediate_size=64,
        engram_n_embed_per_ngram=192,
    )
    model, config = quantize_model(Model(args), asdict(args), 32, 4)
    assert model.layers[1].engram_layer.multi_head_embedding.embedding.group_size == 32
    assert model.layers[0].self_attn.q_a_proj.group_size == 64
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setitem(sys.modules, "mlx_lm.models.hy_v4_flash", hy_v4_flash)
    loaded, _ = load_model(tmp_path, lazy=True)
    tokens = mx.array([[1, 2, 3]])
    expected, actual = model(tokens), loaded(tokens)
    mx.eval(expected, actual)
    assert mx.allclose(expected, actual, atol=1e-5).item()


def test_native_cache_merge_preserves_independent_request_histories():
    from mlx_lm.models.cache import CacheList

    model = Model(tiny())
    first_cache, second_cache = model.make_cache(), model.make_cache()
    model(mx.array([[1, 2, 3, 4]]), first_cache)
    model(mx.array([[3, 4]]), second_cache)
    merged = [
        CacheList.merge([first, second])
        for first, second in zip(first_cache, second_cache)
    ]
    batched = model(mx.array([[5], [5]]), merged)
    first = model(mx.array([[5]]), first_cache)
    second = model(mx.array([[5]]), second_cache)
    mx.eval(batched, first, second)
    assert mx.allclose(
        batched, mx.concatenate((first, second), axis=0), atol=3e-5
    ).item()


@pytest.mark.parametrize("length", [1, 64])
@pytest.mark.parametrize("total", [513, 1023, 1024, 1025, 2047, 2048, 2049, 4097])
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("window", [512, 1025])
def test_swa_aligned_attention_is_bit_exact(length, total, quantized, window):
    if not mx.metal.is_available():
        pytest.skip("Metal is unavailable")
    import mlx.nn as nn

    from rapid_mlx.models import hy_v4_flash_ops as ops
    from rapid_mlx.models.hy_v4_flash import _SWA_REDUCTION_ALIGNMENT

    mx.random.seed(93)
    project = nn.Linear(64, 192, bias=False)
    project.weight = project.weight.astype(mx.bfloat16)
    if quantized:
        project = nn.QuantizedLinear.from_linear(project, group_size=64, bits=8)
    latent = mx.random.normal((2, total, 64)).astype(mx.bfloat16)
    pe = mx.random.normal((2, total, 32)).astype(mx.bfloat16)
    q = mx.random.normal((2, 2, length, 64)).astype(mx.bfloat16)
    sink = mx.array([0.2, -0.3], dtype=mx.float32)
    offsets = mx.array([total - length, -2])[:, None]
    positions = offsets + mx.arange(length)
    kp = offsets + length - total + mx.arange(total)
    allowed = (
        (kp[:, None] <= positions[..., None])
        & (kp[:, None] > positions[..., None] - window)
        & (kp[:, None] >= 0)
    )
    span = window + length - 1
    start = max(0, total - span)
    align = _SWA_REDUCTION_ALIGNMENT
    aligned = max(0, ((total - max(align, span)) // align) * align)

    def attend(start, padding):
        expanded = project(latent[:, start:]).reshape(2, total - start, 2, 96)
        k = mx.concatenate(
            (
                expanded[..., :32],
                mx.broadcast_to(pe[:, start:, None], (2, total - start, 2, 32)),
            ),
            axis=-1,
        )
        return ops.attention(
            q,
            k.transpose(0, 2, 1, 3),
            expanded[..., 32:].transpose(0, 2, 1, 3),
            allowed[..., start:],
            sink,
            mx,
            leading_padding=padding,
        )

    expected, actual = attend(0, 0), attend(start, start - aligned)
    mx.eval(expected, actual)
    assert mx.array_equal(actual, expected).item()


def test_swa_production_attention_is_bit_exact_across_context_lengths(monkeypatch):
    monkeypatch.setenv("RAPID_MLX_HY4_ABSORBED_MLA", "0")
    if not mx.metal.is_available():
        pytest.skip("Metal is unavailable")
    import mlx.nn as nn
    from mlx_lm.models.cache import CacheList, KVCache

    from rapid_mlx.models import hy_v4_flash as hy
    from rapid_mlx.models import hy_v4_flash_ops as ops

    mx.random.seed(19)
    args = tiny(
        hidden_size=64,
        vocab_size=128,
        intermediate_size=64,
        q_lora_rank=64,
        kv_lora_rank=64,
        swa_num_attention_heads=2,
        swa_qk_nope_head_dim=32,
        swa_qk_rope_head_dim=32,
        swa_v_head_dim=64,
        sliding_window=512,
        layer_types=["sliding_attention"],
        num_hidden_layers=1,
        engram_layer_ids=[],
    )
    attn = hy.Attention(args, 0)
    attn.kv_b_proj.weight = attn.kv_b_proj.weight.astype(mx.bfloat16)
    attn.kv_b_proj = nn.QuantizedLinear.from_linear(
        attn.kv_b_proj, group_size=64, bits=8
    )
    x = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
    total = 2049
    cache = CacheList(KVCache(), KVCache(), KVCache())
    cache[0].keys = mx.random.normal((1, 1, total - 1, 64)).astype(mx.bfloat16)
    cache[0].values = mx.random.normal((1, 1, total - 1, 32)).astype(mx.bfloat16)
    cache[0].offset = total - 1
    cache[1].offset = total - 1

    cache_ref = CacheList(KVCache(), KVCache(), KVCache())
    cache_ref[0].keys = mx.array(cache[0].keys)
    cache_ref[0].values = mx.array(cache[0].values)
    cache_ref[0].offset = total - 1
    cache_ref[1].offset = total - 1
    orig_window = attn._args.sliding_window
    actual = attn(x, cache)
    # Reference: run with full history (window >= total is NOT equivalent mask,
    # so call ops.attention directly with full history + original window mask).
    positions = mx.array([[total - 1]])
    qc = attn.q_a_layernorm(attn.q_a_proj(x))
    q = ops.rope(attn.q_b_proj(qc).reshape(1, 1, 2, 64), positions, 32, attn._theta, mx)
    kv = attn.kv_a_proj_with_mqa(x)
    lat, pe = cache_ref[0].update_and_fetch(
        attn.kv_a_layernorm(kv[..., :64])[:, None],
        ops.rope(kv[..., 64:], positions, 32, attn._theta, mx)[:, None],
    )
    exp = attn.kv_b_proj(lat[:, 0]).reshape(1, total, 2, 96)
    k = mx.concatenate(
        (exp[..., :32], mx.broadcast_to(pe[:, 0, :, None, :], (1, total, 2, 32))),
        axis=-1,
    )
    kp = mx.arange(total)[None, :]
    allowed = (kp[:, None] <= positions[..., None]) & (
        kp[:, None] > positions[..., None] - orig_window
    )
    ref = ops.attention(
        q.transpose(0, 2, 1, 3),
        k.transpose(0, 2, 1, 3),
        exp[..., 32:].transpose(0, 2, 1, 3),
        allowed,
        attn.learnable_sink_param,
        mx,
    )
    ref = attn.o_proj(
        ref.transpose(0, 2, 1, 3).reshape(1, 1, -1) * mx.sigmoid(attn.linear_gate(x))
    )
    if attn.post_proj_norm is not None:
        ref = attn.post_proj_norm(ref)
    mx.eval(actual, ref)
    assert mx.array_equal(actual, ref).item()


@pytest.mark.parametrize("layer_idx", [0, 1])
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("length", [1, 4])
def test_absorbed_native_parity(monkeypatch, layer_idx, quantized, length):
    if not mx.metal.is_available():
        pytest.skip("Metal is unavailable")
    import mlx.nn as nn
    from mlx_lm.models.cache import BatchKVCache

    from rapid_mlx.models.hy_v4_flash import Attention

    mx.random.seed(29)
    args = tiny(
        kv_lora_rank=64,
        qk_nope_head_dim=64,
        v_head_dim=64,
        swa_qk_nope_head_dim=64,
        swa_v_head_dim=64,
    )
    layer = Attention(args, layer_idx)
    if quantized:
        layer.kv_b_proj = nn.QuantizedLinear.from_linear(
            layer.kv_b_proj, group_size=64, bits=8
        )
    x = mx.random.normal((2, length, args.hidden_size))
    latent = mx.random.normal((2, 1, 10, 64))
    pe = mx.random.normal((2, 1, 10, 2))
    raw = mx.random.normal((2, 1, 10, 4 if layer_idx == 0 else 0))

    def run(enabled):
        monkeypatch.setenv("RAPID_MLX_HY4_ABSORBED_MLA", enabled)
        cache = [BatchKVCache(left_padding=[0, 3]) for _ in range(2)]
        cache[0].update_and_fetch(latent, pe)
        cache[1].update_and_fetch(raw, mx.zeros((2, 1, 10, 0)))
        out = layer(x, cache)
        mx.eval(out)
        return out

    actual, expected = run("1"), run("0")
    if length == 4:
        assert mx.array_equal(actual, expected).item()
    else:
        assert mx.allclose(actual, expected, atol=3e-5, rtol=3e-5).item()


def test_compiled_quantized_decode_graphs(monkeypatch, tmp_path):
    import io
    from dataclasses import asdict

    from mlx_lm.utils import quantize_model

    from rapid_mlx.models import hy_v4_flash as hy
    from rapid_mlx.models.engram_offload import DiskQuantizedEngramEmbedding

    widths = "hidden_size intermediate_size q_lora_rank kv_lora_rank routed_expert_hidden_size moe_intermediate_size"
    args = tiny(**dict.fromkeys(widths.split(), 64), engram_n_embed_per_ngram=192)
    model, _ = quantize_model(Model(args), asdict(args), 32, 4)
    emb = model.layers[1].engram_layer.multi_head_embedding.embedding
    path = tmp_path / "rows.safetensors"
    fields = ("weight", "scales", "biases")
    weights = {k: getattr(emb, k).astype(mx.bfloat16) for k in fields[1:]}
    mx.save_safetensors(str(path), dict(weight=emb.weight, **weights))
    keys = {k + "_key": k for k in fields}
    reader = DiskQuantizedEngramEmbedding(
        path, **keys, num_embeddings=36, dim=96, group_size=32, bits=4
    )
    model.layers[1].engram_layer.multi_head_embedding.embedding = reader
    model.eval()
    traces, compile_fn = [], mx.compile

    def compile_record(fn):
        return compile_fn(lambda *a: (traces.append(1), fn(*a))[1])

    monkeypatch.setattr(mx, "compile", compile_record)
    monkeypatch.setattr(mx, "async_eval", lambda *a, **k: None)
    try:
        caches = [model.make_cache(), model.make_cache()]
        for step in range(9):
            warm_traces = len(traces)
            outputs, counts = [], []
            for enabled, cache in zip(("1", "0"), caches):
                monkeypatch.setenv(hy._COMPILED_DECODE_ENV, enabled)
                tokens = mx.array([[step, step + 1]] if step == 0 else [[step]])
                out = model(tokens, cache)
                dot = io.StringIO()
                mx.export_to_dot(dot, out)
                counts.append(dot.getvalue().count("shape=rectangle"))
                outputs.append(out)
            tol = 0 if step == 0 else 3e-5
            assert mx.allclose(*outputs, atol=tol, rtol=tol).item()
            assert step < 6 or len(traces) == warm_traces and counts[0] < counts[1]
    finally:
        reader.close()
