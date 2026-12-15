import json
from dataclasses import asdict

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
pytest.importorskip("mlx_lm")
pytestmark = pytest.mark.requires_mlx

from mlx_lm.models.base import create_attention_mask

from rapid_mlx.models.qwen4_exp import Model, ModelArgs
from rapid_mlx.models.qwen4_loop import FORMAT, Qwen4Loop, load_loop_adapter
from tests.test_qwen4_exp_vendored import _args


def _adapter(passes):
    meta = dict(
        format=FORMAT,
        num_passes=passes,
        core_start=1,
        core_end=3,
        hc_count=4,
        hidden_size=8,
        mixer_layers=[2],
        mixer_source="core_exit",
        s_hat_mode="rms_match",
        delta_rms_match=True,
        loop_cd_omega=0.0,
    )
    matrices = {
        "workspace_entry.entry_a_t": (64, 3),
        "workspace_entry.entry_b_t": (3, 32),
        "mixer.2.mix_a_t": (32, 3),
        "mixer.2.mix_b_t": (3, 32),
    }
    vectors = [
        "workspace_entry.norm_a.weight",
        "workspace_entry.norm_s.weight",
        "mixer.2.norm.weight",
    ]
    for p in range(1, passes):
        vectors += [
            f"pass.{p}.workspace_entry.gs_tanh",
            f"pass.{p}.workspace_entry.gm_tanh",
            f"pass.{p}.mixer.2.gamma_tanh",
            f"pass.{p}.mixer.2.one_plus_dkappa_tanh",
        ]
    rng = np.random.default_rng(42)
    return meta, {
        key: rng.uniform(-0.3, 0.3, shape).astype(np.float32)
        for key, shape in (matrices | dict.fromkeys(vectors, (4, 8))).items()
    }


def _model():
    mx.random.seed(0)
    args = _args(
        num_hidden_layers=4, layer_types=["linear_attention", "full_attention"] * 2
    )
    return Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))


def test_gates_match_numpy():
    model = _model()
    meta, w = _adapter(2)
    loop = Qwen4Loop(model.model.args, 2, meta, {k: mx.array(v) for k, v in w.items()})
    rng = np.random.default_rng(5)
    anchor, previous, hidden = rng.standard_normal((3, 2, 3, 32), dtype=np.float32)

    def rms(x):
        return np.sqrt(np.mean(x.reshape(2, 3, 4, 8) ** 2, axis=-1) + 1e-6).repeat(
            8, axis=-1
        )

    def norm(x, key):
        return x / rms(x) * w[key].flatten()

    ns = norm(previous, "workspace_entry.norm_s.weight")
    na = norm(anchor, "workspace_entry.norm_a.weight")
    entry_a, entry_b = w["workspace_entry.entry_a_t"], w["workspace_entry.entry_b_t"]
    delta = np.concatenate([ns, na], axis=-1) @ entry_a @ entry_b
    gs = w["pass.1.workspace_entry.gs_tanh"].flatten()
    gm = w["pass.1.workspace_entry.gm_tanh"].flatten()
    matched = delta * rms(anchor) / rms(delta)
    expected_entry = anchor + gs * (ns * rms(anchor) - anchor) + gm * matched
    mix_a, mix_b = w["mixer.2.mix_a_t"], w["mixer.2.mix_b_t"]
    delta = norm(previous, "mixer.2.norm.weight") @ mix_a @ mix_b
    gamma = w["pass.1.mixer.2.gamma_tanh"].flatten()
    gain = w["pass.1.mixer.2.one_plus_dkappa_tanh"].flatten()
    expected_mix = hidden * gain + gamma * delta * rms(hidden) / rms(delta)
    entry = loop.workspace_entry(mx.array(anchor), mx.array(previous), 0)
    mixed = loop.mix(mx.array(hidden), mx.array(previous), 0, 2)
    np.testing.assert_allclose(entry, expected_entry, atol=1e-5, rtol=0)
    np.testing.assert_allclose(mixed, expected_mix, atol=1e-5, rtol=0)


def _write_adapter(path, meta, weights):
    (path / "loop_adapter_mlx.json").write_text(json.dumps(meta))
    mx.save_safetensors(
        str(path / "loop_adapter_mlx.safetensors"),
        {k: mx.array(v) for k, v in weights.items()},
    )


@pytest.mark.parametrize("passes", [2, 3])
def test_loop_prefill_and_decode_match_full_forward(tmp_path, passes):
    model = _model()
    # Inference mode on the text model only: exercises the eager per-layer
    # dispatch without switching the tiny layers onto fused Metal kernels.
    model.model._training = False
    _write_adapter(tmp_path, *_adapter(passes))
    load_loop_adapter(model, passes, str(tmp_path))
    tokens = mx.array([[1, 2, 3, 4]])
    full = model(tokens)
    cache = model.make_cache()
    assert full.shape == (1, 4, 32)
    assert len(cache) == 4 + 2 * (passes - 1)
    assert len({id(c) for c in cache}) == len(cache)
    core_types = [type(cache[1]), type(cache[2])]
    assert [type(c) for c in cache[4:]] == core_types * (passes - 1)
    mx.eval(model(tokens[:, :-1], cache=cache))
    decode = model(tokens[:, -1:], cache=cache)
    np.testing.assert_allclose(decode, full[:, -1:], rtol=1e-5, atol=1e-5)
    for i in [1, 3, *range(4, len(cache), 2)]:
        assert cache[i][0].offset == cache[i][1].offset == 4


def test_loop_off_matches_stock_forward():
    model = _model()
    assert model.model.loop is None
    assert len(model.make_cache()) == len(model.layers)
    tokens = mx.array([[1, 2, 3]])
    embed = model.model.embed_tokens
    h = mx.tile(embed(tokens), (1, 1, 4))
    attention_mask = create_attention_mask(h, None)
    for layer in model.layers:
        h = layer(
            h,
            input_ids=tokens,
            mask=None if layer.is_linear else attention_mask,
            cache=None,
        )
    np.testing.assert_array_equal(
        model(tokens),
        model.language_model.lm_head(model.model.hyper_connection_mixer(h)),
    )


@pytest.mark.parametrize(
    "overrides, missing, error",
    [
        ({"hidden_size": 16}, None, "geometry"),
        ({"core_end": 5}, None, "geometry"),
        ({"format": "other"}, None, "format"),
        ({"num_passes": 3}, None, "num_passes"),
        ({"loop_cd_omega": 0.1}, None, "loop_cd_omega"),
        ({"mixer_source": "anchor"}, None, "core_exit and rms_match"),
        ({"delta_rms_match": 1}, None, "must be a boolean"),
        ({}, "pass.1.mixer.2.gamma_tanh", "missing tensor"),
    ],
)
def test_loader_rejects_invalid_adapter(tmp_path, overrides, missing, error):
    meta, weights = _adapter(2)
    if missing:
        del weights[missing]
    _write_adapter(tmp_path, meta | overrides, weights)
    model = _model()
    with pytest.raises(ValueError, match=error):
        load_loop_adapter(model, 2, str(tmp_path))
    assert model.model.loop is None


@pytest.mark.parametrize("value, ok", [(0.0, True), (0.5, False)])
def test_loader_extra_tensors_must_be_zero(tmp_path, value, ok):
    meta, weights = _adapter(2)
    weights["core.0.lora_b"] = np.full((4, 8), value, np.float32)
    _write_adapter(tmp_path, meta, weights)
    model = _model()
    if ok:
        load_loop_adapter(model, 2, str(tmp_path))
        assert model.model.loop is not None
    else:
        with pytest.raises(ValueError, match="unsupported tensor core.0.lora_b"):
            load_loop_adapter(model, 2, str(tmp_path))


@pytest.mark.parametrize(
    "key, ok",
    [
        # Raw counterpart of a consumed tanh-folded gate: redundant, ignored.
        ("pass.1.mixer.2.gamma", True),
        ("pass.1.workspace_entry.gm", True),
        # Gates for a mixer layer or pass outside the manifest: rejected.
        ("pass.1.mixer.9.gamma_tanh", False),
        ("pass.5.workspace_entry.gm", False),
    ],
)
def test_loader_extra_gates_only_for_consumed_counterparts(tmp_path, key, ok):
    meta, weights = _adapter(2)
    weights[key] = np.full((4, 8), 0.5, np.float32)
    _write_adapter(tmp_path, meta, weights)
    model = _model()
    if ok:
        load_loop_adapter(model, 2, str(tmp_path))
        assert model.model.loop is not None
    else:
        with pytest.raises(ValueError, match=f"unsupported tensor {key}"):
            load_loop_adapter(model, 2, str(tmp_path))


def test_loader_accepts_qwen4_moe_model_type(tmp_path):
    _write_adapter(tmp_path, *_adapter(2))
    model = _model()
    model.model_type = "qwen4_moe"
    load_loop_adapter(model, 2, str(tmp_path))
    assert model.model.loop is not None


@pytest.mark.parametrize(
    "key, shape, error",
    [
        ("pass.1.mixer.2.gamma_tanh", (2, 8), "pass.1.mixer.2.gamma_tanh"),
        ("workspace_entry.entry_a_t", (63, 3), "invalid workspace_entry.entry_a_t"),
    ],
)
def test_loader_rejects_bad_tensor_shapes(tmp_path, key, shape, error):
    meta, weights = _adapter(2)
    weights[key] = np.zeros(shape, np.float32)
    _write_adapter(tmp_path, meta, weights)
    with pytest.raises(ValueError, match=error):
        load_loop_adapter(_model(), 2, str(tmp_path))


def test_loader_rejects_non_qwen4_model(tmp_path):
    _write_adapter(tmp_path, *_adapter(2))
    model = _model()
    model.model_type = "llama"
    with pytest.raises(ValueError, match="qwen4_exp"):
        load_loop_adapter(model, 2, str(tmp_path))


def test_loader_downloads_default_hub_pack(tmp_path, monkeypatch):
    pack = tmp_path / "mlx" / "default_t2"
    pack.mkdir(parents=True)
    _write_adapter(pack, *_adapter(2))
    root_pack = tmp_path / "root_pack"
    root_pack.mkdir()
    _write_adapter(root_pack, *_adapter(3))
    calls = []

    def fake_download(repo, allow_patterns, **kwargs):
        calls.append((repo, allow_patterns, kwargs))
        if repo == "rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX":
            return str(root_pack)
        return str(tmp_path)

    monkeypatch.setattr("rapid_mlx.model_downloads.snapshot_download", fake_download)
    model = _model()
    load_loop_adapter(model, 2)
    assert calls == [("sliderforthewin/Looped-Qwen4-35B-A3B", ["mlx/default_t2/*"], {})]
    assert model.model.loop is not None

    model_alias = _model()
    load_loop_adapter(model_alias, 3, "adaptive-looped-qwen4-35b-4bit")
    assert calls[-1] == (
        "rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX",
        ["loop_adapter_mlx.*"],
        {"revision": "839839f81b4032e5c6df73314e6331b006493480"},
    )
    assert model_alias.model.loop is not None

    with pytest.raises(ValueError, match="relative Hub subdirectory"):
        load_loop_adapter(_model(), 2, "org/repo:../x")


def test_loop_forward_rejects_rollback_and_foreign_cache(tmp_path):
    model = _model()
    _write_adapter(tmp_path, *_adapter(2))
    load_loop_adapter(model, 2, str(tmp_path))
    tokens = mx.array([[1, 2]])
    with pytest.raises(ValueError, match="make_cache"):
        model(tokens, cache=model.make_cache()[:4])
    with pytest.raises(ValueError, match="speculative rollback"):
        model.model(tokens, cache=model.make_cache(), record_rollback=True)


def test_syndrome_matches_exact_formula():
    from rapid_mlx.models.qwen4_loop import compute_hc_syndrome

    # Identical streams -> syndrome == 0.0
    v = mx.array([[[1.0, 2.0, -3.0, 4.0] * 4]], dtype=mx.float32)
    np.testing.assert_allclose(compute_hc_syndrome(v, 4), np.array([[0.0]]), atol=1e-6)

    # 4 mutually orthogonal unit streams -> syndrome == 3.0
    eye = mx.eye(4, dtype=mx.float32).reshape(1, 1, 16)
    np.testing.assert_allclose(
        compute_hc_syndrome(eye, 4), np.array([[3.0]]), atol=1e-6
    )

    # Random streams match explicit pairwise unit-residual sum / H
    rng = np.random.default_rng(7)
    x = rng.standard_normal((2, 3, 4 * 8)).astype(np.float32)
    z = x.reshape(2, 3, 4, 8)
    u = z / np.sqrt(np.sum(z**2, axis=-1, keepdims=True) + 1e-12)
    expected = np.zeros((2, 3), dtype=np.float32)
    for a in range(4):
        for b in range(a + 1, 4):
            expected += np.sum((u[:, :, a] - u[:, :, b]) ** 2, axis=-1)
    expected /= 4.0
    np.testing.assert_allclose(
        compute_hc_syndrome(mx.array(x), 4), expected, atol=1e-5, rtol=0
    )


def test_commit_p1_cache_integrity_and_1x_memory(tmp_path):
    meta, weights = _adapter(3)
    meta["cache_policy"] = "commit_p1"
    _write_adapter(tmp_path, meta, weights)

    stock = _model()
    stock.model._training = False
    looped = _model()
    looped.model._training = False
    load_loop_adapter(looped, 3, str(tmp_path))

    assert looped.model.loop.cache_policy == "commit_p1"
    assert looped._loop_cache_config["num_hidden_layers"] == len(looped.layers)
    c_stock = stock.make_cache()
    c_loop = looped.make_cache()
    assert len(c_loop) == len(looped.layers) == 4

    tokens = mx.array([[1, 2, 3, 4]])
    mx.eval(stock(tokens[:, :-1], cache=c_stock), looped(tokens[:, :-1], cache=c_loop))
    mx.eval(stock(tokens[:, -1:], cache=c_stock), looped(tokens[:, -1:], cache=c_loop))

    # Core layer 1 (QSA attention) KV cache and layer 2 (GDN linear) state match T1 stock bit-exact.
    np.testing.assert_array_equal(
        c_stock[1][0].keys[..., : c_stock[1][0].offset, :],
        c_loop[1][0].keys[..., : c_loop[1][0].offset, :],
    )
    np.testing.assert_array_equal(
        c_stock[1][0].values[..., : c_stock[1][0].offset, :],
        c_loop[1][0].values[..., : c_loop[1][0].offset, :],
    )
    assert c_stock[1][0].offset == c_loop[1][0].offset == 4
    np.testing.assert_array_equal(c_stock[2].cache[0], c_loop[2].cache[0])
    np.testing.assert_array_equal(c_stock[2].cache[1], c_loop[2].cache[1])


def test_adaptive_syndrome_boundary_parities(tmp_path):
    # tau = +inf matches T1_stock bit-exact; tau = -1 matches fixed T=3 commit_p1 bit-exact.
    meta_fixed, weights = _adapter(3)
    meta_fixed["cache_policy"] = "commit_p1"
    d_fixed = tmp_path / "fixed"
    d_fixed.mkdir()
    _write_adapter(d_fixed, meta_fixed, weights)

    meta_inf = {
        **meta_fixed,
        "syndrome_early_exit": {"enabled": True, "tau_p1": 1e9, "tau_p2": 1e9},
    }
    d_inf = tmp_path / "inf"
    d_inf.mkdir()
    _write_adapter(d_inf, meta_inf, weights)

    meta_neg = {
        **meta_fixed,
        "syndrome_early_exit": {"enabled": True, "tau_p1": -1.0, "tau_p2": -1.0},
    }
    d_neg = tmp_path / "neg"
    d_neg.mkdir()
    _write_adapter(d_neg, meta_neg, weights)

    m_stock, m_fixed, m_inf, m_neg = _model(), _model(), _model(), _model()
    for m in (m_stock, m_fixed, m_inf, m_neg):
        m.model._training = False
    load_loop_adapter(m_fixed, 3, str(d_fixed))
    load_loop_adapter(m_inf, 3, str(d_inf))
    load_loop_adapter(m_neg, 3, str(d_neg))

    c_stock, c_fixed, c_inf, c_neg = (
        m_stock.make_cache(),
        m_fixed.make_cache(),
        m_inf.make_cache(),
        m_neg.make_cache(),
    )
    prompt = mx.array([[1, 2, 3]])
    tok = mx.array([[4]])

    p_stock = m_stock(prompt, cache=c_stock)
    p_fixed = m_fixed(prompt, cache=c_fixed)
    p_inf = m_inf(prompt, cache=c_inf)
    p_neg = m_neg(prompt, cache=c_neg)
    d_stock_out = m_stock(tok, cache=c_stock)
    d_fixed_out = m_fixed(tok, cache=c_fixed)
    d_inf_out = m_inf(tok, cache=c_inf)
    d_neg_out = m_neg(tok, cache=c_neg)
    mx.eval(
        p_stock, p_fixed, p_inf, p_neg, d_stock_out, d_fixed_out, d_inf_out, d_neg_out
    )

    np.testing.assert_array_equal(p_inf, p_stock)
    np.testing.assert_array_equal(d_inf_out, d_stock_out)
    assert m_inf.model.loop.telemetry["mean_passes"] == 1.0

    np.testing.assert_array_equal(p_neg, p_fixed)
    np.testing.assert_array_equal(d_neg_out, d_fixed_out)
    assert m_neg.model.loop.telemetry["mean_passes"] == 3.0

    # Runtime override syndrome_early_exit=False (--no-loop-adaptive) switches an
    # adaptive bundled manifest to Max-Depth T=3 with bit-exact parity.
    m_override = _model()
    m_override.model._training = False
    load_loop_adapter(m_override, 3, str(d_inf), syndrome_early_exit=False)
    assert m_override.model.loop.syndrome_early_exit is False
    c_override = m_override.make_cache()
    p_override = m_override(prompt, cache=c_override)
    d_override_out = m_override(tok, cache=c_override)
    mx.eval(p_override, d_override_out)
    np.testing.assert_array_equal(p_override, p_fixed)
    np.testing.assert_array_equal(d_override_out, d_fixed_out)
    assert m_override.model.loop.telemetry["mean_passes"] == 3.0


def test_adaptive_syndrome_batched_matches_single_request(tmp_path):
    from mlx_lm.models.cache import BatchKVCache, CacheList

    from rapid_mlx.models.qwen4_exp_cache import QSAIndexCache, Qwen4ExpStateCache
    from rapid_mlx.models.qwen4_loop import compute_hc_syndrome

    meta, weights = _adapter(3)
    meta["cache_policy"] = "commit_p1"
    # Pick a midpoint threshold that splits two different input prompts onto different pass counts.
    m_probe = _model()
    m_probe.model._training = False
    t_a = mx.array([[1, 2, 3]])
    t_b = mx.array([[7, 8, 9]])

    def probe_s(toks):
        h = mx.tile(m_probe.model.embed_tokens(toks), (1, 1, 4))
        am = create_attention_mask(h, None)
        for i in range(3):
            layer = m_probe.model.layers[i]
            h = layer(
                h, input_ids=toks, mask=None if layer.is_linear else am, cache=None
            )
        return float(compute_hc_syndrome(h[:, -1:, :], 4).item())

    s_a, s_b = probe_s(t_a), probe_s(t_b)
    assert s_a != s_b
    mid = 0.5 * (s_a + s_b)
    meta["syndrome_early_exit"] = {"enabled": True, "tau_p1": mid, "tau_p2": -1.0}
    _write_adapter(tmp_path, meta, weights)

    m_single_a, m_single_b, m_batch = _model(), _model(), _model()
    for m in (m_single_a, m_single_b, m_batch):
        m.model._training = False
        load_loop_adapter(m, 3, str(tmp_path))

    c_a, c_b = m_single_a.make_cache(), m_single_b.make_cache()
    c_batch = []
    for layer in m_batch.layers:
        if layer.is_linear:
            c_batch.append(
                Qwen4ExpStateCache(
                    size=4 if layer.ple is not None else 2, left_padding=[0, 0]
                )
            )
        else:
            c_batch.append(
                CacheList(
                    BatchKVCache([0, 0]),
                    QSAIndexCache(
                        layer.self_attn.indexer.compress_ratio, left_padding=[0, 0]
                    ),
                )
            )

    out_a = m_single_a(t_a, cache=c_a)
    out_b = m_single_b(t_b, cache=c_b)
    out_ab = m_batch(mx.concatenate([t_a, t_b], axis=0), cache=c_batch)
    tok_a, tok_b = mx.array([[4]]), mx.array([[5]])
    dec_a = m_single_a(tok_a, cache=c_a)
    dec_b = m_single_b(tok_b, cache=c_b)
    dec_ab = m_batch(mx.concatenate([tok_a, tok_b], axis=0), cache=c_batch)
    mx.eval(out_a, out_b, out_ab, dec_a, dec_b, dec_ab)
    np.testing.assert_allclose(out_ab[0:1], out_a, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(out_ab[1:2], out_b, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(dec_ab[0:1], dec_a, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(dec_ab[1:2], dec_b, atol=1e-5, rtol=1e-5)


def test_gate_folded_layout_matches_tanh_keys(tmp_path):
    meta, weights = _adapter(2)
    meta["cache_policy"] = "commit_p1"
    d_std = tmp_path / "std"
    d_std.mkdir()
    _write_adapter(d_std, meta, weights)

    folded_weights = {
        (k[:-5] if k.endswith("_tanh") and not k.endswith("gs_tanh") else k): v
        for k, v in weights.items()
    }
    meta_folded = {**meta, "gate_folded": True}
    d_folded = tmp_path / "folded"
    d_folded.mkdir()
    _write_adapter(d_folded, meta_folded, folded_weights)

    m_std, m_folded = _model(), _model()
    load_loop_adapter(m_std, 2, str(d_std))
    load_loop_adapter(m_folded, 2, str(d_folded))
    tokens = mx.array([[1, 2, 3]])
    np.testing.assert_array_equal(m_std(tokens), m_folded(tokens))


def test_invalid_commit_p1_and_syndrome_configs_rejected(tmp_path):
    meta, weights = _adapter(3)
    d1 = tmp_path / "bad_policy"
    d1.mkdir()
    _write_adapter(d1, {**meta, "cache_policy": "bogus"}, weights)
    with pytest.raises(ValueError, match="cache_policy"):
        load_loop_adapter(_model(), 3, str(d1))

    d2 = tmp_path / "syndrome_multipass"
    d2.mkdir()
    _write_adapter(
        d2,
        {
            **meta,
            "cache_policy": "multi_pass",
            "syndrome_early_exit": {"enabled": True, "tau_p1": 2.5, "tau_p2": 2.6},
        },
        weights,
    )
    with pytest.raises(ValueError, match="requires cache_policy='commit_p1'"):
        load_loop_adapter(_model(), 3, str(d2))

    d3 = tmp_path / "missing_taus"
    d3.mkdir()
    _write_adapter(
        d3,
        {
            **meta,
            "cache_policy": "commit_p1",
            "syndrome_early_exit": {"enabled": True, "tau_p1": 2.5},
        },
        weights,
    )
    with pytest.raises(ValueError, match="2 non-NaN thresholds"):
        load_loop_adapter(_model(), 3, str(d3))

    d4 = tmp_path / "bad_syndrome_type"
    d4.mkdir()
    _write_adapter(
        d4,
        {**meta, "cache_policy": "commit_p1", "syndrome_early_exit": "invalid"},
        weights,
    )
    with pytest.raises(ValueError, match="syndrome_early_exit must be a dict"):
        load_loop_adapter(_model(), 3, str(d4))

    d5 = tmp_path / "alias_policy_and_taus_list"
    d5.mkdir()
    _write_adapter(
        d5,
        {
            **meta,
            "cache_policy": "commit_p1_1x_anchor",
            "syndrome_early_exit": {"enabled": True, "taus": [2.5, 2.6]},
        },
        weights,
    )
    m5 = _model()
    load_loop_adapter(m5, 3, str(d5))
    assert m5.model.loop.cache_policy == "commit_p1"
    assert m5.model.loop.syndrome_taus == (2.5, 2.6)

    m6 = _model()
    load_loop_adapter(
        m6,
        3,
        str(d5),
        syndrome_early_exit=True,
        syndrome_taus=(2.1, 2.2),
    )
    assert m6.model.loop.syndrome_taus == (2.1, 2.2)


def test_snapshot_and_shadow_cache_variants_and_bundled_helpers(tmp_path):
    from mlx_lm.models.cache import (
        BatchKVCache,
        BatchRotatingKVCache,
        CacheList,
        KVCache,
        QuantizedKVCache,
        RotatingKVCache,
    )

    from rapid_mlx.models.qwen4_exp_cache import QSAIndexCache
    from rapid_mlx.models.qwen4_loop import (
        _ShadowKVCache,
        has_bundled_loop_adapter,
        make_shadow_core_cache,
        read_bundled_loop_passes,
        snapshot_core_cache,
    )

    assert has_bundled_loop_adapter(None) is False
    assert has_bundled_loop_adapter("") is False
    assert read_bundled_loop_passes(None) is None

    # Malformed / non-dict bundled manifest handling
    bad_dir = tmp_path / "bad_manifest"
    bad_dir.mkdir()
    (bad_dir / "loop_adapter_mlx.json").write_text("{corrupt")
    assert read_bundled_loop_passes(bad_dir, require_weights=False) is None
    (bad_dir / "loop_adapter_mlx.json").write_text("[1, 2, 3]")
    assert read_bundled_loop_passes(bad_dir, require_weights=False) is None
    (bad_dir / "loop_adapter_mlx.json").write_text('{"num_passes": true}')
    assert read_bundled_loop_passes(bad_dir, require_weights=False) is None
    (bad_dir / "loop_adapter_mlx.json").write_text('{"num_passes": 3}')
    assert read_bundled_loop_passes(bad_dir, require_weights=False) == 3
    assert read_bundled_loop_passes(bad_dir, require_weights=True) is None
    with pytest.raises(FileNotFoundError, match="weights missing in local directory"):
        load_loop_adapter(_model(), 3, str(bad_dir))

    with pytest.raises(TypeError, match="Unsupported core cache type"):
        snapshot_core_cache(object())
    with pytest.raises(ValueError, match="Unknown core cache snapshot kind"):
        make_shadow_core_cache(("bogus",))

    # _ShadowKVCache over KVCache and BatchKVCache (empty + populated + surface attrs)
    kv_empty = KVCache()
    snap_empty = snapshot_core_cache(CacheList(kv_empty, QSAIndexCache(2)))
    sh_empty = make_shadow_core_cache(snap_empty)[0]
    assert isinstance(sh_empty, _ShadowKVCache)
    assert sh_empty.empty() is True
    assert sh_empty.nbytes == 0
    assert sh_empty.size() == 0
    assert sh_empty.state == (None, None)

    bkv = BatchKVCache([1, 0])
    bkv.update_and_fetch(mx.ones((2, 2, 3, 8)), mx.ones((2, 2, 3, 8)))
    snap_bkv = snapshot_core_cache(
        CacheList(bkv, QSAIndexCache(2, left_padding=[1, 0]))
    )
    sh_bkv = make_shadow_core_cache(snap_bkv)[0]
    assert isinstance(sh_bkv, _ShadowKVCache)
    assert sh_bkv.empty() is False
    assert sh_bkv.nbytes > 0
    assert sh_bkv.size() == 3
    assert len(sh_bkv.state) == 4
    _ = sh_bkv.make_mask(2)
    k2, v2 = sh_bkv.update_and_fetch(mx.zeros((2, 2, 1, 8)), mx.zeros((2, 2, 1, 8)))
    assert k2.shape[2] == 4 and v2.shape[2] == 4
    assert sh_bkv.keys.shape[2] == 4
    # Live BatchKVCache was not mutated by shadow Pass 2+
    assert bkv._idx == 3

    # RotatingKVCache and BatchRotatingKVCache shadow clones
    rkv = RotatingKVCache(max_size=8, keep=2)
    rkv.update_and_fetch(mx.ones((1, 2, 4, 8)), mx.ones((1, 2, 4, 8)))
    snap_rkv = snapshot_core_cache(CacheList(rkv, QSAIndexCache(2)))
    sh_rkv = make_shadow_core_cache(snap_rkv)[0]
    assert isinstance(sh_rkv, RotatingKVCache)
    assert sh_rkv.offset == 4
    sh_rkv.update_and_fetch(mx.zeros((1, 2, 2, 8)), mx.zeros((1, 2, 2, 8)))
    assert rkv.offset == 4

    brkv = BatchRotatingKVCache(max_size=8, left_padding=[1, 0])
    brkv.prepare(lengths=[3, 4], right_padding=[1, 0])
    brkv._right_padding = [1, 0]
    brkv.update_and_fetch(mx.ones((2, 2, 4, 8)), mx.ones((2, 2, 4, 8)))
    snap_brkv = snapshot_core_cache(
        CacheList(brkv, QSAIndexCache(2, left_padding=[1, 0]))
    )
    sh_brkv = make_shadow_core_cache(snap_brkv)[0]
    assert isinstance(sh_brkv, BatchRotatingKVCache)
    assert sh_brkv._offset == brkv._offset
    sh_brkv.update_and_fetch(mx.zeros((2, 2, 2, 8)), mx.zeros((2, 2, 2, 8)))
    assert brkv._offset == 4

    # Custom subclass fallback (with and without left_padding)
    class CustomKVCache:
        def __init__(self, lp=None):
            self.keys = mx.zeros((1, 2, 4, 8))
            self.values = mx.zeros((1, 2, 4, 8))
            self.offset = 2
            self._idx = 2
            self.left_padding = None if lp is None else mx.array(lp)
            self._right_padding = None if lp is None else mx.array([0])

    plain_cache = CacheList(CustomKVCache(), QSAIndexCache(2))
    assert make_shadow_core_cache(snapshot_core_cache(plain_cache))[0].offset == 2
    lp_cache = CacheList(CustomKVCache([0]), QSAIndexCache(2, left_padding=[0]))
    assert make_shadow_core_cache(snapshot_core_cache(lp_cache))[0].offset == 2

    # QuantizedKVCache tuple buffer path
    qkv = QuantizedKVCache(group_size=32, bits=4)
    k = mx.ones((1, 2, 4, 32))
    v = mx.ones((1, 2, 4, 32))
    qkv.update_and_fetch(k, v)
    q_cache = CacheList(qkv, QSAIndexCache(2))
    snap_q = snapshot_core_cache(q_cache)
    shadow_q = make_shadow_core_cache(snap_q)
    assert shadow_q[0].offset == 4
    assert isinstance(shadow_q[0].keys, tuple)


def test_sparse_qsa_decode_gather_and_right_padded_batch_prefill_with_commit_p1(
    tmp_path, monkeypatch
):
    from mlx_lm.models.cache import BatchKVCache, CacheList

    from rapid_mlx.models.qwen4_exp import Model, ModelArgs
    from rapid_mlx.models.qwen4_exp_cache import QSAIndexCache, Qwen4ExpStateCache

    # 1. Sparse QSA decode_gather path (context > block_topk * compress_ratio)
    monkeypatch.setenv("RAPID_MLX_QWEN4_FUSED_QSA_DECODE", "0")
    meta, weights = _adapter(3)
    meta["cache_policy"] = "commit_p1"
    meta["syndrome_early_exit"] = {"enabled": True, "tau_p1": -1.0, "tau_p2": -1.0}
    _write_adapter(tmp_path, meta, weights)

    m_sparse = _model()
    for layer in m_sparse.layers:
        if not layer.is_linear:
            layer.self_attn._training = False
    load_loop_adapter(m_sparse, 3, str(tmp_path))
    c_sparse = m_sparse.make_cache()
    # block_topk=2, compress_ratio=2 -> >4 tokens triggers _QSASelection + decode_gather
    _ = m_sparse(mx.array([[1, 2, 3, 4, 5, 6]]), cache=c_sparse)
    dec_sparse = m_sparse(mx.array([[7]]), cache=c_sparse)
    mx.eval(dec_sparse)
    assert dec_sparse.shape == (1, 1, 32)

    # 2. Pure-attention config (linear_mask is None) exercises valid_spans & uncached fallback
    pure_attn_args = ModelArgs(
        model_type="qwen4_exp",
        text_config=asdict(
            _args(num_hidden_layers=4, layer_types=["full_attention"] * 4)
        ),
    )
    m_pure = Model(pure_attn_args)
    load_loop_adapter(m_pure, 3, str(tmp_path))
    mx.eval(m_pure(mx.array([[1, 2, 3]]), cache=None))
    c_pure = m_pure.make_cache()
    mx.eval(m_pure(mx.array([[1, 2, 3]]), cache=c_pure))

    # 3. Right-padded B=2 unequal-length prefill equivalence vs 2x B=1
    p_short = mx.array([[1, 2]])
    p_long = mx.array([[4, 5, 6, 7, 8]])
    meta_ad = {
        **meta,
        "syndrome_early_exit": {"enabled": True, "tau_p1": 1.5, "tau_p2": 2.5},
    }
    d_ad = tmp_path / "ad"
    d_ad.mkdir()
    _write_adapter(d_ad, meta_ad, weights)

    m_s1, m_s2, m_b2 = _model(), _model(), _model()
    for m in (m_s1, m_s2, m_b2):
        m.model._training = False
        load_loop_adapter(m, 3, str(d_ad))
    c1, c2 = m_s1.make_cache(), m_s2.make_cache()
    out1 = m_s1(p_short, cache=c1)
    out2 = m_s2(p_long, cache=c2)
    dec1 = m_s1(mx.array([[3]]), cache=c1)
    dec2 = m_s2(mx.array([[9]]), cache=c2)

    c_b2 = []
    for layer in m_b2.layers:
        if layer.is_linear:
            sc = Qwen4ExpStateCache(
                size=4 if layer.ple is not None else 2, left_padding=[0, 0]
            )
            sc.prepare(lengths=[2, 5], right_padding=[3, 0])
            c_b2.append(sc)
        else:
            bkv_rp = BatchKVCache([0, 0])
            bkv_rp.prepare(lengths=[2, 5], right_padding=[3, 0])
            qidx_rp = QSAIndexCache(
                layer.self_attn.indexer.compress_ratio, left_padding=[0, 0]
            )
            qidx_rp.prepare(lengths=[2, 5], right_padding=[3, 0])
            c_b2.append(CacheList(bkv_rp, qidx_rp))

    padded_batch = mx.array([[1, 2, 0, 0, 0], [4, 5, 6, 7, 8]])
    _ = m_b2(padded_batch, cache=c_b2)
    for lc in c_b2:
        if isinstance(lc, CacheList):
            lc[0].finalize()
            lc[1].finalize()
        else:
            lc.finalize()
    dec_b2 = m_b2(mx.array([[3], [9]]), cache=c_b2)
    mx.eval(out1, out2, dec1, dec2, dec_b2)
    np.testing.assert_allclose(dec_b2[0:1], dec1, atol=2e-3, rtol=1e-2)
    np.testing.assert_allclose(dec_b2[1:2], dec2, atol=1e-4, rtol=1e-4)
