# SPDX-License-Identifier: Apache-2.0
"""Unit and numerical-parity tests for Inkling-2 Orbit-2 harmonic sidecar & Period-3 halting."""

import copy
import json

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
pytest.importorskip("mlx_lm")
pytestmark = pytest.mark.requires_mlx

from rapid_mlx.models.inkling2.config import ModelArgs
from rapid_mlx.models.inkling2.harmonic_loop import (
    BUNDLED_ADAPTER_MANIFEST,
    BUNDLED_ADAPTER_WEIGHTS,
    FORMAT,
    Orbit2HarmonicLoop,
    compute_orbit1_boundary_residual,
    load_inkling2_harmonic_adapter,
)
from rapid_mlx.models.inkling2.model import Model
from tests.test_inkling2_model import CONFIG


def _tiny_model(sliding_window: int = 8) -> Model:
    mx.random.seed(0)
    cfg = copy.deepcopy(CONFIG)
    cfg["text_config"]["sliding_window_size"] = sliding_window
    m = Model(ModelArgs.from_dict(cfg))
    m.eval()
    return m


def _make_adapter(*, zero_init: bool = False, adaptive: bool = False, tau3: float = 1.45):
    h, r = 64, 8
    meta = {
        "format": FORMAT,
        "hidden_size": h,
        "gate_rank": r,
        "alpha_scale": 2.0,
        "mode": "adaptive_fast" if adaptive else "fixed_t6",
        "adaptive_early_exit": {"enabled": adaptive, "tau3_fast": tau3},
    }
    rng = np.random.default_rng(77)
    w = {
        "g_h": np.zeros((1,), np.float32) if zero_init else np.array([0.25], np.float32),
        "g_b": np.zeros((1,), np.float32) if zero_init else np.array([0.35], np.float32),
        "gate_h_down.weight": rng.uniform(-0.1, 0.1, (r, 2 * h)).astype(np.float32),
        "gate_h_up.weight": rng.uniform(-0.1, 0.1, (h, r)).astype(np.float32),
        "gate_h_up.bias": rng.uniform(-0.05, 0.05, (h,)).astype(np.float32),
        "gate_b_down.weight": rng.uniform(-0.1, 0.1, (r, 2 * h)).astype(np.float32),
        "gate_b_up.weight": rng.uniform(-0.1, 0.1, (h, r)).astype(np.float32),
        "gate_b_up.bias": rng.uniform(-0.05, 0.05, (h,)).astype(np.float32),
        "lora_h_down.weight": rng.uniform(-0.1, 0.1, (r, 3 * h)).astype(np.float32),
        "lora_h_up.weight": (
            np.zeros((h, r), np.float32)
            if zero_init
            else rng.uniform(-0.05, 0.05, (h, r)).astype(np.float32)
        ),
        "lora_b_down.weight": rng.uniform(-0.1, 0.1, (r, 3 * h)).astype(np.float32),
        "lora_b_up.weight": (
            np.zeros((h, r), np.float32)
            if zero_init
            else rng.uniform(-0.05, 0.05, (h, r)).astype(np.float32)
        ),
    }
    return meta, w


def _write_adapter(path, meta, w):
    (path / BUNDLED_ADAPTER_MANIFEST).write_text(json.dumps(meta))
    mx.save_safetensors(
        str(path / BUNDLED_ADAPTER_WEIGHTS),
        {k: mx.array(v) for k, v in w.items()},
    )


def test_orbit2_sidecar_mix_matches_numpy():
    m = _tiny_model()
    meta, w = _make_adapter()
    loop = Orbit2HarmonicLoop(
        m.args.text, meta, {k: mx.array(v) for k, v in w.items()}
    )
    rng = np.random.default_rng(11)
    h1, h2 = rng.standard_normal((2, 1, 3, 64)).astype(np.float32)
    bs1, bs2 = rng.standard_normal((2, 3, 1, 3, 64)).astype(np.float32)

    def rn(x):
        return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-6)

    def silu(x):
        return x / (1.0 + np.exp(-x))

    def sig(x):
        return 1.0 / (1.0 + np.exp(-x))

    b1, b2 = bs1[-1], bs2[-1]
    dh, db = h2 - h1, b2 - b1
    u1, ub1, udh, udb = rn(h1), rn(b1), rn(dh), rn(db)
    f3 = np.concatenate([u1, udh, udb], axis=-1)
    fgh = np.concatenate([u1, udh], axis=-1)
    fgb = np.concatenate([ub1, udb], axis=-1)
    ah = 2.0 * sig(silu(fgh @ w["gate_h_down.weight"].T) @ w["gate_h_up.weight"].T + w["gate_h_up.bias"])
    ab = 2.0 * sig(silu(fgb @ w["gate_b_down.weight"].T) @ w["gate_b_up.weight"].T + w["gate_b_up.bias"])
    lh = silu(f3 @ w["lora_h_down.weight"].T) @ w["lora_h_up.weight"].T
    lb = silu(f3 @ w["lora_b_down.weight"].T) @ w["lora_b_up.weight"].T
    exp_h = h1 + np.tanh(w["g_h"]) * (ah * dh) + lh
    exp_b12 = b1 + np.tanh(w["g_b"]) * (ab * db) + lb

    got_h, got_bs = loop.mix_orbit2(mx.array(h1), mx.array(bs1), mx.array(h2), mx.array(bs2))
    np.testing.assert_allclose(got_h, exp_h, atol=1e-5, rtol=0)
    np.testing.assert_allclose(got_bs[-1], exp_b12, atol=1e-5, rtol=0)
    np.testing.assert_array_equal(got_bs[:-1], bs1[:-1])


def test_step0_zero_init_is_exact_stock_t3_identity(tmp_path):
    meta, w = _make_adapter(zero_init=True, adaptive=False)
    _write_adapter(tmp_path, meta, w)
    stock = _tiny_model()
    harm = _tiny_model()
    load_inkling2_harmonic_adapter(harm, tmp_path)

    tokens = mx.array([[1, 2, 3, 4]])
    out_s = stock(tokens)
    out_h = harm(tokens)
    mx.eval(out_s, out_h)
    np.testing.assert_array_equal(out_s, out_h)


def test_adaptive_boundary_parities_and_wrapped_twin_cache(tmp_path):
    meta, w = _make_adapter(zero_init=False, adaptive=False)
    d_fix = tmp_path / "fixed"
    d_inf = tmp_path / "inf"
    d_neg = tmp_path / "neg"
    for d in (d_fix, d_inf, d_neg):
        d.mkdir()
    _write_adapter(d_fix, meta, w)
    _write_adapter(
        d_inf,
        {**meta, "mode": "adaptive_fast", "adaptive_early_exit": {"enabled": True, "tau3_fast": 1e9}},
        w,
    )
    _write_adapter(
        d_neg,
        {**meta, "mode": "adaptive_fast", "adaptive_early_exit": {"enabled": True, "tau3_fast": -1.0}},
        w,
    )

    # sliding_window=4 + 7 total tokens tests wrapped RotatingKVCache twin copy!
    m_stock = _tiny_model(sliding_window=4)
    m_fix = _tiny_model(sliding_window=4)
    m_inf = _tiny_model(sliding_window=4)
    m_neg = _tiny_model(sliding_window=4)
    load_inkling2_harmonic_adapter(m_fix, d_fix)
    load_inkling2_harmonic_adapter(m_inf, d_inf)
    load_inkling2_harmonic_adapter(m_neg, d_neg)

    cs, cf, ci, cn = (
        m_stock.make_cache(),
        m_fix.make_cache(),
        m_inf.make_cache(),
        m_neg.make_cache(),
    )
    # Stock T=3 has 3 + 3*3 + 2 = 14 visits; Orbit-2 T=6 has 3 + 3*6 + 2 = 23 visits.
    assert len(cs) == 14 and len(cf) == 23 and len(ci) == 23 and len(cn) == 23

    prompt = mx.array([[1, 2, 3, 4, 5]])
    ps = m_stock(prompt, cache=cs)
    pf = m_fix(prompt, cache=cf)
    pi = m_inf(prompt, cache=ci)
    pn = m_neg(prompt, cache=cn)
    mx.eval(ps, pf, pi, pn)
    np.testing.assert_array_equal(pi, ps)
    np.testing.assert_array_equal(pn, pf)

    for tok in (6, 7):
        t = mx.array([[tok]])
        ls = m_stock(t, cache=cs)
        lf = m_fix(t, cache=cf)
        li = m_inf(t, cache=ci)
        ln = m_neg(t, cache=cn)
        mx.eval(ls, lf, li, ln)
        np.testing.assert_array_equal(li, ls)
        np.testing.assert_array_equal(ln, lf)

    # Verify Orbit-2 twin caches kept exact offset alignment after wrapped twin copy!
    for j in range(9):
        assert ci[3 + j][0].offset == ci[12 + j][0].offset == 7
    assert m_inf.model.language_model.harmonic_loop.telemetry["mean_passes"] == 3.0
    assert m_neg.model.language_model.harmonic_loop.telemetry["mean_passes"] == 6.0


def test_mixed_t3_and_t6_decode_transitions_stay_cache_aligned(tmp_path):
    meta, w = _make_adapter(zero_init=False, adaptive=True, tau3=1.45)
    _write_adapter(tmp_path, meta, w)
    m = _tiny_model(sliding_window=4)
    loop = load_inkling2_harmonic_adapter(m, tmp_path)
    cache = m.make_cache()

    prompt = mx.array([[1, 2, 3]])
    mx.eval(m(prompt, cache=cache))
    # Force alternating T=3 (twin copy) and T=6 (full Orbit-2) steps across sliding-window wrap!
    for step, tau in enumerate([1e9, -1.0, 1e9, -1.0, 1e9, -1.0]):
        loop.tau3 = tau
        out = m(mx.array([[4 + step]]), cache=cache)
        mx.eval(out)
        assert not mx.any(mx.isnan(out)).item()
        expected_off = 3 + step + 1
        for j in range(9):
            assert cache[3 + j][0].offset == cache[12 + j][0].offset == expected_off
    telem = loop.telemetry
    assert telem["pass_counts"] == {3: 3, 6: 3}
    assert telem["mean_passes"] == 4.5


def test_rejects_bad_geometry_and_nonzero_extra_tensors(tmp_path):
    meta, w = _make_adapter()
    d1 = tmp_path / "bad_h"
    d1.mkdir()
    _write_adapter(d1, {**meta, "hidden_size": 32}, w)
    with pytest.raises(ValueError, match="geometry"):
        load_inkling2_harmonic_adapter(_tiny_model(), d1)

    d2 = tmp_path / "extra"
    d2.mkdir()
    _write_adapter(d2, meta, {**w, "layer.6.lora_b": np.ones((4, 4), np.float32)})
    with pytest.raises(ValueError, match="unsupported tensor layer.6.lora_b"):
        load_inkling2_harmonic_adapter(_tiny_model(), d2)


def test_post_load_autoload_and_disable_env(tmp_path, monkeypatch):
    from rapid_mlx.utils.tokenizer import _try_inject_inkling2_harmonic_post_load

    meta, w = _make_adapter(zero_init=False, adaptive=True, tau3=1.48)
    _write_adapter(tmp_path, meta, w)

    m_disabled = _tiny_model()
    monkeypatch.setenv("RAPID_MLX_DISABLE_INKLING2_HARMONIC", "1")
    _try_inject_inkling2_harmonic_post_load(m_disabled, str(tmp_path))
    assert m_disabled.model.language_model.harmonic_loop is None

    monkeypatch.delenv("RAPID_MLX_DISABLE_INKLING2_HARMONIC", raising=False)
    m_auto = _tiny_model()
    _try_inject_inkling2_harmonic_post_load(m_auto, str(tmp_path))
    loop = m_auto.model.language_model.harmonic_loop
    assert loop is not None
    assert loop.adaptive is True
    assert loop.tau3 == pytest.approx(1.48)
    assert len(m_auto.make_cache()) == 23


def test_metal_message_mix_large_gate_no_nan():
    from rapid_mlx.models.inkling2.kernels import (
        loop_message_bf16_decode,
        message_mix_decode,
    )

    x = mx.ones((1, 1, 128), mx.float32)
    m = mx.full((1, 1, 128), 2.0, mx.float32)
    low = mx.ones((1, 1, 64), mx.float32)
    forget = mx.ones((128, 64), mx.float32)  # dot = 64.0 > 45.0 (fast metal::tanh -> NaN!)
    gain = mx.ones((128, 64), mx.float32)
    out = message_mix_decode(x, m, low, forget, gain)
    mx.eval(out)
    assert not mx.any(mx.isnan(out)).item()
    # (1 - tanh(64)) * 1 + tanh(64) * 2 == 2.0
    np.testing.assert_allclose(np.array(out), 2.0, atol=1e-5)

    # Also verify loop_message_bf16_decode with large gate logits (> 45) never produces NaN.
    x4 = mx.ones((1, 1, 1, 128), mx.float32)
    m4 = mx.full((1, 1, 4, 128), 2.0, mx.float32)
    down_t = mx.ones((1, 2, 64, 128), mx.bfloat16)
    gf_t = mx.ones((1, 128, 2, 64), mx.bfloat16)
    nw = mx.ones((1, 128), mx.float32)
    out2 = loop_message_bf16_decode(x4, m4, down_t, gf_t, nw, 3, 1e-6, mx.bfloat16)
    if out2 is not None:
        mx.eval(out2)
        assert not mx.any(mx.isnan(out2)).item()


def test_fixed_point_continuation_preserves_prior_t6_conv_lags(tmp_path):
    """When a decode step halts at T=3 after a T=6 step, Orbit-2 conv buffers retain prior T=6 lags and append Pass-3."""
    meta, w = _make_adapter(zero_init=False, adaptive=True, tau3=-1.0)
    _write_adapter(tmp_path, meta, w)
    m = _tiny_model(sliding_window=8)
    loop = load_inkling2_harmonic_adapter(m, tmp_path)
    cache = m.make_cache()

    # Prefill + one T=6 decode step (tau3 = -1.0 forces T=6)
    mx.eval(m(mx.array([[1, 2, 3, 4]]), cache=cache))
    mx.eval(m(mx.array([[5]]), cache=cache))
    # Snapshot Pass-4 (index 12) conv buffer before a T=3 skipped step
    prev_p4_conv = mx.array(cache[12][1].cache[0])
    mx.eval(prev_p4_conv)

    # Now halt at T=3 (tau3 = 1e9 forces T=3 skip + fixed-point continuation from Pass-3 index 9)
    loop.tau3 = 1e9
    mx.eval(m(mx.array([[6]]), cache=cache))
    p3_conv = cache[9][1].cache[0]
    p4_conv = cache[12][1].cache[0]
    mx.eval(p3_conv, p4_conv)

    # Older lags of Pass-4 must equal prev_p4_conv[:, 1:, :], while newest lag equals Pass-3's newest lag!
    np.testing.assert_array_equal(np.array(p4_conv[:, :-1, :]), np.array(prev_p4_conv[:, 1:, :]))
    np.testing.assert_array_equal(np.array(p4_conv[:, -1:, :]), np.array(p3_conv[:, -1:, :]))


def test_prefill_does_not_skip_orbit2_when_earlier_token_exceeds_tau3(tmp_path, monkeypatch):
    """Multi-token prefill must run Orbit 2 if ANY valid token exceeds tau3, even when final token <= tau3."""
    import rapid_mlx.models.inkling2.harmonic_loop as hl_mod

    meta, w = _make_adapter(zero_init=False, adaptive=False)
    _write_adapter(tmp_path, meta, w)
    m_fix = _tiny_model()
    load_inkling2_harmonic_adapter(m_fix, tmp_path)

    m_adapt = _tiny_model()
    loop = load_inkling2_harmonic_adapter(m_adapt, tmp_path, adaptive=True, tau3=1e9)

    captured = []
    orig_fn = hl_mod.compute_orbit1_boundary_residual

    def spy_s3(h3, h2, eps=1e-6):
        res = orig_fn(h3, h2, eps=eps)
        captured.append(np.array(res))
        return res

    monkeypatch.setattr(hl_mod, "compute_orbit1_boundary_residual", spy_s3)

    chosen_prompt = None
    chosen_tau = None
    for cand in ([1, 7, 13, 19, 2], [2, 19, 13, 7, 1], [3, 11, 5, 17, 4], [4, 17, 5, 11, 3]):
        captured.clear()
        arr = mx.array([cand])
        mx.eval(m_adapt(arr, cache=m_adapt.make_cache()))
        s3_seq = captured[-1][0]
        if float(s3_seq[-1]) < float(np.max(s3_seq[:-1])) - 1e-5:
            chosen_prompt = arr
            chosen_tau = 0.5 * (float(s3_seq[-1]) + float(np.max(s3_seq[:-1])))
            break

    assert chosen_prompt is not None and chosen_tau is not None
    loop.tau3 = chosen_tau
    cf = m_fix.make_cache()
    ca = m_adapt.make_cache()
    out_fix = m_fix(chosen_prompt, cache=cf)
    out_adapt = m_adapt(chosen_prompt, cache=ca)
    mx.eval(out_fix, out_adapt)
    np.testing.assert_array_equal(np.array(out_adapt), np.array(out_fix))


def test_chunked_prefill_preserves_finished_row_conv_lags_and_quantized_kv():
    """copy_harmonic_twin_cache must preserve conv lags on finished rows (pre_lengths <= 0) and support QuantizedKVCache."""
    from mlx_lm.models.cache import ArraysCache, CacheList, QuantizedKVCache
    from rapid_mlx.models.inkling2.harmonic_loop import copy_harmonic_twin_cache

    # 1. Finished row 0 (pre_lengths = [0, 2] before advance -> src.lengths = [-2, 0], dst.lengths = [0, 2])
    src_conv = ArraysCache(1)
    dst_conv = ArraysCache(1)
    sentinel_row0 = mx.array([[[99.0, 99.0], [88.0, 88.0], [77.0, 77.0]]], dtype=mx.float32)
    init_row1 = mx.array([[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]], dtype=mx.float32)
    dst_conv.cache[0] = mx.concatenate([sentinel_row0, init_row1], axis=0)
    src_conv.cache[0] = mx.array(
        [
            [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]],
            [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]],
        ],
        dtype=mx.float32,
    )
    dst_conv.lengths = mx.array([0, 2], dtype=mx.int32)
    src_conv.lengths = mx.array([-2, 0], dtype=mx.int32)

    src_qkv = QuantizedKVCache(group_size=64, bits=8)
    dst_qkv = QuantizedKVCache(group_size=64, bits=8)
    k_step = mx.ones((2, 2, 2, 64), dtype=mx.float16)
    v_step = mx.full((2, 2, 2, 64), 0.5, dtype=mx.float16)
    src_qkv.update_and_fetch(k_step, v_step)

    copy_harmonic_twin_cache([CacheList(src_qkv, src_conv)], [CacheList(dst_qkv, dst_conv)], n_tokens=2)
    mx.eval(dst_conv.cache[0])

    # Row 0 processed 0 valid tokens -> must preserve sentinel [99, 88, 77] untouched!
    np.testing.assert_array_equal(np.array(dst_conv.cache[0][0]), np.array(sentinel_row0[0]))
    # Row 1 processed 2 valid tokens -> shifts by 2: [init_row1[-1], sc[1, -2], sc[1, -1]] = [3, 20, 30]!
    np.testing.assert_array_equal(
        np.array(dst_conv.cache[0][1]),
        np.array([[3.0, 3.0], [20.0, 20.0], [30.0, 30.0]], dtype=np.float32),
    )
    assert dst_qkv.offset == 2


def test_cast_and_quant_predicates_exclude_harmonic_loop_and_geometry_telemetry(tmp_path):
    meta, w = _make_adapter(zero_init=False, adaptive=True, tau3=1e9)
    _write_adapter(tmp_path, meta, w)
    m = _tiny_model()
    loop = load_inkling2_harmonic_adapter(m, tmp_path)

    assert m.cast_predicate("model.language_model.harmonic_loop.gate_h_down_t") is False
    assert m.quant_predicate("model.language_model.harmonic_loop", loop) is False

    c = m.make_cache()
    mx.eval(m(mx.array([[1, 2, 3]]), cache=c))
    mx.eval(m(mx.array([[4]]), cache=c))
    # Tiny model has 8 layers total, 3 core layers (5 non-core + 3 * 3 = 14 visits at T=3).
    assert loop.telemetry["mean_passes"] == 3.0
    assert loop.telemetry["mean_layers"] == 14.0


