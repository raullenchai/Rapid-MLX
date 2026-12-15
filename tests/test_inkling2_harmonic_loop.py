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
    load_inkling2_harmonic_adapter,
)
from rapid_mlx.models.inkling2.model import Model
from tests.test_inkling2_model import CONFIG


@pytest.fixture(autouse=True)
def _restore_fast_decode_env(monkeypatch):
    """Attaching the loop turns the fast-decode kernels off for the process;
    keep that from leaking into other tests."""
    monkeypatch.setenv("RAPID_MLX_INKLING2_FAST_DECODE", "1")


def _tiny_model(
    sliding_window: int = 8,
    vocab_size: int = 128,
    unpadded_vocab_size: int = 120,
) -> Model:
    mx.random.seed(0)
    cfg = copy.deepcopy(CONFIG)
    cfg["text_config"]["sliding_window_size"] = sliding_window
    cfg["text_config"]["vocab_size"] = vocab_size
    cfg["text_config"]["unpadded_vocab_size"] = unpadded_vocab_size
    m = Model(ModelArgs.from_dict(cfg))
    m.eval()
    return m


def _make_adapter(
    *, zero_init: bool = False, adaptive: bool = False, tau3: float = 1.45
):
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
        "g_h": np.zeros((1,), np.float32)
        if zero_init
        else np.array([0.25], np.float32),
        "g_b": np.zeros((1,), np.float32)
        if zero_init
        else np.array([0.35], np.float32),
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
    loop = Orbit2HarmonicLoop(m.args.text, meta, {k: mx.array(v) for k, v in w.items()})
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
    ah = 2.0 * sig(
        silu(fgh @ w["gate_h_down.weight"].T) @ w["gate_h_up.weight"].T
        + w["gate_h_up.bias"]
    )
    ab = 2.0 * sig(
        silu(fgb @ w["gate_b_down.weight"].T) @ w["gate_b_up.weight"].T
        + w["gate_b_up.bias"]
    )
    lh = silu(f3 @ w["lora_h_down.weight"].T) @ w["lora_h_up.weight"].T
    lb = silu(f3 @ w["lora_b_down.weight"].T) @ w["lora_b_up.weight"].T
    exp_h = h1 + np.tanh(w["g_h"]) * (ah * dh) + lh
    exp_b12 = b1 + np.tanh(w["g_b"]) * (ab * db) + lb

    got_h, got_bs = loop.mix_orbit2(
        mx.array(h1), mx.array(bs1), mx.array(h2), mx.array(bs2)
    )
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
        {
            **meta,
            "mode": "adaptive_fast",
            "adaptive_early_exit": {"enabled": True, "tau3_fast": 1e9},
        },
        w,
    )
    _write_adapter(
        d_neg,
        {
            **meta,
            "mode": "adaptive_fast",
            "adaptive_early_exit": {"enabled": True, "tau3_fast": -1.0},
        },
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


def test_padded_mixed_batch_generator_adaptive_parity(tmp_path):
    """P1 regression: BatchGenerator padded chunks with mixed T=3/T=6 rows match standalone B=1 logprobs."""
    import itertools

    from mlx_lm.generate import BatchGenerator

    meta, w = _make_adapter(zero_init=False, adaptive=True, tau3=0.6)
    _write_adapter(tmp_path, meta, w)

    def _scripted_sampler(seq):
        it = itertools.chain(iter(seq), itertools.repeat(seq[-1]))
        return lambda logprobs: mx.array([next(it)] * logprobs.shape[0])

    def _run_bg(prompts, scripts):
        m = _tiny_model(sliding_window=8)
        load_inkling2_harmonic_adapter(m, tmp_path, mode="adaptive_fast", tau3=0.6)
        bg = BatchGenerator(
            m,
            stop_tokens=[[999999]],
            prefill_step_size=2,
            completion_batch_size=len(prompts),
            prefill_batch_size=len(prompts),
        )
        uids = bg.insert(
            prompts,
            max_tokens=[6] * len(prompts),
            samplers=[_scripted_sampler(s) for s in scripts],
        )
        traces = {u: [] for u in uids}
        while True:
            res = bg.next()
            g = res[1] if isinstance(res, tuple) else res
            p = res[0] if isinstance(res, tuple) else []
            if not p and not g:
                break
            for r in g:
                traces[r.uid].append(np.array(r.logprobs, dtype=np.float32))
        bg.close()
        return [traces[u] for u in uids]

    pa, sa = [1, 2, 3, 4, 5, 6], [20, 21, 22, 23, 24, 25]
    pb, sb = [7, 8, 9, 10, 11, 12, 13, 14], [30, 31, 32, 33, 34, 35]
    (a_solo,) = _run_bg([pa], [sa])
    (b_solo,) = _run_bg([pb], [sb])
    a_batch, b_batch = _run_bg([pa, pb], [sa, sb])
    for step_a1, step_a2 in zip(a_solo, a_batch):
        np.testing.assert_allclose(step_a1, step_a2, rtol=1e-5, atol=1e-5)
    for step_b1, step_b2 in zip(b_solo, b_batch):
        np.testing.assert_allclose(step_b1, step_b2, rtol=1e-5, atol=1e-5)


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
    np.testing.assert_array_equal(
        np.array(p4_conv[:, :-1, :]), np.array(prev_p4_conv[:, 1:, :])
    )
    np.testing.assert_array_equal(
        np.array(p4_conv[:, -1:, :]), np.array(p3_conv[:, -1:, :])
    )


def test_prefill_does_not_skip_orbit2_when_earlier_token_exceeds_tau3(
    tmp_path, monkeypatch
):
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
    for cand in (
        [1, 7, 13, 19, 2],
        [2, 19, 13, 7, 1],
        [3, 11, 5, 17, 4],
        [4, 17, 5, 11, 3],
    ):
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
    sentinel_row0 = mx.array(
        [[[99.0, 99.0], [88.0, 88.0], [77.0, 77.0]]], dtype=mx.float32
    )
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

    copy_harmonic_twin_cache(
        [CacheList(src_qkv, src_conv)], [CacheList(dst_qkv, dst_conv)], n_tokens=2
    )
    mx.eval(dst_conv.cache[0])

    # Row 0 processed 0 valid tokens -> must preserve sentinel [99, 88, 77] untouched!
    np.testing.assert_array_equal(
        np.array(dst_conv.cache[0][0]), np.array(sentinel_row0[0])
    )
    # Row 1 processed 2 valid tokens -> shifts by 2: [init_row1[-1], sc[1, -2], sc[1, -1]] = [3, 20, 30]!
    np.testing.assert_array_equal(
        np.array(dst_conv.cache[0][1]),
        np.array([[3.0, 3.0], [20.0, 20.0], [30.0, 30.0]], dtype=np.float32),
    )
    assert dst_qkv.offset == 2


def test_cast_and_quant_predicates_exclude_harmonic_loop_and_geometry_telemetry(
    tmp_path,
):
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


def test_phase_latch_prefill_warmup_latch_monotonic_and_exit_parity(tmp_path):
    """Verify phase_latch: prefill + warmup match stock_t3 bit-for-bit, EMA latches monotonically, and 200004 drops back to T=3."""
    from rapid_mlx.models.inkling2.harmonic_loop import THINK_ENTER_TOKEN_ID

    meta, w = _make_adapter(zero_init=False, adaptive=True, tau3=-1.0)
    meta["mode"] = "phase_latch"
    meta["phase_latch"] = {
        "enabled": True,
        "latch_warmup_tokens": 3,
        "ema_alpha": 0.5,
        "hard_latch_steps": 0,
        "tau3_latch": -1.0,
    }
    _write_adapter(tmp_path, meta, w)

    m_stock = _tiny_model(
        sliding_window=8, vocab_size=200128, unpadded_vocab_size=200100
    )
    m_pl = _tiny_model(sliding_window=8, vocab_size=200128, unpadded_vocab_size=200100)
    loop = load_inkling2_harmonic_adapter(m_pl, tmp_path)
    assert loop.phase_latch is True
    assert loop.latch_warmup_tokens == 3

    cs = m_stock.make_cache()
    cp = m_pl.make_cache()

    # Prefill ending with <|content_thinking|> (200008): 0.0 drift vs stock T=3 even with tau3=-1.0.
    prompt = mx.array([[1, 2, 3, THINK_ENTER_TOKEN_ID]])
    out_s = m_stock(prompt, cache=cs)
    out_p = m_pl(prompt, cache=cp)
    mx.eval(out_s, out_p)
    np.testing.assert_array_equal(np.array(out_p), np.array(out_s))
    assert loop.telemetry["decode_tokens"] == 0
    assert cp[0][0].offset == cp[12][0].offset == 4

    # Warmup steps 1 and 2 (< 3): must remain bit-identical to stock T=3.
    for tok in (10, 11):
        ls = m_stock(mx.array([[tok]]), cache=cs)
        lp = m_pl(mx.array([[tok]]), cache=cp)
        mx.eval(ls, lp)
        np.testing.assert_array_equal(np.array(lp), np.array(ls))

    assert loop.telemetry["pass_counts"] == {3: 2, 6: 0}
    assert loop.telemetry["latched_requests"] == 0

    # Step 3 (>= warmup 3, ema_s3 > -1.0): latches to Orbit-2 (T=6).
    ls3 = m_stock(mx.array([[12]]), cache=cs)
    lp3 = m_pl(mx.array([[12]]), cache=cp)
    mx.eval(ls3, lp3)
    assert not np.array_equal(np.array(lp3), np.array(ls3))
    assert loop.telemetry["pass_counts"] == {3: 2, 6: 1}
    assert loop.telemetry["latched_requests"] == 1

    # Step 4 with tau3 raised to 1e9: must STAY latched monotonically inside <|content_thinking|>!
    loop.tau3 = 1e9
    lp4 = m_pl(mx.array([[13]]), cache=cp)
    mx.eval(lp4)
    assert loop.telemetry["pass_counts"] == {3: 2, 6: 2}

    # Exit token 200004 (<|content_text|>) drops immediately back to T=3 even if tau3=-1.0!
    loop.tau3 = -1.0
    lp_exit = m_pl(mx.array([[200004]]), cache=cp)
    lp_after = m_pl(mx.array([[14]]), cache=cp)
    mx.eval(lp_exit, lp_after)
    assert loop.telemetry["pass_counts"] == {3: 4, 6: 2}

    # Re-entering 200008 resets think_steps=0 & runs warmup at T=3 again before latching at step 3.
    for tok in (200008, 15):  # steps 1, 2 (< 3)
        mx.eval(m_pl(mx.array([[tok]]), cache=cp))
    assert loop.telemetry["pass_counts"] == {3: 6, 6: 2}
    mx.eval(m_pl(mx.array([[16]]), cache=cp))  # step 3 -> re-latches!
    assert loop.telemetry["pass_counts"] == {3: 6, 6: 3}
    assert loop.telemetry["latched_requests"] == 2
    for j in range(9):
        assert cp[3 + j][0].offset == cp[12 + j][0].offset == 13


def test_phase_latch_all_exit_tokens_and_hard_step_trigger(tmp_path):
    """All 6 Inkling exit tokens drop out of thinking; hard_latch_steps triggers even when tau3=1e9."""
    from rapid_mlx.models.inkling2.harmonic_loop import THINK_EXIT_TOKEN_IDS

    meta, w = _make_adapter(zero_init=False, adaptive=True, tau3=1e9)
    meta["mode"] = "phase_latch"
    meta["phase_latch"] = {
        "enabled": True,
        "latch_warmup_tokens": 2,
        "ema_alpha": 0.08,
        "hard_latch_steps": 4,
        "tau3_latch": 1e9,
    }
    _write_adapter(tmp_path, meta, w)

    m = _tiny_model(sliding_window=8, vocab_size=200128, unpadded_vocab_size=200100)
    loop = load_inkling2_harmonic_adapter(m, tmp_path)
    cache = m.make_cache()

    mx.eval(m(mx.array([[1, 200008]]), cache=cache))
    # Steps 1, 2, 3 stay at T=3; step 4 hits hard_latch_steps=4 -> latches to T=6.
    for tok in (10, 11, 12):
        mx.eval(m(mx.array([[tok]]), cache=cache))
    assert loop.telemetry["pass_counts"] == {3: 3, 6: 0}
    mx.eval(m(mx.array([[13]]), cache=cache))
    assert loop.telemetry["pass_counts"] == {3: 3, 6: 1}
    assert loop.telemetry["latched_requests"] == 1

    # Verify every exit token drops out of thinking immediately and stays at T=3 afterwards.
    for exit_tok in sorted(THINK_EXIT_TOKEN_IDS):
        mx.eval(m(mx.array([[200008, 20, 21, 22, 23]]), cache=m.make_cache()))
        c_row = m.make_cache()
        mx.eval(m(mx.array([[1, 200008]]), cache=c_row))
        for t in (10, 11, 12, 13):  # latch at step 4
            mx.eval(m(mx.array([[t]]), cache=c_row))
        before_t3 = loop.telemetry["pass_counts"][3]
        mx.eval(m(mx.array([[exit_tok]]), cache=c_row))
        mx.eval(m(mx.array([[30]]), cache=c_row))
        assert loop.telemetry["pass_counts"][3] == before_t3 + 2


def test_phase_latch_batched_row_independence(tmp_path):
    """Batched rows keep independent phase_latch states (one latched T=6 while sibling runs T=3)."""
    meta, w = _make_adapter(zero_init=False, adaptive=True, tau3=-1.0)
    meta["mode"] = "phase_latch"
    meta["phase_latch"] = {
        "enabled": True,
        "latch_warmup_tokens": 2,
        "ema_alpha": 0.2,
        "hard_latch_steps": 0,
        "tau3_latch": -1.0,
    }
    _write_adapter(tmp_path, meta, w)

    m_stock = _tiny_model(
        sliding_window=8, vocab_size=200128, unpadded_vocab_size=200100
    )
    m_pl = _tiny_model(sliding_window=8, vocab_size=200128, unpadded_vocab_size=200100)
    loop = load_inkling2_harmonic_adapter(m_pl, tmp_path)

    cs = m_stock.make_cache()
    cp = m_pl.make_cache()

    # Row 0 ends in 200008 (in_thinking=True); Row 1 ends in 200004 (in_thinking=False).
    prompt = mx.array([[1, 2, 3, 200008], [200008, 5, 200004, 6]])
    ps = m_stock(prompt, cache=cs)
    pp = m_pl(prompt, cache=cp)
    mx.eval(ps, pp)
    np.testing.assert_array_equal(np.array(pp), np.array(ps))

    # Decode step 1 (warmup step 1 < 2): both rows run T=3 -> bit-identical to stock.
    d1s = m_stock(mx.array([[10], [20]]), cache=cs)
    d1p = m_pl(mx.array([[10], [20]]), cache=cp)
    mx.eval(d1s, d1p)
    np.testing.assert_array_equal(np.array(d1p), np.array(d1s))
    assert loop.telemetry["pass_counts"] == {3: 2, 6: 0}

    # Decode step 2 (warmup step 2 >= 2): Row 0 latches to T=6, Row 1 remains T=3!
    d2s = m_stock(mx.array([[11], [21]]), cache=cs)
    d2p = m_pl(mx.array([[11], [21]]), cache=cp)
    mx.eval(d2s, d2p)
    assert not np.array_equal(np.array(d2p[0]), np.array(d2s[0]))
    assert not mx.any(mx.isnan(d2p)).item()
    assert loop.telemetry["pass_counts"] == {3: 3, 6: 1}
    assert loop.telemetry["latched_requests"] == 1

    # Decode step 3: Row 0 gets exit token 200024 (<|content_xml|>), drops back to T=3 -> both T=3!
    d3p = m_pl(mx.array([[200024], [22]]), cache=cp)
    mx.eval(d3p)
    assert loop.telemetry["pass_counts"] == {3: 5, 6: 1}
    for j in range(9):
        assert cp[3 + j][0].offset == cp[12 + j][0].offset == 7


def test_phase_latch_chunked_prefill_preserves_phase(tmp_path):
    """Chunked prefill preserves prior 200008 thinking state when second chunk has no delimiters."""
    meta, w = _make_adapter(zero_init=False, adaptive=True, tau3=-1.0)
    meta["mode"] = "phase_latch"
    meta["phase_latch"] = {
        "enabled": True,
        "latch_warmup_tokens": 1,
        "ema_alpha": 0.5,
        "hard_latch_steps": 0,
        "tau3_latch": -1.0,
    }
    _write_adapter(tmp_path, meta, w)

    m_stock = _tiny_model(
        sliding_window=8, vocab_size=200128, unpadded_vocab_size=200100
    )
    m_pl = _tiny_model(sliding_window=8, vocab_size=200128, unpadded_vocab_size=200100)
    loop = load_inkling2_harmonic_adapter(m_pl, tmp_path)

    cs = m_stock.make_cache()
    cp = m_pl.make_cache()

    # Chunk 1 ends in 200008, Chunk 2 continues with normal tokens [15, 16]: both must run T=3!
    p1_s = m_stock(mx.array([[1, 200008]]), cache=cs)
    p1_p = m_pl(mx.array([[1, 200008]]), cache=cp)
    mx.eval(p1_s, p1_p)
    np.testing.assert_array_equal(np.array(p1_p), np.array(p1_s))

    p2_s = m_stock(mx.array([[15, 16]]), cache=cs)
    p2_p = m_pl(mx.array([[15, 16]]), cache=cp)
    mx.eval(p2_s, p2_p)
    np.testing.assert_array_equal(np.array(p2_p), np.array(p2_s))

    # First decode step after chunked prefill: in_thinking was preserved from chunk 1, warmup=1 -> latches!
    d1 = m_pl(mx.array([[17]]), cache=cp)
    mx.eval(d1)
    assert loop.telemetry["pass_counts"] == {3: 0, 6: 1}
    assert loop.telemetry["latched_requests"] == 1


def test_phase_latch_survives_cache_filter_extend_and_extract(tmp_path):
    """Continuous-batching CacheList filter/extend/extract preserves per-row PhaseLatchState."""
    meta, w = _make_adapter(zero_init=False, adaptive=True, tau3=-1.0)
    meta["mode"] = "phase_latch"
    meta["phase_latch"] = {
        "enabled": True,
        "latch_warmup_tokens": 1,
        "ema_alpha": 0.5,
        "hard_latch_steps": 0,
        "tau3_latch": -1.0,
    }
    _write_adapter(tmp_path, meta, w)

    m_pl = _tiny_model(sliding_window=8, vocab_size=200128, unpadded_vocab_size=200100)
    loop = load_inkling2_harmonic_adapter(m_pl, tmp_path)

    # Request A enters thinking (200008); Request B is in final text (200004).
    cache_a = m_pl.make_cache()
    cache_b = m_pl.make_cache()
    mx.eval(m_pl(mx.array([[1, 200008]]), cache=cache_a))
    mx.eval(m_pl(mx.array([[2, 200004]]), cache=cache_b))

    # Request A decode step 1 -> latches to T=6; Request B decode step 1 -> stays T=3.
    mx.eval(m_pl(mx.array([[10]]), cache=cache_a))
    mx.eval(m_pl(mx.array([[20]]), cache=cache_b))
    assert loop.telemetry["pass_counts"] == {3: 1, 6: 1}

    # Merge [Request B, Request A] via CacheList.merge and verify row-1 remains latched while row-0 stays T=3!
    merged = [type(ca).merge([cb, ca]) for cb, ca in zip(cache_b, cache_a)]
    mx.eval(m_pl(mx.array([[21], [11]]), cache=merged))
    assert loop.telemetry["pass_counts"] == {3: 2, 6: 2}

    # Filter out Request B (keep index [1] = Request A) and extract/decode -> must STILL stay latched (T=6)!
    for c in merged:
        c.filter([1])
    mx.eval(m_pl(mx.array([[12]]), cache=merged))
    assert loop.telemetry["pass_counts"] == {3: 2, 6: 3}


def test_generate_with_harmonic_cascade_stop_and_escalation(tmp_path):
    """Zero-label cascade returns Stage-1 on stop and escalates strictly on length truncation."""
    from types import SimpleNamespace

    from rapid_mlx.models.inkling2.harmonic_loop import generate_with_harmonic_cascade

    meta, w = _make_adapter(zero_init=False, adaptive=True, tau3=1.45)
    meta["mode"] = "phase_latch"
    _write_adapter(tmp_path, meta, w)
    model = _tiny_model()
    loop = load_inkling2_harmonic_adapter(model, tmp_path)

    calls = []

    def fake_stream_stop(m, tok, *, prompt, max_tokens, **kw):
        calls.append(("stage", m.model.language_model.harmonic_loop is not None))
        yield SimpleNamespace(text="ans1", finish_reason="stop")

    out1, info1 = generate_with_harmonic_cascade(
        model,
        tokenizer=None,
        prompt="q1",
        max_tokens=4,
        return_cascade_info=True,
        step_generate_fn=fake_stream_stop,
    )
    assert out1 == "ans1"
    assert info1 == {
        "escalated": False,
        "stage": 1,
        "tokens": 1,
        "finish_reason": "stop",
    }
    assert calls == [("stage", False)]
    assert model.model.language_model.harmonic_loop is loop
    assert loop.mode == "phase_latch"

    calls.clear()

    def fake_stream_trunc(m, tok, *, prompt, max_tokens, **kw):
        has_loop = m.model.language_model.harmonic_loop is not None
        calls.append(
            (
                "stage",
                has_loop,
                getattr(m.model.language_model.harmonic_loop, "mode", None),
            )
        )
        if not has_loop:
            for _ in range(max_tokens):
                yield SimpleNamespace(text="t", finish_reason="length")
        else:
            yield SimpleNamespace(text="rescued", finish_reason="stop")

    out2, info2 = generate_with_harmonic_cascade(
        model,
        tokenizer=None,
        prompt="q2",
        max_tokens=3,
        stage2_mode="fixed_t6",
        return_cascade_info=True,
        step_generate_fn=fake_stream_trunc,
    )
    assert out2 == "rescued"
    assert info2["escalated"] is True and info2["stage"] == 2
    assert calls == [("stage", False, None), ("stage", True, "fixed_t6")]
    # Restores original loop configuration cleanly
    assert loop.mode == "phase_latch" and loop.phase_latch is True


def test_autoload_env_mode_and_tau3_override(tmp_path, monkeypatch):
    """_try_inject_inkling2_harmonic honors RAPID_MLX_INKLING2_HARMONIC_MODE and TAU3."""
    from rapid_mlx.utils.tokenizer import _try_inject_inkling2_harmonic

    meta, w = _make_adapter(zero_init=False, adaptive=True, tau3=1.52)
    meta["mode"] = "phase_latch"
    _write_adapter(tmp_path, meta, w)

    model = _tiny_model()
    monkeypatch.setenv("RAPID_MLX_INKLING2_HARMONIC_MODE", "adaptive")
    monkeypatch.setenv("RAPID_MLX_INKLING2_HARMONIC_TAU3", "1.234")
    _try_inject_inkling2_harmonic(model, tmp_path, {"model_type": "inkling2_loop"})
    loop = model.model.language_model.harmonic_loop
    assert loop is not None
    assert loop.mode == "adaptive_fast"
    assert loop.phase_latch is False
    assert loop.adaptive is True
    assert abs(loop.tau3 - 1.234) < 1e-6


def test_batch_generator_and_save_prompt_cache_in_non_phase_latch_modes(tmp_path):
    """P0 regression: adaptive_fast / fixed_t6 and fresh phase_latch caches support extract() and save_prompt_cache."""
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.models.cache import save_prompt_cache

    meta, w = _make_adapter(zero_init=False, adaptive=True, tau3=0.5)
    meta["mode"] = "adaptive_fast"
    _write_adapter(tmp_path, meta, w)

    for mode in ("adaptive_fast", "fixed_t6", "phase_latch"):
        m = _tiny_model(sliding_window=8, vocab_size=200128, unpadded_vocab_size=200100)
        load_inkling2_harmonic_adapter(m, tmp_path, mode=mode)
        fresh = m.make_cache()
        if len(fresh[0].caches) >= 3:
            _ = fresh[0][2].extract(0)
        mx.eval(m(mx.array([[1, 200008, 5]]), cache=fresh))
        merged0 = type(fresh[0]).merge([fresh[0], fresh[0]])
        _ = merged0.extract(0)
        cache_file = tmp_path / f"prompt_cache_{mode}.safetensors"
        save_prompt_cache(str(cache_file), fresh)
        assert cache_file.is_file()

        gen = BatchGenerator(m, stop_tokens={999999})
        uids = gen.insert([[1, 2, 3], [4, 200008, 6, 7]], max_tokens=[2, 2])
        seen = {}
        while True:
            p_resp, g_resp = gen.next()
            if not p_resp and not g_resp:
                break
            for r in g_resp:
                seen.setdefault(r.uid, []).append(r.token)
        assert set(seen) == set(uids)
        assert all(len(v) == 2 for v in seen.values())


def test_mode_validation_stock_t3_noop_and_nan_rejection(tmp_path, monkeypatch):
    """P1 & Nit regressions: stock_t3 skips attach; adaptive override beats fixed_t6 manifest; NaNs/invalid modes rejected."""
    from rapid_mlx.models.inkling2.harmonic_loop import generate_with_harmonic_cascade
    from rapid_mlx.utils.tokenizer import _try_inject_inkling2_harmonic

    meta, w = _make_adapter(zero_init=False, adaptive=False, tau3=1.52)
    meta["mode"] = "fixed_t6"
    meta["adaptive_early_exit"] = {
        "enabled": False,
        "tau3_fast": 1.52,
        "tau3_bal": 1.45,
    }
    _write_adapter(tmp_path, meta, w)

    # 1. stock_t3 env is a clean no-op
    m1 = _tiny_model()
    monkeypatch.setenv("RAPID_MLX_INKLING2_HARMONIC_MODE", "stock_t3")
    _try_inject_inkling2_harmonic(m1, tmp_path, {"model_type": "inkling2_loop"})
    assert m1.model.language_model.harmonic_loop is None

    # 2. adaptive override on a fixed_t6 (enabled=False) manifest enables adaptive halting
    m2 = _tiny_model()
    monkeypatch.setenv("RAPID_MLX_INKLING2_HARMONIC_MODE", "adaptive_bal")
    _try_inject_inkling2_harmonic(m2, tmp_path, {"model_type": "inkling2_loop"})
    loop2 = m2.model.language_model.harmonic_loop
    assert (
        loop2 is not None and loop2.adaptive is True and abs(loop2.tau3 - 1.45) < 1e-6
    )

    # 3. Unknown mode and non-numeric TAU3 raise crisp ValueErrors
    with pytest.raises(ValueError, match="Unsupported Inkling-2 harmonic mode"):
        load_inkling2_harmonic_adapter(_tiny_model(), tmp_path, mode="bogus_mode")

    monkeypatch.setenv("RAPID_MLX_INKLING2_HARMONIC_MODE", "phase_latch")
    monkeypatch.setenv("RAPID_MLX_INKLING2_HARMONIC_TAU3", "not_a_float")
    with pytest.raises(ValueError, match="Invalid RAPID_MLX_INKLING2_HARMONIC_TAU3"):
        _try_inject_inkling2_harmonic(
            _tiny_model(), tmp_path, {"model_type": "inkling2_loop"}
        )

    # 4. NaN weight tensor and prompt_cache in cascade are rejected
    bad_w = dict(w)
    bad_w["g_h"] = mx.array([float("nan")], dtype=mx.float32)
    with pytest.raises(ValueError, match="non-finite"):
        Orbit2HarmonicLoop(_tiny_model().args.text, meta, bad_w)

    with pytest.raises(ValueError, match="prompt_cache"):
        generate_with_harmonic_cascade(m2, None, "hi", prompt_cache=[])


def test_cache_length_mismatch_and_mixed_batch_b1_transition_parity(tmp_path):
    """P2 regressions: cache length mismatch raises ValueError; inactive row in mixed B=2 matches standalone B=1 after latching."""
    meta, w = _make_adapter(zero_init=False, adaptive=True, tau3=-1.0)
    meta["mode"] = "phase_latch"
    meta["phase_latch"] = {
        "enabled": True,
        "latch_warmup_tokens": 2,
        "ema_alpha": 0.5,
        "hard_latch_steps": 0,
        "tau3_latch": -1.0,
    }
    _write_adapter(tmp_path, meta, w)

    m_stock = _tiny_model(
        sliding_window=8, vocab_size=200128, unpadded_vocab_size=200100
    )
    m_pl = _tiny_model(sliding_window=8, vocab_size=200128, unpadded_vocab_size=200100)
    load_inkling2_harmonic_adapter(m_pl, tmp_path)

    with pytest.raises(ValueError, match="cache length mismatch"):
        m_pl(mx.array([[1, 2]]), cache=m_stock.make_cache())

    # Row 0 is already in thinking (latches earlier); Row 1 enters thinking on decode step 1 and latches later!
    # Compare Row 1's B=2 logits after latching against a standalone B=1 execution of Row 1's exact token sequence!
    c_b2 = m_pl.make_cache()
    c_b1 = m_pl.make_cache()

    mx.eval(m_pl(mx.array([[1, 200008], [2, 3]]), cache=c_b2))
    mx.eval(m_pl(mx.array([[2, 3]]), cache=c_b1))

    # Step 1: Row 0 think_step=1 (T=3), Row 1 gets 200008 -> think_step=1 (T=3)
    mx.eval(m_pl(mx.array([[10], [200008]]), cache=c_b2))
    mx.eval(m_pl(mx.array([[200008]]), cache=c_b1))

    # Step 2: Row 0 think_step=2 >= 2 (ACTIVE T=6!), Row 1 gets exit->re-enter or stays T=3?
    # Let's send 200004 to Row 1 on step 1 instead so Row 0 is T=6 while Row 1 is T=3, then Row 1 enters 200008 and latches!
    c_b2 = m_pl.make_cache()
    c_b1 = m_pl.make_cache()
    mx.eval(m_pl(mx.array([[1, 200008], [2, 200004]]), cache=c_b2))
    mx.eval(m_pl(mx.array([[2, 200004]]), cache=c_b1))

    # Decode 1: both T=3
    mx.eval(m_pl(mx.array([[10], [30]]), cache=c_b2))
    mx.eval(m_pl(mx.array([[30]]), cache=c_b1))

    # Decode 2: Row 0 latches to T=6, Row 1 is STILL inactive T=3 (mixed batch! splice_inactive_orbit2_rows runs!)
    out_b2_s2 = m_pl(mx.array([[11], [31]]), cache=c_b2)
    out_b1_s2 = m_pl(mx.array([[31]]), cache=c_b1)
    mx.eval(out_b2_s2, out_b1_s2)
    np.testing.assert_allclose(
        np.array(out_b2_s2[1]), np.array(out_b1_s2[0]), rtol=1e-5, atol=1e-5
    )

    # Decode 3 & 4: Row 1 enters 200008 (step=1, T=3) then step=2 -> Row 1 LATCHES TO T=6!
    mx.eval(m_pl(mx.array([[12], [200008]]), cache=c_b2))
    mx.eval(m_pl(mx.array([[200008]]), cache=c_b1))
    out_b2_s4 = m_pl(mx.array([[13], [32]]), cache=c_b2)
    out_b1_s4 = m_pl(mx.array([[32]]), cache=c_b1)
    mx.eval(out_b2_s4, out_b1_s4)
    np.testing.assert_allclose(
        np.array(out_b2_s4[1]), np.array(out_b1_s4[0]), rtol=1e-5, atol=1e-5
    )


def test_harmonic_kv_conv_helpers_and_manifest_validation_edges(tmp_path, monkeypatch):
    """Exercise RotatingKVCache circular wraparound, helper guards, manifest fallbacks, and default cascade stream."""
    from types import SimpleNamespace

    from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache

    from rapid_mlx.models.inkling2.harmonic_loop import (
        _extract_recent_kv,
        copy_harmonic_twin_cache,
        generate_with_harmonic_cascade,
        has_bundled_inkling2_harmonic,
        splice_inactive_orbit2_rows,
    )

    # 1. Empty KV guard + RotatingKVCache circular boundary wraparound (idx == 0 and 0 < idx < n_tokens)
    empty_kv = KVCache()
    with pytest.raises(ValueError, match="empty"):
        _extract_recent_kv(empty_kv, 1)

    rot = RotatingKVCache(max_size=4, keep=0)
    k4 = mx.arange(4, dtype=mx.float32).reshape(1, 1, 4, 1)
    rot.update_and_fetch(k4, k4)  # _idx wraps or reaches 4; next 2-token update wraps!
    k2 = mx.array([10.0, 11.0], dtype=mx.float32).reshape(1, 1, 2, 1)
    rot.update_and_fetch(k2, k2)
    # Force exact circular wrap states idx == 0 (rem=2) and idx == 1 (rem=2 -> tail + head concat)
    rot._idx = 0
    k_wrap0, _ = _extract_recent_kv(rot, 2)
    assert k_wrap0.shape == (1, 1, 2, 1)
    rot._idx = 1
    k_wrap1, _ = _extract_recent_kv(rot, 2)
    assert k_wrap1.shape == (1, 1, 2, 1)

    # 2. copy_harmonic_twin_cache & splice_inactive_orbit2_rows edge branches
    with pytest.raises(ValueError, match="equal length"):
        copy_harmonic_twin_cache([None], [None, None], 1)

    src_bare = KVCache()
    dst_bare = KVCache()
    src_bare.update_and_fetch(k2, k2)
    src_ac = ArraysCache(2)
    dst_ac = ArraysCache(2)
    src_ac[0] = None
    src_ac[1] = mx.ones((1, 3, 2), dtype=mx.float32)
    dst_ac[0] = None
    dst_ac[1] = mx.zeros((1, 3, 2), dtype=mx.float32)
    src_ac.lengths = mx.array([1], dtype=mx.int32)
    dst_ac.lengths = None
    copy_harmonic_twin_cache(
        [None, CacheList(KVCache(), src_ac), src_bare],
        [None, CacheList(KVCache(), dst_ac), dst_bare],
        1,
    )
    assert dst_ac[0] is None
    assert dst_bare.offset == 1

    splice_inactive_orbit2_rows([None], [None], [None], [True], 1)
    s_ac = ArraysCache(2)
    d_ac = ArraysCache(2)
    s_ac[0] = None
    s_ac[1] = mx.ones((2, 3, 2), dtype=mx.float32)
    d_ac[0] = None
    d_ac[1] = mx.zeros((2, 3, 2), dtype=mx.float32)
    splice_inactive_orbit2_rows(
        [None, CacheList(KVCache(), s_ac)],
        [None, CacheList(KVCache(), d_ac)],
        [None, [None, None]],
        [True, False],
        1,
    )
    assert d_ac[0] is None
    np.testing.assert_allclose(np.array(d_ac[1][1]), 1.0)

    # 3. Manifest & geometry validation errors + tau3 fallbacks + zero extra tensor skip
    t_args = _tiny_model().args.text
    meta, w_np = _make_adapter(zero_init=True)
    w = {k: mx.array(v) for k, v in w_np.items()}

    with pytest.raises(ValueError, match="format must be"):
        Orbit2HarmonicLoop(t_args, {"format": "wrong"}, w)

    no_loop_args = copy.deepcopy(t_args)
    no_loop_args.loop_config = None
    with pytest.raises(ValueError, match="native T=3"):
        Orbit2HarmonicLoop(no_loop_args, meta, w)

    bad_alpha = dict(meta, alpha_scale=float("nan"))
    with pytest.raises(ValueError, match="alpha_scale"):
        Orbit2HarmonicLoop(t_args, bad_alpha, w)

    # Fallback chains for tau3 in phase_latch and adaptive_fast
    m_pl_bal = dict(
        meta,
        mode="phase_latch",
        phase_latch={"enabled": True},
        adaptive_early_exit={"tau3_bal": 0.25},
    )
    assert Orbit2HarmonicLoop(t_args, m_pl_bal, w).tau3 == pytest.approx(0.25)
    m_pl_tau = dict(
        meta,
        mode="phase_latch",
        phase_latch={"enabled": True},
        adaptive_early_exit={"tau3": 0.3},
    )
    assert Orbit2HarmonicLoop(t_args, m_pl_tau, w).tau3 == pytest.approx(0.3)
    m_pl_def = dict(
        meta, mode="phase_latch", phase_latch={"enabled": True}, adaptive_early_exit={}
    )
    assert Orbit2HarmonicLoop(t_args, m_pl_def, w).tau3 > 0.0
    m_af_tau = dict(
        meta, mode="adaptive_fast", adaptive_early_exit={"enabled": True, "tau3": 0.35}
    )
    assert Orbit2HarmonicLoop(t_args, m_af_tau, w).tau3 == pytest.approx(0.35)
    m_af_missing = dict(
        meta, mode="adaptive_fast", adaptive_early_exit={"enabled": True}
    )
    with pytest.raises(ValueError, match="finite tau3"):
        Orbit2HarmonicLoop(t_args, m_af_missing, w)

    bad_ema = dict(meta, phase_latch={"ema_alpha": 0.0})
    with pytest.raises(ValueError, match="ema_alpha"):
        Orbit2HarmonicLoop(t_args, bad_ema, w)

    w_missing = dict(w)
    del w_missing["g_h"]
    with pytest.raises(ValueError, match="missing tensor"):
        Orbit2HarmonicLoop(t_args, meta, w_missing)

    w_shape = dict(w)
    w_shape["g_h"] = mx.zeros((5,), dtype=mx.float32)
    with pytest.raises(ValueError, match="geometry"):
        Orbit2HarmonicLoop(t_args, meta, w_shape)

    w_extra_zero = dict(w, unused_zero=mx.zeros((2,), dtype=mx.float32))
    loop_ok = Orbit2HarmonicLoop(t_args, meta, w_extra_zero)
    st = loop_ok.init_phase_state_prefill(1, None, None, is_continuation=False)
    assert st.in_thinking == [False]

    w_extra_nz = dict(w, unused_nz=mx.ones((2,), dtype=mx.float32))
    with pytest.raises(ValueError, match="unsupported tensor"):
        Orbit2HarmonicLoop(t_args, meta, w_extra_nz)

    assert has_bundled_inkling2_harmonic(None) is False

    # 4. generate_with_harmonic_cascade guards, default mlx_lm.stream_generate, and fixed_t6 / tau3=None escalation
    m_unpatched = _tiny_model()
    with pytest.raises(ValueError, match="requires an attached"):
        generate_with_harmonic_cascade(m_unpatched, None, "hi")

    _write_adapter(tmp_path, meta, w_np)
    m_patched = _tiny_model()
    loop = load_inkling2_harmonic_adapter(m_patched, tmp_path, mode="fixed_t6")
    with pytest.raises(ValueError, match="Unsupported stage2_mode"):
        generate_with_harmonic_cascade(
            m_patched, None, "hi", stage2_mode="invalid_mode"
        )

    import mlx_lm

    calls = []

    def _fake_stream(model_arg, tok_arg, prompt, max_tokens, **kw):
        calls.append(len(calls))
        if len(calls) == 1:
            yield SimpleNamespace(text="trunc", finish_reason="length")
        else:
            yield SimpleNamespace(text="solved", finish_reason="stop")

    monkeypatch.setattr(mlx_lm, "stream_generate", _fake_stream)
    out_fixed = generate_with_harmonic_cascade(
        m_patched, None, "hi", max_tokens=4, stage2_mode="fixed_t6"
    )
    assert out_fixed == "solved"

    calls.clear()
    loop.tau3 = None
    out_pl = generate_with_harmonic_cascade(
        m_patched, None, "hi", max_tokens=4, stage2_mode="phase_latch"
    )
    assert out_pl == "solved"


def test_tokenizer_inkling2_harmonic_injection_guards(tmp_path, monkeypatch):
    """Exercise all guard branches in _try_inject_inkling2_harmonic and _try_inject_inkling2_harmonic_post_load."""
    from rapid_mlx.utils import tokenizer as tok_mod

    meta, w = _make_adapter(zero_init=True)
    _write_adapter(tmp_path, meta, w)

    # Non-inkling2 model_type returns immediately
    m = _tiny_model()
    tok_mod._try_inject_inkling2_harmonic(m, tmp_path, {"model_type": "qwen3"})
    assert getattr(m.model.language_model, "harmonic_loop", None) is None

    monkeypatch.setattr(m, "model_type", "qwen3", raising=False)
    tok_mod._try_inject_inkling2_harmonic_post_load(m, str(tmp_path))
    assert getattr(m.model.language_model, "harmonic_loop", None) is None

    # RAPID_MLX_DISABLE_INKLING2_HARMONIC=1 disables both hooks
    monkeypatch.setenv("RAPID_MLX_DISABLE_INKLING2_HARMONIC", "true")
    tok_mod._try_inject_inkling2_harmonic(m, tmp_path, {"model_type": "inkling2_loop"})
    monkeypatch.setattr(m, "model_type", "inkling2_loop", raising=False)
    tok_mod._try_inject_inkling2_harmonic_post_load(m, str(tmp_path))
    assert getattr(m.model.language_model, "harmonic_loop", None) is None
    monkeypatch.delenv("RAPID_MLX_DISABLE_INKLING2_HARMONIC")

    # Hub snapshot lookup: missing local cache returns None; stock dir without manifest makes zero extra Hub call;
    # manifest-only dir pulls allow_patterns sidecar; manifest without weights fails closed with FileNotFoundError!
    import rapid_mlx.model_downloads as md_mod

    monkeypatch.setattr(
        md_mod,
        "snapshot_download",
        lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("not cached")),
    )
    tok_mod._try_inject_inkling2_harmonic_post_load(m, "missing/repo")
    assert getattr(m.model.language_model, "harmonic_loop", None) is None

    stock_dir = tmp_path / "stock_only"
    stock_dir.mkdir()
    hub_calls = []

    def _mock_stock_snap(repo_id, **kw):
        hub_calls.append(kw)
        return str(stock_dir)

    monkeypatch.setattr(md_mod, "snapshot_download", _mock_stock_snap)
    assert (
        tok_mod._resolve_inkling2_harmonic_snapshot("mlx-community/Inkling-2-Mini-4bit")
        == stock_dir
    )
    assert len(hub_calls) == 1 and hub_calls[0].get("local_files_only") is True

    partial_dir = tmp_path / "partial_harmonic"
    partial_dir.mkdir()
    (partial_dir / BUNDLED_ADAPTER_MANIFEST).write_text(json.dumps(meta))
    with pytest.raises(FileNotFoundError, match="missing"):
        tok_mod._try_inject_inkling2_harmonic(
            _tiny_model(), partial_dir, {"model_type": "inkling2_loop"}
        )

    dl_calls = []

    def _mock_harmonic_snap(repo_id, **kw):
        dl_calls.append(kw)
        if not kw.get("local_files_only"):
            _write_adapter(partial_dir, meta, w)
        return str(partial_dir)

    monkeypatch.setattr(md_mod, "snapshot_download", _mock_harmonic_snap)
    resolved = tok_mod._resolve_inkling2_harmonic_snapshot(
        "rapid-mlx/Adaptive-Harmonic-Inkling-2-Mini-4bit-MLX"
    )
    assert resolved == partial_dir
    assert len(dl_calls) == 2 and "allow_patterns" in dl_calls[1]

    # Successful post-load injection + idempotent early-return when already attached
    tok_mod._try_inject_inkling2_harmonic_post_load(m, str(tmp_path))
    first_loop = m.model.language_model.harmonic_loop
    assert first_loop is not None
    tok_mod._try_inject_inkling2_harmonic(m, tmp_path, {"model_type": "inkling2_loop"})
    tok_mod._try_inject_inkling2_harmonic_post_load(m, str(tmp_path))
    assert m.model.language_model.harmonic_loop is first_loop

    # Top-level load_model_with_fallback dispatches _try_inject_inkling2_harmonic_post_load
    from types import SimpleNamespace

    m_fb = _tiny_model()
    monkeypatch.setattr(m_fb, "model_type", "inkling2_loop", raising=False)
    monkeypatch.setattr(
        tok_mod,
        "_load_model_with_fallback_impl",
        lambda *_a, **_kw: (m_fb, SimpleNamespace(chat_template="x")),
    )
    loaded_m, _ = tok_mod.load_model_with_fallback(str(tmp_path))
    assert getattr(loaded_m.model.language_model, "harmonic_loop", None) is not None


def test_attaching_the_loop_turns_fast_decode_off(tmp_path, monkeypatch):
    """#6188: the fast-decode kernels are only valid for the stock three-pass
    loop. With the harmonic loop attached every six-pass token came out as
    non-finite logits (a run of "!"), so attaching it must switch them off;
    a stock load must leave them on."""
    from rapid_mlx.models.inkling2 import layers
    from rapid_mlx.utils.tokenizer import _try_inject_inkling2_harmonic

    meta, w = _make_adapter(zero_init=False, adaptive=True, tau3=1.52)
    meta["mode"] = "phase_latch"
    _write_adapter(tmp_path, meta, w)

    monkeypatch.setenv("RAPID_MLX_INKLING2_HARMONIC_MODE", "stock_t3")
    _try_inject_inkling2_harmonic(
        _tiny_model(), tmp_path, {"model_type": "inkling2_loop"}
    )
    assert layers._fast_decode_enabled() is True

    monkeypatch.delenv("RAPID_MLX_INKLING2_HARMONIC_MODE")
    _try_inject_inkling2_harmonic(
        _tiny_model(), tmp_path, {"model_type": "inkling2_loop"}
    )
    assert layers._fast_decode_enabled() is False
