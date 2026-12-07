# SPDX-License-Identifier: Apache-2.0
"""Admission, fallback, scheduling, and bit-exact M5 contracts."""

from types import SimpleNamespace as Ns
from unittest.mock import MagicMock, Mock

import pytest

mx = pytest.importorskip("mlx.core")
from rapid_mlx.kernels import moe_grouped_gemm as g
from rapid_mlx.kernels import qwen4_moe_prefill as pf

pytestmark = pytest.mark.requires_mlx
metal = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal required")
QMM = dict(transpose=True, group_size=64, bits=4, sorted_indices=True)


def proj(e=2, n=64, k=64):
    w, s, b = mx.quantize(
        mx.sin(mx.arange(e * n * k).reshape(e, n, k)).astype(mx.bfloat16), 64, 4
    )
    return Ns(
        weight=w, scales=s, biases=b, mode="affine", bits=4, group_size=64, bias=None
    )


@pytest.mark.parametrize("gen", [None, 16, 17])
def test_hardware(monkeypatch, gen):
    patch = monkeypatch.setattr
    patch(mx.metal, "is_available", lambda: True)
    patch(mx, "default_device", lambda: mx.gpu)
    patch(mx, "device_info", lambda: {})
    patch(g, "runtime_context", lambda _: Ns(hardware=Ns(gpu_generation=gen)))
    assert g._gpu_generation() == gen
    patch(mx, "device_info", Mock(side_effect=RuntimeError))
    assert g._gpu_generation() is None
    patch(mx, "default_device", lambda: mx.cpu)
    assert g._gpu_generation() is None
    patch(mx.metal, "is_available", lambda: False)
    assert g._gpu_generation() is None


@pytest.mark.parametrize(
    "case,expected",
    [
        ("ok", None),
        ("disabled", "disabled"),
        ("gpu_none", "gpu_generation"),
        ("gpu16", "gpu_generation"),
        ("xdtype", "dtype"),
        ("e0", "dims"),
        ("e257", "dims"),
        ("m15", "dims"),
        ("bits", "quant"),
        ("mode", "quant"),
        ("gs", "quant"),
        ("bias", "bias"),
        ("w_none", "weights"),
        ("w_ndim", "weights"),
        ("wdtype", "dtype"),
        ("sdtype", "dtype"),
        ("bdtype", "dtype"),
        ("b_none", "weights"),
        ("b_shape", "dims"),
        ("n63", "dims"),
        ("s_shape", "dims"),
        ("probe", "probe_failed"),
        ("bypass", None),
    ],
)
def test_admission(monkeypatch, case, expected):
    p = proj()
    monkeypatch.setenv(g.ENV_VAR, "0" if case == "disabled" else "1")
    gen = {"gpu_none": None, "gpu16": 16}.get(case, 17)
    monkeypatch.setattr(g, "_gpu_generation", lambda: gen)
    monkeypatch.setattr(
        g, "_ensure_probed", lambda mode: case not in ("probe", "bypass")
    )
    muts = {
        "bits": ("bits", 8),
        "mode": ("mode", "mxfp4"),
        "gs": ("group_size", 32),
        "bias": ("bias", 1),
        "w_none": ("weight", None),
        "w_ndim": ("weight", mx.zeros((2, 64), mx.uint32)),
        "wdtype": ("weight", p.weight.astype(mx.float32)),
        "sdtype": ("scales", p.scales.astype(mx.float32)),
        "bdtype": ("biases", p.biases.astype(mx.float32)),
        "b_none": ("biases", None),
        "b_shape": ("biases", mx.zeros((2, 64, 2), mx.bfloat16)),
        "n63": ("weight", mx.zeros((2, 63, 8), mx.uint32)),
        "s_shape": ("scales", mx.zeros((2, 64, 2), mx.bfloat16)),
    }
    if case in muts:
        setattr(p, *muts[case])
    dt = mx.float16 if case == "xdtype" else mx.bfloat16
    e, m = {"e0": 0, "e257": 257}.get(case, 2), 15 if case == "m15" else 16
    assert g.decline_reason(p, dt, e, m, probe=case != "bypass") == expected


@pytest.mark.parametrize(
    "attr,value,reason",
    [
        ("global_scale", None, "global_scale"),
        ("global_scale", Ns(shape=(1,), dtype=mx.float32), "global_scale"),
        ("global_scale", Ns(shape=(2,), dtype=mx.bfloat16), "dtype"),
        ("scales", Ns(shape=(2, 64, 4), ndim=3, dtype=mx.bfloat16), "dtype"),
        ("scales", Ns(shape=(2, 64, 1), ndim=3, dtype=mx.uint8), "dims"),
        ("biases", object(), "bias"),
        ("_HAS_GLOBAL_SCALE", False, "global_scale"),
        (None, None, None),
    ],
)
def test_nvfp4_admission(monkeypatch, attr, value, reason):
    proj = Ns(
        mode="nvfp4",
        bits=4,
        group_size=16,
        weight=Ns(shape=(2, 64, 8), ndim=3, dtype=mx.uint32),
        scales=Ns(shape=(2, 64, 4), ndim=3, dtype=mx.uint8),
        global_scale=Ns(shape=(2,), dtype=mx.float32),
    )
    monkeypatch.setenv(g.ENV_VAR, "1")
    monkeypatch.setattr(g, "_gpu_generation", lambda: 17)
    monkeypatch.setattr(g, "_HAS_GLOBAL_SCALE", True)
    probe = Mock(return_value=True)
    monkeypatch.setattr(g, "_ensure_probed", probe)
    if attr == "_HAS_GLOBAL_SCALE":
        monkeypatch.setattr(g, attr, value)
    elif attr is not None:
        setattr(proj, attr, value)
    assert g.decline_reason(proj, mx.bfloat16, 2, 16) == reason
    if reason is None:
        probe.assert_called_once_with("nvfp4")
    else:
        probe.assert_not_called()


@pytest.mark.parametrize("result", [True, False, RuntimeError()])
def test_probe_cache(monkeypatch, caplog, result):
    run = Mock(side_effect=result if isinstance(result, Exception) else None)
    run.return_value = result
    monkeypatch.setattr(g, "_PROBE_OK", {})
    monkeypatch.setattr(g, "_run_probe", run)
    assert [g._ensure_probed("nvfp4"), g._ensure_probed("nvfp4")] == [
        result is True
    ] * 2
    assert run.call_count == 1 and len(caplog.records) == (result is not True)
    lock = MagicMock()
    lock.__enter__.side_effect = lambda: g._PROBE_OK.update(affine=True)
    monkeypatch.setattr(g, "_PROBE_LOCK", lock)
    monkeypatch.setattr(g, "_PROBE_OK", {})
    assert g._ensure_probed("affine") and run.call_count == 1


@metal
@pytest.mark.parametrize("mismatch", [False, True])
@pytest.mark.parametrize("mode", ["affine", "nvfp4"])
def test_probe_body(monkeypatch, mismatch, mode):
    if mode == "nvfp4" and not g._HAS_GLOBAL_SCALE:
        pytest.skip("MLX lacks gather_qmm global_scale")
    ids = mx.repeat(mx.arange(2, dtype=mx.uint32), 8)

    def launch(x, p, m, tok, _):
        a = (x if tok is None else x[tok])[:, None, :]
        opts = (
            QMM
            if mode == "affine"
            else dict(QMM, mode=mode, group_size=16, global_scale=p.global_scale)
        )
        y = mx.gather_qmm(a, p.weight, p.scales, p.biases, rhs_indices=ids, **opts)
        return y.reshape(m, 64) + int(mismatch)

    run = Mock(side_effect=launch)
    monkeypatch.setattr(g, "_launch_gemm", run)
    assert g._run_probe(mode) is (not mismatch) and run.call_count == (
        1 if mismatch else 2
    )


@metal
@pytest.mark.parametrize("counts", [[0, 1, 0], [64], [0, 65, 129, 0], [0, 0]])
def test_tiles(counts):
    offs, want = [0], []
    for e, c in enumerate(counts):
        want.extend([[e, offs[-1] + r, min(64, c - r)] for r in range(0, c, 64)])
        offs.append(offs[-1] + c)
    meta, total = g.build_tiles(mx.array(offs, mx.uint32), offs[-1])
    assert total.item() == len(want) and meta[: len(want)].tolist() == want


def test_dispatch(monkeypatch):
    x = mx.zeros((16, 64), mx.bfloat16)
    factory = Mock(return_value=Mock(return_value=[x]))
    monkeypatch.setattr(mx.fast, "metal_kernel", factory)
    g._gemm_kernel.cache_clear()
    try:
        kernel = g._gemm_kernel("affine")
        assert (
            "const int kn = more ? (k + 64) : k;" in factory.call_args.kwargs["source"]
        )
    finally:
        g._gemm_kernel.cache_clear()
    monkeypatch.setattr(g, "_gemm_kernel", lambda mode: kernel)
    monkeypatch.setattr(g, "decline_reason", lambda *a: None)
    p, offs = proj(), mx.array([0, 8, 16], mx.uint32)
    tiles = (mx.zeros((2, 3), mx.uint32), mx.array([2], mx.uint32))
    build = Mock(return_value=tiles)
    monkeypatch.setattr(g, "build_tiles", build)
    for tok in (None, mx.arange(16, dtype=mx.uint32)):
        assert g.moe_grouped_gemm(x, p, offs, 16, tok_idx=tok) is x
        assert kernel.call_args.kwargs["inputs"][4] is (
            tiles[1] if tok is None else tok
        )
        assert kernel.call_args.kwargs["template"][-1] == (
            "USE_ROW_MAP",
            tok is not None,
        )
        assert g.moe_grouped_gemm(x, p, offs, 16, tok_idx=tok, tiles=tiles) is x
    assert build.call_count == 2
    bad = [
        (x[:, :63], None),
        (x[:15], None),
        (x, mx.arange(15, dtype=mx.uint32)),
        (x, mx.arange(16, dtype=mx.int32)),
    ]
    assert all(g.moe_grouped_gemm(a, p, offs, 16, tok_idx=t) is None for a, t in bad)
    monkeypatch.setattr(g, "decline_reason", lambda *a: "disabled")
    assert g.moe_grouped_gemm(x, p, offs, 16) is None


@metal
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("fb", ["none", "admission", "up", "down"])
def test_wiring(monkeypatch, fused, fb):
    x, idx = mx.zeros((1, 16, 64), mx.bfloat16), mx.zeros((1, 16, 4), mx.uint32)
    mk = lambda n: Mock(return_value=mx.zeros((64, 1, n), mx.bfloat16))
    mlp = Ns(
        up_proj=mk(64),
        gate_proj=mk(64),
        down_proj=mk(64),
        activation=lambda u, g: u * g,
        gate_up_proj=mk(128) if fused else None,
    )
    build, seen = Mock(wraps=g.build_tiles), []
    monkeypatch.setattr(g, "build_tiles", build)
    monkeypatch.setattr(
        g, "decline_reason", lambda *a: "disabled" if fb == "admission" else None
    )

    def grouped(a, p, o, m, *, tok_idx=None, tiles=None):
        seen.append(tiles)
        assert tiles is seen[0] and (tok_idx is None) == (p is mlp.down_proj)
        if fb == ("down" if p is mlp.down_proj else "up"):
            return None
        return mx.zeros((m, 128 if p is mlp.gate_up_proj else 64), mx.bfloat16)

    monkeypatch.setattr(g, "moe_grouped_gemm", grouped)
    gather = Mock(wraps=pf._gather_x)
    monkeypatch.setattr(pf, "_gather_x", gather)
    monkeypatch.setattr(pf, "fused_combine", lambda y, *a: y)
    blk = Ns(
        num_experts=2,
        switch_mlp=mlp,
        shared_expert=lambda a: a,
        shared_expert_gate=lambda a: a,
    )
    assert (
        pf.fused_moe_prefill_forward(blk, x, idx, idx.astype(mx.bfloat16)).shape[-1]
        == 64
    )
    assert gather.call_count == int(
        fb in ("admission", "up")
    ) and build.call_count == int(fb != "admission")
    assert mlp.down_proj.call_count == int(fb in ("admission", "down"))
    if mlp.down_proj.called:
        assert mlp.down_proj.call_args.args[0].shape == (64, 1, 64)
    assert pf.counting_sort_permute(x, idx, 2)[0].shape == (64, 1, 64)


@metal
@pytest.mark.parametrize(
    "counts", [[16] * 4, [97, 17, 5, 1], [0, 8, 0, 8], [65, 129, 0, 1]]
)
@pytest.mark.parametrize("row_map", [False, True])
def test_exact(counts, row_map):
    p = proj(4, 128, 128)
    # Skip only unsupported hardware/configuration; on admitted hardware the
    # probe must pass so a broken kernel fails here instead of skipping.
    if reason := g.decline_reason(p, mx.bfloat16, 4, sum(counts), probe=False):
        pytest.skip(reason)
    assert g._ensure_probed("affine")
    ids = mx.array([e for e, c in enumerate(counts) for _ in range(c)], mx.uint32)
    offs = mx.concatenate(
        [mx.zeros(1, mx.uint32), mx.cumsum(mx.array(counts, mx.uint32))]
    )
    tok = mx.arange(ids.size, dtype=mx.uint32) % 13
    x = mx.sin(mx.arange(13 * 128).reshape(13, 128)).astype(mx.bfloat16)
    act = g.moe_grouped_gemm(
        x if row_map else x[tok], p, offs, ids.size, tok_idx=tok if row_map else None
    )
    ref = mx.gather_qmm(
        x[tok, None, :], p.weight, p.scales, p.biases, rhs_indices=ids, **QMM
    ).reshape(ids.size, 128)
    assert mx.array_equal(act, ref).item()


@metal
@pytest.mark.parametrize("fused", [False, True])
def test_block(monkeypatch, fused):
    import mlx.nn as nn

    from rapid_mlx.models.qwen4_exp import SparseMoeBlock
    from rapid_mlx.moe_fusion import fuse_gate_up

    blk = SparseMoeBlock(
        Ns(
            hidden_size=64,
            num_experts=8,
            num_experts_per_tok=4,
            norm_topk_prob=True,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
    )
    blk.set_dtype(mx.bfloat16)
    blk.eval()
    nn.quantize(blk, group_size=64, bits=4)
    assert not fused or fuse_gate_up(blk) == 1
    monkeypatch.setenv(g.ENV_VAR, "1")
    p = blk.switch_mlp.gate_up_proj if fused else blk.switch_mlp.up_proj
    # Skip only unsupported hardware/configuration; on admitted hardware the
    # probe must pass so a broken kernel fails here instead of skipping.
    if reason := g.decline_reason(p, mx.bfloat16, 8, 64, probe=False):
        pytest.skip(reason)
    assert g._ensure_probed("affine")
    monkeypatch.setenv("RAPID_MLX_QWEN4_MOE_PREFILL_FUSED", "1")
    for length in (1, 32):
        x = mx.random.normal((1, length, 64)).astype(mx.bfloat16)
        monkeypatch.setenv(g.ENV_VAR, "0")
        ref = blk(x)
        mx.eval(ref)
        monkeypatch.setenv(g.ENV_VAR, "1")
        assert mx.array_equal(blk(x), ref).item()


@pytest.mark.parametrize("k,row_map", [(2304, True), (1152, False)])
def test_nvfp4_inkling_exact(monkeypatch, k, row_map):
    from rapid_mlx.kernels.qwen4_moe_prefill import counting_sort_permute_with_offsets

    monkeypatch.setenv(g.ENV_VAR, "1")
    e, n, tokens, top_k = 128, 2304, 512, 8
    quant = dict(mode="nvfp4", bits=4, group_size=16)
    p = Ns(
        **quant,
        weight=Ns(shape=(e, n, k // 8), ndim=3, dtype=mx.uint32),
        scales=Ns(shape=(e, n, k // 16), ndim=3, dtype=mx.uint8),
        global_scale=Ns(shape=(e,), dtype=mx.float32),
    )
    reason = g.decline_reason(p, mx.bfloat16, e, tokens * top_k, probe=False)
    if reason == "gpu_generation":
        pytest.skip(reason)
    assert reason is None
    assert g._ensure_probed("nvfp4")

    with mx.stream(mx.gpu):
        words = mx.random.randint(
            0, 65536, (2, *p.weight.shape), dtype=mx.uint32, key=mx.random.key(1)
        )
        p.weight = words[0] | (words[1] << 16)
        p.scales = mx.random.randint(
            0, 127, p.scales.shape, dtype=mx.uint8, key=mx.random.key(2)
        )
        p.global_scale = mx.linspace(0.31, 3.83, e)
        x = mx.random.normal((1, tokens, k), dtype=mx.bfloat16, key=mx.random.key(3))
        # Route every token to expert zero so the plan must split its rows.
        tail = 1 + (
            mx.arange(tokens, dtype=mx.uint32)[:, None]
            + 13 * mx.arange(top_k - 1, dtype=mx.uint32)
        ) % (e - 1)
        ids = mx.concatenate([mx.zeros((tokens, 1), mx.uint32), tail], axis=-1)
        ids = ids.reshape(1, tokens, top_k)
        xs, sorted_ids, _, tok, offsets = counting_sort_permute_with_offsets(x, ids, e)
        expected = mx.gather_qmm(
            xs,
            p.weight,
            p.scales,
            global_scale=p.global_scale,
            rhs_indices=sorted_ids,
            transpose=True,
            sorted_indices=True,
            **quant,
        ).reshape(ids.size, n)
        actual = g.moe_grouped_gemm(
            x if row_map else xs, p, offsets, ids.size, tok_idx=tok if row_map else None
        )
        assert actual is not None
        assert mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8)).item()
