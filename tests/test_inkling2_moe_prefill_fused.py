# SPDX-License-Identifier: Apache-2.0
"""Inkling2 prefill permutation, fp32 epilogue, and fail-closed admission."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

mx = pytest.importorskip("mlx.core")
from rapid_mlx.kernels import moe_grouped_gemm as grouped
from rapid_mlx.kernels import qwen4_moe_prefill as pf
from rapid_mlx.models.inkling2 import layers

pytestmark = pytest.mark.requires_mlx
metal = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal required")
ENV = "RAPID_MLX_INKLING2_MOE_PREFILL_FUSED"


def equal(a, b):
    assert mx.array_equal(a, b).item()


def admitted(dtype=mx.bfloat16, wdtype=mx.float32, e=8, k=4, h=64):
    # Metal is required by the test marker; on any Metal GPU the probe must pass, so a
    # broken kernel fails these parity tests instead of silently skipping them.
    assert pf._probe_fp32_moe_prefill(dtype, wdtype, e, k, h)


@pytest.mark.parametrize("gather", [False, True])
@metal
def test_offsets(gather):
    admitted()
    x = mx.random.normal((2, 137, 64)).astype(mx.bfloat16)
    indices = mx.random.randint(0, 5, (2, 137, 4)).astype(mx.int32)
    xs, idx, inv, tok, offsets = pf.counting_sort_permute_with_offsets(
        x if gather else None, indices, 8, gather_x=gather
    )
    equal(idx[inv], indices.flatten())
    equal(mx.sort(inv), mx.arange(indices.size, dtype=mx.uint32))
    equal(tok[inv], mx.arange(indices.size, dtype=mx.uint32) // 4)
    equal(
        offsets,
        mx.array([int((indices < e).sum().item()) for e in range(9)], mx.uint32),
    )
    equal(idx, mx.sort(indices.flatten()))
    if gather:
        equal(xs[:, 0], x.reshape(-1, 64)[tok])
    else:
        assert xs is None


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("wdtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("h", [64, 256, 2304])
@pytest.mark.parametrize("hotspot", [False, True])
@metal
def test_combine(dtype, wdtype, h, hotspot):
    admitted(dtype, wdtype, h=h)
    indices = (
        mx.zeros((2, 16, 4), mx.uint32)
        if hotspot
        else mx.random.randint(0, 8, (2, 16, 4)).astype(mx.uint32)
    )
    indices[..., 1] = indices[..., 0]
    _, _, inv = pf.counting_sort_permute(mx.zeros((2, 16, h), dtype), indices, 8)
    y = mx.random.normal((indices.size, 1, h)).astype(dtype)
    weights = mx.random.uniform(shape=indices.shape).astype(wdtype)
    weights[:, ::3] = 0
    expected = layers._combine_experts(y[inv].reshape(2, 16, 4, h), weights).astype(
        dtype
    )
    equal(pf.fused_combine_fp32(y, inv, weights), expected)
    equal(
        pf.fused_combine_fp32(y, inv, weights.reshape(-1, 4)), expected.reshape(-1, h)
    )


def block_for(dtype, mode="none", scale=False):
    block = layers.SparseMoeBlock(
        SimpleNamespace(
            hidden_size=64,
            intermediate_size=64,
            n_routed_experts=8,
            num_experts_per_tok=4,
            mlp_gate_softcap=7.0,
            mlp_up_softcap=7.0,
            route_scale=1.0,
        )
    )
    block.set_dtype(dtype)
    if mode != "none":
        for name in ("gate_up_proj", "down_proj"):
            proj = getattr(block.experts, name)
            setattr(
                block.experts,
                name,
                proj.to_quantized(16 if mode == "nvfp4" else 64, 4, mode, scale),
            )
    block.eval()
    return block


@pytest.mark.parametrize(
    "dtype,mode,scale",
    [
        (mx.bfloat16, "affine", False),
        (mx.float16, "affine", False),
        (mx.bfloat16, "nvfp4", False),
        (mx.bfloat16, "nvfp4", True),
        (mx.bfloat16, "none", False),
    ],
)
@metal
def test_block(monkeypatch, dtype, mode, scale):
    admitted(dtype)
    block = block_for(dtype, mode, scale)
    fused = Mock(wraps=layers._fused_moe_prefill)
    monkeypatch.setattr(layers, "_fused_moe_prefill", fused)
    for length in (1, 16, 63, 137):
        x = (mx.random.normal((2, length, 64)) * 0.1).astype(dtype)
        monkeypatch.setenv(ENV, "0")
        expected = block(x)
        mx.eval(expected)
        monkeypatch.setenv(ENV, "1")
        actual = block(x)
        if length == 1:
            equal(actual.view(mx.uint8), expected.view(mx.uint8))
            assert fused.call_count == 0
        else:
            assert mx.allclose(actual, expected, atol=0.001, rtol=0.01).item()
        states, weights = block._forward(x, False, False)
        equal(layers._combine_experts(states, weights).astype(dtype), expected)
    assert fused.call_count == 3


@pytest.mark.parametrize(
    "reason,case",
    [
        (reason, case)
        for reason, cases in [
            (None, "ok"),
            ("disabled", "disabled"),
            ("training_or_sharded", "training sharded"),
            ("no_metal", "metal cpu"),
            ("decode_or_rank", "rank decode"),
            ("dtype", "x_dtype w_dtype i_dtype down_dtype"),
            ("shape", "i_rank i_shape w_shape"),
            ("dims", "small e0 e257 k0 k17 width"),
            ("kernel_probe_failed", "probe"),
        ]
        for case in cases.split()
    ],
)
@metal
def test_decline(monkeypatch, reason, case):
    monkeypatch.setenv(ENV, "0" if case == "disabled" else "1")
    monkeypatch.setattr(
        pf, "_probe_fp32_moe_prefill", lambda *a, case=case: case != "probe"
    )
    block = Mock(
        training=case == "training",
        sharding_group=object() if case == "sharded" else None,
    )
    block.experts.gate_up_proj.num_experts = {"e0": 0, "e257": 257}.get(case, 8)
    block.experts.down_proj.scales = None
    block.experts.down_proj.weight.dtype = (
        mx.float32 if case == "down_dtype" else mx.bfloat16
    )
    if case == "metal":
        monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    if case == "cpu":
        monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    shape = {
        "rank": (16, 64),
        "decode": (1, 1, 64),
        "small": (1, 2, 64),
        "width": (1, 16, 65),
    }.get(case, (1, 16, 64))
    x = mx.zeros(shape, mx.float32 if case == "x_dtype" else mx.bfloat16)
    ishape = {
        "i_rank": (16, 4),
        "i_shape": (2, 16, 4),
        "k0": (1, 16, 0),
        "k17": (1, 16, 17),
    }.get(case, (*shape[:-1], 4))
    idx = mx.zeros(ishape, mx.int64 if case == "i_dtype" else mx.int32)
    weights = mx.zeros(
        (1, 16, 1) if case == "w_shape" else ishape,
        mx.int32 if case == "w_dtype" else mx.float32,
    )
    assert pf.inkling2_moe_prefill_decline_reason(block, x, idx, weights) == reason


@metal
def test_failed_probe_cached_and_fallback(monkeypatch):
    monkeypatch.setattr(pf, "_FP32_PROBE_CACHE", {})
    failed = Mock(side_effect=RuntimeError("compile/launch failed"))
    monkeypatch.setattr(pf, "fused_combine_fp32", failed)
    block = block_for(mx.bfloat16)
    x = mx.ones((1, 16, 64), mx.bfloat16)
    monkeypatch.setenv(ENV, "0")
    expected = block(x)
    mx.eval(expected)
    monkeypatch.setenv(ENV, "1")
    for _ in range(2):
        idx, weights = block.gate(x)
        assert (
            pf.inkling2_moe_prefill_decline_reason(block, x, idx, weights)
            == "kernel_probe_failed"
        )
        equal(block(x), expected)
    assert failed.call_count == 1


@pytest.mark.parametrize(
    "fb", ["none", "admission_gate_up", "admission_down", "gate_up", "down"]
)
def test_grouped_gemm_wiring(monkeypatch, fb):
    m = 64
    with mx.stream(mx.cpu):
        x = mx.zeros((1, 16, 64), mx.bfloat16)
        indices = mx.zeros((1, 16, 4), mx.int32)
        xs, gu, act = (mx.zeros((m, 1, n)) for n in (64, 128, 64))
    gate, down = Mock(num_experts=8, return_value=gu), Mock(return_value=xs)
    experts = SimpleNamespace(
        gate_up_proj=gate, down_proj=down, act_fn=Mock(return_value=act)
    )
    sidx, inv, tok, offsets, tiles, weights = (object() for _ in range(6))
    old = fb.startswith("admission")
    perm = Mock(return_value=(xs if old else None, sidx, inv, tok, offsets))
    gather, build, combine = Mock(return_value=xs), Mock(return_value=tiles), Mock()
    if fb == "admission_gate_up":
        monkeypatch.setenv(grouped.ENV_VAR, "0")
        decline = Mock(wraps=grouped.decline_reason)
    else:
        decline = Mock(side_effect=[None, "declined" if old else None])
    gemm = Mock(
        side_effect=[None if fb == "gate_up" else gu, None if fb == "down" else xs]
    )
    for module, name, mock in (
        (pf, "counting_sort_permute_with_offsets", perm),
        (pf, "_gather_x", gather),
        (pf, "fused_combine_fp32", combine),
        (grouped, "decline_reason", decline),
        (grouped, "build_tiles", build),
        (grouped, "moe_grouped_gemm", gemm),
    ):
        monkeypatch.setattr(module, name, mock)
    block = SimpleNamespace(experts=experts)
    with mx.stream(mx.cpu):
        actual = pf.inkling2_fused_moe_prefill(block, x, indices, weights)
    assert actual is combine.return_value
    assert perm.call_args.args[0] is x
    assert perm.call_args.kwargs == {"gather_x": old}
    assert decline.call_args_list == [call(gate, x.dtype, 8, m)] + (
        [] if fb == "admission_gate_up" else [call(down, x.dtype, 8, m)]
    )
    if old:
        build.assert_not_called()
        gemm.assert_not_called()
    else:
        build.assert_called_once_with(offsets, m)
        assert gemm.call_args_list == [
            call(x, gate, offsets, m, tok_idx=tok, tiles=tiles),
            call(act, down, offsets, m, tok_idx=None, tiles=tiles),
        ]
    assert gather.call_count == int(fb == "gate_up")
    if fb == "gate_up":
        gather.assert_called_once_with(x, tok)
    for proj, a, fallback in ((gate, xs, "gate_up"), (down, act, "down")):
        assert proj.call_count == int(old or fb == fallback)
        if proj.called:
            assert proj.call_args.args[0] is a
            assert proj.call_args.args[1] is sidx
            assert proj.call_args.kwargs == {"sorted_indices": True}
    assert combine.call_args.args[1:] == (inv, weights)
