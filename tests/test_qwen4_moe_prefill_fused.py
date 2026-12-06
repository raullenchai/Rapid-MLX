# SPDX-License-Identifier: Apache-2.0
"""Exact permutation/epilogue and routed prefill admission contracts."""

from collections import Counter
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
import mlx.nn as nn

from rapid_mlx import moe_fusion
from rapid_mlx import qwen4_fastpath_stats as stats
from rapid_mlx.kernels import qwen4_moe_prefill as pf
from rapid_mlx.models.qwen4_exp import SparseMoeBlock

pytestmark = [
    pytest.mark.requires_mlx,
    pytest.mark.skipif(not mx.metal.is_available(), reason="Metal required"),
]
ENV = "RAPID_MLX_QWEN4_MOE_PREFILL_FUSED"


def equal(a, b):
    assert mx.array_equal(a, b).item()


@pytest.mark.parametrize("length,e,k", [(13, 1, 8), (63, 37, 16), (137, 256, 8)])
@pytest.mark.parametrize("dtype", [mx.int32, mx.uint32])
@pytest.mark.parametrize("hotspot", [False, True])
@pytest.mark.parametrize("xdtype", [mx.bfloat16, mx.float16])
def test_permute(length, e, k, dtype, hotspot, xdtype):
    x = mx.random.normal((2, length, 64)).astype(xdtype)
    idx = mx.random.randint(0, max(1, e - 3), (2, length, k)).astype(dtype)
    idx[..., 1] = idx[..., 0]  # Duplicate experts within tokens; leave empty experts.
    if hotspot:
        idx = mx.full(idx.shape, e - 1, dtype)
    xs, ids, inv = pf.counting_sort_permute(x, idx, e)
    assert xs.shape == (idx.size, 1, 64)
    equal(ids, mx.sort(idx.flatten()))
    equal(mx.sort(inv), mx.arange(idx.size, dtype=mx.uint32))
    equal(ids[inv], idx.flatten())
    equal(xs[inv, 0], mx.repeat(x.reshape(-1, 64), k, axis=0))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("h", [64, 256, 2048])
@pytest.mark.parametrize("zero_shared", [False, True])
def test_combine(dtype, h, zero_shared):
    x = mx.random.normal((2, 63, h)).astype(dtype)
    idx = mx.zeros((2, 63, 8), mx.uint32)  # All routes duplicate the same expert.
    _, _, inv = pf.counting_sort_permute(x, idx, 256)
    y = mx.random.normal((idx.size, 1, h)).astype(dtype)
    scores = mx.random.uniform(shape=idx.shape).astype(dtype)
    scores[:, ::3] = 0
    shared = mx.zeros_like(x) if zero_shared else x
    glog = mx.random.normal((2, 63, 1)).astype(dtype) * 5
    glog[0, :3, 0] = mx.array([-20, 0, 20], dtype)
    routed = (y[inv].reshape(2, 63, 8, h) * scores[..., None]).sum(axis=-2)
    equal(
        pf.fused_combine(y, inv, scores, shared, glog),
        routed + mx.sigmoid(glog) * shared,
    )


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_block(monkeypatch, fused, dtype):
    block = SparseMoeBlock(
        SimpleNamespace(
            hidden_size=64,
            num_experts=8,
            num_experts_per_tok=4,
            norm_topk_prob=True,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
    )
    block.set_dtype(dtype)
    block.eval()
    nn.quantize(block, group_size=64, bits=4)
    if fused:
        assert moe_fusion.fuse_gate_up(block) == 1
    counts = Counter()
    token = stats._active.set(counts)
    try:
        for length in (1, 63):
            x = (mx.random.normal((2, length, 64)) * 0.1).astype(dtype)
            monkeypatch.setenv(ENV, "0")
            expected = block(x)
            mx.eval(expected)
            monkeypatch.setenv(ENV, "1")
            actual = block(x)
            assert mx.allclose(actual, expected, atol=0.001, rtol=0.01).item()
            if length == 1:
                equal(actual, expected)
        assert counts["moe_prefill.hit"] == 1
        assert counts["moe_prefill.fallback.disabled"] == 2
        assert counts["moe_prefill.fallback.decode_or_rank"] == 1
    finally:
        stats._active.reset(token)


@pytest.mark.parametrize(
    "reason,cases",
    [
        (None, "ok"),
        ("disabled", "disabled"),
        ("target_verify", "verify"),
        ("training_or_sharded", "training sharded"),
        ("no_metal", "metal cpu"),
        ("decode_or_rank", "rank decode"),
        ("dtype", "x_dtype scores_dtype idx_dtype"),
        ("shape", "idx_rank idx_shape scores_shape"),
        ("dims", "small e0 e257 k0 k17 width"),
    ],
)
def test_decline_group(monkeypatch, reason, cases):
    for case in cases.split():
        with monkeypatch.context() as patch:
            check_decline(patch, case, reason)


def check_decline(monkeypatch, case, reason):
    monkeypatch.setenv(ENV, "0" if case == "disabled" else "1")
    block = SimpleNamespace(
        training=case == "training",
        sharding_group=object() if case == "sharded" else None,
        num_experts={"e0": 0, "e257": 257}.get(case, 256),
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
        "idx_rank": (16, 8),
        "idx_shape": (2, 16, 8),
        "k0": (1, 16, 0),
        "k17": (1, 16, 17),
    }.get(case, (*shape[:-1], 8))
    idx = mx.zeros(ishape, mx.int64 if case == "idx_dtype" else mx.int32)
    scores = mx.zeros(
        (1, 16, 1) if case == "scores_shape" else ishape,
        mx.float32 if case == "scores_dtype" else mx.bfloat16,
    )
    assert (
        pf.moe_prefill_decline_reason(
            block, x, idx, scores, target_verify=case == "verify"
        )
        == reason
    )
