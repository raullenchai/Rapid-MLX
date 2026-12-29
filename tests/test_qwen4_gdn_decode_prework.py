# SPDX-License-Identifier: Apache-2.0
"""Exact single-token enrollment, arithmetic, and fallback contracts."""

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("mlx.core")
import mlx.core as mx
import mlx.nn as nn

from rapid_mlx import gdn_in_proj_fusion as projection
from rapid_mlx import qwen35_fused_gdn_decode as decode
from rapid_mlx.kernels import one_row_qmv as qmv_module
from rapid_mlx.kernels import qwen4_fused_gdn_decode as kernel
from rapid_mlx.models import qwen4_exp as model

pytestmark = pytest.mark.requires_mlx


def make_layer(hidden=512, hk=2, hv=4):
    args = SimpleNamespace(
        hidden_size=hidden,
        linear_num_key_heads=hk,
        linear_num_value_heads=hv,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        output_gate_type="sigmoid",
        hidden_act="silu",
    )
    mx.random.seed(401)
    layer = model.GatedDeltaNet(args)
    layer.set_dtype(mx.bfloat16)
    nn.quantize(layer, group_size=64, bits=4)
    layer.eval()
    layer.set_fused_gdn_decode_mode("stock")
    mx.eval(layer.parameters())
    return layer


def make_cache(layer, batch=1):
    cache = model.Qwen4ExpStateCache(2)
    cache[0] = mx.zeros((batch, 3, layer.conv_dim), mx.bfloat16)
    cache[1] = mx.zeros((batch, layer.num_v_heads, 128, 128), mx.float32)
    return cache


def equal(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    view = mx.uint32 if a.dtype == mx.float32 else mx.uint16
    assert bool(mx.array_equal(a.view(view), b.view(view)).item())


def enroll(layer):
    assert projection.fuse_gdn_in_proj(layer) == 1
    assert decode.install_qwen35_fused_gdn_decode(layer) == 1
    plan = layer._rapid_qwen4_decode_plan
    assert plan is not None and plan[2] is not None and plan[3] is not None


def test_real_load_path_eight_carried_steps(monkeypatch):
    monkeypatch.delenv("RAPID_MLX_QWEN4_FUSED_GDN_DECODE", raising=False)
    stock = make_layer()
    fused = copy.deepcopy(stock)
    enroll(fused)
    caches = [make_cache(layer) for layer in (stock, fused)]
    for step in range(8):
        x = mx.random.normal((1, 1, 512), key=mx.random.key(step)).astype(mx.bfloat16)
        equal(stock(x, cache=caches[0]), fused(x, cache=caches[1]))
        for slot in (0, 1):
            equal(caches[0][slot], caches[1][slot])
    assert fused.fused_gdn_decode_calls == 8


@pytest.mark.parametrize("batch", [2, 3, 8])
@pytest.mark.parametrize("fuse_input", [True, False])
def test_batch_matches_stock_and_each_row_alone(monkeypatch, batch, fuse_input):
    """Every session of a batch keeps its own state, bit for bit."""
    monkeypatch.delenv("RAPID_MLX_QWEN4_FUSED_GDN_DECODE", raising=False)
    stock = make_layer()
    fused = copy.deepcopy(stock)
    if fuse_input:
        assert projection.fuse_gdn_in_proj(fused) == 1
    assert decode.install_qwen4_fused_gdn_decode(fused) == 1
    together = [make_cache(layer, batch) for layer in (stock, fused)]
    alone = [make_cache(stock) for _ in range(batch)]
    for step in range(4):
        x = mx.random.normal((batch, 1, 512), key=mx.random.key(step))
        x = x.astype(mx.bfloat16)
        actual = fused(x, cache=together[1])
        equal(stock(x, cache=together[0]), actual)
        for slot in (0, 1):
            equal(together[0][slot], together[1][slot])
        if batch == 8:  # MLX itself projects eight rows with another kernel.
            continue
        rows = [stock(x[i : i + 1], cache=alone[i]) for i in range(batch)]
        equal(mx.concatenate(rows), actual)
        for slot in (0, 1):
            equal(mx.concatenate([c[slot] for c in alone]), together[1][slot])
    assert fused.fused_gdn_decode_calls == 4


@pytest.mark.parametrize("fuse_input", [True, False])
def test_fused_decode_without_input_qmv(monkeypatch, fuse_input):
    monkeypatch.delenv("RAPID_MLX_QWEN4_FUSED_GDN_DECODE", raising=False)
    monkeypatch.delenv("RAPID_MLX_GDN_IN_PROJ_FUSION", raising=False)
    stock = make_layer()
    fused = copy.deepcopy(stock)
    if fuse_input:
        assert projection.fuse_gdn_in_proj(fused) == 1
    assert decode.install_qwen4_fused_gdn_decode(fused) == 1
    ty, precise, _, out_qmv = fused._rapid_qwen4_decode_plan
    fused._rapid_qwen4_decode_plan = (ty, precise, None, out_qmv)
    assert hasattr(fused, "in_proj_fused") == fuse_input
    caches = [make_cache(layer) for layer in (stock, fused)]
    x = mx.random.normal((1, 1, 512), key=mx.random.key(55)).astype(mx.bfloat16)
    equal(stock(x, cache=caches[0]), fused(x, cache=caches[1]))
    for slot in (0, 1):
        equal(caches[0][slot], caches[1][slot])
    assert fused.fused_gdn_decode_calls == 1


@pytest.mark.parametrize(
    "case", ["prefill", "mask", "rollback", "lengths", "padding", "stock"]
)
def test_runtime_bypasses_are_exact(case):
    stock = make_layer()
    fused = copy.deepcopy(stock)
    enroll(fused)
    batch, length = 1, (4 if case in ("prefill", "rollback") else 1)
    caches = [make_cache(layer, batch) for layer in (stock, fused)]
    if case == "stock":
        assert model.set_qwen4_fused_gdn_mode(fused, "stock") == 1
    for cache in caches:
        if case == "lengths":
            cache.lengths = mx.array([1])
        if case == "padding":
            cache.left_padding = mx.array([0])
    x = mx.random.normal((batch, length, 512), key=mx.random.key(55)).astype(
        mx.bfloat16
    )
    mask = mx.ones((batch, length), mx.bool_) if case == "mask" else None
    kwargs = {"mask": mask, "record_rollback": case == "rollback"}
    equal(stock(x, cache=caches[0], **kwargs), fused(x, cache=caches[1], **kwargs))
    for slot in (0, 1):
        equal(caches[0][slot], caches[1][slot])
    assert fused.fused_gdn_decode_calls == 0


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("rps", [1, 2, 4])
def test_one_row_qmv_exact(bits, dtype, group_size, rps):
    linear = nn.Linear(1024, 32, bias=False)
    linear.set_dtype(dtype)
    linear = nn.QuantizedLinear.from_linear(linear, group_size=group_size, bits=bits)
    qmv = qmv_module.one_row_qmv(linear, dtype, rps)
    assert qmv is not None and qmv.matches(linear)
    assert qmv_module.probe_one_row_qmv(qmv, linear, dtype)
    for step in range(3):
        x = mx.random.normal((1, 1, 1024), key=mx.random.key(step)).astype(dtype)
        equal(qmv(x), linear(x))
    linear.weight = mx.array(linear.weight)
    assert not qmv.matches(linear)


def test_qmv_probe_fails_closed():
    layer = make_layer().out_proj
    assert not qmv_module.probe_one_row_qmv(lambda x: layer(x) + 1, layer, mx.bfloat16)

    def fail(x):
        raise RuntimeError("compile failed")

    assert not qmv_module.probe_one_row_qmv(fail, layer, mx.bfloat16)


@pytest.mark.parametrize(
    "shape, dtype",
    [((1, 1, 512), mx.float16), ((1, 1, 511), mx.bfloat16), ((1, 2, 512), mx.bfloat16)],
)
def test_qmv_rejects_unqualified_row(shape, dtype):
    qmv = qmv_module.one_row_qmv(make_layer().out_proj, mx.bfloat16, 1)
    assert qmv is not None
    with pytest.raises(ValueError, match="exactly one qualified row"):
        qmv(mx.zeros(shape, dtype))


def test_qmv_construction_exception_returns_none(monkeypatch):
    def fail(*args):
        raise RuntimeError("compile failed")

    monkeypatch.setattr(qmv_module, "_kernel", fail)
    assert qmv_module.one_row_qmv(make_layer().out_proj, mx.bfloat16, 1) is None


@pytest.mark.parametrize("change", ["bias", "dtype", "scales", "shape", "mode"])
def test_qmv_rejects_invalid_affine_layout(change):
    linear = make_layer().out_proj
    if change == "bias":
        linear.bias = mx.zeros((512,), mx.bfloat16)
    elif change == "dtype":
        linear.weight = linear.weight.astype(mx.int32)
    elif change == "scales":
        linear.scales = linear.scales.astype(mx.float32)
    elif change == "shape":
        linear.biases = linear.biases[:, :-1]
    else:
        linear.mode = "mxfp4"
    assert qmv_module.one_row_qmv(linear, mx.bfloat16, 1) is None


@pytest.mark.parametrize(
    "args",
    [(64, 32, 4, 64, 1), (512, 3, 4, 64, 2), (513, 32, 4, 64, 1), (512, 32, 7, 64, 1)],
)
def test_qmv_layout_declines(args):
    assert not qmv_module.qmv_fast_layout(*args)


@pytest.mark.parametrize("slot", [0, 1, 2, "exception", "packed"])
def test_install_rejects_corrupted_step(monkeypatch, slot):
    layer = make_layer()
    monkeypatch.setattr(decode, "_QWEN4_PROBES", {})
    real = decode.fused_gdn_decode

    def corrupt(*args, **kwargs):
        if slot == "exception":
            raise RuntimeError("dispatch failed")
        if slot == "packed":
            result = list(real(*args, **kwargs))
            if args[1] is None:  # Only the packed-input variant diverges.
                result[0] = result[0] + 1
            return tuple(result)
        result = list(real(*args, **kwargs))
        result[slot] = result[slot] + 1
        return tuple(result)

    monkeypatch.setattr(decode, "fused_gdn_decode", corrupt)
    assert decode.install_qwen4_fused_gdn_decode(layer) == 0
    assert layer._rapid_qwen4_decode_plan is None
    assert layer.fused_gdn_decode_mode == "stock"


def test_installer_opt_out_and_probe_exception(monkeypatch):
    layer = make_layer()
    with patch.object(
        decode, "probe_qwen4_gdn_decode_geometry", side_effect=RuntimeError
    ):
        assert decode.install_qwen4_fused_gdn_decode(layer) == 0
    monkeypatch.setenv("RAPID_MLX_QWEN4_FUSED_GDN_DECODE", "0")
    with patch.object(decode, "probe_qwen4_gdn_decode_geometry") as probe:
        assert decode.install_qwen4_fused_gdn_decode(layer) == 0
        probe.assert_not_called()


def test_installer_skips_structurally_invalid_layer(monkeypatch):
    monkeypatch.delenv("RAPID_MLX_QWEN4_FUSED_GDN_DECODE", raising=False)
    layer = make_layer()
    layer.norm.activation = "silu"
    with patch.object(decode, "probe_qwen4_gdn_decode_geometry") as probe:
        assert decode.install_qwen4_fused_gdn_decode(layer) == 0
        probe.assert_not_called()
    assert layer._rapid_qwen4_decode_plan is None
    assert layer.fused_gdn_decode_mode == "stock"


def test_installer_drops_input_qmv_for_unqualified_dtype(monkeypatch):
    monkeypatch.delenv("RAPID_MLX_QWEN4_FUSED_GDN_DECODE", raising=False)
    monkeypatch.delenv("RAPID_MLX_GDN_IN_PROJ_FUSION", raising=False)
    layer = make_layer()
    assert projection.fuse_gdn_in_proj(layer) == 1
    layer._rapid_gdn_dtypes = frozenset({mx.float16})
    assert decode.install_qwen4_fused_gdn_decode(layer) == 1
    assert layer._rapid_qwen4_decode_plan[2] is None
    assert layer._rapid_qwen4_decode_plan[3] is not None


def test_conv_silu_qualification_exception_returns_none(monkeypatch):
    def fail(*, precise):
        raise RuntimeError("compile failed")

    kernel.qualify_conv_silu_precise.cache_clear()
    try:
        monkeypatch.setattr(kernel, "_conv_silu_matches_stock", fail)
        assert kernel.qualify_conv_silu_precise() is None
    finally:
        kernel.qualify_conv_silu_precise.cache_clear()


def test_geometry_failure_is_cached(monkeypatch):
    monkeypatch.setattr(decode, "_QWEN4_PROBES", {})
    with patch.object(
        kernel, "qualify_conv_silu_precise", side_effect=RuntimeError
    ) as qualify:
        for _ in range(2):
            assert decode.probe_qwen4_gdn_decode_geometry(2, 4, 128, 128, 4) is None
        qualify.assert_called_once()


def test_qmv_probe_decline_keeps_fused_step(monkeypatch):
    layer = make_layer()
    assert projection.fuse_gdn_in_proj(layer) == 1
    monkeypatch.setattr(qmv_module, "probe_one_row_qmv", lambda *args: False)
    assert decode.install_qwen4_fused_gdn_decode(layer) == 1
    assert layer._rapid_qwen4_decode_plan[2:] == (None, None)


def test_projection_single_row_fallback(monkeypatch):
    layer = make_layer()
    calls = []
    real = projection._probe_projection_parity

    def probe(gdn, *, max_rows=8):
        calls.append(max_rows)
        return frozenset() if max_rows > 1 else real(gdn, max_rows=1)

    monkeypatch.setattr(projection, "resolved_max_rows", lambda: 8)
    monkeypatch.setattr(projection, "_probe_projection_parity", probe)
    assert projection.fuse_gdn_in_proj(layer) == 1
    assert calls == [8, 1]
    assert layer._rapid_gdn_max_rows == 1
    assert all(
        hasattr(layer, n)
        for n in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
    )


def test_dispatch_exception_preserves_cache():
    layer = make_layer()
    enroll(layer)
    cache = make_cache(layer)
    before = list(cache.cache)
    x = mx.zeros((1, 1, 512), mx.bfloat16)
    with patch.object(model, "fused_gdn_decode", side_effect=RuntimeError):
        assert (
            layer._try_installed_fused_decode(x, None, cache, record_rollback=False)
            is None
        )
    assert all(a is b for a, b in zip(before, cache.cache))
    assert layer.fused_gdn_decode_calls == 0


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_packed_decode_matches_split_and_stock():
    layer = make_layer()
    plan = decode.probe_qwen4_gdn_decode_geometry(2, 4, 128, 128, 4)
    assert plan is not None and plan[0] == 16
    ty, precise = plan
    caches = [make_cache(layer) for _ in range(3)]
    for step in range(4):
        parts = [
            mx.random.normal((1, 1, n), key=mx.random.key(700 + step * 4 + i)).astype(
                mx.bfloat16
            )
            for i, n in enumerate(
                (layer.conv_dim, layer.num_v_heads * layer.head_v_dim, 4, 4)
            )
        ]
        expected, caches[0][0], caches[0][1] = decode._qwen4_stock_step(
            layer, *parts, caches[0][0], caches[0][1]
        )
        for cache, inputs in zip(
            caches[1:], (parts, (mx.concatenate(parts, axis=-1), None, None, None))
        ):
            actual, cache[0], cache[1] = kernel.fused_gdn_decode(
                *inputs,
                cache[0],
                layer.conv1d.weight,
                layer.A_log,
                layer.dt_bias,
                cache[1],
                layer.norm.weight,
                layer.norm.eps,
                threadgroup_y=ty,
                num_key_heads=2,
                num_value_heads=4,
                conv_precise=precise,
            )
            equal(actual, expected)
            for slot in (0, 1):
                equal(cache[slot], caches[0][slot])


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_cached_launch_exception_preserves_cache():
    layer = make_layer()
    enroll(layer)
    layer.set_fused_gdn_decode_mode("fused")
    cache = make_cache(layer)
    x = mx.random.normal((1, 1, 512), key=mx.random.key(5)).astype(mx.bfloat16)
    out = layer._try_installed_fused_decode(x, None, cache, record_rollback=False)
    assert out is not None and layer._rapid_qwen4_decode_fast is not None
    mx.eval(out, cache[0], cache[1])
    fast = list(layer._rapid_qwen4_decode_fast)

    def boom(**kwargs):
        raise RuntimeError("launch failed")

    fast[10] = boom
    layer._rapid_qwen4_decode_fast = tuple(fast)
    before, calls = list(cache.cache), layer.fused_gdn_decode_calls
    assert (
        layer._try_installed_fused_decode(x, None, cache, record_rollback=False) is None
    )
    assert all(a is b for a, b in zip(before, cache.cache))
    assert layer.fused_gdn_decode_calls == calls


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"key_head_dim": 64}, "key_head_dim"),
        ({"beta": "set"}, "packed GDN"),
    ],
)
def test_kernel_rejects_invalid_arguments(kwargs, message):
    layer = make_layer()
    cache = make_cache(layer)
    packed = mx.zeros((1, 1, layer.conv_dim + layer.num_v_heads * 128 + 8), mx.bfloat16)
    beta = mx.zeros((1, 1, 4), mx.bfloat16) if kwargs.pop("beta", None) else None
    with pytest.raises(ValueError, match=message):
        kernel.fused_gdn_decode(
            packed,
            None,
            beta,
            None,
            cache[0],
            layer.conv1d.weight,
            layer.A_log,
            layer.dt_bias,
            cache[1],
            layer.norm.weight,
            layer.norm.eps,
            threadgroup_y=16,
            num_key_heads=2,
            num_value_heads=4,
            **kwargs,
        )


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_cached_launch_tracks_norm_eps():
    layer = make_layer()
    enroll(layer)
    fused_cache, stock_cache = make_cache(layer), make_cache(layer)
    for step in range(3):
        if step == 2:
            layer.norm.eps = 1e-2
        x = mx.random.normal((1, 1, 512), key=mx.random.key(40 + step))
        x = x.astype(mx.bfloat16)
        layer.set_fused_gdn_decode_mode("stock")
        expected = layer(x, cache=stock_cache)
        layer.set_fused_gdn_decode_mode("fused")
        equal(layer(x, cache=fused_cache), expected)
    assert layer.fused_gdn_decode_calls == 3
