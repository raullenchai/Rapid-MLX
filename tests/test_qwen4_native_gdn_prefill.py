"""Native prefill numerics, cache handoff, and routing contracts."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from packaging.version import Version

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
pytestmark = pytest.mark.requires_mlx

from mlx_lm.models import gated_delta as gd

from rapid_mlx import _mlx_compat
from rapid_mlx.gdn_prefill import gated_delta_blocked_seq
from rapid_mlx.models import qwen4_exp as model

ENV = "RAPID_MLX_QWEN4_NATIVE_GDN_PREFILL"
requires_native_gdn = pytest.mark.skipif(
    not _mlx_compat.native_gated_delta_version_supported()
    or not mx.metal.is_available()
    or not hasattr(mx.fast, "gated_delta_update"),
    reason="Native GDN parity requires MLX >= 0.32.5 and the gated-delta Metal kernel",
)


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    mx.random.seed(73)


def inputs(length, shifts=(0, 0), heads=(16, 48)):
    hk, hv = heads
    a_shift, b_shift = shifts
    q, k, v = [
        (mx.random.normal((1, length, h, 128)) * 0.08).astype(mx.bfloat16)
        for h in (hk, hk, hv)
    ]
    a = (mx.random.normal((1, length, hv)) + a_shift).astype(mx.bfloat16)
    b = (mx.random.normal((1, length, hv)) + b_shift).astype(mx.bfloat16)
    return [q, k, v, a, b, mx.zeros((hv,)), mx.zeros((hv,)), None]


def reference(args, kernel=None):
    q, k, v, a, b, al, dt, state = args
    state = mx.zeros((1, v.shape[2], 128, 128)) if state is None else state
    fn = gd.gated_delta_kernel
    kernel = kernel or getattr(fn, "_stock", fn)
    return kernel(q, k, v, model.compute_g(al, a, dt), mx.sigmoid(b), state)


def close(actual, expected):
    assert actual is not None
    for x, y, rel, absolute in zip(actual, expected, (2e-2, 2e-3), (2e-3, 2e-5)):
        x, y = x.astype(mx.float32), y.astype(mx.float32)
        assert bool(mx.all(mx.isfinite(x)) & mx.all(mx.isfinite(y)))
        error = mx.abs(x - y)
        assert float(mx.max(error)) < absolute
        assert float(mx.max(error / (mx.abs(y) + 1e-3))) < rel
    x, y = [z[0].astype(mx.float32).flatten(start_axis=2) for z in (actual, expected)]
    projection = mx.random.normal((x.shape[-1], 32)) / x.shape[-1] ** 0.5
    p, q = [mx.softmax(z @ projection, axis=-1) for z in (y, x)]
    assert float(mx.max(mx.sum(p * (mx.log(p) - mx.log(q)), axis=-1))) <= 1e-4


def layer():
    args = SimpleNamespace(
        hidden_size=32,
        linear_num_value_heads=48,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        output_gate_type="sigmoid",
        hidden_act="silu",
    )
    net = model.GatedDeltaNet(args)
    net.set_dtype(mx.bfloat16)
    net.eval()
    net.set_fused_gdn_decode_mode("stock")
    return net


@requires_native_gdn
@pytest.mark.parametrize("length", [9, 16, 17, 64])
@pytest.mark.parametrize("shifts", [(-9, -9), (-9, 9), (0, 0), (9, -9), (9, 9)])
@pytest.mark.parametrize("heads", sorted(model._NATIVE_GDN_PREFILL_HEADS))
def test_direct_parity(length, shifts, heads):
    args = inputs(length, shifts, heads)
    actual = model._native_gdn_prefill(*args)
    close(actual, reference(args))
    if length >= 64:
        close(actual, reference(args, gated_delta_blocked_seq))


@requires_native_gdn
@pytest.mark.parametrize("length", [100, 128])
def test_chaining_and_decode_handoff(length, monkeypatch):
    args = inputs(length)
    first = [x[:, :64] for x in args[:5]] + args[5:]
    y1, state = model._native_gdn_prefill(*first)
    second = [x[:, 64:] for x in args[:5]] + args[5:7] + [state]
    y2, state = model._native_gdn_prefill(*second)
    chained = (mx.concatenate([y1, y2], axis=1), state)
    close(chained, model._native_gdn_prefill(*args))
    close(chained, reference(args))
    net = layer()
    x = (mx.random.normal((1, length + 1, 32)) * 0.1).astype(mx.bfloat16)
    caches = [model.Qwen4ExpStateCache(2) for _ in range(2)]
    with patch.object(
        mx.fast, "gated_delta_update", wraps=mx.fast.gated_delta_update
    ) as spy:
        for start, end in ((0, 64), (64, length), (length, length + 1)):
            monkeypatch.setenv(ENV, "1")
            actual = net(x[:, start:end], cache=caches[0])
            monkeypatch.setenv(ENV, "0")
            expected = net(x[:, start:end], cache=caches[1])
            close((actual, caches[0][1]), (expected, caches[1][1]))
        assert spy.call_count == 2  # Enabled prefill chunks only; decode stays packed.


@pytest.mark.parametrize(
    ("version", "eligible"), [("0.32.4", False), ("0.32.5", True), ("0.33.0", True)]
)
def test_native_prefill_mlx_version(version, eligible, monkeypatch):
    monkeypatch.setattr(_mlx_compat, "mlx_version", lambda: Version(version))
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    result = (object(), object())
    native = Mock(return_value=result)
    monkeypatch.setattr(mx.fast, "gated_delta_update", native, raising=False)

    args = inputs(9)
    actual = model._native_gdn_prefill(*args)
    if eligible:
        assert actual == result
        native.assert_called_once()
    else:
        assert actual is None
        native.assert_not_called()


@pytest.mark.parametrize(
    "case",
    ["old_mlx", "off", "missing", "one", "eight", "mask", "rollback", "training"],
)
def test_routing_fallback(case, monkeypatch):
    net = layer()
    version = Version("0.32.4" if case == "old_mlx" else "0.32.5")
    monkeypatch.setattr(_mlx_compat, "mlx_version", lambda: version)
    native = Mock(side_effect=AssertionError("native route must be bypassed"))
    monkeypatch.setattr(mx.fast, "gated_delta_update", native, raising=False)
    if case == "off":
        monkeypatch.setenv(ENV, "0")
    if case == "missing":
        monkeypatch.delattr(mx.fast, "gated_delta_update", raising=False)
    if case == "training":
        net.train()
    length = {"one": 1, "eight": 8}.get(case, 9)
    mask = mx.ones((1, length), mx.bool_) if case == "mask" else None
    x = mx.zeros((1, length, 32), mx.bfloat16)
    with patch.object(
        model, "gated_delta_update", wraps=model.gated_delta_update
    ) as stock:
        mx.eval(net(x, mask, record_rollback=case == "rollback"))
        stock.assert_called_once()
    native.assert_not_called()


@pytest.mark.parametrize(
    "case",
    [
        "key_dim",
        "value_dim",
        "heads",
        "state",
        "state_shape",
        "shape",
        "dtype",
        "decay",
    ],
)
def test_helper_ineligible(case, monkeypatch):
    monkeypatch.setattr(_mlx_compat, "mlx_version", lambda: Version("0.32.5"))
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    args = inputs(9, heads=(8, 8) if case == "heads" else (16, 48))
    if case == "key_dim":
        args[0], args[1] = args[0][..., :64], args[1][..., :64]
    if case == "value_dim":
        args[2] = args[2][..., :64]
    if case == "state":
        args[-1] = mx.zeros((1, 48, 128, 128), mx.bfloat16)
    if case == "state_shape":
        args[-1] = mx.zeros((1, 16, 128, 128), mx.float32)
    if case == "shape":
        args[0] = args[0][:, :8]
    if case == "dtype":
        args[0] = args[0].astype(mx.float32)
    if case == "decay":
        monkeypatch.setattr(
            model, "compute_g", lambda *a: mx.zeros((1, 9, 48), mx.bfloat16)
        )
    native = Mock(side_effect=AssertionError("ineligible native call"))
    monkeypatch.setattr(mx.fast, "gated_delta_update", native, raising=False)
    assert model._native_gdn_prefill(*args) is None
    native.assert_not_called()
