# SPDX-License-Identifier: Apache-2.0
"""Admission, fail-closed dispatch, and M5 Metal accuracy for Inkling-2."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tests.test_inkling2_model import glue_loader as glue_loader


@pytest.fixture
def mocked(glue_loader, monkeypatch):
    g, mx = glue_loader, glue_loader.mx
    generation = Mock(return_value=17)
    g.module(
        "rapid_mlx.kernels.moe_grouped_gemm", MPP_HEADER="", _gpu_generation=generation
    )
    g.module(
        "rapid_mlx.models.inkling2.compat", scalar=np.float32, row_threads=lambda _: 32
    )
    # Emulate the Metal result while exercising the real launch and probe code.
    good = np.broadcast_to(
        np.array([0.5, 2 / 3], np.float16)[None, :, None, None], (1, 2, 3, 128)
    )
    launch = Mock(return_value=[good])
    mx.fast = SimpleNamespace(metal_kernel=Mock(return_value=launch))
    mx.bfloat16, mx.int32 = np.float16, np.int32
    mx.zeros, mx.ones_like, mx.all = np.zeros, np.ones_like, np.all
    kernels, nax = g.load("kernels"), g.load("relative_attention_nax")
    monkeypatch.delenv(nax._ENV, raising=False)
    return mx, kernels, nax, generation, launch


def inputs(mx):
    q = mx.zeros((1, 3, 2, 128), dtype=mx.bfloat16)
    k = mx.zeros((1, 1, 3, 128), dtype=mx.bfloat16)
    rel = mx.zeros((1, 2, 3, 9), dtype=mx.bfloat16)
    sinks = mx.zeros((1, 2, 3), dtype=mx.bfloat16)
    return [q, k, k, rel, sinks], dict(
        scale=128**-0.5, window=0, key_start=mx.array([0], dtype=mx.int32)
    )


@pytest.mark.parametrize(
    ("field", "shape"),
    [
        ("q", (3, 2, 128)),
        ("q", (1, 3, 1, 128)),
        ("q", (0, 3, 2, 128)),
        ("q", (1, 3, 2, 64)),
        ("k", (1, 1, 1, 128)),
        ("k", (1, 2, 3, 128)),
        ("v", (1, 1, 2, 128)),
        ("rel", (1, 2, 2, 9)),
        ("rel", (1, 2, 3, 0)),
        ("sinks", (1, 2, 2)),
        ("sinks", None),
        ("key_start", ()),
    ],
)
def test_decline_shape(field, shape, mocked):
    mx, _, nax, _, launch = mocked
    args, kw = inputs(mx)
    named = dict(zip(("q", "k", "v", "rel", "sinks"), args)) | kw
    named[field] = None if shape is None else mx.zeros(shape, dtype=named[field].dtype)
    assert nax.try_relative_attention(**named) is None
    launch.assert_not_called()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("q", np.float32),
        ("rel", np.float32),
        ("sinks", np.int32),
        ("key_start", np.float32),
        ("window", -1),
    ],
)
def test_decline_input(field, value, mocked):
    mx, _, nax, _, launch = mocked
    args, kw = inputs(mx)
    named = dict(zip(("q", "k", "v", "rel", "sinks"), args)) | kw
    named[field] = value if field == "window" else named[field].astype(value)
    assert nax.try_relative_attention(**named) is None
    launch.assert_not_called()


@pytest.mark.parametrize(("override", "gpu"), [("0", 17), (None, None), (None, 16)])
def test_decline_env_or_device(override, gpu, mocked, monkeypatch):
    mx, _, nax, generation, launch = mocked
    if override is not None:
        monkeypatch.setenv(nax._ENV, override)
    generation.return_value = gpu
    args, kw = inputs(mx)
    assert nax.try_relative_attention(*args, **kw) is None
    launch.assert_not_called()


@pytest.mark.parametrize(("override", "gpu"), [(None, 17), (None, 18), ("1", 17)])
def test_admit_supported_device(override, gpu, mocked, monkeypatch):
    mx, _, nax, generation, launch = mocked
    if override is not None:
        monkeypatch.setenv(nax._ENV, override)
    generation.return_value = gpu
    args, kw = inputs(mx)
    assert nax.try_relative_attention(*args, **kw) is launch.return_value[0]
    assert launch.call_count == 2


@pytest.mark.parametrize("failure", ["none", "probe", "wrong_probe", "launch"])
def test_probe_once_and_stock_fallback(failure, mocked, monkeypatch):
    mx, kernels, _, generation, launch = mocked
    generation.return_value = 18
    good = launch.return_value
    launch.side_effect = {
        "none": None,
        "probe": [RuntimeError("compile error")],
        "wrong_probe": [[mx.array(0)]],
        "launch": [good, RuntimeError("launch error")],
    }[failure]
    stock = Mock(return_value=[object()])
    monkeypatch.setattr(kernels, "_relative_attention_kernel", stock)
    args, kw = inputs(mx)
    results = [kernels.relative_attention(*args, **kw) for _ in range(4)]
    if failure == "none":
        assert all(result is good[0] for result in results)
        assert launch.call_count == 5
        stock.assert_not_called()
    else:
        assert all(result is stock.return_value[0] for result in results)
        assert launch.call_count == (2 if failure == "launch" else 1)
        assert stock.call_count == 4
    # A fresh specialization still probes after a failure in the first one.
    kw["window"] = 1
    launch.side_effect = None
    launch.return_value = [mx.array(0.5, dtype=mx.bfloat16)]
    assert kernels.relative_attention(*args, **kw) is launch.return_value[0]


@pytest.mark.requires_mlx
@pytest.mark.parametrize("window", [0, 1024])
@pytest.mark.parametrize(
    "key_starts", [[5, 1045], [9]], ids=["unequal-padding", "warm"]
)
def test_metal_accuracy(window, key_starts, monkeypatch):
    import mlx.core as mx

    from rapid_mlx.models.inkling2 import kernels
    from rapid_mlx.models.inkling2 import relative_attention_nax as nax

    generation = nax._gpu_generation()
    if generation is None or generation < 17:
        pytest.skip("requires Apple GPU generation 17+")
    monkeypatch.delenv(nax._ENV, raising=False)
    b, h, g, length, s, d, r = len(key_starts), 24, 8, 67, 1103, 128, 1024
    mx.random.seed(52)
    q = mx.random.normal((b, length, h, d)).astype(mx.bfloat16).transpose(0, 2, 1, 3)
    extra = 32 if b == 1 else 13
    k, v = [
        mx.random.normal((b, g, s + extra, d)).astype(mx.bfloat16)[:, :, :s]
        for _ in range(2)
    ]
    rel = (0.5 * mx.random.normal((b, length, h, r))).astype(mx.bfloat16)
    sinks = mx.random.normal((b, length, h)).astype(mx.bfloat16)
    start = mx.array(key_starts, dtype=mx.int32)
    args = q, k, v, rel, sinks
    kw = dict(scale=d**-0.5, window=window, key_start=start)

    def unexpected_stock(*args, **kwargs):
        pytest.fail("NAX prefill was not admitted")

    with monkeypatch.context() as admitted:
        admitted.setattr(kernels, "_relative_attention_kernel", unexpected_stock)
        actual = kernels.relative_attention(*args, **kw)
    monkeypatch.setenv(nax._ENV, "0")
    stock = kernels.relative_attention(*args, **kw)

    q, k, v, rel, sinks = [x.astype(mx.float32) for x in args]
    keys = mx.arange(s)
    dist = (s - length + mx.arange(length))[:, None] - keys
    bias = mx.take_along_axis(rel, mx.clip(dist, 0, r - 1)[None, :, None], axis=-1)
    bias = mx.where((dist < r)[None, :, None], bias, 0).transpose(0, 2, 1, 3)
    visible = (dist >= 0) & (keys >= start[:, None, None])
    if window:
        visible = visible & (dist < window)
    scores = q.reshape(b, g, h // g, length, d) @ k[:, :, None].swapaxes(-1, -2)
    scores = scores.reshape(b, h, length, s) * kw["scale"] + bias
    scores = mx.where(visible[:, None], scores, -mx.inf)
    probs = mx.softmax(
        mx.concatenate([scores, sinks.transpose(0, 2, 1)[..., None]], axis=-1), axis=-1
    )
    expected = probs[..., :-1].reshape(b, g, h // g, length, s) @ v[:, :, None]
    expected = expected.reshape(b, h, length, d).transpose(0, 2, 1, 3)
    a, base = (mx.abs(x.astype(mx.float32) - expected) for x in (actual, stock))
    assert mx.max(a).item() <= 2 * mx.max(base).item()
    # The second probability term keeps the L2 error close to stock.
    assert mx.sum(a**2).item() <= 1.10**2 * mx.sum(base**2).item()


@pytest.mark.requires_mlx
@pytest.mark.parametrize("layout", ["offset", "inner-stride"])
def test_metal_kv_vector_load_matches_scalar(layout, monkeypatch):
    import mlx.core as mx

    from rapid_mlx.models.inkling2 import relative_attention_nax as nax

    generation = nax._gpu_generation()
    if generation is None or generation < 17:
        pytest.skip("requires Apple GPU generation 17+")
    monkeypatch.delenv(nax._ENV, raising=False)
    mx.random.seed(54)
    q = mx.random.normal((1, 3, 35, 128)).astype(mx.bfloat16)
    k, v = [mx.random.normal((1, 1, 67, 128)).astype(mx.bfloat16) for _ in range(2)]
    rel = mx.random.normal((1, 35, 3, 67)).astype(mx.bfloat16)
    sinks = mx.zeros((1, 35, 3), dtype=mx.float32)
    kwargs = dict(scale=128**-0.5, window=0, key_start=mx.array([2], dtype=mx.int32))

    def scalar_view(x):
        if layout == "offset":
            return mx.pad(x, [(0, 0)] * 3 + [(1, 7)])[..., 1:129]
        interleaved = mx.stack((x, mx.zeros_like(x)), axis=-1)
        return interleaved.reshape(*x.shape[:-1], 256)[..., ::2]

    vector = nax.try_relative_attention(q, k, v, rel, sinks, **kwargs)
    scalar = nax.try_relative_attention(
        q, scalar_view(k), scalar_view(v), rel, sinks, **kwargs
    )
    assert vector is not None and scalar is not None
    assert mx.array_equal(vector.view(mx.uint16), scalar.view(mx.uint16)).item()
