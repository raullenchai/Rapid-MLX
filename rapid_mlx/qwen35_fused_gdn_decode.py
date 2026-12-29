# SPDX-License-Identifier: Apache-2.0
"""Fuse Qwen3.5-family GatedDeltaNet single-token decode on Metal.

For text-only models, the input projections remain owned by
:mod:`gdn_in_proj_fusion`.  Vision-capable wrappers may retain their four stock
input projections.  This module collapses the remaining causal convolution,
Q/K normalization, recurrent update, and gated RMSNorm into one launch; it
does not duplicate or replace the vision wrapper's projection weights.  The
output projection stays on the stock path.

Enrollment is model-local and fail-closed.  A real Metal probe must reproduce
the stock output, convolution cache, and FP32 recurrent state bit-for-bit
before any layer is tagged.  Prefill, batching, masks, training, sharding,
ragged caches, unknown geometry, and speculative verification stay stock.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from threading import Lock
from typing import Any, cast

import mlx.core as mx

from ._env import env_falsey
from .kernels.qwen4_fused_gdn_decode import (
    fused_gdn_decode,
    fused_gdn_runtime_supported,
)
from .lattice.gdn import GDNPolicy

logger = logging.getLogger(__name__)
_POLICY = GDNPolicy(lambda: mx)

_NUM_KEY_HEADS = 16
_NUM_VALUE_HEADS = 32
_KEY_HEAD_DIM = 128
_VALUE_HEAD_DIM = 128
_CONV_KERNEL = 4
_KEY_DIM = _NUM_KEY_HEADS * _KEY_HEAD_DIM
_VALUE_DIM = _NUM_VALUE_HEADS * _VALUE_HEAD_DIM
_CONV_DIM = 2 * _KEY_DIM + _VALUE_DIM
_DEFAULT_GEOMETRY = (
    _NUM_KEY_HEADS,
    _NUM_VALUE_HEADS,
    _KEY_HEAD_DIM,
    _VALUE_HEAD_DIM,
    _CONV_KERNEL,
)
_DENSE_GEOMETRIES = frozenset({_DEFAULT_GEOMETRY, (16, 48, 128, 128, 4)})
_THREADGROUP_Y_CANDIDATES = (32, 16, 8, 4)
_TAG = "_rapid_qwen35_fused_gdn_decode"
_DTYPE_ATTR = "_rapid_qwen35_fused_gdn_dtype"

_PROBE_LOCK = Lock()
_PROBE_COMPLETE = False
_PROBED_THREADGROUP_Y: int | None = None
_GEOMETRY_PROBES: dict[tuple[int, int, int, int, int], int | None] = {}
_FLOAT32_GEOMETRY_PROBES: dict[tuple[int, int, int, int, int], int | None] = {}


def _layer_geometry(layer: Any) -> tuple[int, int, int, int, int] | None:
    try:
        geometry = (
            layer.num_k_heads,
            layer.num_v_heads,
            layer.head_k_dim,
            layer.head_v_dim,
            layer.conv_kernel_size,
        )
        if (
            all(type(v) is int and v > 0 for v in geometry)
            and geometry[1] % geometry[0] == 0
        ):
            return geometry
    except Exception:
        pass
    return None


def _layer_dtype(layer: Any) -> Any:
    try:
        dtype = layer.conv1d.weight.dtype
        if (
            dtype in (mx.bfloat16, mx.float32)
            and layer.dt_bias.dtype == dtype
            and layer.norm.weight.dtype == dtype
            and layer.A_log.dtype in (dtype, mx.float32)
        ):
            return dtype
    except Exception:
        pass
    return None


def _geometry_dims(geometry: tuple[int, int, int, int, int]) -> tuple[int, int, int]:
    hk, hv, dk, dv, _ = geometry
    key_dim, value_dim = hk * dk, hv * dv
    return key_dim, value_dim, 2 * key_dim + value_dim


def _bytes_equal(left: mx.array, right: mx.array) -> bool:
    return bool(mx.array_equal(left, right).item())


def _stock_step(
    *,
    nn: Any,
    gated_delta_update: Callable[..., Any],
    conv: Any,
    qkv: mx.array,
    z: mx.array,
    beta: mx.array,
    alpha: mx.array,
    conv_state: mx.array,
    recurrent_state: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    norm_weight: mx.array,
    norm_eps: float,
    num_key_heads: int = _NUM_KEY_HEADS,
    num_value_heads: int = _NUM_VALUE_HEADS,
    key_head_dim: int = _KEY_HEAD_DIM,
    value_head_dim: int = _VALUE_HEAD_DIM,
    conv_kernel: int = _CONV_KERNEL,
) -> tuple[mx.array, mx.array, mx.array]:
    key_dim = num_key_heads * key_head_dim
    value_dim = num_value_heads * value_head_dim
    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    next_conv_state = mx.contiguous(conv_input[:, -(conv_kernel - 1) :, :])
    convolved = nn.silu(conv(conv_input))
    query, key, value = [
        part.reshape(1, 1, heads, dim)
        for part, heads, dim in zip(
            mx.split(convolved, [key_dim, 2 * key_dim], axis=-1),
            [num_key_heads, num_key_heads, num_value_heads],
            [key_head_dim, key_head_dim, value_head_dim],
            strict=True,
        )
    ]
    inv_scale = key_head_dim**-0.5
    query = (inv_scale**2) * mx.fast.rms_norm(query, None, 1e-6)
    key = inv_scale * mx.fast.rms_norm(key, None, 1e-6)
    output, next_recurrent_state = gated_delta_update(
        query,
        key,
        value,
        alpha,
        beta,
        a_log,
        dt_bias,
        recurrent_state,
        None,
        use_kernel=True,
    )
    normalized = mx.fast.rms_norm(output, norm_weight, norm_eps)
    gate = nn.silu(z.reshape(1, 1, num_value_heads, value_head_dim).astype(mx.float32))
    output = (gate * normalized.astype(mx.float32)).astype(qkv.dtype)
    return output.reshape(1, 1, value_dim), next_conv_state, next_recurrent_state


def _probe_candidate(
    threadgroup_y: int,
    geometry: tuple[int, int, int, int, int] = _DEFAULT_GEOMETRY,
    *,
    dtype: Any = None,
) -> bool:
    import mlx.nn as nn
    from mlx_lm.models.gated_delta import gated_delta_update

    hk, hv, dk, dv, ck = geometry
    key_dim, value_dim, conv_dim = _geometry_dims(geometry)
    if dtype is None:
        dtype = mx.bfloat16
    conv = nn.Conv1d(
        conv_dim,
        conv_dim,
        kernel_size=ck,
        groups=conv_dim,
        bias=False,
    )
    conv.weight = (
        mx.random.normal((conv_dim, ck, 1), key=mx.random.key(3501)) * 0.1
    ).astype(dtype)
    # Exercise the sigmoid rounding edge in the convolution's SiLU too.
    # A unit last tap makes the value channel independent of prior history.
    edge_channel = 2 * key_dim
    conv.weight[edge_channel, :, 0] = mx.array([0] * (ck - 1) + [1], dtype=dtype)
    a_log = mx.random.normal((hv,), key=mx.random.key(3502)).astype(dtype)
    dt_bias = mx.random.normal((hv,), key=mx.random.key(3503)).astype(dtype)
    norm_weight = mx.random.normal((dv,), key=mx.random.key(3504)).astype(dtype)
    stock_conv = mx.zeros((1, ck - 1, conv_dim), dtype=dtype)
    fused_conv = mx.array(stock_conv)
    stock_state = mx.zeros((1, hv, dv, dk), dtype=mx.float32)
    fused_state = mx.array(stock_state)

    for step in range(8):
        qkv = (
            mx.random.normal((1, 1, conv_dim), key=mx.random.key(3600 + step)) * 0.3
        ).astype(dtype)
        qkv[0, 0, edge_channel] = -6.84375
        z = (
            mx.random.normal((1, 1, value_dim), key=mx.random.key(3700 + step)) * 2.0
        ).astype(dtype)
        # Pin the sigmoid edge where fast and precise forms are known to differ.
        z = mx.concatenate([mx.array([[[-6.84375]]], dtype=dtype), z[..., 1:]], -1)
        beta = mx.random.normal((1, 1, hv), key=mx.random.key(3800 + step)).astype(
            dtype
        )
        alpha = mx.random.normal((1, 1, hv), key=mx.random.key(3900 + step)).astype(
            dtype
        )
        stock_output, stock_conv, stock_state = _stock_step(
            nn=nn,
            gated_delta_update=gated_delta_update,
            conv=conv,
            qkv=qkv,
            z=z,
            beta=beta,
            alpha=alpha,
            conv_state=stock_conv,
            recurrent_state=stock_state,
            a_log=a_log,
            dt_bias=dt_bias,
            norm_weight=norm_weight,
            norm_eps=1e-6,
            num_key_heads=hk,
            num_value_heads=hv,
            key_head_dim=dk,
            value_head_dim=dv,
            conv_kernel=ck,
        )
        fused_output, fused_conv, fused_state = fused_gdn_decode(
            qkv,
            z,
            beta,
            alpha,
            fused_conv,
            conv.weight,
            a_log,
            dt_bias,
            fused_state,
            norm_weight,
            1e-6,
            threadgroup_y=threadgroup_y,
            num_key_heads=hk,
            num_value_heads=hv,
            key_head_dim=dk,
            value_head_dim=dv,
            conv_kernel=ck,
            qwen35_semantics=True,
        )
        mx.eval(
            stock_output,
            fused_output,
            stock_conv,
            fused_conv,
            stock_state,
            fused_state,
        )
        pairs = (
            (stock_output, fused_output),
            (stock_conv, fused_conv),
            (stock_state, fused_state),
        )
        equal = tuple(_bytes_equal(left, right) for left, right in pairs)
        if not all(equal):
            logger.debug(
                "Qwen3.5 fused GDN probe mismatch: ty=%d step=%d "
                "output=%s conv=%s state=%s max_abs=%s",
                threadgroup_y,
                step,
                equal[0],
                equal[1],
                equal[2],
                tuple(
                    float(mx.max(mx.abs(left - right)).item())  # type: ignore[arg-type]
                    for left, right in pairs
                ),
            )
            return False
    return True


def probe_qwen35_fused_gdn_decode() -> int | None:
    """Return a bit-exact supported threadgroup geometry, once per process."""
    global _PROBE_COMPLETE, _PROBED_THREADGROUP_Y
    if _PROBE_COMPLETE:
        return _PROBED_THREADGROUP_Y
    with _PROBE_LOCK:
        if _PROBE_COMPLETE:
            return _PROBED_THREADGROUP_Y
        if fused_gdn_runtime_supported():
            for candidate in _THREADGROUP_Y_CANDIDATES:
                try:
                    if _probe_candidate(candidate):
                        _PROBED_THREADGROUP_Y = candidate
                        break
                except Exception:
                    # This is an optional launch-count optimization.  Any
                    # compile, runtime, or dependency drift must leave model
                    # loading on the stock implementation.
                    logger.debug(
                        "Qwen3.5 fused GDN probe candidate failed: ty=%d",
                        candidate,
                        exc_info=True,
                    )
                    continue
        _PROBE_COMPLETE = True
        return _PROBED_THREADGROUP_Y


def probe_qwen35_fused_gdn_decode_geometry(
    geometry: tuple[int, int, int, int, int],
) -> int | None:
    """Cache an independent bit-exact probe verdict for each geometry."""
    if geometry == _DEFAULT_GEOMETRY:
        return probe_qwen35_fused_gdn_decode()
    with _PROBE_LOCK:
        if geometry not in _GEOMETRY_PROBES:
            _GEOMETRY_PROBES[geometry] = None
            try:
                if fused_gdn_runtime_supported():
                    for candidate in _THREADGROUP_Y_CANDIDATES:
                        try:
                            if _probe_candidate(candidate, geometry):
                                _GEOMETRY_PROBES[geometry] = candidate
                                break
                        except Exception:
                            logger.debug(
                                "Qwen3.5 geometry probe candidate failed", exc_info=True
                            )
            except Exception:
                logger.debug("Qwen3.5 geometry probe unavailable", exc_info=True)
        return _GEOMETRY_PROBES[geometry]


def probe_qwen35_fused_gdn_decode_geometry_dtype(
    geometry: tuple[int, int, int, int, int],
    dtype: Any,
) -> int | None:
    """Cache an independent bit-exact probe verdict for each geometry."""
    if dtype == mx.bfloat16:
        return (
            probe_qwen35_fused_gdn_decode()
            if geometry == _DEFAULT_GEOMETRY
            else probe_qwen35_fused_gdn_decode_geometry(geometry)
        )
    if dtype != mx.float32:
        return None
    with _PROBE_LOCK:
        if geometry not in _FLOAT32_GEOMETRY_PROBES:
            _FLOAT32_GEOMETRY_PROBES[geometry] = None
            try:
                if fused_gdn_runtime_supported():
                    for candidate in _THREADGROUP_Y_CANDIDATES:
                        try:
                            if _probe_candidate(candidate, geometry, dtype=mx.float32):
                                _FLOAT32_GEOMETRY_PROBES[geometry] = candidate
                                break
                        except Exception:
                            logger.debug(
                                "Qwen3.5 float32 geometry probe candidate failed",
                                exc_info=True,
                            )
            except Exception:
                logger.debug(
                    "Qwen3.5 float32 geometry probe unavailable", exc_info=True
                )
        return _FLOAT32_GEOMETRY_PROBES[geometry]


def _shape(value: Any) -> tuple[int, ...]:
    return tuple(getattr(value, "shape", ()))


def _eligible(self: Any, inputs: mx.array, mask: Any, cache: Any) -> bool:
    try:
        dtype = getattr(self, _DTYPE_ATTR, mx.bfloat16)
        geometry = _layer_geometry(self)
        if geometry not in _DENSE_GEOMETRIES:
            return False
        hk, hv, dk, dv, ck = geometry
        _, _, conv_dim = _geometry_dims(geometry)
        return bool(
            getattr(self, _TAG, False)
            and inputs.ndim == 3
            and inputs.shape[1:] == (1, self.hidden_size)
            and dtype in (mx.bfloat16, mx.float32)
            and inputs.dtype == dtype
            and mask is None
            and cache is not None
            and cache[0] is not None
            and cache[1] is not None
            and getattr(cache, "lengths", None) is None
            and getattr(cache, "left_padding", None) is None
            and getattr(self, "sharding_group", None) is None
            and not self.training
            and (hasattr(self, "in_proj_fused") or _has_split_projections(self))
            and _shape(cache[0]) == (inputs.shape[0], ck - 1, conv_dim)
            and cache[0].dtype == dtype
            and _shape(cache[1]) == (inputs.shape[0], hv, dv, dk)
            and cache[1].dtype == mx.float32
        )
    except Exception:
        return False


def _has_split_projections(layer: Any) -> bool:
    geometry = _layer_geometry(layer)
    if geometry is None:
        return False
    _, hv, _, _, _ = geometry
    _, value_dim, conv_dim = _geometry_dims(geometry)
    expected_rows = {
        "in_proj_qkv": conv_dim,
        "in_proj_z": value_dim,
        "in_proj_b": hv,
        "in_proj_a": hv,
    }
    try:
        return all(
            callable(getattr(layer, name))
            and _shape(getattr(layer, name).weight)[:1] == (rows,)
            for name, rows in expected_rows.items()
        )
    except Exception:
        return False


def _project_inputs(layer: Any, inputs: mx.array):
    if hasattr(layer, "in_proj_fused"):
        from .gdn_in_proj_fusion import _fused_projections

        return _fused_projections(layer, inputs)
    return (
        layer.in_proj_qkv(inputs),
        layer.in_proj_z(inputs),
        layer.in_proj_b(inputs),
        layer.in_proj_a(inputs),
    )


def _projected_eligible(
    layer: Any,
    qkv: mx.array,
    z: mx.array,
    beta: mx.array,
    alpha: mx.array,
    cache: Any,
) -> bool:
    geometry = _layer_geometry(layer)
    if geometry not in _DENSE_GEOMETRIES:
        return False
    hk, hv, dk, dv, ck = geometry
    _, value_dim, conv_dim = _geometry_dims(geometry)
    rows = qkv.shape[0]
    expected = (
        (qkv, (rows, 1, conv_dim)),
        (z, (rows, 1, value_dim)),
        (beta, (rows, 1, hv)),
        (alpha, (rows, 1, hv)),
    )
    try:
        dtype = getattr(layer, _DTYPE_ATTR, mx.bfloat16)
        return bool(
            dtype in (mx.bfloat16, mx.float32)
            and all(_shape(value) == shape for value, shape in expected)
            and all(value.dtype == dtype for value, _ in expected)
            and layer.conv1d.weight.dtype == dtype
            and layer.dt_bias.dtype == dtype
            and layer.norm.weight.dtype == dtype
            and layer.A_log.dtype in (dtype, mx.float32)
            and _shape(cache[0]) == (rows, ck - 1, conv_dim)
            and _shape(cache[1]) == (rows, hv, dv, dk)
            and cache[0].dtype == dtype
            and cache[1].dtype == mx.float32
        )
    except Exception:
        return False


def _patch_class(gdn_class: type) -> None:
    if getattr(gdn_class, "_rapid_qwen35_fused_gdn_patched", False):
        return
    original = cast(Callable[..., mx.array], gdn_class.__call__)

    def patched(self: Any, inputs: mx.array, mask: Any = None, cache: Any = None):
        if not _eligible(self, inputs, mask, cache):
            return original(self, inputs, mask, cache)
        try:
            qkv, z, beta, alpha = _project_inputs(self, inputs)
            if not _projected_eligible(self, qkv, z, beta, alpha, cache):
                return original(self, inputs, mask, cache)
            geometry = _layer_geometry(self)
            if geometry is None:
                return original(self, inputs, mask, cache)
            hk, hv, dk, dv, ck = geometry
            output, conv_state, recurrent_state = fused_gdn_decode(
                qkv,
                z,
                beta,
                alpha,
                cache[0],
                self.conv1d.weight,
                self.A_log,
                self.dt_bias,
                cache[1],
                self.norm.weight,
                self.norm.eps,
                threadgroup_y=self._rapid_qwen35_fused_gdn_threadgroup_y,
                num_key_heads=hk,
                num_value_heads=hv,
                key_head_dim=dk,
                value_head_dim=dv,
                conv_kernel=ck,
                qwen35_semantics=True,
            )
        except Exception:
            return original(self, inputs, mask, cache)
        cache[0] = conv_state
        cache[1] = recurrent_state
        cache.advance(1)
        return self.out_proj(output)

    dynamic_class = cast(Any, gdn_class)
    dynamic_class.__call__ = patched
    dynamic_class._rapid_qwen35_fused_gdn_patched = True
    dynamic_class._rapid_qwen35_fused_gdn_original_call = original


def _structurally_eligible(layer: Any, *, allow_dense: bool = False) -> bool:
    try:
        geometry = _layer_geometry(layer)
        if geometry is None or geometry not in (
            _DENSE_GEOMETRIES if allow_dense else (_DEFAULT_GEOMETRY,)
        ):
            return False
        hk, hv, dk, dv, ck = geometry
        _, _, conv_dim = _geometry_dims(geometry)
        return bool(
            # The fused kernel consumes projected tensors, independent of the
            # input width. Preserve legacy enrollment unless a plain dense
            # loader explicitly opts in; runtime projection checks still apply.
            _POLICY.decode(layer.hidden_size, allow_dense)
            and (hasattr(layer, "in_proj_fused") or _has_split_projections(layer))
            and _shape(layer.conv1d.weight) == (conv_dim, ck, 1)
            and _shape(layer.A_log) == (hv,)
            and _shape(layer.dt_bias) == (hv,)
            and _shape(layer.norm.weight) == (dv,)
        )
    except Exception:
        return False


# fmt: off
_QWEN4_THREADGROUP_Y_CANDIDATES = (16, 32, 8, 4)
_QWEN4_PROBES: dict[tuple[int, int, int, int, int], tuple[int, bool] | None] = {}
_QWEN4_LOCK = Lock()


def _qwen4_stock_step(layer, qkv, z, beta, alpha, conv_state, state):
    from .models.qwen4_exp import (
        _normalize_gdn_qk,
        _packed_gdn_decode,
        gated_delta_update,
        nn,
    )

    history = mx.concatenate([conv_state, qkv], axis=1)
    parts = mx.split(nn.silu(layer.conv1d(history)), [layer.key_dim, 2 * layer.key_dim], -1)
    q, k, v = [p.reshape(1, 1, h, d) for p, h, d in zip(parts,
        (layer.num_k_heads, layer.num_k_heads, layer.num_v_heads),
        (layer.head_k_dim, layer.head_k_dim, layer.head_v_dim))]
    q, k = _normalize_gdn_qk(q, k, layer.head_k_dim**-0.5)
    args = (q, k, v, alpha, beta, layer.A_log, layer.dt_bias, state)
    result = _packed_gdn_decode(*args)
    out, state = result if result is not None else gated_delta_update(*args, None, use_kernel=True)
    return (layer.norm(out, z.reshape(out.shape)).reshape(z.shape),
            mx.contiguous(history[:, -(layer.conv_kernel_size - 1):]), state)


def _probe_qwen4_candidate(hk, hv, dk, dv, conv_kernel, threadgroup_y, conv_precise) -> bool:
    from types import SimpleNamespace

    from .models.qwen4_exp import GatedDeltaNet

    args: Any = SimpleNamespace(hidden_size=1, linear_num_key_heads=hk,
        linear_num_value_heads=hv, linear_key_head_dim=dk, linear_value_head_dim=dv,
        linear_conv_kernel_dim=conv_kernel, rms_norm_eps=1e-6,
        output_gate_type="sigmoid", hidden_act="silu")
    layer = GatedDeltaNet(args)
    layer.set_dtype(mx.bfloat16)
    layer.eval()
    for i, (owner, name, dt) in enumerate(((layer.conv1d, "weight", mx.bfloat16), (layer, "A_log", mx.float32),
            (layer, "dt_bias", mx.bfloat16), (layer.norm, "weight", mx.bfloat16))):
        value = getattr(owner, name)
        setattr(owner, name, (mx.random.normal(value.shape, key=mx.random.key(4000 + i)) * 0.1).astype(dt))
    layer.conv1d.weight[2 * hk * dk, :, 0] = mx.array([0, 0, 0, 1], dtype=mx.bfloat16)
    conv = mx.zeros((1, conv_kernel - 1, layer.conv_dim), mx.bfloat16)
    state = mx.zeros((1, hv, dv, dk), mx.float32)
    fc, fs = conv, state
    for step in range(8):
        qkv, z, beta, alpha = [(mx.random.normal((1, 1, n), key=mx.random.key(4100 + step * 4 + i)) * 0.3).astype(mx.bfloat16)
                              for i, n in enumerate((layer.conv_dim, hv * dv, hv, hv))]
        qkv[0, 0, 2 * hk * dk] = z[0, 0, 0] = -6.84375
        if step == 0:
            packed = fused_gdn_decode(mx.concatenate([qkv, z, beta, alpha], axis=-1),
                None, None, None, fc, layer.conv1d.weight, layer.A_log, layer.dt_bias,
                fs, layer.norm.weight, layer.norm.eps, threadgroup_y=threadgroup_y,
                num_key_heads=hk, num_value_heads=hv, key_head_dim=dk,
                value_head_dim=dv, conv_kernel=conv_kernel, conv_precise=conv_precise)
        out, conv, state = _qwen4_stock_step(layer, qkv, z, beta, alpha, conv, state)
        fo, fc, fs = fused_gdn_decode(qkv, z, beta, alpha, fc, layer.conv1d.weight,
            layer.A_log, layer.dt_bias, fs, layer.norm.weight, layer.norm.eps,
            threadgroup_y=threadgroup_y, num_key_heads=hk, num_value_heads=hv,
            key_head_dim=dk, value_head_dim=dv, conv_kernel=conv_kernel,
            qwen35_semantics=False, conv_precise=conv_precise)
        if step == 0 and not all(_bytes_equal(a.view(t), b.view(t)) for a, b, t in
                zip(packed, (fo, fc, fs), (mx.uint16, mx.uint16, mx.uint32))):
            return False
        mx.eval(out, fo, conv, fc, state, fs)
        if not all(_bytes_equal(a.view(t), b.view(t)) for a, b, t in
                   ((out, fo, mx.uint16), (conv, fc, mx.uint16), (state, fs, mx.uint32))):
            return False
    return True


def probe_qwen4_gdn_decode_geometry(hk, hv, dk, dv, conv_kernel) -> tuple[int, bool] | None:
    from .kernels.qwen4_fused_gdn_decode import qualify_conv_silu_precise

    geometry = (hk, hv, dk, dv, conv_kernel)
    with _QWEN4_LOCK:
        if geometry not in _QWEN4_PROBES:
            _QWEN4_PROBES[geometry] = None
            try:
                precise = qualify_conv_silu_precise()
            except Exception:
                precise = None
            if precise is not None:
                for ty in _QWEN4_THREADGROUP_Y_CANDIDATES:
                    try:
                        if _probe_qwen4_candidate(*geometry, ty, precise):
                            _QWEN4_PROBES[geometry] = (ty, precise)
                            break
                    except Exception:
                        continue
        return _QWEN4_PROBES[geometry]


def install_qwen4_fused_gdn_decode(model: Any) -> int:
    from .kernels.one_row_qmv import one_row_qmv, probe_one_row_qmv

    cls = getattr(sys.modules.get("rapid_mlx.models.qwen4_exp"), "GatedDeltaNet", None)
    if cls is None or env_falsey("RAPID_MLX_QWEN4_FUSED_GDN_DECODE"):
        return 0
    count, verdicts = 0, {}
    try:
        layers = [m for _, m in model.named_modules() if type(m) is cls]
    except Exception:
        return 0
    for layer in layers:
        try:
            hk, hv = layer.num_k_heads, layer.num_v_heads
            if not (hk > 0 and hv > 0 and hv % hk == 0
                    and layer.head_k_dim == layer.head_v_dim == 128
                    and layer.conv_kernel_size == 4 and layer.norm.activation == "sigmoid"
                    and layer.sharding_group is None and getattr(layer.conv1d, "bias", None) is None
                    and _shape(layer.conv1d.weight) == (2 * hk * 128 + hv * 128, 4, 1)
                    and _shape(layer.A_log) == _shape(layer.dt_bias) == (hv,)
                    and _shape(layer.norm.weight) == (128,)):
                continue
            plan = probe_qwen4_gdn_decode_geometry(hk, hv, 128, 128, 4)
            if plan is None:
                continue
            qmvs = []
            for linear, rps in ((getattr(layer, "in_proj_fused", None), 2), (layer.out_proj, 1)):
                qmv = one_row_qmv(linear, mx.bfloat16, rps)
                if rps == 2 and mx.bfloat16 not in getattr(layer, "_rapid_gdn_dtypes", ()):
                    qmv = None
                if qmv is not None:
                    key = (linear.weight.shape, linear.bits, linear.group_size, rps)  # type: ignore[union-attr]
                    if key not in verdicts:
                        verdicts[key] = probe_one_row_qmv(qmv, linear, mx.bfloat16)
                    if not verdicts[key]:
                        qmv = None
                qmvs.append(qmv)
            layer._rapid_qwen4_decode_plan = (*plan, *qmvs)
            layer.fused_gdn_decode_mode = "fused"
            count += 1
        except Exception:
            continue
    if count:
        enrolled = [m._rapid_qwen4_decode_plan for m in layers if m._rapid_qwen4_decode_plan is not None]
        logger.info("[qwen4_gdn] fused decode enrolled: %d GDN layers (ty=%d, qmv_in=%d, qmv_out=%d)",
                    count, enrolled[0][0], sum(p[2] is not None for p in enrolled), sum(p[3] is not None for p in enrolled))
    return count


# fmt: on


def install_qwen35_fused_gdn_decode(model: Any, *, allow_dense: bool = False) -> int:
    """Enroll exact Qwen3.5-family GDN layers and return their count.

    ``allow_dense`` admits dense input widths and supported projected geometries.
    Callers must restrict this opt-in to plain autoregressive decode.
    """
    if env_falsey("RAPID_MLX_QWEN35_FUSED_GDN_DECODE"):
        return 0
    qwen4_count = install_qwen4_fused_gdn_decode(model)
    families: list[type] = []
    try:
        from mlx_lm.models.qwen3_5 import GatedDeltaNet
    except Exception:
        pass
    else:
        families.append(GatedDeltaNet)

    vlm_qwen = sys.modules.get("mlx_vlm.models.qwen3_5.language")
    if vlm_qwen is not None:
        vlm_class = getattr(vlm_qwen, "Qwen3_5GatedDeltaNet", None)
        if isinstance(vlm_class, type):
            families.append(vlm_class)

    try:
        modules = [module for _, module in model.named_modules()]
    except Exception:
        return qwen4_count
    layers = [
        module
        for module in modules
        if any(type(module) is family for family in families)
        and _structurally_eligible(module, allow_dense=allow_dense)
    ]
    if not layers:
        return qwen4_count
    grouped: dict[tuple[tuple[int, int, int, int, int], Any], list[Any]] = {}
    for layer in layers:
        geometry = _layer_geometry(layer)
        dtype = _layer_dtype(layer)
        if geometry is not None and dtype is not None:
            grouped.setdefault((geometry, dtype), []).append(layer)
    enrolled = []
    for (geometry, dtype), group in grouped.items():
        try:
            if dtype == mx.bfloat16:
                threadgroup_y = (
                    probe_qwen35_fused_gdn_decode()
                    if geometry == _DEFAULT_GEOMETRY
                    else probe_qwen35_fused_gdn_decode_geometry(geometry)
                )
            else:
                threadgroup_y = probe_qwen35_fused_gdn_decode_geometry_dtype(
                    geometry, dtype
                )
        except Exception:
            logger.warning(
                "Qwen3.5 fused GDN probe raised; using stock decode", exc_info=True
            )
            continue
        if threadgroup_y is None:
            logger.warning("Qwen3.5 fused GDN parity probe failed; using stock decode")
            continue
        for layer in group:
            setattr(layer, _TAG, True)
            setattr(layer, _DTYPE_ATTR, dtype)
            layer._rapid_qwen35_fused_gdn_threadgroup_y = threadgroup_y
            enrolled.append(layer)
    for family in families:
        if any(type(layer) is family for layer in enrolled):
            _patch_class(family)
    logger.info("[qwen35_gdn] fused decode enrolled: %d GDN layers", len(enrolled))
    return len(enrolled) + qwen4_count


__all__ = [
    "probe_qwen35_fused_gdn_decode_geometry_dtype",
    "probe_qwen35_fused_gdn_decode_geometry",
    "install_qwen4_fused_gdn_decode",
    "probe_qwen4_gdn_decode_geometry",
    "install_qwen35_fused_gdn_decode",
    "probe_qwen35_fused_gdn_decode",
]
