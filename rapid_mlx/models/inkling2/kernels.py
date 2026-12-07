# Copyright © 2026 Apple Inc.
# SPDX-License-Identifier: MIT

import math
import threading
from collections.abc import Callable
from functools import cache
from threading import Lock
from typing import cast

import mlx.core as mx

from rapid_mlx.models.inkling2.compat import row_threads, scalar

__all__ = [
    "depth_attention",
    "relative_attention",
]


def _probe_metal(kernel, **launch):
    """Force lazy Metal compilation using synthetic inputs before caching success."""
    try:
        mx.eval(*kernel(**launch))
    except Exception:
        return None
    return kernel


@cache
def _expert_conv_residual_factory():
    try:
        return mx.fast.metal_kernel(
            name="inkling2_expert_conv_residual_decode",
            input_names=[
                "x",
                "mix",
                "state",
                "weight",
                "mask",
                "lengths",
                "outer",
                # Scalar input: bound by reference in the kernel, so it is used
                # directly rather than indexed.
                "divisor",
            ],
            output_names=["out", "next_state"],
            header="#pragma clang fp contract(off)\n",
            source="""
                const uint c = thread_position_in_grid.x;
                if (c >= C) return;
                float combined = 0.0f;
                for (int e = 0; e < E; ++e) {
                    float product = float(x[e * x_strides[2] + c * x_strides[3]])
                        * float(mix[e * mix_strides[2]]);
                    combined = combined + product;
                }
                combined = float(T(combined));
                float history[K];
                for (int j = 0; j < K - 1; ++j)
                    history[j] = state[j * state_strides[1] + c * state_strides[2]];
                history[K - 1] = HAS_MASK && !mask[0] ? 0.0f : combined;
                float acc = 0.0f;
                for (int j = 0; j < K; ++j)
                    acc = metal::fma(float(W(history[j])),
                        float(weight[c * weight_strides[0] + j * weight_strides[1]]), acc);
                // Preserve MoE, Conv1d, and post-convolution token rounding.
                float convolved = float(T((float(W(acc)) + combined) / divisor));
                out[c] = T(float(outer[c * outer_strides[2]]) + convolved);
                const int start = HAS_LENGTHS && lengths[0] <= 0 ? 0 : 1;
                for (int j = 0; j < K - 1; ++j)
                    next_state[j * C + c] = history[start + j];
            """,
            ensure_row_contiguous=False,
            compile_options={"math_mode": "safe"},
        )
    except Exception:
        return None


@cache
def _probe_expert_conv_residual(kernel, template, x_dtype):
    """Force lazy Metal compilation once per specialization; cache failures too."""
    T, W, C, K, E, masked, ragged = (value for _, value in template)
    specs = (
        ((1, 1, E, C), x_dtype),
        ((1, 1, E), mx.float32),
        ((1, K - 1, C), mx.float32),
        ((C, K, 1), W),
        ((1, 1), mx.bool_ if masked else mx.float32),
        ((1,), mx.int32 if ragged else mx.float32),
        ((1, 1, C), mx.float32),
        ((), mx.float32),
    )
    return _probe_metal(
        kernel,
        inputs=[mx.ones(s, dtype=d) for s, d in specs],
        template=list(template),
        grid=(C, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 1, C), (1, K - 1, C)],
        output_dtypes=[T, mx.float32],
    )


def _expert_conv_residual_ready(dtype, weight, experts, masked, ragged, x_dtype):
    """Return a kernel after a one-time evaluated probe per variant, or None."""
    kernel = _expert_conv_residual_factory()
    if kernel is None:
        return None
    C, K = weight.shape[:2]
    template = (
        ("T", dtype),
        ("W", weight.dtype),
        ("C", C),
        ("K", K),
        ("E", experts),
        ("HAS_MASK", masked),
        ("HAS_LENGTHS", ragged),
    )
    return _probe_expert_conv_residual(kernel, template, x_dtype)


def expert_conv_residual_decode(
    x, mix, state, weight, mask, lengths, outer, dtype, *, kernel=None
):
    """Combine routed experts and a cached static convolution for one token.

    Fallback covers construction, the one-time evaluated probe per kernel
    variant, and guarded invocation. Evaluation of real lazy outputs is
    intentionally not wrapped because decode evaluates asynchronously.
    """
    if any(value is None for value in (x, mix, state, weight, outer)):
        return None
    if weight.ndim != 3:
        return None
    C, K = weight.shape[:2]
    types = (mx.float32, mx.bfloat16, mx.float16)
    if not (
        x.ndim == 4
        and x.shape[:2] == (1, 1)
        and 1 < x.shape[2] <= 8
        and x.shape[3] == C
        and C >= 32
        and C % 4 == 0
        and mix.shape == x.shape[:3]
        and mix.dtype == mx.float32
        and state is not None
        and state.shape == (1, K - 1, C)
        and state.dtype == mx.float32
        and weight.shape == (C, K, 1)
        and 2 <= K <= 5
        and outer.shape == (1, 1, C)
        and outer.dtype == mx.float32
        and (mask is None or (mask.shape == (1, 1) and mask.dtype == mx.bool_))
        and (lengths is None or (lengths.shape == (1,) and lengths.dtype == mx.int32))
        and all(t in types for t in (dtype, x.dtype, weight.dtype))
    ):
        return None
    if kernel is None or x.dtype != dtype:
        kernel = _expert_conv_residual_ready(
            dtype, weight, x.shape[2], mask is not None, lengths is not None, x.dtype
        )
    if kernel is None:
        return None
    empty = scalar(0.0).reshape(1)
    launch = dict(
        inputs=[
            x,
            mix,
            state,
            weight,
            mask if mask is not None else empty,
            lengths if lengths is not None else empty,
            outer,
            scalar(math.sqrt(K + 1)),
        ],
        template=[
            ("T", dtype),
            ("W", weight.dtype),
            ("C", C),
            ("K", K),
            ("E", x.shape[2]),
            ("HAS_MASK", mask is not None),
            ("HAS_LENGTHS", lengths is not None),
        ],
        grid=(C, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[outer.shape, state.shape],
        output_dtypes=[dtype, mx.float32],
    )
    try:
        return kernel(**launch)
    except Exception:
        return None


# One thread owns a channel, including its FP32 history. Do not contract the
# dynamic multiply/reduce: the reference materializes the products before sum.
# Static Conv1d, in contrast, accumulates with FMA then rounds to weight dtype.
_SHORT_CONVOLUTION_SOURCE = """
    #pragma clang fp contract(off)
    uint i = thread_position_in_grid.x;
    const int C = x_shape[2];
    const int b = i / C;
    const int c = i % C;
    if (b >= x_shape[0]) return;
    float history[K];
    for (int j = 0; j < K - 1; ++j) {
        history[j] = HAS_STATE
            ? float(state[b * state_strides[0] + j * state_strides[1]
                          + c * state_strides[2]]) : 0.0f;
    }
    const float residual = float(x[b * x_strides[0] + c * x_strides[2]]);
    history[K - 1] = HAS_MASK && !mask[b * mask_strides[0]] ? 0.0f : residual;

    float acc = 0.0f;
    if (DYNAMIC) {
        const int h = c / (C / H);
        for (int lag = 0; lag < K; ++lag) {
            float w = float(weight[lag * weight_strides[0] + c * weight_strides[1]])
                + float(dynamic[b * dynamic_strides[0]
                                + (h * K + lag) * dynamic_strides[2]]);
            float product = history[K - 1 - lag] * w;
            acc = acc + product;
        }
    } else {
        for (int j = 0; j < K; ++j) {
            float sample = float(W(history[j]));
            acc = metal::fma(sample, float(weight[c * weight_strides[0]
                                                   + j * weight_strides[1]]), acc);
        }
        acc = float(W(acc));
    }
    out[i] = T((acc + residual) / divisor);

    // A length <= 0 retains the old state, as _conv_state's clipped gather
    // does. The mask only zeros the new conv input; the residual is unmasked.
    const int start = HAS_LENGTHS && lengths[b * lengths_strides[0]] <= 0 ? 0 : 1;
    for (int j = 0; j < K - 1; ++j) {
        next_state[(b * (K - 1) + j) * C + c] = history[start + j];
    }
"""

_short_convolution_kernel = cast(
    Callable[..., list[mx.array]],
    mx.fast.metal_kernel(
        name="inkling2_short_convolution_decode",
        input_names=["x", "state", "weight", "dynamic", "mask", "lengths", "divisor"],
        output_names=["out", "next_state"],
        source=_SHORT_CONVOLUTION_SOURCE,
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
    ),
)


def short_convolution_decode(
    x: mx.array,
    state: mx.array | None,
    weight: mx.array,
    mask: mx.array | None,
    kernel_size: int,
    *,
    dynamic: mx.array | None = None,
    num_heads: int = 1,
    lengths: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Single-token convolution and retained FP32 state, without input copies."""
    B, _, C = x.shape
    K = kernel_size
    # Shaped, cached placeholders let either specialization use strided loads
    # without allocating zero history/masks on every layer visit.
    empty = scalar(0.0).reshape(1, 1, 1)
    out, state = _short_convolution_kernel(
        inputs=[
            x,
            state if state is not None else empty,
            weight,
            dynamic if dynamic is not None else empty,
            mask if mask is not None else empty,
            lengths if lengths is not None else empty,
            scalar(math.sqrt((2 * K if dynamic is not None else K) + 1)),
        ],
        template=[
            ("T", x.dtype),
            ("W", weight.dtype),
            ("K", K),
            ("H", num_heads),
            ("DYNAMIC", dynamic is not None),
            ("HAS_STATE", state is not None),
            ("HAS_MASK", mask is not None),
            ("HAS_LENGTHS", lengths is not None),
        ],
        grid=(B * C, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape, (B, K - 1, C)],
        output_dtypes=[x.dtype, mx.float32],
    )
    return out, state


_STATIC_PREFILL_CONV_SOURCE = """
    #pragma clang fp contract(off)
    const int c = thread_position_in_grid.x;
    const int t = thread_position_in_grid.y;
    const int L = x_shape[1], C = x_shape[2];
    if (c >= C || t >= L + K - 1) return;

    if (t >= L) {
        // Copy the last K-1 rows, including old history for short chunks.
        const int p = t - (K - 1);
        next_state[(t - L) * C + c] = p >= 0
            ? float(x[p * x_strides[1] + c * x_strides[2]])
            : (HAS_STATE ? history[t * history_strides[1] + c * history_strides[2]]
                         : 0.0f);
        return;
    }

    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int p = t + j - (K - 1);
        const float sample = p >= 0
            ? float(x[p * x_strides[1] + c * x_strides[2]])
            : (HAS_STATE ? history[(t + j) * history_strides[1] + c * history_strides[2]]
                         : 0.0f);
        acc = metal::fma(float(W(sample)),
                         float(weight[c * weight_strides[0] + j * weight_strides[1]]),
                         acc);
    }
    // Match the static decode tap order and Conv1d's weight-dtype rounding.
    const float residual = float(x[t * x_strides[1] + c * x_strides[2]]);
    out[t * C + c] = T((float(W(acc)) + residual) / divisor);
"""

_STATIC_PREFILL_CONV_LOCK = Lock()
_STATIC_PREFILL_CONV_KERNELS: dict[
    tuple[mx.Dtype, mx.Dtype, int, bool], Callable[..., list[mx.array]] | None
] = {}


def _launch_static_prefill_conv(
    kernel: Callable[..., list[mx.array]],
    x: mx.array,
    state: mx.array | None,
    weight: mx.array,
    width: int,
) -> tuple[mx.array, mx.array]:
    _, length, channels = x.shape
    out, retained = kernel(
        inputs=[
            x,
            state if state is not None else scalar(0.0).reshape(1, 1, 1),
            weight,
            scalar(math.sqrt(width + 1)),
        ],
        template=[
            ("T", x.dtype),
            ("W", weight.dtype),
            ("K", width),
            ("HAS_STATE", state is not None),
        ],
        grid=(channels, length + width - 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape, (1, width - 1, channels)],
        output_dtypes=[x.dtype, mx.float32],
    )
    return out, retained


def _probe_static_prefill_conv(dtype, weight_dtype, width, has_state):
    try:
        kernel = mx.fast.metal_kernel(
            name="inkling2_static_prefill_conv",
            input_names=["x", "history", "weight", "divisor"],
            output_names=["out", "next_state"],
            source=_STATIC_PREFILL_CONV_SOURCE,
            ensure_row_contiguous=False,
            compile_options={"math_mode": "safe"},
        )
        x = mx.ones((1, 2, 32), dtype=dtype)
        weight = mx.ones((32, width, 1), dtype=weight_dtype)
        state = mx.zeros((1, width - 1, 32), dtype=mx.float32) if has_state else None
        mx.eval(*_launch_static_prefill_conv(kernel, x, state, weight, width))
        return kernel
    except Exception:
        return None


def static_short_convolution_prefill(
    x: mx.array, state: mx.array | None, weight: mx.array, width: int
) -> tuple[mx.array, mx.array] | None:
    """Fuse an unmasked single-sequence static Conv1d and its retained state."""
    batch, length, channels = x.shape
    dtypes = (mx.float32, mx.float16, mx.bfloat16)
    if (
        batch != 1
        or length < 2
        or channels < 2
        or not 2 <= width <= 5
        or x.dtype not in dtypes
        or weight.dtype not in dtypes
        or weight.shape != (channels, width, 1)
        or (
            state is not None
            and (state.shape != (1, width - 1, channels) or state.dtype != mx.float32)
        )
    ):
        return None
    variant = (x.dtype, weight.dtype, width, state is not None)
    if variant not in _STATIC_PREFILL_CONV_KERNELS:
        with _STATIC_PREFILL_CONV_LOCK:
            if variant not in _STATIC_PREFILL_CONV_KERNELS:
                _STATIC_PREFILL_CONV_KERNELS[variant] = _probe_static_prefill_conv(
                    *variant
                )
    kernel = _STATIC_PREFILL_CONV_KERNELS[variant]
    if kernel is None:
        return None
    try:
        return _launch_static_prefill_conv(kernel, x, state, weight, width)
    except Exception:
        with _STATIC_PREFILL_CONV_LOCK:
            _STATIC_PREFILL_CONV_KERNELS[variant] = None
        return None


# Four consecutive values per thread preserve the stock row reduction order.
_MESSAGE_NORM_SOURCE = """
    #pragma clang fp contract(off)
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float scratch[32];
    threadgroup float inv;
    for (uint side = 0; side < (OUTPUT ? 1 : 2); ++side) {
        float values[4];
        float sum = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            uint d = tid * 4 + j;
            values[j] = d >= D ? 0.0f : (side == 0
                ? float(x[d * x_strides[2]])
                : float(message[d * message_strides[2]]));
            sum = metal::fma(values[j], values[j], sum);
        }
        sum = simd_sum(sum);
        if (sg == 0) scratch[lane] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) scratch[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            sum = simd_sum(scratch[lane]);
            if (lane == 0) inv = metal::precise::rsqrt(sum / float(D) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 4; ++j) {
            uint d = tid * 4 + j;
            if (d >= D) continue;
            float n = side == 0 ? float(X(values[j] * inv))
                                : float(M(values[j] * inv));
            out[side * D + d] = O(OUTPUT ? n * float(weight[d * weight_strides[0]]) : n);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


@cache
def _get_message_norm(dim, output, input_dtype, dtype):
    # Metal builds lazily: validate this exact specialization before caching it.
    try:
        kernel = mx.fast.metal_kernel(
            name="inkling2_message_norm_decode",
            input_names=["x", "message", "weight", "eps"],
            output_names=["out"],
            source=_MESSAGE_NORM_SOURCE,
            ensure_row_contiguous=False,
            compile_options={"math_mode": "safe"},
        )
        x = mx.ones((1, 1, dim), dtype=input_dtype)
        threads = ((dim + 127) // 128) * 32
        mx.eval(
            *kernel(
                inputs=[x, x, mx.ones((dim,)), scalar(1e-6)],
                template=[
                    ("D", dim),
                    ("OUTPUT", output),
                    ("X", input_dtype),
                    ("M", input_dtype),
                    ("O", dtype),
                ],
                grid=(threads, 1, 1),
                threadgroup=(threads, 1, 1),
                output_shapes=[(1, 1, dim if output else 2 * dim)],
                output_dtypes=[dtype],
            )
        )
        return kernel
    except Exception:
        return None


def message_norm_decode(x, message, dtype, weight=None, eps=1e-6):
    """Normalize/concatenate controller inputs, or normalize/cast mixed output.

    Failures are detected by a one-time evaluated probe per kernel variant and
    guarded invocation. Real lazy output evaluation is intentionally not wrapped:
    decode evaluates asynchronously.
    """
    D = x.shape[-1]
    output = message is None
    supported = (mx.float32, mx.float16, mx.bfloat16)
    if (
        x.ndim != 3
        or x.shape[:2] != (1, 1)
        or not 0 < D <= 4096
        or x.dtype not in supported
        or dtype not in supported
        or (not output and (message.shape != x.shape or message.dtype != x.dtype))
        or (
            output
            and (
                x.dtype != mx.float32
                or weight is None
                or weight.shape != (D,)
                or weight.dtype != mx.float32
            )
        )
    ):
        return None
    kernel = _get_message_norm(D, output, x.dtype, dtype)
    if kernel is None:
        return None
    TG = ((D + 127) // 128) * 32
    try:
        return kernel(
            inputs=[
                x,
                x if output else message,
                scalar(1.0).reshape(1) if not output else weight,
                scalar(eps),
            ],
            template=[
                ("D", D),
                ("OUTPUT", output),
                ("X", x.dtype),
                ("M", x.dtype),
                ("O", dtype),
            ],
            grid=(TG, 1, 1),
            threadgroup=(TG, 1, 1),
            output_shapes=[x.shape if output else (1, 1, 2 * D)],
            output_dtypes=[dtype],
        )[0]
    except Exception:
        return None


# Decode clipping preserves MLX's separate FP32 product/sum and the token-dtype
# rounding before optional log scaling. For row-contiguous input, MLX's
# row_reduce_general_dispatch selects row_reduce_small at D <= 64, with no
# non-row reductions: thread_reduce adds consecutive FP32 squares serially.
# At D == 128, row_reduce_simple/looped read four consecutive values per lane
# then SIMD-sum (one 32-lane group). Column-contiguous storage differs; callers
# must establish the row layout before opting in, without evaluating metadata.
_ATTEND_CLIP_SOURCE = """
            const uint row = threadgroup_position_in_grid.x;
            const uint lane = thread_index_in_simdgroup;
            if (row >= 2 * HQ + HK) return;
            const bool isq = row < HQ;
            const bool isk = row >= HQ && row < HQ + HK;
            const uint h = isq ? row : (isk ? row - HQ : row - HQ - HK);
            const uint D = isq || isk ? DK : DR;
            const device T* x = isq ? q : (isk ? k : r);
            float vals[4], total = 0.0f;
            if (D <= 64) {
                if (lane == 0) {
                    for (uint d = 0; d < D; ++d) {
                        float s = isk ? 1.0f : (isq ? qs[h * D + d] : rs[h * D + d]);
                        float v = float(x[h * D + d]) * s;
                        total = total + v * v;
                    }
                }
                total = simd_broadcast(total, 0);
            } else {
                for (uint j = 0; j < 4; ++j) {
                    uint d = lane * 4 + j;
                    float s = isk ? 1.0f : qs[h * D + d];
                    vals[j] = float(x[h * D + d]) * s;
                    total = total + vals[j] * vals[j];
                }
                total = simd_sum(total);
            }
            float norm = metal::precise::sqrt(total);
            float ratio = (isk || isq ? qt : rt) / (norm + 1e-6f);
            float factor = metal::isnan(ratio) ? ratio : (ratio < 1.0f ? ratio : 1.0f);
            for (uint d = lane; d < D; d += 32) {
                float s = isk ? 1.0f : (isq ? qs[h * D + d] : rs[h * D + d]);
                T v = T((float(x[h * D + d]) * s) * factor);
                if (HAS_TAU && !isk) v = T(float(v) * tau[0]);
                if (isq) qo[h * D + d] = v;
                else if (isk) ko[h * D + d] = v;
                else ro[h * D + d] = v;
            }
        """


def _launch_attend_clip(kernel, q, k, r, qs, rs, qt, rt, tau):
    return kernel(
        inputs=[
            q,
            k,
            r,
            qs,
            rs,
            scalar(qt),
            scalar(rt),
            scalar(1.0).reshape(1) if tau is None else tau.reshape(1),
        ],
        template=[
            ("T", q.dtype),
            ("HQ", q.shape[2]),
            ("HK", k.shape[2]),
            ("DK", q.shape[-1]),
            ("DR", r.shape[-1]),
            ("HAS_TAU", tau is not None),
        ],
        grid=((2 * q.shape[2] + k.shape[2]) * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape, k.shape, r.shape],
        output_dtypes=[q.dtype, k.dtype, r.dtype],
    )


_ATTEND_CLIP_LOCK = threading.Lock()
_ATTEND_CLIP_CACHE: dict[tuple, Callable | None] = {}


def _get_attend_clip(*variant):
    if variant not in _ATTEND_CLIP_CACHE:
        with _ATTEND_CLIP_LOCK:
            if variant not in _ATTEND_CLIP_CACHE:
                _ATTEND_CLIP_CACHE[variant] = _probe_attend_clip(*variant)
    return _ATTEND_CLIP_CACHE[variant]


def _probe_attend_clip(hq, hk, dk, dr, dtype, qs_dtype, rs_dtype, has_tau):
    try:
        kernel = mx.fast.metal_kernel(
            name="inkling2_attend_clip_decode",
            input_names=["q", "k", "r", "qs", "rs", "qt", "rt", "tau"],
            output_names=["qo", "ko", "ro"],
            header="#pragma clang fp contract(off)\n",
            source=_ATTEND_CLIP_SOURCE,
            ensure_row_contiguous=True,
            compile_options={"math_mode": "safe"},
        )
        mx.eval(
            *_launch_attend_clip(
                kernel,
                mx.ones((1, 1, hq, dk), dtype=dtype),
                mx.ones((1, 1, hk, dk), dtype=dtype),
                mx.ones((1, 1, hq, dr), dtype=dtype),
                mx.ones((hq, dk), dtype=qs_dtype),
                mx.ones((hq, dr), dtype=rs_dtype),
                1.0,
                1.0,
                mx.ones((1,)) if has_tau else None,
            )
        )
        return kernel
    except Exception:
        return None


def attend_clip_decode(q, k, r, qs, rs, qt, rt, tau, *, row_contiguous=False):
    """Clip Q/K/relative states and optionally apply log scaling, or return None.

    A one-time evaluated probe and guarded invocation cache unavailability per
    kernel variant. Real lazy output evaluation is not wrapped.

    Only known row-contiguous producers may opt in. MLX has no unevaluated
    Python stride accessor; copying an arbitrary layout here would change the
    reference reduction order. Unproven layouts must use the existing path.
    """
    supported = (mx.float32, mx.float16, mx.bfloat16)
    if (
        not row_contiguous
        or any(x is None for x in (q, k, r, qs, rs, qt, rt))
        or not all(x.ndim == 4 and x.shape[:2] == (1, 1) for x in (q, k, r))
        or not q.dtype == k.dtype == r.dtype
        or q.dtype not in supported
        or not 0 < q.shape[2] <= 128
        or not 0 < k.shape[2] <= 128
        or q.shape[2] != r.shape[2]
        or q.shape[-1] != k.shape[-1]
        or q.shape[-1] not in (4, 16, 32, 64, 128)
        or r.shape[-1] not in (4, 16, 32, 64)
        or qs.shape != q.shape[2:]
        or rs.shape != r.shape[2:]
        or qs.dtype not in supported
        or rs.dtype not in supported
        or (tau is not None and (tau.size != 1 or tau.dtype != mx.float32))
    ):
        return None
    variant = (
        q.shape[2],
        k.shape[2],
        q.shape[-1],
        r.shape[-1],
        q.dtype,
        qs.dtype,
        rs.dtype,
        tau is not None,
    )
    kernel = _get_attend_clip(*variant)
    if kernel is None:
        return None
    try:
        return _launch_attend_clip(kernel, q, k, r, qs, rs, qt, rt, tau)
    except Exception:
        with _ATTEND_CLIP_LOCK:
            _ATTEND_CLIP_CACHE[variant] = None
        return None


# One SIMD group computes both low-rank expansion dot products for a channel.
# The projection results and mixing stay FP32, matching the controller's eager
# up projections. No normalized input or learned weight is captured or cached.
_MESSAGE_MIX_SOURCE = """
    #pragma clang fp contract(off)
    const uint lane = thread_index_in_simdgroup;
    const uint i = thread_position_in_grid.x / 32;
    const uint b = i / D;
    const uint d = i % D;
    if (b >= x_shape[0]) return;
    float f = 0.0f, g = 0.0f;
    for (uint r = lane; r < RANK; r += 32) {
        const float s = float(low[b * low_strides[0] + r * low_strides[1]]);
        f = metal::fma(s, float(forget[d * forget_strides[0] + r * forget_strides[1]]), f);
        g = metal::fma(s, float(gain[d * gain_strides[0] + r * gain_strides[1]]), g);
    }
    f = simd_sum(f);
    g = simd_sum(g);
    if (lane == 0) {
        const float a = (1.0f - metal::precise::tanh(f)) * float(x[b * x_strides[0] + d * x_strides[1]]);
        const float m = metal::precise::tanh(g) * float(message[b * message_strides[0] + d * message_strides[1]]);
        out[i] = a + m;
    }
"""

_message_mix_kernel = cast(
    Callable[..., list[mx.array]],
    mx.fast.metal_kernel(
        name="inkling2_message_mix_decode",
        input_names=["x", "message", "low", "forget", "gain"],
        output_names=["out"],
        source=_MESSAGE_MIX_SOURCE,
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
    ),
)


def message_mix_decode(x, message, low, forget, gain):
    D = x.shape[-1]
    return _message_mix_kernel(
        inputs=[
            x.reshape(-1, D),
            message.reshape(-1, D),
            low.reshape(x.shape[0], -1),
            forget,
            gain,
        ],
        template=[("D", D), ("RANK", low.shape[-1])],
        grid=(x.size * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float32],
    )[0]


_DECODE_MASK_SOURCE = """
    const int B = sizes[0];
    const int S = sizes[1];
    const uint i = thread_position_in_grid.x;
    if (i >= B * H * S) return;
    const int k = i % S;
    const int h = (i / S) % H;
    const int b = i / (S * H);
    const int end = ends[(ends_shape[0] == 1 ? 0 : b) * ends_strides[0]];
    const int shifted = ROTATING ? ((k - int(index) % S + S) % S) : k;
    const int pos = end - S + shifted;
    const int distance = S - 1 - shifted;
    float v = -INFINITY;
    if (pos >= 0 && (WINDOW == 0 || distance < WINDOW)) {
        v = distance < R ? float(bias[b * bias_strides[0] + h * bias_strides[2]
                                     + distance * bias_strides[3]]) : 0.0f;
    }
    out[i] = T(v);
"""

_decode_mask_kernel = cast(
    Callable[..., list[mx.array]],
    mx.fast.metal_kernel(
        name="inkling2_attention_mask_decode",
        input_names=["bias", "ends", "index", "sizes"],
        output_names=["out"],
        source=_DECODE_MASK_SOURCE,
        ensure_row_contiguous=False,
    ),
)


def attention_mask_decode(bias, end, index, size, window, dtype, *, rotating):
    B, _, H, R = bias.shape
    return _decode_mask_kernel(
        inputs=[
            bias,
            (end if isinstance(end, mx.array) else scalar(end, mx.int32)).reshape(-1),
            scalar(index, mx.int32),
            mx.array([B, size], dtype=mx.int32),
        ],
        template=[
            ("T", dtype),
            ("H", H),
            ("R", R),
            ("WINDOW", window),
            ("ROTATING", rotating),
        ],
        grid=(B * H * size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, H, 1, size)],
        output_dtypes=[dtype],
    )[0]


_ROUTE_WEIGHTS_SOURCE = """
    #pragma clang fp contract(off)
    const uint row = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    float total = 0.0f;
    for (uint j = lane; j < K; j += 32) {
        total += scores[row * scores_strides[0]
                        + indices[row * indices_strides[0] + j * indices_strides[1]] * scores_strides[1]];
    }
    total = simd_sum(total) + 1e-20f;
    for (uint j = lane; j < K; j += 32) {
        const float s = scores[row * scores_strides[0]
                        + indices[row * indices_strides[0] + j * indices_strides[1]] * scores_strides[1]];
        out[row * K + j] = (s / total) * route_scale;
    }
"""

_route_weights_kernel = cast(
    Callable[..., list[mx.array]],
    mx.fast.metal_kernel(
        name="inkling2_route_weights_decode",
        input_names=["scores", "indices", "route_scale"],
        output_names=["out"],
        source=_ROUTE_WEIGHTS_SOURCE,
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
    ),
)


def route_weights_decode(scores, indices, route_scale):
    K = indices.shape[-1]
    return _route_weights_kernel(
        inputs=[
            scores.reshape(-1, scores.shape[-1]),
            indices.reshape(-1, K),
            scalar(route_scale),
        ],
        template=[("K", K)],
        grid=(scores.shape[0] * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[indices.shape],
        output_dtypes=[scores.dtype],
    )[0]


_route_topk_lock = Lock()
_route_topk_kernels: dict[tuple[int, int], Callable[..., list[mx.array]] | None] = {}


def _route_topk(n, k):
    key = (n, k)
    if key not in _route_topk_kernels:
        with _route_topk_lock:
            if key not in _route_topk_kernels:
                _route_topk_kernels[key] = _build_route_topk(n, k)
    return _route_topk_kernels[key]


def _build_route_topk(n, k):
    try:
        kernel = mx.fast.metal_kernel(
            name="inkling2_route_topk_decode",
            input_names=["logits", "bias", "scale"],
            output_names=["indices", "weights"],
            source="""
                #pragma clang fp contract(off)
                const uint tid = thread_position_in_threadgroup.x;
                const uint lane = thread_index_in_simdgroup;
                threadgroup float scores[N], order[N];
                threadgroup uint picked[K];
                // Initialize threadgroup picks; unique ranks write each output
                // index exactly once, including NaNs tied by input order.
                if (tid < K) {
                    picked[tid] = tid;
                }
                if (tid < N) {
                    float x = logits[tid];
                    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
                    scores[tid] = x < 0.0f ? y : 1.0f - y;
                    order[tid] = -(scores[tid] + bias[tid]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < N) {
                    uint rank = 0;
                    const float a = order[tid];
                    const bool an = metal::isnan(a);
                    for (uint j = 0; j < N; ++j) {
                        const float b = order[j];
                        const bool bn = metal::isnan(b);
                        // Stock ascending sort puts NaNs last, preserving
                        // input order among NaNs and other equal values.
                        const bool less = (!bn && an) || (!an && !bn && b < a);
                        const bool equal = a == b || (an && bn);
                        rank += less || (equal && j < tid);
                    }
                    if (rank < K) {
                        picked[rank] = tid;
                        indices[rank] = tid;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Match main's existing normalization kernel: lane-strided
                // FP32 accumulation, then SIMD sum (not the plain-op order).
                if (tid < 32) {
                    float total = 0.0f;
                    for (uint j = lane; j < K; j += 32)
                        total += scores[picked[j]];
                    total = simd_sum(total) + 1e-20f;
                    for (uint j = lane; j < K; j += 32)
                        weights[j] = (scores[picked[j]] / total) * scale[0];
                }
            """,
            ensure_row_contiguous=True,
            compile_options={"math_mode": "safe"},
        )
        return _probe_metal(
            kernel,
            inputs=[mx.zeros((1, 1, n)), mx.zeros((n,)), scalar(1.0).reshape(1)],
            template=[("N", n), ("K", k)],
            grid=(128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 1, k)] * 2,
            output_dtypes=[mx.uint32, mx.float32],
        )
    except Exception:
        # Cache unavailability as well, so decode permanently uses the stock path.
        return None


def route_topk_decode(
    logits: mx.array, bias: mx.array, k: int, scale: float
) -> tuple[mx.array, mx.array] | None:
    """Single-row FP32 scoring, stable NaNs-last selection, and normalization.

    Finite-input outputs are bit-identical to the existing select+normalize
    decode kernels, and within FP32 tolerance of the plain-op path. The decode
    kernels use lane-strided accumulation and SIMD reduction; the plain-op
    path uses a different sum order, so plain-op bit parity is not guaranteed.

    Fallback covers a one-time evaluated probe per (expert count, top-k)
    variant and guarded invocation; either failure disables that variant.
    Real lazy output evaluation is intentionally not wrapped.
    """
    if logits is None or bias is None or logits.ndim != 3:
        return None
    n = logits.shape[-1]
    if not (
        logits.shape == (1, 1, n)
        and bias.shape == (n,)
        and logits.dtype == bias.dtype == mx.float32
        and 1 <= k <= n <= 128
    ):
        return None
    kernel = _route_topk(n, k)
    if kernel is None:
        return None
    try:
        indices, weights = kernel(
            inputs=[logits, bias, scalar(scale).reshape(1)],
            template=[("N", n), ("K", k)],
            grid=(128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 1, k)] * 2,
            output_dtypes=[mx.uint32, mx.float32],
        )
    except Exception:
        with _route_topk_lock:
            _route_topk_kernels[n, k] = None
        return None
    return indices, weights


# Attention of learned queries over the depth sources of each token, in one
# kernel.
_DEPTH_ATTENTION_SOURCE = """
    constexpr int N = K + 1;
    uint row = threadgroup_position_in_grid.x;
    uint rows = threadgroups_per_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    float acc[N * Q];
    for (int i = 0; i < N * Q; i++) {
        acc[i] = 0.0f;
    }
    for (int d = tid; d < D; d += TG) {
        float x[N];
        for (int i = 0; i < K; i++) {
            x[i] = blocks[(size_t(i) * rows + row) * D + d];
        }
        x[K] = partial[size_t(row) * D + d];
        for (int j = 0; j < Q; j++) {
            float qv = queries[j * D + d];
            for (int i = 0; i < N; i++) {
                acc[i * Q + j] += x[i] * qv;
            }
        }
    }

    threadgroup float buf[N * Q][TG / 32];
    for (int i = 0; i < N * Q; i++) {
        float v = simd_sum(acc[i]);
        if (lane == 0) {
            buf[i][sg] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[N * Q];
    for (int i = 0; i < N * Q; i++) {
        float t = 0.0f;
        for (int s = 0; s < TG / 32; s++) {
            t += buf[i][s];
        }
        w[i] = t * scale;
    }
    for (int j = 0; j < Q; j++) {
        float m = -INFINITY;
        for (int i = 0; i < N; i++) {
            m = max(m, w[i * Q + j]);
        }
        float z = 0.0f;
        for (int i = 0; i < N; i++) {
            w[i * Q + j] = metal::exp(w[i * Q + j] - m);
            z += w[i * Q + j];
        }
        for (int i = 0; i < N; i++) {
            w[i * Q + j] /= z;
        }
    }

    for (int d = tid; d < D; d += TG) {
        float x[N];
        for (int i = 0; i < K; i++) {
            x[i] = blocks[(size_t(i) * rows + row) * D + d];
        }
        x[K] = partial[size_t(row) * D + d];
        for (int j = 0; j < Q; j++) {
            float o = 0.0f;
            for (int i = 0; i < N; i++) {
                o += w[i * Q + j] * x[i];
            }
            out[(size_t(row) * Q + j) * D + d] = o;
        }
    }
"""

_depth_attention_kernel = cast(
    Callable[..., list[mx.array]],
    mx.fast.metal_kernel(
        name="depth_attention",
        input_names=["blocks", "partial", "queries", "scale"],
        output_names=["out"],
        source=_DEPTH_ATTENTION_SOURCE,
    ),
)


def depth_attention(
    blocks: mx.array, partial: mx.array, queries: mx.array, *, scale: float
) -> mx.array:
    """blocks: (K, ..., D) and partial: (..., D), float32, also the values.
    queries: float32 (Q, D). Returns (..., Q, D)."""
    D = partial.shape[-1]
    Q = queries.shape[0]
    TG = row_threads(D)
    return _depth_attention_kernel(
        inputs=[blocks, partial, queries, scalar(scale)],
        template=[("K", blocks.shape[0]), ("D", D), ("Q", Q), ("TG", TG)],
        grid=(partial.size // D * TG, 1, 1),
        threadgroup=(TG, 1, 1),
        output_shapes=[partial.shape[:-1] + (Q, D)],
        output_dtypes=[mx.float32],
    )[0]


# Causal flash attention with a relative position bias and a sink logit per
# query.
# Queries per threadgroup, 8 for each of its 4 simdgroups.
_BQ = 32

_TG = 128

# The online softmax of each row starts from its sink logit, so the zero-value
# sink needs no key.
_RELATIVE_ATTENTION_SOURCE = """
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int BK = 16;
    constexpr int LDK = BK + 8;
    constexpr int LDV = D + 8;
    const int L = sizes[0];
    const int S = sizes[1];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int batch = threadgroup_position_in_grid.z;
    const int head = threadgroup_position_in_grid.y;
    const int kv_head = head / (HQ / HKV);
    const int q0 = threadgroup_position_in_grid.x * BQ;
    const int start = key_start[batch];
    const float qscale = scale * LOG2E;

    // The lane holds row fm and columns fn, fn + 1 of each 8x8 fragment.
    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + int(sg) * 8 + fm;
    const bool row_ok = row < L;
    const int diag = S - L + row;

    // q and k are clipped and v has unit RMS, so half holds them.
    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];

    simdgroup_half8x8 q_frag[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        half2 qv = half2(0.0h);
        if (row_ok) {
            const device T* qp = q + batch * q_strides[0] + head * q_strides[1]
                + row * q_strides[2] + db * 8 + fn;
            qv = half2(float(qp[0]), float(qp[1]));
        }
        q_frag[db].thread_elements()[0] = qv.x;
        q_frag[db].thread_elements()[1] = qv.y;
    }
    simdgroup_float8x8 acc[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float row_max = row_ok ? float(sinks[(batch * L + row) * HQ + head]) * LOG2E : 0.0f;
    float row_sum = 1.0f;
    const int bias_row = batch * L + (row_ok ? row : 0);
    const device T* bias = rel + (size_t(bias_row) * HQ + head) * R;

    const int first_diag = S - L + q0;
    const int last_diag = S - L + min(q0 + BQ, L) - 1;
    int first_key = WINDOW > 0 ? max(0, first_diag - WINDOW + 1) : 0;
    first_key = max(first_key, start);
    const device T* k_head = k + batch * k_strides[0] + kv_head * k_strides[1];
    const device T* v_head = v + batch * v_strides[0] + kv_head * v_strides[1];

    for (int k0 = first_key / BK * BK; k0 <= last_diag; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = tid; c < BK * D / 8; c += TG) {
            const int r = c / (D / 8);
            const int col = (c % (D / 8)) * 8;
            const int key = k0 + r;
            vec<T, 4> kv[2] = {vec<T, 4>(0), vec<T, 4>(0)};
            vec<T, 4> vv[2] = {vec<T, 4>(0), vec<T, 4>(0)};
            if (key < S) {
                auto kp = (const device vec<T, 4>*)(k_head + key * k_strides[2] + col);
                auto vp = (const device vec<T, 4>*)(v_head + key * v_strides[2] + col);
                kv[0] = kp[0];
                kv[1] = kp[1];
                vv[0] = vp[0];
                vv[1] = vp[1];
            }
            for (int j = 0; j < 8; ++j) {
                Ks[(col + j) * LDK + r] = half(float(kv[j / 4][j % 4]));
                Vs[r * LDV + col + j] = half(float(vv[j / 4][j % 4]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + int(sg) * 8 >= L) {
            continue;
        }

        simdgroup_float8x8 scores[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            scores[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, Ks + db * 8 * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
            }
        }

        float tile_max = -INFINITY;
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const int key = k0 + kb * 8 + fn + e;
                const int d = diag - key;
                const bool visible = row_ok && d >= 0 && key >= start
                    && (WINDOW == 0 || d < WINDOW);
                float s = -INFINITY;
                if (visible) {
                    s = scores[kb].thread_elements()[e] * qscale;
                    if (d < R) {
                        s += float(bias[d]) * LOG2E;
                    }
                }
                scores[kb].thread_elements()[e] = s;
                tile_max = max(tile_max, s);
            }
        }
        // The 4 lanes of a row are lane ^ 1 and lane ^ 8 apart.
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
        const float new_max = max(row_max, tile_max);
        const float factor = fast::exp2(row_max - new_max);
        float tile_sum = 0.0f;
        simdgroup_half8x8 probs[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const float p = fast::exp2(scores[kb].thread_elements()[e] - new_max);
                probs[kb].thread_elements()[e] = half(p);
                tile_sum += p;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;
        for (int db = 0; db < D / 8; ++db) {
            acc[db].thread_elements()[0] *= factor;
            acc[db].thread_elements()[1] *= factor;
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, Vs + kb * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(acc[db], probs[kb], v_frag, acc[db]);
            }
        }
    }

    if (row_ok) {
        device T* op = out + (size_t(batch * L + row) * HQ + head) * D;
        for (int db = 0; db < D / 8; ++db) {
            op[db * 8 + fn] = T(acc[db].thread_elements()[0] / row_sum);
            op[db * 8 + fn + 1] = T(acc[db].thread_elements()[1] / row_sum);
        }
    }
"""

_relative_attention_kernel = cast(
    Callable[..., list[mx.array]],
    mx.fast.metal_kernel(
        name="relative_attention",
        input_names=["q", "k", "v", "rel", "sinks", "key_start", "sizes", "scale"],
        output_names=["out"],
        source=_RELATIVE_ATTENTION_SOURCE,
        ensure_row_contiguous=False,
    ),
)


def relative_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    rel: mx.array,
    sinks: mx.array,
    *,
    scale: float,
    window: int,
    key_start: mx.array,
) -> mx.array:
    """q: (B, Hq, L, D), k and v: (B, Hkv, S, D), all bfloat16, with the queries
    at the last L keys. rel: (B, L, Hq, R), the bias at distances below R.
    sinks: (B, L, Hq). key_start: (B,), the first key of each row. Returns
    (B, L, Hq, D)."""
    B, Hq, L, D = q.shape
    Hkv, S = k.shape[1], k.shape[2]
    if L > 1 and D == 128 and q.dtype == mx.bfloat16:
        from rapid_mlx.models.inkling2.relative_attention_nax import (
            try_relative_attention,
        )

        out = try_relative_attention(
            q, k, v, rel, sinks, scale=scale, window=window, key_start=key_start
        )
        if out is not None:
            return out
    return _relative_attention_kernel(
        inputs=[
            q,
            k,
            v,
            mx.contiguous(rel),
            mx.contiguous(sinks.astype(mx.float32)),
            mx.contiguous(key_start.astype(mx.int32)),
            mx.array([L, S], dtype=mx.int32),
            scalar(scale),
        ],
        template=[
            ("T", q.dtype),
            ("D", D),
            ("HQ", Hq),
            ("HKV", Hkv),
            ("R", rel.shape[-1]),
            ("WINDOW", window),
            ("BQ", _BQ),
            ("TG", _TG),
        ],
        grid=((L + _BQ - 1) // _BQ * _TG, Hq, B),
        threadgroup=(_TG, 1, 1),
        output_shapes=[(B, L, Hq, D)],
        output_dtypes=[q.dtype],
    )[0]


_LOOP_BF16_HDR = "#pragma clang fp contract(off)\ninline float4 unpack_bf16(uint2 v) { return as_type<float4>(uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u)); }\n"
_LOOP_SRCS = (
    "uint t = thread_position_in_threadgroup.x, lane = t % 32, sg = t / 32, i = threadgroup_position_in_grid.y, r = threadgroup_position_in_grid.x; constexpr uint C = (H + 511) / 512; float4 xv[C], mv[C]; float xx = 0, mm = 0; threadgroup float sx[4], sm[4], sa[4]; for (uint c = 0; c < C; ++c) { uint d = 4 * (t + 128 * c); xv[c] = d < H ? ((const device float4*)x)[(XQ ? i * H : 0) / 4 + d / 4] : float4(0); mv[c] = d < H ? ((const device float4*)m)[(M0 + i) * H / 4 + d / 4] : float4(0); for (uint j = 0; j < 4; ++j) { xx = metal::fma(xv[c][j], xv[c][j], xx); mm = metal::fma(mv[c][j], mv[c][j], mm); } } xx = simd_sum(xx); mm = simd_sum(mm); if (lane == 0) { sx[sg] = xx; sm[sg] = mm; } threadgroup_barrier(mem_flags::mem_threadgroup); float ix = metal::rsqrt((sx[0] + sx[1] + sx[2] + sx[3]) / H + 1e-6f), im = metal::rsqrt((sm[0] + sm[1] + sm[2] + sm[3]) / H + 1e-6f), acc = 0; const device uint2* dxp = (const device uint2*)down_t + ((i * 2) * R + r) * H / 4; const device uint2* dmp = dxp + R * H / 4; for (uint c = 0; c < C; ++c) { uint idx = t + 128 * c; if (idx * 4 < H) { float4 wx = unpack_bf16(dxp[idx]), wm = unpack_bf16(dmp[idx]), vx = xv[c] * ix, vm = mv[c] * im; for (uint j = 0; j < 4; ++j) { acc = metal::fma(float(bfloat16_t(vx[j])), wx[j], acc); acc = metal::fma(float(bfloat16_t(vm[j])), wm[j], acc); } } } acc = simd_sum(acc); if (lane == 0) sa[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup); if (t == 0) low[i * R + r] = float(bfloat16_t(sa[0] + sa[1] + sa[2] + sa[3]));",
    "uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, i = threadgroup_position_in_grid.y, base = threadgroup_position_in_grid.x * 16 + sg * 4; for (uint c = 0; c < 4; ++c) { float forget = 0, gain = 0; const device uint* w = (const device uint*)gf_t + (i * H + base + c) * R; for (uint rs = 0; rs < R / 64; ++rs) { uint r0 = rs * 64 + lane, f = w[rs * 32 + lane], g = w[R / 2 + rs * 32 + lane]; float lo = low[i * R + r0], hi = low[i * R + r0 + 32]; forget = metal::fma(lo, as_type<float>(f << 16), forget); forget = metal::fma(hi, as_type<float>(f & 0xffff0000u), forget); gain = metal::fma(lo, as_type<float>(g << 16), gain); gain = metal::fma(hi, as_type<float>(g & 0xffff0000u), gain); } forget = simd_sum(forget); gain = simd_sum(gain); if (lane == 0) { gates[i * 2 * H + base + c] = forget; gates[i * 2 * H + H + base + c] = gain; } }",
    "uint t = thread_position_in_threadgroup.x, lane = t % 32, sg = t / 32, i = threadgroup_position_in_grid.y; float4 v = float4(0); float sum = 0; threadgroup float buf[32]; threadgroup float inv_s; if (sg == 0) buf[lane] = 0; if (t * 4 < H) for (uint j = 0; j < 4; ++j) { uint d = t * 4 + j; v[j] = (1.f - metal::precise::tanh(gates[i * 2 * H + d])) * x[(XQ ? i * H : 0) + d] + metal::precise::tanh(gates[i * 2 * H + H + d]) * m[(M0 + i) * H + d]; sum = metal::fma(v[j], v[j], sum); } sum = simd_sum(sum); threadgroup_barrier(mem_flags::mem_threadgroup); if (lane == 0) buf[sg] = sum; threadgroup_barrier(mem_flags::mem_threadgroup); if (sg == 0) { float s = simd_sum(buf[lane]); if (lane == 0) inv_s = metal::precise::rsqrt(s / H + eps); } threadgroup_barrier(mem_flags::mem_threadgroup); if (t * 4 < H) for (uint j = 0; j < 4; ++j) out[i * H + t * 4 + j] = O(v[j] * inv_s * norm_w[(NW ? i * H : 0) + t * 4 + j]);",
)


@cache
def _loop_bf16_ready(kind, tmpl, shapes, dtypes, grid, tg, out_shape, out_dtype):
    try:
        ins = ("x m down_t", "low gf_t", "gates x m norm_w eps")[kind].split()
        nm, out = (("down_bf16", "low"), ("gates_bf16", "gates"), ("out", "out"))[kind]
        kw = dict(input_names=ins, output_names=[out], source=_LOOP_SRCS[kind])
        kw.update(header=_LOOP_BF16_HDR, ensure_row_contiguous=True)
        k = mx.fast.metal_kernel(name=f"inkling2_loop_{nm}_decode", **kw)
        run = dict(template=list(tmpl), grid=grid, threadgroup=tg)
        run.update(output_shapes=[out_shape], output_dtypes=[out_dtype])
        zs = [mx.zeros(s, d) for s, d in zip(shapes, dtypes)]
        return _probe_metal(k, inputs=zs, **run)
    except Exception:
        return None


def loop_message_bf16_decode(x, m, down_t, gf_t, nw, m0, eps, dt) -> mx.array | None:
    try:
        n, two, r, h = down_t.shape
        ok = 0 < h <= 4096 and h % 128 == 0 and r > 0 and r % 64 == 0 and two == 2
        ok = ok and 0 <= m0 < m0 + n <= 4 and x.shape in ((1, 1, 1, h), (1, 1, n, h))
        ok = ok and m.shape == (1, 1, 4, h) and gf_t.shape == (n, h, 2, r)
        ok = ok and nw.shape in ((1, h), (n, h)) and x.dtype == m.dtype == mx.float32
        ok = ok and nw.dtype == mx.float32 and down_t.dtype == gf_t.dtype == mx.bfloat16
        if not ok or dt not in (mx.bfloat16, mx.float16, mx.float32):
            return None
        b = (("H", h), ("M0", m0), ("XQ", x.shape[2] > 1))
        tgr = (((h + 3) // 4 + 31) // 32) * 32
        t2 = b + (("NW", nw.shape[0] > 1), ("TGR", tgr), ("O", dt))
        tmpls = (b + (("R", r),), (("H", h), ("R", r)), t2)
        grids = ((r * 128, n, 1), ((h // 16) * 128, n, 1), (tgr, n, 1))
        tgs = ((128, 1, 1), (128, 1, 1), (tgr, 1, 1))
        shs = ((n, 1, r), (n, 1, 2 * h), (n, 1, 1, h))
        out = None
        for i in range(3):
            ins = ([x, m, down_t], [out, gf_t], [out, x, m, nw, scalar(eps)])[i]
            od = dt if i == 2 else mx.float32
            sh, tp = tuple(a.shape for a in ins), tuple(a.dtype for a in ins)
            k = _loop_bf16_ready(i, tmpls[i], sh, tp, grids[i], tgs[i], shs[i], od)
            if k is None:
                return None
            kw = dict(template=list(tmpls[i]), grid=grids[i], threadgroup=tgs[i])
            out = k(inputs=ins, output_shapes=[shs[i]], output_dtypes=[od], **kw)[0]
        return out
    except Exception:
        return None
