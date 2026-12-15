# Copyright © 2025-2026 Apple Inc.
# SPDX-License-Identifier: MIT
# Dot grouping and lane ownership adapted from MLX's fp_quantized.h (v0.32.5).
"""Single-token routed NVFP4 projections matching the stock FP32 reduction.

Fallback detects failures in the one-time evaluated probe per kernel variant
and in guarded invocation. Evaluation of real lazy outputs is intentionally
not wrapped because decode evaluates asynchronously.
"""

from functools import cache
from types import SimpleNamespace

import mlx.core as mx

_HEADER = """
// Stock's precompiled kernels use -fno-fast-math. Safe runtime math alone
// still permits contracting sum += scale * dot into a differently rounded FMA.
#pragma clang fp contract(off)
inline float fp4(uint c) {
    half converted = as_type<half>(ushort((c & 7) << 9));
    converted *= 16384.0h;
    return float((c & 8) ? -converted : converted);
}
inline float scale8(uint s) {
    uint v = s & 127;
    uint u = (v << 7) | (((v + 1) >> 7) << 14) | ((s & 128) << 8);
    return float(as_type<half>(ushort(u)) * 256.0h);
}
"""

_SOURCE = """
    uint lane = thread_position_in_threadgroup.x;
    uint row = thread_position_in_grid.y * R;
    uint k = thread_position_in_grid.z;
    if (row >= M) return;
    // Preserve signed-32 normalization without a separate array cast/launch.
    uint expert = uint(clamp(int(idx[k]), 0, w_shape[0] - 1));
    uint wb = (expert * M + row) * (N / 8);
    uint sb = (expert * M + row) * (N / 16);
    uint xb = SHARED ? 0 : k * N;
    float sums[R] = {0};
    // gather_qmv_fast owns 16 values/lane in 512-value blocks; gather_qmv
    // owns 8 in 256-value blocks. Here N is K and M is the output width;
    // only the former requires K % 512 == 0 and output width % 8 == 0.
    constexpr uint words = (N % 512 == 0 && M % 8 == 0) ? 2 : 1;
    const device ushort* wp[R]; const device uchar* sp[R];
    for (uint r = 0; r < R; ++r) {
        wp[r] = (const device ushort*)(w + wb + r * (N / 8) + lane * words);
        sp[r] = scales + sb + r * (N / 16) + lane * words / 2;
    }
    const device auto* xp = x + xb + lane * words * 8;
    for (uint q = lane * words; q < N / 8; q += 32 * words) {
        float xv[8 * words];
        for (uint j = 0; j < 8 * words; ++j) xv[j] = float(xp[j]);
        for (uint r = 0; r < R; ++r) {
        float dot = 0;
        const device ushort* ws = wp[r];
        // qdot adds left-associated quads, then scales the partial dot.
        for (uint i = 0; i < 2 * words; ++i) {
            uint a = ws[i];
            uint xi = 4 * i;
            dot += (float(xv[xi]) * fp4(a & 15)
                + float(xv[xi + 1]) * fp4((a >> 4) & 15)
                + float(xv[xi + 2]) * fp4((a >> 8) & 15)
                + float(xv[xi + 3]) * fp4((a >> 12) & 15));
        }
        // For K % 16 == 0, every active tail lane owns all eight values.
        sums[r] += scale8(*sp[r]) * dot;
        wp[r] += 64 * words; sp[r] += 16 * words;
        }
        xp += 256 * words;
    }
    for (uint r = 0; r < R; ++r) {
    float sum = simd_sum(sums[r]);
    // Tensor scaling stays in FP32 until the sole output rounding.
    if (HAS_SCALE) sum *= float(global_scale[expert]) / 2688.f;
    if (lane == 0) out[k * M + row + r] = bfloat16_t(sum);
    }
"""


@cache
def _get_kernel(n=16, rows=32, shared=True, has_scale=True, index_dtype=mx.int32):
    try:
        kernel = mx.fast.metal_kernel(
            name="inkling2_nvfp4_decode",
            input_names=["x", "w", "scales", "idx", "global_scale"],
            output_names=["out"],
            header=_HEADER,
            source=_SOURCE,
        )
        # Metal compilation is lazy: probe this specialization before
        # caching success, without evaluating or changing the caller's inputs.
        mx.eval(
            kernel(
                inputs=[
                    mx.zeros((1, 1, n), mx.bfloat16),
                    mx.zeros((1, rows, n // 8), mx.uint32),
                    mx.zeros((1, rows, n // 16), mx.uint8),
                    mx.zeros((1,), index_dtype),
                    mx.full((1,), 2688.0, mx.float32)
                    if has_scale
                    else mx.zeros((1, rows, n // 16), mx.uint8),
                ],
                template=[
                    ("N", n),
                    ("M", rows),
                    ("R", 4 if rows % 8 == 0 else 1),
                    ("SHARED", shared),
                    ("HAS_SCALE", has_scale),
                ],
                grid=(32, rows // 4 if rows % 8 == 0 else rows, 1),
                threadgroup=(32, 2 if rows % 8 == 0 else 16, 1),
                output_shapes=[(1, 1, rows)],
                output_dtypes=[mx.bfloat16],
            )[0]
        )
        return kernel
    except Exception:
        # Cache failure too, so unsupported runtimes keep the stock path.
        return None


def prepare(x, w, indices, global_scale):
    """Resolve the evaluated specialization and immutable launch metadata once."""
    rows, n, p = w.shape[1], x.shape[-1], indices.size
    shared, has_scale = x.shape[-3] == 1, global_scale is not None
    shape = (1,) * max(x.ndim - 3, indices.ndim - 1) + (p, 1, rows)
    return SimpleNamespace(
        x_shape=x.shape,
        indices_shape=indices.shape,
        index_dtype=indices.dtype,
        has_scale=has_scale,
        kernel=_get_kernel(n, rows, shared, has_scale, indices.dtype),
        kwargs=dict(
            template=[
                ("N", n),
                ("M", rows),
                ("R", 4 if rows % 8 == 0 else 1),
                ("SHARED", shared),
                ("HAS_SCALE", has_scale),
            ],
            grid=(32, rows // 4 if rows % 8 == 0 else rows, p),
            threadgroup=(32, 2 if rows % 8 == 0 else 16, 1),
            output_shapes=[shape],
            output_dtypes=[mx.bfloat16],
        ),
    )


def project(x, w, scales, indices, global_scale):
    launch = prepare(x, w, indices, global_scale)
    if launch.kernel is None:
        return None
    try:
        return launch.kernel(
            inputs=[
                x,
                w,
                scales,
                indices,
                global_scale if launch.has_scale else scales,
            ],
            **launch.kwargs,
        )[0]
    except Exception:
        # Invocation construction can fail even after a successful probe.
        return None
