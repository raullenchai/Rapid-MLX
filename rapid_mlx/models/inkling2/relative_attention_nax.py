# SPDX-License-Identifier: Apache-2.0
"""Split-BF16 relative-attention prefill for Apple GPU generation 17+."""

import logging
import os
from collections.abc import Callable
from functools import cache
from threading import Lock
from typing import cast

import mlx.core as mx

from rapid_mlx.kernels.moe_grouped_gemm import MPP_HEADER, _gpu_generation
from rapid_mlx.models.inkling2.compat import scalar

_ENV = "RAPID_MLX_INKLING2_NAX_ATTENTION"
_INPUT_NAMES = ["q", "k", "v", "rel", "sinks", "key_start", "sizes", "scale"]
_Kernel = Callable[..., list[mx.array]]
_Variant = tuple[int, int, int, int]
_LOCK = Lock()
_PROBE_OK: dict[_Variant, bool] = {}

# PV uses row-major right operands; QK uses the transposed grouped-GEMM fragment.
_HEADER = (
    MPP_HEADER
    + r"""
using BFloatFragment = vec<bfloat, 8>;
using FloatFragment = vec<float, 8>;

inline void value_mma(thread FloatFragment& o0, thread FloatFragment& o1, BFloatFragment p, BFloatFragment v0, BFloatFragment v1) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c = op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
    UNROLL for (int i = 0; i < 8; ++i) {
        a[i] = p[i];
        b[i] = v0[i];
        b[i + 8] = v1[i];
        c[i] = o0[i];
        c[i + 8] = o1[i];
    }
    op.run(a, b, c);
    UNROLL for (int i = 0; i < 8; ++i) {
        o0[i] = c[i];
        o1[i] = c[i + 8];
    }
}

inline BFloatFragment load_frag(const threadgroup bfloat* src, int stride) {
    BFloatFragment f;
    UNROLL for (int i = 0; i < 4; ++i) {
        f[i] = src[i];
        f[4 + i] = src[8 * stride + i];
    }
    return f;
}
"""
)

_SOURCE = r"""
constexpr float LOG2E = 1.4426950408889634f;
constexpr int D = 128, BQ = 64, BK = 32, TG = 128;
constexpr int KEY_FRAGS = BK / 16;
constexpr int LD = D + 8;
const int L = sizes[0], S = sizes[1];
const int batch = threadgroup_position_in_grid.z;
const int head = threadgroup_position_in_grid.y;
const int kv_head = head / (HQ / HKV);
const int q0 = threadgroup_position_in_grid.x * BQ;
const int start = key_start[batch];
const int tid = thread_position_in_threadgroup.x;
const int sg = simdgroup_index_in_threadgroup;
const int lane = thread_index_in_simdgroup;
// Each lane owns four columns of two rows of a 16x16 fragment.
const int fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const int fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
const int row0 = q0 + sg * 16 + fm;
const int first_diag = S - L + q0;
const int last_diag = S - L + min(q0 + BQ, L) - 1;
const int first_key = max(max(start, 0), WINDOW > 0 ? first_diag - WINDOW + 1 : 0);
const device bfloat* qh = q + batch * q_strides[0] + head * q_strides[1];
const device bfloat* kh = k + batch * k_strides[0] + kv_head * k_strides[1];
const device bfloat* vh = v + batch * v_strides[0] + kv_head * v_strides[1];
const float qscale = scale * LOG2E;
alignas(16) threadgroup bfloat kt[BK * LD];
alignas(16) threadgroup bfloat vt[BK * LD];

BFloatFragment qfrag[D / 16];
UNROLL for (int d = 0; d < D / 16; ++d) {
    UNROLL for (int h = 0; h < 2; ++h) {
        const int row = row0 + h * 8;
        UNROLL for (int e = 0; e < 4; ++e) {
            qfrag[d][h * 4 + e] = row < L
                ? qh[row * q_strides[2] + (d * 16 + fn + e) * q_strides[3]] : bfloat(0);
        }
    }
}
FloatFragment out_frag[D / 16];
UNROLL for (int d = 0; d < D / 16; ++d) out_frag[d] = FloatFragment(0.0f);
float2 row_max, row_sum(1.0f);
// Seed the online softmax with the learned zero-value sink for each query.
UNROLL for (int h = 0; h < 2; ++h) {
    const int row = row0 + h * 8;
    row_max[h] = row < L ? sinks[(batch * L + row) * HQ + head] * LOG2E : 0.0f;
}

for (int k0 = first_key / BK * BK; k0 <= last_diag; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < BK * D / 8; i += TG) {
        const int r = i / (D / 8), d = (i % (D / 8)) * 8;
        const int key = k0 + r;
        if (key < S && k_strides[3] == 1 && v_strides[3] == 1) {
            const device bfloat* ks = kh + key * k_strides[2] + d;
            const device bfloat* vs = vh + key * v_strides[2] + d;
            if ((reinterpret_cast<ulong>(ks) & 15) == 0 &&
                (reinterpret_cast<ulong>(vs) & 15) == 0) {
                *reinterpret_cast<threadgroup BFloatFragment*>(kt + r * LD + d) =
                    *reinterpret_cast<const device BFloatFragment*>(ks);
                *reinterpret_cast<threadgroup BFloatFragment*>(vt + r * LD + d) =
                    *reinterpret_cast<const device BFloatFragment*>(vs);
                continue;
            }
        }
        UNROLL for (int e = 0; e < 8; ++e) {
            kt[r * LD + d + e] = key < S
                ? kh[key * k_strides[2] + (d + e) * k_strides[3]] : bfloat(0);
            vt[r * LD + d + e] = key < S
                ? vh[key * v_strides[2] + (d + e) * v_strides[3]] : bfloat(0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    FloatFragment score[KEY_FRAGS];
    UNROLL for (int tile = 0; tile < KEY_FRAGS; ++tile) score[tile] = FloatFragment(0.0f);
    UNROLL for (int d = 0; d < D / 16; ++d) {
        const int col = d * 16 + fn;
        auto k0f = load_frag(kt + fm * LD + col, LD);
        auto k1f = load_frag(kt + (fm + 16) * LD + col, LD);
        BaseNAXFrag::mma(score[0], score[1], qfrag[d], k0f, k1f);
    }

    // Keep the residual of the FP32 probability for a second BF16 MMA.
    BFloatFragment prob[KEY_FRAGS], residual[KEY_FRAGS];
    float2 factor;
    UNROLL for (int h = 0; h < 2; ++h) {
        const int row = row0 + h * 8;
        const int diag = S - L + row;
        const device bfloat* bias = rel + (size_t(batch * L + min(row, L - 1)) * HQ + head) * R;
        float hi = row_max[h];
        UNROLL for (int tile = 0; tile < KEY_FRAGS; ++tile) {
            UNROLL for (int e = 0; e < 4; ++e) {
                const int key = k0 + tile * 16 + fn + e;
                const int dist = diag - key;
                float s = -INFINITY;
                if (row < L && key >= start && dist >= 0 && (WINDOW == 0 || dist < WINDOW)) {
                    s = score[tile][h * 4 + e] * qscale;
                    if (dist < R) s += float(bias[dist]) * LOG2E;
                }
                score[tile][h * 4 + e] = s;
                hi = max(hi, s);
            }
        }
        // The four lanes covering a row differ in bits 0 and 3.
        hi = max(hi, simd_shuffle_xor(hi, 1));
        hi = max(hi, simd_shuffle_xor(hi, 8));
        factor[h] = fast::exp2(row_max[h] - hi);
        row_max[h] = hi;
        float sum = 0.0f;
        UNROLL for (int tile = 0; tile < KEY_FRAGS; ++tile) {
            UNROLL for (int e = 0; e < 4; ++e) {
                const float p = fast::exp2(score[tile][h * 4 + e] - hi);
                prob[tile][h * 4 + e] = bfloat(p);
                residual[tile][h * 4 + e] =
                    bfloat(p - float(prob[tile][h * 4 + e]));
                sum += p;
            }
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        row_sum[h] = row_sum[h] * factor[h] + sum;
    }

    UNROLL for (int d = 0; d < D / 16; d += 2) {
        UNROLL for (int e = 0; e < 8; ++e) {
            out_frag[d][e] *= factor[e / 4];
            out_frag[d + 1][e] *= factor[e / 4];
        }
        UNROLL for (int tile = 0; tile < KEY_FRAGS; ++tile) {
            const int r = tile * 16 + fm;
            const int col = d * 16 + fn;
            auto v0f = load_frag(vt + r * LD + col, LD);
            auto v1f = load_frag(vt + r * LD + col + 16, LD);
            value_mma(out_frag[d], out_frag[d + 1], prob[tile], v0f, v1f);
            value_mma(out_frag[d], out_frag[d + 1], residual[tile], v0f, v1f);
        }
    }
}

UNROLL for (int h = 0; h < 2; ++h) {
    const int row = row0 + h * 8;
    if (row < L) {
        device bfloat* dest = out + (size_t(batch * L + row) * HQ + head) * D;
        const float inv = 1.0f / row_sum[h];
        UNROLL for (int d = 0; d < D / 16; ++d) {
            UNROLL for (int e = 0; e < 4; ++e) {
                dest[d * 16 + fn + e] = bfloat(out_frag[d][h * 4 + e] * inv);
            }
        }
    }
}
"""


@cache
def _kernel() -> _Kernel:
    return cast(
        _Kernel,
        mx.fast.metal_kernel(
            name="inkling2_relative_attention_nax",
            input_names=_INPUT_NAMES,
            output_names=["out"],
            header=_HEADER,
            source=_SOURCE,
            ensure_row_contiguous=False,
        ),
    )


def _launch(
    variant: _Variant,
    q: mx.array,
    k: mx.array,
    v: mx.array,
    rel: mx.array,
    sinks: mx.array,
    key_start: mx.array,
    scale: float,
) -> mx.array:
    batch, heads, length, dim = q.shape
    return _kernel()(
        inputs=[
            q,
            k,
            v,
            mx.contiguous(rel),
            mx.contiguous(sinks.astype(mx.float32)),
            mx.contiguous(key_start),
            mx.array([length, k.shape[2]], dtype=mx.int32),
            scalar(scale),
        ],
        template=list(zip(("HQ", "HKV", "R", "WINDOW"), variant)),
        grid=((length + 63) // 64 * 128, heads, batch),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, length, heads, dim)],
        output_dtypes=[mx.bfloat16],
    )[0]


def _probe(variant: _Variant) -> None:
    heads, kv_heads, extent, window = variant
    q = mx.zeros((1, heads, 2, 128), dtype=mx.bfloat16)
    k = mx.zeros((1, kv_heads, 2, 128), dtype=mx.bfloat16)
    rel = mx.zeros((1, 2, heads, extent), dtype=mx.bfloat16)
    sinks = mx.zeros((1, 2, heads), dtype=mx.float32)
    start = mx.zeros((1,), dtype=mx.int32)
    out = _launch(variant, q, k, mx.ones_like(k), rel, sinks, start, 1.0)
    # Force lazy compilation and check that one visible value plus the sink gives 1/2.
    expected = mx.array([0.5, 0.5 if window == 1 else 2 / 3], dtype=mx.bfloat16)
    if not mx.all(out == expected[None, :, None, None]).item():
        raise RuntimeError("unexpected relative-attention probe output")


def try_relative_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    rel: mx.array,
    sinks: mx.array | None,
    *,
    scale: float,
    window: int,
    key_start: mx.array,
) -> mx.array | None:
    """Return a lazy NAX output, or None to use stock attention."""
    if os.environ.get(_ENV) == "0" or sinks is None:
        return None
    if q.ndim != 4 or k.ndim != 4 or rel.ndim != 4:
        return None
    batch, heads, length, dim = q.shape
    kb, kv_heads, size, kd = k.shape
    extent = rel.shape[-1]
    if (
        not (batch == kb > 0 and size >= length > 1 and dim == kd == 128)
        or not (heads >= kv_heads > 0 and heads % kv_heads == 0)
        or v.shape != k.shape
        or rel.shape != (batch, length, heads, extent)
        or sinks.shape != (batch, length, heads)
        or key_start.shape != (batch,)
        or extent <= 0
        or window < 0
        or not q.dtype == k.dtype == v.dtype == rel.dtype == mx.bfloat16
        or sinks.dtype not in (mx.bfloat16, mx.float32)
        or key_start.dtype != mx.int32
    ):
        return None
    generation = _gpu_generation()
    if generation is None or generation < 17:
        return None

    variant = (heads, kv_heads, extent, window)
    with _LOCK:
        if _PROBE_OK.get(variant) is False:
            return None
        try:
            if variant not in _PROBE_OK:
                _probe(variant)
                _PROBE_OK[variant] = True
            return _launch(variant, q, k, v, rel, sinks, key_start, scale)
        except Exception:
            _PROBE_OK[variant] = False
            logging.getLogger(__name__).warning(
                "Inkling-2 NAX relative attention failed for %s; using stock attention",
                variant,
                exc_info=True,
            )
            return None
