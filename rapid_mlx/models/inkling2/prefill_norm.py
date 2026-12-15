# Copyright © 2026 Apple Inc.
# SPDX-License-Identifier: MIT
"""Prefill normalization; failed Metal variants permanently use the stock path."""

import logging
import os
import threading
from functools import cache

import mlx.core as mx

from .compat import row_threads, scalar
from .visit_norm import _NORM
from .visit_norm import _SOURCE as _VISIT_SOURCE

# Share the stock four-wide RMS reduction, replacing only addressing. The input
# unit norm keeps its fixed 1e-6 epsilon; `eps` applies to the output norm only.
_INPUT = _NORM.split("    for (uint d = tid;")[0]
_INPUT = _INPUT.replace("partial[d]", "partial[size_t(row) * D + d]")
_INPUT += """
    if (SAVE_RESIDUAL || SAVE_NORMED) for (uint d = tid; d < D; d += TG) {
        float v = float(partial[size_t(row) * D + d]);
        if (SAVE_RESIDUAL) residual[size_t(row) * D + d] = v;
        if (SAVE_NORMED) normed[size_t(row) * D + d] = v * norm_inv;
    }
"""
_OUTPUT = """
    if (NORM_OUT) {
        constexpr uint NB = (NT + TG - 1) / TG;
        threadgroup float out_buf[Q][32], out_inv[Q];
        if (sg == 0) for (uint j = 0; j < Q; ++j) out_buf[j][lane] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float o_reg[Q][NB * 4];
        for (uint b = 0; b < NB; ++b) {
            uint nt = b * TG + tid; float ss[Q] = {};
            for (uint k = 0; k < 4; ++k) {
                uint d = nt * 4 + k; float x[N];
                if (d < D) {
                    for (uint i = 0; i < K; ++i) x[i] = blocks[(size_t(i) * rows + row) * D + d];
                    x[K] = float(partial[size_t(row) * D + d]) * norm_inv;
                }
                for (uint j = 0; j < Q; ++j) {
                    float o = 0.0f;
                    if (d < D) for (uint i = 0; i < N; ++i) o = metal::fma(w[i * Q + j], x[i], o);
                    o_reg[j][b * 4 + k] = o; ss[j] = metal::fma(o, o, ss[j]);
                }
            }
            for (uint j = 0; j < Q; ++j) {
                float s = simd_sum(ss[j]);
                if (lane == 0 && nt < NT) out_buf[j][nt / 32] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) for (uint j = 0; j < Q; ++j) {
            float s = simd_sum(out_buf[j][lane]);
            if (lane == 0) out_inv[j] = metal::precise::rsqrt(s / float(D) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0; b < NB; ++b) for (uint k = 0; k < 4; ++k) {
            uint d = (b * TG + tid) * 4 + k;
            if (d < D) for (uint j = 0; j < Q; ++j)
                out[(size_t(row) * Q + j) * D + d] = OutT(o_reg[j][b * 4 + k] * out_inv[j] * float(norm_weight[j * D + d]));
        }
    }
"""
# The visit source already preserves stock depth FMAs, reduction and softmax.
_SOURCE = _VISIT_SOURCE.replace(_NORM, _INPUT)
_SOURCE = _SOURCE.replace("partial[d]", "partial[size_t(row) * D + d]")
_SOURCE = _SOURCE.replace(" = o;", " = OutT(o);")
_at = _SOURCE.rindex("    for (int d = tid;")
_SOURCE = _SOURCE[:_at] + "    if (!NORM_OUT) {\n" + _SOURCE[_at:] + "    }\n" + _OUTPUT
_LOCK = threading.Lock()
_KERNELS: dict = {}


def fused_prefill_norm_enabled():
    return os.environ.get("RAPID_MLX_INKLING2_FUSED_PREFILL_NORM", "1") != "0"


# Keep launch dimensions and specialization fields grouped for review.
# fmt: off
def depth_attention_prefill(blocks, partial, queries, *, norm_weight=None, eps=1e-6,
                            out_dtype=None, save_normed=False, save_residual=False):
    if any(x is None for x in (blocks, partial, queries)) or partial.ndim != 3:
        return None
    B, L, D = partial.shape
    types = (mx.float32, mx.float16, mx.bfloat16)
    if not (L > 1 and 0 < D <= 4096 and partial.dtype in types
            and blocks.ndim == 4 and blocks.shape[1:] == partial.shape
            and 0 < blocks.shape[0] <= 32 and blocks.dtype == mx.float32
            and queries.ndim == 2 and queries.shape in ((1, D), (3, D))
            and queries.dtype == mx.float32):
        return None
    K, Q, TG = blocks.shape[0], queries.shape[0], row_threads(D)
    if norm_weight is not None:
        if (norm_weight.shape != (Q, D) or norm_weight.dtype not in types
                or out_dtype not in types):
            return None
    elif out_dtype not in (None, mx.float32):
        return None
    out_dtype = mx.float32 if out_dtype is None else out_dtype
    weight = norm_weight if norm_weight is not None else scalar(0.0).reshape(1)
    template = list(dict(
        D=D, K=K, Q=Q, TG=TG, NT=((D + 127) // 128) * 32, OutT=out_dtype,
        NORM_OUT=norm_weight is not None, SAVE_NORMED=save_normed,
        SAVE_RESIDUAL=save_residual).items())
    inputs = [blocks, partial, queries, weight, scalar(eps), scalar(D**-0.5)]

    def launch(b, length, values):
        shapes = [(b, length, Q, D)] + [
            (b, length, D) if save else (1,) for save in (save_normed, save_residual)]
        return dict(inputs=values, template=template, grid=(b * length * TG, 1, 1),
                    threadgroup=(TG, 1, 1), output_shapes=shapes,
                    output_dtypes=[out_dtype, mx.float32, mx.float32])

    key = (tuple(template), partial.dtype, weight.dtype)
    # Probe once under the lock; failures remain cached. Real outputs stay lazy.
    with _LOCK:
        try:
            if key not in _KERNELS:
                kernel = mx.fast.metal_kernel(
                    name="inkling2_depth_attention_prefill",
                    input_names=["blocks", "partial", "queries", "norm_weight", "eps", "scale"],
                    output_names=["out", "normed", "residual"], source=_SOURCE,
                    header="#pragma clang fp contract(off)\n",
                    ensure_row_contiguous=True, compile_options={"math_mode": "safe"})
                shapes = [(K, 1, 2, D), (1, 2, D), queries.shape, weight.shape]
                probe = [mx.zeros(s, x.dtype) for s, x in zip(shapes, inputs)]
                mx.eval(*kernel(**launch(1, 2, probe + inputs[-2:])))
                _KERNELS[key] = kernel
            if _KERNELS[key] is None:
                return None
            result = _KERNELS[key](**launch(B, L, inputs))
            return tuple(x if save else None for x, save in
                         zip(result, (True, save_normed, save_residual)))
        except Exception:
            logging.getLogger(__name__).debug(
                "fused depth-attention prefill kernel unavailable", exc_info=True)
            _KERNELS[key] = None
            return None
# fmt: on


@cache
def _compiled(kind, out_dtype, eps, thresholds=()):
    def run(*args):
        if kind == "attend":
            q, k, v, r, qs, rs, tau = args

            def clip(x, scale, threshold):
                s = x.astype(mx.float32) * scale
                n = mx.sqrt((s * s).sum(axis=-1, keepdims=True))
                return (s * mx.minimum(threshold / (n + 1e-6), 1.0)).astype(x.dtype)

            q, k, r = (
                clip(x, s, t) for x, s, t in zip((q, k, r), (qs, 1.0, rs), thresholds)
            )
            if tau is not None:
                q, r = ((x.astype(mx.float32) * tau).astype(x.dtype) for x in (q, r))
            return q, k, mx.fast.rms_norm(v, None, eps), r
        x, *rest = args
        weight = None
        if kind == "input":
            x = mx.stack([x, rest[0]], axis=-2)
        elif kind == "mix":
            message, forget, gain, weight = rest
            x = (1.0 - mx.tanh(forget)) * x + mx.tanh(gain) * message
        x = mx.fast.rms_norm(x, weight, eps).astype(out_dtype)
        return x.reshape(x.shape[0], x.shape[1], -1) if kind == "input" else x

    return mx.compile(run, shapeless=False)


def prefill_unit_rms_cast(x, out_dtype, eps=1e-6):
    return _compiled("unit", out_dtype, eps)(x)


def prefill_message_input(states, message, out_dtype, eps=1e-6):
    return _compiled("input", out_dtype, eps)(states, message)


def prefill_message_mix_norm(
    states, message, forget, gain, norm_weight, eps, out_dtype
):
    return _compiled("mix", out_dtype, eps)(states, message, forget, gain, norm_weight)


def prefill_attend_norm(
    q, k, v, r, q_scale, r_scale, q_thr, k_thr, r_thr, eps, tau=None
):
    return _compiled("attend", None, eps, (q_thr, k_thr, r_thr))(
        q, k, v, r, q_scale, r_scale, tau
    )
