# SPDX-License-Identifier: MIT
"""Fused affine selected experts and parallel routing for short Qwen decode blocks.

Experts may be 4, 5, 6 or 8 bits; the "affine4" names predate the wider layouts.

Adapted from MIT-licensed code, Copyright (c) 2026 David Dalcu.
See QWEN35_AFFINE4_LICENSE for the complete copyright and permission notice.
Expert accumulation differs from the composed path; see qualification evidence.
Enabled by default; set RAPID_MLX_QWEN35_AFFINE4=0 to disable immediately.
"""

import functools
import logging
import os
import sys
import threading
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .._env import env_falsey
from ..lattice import QWEN35_AFFINE4, ModelProfile, enabled, resolve, runtime_context
from ..lattice.fusion import install_enabled
from ..qwen4_fastpath_stats import record

logger = logging.getLogger(__name__)
_GATE = None
_DOWN = None
_SIG = None
_ROUTER256 = None
_GATE_ROWS = 1
_DOWN_ROWS = 1
_LOCK = threading.RLock()
_EXPERT_BITS = (4, 5, 6, 8)
# Longest block served by the fused path. Above five tokens, wider experts gain
# little and mixed 4/5-bit builds lose to stock, so only 4-bit goes to nine.
_MAX_WIDTH, _WIDE_MAX_WIDTH = 9, 5


def _singleton_bank_views_enabled():
    """Request measured policy only within the already-qualified expert path."""
    return _bank_views_policy(os.environ.get("RAPID_MLX_QWEN35_AFFINE4_BANK_VIEWS"))


@functools.lru_cache(maxsize=4)
def _bank_views_policy(_override):
    # Called per MoE layer per token: resolve once per override value so the
    # hot path does not re-read device info or rescan the measured table.
    return enabled(
        "qwen35_affine4_bank_views",
        mx.device_info(),
        family="qwen35_moe",
        geometry=QWEN35_AFFINE4,
        # This binding is identical in plain decode and MTP singleton calls.
        mode="plain",
        width=1,
    )


def _folded_bank_views_enabled():
    return not env_falsey("RAPID_MLX_QWEN35_AFFINE4_BANK_VIEWS")


def _bank_bindings(projection):
    """Bind a zero-offset prefix while retaining the complete allocation.

    Metal addresses experts using explicit kernel geometry. MLX charges a
    command buffer for each input's logical data span; binding every expert
    unnecessarily forces commits. A prefix view shares the complete backing
    buffer and its lifetime, including when a pending graph outlives the model.
    Make the entire bank contiguous BEFORE slicing: contiguating a sliced
    noncontiguous bank could allocate storage for only the first expert.
    """
    full = (projection.weight, projection.scales, projection.biases)
    cached = getattr(projection, "_rapid_affine4_bank_bindings", None)
    if cached is not None and all(a is b for a, b in zip(full, cached[0])):
        return cached[1]
    if not all(isinstance(a, mx.array) and a.ndim == 3 for a in full):
        return full

    def prefix(a):
        a = mx.contiguous(a)
        view = a[:1]
        mx.eval(a, view)
        try:
            address = lambda v: np.frombuffer(memoryview(v), dtype=np.uint8).ctypes.data
            return view if address(view) == address(a) else a
        except (BufferError, TypeError, ValueError):
            return a

    views = tuple(prefix(a) for a in full)
    # Keep runtime-only bindings out of the parameter tree. A weight rebind
    # invalidates this entry; pending graphs retain their own old allocations.
    object.__setattr__(projection, "_rapid_affine4_bank_bindings", (full, views))
    return views


_ROUTER256_SOURCE = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint token = thread_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float probs[256];
    threadgroup float partial[8];
    threadgroup float gate_partial[8];
    threadgroup float normalizer[1];
    threadgroup float chosen[8];
    threadgroup uint chosen_i[8];
    float high = simd_max(float(logits[token * 256 + tid]));
    if (lane == 0) partial[sg] = high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        high = simd_max(lane < 8 ? partial[lane] : -INFINITY);
        if (lane == 0) normalizer[0] = high;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float p = metal::precise::exp(float(logits[token * 256 + tid]) - normalizer[0]);
    float total = simd_sum(p);
    if (lane == 0) partial[sg] = total;
    float dot = 0.0f;
    for (uint j = 0; j < 8; ++j) {
        uint k = tid * 8 + j;
        dot += float(x[token * 2048 + k]) * shared_w[k];
    }
    dot = simd_sum(dot);
    if (lane == 0) gate_partial[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        total = simd_sum(lane < 8 ? partial[lane] : 0.0f);
        dot = simd_sum(lane < 8 ? gate_partial[lane] : 0.0f);
        if (lane == 0) { normalizer[0] = total; glog[token] = T(dot); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    probs[tid] = float(T(p / normalizer[0]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (uint route = 0; route < 8; ++route) {
            float best = -INFINITY;
            // Keep the fallback index in bounds even for a non-finite row.
            uint best_i = 255;
            for (uint j = 0; j < 8; ++j) {
                uint k = lane + j * 32;
                float value = probs[k];
                if (value >= best) { best = value; best_i = k; }
            }
            float group_best = simd_max(best);
            uint winner = simd_max(best == group_best ? best_i : 0u);
            if (lane == 0) {
                chosen[route] = group_best; chosen_i[route] = winner;
                probs[winner] = -INFINITY;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0) {
            T norm = T(0);
            for (int j = 7; j >= 0; --j) norm += T(chosen[j]);
            for (uint j = 0; j < 8; ++j) {
                inds[token * 8 + 7-j] = chosen_i[j]; scores[token * 8 + 7-j] = T(chosen[j]) / norm;
            }
        }
    }
"""


def fused_route(block, x, logits):
    global _ROUTER256
    with _LOCK:
        if _ROUTER256 is None:
            _ROUTER256 = mx.fast.metal_kernel(
                name="rapid_affine4_route_shared",
                input_names=["x", "logits", "shared_w"],
                output_names=["inds", "scores", "glog"],
                source=_ROUTER256_SOURCE,
            )
    return _ROUTER256(
        inputs=[x, logits, block._rapid_affine4_shared_weight],
        template=[("T", x.dtype)],
        grid=(256, x.shape[1], 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, x.shape[1], 8), (1, x.shape[1], 8), (1, x.shape[1], 1)],
        output_dtypes=[mx.uint32, x.dtype, x.dtype],
    )


def kernels():
    if _SIG is None:
        with _LOCK:
            _initialize_kernels()
    return _GATE, _DOWN, _SIG


def _initialize_kernels():
    global _GATE, _DOWN, _SIG, _GATE_ROWS, _DOWN_ROWS
    if _SIG is None:
        root = Path(__file__).parent
        header = (root / "qwen35_affine4_dot.metal").read_text()
        gate = mx.fast.metal_kernel(
            name="rapid_affine4_gateup",
            input_names=[
                "x",
                "wg_q",
                "g_scales",
                "g_biases",
                "wu_q",
                "u_scales",
                "u_biases",
                "inds",
                "sigtab",
            ],
            output_names=["y"],
            header=header,
            source=(root / "qwen35_affine4_gateup.metal").read_text(),
        )
        down = mx.fast.metal_kernel(
            name="rapid_affine4_down",
            input_names=[
                "act",
                "wd_q",
                "d_scales",
                "d_biases",
                "inds",
                "scores",
                "sdown",
                "glog",
            ],
            output_names=["y"],
            header=header,
            source=(root / "qwen35_affine4_down.metal").read_text(),
        )
        sig = mx.sigmoid(mx.arange(65536, dtype=mx.uint16).view(mx.bfloat16))
        mx.eval(sig)
        # Each projection keeps its tile across singleton and verification.
        profile = ModelProfile(
            family="qwen35_moe",
            hidden_size=2048,
            intermediate_size=512,
            num_experts=256,
            top_k=8,
            bits=4,
            group_size=64,
        )
        _GATE_ROWS, _DOWN_ROWS = resolve(
            "qwen35_affine4_rows", runtime_context(mx.device_info(), model=profile)
        ).value
        _GATE, _DOWN, _SIG = gate, down, sig


_FOLDED_GATE = None
_FOLDED_GATE_FAST = None
_FOLDED_DOWN = None
_ROUTE_HEADER = r"""
template<int NE, typename T>
inline void rapid_route_keys(const device T* logits, uint lane, thread uint* keys) {
  constexpr int NG = NE / 32;
  float vals[NG], partial[NG], high = -INFINITY;
  for (int j = 0; j < NG; ++j) high = max(high, float(logits[j * 32 + lane]));
  high = simd_max(high);
  for (int j = 0; j < NG; ++j) {
    vals[j] = metal::precise::exp(float(logits[j * 32 + lane]) - high);
    partial[j] = simd_sum(vals[j]);
  }
  float gsum = simd_sum(int(lane) < NG ? partial[lane] : 0.0f);
  for (int j = 0; j < NG; ++j) {
    T p = T(vals[j] / gsum);
    keys[j] = isnan(float(p)) ? 0u : ((uint(as_type<ushort>(p)) + 1u) << 16) | uint(j * 32 + lane);
  }
}
template<int NE>
inline void rapid_top3(thread uint* keys, thread uint* head) {
  head[0] = head[1] = head[2] = 0;
  for (int j = 0; j < NE / 32; ++j) {
    uint v = keys[j];
    for (int h = 0; h < 3; ++h) { uint old = head[h]; head[h] = max(old, v); v = min(old, v); }
  }
  for (int j = 0; j < NE / 32; ++j) if (keys[j] >= head[2]) keys[j] = 0;
}
template<int NE>
inline uint rapid_top3_step(thread uint* keys, thread uint* head) {
  uint best = simd_max(head[0]);
  if (best && head[0] == best) {
    head[0] = head[1]; head[1] = head[2]; head[2] = 0;
    if (!head[0]) rapid_top3<NE>(keys, head);
  }
  return best;
}
template<int NE, int TOPK, typename T>
inline uint rapid_nth(const device T* logits, uint lane, int slot) {
  uint keys[NE / 32], head[3], best = 0; rapid_route_keys<NE>(logits, lane, keys); rapid_top3<NE>(keys, head);
  for (int j = 0; j < TOPK - slot; ++j) best = rapid_top3_step<NE>(keys, head);
  return best ? best & 65535u : NE - 1;
}
template<int NE, int TOPK, typename T>
inline void rapid_write_route(const device T* logits, uint lane, device uint* inds, device T* scores) {
  uint keys[NE / 32], head[3], chosen[TOPK]; rapid_route_keys<NE>(logits, lane, keys); rapid_top3<NE>(keys, head);
  for (int j = TOPK - 1; j >= 0; --j) chosen[j] = rapid_top3_step<NE>(keys, head);
  if (lane == 0) {
    T norm = T(0), vals[TOPK];
    for (int j = 0; j < TOPK; ++j) {
      vals[j] = chosen[j] ? as_type<T>(ushort((chosen[j] >> 16) - 1)) : T(-INFINITY);
      norm += vals[j]; }
    for (int j = 0; j < TOPK; ++j) {
      inds[j] = chosen[j] ? chosen[j] & 65535u : NE - 1; scores[j] = vals[j] / norm;
    }
  }
}
"""


def folded_kernels():
    global _FOLDED_GATE, _FOLDED_GATE_FAST, _FOLDED_DOWN
    with _LOCK:
        _, _, sigtab = kernels()
        if _FOLDED_GATE is None:
            root = Path(__file__).parent
            header = (root / "qwen35_affine4_dot.metal").read_text()
            gate_src = (root / "qwen35_affine4_folded_gateup.metal").read_text()
            base_inputs = (  # noqa: SIM905
                "x logits shared_w w_gu s_gu b_gu sg_w sg_s sg_b su_w su_s su_b"
            ).split()
            _FOLDED_GATE = mx.fast.metal_kernel(
                name="rapid_affine4_folded_gateup",
                input_names=[*base_inputs, "sigtab"],
                output_names=["y", "inds", "scores", "glog"],
                header=header + _ROUTE_HEADER,
                source=gate_src,
            )
            _FOLDED_GATE_FAST = mx.fast.metal_kernel(
                name="rapid_affine4_folded_gateup_nosig",
                input_names=base_inputs,
                output_names=["y", "inds", "scores", "glog"],
                header=header + _ROUTE_HEADER,
                source=gate_src,
            )
            _FOLDED_DOWN = mx.fast.metal_kernel(
                name="rapid_affine4_folded_down",
                input_names=(  # noqa: SIM905
                    "act wd_q d_scales d_biases sd_q sd_scales sd_biases inds scores glog"
                ).split(),
                output_names=["y"],
                header=header,
                source=(root / "qwen35_affine4_folded_down.metal").read_text(),
            )
        return _FOLDED_GATE, _FOLDED_DOWN, sigtab


_ROUTER_GEMV = None
_ROUTER_GEMV_NSG = 4


def _router_gemv_eligible(gate, x):
    if type(gate) is not nn.Linear or "bias" in gate or gate.weight.ndim != 2:
        return False
    n, k = gate.weight.shape
    return (
        x.size == k == x.shape[-1]
        and gate.weight.dtype == x.dtype
        and x.dtype in (mx.bfloat16, mx.float16)
        and 64 < k < 16 * n
        and k % 128 == 0
        and n % 4 == 0
    )


def _router_gemv(gate, x):
    if env_falsey("RAPID_MLX_QWEN35_AFFINE4_ROUTER_GEMV") or not _router_gemv_eligible(
        gate, x
    ):
        return gate(x)
    return _router_gemv_plan(x.dtype, x.shape, gate.weight.shape)(
        inputs=[x, gate.weight]
    )[0]


@functools.lru_cache(maxsize=16)
def _router_gemv_plan(dtype, shape, weight_shape):
    global _ROUTER_GEMV
    with _LOCK:
        if _ROUTER_GEMV is None:
            _ROUTER_GEMV = mx.fast.metal_kernel(
                name="rapid_affine4_router_gemv",
                input_names=["x", "w"],
                output_names=["y"],
                source=r"""
                const uint lane = thread_index_in_simdgroup;
                const uint row = threadgroup_position_in_grid.y * NSG + simdgroup_index_in_threadgroup;
                const device ushort4* xp = (const device ushort4*)x;
                const device ushort4* wp = (const device ushort4*)(w + size_t(row) * K);
                float acc = 0.0f;
                for (int i = 0; i < K / 128; ++i) {
                  const int idx = int(lane) + i * 32;
                  ushort4 xv = xp[idx];
                  ushort4 wv = wp[idx];
                  acc += float(as_type<T>(wv.x)) * float(as_type<T>(xv.x));
                  acc += float(as_type<T>(wv.y)) * float(as_type<T>(xv.y));
                  acc += float(as_type<T>(wv.z)) * float(as_type<T>(xv.z));
                  acc += float(as_type<T>(wv.w)) * float(as_type<T>(xv.w));
                }
                for (ushort d = 16; d >= 1; d >>= 1) acc += simd_shuffle_down(acc, d);
                if (lane == 0) y[row] = T(acc);
                """,
            )
    n, k = weight_shape
    return functools.partial(
        _ROUTER_GEMV,
        template=[("T", dtype), ("K", k), ("NSG", _ROUTER_GEMV_NSG)],
        grid=(32, n, 1),
        threadgroup=(32, _ROUTER_GEMV_NSG, 1),
        output_shapes=[(*shape[:-1], n)],
        output_dtypes=[dtype],
    )


def _build_folded_plan(block, x, gate_rows, down_rows, bank_views, bv_env, rg_env):
    _, down, _ = folded_kernels()
    sm, sh, router = block.switch_mlp, block.shared_expert, block.gate
    gu, dp = sm.gate_up_proj, sm.down_proj
    sg, su, sd = sh.gate_proj, sh.up_proj, sh.down_proj
    sw = block._rapid_affine4_shared_weight
    k, n, h = x.shape[2], gu.weight.shape[1] // 2, dp.weight.shape[1]
    tokens = x.shape[0] * x.shape[1]
    ne, tk = block.num_experts, block.top_k
    rows = (2 if n % 4 == 0 else _GATE_ROWS) if gate_rows is None else gate_rows
    use_bv = _folded_bank_views_enabled() if bank_views is None else bank_views
    use_rg = not env_falsey("RAPID_MLX_QWEN35_AFFINE4_ROUTER_GEMV")
    bind = _bank_bindings if use_bv else (lambda p: (p.weight, p.scales, p.biases))
    ga = (
        sw,
        *bind(gu),
        sg.weight,
        sg.scales,
        sg.biases,
        su.weight,
        su.scales,
        su.biases,
    )
    da = (*bind(dp), sd.weight, sd.scales, sd.biases)
    gate_tpl = [
        ("T", x.dtype),
        ("ROWS", rows),
        ("NSG", 2),
        ("K", k),
        ("N", n),
        ("GS", 64),
        ("NE", ne),
        ("TOPK", tk),
    ]
    down_tpl = [
        ("T", x.dtype),
        ("ROWS", down_rows),
        ("I", n),
        ("H", h),
        ("GS", 64),
        ("TOPK", tk),
    ]
    gate_fn = functools.partial(
        _FOLDED_GATE_FAST,
        template=gate_tpl,
        grid=(32, (1 + (tk + 1) * (n // (2 * rows))) * 2, tokens),
        threadgroup=(32, 2, 1),
        output_shapes=[(tokens, tk + 1, n), (tokens, tk), (tokens, tk), (tokens,)],
        output_dtypes=[x.dtype, mx.uint32, x.dtype, x.dtype],
    )
    down_fn = functools.partial(
        down,
        template=down_tpl,
        grid=(32, (h // down_rows) * (tk + 1), tokens),
        threadgroup=(32, tk + 1, 1),
        output_shapes=[(*x.shape[:-1], h)],
        output_dtypes=[x.dtype],
    )
    rg = (
        _router_gemv_plan(x.dtype, x.shape, router.weight.shape)
        if use_rg and _router_gemv_eligible(router, x)
        else None
    )
    r_w = router.weight
    r_s, r_bi, r_b = (getattr(router, a, None) for a in ("scales", "biases", "bias"))
    mods = (sm, sh, gu, dp, sg, su, sd, router, sw)
    can_dict = isinstance(block, dict) and all(isinstance(m, dict) for m in mods[:-1])
    q_refs = tuple((m, m.weight, m.scales, m.biases) for m in (gu, dp, sg, su, sd))
    hdr = (x.dtype, x.shape, gate_rows, down_rows, bank_views, bv_env, rg_env, ne, tk)
    return (
        can_dict,
        hdr,
        mods,
        q_refs,
        (r_w, r_s, r_bi, r_b),
        gate_fn,
        down_fn,
        ga,
        da,
        rg,
    )


def forward_folded(block, x, *, gate_rows=None, down_rows=2, bank_views=None):
    env = os.environ
    bv_env = env.get("RAPID_MLX_QWEN35_AFFINE4_BANK_VIEWS")
    rg_env = env.get("RAPID_MLX_QWEN35_AFFINE4_ROUTER_GEMV")
    plan = block.__dict__.get("_rapid_affine4_folded_plan")
    if plan is not None and plan[0]:
        (
            _,
            hdr,
            (sm, sh, gu, dp, sg, su, sd, router, sw),
            q_refs,
            (r_w, r_s, r_bi, r_b),
            gate,
            down,
            ga,
            da,
            rg,
        ) = plan
        if (
            (
                x.dtype,
                x.shape,
                gate_rows,
                down_rows,
                bank_views,
                bv_env,
                rg_env,
                block.num_experts,
                block.top_k,
            )
            == hdr
            and block["switch_mlp"] is sm
            and block["shared_expert"] is sh
            and block["gate"] is router
            and block.__dict__.get("_rapid_affine4_shared_weight") is sw
            and sm["gate_up_proj"] is gu
            and sm["down_proj"] is dp
            and sh["gate_proj"] is sg
            and sh["up_proj"] is su
            and sh["down_proj"] is sd
            and router["weight"] is r_w
            and router.get("scales") is r_s
            and router.get("biases") is r_bi
            and router.get("bias") is r_b
            and all(
                m["weight"] is w and m["scales"] is s and m["biases"] is b
                for m, w, s, b in q_refs
            )
        ):
            logits = rg(inputs=[x, r_w])[0] if rg is not None else router(x)
            act, inds, scores, glog = gate(inputs=[x, logits, *ga])
            record("router", True)
            return down(inputs=[act, *da, inds, scores, glog])[0]
    plan = _build_folded_plan(
        block, x, gate_rows, down_rows, bank_views, bv_env, rg_env
    )
    object.__setattr__(block, "_rapid_affine4_folded_plan", plan)
    router, r_w, gate, down, ga, da, rg = (
        plan[2][7],
        plan[4][0],
        plan[5],
        plan[6],
        plan[7],
        plan[8],
        plan[9],
    )
    logits = rg(inputs=[x, r_w])[0] if rg is not None else router(x)
    act, inds, scores, glog = gate(inputs=[x, logits, *ga])
    record("router", True)
    return down(inputs=[act, *da, inds, scores, glog])[0]


def _shared_mlp_classes():
    families = (
        ("rapid_mlx.models.qwen4_exp", "MLP"),
        ("mlx_lm.models.qwen3_next", "Qwen3NextMLP"),
        ("mlx_vlm.models.qwen3_5.language", "Qwen3_5MLP"),
        ("mlx_vlm.models.qwen3_5_moe.language", "Qwen3_5MoeMLP"),
    )
    return tuple(
        cls
        for module, name in families
        if (cls := getattr(sys.modules.get(module), name, None)) is not None
    )


def _four_bit_experts(switch_mlp):
    return switch_mlp.gate_up_proj.bits == 4 and switch_mlp.down_proj.bits == 4


def _max_width(switch_mlp):
    return _MAX_WIDTH if _four_bit_experts(switch_mlp) else _WIDE_MAX_WIDTH


def _folded_compatible(block):
    """The folded launches read 4-bit experts and a 4-bit shared expert only."""
    return _four_bit_experts(block.switch_mlp) and _shared_expert_compatible(block)


def _shared_expert_compatible(block):
    shared = getattr(block, "shared_expert", None)
    if (
        type(shared) not in _shared_mlp_classes()
        or getattr(shared, "sharding_group", None) is not None
    ):
        return False
    for name, shape in (
        ("gate_proj", (512, 256)),
        ("up_proj", (512, 256)),
        ("down_proj", (2048, 64)),
    ):
        p = getattr(shared, name, None)
        if (
            type(p) is not nn.QuantizedLinear
            or p.bits != 4
            or p.group_size != 64
            or p.mode != "affine"
            or "bias" in p
            or any(getattr(p, a, None) is None for a in ("weight", "scales", "biases"))
            or getattr(p, "sharding_group", None) is not None
        ):
            return False
        if (
            p.weight.shape != shape
            or p.weight.dtype != mx.uint32
            or p.scales.shape != (shape[0], shape[1] // 8)
            or p.biases.shape != p.scales.shape
            or p.scales.dtype != mx.bfloat16
            or p.biases.dtype != mx.bfloat16
        ):
            return False
    return True


def forward(block, x):
    if x.shape[1] == 1 and getattr(block, "_rapid_affine4_shared_folded", False):
        return forward_folded(block, x)
    gate, down, sigtab = kernels()
    sm = block.switch_mlp
    gu = sm.gate_up_proj
    dp = sm.down_proj
    tokens = x.shape[1]
    gate_rows, down_rows = _GATE_ROWS, _DOWN_ROWS
    if tokens == 1 and _singleton_bank_views_enabled():
        gw, gs, gb = _bank_bindings(gu)
        dw, ds, db = _bank_bindings(dp)
    else:
        gw, gs, gb = gu.weight, gu.scales, gu.biases
        dw, ds, db = dp.weight, dp.scales, dp.biases
    logits = block.gate(x)
    inds, scores, glog = fused_route(block, x, logits)
    record("router", True)
    shared = block.shared_expert(x)
    act = gate(
        inputs=[
            x,
            gw,
            gs,
            gb,
            gw,
            gs,
            gb,
            inds,
            sigtab,
        ],
        template=[
            ("T", x.dtype),
            ("ROWS", gate_rows),
            ("K", 2048),
            ("N", 512),
            ("GS", 64),
            ("TOPK", 8),
            ("BITS", gu.bits),
        ],
        grid=(32, 512 // gate_rows, 8 * tokens),
        threadgroup=(32, 2, 1),
        output_shapes=[(tokens, 8, 512)],
        output_dtypes=[x.dtype],
    )[0]
    out = down(
        inputs=[
            act,
            dw,
            ds,
            db,
            inds,
            scores,
            shared,
            glog,
        ],
        template=[
            ("T", x.dtype),
            ("ROWS", down_rows),
            ("I", 512),
            ("H", 2048),
            ("GS", 64),
            ("TOPK", 8),
            ("SHARED", 1),
            ("BITS", dp.bits),
        ],
        grid=(32, 2048 // down_rows, tokens),
        threadgroup=(32, 2, 1),
        output_shapes=[(1, tokens, 2048)],
        output_dtypes=[x.dtype],
    )[0]
    return out


def _block_classes():
    families = (
        ("mlx_lm.models.qwen3_next", "Qwen3NextSparseMoeBlock"),
        ("mlx_vlm.models.qwen3_5_moe.language", "Qwen3_5MoeSparseMoeBlock"),
        ("rapid_mlx.models.qwen4_exp", "SparseMoeBlock"),
    )
    return tuple(
        cls
        for module, name in families
        if (cls := getattr(sys.modules.get(module), name, None)) is not None
    )


def _compatible(block):
    """Check every layout/semantic assumption before exposing raw bank pointers."""
    if type(block) not in _block_classes():
        return False
    # The VLM class always renormalizes; the LM class exposes an explicit flag.
    if hasattr(block, "norm_topk_prob"):
        if block.norm_topk_prob is not True:
            return False
    elif type(block) is not getattr(
        sys.modules.get("mlx_vlm.models.qwen3_5_moe.language"),
        "Qwen3_5MoeSparseMoeBlock",
        None,
    ):
        return False
    if (
        getattr(block, "num_experts", 0) != 256
        or getattr(block, "top_k", 0) != 8
        or getattr(block, "sharding_group", None) is not None
        or not getattr(block, "_rapid_qwen35_fused_router", False)
    ):
        return False
    sm = getattr(block, "switch_mlp", None)
    gu = getattr(sm, "gate_up_proj", None)
    dp = getattr(sm, "down_proj", None)
    # Community builds mix widths: gate/up and down may each use their own.
    gu_bits, dp_bits = getattr(gu, "bits", 0), getattr(dp, "bits", 0)
    if gu_bits not in _EXPERT_BITS or dp_bits not in _EXPERT_BITS:
        return False
    shared = getattr(block, "shared_expert_gate", None)
    shared_bits = getattr(shared, "bits", 0)
    if shared_bits not in _EXPERT_BITS:
        return False
    for mod, shape, bits in (
        (gu, (256, 1024, 2048 * gu_bits // 32), gu_bits),
        (dp, (256, 2048, 512 * dp_bits // 32), dp_bits),
        (shared, (1, 2048 * shared_bits // 32), shared_bits),
    ):
        if (
            mod is None
            or getattr(mod, "bits", None) != bits
            or getattr(mod, "group_size", None) != 64
            or getattr(mod, "mode", None) != "affine"
            or "bias" in mod
        ):
            return False
        weight = getattr(mod, "weight", None)
        scales = getattr(mod, "scales", None)
        biases = getattr(mod, "biases", None)
        if any(value is None for value in (weight, scales, biases)):
            return False
        if (
            weight.shape != shape
            or weight.dtype != mx.uint32
            or scales.dtype != mx.bfloat16
            or biases.dtype != mx.bfloat16
            or scales.shape != (*shape[:-1], shape[-1] * 32 // bits // 64)
            or biases.shape != scales.shape
        ):
            return False
    return True


def _patch_class(cls):
    if cls.__dict__.get("_rapid_affine4_patched", False):
        return
    original = cls.__call__
    qwen4 = cls.__module__ == "rapid_mlx.models.qwen4_exp"

    def call(self, x, **kwargs):
        if (
            getattr(self, "_rapid_affine4", False)
            and (
                os.environ.get("RAPID_MLX_QWEN35_AFFINE4") is None
                or not env_falsey("RAPID_MLX_QWEN35_AFFINE4")
            )
            and (not kwargs or (qwen4 and kwargs == {"target_verify": False}))
            and not getattr(self, "training", False)
            and x.ndim == 3
            and 1
            <= x.shape[0] * x.shape[1]
            <= getattr(self, "_rapid_affine4_max_width", _MAX_WIDTH)
            and x.shape[2] == 2048
            and x.dtype == mx.bfloat16
        ):
            if qwen4:
                record("affine4", True)
            if x.shape[1] == 1 and getattr(self, "_rapid_affine4_shared_folded", False):
                return forward_folded(self, x)
            if x.shape[0] > 1:
                # Experts see tokens, not sequences: a batch is one wider row.
                return forward(self, x.reshape(1, -1, 2048)).reshape(x.shape)
            return forward(self, x)
        if qwen4:
            record(
                "affine4",
                False,
                "target_verify"
                if kwargs.get("target_verify")
                else "disabled_or_ineligible",
            )
        return original(self, x, **kwargs)

    cls.__call__ = call
    cls._rapid_affine4_patched = True
    cls._rapid_affine4_original = original


def _probe_folded_bit_identical(block, probe_x, expected_8launch):
    """Keep the eight-launch path when either exact BF16 probe fails."""
    try:
        x2 = mx.cos(mx.arange(2048, dtype=mx.float32) * 1.173) * 6.0 + 0.25
        x2 = x2.reshape(1, 1, 2048).astype(mx.bfloat16)
        for px, expected in ((probe_x, expected_8launch), (x2, None)):
            if expected is None:
                expected = forward(block, px)
            actual = forward_folded(block, px)
            if not mx.array_equal(
                actual.view(mx.uint16), expected.view(mx.uint16)
            ).item():
                raise ValueError("folded BF16 bit patterns differ")
        return True
    except Exception:
        logger.warning(
            "Folded affine4 probe declined; using eight-launch path", exc_info=True
        )
        return False


def install_qwen35_affine4(model):
    """Enroll compatible short decode blocks; larger batches/widths fall back.

    Qualified singleton bindings may use allocation-backed prefix views.
    No pointers escape their MLX arrays, and no class closure retains models,
    weights or request state. Wider verification retains full-bank bindings.
    """
    if env_falsey("RAPID_MLX_QWEN35_AFFINE4") or not mx.metal.is_available():
        return 0
    if not install_enabled("qwen35_affine4", mx, route="qwen35_affine4_install"):
        return 0
    named = getattr(model, "named_modules", None)
    if not callable(named):
        return 0
    blocks = [b for _, b in named() if _compatible(b)]
    enrolled = 0
    with _LOCK:
        for block in blocks:
            if getattr(block, "_rapid_affine4", False):
                continue
            try:
                projection = block.shared_expert_gate
                weight = mx.dequantize(
                    projection.weight,
                    projection.scales.astype(mx.float32),
                    projection.biases.astype(mx.float32),
                    group_size=64,
                    bits=projection.bits,
                )
                mx.eval(weight)
                object.__setattr__(block, "_rapid_affine4_shared_weight", weight)
                object.__setattr__(
                    block,
                    "_rapid_affine4_shared_folded",
                    False,
                )
                cls = type(block)
                original = getattr(cls, "_rapid_affine4_original", cls.__call__)
                # Deterministic probe: loading must not advance sampling RNG.
                x = mx.sin(mx.arange(2048, dtype=mx.float32) * 0.731)
                x = x.reshape(1, 1, 2048).astype(mx.bfloat16)
                expected = original(block, x).astype(mx.float32)
                actual_8 = forward(block, x)
                actual = actual_8.astype(mx.float32)
                error = mx.sqrt(
                    mx.mean(mx.square(expected - actual))
                    / mx.maximum(mx.mean(mx.square(expected)), 1e-12)
                )
                mx.eval(error)
                if not 0 <= error.item() <= 0.02:
                    raise ValueError("relative RMS error exceeds 2%")
                object.__setattr__(
                    block,
                    "_rapid_affine4_shared_folded",
                    _folded_compatible(block)
                    and _probe_folded_bit_identical(block, x, actual_8),
                )
                _patch_class(cls)
                object.__setattr__(
                    block, "_rapid_affine4_max_width", _max_width(block.switch_mlp)
                )
                object.__setattr__(block, "_rapid_affine4", True)
                enrolled += 1
            except Exception:
                if hasattr(block, "_rapid_affine4_shared_folded"):
                    object.__delattr__(block, "_rapid_affine4_shared_folded")
                if hasattr(block, "_rapid_affine4_shared_weight"):
                    object.__delattr__(block, "_rapid_affine4_shared_weight")
                logger.warning(
                    "Affine4 probe declined block; using stock path", exc_info=True
                )
    if enrolled:
        logger.info("[qwen35_affine4] enrolled %d MoE blocks", enrolled)
    return enrolled
