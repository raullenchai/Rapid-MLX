# SPDX-License-Identifier: Apache-2.0
"""Counting-sort prefill and fused combine around the existing expert GEMMs.

MLX 0.32.5 bf16/fp16 weighted sums accumulate sequentially in T (0.0 diff vs
sequential T, up to 0.0625 vs fp32 in bf16), and Sigmoid evaluates
1/(1+precise::exp(abs(x))) in T. Combine mirrors both for bit-exact parity.
"""

from functools import cache
from typing import Any

import mlx.core as mx

from .._env import env_falsey


@cache
def _count_blocks_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qwen4_moe_count_blocks",
        input_names=["indices"],
        output_names=["block_counts"],
        source=r"""
        uint tid=thread_position_in_threadgroup.x, bid=threadgroup_position_in_grid.x;
        uint n=uint(indices_shape[0]); threadgroup atomic_uint hist[E];
        if (tid<E) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=bid*1024+tid; i<min(n,(bid+1)*1024); i+=256)
            atomic_fetch_add_explicit(&hist[indices[i]], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid<E) block_counts[bid*E+tid]=atomic_load_explicit(&hist[tid], memory_order_relaxed);
        """,
    )


@cache
def _scan_offsets_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qwen4_moe_scan_offsets",
        input_names=["block_counts"],
        output_names=["block_offsets"],
        source=r"""
        uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
        uint nb=uint(block_counts_shape[0]), total=0; threadgroup uint sums[8];
        if (tid<E) for (uint b=0; b<nb; ++b) {
            block_offsets[b*E+tid]=total; total+=block_counts[b*E+tid];
        }
        uint prefix=simd_prefix_exclusive_sum(total); if (lane==31) sums[sg]=prefix+total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg==0) {
            uint v=lane<8?sums[lane]:0, p=simd_prefix_exclusive_sum(v);
            if (lane<8) sums[lane]=p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint expert_base=prefix+sums[sg]; if (tid<E) for (uint b=0; b<nb; ++b) block_offsets[b*E+tid]+=expert_base;
        """,
    )


@cache
def _scatter_perm_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qwen4_moe_scatter_perm",
        input_names=["indices", "block_offsets"],
        output_names=["tok_idx", "idx_sorted", "inv_order"],
        source=r"""
        uint tid=thread_position_in_threadgroup.x, bid=threadgroup_position_in_grid.x;
        uint n=uint(indices_shape[0]); threadgroup atomic_uint cursor[E];
        if (tid<E) atomic_store_explicit(&cursor[tid], block_offsets[bid*E+tid], memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint flat=bid*1024+tid; flat<min(n,(bid+1)*1024); flat+=256) {
            uint e=indices[flat], pos=atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            tok_idx[pos]=flat/K; idx_sorted[pos]=e; inv_order[flat]=pos;
        }
        """,
    )


@cache
def _gather_x_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qwen4_moe_gather_x",
        input_names=["x", "tok_idx"],
        output_names=["x_sorted"],
        source=r"""
        uint tid=thread_position_in_threadgroup.x; size_t row=threadgroup_position_in_grid.y;
        constexpr uint VECS=H/8; auto src=reinterpret_cast<device const uint4*>(x);
        auto dst=reinterpret_cast<device uint4*>(x_sorted);
        for (uint j=tid; j<VECS; j+=256) dst[row*VECS+j]=src[size_t(tok_idx[row])*VECS+j];
        """,
    )


@cache
def _combine_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qwen4_moe_combine",
        input_names=["y_sorted", "inv_order", "scores", "shared", "glog"],
        output_names=["out"],
        source=r"""
        uint tid=thread_position_in_threadgroup.x; size_t tok=threadgroup_position_in_grid.y;
        threadgroup uint tg_pos[K]; threadgroup float tg_w[K], tg_sg;
        if (tid<K) { tg_pos[tid]=inv_order[tok*K+tid]; tg_w[tid]=float(scores[tok*K+tid]); }
        if (tid==0) {
            T gx=glog[tok]; auto y=1/(1+metal::precise::exp(metal::abs(gx))); tg_sg=float(T((gx<0)?y:1-y));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint VECS=H/8; for (uint j=tid; j<VECS; j+=256) {
            union Pack { uint4 v; T e[8]; } acc, val, sh;
            for (uint i=0; i<8; ++i) acc.e[i]=T(0);
            for (uint k=0; k<K; ++k) {
                val.v=reinterpret_cast<device const uint4*>(y_sorted)[size_t(tg_pos[k])*VECS+j];
                for (uint i=0; i<8; ++i)
                    acc.e[i]=T(float(acc.e[i])+float(T(float(val.e[i])*tg_w[k])));
            }
            sh.v=reinterpret_cast<device const uint4*>(shared)[tok*VECS+j];
            for (uint i=0; i<8; ++i) acc.e[i]=T(float(acc.e[i])+float(T(tg_sg*float(sh.e[i]))));
            reinterpret_cast<device uint4*>(out)[tok*VECS+j]=acc.v;
        }
        """,
    )


def counting_sort_permute(
    x: mx.array, indices: mx.array, num_experts: int
) -> tuple[mx.array, mx.array, mx.array]:
    k, h, n = indices.shape[-1], x.shape[-1], indices.size
    flat = indices.flatten().astype(mx.uint32)
    nb = (n + 1023) // 1024
    spec: dict[str, Any] = dict(template=[("E", num_experts)], threadgroup=(256, 1, 1))
    spec.update(output_shapes=[(nb, num_experts)], output_dtypes=[mx.uint32])
    counts = _count_blocks_kernel()(inputs=[flat], grid=(256 * nb, 1, 1), **spec)
    offsets = _scan_offsets_kernel()(inputs=counts, grid=(256, 1, 1), **spec)
    tok, idx, inv = _scatter_perm_kernel()(
        inputs=[flat, *offsets],
        template=[("E", num_experts), ("K", k)],
        grid=(256 * nb, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n,)] * 3,
        output_dtypes=[mx.uint32] * 3,
    )
    xs = _gather_x_kernel()(
        inputs=[x, tok],
        template=[("T", x.dtype), ("H", h)],
        grid=(256, n, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n, 1, h)],
        output_dtypes=[x.dtype],
    )[0]
    return xs, idx, inv


def fused_combine(
    y_sorted: mx.array,
    inv_order: mx.array,
    scores: mx.array,
    shared: mx.array,
    glog: mx.array,
) -> mx.array:
    b, s, h = shared.shape
    out: mx.array = _combine_kernel()(
        inputs=[y_sorted, inv_order, scores, shared, glog],
        template=[("T", shared.dtype), ("K", scores.shape[-1]), ("H", h)],
        grid=(256, b * s, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shared.shape],
        output_dtypes=[shared.dtype],
    )[0]
    return out


def moe_prefill_decline_reason(
    block: Any,
    x: mx.array,
    indices: mx.array,
    scores: mx.array,
    *,
    target_verify: bool = False,
) -> str | None:
    if env_falsey("RAPID_MLX_QWEN4_MOE_PREFILL_FUSED"):
        return "disabled"
    if target_verify:
        return "target_verify"
    if block.training or block.sharding_group is not None:
        return "training_or_sharded"
    if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        return "no_metal"
    if x.ndim != 3 or x.shape[1] <= 1:
        return "decode_or_rank"
    if (
        x.dtype not in (mx.bfloat16, mx.float16)
        or scores.dtype != x.dtype
        or indices.dtype not in (mx.uint32, mx.int32)
    ):
        return "dtype"
    if (
        indices.ndim != 3
        or indices.shape != scores.shape
        or indices.shape[:2] != x.shape[:2]
    ):
        return "shape"
    total = x.shape[0] * x.shape[1] * indices.shape[-1]
    if (
        total < 64
        or not 1 <= block.num_experts <= 256
        or not 1 <= indices.shape[-1] <= 16
        or x.shape[-1] % 8 != 0
    ):
        return "dims"
    return None


def fused_moe_prefill_forward(
    block: Any, x: mx.array, indices: mx.array, scores: mx.array
) -> mx.array:
    xs, idx, inv = counting_sort_permute(x, indices, block.num_experts)
    mlp = block.switch_mlp
    gate_up = getattr(mlp, "gate_up_proj", None)
    if gate_up is not None:
        gate, up = mx.split(gate_up(xs, idx, sorted_indices=True), 2, axis=-1)
    else:
        up = mlp.up_proj(xs, idx, sorted_indices=True)
        gate = mlp.gate_proj(xs, idx, sorted_indices=True)
    ys = mlp.down_proj(mlp.activation(up, gate), idx, sorted_indices=True)
    return fused_combine(
        ys, inv, scores, block.shared_expert(x), block.shared_expert_gate(x)
    )
