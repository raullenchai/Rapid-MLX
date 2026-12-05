# SPDX-License-Identifier: Apache-2.0
"""Fail-closed, below-budget single-token QSA preparation."""

from dataclasses import dataclass
from functools import cache

import mlx.core as mx
import mlx.nn as nn

from .._env import env_falsey

_NORM_CLS = None


def _zero_centered_norm_cls():
    global _NORM_CLS
    if _NORM_CLS is None:
        from ..models.qwen4_exp import ZeroCenteredRMSNorm

        _NORM_CLS = ZeroCenteredRMSNorm
    return _NORM_CLS


@mx.compile
def _qsa_output_gate(output: mx.array, gate: mx.array) -> mx.array:
    return output * mx.sigmoid(gate)


@cache
def _eps(value):
    result = mx.array([value], mx.float32)
    mx.eval(result)
    return result


@cache
def _prep_kernel():
    return mx.fast.metal_kernel(
        name="rapid_qwen4_qsa_decode_prep",
        input_names=[
            "qkvi",
            "q_w",
            "k_w",
            "idx_k_w",
            "inv_freq",
            "raw_ring_in",
            "params",
            "eps",
        ],
        output_names=[
            "q_out",
            "k_out",
            "v_out",
            "gate_out",
            "raw_ring_out",
            "comp_k_out",
        ],
        source=r"""
uint lane = thread_position_in_threadgroup.x;
uint tg = threadgroup_position_in_grid.x;
constexpr int QK_PER = D / 32, IDX_PER = IDX_D / 32;
constexpr int ROT_CHUNKS = HALF_ROT / 32;
int kv_pos = params[0], idx_pos = params[1];
if (tg < QH + KVH) {
    bool is_q = tg < QH;
    int kh = int(tg) - QH;
    int base = is_q ? int(tg)*D*2 : QH*D*2 + kh*D;
    float qv[QK_PER], sumsq = 0.0f;
    for (int i=0; i<QK_PER; ++i) {
        int d = lane + i*32;
        qv[i] = float(qkvi[base+d]);
        sumsq += qv[i]*qv[i];
        if (is_q) gate_out[tg*D+d] = qkvi[base+D+d];
        else v_out[kh*D+d] = qkvi[QH*D*2+KVH*D+kh*D+d];
    }
    sumsq = simd_sum(sumsq);
    float inv_rms = metal::precise::rsqrt(sumsq / float(D) + eps[0]);
    for (int i=0; i<QK_PER; ++i) {
        int d = lane + i*32;
        float w = is_q ? float(q_w[d]) : float(k_w[d]);
        qv[i] = float(T((qv[i]*inv_rms)*(1.0f+w)));
    }
    for (int r=0; r<ROT_CHUNKS; ++r) {
        float angle = float(kv_pos)*inv_freq[r*32+lane];
        float c = metal::cos(angle), s = metal::sin(angle);
        float v0 = qv[r], v1 = qv[r+ROT_CHUNKS];
        qv[r] = v0*c-v1*s;
        qv[r+ROT_CHUNKS] = v1*c+v0*s;
    }
    for (int i=0; i<QK_PER; ++i) {
        int d = lane+i*32;
        if (is_q) q_out[tg*D+d] = T(qv[i]);
        else k_out[kh*D+d] = T(qv[i]);
    }
} else {
    int slot = params[2], do_comp = params[3];
    float pooled[IDX_PER];
    for (int i=0; i<IDX_PER; ++i) {
        int d = lane+i*32;
        float acc = 0.0f;
        for (int r=0; r<RING_SLOTS; ++r) {
            T val = (r == slot) ? qkvi[IDX_K_OFF+d] : raw_ring_in[r*IDX_D+d];
            raw_ring_out[r*IDX_D+d] = val;
            acc += float(val);
        }
        pooled[i] = float(T(acc / float(RING_SLOTS)));
    }
    if (do_comp != 0) {
        float sumsq = 0.0f;
        for (int i=0; i<IDX_PER; ++i) sumsq += pooled[i]*pooled[i];
        sumsq = simd_sum(sumsq);
        float inv_rms = metal::precise::rsqrt(sumsq / float(IDX_D) + eps[0]);
        for (int i=0; i<IDX_PER; ++i) {
            int d = lane+i*32;
            pooled[i] = float(T((pooled[i]*inv_rms)*(1.0f+float(idx_k_w[d]))));
        }
        for (int r=0; r<ROT_CHUNKS; ++r) {
            float angle = float(idx_pos+1-RING_SLOTS)*inv_freq[r*32+lane];
            float c = metal::cos(angle), s = metal::sin(angle);
            float v0 = pooled[r], v1 = pooled[r+ROT_CHUNKS];
            pooled[r] = v0*c-v1*s;
            pooled[r+ROT_CHUNKS] = v1*c+v0*s;
        }
        for (int i=0; i<IDX_PER; ++i) comp_k_out[lane+i*32] = T(pooled[i]);
    }
}
""",
    )


@dataclass
class _Plan:
    dtype: object
    in_dims: int
    weight: mx.array
    scales: mx.array | None = None
    biases: mx.array | None = None
    bits: int = 0
    group_size: int = 0
    fast_meta: tuple | None = None

    def __call__(self, x):
        if self.scales is None:
            return x @ self.weight.T
        return mx.quantized_matmul(
            x,
            self.weight,
            self.scales,
            self.biases,
            transpose=True,
            bits=self.bits,
            group_size=self.group_size,
        )


def _refs(parts):
    return tuple(
        ref
        for p in parts
        for ref in (p, p.get("weight"), p.get("scales"), p.get("biases"), p.get("bias"))
    )


def _parts_match(parts, cached_refs) -> bool:
    i = 0
    for p in parts:
        if (
            p is not cached_refs[i]
            or p.get("weight") is not cached_refs[i + 1]
            or p.get("scales") is not cached_refs[i + 2]
            or p.get("biases") is not cached_refs[i + 3]
            or p.get("bias") is not cached_refs[i + 4]
        ):
            return False
        i += 5
    return True


def _qkvi_plan(attn, dtype):
    parts = (attn.q_proj, attn.k_proj, attn.v_proj, attn.indexer.index_qk_proj)
    prior = getattr(attn, "_rapid_qsa_decode_plan", None)
    if prior is not None and prior[1] == dtype and _parts_match(parts, prior[0]):
        return prior[3]
    refs = _refs(parts)
    metadata = tuple(
        (
            type(p),
            getattr(p, "mode", None),
            getattr(p, "bits", None),
            getattr(p, "group_size", None),
        )
        for p in parts
    )
    if (
        prior is not None
        and prior[1] == dtype
        and prior[2] == metadata
        and all(a is b for a, b in zip(refs, prior[0]))
    ):
        return prior[3]
    plan = None
    quantized = all(
        type(p) is nn.QuantizedLinear
        and p.mode == "affine"
        and p.get("bias") is None
        and p.get("biases") is not None
        for p in parts
    )
    linear = all(
        type(p) is nn.Linear and p.get("bias") is None and p.weight.dtype == dtype
        for p in parts
    )
    if quantized:
        uniform = (
            len(
                {
                    (
                        p.bits,
                        p.group_size,
                        p.weight.shape[1],
                        p.scales.shape[1],
                        p.weight.dtype,
                        p.scales.dtype,
                        p.biases.dtype,
                    )
                    for p in parts
                }
            )
            == 1
        )
    else:
        uniform = linear and len({p.weight.shape[1] for p in parts}) == 1
    if uniform:
        try:
            names = ("weight", "scales", "biases") if quantized else ("weight",)
            banks = {
                name: mx.concatenate([getattr(p, name) for p in parts], axis=0)
                for name in names
            }
            mx.eval(*banks.values())
            first = parts[0]
            n = (
                first.scales.shape[1] * first.group_size
                if quantized
                else first.weight.shape[1]
            )
            candidate = _Plan(
                dtype,
                n,
                **banks,
                **(
                    {"bits": first.bits, "group_size": first.group_size}
                    if quantized
                    else {}
                ),
            )
            widths = [p.weight.shape[0] for p in parts]
            bounds = [sum(widths[:i]) for i in range(1, 4)]
            probe = mx.sin(mx.arange(n, dtype=mx.float32)).astype(dtype)[None, None]
            actual = mx.split(candidate(probe), bounds, axis=-1)
            verified = all(
                mx.array_equal(a.view(mx.uint16), p(probe).view(mx.uint16)).item()
                for a, p in zip(actual, parts)
            )
        except (ValueError, RuntimeError):
            verified = False
        if verified:
            start = 0
            for p, width in zip(parts, widths):
                for name, bank in banks.items():
                    setattr(p, name, bank[start : start + width])
                start += width
            plan = candidate
            refs = _refs(parts)
    object.__setattr__(attn, "_rapid_qsa_decode_plan", (refs, dtype, metadata, plan))
    return plan


def fused_qsa_decode_forward(
    attn, x, kv_cache, index_cache, *, mask=None, record_rollback=False, inv_freq
) -> tuple[mx.array | None, str | None]:
    if env_falsey("RAPID_MLX_QWEN4_FUSED_QSA_DECODE"):
        return None, "disabled"
    if attn.training or not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None, "device_or_training"
    if x.ndim != 3 or x.shape[:2] != (1, 1) or x.dtype not in (mx.bfloat16, mx.float16):
        return None, "input"
    if mask is not None or record_rollback:
        return None, "mask_or_rollback"
    if kv_cache is None or hasattr(kv_cache, "bits") or index_cache is None:
        return None, "cache"
    if (
        any(index_cache._pending_left_padding)
        or index_cache._valid_until is not None
        or len(index_cache._offsets) != 1
    ):
        return None, "index_cache"
    idx = attn.indexer
    d, idim, rot = attn.head_dim, idx.head_dim, attn.rotary_dim
    qh, kvh, ratio = (
        attn.num_attention_heads,
        attn.num_key_value_heads,
        idx.compress_ratio,
    )
    if not (
        all(v % 32 == 0 and 64 <= v <= 512 for v in (d, idim))
        and rot > 0
        and rot % 64 == 0
        and rot <= min(d, idim)
        and qh > 0
        and kvh > 0
        and qh % kvh == 0
        and idx.num_kv_heads == 1
        and ratio > 0
        and idx.rotary_dim == rot
    ):
        return None, "geometry"
    if type(kv_cache.offset) is not int:
        return None, "offset"
    physical_length = int(getattr(kv_cache, "_idx", kv_cache.size())) + 1
    if physical_length // ratio > idx.block_topk:
        return None, "sparse_budget"
    ring = index_cache.raw_ring
    if (
        ring is None
        or ring.shape != (1, ratio, idim)
        or ring.dtype != x.dtype
        or index_cache.compress_ratio != ratio
    ):
        return None, "raw_ring"
    norm_cls = _zero_centered_norm_cls()

    norms = (attn.q_norm, attn.k_norm, idx.k_layernorm)
    if not all(
        type(n) is norm_cls
        and n.group_size is None
        and n.fast_rmsnorm_mode == "stock"
        and n.eps == norms[0].eps
        and n.weight.dtype == norms[0].weight.dtype
        and n.weight.shape == (width,)
        for n, width in zip(norms, (d, d, idim))
    ) or norms[0].weight.dtype not in (mx.float32, mx.bfloat16, mx.float16):
        return None, "norm"
    if inv_freq.shape != (rot // 2,) or inv_freq.dtype != mx.float32:
        return None, "inv_freq"
    pos = index_cache._offsets[0]
    if not (
        type(pos) is int and 0 <= pos < 2**31 - 1 and 0 <= kv_cache.offset < 2**31 - 1
    ):
        return None, "offset"
    compressed = index_cache.compressed_keys
    if (
        len(index_cache._compressed_counts) != 1
        or index_cache._compressed_counts[0] != pos // ratio
        or index_cache.step <= 0
        or (compressed is None and pos // ratio != 0)
        or (
            compressed is not None
            and (
                compressed.ndim != 3
                or compressed.shape[0] != 1
                or compressed.shape[2] != idim
                or compressed.dtype != x.dtype
                or compressed.shape[1] < pos // ratio
            )
        )
    ):
        return None, "compressed_cache"
    plan = _qkvi_plan(attn, x.dtype)
    expected_widths = (qh * d * 2, kvh * d, kvh * d, (idx.num_heads + 1) * idim)
    if (
        plan is None
        or plan.dtype != x.dtype
        or plan.in_dims != x.shape[-1]
        or tuple(
            p.weight.shape[0]
            for p in (attn.q_proj, attn.k_proj, attn.v_proj, idx.index_qk_proj)
        )
        != expected_widths
    ):
        return None, "projection"
    do_comp = (pos + 1) % ratio == 0
    fast_meta = plan.fast_meta
    nw_dtype = norms[0].weight.dtype
    eps_val = norms[0].eps
    meta_key = (x.dtype, nw_dtype, qh, kvh, d, rot, idim, idx.num_heads, ratio, eps_val)
    if fast_meta is None or fast_meta[0] != meta_key:
        kernel = _prep_kernel()
        eps_arr = _eps(eps_val)
        template = [
            ("T", x.dtype),
            ("WT", nw_dtype),
            ("QH", qh),
            ("KVH", kvh),
            ("D", d),
            ("HALF_ROT", rot // 2),
            ("IDX_D", idim),
            ("IDX_K_OFF", qh * d * 2 + 2 * kvh * d + idx.num_heads * idim),
            ("RING_SLOTS", ratio),
        ]
        grid = ((qh + kvh + 1) * 32, 1, 1)
        output_shapes = [
            (1, qh, 1, d),
            (1, kvh, 1, d),
            (1, kvh, 1, d),
            (1, 1, qh * d),
            (1, ratio, idim),
            (1, 1, idim),
        ]
        output_dtypes = [x.dtype] * 6
        fast_meta = (
            meta_key,
            kernel,
            eps_arr,
            template,
            grid,
            output_shapes,
            output_dtypes,
        )
        plan.fast_meta = fast_meta
    _, kernel, eps_arr, template, grid, output_shapes, output_dtypes = fast_meta
    qkvi = plan(x)
    q, k, v, gate, ring, comp = kernel(
        inputs=[
            qkvi,
            norms[0].weight,
            norms[1].weight,
            norms[2].weight,
            inv_freq,
            ring,
            mx.array([kv_cache.offset, pos, pos % ratio, int(do_comp)], mx.int32),
            eps_arr,
        ],
        template=template,
        grid=grid,
        threadgroup=(32, 1, 1),
        output_shapes=output_shapes,
        output_dtypes=output_dtypes,
    )
    index_cache.raw_ring = ring
    index_cache._offsets[0] += 1
    if do_comp:
        start = index_cache._compressed_counts[0]
        new_count = start + 1
        compressed = index_cache.compressed_keys
        if compressed is None:
            capacity = ((new_count + index_cache.step - 1) // index_cache.step) * (
                index_cache.step
            )
            compressed = mx.zeros((1, capacity, idim), x.dtype)
        elif new_count > compressed.shape[1]:
            capacity = ((new_count + index_cache.step - 1) // index_cache.step) * (
                index_cache.step
            )
            compressed = mx.concatenate(
                [
                    compressed,
                    mx.zeros((1, capacity - compressed.shape[1], idim), x.dtype),
                ],
                axis=1,
            )
        compressed[0, start:new_count, :] = comp[0]
        index_cache.compressed_keys = compressed
        index_cache._compressed_counts[0] = new_count
    keys, values = kv_cache.update_and_fetch(k, v)
    output = mx.fast.scaled_dot_product_attention(
        q, keys, values, scale=attn.scale, mask=None
    )
    output = output.transpose(0, 2, 1, 3).reshape(1, 1, -1)
    out = attn.o_proj(_qsa_output_gate(output, gate))
    deps = [ring, index_cache.compressed_keys] if do_comp else [ring]
    return mx.depends(out, deps), None
