# SPDX-License-Identifier: Apache-2.0
"""Vendored MLX text model for the Qwen4-Exp architecture.

The implementation is intentionally architecture-driven: every optional
component is admitted from the checkpoint's typed ``text_config`` fields.
There are no repository-name aliases or compatibility approximations here.

M1 implements the target text decoder.  The checkpoint's MTP and vision
modules are deliberately ignored by :meth:`Model.sanitize` until their own
milestones have independent numerical and lifecycle coverage.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import cache, partial
from typing import TYPE_CHECKING, Any, cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .. import _mlx_compat as _mlx_compat
from .._env import env_falsey, env_truthy
from ..qwen4_fastpath_stats import record as record_fastpath
from ..qwen4_fastpath_stats import trace_forward

if TYPE_CHECKING:
    from .qwen4_loop import Qwen4Loop

_mlx_compat.install()

from mlx_lm.models.base import (  # noqa: E402
    BaseModelArgs,
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import CacheList, KVCache  # noqa: E402
from mlx_lm.models.gated_delta import compute_g, gated_delta_update  # noqa: E402
from mlx_lm.models.rope_utils import initialize_rope  # noqa: E402
from mlx_lm.models.switch_layers import SwitchGLU  # noqa: E402

from ..kernels.qsa_block_sparse import (  # noqa: E402
    block_sparse_attention,
    block_sparse_decline_reason,
    block_sparse_layout_supported,
)
from ..kernels.qsa_indexed_splitk import (  # noqa: E402
    indexed_splitk_attention,
    indexed_splitk_decline_reason,
    indexed_splitk_layout_supported,
)
from ..kernels.qsa_stage1 import (  # noqa: E402
    qsa_stage1_decline_reason,
    qsa_stage1_select,
    qsa_stage1_supported,
)
from ..kernels.qwen4_fused_gdn_decode import (  # noqa: E402
    _eps_array,
    _kernel,
    _launch_spec,
    admit_qwen4_fused_gdn_decode,
    fused_gdn_decode,
    fused_gdn_runtime_supported,
    probe_qwen4_fused_gdn_decode,
    qwen4_fused_gdn_decode,
)
from ..kernels.qwen4_fused_hc import fused_hc_forward  # noqa: E402
from ..kernels.qwen4_fused_qsa_decode import fused_qsa_decode_forward  # noqa: E402
from ..kernels.qwen4_moe_prefill import (  # noqa: E402
    fused_moe_prefill_forward,
    moe_prefill_decline_reason,
)
from .qwen4_exp_cache import QSAIndexCache, Qwen4ExpStateCache  # noqa: E402

_FUSED_GDN_DECODE = fused_gdn_decode

_FUSED_GDN_MODES = ("stock", "fused")
_FUSED_GDN_DEFAULT = env_truthy("RAPID_MLX_QWEN4_FUSED_GDN_DECODE")
_FAST_RMSNORM_MODES = ("stock", "fast_fp32")
_FAST_RMSNORM_DEFAULT = (
    "fast_fp32" if env_truthy("RAPID_MLX_QWEN4_FAST_RMSNORM") else "stock"
)
_FUSED_HC_MODES = ("stock", "fused")
_FUSED_HC_DEFAULT = "stock" if env_falsey("RAPID_MLX_QWEN4_FUSED_HC") else "fused"


@mx.compile
def _zero_centered_rms_norm(x, weight, eps):
    # Keep the residual-weight ABI and the single final activation cast. A
    # BF16 rms_norm followed by a gain multiply rounds at a different boundary.
    dtype = x.dtype
    x = x.astype(mx.float32)
    x = x * mx.rsqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + eps)
    return (x * (1.0 + weight.astype(mx.float32))).astype(dtype)


@partial(mx.compile, shapeless=True)
def _normalize_gdn_qk(query, key, inv_scale):
    # Upstream mlx-lm layers/recurrent.py uses fused RMSNorm here (MIT,
    # Copyright © 2025 Apple Inc.). Compile Rapid's L2 equations instead:
    # retain epsilon after sum and the intermediate BF16 rounding boundaries.
    query = query * mx.rsqrt(mx.sum(mx.square(query), axis=-1, keepdims=True) + 1e-6)
    key = key * mx.rsqrt(mx.sum(mx.square(key), axis=-1, keepdims=True) + 1e-6)
    return query * inv_scale, key


@partial(mx.compile, shapeless=True)
def _gdn_output_gate(normalized, gate, activation):
    dtype = normalized.dtype
    gate = gate.astype(mx.float32)
    gate = mx.sigmoid(gate) if activation == "sigmoid" else nn.silu(gate)
    return (normalized.astype(mx.float32) * gate).astype(dtype)


# Decode and verify steps feed the PLE short convolution only a handful of new
# rows; above this the stock grouped convolution is kept.
_PLE_SHIFTED_CONV_MAX_ROWS = 16
_eager_dispatch_interval_cache: int | None = None


def _eager_dispatch_interval() -> int:
    """Layers between mid-graph submissions on the short-input decode path.

    Resolved once per process from the device's Lattice profile.
    """
    global _eager_dispatch_interval_cache
    if _eager_dispatch_interval_cache is None:
        from ..lattice.scheduling import qwen4_eager_dispatch_interval

        _eager_dispatch_interval_cache = qwen4_eager_dispatch_interval()
    return _eager_dispatch_interval_cache


_PLE_QUANT_GATHER_CHUNK = 8
_PLE_DENSE_GATHER_CHUNK = 28


def _leading_row_alias(array: mx.array) -> mx.array:
    # Bind a leading alias to avoid full-table command-buffer accounting.
    # Retain the buffer address and >= 8 elements to force a device binding.
    rows = max(1, -(-8 // max(1, array.shape[-1] if array.ndim else 1)))
    if array.ndim < 2 or rows >= array.shape[0]:
        return array
    view = array[:rows]
    mx.eval(array, view)

    def address(a):
        return np.frombuffer(memoryview(a), dtype=np.uint8).ctypes.data

    aliases = memoryview(view).c_contiguous and address(view) == address(array)
    return view if aliases else array


@cache
def _ple_quant_column_gather_kernel(cols: int):
    names = [f"{prefix}{c}" for prefix in ("w", "s", "b") for c in range(cols)]
    cases = "".join(f"case {c}: COPY_Q(w{c}, s{c}, b{c}); break;" for c in range(cols))
    return mx.fast.metal_kernel(
        name=f"ple_quant_columns_{cols}",
        input_names=["idx", "starts", *names],
        output_names=["packed", "sb"],
        source=rf"""
        #define COPY_Q(W, S, B) \
        for (int j=0; j<WORDS; ++j) packed[out_idx*WORDS+j] = W[(size_t)local*WORDS+j]; \
        for (int g=0; g<GROUPS; ++g) {{ \
            sb[out_idx*GROUPS+g] = S[(size_t)local*GROUPS+g]; \
            sb[((size_t)threads_per_grid.x*{cols}+out_idx)*GROUPS+g] = B[(size_t)local*GROUPS+g]; \
        }}
        uint r = thread_position_in_grid.x, c = thread_position_in_grid.y;
        int64_t local = idx[(size_t)r * TOTAL_COLS + COL_OFFSET + c] - starts[c];
        size_t out_idx = (size_t)r * {cols} + c;
        switch(c) {{ {cases} }}
        #undef COPY_Q
        """,
    )


@cache
def _ple_dense_column_gather_kernel(cols: int):
    cases = "".join(f"case {c}: COPY_D(w{c}); break;" for c in range(cols))
    return mx.fast.metal_kernel(
        name=f"ple_dense_columns_{cols}",
        input_names=["idx", "starts", *[f"w{c}" for c in range(cols)]],
        output_names=["out"],
        source=rf"""
        #define COPY_D(W) \
        for (int j=0; j<DIMS; ++j) out[((size_t)r*{cols}+c)*DIMS+j] = W[(size_t)local*DIMS+j];
        uint r = thread_position_in_grid.x, c = thread_position_in_grid.y;
        int64_t local = idx[(size_t)r * TOTAL_COLS + COL_OFFSET + c] - starts[c];
        switch(c) {{ {cases} }}
        #undef COPY_D
        """,
    )


@mx.compile
def _depthwise_dilated_conv(x, weight, dilation):
    """Depthwise ``Conv1d`` over ``x`` as one multiply-add per kernel tap.

    ``weight`` has the ``nn.Conv1d`` layout ``(channels, kernel, 1)``. The
    grouped convolution kernel is slow for the few rows a decode step feeds
    it. Compiled, the shifted sum is one fused kernel per row count; it
    accumulates in float32 and rounds once to the input dtype.
    """
    kernel = weight.shape[1]
    taps = weight[:, :, 0].T.astype(mx.float32)
    rows = x.shape[1] - (kernel - 1) * dilation
    out = x[:, :rows].astype(mx.float32) * taps[0]
    for k in range(1, kernel):
        start = k * dilation
        out = out + x[:, start : start + rows].astype(mx.float32) * taps[k]
    return out.astype(x.dtype)


@mx.compile
def _hc_read(mix, streams):
    return mx.mean(mx.sigmoid(mix).reshape(streams.shape) * streams, axis=-2)


@mx.compile
def _hc_inject(output, residual, injection):
    injected = output[..., None, :] * injection[..., :, None]
    return residual + injected.flatten(-2)


@mx.compile
def _moe_route(logits, top_k, norm_topk_prob):
    # Retain full-softmax selection: a BF16 softmax can tie logits that were
    # distinct before rounding, so selecting logits directly can change experts.
    gates = mx.softmax(logits, axis=-1, precise=True)
    indices = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
    scores = mx.take_along_axis(gates, indices, axis=-1)
    if norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    return indices, scores


@mx.compile
def _ngram_ids(history, mults, sizes, offsets, eos_ids, ngram_size, heads_per_ngram):
    # Adapted from mlx-lm models/qwen4_exp/layers.py (MIT,
    # Copyright © 2026 Apple Inc.): slice only the new-token windows and
    # accumulate each longer hash from the preceding one. Keep Rapid's reset
    # at *every* declared EOS and its global sharded/sidecar row addresses.
    context = ngram_size - 1
    length = history.shape[1] - context
    mixed = history[:, context:] * mults[0]
    blocked = mx.zeros((history.shape[0], length), dtype=mx.bool_)
    rows = []
    for shift in range(1, ngram_size):
        older = history[:, context - shift : context - shift + length]
        for eos in eos_ids:
            blocked = blocked | (older == eos)
        token = mx.where(blocked, eos_ids[0], older)
        mixed = mx.bitwise_xor(mixed, token * mults[shift])
        start = (shift - 1) * heads_per_ngram
        end = start + heads_per_ngram
        rows.append(
            mx.remainder(mixed[..., None], sizes[start:end]) + offsets[start:end]
        )
    return mx.concatenate(rows, axis=-1)


@mx.compile
def _ngram_ids_and_state(
    previous, input_ids, mults, sizes, offsets, eos_ids, ngram_size, heads_per_ngram
):
    history = mx.concatenate([previous, input_ids.astype(mx.int64)], axis=1)
    return _ngram_ids(
        history, mults, sizes, offsets, eos_ids, ngram_size, heads_per_ngram
    ), history[:, -(ngram_size - 1) :]


# Adapted from mlx-lm kernels/gated_delta.py, _make_gated_delta_packed_kernel.
# Copyright © 2025 Apple Inc. Used under the MIT License.
@cache
def _qwen4_packed_gdn_kernel():
    """Eight value rows per SIMD group, preserving the upstream reduction tree."""
    if not mx.metal.is_available():
        return None

    source = r"""
        constexpr int lanes_per_row = 4;
        constexpr int rows_per_simdgroup = 32 / lanes_per_row;
        constexpr int values_per_lane = Dk / lanes_per_row;
        constexpr int partials_per_lane = values_per_lane / 4;

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto lane = thread_index_in_simdgroup;
        auto row_in_simdgroup = lane / lanes_per_row;
        auto lane_in_row = lane & (lanes_per_row - 1);
        auto row_group = thread_position_in_grid.y;
        auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

        // q, k: [B, T, Hk, Dk]
        auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;

        // v, y: [B, T, Hv, Dv]
        auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
        y += (b_idx * T * Hv + hv_idx) * Dv;

        // state_in, state_out: [B, Hv, Dv, Dk]
        auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

        float state[values_per_lane];
        for (int i = 0; i < values_per_lane; ++i) {
          state[i] = static_cast<float>(i_state[i]);
        }

        // g, beta: [B, T, Hv]
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float gt = static_cast<float>(g_[hv_idx]);

          // Partials mirror the generic kernel: each 4-element chain is one
          // original lane's sequential accumulation.
          float part[partials_per_lane];
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] * gt;
              acc += state[e] * static_cast<float>(k_[e]);
            }
            part[pb] = acc;
          }
          // Butterfly levels xor 1,2,4 stay inside this lane (commutative
          // pairwise tree); levels xor 8,16 become the row-group shuffles.
          float kv_mem =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          kv_mem += simd_shuffle_xor(kv_mem, 1);
          kv_mem += simd_shuffle_xor(kv_mem, 2);

          auto delta =
              (static_cast<float>(v_[dv_idx]) - kv_mem) *
              static_cast<float>(beta_[hv_idx]);

          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] + static_cast<float>(k_[e]) * delta;
              acc += state[e] * static_cast<float>(q_[e]);
            }
            part[pb] = acc;
          }
          float out =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          out += simd_shuffle_xor(out, 1);
          out += simd_shuffle_xor(out, 2);
          if (lane_in_row == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }

          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }

        for (int i = 0; i < values_per_lane; ++i) {
          o_state[i] = static_cast<StT>(state[i]);
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_exp_gated_delta_step_packed_btree",
        input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
        output_names=["y", "state_out"],
        source=source,
    )


_NATIVE_GDN_PREFILL_MIN_TOKENS = 9
_NATIVE_GDN_PREFILL_HEADS = frozenset(
    {(16, 16), (16, 32), (16, 48), (16, 64), (24, 24), (32, 32)}
)


def _native_gdn_prefill(query, key, value, alpha, beta, a_log, dt_bias, state):
    native_fn = getattr(mx.fast, "gated_delta_update", None)
    if (
        native_fn is None
        or env_falsey("RAPID_MLX_QWEN4_NATIVE_GDN_PREFILL")
        or not _mlx_compat.native_gated_delta_version_supported()
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return None
    batch, length, key_heads, key_dim = key.shape
    value_heads, value_dim = value.shape[2:]
    if (
        length < _NATIVE_GDN_PREFILL_MIN_TOKENS
        or key_dim != 128
        or value_dim != 128
        or (key_heads, value_heads) not in _NATIVE_GDN_PREFILL_HEADS
        or query.shape != key.shape
        or not query.dtype == key.dtype == value.dtype
    ):
        return None
    if state is not None and (
        state.dtype != mx.float32
        or state.shape != (batch, value_heads, value_dim, key_dim)
    ):
        return None
    decay = compute_g(a_log, alpha, dt_bias)
    if decay.dtype != mx.float32:
        return None
    return tuple(native_fn(query, key, value, decay, mx.sigmoid(beta), state))


def _packed_gdn_decode(query, key, value, alpha, beta, a_log, dt_bias, state):
    if (
        state.dtype != mx.float32
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return None
    kernel = _qwen4_packed_gdn_kernel()
    batch, length, key_heads, key_dim = key.shape
    value_heads, value_dim = value.shape[2:]
    decay = compute_g(a_log, alpha, dt_bias)
    if decay.dtype != mx.float32:
        return None
    output, next_state = kernel(
        inputs=[query, key, value, decay, mx.sigmoid(beta), state, length],
        template=[
            ("InT", query.dtype),
            ("StT", state.dtype),
            ("Dk", key_dim),
            ("Dv", value_dim),
            ("Hk", key_heads),
            ("Hv", value_heads),
        ],
        grid=(32, value_dim // 8, batch * value_heads),
        threadgroup=(32, 2, 1),
        output_shapes=[(batch, length, value_heads, value_dim), state.shape],
        output_dtypes=[query.dtype, state.dtype],
    )
    return output, next_state


@dataclass
class TextModelArgs(BaseModelArgs):
    model_type: str = "qwen4_exp_text"
    hidden_size: int = 2560
    num_hidden_layers: int = 48
    vocab_size: int = 248320
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    attention_dropout: float = 0.0

    num_attention_heads: int = 24
    num_key_value_heads: int = 2
    head_dim: int = 256
    rope_parameters: dict[str, Any] | None = field(
        default_factory=lambda: {
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.25,
        }
    )
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0

    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"

    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 640
    shared_expert_intermediate_size: int = 640
    norm_topk_prob: bool = True

    hc_count: int = 4
    hc_lowrank: int = 320

    layer_types: list[str] | None = None
    full_attention_interval: int = 4
    indexer_n_heads: int | None = None
    indexer_kv_heads: int | None = None
    indexer_head_dim: int | None = None
    indexer_budget: int | None = None
    indexer_compress_ratio: int | None = None

    ple_layer_ids: list[int] = field(default_factory=list)
    ple_embed_dim: int | None = None
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 20_000_000
    make_ngram_vocab_size_divisible_by: int = 128
    split_ngram_parts: int = 128
    seed: int = 1234
    eos_token_id: int | list[int] | None = None
    mtp_num_hidden_layers: int = 0

    def __post_init__(self):
        rope = dict(self.rope_parameters or {})
        self.partial_rotary_factor = float(
            rope.get("partial_rotary_factor", self.partial_rotary_factor)
        )
        self.rope_theta = float(rope.get("rope_theta", self.rope_theta))
        self.ple_embed_dim = (
            self.hidden_size if self.ple_embed_dim is None else self.ple_embed_dim
        )
        self.ple_layer_ids = sorted(set(self.ple_layer_ids))
        if self.layer_types is None:
            self.layer_types = [
                "linear_attention"
                if (index + 1) % self.full_attention_interval
                else "qwen_sparse_attention"
                for index in range(self.num_hidden_layers)
            ]
        else:
            self.layer_types = [
                "qwen_sparse_attention"
                if kind in {"full_attention", "indexed_attention"}
                else kind
                for kind in self.layer_types
            ]
        self._validate()

    def _validate(self) -> None:
        layer_types = cast(list[str], self.layer_types)
        if len(layer_types) != self.num_hidden_layers:
            raise ValueError(
                "Qwen4-Exp layer_types must have one entry per decoder layer"
            )
        unsupported = set(layer_types) - {
            "linear_attention",
            "qwen_sparse_attention",
        }
        if unsupported:
            raise ValueError(
                f"Unsupported Qwen4-Exp layer types: {sorted(unsupported)}"
            )
        if self.hc_count <= 1 or self.hidden_size <= 0 or self.hc_lowrank <= 0:
            raise ValueError("Qwen4-Exp requires positive four-stream HC dimensions")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("linear value heads must be divisible by key heads")
        if self.output_gate_type != "sigmoid":
            raise ValueError(
                "Qwen4-Exp M1 supports the checkpoint-declared sigmoid GDN gate only"
            )
        qsa = (
            self.indexer_n_heads,
            self.indexer_kv_heads,
            self.indexer_head_dim,
            self.indexer_budget,
            self.indexer_compress_ratio,
        )
        if any(value is None for value in qsa):
            raise ValueError("Qwen4-Exp QSA requires the complete indexer contract")
        qsa_values = cast(tuple[int, int, int, int, int], qsa)
        if any(value <= 0 for value in qsa_values):
            raise ValueError("Qwen4-Exp indexer values must be positive")
        if self.indexer_kv_heads != 1:
            raise ValueError("Qwen4-Exp QSA requires one indexer KV head")
        if qsa_values[3] % qsa_values[4]:
            raise ValueError(
                "indexer_budget must be divisible by indexer_compress_ratio"
            )
        rotary_dim = int(self.head_dim * self.partial_rotary_factor)
        if rotary_dim > qsa_values[2]:
            raise ValueError("attention rotary dimensions must fit the QSA index head")
        if not 0 < self.num_experts_per_tok <= self.num_experts:
            raise ValueError("num_experts_per_tok must be within num_experts")
        ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        ple_embed_dim = cast(int, self.ple_embed_dim)
        if self.ple_layer_ids and ple_embed_dim % ngram_heads:
            raise ValueError(
                "PLE embedding width must divide evenly across n-gram heads"
            )
        if any(
            layer < 1 or layer > self.num_hidden_layers for layer in self.ple_layer_ids
        ):
            raise ValueError("ple_layer_ids are one-indexed decoder layer ids")
        if any(
            layer_types[layer - 1] != "linear_attention" for layer in self.ple_layer_ids
        ):
            raise ValueError("PLE is only valid on linear-attention layers")
        if self.ple_layer_ids and self.eos_token_id is None:
            raise ValueError("PLE requires eos_token_id for segment-local n-grams")
        if isinstance(self.eos_token_id, list) and not self.eos_token_id:
            raise ValueError("PLE eos_token_id list must not be empty")


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    text_config: dict[str, Any]
    # Per-load options: supplied through mlx-lm model_config, never inferred
    # from a process-global env flag or persisted into the source artifact.
    ple_offload_model_path: str | None = None
    ple_nvme_sidecar: str | None = None
    ple_nvme_model_path: str | None = None
    ple_nvme_cache_bytes: int = 0

    def __post_init__(self):
        if bool(self.ple_nvme_sidecar) != bool(self.ple_nvme_model_path):
            raise ValueError("PLE offload requires both sidecar and source model path")
        path = self.ple_offload_model_path
        if any(
            value is not None and (not isinstance(value, str) or not value)
            for value in (self.ple_nvme_sidecar, self.ple_nvme_model_path, path)
        ):
            raise ValueError("PLE offload paths must be nonempty strings")
        if (
            isinstance(self.ple_nvme_cache_bytes, bool)
            or not isinstance(self.ple_nvme_cache_bytes, int)
            or not 0 <= self.ple_nvme_cache_bytes <= 512 * 1024**2
        ):
            raise ValueError("PLE row cache must be between0 and512 MiB")

    @classmethod
    def from_dict(cls, params):
        if "text_config" not in params:
            return cls(
                model_type=params["model_type"],
                text_config=params,
                **{
                    key: params[key]
                    for key in (
                        "ple_offload_model_path",
                        "ple_nvme_sidecar",
                        "ple_nvme_model_path",
                        "ple_nvme_cache_bytes",
                    )
                    if key in params
                },
            )
        return super().from_dict(params)


class ZeroCenteredRMSNorm(nn.Module):
    """RMSNorm whose checkpoint weight represents an additive delta from one."""

    def __init__(self, dim: int, *, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        if group_size is not None and dim % group_size:
            raise ValueError("grouped RMSNorm width must divide the feature width")
        self.weight = mx.zeros((dim,))
        self.group_size = group_size
        self.eps = eps
        self.fast_rmsnorm_mode = _FAST_RMSNORM_DEFAULT
        self.fast_rmsnorm_calls = 0
        self.fast_rmsnorm_declines = 0
        self.fast_rmsnorm_decline_reasons: dict[str, int] = {}

    def set_fast_rmsnorm_mode(self, mode: str) -> None:
        if mode not in _FAST_RMSNORM_MODES:
            raise ValueError(
                f"unknown fast RMSNorm mode {mode!r}; "
                f"expected one of {_FAST_RMSNORM_MODES}"
            )
        self.fast_rmsnorm_mode = mode

    def _record_fast_rmsnorm_decline(self, reason: str) -> None:
        self.fast_rmsnorm_declines += 1
        self.fast_rmsnorm_decline_reasons[reason] = (
            self.fast_rmsnorm_decline_reasons.get(reason, 0) + 1
        )

    def __call__(
        self,
        x: mx.array,
        *,
        sequence_length: int | None = None,
    ) -> mx.array:
        original_shape = x.shape
        if self.group_size is not None:
            x = x.reshape(*x.shape[:-1], -1, self.group_size)
            weight = self.weight.reshape(-1, self.group_size)
        else:
            weight = self.weight
        if self.fast_rmsnorm_mode == "stock":
            return _zero_centered_rms_norm(x, weight, self.eps).reshape(original_shape)
        dtype = x.dtype
        normalized = x.astype(mx.float32)
        if self.fast_rmsnorm_mode == "fast_fp32":
            if sequence_length is None:
                sequence_length = int(x.shape[1] if x.ndim >= 3 else x.shape[0])
            if sequence_length <= 8:
                # The input must stay fp32. Passing bf16 directly introduces
                # an additional rounding boundary before the zero-centered
                # weight multiply and is observably less accurate than stock.
                normalized = mx.fast.rms_norm(normalized, None, self.eps)
                self.fast_rmsnorm_calls += 1
            else:
                self._record_fast_rmsnorm_decline("sequence_too_wide")
                normalized = normalized * mx.rsqrt(
                    mx.mean(mx.square(normalized), axis=-1, keepdims=True) + self.eps
                )
        else:
            normalized = normalized * mx.rsqrt(
                mx.mean(mx.square(normalized), axis=-1, keepdims=True) + self.eps
            )
        normalized = normalized * (1.0 + weight.astype(mx.float32))
        return normalized.astype(dtype).reshape(original_shape)


class SigmoidRMSNormGated(nn.Module):
    """Qwen4-Exp's norm-before-gate GDN output transform."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        activation: str = "sigmoid",
    ):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps
        self.activation = activation

    def __call__(self, hidden: mx.array, gate: mx.array) -> mx.array:
        dtype = hidden.dtype
        # Preserve the architecture reference's BF16 rounding boundary: the
        # fused RMSNorm returns activation dtype before the gate multiplies in
        # FP32. Adapted from mlx-vlm ecf1aa0a62958ea770bc25c35e173effe142aa3c
        # (MIT).
        normalized = mx.fast.rms_norm(hidden, self.weight, self.eps)
        return _gdn_output_gate(normalized, gate, self.activation).astype(dtype)


class GatedResidual(nn.Module):
    """Four-stream read mixer and per-branch write gate."""

    def __init__(self, args: TextModelArgs, *, use_combine: bool = True):
        super().__init__()
        self.hc_count = args.hc_count
        self.hc_lowrank = args.hc_lowrank
        self.hidden_size = args.hidden_size
        hc_width = self.hc_count * self.hidden_size
        self.hc_norm = ZeroCenteredRMSNorm(
            hc_width, group_size=self.hidden_size, eps=args.rms_norm_eps
        )
        self.input_mix_weight_down = nn.Linear(hc_width, args.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(args.hc_lowrank, hc_width, bias=False)
        self.block_inject_weight = (
            nn.Linear(hc_width, self.hc_count, bias=False) if use_combine else None
        )
        self.fused_hc_mode = _FUSED_HC_DEFAULT
        self.fused_hc_calls = 0
        self.fused_hc_fallbacks = 0
        self.fused_hc_fallback_reasons: dict[str, int] = {}
        self._fused_hc_explicit = False

    def _fused_hc_enabled(self) -> bool:
        return self.fused_hc_mode != "stock" and (
            self._fused_hc_explicit or not env_falsey("RAPID_MLX_QWEN4_FUSED_HC")
        )

    def __call__(
        self, hyper_input: mx.array, *, write: tuple[mx.array, mx.array] | None = None
    ):
        expected = self.hc_count * self.hidden_size
        if hyper_input.shape[-1] != expected:
            raise ValueError(
                f"Qwen4-Exp HC expected {expected} features, got {hyper_input.shape[-1]}"
            )
        if self._fused_hc_enabled():
            result, reason = fused_hc_forward(self, hyper_input, write=write)
            if result is not None:
                self.fused_hc_calls += 1
                record_fastpath("hc", True)
                return result
            self.fused_hc_fallbacks += 1
            key = reason or "unknown"
            self.fused_hc_fallback_reasons[key] = (
                self.fused_hc_fallback_reasons.get(key, 0) + 1
            )
            record_fastpath("hc", False, reason)
        else:
            record_fastpath("hc", False, "disabled")
        if write is not None:
            hyper_input = _hc_inject(write[0], hyper_input, write[1])
        normalized = self.hc_norm(hyper_input)
        mix = nn.silu(self.input_mix_weight_down(normalized) / self.hc_count)
        mix = self.input_mix_weight_up(mix)
        streams = normalized.reshape(
            *normalized.shape[:-1], self.hc_count, self.hidden_size
        )
        mixed = _hc_read(mix, streams)
        if self.block_inject_weight is None:
            return (mixed, hyper_input) if write is not None else mixed
        injection = 2 * mx.sigmoid(self.block_inject_weight(normalized) / self.hc_count)
        return mixed, hyper_input, injection


def install_qwen4_ple_column_tables(model: nn.Module) -> int:
    """Pack resident PLE shards per hash head; ``RAPID_MLX_QWEN4_PLE_COLUMNS=0`` opts out."""
    if env_falsey("RAPID_MLX_QWEN4_PLE_COLUMNS"):
        return 0
    packed = 0
    for layer in getattr(model, "layers", ()):
        ple = getattr(layer, "ple", None)
        if isinstance(ple, PLELayer) and ple.ple_embedding.pack_column_tables():
            packed += 1
    return packed


def set_qwen4_fused_hc_mode(model: nn.Module, mode: str = "fused") -> int:
    """Select fused or stock HC, overriding the environment default."""
    if mode not in _FUSED_HC_MODES:
        raise ValueError(f"unknown fused HC mode {mode!r}; expected {_FUSED_HC_MODES}")
    hcs = [m for _, m in model.named_modules() if isinstance(m, GatedResidual)]
    for m in hcs:
        m.fused_hc_mode, m._fused_hc_explicit = mode, True
    return len(hcs)


def qwen4_fused_hc_mode_counts(model: nn.Module) -> dict[str, int]:
    counts = {mode: 0 for mode in _FUSED_HC_MODES}
    for _, m in model.named_modules():
        if isinstance(m, GatedResidual):
            counts[m.fused_hc_mode] += 1
    return counts


def qwen4_fused_hc_stats(model: nn.Module) -> dict[str, Any]:
    """Aggregate dispatch counters without evaluating device arrays."""
    reasons: dict[str, int] = {}
    calls = fallbacks = 0
    for _, m in model.named_modules():
        if isinstance(m, GatedResidual):
            calls += m.fused_hc_calls
            fallbacks += m.fused_hc_fallbacks
            for k, v in m.fused_hc_fallback_reasons.items():
                reasons[k] = reasons.get(k, 0) + v
    return {
        "fused_calls": calls,
        "fallbacks": fallbacks,
        "fallback_reasons": reasons,
        "packed_modules": 0,
    }


class MLP(nn.Module):
    def __init__(self, dim: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, intermediate_size, bias=False)
        self.up_proj = nn.Linear(dim, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoeBlock(nn.Module):
    """Softmax top-k routed experts plus the separately gated shared expert."""

    def __init__(self, args: TextModelArgs):
        super().__init__()
        self.num_experts = args.num_experts
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.norm_topk_prob
        self.gate = nn.Linear(args.hidden_size, args.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(
            args.hidden_size, args.moe_intermediate_size, args.num_experts
        )
        self.shared_expert = MLP(args.hidden_size, args.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(args.hidden_size, 1, bias=False)
        self.sharding_group = None

    def __call__(self, x: mx.array, *, target_verify: bool = False) -> mx.array:
        if not type(self).__dict__.get("_rapid_affine4_patched", False):
            record_fastpath("affine4", False, "unenrolled")
        if not type(self).__dict__.get("_rapid_qwen35_router_patched", False):
            record_fastpath("router", False, "unenrolled")
        indices, scores = _moe_route(self.gate(x), self.top_k, self.norm_topk_prob)
        return self._routed_output(x, indices, scores, target_verify=target_verify)

    def _routed_output(self, x, indices, scores, *, target_verify=False):
        reason = moe_prefill_decline_reason(
            self, x, indices, scores, target_verify=target_verify
        )
        record_fastpath("moe_prefill", reason is None, reason)
        if reason is None:
            return fused_moe_prefill_forward(self, x, indices, scores)
        # Keep verification's unsorted gather geometry when using the exact
        # fused router too. Calling SwitchGLU directly can sort wider slabs.
        if target_verify and x.ndim == 3 and x.shape[1] > 1:
            batch, steps, width = x.shape
            experts_per_token = indices.shape[-1]
            flat_x = x.reshape(batch * steps, width)
            flat_indices = indices.reshape(batch * steps, experts_per_token)
            flat_x = mx.expand_dims(flat_x, (-2, -3))
            gate_up_proj = getattr(self.switch_mlp, "gate_up_proj", None)
            if gate_up_proj is not None:
                gate_up = gate_up_proj(flat_x, flat_indices, sorted_indices=False)
                gate, up = mx.split(gate_up, 2, axis=-1)
            else:
                up = self.switch_mlp.up_proj(flat_x, flat_indices, sorted_indices=False)
                gate = self.switch_mlp.gate_proj(
                    flat_x, flat_indices, sorted_indices=False
                )
            routed = self.switch_mlp.down_proj(
                self.switch_mlp.activation(up, gate),
                flat_indices,
                sorted_indices=False,
            )
            routed = routed.squeeze(-2).reshape(batch, steps, experts_per_token, -1)
        else:
            routed = self.switch_mlp(x, indices)
        routed = (routed * scores[..., None]).sum(axis=-2)
        shared = self.shared_expert(x)
        shared = mx.sigmoid(self.shared_expert_gate(x)) * shared
        return routed + shared


class GatedDeltaNet(nn.Module):
    """Qwen4-Exp GDN with 48 value heads and a sigmoid output gate."""

    def __init__(self, args: TextModelArgs):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.num_v_heads = args.linear_num_value_heads
        self.num_k_heads = args.linear_num_key_heads
        self.head_k_dim = args.linear_key_head_dim
        self.head_v_dim = args.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.dt_bias = mx.ones((self.num_v_heads,))
        self.A_log = mx.log(
            mx.random.uniform(low=0.01, high=16.0, shape=(self.num_v_heads,))
        )
        self.norm = SigmoidRMSNormGated(
            self.head_v_dim,
            eps=args.rms_norm_eps,
            activation=args.output_gate_type or args.hidden_act,
        )
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.sharding_group = None
        self.fused_gdn_decode_mode = "fused" if _FUSED_GDN_DEFAULT else "stock"
        self._rapid_qwen4_decode_plan = None
        self._rapid_qwen4_decode_fast = None
        self.fused_gdn_decode_calls = 0
        self.fused_gdn_decode_fallbacks = 0
        self.fused_gdn_decode_last_fallback: str | None = None
        self.fused_gdn_decode_fallback_reasons: dict[str, int] = {}

    def set_fused_gdn_decode_mode(self, mode: str) -> None:
        """Select the decode path without replacing resident weights."""
        if mode not in _FUSED_GDN_MODES:
            raise ValueError(
                f"unknown fused GDN decode mode {mode!r}; "
                f"expected one of {_FUSED_GDN_MODES}"
            )
        self.fused_gdn_decode_mode = mode

    def _fused_gdn_fallback(self, reason: str):
        self.fused_gdn_decode_fallbacks += 1
        self.fused_gdn_decode_last_fallback = reason
        self.fused_gdn_decode_fallback_reasons[reason] = (
            self.fused_gdn_decode_fallback_reasons.get(reason, 0) + 1
        )
        return None

    def _try_fused_decode(
        self,
        qkv: mx.array,
        z: mx.array,
        beta: mx.array,
        alpha: mx.array,
        mask: mx.array | None,
        cache: Any | None,
        *,
        record_rollback: bool,
    ) -> mx.array | None:
        if self.fused_gdn_decode_mode == "stock":
            return None
        if cache is None or cache[0] is None or cache[1] is None:
            return self._fused_gdn_fallback("uninitialized cache")

        admission = admit_qwen4_fused_gdn_decode(
            qkv=qkv,
            z=z,
            beta=beta,
            alpha=alpha,
            conv_state=cache[0],
            recurrent_state=cache[1],
            conv_weight=self.conv1d.weight,
            a_log=self.A_log,
            dt_bias=self.dt_bias,
            norm_weight=self.norm.weight,
            mask=mask,
            cache_lengths=getattr(cache, "lengths", None),
            record_rollback=record_rollback,
            training=bool(self.training),
            sharded=self.sharding_group is not None,
            num_key_heads=self.num_k_heads,
            num_value_heads=self.num_v_heads,
            key_head_dim=self.head_k_dim,
            value_head_dim=self.head_v_dim,
            conv_kernel=self.conv_kernel_size,
            gate_activation=self.norm.activation,
        )
        if not admission.accepted:
            return self._fused_gdn_fallback(admission.reason)
        if not fused_gdn_runtime_supported():
            return self._fused_gdn_fallback("Metal runtime unavailable")

        try:
            threadgroup_y = probe_qwen4_fused_gdn_decode(qkv.dtype)
            if threadgroup_y is None:
                return self._fused_gdn_fallback("Metal kernel probe declined")
            output, conv_state, recurrent_state = qwen4_fused_gdn_decode(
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
                threadgroup_y=threadgroup_y,
            )
        except Exception as exc:  # noqa: BLE001 - an optional fast path fails closed
            return self._fused_gdn_fallback(
                f"Metal kernel dispatch failed: {type(exc).__name__}"
            )
        # The probe compile-and-runs this exact dtype/geometry before this
        # path is admitted. Do not mx.eval here: a per-layer synchronization
        # barrier would serialize decode and erase the fusion's benefit.
        # Custom-kernel outputs are fresh arrays, so constructing them cannot
        # mutate the live cache; commit their lazy graph only after dispatch
        # construction succeeds. A later command-buffer failure is a fatal
        # generation error, not a retryable kernel-selection error: the
        # scheduler closes the entire BatchGenerator and discards every
        # affected request cache before any future step.
        cache[0] = conv_state
        cache[1] = recurrent_state
        cache.advance(1)
        self.fused_gdn_decode_calls += 1
        self.fused_gdn_decode_last_fallback = None
        return self.out_proj(output)

    # fmt: off
    def _try_installed_fused_decode(self, inputs, mask, cache, *, record_rollback) -> mx.array | None:
        plan = self._rapid_qwen4_decode_plan
        if (plan is None or self.fused_gdn_decode_mode != "fused"
                or mask is not None or record_rollback or self.training
                or self.sharding_group is not None or cache is None):
            return None
        c0, c1 = cache[0], cache[1]
        if (c0 is None or c1 is None
                or getattr(cache, "lengths", None) is not None
                or getattr(cache, "left_padding", None) is not None):
            return None
        fast = self._rapid_qwen4_decode_fast
        if fast is not None and fast[0] is plan and fused_gdn_decode is _FUSED_GDN_DECODE:
            (_, iq, oq, in_m, out_m, cw, alog, dtb, nw, eps,
             k, tpl, grid, tg, oshapes, odtypes, in_sh, c0_sh, c1_sh, eps_v) = fast
            if (inputs.shape == in_sh and inputs.dtype == mx.bfloat16
                    and c0.shape == c0_sh and c0.dtype == mx.bfloat16
                    and c1.shape == c1_sh and c1.dtype == mx.float32
                    and self.conv1d.weight is cw and self.A_log is alog
                    and self.dt_bias is dtb and self.norm.weight is nw
                    and self.norm.eps == eps_v
                    and getattr(self, "in_proj_fused", None) is in_m
                    and self.out_proj is out_m and iq.matches(in_m) and oq.matches(out_m)
                    and not env_falsey("RAPID_MLX_GDN_IN_PROJ_FUSION")):
                try:
                    output, conv, state = k(
                        inputs=[iq(inputs), c0, cw, alog, dtb, c1, nw, eps],
                        template=tpl, grid=grid, threadgroup=tg,
                        output_shapes=oshapes, output_dtypes=odtypes)
                except Exception:
                    return None
                cache[0], cache[1] = conv, state
                cache.advance(1)
                self.fused_gdn_decode_calls += 1
                record_fastpath("gdn_projection", True)
                record_fastpath("gdn_recurrence", True, "installed")
                return oq(output)
        rows = inputs.shape[0]
        if (inputs.shape != (rows, 1, self.hidden_size) or inputs.dtype != mx.bfloat16
                or c0.shape != (rows, self.conv_kernel_size - 1, self.conv_dim)
                or c0.dtype != mx.bfloat16
                or c1.shape != (rows, self.num_v_heads, self.head_v_dim, self.head_k_dim)
                or c1.dtype != mx.float32
                or self.conv1d.weight.dtype != mx.bfloat16
                or self.dt_bias.dtype != mx.bfloat16 or self.norm.weight.dtype != mx.bfloat16
                or self.A_log.dtype not in (mx.bfloat16, mx.float32)):
            return None
        ty, precise, in_qmv, out_qmv = plan
        try:
            if hasattr(self, "in_proj_fused") and not env_falsey("RAPID_MLX_GDN_IN_PROJ_FUSION"):
                if in_qmv is not None and in_qmv.matches(self.in_proj_fused):
                    # The direct launch reads one row; a batch takes the same packed layout from MLX.
                    mixed = in_qmv(inputs) if rows == 1 else self.in_proj_fused(inputs)
                    z = beta = alpha = None
                    record_fastpath("gdn_projection", True)
                else:
                    from ..gdn_in_proj_fusion import _fused_projections

                    mixed, z, beta, alpha = _fused_projections(self, inputs)
            else:
                mixed, z, beta, alpha = [p(inputs) for p in (self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a)]
            output, conv, state = fused_gdn_decode(
                mixed, z, beta, alpha, c0, self.conv1d.weight, self.A_log,
                self.dt_bias, c1, self.norm.weight, self.norm.eps,
                threadgroup_y=ty, num_key_heads=self.num_k_heads,
                num_value_heads=self.num_v_heads, key_head_dim=self.head_k_dim,
                value_head_dim=self.head_v_dim, conv_kernel=self.conv_kernel_size,
                qwen35_semantics=False, conv_precise=precise)
        except Exception:
            return None
        cache[0], cache[1] = conv, state
        cache.advance(1)
        self.fused_gdn_decode_calls += 1
        record_fastpath("gdn_recurrence", True, "installed")
        if rows > 1:
            return self.out_proj(output)
        if (z is None and in_qmv is not None and out_qmv is not None
                and out_qmv.matches(self.out_proj) and fused_gdn_decode is _FUSED_GDN_DECODE):
            spec = _launch_spec(mx.bfloat16, self.num_k_heads, self.num_v_heads,
                self.head_k_dim, self.head_v_dim, self.conv_kernel_size, ty, False,
                precise, True, _kernel)
            self._rapid_qwen4_decode_fast = (
                plan, in_qmv, out_qmv, self.in_proj_fused, self.out_proj,
                self.conv1d.weight, self.A_log, self.dt_bias, self.norm.weight,
                _eps_array(float(self.norm.eps)), *spec,
                (1, 1, self.hidden_size), (1, self.conv_kernel_size - 1, self.conv_dim),
                (1, self.num_v_heads, self.head_v_dim, self.head_k_dim), self.norm.eps)
        return out_qmv(output) if out_qmv is not None and out_qmv.matches(self.out_proj) else self.out_proj(output)

    # fmt: on

    def __call__(
        self,
        inputs: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
        *,
        record_rollback: bool = False,
    ) -> mx.array:
        installed = self._try_installed_fused_decode(
            inputs, mask, cache, record_rollback=record_rollback
        )
        if installed is not None:
            return installed
        batch, length, _ = inputs.shape
        if (
            hasattr(self, "in_proj_fused")
            and not env_falsey("RAPID_MLX_GDN_IN_PROJ_FUSION")
            and not self.training
        ):
            from ..gdn_in_proj_fusion import _fused_projections

            mixed, z, beta, alpha = _fused_projections(self, inputs)
        else:
            record_fastpath("gdn_projection", False, "disabled_or_unpacked")
            mixed = self.in_proj_qkv(inputs)
            z = self.in_proj_z(inputs)
            beta = self.in_proj_b(inputs)
            alpha = self.in_proj_a(inputs)

        fused = self._try_fused_decode(
            mixed,
            z,
            beta,
            alpha,
            mask,
            cache,
            record_rollback=record_rollback,
        )
        record_fastpath(
            "gdn_recurrence",
            fused is not None,
            "rollback" if record_rollback else "stock_or_ineligible",
        )
        if fused is not None:
            return fused

        z = z.reshape(batch, length, self.num_v_heads, self.head_v_dim)

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (batch, self.conv_kernel_size - 1, self.conv_dim),
                dtype=inputs.dtype,
            )
        if mask is not None:
            mixed = mx.where(mask[..., None], mixed, 0)
        conv_input = mx.concatenate([conv_state, mixed], axis=1)
        if cache is not None:
            keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, length)
                positions = (ends[:, None] + mx.arange(keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -keep:, :])
            if record_rollback:
                cache.record_slot_snapshots(
                    0,
                    [
                        mx.contiguous(conv_input[:, position : position + keep, :])
                        for position in range(1, length)
                    ],
                )
        convolved = nn.silu(self.conv1d(conv_input))
        query, key, value = [
            item.reshape(batch, length, heads, dim)
            for item, heads, dim in zip(
                mx.split(convolved, [self.key_dim, 2 * self.key_dim], axis=-1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]
        state = cache[1] if cache is not None else None
        # Exact Qwen4-Exp normalization: L2 epsilon is applied after the sum,
        # then queries receive the attention scale. Adapted from mlx-vlm
        # ecf1aa0a62958ea770bc25c35e173effe142aa3c (MIT); the previous
        # RMS-normalized form moved epsilon inside the mean and diverged on the
        # real q4 checkpoint.
        query, key = _normalize_gdn_qk(query, key, self.head_k_dim**-0.5)
        if record_rollback and cache is not None and length > 1:
            from rapid_mlx.kernels.qwen4_gdn_verify import (
                gated_delta_verify_with_states,
            )

            output, state, state_snapshots = gated_delta_verify_with_states(
                query,
                key,
                value,
                alpha,
                beta,
                self.A_log,
                self.dt_bias,
                state,
                mask,
                use_kernel=not self.training,
            )
            cache.record_slot_snapshots(
                1,
                [state_snapshots[:, position] for position in range(length - 1)],
                finalize=True,
            )
        else:
            packed = None
            if (
                length == 1
                and mask is None
                and not self.training
                and state is not None
                and self.head_k_dim == 128
                and self.head_v_dim % 16 == 0  # 8 rows per SIMD group x 2 groups
                and not record_rollback
            ):
                packed = _packed_gdn_decode(
                    query, key, value, alpha, beta, self.A_log, self.dt_bias, state
                )
            elif (
                length >= _NATIVE_GDN_PREFILL_MIN_TOKENS
                and mask is None
                and not self.training
                and not record_rollback
            ):
                packed = _native_gdn_prefill(
                    query, key, value, alpha, beta, self.A_log, self.dt_bias, state
                )
            if packed is not None:
                output, state = packed
            else:
                output, state = gated_delta_update(
                    query,
                    key,
                    value,
                    alpha,
                    beta,
                    self.A_log,
                    self.dt_bias,
                    state,
                    mask,
                    use_kernel=not self.training,
                )
        if cache is not None:
            cache[1] = state
            cache.advance(length)
        output = self.norm(output, z)
        return self.out_proj(output.reshape(batch, length, -1))


def set_qwen4_fused_gdn_mode(model: nn.Module, mode: str) -> int:
    """Switch every resident Qwen4 GDN layer between stock and fused."""
    if mode not in _FUSED_GDN_MODES:
        raise ValueError(
            f"unknown fused GDN decode mode {mode!r}; "
            f"expected one of {_FUSED_GDN_MODES}"
        )
    layers = [
        module
        for _, module in model.named_modules()
        if isinstance(module, GatedDeltaNet)
    ]
    for layer in layers:
        layer.set_fused_gdn_decode_mode(mode)
    return len(layers)


def qwen4_fused_gdn_mode_counts(model: nn.Module) -> dict[str, int]:
    """Return current GDN modes without evaluating model arrays."""
    counts = {mode: 0 for mode in _FUSED_GDN_MODES}
    for _, module in model.named_modules():
        if isinstance(module, GatedDeltaNet):
            counts[module.fused_gdn_decode_mode] += 1
    return counts


def qwen4_fused_gdn_stats(model: nn.Module) -> dict[str, Any]:
    """Return fused call and fallback counters without host synchronization."""
    stats: dict[str, Any] = {
        "fused_calls": 0,
        "fallbacks": 0,
        "fallback_reasons": {},
        "last_fallbacks": {},
    }
    for _, module in model.named_modules():
        if not isinstance(module, GatedDeltaNet):
            continue
        stats["fused_calls"] += module.fused_gdn_decode_calls
        stats["fallbacks"] += module.fused_gdn_decode_fallbacks
        for reason, count in module.fused_gdn_decode_fallback_reasons.items():
            stats["fallback_reasons"][reason] = (
                stats["fallback_reasons"].get(reason, 0) + count
            )
        last_reason = module.fused_gdn_decode_last_fallback
        if last_reason is not None:
            stats["last_fallbacks"][last_reason] = (
                stats["last_fallbacks"].get(last_reason, 0) + 1
            )
    return stats


def set_qwen4_fast_rmsnorm_mode(model: nn.Module, mode: str) -> int:
    """Switch every zero-centered Qwen4 RMSNorm between stock and fast fp32."""
    if mode not in _FAST_RMSNORM_MODES:
        raise ValueError(
            f"unknown fast RMSNorm mode {mode!r}; expected one of {_FAST_RMSNORM_MODES}"
        )
    norms = [
        module
        for _, module in model.named_modules()
        if isinstance(module, ZeroCenteredRMSNorm)
    ]
    for norm in norms:
        norm.set_fast_rmsnorm_mode(mode)
    return len(norms)


def qwen4_fast_rmsnorm_mode_counts(model: nn.Module) -> dict[str, int]:
    """Return current fast RMSNorm modes without evaluating model arrays."""
    counts = {mode: 0 for mode in _FAST_RMSNORM_MODES}
    for _, module in model.named_modules():
        if isinstance(module, ZeroCenteredRMSNorm):
            counts[module.fast_rmsnorm_mode] += 1
    return counts


def qwen4_fast_rmsnorm_stats(model: nn.Module) -> dict[str, Any]:
    """Aggregate fast RMSNorm route and fail-closed counters."""
    stats: dict[str, Any] = {
        "fast_calls": 0,
        "declines": 0,
        "decline_reasons": {},
    }
    for _, module in model.named_modules():
        if not isinstance(module, ZeroCenteredRMSNorm):
            continue
        stats["fast_calls"] += module.fast_rmsnorm_calls
        stats["declines"] += module.fast_rmsnorm_declines
        for reason, count in module.fast_rmsnorm_decline_reasons.items():
            stats["decline_reasons"][reason] = (
                stats["decline_reasons"].get(reason, 0) + count
            )
    return stats


def apply_rotary_positions(
    x: mx.array,
    positions: mx.array,
    *,
    rotary_dim: int,
    base: float,
) -> mx.array:
    """Apply non-interleaved partial RoPE at explicit logical positions.

    ``x`` has shape ``[batch, tokens, heads, dim]`` and ``positions`` is
    ``[tokens]`` or ``[batch, tokens]``. Explicit positions are required by
    QSA because compressed keys rotate at each group's first token.
    """

    if rotary_dim == 0:
        return x
    if rotary_dim % 2:
        raise ValueError("Qwen4-Exp rotary dimensions must be even")
    if positions.ndim == 1:
        positions = positions[None, :]
    inverse_frequency = 1.0 / (
        base ** (mx.arange(0, rotary_dim, 2, dtype=mx.float32) / float(rotary_dim))
    )
    angles = positions.astype(mx.float32)[..., None] * inverse_frequency
    angles = mx.concatenate([angles, angles], axis=-1)[:, :, None, :]
    cosine = mx.cos(angles)
    sine = mx.sin(angles)
    rotary = x[..., :rotary_dim]
    half = rotary_dim // 2
    rotated_half = mx.concatenate([-rotary[..., half:], rotary[..., :half]], axis=-1)
    rotated = rotary * cosine + rotated_half * sine
    return mx.concatenate([rotated.astype(x.dtype), x[..., rotary_dim:]], axis=-1)


@cache
def _qwen4_inverse_frequency(rotary_dim: int, base: float):
    result = 1.0 / (
        base ** (mx.arange(0, rotary_dim, 2, dtype=mx.float32) / float(rotary_dim))
    )

    mx.eval(result)
    return result


@cache
def _qwen4_exp_rope_kernel(rotary_dim: int, position_ndim: int):
    """Build the architecture's half-split MRoPE forward kernel.

    Forward math is adopted line-for-line from mlx-vlm commit
    ecf1aa0a62958ea770bc25c35e173effe142aa3c (MIT).  Rapid only needs the
    inference forward here; the pure-MLX fallback below covers non-Metal use.
    """

    if not mx.metal.is_available():
        return None
    if position_ndim == 2:
        position_expr = "position_ids[b * q_len + t]"
    else:
        raise ValueError("Qwen4-Exp text RoPE requires 2-D position IDs")
    source = f"""
        uint elem = thread_position_in_grid.x;

        const int half_dim = {rotary_dim // 2};
        const int q_bsz = x_shape[0];
        const int q_heads = x_shape[1];
        const int q_len = x_shape[2];
        const int q_dim = x_shape[3];
        const int slots = half_dim + q_dim - {rotary_dim};
        const int work_size = q_bsz * q_heads * q_len * slots;

        if (elem >= uint(work_size)) {{
            return;
        }}

        int local = int(elem);
        int slot = local % slots;
        int tmp = local / slots;
        int t = tmp % q_len;
        tmp = tmp / q_len;
        int h = tmp % q_heads;
        int b = tmp / q_heads;
        int base = ((b * q_heads + h) * q_len + t) * q_dim;

        if (slot >= half_dim) {{
            int pass_d = {rotary_dim} + slot - half_dim;
            int pass_idx = base + pass_d;
            x_out[pass_idx] = x[pass_idx];
            return;
        }}

        int freq_idx = slot;
        int d = freq_idx;
        int pair_d = d + half_dim;
        float pos = static_cast<float>({position_expr});
        float angle = pos * static_cast<float>(inv_freq[freq_idx]);
        float c = metal::cos(angle);
        float s = metal::sin(angle);

        int idx = base + d;
        float xv = static_cast<float>(x[idx]);
        float xp = static_cast<float>(x[base + pair_d]);
        x_out[idx] = static_cast<T>(xv * c - xp * s);
        x_out[base + pair_d] = static_cast<T>(xp * c + xv * s);
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_exp_rope_half_split_{rotary_dim}_{position_ndim}d",
        input_names=["x", "position_ids", "inv_freq"],
        output_names=["x_out"],
        source=source,
    )


def apply_qwen4_exp_rope(
    x: mx.array,
    positions: mx.array,
    *,
    rotary_dim: int,
    base: float,
) -> mx.array:
    """Apply exact Qwen4-Exp text RoPE to ``[B, H, L, D]`` states."""

    if positions.ndim == 1:
        positions = mx.broadcast_to(positions[None], (x.shape[0], positions.size))
    inverse_frequency = _qwen4_inverse_frequency(rotary_dim, base)
    kernel = _qwen4_exp_rope_kernel(rotary_dim, positions.ndim)
    if kernel is None:
        return apply_rotary_positions(
            x.transpose(0, 2, 1, 3),
            positions,
            rotary_dim=rotary_dim,
            base=base,
        ).transpose(0, 2, 1, 3)
    half_dim = inverse_frequency.shape[0]
    slots = half_dim + x.shape[-1] - rotary_dim
    work_size = x.shape[0] * x.shape[1] * x.shape[2] * slots
    (output,) = kernel(
        inputs=[x, positions, inverse_frequency],
        template=[("T", x.dtype)],
        grid=(work_size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return output


@dataclass(frozen=True)
class _QSASelection:
    """Compact per-query physical KV indices produced by the QSA indexer."""

    token_indices: mx.array
    block_valid: mx.array
    tail_valid: mx.array
    physical_kv_length: int

    def __post_init__(self) -> None:
        if self.token_indices.ndim != 3:
            raise ValueError("QSA compact token indices must be rank three")
        batch, length, width = map(int, self.token_indices.shape)
        if self.block_valid.ndim != 3 or tuple(self.block_valid.shape[:2]) != (
            batch,
            length,
        ):
            raise ValueError(
                "QSA block validity must have shape [batch, query, blocks]"
            )
        if self.tail_valid.ndim != 3 or tuple(self.tail_valid.shape[:2]) != (
            batch,
            length,
        ):
            raise ValueError("QSA tail validity must have shape [batch, query, tail]")
        block_size = int(self.tail_valid.shape[-1])
        expected_width = (int(self.block_valid.shape[-1]) + 1) * block_size
        if block_size <= 0 or width != expected_width:
            raise ValueError("QSA compact selection does not match its block geometry")
        if self.block_valid.dtype != mx.bool_ or self.tail_valid.dtype != mx.bool_:
            raise ValueError("QSA compact validity arrays must be boolean")

    @property
    def valid(self) -> mx.array:
        """Expand structurally block-aligned validity for the dense fallback."""
        batch, length, _ = map(int, self.token_indices.shape)
        block_size = int(self.tail_valid.shape[-1])
        block_token_valid = mx.broadcast_to(
            self.block_valid[..., None],
            (*self.block_valid.shape, block_size),
        ).reshape(batch, length, -1)
        return mx.concatenate([block_token_valid, self.tail_valid], axis=-1)

    def dense_mask(self) -> mx.array:
        """Materialize the reference mask for unsupported sparse consumers."""
        batch, length, _ = self.token_indices.shape
        # Invalid compact slots share a sentinel column so they cannot clear a
        # real token when put_along_axis sees duplicate indices.
        sentinel = self.physical_kv_length
        indices = mx.where(self.valid, self.token_indices, sentinel)
        selected = mx.zeros(
            (batch, length, self.physical_kv_length + 1), dtype=mx.bool_
        )
        selected = mx.put_along_axis(selected, indices, self.valid, axis=-1)
        return selected[:, None, :, : self.physical_kv_length]


class QSAIndexer(nn.Module):
    """Weight-bearing QSA selector backed by raw-ring/compressed-key state."""

    def __init__(self, args: TextModelArgs):
        super().__init__()
        self.num_heads = cast(int, args.indexer_n_heads)
        self.num_kv_heads = cast(int, args.indexer_kv_heads)
        self.head_dim = cast(int, args.indexer_head_dim)
        self.token_budget = cast(int, args.indexer_budget)
        self.compress_ratio = cast(int, args.indexer_compress_ratio)
        self.block_topk = self.token_budget // self.compress_ratio
        self.rotary_dim = int(args.head_dim * args.partial_rotary_factor)
        self.rope_theta = args.rope_theta
        self.index_qk_proj = nn.Linear(
            args.hidden_size,
            (self.num_heads + self.num_kv_heads) * self.head_dim,
            bias=False,
        )
        self.q_layernorm = ZeroCenteredRMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_layernorm = ZeroCenteredRMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.stage1_route_constructions = 0
        self.stage1_declines = 0
        self.stage1_decline_reasons: dict[str, int] = {}

    def _record_stage1_decline(self, reason: str) -> None:
        self.stage1_declines += 1
        self.stage1_decline_reasons[reason] = (
            self.stage1_decline_reasons.get(reason, 0) + 1
        )

    def __call__(
        self,
        hidden_states: mx.array,
        cache: QSAIndexCache,
        *,
        physical_kv_length: int,
        record_rollback: bool = False,
    ) -> _QSASelection | None:
        batch, length, _ = hidden_states.shape
        cache._ensure_batch(batch)
        offsets = list(cache._offsets)
        valid_spans = cache.valid_spans(length)
        projected = self.index_qk_proj(hidden_states)
        query_width = self.num_heads * self.head_dim
        query, raw_keys = mx.split(projected, [query_width], axis=-1)
        query = query.reshape(batch, length, self.num_heads, self.head_dim)
        raw_keys = raw_keys.reshape(batch, length, self.num_kv_heads, self.head_dim)
        if self.num_kv_heads != 1:
            raise ValueError("Qwen4-Exp QSA requires one indexer KV head")
        raw_keys = raw_keys.squeeze(2)

        def transform_group(group: mx.array, start: int) -> mx.array:
            # The singleton axis is synthetic: preserve the parent forward's
            # real width so prefill cannot accidentally enter the decode-only
            # fast RMSNorm route.
            normalized = self.k_layernorm(group[:, None, :], sequence_length=length)[
                :, 0, :
            ]
            return apply_qwen4_exp_rope(
                normalized[:, None, None, :],
                mx.array([[start]], dtype=mx.int64),
                rotary_dim=self.rotary_dim,
                base=self.rope_theta,
            )[:, 0, 0, :]

        def transform_groups(groups: mx.array, starts: mx.array) -> mx.array:
            normalized = self.k_layernorm(groups)
            return apply_qwen4_exp_rope(
                normalized[:, None, :, :],
                starts[None, :],
                rotary_dim=self.rotary_dim,
                base=self.rope_theta,
            )[:, 0, :, :]

        cache.update(
            raw_keys,
            transform_group,
            transform_groups=transform_groups,
            record_rollback=record_rollback,
        )
        # The architecture reference stays on ordinary causal attention while
        # every complete block fits the QSA budget. Preserve that exact math
        # and kernel selection while still updating Rapid's persistent index
        # cache for the first later token that crosses the sparse boundary.
        # Adapted from mlx-vlm ecf1aa0a62958ea770bc25c35e173effe142aa3c
        # (MIT), without its O(B*L*topk*K) token-mask materialization.
        if physical_kv_length // self.compress_ratio <= self.block_topk:
            return None
        starts = mx.array([start for start, _ in valid_spans], dtype=mx.int64)
        positions = (
            mx.array(offsets, dtype=mx.int64)[:, None]
            + mx.arange(length, dtype=mx.int64)[None, :]
            - starts[:, None]
        )
        query = self.q_layernorm(query)
        query = apply_qwen4_exp_rope(
            query.transpose(0, 2, 1, 3),
            positions,
            rotary_dim=self.rotary_dim,
            base=self.rope_theta,
        ).transpose(0, 2, 1, 3)
        left_padding = (
            [0] * batch
            if cache.left_padding is None
            else [int(value) for value in cache.left_padding.tolist()]
        )
        compact_indices = []
        compact_block_valid = []
        compact_tail_valid = []
        for batch_index in range(batch):
            input_start, valid_length = valid_spans[batch_index]
            available_blocks = cache._compressed_counts[batch_index]
            query_indices = mx.arange(length, dtype=mx.int32)
            logical_positions = offsets[batch_index] + query_indices - input_start
            selected_blocks = None
            if available_blocks > self.block_topk:
                keys = cache.keys_for_blocks(batch_index, available_blocks)
                stage1_decline = qsa_stage1_decline_reason(
                    length,
                    physical_kv_length,
                    batch_size=batch,
                    training=bool(self.training),
                )
                if stage1_decline is None and not qsa_stage1_supported(
                    query[batch_index : batch_index + 1],
                    keys[None],
                    logical_positions[None],
                    block_topk=self.block_topk,
                    compress_ratio=self.compress_ratio,
                ):
                    stage1_decline = "unsupported layout"
                if stage1_decline is None:
                    selected_blocks = qsa_stage1_select(
                        query[batch_index : batch_index + 1],
                        keys[None],
                        logical_positions[None],
                        block_topk=self.block_topk,
                        compress_ratio=self.compress_ratio,
                    )[0].astype(mx.int32)
                    self.stage1_route_constructions += 1
                else:
                    # Preserve the reference's single batched matmul and FP32
                    # reduction. Per-token matmuls choose a different Metal
                    # accumulation kernel and can perturb the top-k boundary.
                    scores = mx.matmul(
                        query[batch_index].transpose(1, 0, 2),
                        keys.T,
                    )
                    scores = mx.sum(
                        mx.maximum(scores.astype(mx.float32), 0), axis=0
                    ) / math.sqrt(self.head_dim)
                    complete_counts = mx.maximum(
                        (logical_positions + 1) // self.compress_ratio, 0
                    )
                    valid_blocks = (
                        mx.arange(available_blocks)[None, :] < complete_counts[:, None]
                    )
                    scores = mx.where(valid_blocks, scores, -mx.inf)
                    selected_blocks = mx.argpartition(
                        scores, kth=-self.block_topk, axis=-1
                    )[..., -self.block_topk :].astype(mx.int32)
                    self._record_stage1_decline(stage1_decline)
            complete_counts = mx.maximum(
                (logical_positions + 1) // self.compress_ratio, 0
            )
            if selected_blocks is None:
                max_complete = (
                    offsets[batch_index] + valid_length
                ) // self.compress_ratio
                if max_complete > self.block_topk:
                    raise RuntimeError("QSA sparse selection was not materialized")
                selected_blocks = mx.broadcast_to(
                    mx.arange(self.block_topk, dtype=mx.int32)[None, :],
                    (length, self.block_topk),
                )

            dense_blocks = mx.broadcast_to(
                mx.arange(self.block_topk, dtype=mx.int32)[None, :],
                (length, self.block_topk),
            )
            blocks = mx.where(
                complete_counts[:, None] > self.block_topk,
                selected_blocks,
                dense_blocks,
            )
            block_valid = mx.arange(self.block_topk)[None, :] < mx.minimum(
                complete_counts[:, None], self.block_topk
            )
            block_tokens = (
                blocks[:, :, None] * self.compress_ratio
                + mx.arange(self.compress_ratio, dtype=mx.int32)[None, None, :]
            ).reshape(length, self.token_budget)
            tail_start = complete_counts * self.compress_ratio
            tail_counts = logical_positions + 1 - tail_start
            tail_offsets = mx.arange(self.compress_ratio, dtype=mx.int32)[None, :]
            tail_tokens = tail_start[:, None] + tail_offsets
            tail_valid = tail_offsets < tail_counts[:, None]

            query_valid = (query_indices >= input_start) & (
                query_indices < input_start + valid_length
            )
            indices = mx.concatenate([block_tokens, tail_tokens], axis=-1)
            block_valid = block_valid & query_valid[:, None]
            tail_valid = tail_valid & query_valid[:, None]
            indices = mx.clip(
                indices + left_padding[batch_index], 0, physical_kv_length - 1
            )
            compact_indices.append(indices)
            compact_block_valid.append(block_valid)
            compact_tail_valid.append(tail_valid)

        selection = _QSASelection(
            token_indices=mx.stack(compact_indices),
            block_valid=mx.stack(compact_block_valid),
            tail_valid=mx.stack(compact_tail_valid),
            physical_kv_length=physical_kv_length,
        )
        return selection


class QSAAttention(nn.Module):
    """Qwen sparse attention with independent main-KV and index side caches."""

    def __init__(self, args: TextModelArgs):
        super().__init__()
        self.num_attention_heads = args.num_attention_heads
        self.num_key_value_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.rotary_dim = int(args.head_dim * args.partial_rotary_factor)
        self.q_proj = nn.Linear(
            args.hidden_size,
            args.num_attention_heads * args.head_dim * 2,
            bias=args.attention_bias,
        )
        self.k_proj = nn.Linear(
            args.hidden_size,
            args.num_key_value_heads * args.head_dim,
            bias=args.attention_bias,
        )
        self.v_proj = nn.Linear(
            args.hidden_size,
            args.num_key_value_heads * args.head_dim,
            bias=args.attention_bias,
        )
        self.o_proj = nn.Linear(
            args.num_attention_heads * args.head_dim,
            args.hidden_size,
            bias=args.attention_bias,
        )
        self.q_norm = ZeroCenteredRMSNorm(args.head_dim, eps=args.rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(args.head_dim, eps=args.rms_norm_eps)
        self.rope = initialize_rope(
            self.rotary_dim,
            base=args.rope_theta,
            traditional=False,
            scaling_config=None,
            max_position_embeddings=args.max_position_embeddings,
        )
        self.indexer = QSAIndexer(args)
        self.fused_qsa_decode_calls = 0
        self.fused_qsa_decode_fallbacks = 0
        self.fused_qsa_decode_fallback_reasons: dict[str, int] = {}
        self.block_sparse_route_constructions = 0
        self.block_sparse_declines = 0
        self.block_sparse_decline_reasons: dict[str, int] = {}
        self.indexed_splitk_route_constructions = 0
        self.indexed_splitk_declines = 0
        self.indexed_splitk_decline_reasons: dict[str, int] = {}

    def _record_block_sparse_decline(self, reason: str) -> None:
        self.block_sparse_declines += 1
        self.block_sparse_decline_reasons[reason] = (
            self.block_sparse_decline_reasons.get(reason, 0) + 1
        )

    def _record_indexed_splitk_decline(self, reason: str) -> None:
        self.indexed_splitk_declines += 1
        self.indexed_splitk_decline_reasons[reason] = (
            self.indexed_splitk_decline_reasons.get(reason, 0) + 1
        )

    def __call__(
        self,
        x: mx.array,
        cache: Any | None = None,
        mask: mx.array | str | None = None,
        *,
        record_rollback: bool = False,
    ) -> mx.array:
        if (
            not self.training
            and not env_falsey("RAPID_MLX_QWEN4_FUSED_QSA_DECODE")
            and cache is not None
            and x.shape[:2] == (1, 1)
        ):
            kv_cache, index_cache = cache[0], cache[1]
            inv_freq = _qwen4_inverse_frequency(
                self.rotary_dim, self.indexer.rope_theta
            )
            fused_out, reason = fused_qsa_decode_forward(
                self,
                x,
                kv_cache,
                index_cache,
                mask=mask,
                record_rollback=record_rollback,
                inv_freq=inv_freq,
            )
            if fused_out is not None:
                self.fused_qsa_decode_calls += 1
                return fused_out
            if reason is not None:
                self.fused_qsa_decode_fallbacks += 1
                self.fused_qsa_decode_fallback_reasons[reason] = (
                    self.fused_qsa_decode_fallback_reasons.get(reason, 0) + 1
                )
        batch, length, _ = x.shape
        kv_cache = None if cache is None else cache[0]
        index_cache = None if cache is None else cache[1]
        if mask is None:
            # The cache offset must be observed before this layer appends the
            # current K/V chunk. Computing the mask after update double-counts
            # chunked prefills (L queries against past+2L keys).
            mask = create_attention_mask(x, kv_cache)
        offset = 0 if kv_cache is None else kv_cache.offset
        physical_length = (
            length
            if kv_cache is None
            else int(getattr(kv_cache, "_idx", kv_cache.size())) + length
        )
        if index_cache is None:
            index_cache = QSAIndexCache(self.indexer.compress_ratio)
        decode_gather = (
            length == 1
            and not self.training
            and not hasattr(kv_cache, "bits")
            and not any(index_cache._pending_left_padding)
            and index_cache._valid_until is None
        )
        selected = self.indexer(
            x,
            index_cache,
            physical_kv_length=physical_length,
            record_rollback=record_rollback,
        )

        projected = self.q_proj(x).reshape(
            batch, length, self.num_attention_heads, self.head_dim * 2
        )
        queries, gate = mx.split(projected, 2, axis=-1)
        gate = gate.reshape(batch, length, -1)
        keys = self.k_proj(x).reshape(
            batch, length, self.num_key_value_heads, self.head_dim
        )
        values = self.v_proj(x).reshape(
            batch, length, self.num_key_value_heads, self.head_dim
        )
        queries = self.q_norm(queries)
        keys = self.k_norm(keys)
        values = values.transpose(0, 2, 1, 3)
        positions = mx.arange(length, dtype=mx.int64)
        if isinstance(offset, mx.array) and offset.ndim:
            positions = offset[:, None] + positions[None, :]
        else:
            positions = positions + int(offset)
        # Qwen4-Exp uses half-split (rotate-half) pairing for its partial RoPE.
        # This follows mlx-vlm ecf1aa0a62958ea770bc25c35e173effe142aa3c
        # (MIT) while retaining Rapid's persistent QSA cache contract.
        queries = apply_qwen4_exp_rope(
            queries.transpose(0, 2, 1, 3),
            positions,
            rotary_dim=self.rotary_dim,
            base=self.indexer.rope_theta,
        )
        keys = apply_qwen4_exp_rope(
            keys.transpose(0, 2, 1, 3),
            positions,
            rotary_dim=self.rotary_dim,
            base=self.indexer.rope_theta,
        )
        if kv_cache is not None:
            keys, values = kv_cache.update_and_fetch(keys, values)
        output = None
        if isinstance(selected, _QSASelection):
            indexed_decline = indexed_splitk_decline_reason(
                length,
                physical_length,
                batch_size=batch,
                training=bool(self.training),
            )
            if indexed_decline is None and not indexed_splitk_layout_supported(
                query_heads=self.num_attention_heads,
                kv_heads=self.num_key_value_heads,
                head_dim=self.head_dim,
                block_size=self.indexer.compress_ratio,
                block_topk=self.indexer.block_topk,
                dtype=queries.dtype,
            ):
                indexed_decline = "unsupported layout"
            decline_reason = block_sparse_decline_reason(
                length,
                physical_length,
                training=bool(self.training),
            )
            if decline_reason is None and not block_sparse_layout_supported(
                query_heads=self.num_attention_heads,
                kv_heads=self.num_key_value_heads,
                head_dim=self.head_dim,
                block_size=self.indexer.compress_ratio,
                dtype=queries.dtype,
            ):
                decline_reason = "unsupported layout"

            # Keep the default dense path graph-identical: sorting and
            # compact-count construction happen only when a sparse consumer
            # is actually eligible.
            if indexed_decline is None or decline_reason is None:
                block_slots = slice(
                    0, self.indexer.token_budget, self.indexer.compress_ratio
                )
                tail_slots = slice(self.indexer.token_budget, None)
                invalid_index = mx.array(
                    physical_length, dtype=selected.token_indices.dtype
                )
                block_valid = selected.block_valid
                block_starts = mx.sort(
                    mx.where(
                        block_valid,
                        selected.token_indices[..., block_slots],
                        invalid_index,
                    ),
                    axis=-1,
                )
                block_counts = mx.sum(block_valid, axis=-1).astype(mx.int32)
                tail_valid = selected.tail_valid
                tail_indices = mx.sort(
                    mx.where(
                        tail_valid,
                        selected.token_indices[..., tail_slots],
                        invalid_index,
                    ),
                    axis=-1,
                )
                tail_counts = mx.sum(tail_valid, axis=-1).astype(mx.int32)

                if indexed_decline is None:
                    output = indexed_splitk_attention(
                        queries,
                        keys,
                        values,
                        block_starts,
                        block_counts,
                        tail_indices,
                        tail_counts,
                        block_size=self.indexer.compress_ratio,
                        scale=self.scale,
                    )
                    self.indexed_splitk_route_constructions += 1
                elif decline_reason is None:
                    output = block_sparse_attention(
                        queries,
                        keys,
                        values,
                        block_starts,
                        block_counts,
                        tail_indices,
                        tail_counts,
                        block_size=self.indexer.compress_ratio,
                    )
                    # MLX evaluates lazily. Do not add a per-layer sync here.
                    self.block_sparse_route_constructions += 1

            if indexed_decline is not None:
                self._record_indexed_splitk_decline(indexed_decline)
            if output is None and decline_reason is not None:
                self._record_block_sparse_decline(decline_reason)

        if output is None and isinstance(selected, _QSASelection) and decode_gather:
            # Adapted from mlx-lm models/qwen4_exp/layers.py (MIT,
            # Copyright © 2026 Apple Inc.). Gather whole selected rows from
            # the allocated buffers; flattening a sliced KV view would copy
            # the entire context when B * kv_heads > 1. Explicitly enabled
            # specialized kernels above retain priority over this fallback.
            key_buffer = keys if kv_cache is None else kv_cache.keys
            value_buffer = values if kv_cache is None else kv_cache.values
            capacity = key_buffer.shape[2]
            first = mx.arange(0, batch * self.num_key_value_heads * capacity, capacity)
            rows = first.reshape(batch, self.num_key_value_heads, 1)
            rows = rows + selected.token_indices[:, :1]
            gathered_keys = mx.take(key_buffer.reshape(-1, self.head_dim), rows, axis=0)
            gathered_values = mx.take(
                value_buffer.reshape(-1, self.head_dim), rows, axis=0
            )
            output = mx.fast.scaled_dot_product_attention(
                queries,
                gathered_keys,
                gathered_values,
                scale=self.scale,
                mask=selected.valid[:, None],
            )

        if output is None:
            dense_selection = (
                selected.dense_mask()
                if isinstance(selected, _QSASelection)
                else selected
            )
            additive_mask = (
                mask
                if dense_selection is None
                else mx.where(
                    dense_selection,
                    mx.array(0.0, dtype=queries.dtype),
                    mx.array(-1e9, dtype=queries.dtype),
                )
            )
            output = scaled_dot_product_attention(
                queries,
                keys,
                values,
                cache=kv_cache,
                scale=self.scale,
                mask=additive_mask,
            )
        if selected is None:
            # Like upstream's attention/index-cache dependency: decode below
            # the sparse budget must still evaluate the otherwise unread index
            # state. This bounds its lazy graph without a per-layer mx.eval.
            output = mx.depends(
                output, [state for state in index_cache.state if state is not None]
            )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(output * mx.sigmoid(gate))


def qwen4_qsa_block_sparse_stats(model: nn.Module) -> dict[str, Any]:
    """Aggregate sparse-route constructions and every dense fallback reason."""
    stats: dict[str, Any] = {
        "route_constructions": 0,
        "declines": 0,
        "decline_reasons": {},
    }
    for _, module in model.named_modules():
        if not isinstance(module, QSAAttention):
            continue
        stats["route_constructions"] += module.block_sparse_route_constructions
        stats["declines"] += module.block_sparse_declines
        for reason, count in module.block_sparse_decline_reasons.items():
            stats["decline_reasons"][reason] = (
                stats["decline_reasons"].get(reason, 0) + count
            )
    return stats


def qwen4_qsa_indexed_splitk_stats(model: nn.Module) -> dict[str, Any]:
    """Aggregate indexed split-K constructions and fail-closed reasons."""
    stats: dict[str, Any] = {
        "route_constructions": 0,
        "declines": 0,
        "decline_reasons": {},
    }
    for _, module in model.named_modules():
        if not isinstance(module, QSAAttention):
            continue
        stats["route_constructions"] += module.indexed_splitk_route_constructions
        stats["declines"] += module.indexed_splitk_declines
        for reason, count in module.indexed_splitk_decline_reasons.items():
            stats["decline_reasons"][reason] = (
                stats["decline_reasons"].get(reason, 0) + count
            )
    return stats


def qwen4_qsa_stage1_stats(model: nn.Module) -> dict[str, Any]:
    """Aggregate fused QSA selector constructions and fallback reasons."""
    stats: dict[str, Any] = {
        "route_constructions": 0,
        "declines": 0,
        "decline_reasons": {},
    }
    for _, module in model.named_modules():
        if not isinstance(module, QSAIndexer):
            continue
        stats["route_constructions"] += module.stage1_route_constructions
        stats["declines"] += module.stage1_declines
        for reason, count in module.stage1_decline_reasons.items():
            stats["decline_reasons"][reason] = (
                stats["decline_reasons"].get(reason, 0) + count
            )
    return stats


def _splitmix64(value: int) -> int:
    mask = (1 << 64) - 1
    value = (value + 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return (value ^ (value >> 31)) & mask


def build_layer_multipliers(
    unigram_vocab_size: int,
    ngram_size: int,
    ple_layer_index: int,
    seed: int,
) -> list[int]:
    multiplier_max = ((1 << 63) - 1) // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + 10007 * ple_layer_index
    return [
        2 * (_splitmix64(base_seed + 0x9E3779B97F4A7C15 * (index + 1)) % half_bound) + 1
        for index in range(ngram_size)
    ]


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % divisor for divisor in range(3, math.isqrt(value) + 1, 2))


def find_nth_prime_after(start: int, count: int) -> int:
    value = start
    for _ in range(count):
        value += 1
        while not _is_prime(value):
            value += 1
    return value


class ShardedEmbedding(nn.Module):
    """Exact row-wise embedding split matching the checkpoint's 128 shards.

    Keeping shards as independent ``nn.Embedding`` leaves conversion and
    serving bounded: quantization never concatenates the 51B-parameter PLE
    table into one temporary tensor.
    """

    def __init__(self, num_embeddings: int, dims: int, parts: int):
        super().__init__()
        if num_embeddings % parts:
            raise ValueError("sharded embedding rows must divide evenly")
        self.rows_per_shard = num_embeddings // parts
        self.shards = [nn.Embedding(self.rows_per_shard, dims) for _ in range(parts)]

    def pack_columns(self, ranges: list[tuple[int, int]]) -> bool:
        """Re-pack shards into one table per id column after loading.

        Column ``c`` of every lookup holds rows in ``ranges[c]`` (one hash
        head each). With one table per column a lookup is a plain device
        gather, so decode no longer reads ids back to the host to pick
        shards, which stalled the asynchronous decode pipeline every token.
        Rows and their quantization are copied unchanged, so lookups are
        bit-identical. Shards are released as soon as no later column needs
        them, so the transient peak is about one column table.
        """
        shards = list(self.shards)
        if not shards or getattr(self, "column_tables", None) is not None:
            return False
        first = shards[0]
        if type(first) is nn.QuantizedEmbedding:
            leaves: tuple[str, ...] = ("weight", "scales", "biases")
            quant = (first.group_size, first.bits, first.mode)
            if first.mode != "affine" or any(
                type(s) is not nn.QuantizedEmbedding
                or (s.group_size, s.bits, s.mode) != quant
                or "biases" not in s
                for s in shards
            ):
                return False
        elif type(first) is nn.Embedding:
            leaves, quant = ("weight",), None
            if any(type(s) is not nn.Embedding for s in shards):
                return False
        else:
            return False
        rows = self.rows_per_shard
        total = rows * len(shards)
        if not ranges:
            return False
        previous_end = 0
        for start, end in ranges:
            if not previous_end <= start < end <= total:
                return False
            previous_end = end
        tables = []
        released = 0
        try:
            for column, (start, end) in enumerate(ranges):
                parts: dict[str, list[mx.array]] = {leaf: [] for leaf in leaves}
                for shard_id in range(start // rows, (end - 1) // rows + 1):
                    low = max(start, shard_id * rows) - shard_id * rows
                    high = min(end, (shard_id + 1) * rows) - shard_id * rows
                    for leaf in leaves:
                        parts[leaf].append(shards[shard_id][leaf][low:high])
                packed = {
                    leaf: mx.contiguous(mx.concatenate(values, axis=0))
                    for leaf, values in parts.items()
                }
                mx.eval(packed)
                tables.append(packed)
                del parts
                next_start = (
                    ranges[column + 1][0] if column + 1 < len(ranges) else total
                )
                if next_start // rows > released:
                    # Drop the module's references so released shards free.
                    self.shards = []
                    for shard_id in range(released, next_start // rows):
                        shards[shard_id] = None  # type: ignore[call-overload]
                    released = next_start // rows
                    mx.clear_cache()
        except Exception as exc:
            del tables
            if not released:
                self.shards = shards  # nothing freed yet: keep the sharded path
                mx.clear_cache()
                raise
            raise RuntimeError(
                "PLE column packing failed after releasing embedding shards; "
                "reload the model (set RAPID_MLX_QWEN4_PLE_COLUMNS=0 to skip "
                "packing)"
            ) from exc
        self.column_tables = tables
        self._column_starts = tuple(start for start, _ in ranges)
        self._column_quant = quant
        return True

    def _column_lookup(self, indices: mx.array) -> mx.array:
        tables = self.column_tables
        if indices.shape[-1] != len(tables):
            raise ValueError("PLE lookup columns do not match the packed tables")
        quant, weight = self._column_quant, tables[0]["weight"]
        dtype = tables[0]["scales"].dtype if quant is not None else weight.dtype
        if (
            indices.size > 0
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and dtype in (mx.bfloat16, mx.float16, mx.float32)
            and (quant is None or (quant[2] == "affine" and weight.dtype == mx.uint32))
        ):
            ncols, rows = len(tables), indices.size // len(tables)
            leaves = ("weight", "scales", "biases") if quant else ("weight",)
            chunk = _PLE_QUANT_GATHER_CHUNK if quant else _PLE_DENSE_GATHER_CHUNK
            sources = [t[k] for t in tables for k in leaves]
            cached = getattr(self, "_column_metal_cache", None)
            if (
                cached is None
                or cached[0][0] is not tables
                or cached[0][1] != chunk
                or len(cached[0][2]) != len(sources)
                # Aliases are only valid for the exact source tensors they were
                # built from; any in-place table replacement must rebuild them.
                or any(a is not b for a, b in zip(cached[0][2], sources))
            ):
                views = {k: [_leading_row_alias(t[k]) for t in tables] for k in leaves}
                starts = [
                    mx.array(self._column_starts[c : c + chunk], dtype=mx.int64)
                    for c in range(0, ncols, chunk)
                ]
                self._column_metal_cache = ((tables, chunk, sources), views, starts)
            _, views, starts = self._column_metal_cache
            flat = mx.contiguous(indices.reshape(rows, ncols).astype(mx.int64))
            parts = []
            for col0, start in zip(range(0, ncols, chunk), starts):
                cols = min(chunk, ncols - col0)
                inputs = [flat, start] + [
                    v for leaf in leaves for v in views[leaf][col0 : col0 + cols]
                ]
                template = [("T", dtype), ("TOTAL_COLS", ncols)]
                template.append(("COL_OFFSET", col0))
                width = weight.shape[-1]
                shapes: list[tuple[int, ...]] = [(rows, cols, width)]
                dtypes = [dtype]
                if quant:
                    groups = tables[0]["scales"].shape[-1]
                    kernel = _ple_quant_column_gather_kernel(cols)
                    template += [("WORDS", width), ("GROUPS", groups)]
                    shapes.append((2, rows, cols, groups))
                    dtypes = [mx.uint32, dtype]
                else:
                    kernel = _ple_dense_column_gather_kernel(cols)
                    template += [("DIMS", width)]
                result = kernel(
                    inputs=inputs,
                    template=template,
                    grid=(rows, cols, 1),
                    threadgroup=(max(1, min(rows, 256 // cols)), cols, 1),
                    output_shapes=shapes,
                    output_dtypes=dtypes,
                )
                parts.append((result[0], *result[1]) if quant else result)
            merged = [
                p[0] if len(p) == 1 else mx.concatenate(list(p), axis=1)
                for p in zip(*parts)
            ]
            output = merged[0]
            if quant:
                output = mx.dequantize(
                    *merged, group_size=quant[0], bits=quant[1], mode=quant[2]
                )
            return output.reshape(*indices.shape, -1)
        gathered = {
            leaf: mx.stack(
                [
                    mx.take(table[leaf], indices[..., column] - start, axis=0)
                    for column, (table, start) in enumerate(
                        zip(tables, self._column_starts)
                    )
                ],
                axis=-2,
            )
            for leaf in tables[0]
        }
        if self._column_quant is None:
            return gathered["weight"]
        group_size, bits, mode = self._column_quant
        return mx.dequantize(
            gathered["weight"],
            scales=gathered["scales"],
            biases=gathered["biases"],
            group_size=group_size,
            bits=bits,
            mode=mode,
        )

    def __call__(self, indices: mx.array) -> mx.array:
        if getattr(self, "column_tables", None) is not None:
            return self._column_lookup(indices)
        shard_ids = indices // self.rows_per_shard
        # Evaluating at most 128 small integer ids selects only the embedding
        # shards needed by this request; it never materializes embedding rows.
        used = sorted({int(value) for value in shard_ids.reshape(-1).tolist()})
        output = None
        for shard_id in used:
            shard_id = int(shard_id)
            local = indices - shard_id * self.rows_per_shard
            mask = shard_ids == shard_id
            gathered = self.shards[shard_id](mx.clip(local, 0, self.rows_per_shard - 1))
            gathered = mx.where(mask[..., None], gathered, 0)
            output = gathered if output is None else output + gathered
        if output is None:
            return mx.zeros((*indices.shape, self.shards[0].weight.shape[-1]))
        return output


class NGramEmbedding(nn.Module):
    """Segment-aware hashed bigram/trigram embedding used by PLE."""

    def __init__(
        self,
        args: TextModelArgs,
        *,
        embedding_dim: int,
        ple_layer_index: int,
    ):
        super().__init__()
        self.ngram_size = args.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = args.heads_per_ngram
        self.ngram_heads = self.context_len * self.heads_per_ngram
        self.eos_token_ids = tuple(
            args.eos_token_id
            if isinstance(args.eos_token_id, list)
            else [cast(int, args.eos_token_id)]
        )
        self.eos_token_id = self.eos_token_ids[0]
        sizes = [
            find_nth_prime_after(
                args.ngram_vocab_size_base - 1,
                ple_layer_index * self.ngram_heads + head + 1,
            )
            for head in range(self.ngram_heads)
        ]
        offsets: list[int] = []
        offset = 0
        for size in sizes:
            offsets.append(offset)
            offset += size
        divisor = args.make_ngram_vocab_size_divisible_by
        padded_rows = ((offset + divisor - 1) // divisor) * divisor
        self.layer_multipliers = mx.array(
            build_layer_multipliers(
                args.vocab_size,
                args.ngram_size,
                ple_layer_index,
                args.seed,
            ),
            dtype=mx.int64,
        )
        self.ngram_heads_vocab_sizes = mx.array(sizes, dtype=mx.int64)
        self.ngram_heads_offsets = mx.array(offsets, dtype=mx.int64)
        self.ngram_embedding = ShardedEmbedding(
            padded_rows,
            embedding_dim // self.ngram_heads,
            args.split_ngram_parts,
        )

    def _shift_right_ignore_eos(self, token_ids: mx.array, shift: int) -> mx.array:
        if shift == 0:
            return token_ids
        _, length = token_ids.shape
        positions = mx.arange(length, dtype=mx.int64)
        is_eos = token_ids == self.eos_token_ids[0]
        for eos_token_id in self.eos_token_ids[1:]:
            is_eos = is_eos | (token_ids == eos_token_id)
        eos_positions = mx.where(is_eos, positions, -1)
        previous_eos_inclusive = mx.cummax(eos_positions, axis=1)
        previous_eos = mx.concatenate(
            [
                mx.full((token_ids.shape[0], 1), -1, dtype=mx.int64),
                previous_eos_inclusive[:, :-1],
            ],
            axis=1,
        )
        position_in_segment = positions[None, :] - previous_eos - 1
        source_positions = positions - shift
        gather_positions = mx.maximum(source_positions, 0)[None, :]
        gather_positions = mx.broadcast_to(gather_positions, token_ids.shape)
        shifted = mx.take_along_axis(token_ids, gather_positions, axis=1)
        valid = (position_in_segment >= shift) & (source_positions[None, :] >= 0)
        return mx.where(valid, shifted, self.eos_token_id)

    def compute_ids(
        self,
        input_ids: mx.array,
        cache: Any | None = None,
        *,
        record_rollback: bool = False,
    ) -> mx.array:
        if (
            cache is not None
            and cache[3] is not None
            and cache.lengths is None
            and not record_rollback
        ):
            ids, next_state = _ngram_ids_and_state(
                cache[3],
                input_ids,
                self.layer_multipliers,
                self.ngram_heads_vocab_sizes,
                self.ngram_heads_offsets,
                self.eos_token_ids,
                self.ngram_size,
                self.heads_per_ngram,
            )
            cache[3] = next_state
            return cast(mx.array, ids)
        input_ids = input_ids.astype(mx.int64)
        if cache is not None and cache[3] is not None:
            previous = cache[3]
        else:
            previous = mx.full(
                (input_ids.shape[0], self.context_len),
                self.eos_token_id,
                dtype=mx.int64,
            )
        history = mx.concatenate([previous, input_ids], axis=1)
        if cache is not None:
            if cache.lengths is not None:
                valid = mx.clip(cache.lengths, 0, input_ids.shape[1])
                positions = (valid[:, None] + mx.arange(self.context_len))[..., None]
                cache[3] = mx.take_along_axis(
                    history[..., None], positions, axis=1
                ).squeeze(-1)
            else:
                cache[3] = mx.contiguous(history[:, -self.context_len :])
            if record_rollback:
                cache.record_slot_snapshots(
                    3,
                    [
                        mx.contiguous(
                            history[:, position : position + self.context_len]
                        )
                        for position in range(1, input_ids.shape[1])
                    ],
                )
        return _ngram_ids(
            history,
            self.layer_multipliers,
            self.ngram_heads_vocab_sizes,
            self.ngram_heads_offsets,
            self.eos_token_ids,
            self.ngram_size,
            self.heads_per_ngram,
        )

    def __call__(
        self,
        input_ids: mx.array,
        cache: Any | None = None,
        *,
        record_rollback: bool = False,
    ) -> mx.array:
        ids = self.compute_ids(
            input_ids,
            cache,
            record_rollback=record_rollback,
        )
        return self.ngram_embedding(ids).flatten(-2)

    def pack_column_tables(self) -> bool:
        """Re-pack the row shards into one table per hash head (see below)."""
        table = self.ngram_embedding
        if type(table) is not ShardedEmbedding:
            return False  # SSD / NVMe replacements keep their own lookup.
        sizes = [int(v) for v in self.ngram_heads_vocab_sizes.tolist()]
        offsets = [int(v) for v in self.ngram_heads_offsets.tolist()]
        return table.pack_columns(
            [(start, start + size) for start, size in zip(offsets, sizes)]
        )


class PLELayer(nn.Module):
    """Exact PLE projection, gating, and dilation-three short convolution."""

    def __init__(
        self,
        args: TextModelArgs,
        *,
        ple_layer_index: int,
    ):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.hc_count = args.hc_count
        hc_width = args.hc_count * args.hidden_size
        embed_dim = cast(int, args.ple_embed_dim)
        self.ple_embedding = NGramEmbedding(
            args,
            embedding_dim=embed_dim,
            ple_layer_index=ple_layer_index,
        )
        self.key_proj = nn.Linear(embed_dim, hc_width, bias=False)
        self.value_proj = nn.Linear(embed_dim, args.hidden_size, bias=False)
        self.norm_key = ZeroCenteredRMSNorm(
            hc_width, group_size=args.hidden_size, eps=args.rms_norm_eps
        )
        self.norm_query = ZeroCenteredRMSNorm(
            hc_width, group_size=args.hidden_size, eps=args.rms_norm_eps
        )
        self.norm_conv = ZeroCenteredRMSNorm(
            hc_width, group_size=args.hidden_size, eps=args.rms_norm_eps
        )
        self.conv_state_len = (args.ple_conv_kernel_size - 1) * args.ngram_size
        self.conv1d = nn.Conv1d(
            hc_width,
            hc_width,
            kernel_size=args.ple_conv_kernel_size,
            dilation=args.ngram_size,
            groups=hc_width,
            bias=False,
        )
        self.conv_dilation = args.ngram_size

    def _short_conv(
        self,
        x: mx.array,
        cache: Any | None,
        *,
        record_rollback: bool = False,
    ) -> mx.array:
        if cache is not None and cache[2] is not None:
            state = cache[2]
        else:
            state = mx.zeros(
                (x.shape[0], self.conv_state_len, x.shape[-1]), dtype=x.dtype
            )
        conv_input = mx.concatenate([state, x], axis=1)
        if cache is not None:
            if cache.lengths is not None:
                valid = mx.clip(cache.lengths, 0, x.shape[1])
                positions = (valid[:, None] + mx.arange(self.conv_state_len))[..., None]
                cache[2] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[2] = mx.contiguous(conv_input[:, -self.conv_state_len :, :])
            if record_rollback:
                cache.record_slot_snapshots(
                    2,
                    [
                        mx.contiguous(
                            conv_input[:, position : position + self.conv_state_len, :]
                        )
                        for position in range(1, x.shape[1])
                    ],
                )
        if x.shape[1] <= _PLE_SHIFTED_CONV_MAX_ROWS:
            convolved = _depthwise_dilated_conv(
                conv_input, self.conv1d.weight, self.conv_dilation
            )
        else:
            convolved = self.conv1d(conv_input)
        return nn.silu(convolved)

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        cache: Any | None,
        mask: mx.array | None = None,
        *,
        record_rollback: bool = False,
        embeddings: mx.array | None = None,
    ) -> mx.array:
        if embeddings is None:
            if mask is not None:
                input_ids = mx.where(mask, input_ids, self.ple_embedding.eos_token_id)
            embeddings = self.ple_embedding(
                input_ids,
                cache,
                record_rollback=record_rollback,
            )
        keys = self.norm_key(self.key_proj(embeddings)).reshape(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        values = self.value_proj(embeddings)
        queries = self.norm_query(hidden_states).reshape(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        gate = mx.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(
            self.hidden_size
        )
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated = mx.sigmoid(gate) * values[..., None, :]
        gated = gated.flatten(-2)
        normalized = self.norm_conv(gated)
        if mask is not None:
            gated = mx.where(mask[..., None], gated, 0)
            normalized = mx.where(mask[..., None], normalized, 0)
        return gated + self._short_conv(
            normalized,
            cache,
            record_rollback=record_rollback,
        )


class DecoderLayer(nn.Module):
    def __init__(self, args: TextModelArgs, layer_index: int):
        super().__init__()
        self.layer_type = cast(list[str], args.layer_types)[layer_index]
        self.is_linear = self.layer_type == "linear_attention"
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(args)
        else:
            self.self_attn = QSAAttention(args)
        self.mlp = SparseMoeBlock(args)
        ple_index = (
            args.ple_layer_ids.index(layer_index + 1)
            if layer_index + 1 in args.ple_layer_ids
            else None
        )
        self.ple = (
            PLELayer(args, ple_layer_index=ple_index) if ple_index is not None else None
        )
        self.attn_hyper_connection = GatedResidual(args)
        self.mlp_hyper_connection = GatedResidual(args)

    @staticmethod
    def _combine(
        output: mx.array,
        residual: mx.array,
        injection: mx.array,
    ) -> mx.array:
        return _hc_inject(output, residual, injection)

    def __call__(
        self,
        hidden_states: mx.array,
        *,
        input_ids: mx.array,
        mask: mx.array | None,
        cache: Any | None,
        ple_embeddings: mx.array | None = None,
        record_rollback: bool = False,
        record_qsa_rollback: bool = False,
        target_verify: bool = False,
        write=None,
        defer_write: bool = False,
    ) -> Any:
        # Returns ``(residual, output, injection)`` when ``defer_write`` is set
        # so the next layer's fused HC can apply the write; else one array.
        if self.ple is not None:
            if write is not None:
                hidden_states = self._combine(write[0], hidden_states, write[1])
                write = None
            hidden_states = hidden_states + self.ple(
                hidden_states,
                input_ids,
                cache,
                mask,
                record_rollback=record_rollback,
                embeddings=ple_embeddings,
            )
        mixed, residual, injection = self.attn_hyper_connection(
            hidden_states, write=write
        )
        if self.is_linear:
            output = self.linear_attn(
                mixed,
                mask=mask,
                cache=cache,
                record_rollback=record_rollback,
            )
        else:
            output = self.self_attn(
                mixed,
                cache=cache,
                mask=mask,
                record_rollback=record_qsa_rollback,
            )
        mixed, residual, injection = self.mlp_hyper_connection(
            residual, write=(output, injection)
        )
        output = self.mlp(mixed, target_verify=target_verify or record_rollback)
        if defer_write:
            return residual, output, injection
        return self._combine(output, residual, injection)


class Qwen4ExpTextModel(nn.Module):
    def __init__(self, args: TextModelArgs):
        super().__init__()
        self.args = args
        self.loop: Qwen4Loop | None = None
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            DecoderLayer(args, layer_index)
            for layer_index in range(args.num_hidden_layers)
        ]
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        self._linear_index = next(
            (index for index, layer in enumerate(self.layers) if layer.is_linear), None
        )
        self._attention_index = next(
            (index for index, layer in enumerate(self.layers) if not layer.is_linear),
            None,
        )

    @trace_forward("target")
    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
        *,
        return_hidden: bool = False,
        record_rollback: bool = False,
        record_qsa_rollback: bool = False,
    ) -> mx.array | tuple[mx.array, mx.array]:
        hidden_states = (
            input_embeddings
            if input_embeddings is not None
            else self.embed_tokens(inputs)
        )
        hidden_states = mx.tile(hidden_states, (1, 1, self.args.hc_count))
        loop = getattr(self, "loop", None)
        if loop is not None:
            commit_p1 = getattr(loop, "cache_policy", "multi_pass") == "commit_p1"
            count = (
                len(self.layers)
                if commit_p1
                else len(self.layers) + loop.extra_passes * len(loop.core)
            )
            if record_rollback or record_qsa_rollback:
                raise ValueError(
                    "Qwen4 loop inference does not support speculative rollback"
                )
            if cache is None:
                cache = [None] * count
            elif len(cache) != count:
                raise ValueError(
                    "Qwen4 loop inference requires a cache from make_cache()"
                )
        elif cache is None:
            cache = [None] * len(self.layers)
        linear_index = self._linear_index
        linear_mask = (
            None
            if linear_index is None
            else create_ssm_mask(hidden_states, cache[linear_index])
        )
        attention_index = self._attention_index
        attention_cache = (
            None
            if attention_index is None or cache[attention_index] is None
            else cache[attention_index][0]
        )
        attention_mask = create_attention_mask(hidden_states, attention_cache)
        if loop is not None:
            # Same per-layer async dispatch as the stock decode path, so Python
            # graph building for the extra passes overlaps GPU work.
            eager = (
                not env_falsey("RAPID_MLX_QWEN4_EAGER_LAYER_DISPATCH")
                and not self.training
                and hidden_states.shape[0] == 1
                and 1 <= hidden_states.shape[1] <= 8
            )

            def run_layer(i, states, layer_cache):
                layer = self.layers[i]
                states = layer(
                    states,
                    input_ids=inputs,
                    mask=linear_mask if layer.is_linear else attention_mask,
                    cache=layer_cache,
                    target_verify=return_hidden,
                )
                if eager:
                    mx.async_eval(states)
                return states

            for i in range(loop.core.start):
                hidden_states = run_layer(i, hidden_states, cache[i])
            anchor = hidden_states
            if commit_p1:
                from .qwen4_loop import make_shadow_core_cache, snapshot_core_cache

                pre_snaps = {i: snapshot_core_cache(cache[i]) for i in loop.core}
                for i in loop.core:
                    hidden_states = run_layer(i, hidden_states, cache[i])

                batch_size = int(hidden_states.shape[0])
                seq_len = int(hidden_states.shape[1])
                adaptive = bool(getattr(loop, "syndrome_early_exit", False))
                taus = getattr(loop, "syndrome_taus", ())
                active: mx.array | None = None
                if adaptive:
                    if isinstance(linear_mask, mx.array):
                        active = linear_mask.astype(mx.bool_)
                    elif (
                        attention_index is not None
                        and cache[attention_index] is not None
                        and hasattr(cache[attention_index][1], "valid_spans")
                    ):
                        spans = cache[attention_index][1].valid_spans(seq_len)
                        rows = []
                        for start, count in spans:
                            row = (
                                [False] * start
                                + [True] * count
                                + [False] * max(0, seq_len - start - count)
                            )
                            rows.append(row[:seq_len])
                        active = mx.array(rows, dtype=mx.bool_)
                    else:
                        active = mx.ones((batch_size, seq_len), dtype=mx.bool_)
                passes_used = [1] * batch_size

                for p in range(loop.extra_passes):
                    if adaptive and active is not None:
                        syndrome = loop.syndrome(hidden_states)
                        active = active & (syndrome > taus[p])
                        if not bool(mx.any(active).item()):
                            break

                    previous = hidden_states
                    next_states = loop.workspace_entry(anchor, previous, p)
                    for i in loop.core:
                        next_states = loop.mix(next_states, previous, p, i)
                        next_states = run_layer(
                            i, next_states, make_shadow_core_cache(pre_snaps[i])
                        )

                    if adaptive and active is not None:
                        hidden_states = mx.where(
                            active[..., None], next_states, hidden_states
                        )
                        if seq_len == 1:
                            active_list = active[:, 0].tolist()
                            for row_idx in range(batch_size):
                                if active_list[row_idx]:
                                    passes_used[row_idx] = p + 2
                    else:
                        hidden_states = next_states
                        if seq_len == 1:
                            for row_idx in range(batch_size):
                                passes_used[row_idx] = p + 2

                if seq_len == 1 and hasattr(loop, "record_decode_passes"):
                    loop.record_decode_passes(passes_used)
            else:
                for i in loop.core:
                    hidden_states = run_layer(i, hidden_states, cache[i])
                cache_index = len(self.layers)
                for p in range(loop.extra_passes):
                    previous = hidden_states
                    hidden_states = loop.workspace_entry(anchor, previous, p)
                    for i in loop.core:
                        hidden_states = loop.mix(hidden_states, previous, p, i)
                        hidden_states = run_layer(i, hidden_states, cache[cache_index])
                        cache_index += 1
            for i in range(loop.core.stop, len(self.layers)):
                hidden_states = run_layer(i, hidden_states, cache[i])
            output = self.hyper_connection_mixer(hidden_states)
            return (output, hidden_states) if return_hidden else output

        eager_dispatch = (
            not env_falsey("RAPID_MLX_QWEN4_EAGER_LAYER_DISPATCH")
            and not self.training
            and hidden_states.shape[0] == 1
            and 1 <= hidden_states.shape[1] <= 8
        )
        interval = _eager_dispatch_interval() if eager_dispatch else 1
        # A replaced or wrapped mixer without the fused path keeps stock writes.
        fused_enabled = getattr(self.hyper_connection_mixer, "_fused_hc_enabled", None)
        defer_write = (
            not self.training and callable(fused_enabled) and bool(fused_enabled())
        )
        write: tuple[mx.array, mx.array] | None = None
        ple_prefetches: dict[int, tuple[Any, Any]] = {}
        if not self.training and inputs.shape[1] > 1:
            for i in range(1, len(self.layers)):
                ple = getattr(self.layers[i], "ple", None)
                if ple is None:
                    continue
                table = ple.ple_embedding.ngram_embedding
                if hasattr(table, "prefetch"):
                    ple_in = (
                        mx.where(linear_mask, inputs, ple.ple_embedding.eos_token_id)
                        if linear_mask is not None
                        else inputs
                    )
                    ple_ids = ple.ple_embedding.compute_ids(
                        ple_in,
                        cache[i],
                        record_rollback=record_rollback,
                    )
                    ple_prefetches[i] = (table, table.prefetch(ple_ids))
        for index, (layer, layer_cache) in enumerate(zip(self.layers, cache)):
            prefetched = ple_prefetches.pop(index, None)
            ple_embeddings = (
                None
                if prefetched is None
                else prefetched[0].finish_prefetch(prefetched[1]).flatten(-2)
            )
            hidden_states = layer(
                hidden_states,
                write=write,
                defer_write=defer_write,
                input_ids=inputs,
                mask=linear_mask if layer.is_linear else attention_mask,
                cache=layer_cache,
                ple_embeddings=ple_embeddings,
                record_rollback=record_rollback,
                record_qsa_rollback=record_qsa_rollback,
                # MTP's singleton/park target must use the same expert math
                # as verification. Affine4 is approximate, while the verify
                # path is exact; mixing them changes the target distribution
                # and the hidden state handed to the drafter as K changes.
                target_verify=return_hidden or record_rollback,
            )
            if defer_write:
                hidden_states, pending_output, pending_injection = hidden_states
                write = (pending_output, pending_injection)
            if index + 1 in ple_prefetches or (
                eager_dispatch and (index < 2 or index % interval == 0)
            ):
                mx.async_eval(
                    (hidden_states, *write) if write is not None else hidden_states
                )
            record_fastpath("eager", eager_dispatch, "disabled_or_shape_or_training")
        if write is not None:
            output, hidden_states = self.hyper_connection_mixer(
                hidden_states, write=write
            )
        else:
            output = self.hyper_connection_mixer(hidden_states)
        return (output, hidden_states) if return_hidden else output


_EXPERT_RE = re.compile(
    r"(.*\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight"
)


# FP8 decoding adapted from mlx-lm, Copyright © 2026 Apple Inc. (MIT).
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
def _dequant_fp8(weight: mx.array, scale_inv: mx.array) -> mx.array:
    """Decode FP8 weights with one multiplicative scale per 128 x 128 block."""
    rows, cols = weight.shape
    weight = mx.from_fp8(weight, dtype=mx.bfloat16)
    weight = mx.pad(weight, [(0, -rows % 128), (0, -cols % 128)])
    padded_rows, padded_cols = weight.shape
    weight = weight.reshape(padded_rows // 128, 128, padded_cols // 128, 128)
    weight = weight * scale_inv[:, None, :, None]
    return weight.reshape(padded_rows, padded_cols)[:rows, :cols].astype(mx.bfloat16)


class TextModel(nn.Module):
    def __init__(self, args: TextModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen4ExpTextModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
        return_hidden: bool = False,
        n_confirmed: int = 0,
    ) -> mx.array | tuple[mx.array, mx.array]:
        hidden_result = self.model(
            inputs,
            cache,
            input_embeddings,
            return_hidden=return_hidden,
            record_rollback=n_confirmed > 0 and inputs.shape[1] > 1,
            record_qsa_rollback=n_confirmed > 1 and inputs.shape[1] > 2,
        )
        if return_hidden:
            hidden, mtp_hidden = cast(tuple[mx.array, mx.array], hidden_result)
        else:
            hidden = cast(mx.array, hidden_result)
        if self.args.tie_word_embeddings:
            logits = self.model.embed_tokens.as_linear(hidden)
        else:
            logits = self.lm_head(hidden)
        return (logits, mtp_hidden) if return_hidden else logits

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        caches = []
        layers = self.layers
        if (loop := self.model.loop) is not None and getattr(
            loop, "cache_policy", "multi_pass"
        ) != "commit_p1":
            layers = (
                layers + layers[loop.core.start : loop.core.stop] * loop.extra_passes
            )
        for layer in layers:
            if layer.is_linear:
                caches.append(
                    Qwen4ExpStateCache(size=4 if layer.ple is not None else 2)
                )
            else:
                caches.append(
                    CacheList(
                        KVCache(),
                        QSAIndexCache(layer.self_attn.indexer.compress_ratio),
                    )
                )
        return caches

    def sanitize(self, weights):
        weights = {
            key: value
            for key, value in weights.items()
            if not key.startswith(("mtp.", "model.mtp.", "visual.", "vision_tower."))
            and not any(part in key for part in (".mtp.", ".visual.", ".vision_tower."))
        }
        if self.args.tie_word_embeddings:
            weights.pop("lm_head.weight", None)
        for key in [key for key in weights if key.endswith(".weight_scale_inv")]:
            weight_key = key[: -len("_scale_inv")]
            weights[weight_key] = _dequant_fp8(weights[weight_key], weights.pop(key))
        for key in [
            key for key in weights if key.endswith("ngram_embedding.weight_scale")
        ]:
            prefix, scale = key[: -len("weight_scale")], weights.pop(key)
            for name in [name for name in weights if name.startswith(prefix)]:
                value = weights[name]
                if value.dtype == mx.uint8 and name.endswith(".weight"):
                    value = mx.from_fp8(value, dtype=scale.dtype)
                if mx.issubdtype(value.dtype, mx.floating):
                    weights[name] = value * scale
        sanitized = {}
        experts = {}
        for key, value in weights.items():
            if match := _EXPERT_RE.fullmatch(key):
                experts.setdefault((match[1], match[3]), {})[int(match[2])] = value
                continue
            if (
                key.endswith("conv1d.weight")
                and value.ndim == 3
                and value.shape[1] == 1
            ):
                value = value.moveaxis(2, 1)
            if ".mlp.experts.gate_up_proj" in key:
                gate_up = value
                midpoint = gate_up.shape[-2] // 2
                prefix, suffix = key.split("experts.gate_up_proj", 1)
                leaf = {"": "weight", ".scales": "scales", ".biases": "biases"}.get(
                    suffix
                )
                if leaf is None:
                    sanitized[key] = value
                    continue
                base = f"{prefix}switch_mlp"
                sanitized[f"{base}.gate_proj.{leaf}"] = gate_up[..., :midpoint, :]
                sanitized[f"{base}.up_proj.{leaf}"] = gate_up[..., midpoint:, :]
                continue
            if ".mlp.experts.down_proj" in key:
                prefix, suffix = key.split("experts.down_proj", 1)
                leaf = {"": "weight", ".scales": "scales", ".biases": "biases"}.get(
                    suffix
                )
                if leaf is not None:
                    key = f"{prefix}switch_mlp.down_proj.{leaf}"
            if ".ngram_embedding.shard_" in key:
                prefix, suffix = key.split(".ngram_embedding.shard_", 1)
                shard, leaf = suffix.split(".", 1)
                key = f"{prefix}.ngram_embedding.shards.{int(shard)}.{leaf}"
            sanitized[key] = value
        for (base, projection), parts in experts.items():
            sanitized[f"{base}.switch_mlp.{projection}.weight"] = mx.stack(
                [parts[index] for index in range(self.args.num_experts)]
            )
        self._sanitize_converted_layout(sanitized)
        from .qwen4_norm_convention import normalize_qwen4_checkpoint

        receipt = normalize_qwen4_checkpoint(self, sanitized, ZeroCenteredRMSNorm)
        if receipt is not None:
            self.norm_convention_receipt = receipt
        return sanitized

    def _sanitize_converted_layout(self, weights):
        """Restore the vendored parameter layout from mlx-lm conversions."""
        for key in [
            key for key in weights if key.endswith("input_mix_weight_down.weight")
        ]:
            if weights[key].shape[0] != self.args.hc_lowrank + self.args.hc_count:
                continue
            prefix = key[: -len("input_mix_weight_down.weight")]
            for leaf in ("weight", "scales", "biases"):
                name = f"{prefix}input_mix_weight_down.{leaf}"
                if name in weights:
                    value = weights[name]
                    weights[name] = value[: self.args.hc_lowrank]
                    weights[f"{prefix}block_inject_weight.{leaf}"] = value[
                        self.args.hc_lowrank :
                    ]

        for key in [key for key in weights if key.endswith("ngram_embedding.0.weight")]:
            prefix = key[: -len("ngram_embedding.0.weight")]
            layer = int(key.split(".layers.")[1].split(".")[0])
            embedding = self.layers[layer].ple.ple_embedding
            table = embedding.ngram_embedding
            sizes = embedding.ngram_heads_vocab_sizes.tolist()
            for leaf in ("weight", "scales", "biases"):
                if f"{prefix}ngram_embedding.0.{leaf}" not in weights:
                    continue
                heads = [
                    weights.pop(f"{prefix}ngram_embedding.{head}.{leaf}")
                    for head in range(len(sizes))
                ]
                if any(
                    head.shape[0] != size
                    for head, size in zip(heads, sizes, strict=True)
                ):
                    raise ValueError(
                        "Qwen4 per-head PLE rows do not match configured vocabulary"
                    )
                # Slice only the rows needed by each target shard; never join
                # the entire PLE table into one temporary allocation.
                for shard in range(len(table.shards)):
                    start = shard * table.rows_per_shard
                    end = start + table.rows_per_shard
                    pieces, offset = [], 0
                    for size, head in zip(sizes, heads, strict=True):
                        if start < offset + size and end > offset:
                            pieces.append(
                                head[max(start - offset, 0) : min(end - offset, size)]
                            )
                        offset += size
                    value = mx.concatenate(pieces, axis=0)
                    value = mx.pad(
                        value, [(0, table.rows_per_shard - value.shape[0]), (0, 0)]
                    )
                    weights[f"{prefix}ngram_embedding.shards.{shard}.{leaf}"] = value
            for name in (
                "layer_multipliers",
                "ngram_heads_vocab_sizes",
                "ngram_heads_offsets",
            ):
                weights.setdefault(prefix + name, getattr(embedding, name))

    @property
    def quant_predicate(self):
        def predicate(path, _module):
            if ".ple.ple_embedding.ngram_embedding.shards." in path:
                # The checkpoint's PLE tables have width 160.  Group 32 is the
                # largest established MLX group that divides that width, so it
                # preserves the source shape without a padding/slicing format.
                return {"group_size": 32, "bits": 4}
            if path.endswith("mlp.gate") or path.endswith("shared_expert_gate"):
                return {"group_size": 64, "bits": 8}
            return True

        return predicate

    @property
    def cast_predicate(self):
        return lambda path: not path.endswith("A_log")


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        if args.ple_nvme_sidecar:
            from .qwen4_ple_sidecar import require_load_source, validate_artifact

            require_load_source(args.ple_nvme_model_path)
            validate_artifact(args.ple_nvme_model_path, args.ple_nvme_sidecar)
        self.language_model = TextModel(TextModelArgs.from_dict(args.text_config))

    def __call__(
        self,
        inputs: mx.array,
        cache=None,
        input_embeddings=None,
        return_hidden: bool = False,
        n_confirmed: int = 0,
    ):
        return self.language_model(
            inputs,
            cache,
            input_embeddings,
            return_hidden=return_hidden,
            n_confirmed=n_confirmed,
        )

    @property
    def model(self):
        return self.language_model.model

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def sanitize(self, weights):
        mapped = {}
        for key, value in weights.items():
            if key.startswith(
                ("model.visual.", "model.vision_tower.", "visual.", "vision_tower.")
            ):
                continue
            if key.startswith(("mtp.", "model.mtp.")):
                continue
            if key.startswith("model.language_model"):
                key = key.replace("model.language_model", "language_model.model", 1)
            elif not key.startswith("language_model."):
                key = f"language_model.{key}"
            mapped[key] = value
        if self.args.ple_offload_model_path and not self.args.ple_nvme_sidecar:
            from .qwen4_ple_offload import install_memmap_ple

            mapped = install_memmap_ple(self, mapped, self.args.ple_offload_model_path)
        sanitized = self.language_model.sanitize(mapped)
        if self.args.ple_nvme_sidecar:
            from .qwen4_ple_nvme import install_file_backed_ple

            sanitized = install_file_backed_ple(
                self,
                sanitized,
                self.args.ple_nvme_sidecar,
                self.args.ple_nvme_model_path,
                cache_bytes=self.args.ple_nvme_cache_bytes,
            )
        return sanitized

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate

    @property
    def cast_predicate(self):
        return self.language_model.cast_predicate
