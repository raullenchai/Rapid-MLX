# SPDX-License-Identifier: Apache-2.0
"""MiniCPM5 MoE decoder with gated attention and sigmoid expert routing.

Ported from ml-explore/mlx-lm#2124 (MIT) and registered under
``mlx_lm.models.minicpm5_moe`` so the pinned mlx-lm loader can resolve it.
"""

from dataclasses import dataclass
from typing import Any

from .. import _mlx_compat

_mlx_compat.install()

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import KVCache
from mlx_lm.models.switch_layers import SwitchGLU


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "minicpm5_moe"
    hidden_size: int = 2048
    intermediate_size: int = 8192
    moe_intermediate_size: int = 512
    vocab_size: int = 130560
    num_hidden_layers: int = 28
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    n_routed_experts: int = 160
    n_shared_experts: int = 1
    num_experts_per_tok: int = 16
    first_k_dense_replace: int = 1
    routed_scaling_factor: float = 3.66
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5000000.0
    rope_parameters: dict[str, Any] | None = None
    rope_scaling: dict[str, Any] | None = None
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = True
    attention_bias: bool = False
    mlp_bias: bool = False
    use_gated_attention: bool = True
    tie_word_embeddings: bool = False
    hidden_act: str = "silu"


def _make_rope(a):
    params = a.rope_parameters or a.rope_scaling or {}
    if params.get("rope_type", params.get("type", "default")) != "default":
        raise ValueError("MiniCPM5 MoE supports only default RoPE")
    return nn.RoPE(
        a.head_dim, traditional=False, base=params.get("rope_theta", a.rope_theta)
    )


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim, bias=False):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=bias)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=bias)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=bias)

    def __call__(self, x):
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


def _group_expert_select(
    logits, bias, top_k, n_group, topk_group, routed_scaling_factor, norm_topk_prob
):
    scores = mx.sigmoid(logits.astype(mx.float32))
    choice = scores + bias.astype(mx.float32)
    if n_group > 1:
        choice = mx.unflatten(choice, -1, (n_group, -1))
        group_scores = mx.topk(choice, 2, axis=-1).sum(axis=-1, keepdims=True)
        k = n_group - topk_group
        group_idx = mx.argpartition(group_scores, kth=k - 1, axis=-2)[..., :k, :]
        choice = mx.put_along_axis(
            choice, mx.stop_gradient(group_idx), mx.array(-mx.inf), axis=-2
        )
        choice = mx.flatten(choice, -2, -1)
    inds = mx.argpartition(-choice, kth=top_k - 1, axis=-1)[..., :top_k]
    weights = mx.take_along_axis(scores, inds, axis=-1)
    if norm_topk_prob:
        weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
    return inds, weights * routed_scaling_factor


class Router(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.args = a
        self.weight = mx.zeros((a.n_routed_experts, a.hidden_size))
        self.e_score_correction_bias = mx.zeros((a.n_routed_experts,))

    def __call__(self, x):
        a = self.args
        logits = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        bias = self.e_score_correction_bias
        k, groups, keep = a.num_experts_per_tok, a.n_group, a.topk_group
        scale, norm = a.routed_scaling_factor, a.norm_topk_prob
        return _group_expert_select(logits, bias, k, groups, keep, scale, norm)


class MoE(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.gate = Router(a)
        dim, mid, experts = a.hidden_size, a.moe_intermediate_size, a.n_routed_experts
        self.switch_mlp = SwitchGLU(dim, mid, experts, bias=a.mlp_bias)
        shared_dim = a.moe_intermediate_size * a.n_shared_experts
        self.shared_experts = (
            MLP(a.hidden_size, shared_dim, a.mlp_bias) if shared_dim else None
        )

    def __call__(self, x):
        inds, weights = self.gate(x)
        y = (self.switch_mlp(x, inds) * weights[..., None]).sum(axis=-2).astype(x.dtype)
        if self.shared_experts is not None:
            y = y + self.shared_experts(x)
        return y


class Attention(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.n_heads = a.num_attention_heads
        self.n_kv_heads = a.num_key_value_heads
        self.head_dim = a.head_dim
        dim = a.hidden_size
        qdim, kvdim = self.n_heads * a.head_dim, self.n_kv_heads * a.head_dim
        bias = a.attention_bias
        self.gated = a.use_gated_attention
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(dim, qdim * (2 if self.gated else 1), bias=bias)
        self.k_proj = nn.Linear(dim, kvdim, bias=bias)
        self.v_proj = nn.Linear(dim, kvdim, bias=bias)
        self.o_proj = nn.Linear(qdim, dim, bias=bias)
        self.rope = _make_rope(a)

    def __call__(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, -1)
        if self.gated:
            q, gate = mx.split(q, 2, axis=-1)
        q = q.transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        offset = cache.offset if cache is not None else 0
        q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = scaled_dot_product_attention(
            q, k, v, cache=cache, scale=self.scale, mask=mask
        ).transpose(0, 2, 1, 3)
        if self.gated:
            out = out * mx.sigmoid(gate)
        return self.o_proj(out.reshape(B, L, -1))


class DecoderLayer(nn.Module):
    def __init__(self, a, layer_idx):
        super().__init__()
        self.self_attn = Attention(a)
        self.mlp = (
            MLP(a.hidden_size, a.intermediate_size, a.mlp_bias)
            if layer_idx < a.first_k_dense_replace
            else MoE(a)
        )
        self.input_layernorm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(a.hidden_size, a.rms_norm_eps)

    def __call__(self, x, mask=None, cache=None):
        h = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class MiniCPM5MoeModel(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.embed_tokens = nn.Embedding(a.vocab_size, a.hidden_size)
        self.layers = [DecoderLayer(a, i) for i in range(a.num_hidden_layers)]
        self.norm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(h, cache[0])
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)
        return self.norm(h)


class Model(nn.Module):
    def __init__(self, a):
        super().__init__()
        if a.hidden_act != "silu":
            raise ValueError("MiniCPM5 MoE requires silu")
        self.args, self.model_type = a, a.model_type
        self.model = MiniCPM5MoeModel(a)
        if not a.tie_word_embeddings:
            self.lm_head = nn.Linear(a.hidden_size, a.vocab_size, bias=False)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = self.model(inputs, cache, input_embeddings)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(h)
        return self.lm_head(h)

    def make_cache(self):
        return [KVCache() for _ in self.layers]

    def sanitize(self, weights):
        experts = range(self.args.n_routed_experts)
        for layer_idx in range(self.args.num_hidden_layers):
            prefix = f"model.layers.{layer_idx}.mlp"
            for proj in ("gate_proj", "up_proj", "down_proj"):
                for kind in ("weight", "scales", "biases", "bias"):
                    if f"{prefix}.experts.0.{proj}.{kind}" in weights:
                        keys = [f"{prefix}.experts.{e}.{proj}.{kind}" for e in experts]
                        weights[f"{prefix}.switch_mlp.{proj}.{kind}"] = mx.stack(
                            [weights.pop(k) for k in keys]
                        )
        if self.args.tie_word_embeddings:
            weights.pop("lm_head.weight", None)
        return {k: v for k, v in weights.items() if "rotary_emb.inv_freq" not in k}

    @property
    def layers(self):
        return self.model.layers

    @property
    def cast_predicate(self):
        return lambda path: "e_score_correction_bias" not in path
