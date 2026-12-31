# SPDX-License-Identifier: Apache-2.0
"""NemoChonk in its other published layout, ``model_type: mistral_large5``.

The network is the one in ``nemochonk.py``. This layout keeps the options in
``text_config``, joins the projections of an attention layer into one matrix,
and stores the residual weights before their sigmoid. Joined rows keep the
order of the original release: updates are grouped by head, not by step.

The vision tower and the multi-token prediction head are not loaded.
"""

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from . import nemochonk


class ModelArgs(nemochonk.ModelArgs):
    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> "ModelArgs":
        text = params.get("text_config") or params
        if text.get("scoring_func", "sigmoid") != "sigmoid":
            raise ValueError(f"Unsupported scoring_func: {text['scoring_func']!r}")
        names = (
            ("n_qk_heads", "linear_num_key_heads"),
            ("n_v_heads", "linear_num_value_heads"),
            ("qk_head_dim", "linear_key_head_dim"),
            ("v_head_dim", "linear_value_head_dim"),
            ("conv_kernel_size", "linear_conv_kernel_dim"),
            ("num_householder", "linear_num_householder"),
        )
        sparse = (
            ("topk", "index_topk"),
            ("n_heads", "index_n_heads"),
            ("head_dim", "index_head_dim"),
            ("norm_eps", "indexer_norm_eps"),
        )
        experts = (
            ("num_experts", "n_routed_experts"),
            ("num_experts_per_tok", "num_experts_per_tok"),
            ("expert_hidden_dim", "moe_intermediate_size"),
            ("expert_latent_dim", "moe_latent_size"),
            ("routed_scale", "routed_scaling_factor"),
            ("router_bias_space", "router_bias_space"),
        )

        def pick(pairs):
            return {ours: text[theirs] for ours, theirs in pairs if theirs in text}

        own = {
            key: text[key]
            for key in (
                "vocab_size",
                "hidden_size",
                "intermediate_size",
                "num_hidden_layers",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "rms_norm_eps",
                "max_position_embeddings",
                "tie_word_embeddings",
                "hybrid_layer_pattern",
                "unemb_logits_in_fp32",
            )
            if key in text
        }
        return cls(
            **own,
            model_type="mistral_large5",
            squared_relu_tanh_clamp_scale=text.get("activation_tanh_clamp_scale", 16.0),
            gdp=pick(names)
            | {"decay": {"lower_bound": text.get("linear_decay_lower_bound")}},
            dsa=pick(sparse),
            moe=pick(experts)
            | {
                "renorm_strategy": "NORMALIZED_SIGMOID"
                if text.get("norm_topk_prob", True)
                else "NONE"
            },
            residual={
                "wide_residual": {
                    "num_residuals": text.get("num_residual_streams", 3),
                    "retention": {
                        "max_forget": text.get("wide_residual_max_forget", 0.1)
                    },
                }
            },
        )


class LinearAttention(nemochonk.GDPAttention):
    def __init__(self, args: ModelArgs):
        super().__init__(args)
        for name in ("q_proj", "k_proj", "v_proj", "o_gate", "decay_proj", "beta_proj"):
            delattr(self, name)
        self.wqkv_gate = nn.Linear(
            args.hidden_size, self.conv_dim + self.v_inner, bias=False
        )
        self.w_decay_beta = nn.Linear(
            args.hidden_size, self.num_heads * (1 + self.num_householder), bias=False
        )

    def _project(self, x: mx.array):
        qkv, gate = mx.split(self.wqkv_gate(x), [self.conv_dim], axis=-1)
        decay, beta = mx.split(self.w_decay_beta(x), [self.num_heads], axis=-1)
        return qkv, gate, decay, beta

    def _per_update(self, x: mx.array, dims: int) -> mx.array:
        shape = (*x.shape[:2], self.num_heads, self.num_householder, dims)
        return x.reshape(shape).swapaxes(2, 3)


class SparseAttention(nemochonk.DSAAttention):
    def __init__(self, args: ModelArgs):
        super().__init__(args)
        for name in ("q_proj", "k_proj", "v_proj"):
            delattr(self, name)
        heads = self.num_heads + 2 * self.num_kv_heads
        self.qkv_proj = nn.Linear(args.hidden_size, heads * self.head_dim, bias=False)

    def _project(self, x: mx.array):
        q = self.num_heads * self.head_dim
        k = self.num_kv_heads * self.head_dim
        return mx.split(self.qkv_proj(x), [q, q + k], axis=-1)


class DecoderLayer(nemochonk.NemoChonkDecoderLayer):
    linear_attention = LinearAttention
    sparse_attention = SparseAttention

    def __init__(self, args: ModelArgs, block_spec: str):
        super().__init__(args, block_spec)
        if self.is_linear:
            self.self_attn = self.linear_attn
            del self.linear_attn


class TextModel(nemochonk.NemoChonkModel):
    layer_class = DecoderLayer


class LanguageModel(nemochonk.Model):
    text_model_class = TextModel


_RESIDUALS = {
    "attention_wide_residual": "attn_conn",
    "ffn_wide_residual": "ffn_conn",
}


class Model(nn.Module):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.language_model = LanguageModel(args)

    def __call__(self, inputs: mx.array, cache: Any | None = None) -> mx.array:
        return self.language_model(inputs, cache=cache)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        out = {}
        for name, value in weights.items():
            if not name.startswith("language_model.") or ".mtp." in name:
                continue
            if name.endswith("_logit"):
                name, value = self._residual(name, value)
            name = name.replace(".mlp.shortcut_norm.", ".shortcut_pre_norm.")
            name = name.replace(".self_attn.o_norm.weight", ".self_attn.o_norm")
            out[name] = value
        return out

    def _residual(self, name: str, logit: mx.array):
        """Turn a stored residual logit into the weight the layer applies."""
        logit = logit.astype(mx.float32)
        path, kind = name.rsplit(".", 1)
        parent, module = path.rsplit(".", 1)
        if module == "wide_residual_readout":
            return f"{parent}.head_read_weight", mx.sigmoid(logit)
        if module == "shortcut_wide_residual":
            parent = parent.removesuffix(".mlp")
            return f"{parent}.shortcut_read_weight", mx.sigmoid(logit)
        path = f"{parent}.{_RESIDUALS[module]}"
        if kind == "read_logit":
            return f"{path}.read_weight", mx.sigmoid(logit)
        if kind == "write_logit":
            return f"{path}.write_weight", 2.0 * mx.sigmoid(logit)
        return f"{path}.retain_weight", 1.0 - self.args.max_forget * mx.sigmoid(-logit)

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()
