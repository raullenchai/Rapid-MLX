# SPDX-License-Identifier: Apache-2.0
"""Native-MTP attachment for the vendored Qwen4 decoder.

The checkpoint stores its one-layer predictor under ``mtp.*`` while the
ordinary target loader intentionally ignores that subtree.  This module builds
the matching MLX layer, validates every packed tensor, and attaches the generic
MTP generation protocol only after a complete load succeeds.
"""

from __future__ import annotations

import inspect
import json
import logging
from pathlib import Path
from typing import Any

from rapid_mlx._env import env_falsey
from rapid_mlx.qwen4_fastpath_stats import record, trace_forward

logger = logging.getLogger(__name__)


_TEXT_MODEL_TYPES = frozenset({"qwen4_exp_text", "qwen4_moe_text"})


def _resolve_inner(model: Any) -> Any | None:
    inner = getattr(model, "language_model", None)
    if inner is not None and getattr(inner, "model_type", None) in _TEXT_MODEL_TYPES:
        return inner
    if getattr(model, "model_type", None) in _TEXT_MODEL_TYPES:
        return model
    return None


def _mtp_weight_files(source: str | Path) -> list[Path]:
    path = Path(source).expanduser()
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"MTP checkpoint path does not exist: {path}")
    index_path = path / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open(encoding="utf-8") as handle:
            index = json.load(handle)
        weight_map = index.get("weight_map", {})
        names = sorted(
            {filename for key, filename in weight_map.items() if key.startswith("mtp.")}
        )
        if names:
            return [path / name for name in names]
    single = path / "model.safetensors"
    if single.exists():
        return [single]
    raise FileNotFoundError(f"No safetensors containing mtp.* found under {path}")


def _sanitize_mtp_weights(raw: dict[str, Any]) -> dict[str, Any]:
    """Map checkpoint expert packing into the vendored MLX module tree."""

    sanitized: dict[str, Any] = {}
    for original_key, value in raw.items():
        if not original_key.startswith("mtp."):
            continue
        key = original_key.removeprefix("mtp.")
        if ".mlp.experts.gate_up_proj" in key:
            midpoint = value.shape[-2] // 2
            prefix, suffix = key.split("experts.gate_up_proj", 1)
            leaf = {"": "weight", ".scales": "scales", ".biases": "biases"}.get(suffix)
            if leaf is None:
                sanitized[key] = value
                continue
            base = f"{prefix}switch_mlp"
            sanitized[f"{base}.gate_proj.{leaf}"] = value[..., :midpoint, :]
            sanitized[f"{base}.up_proj.{leaf}"] = value[..., midpoint:, :]
            continue
        if ".mlp.experts.down_proj" in key:
            prefix, suffix = key.split("experts.down_proj", 1)
            leaf = {"": "weight", ".scales": "scales", ".biases": "biases"}.get(suffix)
            if leaf is not None:
                key = f"{prefix}switch_mlp.down_proj.{leaf}"
        sanitized[key] = value
    return sanitized


def _sidecar_quantization(path: str, module: Any, weights: dict[str, Any]) -> Any:
    """Quantize a head module exactly as the sidecar checkpoint stores it.

    The head layout is read back from the packed tensors: a module is quantized
    only when the sidecar carries ``<path>.scales``; its group size and bit width
    follow from the scales and packed-weight shapes. Anything inconsistent stays
    unquantized so the tensor-contract check below refuses the attachment.
    """

    scales = weights.get(f"{path}.scales")
    weight = weights.get(f"{path}.weight")
    if scales is None or weight is None:
        return False
    in_dim = int(module.weight.shape[-1])
    group_size, group_rem = divmod(in_dim, int(scales.shape[-1]))
    bits, bits_rem = divmod(int(weight.shape[-1]) * 32, in_dim)
    if group_rem or bits_rem:
        return False
    return {"group_size": group_size, "bits": bits}


def _build_mtp(inner: Any, sidecar_weights: dict[str, Any] | None = None):
    import mlx.nn as nn

    from rapid_mlx.models.qwen4_exp import (
        DecoderLayer,
        GatedResidual,
        TextModelArgs,
        ZeroCenteredRMSNorm,
    )

    args = inner.args
    params = dict(vars(args))
    params.update(
        num_hidden_layers=1,
        layer_types=["full_attention"],
        ple_layer_ids=[],
    )
    mtp_args = TextModelArgs.from_dict(params)

    class Qwen4ExpMTP(nn.Module):
        def __init__(self):
            super().__init__()
            hidden = mtp_args.hidden_size
            self.hc_count = mtp_args.hc_count
            self.hidden_size = hidden
            self.pre_fc_norm_embedding = ZeroCenteredRMSNorm(
                hidden, eps=mtp_args.rms_norm_eps
            )
            self.pre_fc_norm_hidden = ZeroCenteredRMSNorm(
                hidden * mtp_args.hc_count,
                group_size=hidden,
                eps=mtp_args.rms_norm_eps,
            )
            self.fc_embedding = nn.Linear(hidden, hidden, bias=False)
            self.fc_hidden = nn.Linear(hidden, hidden, bias=False)
            self.layers = [DecoderLayer(mtp_args, 0)]
            self.hyper_connection_mixer = GatedResidual(mtp_args, use_combine=False)

        @trace_forward("draft")
        def __call__(self, hidden_states, token_embeddings, cache):
            embedding = self.fc_embedding(self.pre_fc_norm_embedding(token_embeddings))
            shape = hidden_states.shape
            branches = self.pre_fc_norm_hidden(hidden_states).reshape(
                *shape[:-1], self.hc_count, self.hidden_size
            )
            branches = self.fc_hidden(branches)
            multi_hidden = (branches + embedding[..., None, :]).flatten(-2)
            fused_enabled = getattr(
                self.hyper_connection_mixer, "_fused_hc_enabled", None
            )
            defer_write = (
                not self.training and callable(fused_enabled) and bool(fused_enabled())
            )
            multi_hidden = self.layers[0](
                multi_hidden,
                defer_write=defer_write,
                input_ids=mx.zeros(token_embeddings.shape[:-1], dtype=mx.uint32),
                mask=None,
                cache=cache[0],
            )
            write = None
            if defer_write:
                multi_hidden, *write = multi_hidden
            eager = (
                not env_falsey("RAPID_MLX_QWEN4_EAGER_LAYER_DISPATCH")
                and not self.training
                and multi_hidden.shape[0] == 1
                and 1 <= multi_hidden.shape[1] <= 8
            )
            if eager:
                mx.async_eval(
                    (multi_hidden, *write) if write is not None else multi_hidden
                )
            record("eager", eager, "disabled_or_shape_or_training")
            if write is not None:
                sample_hidden, multi_hidden = self.hyper_connection_mixer(
                    multi_hidden, write=write
                )
            else:
                sample_hidden = self.hyper_connection_mixer(multi_hidden)
            return sample_hidden, multi_hidden

    import mlx.core as mx

    mtp = Qwen4ExpMTP()

    def predicate(path: str, module: Any):
        if not hasattr(module, "to_quantized"):
            return False
        if sidecar_weights is not None:
            return _sidecar_quantization(path, module, sidecar_weights)
        return inner.quant_predicate(path, module)

    nn.quantize(
        mtp,
        group_size=64,
        bits=4,
        class_predicate=predicate,
    )
    return mtp


def _install_head_fastpaths(mtp):
    # The server's base-model installers ran before this head existed. Enroll
    # only the newly loaded head, once, in the same dependency order, after
    # validation/load. Never walk/repack the target during decode.
    from rapid_mlx.moe_fusion import fuse_gate_up
    from rapid_mlx.patches.qwen35_affine4 import install_qwen35_affine4
    from rapid_mlx.qwen35_moe_router import install_qwen35_moe_router

    for install in (fuse_gate_up, install_qwen35_moe_router, install_qwen35_affine4):
        try:
            install(mtp)
        except Exception:
            logger.warning(
                "[mtp.qwen4] optional head fast path declined: %s",
                install.__name__,
                exc_info=True,
            )


def inject_qwen4_exp_mtp_support(
    model: Any,
    *,
    mtp_sidecar: str | Path | None = None,
    allow_random_init: bool = False,
) -> bool:
    """Attach native Qwen4 MTP surfaces after complete tensor validation."""

    import mlx.core as mx
    from mlx.utils import tree_flatten

    from .prompt_lookup import PromptLookupPolicy

    inner = _resolve_inner(model)
    if inner is None:
        return False
    if int(getattr(inner.args, "mtp_num_hidden_layers", 0) or 0) != 1:
        logger.warning("[mtp.qwen4] only one-layer checkpoints are supported")
        return False
    if mtp_sidecar is None and not allow_random_init:
        logger.warning("[mtp.qwen4] a local base-checkpoint path is required")
        return False

    try:
        weights: dict[str, Any] = {}
        if mtp_sidecar is not None:
            for file in _mtp_weight_files(mtp_sidecar):
                weights.update(_sanitize_mtp_weights(mx.load(str(file))))
        mtp = _build_mtp(inner, weights if mtp_sidecar is not None else None)
        if mtp_sidecar is not None:
            expected = dict(tree_flatten(mtp.parameters()))
            missing = set(expected) - set(weights)
            unexpected = set(weights) - set(expected)
            mismatched = {
                key: (tuple(weights[key].shape), tuple(expected[key].shape))
                for key in set(expected) & set(weights)
                if tuple(weights[key].shape) != tuple(expected[key].shape)
            }
            if missing or unexpected or mismatched:
                logger.error(
                    "[mtp.qwen4] tensor contract mismatch: missing=%s "
                    "unexpected=%s shape=%s",
                    sorted(missing)[:8],
                    sorted(unexpected)[:8],
                    sorted(mismatched.items())[:8],
                )
                return False
            from rapid_mlx.models.qwen4_exp import ZeroCenteredRMSNorm
            from rapid_mlx.models.qwen4_norm_convention import (
                apply_qwen4_norm_convention,
            )

            receipt = getattr(inner, "norm_convention_receipt", None) or {}
            apply_qwen4_norm_convention(
                mtp,
                weights,
                ZeroCenteredRMSNorm,
                receipt.get("source_convention"),
            )
            mtp.load_weights(list(weights.items()), strict=True)
        else:
            mx.eval(mtp.parameters())

        # MLX modules start in training mode. This head is attached after the
        # loaded target was put into eval mode, so it must inherit that state
        # explicitly or every inference-only draft fast path stays disabled.
        mtp.train(inner.training)
        _install_head_fastpaths(mtp)
        # The generic MTP GDN enrollment policy currently qualifies Qwen3.5
        # only. Qwen4's native rollback body keeps split attributes and its
        # projection installer independently byte-probes every short width.
        from rapid_mlx.gdn_in_proj_fusion import fuse_gdn_in_proj

        fuse_gdn_in_proj(inner, retain_split=True)
        original_class = type(inner)

        class _Qwen4ExpWithMTP(original_class):  # type: ignore[valid-type, misc]
            mtp_head_atomic_rollback = True
            mtp_prompt_lookup_supported = True
            mtp_prompt_lookup_policy = PromptLookupPolicy(
                enabled_by_default=True,
                min_ngram=16,
                max_ngram=64,
                max_tokens=8,
            )

            def mtp_forward(
                self,
                hidden_states,
                next_token_ids,
                mtp_cache,
                return_hidden: bool = False,
            ):
                token_embeddings = self.model.embed_tokens(next_token_ids)
                sample_hidden, multi_hidden = self.mtp(
                    hidden_states, token_embeddings, mtp_cache
                )
                if self.args.tie_word_embeddings:
                    logits = self.model.embed_tokens.as_linear(sample_hidden)
                else:
                    logits = self.lm_head(sample_hidden)
                return (logits, multi_hidden) if return_hidden else logits

            def make_mtp_cache(self):
                from mlx_lm.models.cache import CacheList, KVCache

                from rapid_mlx.models.qwen4_exp_cache import Qwen4MTPIndexCache

                ratio = self.mtp.layers[0].self_attn.indexer.compress_ratio
                return [CacheList(KVCache(), Qwen4MTPIndexCache(ratio))]

        inner.mtp = mtp
        # One autoregressive MTP layer can be invoked twice to form a verified
        # draft chain. The CLI keeps K=1 as the implicit default; this ceiling
        # only admits an explicit K=2 request after family-specific rollback
        # qualification.
        inner.mtp_max_speculative_tokens = 2
        model.mtp_max_speculative_tokens = 2
        inner.__class__ = _Qwen4ExpWithMTP
        if model is not inner:
            model.mtp_prompt_lookup_supported = True
            model.mtp_prompt_lookup_policy = inner.mtp_prompt_lookup_policy
        mx.eval(mtp.parameters())
        return True
    except Exception:
        logger.exception("[mtp.qwen4] native MTP attachment failed")
        return False


def validate_qwen4_exp_mtp_support(model: Any) -> bool:
    inner = _resolve_inner(model)
    if inner is None or not hasattr(inner, "mtp"):
        return False
    try:
        signature = inspect.signature(inner.__call__)
    except (TypeError, ValueError):
        return False
    return (
        callable(getattr(inner, "mtp_forward", None))
        and callable(getattr(inner, "make_mtp_cache", None))
        and "return_hidden" in signature.parameters
        and "n_confirmed" in signature.parameters
    )
