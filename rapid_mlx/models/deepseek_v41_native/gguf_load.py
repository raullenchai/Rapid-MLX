"""Strict DeepSeek V4.1 text loader for the UD-IQ2_XXS GGUF pilot."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import accumulate
from typing import Any

import numpy as np

from .config import ModelArgs
from .gguf import release_pages
from .gguf_quants import (
    DENSE_DECODERS,
    dequantize_q5_k,
    pack_affine_q5_k,
    pack_affine_q8_0,
)
from .iq_codebook import _ROUTE_FORMATS, iq_route_qmv, iq_tables_match

_TOP = {
    "token_embd.weight": "embed.weight",
    "output_norm.weight": "norm.weight",
    "output.weight": "head.weight",
}
_EXPERT_PROJECTIONS = {
    "ffn_gate_exps.weight": "gate_proj",
    "ffn_up_exps.weight": "up_proj",
    "ffn_down_exps.weight": "down_proj",
}
_LAYER = {
    "attn_norm.weight": "attn_norm.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "attn_q_a.weight": "attn.wq_a.weight",
    "attn_q_a_norm.weight": "attn.q_norm.weight",
    "attn_q_b.weight": "attn.wq_b.weight",
    "attn_kv.weight": "attn.wkv.weight",
    "attn_kv_a_norm.weight": "attn.kv_norm.weight",
    "attn_output_a.weight": "attn.wo_a.weight",
    "attn_output_b.weight": "attn.wo_b.weight",
    "attn_sinks.weight": "attn.attn_sink",
    "attn_compressor_gate.weight": "attn.compressor.wgate.weight",
    "attn_compressor_kv.weight": "attn.compressor.wkv.weight",
    "attn_compressor_norm.weight": "attn.compressor.norm.weight",
    "indexer.attn_k.weight": "attn.indexer.wk.weight",
    "indexer.k_norm.weight": "attn.indexer.k_norm.weight",
    "indexer.attn_q_b.weight": "attn.indexer.wq_b.weight",
    "indexer.proj.weight": "attn.indexer.weights_proj.weight",
    "ffn_gate_inp.weight": "ffn.gate.weight",
    "exp_probs_b.bias": "ffn.gate.bias",
    "exp_probs_b_vl.bias": "ffn.gate.bias_vl",
    "ffn_gate_shexp.weight": "ffn.shared_experts.w1.weight",
    "ffn_down_shexp.weight": "ffn.shared_experts.w2.weight",
    "ffn_up_shexp.weight": "ffn.shared_experts.w3.weight",
    "engram_kv.weight": "engram.wkv.weight",
    # The converter folds the two RMSNorm weights into one elementwise product.
    "engram_gate.weight": "engram.q_weight",
    **{src: f"ffn.experts.{proj}.weight" for src, proj in _EXPERT_PROJECTIONS.items()},
    **{
        f"hc_{branch}_{part}.weight": f"hc_{branch}_{part}"
        for branch in ("attn", "ffn")
        for part in ("fn", "base", "scale")
    },
}
_ENGRAM = "per_layer_token_embd.weight"
_DENSE_AFFINE = {"Q8_0": (8, pack_affine_q8_0), "Q5_K": (5, pack_affine_q5_k)}
_AFFINE_GROUP_SIZE = 32
_META_ARGS = {
    "embedding_length": "dim",
    "block_count": "n_layers",
    "context_length": "max_seq_len",
    "attention.head_count": "n_heads",
    "attention.key_length": "head_dim",
    "attention.q_lora_rank": "q_lora_rank",
    "attention.output_lora_rank": "o_lora_rank",
    "attention.output_group_count": "o_groups",
    "attention.sliding_window": "window_size",
    "attention.layer_norm_rms_epsilon": "norm_eps",
    "expert_count": "n_routed_experts",
    "expert_used_count": "n_activated_experts",
    "expert_feed_forward_length": "moe_inter_dim",
    "expert_shared_count": "n_shared_experts",
    "expert_weights_scale": "route_scale",
    "expert_weights_norm": "norm_topk_prob",
    "attention.compress_ratios": "compress_ratios",
    "attention.compress_rope_freq_base": "compress_rope_theta",
    "attention.kv_source_layers": "kv_source_layers",
    "attention.indexer.source_layers": "index_source_layers",
    "attention.indexer.head_count": "index_n_heads",
    "attention.indexer.key_length": "index_head_dim",
    "attention.indexer.top_k": "index_topk",
    "attention.indexer.candidate_source_layer": "candidate_source_layer",
    "attention.indexer.candidate_top_k_blocks": "candidate_topk_blocks",
    "attention.indexer.candidate_block_size": "candidate_block_size",
    "rope.dimension_count": "rope_head_dim",
    "rope.freq_base": "rope_theta",
    "rope.scaling.factor": "rope_factor",
    "rope.scaling.original_context_length": "original_seq_len",
    "rope.scaling.yarn_beta_fast": "beta_fast",
    "rope.scaling.yarn_beta_slow": "beta_slow",
    "hyper_connection.count": "hc_mult",
    "hyper_connection.sinkhorn_iterations": "hc_sinkhorn_iters",
    "hyper_connection.epsilon": "hc_eps",
    "ple.layers": "engram_layer_ids",
    "ple.ngram_size": "engram_max_ngram_size",
    "ple.heads_per_ngram": "engram_n_heads",
    "embedding_length_per_layer_input": "engram_head_dim",
    "engram.vocab_size": "engram_vocab_size",
    "engram.pad_token_id": "engram_pad_id",
    "engram.compressed_vocab_size": "engram_compressed_vocab_size",
}


def _setting_fits(value, default):
    """Whether a GGUF value has the kind of the ``ModelArgs`` field it sets."""
    if isinstance(default, tuple):
        return isinstance(value, list) and all(type(item) is int for item in value)
    if isinstance(default, bool):
        return type(value) is bool
    # GGUF writers store some whole-number settings as floats (32.0).
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and (isinstance(default, float) or float(value).is_integer())
    )


def model_args(metadata, *, draft_config=None):
    if metadata.get("general.architecture") != "deepseek41":
        raise ValueError("expected GGUF architecture deepseek41")
    meta = {
        key.removeprefix("deepseek41."): v
        for key, v in metadata.items()
        if key.startswith("deepseek41.")
    }
    # A missing setting must not fall back to a default: most of them change the
    # output without changing any tensor shape, so nothing later would notice.
    required = {*_META_ARGS, "expert_gating_func", "hash_layer_count"}
    missing = ["deepseek41." + key for key in required if meta.get(key) is None]
    if not metadata.get("tokenizer.ggml.tokens"):
        missing.append("tokenizer.ggml.tokens")
    if missing:
        raise ValueError(f"GGUF is missing {', '.join(sorted(missing))}")
    if meta["expert_gating_func"] != 4 or meta["hash_layer_count"] != 0:
        raise ValueError("expected sqrtsoftplus routing without hash layers")
    args = {}
    for key, name in _META_ARGS.items():
        value = meta[key]
        if not _setting_fits(value, getattr(ModelArgs, name)):
            raise ValueError(f"invalid GGUF value for deepseek41.{key}: {value!r}")
        args[name] = tuple(value) if isinstance(value, list) else value
    if not 1 <= args["n_activated_experts"] <= args["n_routed_experts"]:
        raise ValueError(
            f"GGUF uses {args['n_activated_experts']} experts per token but has "
            f"{args['n_routed_experts']}"
        )
    # These are the text release's per-layer table sizes and SwiGLU limit.
    model = ModelArgs(
        vocab_size=len(metadata["tokenizer.ggml.tokens"]),
        engram_num_embeddings=(384006168, 384016682),
        swiglu_limit=10.0,
        **args,
    )
    if draft_config is None:
        return model
    layers = tuple(draft_config["dspark_target_layer_ids"])
    if (
        draft_config["hidden_size"] != model.dim
        or draft_config.get("vocab_size") != model.vocab_size
        or len(layers) != 3
        or any(
            type(layer) is not int or not 0 <= layer < model.n_layers
            for layer in layers
        )
        or len(set(layers)) != len(layers)
    ):
        raise ValueError("DSpark hidden-state or vocabulary layout differs from GGUF")
    return replace(model, dspark_target_layer_ids=layers)


def _parameter_name(name):
    if name in _TOP:
        return _TOP[name]
    parts = name.split(".", 2)
    if len(parts) == 3 and parts[0] == "blk" and parts[1].isdecimal():
        layer_key = _LAYER.get(parts[2])
        if layer_key is not None:
            return f"layers.{parts[1]}.{layer_key}"
    return None


def _plan(tensors, parameter_shapes, routed_dims, engram_dims):
    """Check the whole checkpoint before reading any payload bytes."""
    mapped, unmapped, invalid = {}, [], []
    for name, tensor in tensors.items():
        if name == _ENGRAM and engram_dims is not None:
            if tensor.type != "Q5_K" or tensor.dims != engram_dims:
                invalid.append(
                    f"{name}: expected Q5_K {engram_dims}, got {tensor.type} {tensor.dims}"
                )
            continue
        target = _parameter_name(name)
        if target not in parameter_shapes or target in mapped:
            unmapped.append(name)
            continue
        mapped[target] = name
        if target in routed_dims:
            expected = routed_dims[target]
            types = _ROUTE_FORMATS
        else:
            shape = parameter_shapes[target]
            if target.endswith(".attn.wo_a.weight"):
                shape = (shape[0] * shape[1], shape[2])
            expected = shape[::-1]
            types = DENSE_DECODERS
        if tensor.dims != expected or tensor.type not in types:
            invalid.append(
                f"{name} -> {target}: expected {expected} in {', '.join(types)}, got {tensor.dims} {tensor.type}"
            )

    # GGUF stores the two Engram norm weights as their product. Populate the
    # other factor explicitly with ones so the native multiply stays intact.
    identities = {
        target.removesuffix("q_weight") + "k_weight"
        for target in mapped
        if target.endswith(".engram.q_weight")
    }
    missing = parameter_shapes.keys() - mapped.keys() - identities
    if engram_dims is not None and _ENGRAM not in tensors:
        missing.add("Engram mmap embedding (" + _ENGRAM + ")")
    if unmapped or missing or invalid:
        raise ValueError(
            f"GGUF mapping failed\nUnmapped GGUF tensors: {sorted(unmapped)}\n"
            f"Unfilled model parameters: {sorted(missing)}\n"
            f"Invalid tensors: {invalid}"
        )
    return mapped, identities


def _packed_matrix(raw, row_bytes):
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, row_bytes)


def _engram_rows(tensor, indices):
    # The array is a virtual view. Only the selected packed rows are copied
    # from the SSD, in sorted order and once per unique row.
    unique, inverse = np.unique(indices.reshape(-1), return_inverse=True)
    if unique.size and (unique[0] < 0 or unique[-1] >= tensor.dims[1]):
        raise IndexError("Engram row outside GGUF table")
    with tensor.view() as raw:
        packed = _packed_matrix(raw, tensor.row_bytes)[unique]
    dense = dequantize_q5_k(packed)
    return dense[inverse].reshape(*indices.shape, tensor.dims[0])


def _dense_weight_dtype(mx, target, kind, values):
    if kind != "F32":
        return mx.bfloat16
    # The 1214 converter stores the router in an F32 container. Restore the
    # original BF16 layout when the conversion is lossless so Gate.scores can
    # use the exact small-row GEMV. Other F32 parameters keep their precision.
    if target.endswith(".ffn.gate.weight") and not np.any(
        values.view(np.uint32) & 0xFFFF
    ):
        return mx.bfloat16
    return mx.float32


def load_gguf(metadata, tensors, iq_tables, progress=None, *, draft_config=None):
    """Load text weights. The caller keeps the GGUF open for Engram lookups."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.models.mla import QuantizedMultiLinear

    from .attention import GroupedOutputLinear
    from .engram import EngramHasher
    from .model import Model
    from .moe import ClampedSwiGLU

    class GGUFLinear(nn.QuantizedLinear):
        def __call__(self, x):
            # FP32 affine coefficients, with the output dtype of the BF16 projection.
            return super().__call__(x).astype(mx.result_type(x.dtype, mx.bfloat16))

    class GGUFEmbedding(nn.QuantizedEmbedding):
        def __call__(self, indices):
            # Keep the residual stream BF16, rounding only the selected rows.
            return super().__call__(indices).astype(mx.bfloat16)

    class DiskEngram(nn.Module):
        def __call__(self, indices):
            return mx.array(
                _engram_rows(engram_tensor, np.asarray(indices, dtype=np.int64))
            )

    class PackedProjection(nn.Module):
        def __init__(self, kind, shape):
            super().__init__()
            self.kind = kind
            self.weight = mx.zeros(shape, dtype=mx.uint8)
            self.freeze()  # Packed bytes, not a trainable matrix.

        def __call__(self, x, indices):
            grid, signs = iq_tables.get(self.kind, (None, None))
            return iq_route_qmv(self.kind, self.weight, x, indices, grid, signs)

    class PackedExperts(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.activation = ClampedSwiGLU(args.swiglu_limit)
            for source, projection in _EXPERT_PROJECTIONS.items():
                tensor = tensors.get(f"blk.{layer}.{source}")
                kind = tensor.type if tensor is not None else ""
                is_down = projection == "down_proj"
                width, rows = (
                    (args.moe_inter_dim, args.dim)
                    if is_down
                    else (args.dim, args.moe_inter_dim)
                )
                routed_dims[f"layers.{layer}.ffn.experts.{projection}.weight"] = (
                    width,
                    rows,
                    args.n_routed_experts,
                )
                block_bytes = _ROUTE_FORMATS.get(kind, (0, None, None))[0]
                setattr(
                    self,
                    projection,
                    PackedProjection(
                        kind, (args.n_routed_experts, rows, width // 256 * block_bytes)
                    ),
                )

        def __call__(self, x, indices):
            x = x.astype(mx.float32)
            gate = self.gate_proj(x, indices)
            up = self.up_proj(x, indices)
            hidden = self.activation(up, gate)
            # Each token/slot has its own activation going into down_proj.
            y = self.down_proj(
                hidden.reshape(-1, hidden.shape[-1]), indices.reshape(-1, 1)
            )
            return y.reshape(*indices.shape, y.shape[-1])

    args = model_args(metadata, draft_config=draft_config)
    routed_dims = {}
    engram_tensor = tensors.get(_ENGRAM)
    model = Model(
        args,
        routed_experts={i: PackedExperts(i) for i in range(args.n_layers)},
        engram_embeddings={i: DiskEngram() for i in args.engram_layer_ids},
    )
    params = dict(tree_flatten(model.parameters()))
    mapped, identities = _plan(
        tensors,
        {name: array.shape for name, array in params.items()},
        routed_dims,
        (args.engram_head_dim, sum(args.engram_num_embeddings))
        if args.engram_layer_ids
        else None,
    )

    if args.engram_layer_ids:
        stored_map = metadata.get("deepseek41.engram.token_map")
        if stored_map is None:
            raise ValueError("GGUF is missing deepseek41.engram.token_map")
        token_map = np.asarray(stored_map, dtype=np.int64)
        if token_map.shape != (args.vocab_size,) or np.any(token_map < 0):
            raise ValueError("invalid GGUF Engram text token map")
        hasher = EngramHasher(args, token_map)
        bases = list(accumulate((0, *args.engram_num_embeddings[:-1])))
        hasher.offsets += np.asarray(bases)[
            :, None
        ]  # Layer-local to concatenated table.
        for key, expected in {
            "layer_multipliers": hasher.multipliers,
            "head_vocab_sizes": hasher.primes,
            "head_offsets": hasher.offsets,
        }.items():
            stored = metadata.get("deepseek41.ple." + key)
            if stored is None:
                raise ValueError(f"GGUF is missing deepseek41.ple.{key}")
            if not np.array_equal(stored, expected.reshape(-1)):
                raise ValueError(
                    f"GGUF Engram {key} differs from the native hash layout"
                )
        model.engram_hasher = hasher  # type: ignore[assignment]

    # Check the tables now: a bad one would otherwise surface at the first
    # forward, after the whole expert bank has been read.
    table_kinds = {
        tensors[source].type
        for target, source in mapped.items()
        if target in routed_dims and tensors[source].type != "Q2_K"
    }
    missing_tables = table_kinds - iq_tables.keys()
    if missing_tables:
        raise ValueError(f"missing IQ tables: {sorted(missing_tables)}")
    invalid_tables = [
        kind for kind in table_kinds if not iq_tables_match(kind, *iq_tables[kind])
    ]
    if invalid_tables:
        raise ValueError(f"invalid IQ tables: {sorted(invalid_tables)}")

    affine_classes: dict[Any, Any] = {
        nn.Linear: GGUFLinear,
        nn.Embedding: GGUFEmbedding,
        GroupedOutputLinear: QuantizedMultiLinear,
    }
    leaves = dict(tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module))
    replacements = {}
    weights = []
    for done, (target, source) in enumerate(mapped.items(), start=1):
        tensor = tensors[source]
        shape = params[target].shape
        path = target.removesuffix(".weight")
        leaf = leaves.get(path)
        affine_class = (
            affine_classes.get(type(leaf))
            if tensor.type in _DENSE_AFFINE and target == path + ".weight"
            else None
        )
        with tensor.view() as raw:
            if target in routed_dims:
                weight = mx.array(_packed_matrix(raw, tensor.row_bytes).reshape(shape))
            elif affine_class is not None:
                bits, pack = _DENSE_AFFINE[tensor.type]
                words, scales, biases = pack(_packed_matrix(raw, tensor.row_bytes))
                # Initialize the MLX module with stored parameters directly,
                # skipping the constructors' random weight and quantization.
                module = affine_class.__new__(affine_class)
                nn.Module.__init__(module)
                module.group_size, module.bits, module.mode = (
                    _AFFINE_GROUP_SIZE,
                    bits,
                    "affine",
                )
                module.weight = mx.array(words.reshape(*shape[:-1], -1))
                module.scales = mx.array(scales.reshape(*shape[:-1], -1))
                module.biases = mx.array(biases.reshape(*shape[:-1], -1))
                if isinstance(leaf, nn.Embedding):
                    module.num_embeddings, module.dims = shape
                module.freeze()
                del words, scales, biases
            else:
                assert math.prod(shape) == math.prod(tensor.dims)
                dense = DENSE_DECODERS[tensor.type](
                    _packed_matrix(raw, tensor.row_bytes)
                ).reshape(shape)
                weight = mx.array(
                    dense, dtype=_dense_weight_dtype(mx, target, tensor.type, dense)
                )
                del dense  # F32 decoder returns a view into the shard mmap.
        if affine_class is not None:
            mx.eval(module.weight, module.scales, module.biases)
            replacements[path] = module
            weights.extend(
                (f"{path}.{name}", getattr(module, name))
                for name in ("weight", "scales", "biases")
            )
        else:
            mx.eval(weight)
            weights.append((target, weight))
        release_pages(tensor)
        if progress is not None:
            progress(done, len(mapped))
    weights.extend((name, mx.ones_like(params[name])) for name in identities)
    model.update_modules(tree_unflatten(replacements))
    model.load_weights(weights, strict=True)
    model.eval()
    return model
