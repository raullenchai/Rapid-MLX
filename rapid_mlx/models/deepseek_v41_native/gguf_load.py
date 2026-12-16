"""Dense and mmap Engram weights for the DeepSeek V4.1 GGUF text loader."""

from __future__ import annotations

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

_TOP = {
    "token_embd.weight": "embed.weight",
    "output_norm.weight": "norm.weight",
    "output.weight": "head.weight",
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
    **{
        f"ffn_{part}_exps.weight": f"ffn.experts.{part}_proj.weight"
        for part in ("gate", "up", "down")
    },
    **{
        f"hc_{branch}_{part}.weight": f"hc_{branch}_{part}"
        for branch in ("attn", "ffn")
        for part in ("fn", "base", "scale")
    },
}
_ENGRAM = "per_layer_token_embd.weight"
_DENSE_AFFINE = {"Q8_0": (8, pack_affine_q8_0), "Q5_K": (5, pack_affine_q5_k)}


def _parameter_name(name):
    if name in _TOP:
        return _TOP[name]
    parts = name.split(".", 2)
    if len(parts) == 3 and parts[0] == "blk" and parts[1].isdecimal():
        layer_key = _LAYER.get(parts[2])
        if layer_key is not None:
            return f"layers.{parts[1]}.{layer_key}"
    return None


def _plan(tensors, parameter_shapes, engram_dims):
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
        shape = parameter_shapes[target]
        if target.endswith(".attn.wo_a.weight"):
            shape = (shape[0] * shape[1], shape[2])
        expected = shape[::-1]
        types = ("F32", "BF16") if ".ffn.experts." in target else DENSE_DECODERS
        if tensor.dims != expected or tensor.type not in types:
            invalid.append(
                f"{name} -> {target}: expected {expected} in {', '.join(types)}, got {tensor.dims} {tensor.type}"
            )

    # Populate the second factor of each folded Engram norm with ones.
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
    # Copy selected mmap rows in sorted order, once per unique row.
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
    # Losslessly restore BF16 router weights for the small-row GEMV.
    if target.endswith(".ffn.gate.weight") and not np.any(
        values.view(np.uint32) & 0xFFFF
    ):
        return mx.bfloat16
    return mx.float32


def load_dense_gguf(args: ModelArgs, metadata, tensors, progress=None):
    """Load dense text weights. Keep the GGUF open for Engram lookups.

    Routed experts are accepted only as F32/BF16 here. Packed codebook experts
    are installed by the expert loader that builds on this function.
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.models.mla import QuantizedMultiLinear

    from .attention import GroupedOutputLinear
    from .engram import EngramHasher
    from .model import Model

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

    engram_tensor = tensors.get(_ENGRAM)
    embeddings = {i: DiskEngram() for i in args.engram_layer_ids}
    model = Model(args, engram_embeddings=embeddings)
    params = dict(tree_flatten(model.parameters()))
    mapped, identities = _plan(
        tensors,
        {name: array.shape for name, array in params.items()},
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
        # Shift layer-local hash indices into the concatenated table.
        bases = list(accumulate((0, *args.engram_num_embeddings[:-1])))
        hasher.offsets += np.asarray(bases)[:, None]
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

    affine_classes: dict[Any, Any] = {
        nn.Linear: GGUFLinear,
        nn.Embedding: GGUFEmbedding,
        GroupedOutputLinear: QuantizedMultiLinear,
    }
    leaves = dict(tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module))
    replacements, weights = {}, []
    for done, (target, source) in enumerate(mapped.items(), start=1):
        tensor = tensors[source]
        shape = params[target].shape
        path = target.removesuffix(".weight")
        leaf = leaves.get(path)
        affine_class = (
            affine_classes.get(type(leaf)) if tensor.type in _DENSE_AFFINE else None
        )
        with tensor.view() as raw:
            if affine_class is not None:
                bits, pack = _DENSE_AFFINE[tensor.type]
                words, scales, biases = pack(_packed_matrix(raw, tensor.row_bytes))
                # Initialize directly from stored parameters without quantizing.
                module = affine_class.__new__(affine_class)
                nn.Module.__init__(module)
                module.group_size, module.bits, module.mode = 32, bits, "affine"
                for name, array in zip(
                    ("weight", "scales", "biases"), (words, scales, biases)
                ):
                    value = mx.array(array.reshape(*shape[:-1], -1))
                    setattr(module, name, value)
                    weights.append((f"{path}.{name}", value))
                if isinstance(leaf, nn.Embedding):
                    module.num_embeddings, module.dims = shape
                module.freeze()
                del words, scales, biases
            else:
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
