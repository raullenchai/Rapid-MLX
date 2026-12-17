"""Map the DeepSeek V4.1 Flash 1214 dflash GGUF to DSpark checkpoint arrays."""

import mmap
from contextlib import contextmanager
from math import isclose

import numpy as np

from .gguf import _read_shard, release_pages
from .gguf_quants import pack_affine_q8_0, pack_mxfp4

# Metadata key, release value, DSpark config key (where consumed).
_CONFIG = {
    "block_count": (3, None),
    "block_size": (5, "dspark_block_size"),
    "target_layers": ([37, 38, 39], "dspark_target_layer_ids"),
    "embedding_length": (5120, "hidden_size"),
    "feed_forward_length": (2304, None),
    "expert_feed_forward_length": (2304, None),
    "expert_count": (128, "dspark_n_routed_experts"),
    "expert_used_count": (3, "dspark_num_experts_per_tok"),
    "expert_shared_count": (1, None),
    "expert_weights_scale": (1.5, "routed_scaling_factor"),
    "expert_weights_norm": (True, "norm_topk_prob"),
    "expert_gating_func": (4, None),
    "attention.head_count": (64, "num_attention_heads"),
    "attention.head_count_kv": (1, None),
    "attention.key_length": (512, "head_dim"),
    "attention.value_length": (512, None),
    "attention.q_lora_rank": (1280, None),
    "attention.output_lora_rank": (1024, None),
    "attention.output_group_count": (8, "o_groups"),
    "attention.compress_ratios": ([0, 0, 0], None),
    "attention.sliding_window": (128, "sliding_window"),
    "attention.layer_norm_rms_epsilon": (1e-20, "rms_norm_eps"),
    "rope.dimension_count": (64, "qk_rope_head_dim"),
    "rope.freq_base": (10000.0, "rope_theta"),
    "hyper_connection.count": (4, "hc_mult"),
    "hyper_connection.sinkhorn_iterations": (20, "hc_sinkhorn_iters"),
    "hyper_connection.epsilon": (1e-6, "hc_eps"),
    "hyper_connection.single_pass": (True, None),
    "swiglu_clamp_exp": ([10.0] * 3, None),
    "swiglu_clamp_shexp": ([10.0] * 3, None),
    "sample_from_anchor": (True, None),
    "has_confidence_head": (True, None),
}
# Source, destination, GGML shape, storage type. Packed destinations gain
# weight/scales (and biases for affine); {expert} indexes the GGML outer axis.
_STAGE = (
    ("attn_sinks.weight", "attn.attn_sink", (64,), "F32"),
    ("attn_kv_a_norm.weight", "attn.kv_norm.weight", (512,), "F32"),
    ("attn_q_a_norm.weight", "attn.q_norm.weight", (1280,), "F32"),
    ("attn_kv.weight", "attn.wkv", (5120, 512), "Q8_0"),
    ("attn_output_a.weight", "attn.wo_a", (4096, 8192), "Q8_0"),
    ("attn_output_b.weight", "attn.wo_b", (8192, 5120), "Q8_0"),
    ("attn_q_a.weight", "attn.wq_a", (5120, 1280), "Q8_0"),
    ("attn_q_b.weight", "attn.wq_b", (1280, 32768), "Q8_0"),
    ("attn_norm.weight", "attn_norm.weight", (5120,), "F32"),
    ("exp_probs_b.bias", "ffn.gate.bias", (128,), "F32"),
    ("ffn_gate_inp.weight", "ffn.gate.weight", (5120, 128), "F32"),
    ("ffn_gate_shexp.weight", "ffn.shared_experts.w1", (5120, 2304), "Q8_0"),
    ("ffn_down_shexp.weight", "ffn.shared_experts.w2", (2304, 5120), "Q8_0"),
    ("ffn_up_shexp.weight", "ffn.shared_experts.w3", (5120, 2304), "Q8_0"),
    ("ffn_gate_exps.weight", "ffn.experts.{expert}.w1", (5120, 2304, 128), "MXFP4"),
    ("ffn_down_exps.weight", "ffn.experts.{expert}.w2", (2304, 5120, 128), "MXFP4"),
    ("ffn_up_exps.weight", "ffn.experts.{expert}.w3", (5120, 2304, 128), "MXFP4"),
    ("ffn_norm.weight", "ffn_norm.weight", (5120,), "F32"),
    *(
        (f"hc_{branch}_{part}.weight", f"hc_{branch}_{part}", shape, "F32")
        for branch in ("attn", "ffn")
        for part, shape in (("base", (24,)), ("fn", (20480, 24)), ("scale", (3,)))
    ),
)
_TOP = (
    ("enc.output_norm.weight", "mtp.0.main_norm.weight", (5120,), "F32"),
    ("fc.weight", "mtp.0.main_proj", (15360, 5120), "Q8_0"),
    ("conf_proj.weight", "mtp.2.confidence_head.proj.weight", (5376, 1), "F32"),
    ("markov_w1.weight", "mtp.2.markov_head.embed.weight", (256, 129280), "BF16"),
    ("markov_w2.weight", "mtp.2.markov_head.head.weight", (256, 129280), "BF16"),
    ("output_norm.weight", "mtp.2.norm.weight", (5120,), "F32"),
)
_QUANT = {"Q8_0": ("affine", 8), "MXFP4": ("mxfp4", 4)}


def _config(metadata):
    if metadata.get("general.architecture") != "dflash":
        raise ValueError("expected GGUF architecture dflash")
    mask = metadata.get("tokenizer.ggml.mask_token_id")
    if type(mask) is not int or mask != 128799:
        raise ValueError("unsupported tokenizer.ggml.mask_token_id: expected 128799")
    config = {
        "model_type": "deepseek_v41_text",
        "dspark_noise_token_id": mask,
        "swiglu_limit": 10.0,
    }
    for key, (expected, destination) in _CONFIG.items():
        value = metadata.get(f"dflash.{key}")
        matches = type(value) is type(expected) and (
            isclose(value, expected, rel_tol=1e-6)
            if isinstance(expected, float)
            else value == expected
        )
        if not matches:
            raise ValueError(f"unsupported dflash.{key}: expected {expected!r}")
        if destination:
            config[destination] = value
    return config


def _tensor_specs():
    for stage in range(3):
        for name, destination, dims, kind in _STAGE:
            yield f"blk.{stage}.{name}", f"mtp.{stage}.{destination}", dims, kind
    yield from _TOP


@contextmanager
def open_draft_gguf(path):
    """Validate the 1214 contract and yield config plus a mapped array iterator."""
    with (
        open(path, "rb") as file,
        mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapping,
    ):
        metadata, tensors = _read_shard(mapping)
        config = _config(metadata)
        if metadata.get("split.count", 1) != 1 or metadata.get("split.no", 0) != 0:
            raise ValueError("expected a single dflash GGUF file")
        specs = list(_tensor_specs())
        expected = {name for name, *_ in specs}
        if tensors.keys() != expected:
            missing = sorted(expected - tensors.keys())
            extra = sorted(tensors.keys() - expected)
            raise ValueError(
                f"dflash tensor set mismatch (missing={missing}, extra={extra})"
            )
        for name, _, dims, kind in specs:
            tensor = tensors[name]
            if tensor.dims != dims or tensor.type != kind:
                raise ValueError(
                    f"{name}: expected {kind} {dims}, got {tensor.type} {tensor.dims}"
                )
        # The Markov head spans the vocabulary; the target loader checks it.
        config["vocab_size"] = tensors["markov_w1.weight"].dims[1]
        yield config, _mapped_arrays(tensors, specs)


def _mapped_arrays(tensors, specs):
    """Yield source, destination, kind and owned NumPy arrays one projection at a time."""
    for source, destination, dims, kind in specs:
        tensor = tensors[source]
        if kind == "MXFP4":
            _, rows, experts = dims
            for expert in range(experts):
                with tensor.view(expert * rows, rows) as view:
                    packed = np.frombuffer(view, dtype="u1").copy()
                yield (
                    source,
                    destination.format(expert=expert),
                    kind,
                    pack_mxfp4(packed.reshape(rows, tensor.row_bytes)),
                )
        else:
            with tensor.view() as view:
                dtype = {"F32": "<f4", "BF16": "<u2", "Q8_0": "u1"}[kind]
                data = np.frombuffer(view, dtype=dtype).copy()
            arrays = (
                pack_affine_q8_0(data.reshape(-1, tensor.row_bytes))
                if kind == "Q8_0"
                else (data.reshape(dims[::-1]),)
            )
            yield source, destination, kind, arrays
        release_pages(tensor)
