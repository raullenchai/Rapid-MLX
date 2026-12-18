"""Qualified single-stream DeepSeek V4.1 Flash + DSpark K4 runtime."""

from __future__ import annotations

import contextlib
import logging
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import MethodType, SimpleNamespace
from typing import Any

import mlx.core as mx
from fastapi import HTTPException
from transformers import PreTrainedTokenizerFast

from rapid_mlx import _mlx_compat as _mlx_compat

_mlx_compat.install()

from mlx_lm.models.switch_layers import SwitchGLU  # noqa: E402
from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer  # noqa: E402

from . import draft_kernels
from .affine_route_qmv import affine2_route_down_qmv
from .artifacts_1214 import Flash1214Paths
from .draft_depth import DraftDepthPolicy, draft_depth
from .dspark import (
    DSpark,
    DSparkWeights,
    draft_attention,
    quantize_cache,
    rotate_positions as _rotate_positions,
)
from .http_1214 import MAX_INPUT_TOKENS as FLASH_1214_MAX_INPUT_TOKENS
from .kernels import custom_kernels_enabled
from .load import load, supports_engram_ssd_offload
from .moe import ClampedSwiGLU
from .moe_decode import _packed_width
from .prompt_prefix import PromptPrefix

MAX_INPUT_TOKENS = 8192
TARGET_EVAL_INTERVAL = 2
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenerationChunk:
    text: str
    token: int
    prompt_tokens: int
    generation_tokens: int


@dataclass(frozen=True)
class GenerationResult:
    text: str
    prompt_tokens: int
    generation_tokens: int


@dataclass
class DSparkRuntime:
    drafter: DSpark
    drafter_repo: str
    target_revision: str
    drafter_revision: str
    kind: str = "dspark"
    algorithm: str = "dspark-k4"
    prefill_chunk: int = 512
    stop_ids: frozenset[int] = frozenset()
    mappings: contextlib.ExitStack | None = None
    prompt_prefix: PromptPrefix | None = None

    def close(self) -> None:
        self.prompt_prefix = None
        if self.mappings is not None:
            self.mappings.close()

    def reset(self) -> None:
        self.drafter.position = -1
        self.drafter.windows = {stage: [] for stage in self.drafter.layers}


class ExactDirectDownSwitchGLU(SwitchGLU):
    """Stock gate/up numerics plus the qualified exact 2/3/4-bit down QMV."""

    def __call__(self, x, indices):
        if (
            not supports_target_qmv(self)
            or int(x.shape[0]) * int(indices.shape[-1]) > 36
        ):
            return super().__call__(x, indices)
        expanded = mx.expand_dims(x, (-2, -3))
        up = self.up_proj(expanded, indices).squeeze(-2)
        gate = self.gate_proj(expanded, indices).squeeze(-2)
        activated = self.activation(up, gate)
        tokens, topk, width = map(int, activated.shape)
        down = affine2_route_down_qmv(
            self.down_proj,
            activated.reshape(tokens * topk, width),
            indices.reshape(tokens * topk, 1),
        )
        return down.reshape(tokens, topk, -1)


def supports_target_qmv(experts: Any) -> bool:
    down = experts.down_proj
    return (
        custom_kernels_enabled()
        and getattr(down, "bits", None) in (2, 3, 4)
        and getattr(down, "group_size", None) == 64
        and getattr(down, "mode", "affine") == "affine"
        and getattr(down, "scales", None) is not None
        and getattr(down, "biases", None) is not None
        and down.scales.dtype in (mx.bfloat16, mx.float16)
        and down.biases.dtype == down.scales.dtype
        and down.weight.ndim == down.scales.ndim == down.biases.ndim == 3
        and down.scales.shape == down.biases.shape
        and down.weight.shape[:2] == down.scales.shape[:2]
        and down.weight.shape[2]
        == _packed_width(int(down.scales.shape[2]) * 64, down.bits)
        and down.scales.shape[1] % 8 == 0
        and not hasattr(experts, "gate_up_proj")
    )


def install_target_qmv(model: Any) -> int:
    replaced = 0
    for layer in model.layers:
        experts = layer.ffn.experts
        if not isinstance(experts, SwitchGLU):
            raise TypeError(f"unsupported expert module: {type(experts).__name__}")
        if supports_target_qmv(experts):
            experts.__class__ = ExactDirectDownSwitchGLU
            replaced += 1
    return replaced


def _install_vectorized_mtp_attention(draft: DSpark) -> None:
    def rotate_positions(x, config, inverse=False):
        return _rotate_positions(
            x,
            None,
            config["qk_rope_head_dim"],
            config["rope_theta"],
            inverse,
            position_range=(draft.position + 1, draft.position + 1 + x.shape[0]),
        )

    def vectorized_attention(self, base, x, stage):
        adapter = self.adapter
        config = self.c
        count = x.shape[0]
        query_a = adapter.norm(base + ".q_norm", adapter.w.linear(base + ".wq_a", x))
        query = adapter.w.linear(base + ".wq_b", query_a).reshape(
            count, config["num_attention_heads"], config["head_dim"]
        )
        key_value = adapter.norm(base + ".kv_norm", adapter.w.linear(base + ".wkv", x))
        query = rotate_positions(query, config)
        key_value = quantize_cache(rotate_positions(key_value, config), 8, 32)
        keys = mx.concatenate([*self.windows[stage], key_value])
        output = draft_attention(query, keys, adapter.w.read(base + ".attn_sink"))
        output = rotate_positions(output, config, inverse=True)
        output = output.astype(mx.float32).reshape(count, config["o_groups"], -1)
        shape = adapter.w.entries[base + ".wo_a.weight"]["shape"]
        rows = shape[0] // config["o_groups"]
        grouped = mx.quantized_matmul(
            output.swapaxes(0, 1),
            adapter.w.read(base + ".wo_a.weight").reshape(config["o_groups"], rows, -1),
            adapter.w.read(base + ".wo_a.scales").reshape(config["o_groups"], rows, -1),
            adapter.w.read(base + ".wo_a.biases").reshape(config["o_groups"], rows, -1),
            transpose=True,
            **adapter.w.quant_config(base + ".wo_a"),
        )
        return adapter.w.linear(
            base + ".wo_b", grouped.swapaxes(0, 1).reshape(count, -1).astype(x.dtype)
        )

    setattr(draft, "attention", MethodType(vectorized_attention, draft))


def _install_packed_mtp_moe(draft: DSpark) -> int:
    weights, expert_count = draft.w, draft.c["dspark_n_routed_experts"]
    packed: dict[str, dict[str, dict[str, Any]]] = {}
    packed_bytes = 0
    bases = sorted(
        {
            key.split(".experts.", 1)[0]
            for key in weights.entries
            if key.startswith("mtp.") and ".ffn.experts." in key
        }
    )
    for base in bases:
        projections = {}
        for projection in ("w1", "w3", "w2"):
            config = weights.quant_config(f"{base}.experts.0.{projection}")
            values: dict[str, Any] = {"biases": None, "config": config}
            suffixes = (
                ("weight", "scales", "biases")
                if config.get("mode", "affine") == "affine"
                else ("weight", "scales")
            )
            for suffix in suffixes:
                keys = [
                    f"{base}.experts.{expert}.{projection}.{suffix}"
                    for expert in range(expert_count)
                ]
                value = mx.stack([weights.read(key) for key in keys])
                mx.eval(value)
                values[suffix] = value
                packed_bytes += value.nbytes
                for key in keys:
                    weights.release_tensor(key)
            projections[projection] = values
        packed[base] = projections
        mx.clear_cache()

    def route(self, base, x):
        config = self.c
        logits = (
            x.astype(mx.float32)
            @ self.w.read(base + ".gate.weight").astype(mx.float32).T
        )
        scores = mx.sqrt(mx.logaddexp(logits, mx.zeros_like(logits)))
        topk = config["dspark_num_experts_per_tok"]
        picks = mx.argsort(scores + self.w.read(base + ".gate.bias"), axis=-1)[
            ..., -topk:
        ]
        selected = mx.take_along_axis(scores, picks, axis=-1)
        if config["norm_topk_prob"] and topk > 1:
            selected = selected / (mx.sum(selected, axis=-1, keepdims=True) + 1e-20)
        selected = selected * config["routed_scaling_factor"]
        return selected, picks

    def stock(self, base, x):
        config = self.c
        selected, picks = route(self, base, x)
        expanded = mx.expand_dims(x, (-2, -3))

        def project(name, values):
            projection = packed[base][name]
            return mx.gather_qmm(
                values,
                projection["weight"],
                projection["scales"],
                projection["biases"],
                rhs_indices=picks,
                transpose=True,
                sorted_indices=False,
                **projection["config"],
            )

        gate = project("w1", expanded).astype(mx.float32)
        up = project("w3", expanded).astype(mx.float32)
        hidden = ClampedSwiGLU(config["swiglu_limit"])(up, gate)
        routed = mx.sum(
            project("w2", hidden).squeeze(-2).astype(mx.float32) * selected[..., None],
            axis=-2,
        )
        shared = self.expert(base + ".shared_experts", x).astype(mx.float32)
        return (routed + shared).astype(x.dtype)

    def packed_moe(self, base, x):
        return draft_kernels.moe(
            self,
            base,
            x,
            packed[base],
            lambda value: route(self, base, value),
            lambda value: stock(self, base, value),
        )

    setattr(
        draft.adapter,
        "moe",
        MethodType(packed_moe, weakref.proxy(draft.adapter)),
    )
    setattr(draft.adapter, "_packed_mtp_moe", packed)
    return packed_bytes


def load_product_runtime(
    target_path: str,
    mtp_path: str,
    *,
    target_revision: str,
    mtp_revision: str,
    mtp_identity: str | None = None,
    mixed_target_precision: bool = False,
):
    model, _args = load(
        target_path,
        lazy=False,
        engram_ssd_offload=supports_engram_ssd_offload(target_path),
    )
    # Asynchronous two-layer spans overlap host graph building with GPU work.
    model.eval_interval = TARGET_EVAL_INTERVAL
    installed = install_target_qmv(model)
    if not mixed_target_precision and installed != len(model.layers):
        raise RuntimeError("qualified REAP target QMV must be installed on every layer")
    draft = _attach_draft(model, DSparkWeights(mtp_path))
    tokenizer = PreTrainedTokenizerFast.from_pretrained(
        target_path, local_files_only=True
    )
    runtime = DSparkRuntime(
        drafter=draft,
        drafter_repo=mtp_identity or mtp_path,
        target_revision=target_revision,
        drafter_revision=mtp_revision,
    )
    return model, tokenizer, runtime


def _attach_draft(model, weights):
    weights.attach_target(model)
    weights.pin_mtp()
    target = SimpleNamespace(w=weights, c=weights.config, execution_mode="compiled")
    with contextlib.redirect_stdout(__import__("sys").stderr):
        draft = DSpark(target, pin_weights=False)
    _install_vectorized_mtp_attention(draft)
    _install_packed_mtp_moe(draft)
    return draft


def load_flash_1214_runtime(paths: Flash1214Paths):
    from rapid_mlx._mlx_cache_limit import request_cache_limit
    from rapid_mlx.lattice.memory import memory_policy

    from .gguf import open_gguf_shards
    from .gguf_load import load_gguf
    from .iq_codebook import _FORMATS
    from .iq_tables import iq_table

    if not custom_kernels_enabled() or mx.default_device() != mx.gpu:
        raise RuntimeError("DeepSeek V4.1 Flash 1214 requires Metal and custom kernels")
    mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))
    # The weights alone keep about 167 GiB active, and prefill is equally fast
    # with a 2, 8 or 32 GiB buffer cache, so retain only the policy minimum.
    request_cache_limit(memory_policy().metal_cache_floor_bytes)
    with contextlib.ExitStack() as mappings:
        metadata, tensors = mappings.enter_context(
            open_gguf_shards(paths.target_shards)
        )
        with contextlib.ExitStack() as tokenizer_files:
            tokenizer_dir = paths.tokenizer_dir
            if paths.external_tokenizer:
                # Transformers also looks for optional files in this directory.
                tokenizer_dir = Path(
                    tokenizer_files.enter_context(
                        TemporaryDirectory(prefix="rapid-mlx-1214-")
                    )
                )
                for file in paths.inventory.tokenizer.files:
                    (tokenizer_dir / file.name).symlink_to(
                        paths.tokenizer_dir / file.name
                    )
            tokenizer = PreTrainedTokenizerFast.from_pretrained(
                str(tokenizer_dir), local_files_only=True
            )
        vocabulary = metadata["tokenizer.ggml.tokens"]
        backend = tokenizer.backend_tokenizer
        # Equal size as well: an extra tokenizer ID would index past the
        # model's embedding table.
        if backend.get_vocab_size(with_added_tokens=True) != len(vocabulary) or any(
            backend.id_to_token(index) != token
            for index, token in enumerate(vocabulary)
        ):
            raise ValueError(
                "1214 tokenizer vocabulary IDs differ from the target GGUF"
            )

        signs = mx.array(iq_table("signs"))
        iq_tables = {}
        for kind in sorted(
            {tensor.type for tensor in tensors.values()} & _FORMATS.keys()
        ):
            _, shape, _ = _FORMATS[kind]
            grid = iq_table(kind, dtype="int8" if kind == "IQ1_S" else "uint8")
            iq_tables[kind] = (
                mx.array(grid.reshape(shape)),
                None if kind in ("IQ1_S", "IQ2_S") else signs,
            )
        weights = DSparkWeights(paths.draft_path)
        model = load_gguf(metadata, tensors, iq_tables, draft_config=weights.config)
        model.eval_interval = TARGET_EVAL_INTERVAL
        inventory = paths.inventory
        runtime = DSparkRuntime(
            drafter=_attach_draft(model, weights),
            drafter_repo=inventory.draft.repo,
            target_revision=inventory.target.revision,
            drafter_revision=inventory.draft.revision,
            prefill_chunk=32,
            stop_ids=frozenset(
                metadata[key]
                for key in (
                    "tokenizer.ggml.eos_token_id",
                    "tokenizer.ggml.eot_token_id",
                )
                if key in metadata
            ),
            mappings=mappings.pop_all(),
        )
    return model, tokenizer, runtime


def render_prompt(processor, _model, request, *, enable_thinking=False) -> str:
    if request.tools:
        raise HTTPException(
            status_code=400,
            detail="tool calling is not qualified for DeepSeek V4.1 Flash",
        )
    from rapid_mlx.utils.chat_template import sanitize_template_inputs

    bos = processor.bos_token or "<｜begin▁of▁sentence｜>"
    eos = processor.eos_token or "<｜end▁of▁sentence｜>"
    pieces = [bos]
    for message in request.messages:
        content = message.content
        if not isinstance(content, str):
            raise HTTPException(
                status_code=400,
                detail="DeepSeek V4.1 Flash currently accepts text content only",
            )
        sanitized, _ = sanitize_template_inputs(
            [{"role": message.role, "content": content}],
            None,
            processor,
            include_reasoning_sentinels=True,
        )
        content = sanitized[0]["content"]
        if message.role == "system":
            pieces.append(content)
        elif message.role == "user":
            pieces.extend(("<｜User｜>", content))
        elif message.role == "assistant":
            pieces.extend(("<｜Assistant｜>", content, eos))
        else:
            raise HTTPException(
                status_code=400, detail=f"unsupported message role: {message.role}"
            )
    pieces.append("<｜Assistant｜>")
    if not enable_thinking:
        pieces.append("</think>")
    prompt = "".join(pieces)
    if len(processor.encode(prompt, add_special_tokens=False)) > MAX_INPUT_TOKENS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"DeepSeek V4.1 Flash currently supports at most {MAX_INPUT_TOKENS} input "
                "tokens in the qualified product lane"
            ),
        )
    return prompt


def validate_request(request) -> None:
    """Reject accepted wire fields that the narrow greedy lane cannot honor."""
    unsupported = [
        name
        for name in (
            "stop",
            "top_k",
            "min_p",
            "repetition_penalty",
            "repetition_penalty_range",
            "presence_penalty",
            "frequency_penalty",
            "top_logprobs",
            "logit_bias",
            "video_fps",
            "video_max_frames",
            "reasoning_max_tokens",
            "reasoning_effort",
            "seed",
        )
        if getattr(request, name, None) is not None
    ]
    if getattr(request, "dry_multiplier", None) not in (None, 0, 0.0):
        unsupported.append("dry_multiplier")
    template_kwargs = getattr(request, "chat_template_kwargs", None) or {}
    if set(template_kwargs) - {"enable_thinking"}:
        unsupported.append("chat_template_kwargs")
    if unsupported:
        raise HTTPException(
            status_code=400,
            detail=(
                "DeepSeek V4.1 DSpark K4 does not support request field(s): "
                + ", ".join(unsupported)
            ),
        )


def generation_kwargs(
    *, max_tokens: int, temperature: float, top_p: float
) -> dict[str, Any]:
    if not 1 <= max_tokens <= 4096:
        raise HTTPException(
            status_code=400,
            detail=(
                "DeepSeek V4.1 DSpark K4 currently supports 1 <= max_tokens <= 4096"
            ),
        )
    if temperature != 0.0:
        raise HTTPException(
            status_code=400,
            detail="DeepSeek V4.1 DSpark K4 currently supports greedy decoding only",
        )
    if top_p != 1.0:
        raise HTTPException(
            status_code=400,
            detail="DeepSeek V4.1 DSpark K4 currently requires top_p=1",
        )
    return {"max_tokens": max_tokens, "temperature": temperature, "top_p": top_p}


def _match(candidate, target_logits, eos_id, seed_already_emitted, expected_ids=None):
    stop_ids = eos_id if isinstance(eos_id, frozenset) else (eos_id,)
    if not seed_already_emitted and candidate[0] in stop_ids:
        return [candidate[0]], None, True, 0
    committed = [] if seed_already_emitted else [candidate[0]]
    accepted = 0
    if len(candidate) == 1:
        return committed, None, False, accepted
    if expected_ids is None:
        expected_ids = mx.argmax(target_logits[:, : len(candidate) - 1], axis=-1)[0]
    expected_ids = expected_ids.tolist()
    for index, expected in enumerate(expected_ids, 1):
        committed.append(expected)
        if candidate[index] != expected:
            return committed, index, expected in stop_ids, accepted
        accepted += 1
        if expected in stop_ids:
            return committed, None, True, accepted
    return committed, None, False, accepted


def _observe_verified(drafter, hidden, position):
    if hasattr(drafter, "observe_many"):
        if isinstance(drafter, DSpark):
            drafter.observe_many(hidden, position, defer=True)
        else:
            drafter.observe_many(hidden, position)
    else:
        for index in range(hidden.shape[1]):
            drafter.observe(hidden[:, index], position + index)


def stream_generate(
    model,
    processor,
    prompt: str | list[int],
    *,
    runtime: DSparkRuntime,
    max_tokens: int,
    ignore_eos: bool = False,
    optimize_prefill: bool = True,
    generation_succeeded: Event | None = None,
    **_kwargs,
):
    """Generate from a rendered prompt or an exact token-id workload.

    Flash 1214 and Community Benchmark supply exact token IDs directly.
    ``ignore_eos`` is benchmark-only; HTTP requests retain normal EOS termination.
    """
    previous = None
    if generation_succeeded is not None:
        previous, runtime.prompt_prefix = runtime.prompt_prefix, None
    input_ids = (
        list(prompt)
        if isinstance(prompt, list)
        else processor.encode(prompt, add_special_tokens=False)
    )
    if len(input_ids) < 2:
        raise ValueError("prompt must contain at least two tokens")
    cache = model.make_cache(max_seq_len=len(input_ids) + max_tokens + 8)
    runtime.reset()
    policy = DraftDepthPolicy(draft_depth())
    track_draft = policy.mode != 0
    logits = hidden = None
    # Runtimes built before the 1214 product (and test doubles) omit these.
    prefill_chunk = getattr(runtime, "prefill_chunk", 512)
    prefix = None
    reused = 0
    if (
        generation_succeeded is not None
        and policy.mode != "auto"
        and len(input_ids) <= FLASH_1214_MAX_INPUT_TOKENS
        and max_tokens <= 4096
        and all(
            layer.window >= prefill_chunk
            and (not layer.ratio or prefill_chunk % layer.ratio == 0)
            for layer in cache.layers
        )
    ):
        prefix = PromptPrefix(
            input_ids, cache, generation_succeeded, prefill_chunk, track_draft
        )
        if previous is not None:
            reused = prefix.restore(previous, mx, runtime.drafter)
    del previous
    for start in range(reused, len(input_ids), prefill_chunk):
        logits, hidden = model(
            mx.array([input_ids[start : start + prefill_chunk]]),
            cache,
            last_logit_only=False,
            return_dspark_hidden=True,
        )
        if not track_draft:
            mx.eval(logits)
        elif optimize_prefill and hasattr(runtime.drafter, "observe_many"):
            # Flush every cache write, including layers after hidden capture.
            # Unconsumed intermediate logits stay lazy and are never projected.
            state: list[Any] = []
            for layer_cache in cache.layers:
                state.extend(
                    value
                    for value in (
                        layer_cache.win_kv,
                        layer_cache.comp_kv,
                        layer_cache.index_k,
                    )
                    if value is not None
                )
                if layer_cache.comp_state is not None:
                    state.extend(
                        (
                            layer_cache.comp_state.kv_state,
                            layer_cache.comp_state.score_state,
                        )
                    )
            if start + prefill_chunk >= len(input_ids):
                mx.eval(logits, hidden, state)
            else:
                mx.eval(hidden, state)
            _observe_verified(runtime.drafter, hidden, start)
        else:
            mx.eval(logits, hidden)
            for index in range(hidden.shape[1]):
                runtime.drafter.observe(hidden[:, index], start + index)
        if prefix is not None and start + prefill_chunk <= len(input_ids):
            prefix.capture(start, mx, runtime.drafter)
    assert logits is not None
    if generation_succeeded is not None:
        logger.info(
            "DeepSeek V4.1 Flash 1214 prefill: reused_tokens=%d prefilled_tokens=%d",
            reused,
            len(input_ids) - reused,
        )
    logits = logits[:, -1]
    stop_ids = getattr(runtime, "stop_ids", None) or frozenset(
        (processor.eos_token_id,)
    )
    detokenizer = NaiveStreamingDetokenizer(processor)
    emitted_text = ""
    generated = 0
    seed_already_emitted = False
    # A verify chunk longer than a ring would overwrite its own accepted rows,
    # which a rejection could not restore; keep every chunk within each ring.
    ring_limit = min(
        [
            layer.window
            for layer in getattr(cache, "layers", ())
            if getattr(layer, "window", 0)
        ],
        default=5,
    )
    policy.max_depth = min(4, ring_limit - 1)
    while generated < max_tokens:
        round_start = time.perf_counter()
        seed = mx.argmax(logits).reshape(1)
        count = min(5, ring_limit, max_tokens - generated + int(seed_already_emitted))
        depth = policy.choose(count - 1)
        finite = mx.array(True)
        draft_start = time.perf_counter()
        if depth:
            if isinstance(runtime.drafter, DSpark):
                candidate, finite = runtime.drafter.propose(
                    seed, depth=depth, device=True
                )
            else:
                proposals, _confidence = runtime.drafter.propose(int(seed.item()))
                candidate = mx.array(proposals[: depth + 1])
        else:
            candidate = seed
        draft_ms = None
        if policy.mode == "auto" and depth:
            # Auto needs completed phase costs: submission time is not GPU time.
            # Fixed-depth serving retains its asynchronous draft/verify path.
            mx.eval(candidate, finite)
            draft_ms = (time.perf_counter() - draft_start) * 1000
        base_offset = cache.offset
        # Offset rollback cannot recover older KV overwritten by rejected rows.
        # Keep the touched ring slots on device until verification commits.
        window_snapshots = []
        for layer in getattr(cache, "layers", ()):
            if not getattr(layer, "window", 0):
                continue
            slots = (base_offset + mx.arange(len(candidate))) % layer.window
            window_snapshots.append((layer, slots, layer.win_kv[:, slots]))
        verify_start = time.perf_counter()
        target_logits, target_hidden = model(
            candidate[None],
            cache,
            last_logit_only=False,
            return_dspark_hidden=True,
            enable_rollback=True,
        )
        expected_ids = (
            mx.argmax(target_logits[:, : len(candidate) - 1], axis=-1)[0]
            if len(candidate) > 1
            else mx.array([], dtype=mx.int32)
        )
        mx.eval(
            target_logits,
            target_hidden if track_draft else [],
            candidate,
            finite,
            expected_ids,
            getattr(runtime.drafter, "_draft_kernel_status", []),
        )
        verify_ms = (time.perf_counter() - verify_start) * 1000
        if not bool(finite):
            if draft_kernels.disable_nonfinite(runtime.drafter):
                cache.rollback(base_offset)
                for layer, slots, previous in window_snapshots:
                    layer.win_kv[:, slots] = previous
                continue
            raise FloatingPointError("non-finite DSpark output")
        candidate = candidate.tolist()
        tokens, mismatch, hit_eos, accepted = _match(
            candidate,
            target_logits,
            frozenset() if ignore_eos else stop_ids,
            seed_already_emitted,
            expected_ids,
        )
        # EOS truncates the tested prefix; do not treat its suffix as rejected.
        if not hit_eos:
            policy.observe(accepted, depth)
        if mismatch is None:
            if track_draft:
                _observe_verified(runtime.drafter, target_hidden, base_offset)
            logits = target_logits[:, -1]
            seed_already_emitted = False
        else:
            cache.rollback(base_offset + mismatch)
            for layer, slots, previous in window_snapshots:
                layer.win_kv[:, slots[mismatch:]] = previous[:, mismatch:]
            _observe_verified(runtime.drafter, target_hidden[:, :mismatch], base_offset)
            logits = target_logits[:, mismatch - 1]
            seed_already_emitted = True
        if policy.mode == "auto" and isinstance(runtime.drafter, DSpark):
            # Charge deferred context updates to this round, not the next draft.
            runtime.drafter.sync_pending()
        policy.observe_cost(
            depth,
            draft_ms=draft_ms,
            verify_ms=verify_ms if policy.mode == "auto" else None,
            round_ms=(time.perf_counter() - round_start) * 1000,
        )
        for token in tokens:
            generated += 1
            # EOS is control state, not user-visible text. The release
            # tokenizer otherwise decodes it to a literal marker.
            if token not in stop_ids:
                detokenizer.add_token(token)
            current = detokenizer.text
            ending = (token in stop_ids and not ignore_eos) or generated >= max_tokens
            if ending:
                detokenizer.finalize()
                current = detokenizer.text
            text = (
                current[len(emitted_text) :] if current.startswith(emitted_text) else ""
            )
            if text:
                emitted_text = current
            yield GenerationChunk(text, token, len(input_ids), generated)
            if ending:
                if prefix is not None and prefix.chunks:
                    cache.disable_rollback()
                    runtime.prompt_prefix = prefix
                return


def generate(
    model, processor, prompt: str | list[int], *, runtime: DSparkRuntime, **kwargs
):
    chunks = list(stream_generate(model, processor, prompt, runtime=runtime, **kwargs))
    return GenerationResult(
        text="".join(chunk.text for chunk in chunks),
        prompt_tokens=chunks[-1].prompt_tokens
        if chunks
        else (
            len(prompt) if isinstance(prompt, list) else len(processor.encode(prompt))
        ),
        generation_tokens=chunks[-1].generation_tokens if chunks else 0,
    )
