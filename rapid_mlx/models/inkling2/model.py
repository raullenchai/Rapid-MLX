# Copyright © 2026 Apple Inc.
# SPDX-License-Identifier: MIT

from collections.abc import Callable
from typing import Any, cast

import mlx.core as mx
from mlx import nn
from mlx.nn.layers.distributed import shard_linear

from ... import _mlx_compat as _mlx_compat

_mlx_compat.install()

from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache
from mlx_lm.models.pipeline import PipelineMixin

from rapid_mlx.models.inkling2 import checkpoint
from rapid_mlx.models.inkling2.compat import gather_last_axis, shard_experts_inplace
from rapid_mlx.models.inkling2.config import ModelArgs, TextArgs
from rapid_mlx.models.inkling2.layers import (
    BlockAttentionResidual,
    DecoderLayer,
    FullDecoderLayer,
    MessageInput,
    ShortConvolution,
    SlidingDecoderLayer,
    unweighted_rms_norm,
)

__all__ = [
    "Inkling2Model",
    "Model",
    "TextModel",
]


class TextModel(PipelineMixin, nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        # Keep the norm separate so embed_tokens can be quantized.
        self.embed_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.layers: list[DecoderLayer | None] = [
            (
                SlidingDecoderLayer(args, i)
                if i in args.local_layer_ids
                else FullDecoderLayer(args, i)
            )
            for i in range(args.num_hidden_layers)
        ]
        self.final_input = BlockAttentionResidual(args.hidden_size)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.harmonic_loop: Any | None = None
        if args.loop_config is not None:
            self.message_input = MessageInput(args.hidden_size, len(args.loop_core))

    def embed(self, inputs: mx.array) -> mx.array:
        return cast(mx.array, self.embed_norm(self.embed_tokens(inputs)))

    @property
    def layer_visits(self) -> list[DecoderLayer]:
        if self.args.loop_config is None:
            return cast(list[DecoderLayer], self.pipeline_layers)
        core = self.args.loop_core
        harmonic = getattr(self, "harmonic_loop", None)
        passes = (
            int(harmonic.total_passes)
            if harmonic is not None
            else cast(int, self.args.loop_config["num_passes"])
        )
        layers = cast(list[DecoderLayer], self.layers)
        return (
            layers[: core.start]
            + layers[core.start : core.stop] * passes
            + layers[core.stop :]
        )

    def pipeline(self, group: mx.distributed.Group, split: Any = None) -> None:
        # Looped cores reuse layers across passes, so stage splitting is unsupported.
        raise ValueError("Pipeline parallel is not supported for Inkling 2.")

    def _run_loop(
        self,
        hidden_states: mx.array,
        cache: list[Any],
        conv_mask: mx.array | None,
        inputs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        assert self.args.loop_config is not None
        expected_visits = len(self.layer_visits)
        if len(cache) != expected_visits:
            raise ValueError(
                f"Inkling-2 cache length mismatch: got {len(cache)} slots, expected {expected_visits}"
            )
        core = self.args.loop_core
        caches = iter(cache)
        dispatch_early = hidden_states.shape[1] == 1
        visit = 0

        def run(
            layers: list[DecoderLayer | None],
            hidden_states: mx.array,
            block_states: mx.array | None,
            bank: tuple[mx.array, mx.array] | None = None,
        ) -> tuple[mx.array, mx.array | None]:
            nonlocal visit
            for i, layer in enumerate(layers):
                assert layer is not None
                messages = None if bank is None else self.message_input(bank, i)
                hidden_states, block_states = layer(
                    hidden_states,
                    block_states,
                    cache=next(caches),
                    conv_mask=conv_mask,
                    messages=messages,
                )
                visit += 1
                if dispatch_early and visit % 4 == 0:
                    # Batch 4 visits per GPU dispatch so execution overlaps
                    # graph building without paying a commit on every visit.
                    mx.async_eval(hidden_states)
            return hidden_states, block_states

        harmonic = getattr(self, "harmonic_loop", None)
        if harmonic is None:
            prelude = run(self.layers[: core.start], hidden_states, None)
            hidden_states, block_states = prelude
            for loop_pass in range(self.args.loop_config["num_passes"]):
                bank = None
                if loop_pass > 0:
                    assert block_states is not None
                    assert prelude[1] is not None
                    bank = (
                        block_states[prelude[1].shape[0] + 1 :],
                        unweighted_rms_norm(hidden_states.astype(mx.float32)),
                    )
                    hidden_states, block_states = prelude
                hidden_states, block_states = run(
                    self.layers[core.start : core.stop],
                    hidden_states,
                    block_states,
                    bank,
                )
            return run(self.layers[core.stop :], hidden_states, block_states)

        from rapid_mlx.models.inkling2.harmonic_loop import (
            PhaseLatchState,
            compute_orbit1_boundary_residual,
            copy_harmonic_twin_cache,
            splice_inactive_orbit2_rows,
        )

        core_len = len(core)
        prelude_len = core.start
        orbit1_len = core_len * harmonic.base_passes
        orbit1_start = prelude_len
        orbit2_start = prelude_len + orbit1_len
        coda_start = orbit2_start + orbit1_len

        def run_indexed(
            layers: list[DecoderLayer | None],
            layer_caches: list[Any],
            h_in: mx.array,
            bs_in: mx.array | None,
            bank: tuple[mx.array, mx.array] | None = None,
        ) -> tuple[mx.array, mx.array | None]:
            nonlocal visit
            h_cur, bs_cur = h_in, bs_in
            for i, (layer, lc) in enumerate(zip(layers, layer_caches)):
                assert layer is not None
                messages = None if bank is None else self.message_input(bank, i)
                h_cur, bs_cur = layer(
                    h_cur,
                    bs_cur,
                    cache=lc,
                    conv_mask=conv_mask,
                    messages=messages,
                )
                visit += 1
                if dispatch_early and visit % 4 == 0:
                    mx.async_eval(h_cur)
            return h_cur, bs_cur

        pre_step_offset = 0
        left_padding: list[int] | None = None
        state_holder: Any = None
        phase_arr_cache: ArraysCache | None = None
        in_prefill_batch = False
        if cache and cache[0] is not None:
            state_holder = cache[0]
            if isinstance(cache[0], CacheList):
                kv0 = cache[0][0]
                if len(cache[0].caches) >= 2 and isinstance(cache[0][1], ArraysCache):
                    in_prefill_batch = cache[0][1].lengths is not None
                if len(cache[0].caches) >= 3 and isinstance(cache[0][2], ArraysCache):
                    phase_arr_cache = cache[0][2]
            else:
                kv0 = cache[0]
            raw_off = getattr(kv0, "_idx", getattr(kv0, "offset", 0))
            if isinstance(raw_off, mx.array):
                pre_step_offset = int(mx.max(raw_off).item()) if raw_off.size else 0
            else:
                pre_step_offset = int(raw_off or 0)
            lp_arr = getattr(kv0, "left_padding", None)
            if lp_arr is not None:
                left_padding = [int(x) for x in lp_arr.tolist()]

        core_layers = self.layers[core.start : core.stop]
        prelude = run_indexed(
            self.layers[: core.start], cache[:prelude_len], hidden_states, None
        )
        assert prelude[1] is not None
        h_cur, bs_cur = prelude

        # Orbit 1 (passes 0, 1, 2) — 100% bit-identical to Stock T=3.
        h_p2: mx.array | None = None
        for loop_pass in range(harmonic.base_passes):
            bank = None
            if loop_pass > 0:
                assert bs_cur is not None
                bank = (
                    bs_cur[prelude[1].shape[0] + 1 :],
                    unweighted_rms_norm(h_cur.astype(mx.float32)),
                )
                h_cur, bs_cur = prelude
            p_off = orbit1_start + loop_pass * core_len
            h_cur, bs_cur = run_indexed(
                core_layers,
                cache[p_off : p_off + core_len],
                h_cur,
                bs_cur,
                bank,
            )
            if loop_pass == harmonic.base_passes - 2:
                h_p2 = h_cur

        assert bs_cur is not None and h_p2 is not None
        h_orb1, bs_orb1 = h_cur, bs_cur

        batch_size = int(h_orb1.shape[0])
        seq_len = int(h_orb1.shape[1])
        is_decode = (
            seq_len == 1
            and not in_prefill_batch
            and (state_holder is None or pre_step_offset > 0)
        )
        active_rows = [True] * batch_size
        passes_used = [harmonic.total_passes] * batch_size

        if (
            phase_arr_cache is not None
            and not harmonic.phase_latch
            and (
                phase_arr_cache[0] is None
                or int(phase_arr_cache[0].shape[0]) != batch_size
            )
        ):
            phase_arr_cache[0] = mx.zeros((batch_size, 4), dtype=mx.float32)

        if harmonic.phase_latch:
            phase_state: PhaseLatchState | None = None
            if phase_arr_cache is not None and phase_arr_cache[0] is not None:
                phase_state = PhaseLatchState.from_array(phase_arr_cache[0])
            elif state_holder is not None:
                phase_state = state_holder.__dict__.get("_harmonic_phase_state")

            def _save_phase_state(st: PhaseLatchState) -> None:
                if phase_arr_cache is not None:
                    phase_arr_cache[0] = st.to_array()
                if state_holder is not None:
                    state_holder.__dict__["_harmonic_phase_state"] = st

            if not is_decode:
                is_cont = state_holder is not None and pre_step_offset > 0
                phase_state = harmonic.init_phase_state_prefill(
                    batch_size,
                    inputs,
                    phase_state,
                    is_continuation=is_cont,
                    left_padding=left_padding,
                )
                _save_phase_state(phase_state)
                active_rows = [False] * batch_size
                passes_used = [harmonic.base_passes] * batch_size
            else:
                if phase_state is None or len(phase_state.in_thinking) != batch_size:
                    phase_state = harmonic.init_phase_state_prefill(
                        batch_size, None, None, is_continuation=False
                    )
                s3_row = (
                    compute_orbit1_boundary_residual(h_orb1, h_p2).reshape(-1).tolist()
                )
                tok_ids: list[int | None] = (
                    [int(x) for x in inputs[:, -1].tolist()]
                    if inputs is not None
                    else [None] * batch_size
                )
                active_rows = harmonic.step_phase_latch_decode(
                    phase_state, tok_ids, s3_row
                )
                _save_phase_state(phase_state)
                passes_used = [
                    harmonic.total_passes if act else harmonic.base_passes
                    for act in active_rows
                ]
        elif harmonic.adaptive and harmonic.tau3 is not None:
            if seq_len == 1:
                s3_row = (
                    compute_orbit1_boundary_residual(h_orb1, h_p2).reshape(-1).tolist()
                )
            else:
                # Multi-token prefill / chunked prefill: only skip Orbit 2 for a row
                # if EVERY valid token in that row already converged within tau3
                # (never skip a prompt because its trailing delimiter or right-pad had low s3).
                s3_seq = compute_orbit1_boundary_residual(h_orb1, h_p2)
                pre_lengths = None
                if (
                    orbit2_start < len(cache)
                    and isinstance(cache[orbit2_start], CacheList)
                    and isinstance(cache[orbit2_start][1], ArraysCache)
                ):
                    pre_lengths = cache[orbit2_start][1].lengths
                if pre_lengths is not None:
                    col_idx = mx.arange(seq_len)[None, :]
                    valid_mask = col_idx < pre_lengths[:, None]
                    s3_masked = mx.where(valid_mask, s3_seq, -1.0)
                    s3_row = mx.max(s3_masked, axis=1).tolist()
                else:
                    s3_row = mx.max(s3_seq, axis=1).tolist()
            for r_i in range(batch_size):
                if s3_row[r_i] <= harmonic.tau3:
                    active_rows[r_i] = False
                    passes_used[r_i] = harmonic.base_passes

        p3_off = orbit1_start + (harmonic.base_passes - 1) * core_len
        p3_caches = cache[p3_off : p3_off + core_len]
        if not any(active_rows):
            # Zero-FLOP Harmonic Fixed-Point Continuation (converged Pass 3 -> Pass 4, 5, 6):
            copy_harmonic_twin_cache(
                p3_caches * harmonic.base_passes,
                cache[orbit2_start : orbit2_start + orbit1_len],
                seq_len,
            )
            h_final, bs_final = h_orb1, bs_orb1
        else:
            prev_o2_convs: list[list[mx.array | None] | None] | None = None
            if not all(active_rows):
                prev_o2_convs = [
                    list(c[1].cache)
                    if isinstance(c, CacheList) and isinstance(c[1], ArraysCache)
                    else None
                    for c in cache[orbit2_start : orbit2_start + orbit1_len]
                ]
            # Orbit 2 (passes 3, 4, 5)
            h_orb2, bs_orb2 = h_orb1, bs_orb1
            for extra_pass in range(harmonic.base_passes):
                assert bs_orb2 is not None
                bank = (
                    bs_orb2[prelude[1].shape[0] + 1 :],
                    unweighted_rms_norm(h_orb2.astype(mx.float32)),
                )
                h_orb2, bs_orb2 = prelude
                p_off = orbit2_start + extra_pass * core_len
                h_orb2, bs_orb2 = run_indexed(
                    core_layers,
                    cache[p_off : p_off + core_len],
                    h_orb2,
                    bs_orb2,
                    bank,
                )
            assert bs_orb2 is not None
            h_mixed, bs_mixed = harmonic.mix_orbit2(h_orb1, bs_orb1, h_orb2, bs_orb2)
            if not all(active_rows):
                if prev_o2_convs is not None:
                    splice_inactive_orbit2_rows(
                        p3_caches * harmonic.base_passes,
                        cache[orbit2_start : orbit2_start + orbit1_len],
                        prev_o2_convs,
                        active_rows,
                        seq_len,
                    )
                mask_h = mx.array(active_rows, dtype=mx.bool_)[:, None, None]
                mask_bs = mx.array(active_rows, dtype=mx.bool_)[None, :, None, None]
                h_final = mx.where(mask_h, h_mixed, h_orb1)
                bs_final = mx.where(mask_bs, bs_mixed, bs_orb1)
            else:
                h_final, bs_final = h_mixed, bs_mixed

        if is_decode:
            harmonic.record_decode_passes(passes_used)

        return run_indexed(
            self.layers[core.stop :], cache[coda_start:], h_final, bs_final
        )

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        if input_embeddings is None:
            input_embeddings = self.embed(inputs)
        hidden_states = input_embeddings
        dtype = hidden_states.dtype

        layers = self.pipeline_layers
        if cache is None:
            cache = [None] * len(self.layer_visits)
        conv_mask = None
        if cache[0] is not None:
            conv_mask = cache[0][1].make_mask(hidden_states.shape[1])

        rank, size = self.pipeline_rank, self.pipeline_size
        block_states: mx.array | None = None
        if rank < size - 1:
            num_blocks = -(-self.start_idx // self.args.n_layers_per_attn_res_block)
            states = mx.zeros((num_blocks + 1, *hidden_states.shape), mx.float32)
            states = mx.distributed.recv_like(states, rank + 1)
            hidden_states, block_states = states[0].astype(dtype), states[1:]

        if self.args.loop_config is None:
            for layer, c in zip(layers, cache):
                hidden_states, block_states = layer(
                    hidden_states, block_states, cache=c, conv_mask=conv_mask
                )
        else:
            hidden_states, block_states = self._run_loop(
                hidden_states, cache, conv_mask, inputs=inputs
            )

        assert block_states is not None
        if rank != 0:
            states = mx.concatenate(
                [hidden_states.astype(mx.float32)[None], block_states]
            )
            states = mx.distributed.send(states, (rank - 1) % size)
            if cache[-1] is not None:
                kv_cache = cache[-1][0]
                kv_cache.keys = mx.depends(kv_cache.keys, states)
            # Only the output of rank 0 is used.
            hidden_states = states[0].astype(dtype)
        else:
            normed_states = unweighted_rms_norm(hidden_states.astype(mx.float32))
            hidden_states = self.final_input(block_states, normed_states)[..., 0, :]
            hidden_states = self.norm(hidden_states).astype(dtype)

        if size > 1:
            batch = hidden_states.shape[0]
            hidden_states = mx.distributed.all_gather(hidden_states)[:batch]
        return hidden_states


class Inkling2Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.language_model = TextModel(args.text)

    # Expose the text layers to the checkpoint loader.
    @property
    def layers(self) -> list[DecoderLayer | None]:
        return self.language_model.layers

    @property
    def start_idx(self) -> int:
        return cast(int, self.language_model.start_idx)

    @property
    def end_idx(self) -> int | None:
        return cast(int | None, self.language_model.end_idx)

    def pipeline(self, group: mx.distributed.Group, split: Any = None) -> None:
        self.language_model.pipeline(group, split)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Inkling2Model(args)
        text = args.text
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        self.sharding_group: mx.distributed.Group | None = None

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        hidden_states = self.model.language_model(
            inputs, cache=cache, input_embeddings=input_embeddings
        )
        logits = self.lm_head(hidden_states)
        if self.sharding_group is not None:
            logits = gather_last_axis(logits, self.sharding_group)
        text = self.args.text
        softcap = text.final_logit_softcapping
        logits = logits.astype(mx.float32)
        logits = mx.tanh(logits / softcap) * softcap
        return cast(mx.array, logits[..., : text.unpadded_vocab_size])

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return checkpoint.sanitize(self, weights)

    def shard(self, group: mx.distributed.Group | None = None) -> None:
        group = group or mx.distributed.init()
        N, r = group.size(), group.rank()
        text = self.args.text
        for n_kv_heads in (text.num_key_value_heads, text.swa_num_key_value_heads):
            assert n_kv_heads % N == 0, (
                f"group size {N} must divide num_key_value_heads {n_kv_heads}"
            )
        assert text.vocab_size % N == 0, (
            f"group size {N} must divide vocab_size {text.vocab_size}"
        )

        def part(w: mx.array, axis: int) -> mx.array:
            return mx.contiguous(mx.split(w, N, axis=axis)[r])

        self.lm_head = shard_linear(self.lm_head, "all-to-sharded", group=group)
        self.sharding_group = group
        for layer in self.layers:
            attn = layer.self_attn
            for name in (
                "q_proj",
                "k_proj",
                "v_proj",
                "r_proj",
                "gate_proj",
                "sink_proj",
            ):
                proj = shard_linear(getattr(attn, name), "all-to-sharded", group=group)
                setattr(attn, name, proj)
            attn.o_proj = shard_linear(attn.o_proj, "sharded-to-all", group=group)
            attn.q_l2_clip.scale = part(attn.q_l2_clip.scale, 0)
            attn.rel_l2_clip.scale = part(attn.rel_l2_clip.scale, 0)
            for conv in (attn.k_sconv, attn.v_sconv):
                if isinstance(conv, ShortConvolution):
                    conv.conv1d.weight = part(conv.conv1d.weight, 0)
                    conv.conv1d.groups //= N
                else:
                    conv.static_weight = part(conv.static_weight, 1)
                    conv.weight_proj = shard_linear(
                        conv.weight_proj, "all-to-sharded", group=group
                    )
                    conv.num_heads //= N
            attn.num_heads //= N
            attn.num_key_value_heads //= N

            layer.mlp.sharding_group = group
            experts = layer.mlp.experts
            shard_experts_inplace(experts.gate_up_proj, "all-to-sharded", group)
            shard_experts_inplace(experts.down_proj, "sharded-to-all", group)

    @property
    def quant_predicate(self) -> Callable[[str, nn.Module], bool]:

        def predicate(path: str, module: nn.Module) -> bool:
            return (
                not path.startswith("model.vision_tower.")
                and "_message_gate." not in path
                and "harmonic_loop" not in path
            )

        return predicate

    @property
    def cast_predicate(self) -> Callable[[str], bool]:

        def predicate(k: str) -> bool:
            return "harmonic_loop." not in k and not k.endswith(
                (
                    ".query",
                    ".mlp.gate.weight",
                    ".mlp.gate.e_score_correction_bias",
                    ".forget_gate_proj.weight",
                    ".message_gate_proj.weight",
                )
            )

        return predicate

    @property
    def layers(self) -> list[DecoderLayer]:
        return cast(list[DecoderLayer], self.model.language_model.pipeline_layers)

    def make_cache(self) -> list[CacheList]:
        window = self.args.text.sliding_window_size
        harmonic = getattr(self.model.language_model, "harmonic_loop", None)
        use_phase_slot = bool(getattr(harmonic, "phase_latch", False))
        caches: list[CacheList] = []
        for visit_idx, layer in enumerate(self.model.language_model.layer_visits):
            kv = (
                RotatingKVCache(max_size=window)
                if isinstance(layer, SlidingDecoderLayer)
                else KVCache()
            )
            if use_phase_slot and visit_idx == 0:
                phase_arr = ArraysCache(1)
                phase_arr[0] = mx.zeros((1, 4), dtype=mx.float32)
                caches.append(CacheList(kv, ArraysCache(4), phase_arr))
            else:
                caches.append(CacheList(kv, ArraysCache(4)))
        return caches
