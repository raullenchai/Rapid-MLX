# SPDX-License-Identifier: Apache-2.0
"""Orbit-2 0-LoRA harmonic sidecar & Period-3 boundary halting for Inkling-2-Mini.

Extends Inkling-2's native Period-3 (`T = 3`, 48 layers) looped core cleanly to
Harmonic Orbit 2 (`T = 6`, 84 layers) with:
- Exact `0.0` step-0 identity to native `Stock_macro_T3` (`g_h = g_b = 0`,
  `lora_h_up = lora_b_up = 0`), leaving Orbit 1 (`passes 0..2`) untouched.
- Period-3 harmonic-boundary adaptive halting (`T_t in {3, 6}` ONLY, never
  off-harmonic depths `1, 2, 4, 5`) gated by the zero-parameter Orbit-1 pass-2
  to pass-3 residual `||h^(3) - h^(2)||_2 / (||h^(2)||_2 + 1e-6)` (`1.000`
  `lm_head`/tok).
- Zero-FLOP Harmonic Fixed-Point Continuation: when a step halts at `T_t = 3`,
  its latest KV slice and 4-slot short-conv states continue from converged
  Pass 3 (`loop_pass = 2`) into Orbit 2 `(Pass 4, 5, 6)` with causal lag
  shifting and zero matrix multiplies, preserving aligned cache offsets and
  prior `T = 6` conv history for subsequent `T_t = 6` tokens.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ... import _mlx_compat as _mlx_compat

_mlx_compat.install()

from mlx_lm.models.cache import ArraysCache, CacheList, RotatingKVCache

FORMAT = "rapid_mlx_inkling2_harmonic_v1"
BUNDLED_ADAPTER_MANIFEST = "inkling2_harmonic_adapter.json"
BUNDLED_ADAPTER_WEIGHTS = "inkling2_harmonic_adapter.safetensors"
VALID_HARMONIC_MODES = frozenset(
    ("phase_latch", "fixed_t6", "adaptive_fast", "adaptive_bal")
)

THINK_ENTER_TOKEN_ID = 200008
THINK_EXIT_TOKEN_IDS = frozenset((200004, 200024, 200049, 200057, 200006, 200010))
DEFAULT_PHASE_LATCH_WARMUP = 768
DEFAULT_PHASE_LATCH_EMA_ALPHA = 0.08
DEFAULT_PHASE_LATCH_HARD_STEPS = 2048
DEFAULT_PHASE_LATCH_TAU3 = 1.457849


def scan_phase_from_token_list(
    tokens: list[int],
    prev_in_thinking: bool = False,
    is_continuation: bool = False,
) -> bool:
    """Return True if the last phase delimiter in ``tokens`` enters thinking (200008)."""
    for tok in reversed(tokens):
        if tok == THINK_ENTER_TOKEN_ID:
            return True
        if tok in THINK_EXIT_TOKEN_IDS:
            return False
    return prev_in_thinking if is_continuation else False


class PhaseLatchState:
    """Per-batch-row state machine for piecewise-coherent ``phase_latch``."""

    __slots__ = ("in_thinking", "think_steps", "ema_s3", "latched_orbit2")

    def __init__(self, batch_size: int) -> None:
        self.in_thinking: list[bool] = [False] * batch_size
        self.think_steps: list[int] = [0] * batch_size
        self.ema_s3: list[float] = [0.0] * batch_size
        self.latched_orbit2: list[bool] = [False] * batch_size

    def reset_row(self, row_idx: int, *, in_thinking: bool) -> None:
        self.in_thinking[row_idx] = in_thinking
        self.think_steps[row_idx] = 0
        self.ema_s3[row_idx] = 0.0
        self.latched_orbit2[row_idx] = False

    def to_array(self) -> mx.array:
        """Pack per-row state into a `(batch_size, 4)` float32 tensor for `ArraysCache`."""
        rows = [
            [
                1.0 if self.in_thinking[i] else 0.0,
                float(self.think_steps[i]),
                float(self.ema_s3[i]),
                1.0 if self.latched_orbit2[i] else 0.0,
            ]
            for i in range(len(self.in_thinking))
        ]
        return mx.array(rows, dtype=mx.float32)

    @classmethod
    def from_array(cls, arr: mx.array) -> PhaseLatchState:
        """Unpack a `(batch_size, 4)` float32 tensor maintained across `ArraysCache` filter/extend."""
        rows = arr.tolist()
        st = cls(len(rows))
        for i, row in enumerate(rows):
            st.in_thinking[i] = bool(row[0] >= 0.5)
            st.think_steps[i] = int(round(row[1]))
            st.ema_s3[i] = float(row[2])
            st.latched_orbit2[i] = bool(row[3] >= 0.5)
        return st


def _rms_norm_unit(x: mx.array, eps: float = 1e-6) -> mx.array:
    xf = x.astype(mx.float32)
    return xf * mx.rsqrt(mx.mean(mx.square(xf), axis=-1, keepdims=True) + eps)


def compute_orbit1_boundary_residual(
    h_pass3: mx.array, h_pass2: mx.array, eps: float = 1e-6
) -> mx.array:
    """Zero-parameter Orbit-1 pass-2-to-pass-3 relative L2 residual in float32."""
    h3 = h_pass3.astype(mx.float32)
    h2 = h_pass2.astype(mx.float32)
    num = mx.sqrt(mx.sum(mx.square(h3 - h2), axis=-1))
    den = mx.sqrt(mx.sum(mx.square(h2), axis=-1)) + eps
    return num / den


def _slice_kv_tensor_or_quant(buf: Any, kv: Any, start: int, end: int) -> mx.array:
    if isinstance(buf, tuple):
        q_slice = tuple(x[..., start:end, :] for x in buf)
        return mx.dequantize(*q_slice, group_size=kv.group_size, bits=kv.bits)
    return buf[..., start:end, :]


def _extract_recent_kv(kv: Any, n_tokens: int) -> tuple[mx.array, mx.array]:
    """Extract the most recently written ``n_tokens`` slice from an MLX KV cache."""
    keys, values = kv.keys, kv.values
    if keys is None or values is None:
        raise ValueError("Source harmonic twin KV cache is empty")

    if isinstance(kv, RotatingKVCache) or hasattr(kv, "max_size"):
        idx = int(kv._idx)
        max_size = int(kv.max_size)
        if idx >= n_tokens:
            return (
                _slice_kv_tensor_or_quant(keys, kv, idx - n_tokens, idx),
                _slice_kv_tensor_or_quant(values, kv, idx - n_tokens, idx),
            )
        # Wrapped across the circular boundary of RotatingKVCache / BatchRotatingKVCache.
        rem = n_tokens - idx
        k_tail = _slice_kv_tensor_or_quant(keys, kv, max_size - rem, max_size)
        v_tail = _slice_kv_tensor_or_quant(values, kv, max_size - rem, max_size)
        if idx == 0:
            return k_tail, v_tail
        return (
            mx.concatenate(
                [k_tail, _slice_kv_tensor_or_quant(keys, kv, 0, idx)], axis=2
            ),
            mx.concatenate(
                [v_tail, _slice_kv_tensor_or_quant(values, kv, 0, idx)], axis=2
            ),
        )

    # BatchKVCache / BatchRotatingKVCache use `_idx` as physical cursor; KVCache / QuantizedKVCache use `offset`.
    end = int(getattr(kv, "_idx", kv.offset))
    start = end - n_tokens
    return (
        _slice_kv_tensor_or_quant(keys, kv, start, end),
        _slice_kv_tensor_or_quant(values, kv, start, end),
    )


def copy_harmonic_twin_cache(
    orbit1_caches: list[Any],
    orbit2_caches: list[Any],
    n_tokens: int,
) -> None:
    """Zero-FLOP fixed-point continuation of the latest ``n_tokens`` KV + conv states into Orbit 2."""
    if len(orbit1_caches) != len(orbit2_caches):
        raise ValueError("Orbit-1 and Orbit-2 cache lists must have equal length")

    for src, dst in zip(orbit1_caches, orbit2_caches):
        if src is None or dst is None:
            continue
        if isinstance(src, CacheList) and isinstance(dst, CacheList):
            src_kv, src_conv = src[0], src[1]
            dst_kv, dst_conv = dst[0], dst[1]
            if src_kv is not None and dst_kv is not None and src_kv.keys is not None:
                k_new, v_new = _extract_recent_kv(src_kv, n_tokens)
                dst_kv.update_and_fetch(k_new, v_new)
            if isinstance(src_conv, ArraysCache) and isinstance(dst_conv, ArraysCache):
                # `dst_conv` has not called `.advance(n_tokens)` yet, so `dst_conv.lengths`
                # (or `src_conv.lengths + n_tokens`) holds each row's pre-step valid count.
                pre_lengths = dst_conv.lengths
                if pre_lengths is None and src_conv.lengths is not None:
                    pre_lengths = src_conv.lengths + n_tokens
                new_conv_cache: list[Any] = []
                for sc, dc in zip(src_conv.cache, dst_conv.cache):
                    if sc is None:
                        new_conv_cache.append(None)
                    elif (
                        dc is not None
                        and dc.ndim == 3
                        and sc.ndim == 3
                        and dc.shape == sc.shape
                        and pre_lengths is not None
                    ):
                        n_lags = int(dc.shape[1])
                        m = mx.clip(pre_lengths, 0, min(n_lags, n_tokens))[:, None]
                        j = mx.arange(n_lags)[None, :]
                        pos = mx.where(j < (n_lags - m), j + m, n_lags + j)[..., None]
                        both = mx.concatenate([dc, sc], axis=1)
                        new_conv_cache.append(mx.take_along_axis(both, pos, axis=1))
                    elif (
                        dc is not None
                        and dc.ndim == 3
                        and sc.ndim == 3
                        and 0 < n_tokens < dc.shape[1]
                        and sc.shape[1] >= n_tokens
                    ):
                        # Causal fixed-point shift: preserve prior T=6 conv lags and append only the latest n_tokens!
                        new_conv_cache.append(
                            mx.concatenate(
                                [dc[:, n_tokens:, :], sc[:, -n_tokens:, :]], axis=1
                            )
                        )
                    else:
                        new_conv_cache.append(mx.array(sc))
                dst_conv.cache = new_conv_cache
                if src_conv.left_padding is not None:
                    dst_conv.left_padding = mx.array(src_conv.left_padding)
                if src_conv.lengths is not None:
                    dst_conv.lengths = mx.array(src_conv.lengths)
        elif hasattr(src, "update_and_fetch") and hasattr(dst, "update_and_fetch"):
            if getattr(src, "keys", None) is not None:
                k_new, v_new = _extract_recent_kv(src, n_tokens)
                dst.update_and_fetch(k_new, v_new)


def splice_inactive_orbit2_rows(
    orbit1_caches: list[Any],
    orbit2_caches: list[Any],
    prev_orbit2_convs: list[list[mx.array | None] | None],
    active_rows: list[bool],
    n_tokens: int,
) -> None:
    """Restore Pass-3 fixed-point KV & conv continuation on inactive (`T=3`) rows in mixed batches."""
    if all(active_rows) or n_tokens <= 0:
        return
    act_kv = mx.array(active_rows, dtype=mx.bool_)[:, None, None, None]
    act_cv = mx.array(active_rows, dtype=mx.bool_)[:, None, None]

    for src, dst, prev_dcs in zip(orbit1_caches, orbit2_caches, prev_orbit2_convs):
        if src is None or dst is None:
            continue
        src_kv = src[0] if isinstance(src, CacheList) else src
        dst_kv = dst[0] if isinstance(dst, CacheList) else dst
        if (
            src_kv is not None
            and dst_kv is not None
            and getattr(src_kv, "keys", None) is not None
            and getattr(dst_kv, "keys", None) is not None
            and not isinstance(dst_kv.keys, tuple)
        ):
            raw_end = getattr(dst_kv, "_idx", getattr(dst_kv, "offset", 0))
            end = (
                int(mx.max(raw_end).item())
                if isinstance(raw_end, mx.array)
                else int(raw_end)
            )
            start = end - n_tokens
            if start >= 0 and end <= dst_kv.keys.shape[2]:
                k_p3, v_p3 = _extract_recent_kv(src_kv, n_tokens)
                k_cur = dst_kv.keys[..., start:end, :]
                v_cur = dst_kv.values[..., start:end, :]
                dst_kv.keys[..., start:end, :] = mx.where(
                    act_kv, k_cur, k_p3.astype(k_cur.dtype)
                )
                dst_kv.values[..., start:end, :] = mx.where(
                    act_kv, v_cur, v_p3.astype(v_cur.dtype)
                )

        if (
            isinstance(src, CacheList)
            and isinstance(dst, CacheList)
            and isinstance(src[1], ArraysCache)
            and isinstance(dst[1], ArraysCache)
            and prev_dcs is not None
        ):
            src_conv, dst_conv = src[1], dst[1]
            # Both `src_conv` and `dst_conv` have already executed `.advance(n_tokens)` during
            # the forward pass, so adding `n_tokens` recovers each row's pre-step valid token count.
            pre_lengths = (
                dst_conv.lengths + n_tokens
                if dst_conv.lengths is not None
                else (
                    src_conv.lengths + n_tokens
                    if src_conv.lengths is not None
                    else None
                )
            )
            spliced_conv: list[mx.array | None] = []
            for sc, cur_dc, prev_dc in zip(src_conv.cache, dst_conv.cache, prev_dcs):
                if cur_dc is None or sc is None:
                    spliced_conv.append(cur_dc)
                elif (
                    prev_dc is not None
                    and prev_dc.ndim == 3
                    and sc.ndim == 3
                    and prev_dc.shape == sc.shape
                    and pre_lengths is not None
                ):
                    n_lags = int(prev_dc.shape[1])
                    m = mx.clip(pre_lengths, 0, min(n_lags, n_tokens))[:, None]
                    j = mx.arange(n_lags)[None, :]
                    pos = mx.where(j < (n_lags - m), j + m, n_lags + j)[..., None]
                    both = mx.concatenate([prev_dc, sc], axis=1)
                    fixed_dc = mx.take_along_axis(both, pos, axis=1)
                    spliced_conv.append(
                        mx.where(act_cv, cur_dc, fixed_dc.astype(cur_dc.dtype))
                    )
                elif (
                    prev_dc is not None
                    and prev_dc.ndim == 3
                    and sc.ndim == 3
                    and 0 < n_tokens < prev_dc.shape[1]
                    and sc.shape[1] >= n_tokens
                ):
                    fixed_dc = mx.concatenate(
                        [prev_dc[:, n_tokens:, :], sc[:, -n_tokens:, :]], axis=1
                    )
                    spliced_conv.append(
                        mx.where(act_cv, cur_dc, fixed_dc.astype(cur_dc.dtype))
                    )
                else:
                    spliced_conv.append(
                        mx.where(act_cv, cur_dc, sc.astype(cur_dc.dtype))
                    )
            dst_conv.cache = spliced_conv


class Orbit2HarmonicLoop(nn.Module):
    """Orbit-2 (`T = 6`) 0-LoRA harmonic sidecar with Period-3 boundary halting."""

    def __init__(
        self,
        text_args,
        meta: dict[str, Any],
        tensors: dict[str, mx.array],
        *,
        adaptive_override: bool | None = None,
        tau3_override: float | None = None,
        mode_override: str | None = None,
        latch_warmup_override: int | None = None,
        ema_alpha_override: float | None = None,
        hard_latch_steps_override: int | None = None,
    ):
        super().__init__()
        if not isinstance(meta, dict) or meta.get("format") != FORMAT:
            raise ValueError(f"Inkling-2 harmonic adapter format must be {FORMAT}")

        loop_cfg = text_args.loop_config
        if loop_cfg is None or int(loop_cfg.get("num_passes", 0)) != 3:
            raise ValueError(
                "Inkling-2 harmonic adapter requires a native T=3 looped model"
            )

        hidden_size = int(text_args.hidden_size)
        gate_rank = meta.get("gate_rank")
        if (
            meta.get("hidden_size") != hidden_size
            or type(gate_rank) is not int
            or gate_rank <= 0
        ):
            raise ValueError(
                "Inkling-2 harmonic adapter geometry does not match the model"
            )

        self.hidden_size = hidden_size
        self.gate_rank = gate_rank
        self.base_passes = 3
        self.total_passes = 6
        self.core_layer_count = int(loop_cfg["core_end"]) - int(loop_cfg["core_start"])
        self.non_core_layer_count = (
            int(text_args.num_hidden_layers) - self.core_layer_count
        )
        self.alpha_scale = float(meta.get("alpha_scale", 2.0))
        if not math.isfinite(self.alpha_scale):
            raise ValueError("Inkling-2 harmonic adapter alpha_scale must be finite")

        raw_mode = str(
            mode_override
            if mode_override is not None
            else meta.get("mode", "adaptive_fast")
        ).strip()
        mode = "adaptive_fast" if raw_mode == "adaptive" else raw_mode
        if mode not in VALID_HARMONIC_MODES:
            raise ValueError(
                f"Unsupported Inkling-2 harmonic mode {raw_mode!r}; expected one of {sorted(VALID_HARMONIC_MODES)}"
            )
        self.mode = mode
        self.phase_latch = mode == "phase_latch"
        adapt_meta = meta.get("adaptive_early_exit") or {}
        pl_meta = meta.get("phase_latch") or {}
        if adaptive_override is not None:
            adaptive = adaptive_override
        elif mode == "fixed_t6":
            adaptive = False
        elif self.phase_latch or mode_override in (
            "adaptive",
            "adaptive_fast",
            "adaptive_bal",
        ):
            adaptive = True
        else:
            adaptive = bool(adapt_meta.get("enabled", True))

        tau3: float | None = None
        if adaptive:
            if tau3_override is not None:
                tau3 = float(tau3_override)
            elif self.phase_latch:
                if "tau3_latch" in pl_meta:
                    tau3 = float(pl_meta["tau3_latch"])
                elif "tau3_bal" in adapt_meta:
                    tau3 = float(adapt_meta["tau3_bal"])
                elif "tau3_fast" in adapt_meta:
                    tau3 = float(adapt_meta["tau3_fast"])
                elif "tau3" in adapt_meta:
                    tau3 = float(adapt_meta["tau3"])
                else:
                    tau3 = DEFAULT_PHASE_LATCH_TAU3
            elif mode == "adaptive_bal" and "tau3_bal" in adapt_meta:
                tau3 = float(adapt_meta["tau3_bal"])
            elif "tau3_fast" in adapt_meta:
                tau3 = float(adapt_meta["tau3_fast"])
            elif "tau3" in adapt_meta:
                tau3 = float(adapt_meta["tau3"])
            if tau3 is None or not math.isfinite(tau3):
                raise ValueError(
                    "Inkling-2 adaptive Period-3 halting requires finite tau3"
                )

        self.adaptive = adaptive
        self.tau3 = tau3
        self.latch_warmup_tokens = int(
            latch_warmup_override
            if latch_warmup_override is not None
            else pl_meta.get("latch_warmup_tokens", DEFAULT_PHASE_LATCH_WARMUP)
        )
        self.ema_alpha = float(
            ema_alpha_override
            if ema_alpha_override is not None
            else pl_meta.get("ema_alpha", DEFAULT_PHASE_LATCH_EMA_ALPHA)
        )
        if not math.isfinite(self.ema_alpha) or not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError("Inkling-2 phase_latch ema_alpha must lie in (0, 1]")
        self.hard_latch_steps = int(
            hard_latch_steps_override
            if hard_latch_steps_override is not None
            else pl_meta.get("hard_latch_steps", DEFAULT_PHASE_LATCH_HARD_STEPS)
        )

        used = set()

        def req(key: str, expected_shape: tuple[int, ...]) -> mx.array:
            used.add(key)
            if key not in tensors:
                raise ValueError(f"Inkling-2 harmonic adapter missing tensor {key}")
            val = tensors[key]
            if val.shape != expected_shape:
                raise ValueError(
                    f"Inkling-2 harmonic adapter geometry: {key} has shape {val.shape}, expected {expected_shape}"
                )
            val_f = val.astype(mx.float32)
            if not mx.all(mx.isfinite(val_f)).item():
                raise ValueError(
                    f"Inkling-2 harmonic adapter tensor {key} contains non-finite values"
                )
            return val_f

        self.g_h = req("g_h", (1,))
        self.g_b = req("g_b", (1,))
        self.gate_h_down_t = req("gate_h_down.weight", (gate_rank, 2 * hidden_size)).T
        self.gate_h_up_t = req("gate_h_up.weight", (hidden_size, gate_rank)).T
        self.gate_h_up_bias = req("gate_h_up.bias", (hidden_size,))
        self.gate_b_down_t = req("gate_b_down.weight", (gate_rank, 2 * hidden_size)).T
        self.gate_b_up_t = req("gate_b_up.weight", (hidden_size, gate_rank)).T
        self.gate_b_up_bias = req("gate_b_up.bias", (hidden_size,))
        self.lora_h_down_t = req("lora_h_down.weight", (gate_rank, 3 * hidden_size)).T
        self.lora_h_up_t = req("lora_h_up.weight", (hidden_size, gate_rank)).T
        self.lora_b_down_t = req("lora_b_down.weight", (gate_rank, 3 * hidden_size)).T
        self.lora_b_up_t = req("lora_b_up.weight", (hidden_size, gate_rank)).T

        for key in sorted(set(tensors) - used):
            if not mx.any(tensors[key]).item():
                continue
            raise ValueError(f"Inkling-2 harmonic adapter has unsupported tensor {key}")

        self.reset_telemetry()

    def reset_telemetry(self) -> None:
        self._decode_tokens = 0
        self._decode_passes = 0
        self._pass_counts = {3: 0, 6: 0}
        self._latched_requests = 0

    def init_phase_state_prefill(
        self,
        batch_size: int,
        inputs: mx.array | None,
        state: PhaseLatchState | None,
        *,
        is_continuation: bool = False,
        left_padding: list[int] | None = None,
    ) -> PhaseLatchState:
        """Initialize or continue per-row phase_latch state from prefill/extend tokens."""
        if (
            (not is_continuation)
            or state is None
            or len(state.in_thinking) != batch_size
        ):
            state = PhaseLatchState(batch_size)
        tok_rows = inputs.tolist() if inputs is not None else None
        for r_i in range(batch_size):
            if tok_rows is not None and r_i < len(tok_rows):
                row_toks = [int(t) for t in tok_rows[r_i]]
                if (
                    (not is_continuation)
                    and left_padding is not None
                    and r_i < len(left_padding)
                ):
                    lp = max(0, int(left_padding[r_i]))
                    if lp < len(row_toks):
                        row_toks = row_toks[lp:]
                in_think = scan_phase_from_token_list(
                    row_toks,
                    prev_in_thinking=state.in_thinking[r_i],
                    is_continuation=is_continuation,
                )
            else:
                in_think = state.in_thinking[r_i] if is_continuation else False
            state.reset_row(r_i, in_thinking=in_think)
        return state

    def step_phase_latch_decode(
        self,
        state: PhaseLatchState,
        tok_ids: list[int | None],
        s3_row: list[float],
    ) -> list[bool]:
        """Advance per-row phase_latch state by one decode step and return active Orbit-2 mask."""
        active_rows: list[bool] = [False] * len(s3_row)
        warmup = self.latch_warmup_tokens
        alpha = self.ema_alpha
        hard_steps = self.hard_latch_steps
        tau3 = self.tau3

        for r_i, s3_val in enumerate(s3_row):
            tok = tok_ids[r_i] if r_i < len(tok_ids) else None
            if tok == THINK_ENTER_TOKEN_ID:
                state.reset_row(r_i, in_thinking=True)
            elif tok in THINK_EXIT_TOKEN_IDS:
                state.in_thinking[r_i] = False
                state.latched_orbit2[r_i] = False

            if state.in_thinking[r_i]:
                state.think_steps[r_i] += 1
                step = state.think_steps[r_i]
                s3_f = float(s3_val)
                ema = (
                    s3_f
                    if step == 1
                    else (1.0 - alpha) * state.ema_s3[r_i] + alpha * s3_f
                )
                state.ema_s3[r_i] = ema
                if (not state.latched_orbit2[r_i]) and step >= warmup:
                    if (tau3 is not None and ema > tau3) or (
                        hard_steps > 0 and step >= hard_steps
                    ):
                        state.latched_orbit2[r_i] = True
                        self._latched_requests += 1

            active_rows[r_i] = bool(
                state.in_thinking[r_i] and state.latched_orbit2[r_i]
            )
        return active_rows

    def record_decode_passes(self, passes_per_row: list[int]) -> None:
        for p in passes_per_row:
            self._decode_tokens += 1
            self._decode_passes += p
            self._pass_counts[p] = self._pass_counts.get(p, 0) + 1

    @property
    def telemetry(self) -> dict[str, Any]:
        toks = self._decode_tokens
        mean_r = (self._decode_passes / toks) if toks else 0.0
        return {
            "mode": self.mode,
            "phase_latch": self.phase_latch,
            "adaptive": self.adaptive,
            "tau3": self.tau3,
            "decode_tokens": toks,
            "mean_passes": mean_r,
            "mean_layers": (
                float(self.non_core_layer_count) + float(self.core_layer_count) * mean_r
            )
            if toks
            else 0.0,
            "pass_counts": dict(self._pass_counts),
            "pass_histogram": (
                {k: v / toks for k, v in sorted(self._pass_counts.items())}
                if toks
                else {3: 0.0, 6: 0.0}
            ),
            "latched_requests": self._latched_requests,
        }

    def mix_orbit2(
        self,
        h_orb1: mx.array,
        bs_orb1: mx.array,
        h_orb2: mx.array,
        bs_orb2: mx.array,
    ) -> tuple[mx.array, mx.array]:
        """Combine Orbit-1 `(h_orb1, b12_orb1)` and Orbit-2 `(h_orb2, b12_orb2)`."""
        h1 = h_orb1.astype(mx.float32)
        h2 = h_orb2.astype(mx.float32)
        b1 = bs_orb1[-1].astype(mx.float32)
        b2 = bs_orb2[-1].astype(mx.float32)

        dh = h2 - h1
        db = b2 - b1
        u1 = _rms_norm_unit(h1)
        ub1 = _rms_norm_unit(b1)
        udh = _rms_norm_unit(dh)
        udb = _rms_norm_unit(db)

        feat3 = mx.concatenate([u1, udh, udb], axis=-1)
        feat_gh = mx.concatenate([u1, udh], axis=-1)
        feat_gb = mx.concatenate([ub1, udb], axis=-1)

        ah = self.alpha_scale * mx.sigmoid(
            nn.silu(feat_gh @ self.gate_h_down_t) @ self.gate_h_up_t
            + self.gate_h_up_bias
        )
        ab = self.alpha_scale * mx.sigmoid(
            nn.silu(feat_gb @ self.gate_b_down_t) @ self.gate_b_up_t
            + self.gate_b_up_bias
        )
        lh = nn.silu(feat3 @ self.lora_h_down_t) @ self.lora_h_up_t
        lb = nn.silu(feat3 @ self.lora_b_down_t) @ self.lora_b_up_t

        h_out = (h1 + mx.tanh(self.g_h) * (ah * dh) + lh).astype(h_orb1.dtype)
        b12_out = (b1 + mx.tanh(self.g_b) * (ab * db) + lb).astype(bs_orb1.dtype)
        bs_out = mx.concatenate([bs_orb1[:-1], b12_out[None]], axis=0)
        return h_out, bs_out


def has_bundled_inkling2_harmonic(model_path: str | Path | None) -> bool:
    if not model_path:
        return False
    root = Path(model_path).expanduser()
    return (root / BUNDLED_ADAPTER_MANIFEST).is_file() and (
        root / BUNDLED_ADAPTER_WEIGHTS
    ).is_file()


def load_inkling2_harmonic_adapter(
    model,
    source: str | Path,
    *,
    adaptive: bool | None = None,
    tau3: float | None = None,
    mode: str | None = None,
    latch_warmup_tokens: int | None = None,
    ema_alpha: float | None = None,
    hard_latch_steps: int | None = None,
) -> Orbit2HarmonicLoop:
    """Attach an ``Orbit2HarmonicLoop`` sidecar to an Inkling-2 ``Model``."""
    lm = model.model.language_model if hasattr(model, "model") else model
    path = Path(source).expanduser()
    manifest = json.loads((path / BUNDLED_ADAPTER_MANIFEST).read_text())
    weights = mx.load(str(path / BUNDLED_ADAPTER_WEIGHTS))
    loop = Orbit2HarmonicLoop(
        lm.args,
        manifest,
        weights,
        adaptive_override=adaptive,
        tau3_override=tau3,
        mode_override=mode,
        latch_warmup_override=latch_warmup_tokens,
        ema_alpha_override=ema_alpha,
        hard_latch_steps_override=hard_latch_steps,
    )
    mx.eval(loop.parameters())
    lm.harmonic_loop = loop
    return loop


def generate_with_harmonic_cascade(
    model,
    tokenizer,
    prompt: str | list[int],
    *,
    max_tokens: int = 8192,
    stage2_mode: str = "phase_latch",
    return_cascade_info: bool = False,
    step_generate_fn=None,
    **generate_kwargs,
):
    """Zero-label two-stage trapping-set harmonic cascade (`Orbit-1 -> Stage-2`).

    Stage 1 runs stock `Orbit-1` (`T = 3`, `48` layer visits). If generation stops
    naturally before ``max_tokens`` (`finish_reason == "stop"`), Stage 1's output
    is returned immediately. Only runtime-truncated trajectories (`finish_reason ==
    "length"`) escalate to Stage 2 (``stage2_mode``, default ``"phase_latch"``).
    """
    lm = model.model.language_model if hasattr(model, "model") else model
    loop: Orbit2HarmonicLoop | None = getattr(lm, "harmonic_loop", None)
    if loop is None:
        raise ValueError(
            "generate_with_harmonic_cascade requires an attached Orbit2HarmonicLoop sidecar"
        )
    norm_stage2 = "adaptive_fast" if stage2_mode == "adaptive" else stage2_mode
    if norm_stage2 not in VALID_HARMONIC_MODES:
        raise ValueError(
            f"Unsupported stage2_mode {stage2_mode!r}; expected one of {sorted(VALID_HARMONIC_MODES)}"
        )
    stage2_mode = norm_stage2
    if "prompt_cache" in generate_kwargs:
        raise ValueError(
            "generate_with_harmonic_cascade manages Stage-1 and Stage-2 caches internally and does not accept prompt_cache"
        )

    if step_generate_fn is None:
        from mlx_lm import stream_generate as _default_stream_generate

        runner = _default_stream_generate
    else:
        runner = step_generate_fn

    def _run_stage() -> tuple[str, int, str]:
        pieces: list[str] = []
        n_tok = 0
        finish = "stop"
        last_resp = None
        for resp in runner(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            **generate_kwargs,
        ):
            pieces.append(getattr(resp, "text", ""))
            n_tok += 1
            last_resp = resp
        raw_finish = (
            getattr(last_resp, "finish_reason", None) if last_resp is not None else None
        )
        if raw_finish == "length" or (raw_finish is None and n_tok >= max_tokens):
            finish = "length"
        return "".join(pieces), n_tok, finish

    orig_mode = loop.mode
    orig_phase_latch = loop.phase_latch
    orig_adaptive = loop.adaptive
    orig_tau3 = loop.tau3
    try:
        lm.harmonic_loop = None
        text1, n1, fin1 = _run_stage()
        if fin1 != "length":
            info = {"escalated": False, "stage": 1, "tokens": n1, "finish_reason": fin1}
            return (text1, info) if return_cascade_info else text1

        lm.harmonic_loop = loop
        loop.mode = stage2_mode
        loop.phase_latch = stage2_mode == "phase_latch"
        if stage2_mode == "fixed_t6":
            loop.adaptive = False
        else:
            loop.adaptive = True
            if loop.tau3 is None:
                loop.tau3 = DEFAULT_PHASE_LATCH_TAU3
        text2, n2, fin2 = _run_stage()
        info = {
            "escalated": True,
            "stage": 2,
            "stage1_tokens": n1,
            "tokens": n2,
            "finish_reason": fin2,
            "stage2_mode": stage2_mode,
        }
        return (text2, info) if return_cascade_info else text2
    finally:
        lm.harmonic_loop = loop
        loop.mode = orig_mode
        loop.phase_latch = orig_phase_latch
        loop.adaptive = orig_adaptive
        loop.tau3 = orig_tau3
