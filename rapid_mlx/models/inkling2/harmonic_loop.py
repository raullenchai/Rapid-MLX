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
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache

FORMAT = "rapid_mlx_inkling2_harmonic_v1"
BUNDLED_ADAPTER_MANIFEST = "inkling2_harmonic_adapter.json"
BUNDLED_ADAPTER_WEIGHTS = "inkling2_harmonic_adapter.safetensors"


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
            mx.concatenate([k_tail, _slice_kv_tensor_or_quant(keys, kv, 0, idx)], axis=2),
            mx.concatenate([v_tail, _slice_kv_tensor_or_quant(values, kv, 0, idx)], axis=2),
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
                new_conv_cache = []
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
                            mx.concatenate([dc[:, n_tokens:, :], sc[:, -n_tokens:, :]], axis=1)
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
    ):
        super().__init__()
        if not isinstance(meta, dict) or meta.get("format") != FORMAT:
            raise ValueError(f"Inkling-2 harmonic adapter format must be {FORMAT}")

        loop_cfg = text_args.loop_config
        if loop_cfg is None or int(loop_cfg.get("num_passes", 0)) != 3:
            raise ValueError("Inkling-2 harmonic adapter requires a native T=3 looped model")

        hidden_size = int(text_args.hidden_size)
        gate_rank = meta.get("gate_rank")
        if (
            meta.get("hidden_size") != hidden_size
            or type(gate_rank) is not int
            or gate_rank <= 0
        ):
            raise ValueError("Inkling-2 harmonic adapter geometry does not match the model")

        self.hidden_size = hidden_size
        self.gate_rank = gate_rank
        self.base_passes = 3
        self.total_passes = 6
        self.core_layer_count = int(loop_cfg["core_end"]) - int(loop_cfg["core_start"])
        self.non_core_layer_count = int(text_args.num_hidden_layers) - self.core_layer_count
        self.alpha_scale = float(meta.get("alpha_scale", 2.0))

        mode = mode_override if mode_override is not None else meta.get("mode", "adaptive_fast")
        adapt_meta = meta.get("adaptive_early_exit") or {}
        if adaptive_override is not None:
            adaptive = adaptive_override
        elif mode == "fixed_t6":
            adaptive = False
        else:
            adaptive = bool(adapt_meta.get("enabled", True))

        tau3: float | None = None
        if adaptive:
            if tau3_override is not None:
                tau3 = float(tau3_override)
            elif mode == "adaptive_bal" and "tau3_bal" in adapt_meta:
                tau3 = float(adapt_meta["tau3_bal"])
            elif "tau3_fast" in adapt_meta:
                tau3 = float(adapt_meta["tau3_fast"])
            elif "tau3" in adapt_meta:
                tau3 = float(adapt_meta["tau3"])
            if tau3 is None or math.isnan(tau3):
                raise ValueError("Inkling-2 adaptive Period-3 halting requires finite tau3")

        self.adaptive = adaptive
        self.tau3 = tau3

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
            return val.astype(mx.float32)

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
    )
    mx.eval(loop.parameters())
    lm.harmonic_loop = loop
    return loop
