"""Gated workspace recurrence for MLX Qwen4-Exp loop adapters.

Supports both multi-pass caches (one cache slot per core pass) and ``commit_p1``
(1x-memory Pass-1 Anchor Cache Commit) with optional zero-parameter 4-stream HC
pairwise unit-residual syndrome early-exit.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

try:
    import mlx.core as mx
    import mlx.nn as nn

    from .. import _mlx_compat as _mlx_compat

    _mlx_compat.install()
    from mlx_lm.models.cache import (
        BatchKVCache,
        CacheList,
        KVCache,
        create_attention_mask,
        create_causal_mask,
    )

    from .qwen4_exp_cache import QSAIndexCache, Qwen4ExpStateCache

    _BaseModule: type = nn.Module
except ImportError:  # pragma: no cover - non-MLX Linux CI imports metadata helpers
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    create_attention_mask = create_causal_mask = None  # type: ignore[assignment]
    BatchKVCache = CacheList = KVCache = QSAIndexCache = Qwen4ExpStateCache = None  # type: ignore[assignment,misc]
    _BaseModule = object

FORMAT = "mlx_serve_looped_qwen4_exp_v1"
DEFAULT_REPO = "sliderforthewin/Looped-Qwen4-35B-A3B"
CACHE_POLICIES = frozenset({"multi_pass", "commit_p1"})
BUNDLED_ADAPTER_MANIFEST = "loop_adapter_mlx.json"
BUNDLED_ADAPTER_WEIGHTS = "loop_adapter_mlx.safetensors"


class _ShadowKVCache:
    """Zero-allocation read-only shadow view over a Pass-1 committed KVCache/BatchKVCache.

    Pass 1 writes positions ``[pre_idx : pre_idx + T]`` without modifying any
    historical entry ``< pre_idx``. Passes 2+ read ``[:pre_idx]`` from the live
    cache and concatenate only the current pass's ``(keys, values)``, avoiding
    both buffer duplication during Pass 1 and in-place mutation of Pass-1 state.
    """

    def __init__(
        self,
        live_kv: Any,
        pre_idx: int,
        pre_offset: Any,
        left_padding: Any = None,
    ):
        self._live_kv = live_kv
        self._idx = pre_idx
        self.offset = (
            mx.array(pre_offset) if isinstance(pre_offset, mx.array) else pre_offset
        )
        self.left_padding = None if left_padding is None else mx.array(left_padding)
        if pre_idx == 0 or live_kv.keys is None or live_kv.values is None:
            self.keys = None
            self.values = None
        else:
            self.keys = live_kv.keys[..., :pre_idx, :]
            self.values = live_kv.values[..., :pre_idx, :]

    def size(self) -> int:
        return self._idx

    def empty(self) -> bool:
        return self.keys is None

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)

    @property
    def state(self) -> Any:
        if self.left_padding is not None:
            return self.keys, self.values, self.offset, self.left_padding
        return self.keys, self.values

    def make_mask(
        self,
        num_tokens: int,
        return_array: bool = False,
        window_size: int | None = None,
        **kwargs: Any,
    ) -> Any:
        if self.left_padding is not None:
            return create_causal_mask(
                num_tokens,
                offset=self._idx,
                left_padding=self.left_padding,
                window_size=window_size,
                **kwargs,
            )
        return create_attention_mask(
            num_tokens, self._idx, return_array=return_array, window_size=window_size
        )

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        prev = self._idx
        step_len = int(keys.shape[2])
        self._idx = prev + step_len
        self.offset = self.offset + step_len
        if prev == 0 or self._live_kv.keys is None or self._live_kv.values is None:
            self.keys = keys
            self.values = values
        else:
            self.keys = mx.concatenate(
                [self._live_kv.keys[..., :prev, :], keys], axis=2
            )
            self.values = mx.concatenate(
                [self._live_kv.values[..., :prev, :], values], axis=2
            )
        return self.keys, self.values


def snapshot_core_cache(layer_cache: Any) -> Any:
    """Capture a lightweight pre-Pass-1 snapshot for ``commit_p1`` rollback."""
    if layer_cache is None:
        return None
    if isinstance(layer_cache, Qwen4ExpStateCache):
        return (
            "state",
            [None if x is None else mx.array(x) for x in layer_cache.cache],
            (
                None
                if layer_cache.left_padding is None
                else mx.array(layer_cache.left_padding)
            ),
            None if layer_cache.lengths is None else mx.array(layer_cache.lengths),
        )
    if isinstance(layer_cache, CacheList):
        kv, idx = layer_cache[0], layer_cache[1]
        if type(kv) in (KVCache, BatchKVCache) and not hasattr(kv, "bits"):
            pre_idx = int(getattr(kv, "_idx", kv.offset))
            pre_offset = (
                mx.array(kv.offset)
                if isinstance(kv.offset, mx.array)
                else int(kv.offset)
            )
            lp = (
                None
                if getattr(kv, "left_padding", None) is None
                else mx.array(kv.left_padding)
            )
            kv_snap: Any = ("kv_view", kv, pre_idx, pre_offset, lp)
        else:
            # QuantizedKVCache / RotatingKVCache / custom cache fallback.
            kv_snap = (
                "kv_clone",
                kv,
                None if getattr(kv, "keys", None) is None else _clone_kv_buf(kv.keys),
                (
                    None
                    if getattr(kv, "values", None) is None
                    else _clone_kv_buf(kv.values)
                ),
                mx.array(kv.offset) if isinstance(kv.offset, mx.array) else kv.offset,
                getattr(kv, "_idx", None),
                (
                    None
                    if getattr(kv, "left_padding", None) is None
                    else mx.array(kv.left_padding)
                ),
                getattr(kv, "_offset", None),
                getattr(kv, "rotated", None),
                (
                    None
                    if getattr(kv, "_lengths", None) is None
                    else mx.array(kv._lengths)
                ),
                (
                    None
                    if getattr(kv, "_right_padding", None) is None
                    else mx.array(kv._right_padding)
                    if isinstance(kv._right_padding, mx.array)
                    else list(kv._right_padding)
                ),
            )
        idx_snap = (
            idx.compress_ratio,
            [None if x is None else mx.array(x) for x in idx.cache],
            list(idx._offsets),
            list(idx._compressed_counts),
            list(idx._pending_left_padding),
            None if idx.left_padding is None else mx.array(idx.left_padding),
            None if idx.lengths is None else mx.array(idx.lengths),
            None if idx._valid_until is None else list(idx._valid_until),
            None if idx._right_padding is None else list(idx._right_padding),
        )
        return ("qsa", kv_snap, idx_snap)
    raise TypeError(f"Unsupported core cache type for commit_p1: {type(layer_cache)}")


def _clone_kv_buf(buf: Any) -> Any:
    if isinstance(buf, tuple):
        return tuple(mx.array(x) for x in buf)
    return mx.array(buf)


def make_shadow_core_cache(snap: Any) -> Any:
    """Materialize a disposable shadow cache from a ``snapshot_core_cache`` handle."""
    if snap is None:
        return None
    kind = snap[0]
    if kind == "state":
        _, arrs, lp, lengths = snap
        shadow = Qwen4ExpStateCache(size=len(arrs))
        shadow.cache = [None if x is None else mx.array(x) for x in arrs]
        shadow.left_padding = None if lp is None else mx.array(lp)
        shadow.lengths = None if lengths is None else mx.array(lengths)
        return shadow
    if kind == "qsa":
        _, kv_snap, idx_snap = snap
        if kv_snap[0] == "kv_view":
            _, live_kv, pre_idx, pre_offset, lp = kv_snap
            shadow_kv: Any = _ShadowKVCache(live_kv, pre_idx, pre_offset, lp)
        else:
            (
                _,
                live_kv,
                k,
                v,
                off,
                idx_val,
                lp,
                rot_off,
                rotated,
                rot_lengths,
                right_pad,
            ) = kv_snap
            kv_cls = type(live_kv)
            if hasattr(live_kv, "bits"):
                shadow_kv = kv_cls(group_size=live_kv.group_size, bits=live_kv.bits)
            elif hasattr(live_kv, "max_size"):
                if lp is not None:
                    shadow_kv = kv_cls(live_kv.max_size, lp.tolist())
                else:
                    shadow_kv = kv_cls(
                        live_kv.max_size, keep=getattr(live_kv, "keep", 0)
                    )
            elif lp is not None:
                shadow_kv = kv_cls(lp.tolist())
            else:
                shadow_kv = kv_cls()
            shadow_kv.keys = None if k is None else _clone_kv_buf(k)
            shadow_kv.values = None if v is None else _clone_kv_buf(v)
            shadow_kv.offset = mx.array(off) if isinstance(off, mx.array) else off
            if idx_val is not None:
                shadow_kv._idx = idx_val
            if lp is not None:
                shadow_kv.left_padding = mx.array(lp)
            if rot_off is not None:
                shadow_kv._offset = rot_off
            if rotated is not None:
                shadow_kv.rotated = rotated
            if rot_lengths is not None:
                shadow_kv._lengths = mx.array(rot_lengths)
            if right_pad is not None:
                shadow_kv._right_padding = (
                    mx.array(right_pad)
                    if isinstance(right_pad, mx.array)
                    else list(right_pad)
                )
        (cr, arrs, offs, ccounts, plp, lp, lengths, vu, rp) = idx_snap
        shadow_idx = QSAIndexCache(cr)
        shadow_idx.cache = [None if x is None else mx.array(x) for x in arrs]
        shadow_idx._offsets = list(offs)
        shadow_idx._compressed_counts = list(ccounts)
        shadow_idx._pending_left_padding = list(plp)
        shadow_idx.left_padding = None if lp is None else mx.array(lp)
        shadow_idx.lengths = None if lengths is None else mx.array(lengths)
        shadow_idx._valid_until = None if vu is None else list(vu)
        shadow_idx._right_padding = None if rp is None else list(rp)
        return CacheList(shadow_kv, shadow_idx)
    raise ValueError(f"Unknown core cache snapshot kind: {kind}")


def compute_hc_syndrome(hidden_states: mx.array, hc_count: int) -> mx.array:
    """Zero-parameter 4-stream HC pairwise unit-residual syndrome.

    Given ``hidden_states`` of shape ``[B, T, H * D]``, unit-normalizes each
    stream ``u_a = z_a / sqrt(||z_a||_2^2 + 1e-12)`` in ``float32`` and returns
    ``(1 / H) * sum_{a < b} ||u_a - u_b||_2^2 = H - ||sum_a u_a||_2^2 / H``
    of shape ``[B, T]``. Orthogonal streams yield ``H - 1`` (``3.0`` for
    ``H = 4``); identical streams yield ``0.0``.
    """
    batch, length, width = hidden_states.shape
    head_dim = width // hc_count
    streams = hidden_states.astype(mx.float32).reshape(
        batch, length, hc_count, head_dim
    )
    inv_norm = mx.rsqrt(mx.sum(mx.square(streams), axis=-1, keepdims=True) + 1e-12)
    unit = streams * inv_norm
    summed = mx.sum(unit, axis=-2)
    return float(hc_count) - mx.sum(mx.square(summed), axis=-1) / float(hc_count)


class Qwen4Loop(_BaseModule):
    def __init__(
        self,
        args,
        num_passes,
        meta,
        tensors,
        *,
        cache_policy_override: str | None = None,
        syndrome_early_exit_override: bool | None = None,
        syndrome_taus_override: tuple[float, ...] | None = None,
    ):
        if mx is None:  # pragma: no cover - non-MLX Linux CI guard
            raise ImportError("mlx is required for Qwen4Loop")
        super().__init__()
        if not isinstance(meta, dict) or meta.get("format") != FORMAT:
            raise ValueError(f"Qwen4 loop adapter format must be {FORMAT}")
        if meta.get("num_passes") != num_passes or num_passes < 2:
            raise ValueError(
                f"Qwen4 loop adapter num_passes must match --loop {num_passes}"
            )
        if meta.get("loop_cd_omega", 0) != 0:
            raise ValueError("Qwen4 loop adapter requires loop_cd_omega=0")
        modes = (meta.get("mixer_source"), meta.get("s_hat_mode"))
        if modes != ("core_exit", "rms_match"):
            raise ValueError(
                "Qwen4 loop adapter requires core_exit and rms_match modes"
            )

        start, end = meta.get("core_start"), meta.get("core_end")
        mixers = meta.get("mixer_layers")
        shape = (args.hc_count, args.hidden_size)
        if (
            (meta.get("hc_count"), meta.get("hidden_size")) != shape
            or type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= args.num_hidden_layers
            or not isinstance(mixers, list)
            or any(type(i) is not int or not start <= i < end for i in mixers)
            or len(set(mixers)) != len(mixers)
        ):
            raise ValueError("Qwen4 loop adapter geometry does not match the model")
        self.core = range(start, end)
        self.extra_passes = num_passes - 1
        self.num_passes = num_passes
        self.hc_count = args.hc_count
        self.hidden_size = args.hidden_size
        self.delta_rms_match = meta.get("delta_rms_match", False)
        if type(self.delta_rms_match) is not bool:
            raise ValueError("Qwen4 loop adapter delta_rms_match must be a boolean")

        policy = (
            cache_policy_override
            if cache_policy_override is not None
            else meta.get("cache_policy", "multi_pass")
        )
        if policy == "commit_p1_1x_anchor":
            policy = "commit_p1"
        if policy not in CACHE_POLICIES:
            raise ValueError(
                f"Qwen4 loop adapter cache_policy must be one of {sorted(CACHE_POLICIES)}"
            )
        self.cache_policy: str = policy

        syndrome_meta = meta.get("syndrome_early_exit")
        if syndrome_meta is not None and not isinstance(syndrome_meta, dict):
            raise ValueError("Qwen4 loop adapter syndrome_early_exit must be a dict")
        enabled = (
            syndrome_early_exit_override
            if syndrome_early_exit_override is not None
            else bool((syndrome_meta or {}).get("enabled", False))
        )
        taus: tuple[float, ...] = ()
        if syndrome_taus_override is not None:
            taus = tuple(float(x) for x in syndrome_taus_override)
        elif syndrome_meta:
            if "taus" in syndrome_meta:
                taus = tuple(float(x) for x in syndrome_meta["taus"])
            else:
                parsed = []
                for pass_idx in range(1, num_passes):
                    key = f"tau_p{pass_idx}"
                    if key in syndrome_meta:
                        parsed.append(float(syndrome_meta[key]))
                taus = tuple(parsed)
        if enabled:
            if self.cache_policy != "commit_p1":
                raise ValueError(
                    "Qwen4 loop syndrome_early_exit requires cache_policy='commit_p1'"
                )
            if len(taus) < self.extra_passes or any(math.isnan(t) for t in taus):
                raise ValueError(
                    f"Qwen4 loop syndrome_early_exit requires {self.extra_passes} non-NaN thresholds"
                )
        self.syndrome_early_exit: bool = enabled
        self.syndrome_taus: tuple[float, ...] = (
            taus[: self.extra_passes] if enabled else ()
        )
        self.reset_telemetry()

        suffix = "_tanh" if self.delta_rms_match else ""
        # Some compact exports store already tanh-folded gates under unsuffixed
        # names while setting gate_folded=True + delta_rms_match=True.
        gate_folded = bool(meta.get("gate_folded", False))
        if gate_folded and self.delta_rms_match:
            suffix = ""
        width = shape[0] * shape[1]

        used = set()

        def tensor(key, expected_shape=None):
            used.add(key)
            if key not in tensors:
                raise ValueError(f"Qwen4 loop adapter missing tensor {key}")
            value = tensors[key]
            if expected_shape is not None and value.shape != expected_shape:
                raise ValueError(
                    f"Qwen4 loop adapter geometry: {key} has shape {value.shape}, expected {expected_shape}"
                )
            return value.astype(mx.float32)

        def vector(key):
            return tensor(key, shape).reshape(-1)

        def projection(prefix, input_width):
            first = tensor(f"{prefix}_a_t")
            if first.ndim != 2 or first.shape[0] != input_width or first.shape[1] == 0:
                raise ValueError(f"Qwen4 loop adapter geometry: invalid {prefix}_a_t")
            return [first, tensor(f"{prefix}_b_t", (first.shape[1], width))]

        self.entry = projection("workspace_entry.entry", 2 * width)
        self.norm_a = vector("workspace_entry.norm_a.weight")
        self.norm_s = vector("workspace_entry.norm_s.weight")
        self.mixer_weights = {
            str(i): [
                *projection(f"mixer.{i}.mix", width),
                vector(f"mixer.{i}.norm.weight"),
            ]
            for i in mixers
        }

        def gates(prefix, *names):
            return [vector(f"{prefix}.{name}") for name in names]

        self.entry_gates = [
            gates(f"pass.{p}.workspace_entry", "gs_tanh", f"gm{suffix}")
            for p in range(1, num_passes)
        ]
        self.mixer_gates = [
            {
                str(i): gates(
                    f"pass.{p}.mixer.{i}", f"gamma{suffix}", f"one_plus_dkappa{suffix}"
                )
                for i in mixers
            }
            for p in range(1, num_passes)
        ]
        # Packs ship both raw and tanh-folded gates; the unused form of a gate
        # we consumed is redundant. Anything else (e.g. layer LoRAs or gates
        # for passes/layers outside the manifest) changes the reference math,
        # so only all-zero extras are safe.
        for key in sorted(set(tensors) - used):
            match = _RAW_GATE.fullmatch(key)
            if match and (match[1] + ("" if match[2] else "_tanh") in used):
                continue
            if not mx.any(tensors[key]).item():
                continue
            raise ValueError(f"Qwen4 loop adapter has unsupported tensor {key}")

    def reset_telemetry(self) -> None:
        self._decode_tokens = 0
        self._decode_passes = 0
        self._pass_counts = [0] * self.num_passes

    def record_decode_passes(self, passes_per_row: list[int]) -> None:
        for count in passes_per_row:
            self._decode_tokens += 1
            self._decode_passes += count
            if 1 <= count <= self.num_passes:
                self._pass_counts[count - 1] += 1

    @property
    def telemetry(self) -> dict[str, Any]:
        tokens = self._decode_tokens
        return {
            "cache_policy": self.cache_policy,
            "syndrome_early_exit": self.syndrome_early_exit,
            "decode_tokens": tokens,
            "mean_passes": (self._decode_passes / tokens) if tokens else 0.0,
            "pass_counts": list(self._pass_counts),
            "pass_histogram": (
                [c / tokens for c in self._pass_counts]
                if tokens
                else [0.0] * self.num_passes
            ),
        }

    def syndrome(self, hidden_states: mx.array) -> mx.array:
        return compute_hc_syndrome(hidden_states, self.hc_count)

    def _group(self, x):
        return x.reshape(*x.shape[:-1], -1, self.hidden_size)

    def _rms(self, x):
        return mx.sqrt(
            mx.mean(mx.square(self._group(x)), axis=-1, keepdims=True) + 1e-6
        )

    def _scale(self, x, scale):
        return (self._group(x) * scale).reshape(x.shape)

    def _norm(self, x, weight):
        return self._scale(x, 1 / self._rms(x)) * weight

    def _match(self, delta, rms):
        return (
            self._scale(delta, rms / self._rms(delta))
            if self.delta_rms_match
            else delta
        )

    def workspace_entry(self, anchor, previous, pass_index):
        a, s = anchor.astype(mx.float32), previous.astype(mx.float32)
        ns, na = self._norm(s, self.norm_s), self._norm(a, self.norm_a)
        rms = self._rms(a)
        first, second = self.entry
        delta = (mx.concatenate([ns, na], axis=-1) @ first) @ second
        gs, gm = self.entry_gates[pass_index]
        out = a + gs * (self._scale(ns, rms) - a) + gm * self._match(delta, rms)
        return out.astype(anchor.dtype)

    def mix(self, hidden, previous, pass_index, layer_index):
        weights = self.mixer_weights.get(str(layer_index))
        if weights is None:
            return hidden
        x, prev = hidden.astype(mx.float32), previous.astype(mx.float32)
        first, second, weight = weights
        gamma, gain = self.mixer_gates[pass_index][str(layer_index)]
        delta = (self._norm(prev, weight) @ first) @ second
        return (x * gain + gamma * self._match(delta, self._rms(x))).astype(
            hidden.dtype
        )


_RAW_GATE = re.compile(
    r"(pass\.\d+\.(?:workspace_entry\.gm|mixer\.\d+\.(?:gamma|one_plus_dkappa)))(_tanh)?"
)
LOOP_MODEL_TYPES = frozenset({"qwen4_exp", "qwen4_moe", "qwen4_moe_text"})


def has_bundled_loop_adapter(
    model_path: str | Path | None, *, require_weights: bool = True
) -> bool:
    if not model_path:
        return False
    root = Path(model_path).expanduser()
    if not (root / BUNDLED_ADAPTER_MANIFEST).is_file():
        return False
    return not require_weights or (root / BUNDLED_ADAPTER_WEIGHTS).is_file()


def read_bundled_loop_passes(
    model_path: str | Path | None, *, require_weights: bool = True
) -> int | None:
    if not has_bundled_loop_adapter(model_path, require_weights=require_weights):
        return None
    try:
        manifest = json.loads(
            (Path(str(model_path)).expanduser() / BUNDLED_ADAPTER_MANIFEST).read_text()
        )
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    passes = manifest.get("num_passes")
    return passes if type(passes) is int and passes >= 2 else None


def load_loop_adapter(
    model,
    num_passes,
    source=None,
    *,
    cache_policy: str | None = None,
    syndrome_early_exit: bool | None = None,
    syndrome_taus: tuple[float, ...] | None = None,
):
    if mx is None:  # pragma: no cover - non-MLX Linux CI guard
        raise ImportError("mlx is required for load_loop_adapter")
    if getattr(model, "model_type", None) not in LOOP_MODEL_TYPES:
        raise ValueError("--loop requires a qwen4_exp model")
    path = Path(source).expanduser() if source else None
    if (
        path is None
        or not path.is_dir()
        or not (path / BUNDLED_ADAPTER_WEIGHTS).is_file()
    ):
        from ..model_aliases import (
            resolve_hub_model,
            resolve_revision,
            resolve_subfolder,
        )
        from ..model_downloads import snapshot_download

        if source and path is not None and path.is_dir():
            raise FileNotFoundError(
                f"Qwen4 loop adapter weights missing in local directory: {path}"
            )
        raw_source = source or f"{DEFAULT_REPO}:mlx/default_t{num_passes}"
        repo_part, has_colon, subdir = raw_source.partition(":")
        repo = resolve_hub_model(repo_part)
        revision = resolve_revision(repo_part)
        if not has_colon:
            subdir = resolve_subfolder(repo_part) or ""
        if Path(subdir).is_absolute() or ".." in Path(subdir).parts:
            raise ValueError("--loop-adapter requires a relative Hub subdirectory")
        prefix = f"{subdir.rstrip('/')}/" if subdir else ""
        patterns = [f"{prefix}*"] if prefix else ["loop_adapter_mlx.*"]
        dl_kwargs = {"revision": revision} if revision else {}
        path = (
            Path(snapshot_download(repo, allow_patterns=patterns, **dl_kwargs)) / prefix
        )
    manifest = json.loads((path / BUNDLED_ADAPTER_MANIFEST).read_text())
    weights = mx.load(str(path / BUNDLED_ADAPTER_WEIGHTS))
    loop = Qwen4Loop(
        model.model.args,
        num_passes,
        manifest,
        weights,
        cache_policy_override=cache_policy,
        syndrome_early_exit_override=syndrome_early_exit,
        syndrome_taus_override=syndrome_taus,
    )
    mx.eval(loop.parameters())
    layer_types = model.model.args.layer_types
    if loop.cache_policy == "commit_p1":
        cache_types = list(layer_types)
    else:
        cache_types = (
            layer_types
            + layer_types[loop.core.start : loop.core.stop] * loop.extra_passes
        )
    model._loop_cache_config = {
        **vars(model.model.args),
        **model.args.text_config,
        "layer_types": cache_types,
        "num_hidden_layers": len(cache_types),
    }
    model.model.loop = loop
