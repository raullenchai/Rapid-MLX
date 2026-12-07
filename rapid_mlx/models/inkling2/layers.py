# Copyright © 2026 Apple Inc.
# SPDX-License-Identifier: MIT

import math
import os
import threading
from functools import partial, wraps
from operator import attrgetter, eq, getitem, is_
from types import SimpleNamespace
from typing import Any, cast

import mlx.core as mx
from mlx import nn
from mlx.nn.layers.distributed import sum_gradients

from ... import _mlx_compat as _mlx_compat

_mlx_compat.install()

from mlx_lm.models.cache import BatchRotatingKVCache, RotatingKVCache

from rapid_mlx.models.inkling2 import prefill_norm as pn
from rapid_mlx.models.inkling2.compat import (
    SwitchLinear,
    _gather_sort,
    _scatter_unsort,
    expert_routing,
    scalar,
)
from rapid_mlx.models.inkling2.config import TextArgs
from rapid_mlx.models.inkling2.kernels import (
    _expert_conv_residual_ready,
    attend_clip_decode,
    attention_mask_decode,
    depth_attention,
    expert_conv_residual_decode,
    loop_message_bf16_decode,
    message_mix_decode,
    message_norm_decode,
    relative_attention,
    route_topk_decode,
    route_weights_decode,
    short_convolution_decode,
    static_short_convolution_prefill,
)
from rapid_mlx.models.inkling2.visit_norm import visit_norm_decode

__all__ = [
    "Attention",
    "BlockAttentionResidual",
    "DecoderLayer",
    "DynamicShortConvolution",
    "Experts",
    "FullAttention",
    "FullDecoderLayer",
    "L2Clip",
    "MessageGate",
    "MessageInput",
    "RelativeLogits",
    "ScaledL2Clip",
    "ShortConvolution",
    "SlidingAttention",
    "SlidingDecoderLayer",
    "SoftcappedSwiGLU",
    "SparseMoeBlock",
    "TopKRouter",
    "unweighted_rms_norm",
]


_PACK_ATTRS = (
    "_decode_pack_query",
    "_decode_pack_kv",
    "_decode_pack_k",
    "_decode_pack_v",
)


def _build_decode_watch(layer):
    owners, keys, vals, containers, lens = [], [], [], [], []
    seen = set()

    def walk(obj):
        if isinstance(obj, SimpleNamespace):
            obj = vars(obj)
        if not isinstance(obj, (dict, list, tuple)) or id(obj) in seen:
            return
        seen.add(id(obj))
        containers.append(obj)
        lens.append(len(obj))
        items = obj.items() if isinstance(obj, dict) else enumerate(obj)
        for key, value in items:
            if isinstance(key, str) and key.startswith("_"):
                continue
            owners.append(obj)
            keys.append(key)
            vals.append(value)
            walk(value)

    walk(layer)
    packs = tuple(getattr(layer.self_attn, a, None) for a in _PACK_ATTRS)
    for pack in packs:
        if isinstance(pack, tuple) and len(pack) >= 3 and isinstance(pack[2], dict):
            walk(pack[2])
    return (
        tuple(owners),
        tuple(keys),
        tuple(vals),
        tuple(containers),
        tuple(lens),
        packs,
    )


def _watch_unchanged(watch, attn) -> bool:
    owners, keys, vals, containers, lens, packs = watch
    try:
        return (
            all(map(is_, vals, map(getitem, owners, keys)))
            and all(map(eq, lens, map(len, containers)))
            and all(getattr(attn, a, None) is p for a, p in zip(_PACK_ATTRS, packs))
        )
    except (KeyError, IndexError, TypeError):
        return False


_DECODE_PACK_LOCK = threading.RLock()
_ROUTER_SCORE_EPS = 1e-20
_DECODE_FUSIONS = {"attend_clip": True}


def _block_decode_only(fn):
    """Compile stateless module methods for fast single-token decode.

    The live state dictionary supplies weights as compile inputs, including
    weights replaced by loading or quantization after module construction.
    Python configuration attributes (scaling factors, eps, activation choices)
    and kernel/backend choices are fixed at trace time per shape. Changing them
    after warm-up requires clearing the cached _block_compiled_* attributes;
    no current serving path mutates these configuration attributes.
    Only call this on methods without cache access or Python state mutation.
    """
    name = f"_block_compiled_{fn.__name__}"

    @wraps(fn)
    def call(self, hidden_states, *args):
        if not (
            hidden_states.shape[1] == 1 and _fast_decode_enabled() and _use_kernels()
        ):
            return fn(self, hidden_states, *args)
        compiled = getattr(self, name, None)
        if compiled is None:
            # Each batch size gets its own trace to avoid stale broadcast
            # shapes from shapeless compilation.
            compiled = mx.compile(partial(fn, self), inputs=self.state, shapeless=False)
            # Wrapper setup happens outside the traced function. Private
            # attributes are excluded from nn.Module's parameter traversal.
            setattr(self, name, compiled)
        return compiled(hidden_states, *args)

    return call


_FAST_DECODE_FEATURES = {
    "MESSAGE_NORM": True,
    "ROUTE_TOPK": True,
    "EXPERT_CONV_RESIDUAL": True,
    "VISIT_NORM": True,
}


def _fast_decode_enabled(feature: str | None = None) -> bool:
    return os.environ.get("RAPID_MLX_INKLING2_FAST_DECODE", "1") != "0" and (
        feature is None or _FAST_DECODE_FEATURES[feature]
    )


def _decode_only(fn):
    """Compile stateless helpers only for (B, 1, ...) decode inputs.

    Keep the Python function available through __wrapped__ for parity tests.
    No module, weight or cache is captured in the compiled closure. Helpers
    must support shapeless compilation as server batch sizes change at runtime.
    """
    compiled = mx.compile(fn, shapeless=True)

    @wraps(fn)
    def call(x, *args, **kwargs):
        if x.shape[1] == 1 and _fast_decode_enabled():
            return compiled(x, *args, **kwargs)
        return fn(x, *args, **kwargs)

    return call


def _use_kernels() -> bool:
    return bool(mx.default_device() == mx.gpu and mx.metal.is_available())


def unweighted_rms_norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.fast.rms_norm(x, None, eps)


def _norm_cast(x, weight, eps, dtype, decode=False):
    if decode and _fast_decode_enabled("MESSAGE_NORM") and _use_kernels():
        out = message_norm_decode(x, None, dtype, weight, eps)
        if out is not None:
            return out
    # Dtype objects are not valid mx.compile arguments. Cast outside the graph.
    return _norm(x, weight, eps).astype(dtype)


@_decode_only
def _norm(x, weight, eps):
    return mx.fast.rms_norm(x, weight, eps)


@_decode_only
def _value_norm(x, eps):
    return unweighted_rms_norm(x.astype(mx.float32), eps).astype(x.dtype)


@_decode_only
def _scale_states(x, scale):
    return (x.astype(mx.float32) * scale).astype(x.dtype)


@_decode_only
def _gate_attention(x, gate):
    return (x.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(
        gate.dtype
    )


def _route_weights(scores, bias, k, route_scale):
    if scores.shape[1] == 1 and _fast_decode_enabled() and _use_kernels():
        indices = mx.argpartition(_routing_order(scores, bias), kth=k - 1, axis=-1)[
            ..., :k
        ]
        return indices, route_weights_decode(scores, indices, route_scale)
    return _route_weights_reference(scores, bias, k, route_scale)


@_decode_only
def _routing_order(scores, bias):
    return -(scores + bias)


def _route_weights_reference(scores, bias, k, route_scale):
    # Not shape-agnostically compiled: argpartition's traced output shape is
    # reused across batch sizes, which returned batch-1 routes for batch 2.
    # This is the non-kernel fallback, so plain eager ops cost nothing on GPU.
    indices = mx.take(
        mx.argpartition(-(scores + bias), kth=k - 1, axis=-1),
        mx.arange(k),
        axis=-1,
    )
    weights = mx.take_along_axis(scores, indices, axis=-1)
    weights = weights / (weights.sum(axis=-1, keepdims=True) + _ROUTER_SCORE_EPS)
    return indices, weights * route_scale


@_decode_only
def _combine_experts(states, weights):
    return (states.astype(mx.float32) * weights[..., None]).sum(axis=-2)


def _message_input(states, message, dtype, decode=False):
    if decode and _fast_decode_enabled("MESSAGE_NORM") and _use_kernels():
        out = message_norm_decode(states, message, dtype)
        if out is not None:
            return out
    return _normalized_message_input(states, message).astype(dtype)


@_decode_only
def _normalized_message_input(states, message):
    return mx.concatenate(
        [unweighted_rms_norm(states), unweighted_rms_norm(message)], axis=-1
    )


@_decode_only
def _message_mix(states, message, forget, gain):
    return (1 - mx.tanh(forget)) * states + mx.tanh(gain) * message


@_decode_only
def _residual_output(states, residual):
    return (residual + states.astype(mx.float32)).astype(states.dtype)


@partial(mx.compile, shapeless=True)
def _decode_log_scale(offset, floor, alpha):
    return 1.0 + alpha * mx.log(
        mx.maximum((offset.astype(mx.float32) + 1) / floor, 1.0)
    )


@partial(mx.compile, shapeless=True)
def _l2_clip(
    hidden_states: mx.array, scale: mx.array | float, threshold: float
) -> mx.array:
    states = hidden_states.astype(mx.float32) * scale
    norm = mx.sqrt((states * states).sum(axis=-1, keepdims=True))
    scaled = states * mx.minimum(threshold / (norm + 1e-6), 1.0)
    return scaled.astype(hidden_states.dtype)


@partial(mx.compile, shapeless=True)
def _softcapped_swiglu(
    gate: mx.array, up: mx.array, gate_softcap: float, up_softcap: float
) -> mx.array:
    input_dtype = gate.dtype
    gate, up = gate.astype(mx.float32), up.astype(mx.float32)
    gate_capped = mx.tanh(gate / gate_softcap) * gate_softcap
    up_capped = mx.tanh(up / up_softcap) * up_softcap
    return (gate_capped * mx.sigmoid(gate) * up_capped).astype(input_dtype)


class L2Clip(nn.Module):
    def __init__(self, threshold: float):
        super().__init__()
        self.threshold = threshold

    def __call__(self, hidden_states: mx.array) -> mx.array:
        return _l2_clip(hidden_states, 1.0, self.threshold)


class ScaledL2Clip(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, threshold: float):
        super().__init__()
        self.threshold = threshold
        self.scale = mx.ones((num_heads, head_dim))

    def __call__(self, hidden_states: mx.array) -> mx.array:
        return _l2_clip(hidden_states, self.scale, self.threshold)


class RelativeLogits(nn.Module):
    def __init__(self, d_rel: int, rel_extent: int):
        super().__init__()
        self.proj = mx.zeros((d_rel, rel_extent))

    def __call__(self, relative_states: mx.array) -> mx.array:
        return relative_states @ self.proj.astype(relative_states.dtype)


def _conv_input(
    hidden_states: mx.array,
    conv_state: mx.array | None,
    conv_mask: mx.array | None,
    kernel_size: int,
) -> mx.array:
    hidden_states = hidden_states.astype(mx.float32)
    if conv_mask is not None:
        hidden_states = mx.where(conv_mask[..., None], hidden_states, 0)
    if conv_state is None:
        shape = (hidden_states.shape[0], kernel_size - 1, hidden_states.shape[-1])
        conv_state = mx.zeros(shape, mx.float32)
    return mx.concatenate([conv_state, hidden_states], axis=1)


def _conv_state(window: mx.array, lengths: mx.array | None, n: int) -> mx.array:
    if window.shape[1] == n:
        # Fused kernels already selected and copied the retained state,
        # including rows with no valid input token.
        return window
    if lengths is None:
        pos = mx.arange(window.shape[1] - n, window.shape[1])[None, :, None]
    else:
        ends = mx.clip(lengths, 0, window.shape[1] - n)
        pos = (ends[:, None] + mx.arange(n))[..., None]
    # A gather copies, so the state does not keep the input in memory.
    return mx.take_along_axis(window, pos, axis=1)


class ShortConvolution(nn.Module):
    def __init__(self, dims: int, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv1d = nn.Conv1d(dims, dims, kernel_size, groups=dims, bias=False)

    def __call__(
        self,
        hidden_states: mx.array,
        conv_state: mx.array | None,
        conv_mask: mx.array | None,
        *,
        lengths: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        K = self.kernel_size
        if hidden_states.shape[1] == 1 and _fast_decode_enabled() and _use_kernels():
            return short_convolution_decode(
                hidden_states,
                conv_state,
                self.conv1d.weight,
                conv_mask,
                K,
                lengths=lengths,
            )
        if (
            hidden_states.shape[1] > 1
            and conv_mask is None
            and lengths is None
            and os.environ.get("RAPID_MLX_INKLING2_STATIC_PREFILL_CONV", "1") != "0"
            and _use_kernels()
        ):
            fused = static_short_convolution_prefill(
                hidden_states, conv_state, self.conv1d.weight, K
            )
            if fused is not None:
                return fused
        residual = hidden_states.astype(mx.float32)
        window = _conv_input(hidden_states, conv_state, conv_mask, K)
        # As the reference, the conv runs in the weight dtype.
        out = self.conv1d(window.astype(self.conv1d.weight.dtype))
        out = (out.astype(mx.float32) + residual) / math.sqrt(K + 1)
        return out.astype(hidden_states.dtype), window


class DynamicShortConvolution(nn.Module):
    def __init__(self, dims: int, input_dims: int, num_heads: int, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.num_heads = num_heads
        self.static_weight = mx.zeros((kernel_size, dims))
        self.weight_proj = nn.Linear(input_dims, num_heads * kernel_size, bias=False)

    def __call__(
        self,
        hidden_states: mx.array,
        dynamic_input: mx.array,
        conv_state: mx.array | None,
        conv_mask: mx.array | None,
        *,
        lengths: mx.array | None = None,
        dynamic: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        B, L, C = hidden_states.shape
        K, H = self.kernel_size, self.num_heads
        dynamic = self.weight_proj(dynamic_input) if dynamic is None else dynamic
        if L == 1 and _fast_decode_enabled() and _use_kernels():
            return short_convolution_decode(
                hidden_states,
                conv_state,
                self.static_weight,
                conv_mask,
                K,
                dynamic=dynamic,
                num_heads=H,
                lengths=lengths,
            )
        dynamic_weights = dynamic.astype(mx.float32)
        dynamic_weights = dynamic_weights.reshape(B, L, H, 1, K)
        static_weights = self.static_weight.astype(mx.float32).T.reshape(H, -1, K)
        weights = static_weights + dynamic_weights

        window = _conv_input(hidden_states, conv_state, conv_mask, K)
        windows = mx.stack(
            [window[:, K - 1 - lag : K - 1 - lag + L] for lag in range(K)], axis=-1
        )
        windows = windows.reshape(B, L, H, -1, K)
        out = (windows * weights).sum(axis=-1).reshape(B, L, C)
        out = (out + hidden_states.astype(mx.float32)) / math.sqrt(2 * K + 1)
        return out.astype(hidden_states.dtype), window


def _positions(offset: int | mx.array, length: int) -> mx.array:
    pos = mx.arange(length)
    if isinstance(offset, mx.array):
        return cast(mx.array, offset[:, None] + pos)
    return pos + offset


def _key_positions(
    cache: Any, num_keys: int, num_queries: int, end: int | mx.array
) -> mx.array:
    k = mx.arange(num_keys)
    if num_queries == 1 and isinstance(cache, (RotatingKVCache, BatchRotatingKVCache)):
        # A decode step writes in place, so the keys can be rotated.
        k = (k - cache._idx) % num_keys
    if isinstance(end, mx.array):
        return cast(mx.array, (end - num_keys)[:, None] + k)
    return k + (end - num_keys)


def _attention_reference(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    position_bias: mx.array,
    sinks: mx.array,
    *,
    scale: float,
    window: int,
    query_positions: mx.array,
    key_positions: mx.array,
) -> mx.array:
    B, Hq, L, D = query.shape
    Hkv, S = key.shape[1], key.shape[2]
    R = position_bias.shape[-1]
    distance = query_positions[..., :, None] - key_positions[..., None, :]
    visible = (distance >= 0) & (key_positions[..., None, :] >= 0)
    if window:
        visible = visible & (distance < window)
    if distance.ndim == 3:
        distance, visible = distance[:, None], visible[:, None]
    bias = mx.take_along_axis(
        position_bias.transpose(0, 2, 1, 3),
        mx.broadcast_to(mx.clip(distance, 0, R - 1), (B, Hq, L, S)),
        axis=-1,
    )
    bias = mx.where(distance < R, bias.astype(mx.float32), 0.0)
    attention_mask = mx.where(visible, bias, -mx.inf).reshape(B, Hkv, -1, L, S)

    query = query.astype(mx.float32).reshape(B, Hkv, -1, L, D)
    key = key.astype(mx.float32)[:, :, None]
    attn_weights = (query @ key.swapaxes(-1, -2)) * scale + attention_mask
    sinks = sinks.astype(mx.float32).transpose(0, 2, 1).reshape(B, Hkv, -1, L, 1)
    combined_logits = mx.concatenate([attn_weights, sinks], axis=-1)
    attn_weights = mx.softmax(combined_logits, axis=-1)[..., :S]
    attn_output = attn_weights.astype(value.dtype) @ value[:, :, None]
    return attn_output.reshape(B, Hq, L, D).transpose(0, 2, 1, 3)


def _decode_attention_mask(position_bias, distance, visible, dtype, extent):
    return _decode_attention_bias(position_bias, distance, visible, extent).astype(
        dtype
    )


# Not shape-agnostically compiled: the traced broadcast reuses the first
# batch size it saw, so a later batch would receive a stale mask shape.
def _decode_attention_bias(position_bias, distance, visible, extent):
    bias = position_bias.transpose(0, 2, 1, 3)
    indices = mx.broadcast_arrays(
        mx.take(bias, mx.array([0]), axis=-1), mx.clip(distance, 0, extent - 1)
    )[1]
    bias = mx.take_along_axis(bias, indices, axis=-1)
    bias = mx.where(distance < extent, bias, mx.zeros_like(bias))
    return mx.where(visible, bias, -mx.inf)


def _loop_owner_getter(sliding: bool):
    gate_attrs = (
        "q_message_gate",
        "k_message_gate",
        "v_message_gate",
        "mlp_message_gate",
    )
    proj_attrs = tuple(
        f"{g}.{f}"
        for g in gate_attrs
        for f in ("down_proj", "forget_gate_proj", "message_gate_proj")
    )
    norm_attrs = (
        ("input_layernorm",)
        if sliding
        else ("q_input_layernorm", "k_input_layernorm", "v_input_layernorm")
    )
    return attrgetter(*gate_attrs, *proj_attrs, *norm_attrs, "post_attention_layernorm")


_LOOP_OWNERS = (_loop_owner_getter(False), _loop_owner_getter(True))
_LOOP_WEIGHT = attrgetter("weight")


def _packed_quantized_projections(owner, name, projections, x):
    """Pack once after loading; parameter slices share the packed allocation.

    Each pack variant gets a one-time evaluated matmul probe before publication.
    Construction or evaluated-probe failure disables the pack before publication,
    so it is never used and callers keep the unpacked projections. Real calls use
    stock quantized matmul on concatenated weights and return lazy outputs;
    invocation and later evaluation failures propagate without runtime fallback.
    """
    projs = tuple(projections)
    projections = projs
    if any(type(p) is not nn.QuantizedLinear or "bias" in p for p in projections):
        return None
    first = projections[0]
    config = (first.group_size, first.bits, first.mode)
    fields = ("weight", "scales") + (
        ("biases",) if first.get("biases") is not None else ()
    )
    if any(
        (p.group_size, p.bits, p.mode) != config
        or (p.get("biases") is None) != (first.get("biases") is None)
        or any(
            p[f].dtype != first[f].dtype or p[f].shape[1:] != first[f].shape[1:]
            for f in fields
        )
        for p in projections
    ):
        return None
    sources = tuple(p[f] for p in projections for f in fields)
    attr = f"_decode_pack_{name}"
    cached = getattr(owner, attr, None)
    if cached is False:
        return None
    if (
        cached is None
        or cached[0] != config
        or len(projs) != len(cached[4])
        or not all(map(is_, projs, cached[4]))
        or len(sources) != len(cached[1])
        or not all(map(is_, sources, cached[1]))
    ):
        with _DECODE_PACK_LOCK:
            if getattr(owner, attr, None) is not cached:
                return _packed_quantized_projections(owner, name, projections, x)
            try:
                packed = {
                    f: mx.concatenate([p[f] for p in projections], axis=0)
                    for f in fields
                }
                mx.eval(*packed.values())
                mx.eval(
                    mx.quantized_matmul(
                        mx.zeros((1, 1, x.shape[-1]), dtype=x.dtype),
                        packed["weight"],
                        scales=packed["scales"],
                        biases=packed.get("biases"),
                        transpose=True,
                        group_size=config[0],
                        bits=config[1],
                        mode=config[2],
                    )
                )
                ends = []
                start = 0
                replacements = []
                for p in projections:
                    end = start + p.weight.shape[0]
                    replacements.extend(packed[f][start:end] for f in fields)
                    ends.append(end)
                    start = end
                mx.eval(replacements)
            except Exception:
                object.__setattr__(owner, attr, False)
                return None
            sources = tuple(replacements)
            for p, offset in zip(projections, range(0, len(sources), len(fields))):
                for i, f in enumerate(fields):
                    p[f] = sources[offset + i]
            cached = (config, sources, packed, ends[:-1], projs)
            object.__setattr__(owner, attr, cached)
    output = mx.quantized_matmul(
        x,
        cached[2]["weight"],
        scales=cached[2]["scales"],
        biases=cached[2].get("biases"),
        transpose=True,
        group_size=config[0],
        bits=config[1],
        mode=config[2],
    )
    return mx.split(output, cached[3], axis=-1)


class Attention(nn.Module):
    def __init__(self, args: TextArgs, *, sliding: bool):
        super().__init__()
        if sliding:
            self.num_heads = args.swa_num_attention_heads
            self.num_key_value_heads = args.swa_num_key_value_heads
            self.head_dim = args.swa_head_dim
            self.sliding_window = args.sliding_window_size
            rel_extent = args.sliding_window_size
        else:
            self.num_heads = args.num_attention_heads
            self.num_key_value_heads = args.num_key_value_heads
            self.head_dim = args.head_dim
            self.sliding_window = 0
            rel_extent = args.rel_extent
        self.scaling = self.head_dim**-0.5

        dim = args.hidden_size
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(dim, q_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_dim, bias=False)
        self.r_proj = nn.Linear(dim, self.num_heads * args.d_rel, bias=False)
        self.o_proj = nn.Linear(q_dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, q_dim, bias=False)
        self.sink_proj = nn.Linear(dim, self.num_heads, bias=False)
        self.rel_logits_proj = RelativeLogits(args.d_rel, rel_extent)
        self.q_l2_clip = ScaledL2Clip(
            self.num_heads, self.head_dim, args.qk_l2_clip_threshold
        )
        self.k_l2_clip = L2Clip(args.qk_l2_clip_threshold)
        self.rel_l2_clip = ScaledL2Clip(
            self.num_heads, args.d_rel, args.rel_l2_clip_threshold
        )
        self.eps = args.rms_norm_eps

    def _project_inputs(self, hidden, key, value, cache):
        primary = kv = kp = vp = None
        if (
            hidden.shape[:2] == (1, 1)
            and key.shape[:2] == value.shape[:2] == (1, 1)
            and cache is not None
            and cache[0] is not None
            and cache[0].offset > 0
            and _fast_decode_enabled()
            and _use_kernels()
        ):
            primary = _packed_quantized_projections(
                self,
                "query",
                (self.q_proj, self.r_proj, self.gate_proj, self.sink_proj),
                hidden,
            )
            if isinstance(self.k_sconv, DynamicShortConvolution):
                kp = _packed_quantized_projections(
                    self, "k", (self.k_proj, self.k_sconv.weight_proj), key
                )
                vp = _packed_quantized_projections(
                    self, "v", (self.v_proj, self.v_sconv.weight_proj), value
                )
            elif key is value:
                kv = _packed_quantized_projections(
                    self, "kv", (self.k_proj, self.v_proj), key
                )
        q, r, *gate_sinks = (
            primary
            if primary is not None
            else (self.q_proj(hidden), self.r_proj(hidden))
        )
        k = kp[0] if kp is not None else kv[0] if kv is not None else self.k_proj(key)
        v = vp[0] if vp is not None else kv[1] if kv is not None else self.v_proj(value)
        kw = kp[1] if kp is not None else None
        vw = vp[1] if vp is not None else None
        return q, k, v, r, gate_sinks, kw, vw

    def _attend(
        self,
        hidden_states: mx.array,
        query_states: mx.array,
        key_states: mx.array,
        value_states: mx.array,
        relative_states: mx.array,
        cache: Any | None,
        tau: mx.array | None = None,
        gate_sinks=None,
        row_contiguous=False,
        prepare_only=False,
    ) -> Any:
        B, L, _ = hidden_states.shape
        gate, sinks = gate_sinks or (
            self.gate_proj(hidden_states),
            self.sink_proj(hidden_states),
        )

        query_states = query_states.reshape(B, L, self.num_heads, -1)
        key_states = key_states.reshape(B, L, self.num_key_value_heads, -1)
        value_states = value_states.reshape(B, L, self.num_key_value_heads, -1)
        relative_states = relative_states.reshape(B, L, self.num_heads, -1)
        clipped = None
        if (
            L == 1
            and cache is not None
            and _fast_decode_enabled()
            and _use_kernels()
            and _DECODE_FUSIONS["attend_clip"]
        ):
            clipped = attend_clip_decode(
                query_states,
                key_states,
                relative_states,
                self.q_l2_clip.scale,
                self.rel_l2_clip.scale,
                self.q_l2_clip.threshold,
                self.rel_l2_clip.threshold,
                tau,
                row_contiguous=row_contiguous,
            )
        prefill = L > 1 and not prepare_only and pn.fused_prefill_norm_enabled()
        clips = self.q_l2_clip, self.k_l2_clip, self.rel_l2_clip
        expected = ScaledL2Clip, L2Clip, ScaledL2Clip
        prefill = prefill and tuple(map(type, clips)) == expected
        if prefill:
            q, k, v, r = query_states, key_states, value_states, relative_states
            qc, kc, rc = clips
            params = (qc.scale, rc.scale, qc.threshold, kc.threshold, rc.threshold)
            query_states, key_states, value_states, relative_states = (
                pn.prefill_attend_norm(q, k, v, r, *params, self.eps, tau)
            )
            clipped = query_states, key_states, relative_states
        if clipped is None:
            query_states = self.q_l2_clip(query_states)
            key_states = self.k_l2_clip(key_states)
            relative_states = self.rel_l2_clip(relative_states)
            if tau is not None:
                query_states = _scale_states(query_states, tau)
                relative_states = _scale_states(relative_states, tau)
        else:
            query_states, key_states, relative_states = clipped
        vn = _value_norm.__wrapped__ if prepare_only else _value_norm
        if not prefill:
            value_states = vn(value_states, self.eps)
        position_bias = self.rel_logits_proj(relative_states)

        query_states = query_states.transpose(0, 2, 1, 3)
        key_states = key_states.transpose(0, 2, 1, 3)
        value_states = value_states.transpose(0, 2, 1, 3)
        if prepare_only:
            return query_states, key_states, value_states, position_bias, gate, sinks
        if cache is not None:
            key_states, value_states = cache.update_and_fetch(key_states, value_states)
        attn_output = self._attention(
            query_states, key_states, value_states, position_bias, sinks, cache
        )

        attn_output = _gate_attention(attn_output.reshape(B, L, -1), gate)
        return self.o_proj(attn_output)

    def _attention(self, query, key, value, position_bias, sinks, cache) -> mx.array:
        B, _, L, _ = query.shape
        S = key.shape[2]
        end = cache.offset if cache is not None else L
        bf16 = query.dtype == key.dtype == value.dtype == mx.bfloat16
        if L > 1 and _use_kernels() and bf16:
            key_start = mx.broadcast_to(S - end, (B,))
            return relative_attention(
                query,
                key,
                value,
                position_bias,
                sinks,
                scale=self.scaling,
                window=self.sliding_window,
                key_start=key_start,
            )

        if L == 1 and _fast_decode_enabled() and _use_kernels():
            # SDPA's sink vector is shared across rows. Fold batch into heads
            # so each row retains its own learned sinks and GQA head grouping,
            # without appending/copying a dummy key and value to the KV bank.
            rotating = isinstance(cache, (RotatingKVCache, BatchRotatingKVCache))
            mask = attention_mask_decode(
                position_bias,
                end,
                cache._idx if rotating else 0,
                S,
                self.sliding_window,
                query.dtype,
                rotating=rotating,
            )
            Hq, Hkv, D = query.shape[1], key.shape[1], query.shape[-1]
            attn_output = mx.fast.scaled_dot_product_attention(
                query.reshape(1, B * Hq, 1, D),
                key.reshape(1, B * Hkv, S, D),
                value.reshape(1, B * Hkv, S, D),
                scale=self.scaling,
                mask=mask.reshape(1, B * Hq, 1, S),
                sinks=sinks.reshape(B * Hq).astype(query.dtype),
            )
            return attn_output.reshape(B, Hq, 1, D).transpose(0, 2, 1, 3)

        return _attention_reference(
            query,
            key,
            value,
            position_bias,
            sinks,
            scale=self.scaling,
            window=self.sliding_window,
            query_positions=_positions(end - L, L),
            key_positions=_key_positions(cache, S, L, end),
        )


class SlidingAttention(Attention):
    def __init__(self, args: TextArgs):
        super().__init__(args, sliding=True)
        dims = self.num_key_value_heads * self.head_dim
        self.k_sconv = ShortConvolution(dims, args.sconv_kernel_size)
        self.v_sconv = ShortConvolution(dims, args.sconv_kernel_size)

    def __call__(
        self,
        hidden_states: mx.array,
        key_hidden_states: mx.array,
        value_hidden_states: mx.array,
        *,
        cache: Any | None,
        conv_states: list[mx.array | None],
        conv_mask: mx.array | None,
    ) -> mx.array:
        kv_cache = cache[0] if cache is not None else None
        q, k, v, r, gate_sinks, _, _ = self._project_inputs(
            hidden_states, key_hidden_states, value_hidden_states, cache
        )
        key_states, conv_states[0] = self.k_sconv(
            k,
            conv_states[0],
            conv_mask,
            lengths=cache[1].lengths if cache is not None else None,
        )
        value_states, conv_states[1] = self.v_sconv(
            v,
            conv_states[1],
            conv_mask,
            lengths=cache[1].lengths if cache is not None else None,
        )
        return cast(
            mx.array,
            self._attend(
                hidden_states,
                q,
                key_states,
                value_states,
                r,
                kv_cache,
                gate_sinks=gate_sinks,
                # Single-token projections (including packed last-axis slices)
                # and convolution outputs are row-contiguous, as are loaded scales.
                row_contiguous=True,
            ),
        )


class FullAttention(Attention):
    def __init__(self, args: TextArgs):
        super().__init__(args, sliding=False)
        dims = self.num_key_value_heads * self.head_dim
        conv_args = (args.hidden_size, self.num_key_value_heads, args.sconv_kernel_size)
        self.k_sconv = DynamicShortConvolution(dims, *conv_args)
        self.v_sconv = DynamicShortConvolution(dims, *conv_args)
        self.log_scaling_n_floor = args.log_scaling_n_floor
        self.log_scaling_alpha = args.log_scaling_alpha

    def __call__(
        self,
        hidden_states: mx.array,
        key_hidden_states: mx.array,
        value_hidden_states: mx.array,
        *,
        cache: Any | None,
        conv_states: list[mx.array | None],
        conv_mask: mx.array | None,
    ) -> mx.array:
        kv_cache = cache[0] if cache is not None else None
        q, k, v, r, gate_sinks, kw, vw = self._project_inputs(
            hidden_states, key_hidden_states, value_hidden_states, cache
        )
        key_states, conv_states[0] = self.k_sconv(
            k,
            key_hidden_states,
            conv_states[0],
            conv_mask,
            lengths=cache[1].lengths if cache is not None else None,
            dynamic=kw,
        )
        value_states, conv_states[1] = self.v_sconv(
            v,
            value_hidden_states,
            conv_states[1],
            conv_mask,
            lengths=cache[1].lengths if cache is not None else None,
            dynamic=vw,
        )

        offset = kv_cache.offset if kv_cache is not None else 0
        if hidden_states.shape[1] == 1 and _fast_decode_enabled():
            tau = _decode_log_scale(
                (
                    offset if isinstance(offset, mx.array) else scalar(offset, mx.int32)
                ).reshape(-1, 1),
                scalar(self.log_scaling_n_floor),
                scalar(self.log_scaling_alpha),
            )
        else:
            position_ids = _positions(offset, hidden_states.shape[1]).astype(mx.float32)
            tau = 1.0 + self.log_scaling_alpha * mx.log(
                mx.maximum((position_ids + 1) / self.log_scaling_n_floor, 1.0)
            )
        return cast(
            mx.array,
            self._attend(
                hidden_states,
                q,
                key_states,
                value_states,
                r,
                kv_cache,
                tau=tau[..., None, None],
                gate_sinks=gate_sinks,
                # Same projection/convolution layout guarantee as SlidingAttention.
                row_contiguous=True,
            ),
        )


class SoftcappedSwiGLU(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.gate_softcap = args.mlp_gate_softcap
        self.up_softcap = args.mlp_up_softcap

    def __call__(self, gate: mx.array, up: mx.array) -> mx.array:
        return _softcapped_swiglu(gate, up, self.gate_softcap, self.up_softcap)


class Experts(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        dims, hidden = args.hidden_size, args.intermediate_size
        num_experts = args.n_routed_experts
        # The rows alternate between gate and up, as in the checkpoint.
        self.gate_up_proj = SwitchLinear(dims, 2 * hidden, num_experts, bias=False)
        self.down_proj = SwitchLinear(hidden, dims, num_experts, bias=False)
        self.act_fn = SoftcappedSwiGLU(args)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))
        indices = mx.stop_gradient(indices)
        do_sort = indices.size >= 64
        inv_order: mx.array | None = None
        idx = indices
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        gate_up = self.gate_up_proj(x, idx, sorted_indices=do_sort)
        x = self.act_fn(gate_up[..., 0::2], gate_up[..., 1::2])
        x = self.down_proj(x, idx, sorted_indices=do_sort)
        if do_sort:
            assert inv_order is not None
            x = _scatter_unsort(x, inv_order, indices.shape)
        return x.squeeze(-2)


class TopKRouter(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.routed_scaling_factor = args.route_scale
        num_experts, dims = args.n_routed_experts, args.hidden_size
        self.weight = mx.zeros((num_experts, dims), dtype=mx.float32)
        self.e_score_correction_bias = mx.zeros((num_experts,), dtype=mx.float32)

    def __call__(
        self, hidden_states: mx.array, cached_decode: bool = False
    ) -> tuple[mx.array, mx.array]:
        logits = hidden_states.astype(mx.float32) @ self.weight.T
        if (
            cached_decode
            and hidden_states.shape[:2] == (1, 1)
            and _fast_decode_enabled("ROUTE_TOPK")
            and _use_kernels()
            and expert_routing is None
            and 1 <= self.top_k <= logits.shape[-1] <= 128
            and logits.dtype == self.e_score_correction_bias.dtype == mx.float32
        ):
            routed = route_topk_decode(
                logits,
                self.e_score_correction_bias,
                self.top_k,
                self.routed_scaling_factor,
            )
            if routed is not None:
                return routed
        if (
            _use_kernels()
            and expert_routing is not None
            and (hidden_states.shape[1] != 1 or _fast_decode_enabled())
        ):
            return cast(
                tuple[mx.array, mx.array],
                expert_routing(
                    logits,
                    self.e_score_correction_bias,
                    top_k=self.top_k,
                    multiplier=1.0,
                    score_eps=_ROUTER_SCORE_EPS,
                    route_scale=self.routed_scaling_factor,
                ),
            )
        return cast(
            tuple[mx.array, mx.array],
            _route_weights(
                # Fast decode runs this sigmoid inside the compiled MoE block.
                # Metal routing tests guard identical compiled/eager expert
                # selection and bitwise weights, including top-k cutoff ties.
                mx.sigmoid(logits),
                self.e_score_correction_bias,
                self.top_k,
                self.routed_scaling_factor,
            ),
        )


def _moe_prefill_decline_reason(block, x, indices, weights):
    from rapid_mlx.kernels.qwen4_moe_prefill import inkling2_moe_prefill_decline_reason

    return inkling2_moe_prefill_decline_reason(block, x, indices, weights)


def _fused_moe_prefill(block, x, indices, weights):
    from rapid_mlx.kernels.qwen4_moe_prefill import inkling2_fused_moe_prefill

    return inkling2_fused_moe_prefill(block, x, indices, weights)


class SparseMoeBlock(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.gate = TopKRouter(args)
        self.experts = Experts(args)
        self.sharding_group: mx.distributed.Group | None = None

    def __call__(
        self, hidden_states: mx.array, *, cached_decode: bool = False
    ) -> mx.array:
        group = self.sharding_group
        if group is not None:
            hidden_states = sum_gradients(group)(hidden_states)
        final_hidden_states = self._forward(hidden_states, cached_decode)
        if group is not None:
            final_hidden_states = mx.distributed.all_sum(
                final_hidden_states, group=group
            )
        return cast(mx.array, final_hidden_states.astype(hidden_states.dtype))

    @_block_decode_only
    def _forward(self, hidden_states, cached_decode=False, combine=True):
        selected_experts, routing_weights = self.gate(hidden_states, cached_decode)
        if (
            combine
            and hidden_states.ndim == 3
            and hidden_states.shape[1] > 1
            and _moe_prefill_decline_reason(
                self, hidden_states, selected_experts, routing_weights
            )
            is None
        ):
            return _fused_moe_prefill(
                self, hidden_states, selected_experts, routing_weights
            )
        expert_states = self.experts(hidden_states, selected_experts)
        if not combine:
            return expert_states, routing_weights
        return _combine_experts(expert_states, routing_weights)


class BlockAttentionResidual(nn.Module):
    def __init__(self, dims: int, num_queries: int = 1):
        super().__init__()
        shape = (dims,) if num_queries == 1 else (num_queries, dims)
        self.query = mx.zeros(shape, dtype=mx.float32)

    def __call__(self, block_states, partial_block_states, *, norm_in=False, **norm):
        dims = partial_block_states.shape[-1]
        if norm_in:
            if _use_kernels() and pn.fused_prefill_norm_enabled():
                args = (
                    block_states,
                    partial_block_states,
                    self.query.reshape(-1, dims),
                )
                return pn.depth_attention_prefill(*args, **norm)
            return None
        return _depth_attention(
            block_states, partial_block_states, self.query.reshape(-1, dims)
        )


def _depth_attention(
    block_states: mx.array, partial_block_states: mx.array, query: mx.array
) -> mx.array:
    query = query.astype(mx.float32)
    scale = partial_block_states.shape[-1] ** -0.5
    if _use_kernels():
        return depth_attention(block_states, partial_block_states, query, scale=scale)
    return cast(
        mx.array,
        _depth_attention_reference(partial_block_states, block_states, query, scale),
    )


@_decode_only
def _depth_attention_reference(partial_block_states, block_states, query, scale):
    stacked_states = mx.concatenate([block_states, partial_block_states[None]])
    stacked_states = mx.moveaxis(stacked_states, 0, -2)
    weights = mx.softmax((stacked_states @ query.T) * scale, axis=-2, precise=True)
    return weights.swapaxes(-1, -2) @ stacked_states


class MessageGate(nn.Module):
    def __init__(self, dims: int, rank: int):
        super().__init__()
        self.down_proj = nn.Linear(2 * dims, rank, bias=False)
        self.forget_gate_proj = nn.Linear(rank, dims, bias=False)
        self.message_gate_proj = nn.Linear(rank, dims, bias=False)

    def __call__(self, hidden_states, message, decode=False, *, norm=None, normed=None):
        if hidden_states.shape[1] > 1 and pn.fused_prefill_norm_enabled():
            h, m = hidden_states, message
            states = (
                mx.concatenate(normed, axis=-1)
                if normed is not None
                else pn.prefill_message_input(h, m, self.down_proj.weight.dtype)
            )
            states = self.down_proj(states).astype(mx.float32)
            forget, gain = self.forget_gate_proj(states), self.message_gate_proj(states)
            if norm is not None:
                return pn.prefill_message_mix_norm(h, m, forget, gain, *norm)
            return _message_mix(h, m, forget, gain)
        states = _message_input(
            hidden_states, message, self.down_proj.weight.dtype, decode
        )
        states = self.down_proj(states)
        if (
            hidden_states.shape[1] == 1
            and _fast_decode_enabled()
            and _use_kernels()
            and self.forget_gate_proj.weight.dtype
            == self.message_gate_proj.weight.dtype
            == mx.float32
            and "bias" not in self.forget_gate_proj
            and "bias" not in self.message_gate_proj
        ):
            return message_mix_decode(
                hidden_states,
                message,
                states,
                self.forget_gate_proj.weight,
                self.message_gate_proj.weight,
            )
        states = states.astype(mx.float32)
        return _message_mix(
            hidden_states,
            message,
            self.forget_gate_proj(states),
            self.message_gate_proj(states),
        )


class MessageInput(nn.Module):
    def __init__(self, dims: int, num_looped_layers: int):
        super().__init__()
        # The query, key, value and mlp queries of each looped layer.
        self.query = mx.zeros((num_looped_layers, 4, dims), mx.float32)

    def __call__(
        self, bank: tuple[mx.array, mx.array], loop_layer_idx: int
    ) -> mx.array:
        return _depth_attention(*bank, self.query[loop_layer_idx])


class DecoderLayer(nn.Module):
    def __init__(self, args: TextArgs, layer_idx: int, *, num_queries: int):
        super().__init__()
        dims = args.hidden_size
        self.is_block_boundary = layer_idx % args.n_layers_per_attn_res_block == 0
        self.attention_input = (
            BlockAttentionResidual(dims, num_queries) if layer_idx > 0 else None
        )
        self.mlp_input = BlockAttentionResidual(dims)
        self.mlp = SparseMoeBlock(args)
        self.post_attention_layernorm = nn.RMSNorm(dims, eps=args.rms_norm_eps)
        kernel_size = args.sconv_kernel_size
        self.post_attention_convolution = ShortConvolution(dims, kernel_size)
        self.post_mlp_convolution = ShortConvolution(dims, kernel_size)
        if layer_idx in args.loop_core:
            assert args.loop_config is not None
            rank = args.loop_config["gate_rank"]
            self.q_message_gate = MessageGate(dims, rank)
            self.k_message_gate = MessageGate(dims, rank)
            self.v_message_gate = MessageGate(dims, rank)
            self.mlp_message_gate = MessageGate(dims, rank)

    def _prepare_loop_bf16(self, dtype):
        old = getattr(self, "_loop_bf16", None)
        if old is not None and old[0] == dtype:
            get_owners, cached_owners, cached_weights = old[1]
            try:
                cur = get_owners(self)
                if (
                    all(map(is_, cur, cached_owners))
                    and all(map(is_, map(_LOOP_WEIGHT, cur[4:]), cached_weights))
                    and all("bias" not in p for p in cur[4:16])
                ):
                    return old[2]
            except AttributeError:
                pass
        gates = [getattr(self, f"{n}_message_gate", None) for n in "qkv"]
        gates.append(getattr(self, "mlp_message_gate", None))
        sliding = isinstance(self, SlidingDecoderLayer)
        ks = ("",) if sliding else ("q_", "k_", "v_")
        ns_a = [getattr(self, f"{k}input_layernorm", None) for k in ks]
        p_norm = getattr(self, "post_attention_layernorm", None)
        flds = ("down_proj", "forget_gate_proj", "message_gate_proj")
        ps = [getattr(g, f, None) for g in gates for f in flds]
        lin = getattr(nn, "Linear", None)
        if (
            not all(gates)
            or p_norm is None
            or not all(ns_a)
            or any(type(p) is not lin or "bias" in p for p in ps)
            or any(getattr(n, "weight", None) is None for n in (*ns_a, p_norm))
        ):
            if old is not None:
                object.__setattr__(self, "_loop_bf16", None)
            return ()
        owners = (*gates, *ps, *ns_a, p_norm)
        weights = tuple(m.weight for m in (*ps, *ns_a, p_norm))
        checks = (_LOOP_OWNERS[sliding], owners, weights)
        res: tuple[mx.array, ...] = ()
        try:
            r, h2 = gates[0].down_proj.weight.shape
            h = h2 // 2
            ok = all(p.weight.dtype == mx.bfloat16 for p in ps[::3])
            for p in [p for i, p in enumerate(ps) if i % 3]:
                w = p.weight
                w32 = w.astype(mx.bfloat16).astype(mx.float32)
                ok = ok and w.dtype == mx.float32 and bool(mx.array_equal(w32, w))
            if ok:
                grps = ((gates[:3], ns_a, 0), (gates[3:], [p_norm], 3))
                ws = []
                for gs, ns, _ in grps:
                    n = len(gs)
                    d = mx.stack([g.down_proj.weight.reshape(r, 2, h) for g in gs])
                    f = mx.stack([g.forget_gate_proj.weight for g in gs])
                    mg = mx.stack([g.message_gate_proj.weight for g in gs])
                    gf = mx.stack([f, mg], 2).reshape(n, h, 2, r // 64, 2, 32)
                    gf = gf.swapaxes(4, 5).reshape(n, h, 2, r).astype(mx.bfloat16)
                    nw = mx.stack([n.weight for n in ns]).astype(mx.float32)
                    ws.append((mx.contiguous(d.swapaxes(1, 2)), gf, nw))
                mx.eval(tuple(ws))
                eps, ld = p_norm.eps, loop_message_bf16_decode
                z4 = mx.zeros((1, 1, 4, h), mx.float32)
                for w, (_, ns, m0) in zip(ws, grps):
                    z = mx.zeros((1, 1, len(ns), h), mx.float32)
                    ok = ok and ld(z, z4, *w, m0, eps, dtype) is not None
                res = tuple(a for w in ws for a in w) if ok else ()
        except Exception:
            res = ()
        object.__setattr__(self, "_loop_bf16", (dtype, checks, res))
        return res

    def _decode_pre(self, has_b, has_m, h, b, m, ks, vs, off, *loop):
        b, m = b if has_b else None, m if has_m else None
        a, ai, bd = self.self_attn, self.attention_input, self.is_block_boundary
        vq = ai.query.reshape(-1, h.shape[-1]) if ai is not None else None
        visit = visit_norm_decode(b, h, vq, append_block=bd) if vq is not None else None
        res = h.astype(mx.float32)
        xs, norm, res = visit if visit else (None, unweighted_rms_norm(res), res)
        xs = ai(b, norm) if visit is None and ai is not None else xs
        if bd and visit:
            b = norm
        elif bd:
            b = norm[None] if b is None else mx.concatenate([b, norm[None]])
        eps, ld = self.post_attention_layernorm.eps, loop_message_bf16_decode
        x_in = xs if xs is not None else h[:, :, None, :]
        mixed = ld(x_in, m, *loop[:3], 0, eps, h.dtype) if loop else None
        fb = type(self)._attention_states.__wrapped__
        qh, kh, vh = mixed if mixed is not None else fb(self, h, xs, m, True)
        q, k, v, r, gs, kw, vw = a._project_inputs(qh, kh, vh, _DECODE_CACHE_SENTINEL)
        tau = None
        if isinstance(a, FullAttention):
            k, ks = a.k_sconv(k, kh, ks, None, dynamic=kw)
            v, vs = a.v_sconv(v, vh, vs, None, dynamic=vw)
            sc = mx.maximum((off.astype(mx.float32) + 1) / a.log_scaling_n_floor, 1.0)
            tau = (1.0 + a.log_scaling_alpha * mx.log(sc)).reshape(-1, 1, 1, 1)
        else:
            k, ks = a.k_sconv(k, ks, None)
            v, vs = a.v_sconv(v, vs, None)
        return *a._attend(h, q, k, v, r, True, tau, gs, True, True), ks, vs, b, res

    def _decode_post(self, has_m, out, gate, res, b, m, pa, pm, h, *loop):
        m = m if has_m else None
        g = _gate_attention.__wrapped__(out.reshape(1, 1, -1), gate)
        out, pa = self.post_attention_convolution(self.self_attn.o_proj(g), pa, None)
        o32 = out.astype(mx.float32)
        res = o32 if self.is_block_boundary else res + o32
        eps, ld = self.post_attention_layernorm.eps, loop_message_bf16_decode
        mi = self.mlp_input(b, unweighted_rms_norm(res)) if loop else None
        mixed = ld(mi, m, *loop[3:], 3, eps, h.dtype) if loop else None
        fb = self._mlp_states.__wrapped__
        x = mixed[0] if mixed is not None else fb(self, res, b, m, h, True)
        idx, ws = self.mlp.gate(x, True)
        ex, conv = self.mlp.experts(x, idx), self.post_mlp_convolution
        w_c = conv.conv1d.weight
        fused = expert_conv_residual_decode(ex, ws, pm, w_c, None, None, res, x.dtype)
        if fused is not None:
            return fused[0], pa, fused[1]
        out, pm = conv(_combine_experts.__wrapped__(ex, ws).astype(x.dtype), pm, None)
        return _residual_output.__wrapped__(out, res), pa, pm

    def _run_compiled_decode(self, h, b, ca, cv, cs, m) -> tuple[Any, Any]:
        from rapid_mlx.models.inkling2 import switch_layers as sw

        a = self.self_attn
        state = getattr(self, "_decode_watch", None)
        if state is not None and _watch_unchanged(state[1], a):
            gen = state[0]
        else:
            if hasattr(a, "_project_inputs"):
                z = mx.zeros((1, 1, h.shape[-1]), h.dtype)
                a._project_inputs(z, z, z, ca)
            gen = 1 if state is None else state[0] + 1
            object.__setattr__(self, "_decode_watch", (gen, _build_decode_watch(self)))
            # Drop graphs compiled for older parameters so repeated weight
            # swaps do not retain stale graphs and the weights they captured.
            object.__setattr__(self, "_decode_compiled", {})
        loop = self._prepare_loop_bf16(h.dtype) if m is not None else ()
        has_m, has_b = m is not None, b is not None
        key = (has_m, has_b, len(loop), gen, sw._NVFP4_DECODE_ENABLED)
        compiled = getattr(self, "_decode_compiled", {})
        if key not in compiled:
            pre = partial(self._decode_pre, has_b, has_m)
            post = partial(self._decode_post, has_m)
            try:
                compiled[key] = (mx.compile(pre), mx.compile(post), pre, post)
            except Exception:
                compiled[key] = (pre, post, pre, post)
            object.__setattr__(self, "_decode_compiled", compiled)
        c_pre, c_post, e_pre, e_post = compiled[key]
        off, mv = scalar(ca[0].offset, mx.int32), m if has_m else h
        p_args = (h, b if has_b else h, mv, *cs[:2], off, *loop)
        try:
            q, k, v, bias, gate, sinks, ks, vs, nxt_b, res = c_pre(*p_args)
        except Exception:
            q, k, v, bias, gate, sinks, ks, vs, nxt_b, res = e_pre(*p_args)
        k, v = ca[0].update_and_fetch(k, v)
        out = a._attention(q, k, v, bias, sinks, ca[0])
        q_args = (out, gate, res, nxt_b, mv, *cs[2:], h, *loop)
        try:
            h_out, pa, pm = c_post(*q_args)
        except Exception:
            h_out, pa, pm = e_post(*q_args)
        cv[0], cv[1], cv[2], cv[3] = ks, vs, pa, pm
        cv.advance(1)
        return h_out, nxt_b

    def _mix_messages(self, states, messages, decode=False, *, out_dtype=None):
        q_states, k_states, v_states = states
        if q_states.shape[1] > 1 and pn.fused_prefill_norm_enabled():
            gates = (self.q_message_gate, self.k_message_gate, self.v_message_gate)
            dtype = gates[0].down_proj.weight.dtype
            pairs = [None] * 3
            if all(g.down_proj.weight.dtype == dtype for g in gates):
                mn = pn.prefill_unit_rms_cast(messages[..., :3, :], dtype)
                sn = pn.prefill_unit_rms_cast(mx.stack(states, axis=-2), dtype)
                pairs = [(sn[..., i, :], mn[..., i, :]) for i in range(3)]
            weights, eps = self._attention_norm_spec()
            norms = [(w, eps, out_dtype) for w in weights]
            norms = norms * 3 if len(norms) == 1 else norms
            return tuple(
                g(s, messages[..., i, :], normed=pairs[i], norm=norms[i])
                for i, (g, s) in enumerate(zip(gates, states))
            )
        return (
            self.q_message_gate(q_states, messages[..., 0, :], decode),
            self.k_message_gate(k_states, messages[..., 1, :], decode),
            self.v_message_gate(v_states, messages[..., 2, :], decode),
        )

    @_block_decode_only
    def _mlp_states(
        self, hidden_states, block_states, messages, dtype_source, decode=False
    ):
        if hidden_states.shape[1] > 1 and pn.fused_prefill_norm_enabled():
            ln, dtype = self.post_attention_layernorm, dtype_source.dtype
            fused = self.mlp_input(
                block_states,
                hidden_states,
                norm_in=True,
                norm_weight=ln.weight[None] if messages is None else None,
                eps=ln.eps,
                out_dtype=dtype if messages is None else None,
            )
            if fused is not None and messages is None:
                return fused[0][..., 0, :]
            states = (
                fused[0]
                if fused is not None
                else self.mlp_input(block_states, unweighted_rms_norm(hidden_states))
            )[..., 0, :]
            if messages is not None:
                norm = (ln.weight, ln.eps, dtype)
                return self.mlp_message_gate(states, messages[..., 3, :], norm=norm)
            return _norm_cast(states, ln.weight, ln.eps, dtype)
        normed_states = unweighted_rms_norm(hidden_states)
        hidden_states = self.mlp_input(block_states, normed_states)[..., 0, :]
        if messages is not None:
            hidden_states = self.mlp_message_gate(
                hidden_states, messages[..., 3, :], decode
            )
        return _norm_cast(
            hidden_states,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
            dtype_source.dtype,
            decode and messages is not None,
        )

    def __call__(
        self,
        hidden_states: mx.array,
        block_states: mx.array | None,
        *,
        cache: Any | None = None,
        conv_mask: mx.array | None = None,
        messages: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        cached_decode = (
            hidden_states.shape[:2] == (1, 1)
            and cache is not None
            and isinstance(cache[0].offset, int)
            and cache[0].offset > 0
        )
        conv = cache[1] if cache is not None else None
        conv_states: list[mx.array | None] = (
            list(conv.cache) if conv is not None else [None] * 4
        )
        attn = getattr(self, "self_attn", None)
        if cached_decode and attn is not None and conv is not None:
            ok = conv_mask is None and conv.lengths is None
            ok = ok and type(attn.q_proj) is nn.QuantizedLinear and _use_kernels()
            ok = ok and self.mlp.sharding_group is None and _fast_decode_enabled()
            if ok and all(s is not None for s in conv_states) and _hooks_ok():
                args = (hidden_states, block_states, cache, conv, conv_states, messages)
                return self._run_compiled_decode(*args)
        block_residual = hidden_states
        visit = None
        if (
            cached_decode
            and self.attention_input is not None
            and block_states is not None
            and _fast_decode_enabled("VISIT_NORM")
            and _use_kernels()
        ):
            visit = visit_norm_decode(
                block_states,
                block_residual,
                self.attention_input.query.reshape(-1, block_residual.shape[-1]),
                append_block=self.is_block_boundary,
            )
        prefill = None
        if (
            hidden_states.shape[1] > 1
            and self.attention_input is not None
            and pn.fused_prefill_norm_enabled()
        ):
            w, eps = self._attention_norm_spec()
            prefill = self.attention_input(
                block_states,
                block_residual,
                norm_in=True,
                norm_weight=w if messages is None else None,
                eps=eps,
                out_dtype=block_residual.dtype if messages is None else None,
                save_normed=self.is_block_boundary,
                save_residual=not self.is_block_boundary,
            )
        if visit is not None:
            attention_inputs, normed_residual, residual_fp32 = visit
        elif prefill is not None:
            attention_inputs, normed_residual, residual_fp32 = prefill
        else:
            residual_fp32 = block_residual.astype(mx.float32)
            normed_residual = unweighted_rms_norm(residual_fp32)
            attention_inputs = None
            if self.attention_input is not None:
                assert block_states is not None
                attention_inputs = self.attention_input(block_states, normed_residual)
        kwargs = {"attention_normed": messages is None} if prefill is not None else {}
        hidden_states = self._self_attention(
            hidden_states,
            attention_inputs,
            cache,
            conv_states,
            conv_mask,
            messages,
            **kwargs,
        )
        hidden_states, conv_states[2] = self.post_attention_convolution(
            hidden_states,
            conv_states[2],
            conv_mask,
            lengths=conv.lengths if conv is not None else None,
        )

        residual = hidden_states = hidden_states.astype(mx.float32)
        if self.is_block_boundary:
            if visit is not None:
                block_states = normed_residual
            else:
                block = normed_residual[None]
                if block_states is None:
                    block_states = block
                else:
                    block_states = mx.concatenate([block_states, block])
        else:
            residual = hidden_states = residual_fp32 + hidden_states

        assert block_states is not None
        mlp_input = self._mlp_states(
            hidden_states, block_states, messages, block_residual, cache is not None
        )
        fused = None
        expert_states = None
        if (
            mlp_input.shape[:2] == (1, 1)
            and conv is not None
            and conv_states[3] is not None
            and self.mlp.sharding_group is None
            and 1 < self.mlp.gate.top_k <= 8
            and mlp_input.shape[-1] >= 32
            and mlp_input.shape[-1] % 4 == 0
            and 2 <= self.post_mlp_convolution.kernel_size <= 5
            and _fast_decode_enabled("EXPERT_CONV_RESIDUAL")
            and _use_kernels()
            and (
                kernel := _expert_conv_residual_ready(
                    mlp_input.dtype,
                    self.post_mlp_convolution.conv1d.weight,
                    self.mlp.gate.top_k,
                    conv_mask is not None,
                    conv.lengths is not None,
                    mlp_input.dtype,
                )
            )
            is not None
        ):
            expert_states, weights = self.mlp._forward(mlp_input, cached_decode, False)
            fused = expert_conv_residual_decode(
                expert_states,
                weights,
                conv_states[3],
                self.post_mlp_convolution.conv1d.weight,
                conv_mask,
                conv.lengths,
                residual,
                mlp_input.dtype,
                kernel=kernel,
            )
        if fused is None:
            if expert_states is None:
                hidden_states = self.mlp(mlp_input, cached_decode=cached_decode)
            else:
                hidden_states = _combine_experts(expert_states, weights).astype(
                    mlp_input.dtype
                )
            hidden_states, conv_states[3] = self.post_mlp_convolution(
                hidden_states,
                conv_states[3],
                conv_mask,
                lengths=conv.lengths if conv is not None else None,
            )
            hidden_states = _residual_output(hidden_states, residual)
        else:
            hidden_states, conv_states[3] = fused

        if conv is not None:
            n = self.post_mlp_convolution.kernel_size - 1
            for i, window in enumerate(conv_states):
                assert window is not None
                conv[i] = _conv_state(window, conv.lengths, n)
            conv.advance(block_residual.shape[1])
        return hidden_states, block_states


class SlidingDecoderLayer(DecoderLayer):
    def __init__(self, args: TextArgs, layer_idx: int):
        super().__init__(args, layer_idx, num_queries=1)
        self.self_attn = SlidingAttention(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def _attention_norm_spec(self):
        return self.input_layernorm.weight[None], self.input_layernorm.eps

    def _self_attention(
        self,
        hidden_states: mx.array,
        attention_inputs: mx.array | None,
        cache: Any | None,
        conv_states: list[mx.array | None],
        conv_mask: mx.array | None,
        messages: mx.array | None,
        *,
        attention_normed=False,
    ) -> mx.array:
        if attention_normed:
            states = (cast(mx.array, attention_inputs)[..., 0, :],) * 3
            return self.self_attn(
                *states, cache=cache, conv_states=conv_states, conv_mask=conv_mask
            )
        return self.self_attn(
            *self._attention_states(
                hidden_states, attention_inputs, messages, cache is not None
            ),
            cache=cache,
            conv_states=conv_states,
            conv_mask=conv_mask,
        )

    @_block_decode_only
    def _attention_states(
        self, hidden_states, attention_inputs, messages, decode=False
    ):
        dtype = hidden_states.dtype
        if attention_inputs is not None:
            hidden_states = attention_inputs[..., 0, :]
        prefill = hidden_states.shape[1] > 1 and pn.fused_prefill_norm_enabled()
        if messages is not None and prefill:
            return self._mix_messages((hidden_states,) * 3, messages, out_dtype=dtype)
        if messages is None:
            states: tuple[mx.array, ...] | list[mx.array] = (
                _norm_cast(
                    hidden_states,
                    self.input_layernorm.weight,
                    self.input_layernorm.eps,
                    dtype,
                ),
            ) * 3
        else:
            states = self._mix_messages((hidden_states,) * 3, messages, decode)
            states = [
                _norm_cast(
                    s,
                    self.input_layernorm.weight,
                    self.input_layernorm.eps,
                    dtype,
                    decode,
                )
                for s in states
            ]
        return tuple(states)


class FullDecoderLayer(DecoderLayer):
    def __init__(self, args: TextArgs, layer_idx: int):
        super().__init__(args, layer_idx, num_queries=3)
        self.self_attn = FullAttention(args)
        eps = args.rms_norm_eps
        self.q_input_layernorm = nn.RMSNorm(args.hidden_size, eps=eps)
        self.k_input_layernorm = nn.RMSNorm(args.hidden_size, eps=eps)
        self.v_input_layernorm = nn.RMSNorm(args.hidden_size, eps=eps)

    def _attention_norm_spec(self):
        norms = (self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm)
        return mx.stack([n.weight for n in norms]), norms[0].eps

    def _self_attention(
        self,
        hidden_states: mx.array,
        attention_inputs: mx.array | None,
        cache: Any | None,
        conv_states: list[mx.array | None],
        conv_mask: mx.array | None,
        messages: mx.array | None,
        *,
        attention_normed=False,
    ) -> mx.array:
        if attention_normed:
            states = tuple(
                cast(mx.array, attention_inputs)[..., i, :] for i in range(3)
            )
            return self.self_attn(
                *states, cache=cache, conv_states=conv_states, conv_mask=conv_mask
            )
        return self.self_attn(
            *self._attention_states(
                hidden_states, attention_inputs, messages, cache is not None
            ),
            cache=cache,
            conv_states=conv_states,
            conv_mask=conv_mask,
        )

    @_block_decode_only
    def _attention_states(
        self, hidden_states, attention_inputs, messages, decode=False
    ):
        dtype = hidden_states.dtype
        if attention_inputs is None:
            query_states = key_states = value_states = hidden_states
        else:
            query_states, key_states, value_states = (
                attention_inputs[..., i, :] for i in range(3)
            )
        prefill = hidden_states.shape[1] > 1 and pn.fused_prefill_norm_enabled()
        if messages is not None and prefill:
            return self._mix_messages(
                (query_states, key_states, value_states), messages, out_dtype=dtype
            )
        if messages is not None:
            query_states, key_states, value_states = self._mix_messages(
                (query_states, key_states, value_states), messages, decode
            )
        return (
            _norm_cast(
                query_states,
                self.q_input_layernorm.weight,
                self.q_input_layernorm.eps,
                dtype,
                decode and messages is not None,
            ),
            _norm_cast(
                key_states,
                self.k_input_layernorm.weight,
                self.k_input_layernorm.eps,
                dtype,
                decode and messages is not None,
            ),
            _norm_cast(
                value_states,
                self.v_input_layernorm.weight,
                self.v_input_layernorm.eps,
                dtype,
                decode and messages is not None,
            ),
        )


_DECODE_CACHE_SENTINEL = (type("_C", (), {"offset": 1})(),)
_HOOK_STR = "visit_norm_decode expert_conv_residual_decode _expert_conv_residual_ready message_norm_decode _packed_quantized_projections attend_clip_decode _value_norm _gate_attention"
_HOOKS = {n: globals()[n] for n in _HOOK_STR.split()}


def _hooks_ok() -> bool:
    ok = all(globals()[n] is f for n, f in _HOOKS.items())
    return ok and all(_FAST_DECODE_FEATURES.values()) and _DECODE_FUSIONS["attend_clip"]
