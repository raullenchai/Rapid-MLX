"""Gated workspace recurrence for MLX Qwen4-Exp loop adapters."""

import json
import re
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

FORMAT = "mlx_serve_looped_qwen4_exp_v1"
DEFAULT_REPO = "sliderforthewin/Looped-Qwen4-35B-A3B"


class Qwen4Loop(nn.Module):
    def __init__(self, args, num_passes, meta, tensors):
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
        self.hidden_size = args.hidden_size
        self.delta_rms_match = meta.get("delta_rms_match", False)
        if type(self.delta_rms_match) is not bool:
            raise ValueError("Qwen4 loop adapter delta_rms_match must be a boolean")
        suffix = "_tanh" if self.delta_rms_match else ""
        width = shape[0] * shape[1]

        used = set()

        def tensor(key, shape=None):
            used.add(key)
            if key not in tensors:
                raise ValueError(f"Qwen4 loop adapter missing tensor {key}")
            value = tensors[key]
            if shape is not None and value.shape != shape:
                raise ValueError(
                    f"Qwen4 loop adapter geometry: {key} has shape {value.shape}, expected {shape}"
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


def load_loop_adapter(model, num_passes, source=None):
    if getattr(model, "model_type", None) not in LOOP_MODEL_TYPES:
        raise ValueError("--loop requires a qwen4_exp model")
    path = Path(source).expanduser() if source else None
    if path is None or not path.is_dir():
        from ..model_downloads import snapshot_download

        repo, _, subdir = (
            source or f"{DEFAULT_REPO}:mlx/default_t{num_passes}"
        ).partition(":")
        if Path(subdir).is_absolute() or ".." in Path(subdir).parts:
            raise ValueError("--loop-adapter requires a relative Hub subdirectory")
        prefix = f"{subdir.rstrip('/')}/" if subdir else ""
        patterns = [f"{prefix}*"] if prefix else ["loop_adapter_mlx.*"]
        path = Path(snapshot_download(repo, allow_patterns=patterns)) / prefix
    manifest = json.loads((path / "loop_adapter_mlx.json").read_text())
    weights = mx.load(str(path / "loop_adapter_mlx.safetensors"))
    loop = Qwen4Loop(model.model.args, num_passes, manifest, weights)
    mx.eval(loop.parameters())
    layer_types = model.model.args.layer_types
    cache_types = (
        layer_types + layer_types[loop.core.start : loop.core.stop] * loop.extra_passes
    )
    model._loop_cache_config = {
        **vars(model.model.args),
        **model.args.text_config,
        "layer_types": cache_types,
        "num_hidden_layers": len(cache_types),
    }
    model.model.loop = loop
