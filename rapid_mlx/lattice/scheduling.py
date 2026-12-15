# SPDX-License-Identifier: Apache-2.0
"""Request scheduling policy shared by text and MLLM text-only consumers."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import cast

from . import ModelProfile, model_profile, resolve, runtime_context
from .mtp import _expert_quantization


def scheduling_value(name: str, model, *, mode: str = "plain", batch: int = 1) -> float:
    """Resolve with the loaded model and device facts, outside token loops."""
    import mlx.core as mx

    model = getattr(model, "language_model", model)
    args = getattr(model, "args", None)
    config = vars(args) if hasattr(args, "__dict__") else {}
    profile = model_profile(config)
    if profile.family == "qwen3_5_text" and not profile.num_experts:
        # Live text args omit quantization; declarations cannot qualify mixed weights.
        quant = _expert_quantization(model, dense=True)
        profile = replace(profile, bits=None, group_size=None, quant_mode="unknown")
        if quant is not None:
            profile = replace(
                profile, bits=quant[0], group_size=quant[1], quant_mode=quant[2]
            )
    context = runtime_context(mx.device_info(), model=profile, mode=mode, batch=batch)
    return cast(float, resolve(name, context).value)


def skip_prefix_boundary(
    model, uncached_tokens: int, *, mode: str = "plain", batch: int = 1
) -> bool:
    """Strictly short tails trade a boundary snapshot for fewer forwards."""
    return uncached_tokens < scheduling_value(
        "prefix_boundary_min_tokens", model, mode=mode, batch=batch
    )


logger = logging.getLogger(__name__)


def _runtime_device_info() -> Mapping[str, object]:
    """Prefer MLX facts, falling back to the platform chip name."""
    try:
        import mlx.core as mx

        info = mx.device_info()
        if isinstance(info, Mapping) and info:
            return dict(info)
    except Exception:
        pass
    from ..chip_tier import detect_chip_tier

    tier = detect_chip_tier()
    return {"device_name": tier.raw} if tier.raw else {}


def step_workgroup_duty_switch_enabled(
    device_info: Mapping[str, object] | None = None,
) -> bool:
    """Resolve placement once at initialization; failures keep plain workgroup."""
    try:
        info = _runtime_device_info() if device_info is None else device_info
        context = runtime_context(
            info, model=ModelProfile(family="step_workgroup_runtime")
        )
        return cast(bool, resolve("step_workgroup_duty_switch", context).value)
    except Exception:
        logger.debug("Step workgroup duty policy unavailable", exc_info=True)
        return False


def qwen4_eager_dispatch_interval(
    device_info: Mapping[str, object] | None = None,
) -> int:
    """Resolve the mid-graph submission interval once; failures keep 10."""
    try:
        info = _runtime_device_info() if device_info is None else device_info
        context = runtime_context(
            info, model=ModelProfile(family="qwen4_eager_dispatch_runtime")
        )
        value = resolve("qwen4_eager_dispatch_interval", context).value
        if type(value) is not int or not 1 <= value <= 64:
            raise ValueError(f"invalid interval {value!r}")
        return value
    except Exception:
        logger.debug("Qwen4 eager dispatch interval unavailable", exc_info=True)
        return 10
