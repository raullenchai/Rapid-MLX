"""Text-only Qwen4 MoE routing and catalog contracts; no model downloads."""

import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from rapid_mlx.api import utils as api_utils
from rapid_mlx.byom.preflight import RAPID_MODEL_TYPES
from rapid_mlx.model_auto_config import detect_model_config
from rapid_mlx.model_metadata import ModelMetadata
from rapid_mlx.spec_decode.mtp.detect import MTPEligibility, detect_mtp_eligibility
from rapid_mlx.spec_decode.mtp.dispatch import (
    dispatch_mtp_inject,
    dispatch_mtp_validate,
)
from rapid_mlx.utils.chat_template import (
    apply_chat_template,
    detect_native_reasoning_effort_levels,
    map_reasoning_effort_to_native,
)
from rapid_mlx.utils.tokenizer import _qwen4_quantization_override

QWEN4_EFFORT_CLAUSE = """
{% set reasoning_effort = reasoning_effort | default(none) %}
{% if reasoning_effort is not none and reasoning_effort not in
      ('xhigh', 'high', 'low', 'off') %}
    {{ raise_exception('Unexpected reasoning effort') }}
{% endif %}
{{ reasoning_effort }} {{ enable_thinking }}
"""


@pytest.mark.parametrize("model_type", ["qwen4_moe", "qwen4_moe_text", "qwen4_exp"])
def test_qwen4_quantization_paths_follow_wrapper(model_type):
    q8 = {"bits": 8, "group_size": 64, "mode": "affine"}
    config = {
        "model_type": model_type,
        "quantization": {
            "bits": 4,
            "group_size": 64,
            "model.embed_tokens": q8,
            "lm_head": q8,
            "model.layers.0.linear_attn.in_proj_qkv": q8,
            "model.layers.0.mlp.gate": False,
            "language_model.model.layers.0.mlp.shared_expert_gate": q8,
            "vision_tower.proj": q8,
        },
    }
    original = deepcopy(config)
    overlay = _qwen4_quantization_override(config)
    assert overlay == {
        "quantization": {
            "bits": 4,
            "group_size": 64,
            "language_model.model.embed_tokens": q8,
            "language_model.lm_head": q8,
            "language_model.model.layers.0.linear_attn.in_proj_qkv": q8,
            "language_model.model.layers.0.mlp.gate": False,
            "language_model.model.layers.0.mlp.shared_expert_gate": q8,
            "vision_tower.proj": q8,
        }
    }
    assert config == original
    assert _qwen4_quantization_override({**config, **overlay}) == overlay


def test_qwen4_fused_input_mix_override_covers_block_inject_weight():
    q8 = {"bits": 8, "group_size": 64}
    block = "model.layers.3.hyper_connection."
    config = {
        "model_type": "qwen4_moe",
        "quantization": {
            "bits": 4,
            "group_size": 64,
            block + "input_mix_weight_down": q8,
        },
    }
    quant = _qwen4_quantization_override(config)["quantization"]
    target = "language_model." + block
    assert quant[target + "input_mix_weight_down"] == q8
    assert quant[target + "block_inject_weight"] == q8

    explicit = {"bits": 4, "group_size": 32}
    config["quantization"][block + "block_inject_weight"] = explicit
    quant = _qwen4_quantization_override(config)["quantization"]
    assert quant[target + "block_inject_weight"] == explicit


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("setting", [False, True, {"bits": 8, "group_size": 32}])
def test_qwen4_per_head_quantization_maps_to_every_shard(nested, setting):
    prefix = "language_model.model.layers.0.ple.ple_embedding.ngram_embedding"
    quantization = {"bits": 4, "group_size": 64}
    quantization.update({f"{prefix}.{head}": setting for head in range(4)})
    text_config = {"ngram_size": 3, "heads_per_ngram": 2, "split_ngram_parts": 3}
    config = {"model_type": "qwen4_moe", "quantization": quantization}
    config.update({"text_config": text_config} if nested else text_config)
    overlay = _qwen4_quantization_override(config)
    expected = (
        False
        if setting is False
        else {"bits": 4, "group_size": 64, "mode": "affine"}
        | (setting if isinstance(setting, dict) else {})
    )
    assert overlay == {
        "quantization": {
            "bits": 4,
            "group_size": 64,
            **{f"{prefix}.shards.{shard}": expected for shard in range(3)},
        }
    }


def test_qwen4_partial_per_head_overrides_use_checkpoint_defaults():
    prefix = "model.layers.1.ple.ple_embedding.ngram_embedding"
    config = {
        "model_type": "qwen4_exp",
        "quantization": {
            "bits": 4,
            "group_size": 64,
            f"{prefix}.0": {"bits": 4, "group_size": 64},
        },
    }
    result = _qwen4_quantization_override(config)["quantization"]
    assert len(result) == 130  # Default: 128 PLE shards plus two scalar settings.
    assert result[f"language_model.{prefix}.shards.127"] == {
        "bits": 4,
        "group_size": 64,
        "mode": "affine",
    }


@pytest.mark.parametrize(
    "setting", [{"bits": 8}, {"group_size": 32}, {"mode": "mxfp4"}, False]
)
def test_qwen4_rejects_incompatible_per_head_quantization(setting):
    prefix = "model.layers.1.ple.ple_embedding.ngram_embedding"
    config = {
        "model_type": "qwen4_moe",
        "quantization": {"bits": 4, "group_size": 64, f"{prefix}.0": setting},
    }
    with pytest.raises(ValueError, match=r"Qwen4.*layers\.1.*heads.*agree"):
        _qwen4_quantization_override(config)


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "other", "quantization": {"model.embed_tokens": False}},
        {"model_type": "qwen4_moe"},
        {"model_type": "qwen4_exp", "quantization": None},
        {"model_type": "qwen4_moe", "quantization": {"bits": 4, "group_size": 64}},
        {
            "model_type": "qwen4_exp",
            "quantization": {"bits": 4, "group_size": 32, "mode": "affine"},
        },
    ],
)
def test_qwen4_without_per_module_overrides_is_unchanged(config):
    original = deepcopy(config)
    assert _qwen4_quantization_override(config) is None
    assert config == original


@pytest.mark.parametrize("mixed_precision", [False, True])
@pytest.mark.parametrize("caller_override", [False, True])
def test_qwen4_vendored_loader_passes_effective_quantization_overlay(
    monkeypatch, tmp_path, mixed_precision, caller_override
):
    from rapid_mlx.utils import tokenizer

    quantization = {"bits": 4, "group_size": 64}
    if mixed_precision:
        quantization["model.embed_tokens"] = {"bits": 8, "group_size": 64}
    config = {"model_type": "qwen4_moe", "quantization": quantization}
    (tmp_path / "config.json").write_text(json.dumps(config))
    caller_config = {"quantization": {**quantization, "bits": 8}}
    effective = {**config, **(caller_config if caller_override else {})}
    expected = _qwen4_quantization_override(effective) or {
        "quantization": effective["quantization"]
    }
    loader = object()
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", SimpleNamespace(load_model=loader))
    monkeypatch.setitem(
        sys.modules,
        "rapid_mlx.fp8_repack",
        SimpleNamespace(
            is_fp8_block_checkpoint=lambda _: False, load_fp8_model_online=None
        ),
    )
    monkeypatch.setattr(tokenizer, "_register_vendored_archs", lambda: None)
    monkeypatch.setattr(tokenizer, "_uses_rapid_owned_runtime", lambda _: True)

    class ReachedWeightLoaderError(Exception):
        pass

    def checked_load(actual_loader, path, *, model_config, trust_remote_code):
        assert actual_loader is loader
        assert path == tmp_path
        actual = {**config, **model_config}
        assert actual["quantization"] == expected["quantization"]
        assert model_config["model_file"] is None
        raise ReachedWeightLoaderError

    monkeypatch.setattr(tokenizer, "load_model_checked", checked_load)
    with pytest.raises(ReachedWeightLoaderError):
        tokenizer._load_with_tokenizer_fallback(
            str(tmp_path), model_config=caller_config if caller_override else None
        )


_QWEN4_ALIASES = {
    # Default alias: the 4-bit text backbone plus the native MTP head.
    "qwen4-35b": (
        "rapid-mlx/Qwen4-35B-A3B-4bit-MTP",
        "78bde02ce951cb2336663e10c2ab14ad0f5ee903",
        True,
    ),
    "qwen4-35b-a3b-4bit": (
        "mlx-community/Qwen4-35B-A3B-4bit-text",
        "a273992c21ffb7ce7fdfd67c360a6497d5bb364f",
        False,
    ),
}


@pytest.mark.parametrize("alias", sorted(_QWEN4_ALIASES))
def test_qwen4_alias_metadata(alias):
    hf_path, revision, native_mtp = _QWEN4_ALIASES[alias]
    profile = detect_model_config(alias)
    assert profile.hf_path == hf_path
    aliases = json.loads(
        (Path(__file__).parents[1] / "rapid_mlx/aliases.json").read_text()
    )
    assert aliases[alias]["revision"] == revision
    assert profile.tool_call_parser == "qwen3_coder_xml"
    assert profile.reasoning_parser == "qwen3"
    assert profile.is_moe and profile.is_hybrid and profile.is_hybrid_explicit
    assert profile.is_text_only and profile.experimental
    assert profile.min_memory_gb == 48
    assert not profile.supports_spec_decode
    # The head stays available but is opt-in: its verify round costs more than
    # the tokens it saves once plain decode runs the fused path.
    assert profile.mtp_default_enabled is False
    assert profile.supports_native_mtp is native_mtp
    if native_mtp:
        assert aliases[alias]["mtp_speculative_tokens"] == 1


@pytest.mark.parametrize("model_type", ["qwen4_moe", "qwen4_moe_text"])
def test_qwen4_moe_unaliased_text_lane(monkeypatch, tmp_path, model_type):
    config = {
        "model_type": model_type,
        "text_config": {"model_type": "qwen4_moe_text"},
        "vision_config": {"hidden_size": 1024},
        "image_token_id": 248056,
        "language_model_only": False,
    }
    metadata = ModelMetadata(
        config=config, chat_template=None, snapshot_dir=tmp_path, is_local=True
    )
    monkeypatch.setattr(api_utils, "read_model_metadata", lambda _: metadata)
    monkeypatch.setattr(api_utils, "resolve_profile", lambda _: None)
    monkeypatch.setattr(api_utils, "mllm_hybrid_runtime_supported", lambda: True)
    monkeypatch.setattr(api_utils, "checkpoint_has_multimodal_weights", lambda *_: True)
    # Even an installed vision implementation must not take this text-only port.
    monkeypatch.setattr("importlib.util.find_spec", lambda _: object())
    assert model_type in RAPID_MODEL_TYPES
    assert api_utils.mllm_arch_unsupported_but_text_vendored(str(tmp_path))
    assert not api_utils.resolve_serving_lane_decision(str(tmp_path)).is_mllm


def test_qwen4_moe_native_mtp_is_eligible_from_outer_config():
    config = {"model_type": "qwen4_moe", "text_config": {"mtp_num_hidden_layers": 1}}
    assert detect_mtp_eligibility(config) is MTPEligibility.CHAIN
    # The inner text type is never the boot-gate model_type.
    inner = {"model_type": "qwen4_moe_text", "mtp_num_hidden_layers": 1}
    assert detect_mtp_eligibility(inner) is MTPEligibility.NONE
    assert dispatch_mtp_inject(object(), "qwen4_moe_text") is False
    assert dispatch_mtp_validate(object(), "qwen4_moe_text") is False


@pytest.mark.parametrize("model_type", ["qwen4_moe", "qwen4_moe_text"])
def test_qwen4_moe_local_metadata_is_experimental_hybrid(
    monkeypatch, tmp_path, model_type
):
    from rapid_mlx import model_auto_config

    metadata = ModelMetadata(
        config={"model_type": model_type},
        chat_template=None,
        snapshot_dir=tmp_path,
        is_local=True,
    )
    monkeypatch.setattr(model_auto_config, "read_model_metadata", lambda _: metadata)
    profile = detect_model_config(str(tmp_path))
    assert profile.is_hybrid and profile.is_hybrid_explicit and profile.is_moe
    assert profile.experimental and not profile.supports_spec_decode


def test_qwen4_template_native_reasoning_effort_vocabulary():
    levels = detect_native_reasoning_effort_levels(QWEN4_EFFORT_CLAUSE)
    assert levels is not None
    for effort in ("xhigh", "high", "low", "off"):
        assert map_reasoning_effort_to_native(effort, levels) == effort


@pytest.mark.parametrize("effort", ["xhigh", "high", "low", "off"])
def test_qwen4_native_effort_reaches_renderer_without_auto_disable(effort, monkeypatch):
    from rapid_mlx.service import helpers
    from rapid_mlx.service.helpers import (
        _extract_thinking_from_request,
        maybe_auto_disable_thinking_for_casual_chat,
        maybe_auto_disable_thinking_for_tools,
    )

    request = SimpleNamespace(
        chat_template_kwargs={"reasoning_effort": effort},
        enable_thinking=None,
        reasoning_effort=None,
        reasoning_max_tokens=None,
        tools=None,
    )
    monkeypatch.setattr(helpers, "_resolve_reasoning_enabled", lambda _: True)
    assert maybe_auto_disable_thinking_for_casual_chat(request) is False
    request.tools = [{"type": "function"}]
    assert maybe_auto_disable_thinking_for_tools(request) is False
    seen = []

    def render(messages, **kwargs):
        seen.append(kwargs)
        return "rendered"

    tokenizer = SimpleNamespace(
        chat_template=QWEN4_EFFORT_CLAUSE, apply_chat_template=render
    )
    assert (
        apply_chat_template(
            tokenizer,
            [{"role": "user", "content": "hello"}],
            model_name="qwen4-35b",
            enable_thinking=_extract_thinking_from_request(request),
            chat_template_kwargs=request.chat_template_kwargs,
        )
        == "rendered"
    )
    assert seen[0]["reasoning_effort"] == effort
    assert seen[0]["enable_thinking"] is (effort != "off")


def test_qwen4_top_level_effort_maps_to_template_without_token_cap():
    from rapid_mlx.service.helpers import maybe_apply_reasoning_effort

    request = SimpleNamespace(
        reasoning_effort="high", chat_template_kwargs=None, reasoning_max_tokens=None
    )
    assert maybe_apply_reasoning_effort(request, chat_template=QWEN4_EFFORT_CLAUSE)
    assert request.chat_template_kwargs == {"reasoning_effort": "high"}
    assert request.reasoning_max_tokens is None


def test_qwen4_renderer_native_off_without_explicit_boolean():
    seen = []
    tokenizer = SimpleNamespace(
        chat_template=QWEN4_EFFORT_CLAUSE,
        apply_chat_template=lambda messages, **kwargs: (
            seen.append(kwargs) or "rendered"
        ),
    )
    apply_chat_template(
        tokenizer,
        [{"role": "user", "content": "hello"}],
        chat_template_kwargs={"reasoning_effort": "off"},
    )
    assert seen[0]["enable_thinking"] is False


def test_qwen4_moe_text_model_resolves_for_native_mtp():
    from types import SimpleNamespace

    from rapid_mlx.spec_decode.mtp.dispatch import (
        _MTP_INJECT_DISPATCH,
        _MTP_VALIDATE_DISPATCH,
    )
    from rapid_mlx.spec_decode.mtp.qwen4_exp_inject import _resolve_inner

    inner = SimpleNamespace(model_type="qwen4_moe_text")
    assert _resolve_inner(SimpleNamespace(language_model=inner)) is inner
    assert _resolve_inner(inner) is inner
    assert _MTP_INJECT_DISPATCH["qwen4_moe"] == _MTP_INJECT_DISPATCH["qwen4_exp"]
    assert _MTP_VALIDATE_DISPATCH["qwen4_moe"] == _MTP_VALIDATE_DISPATCH["qwen4_exp"]
