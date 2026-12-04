"""Text-only Qwen4 MoE routing and catalog contracts; no model downloads."""

import json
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

QWEN4_EFFORT_CLAUSE = """
{% set reasoning_effort = reasoning_effort | default(none) %}
{% if reasoning_effort is not none and reasoning_effort not in
      ('xhigh', 'high', 'low', 'off') %}
    {{ raise_exception('Unexpected reasoning effort') }}
{% endif %}
{{ reasoning_effort }} {{ enable_thinking }}
"""


@pytest.mark.parametrize("alias", ["qwen4-35b", "qwen4-35b-a3b-4bit"])
def test_qwen4_alias_metadata(alias):
    profile = detect_model_config(alias)
    assert profile.hf_path == "mlx-community/Qwen4-35B-A3B-4bit-text"
    aliases = json.loads(
        (Path(__file__).parents[1] / "rapid_mlx/aliases.json").read_text()
    )
    assert aliases[alias]["revision"] == "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"
    assert profile.tool_call_parser == "qwen3_coder_xml"
    assert profile.reasoning_parser == "qwen3"
    assert profile.is_moe and profile.is_hybrid and profile.is_hybrid_explicit
    assert profile.is_text_only and profile.experimental
    assert profile.min_memory_gb == 48
    assert not profile.supports_spec_decode
    assert not profile.mtp_default_enabled
    assert not profile.supports_native_mtp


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


@pytest.mark.parametrize("model_type", ["qwen4_moe", "qwen4_moe_text"])
def test_qwen4_moe_does_not_enable_mtp(model_type):
    config = {"model_type": model_type, "text_config": {"mtp_num_hidden_layers": 1}}
    assert detect_mtp_eligibility(config) is MTPEligibility.NONE
    assert dispatch_mtp_inject(object(), model_type) is False
    assert dispatch_mtp_validate(object(), model_type) is False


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
