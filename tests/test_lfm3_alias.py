import json

import pytest

from rapid_mlx import model_sizes
from rapid_mlx.model_aliases import resolve_profile
from rapid_mlx.tool_parsers import ToolParserManager


@pytest.mark.parametrize(
    ("precision", "revision", "size"),
    [
        ("4bit", "91f34088d6946482cbcae11b85d4657093618c34", 991_047_422),
        ("8bit", "ee7667f3cfccb2a41725f91820531823fcabc6b7", 1_855_254_842),
    ],
)
def test_lfm3_alias_profile(precision, revision, size):
    profile = resolve_profile(f"lfm3-1.7b-{precision}")
    assert profile.hf_path == f"LiquidAI/LFM3-1.7B-MLX-{precision}"
    assert profile.revision == revision
    assert profile.min_memory_gb == 8
    assert profile.tool_call_parser == "nemotron"
    assert profile.reasoning_parser == "qwen3"
    assert profile.is_hybrid and not profile.supports_spec_decode
    assert not profile.supports_image_input and not profile.is_moe
    assert model_sizes.size_bytes(profile.hf_path) == size


def test_lfm3_template_tool_calls():
    parser = ToolParserManager.get_tool_parser("nemotron")(None)
    text = (
        "Before <tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nParis & Lyon\n</parameter>\n"
        '<parameter=options>\n{"units": ["C", "F"]}\n</parameter>\n'
        "</function>\n</tool_call>\n\n<tool_call>\n<function=other>\n"
        '<parameter=message>\nhello "world"\n</parameter>\n'
        "</function>\n</tool_call> After"
    )
    result = parser.extract_tool_calls(text)
    assert result.tools_called and len(result.tool_calls) == 2
    assert json.loads(result.tool_calls[0]["arguments"]) == {
        "city": "Paris & Lyon",
        "options": {"units": ["C", "F"]},
    }
    assert json.loads(result.tool_calls[1]["arguments"]) == {"message": 'hello "world"'}
    assert result.content == "Before  After"
    parser.reset()
    current = ""
    content = ""
    calls = []
    for char in text:
        previous, current = current, current + char
        delta = parser.extract_tool_calls_streaming(previous, current, char) or {}
        content += delta.get("content", "") or ""
        calls.extend(delta.get("tool_calls", []))
    assert len(calls) == 2
    assert json.loads(calls[0]["function"]["arguments"]) == {
        "city": "Paris & Lyon",
        "options": {"units": ["C", "F"]},
    }
    assert json.loads(calls[1]["function"]["arguments"]) == {"message": 'hello "world"'}
    assert "<" not in content
    assert "Before" in content and "After" in content


@pytest.mark.parametrize(
    ("precision", "revision", "size"),
    [
        ("4bit", "d0d7edaf1b462161720898e46687c6fdaae6caee", 1_608_936_389),
        ("8bit", "83336d5be3874a2bdd3297bde77b2114dbd3a816", 2_234_045_143),
    ],
)
def test_lfm3_vl_alias_profile(precision, revision, size):
    profile = resolve_profile(f"lfm3-vl-2b-{precision}")
    assert profile.hf_path == f"LiquidAI/LFM3-VL-2B-MLX-{precision}"
    assert profile.revision == revision
    assert profile.model_type == "lfm3_vl"
    assert profile.supports_image_input and profile.is_hybrid
    assert profile.min_memory_gb == profile.vision_min_memory_gb == 8
    assert profile.tool_call_parser == "nemotron"
    assert profile.reasoning_parser == "qwen3"
    assert not profile.supports_spec_decode and not profile.is_moe
    assert model_sizes.size_bytes(profile.hf_path) == size
