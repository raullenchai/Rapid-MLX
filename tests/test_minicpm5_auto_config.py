"""MiniCPM5 builds without an alias get the same parsers as the ones with one."""

import pytest

from rapid_mlx.model_auto_config import detect_model_config


@pytest.mark.parametrize(
    ("path", "is_moe"),
    [
        ("mlx-community/MiniCPM5-2B-8bit", False),
        ("openbmb/MiniCPM5-1B", False),
        ("someone/MiniCPM5-15B-A2.5B-8bit", True),
    ],
)
def test_minicpm5_builds_parse_tool_calls(path: str, is_moe: bool) -> None:
    config = detect_model_config(path)
    assert config is not None
    assert config.tool_call_parser == "minicpm"
    assert config.reasoning_parser == "qwen3"
    assert config.is_moe is is_moe


def test_vision_model_keeps_its_own_parser() -> None:
    config = detect_model_config("mlx-community/MiniCPM-V-4.7-1B-8bit")
    assert config is not None
    assert config.tool_call_parser == "qwen3_coder_xml"
