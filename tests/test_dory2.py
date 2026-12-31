import json
import sys
from types import ModuleType

import pytest

from rapid_mlx.byom.preflight import RAPID_MODEL_TYPES, architecture_supported
from rapid_mlx.model_auto_config import (
    config_declares_linear_attention,
    detect_model_config,
)
from rapid_mlx.model_load_errors import load_model_checked


def test_dory2_checkpoint_profile(tmp_path):
    config = {
        "model_type": "dory2",
        "block_types": ["full_attention", "linear_attention", "mlp"],
    }
    (tmp_path / "config.json").write_text(json.dumps(config))

    profile = detect_model_config(str(tmp_path))

    assert config_declares_linear_attention(config)
    assert profile.is_hybrid
    assert profile.is_hybrid_explicit
    assert profile.is_text_only
    assert not profile.supports_spec_decode
    assert profile.tool_call_parser == "qwen3_coder_xml"
    assert profile.reasoning_parser == "qwen3"


def test_native_dory2_load_without_checkpoint_python(tmp_path, monkeypatch):
    config = {"model_type": "dory2", "architectures": ["Dory2ForCausalLM"]}
    (tmp_path / "config.json").write_text(json.dumps(config))
    # The checkpoint may ship Python for other tools without selecting it.
    (tmp_path / "dory2.py").write_text("raise AssertionError('checkpoint Python')")
    monkeypatch.setenv("RAPID_MLX_TRUST_REMOTE_CODE", "0")

    native = ModuleType("rapid_mlx.models.dory2_native")
    classes = object(), object()

    def get_model_classes(config):
        return classes

    native.get_model_classes = get_model_classes
    monkeypatch.setitem(sys.modules, native.__name__, native)

    def loader(path, *, get_model_classes):
        assert path == tmp_path
        assert get_model_classes(config=config) == classes
        return object(), config

    assert architecture_supported(config, RAPID_MODEL_TYPES) is True
    assert load_model_checked(loader, tmp_path)[1] == config


def test_dory2_trellis_decode_uses_portable_threadgroup(tmp_path, monkeypatch):
    config = {
        "model_type": "dory2",
        "model_file": "dory2_tcq.py",
        "trellis": {"model.layers.0.mixer.q_proj": 48},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "dory2_tcq.py").touch()
    monkeypatch.delenv("RAPID_MLX_TRUST_REMOTE_CODE", raising=False)

    def kernel_factory(name):
        def launch(**dispatch):
            return name, dispatch

        return launch

    class Model:
        def __init__(self):
            self.model_type = "dory2"

    monkeypatch.setitem(globals(), "_kernel", kernel_factory)

    def loader(path):
        assert path == tmp_path
        return Model(), config

    with pytest.raises(ValueError, match="explicitly opt in"):
        load_model_checked(loader, tmp_path)
    assert globals()["_kernel"] is kernel_factory

    model, _ = load_model_checked(loader, tmp_path, trust_remote_code=True)
    factory = model.__init__.__globals__["_kernel"]
    dispatch = {
        "grid": (3072, 1, 1),
        "threadgroup": (1024, 1, 1),
        "template": [("S", 8), ("IT", 128)],
    }
    assert factory("few")(**dispatch) == (
        "few",
        {
            "grid": (1536, 1, 1),
            "threadgroup": (512, 1, 1),
            "template": [("S", 4), ("IT", 128)],
        },
    )
    assert factory("dense")(**dispatch) == ("dense", dispatch)
    small_dispatch = {
        "grid": (1536, 1, 1),
        "threadgroup": (512, 1, 1),
        "template": [("S", 4), ("IT", 128)],
    }
    assert factory("few")(**small_dispatch) == ("few", small_dispatch)
