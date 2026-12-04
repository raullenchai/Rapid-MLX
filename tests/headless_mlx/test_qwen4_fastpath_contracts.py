"""Host dispatch contracts; no Metal arithmetic is simulated as kernel evidence."""

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rapid_mlx._env import env_falsey

ROOT = Path(__file__).resolve().parents[2]


def load_host_module(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / (name.replace(".", "/") + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def qwen4(monkeypatch):
    module = ModuleType("rapid_mlx.models.qwen4_exp")
    module.GatedDeltaNet = type("GatedDeltaNet", (), {})
    module.SparseMoeBlock = type("SparseMoeBlock", (), {})
    module._moe_route = object()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def test_gdn_native_installer_packs_only_exact_qwen4_instances(monkeypatch, qwen4):
    fusion = load_host_module("rapid_mlx.gdn_in_proj_fusion")
    layer, other = qwen4.GatedDeltaNet(), object()
    parts = [SimpleNamespace() for _ in range(4)]
    monkeypatch.setattr(fusion, "_can_fuse", lambda g: not hasattr(g, "in_proj_fused"))
    monkeypatch.setattr(
        fusion, "_probe_projection_parity", lambda g: frozenset({"bf16"})
    )
    monkeypatch.setattr(fusion, "_proj_modules", lambda g: parts)
    clears = []
    fusion.mx = SimpleNamespace(clear_cache=lambda: clears.append(True))

    def pack(g, dtypes, *, retain_split):
        assert dtypes == {"bf16"} and retain_split
        g.in_proj_fused = SimpleNamespace(
            weight=np.arange(12), scales=np.arange(12) + 12, biases=np.arange(12) + 24
        )
        g._rapid_gdn_bounds = [3, 6, 9, 12]

    monkeypatch.setattr(fusion, "_fuse_one", pack)
    model = SimpleNamespace(named_modules=lambda: [("other", other), ("gdn", layer)])
    assert fusion._install_qwen4(model) == 1
    for index, part in enumerate(parts):
        for name in ("weight", "scales", "biases"):
            view = getattr(part, name)
            full = getattr(layer.in_proj_fused, name)
            assert np.shares_memory(view, full)
            np.testing.assert_array_equal(view, full[index * 3 : (index + 1) * 3])
    assert fusion._install_qwen4(model) == 0
    assert clears == [True]


def test_gdn_native_probe_decline_preserves_model(monkeypatch, qwen4):
    fusion = load_host_module("rapid_mlx.gdn_in_proj_fusion")
    layer = qwen4.GatedDeltaNet()
    monkeypatch.setattr(fusion, "_can_fuse", lambda g: True)
    monkeypatch.setattr(fusion, "_probe_projection_parity", lambda g: frozenset())
    monkeypatch.setattr(
        fusion, "_fuse_one", Mock(side_effect=AssertionError("mutation"))
    )
    model = SimpleNamespace(named_modules=lambda: [("gdn", layer)])
    assert fusion._install_qwen4(model) == 0
    assert not vars(layer)


@pytest.mark.parametrize(
    "kind,switch",
    [
        ("router", "RAPID_MLX_QWEN35_MOE_ROUTER"),
        ("affine4", "RAPID_MLX_QWEN35_AFFINE4"),
    ],
)
def test_moe_wrappers_preserve_qwen4_verify_and_opt_out(monkeypatch, kind, switch):
    if kind == "router":
        precision = ModuleType("rapid_mlx.compiled_precision")
        precision.gate_sigmoid = lambda x: x
        monkeypatch.setitem(sys.modules, precision.__name__, precision)
        module = load_host_module("rapid_mlx.qwen35_moe_router")
    else:
        module = load_host_module("rapid_mlx.patches.qwen35_affine4")

    class Block:
        training = False

        def __call__(self, x, *, target_verify=False):
            return "verify" if target_verify else "stock"

    Block.__module__ = "rapid_mlx.models.qwen4_exp"
    block = Block()
    monkeypatch.setenv(switch, "1")
    x = SimpleNamespace(ndim=3, shape=(1, 1, 2048), dtype="bf16")
    module.mx = SimpleNamespace(bfloat16="bf16", array=object)
    if kind == "router":
        monkeypatch.setattr(module, "_eligible", lambda *a: True)
        # Only the eligible branch may reach softmax; stop before tensor math.
        module.mx.softmax = Mock(side_effect=RuntimeError("fused reached"))
        block.gate = lambda x: x
    else:
        block._rapid_affine4 = True
        monkeypatch.setattr(
            module, "forward", Mock(side_effect=RuntimeError("fused reached"))
        )
    module._patch_class(Block)
    with pytest.raises(RuntimeError, match="fused reached"):
        block(x, target_verify=False)
    assert block(x, target_verify=True) == "verify"
    monkeypatch.setenv(switch, "0")
    assert block(x, target_verify=False) == "stock"
    monkeypatch.setenv(switch, "1")
    block.training = True
    assert block(x, target_verify=False) == "stock"


def test_affine4_registers_native_qwen4_class(qwen4):
    module = load_host_module("rapid_mlx.patches.qwen35_affine4")
    assert qwen4.SparseMoeBlock in module._block_classes()


@pytest.mark.parametrize("probe", [True, False])
def test_router_installer_enrolls_qwen4_only_after_probe(monkeypatch, qwen4, probe):
    module = load_host_module("rapid_mlx.qwen35_moe_router")
    module.mx = SimpleNamespace(
        metal=SimpleNamespace(is_available=lambda: True),
        bfloat16="bf16",
        float16="fp16",
    )
    monkeypatch.setattr(module, "install_enabled", lambda *a, **k: True)
    probes = []
    monkeypatch.setattr(module, "_probe", lambda *a: probes.append(a) or probe)
    patches = []
    monkeypatch.setattr(module, "_patch_class", patches.append)
    block = qwen4.SparseMoeBlock()
    block.num_experts, block.top_k, block.norm_topk_prob = 256, 8, True
    model = SimpleNamespace(named_modules=lambda: [("mlp", block)])
    monkeypatch.setenv("RAPID_MLX_QWEN35_MOE_ROUTER", "1")
    assert module.install_qwen35_moe_router(model) == int(probe)
    assert bool(getattr(block, module._TAG, False)) == probe
    assert patches == ([type(block)] if probe else [])
    assert probes
    assert all(args[-1] is qwen4._moe_route for args in probes)
    monkeypatch.setenv("RAPID_MLX_QWEN35_MOE_ROUTER", "0")
    assert module.install_qwen35_moe_router(model) == 0


def native_text_call():
    """Execute the actual model-loop method with inert layer/cache seams."""
    source = ast.parse((ROOT / "rapid_mlx/models/qwen4_exp.py").read_text())
    cls = next(
        n
        for n in source.body
        if isinstance(n, ast.ClassDef) and n.name == "Qwen4ExpTextModel"
    )
    call = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__"
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            call,
        ],
        type_ignores=[],
    )
    submitted = []
    namespace = dict(
        mx=SimpleNamespace(tile=np.tile, async_eval=submitted.append),
        env_falsey=env_falsey,
        create_ssm_mask=lambda *a: None,
        create_attention_mask=lambda *a: None,
    )
    exec(
        compile(ast.fix_missing_locations(module), "qwen4-native-loop", "exec"),
        namespace,
    )
    return namespace["__call__"], submitted


@pytest.mark.parametrize(
    "rows,batch,option,expected",
    [
        (1, 1, "plain", 2),
        (8, 1, "plain", 2),
        (9, 1, "plain", 0),
        (1, 2, "plain", 0),
        (1, 1, "return_hidden", 0),
        (1, 1, "record_rollback", 0),
        (1, 1, "record_qsa_rollback", 0),
        (1, 1, "training", 0),
    ],
)
def test_native_eager_loop_submits_only_supported_calls(
    monkeypatch, rows, batch, option, expected
):
    call, submitted = native_text_call()

    class Layer:
        is_linear = True

        def __call__(self, value, **kwargs):
            return value + 1

    owner = SimpleNamespace(
        args=SimpleNamespace(hc_count=4),
        layers=[Layer(), Layer()],
        training=option == "training",
        _linear_index=0,
        _attention_index=None,
        embed_tokens=lambda x: x[..., None],
        hyper_connection_mixer=lambda x: x,
    )
    tokens = np.zeros((batch, rows), dtype=np.int32)
    kwargs = {option: True} if option not in {"plain", "training"} else {}
    monkeypatch.setenv("RAPID_MLX_QWEN4_EAGER_LAYER_DISPATCH", "0")
    original = call(owner, tokens, **kwargs)
    assert not submitted
    monkeypatch.setenv("RAPID_MLX_QWEN4_EAGER_LAYER_DISPATCH", "1")
    actual = call(owner, tokens, **kwargs)
    assert len(submitted) == expected
    np.testing.assert_array_equal(actual, original)
