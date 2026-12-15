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
        fusion, "_probe_projection_parity", lambda g, **_: frozenset({"bf16"})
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
    monkeypatch.setattr(fusion, "_probe_projection_parity", lambda g, **_: frozenset())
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

        def _routed_output(self, x, indices, scores, *, target_verify=False):
            return "verify"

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
    if kind == "router":
        with pytest.raises(RuntimeError, match="fused reached"):
            block(x, target_verify=True)
    else:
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
        _eager_dispatch_interval=lambda: 10,
    )
    from rapid_mlx.qwen4_fastpath_stats import record, trace_forward

    namespace.update(record_fastpath=record, trace_forward=trace_forward)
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
        (1, 1, "return_hidden", 2),
        (2, 1, "record_rollback", 2),
        (3, 1, "record_qsa_rollback", 2),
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
            assert kwargs["target_verify"] == (
                option in {"return_hidden", "record_rollback"}
            )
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


def test_head_enrollment_runs_in_dependency_order_and_only_on_head(monkeypatch):
    from rapid_mlx import moe_fusion, qwen35_moe_router
    from rapid_mlx.patches import qwen35_affine4
    from rapid_mlx.spec_decode.mtp.qwen4_exp_inject import _install_head_fastpaths

    head = object()
    calls = []
    for module, name in (
        (moe_fusion, "fuse_gate_up"),
        (qwen35_moe_router, "install_qwen35_moe_router"),
        (qwen35_affine4, "install_qwen35_affine4"),
    ):
        monkeypatch.setattr(
            module, name, lambda model, name=name: calls.append((name, model))
        )
    _install_head_fastpaths(head)
    assert calls == [
        (name, head)
        for name in (
            "fuse_gate_up",
            "install_qwen35_moe_router",
            "install_qwen35_affine4",
        )
    ]


@pytest.mark.parametrize("valid", [False, True])
@pytest.mark.parametrize("training", [False, True])
def test_injection_enrolls_after_weight_validation(monkeypatch, qwen4, valid, training):
    import mlx.core as mx

    from rapid_mlx import gdn_in_proj_fusion
    from rapid_mlx.models import qwen4_norm_convention
    from rapid_mlx.spec_decode.mtp import qwen4_exp_inject as inject

    class Inner:
        model_type = "qwen4_moe_text"
        args = SimpleNamespace(mtp_num_hidden_layers=1)

    inner = Inner()
    inner.training = training
    head = SimpleNamespace(
        parameters=lambda: {},
        load_weights=lambda *a, **k: calls.append("load"),
        train=lambda mode: calls.append(("training", mode)),
    )
    calls = []
    monkeypatch.setattr(inject, "_build_mtp", lambda _inner, _sidecar=None: head)
    monkeypatch.setattr(inject, "_mtp_weight_files", lambda _: ["weights"])
    tensor = SimpleNamespace(shape=(1,))
    # Patch through the module dict: undoing ``setattr`` on the shared inert
    # MLX stub deletes the attribute for every later test in the process.
    monkeypatch.setitem(
        vars(sys.modules["mlx.utils"]), "tree_flatten", lambda _: [("weight", tensor)]
    )
    monkeypatch.setitem(
        vars(mx), "load", lambda _: {"mtp.weight": tensor} if valid else {}
    )
    monkeypatch.setitem(vars(mx), "eval", lambda *a: None)
    monkeypatch.setattr(qwen4, "ZeroCenteredRMSNorm", object, raising=False)
    monkeypatch.setattr(
        qwen4_norm_convention, "apply_qwen4_norm_convention", lambda *a: None
    )
    monkeypatch.setattr(
        inject, "_install_head_fastpaths", lambda m: calls.append(("head", m))
    )
    monkeypatch.setattr(
        gdn_in_proj_fusion,
        "fuse_gdn_in_proj",
        lambda m, **kw: calls.append(("target", m, kw)),
    )
    assert inject.inject_qwen4_exp_mtp_support(inner, mtp_sidecar="weights") == valid
    assert calls == (
        [
            "load",
            ("training", training),
            ("head", head),
            ("target", inner, {"retain_split": True}),
        ]
        if valid
        else []
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_native_verify_projection_uses_qualified_packing(monkeypatch, enabled):
    """Run the actual native projection/dispatch prefix with inert arrays."""
    source = ast.parse((ROOT / "rapid_mlx/models/qwen4_exp.py").read_text())
    cls = next(
        n
        for n in source.body
        if isinstance(n, ast.ClassDef) and n.name == "GatedDeltaNet"
    )
    call = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__"
    )
    # Stop after the early fused-return branch; recurrence arithmetic requires MLX.
    stop = next(
        i
        for i, n in enumerate(call.body)
        if isinstance(n, ast.If) and ast.unparse(n.test) == "fused is not None"
    )
    call.body = call.body[: stop + 1]
    from rapid_mlx import gdn_in_proj_fusion as fusion
    from rapid_mlx.qwen4_fastpath_stats import record

    packed = Mock(return_value=(1, 2, 3, 4))
    monkeypatch.setattr(fusion, "_fused_projections", packed)
    monkeypatch.setenv("RAPID_MLX_GDN_IN_PROJ_FUSION", str(int(enabled)))
    namespace = dict(
        env_falsey=env_falsey,
        record_fastpath=record,
        __name__="rapid_mlx.models.qwen4_exp",
    )
    module = ast.parse("from __future__ import annotations")
    module.body.append(call)
    exec(
        compile(ast.fix_missing_locations(module), "qwen4-projection", "exec"),
        namespace,
    )
    layer = SimpleNamespace(
        in_proj_fused=object(),
        training=False,
        _try_installed_fused_decode=lambda *a, **k: None,
        _try_fused_decode=lambda *a, **k: "done",
        **{
            name: lambda x: 0
            for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
        },
    )
    assert (
        namespace["__call__"](
            layer, SimpleNamespace(shape=(1, 2, 128)), record_rollback=True
        )
        == "done"
    )
    assert packed.call_count == int(enabled)


@pytest.mark.parametrize("rows", [1, 2])
def test_all_on_mtp_target_excludes_approximate_experts(monkeypatch, rows):
    """A parked singleton and a verify slab must share the target's math."""
    affine = load_host_module("rapid_mlx.patches.qwen35_affine4")

    class Block:
        training = False
        _rapid_affine4 = True

        def __call__(self, x, *, target_verify=False):
            return x + 1

    Block.__module__ = "rapid_mlx.models.qwen4_exp"
    affine.mx = SimpleNamespace(bfloat16=np.dtype("float32"))
    fused = Mock(side_effect=lambda block, x: x + 0.5)
    monkeypatch.setattr(affine, "forward", fused)
    affine._patch_class(Block)
    block = Block()
    call, submitted = native_text_call()

    class Layer:
        is_linear = True

        def __call__(self, x, **kwargs):
            return block(x, target_verify=kwargs["target_verify"])

    owner = SimpleNamespace(
        args=SimpleNamespace(hc_count=4),
        layers=[Layer()],
        training=False,
        _linear_index=0,
        _attention_index=None,
        embed_tokens=lambda x: np.zeros((*x.shape, 512), dtype=np.float32),
        hyper_connection_mixer=lambda x: x,
    )
    tokens = np.zeros((1, rows), np.int32)
    for eager in ("0", "1"):
        monkeypatch.setenv("RAPID_MLX_QWEN4_EAGER_LAYER_DISPATCH", eager)
        for enabled in ("0", "1"):
            monkeypatch.setenv("RAPID_MLX_QWEN35_AFFINE4", enabled)
            output, hidden = call(
                owner, tokens, return_hidden=True, record_rollback=rows > 1
            )
            np.testing.assert_array_equal(output, np.ones_like(output))
            np.testing.assert_array_equal(hidden, output)
    fused.assert_not_called()
    assert len(submitted) == 2
    # Ordinary decode/draft is still eligible for the existing affine kernel.
    np.testing.assert_array_equal(call(owner, tokens), np.full((1, rows, 2048), 0.5))
    fused.assert_called_once()
