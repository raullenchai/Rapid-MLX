# SPDX-License-Identifier: Apache-2.0
"""Contracts for Qwen3.5-family fused GDN single-token decode."""

from __future__ import annotations

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.requires_mlx

import mlx.nn as nn

from rapid_mlx import gdn_in_proj_fusion
from rapid_mlx import qwen35_fused_gdn_decode as fused
from rapid_mlx.kernels import qwen4_fused_gdn_decode as shared_kernel


@pytest.fixture(autouse=True)
def isolated_float32_silu_qualification():
    shared_kernel._qwen35_conv_silu_precise_float32.cache_clear()
    yield
    shared_kernel._qwen35_conv_silu_precise_float32.cache_clear()


class _Cache:
    def __init__(self):
        self.cache = [
            mx.zeros((1, 3, fused._CONV_DIM), dtype=mx.bfloat16),
            mx.zeros((1, 32, 128, 128), dtype=mx.float32),
        ]
        self.lengths = None
        self.advanced = 0

    def __getitem__(self, index):
        return self.cache[index]

    def __setitem__(self, index, value):
        self.cache[index] = value

    def advance(self, amount):
        self.advanced += amount


def _layer(**overrides):
    values = {
        fused._TAG: True,
        "training": False,
        "hidden_size": 2048,
        "sharding_group": None,
        "in_proj_fused": object(),
        "num_k_heads": 16,
        "num_v_heads": 32,
        "head_k_dim": 128,
        "head_v_dim": 128,
        "conv_kernel_size": 4,
        "conv1d": SimpleNamespace(
            weight=mx.zeros((fused._CONV_DIM, 4, 1), dtype=mx.bfloat16)
        ),
        "A_log": mx.zeros((32,), dtype=mx.bfloat16),
        "dt_bias": mx.zeros((32,), dtype=mx.bfloat16),
        "norm": SimpleNamespace(weight=mx.ones((128,), dtype=mx.bfloat16), eps=1e-6),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_admission_is_single_token_bf16_and_complete_cache_only():
    layer = _layer()
    cache = _Cache()
    decode = mx.zeros((1, 1, 2048), dtype=mx.bfloat16)
    assert fused._eligible(layer, decode, None, cache)
    assert not fused._eligible(
        layer, mx.zeros((1, 2, 2048), dtype=mx.bfloat16), None, cache
    )
    assert not fused._eligible(
        layer, mx.zeros((1, 1, 2048), dtype=mx.float16), None, cache
    )
    assert not fused._eligible(layer, decode, mx.ones((1, 1)), cache)
    cache.lengths = mx.array([1])
    assert not fused._eligible(layer, decode, None, cache)
    cache.lengths = None
    cache.left_padding = mx.array([0])
    assert not fused._eligible(layer, decode, None, cache)

    class BrokenInput:
        @property
        def shape(self):
            raise OSError("shape unavailable")

    assert not fused._eligible(layer, BrokenInput(), None, _Cache())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_v_heads", 48),
        ("head_k_dim", 64),
        ("conv_kernel_size", 3),
        ("hidden_size", 4096),
        ("in_proj_fused", None),
    ],
)
def test_structural_gate_rejects_unknown_geometry(field, value):
    layer = _layer(**{field: value})
    if field == "in_proj_fused":
        delattr(layer, field)
    assert not fused._structurally_eligible(layer)


def test_structural_gate_fails_closed_on_unknown_object():
    assert not fused._structurally_eligible(object())


def test_layer_dtype_fails_closed_on_unreadable_layer():
    assert fused._layer_dtype(object()) is None


def test_structural_gate_and_admission_accept_split_vlm_projections():
    layer = _layer()
    delattr(layer, "in_proj_fused")
    for name, rows in {
        "in_proj_qkv": fused._CONV_DIM,
        "in_proj_z": fused._VALUE_DIM,
        "in_proj_b": fused._NUM_VALUE_HEADS,
        "in_proj_a": fused._NUM_VALUE_HEADS,
    }.items():
        setattr(layer, name, nn.Linear(1, rows, bias=False))
    assert fused._structurally_eligible(layer)
    assert fused._eligible(
        layer,
        mx.zeros((1, 1, 2048), dtype=mx.bfloat16),
        None,
        _Cache(),
    )


def test_split_projection_path_preserves_declared_order():
    layer = SimpleNamespace(
        in_proj_qkv=lambda inputs: ("qkv", inputs),
        in_proj_z=lambda inputs: ("z", inputs),
        in_proj_b=lambda inputs: ("b", inputs),
        in_proj_a=lambda inputs: ("a", inputs),
    )
    inputs = object()
    assert fused._project_inputs(layer, inputs) == (
        ("qkv", inputs),
        ("z", inputs),
        ("b", inputs),
        ("a", inputs),
    )


def test_split_projection_gate_rejects_wrong_output_geometry():
    layer = _layer()
    delattr(layer, "in_proj_fused")
    layer.in_proj_qkv = nn.Linear(1, fused._CONV_DIM - 1, bias=False)
    layer.in_proj_z = nn.Linear(1, fused._VALUE_DIM, bias=False)
    layer.in_proj_b = nn.Linear(1, fused._NUM_VALUE_HEADS, bias=False)
    layer.in_proj_a = nn.Linear(1, fused._NUM_VALUE_HEADS, bias=False)
    assert not fused._structurally_eligible(layer)


def test_projected_admission_requires_exact_shape_and_dtype():
    layer = _layer()
    cache = _Cache()
    qkv = mx.zeros((1, 1, fused._CONV_DIM), dtype=mx.bfloat16)
    z = mx.zeros((1, 1, fused._VALUE_DIM), dtype=mx.bfloat16)
    gates = mx.zeros((1, 1, fused._NUM_VALUE_HEADS), dtype=mx.bfloat16)
    assert fused._projected_eligible(layer, qkv, z, gates, gates, cache)
    assert not fused._projected_eligible(
        layer, qkv.astype(mx.float16), z, gates, gates, cache
    )
    assert not fused._projected_eligible(layer, qkv[..., :-1], z, gates, gates, cache)

    class BrokenLayer:
        @property
        def conv1d(self):
            raise OSError("metadata unavailable")

    assert not fused._projected_eligible(BrokenLayer(), qkv, z, gates, gates, cache)


def test_install_honors_kill_switch(monkeypatch):
    monkeypatch.setenv("RAPID_MLX_QWEN35_FUSED_GDN_DECODE", "0")
    assert fused.install_qwen35_fused_gdn_decode(object()) == 0


def test_install_tolerates_missing_text_runtime(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_lm.models.qwen3_5", None)
    model = SimpleNamespace(named_modules=lambda: iter(()))
    assert fused.install_qwen35_fused_gdn_decode(model) == 0


def test_install_ignores_non_module_placeholder():
    assert fused.install_qwen35_fused_gdn_decode(object()) == 0


def test_install_fails_closed_when_probe_raises(monkeypatch):
    from mlx_lm.models.qwen3_5 import GatedDeltaNet

    layer = GatedDeltaNet.__new__(GatedDeltaNet)
    nn.Module.__init__(layer)
    for name, value in vars(_layer()).items():
        if name not in {"training", fused._TAG}:
            setattr(layer, name, value)
    layer.eval()
    model = SimpleNamespace(named_modules=lambda: iter((("gdn", layer),)))
    monkeypatch.setattr(
        fused,
        "probe_qwen35_fused_gdn_decode",
        lambda: (_ for _ in ()).throw(OSError("probe unavailable")),
    )

    assert fused.install_qwen35_fused_gdn_decode(model) == 0
    assert not getattr(layer, fused._TAG, False)


def test_install_fails_closed_when_probe_has_no_exact_candidate(monkeypatch):
    from mlx_lm.models.qwen3_5 import GatedDeltaNet

    layer = GatedDeltaNet.__new__(GatedDeltaNet)
    nn.Module.__init__(layer)
    for name, value in vars(_layer()).items():
        if name not in {"training", fused._TAG}:
            setattr(layer, name, value)
    layer.eval()
    model = SimpleNamespace(named_modules=lambda: iter((("gdn", layer),)))
    monkeypatch.setattr(fused, "probe_qwen35_fused_gdn_decode", lambda: None)

    assert fused.install_qwen35_fused_gdn_decode(model) == 0
    assert not getattr(layer, fused._TAG, False)


def test_install_tags_only_exact_qwen35_layers(monkeypatch):
    from mlx_lm.models.qwen3_5 import GatedDeltaNet

    layer = GatedDeltaNet.__new__(GatedDeltaNet)
    nn.Module.__init__(layer)
    for name, value in vars(_layer()).items():
        if name in {"training", fused._TAG}:
            continue
        setattr(layer, name, value)
    layer.eval()
    model = SimpleNamespace(named_modules=lambda: iter((("gdn", layer),)))
    monkeypatch.setattr(fused, "probe_qwen35_fused_gdn_decode", lambda: 16)
    monkeypatch.setattr(fused, "_patch_class", lambda _class: None)
    assert fused.install_qwen35_fused_gdn_decode(model) == 1
    assert getattr(layer, fused._TAG)
    assert layer._rapid_qwen35_fused_gdn_threadgroup_y == 16


def test_install_discovers_already_loaded_vlm_family_without_import(monkeypatch):
    class FakeVlmGdn(nn.Module):
        pass

    layer = FakeVlmGdn()
    for name, value in vars(_layer()).items():
        if name in {"training", fused._TAG, "in_proj_fused"}:
            continue
        setattr(layer, name, value)
    layer.in_proj_qkv = nn.Linear(1, fused._CONV_DIM, bias=False)
    layer.in_proj_z = nn.Linear(1, fused._VALUE_DIM, bias=False)
    layer.in_proj_b = nn.Linear(1, fused._NUM_VALUE_HEADS, bias=False)
    layer.in_proj_a = nn.Linear(1, fused._NUM_VALUE_HEADS, bias=False)
    layer.eval()
    language = ModuleType("mlx_vlm.models.qwen3_5.language")
    language.Qwen3_5GatedDeltaNet = FakeVlmGdn
    monkeypatch.setitem(sys.modules, language.__name__, language)
    monkeypatch.setattr(fused, "probe_qwen35_fused_gdn_decode", lambda: 32)
    monkeypatch.setattr(fused, "_patch_class", lambda _class: None)
    model = SimpleNamespace(named_modules=lambda: iter((("gdn", layer),)))

    assert fused.install_qwen35_fused_gdn_decode(model) == 1
    assert getattr(layer, fused._TAG)


def test_shared_kernel_keeps_qwen4_and_qwen35_compile_time_paths():
    source = shared_kernel._SOURCE
    assert "if constexpr (Q35)" in source
    assert "float gate = zg * mlx_sigmoid_precise<float>(zg);" in source
    assert "float x = gate * float(normalized);" in source
    assert (
        "float x = float(normalized) * "
        "mlx_sigmoid_precise<float>(float(z[cell * DV + d]));"
    ) in source


def test_shared_kernel_rejects_non_integral_head_ratio_before_dispatch():
    with pytest.raises(ValueError, match="divisible"):
        shared_kernel.fused_gdn_decode(
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            1e-6,
            threadgroup_y=4,
            num_key_heads=3,
            num_value_heads=4,
        )


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("threadgroup_y", (32, 16, 8, 4))
def test_convolution_sigmoid_edge_matches_stock_state(threadgroup_y):
    # The probe includes x=-6.84375 in a value-channel convolution. The
    # previous fast sigmoid changed a state row even when output stayed equal.
    assert fused._probe_candidate(threadgroup_y)


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_real_metal_probe_matches_output_and_both_states(monkeypatch):
    monkeypatch.setattr(fused, "_PROBE_COMPLETE", False)
    monkeypatch.setattr(fused, "_PROBED_THREADGROUP_Y", None)
    assert fused.probe_qwen35_fused_gdn_decode() in {4, 8, 16, 32}


def test_probe_returns_process_cached_result(monkeypatch):
    monkeypatch.setattr(fused, "_PROBE_COMPLETE", True)
    monkeypatch.setattr(fused, "_PROBED_THREADGROUP_Y", 8)
    assert fused.probe_qwen35_fused_gdn_decode() == 8


def test_probe_observes_result_completed_while_waiting_for_lock(monkeypatch):
    class CompletingLock:
        def __enter__(self):
            fused._PROBE_COMPLETE = True
            fused._PROBED_THREADGROUP_Y = 16

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(fused, "_PROBE_COMPLETE", False)
    monkeypatch.setattr(fused, "_PROBED_THREADGROUP_Y", None)
    monkeypatch.setattr(fused, "_PROBE_LOCK", CompletingLock())
    assert fused.probe_qwen35_fused_gdn_decode() == 16


def test_probe_skips_candidate_exception_and_fails_closed(monkeypatch):
    monkeypatch.setattr(fused, "_PROBE_COMPLETE", False)
    monkeypatch.setattr(fused, "_PROBED_THREADGROUP_Y", None)
    monkeypatch.setattr(fused, "_THREADGROUP_Y_CANDIDATES", (4,))
    monkeypatch.setattr(fused, "fused_gdn_runtime_supported", lambda: True)
    monkeypatch.setattr(
        fused,
        "_probe_candidate",
        lambda _candidate: (_ for _ in ()).throw(OSError("compile failed")),
    )
    assert fused.probe_qwen35_fused_gdn_decode() is None


def test_real_probe_rejects_mismatched_kernel_output(monkeypatch):
    def wrong(*args, **kwargs):
        return (
            mx.zeros((1, 1, fused._VALUE_DIM), dtype=mx.bfloat16),
            mx.zeros((1, 3, fused._CONV_DIM), dtype=mx.bfloat16),
            mx.zeros((1, 32, 128, 128), dtype=mx.float32),
        )

    monkeypatch.setattr(fused, "fused_gdn_decode", wrong)
    assert not fused._probe_candidate(4)


def test_patched_call_falls_back_when_request_is_not_eligible():
    class FakeGdn:
        def __call__(self, inputs, mask=None, cache=None):
            return "stock"

    fused._patch_class(FakeGdn)
    assert FakeGdn()(mx.zeros((1, 2, 8), dtype=mx.bfloat16)) == "stock"
    fused._patch_class(FakeGdn)


def test_patched_call_commits_fresh_cache_only_after_dispatch(monkeypatch):
    class FakeGdn:
        def __call__(self, inputs, mask=None, cache=None):
            return "stock"

    layer = FakeGdn()
    template = _layer()
    for name, value in vars(template).items():
        setattr(layer, name, value)
    layer._rapid_qwen35_fused_gdn_threadgroup_y = 32
    layer.out_proj = lambda value: value
    cache = _Cache()
    qkv = mx.zeros((1, 1, fused._CONV_DIM), dtype=mx.bfloat16)
    z = mx.zeros((1, 1, fused._VALUE_DIM), dtype=mx.bfloat16)
    gates = mx.zeros((1, 1, fused._NUM_VALUE_HEADS), dtype=mx.bfloat16)
    next_conv = mx.ones_like(cache[0])
    next_state = mx.ones_like(cache[1])
    output = mx.ones((1, 1, fused._VALUE_DIM), dtype=mx.bfloat16)
    monkeypatch.setattr(
        gdn_in_proj_fusion, "_fused_projections", lambda *_: (qkv, z, gates, gates)
    )
    monkeypatch.setattr(
        fused,
        "fused_gdn_decode",
        lambda *args, **kwargs: (output, next_conv, next_state),
    )
    fused._patch_class(FakeGdn)
    result = layer(mx.zeros((1, 1, 2048), dtype=mx.bfloat16), cache=cache)
    assert result is output
    assert cache[0] is next_conv
    assert cache[1] is next_state
    assert cache.advanced == 1


def test_patched_call_falls_back_before_cache_mutation_on_projection_error(monkeypatch):
    class FakeGdn:
        def __call__(self, inputs, mask=None, cache=None):
            return "stock"

    layer = FakeGdn()
    for name, value in vars(_layer()).items():
        setattr(layer, name, value)
    layer._rapid_qwen35_fused_gdn_threadgroup_y = 32
    cache = _Cache()
    original_conv, original_state = cache[0], cache[1]
    monkeypatch.setattr(
        gdn_in_proj_fusion,
        "_fused_projections",
        lambda *_: (_ for _ in ()).throw(OSError("projection unavailable")),
    )
    fused._patch_class(FakeGdn)

    assert layer(mx.zeros((1, 1, 2048), dtype=mx.bfloat16), cache=cache) == "stock"
    assert cache[0] is original_conv
    assert cache[1] is original_state
    assert cache.advanced == 0


def test_patched_call_falls_back_when_projected_values_fail_admission(monkeypatch):
    class FakeGdn:
        def __call__(self, inputs, mask=None, cache=None):
            return "stock"

    layer = FakeGdn()
    for name, value in vars(_layer()).items():
        setattr(layer, name, value)
    layer._rapid_qwen35_fused_gdn_threadgroup_y = 32
    cache = _Cache()
    original_conv, original_state = cache[0], cache[1]
    bad_qkv = mx.zeros((1, 1, fused._CONV_DIM - 1), dtype=mx.bfloat16)
    z = mx.zeros((1, 1, fused._VALUE_DIM), dtype=mx.bfloat16)
    gates = mx.zeros((1, 1, fused._NUM_VALUE_HEADS), dtype=mx.bfloat16)
    monkeypatch.setattr(
        gdn_in_proj_fusion,
        "_fused_projections",
        lambda *_: (bad_qkv, z, gates, gates),
    )
    fused._patch_class(FakeGdn)

    assert layer(mx.zeros((1, 1, 2048), dtype=mx.bfloat16), cache=cache) == "stock"
    assert cache[0] is original_conv
    assert cache[1] is original_state
    assert cache.advanced == 0


def test_engine_installs_gdn_decode_only_after_projection_fusion():
    from rapid_mlx.engine.batched import BatchedEngine

    source = inspect.getsource(BatchedEngine._start_llm)
    projection = source.index("fuse_gdn_in_proj")
    decode = source.index("install_qwen35_fused_gdn_decode")
    assert projection < decode


def test_mllm_loader_installs_qwen35_fused_gdn_decode():
    from rapid_mlx.models.mllm import MLXMultimodalLM

    source = inspect.getsource(MLXMultimodalLM.load)
    assert source.count("install_qwen35_moe_router") == 2
    assert source.count("install_qwen35_fused_gdn_decode") == 4


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_other_convolution_law_full_state_probe_uses_native_witness(monkeypatch):
    selected = shared_kernel._qwen35_conv_silu_precise()
    assert fused._probe_candidate(4)

    # Reuse the selector's exhaustive finite-bf16 domain and helper body.
    # The other law may be equivalent on this GPU, and the fixed -6.84375
    # edge need not distinguish it even when it differs elsewhere.
    bits = mx.concatenate(
        [
            mx.arange(0x7F80, dtype=mx.uint16),
            mx.arange(0x8000, 0xFF80, dtype=mx.uint16),
        ]
    )
    values = bits.view(mx.bfloat16)
    kernel = mx.fast.metal_kernel(
        name="qwen35_other_conv_silu_witness",
        input_names=["x"],
        output_names=["out"],
        header=shared_kernel._HEADER,
        source="""
            uint i = thread_position_in_grid.x;
            T xb = x[i];
            T sig = PRECISE ? mlx_sigmoid_precise(xb) : mlx_sigmoid_fast(xb);
            out[i] = xb * sig;
        """,
    )
    (actual,) = kernel(
        inputs=[values],
        template=[("T", mx.bfloat16), ("PRECISE", not selected)],
        grid=(values.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[values.shape],
        output_dtypes=[mx.bfloat16],
    )
    expected = nn.silu(values)
    mismatches = actual.view(mx.uint16) != expected.view(mx.uint16)
    count = int(mx.sum(mismatches).item())
    print(f"alternate convolution law precise={not selected}: {count} bf16 mismatches")
    if not count:
        monkeypatch.setattr(
            shared_kernel, "_qwen35_conv_silu_precise", lambda: not selected
        )
        assert fused._probe_candidate(4)
        return

    # Use the largest actual activation difference, not a hardware-specific
    # constant or random chance. A one-hot key and beta=0 (sigmoid=0.5)
    # preserve that difference in the FP32 state, before output bf16 rounding.
    delta = mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))
    index = int(mx.argmax(mx.where(mismatches, delta, 0)).item())
    assert float(delta[index].item()) > 0
    witness = float(values[index].item())
    print(f"native convolution witness: {witness}")
    stock_step = fused._stock_step
    stock_states = []

    def distinguishing_step(**kwargs):
        qkv = kwargs["qkv"]
        conv = kwargs["conv"]
        # Only the first key head and first value channel need the fixture.
        conv.weight[fused._KEY_DIM : fused._KEY_DIM + fused._KEY_HEAD_DIM, :, 0] = (
            mx.array([0, 0, 0, 1], dtype=mx.bfloat16)
        )
        qkv[0, 0, fused._KEY_DIM : fused._KEY_DIM + fused._KEY_HEAD_DIM] = 0
        qkv[0, 0, fused._KEY_DIM] = 1
        qkv[0, 0, 2 * fused._KEY_DIM] = witness
        kwargs["beta"][0, 0, 0] = 0
        result = stock_step(**kwargs)
        stock_states.append(result[2])
        return result

    monkeypatch.setattr(fused, "_stock_step", distinguishing_step)
    assert fused._probe_candidate(4), "correct law must pass the witness fixture"
    monkeypatch.setattr(
        shared_kernel, "_qwen35_conv_silu_precise", lambda: not selected
    )
    decode = fused.fused_gdn_decode
    actual_states = []

    def other_law_decode(*args, **kwargs):
        result = decode(*args, **kwargs)
        actual_states.append(result[2])
        return result

    monkeypatch.setattr(fused, "fused_gdn_decode", other_law_decode)
    assert not fused._probe_candidate(4)
    assert not fused._bytes_equal(stock_states[-1], actual_states[-1])


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("state_index", (1, 2), ids=("convolution", "recurrent"))
def test_full_state_probe_rejects_corrupted_native_state(monkeypatch, state_index):
    assert fused._probe_candidate(4)
    decode = fused.fused_gdn_decode

    def corrupted_state(*args, **kwargs):
        results = list(decode(*args, **kwargs))
        original = results[state_index]
        corrupted = mx.array(original)
        index = (0,) * original.ndim
        corrupted[index] = original[index] + 1
        assert not fused._bytes_equal(original, corrupted)
        # Keep the genuine native output and the other cache untouched.
        results[state_index] = corrupted
        return tuple(results)

    monkeypatch.setattr(fused, "fused_gdn_decode", corrupted_state)
    assert not fused._probe_candidate(4)


def test_unsupported_convolution_law_keeps_enrollment_fail_closed(monkeypatch):
    monkeypatch.setattr(fused, "_PROBE_COMPLETE", False)
    monkeypatch.setattr(fused, "_PROBED_THREADGROUP_Y", None)
    monkeypatch.setattr(fused, "fused_gdn_runtime_supported", lambda: True)
    monkeypatch.setattr(
        shared_kernel,
        "_qwen35_conv_silu_precise",
        lambda: (_ for _ in ()).throw(RuntimeError("unsupported native SiLU")),
    )
    assert fused.probe_qwen35_fused_gdn_decode() is None


@pytest.mark.parametrize("width", [2560, 4096])
def test_dense_width_opt_in_preserves_projected_geometry_guard(width):
    layer = _layer(hidden_size=width)
    assert not fused._structurally_eligible(layer)
    assert fused._structurally_eligible(layer, allow_dense=True)
    assert fused._eligible(
        layer, mx.zeros((1, 1, width), dtype=mx.bfloat16), None, _Cache()
    )
    assert not fused._eligible(
        layer, mx.zeros((1, 2, width), dtype=mx.bfloat16), None, _Cache()
    )
    layer.num_v_heads = 48
    assert not fused._structurally_eligible(layer, allow_dense=True)


@pytest.mark.parametrize("width", [0, -1, None, "2560", True])
def test_dense_width_opt_in_fails_closed_on_invalid_width(width):
    assert not fused._structurally_eligible(_layer(hidden_size=width), allow_dense=True)


def test_dense_enrollment_requires_explicit_opt_in(monkeypatch):
    from mlx_lm.models.qwen3_5 import GatedDeltaNet

    layer = GatedDeltaNet.__new__(GatedDeltaNet)
    nn.Module.__init__(layer)
    for name, value in vars(_layer(hidden_size=2560)).items():
        if name not in {"training", fused._TAG}:
            setattr(layer, name, value)
    layer.eval()
    model = SimpleNamespace(named_modules=lambda: iter((("gdn", layer),)))
    probes = []
    monkeypatch.setattr(
        fused, "probe_qwen35_fused_gdn_decode", lambda: probes.append(1) or 16
    )
    monkeypatch.setattr(fused, "_patch_class", lambda _: None)
    assert fused.install_qwen35_fused_gdn_decode(model) == 0
    assert probes == []
    assert fused.install_qwen35_fused_gdn_decode(model, allow_dense=True) == 1
    assert probes == [1]
    assert getattr(layer, fused._TAG)


_DENSE_GEOMETRY = (16, 48, 128, 128, 4)


def _dense_layer(*, split=False):
    layer = _layer(
        hidden_size=5120,
        num_v_heads=48,
        conv1d=SimpleNamespace(weight=mx.zeros((10240, 4, 1), dtype=mx.bfloat16)),
        A_log=mx.zeros((48,), dtype=mx.bfloat16),
        dt_bias=mx.zeros((48,), dtype=mx.bfloat16),
    )
    if split:
        delattr(layer, "in_proj_fused")
        for name, rows in zip(
            ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"),
            (10240, 6144, 48, 48),
            strict=True,
        ):
            projection = nn.Linear(1, rows, bias=False)
            projection.weight = projection.weight.astype(mx.bfloat16)
            setattr(layer, name, projection)
    return layer


def _dense_cache():
    cache = _Cache()
    cache.cache = [
        mx.zeros((1, 3, 10240), dtype=mx.bfloat16),
        mx.zeros((1, 48, 128, 128), dtype=mx.float32),
    ]
    return cache


def _dense_projections():
    return tuple(mx.zeros((1, 1, n), dtype=mx.bfloat16) for n in (10240, 6144, 48, 48))


@pytest.mark.parametrize("split", [False, True])
def test_dense_48_head_admission_requires_opt_in_and_matching_geometry(split):
    layer = _dense_layer(split=split)
    cache = _dense_cache()
    inputs = mx.zeros((1, 1, 5120), dtype=mx.bfloat16)
    assert fused._layer_geometry(layer) == _DENSE_GEOMETRY
    assert fused._geometry_dims(_DENSE_GEOMETRY) == (2048, 6144, 10240)
    assert not fused._structurally_eligible(layer)
    assert fused._structurally_eligible(layer, allow_dense=True)
    assert fused._eligible(layer, inputs, None, cache)
    assert fused._projected_eligible(layer, *_dense_projections(), cache)
    assert not fused._eligible(layer, inputs, None, _Cache())
    assert not fused._projected_eligible(layer, *_dense_projections(), _Cache())
    if split:
        layer.in_proj_z = nn.Linear(1, 4096, bias=False)
        assert not fused._has_split_projections(layer)
        assert not fused._structurally_eligible(layer, allow_dense=True)


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
@pytest.mark.parametrize("index", range(4))
def test_dense_projected_activations_fail_closed_on_mixed_dtype(dtype, index):
    projections = list(_dense_projections())
    projections[index] = projections[index].astype(dtype)
    assert not fused._projected_eligible(_dense_layer(), *projections, _dense_cache())
    assert not fused._eligible(
        _dense_layer(), mx.zeros((1, 1, 5120), dtype=dtype), None, _dense_cache()
    )


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
@pytest.mark.parametrize("field", ["conv1d", "dt_bias", "norm"])
def test_dense_mixed_weight_dtypes_fail_closed(dtype, field):
    layer = _dense_layer()
    if field == "dt_bias":
        layer.dt_bias = layer.dt_bias.astype(dtype)
    else:
        owner = getattr(layer, field)
        owner.weight = owner.weight.astype(dtype)
    assert not fused._projected_eligible(layer, *_dense_projections(), _dense_cache())


@pytest.mark.parametrize("index", range(4))
def test_dense_projected_shapes_fail_closed(index):
    projections = list(_dense_projections())
    projections[index] = projections[index][..., :-1]
    assert not fused._projected_eligible(_dense_layer(), *projections, _dense_cache())


@pytest.mark.parametrize(
    "index,dtype", [(0, mx.float16), (0, mx.float32), (1, mx.float16), (1, mx.bfloat16)]
)
def test_dense_cache_dtypes_fail_closed(index, dtype):
    cache = _dense_cache()
    cache[index] = cache[index].astype(dtype)
    layer = _dense_layer()
    assert not fused._eligible(
        layer, mx.zeros((1, 1, 5120), dtype=mx.bfloat16), None, cache
    )
    assert not fused._projected_eligible(layer, *_dense_projections(), cache)


@pytest.mark.parametrize("field", ["conv1d", "A_log", "dt_bias", "norm"])
def test_dense_structural_weight_shapes_fail_closed(field):
    layer = _dense_layer()
    owner = getattr(layer, field)
    if field in ("conv1d", "norm"):
        owner.weight = owner.weight[:-1]
    else:
        setattr(layer, field, owner[:-1])
    assert not fused._structurally_eligible(layer, allow_dense=True)


@pytest.mark.parametrize(
    "field",
    ["num_k_heads", "num_v_heads", "head_k_dim", "head_v_dim", "conv_kernel_size"],
)
@pytest.mark.parametrize("value", [True, 0, -1, 16.0, None, "16"])
def test_layer_geometry_requires_exact_positive_integers(field, value):
    layer = _dense_layer()
    setattr(layer, field, value)
    assert fused._layer_geometry(layer) is None
    assert not fused._structurally_eligible(layer, allow_dense=True)


def test_layer_geometry_requires_integral_head_ratio():
    assert fused._layer_geometry(_layer(num_v_heads=47)) is None


@pytest.mark.parametrize("split", [False, True])
def test_dense_install_probes_once_and_dispatches_geometry(monkeypatch, split):
    class FakeGdn:
        def __call__(self, inputs, mask=None, cache=None):
            return "stock"

    language = ModuleType("mlx_vlm.models.qwen3_5.language")
    language.Qwen3_5GatedDeltaNet = FakeGdn
    monkeypatch.setitem(sys.modules, language.__name__, language)
    layers = [FakeGdn(), FakeGdn()]
    for layer in layers:
        for name, value in vars(_dense_layer(split=split)).items():
            if name != fused._TAG:
                setattr(layer, name, value)
        layer.out_proj = lambda value: value
    model = SimpleNamespace(named_modules=lambda: iter(enumerate(layers)))
    probes = []
    monkeypatch.setattr(
        fused,
        "probe_qwen35_fused_gdn_decode",
        lambda: pytest.fail("legacy probe called"),
    )
    monkeypatch.setattr(
        fused,
        "probe_qwen35_fused_gdn_decode_geometry",
        lambda geometry: probes.append(geometry) or 32,
    )
    assert fused.install_qwen35_fused_gdn_decode(model) == 0
    assert probes == []
    assert fused.install_qwen35_fused_gdn_decode(model, allow_dense=True) == 2
    assert probes == [_DENSE_GEOMETRY]
    assert all(getattr(layer, fused._TAG) for layer in layers)
    projections = _dense_projections()
    if split:
        for name, projected in zip(
            ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"),
            projections,
            strict=True,
        ):

            class Projection:
                def __init__(self, value):
                    self.value = value
                    self.weight = mx.zeros((value.shape[-1], 1), dtype=mx.bfloat16)

                def __call__(self, inputs):
                    return self.value

            setattr(layers[0], name, Projection(projected))
    else:
        monkeypatch.setattr(
            gdn_in_proj_fusion, "_fused_projections", lambda *_: projections
        )
    cache = _dense_cache()
    next_cache = _dense_cache()
    calls = []

    def decode(*args, **kwargs):
        calls.append(kwargs)
        return projections[1], next_cache[0], next_cache[1]

    monkeypatch.setattr(fused, "fused_gdn_decode", decode)
    assert (
        layers[0](mx.zeros((1, 1, 5120), dtype=mx.bfloat16), cache=cache)
        is projections[1]
    )
    assert calls == [
        dict(
            threadgroup_y=32,
            num_key_heads=16,
            num_value_heads=48,
            key_head_dim=128,
            value_head_dim=128,
            conv_kernel=4,
            qwen35_semantics=True,
        )
    ]
    assert cache[0] is next_cache[0]
    assert cache[1] is next_cache[1]
    assert cache.advanced == 1


def test_geometry_probe_delegates_default_without_new_cache(monkeypatch):
    monkeypatch.setattr(fused, "_GEOMETRY_PROBES", {})
    monkeypatch.setattr(fused, "probe_qwen35_fused_gdn_decode", lambda: 8)
    assert fused.probe_qwen35_fused_gdn_decode_geometry(fused._DEFAULT_GEOMETRY) == 8
    assert fused._GEOMETRY_PROBES == {}


@pytest.mark.parametrize(
    "outcome", ["success", "mismatch", "exception", "unsupported", "runtime_exception"]
)
def test_geometry_probe_caches_success_and_failure(monkeypatch, outcome):
    monkeypatch.setattr(fused, "_GEOMETRY_PROBES", {})
    calls = []

    def runtime():
        if outcome == "runtime_exception":
            raise RuntimeError("runtime unavailable")
        return outcome != "unsupported"

    def candidate(ty, geometry):
        calls.append((ty, geometry))
        if outcome == "exception" or (outcome == "success" and ty == 32):
            raise RuntimeError("compile failed")
        return outcome == "success" and ty == 16

    monkeypatch.setattr(fused, "fused_gdn_runtime_supported", runtime)
    monkeypatch.setattr(fused, "_probe_candidate", candidate)
    expected = 16 if outcome == "success" else None
    assert fused.probe_qwen35_fused_gdn_decode_geometry(_DENSE_GEOMETRY) == expected
    attempted = (
        [32, 16] if outcome == "success" else list(fused._THREADGROUP_Y_CANDIDATES)
    )
    if outcome in ("unsupported", "runtime_exception"):
        attempted = []
    assert calls == [(ty, _DENSE_GEOMETRY) for ty in attempted]
    assert fused.probe_qwen35_fused_gdn_decode_geometry(_DENSE_GEOMETRY) == expected
    assert len(calls) == len(attempted)
    assert {_DENSE_GEOMETRY: expected} == fused._GEOMETRY_PROBES


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_real_metal_dense_48_head_probe_matches_output_and_both_states(monkeypatch):
    monkeypatch.setattr(fused, "_GEOMETRY_PROBES", {})
    assert fused.probe_qwen35_fused_gdn_decode_geometry(_DENSE_GEOMETRY) in {
        4,
        8,
        16,
        32,
    }


@pytest.mark.parametrize("failure", [None, "exception"])
def test_install_isolates_failed_geometry_and_leaves_its_family_unpatched(
    monkeypatch, failure
):
    class LegacyGdn:
        pass

    class DenseGdn:
        pass

    text = ModuleType("mlx_lm.models.qwen3_5")
    text.GatedDeltaNet = LegacyGdn
    language = ModuleType("mlx_vlm.models.qwen3_5.language")
    language.Qwen3_5GatedDeltaNet = DenseGdn
    monkeypatch.setitem(sys.modules, text.__name__, text)
    monkeypatch.setitem(sys.modules, language.__name__, language)
    legacy, dense = LegacyGdn(), DenseGdn()
    for layer, template in ((legacy, _layer()), (dense, _dense_layer())):
        for name, value in vars(template).items():
            if name != fused._TAG:
                setattr(layer, name, value)
    probes, patched = [], []
    monkeypatch.setattr(fused, "_patch_class", patched.append)
    monkeypatch.setattr(
        fused,
        "probe_qwen35_fused_gdn_decode",
        lambda: probes.append(fused._DEFAULT_GEOMETRY) or 8,
    )

    def probe(geometry):
        probes.append(geometry)
        if failure == "exception":
            raise RuntimeError("probe unavailable")
        return None

    monkeypatch.setattr(fused, "probe_qwen35_fused_gdn_decode_geometry", probe)
    model = SimpleNamespace(
        named_modules=lambda: iter((("dense", dense), ("legacy", legacy)))
    )
    assert fused.install_qwen35_fused_gdn_decode(model, allow_dense=True) == 1
    assert probes == [_DENSE_GEOMETRY, fused._DEFAULT_GEOMETRY]
    assert patched == [LegacyGdn]
    assert getattr(legacy, fused._TAG)
    assert legacy._rapid_qwen35_fused_gdn_threadgroup_y == 8
    assert not getattr(dense, fused._TAG, False)


def test_split_projection_gate_rejects_unreadable_geometry():
    assert not fused._has_split_projections(SimpleNamespace())


def test_patched_call_falls_back_when_geometry_disappears(monkeypatch):
    class _Gdn:
        def __call__(self, inputs, mask=None, cache=None):
            return "stock"

    fused._patch_class(_Gdn)
    monkeypatch.setattr(fused, "_eligible", lambda *args: True)
    monkeypatch.setattr(fused, "_project_inputs", lambda *args: (1, 2, 3, 4))
    monkeypatch.setattr(fused, "_projected_eligible", lambda *args: True)
    monkeypatch.setattr(fused, "_layer_geometry", lambda layer: None)
    assert _Gdn()(mx.zeros((1, 1, 8))) == "stock"


def _float32_dense_layer():
    layer = _dense_layer()
    layer._rapid_qwen35_fused_gdn_dtype = mx.float32
    layer.conv1d.weight = layer.conv1d.weight.astype(mx.float32)
    layer.dt_bias = layer.dt_bias.astype(mx.float32)
    layer.A_log = layer.A_log.astype(mx.float32)
    layer.norm.weight = layer.norm.weight.astype(mx.float32)
    return layer


def _float32_dense_cache():
    cache = _dense_cache()
    cache[0] = cache[0].astype(mx.float32)
    return cache


def _float32_dense_projections():
    return [value.astype(mx.float32) for value in _dense_projections()]


def test_float32_dense_admission():
    layer = _float32_dense_layer()
    cache = _float32_dense_cache()
    inputs = mx.zeros((1, 1, 5120), dtype=mx.float32)
    assert fused._eligible(layer, inputs, None, cache)
    assert fused._projected_eligible(layer, *_float32_dense_projections(), cache)
    for dtype in (mx.bfloat16, mx.float16):
        assert not fused._eligible(layer, inputs.astype(dtype), None, cache)
        for index in range(4):
            projections = _float32_dense_projections()
            projections[index] = projections[index].astype(dtype)
            assert not fused._projected_eligible(layer, *projections, cache)
        for index in range(2):
            bad_cache = _float32_dense_cache()
            bad_cache[index] = bad_cache[index].astype(dtype)
            assert not fused._eligible(layer, inputs, None, bad_cache)
            assert not fused._projected_eligible(
                layer, *_float32_dense_projections(), bad_cache
            )
        layer._rapid_qwen35_fused_gdn_dtype = dtype
        assert not fused._eligible(layer, inputs, None, cache)
        assert not fused._projected_eligible(
            layer, *_float32_dense_projections(), cache
        )
        layer._rapid_qwen35_fused_gdn_dtype = mx.float32


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("field", ["conv1d", "dt_bias", "norm", "A_log"])
def test_float32_dense_rejects_mixed_weights(dtype, field):
    layer = _float32_dense_layer()
    if field in ("conv1d", "norm"):
        owner = getattr(layer, field)
        owner.weight = owner.weight.astype(dtype)
    else:
        setattr(layer, field, getattr(layer, field).astype(dtype))
    assert not fused._projected_eligible(
        layer, *_float32_dense_projections(), _float32_dense_cache()
    )


@pytest.mark.parametrize("bad_field", [None, "conv1d", "dt_bias", "norm", "A_log"])
def test_float32_split_install_and_dispatch(monkeypatch, bad_field):
    class Qwen3_5GatedDeltaNet:
        def __call__(self, inputs, mask=None, cache=None):
            return "stock"

    class Projection:
        def __init__(self, value, packed):
            self.value = value
            self.weight = mx.zeros(
                (value.shape[-1], 5120 // 16 if packed else 5120),
                dtype=mx.uint32 if packed else mx.float32,
            )

        def __call__(self, inputs):
            assert inputs.dtype == mx.float32
            return self.value

    language = ModuleType("mlx_vlm.models.qwen3_5.language")
    language.Qwen3_5GatedDeltaNet = Qwen3_5GatedDeltaNet
    monkeypatch.setitem(sys.modules, language.__name__, language)
    layers = [Qwen3_5GatedDeltaNet(), Qwen3_5GatedDeltaNet()]
    projections = _float32_dense_projections()
    for layer in layers:
        for name, value in vars(_float32_dense_layer()).items():
            if name not in {
                fused._TAG,
                "in_proj_fused",
                "_rapid_qwen35_fused_gdn_dtype",
            }:
                setattr(layer, name, value)
        for index, name in enumerate(
            ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
        ):
            setattr(layer, name, Projection(projections[index], index < 2))
        layer.out_proj = lambda value: value
        if bad_field in ("conv1d", "norm"):
            owner = getattr(layer, bad_field)
            owner.weight = owner.weight.astype(mx.float16)
        elif bad_field:
            setattr(layer, bad_field, getattr(layer, bad_field).astype(mx.bfloat16))
    probes = []
    monkeypatch.setattr(
        fused,
        "probe_qwen35_fused_gdn_decode_geometry_dtype",
        lambda geometry, dtype: probes.append((geometry, dtype)) or 16,
    )
    model = SimpleNamespace(named_modules=lambda: iter(enumerate(layers)))
    assert fused.install_qwen35_fused_gdn_decode(model, allow_dense=True) == (
        0 if bad_field else 2
    )
    if bad_field:
        assert probes == []
        assert all(not hasattr(layer, fused._TAG) for layer in layers)
        assert all(not hasattr(layer, fused._DTYPE_ATTR) for layer in layers)
        return
    assert probes == [(_DENSE_GEOMETRY, mx.float32)]
    assert all(getattr(layer, fused._DTYPE_ATTR) == mx.float32 for layer in layers)
    calls = []
    next_cache = _float32_dense_cache()

    def decode(*args, **kwargs):
        calls.append(kwargs)
        assert all(value.dtype == mx.float32 for value in args[:10])
        return projections[1], next_cache[0], next_cache[1]

    monkeypatch.setattr(fused, "fused_gdn_decode", decode)
    cache = _float32_dense_cache()
    assert layers[0](mx.zeros((1, 1, 5120)), cache=cache) is projections[1]
    assert len(calls) == 1
    assert calls[0]["num_value_heads"] == 48
    assert calls[0]["qwen35_semantics"]
    assert cache[0] is next_cache[0] and cache[1] is next_cache[1]
    assert cache.advanced == 1


@pytest.mark.parametrize(
    "outcome", ["success", "mismatch", "exception", "unsupported", "runtime_exception"]
)
def test_float32_geometry_probe_caches_verdict(monkeypatch, outcome):
    monkeypatch.setattr(fused, "_FLOAT32_GEOMETRY_PROBES", {})
    monkeypatch.setattr(fused, "_GEOMETRY_PROBES", {})
    calls = []

    def runtime():
        if outcome == "runtime_exception":
            raise RuntimeError("unavailable")
        return outcome != "unsupported"

    def candidate(ty, geometry, *, dtype):
        calls.append((ty, geometry, dtype))
        if outcome == "exception" or (outcome == "success" and ty == 32):
            raise RuntimeError("compile failed")
        return outcome == "success" and ty == 16

    monkeypatch.setattr(fused, "fused_gdn_runtime_supported", runtime)
    monkeypatch.setattr(fused, "_probe_candidate", candidate)
    expected = 16 if outcome == "success" else None
    for _ in range(2):
        assert (
            fused.probe_qwen35_fused_gdn_decode_geometry_dtype(
                _DENSE_GEOMETRY, mx.float32
            )
            == expected
        )
    attempted = (
        [32, 16] if outcome == "success" else list(fused._THREADGROUP_Y_CANDIDATES)
    )
    if outcome in ("unsupported", "runtime_exception"):
        attempted = []
    assert calls == [(ty, _DENSE_GEOMETRY, mx.float32) for ty in attempted]
    assert {_DENSE_GEOMETRY: expected} == fused._FLOAT32_GEOMETRY_PROBES
    assert fused._GEOMETRY_PROBES == {}


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_real_metal_float32_dense_probe(monkeypatch):
    monkeypatch.setattr(fused, "_FLOAT32_GEOMETRY_PROBES", {})
    assert (
        fused.probe_qwen35_fused_gdn_decode_geometry_dtype(_DENSE_GEOMETRY, mx.float32)
        in fused._THREADGROUP_Y_CANDIDATES
    )


@pytest.mark.parametrize("selected", [True, False, None])
def test_float32_silu_qualification_selects_exact_law(monkeypatch, selected):
    calls = []

    def matches(*, precise):
        calls.append(precise)
        return precise is selected

    monkeypatch.setattr(shared_kernel, "_conv_silu_matches_stock_float32", matches)
    select = shared_kernel._qwen35_conv_silu_precise_for_dtype
    if selected is None:
        with pytest.raises(RuntimeError, match="no bit-exact Qwen3.5 float32"):
            select(mx.float32)
    else:
        assert select(mx.float32) is selected
        assert select(mx.float32) is selected
    assert calls == ([True] if selected is True else [True, False])


def test_dtype_qualification_preserves_bf16_seam_and_rejects_fp16(monkeypatch):
    monkeypatch.setattr(shared_kernel, "_qwen35_conv_silu_precise", lambda: False)
    assert shared_kernel._qwen35_conv_silu_precise_for_dtype(mx.bfloat16) is False
    with pytest.raises(
        RuntimeError, match="unsupported Qwen3.5 convolution SiLU dtype"
    ):
        shared_kernel._qwen35_conv_silu_precise_for_dtype(mx.float16)


def test_dtype_geometry_probe_preserves_bf16_seams(monkeypatch):
    calls = []
    monkeypatch.setattr(fused, "_FLOAT32_GEOMETRY_PROBES", {})
    monkeypatch.setattr(fused, "probe_qwen35_fused_gdn_decode", lambda: 8)
    monkeypatch.setattr(
        fused,
        "probe_qwen35_fused_gdn_decode_geometry",
        lambda geometry: calls.append(geometry) or 16,
    )
    probe = fused.probe_qwen35_fused_gdn_decode_geometry_dtype
    assert probe(fused._DEFAULT_GEOMETRY, mx.bfloat16) == 8
    assert probe(_DENSE_GEOMETRY, mx.bfloat16) == 16
    assert probe(_DENSE_GEOMETRY, mx.float16) is None
    assert calls == [_DENSE_GEOMETRY]
    assert fused._FLOAT32_GEOMETRY_PROBES == {}


@pytest.mark.parametrize("batch", [2, 5])
def test_batch_launch_is_each_row_alone(batch):
    """Rows share weights only: outputs and both states match separate launches."""
    hk, hv, dk, dv, ck = 2, 4, 128, 128, 4
    vd, cd = hv * dv, 2 * hk * dk + hv * dv

    def draw(shape, key, dtype=mx.bfloat16):
        return mx.random.normal(shape, key=mx.random.key(key)).astype(dtype)

    per_row = [
        draw((batch, 1, cd), 1),
        draw((batch, 1, vd), 2),
        draw((batch, 1, hv), 3),
        draw((batch, 1, hv), 4),
        draw((batch, ck - 1, cd), 5),
        draw((batch, hv, dv, dk), 6, mx.float32),
    ]
    weights = [draw((cd, ck, 1), 7), draw((hv,), 8), draw((hv,), 9), draw((dv,), 10)]

    def launch(values, *, packed):
        qkv, z, beta, alpha, conv, state = values
        head = (qkv, z, beta, alpha)
        if packed:
            head = (mx.concatenate(head, axis=-1), None, None, None)
        return shared_kernel.fused_gdn_decode(
            *head,
            conv,
            *weights[:3],
            state,
            weights[3],
            1e-6,
            threadgroup_y=8,  # 32 is above the limit of some GPUs
            num_key_heads=hk,
            num_value_heads=hv,
            key_head_dim=dk,
            value_head_dim=dv,
            conv_kernel=ck,
            qwen35_semantics=True,
            conv_precise=True,
        )

    for packed in (False, True):
        together = launch(per_row, packed=packed)
        alone = [
            launch([v[i : i + 1] for v in per_row], packed=packed) for i in range(batch)
        ]
        for actual, rows in zip(together, zip(*alone, strict=True), strict=True):
            expected = mx.concatenate(list(rows))
            assert actual.shape == expected.shape and actual.dtype == expected.dtype
            assert mx.array_equal(actual, expected).item()


def test_batch_admission_needs_one_state_per_row():
    layer, cache = _layer(), _Cache()
    x = mx.zeros((2, 1, 2048), dtype=mx.bfloat16)
    assert not fused._eligible(layer, x, None, cache)
    cache.cache = [mx.concatenate([c, c]) for c in cache.cache]
    assert fused._eligible(layer, x, None, cache)
