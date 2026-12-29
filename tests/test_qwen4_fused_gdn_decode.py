# SPDX-License-Identifier: Apache-2.0
import re
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("mlx")
pytestmark = pytest.mark.requires_mlx

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from rapid_mlx.kernels import qwen4_fused_gdn_decode as fused_gdn
from rapid_mlx.models import qwen4_exp


class FakeArray:
    def __init__(self, shape, dtype):
        self.shape = tuple(shape)
        self.dtype = dtype


class FakeCache:
    def __init__(self, conv_state=None, recurrent_state=None):
        self.cache = [conv_state, recurrent_state]
        self.lengths = None
        self.advanced = 0

    def __getitem__(self, index):
        return self.cache[index]

    def __setitem__(self, index, value):
        self.cache[index] = value

    def advance(self, amount):
        self.advanced += amount


def production_values(dtype=mx.bfloat16):
    return {
        "qkv": FakeArray((1, 1, 10240), dtype),
        "z": FakeArray((1, 1, 6144), dtype),
        "beta": FakeArray((1, 1, 48), dtype),
        "alpha": FakeArray((1, 1, 48), dtype),
        "conv_state": FakeArray((1, 3, 10240), dtype),
        "recurrent_state": FakeArray((1, 48, 128, 128), mx.float32),
        "conv_weight": FakeArray((10240, 4, 1), dtype),
        "a_log": FakeArray((48,), mx.float32),
        "dt_bias": FakeArray((48,), dtype),
        "norm_weight": FakeArray((128,), dtype),
    }


def admission(**overrides):
    values = production_values()
    values.update(overrides)
    return fused_gdn.admit_qwen4_fused_gdn_decode(
        **values,
        mask=None,
        cache_lengths=None,
        record_rollback=False,
        training=False,
        sharded=False,
        num_key_heads=16,
        num_value_heads=48,
        key_head_dim=128,
        value_head_dim=128,
        conv_kernel=4,
        gate_activation="sigmoid",
    )


def tiny_args():
    return SimpleNamespace(
        hidden_size=16,
        linear_num_value_heads=2,
        linear_num_key_heads=1,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1.0e-6,
        output_gate_type="sigmoid",
        hidden_act="silu",
    )


class Identity:
    def __call__(self, value):
        return value


def test_production_single_token_decode_is_admitted():
    result = admission()
    assert result.accepted, result.reason


def test_batch_prefill_mask_ragged_and_speculation_fall_back():
    result = admission(qkv=FakeArray((2, 1, 10240), mx.bfloat16))
    assert not result.accepted
    assert "qkv shape" in result.reason

    values = production_values()
    base = {
        **values,
        "training": False,
        "sharded": False,
        "num_key_heads": 16,
        "num_value_heads": 48,
        "key_head_dim": 128,
        "value_head_dim": 128,
        "conv_kernel": 4,
        "gate_activation": "sigmoid",
    }
    result = fused_gdn.admit_qwen4_fused_gdn_decode(
        **base,
        mask=object(),
        cache_lengths=None,
        record_rollback=False,
    )
    assert result.reason == "masked decode"
    result = fused_gdn.admit_qwen4_fused_gdn_decode(
        **base,
        mask=None,
        cache_lengths=object(),
        record_rollback=False,
    )
    assert result.reason == "ragged cache lengths"
    result = fused_gdn.admit_qwen4_fused_gdn_decode(
        **base,
        mask=None,
        cache_lengths=None,
        record_rollback=True,
    )
    assert result.reason == "speculative rollback"


def test_dtype_and_geometry_are_strict():
    result = admission(a_log=FakeArray((48,), mx.float16))
    assert not result.accepted
    assert "A_log" in result.reason
    assert admission(a_log=FakeArray((48,), mx.bfloat16)).accepted

    values = production_values()
    result = fused_gdn.admit_qwen4_fused_gdn_decode(
        **values,
        mask=None,
        cache_lengths=None,
        record_rollback=False,
        training=False,
        sharded=False,
        num_key_heads=24,
        num_value_heads=48,
        key_head_dim=128,
        value_head_dim=128,
        conv_kernel=4,
        gate_activation="sigmoid",
    )
    assert not result.accepted
    assert "unsupported geometry" in result.reason


def test_admission_rejects_training_gate_and_state_dtypes():
    values = production_values()
    base = {
        **values,
        "mask": None,
        "cache_lengths": None,
        "record_rollback": False,
        "training": False,
        "sharded": False,
        "num_key_heads": 16,
        "num_value_heads": 48,
        "key_head_dim": 128,
        "value_head_dim": 128,
        "conv_kernel": 4,
        "gate_activation": "sigmoid",
    }

    assert (
        fused_gdn.admit_qwen4_fused_gdn_decode(**{**base, "training": True}).reason
        == "training"
    )
    assert (
        fused_gdn.admit_qwen4_fused_gdn_decode(
            **{**base, "gate_activation": "silu"}
        ).reason
        == "output gate 'silu'"
    )
    assert (
        "activation dtype"
        in fused_gdn.admit_qwen4_fused_gdn_decode(
            **{**base, "qkv": FakeArray((1, 1, 10240), mx.float16)}
        ).reason
    )
    assert (
        "z dtype"
        in fused_gdn.admit_qwen4_fused_gdn_decode(
            **{**base, "z": FakeArray((1, 1, 6144), mx.float16)}
        ).reason
    )
    assert (
        fused_gdn.admit_qwen4_fused_gdn_decode(
            **{
                **base,
                "recurrent_state": FakeArray((1, 48, 128, 128), mx.bfloat16),
            }
        ).reason
        == "recurrent_state must be float32"
    )


def test_kernel_dispatch_is_one_threadgroup_per_value_head():
    calls = []

    def fake_kernel(**kwargs):
        calls.append(kwargs)
        return [
            FakeArray(shape, dtype)
            for shape, dtype in zip(
                kwargs["output_shapes"], kwargs["output_dtypes"], strict=True
            )
        ]

    values = production_values()
    with (
        patch.object(fused_gdn, "_kernel", return_value=fake_kernel),
        patch.object(
            fused_gdn,
            "_qwen35_conv_silu_precise",
            side_effect=AssertionError("Qwen4 must not select a new law"),
        ),
    ):
        outputs = fused_gdn.qwen4_fused_gdn_decode(
            values["qkv"],
            values["z"],
            values["beta"],
            values["alpha"],
            values["conv_state"],
            values["conv_weight"],
            values["a_log"],
            values["dt_bias"],
            values["recurrent_state"],
            values["norm_weight"],
            1.0e-6,
            threadgroup_y=16,
        )
    assert calls[0]["grid"] == (32, 16, 48)
    assert calls[0]["threadgroup"] == (32, 16, 1)
    assert outputs[0].shape == (1, 1, 6144)
    assert outputs[1].shape == (1, 3, 10240)
    assert outputs[2].shape == (1, 48, 128, 128)
    assert ("RATIO", 3) in calls[0]["template"]
    assert ("CONV_PRECISE", False) in calls[0]["template"]

    with pytest.raises(ValueError, match="unsupported threadgroup_y"):
        fused_gdn.qwen4_fused_gdn_decode(
            values["qkv"],
            values["z"],
            values["beta"],
            values["alpha"],
            values["conv_state"],
            values["conv_weight"],
            values["a_log"],
            values["dt_bias"],
            values["recurrent_state"],
            values["norm_weight"],
            1.0e-6,
            threadgroup_y=2,
        )


def test_runtime_capability_and_probe_fail_closed_without_metal():
    assert isinstance(fused_gdn.fused_gdn_runtime_supported(), bool)

    with (
        patch.object(fused_gdn, "fused_gdn_runtime_supported", return_value=True),
        patch.object(fused_gdn, "_PROBE_COMPLETE", True),
        patch.object(fused_gdn, "_PROBED_THREADGROUP_Y", 8),
    ):
        assert fused_gdn.probe_qwen4_fused_gdn_decode(mx.bfloat16) == 8

    with (
        patch.object(fused_gdn, "_qwen4_conv_silu_matches_stock", return_value=True),
        patch.object(fused_gdn, "_PROBE_COMPLETE", False),
        patch.object(fused_gdn, "_PROBED_THREADGROUP_Y", None),
        patch.object(fused_gdn, "_PROBE_LOCK", Lock()),
        patch.object(fused_gdn, "fused_gdn_runtime_supported", return_value=False),
    ):
        assert fused_gdn.probe_qwen4_fused_gdn_decode(mx.bfloat16) is None


def test_probe_skips_threadgroup_resource_errors_and_stops_on_other_value_error():
    with (
        patch.object(fused_gdn, "_qwen4_conv_silu_matches_stock", return_value=True),
        patch.object(fused_gdn, "_PROBE_COMPLETE", False),
        patch.object(fused_gdn, "_PROBED_THREADGROUP_Y", None),
        patch.object(fused_gdn, "_PROBE_LOCK", Lock()),
        patch.object(fused_gdn, "fused_gdn_runtime_supported", return_value=True),
        patch.object(fused_gdn.mx, "zeros", return_value=object()),
        patch.object(fused_gdn.mx, "ones", return_value=object()),
        patch.object(
            fused_gdn,
            "qwen4_fused_gdn_decode",
            side_effect=[
                ValueError("threads per threadgroup exceeded"),
                ValueError("kernel source rejected"),
            ],
        ) as execute,
    ):
        assert fused_gdn.probe_qwen4_fused_gdn_decode(mx.bfloat16) is None

    assert [call.kwargs["threadgroup_y"] for call in execute.call_args_list] == [32, 16]


def test_concurrent_probe_publishes_only_after_initialization():
    entered = Event()
    release = Event()
    calls = 0

    def blocking_kernel(*args, **kwargs):
        nonlocal calls
        calls += 1
        entered.set()
        assert release.wait(timeout=5)
        return (object(), object(), object())

    with (
        patch.object(fused_gdn, "_qwen4_conv_silu_matches_stock", return_value=True),
        patch.object(fused_gdn, "_PROBE_COMPLETE", False),
        patch.object(fused_gdn, "_PROBED_THREADGROUP_Y", None),
        patch.object(fused_gdn, "_PROBE_LOCK", Lock()),
        patch.object(fused_gdn, "fused_gdn_runtime_supported", return_value=True),
        patch.object(fused_gdn, "qwen4_fused_gdn_decode", side_effect=blocking_kernel),
        patch.object(fused_gdn.mx, "eval"),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        first = pool.submit(fused_gdn.probe_qwen4_fused_gdn_decode, mx.bfloat16)
        assert entered.wait(timeout=5)
        second = pool.submit(fused_gdn.probe_qwen4_fused_gdn_decode, mx.bfloat16)
        release.set()
        assert first.result(timeout=5) == 32
        assert second.result(timeout=5) == 32

    assert calls == 1


def test_probe_tries_smaller_threadgroup_after_runtime_error():
    successful_outputs = (object(), object(), object())
    with (
        patch.object(fused_gdn, "_qwen4_conv_silu_matches_stock", return_value=True),
        patch.object(fused_gdn, "_PROBE_COMPLETE", False),
        patch.object(fused_gdn, "_PROBED_THREADGROUP_Y", None),
        patch.object(fused_gdn, "_PROBE_LOCK", Lock()),
        patch.object(fused_gdn, "fused_gdn_runtime_supported", return_value=True),
        patch.object(
            fused_gdn,
            "qwen4_fused_gdn_decode",
            side_effect=[RuntimeError("threadgroup resources"), successful_outputs],
        ) as execute,
        patch.object(fused_gdn.mx, "eval"),
    ):
        assert fused_gdn.probe_qwen4_fused_gdn_decode(mx.bfloat16) == 16

    assert [call.kwargs["threadgroup_y"] for call in execute.call_args_list] == [32, 16]


def test_resident_switch_preserves_weights_and_defaults_stock():
    with patch.object(qwen4_exp, "_FUSED_GDN_DEFAULT", False):
        layer = qwen4_exp.GatedDeltaNet(tiny_args())
    weight = layer.conv1d.weight
    assert qwen4_exp.qwen4_fused_gdn_mode_counts(layer) == {
        "stock": 1,
        "fused": 0,
    }
    assert qwen4_exp.set_qwen4_fused_gdn_mode(layer, "fused") == 1
    assert layer.conv1d.weight is weight
    assert layer.fused_gdn_decode_mode == "fused"
    assert qwen4_exp.set_qwen4_fused_gdn_mode(layer, "stock") == 1
    assert layer.conv1d.weight is weight

    with pytest.raises(ValueError, match="unknown fused GDN decode mode"):
        layer.set_fused_gdn_decode_mode("invalid")
    with pytest.raises(ValueError, match="unknown fused GDN decode mode"):
        qwen4_exp.set_qwen4_fused_gdn_mode(layer, "invalid")

    layer.fused_gdn_decode_calls = 3
    layer.fused_gdn_decode_fallbacks = 2
    layer.fused_gdn_decode_last_fallback = "Metal runtime unavailable"
    layer.fused_gdn_decode_fallback_reasons = {
        "uninitialized cache": 1,
        "Metal runtime unavailable": 1,
    }
    assert qwen4_exp.qwen4_fused_gdn_stats(layer) == {
        "fused_calls": 3,
        "fallbacks": 2,
        "fallback_reasons": {
            "uninitialized cache": 1,
            "Metal runtime unavailable": 1,
        },
        "last_fallbacks": {"Metal runtime unavailable": 1},
    }


def test_uninitialized_and_speculative_cache_do_not_probe_metal():
    layer = qwen4_exp.GatedDeltaNet(tiny_args())
    layer.eval()
    layer.set_fused_gdn_decode_mode("fused")
    values = production_values()
    with patch.object(qwen4_exp, "fused_gdn_runtime_supported") as runtime:
        result = layer._try_fused_decode(
            values["qkv"],
            values["z"],
            values["beta"],
            values["alpha"],
            None,
            FakeCache(),
            record_rollback=False,
        )
    assert result is None
    runtime.assert_not_called()
    assert layer.fused_gdn_decode_last_fallback == "uninitialized cache"

    cache = FakeCache(values["conv_state"], values["recurrent_state"])
    result = layer._try_fused_decode(
        values["qkv"],
        values["z"],
        values["beta"],
        values["alpha"],
        None,
        cache,
        record_rollback=True,
    )
    assert result is None
    assert layer.fused_gdn_decode_last_fallback == "speculative rollback"
    assert layer.fused_gdn_decode_fallback_reasons == {
        "uninitialized cache": 1,
        "speculative rollback": 1,
    }


def test_sharded_layer_falls_back_before_probe():
    layer = qwen4_exp.GatedDeltaNet(tiny_args())
    layer.eval()
    layer.set_fused_gdn_decode_mode("fused")
    layer.sharding_group = object()
    values = production_values()
    cache = FakeCache(values["conv_state"], values["recurrent_state"])
    with patch.object(qwen4_exp, "probe_qwen4_fused_gdn_decode") as probe:
        result = layer._try_fused_decode(
            values["qkv"],
            values["z"],
            values["beta"],
            values["alpha"],
            None,
            cache,
            record_rollback=False,
        )
    assert result is None
    probe.assert_not_called()
    assert layer.fused_gdn_decode_last_fallback == "distributed sharding"


def test_runtime_and_probe_declines_preserve_cache():
    layer = qwen4_exp.GatedDeltaNet(tiny_args())
    layer.eval()
    layer.set_fused_gdn_decode_mode("fused")
    values = production_values()
    cache = FakeCache(values["conv_state"], values["recurrent_state"])
    accepted = fused_gdn.FusedGdnAdmission(True, "eligible")

    with (
        patch.object(qwen4_exp, "admit_qwen4_fused_gdn_decode", return_value=accepted),
        patch.object(qwen4_exp, "fused_gdn_runtime_supported", return_value=False),
    ):
        assert (
            layer._try_fused_decode(
                values["qkv"],
                values["z"],
                values["beta"],
                values["alpha"],
                None,
                cache,
                record_rollback=False,
            )
            is None
        )
    assert layer.fused_gdn_decode_last_fallback == "Metal runtime unavailable"

    with (
        patch.object(qwen4_exp, "admit_qwen4_fused_gdn_decode", return_value=accepted),
        patch.object(qwen4_exp, "fused_gdn_runtime_supported", return_value=True),
        patch.object(qwen4_exp, "probe_qwen4_fused_gdn_decode", return_value=None),
    ):
        assert (
            layer._try_fused_decode(
                values["qkv"],
                values["z"],
                values["beta"],
                values["alpha"],
                None,
                cache,
                record_rollback=False,
            )
            is None
        )
    assert layer.fused_gdn_decode_last_fallback == "Metal kernel probe declined"


def test_call_returns_fused_result_before_stock_path():
    layer = qwen4_exp.GatedDeltaNet(tiny_args())
    inputs = FakeArray((1, 1, 16), mx.bfloat16)
    fused = object()
    layer.in_proj_qkv = Identity()
    layer.in_proj_z = Identity()
    layer.in_proj_b = Identity()
    layer.in_proj_a = Identity()
    with patch.object(layer, "_try_fused_decode", return_value=fused):
        assert layer.__call__(inputs) is fused


def test_admitted_path_updates_cache_and_counter_without_real_kernel():
    layer = qwen4_exp.GatedDeltaNet(tiny_args())
    layer.eval()
    layer.set_fused_gdn_decode_mode("fused")
    layer.out_proj = Identity()
    values = production_values()
    cache = FakeCache(values["conv_state"], values["recurrent_state"])
    fused_output = FakeArray((1, 1, 6144), mx.bfloat16)
    next_conv = object()
    next_state = object()
    accepted = fused_gdn.FusedGdnAdmission(True, "eligible")
    with (
        patch.object(qwen4_exp, "admit_qwen4_fused_gdn_decode", return_value=accepted),
        patch.object(qwen4_exp, "fused_gdn_runtime_supported", return_value=True),
        patch.object(qwen4_exp, "probe_qwen4_fused_gdn_decode", return_value=8),
        patch.object(
            qwen4_exp,
            "qwen4_fused_gdn_decode",
            return_value=(fused_output, next_conv, next_state),
        ) as execute,
    ):
        result = layer._try_fused_decode(
            values["qkv"],
            values["z"],
            values["beta"],
            values["alpha"],
            None,
            cache,
            record_rollback=False,
        )
    assert result is fused_output
    assert cache[0] is next_conv
    assert cache[1] is next_state
    assert cache.advanced == 1
    assert layer.fused_gdn_decode_calls == 1
    assert execute.call_args.kwargs["threadgroup_y"] == 8


def test_synchronous_dispatch_failure_preserves_cache():
    layer = qwen4_exp.GatedDeltaNet(tiny_args())
    layer.eval()
    layer.set_fused_gdn_decode_mode("fused")
    values = production_values()
    cache = FakeCache(values["conv_state"], values["recurrent_state"])
    accepted = fused_gdn.FusedGdnAdmission(True, "eligible")
    with (
        patch.object(qwen4_exp, "admit_qwen4_fused_gdn_decode", return_value=accepted),
        patch.object(qwen4_exp, "fused_gdn_runtime_supported", return_value=True),
        patch.object(qwen4_exp, "probe_qwen4_fused_gdn_decode", return_value=8),
        patch.object(
            qwen4_exp,
            "qwen4_fused_gdn_decode",
            side_effect=RuntimeError("dispatch rejected"),
        ),
    ):
        result = layer._try_fused_decode(
            values["qkv"],
            values["z"],
            values["beta"],
            values["alpha"],
            None,
            cache,
            record_rollback=False,
        )
    assert result is None
    assert cache[0] is values["conv_state"]
    assert cache[1] is values["recurrent_state"]
    assert cache.advanced == 0
    assert layer.fused_gdn_decode_calls == 0
    assert layer.fused_gdn_decode_last_fallback == (
        "Metal kernel dispatch failed: RuntimeError"
    )


def test_probe_exception_preserves_cache():
    layer = qwen4_exp.GatedDeltaNet(tiny_args())
    layer.eval()
    layer.set_fused_gdn_decode_mode("fused")
    values = production_values()
    cache = FakeCache(values["conv_state"], values["recurrent_state"])
    accepted = fused_gdn.FusedGdnAdmission(True, "eligible")
    with (
        patch.object(qwen4_exp, "admit_qwen4_fused_gdn_decode", return_value=accepted),
        patch.object(qwen4_exp, "fused_gdn_runtime_supported", return_value=True),
        patch.object(
            qwen4_exp,
            "probe_qwen4_fused_gdn_decode",
            side_effect=ValueError("probe rejected"),
        ),
        patch.object(qwen4_exp, "qwen4_fused_gdn_decode") as execute,
    ):
        result = layer._try_fused_decode(
            values["qkv"],
            values["z"],
            values["beta"],
            values["alpha"],
            None,
            cache,
            record_rollback=False,
        )
    assert result is None
    execute.assert_not_called()
    assert cache[0] is values["conv_state"]
    assert cache[1] is values["recurrent_state"]
    assert cache.advanced == 0
    assert layer.fused_gdn_decode_calls == 0
    assert layer.fused_gdn_decode_last_fallback == (
        "Metal kernel dispatch failed: ValueError"
    )


# ---------------------------------------------------------------------------
# Sigmoid form per boundary.
#
# The kernel replaces three stock ops that each involve a sigmoid, and its
# exactness gate is bit-identity with those ops: the beta gate is
# ``mx.sigmoid(beta)`` in bf16, the output gate is
# ``mx.sigmoid(z.astype(float32))``, and the convolution activation is
# ``nn.silu(x)``. Native convolution SiLU differs between supported MLX
# builds. Qwen3.5 selects only an exhaustive finite-bf16 exact match, then
# validates the complete recurrent step. Qwen4 retains its fixed fast law
# and refuses enrollment if that law does not match the installed runtime.
# The beta and float32 output gates continue using the precise form.
#
# The source-string contracts below pin which helper each production
# assignment uses. The Metal sweeps compile isolated helper bodies against
# the kernel's ``_HEADER`` and re-check the whole finite-bf16 domain against
# the installed MLX, rather than trusting a recorded count.
# ---------------------------------------------------------------------------

_BETA_GATE_LINE = re.compile(
    r"^\s*shr\[3\] = float\(mlx_sigmoid_(\w+)\(beta\[cell\]\)\);\s*$", re.MULTILINE
)
_OUTPUT_GATE_LINE = re.compile(
    r"^\s*float x = float\(normalized\) \* "
    r"mlx_sigmoid_(\w+)<float>\(float\(z\[cell \* DV \+ d\]\)\);\s*$",
    re.MULTILINE,
)
_CONV_SILU_LINE = re.compile(
    r"^\s*T sig = CONV_PRECISE \? mlx_sigmoid_(\w+)\(xb\) : "
    r"mlx_sigmoid_(\w+)\(xb\);\s*$",
    re.MULTILINE,
)


def _production_gate_form(pattern: re.Pattern) -> str:
    """The helper named on the single non-comment production line matching
    ``pattern`` in the kernel source."""
    lines = [
        line
        for line in fused_gdn._SOURCE.splitlines()
        if not line.lstrip().startswith("//")
    ]
    matches = pattern.findall("\n".join(lines))
    assert len(matches) == 1, f"expected one production line for {pattern.pattern}"
    return matches[0]


def test_beta_gate_uses_precise_sigmoid():
    assert _production_gate_form(_BETA_GATE_LINE) == "precise"


def test_output_gate_uses_precise_float_sigmoid():
    assert _production_gate_form(_OUTPUT_GATE_LINE) == "precise"


def test_conv_silu_qualifies_qwen35_and_keeps_fast_qwen4():
    assert _CONV_SILU_LINE.findall(fused_gdn._SOURCE) == [("precise", "fast")]


def _finite_bf16() -> mx.array:
    bits = np.arange(0, 65536, dtype=np.uint32)
    values = (bits << 16).view(np.float32)
    return mx.array(values[np.isfinite(values)]).astype(mx.bfloat16)


def _header_helper(name: str, body: str, x: mx.array, out_dtype) -> mx.array:
    kernel = mx.fast.metal_kernel(
        name=f"qwen4_sigmoid_boundary_{name}",
        input_names=["x"],
        output_names=["out"],
        header=fused_gdn._HEADER,
        source="uint i = thread_position_in_grid.x; " + body,
    )
    (out,) = kernel(
        inputs=[x],
        template=[("T", mx.bfloat16)],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[out_dtype],
    )
    return out


def _bit_mismatches(a: mx.array, b: mx.array, view_dtype) -> int:
    return int(mx.sum(a.view(view_dtype) != b.view(view_dtype)).item())


requires_metal = pytest.mark.skipif(
    not mx.metal.is_available(), reason="sweep compiles a Metal kernel"
)


@requires_metal
def test_precise_bf16_sigmoid_matches_mx_sigmoid_on_every_finite_bf16():
    x = _finite_bf16()
    reference = mx.sigmoid(x)
    precise = _header_helper(
        "beta_precise", "out[i] = mlx_sigmoid_precise(x[i]);", x, mx.bfloat16
    )
    fast = _header_helper(
        "beta_fast", "out[i] = mlx_sigmoid_fast(x[i]);", x, mx.bfloat16
    )
    mx.eval(reference, precise, fast)
    assert _bit_mismatches(precise, reference, mx.uint16) == 0
    # The fast form is what the beta gate shipped with. Whether it differs
    # from the stock op is GPU-family dependent (metal::exp's fast path is
    # bit-identical on the GitHub Apple runners but not on M3 Ultra), so it
    # is reported, not asserted: the contract this test pins is that the
    # PRECISE form matches everywhere.
    print(
        f"fast-form bf16 mismatches vs mx.sigmoid: {_bit_mismatches(fast, reference, mx.uint16)}"
    )


@requires_metal
def test_precise_float_sigmoid_matches_mx_sigmoid_on_every_bf16_valued_float():
    x = _finite_bf16()
    reference = mx.sigmoid(x.astype(mx.float32))
    precise = _header_helper(
        "z_precise", "out[i] = mlx_sigmoid_precise<float>(float(x[i]));", x, mx.float32
    )
    fast = _header_helper(
        "z_fast", "out[i] = mlx_sigmoid_fast<float>(float(x[i]));", x, mx.float32
    )
    mx.eval(reference, precise, fast)
    assert _bit_mismatches(precise, reference, mx.uint32) == 0
    # See the bf16 sweep above: the fast form's mismatch count is
    # GPU-family dependent, so it is reported rather than asserted.
    print(
        f"fast-form f32 mismatches vs mx.sigmoid: {_bit_mismatches(fast, reference, mx.uint32)}"
    )


@requires_metal
def test_qualified_qwen35_silu_matches_nn_silu_on_every_finite_bf16():
    x = _finite_bf16()
    reference = nn.silu(x)
    form = "precise" if fused_gdn._qwen35_conv_silu_precise() else "fast"
    actual = _header_helper(
        f"silu_qualified_{form}",
        f"{{ T v = x[i]; T s = mlx_sigmoid_{form}(v); out[i] = v * s; }}",
        x,
        mx.bfloat16,
    )
    mx.eval(reference, actual)
    assert _bit_mismatches(actual, reference, mx.uint16) == 0


@requires_metal
def test_admitted_fast_silu_matches_nn_silu_on_every_finite_bf16():
    x = _finite_bf16()
    reference = nn.silu(x)
    fast = _header_helper(
        "silu_fast",
        "{ T v = x[i]; T s = mlx_sigmoid_fast(v); out[i] = v * s; }",
        x,
        mx.bfloat16,
    )
    mx.eval(reference, fast)
    mismatches = _bit_mismatches(fast, reference, mx.uint16)
    print(f"fast-form bf16 SiLU mismatches vs nn.silu: {mismatches}")
    assert fused_gdn._qwen4_conv_silu_matches_stock() == (mismatches == 0)
    if mismatches:
        assert fused_gdn.probe_qwen4_fused_gdn_decode(mx.bfloat16) is None


@pytest.mark.parametrize("failure", [False, RuntimeError("qualification failed")])
def test_silu_qualification_failure_is_cached_before_dispatch(failure):
    with (
        patch.object(fused_gdn, "_PROBE_COMPLETE", False),
        patch.object(fused_gdn, "_PROBED_THREADGROUP_Y", None),
        patch.object(fused_gdn, "_PROBE_LOCK", Lock()),
        patch.object(fused_gdn, "fused_gdn_runtime_supported", return_value=True),
        patch.object(
            fused_gdn,
            "_qwen4_conv_silu_matches_stock",
            **(
                {"side_effect": failure}
                if isinstance(failure, Exception)
                else {"return_value": failure}
            ),
        ) as qualify,
        patch.object(fused_gdn, "qwen4_fused_gdn_decode") as execute,
    ):
        for _ in range(2):
            assert fused_gdn.probe_qwen4_fused_gdn_decode(mx.bfloat16) is None
        qualify.assert_called_once_with()
        execute.assert_not_called()

        # Positive control: the probe's candidate loop calls this exact boundary
        # once qualification admits it, so the rejection assertion is observable.
        fused_gdn._PROBE_COMPLETE = False
        qualify.side_effect = None
        qualify.return_value = True
        execute.return_value = ()
        assert (
            fused_gdn.probe_qwen4_fused_gdn_decode(mx.bfloat16)
            == fused_gdn._THREADGROUP_Y_CANDIDATES[0]
        )
        execute.assert_called_once()


def test_unsupported_dtype_does_not_poison_bf16_probe():
    with (
        patch.object(fused_gdn, "_PROBE_COMPLETE", False),
        patch.object(fused_gdn, "_qwen4_conv_silu_matches_stock") as qualify,
    ):
        assert fused_gdn.probe_qwen4_fused_gdn_decode(mx.float16) is None
        assert not fused_gdn._PROBE_COMPLETE
        qualify.assert_not_called()


@requires_metal
def test_real_decode_at_silu_edge_matches_stock_and_preserves_declined_cache():
    args = tiny_args()
    args.linear_num_key_heads = 16
    args.linear_num_value_heads = 48
    args.linear_key_head_dim = args.linear_value_head_dim = 128
    mx.random.seed(4208)
    layer = qwen4_exp.GatedDeltaNet(args)
    layer.set_dtype(mx.bfloat16)
    layer.eval()
    # Unit last tap and a fixed projected value force the actual convolution
    # activation through the reported edge, independent of recurrent history.
    edge = 2 * fused_gdn.KEY_DIM
    layer.conv1d.weight[edge, :, 0] = mx.array([0, 0, 0, 1], dtype=mx.bfloat16)
    layer.in_proj_qkv.weight[edge, :] = mx.zeros((args.hidden_size,), dtype=mx.bfloat16)
    layer.in_proj_qkv.weight[edge, 0] = -6.84375
    hidden = mx.random.normal((1, 1, args.hidden_size)).astype(mx.bfloat16)
    hidden[0, 0, 0] = 1
    stock_cache = qwen4_exp.Qwen4ExpStateCache(2)
    layer.set_fused_gdn_decode_mode("stock")
    mx.eval(layer(hidden, cache=stock_cache), *stock_cache.cache)
    candidate_cache = qwen4_exp.Qwen4ExpStateCache(2)
    candidate_cache.cache = [mx.array(a) for a in stock_cache.cache]
    qualified = fused_gdn.probe_qwen4_fused_gdn_decode(mx.bfloat16)
    layer.set_fused_gdn_decode_mode("fused")
    if qualified is None:
        original = list(candidate_cache.cache)
        projections = [
            proj(hidden)
            for proj in (
                layer.in_proj_qkv,
                layer.in_proj_z,
                layer.in_proj_b,
                layer.in_proj_a,
            )
        ]
        assert (
            layer._try_fused_decode(
                *projections, None, candidate_cache, record_rollback=False
            )
            is None
        )
        assert all(a is b for a, b in zip(original, candidate_cache.cache, strict=True))
    for _ in range(32):
        layer.set_fused_gdn_decode_mode("stock")
        expected = layer(hidden, cache=stock_cache)
        layer.set_fused_gdn_decode_mode("fused")
        actual = layer(hidden, cache=candidate_cache)
        mx.eval(expected, actual, *stock_cache.cache, *candidate_cache.cache)
        assert bool(
            mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16)).item()
        )
        for a, b in zip(stock_cache.cache, candidate_cache.cache, strict=True):
            view = mx.uint32 if a.dtype == mx.float32 else mx.uint16
            assert bool(mx.array_equal(a.view(view), b.view(view)).item())
    if qualified is None:
        assert layer.fused_gdn_decode_calls == 0
        assert layer.fused_gdn_decode_fallbacks == 33
    else:
        assert layer.fused_gdn_decode_calls == 32
        assert layer.fused_gdn_decode_fallbacks == 0


@pytest.mark.parametrize(
    "matches, expected, calls",
    [
        ([True], True, [True]),
        ([False, True], False, [True, False]),
    ],
)
def test_qwen35_convolution_law_requires_native_parity_and_is_cached(
    matches, expected, calls
):
    select = fused_gdn._qwen35_conv_silu_precise
    select.cache_clear()
    try:
        with patch.object(
            fused_gdn, "_conv_silu_matches_stock", side_effect=matches
        ) as qualify:
            assert select() is expected
            assert select() is expected
            assert [call.kwargs["precise"] for call in qualify.call_args_list] == calls
    finally:
        select.cache_clear()


@pytest.mark.parametrize("failure", [False, RuntimeError("compile failed")])
def test_qwen35_convolution_law_never_accepts_unsupported_runtime(failure):
    select = fused_gdn._qwen35_conv_silu_precise
    select.cache_clear()
    try:
        kwargs = (
            {"side_effect": failure}
            if isinstance(failure, Exception)
            else {"return_value": failure}
        )
        with (
            patch.object(fused_gdn, "_conv_silu_matches_stock", **kwargs),
            pytest.raises(RuntimeError),
        ):
            select()
    finally:
        select.cache_clear()


@pytest.mark.parametrize("precise", [True, False])
def test_qwen35_dispatch_uses_the_qualified_convolution_law(precise):
    values = production_values()
    with (
        patch.object(
            fused_gdn, "_qwen35_conv_silu_precise", return_value=precise
        ) as select,
        patch.object(fused_gdn, "_kernel") as kernel,
    ):
        kernel.return_value.return_value = ["output", "conv", "state"]
        fused_gdn.fused_gdn_decode(
            values["qkv"],
            values["z"],
            values["beta"],
            values["alpha"],
            values["conv_state"],
            values["conv_weight"],
            values["a_log"],
            values["dt_bias"],
            values["recurrent_state"],
            values["norm_weight"],
            1e-6,
            threadgroup_y=4,
            qwen35_semantics=True,
        )
        assert ("CONV_PRECISE", precise) in kernel.return_value.call_args.kwargs[
            "template"
        ]
        select.assert_called_once_with()
