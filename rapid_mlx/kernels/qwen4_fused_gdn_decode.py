# Metal reduction and precision structure adapted from mlx-vlm #2105.
# Copyright © 2025 Prince Canuma. Used under the MIT License.

"""Default-off fused Qwen4-Exp GDN operator for single-token decode."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cache
from threading import Lock
from typing import Any

import mlx.core as mx

logger = logging.getLogger(__name__)

NUM_KEY_HEADS = 16
NUM_VALUE_HEADS = 48
KEY_HEAD_DIM = 128
VALUE_HEAD_DIM = 128
CONV_KERNEL = 4
KEY_DIM = NUM_KEY_HEADS * KEY_HEAD_DIM
VALUE_DIM = NUM_VALUE_HEADS * VALUE_HEAD_DIM
CONV_DIM = 2 * KEY_DIM + VALUE_DIM
_THREADGROUP_Y_CANDIDATES = (32, 16, 8, 4)


@dataclass(frozen=True)
class FusedGdnAdmission:
    accepted: bool
    reason: str


def _shape(value: Any) -> tuple[int, ...]:
    return tuple(getattr(value, "shape", ()))


def _dtype(value: Any) -> Any:
    return getattr(value, "dtype", None)


def admit_qwen4_fused_gdn_decode(
    *,
    qkv: Any,
    z: Any,
    beta: Any,
    alpha: Any,
    conv_state: Any,
    recurrent_state: Any,
    conv_weight: Any,
    a_log: Any,
    dt_bias: Any,
    norm_weight: Any,
    mask: Any,
    cache_lengths: Any,
    record_rollback: bool,
    training: bool,
    sharded: bool,
    num_key_heads: int,
    num_value_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    conv_kernel: int,
    gate_activation: str,
) -> FusedGdnAdmission:
    """Check the exact production geometry without evaluating MLX arrays."""
    if training:
        return FusedGdnAdmission(False, "training")
    if sharded:
        return FusedGdnAdmission(False, "distributed sharding")
    if record_rollback:
        return FusedGdnAdmission(False, "speculative rollback")
    if mask is not None:
        return FusedGdnAdmission(False, "masked decode")
    if cache_lengths is not None:
        return FusedGdnAdmission(False, "ragged cache lengths")
    if gate_activation != "sigmoid":
        return FusedGdnAdmission(False, f"output gate {gate_activation!r}")

    geometry = (
        num_key_heads,
        num_value_heads,
        key_head_dim,
        value_head_dim,
        conv_kernel,
    )
    expected_geometry = (
        NUM_KEY_HEADS,
        NUM_VALUE_HEADS,
        KEY_HEAD_DIM,
        VALUE_HEAD_DIM,
        CONV_KERNEL,
    )
    if geometry != expected_geometry:
        return FusedGdnAdmission(False, f"unsupported geometry {geometry}")

    expected = {
        "qkv": (1, 1, CONV_DIM),
        "z": (1, 1, VALUE_DIM),
        "alpha": (1, 1, NUM_VALUE_HEADS),
        "beta": (1, 1, NUM_VALUE_HEADS),
        "conv_state": (1, CONV_KERNEL - 1, CONV_DIM),
        "recurrent_state": (
            1,
            NUM_VALUE_HEADS,
            VALUE_HEAD_DIM,
            KEY_HEAD_DIM,
        ),
        "conv_weight": (CONV_DIM, CONV_KERNEL, 1),
        "A_log": (NUM_VALUE_HEADS,),
        "dt_bias": (NUM_VALUE_HEADS,),
        "norm_weight": (VALUE_HEAD_DIM,),
    }
    values = {
        "qkv": qkv,
        "z": z,
        "alpha": alpha,
        "beta": beta,
        "conv_state": conv_state,
        "recurrent_state": recurrent_state,
        "conv_weight": conv_weight,
        "A_log": a_log,
        "dt_bias": dt_bias,
        "norm_weight": norm_weight,
    }
    for name, expected_shape in expected.items():
        if _shape(values[name]) != expected_shape:
            return FusedGdnAdmission(
                False,
                f"{name} shape {_shape(values[name])}, expected {expected_shape}",
            )

    value_dtype = _dtype(qkv)
    if value_dtype != mx.bfloat16:
        return FusedGdnAdmission(False, f"unsupported activation dtype {value_dtype}")
    for name in (
        "z",
        "alpha",
        "beta",
        "conv_state",
        "conv_weight",
        "dt_bias",
        "norm_weight",
    ):
        if _dtype(values[name]) != value_dtype:
            return FusedGdnAdmission(False, f"{name} dtype {_dtype(values[name])}")
    if _dtype(recurrent_state) != mx.float32:
        return FusedGdnAdmission(False, "recurrent_state must be float32")
    if _dtype(a_log) not in (value_dtype, mx.float32):
        return FusedGdnAdmission(False, f"A_log dtype {_dtype(a_log)}")
    return FusedGdnAdmission(True, "eligible")


_HEADER = r"""
#include <metal_atomic>
template <typename U>
inline U mlx_sigmoid_precise(U x) {
  U e = static_cast<U>(metal::precise::exp(metal::abs(x)));
  U y = static_cast<U>(1) / (static_cast<U>(1) + e);
  return (x < 0) ? y : (static_cast<U>(1) - y);
}

template <typename U>
inline U mlx_sigmoid_fast(U x) {
  U e = static_cast<U>(metal::exp(metal::abs(x)));
  U y = static_cast<U>(1) / (static_cast<U>(1) + e);
  return (x < 0) ? y : (static_cast<U>(1) - y);
}

template <typename U>
inline U mlx_log1p_fast(U x) {
  float xf = float(x);
  float xp1 = 1.0f + xf;
  float out = xp1 == 1.0f ? xf : xf * (metal::log(xp1) / (xp1 - 1.0f));
  return static_cast<U>(out);
}

template <typename U>
inline U mlx_softplus_fast(U x) {
  if (metal::isnan(x))
    return metal::numeric_limits<U>::quiet_NaN();
  constexpr U inf = metal::numeric_limits<U>::infinity();
  U zero = static_cast<U>(0);
  U hi = metal::max(x, zero);
  U lo = metal::min(x, zero);
  return (lo == -inf || hi == inf)
      ? hi
      : (hi + mlx_log1p_fast(static_cast<U>(metal::exp(lo - hi))));
}

"""


def _source(*, packed: bool):
    source = r"""
  // Rows of a batch are independent: each one owns HV consecutive threadgroups.
  const uint cell = threadgroup_position_in_grid.z;
  const uint row = cell / HV;
  const uint hv = cell % HV;
  const uint hk = hv / RATIO;
  const uint lane = thread_position_in_threadgroup.x;
  const uint ty = thread_position_in_threadgroup.y;
  const uint sg = simdgroup_index_in_threadgroup;

  constexpr uint STRIDE4 = DK / 4;
  constexpr int NDV = DV / TY;
  constexpr uint KD = (uint)(HK * DK);
  constexpr uint VD = (uint)(HV * DV);
  constexpr uint CD = 2u * KD + VD;
  constexpr uint PD = CD + VD + 2u * HV;
  const size_t taps = (size_t)row * (K - 1) * CD;

  threadgroup float sq[DK];
  threadgroup float sk[DK];
  threadgroup float sv[DV];
  threadgroup float sy[DV];
  threadgroup float shr[4];

  device const float4* si4 = reinterpret_cast<device const float4*>(recurrent_state + (size_t)cell * DV * DK) + lane;
  device float4* so4 = reinterpret_cast<device float4*>(recurrent_state_out + (size_t)cell * DV * DK) + lane;
  float4 st4[NDV];
  for (int j = 0; j < NDV; ++j) {
    uint dv = ty + (uint)TY * (uint)j;
    st4[j] = si4[(size_t)dv * STRIDE4];
  }

  uint part = sg;
  T act[4];
  for (int i = 0; sg < 3u && i < 4; ++i) {
    uint d = 4u * lane + i;
    uint c = part == 0u ? hk * DK + d
           : (part == 1u ? KD + hk * DK + d : 2u * KD + hv * DV + d);
    device const T* wc = conv_weight + (size_t)c * K;
    float acc = 0.0f;
    for (uint tap = 0; tap + 1 < (uint)K; ++tap)
      acc += float(conv_state[taps + (size_t)tap * CD + c]) * float(wc[tap]);
    acc += float(qkv[row * CD + c]) * float(wc[K - 1]);
    T xb = static_cast<T>(acc);
    // Qwen3.5 qualifies the convolution SiLU against the installed MLX.
    // Qwen4 retains its original fast law and separate admission gate.
    T sig = CONV_PRECISE ? mlx_sigmoid_precise(xb) : mlx_sigmoid_fast(xb);
    T sl = xb * sig;
    act[i] = sl;
    if (part == 2u) sv[d] = float(sl);
    if (part == 2u || (hv % RATIO) == 0u) {
      for (uint tap = 0; tap + 2 < (uint)K; ++tap)
        conv_state_out[taps + (size_t)tap * CD + c] =
            conv_state[taps + (size_t)(tap + 1) * CD + c];
      conv_state_out[taps + (size_t)(K - 2) * CD + c] = qkv[row * CD + c];
    }
  }

  if (part < 2u) {
    bool is_q = part == 0u;
    float sumsq = 0.0f;
    T sq_sum = static_cast<T>(0);
    for (int i = 0; i < 4; ++i) {
      if constexpr (Q35) sumsq += float(act[i]) * float(act[i]);
      else {
        T sqv = static_cast<T>(act[i] * act[i]);
        sq_sum = static_cast<T>(sqv + sq_sum);
      }
    }
    float inv;
    T scale;
    if constexpr (Q35) {
      sumsq = simd_sum(sumsq);
      inv = metal::precise::rsqrt(sumsq / float(DK) + 1.0e-6f);
      scale = is_q ? static_cast<T>(1.0f / float(DK))
                   : static_cast<T>(metal::precise::rsqrt(float(DK)));
    } else {
      T pq = static_cast<T>(simd_sum(float(sq_sum)));
      T denom = pq + static_cast<T>(1.0e-6f);
      inv = float(static_cast<T>(metal::precise::rsqrt(denom)));
      scale = static_cast<T>(0.08838834764831845f);
    }
    for (int i = 0; i < 4; ++i) {
      T normed = Q35 ? static_cast<T>(float(act[i]) * inv)
                    : static_cast<T>(act[i] * static_cast<T>(inv));
      float value = float((Q35 || is_q) ? static_cast<T>(normed * scale) : normed);
      if (is_q) sq[4u * lane + i] = value;
      else sk[4u * lane + i] = value;
    }
  }

  if (sg == 3u && lane == 0u) {
    T av = alpha[cell] + dt_bias[hv];
    T sp = mlx_softplus_fast(av);
    shr[2] = metal::precise::exp(
        -metal::precise::exp(float(A_log[hv])) * float(sp));
    // Exhaustive bf16 sweep: mlx_sigmoid_precise<T> equals mx.sigmoid on
    // every finite bf16 input; the fast form differs on one (x ~ -6.85).
    shr[3] = float(mlx_sigmoid_precise(beta[cell]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 qv = reinterpret_cast<threadgroup float4*>(sq)[lane];
  float4 kv_vec = reinterpret_cast<threadgroup float4*>(sk)[lane];

  for (int j = 0; j < NDV; ++j) {
    uint dv = ty + (uint)TY * (uint)j;
    float4 s4 = st4[j] * shr[2];
    float kv = 0.0f;
    kv += s4.x * kv_vec.x;
    kv += s4.y * kv_vec.y;
    kv += s4.z * kv_vec.z;
    kv += s4.w * kv_vec.w;
    kv = simd_sum(kv);
    float delta = (sv[dv] - kv) * shr[3];
    s4.x = s4.x + kv_vec.x * delta;
    s4.y = s4.y + kv_vec.y * delta;
    s4.z = s4.z + kv_vec.z * delta;
    s4.w = s4.w + kv_vec.w * delta;
    float out = 0.0f;
    out += s4.x * qv.x;
    out += s4.y * qv.y;
    out += s4.z * qv.z;
    out += s4.w * qv.w;
    out = simd_sum(out);
    if (lane == 0u)
      sy[dv] = float(static_cast<T>(out));
    so4[(size_t)dv * STRIDE4] = s4;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float po = 0.0f;
    uint base = 4u * lane;
    float xs[4];
    for (int i = 0; i < 4; ++i) {
      xs[i] = sy[base + i];
      po += xs[i] * xs[i];
    }
    po = simd_sum(po);
    float inv = metal::precise::rsqrt(po / (float)DV + norm_eps);
    for (int i = 0; i < 4; ++i) {
      uint d = base + i;
      T normalized = static_cast<T>(xs[i] * inv);
      normalized = norm_weight[d] * normalized;
      // Exhaustive bf16 sweep: the precise float32 sigmoid matches mx.sigmoid
      // on every finite bf16-valued gate; the fast form differs on ~1%.
      if constexpr (Q35) {
        // Match _precise_swiglu's operation order: form the float32 SiLU
        // gate first, then multiply it by the normalized value.
        float zg = float(z[cell * DV + d]);
        float gate = zg * mlx_sigmoid_precise<float>(zg);
        float x = gate * float(normalized);
        output[cell * DV + d] = static_cast<T>(x);
      } else {
        float x = float(normalized) * mlx_sigmoid_precise<float>(float(z[cell * DV + d]));
        output[cell * DV + d] = static_cast<T>(x);
      }
    }
  }
"""
    if packed:
        for old, new in (
            ("qkv[row * CD + c]", "proj[row * PD + c]"),
            ("z[cell * DV + d]", "proj[row * PD + CD + hv * DV + d]"),
            ("beta[cell]", "proj[row * PD + CD + VD + hv]"),
            ("alpha[cell]", "proj[row * PD + CD + VD + HV + hv]"),
        ):
            source = source.replace(old, new)
    return source


_SOURCE = _source(packed=False)


@cache
def _kernel(packed: bool = False):
    inputs = ["proj"] if packed else ["qkv", "z", "beta", "alpha"]
    inputs += [
        "conv_state",
        "conv_weight",
        "A_log",
        "dt_bias",
        "recurrent_state",
        "norm_weight",
        "norm_eps",
    ]
    return mx.fast.metal_kernel(
        name="rapid_qwen4_fused_gdn_decode_packed"
        if packed
        else "rapid_qwen4_fused_gdn_decode",
        input_names=inputs,
        output_names=["output", "conv_state_out", "recurrent_state_out"],
        header=_HEADER,
        source=_source(packed=packed),
        ensure_row_contiguous=True,
    )


@cache
def _eps_array(norm_eps: float) -> mx.array:
    return mx.array(norm_eps, mx.float32)


def fused_gdn_decode(
    qkv,
    z,
    beta,
    alpha,
    conv_state,
    conv_weight,
    a_log,
    dt_bias,
    recurrent_state,
    norm_weight,
    norm_eps: float,
    *,
    threadgroup_y: int,
    num_key_heads: int = NUM_KEY_HEADS,
    num_value_heads: int = NUM_VALUE_HEADS,
    key_head_dim: int = KEY_HEAD_DIM,
    value_head_dim: int = VALUE_HEAD_DIM,
    conv_kernel: int = CONV_KERNEL,
    qwen35_semantics: bool = False,
    conv_precise: bool | None = None,
):
    """Run one qualified fused-GDN geometry and numerical specialization."""
    if threadgroup_y not in _THREADGROUP_Y_CANDIDATES:
        raise ValueError(
            f"unsupported threadgroup_y {threadgroup_y}; "
            f"expected one of {_THREADGROUP_Y_CANDIDATES}"
        )
    if num_value_heads % num_key_heads != 0:
        raise ValueError("num_value_heads must be divisible by num_key_heads")
    if key_head_dim != 128 or value_head_dim != 128:
        raise ValueError("fused GDN requires key_head_dim=value_head_dim=128")
    packed = z is None
    if packed and (beta is not None or alpha is not None):
        raise ValueError("packed GDN requires z, beta and alpha to be None")
    precise = (
        (qwen35_semantics and _qwen35_conv_silu_precise_for_dtype(qkv.dtype))
        if conv_precise is None
        else bool(conv_precise)
    )
    kernel, template, grid, tg, shapes, dtypes = _launch_spec(
        qkv.dtype,
        num_key_heads,
        num_value_heads,
        key_head_dim,
        value_head_dim,
        conv_kernel,
        threadgroup_y,
        qwen35_semantics,
        precise,
        packed,
        _kernel,
        rows=qkv.shape[0],
    )
    head_inputs = [qkv] if packed else [qkv, z, beta, alpha]
    outputs = kernel(
        inputs=head_inputs
        + [
            conv_state,
            conv_weight,
            a_log,
            dt_bias,
            recurrent_state,
            norm_weight,
            _eps_array(float(norm_eps)),
        ],
        template=template,
        grid=grid,
        threadgroup=tg,
        output_shapes=shapes,
        output_dtypes=dtypes,
    )
    return tuple(outputs)


@cache
def _launch_spec(
    dtype, hk, hv, dk, dv, ck, ty, q35, precise, packed, factory, *, rows=1
):
    cd, vd = 2 * hk * dk + hv * dv, hv * dv
    return (
        factory(packed),
        [
            ("T", dtype),
            ("HK", hk),
            ("HV", hv),
            ("DK", dk),
            ("DV", dv),
            ("K", ck),
            ("TY", ty),
            ("RATIO", hv // hk),
            ("Q35", q35),
            ("CONV_PRECISE", precise),
        ],
        (32, ty, hv * rows),
        (32, ty, 1),
        [(rows, 1, vd), (rows, ck - 1, cd), (rows, hv, dv, dk)],
        [dtype, dtype, mx.float32],
    )


def qwen4_fused_gdn_decode(
    qkv,
    z,
    beta,
    alpha,
    conv_state,
    conv_weight,
    a_log,
    dt_bias,
    recurrent_state,
    norm_weight,
    norm_eps: float,
    *,
    threadgroup_y: int,
):
    """Run the original Qwen4 specialization after admission succeeds."""
    return fused_gdn_decode(
        qkv,
        z,
        beta,
        alpha,
        conv_state,
        conv_weight,
        a_log,
        dt_bias,
        recurrent_state,
        norm_weight,
        norm_eps,
        threadgroup_y=threadgroup_y,
    )


def fused_gdn_runtime_supported() -> bool:
    """Report capability without constructing or launching a kernel."""
    return bool(
        hasattr(mx, "fast")
        and hasattr(mx.fast, "metal_kernel")
        and hasattr(mx, "metal")
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    )


def _conv_silu_matches_stock(*, precise: bool) -> bool:
    """Compare one convolution law with native SiLU over all finite bf16."""
    import mlx.nn as nn

    bits = mx.concatenate(
        [
            mx.arange(0x7F80, dtype=mx.uint16),
            mx.arange(0x8000, 0xFF80, dtype=mx.uint16),
        ]
    )
    values = bits.view(mx.bfloat16)
    kernel = mx.fast.metal_kernel(
        name=f"rapid_gdn_conv_silu_qualification_{'precise' if precise else 'fast'}",
        input_names=["x"],
        output_names=["out"],
        header=_HEADER,
        source="""
            uint i = thread_position_in_grid.x;
            T xb = x[i];
            T sig = PRECISE ? mlx_sigmoid_precise(xb) : mlx_sigmoid_fast(xb);
            out[i] = xb * sig;
        """,
    )
    (actual,) = kernel(
        inputs=[values],
        template=[("T", mx.bfloat16), ("PRECISE", precise)],
        grid=(values.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[values.shape],
        output_dtypes=[mx.bfloat16],
    )
    expected = nn.silu(values)
    return bool(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())


def _conv_silu_matches_stock_float32(*, precise: bool) -> bool:
    """Compare float32 convolution SiLU with native SiLU bit-for-bit."""
    import mlx.nn as nn

    values = mx.concatenate(
        [
            mx.linspace(-80.0, 80.0, 200000, dtype=mx.float32),
            mx.array(
                [
                    -6.84375,
                    -0.0,
                    0.0,
                    1e-6,
                    -1e-6,
                    1e-20,
                    -1e-20,
                    10.0,
                    -10.0,
                    20.0,
                    -20.0,
                ],
                dtype=mx.float32,
            ),
        ]
    )
    kernel = mx.fast.metal_kernel(
        name=f"rapid_gdn_conv_silu_qualification_float32_{'precise' if precise else 'fast'}",
        input_names=["x"],
        output_names=["out"],
        header=_HEADER,
        source="""
            uint i = thread_position_in_grid.x;
            T xb = x[i];
            T sig = PRECISE ? mlx_sigmoid_precise(xb) : mlx_sigmoid_fast(xb);
            out[i] = xb * sig;
        """,
    )
    (actual,) = kernel(
        inputs=[values],
        template=[("T", mx.float32), ("PRECISE", precise)],
        grid=(values.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[values.shape],
        output_dtypes=[mx.float32],
    )
    expected = nn.silu(values)
    return bool(mx.array_equal(actual.view(mx.uint32), expected.view(mx.uint32)).item())


@cache
def qualify_conv_silu_precise() -> bool | None:
    """Select a bit-exact convolution law, or decline this runtime."""
    try:
        for precise in (True, False):
            if _conv_silu_matches_stock(precise=precise):
                return precise
    except Exception:
        pass
    return None


def _qwen4_conv_silu_matches_stock() -> bool:
    """Qualify Qwen4's unchanged fast law; a mismatch only disables fusion."""
    return _conv_silu_matches_stock(precise=False)


@cache
def _qwen35_conv_silu_precise() -> bool:
    """Select only a native-bit-exact law before Qwen3.5's full state probe.

    MLX 0.32.2 and 0.32.3 compile native bf16 SiLU differently. Never choose
    by version or accept a near match. The caller's eight-step parity probe
    still gates enrollment, including output and both recurrent caches.
    """
    for precise in (True, False):
        if _conv_silu_matches_stock(precise=precise):
            return precise
    raise RuntimeError("no bit-exact Qwen3.5 convolution SiLU on this runtime")


@cache
def _qwen35_conv_silu_precise_float32() -> bool:
    """Select only a native-bit-exact float32 convolution SiLU law."""
    for precise in (True, False):
        if _conv_silu_matches_stock_float32(precise=precise):
            return precise
    raise RuntimeError("no bit-exact Qwen3.5 float32 convolution SiLU on this runtime")


def _qwen35_conv_silu_precise_for_dtype(dtype) -> bool:
    """Qualify the convolution law independently for each activation dtype."""
    if dtype == mx.bfloat16:
        return _qwen35_conv_silu_precise()
    if dtype == mx.float32:
        return _qwen35_conv_silu_precise_float32()
    raise RuntimeError(f"unsupported Qwen3.5 convolution SiLU dtype: {dtype}")


_PROBED_THREADGROUP_Y: int | None = None
_PROBE_COMPLETE = False
_PROBE_LOCK = Lock()


def probe_qwen4_fused_gdn_decode(dtype) -> int | None:
    """Qualify bf16 SiLU and compile candidates once on the process GPU."""
    global _PROBE_COMPLETE, _PROBED_THREADGROUP_Y
    if dtype != mx.bfloat16 or not fused_gdn_runtime_supported():
        return None
    if _PROBE_COMPLETE:
        return _PROBED_THREADGROUP_Y
    with _PROBE_LOCK:
        if _PROBE_COMPLETE:
            return _PROBED_THREADGROUP_Y
        try:
            silu_matches = _qwen4_conv_silu_matches_stock()
        except Exception as exc:  # an optional optimization must fail closed
            logger.info("Qwen4 fused GDN SiLU qualification failed: %s", exc)
            silu_matches = False
        if not silu_matches:
            _PROBE_COMPLETE = True
            return None

        qkv = mx.zeros((1, 1, CONV_DIM), dtype=dtype)
        z = mx.zeros((1, 1, VALUE_DIM), dtype=dtype)
        gates = mx.zeros((1, 1, NUM_VALUE_HEADS), dtype=dtype)
        conv_state = mx.zeros((1, CONV_KERNEL - 1, CONV_DIM), dtype=dtype)
        conv_weight = mx.zeros((CONV_DIM, CONV_KERNEL, 1), dtype=dtype)
        recurrent_state = mx.zeros(
            (1, NUM_VALUE_HEADS, VALUE_HEAD_DIM, KEY_HEAD_DIM), dtype=mx.float32
        )
        vector = mx.zeros((NUM_VALUE_HEADS,), dtype=dtype)
        A_log = mx.zeros((NUM_VALUE_HEADS,), dtype=mx.float32)
        norm_weight = mx.ones((VALUE_HEAD_DIM,), dtype=dtype)
        for threadgroup_y in _THREADGROUP_Y_CANDIDATES:
            try:
                outputs = qwen4_fused_gdn_decode(
                    qkv,
                    z,
                    gates,
                    gates,
                    conv_state,
                    conv_weight,
                    A_log,
                    vector,
                    recurrent_state,
                    norm_weight,
                    1.0e-6,
                    threadgroup_y=threadgroup_y,
                )
                mx.eval(*outputs)
                _PROBED_THREADGROUP_Y = threadgroup_y
                break
            except ValueError as exc:
                if "threads per threadgroup" in str(exc):
                    continue
                logger.info("Qwen4 fused GDN probe failed: %s", exc)
                break
            except RuntimeError as exc:
                logger.info(
                    "Qwen4 fused GDN threadgroup_y=%d is unavailable: %s",
                    threadgroup_y,
                    exc,
                )
                continue
        _PROBE_COMPLETE = True
        return _PROBED_THREADGROUP_Y


__all__ = [
    "FusedGdnAdmission",
    "admit_qwen4_fused_gdn_decode",
    "fused_gdn_runtime_supported",
    "fused_gdn_decode",
    "probe_qwen4_fused_gdn_decode",
    "qwen4_fused_gdn_decode",
]
