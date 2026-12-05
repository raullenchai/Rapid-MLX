# SPDX-License-Identifier: Apache-2.0
"""Single-row affine matvec using the installed MLX arithmetic helpers."""

from functools import cache
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

_SOURCE = """
constexpr int PF = (BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS);
constexpr int PP = BITS == 2 ? 1 : 2;
constexpr int BP = (BITS == 3 || BITS == 6) ? 3 : (BITS == 5 ? 5 : 4);
constexpr int V = PF * PP;
constexpr int BLOCK = V * 32;
constexpr int ROW_W = K * BITS / 8;
constexpr int ROW_G = K / GS;
uint lane = thread_position_in_threadgroup.x;
uint row0 = threadgroup_position_in_grid.z * (2 * RPS)
          + thread_position_in_threadgroup.y * RPS;
const device uint8_t* ws = (const device uint8_t*)w + size_t(row0) * ROW_W
                         + lane * PP * BP;
const device T* sc = s + size_t(row0) * ROW_G + lane / (GS / V);
const device T* bs = b + size_t(row0) * ROW_G + lane / (GS / V);
const device T* xp = x + lane * V;
thread float xv[V], result[RPS] = {0};
for (int k = 0; k < K; k += BLOCK) {
    float sum = load_vector<T, float, V, BITS>(xp, xv);
    for (int r = 0; r < RPS; ++r) {
        result[r] += qdot<float, V, BITS>(
            ws + size_t(r) * ROW_W, xv, float(sc[r * ROW_G]), float(bs[r * ROW_G]), sum);
    }
    ws += BLOCK * BP / PF;
    sc += BLOCK / GS;
    bs += BLOCK / GS;
    xp += BLOCK;
}
for (int r = 0; r < RPS; ++r) {
    float value = simd_sum(result[r]);
    if (lane == 0) out[row0 + r] = T(value);
}
"""


@cache
def _kernel(bits, group_size):
    # Read dependency-owned helpers without copying or changing their arithmetic.
    # Missing headers or changed signatures cause the factory to decline safely.
    path = Path(mx.__file__).parent / "include/mlx/backend/metal/kernels/quantized.h"
    source = path.read_text()
    header = "// Copyright © 2023-2024 Apple Inc.\n"
    for signature, name in (
        (
            "template <typename T, typename U, int values_per_thread, int bits>",
            "load_vector",
        ),
        ("template <typename U, int values_per_thread, int bits>", "qdot"),
    ):
        start = source.index(signature + "\ninline U " + name + "(")
        end = source.index(signature + "\ninline U " + name + "_safe(", start)
        header += source[start:end]
    return mx.fast.metal_kernel(
        name=f"rapid_one_row_qmv_b{bits}_gs{group_size}",
        input_names=["x", "w", "s", "b"],
        output_names=["out"],
        header=header,
        source=_SOURCE,
    )


def qmv_fast_layout(k, n, bits, group_size, rps):
    """Admit only complete SIMD blocks with the native fast accumulation order."""
    if bits not in (2, 3, 4, 5, 6, 8) or group_size not in (32, 64, 128) or rps < 1:
        return False
    pack_factor = 8 if bits in (3, 5) else (4 if bits == 6 else 32 // bits)
    values = pack_factor * (1 if bits == 2 else 2)
    return (
        k > 0
        and n > 0
        and k % (values * 32) == 0
        and group_size % values == 0
        and n % (2 * rps) == 0
        and not (k in (64, 128) and bits in (2, 4, 8))
    )


class OneRowQmv:
    def __init__(self, linear, dtype, rps):
        self._w, self._s, self._b = linear.weight, linear.scales, linear.biases
        self.n, self.dtype = self._w.shape[0], dtype
        self.kernel = _kernel(linear.bits, linear.group_size)
        self._k = self._s.shape[1] * linear.group_size
        self.template = [
            ("T", dtype),
            ("K", self._k),
            ("BITS", linear.bits),
            ("GS", linear.group_size),
            ("RPS", rps),
        ]
        self.grid = (32, 2, self.n // (2 * rps))
        self._out_dtypes = [dtype]

    def matches(self, linear):
        return (
            getattr(linear, "weight", None) is self._w
            and getattr(linear, "scales", None) is self._s
            and getattr(linear, "biases", None) is self._b
        )

    def __call__(self, x):
        if x.dtype != self.dtype or x.shape[-1] != self._k or x.size != self._k:
            raise ValueError("one_row_qmv requires exactly one qualified row")
        return self.kernel(
            inputs=[x, self._w, self._s, self._b],
            template=self.template,
            grid=self.grid,
            threadgroup=(32, 2, 1),
            output_shapes=[(*x.shape[:-1], self.n)],
            output_dtypes=self._out_dtypes,
        )[0]


def one_row_qmv(linear, dtype, rps) -> OneRowQmv | None:
    """Build an affine single-row candidate; callers must qualify its parity."""
    try:
        if (
            not isinstance(linear, nn.QuantizedLinear)
            or linear.mode != "affine"
            or "bias" in linear
            or linear.biases is None
            or dtype not in (mx.bfloat16, mx.float16)
        ):
            return None
        w, s, b = linear.weight, linear.scales, linear.biases
        n, groups = s.shape
        k = groups * linear.group_size
        if (
            w.dtype != mx.uint32
            or s.dtype != dtype
            or b.dtype != dtype
            or b.shape != s.shape
            or w.shape != (n, k * linear.bits // 32)
            or not qmv_fast_layout(k, n, linear.bits, linear.group_size, rps)
        ):
            return None
        return OneRowQmv(linear, dtype, rps)
    except Exception:
        return None


def probe_one_row_qmv(qmv, linear, dtype) -> bool:
    """Reject compilation failures and any output bit mismatch."""
    try:
        k = linear.scales.shape[1] * linear.group_size
        x = (mx.random.normal((1, 1, k), key=mx.random.key(401)) * 0.3).astype(dtype)
        got, ref = qmv(x), linear(x)
        return bool(mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item())
    except Exception:
        return False
