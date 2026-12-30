"""Experimental GGUF IQ dequantization and routed matvec."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from .gguf_quants import dequantize_q2_k
from .kernels import custom_kernels_enabled

if TYPE_CHECKING:
    import mlx.core as mx

_BLOCK_VALUES = 256


def _unpack(packed, block_bytes, name):
    packed = np.asarray(packed)
    if packed.dtype != np.uint8 or packed.ndim != 2 or packed.shape[1] % block_bytes:
        raise ValueError(
            f"expected a 2-D uint8 matrix of {block_bytes}-byte {name} blocks"
        )
    rows, row_bytes = packed.shape
    blocks_per_row = row_bytes // block_bytes
    blocks = np.ascontiguousarray(packed).reshape(rows * blocks_per_row, block_bytes)
    d = blocks[:, :2].view("<f2").astype(np.float32)
    return d, blocks, (rows, blocks_per_row * _BLOCK_VALUES)


def _signed(values, masks):
    bits = (masks[..., None] >> np.arange(8, dtype=np.uint8)) & 1
    return values * np.where(bits, np.float32(-1), np.float32(1))


def _indexed_signs(fields, signs):
    return signs[(fields[..., None] >> np.arange(0, 28, 7, dtype=np.uint32)) & 127]


def _nibble_scales(d, scales):
    # One scale per pair of 8-value groups, low nibble first.
    nibbles = (scales[..., None] >> np.array([0, 4], dtype=np.uint8)) & 15
    return (d[..., None] * (np.float32(0.5) + nibbles) * np.float32(0.25)).repeat(
        2, axis=-1
    )


def dequantize_iq2_xxs(
    packed: np.ndarray, grid: np.ndarray, signs: np.ndarray
) -> np.ndarray:
    """Decode a uint8 matrix of packed rows to float32.

    The grid has shape (256, 8) with one byte per magnitude. The sign table
    has shape (128,) with one byte mask per sign index, low bit first.
    """
    d, blocks, shape = _unpack(packed, 66, "IQ2_XXS")
    chunks = blocks[:, 2:].reshape(-1, 8, 8)
    fields = chunks[..., 4:].view("<u4").squeeze(-1)
    scale = d * (np.float32(0.5) + (fields >> 28).astype(np.float32)) * np.float32(0.25)
    values = scale[..., None, None] * grid[chunks[..., :4]]
    return _signed(values, _indexed_signs(fields, signs)).reshape(shape)


def dequantize_iq2_xs(
    packed: np.ndarray, grid: np.ndarray, signs: np.ndarray
) -> np.ndarray:
    """Decode IQ2_XS using a (512, 8) grid and 128 sign masks."""
    d, blocks, shape = _unpack(packed, 74, "IQ2_XS")
    qs = blocks[:, 2:66].view("<u2").reshape(-1, 8, 4)
    scale = _nibble_scales(d, blocks[:, 66:])
    values = scale[..., None] * grid[qs & 511]
    return _signed(values, signs[qs >> 9]).reshape(shape)


def dequantize_iq2_s(packed: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Decode IQ2_S using a (1024, 8) grid and in-block sign masks."""
    d, blocks, shape = _unpack(packed, 82, "IQ2_S")
    qs = blocks[:, 2:34].reshape(-1, 8, 4)
    masks = blocks[:, 34:66].reshape(-1, 8, 4)
    high = (blocks[:, 66:74, None] >> np.arange(0, 8, 2, dtype=np.uint8)) & 3
    scale = _nibble_scales(d, blocks[:, 74:])
    values = scale[..., None] * grid[qs | (high.astype(np.uint16) << 8)]
    return _signed(values, masks).reshape(shape)


def dequantize_iq3_xxs(
    packed: np.ndarray, grid: np.ndarray, signs: np.ndarray
) -> np.ndarray:
    """Decode IQ3_XXS using a (256, 4) grid and 128 sign masks."""
    d, blocks, shape = _unpack(packed, 98, "IQ3_XXS")
    qs = blocks[:, 2:66].reshape(-1, 8, 8)
    fields = blocks[:, 66:].view("<u4")
    scale = d * (np.float32(0.5) + (fields >> 28).astype(np.float32)) * np.float32(0.5)
    values = scale[..., None, None] * grid[qs].reshape(-1, 8, 4, 8)
    return _signed(values, _indexed_signs(fields, signs)).reshape(shape)


def dequantize_iq1_s(packed: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Decode IQ1_S using a (2048, 8) signed grid and in-block delta signs."""
    d, blocks, shape = _unpack(packed, 50, "IQ1_S")
    qs = blocks[:, 2:34].reshape(-1, 8, 4)
    fields = blocks[:, 34:].view("<u2")
    high = (fields[..., None] >> np.arange(0, 12, 3, dtype=np.uint16)) & 7
    scale = d * (2 * ((fields >> 12) & 7) + 1)
    delta = np.where(fields & 0x8000, np.float32(-0.125), np.float32(0.125))
    return (
        scale[..., None, None] * (grid[qs | (high << 8)] + delta[..., None, None])
    ).reshape(shape)


# Block bytes, grid shape, and NumPy decoder by GGUF type name.
_FORMATS = {
    "IQ2_XXS": (66, (256, 8), dequantize_iq2_xxs),
    "IQ2_XS": (74, (512, 8), dequantize_iq2_xs),
    "IQ2_S": (82, (1024, 8), dequantize_iq2_s),
    "IQ3_XXS": (98, (256, 4), dequantize_iq3_xxs),
    "IQ1_S": (50, (2048, 8), dequantize_iq1_s),
}
_ROUTE_FORMATS = {**_FORMATS, "Q2_K": (84, None, dequantize_q2_k)}


# The Metal loop adapts the kernel_mul_mv_iq*_f32 paths (llama.cpp, b4900).
#
# MIT License
# Copyright (c) 2023-2024 The ggml authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
_HEADER = r"""
// GGUF blocks need not be aligned to a 32-bit word.
inline uint iq_u16(const device uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8);
}

inline uint iq_u32(const device uchar* p) {
    return iq_u16(p) | (iq_u16(p + 2) << 16);
}
"""

_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
#if defined(IQ2_XXS) || defined(IQ2_XS) || defined(IQ3_XXS)
    const uint tid = 32 * simd + lane;
    threadgroup uchar grids[GRID_BYTES];
    threadgroup uchar signs[128];
    for (uint i = tid; i < GRID_BYTES; i += 64) {
        grids[i] = grid_table[i];
    }
    signs[tid] = sign_table[tid];
    signs[tid + 64] = sign_table[tid + 64];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#elif !defined(Q2_K)
    const auto grids = grid_table;
#endif

    const uint route = threadgroup_position_in_grid.z;
    const uint first_row = threadgroup_position_in_grid.y * 8 + simd * 4;
    const uint expert = indices[route];
    const device float* x = input + (route / TOPK) * K;
    constexpr uint row_bytes = (K / 256) * BLOCK_BYTES;
    float sums[4] = {};
    // Each lane handles a 32-value chunk and reuses its input across four rows.
    for (uint chunk = lane; expert < EXPERTS && chunk < K / 32; chunk += 32) {
        float values[32];
        for (uint j = 0; j < 32; ++j) {
            values[j] = x[32 * chunk + j];
        }
        const uint block_offset = (chunk / 8) * BLOCK_BYTES;
        const uint c = chunk % 8;
#if defined(IQ1_S)
        float input_sum = 0.0f;
        for (uint j = 0; j < 32; ++j) {
            input_sum += values[j];
        }
#endif
        for (uint r = 0; r < 4 && first_row + r < OUT; ++r) {
            const size_t row = size_t(expert) * OUT + first_row + r;
            const device uchar* block = weight + row * row_bytes + block_offset;
#if defined(Q2_K)
            const float d = float(as_type<half>(ushort(iq_u16(block + 80))));
            const float dmin = float(as_type<half>(ushort(iq_u16(block + 82))));
            const device uchar* qs = block + 16 + 32 * (c / 4);
            const uint shift = 2 * (c % 4);
            for (uint group = 0; group < 2; ++group) {
                const uint scale = block[2 * c + group];
                const float dl = d * float(scale & 15u);
                const float ml = dmin * float(scale >> 4);
                for (uint j = 16 * group; j < 16 * (group + 1); ++j) {
                    const float quant = float((qs[j] >> shift) & 3u);
                    sums[r] += values[j] * (dl * quant - ml);
                }
            }
#else
            const float d = float(as_type<half>(ushort(iq_u16(block))));
#if defined(IQ2_XXS)
            const device uchar* qs = block + 2 + 8 * c;
            const uint fields = iq_u32(qs + 4);
#elif defined(IQ2_XS)
            const device uchar* qs = block + 2 + 8 * c;
            const uint scale = block[66 + c];
#elif defined(IQ2_S)
            const device uchar* qs = block + 2 + 4 * c;
            const uint high = block[66 + c];
            const uint scale = block[74 + c];
#elif defined(IQ3_XXS)
            const device uchar* qs = block + 2 + 8 * c;
            const uint fields = iq_u32(block + 66 + 4 * c);
#elif defined(IQ1_S)
            const device uchar* qs = block + 2 + 4 * c;
            const uint fields = iq_u16(block + 34 + 2 * c);
#endif
            float dots[2] = {};
            for (uint g = 0; g < 4; ++g) {
#if defined(IQ3_XXS)
                const auto grid_lo = grids + 4 * uint(qs[2 * g]);
                const auto grid_hi = grids + 4 * uint(qs[2 * g + 1]);
                const uint mask = signs[(fields >> (7 * g)) & 127u];
                for (uint j = 0; j < 4; ++j) {
                    const float lo = (mask & (1u << j)) ? -1.0f : 1.0f;
                    const float hi = (mask & (16u << j)) ? -1.0f : 1.0f;
                    dots[0] += values[8 * g + j] * float(grid_lo[j]) * lo;
                    dots[1] += values[8 * g + j + 4] * float(grid_hi[j]) * hi;
                }
#elif defined(IQ1_S)
                const uint index = uint(qs[g]) | (((fields >> (3 * g)) & 7u) << 8);
                for (uint j = 0; j < 8; ++j) {
                    dots[0] += values[8 * g + j] * float(grids[8 * index + j]);
                }
#else
#if defined(IQ2_XXS)
                const uint index = qs[g];
                const uint mask = signs[(fields >> (7 * g)) & 127u];
                const uint part = 0;
#elif defined(IQ2_XS)
                const uint q = iq_u16(qs + 2 * g);
                const uint index = q & 511u;
                const uint mask = signs[q >> 9];
                const uint part = g / 2;
#elif defined(IQ2_S)
                const uint index = uint(qs[g]) | (((high >> (2 * g)) & 3u) << 8);
                const uint mask = qs[32 + g];
                const uint part = g / 2;
#endif
                const auto grid = grids + 8 * index;
                for (uint j = 0; j < 8; ++j) {
                    const float sign = (mask & (1u << j)) ? -1.0f : 1.0f;
                    dots[part] += values[8 * g + j] * float(grid[j]) * sign;
                }
#endif
            }
#if defined(IQ1_S)
            const float delta = (fields & 0x8000u) ? -0.125f : 0.125f;
            sums[r] += d * float(2 * ((fields >> 12) & 7u) + 1)
                     * (dots[0] + delta * input_sum);
#elif defined(IQ2_XS) || defined(IQ2_S)
            sums[r] += d * (0.5f + float(scale & 15u)) * dots[0]
                     + d * (0.5f + float(scale >> 4)) * dots[1];
#else
            sums[r] += d * (0.5f + float(fields >> 28)) * (dots[0] + dots[1]);
#endif
#endif
        }
    }
    for (uint r = 0; r < 4 && first_row + r < OUT; ++r) {
        const float sum = simd_sum(sums[r]);
        if (lane == 0) {
#if defined(IQ1_S) || defined(Q2_K)
            output[route * OUT + first_row + r] = sum;
#elif defined(IQ3_XXS)
            output[route * OUT + first_row + r] = sum * 0.5f;
#else
            output[route * OUT + first_row + r] = sum * 0.25f;
#endif
        }
    }
"""


@lru_cache(maxsize=len(_ROUTE_FORMATS))
def _kernel(type_name):
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name=f"rapid_v41_{type_name.lower()}_route_qmv",
        input_names=["input", "weight", "indices", "grid_table", "sign_table"],
        output_names=["output"],
        source=_SOURCE,
        header=f"#define {type_name} 1\n" + _HEADER,
        ensure_row_contiguous=True,
    )


def _reference_routes(type_name, weight, inputs, indices, grid, signs):
    _, _, decode = _ROUTE_FORMATS[type_name]
    tables = () if grid is None else (np.asarray(grid),)
    if signs is not None:
        tables += (np.asarray(signs),)
    inputs, indices = np.asarray(inputs), np.asarray(indices)
    output = np.zeros((*indices.shape, weight.shape[1]), dtype=np.float32)
    for (token, slot), expert in np.ndenumerate(indices):
        if 0 <= expert < weight.shape[0]:
            dense = decode(np.asarray(weight[int(expert)]), *tables)
            output[token, slot] = dense @ inputs[token]
    return output


def iq_tables_match(type_name: str, grid, signs) -> bool:
    """Whether the MLX grid and sign table are the ones a route format needs."""
    import mlx.core as mx

    grid_shape = _ROUTE_FORMATS[type_name][1]
    uses_sign_table = type_name in ("IQ2_XXS", "IQ2_XS", "IQ3_XXS")
    grid_dtype = mx.int8 if type_name == "IQ1_S" else mx.uint8
    return (
        (grid is None) == (grid_shape is None)
        and (grid is None or (grid.dtype == grid_dtype and grid.shape == grid_shape))
        and (signs is not None) == uses_sign_table
        and (signs is None or (signs.dtype == mx.uint8 and signs.shape == (128,)))
    )


def iq_route_qmv(
    type_name: str,
    weight: mx.array,
    inputs: mx.array,
    indices: mx.array,
    grid: mx.array | None = None,
    signs: mx.array | None = None,
) -> mx.array:
    """Map (tokens, K) and (tokens, topk) to (tokens, topk, out).

    Pass a GGUF type name such as "IQ2_XS". Weight is uint8 with shape
    (experts, out, K/256 * block_bytes). Tables follow the corresponding
    decoder. IQ1_S uses an int8 grid, and the other grids use uint8.
    IQ2_S and IQ1_S carry signs in the blocks. The other formats require
    a uint8 sign table. Q2_K needs neither table. Invalid expert IDs produce zero.
    """
    if type_name not in _ROUTE_FORMATS:
        raise ValueError(f"unknown GGUF route type: {type_name}")
    import mlx.core as mx

    block_bytes, grid_shape, _ = _ROUTE_FORMATS[type_name]
    if weight.ndim != 3 or inputs.ndim != 2 or indices.ndim != 2:
        raise ValueError("expected rank-three weights and rank-two inputs and indices")
    experts, out, row_bytes = weight.shape
    tokens, width = inputs.shape
    topk = indices.shape[1]
    if not (
        weight.dtype == mx.uint8
        and iq_tables_match(type_name, grid, signs)
        and inputs.dtype == mx.float32
        and indices.dtype in (mx.uint32, mx.int32)
        and min(experts, out, tokens, topk, width) > 0
        and width % _BLOCK_VALUES == 0
        and row_bytes == width // _BLOCK_VALUES * block_bytes
        and indices.shape[0] == tokens
    ):
        raise ValueError(f"unsupported {type_name} route QMV layout")
    if not (
        custom_kernels_enabled()
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    ):
        return mx.array(
            _reference_routes(type_name, weight, inputs, indices, grid, signs)
        )

    routes = tokens * topk
    flat_indices = indices.astype(mx.uint32).reshape(-1)
    (output,) = _kernel(type_name)(
        # Formats with inline scales/signs leave the corresponding inputs unused.
        inputs=[
            inputs,
            weight,
            flat_indices,
            flat_indices if grid is None else grid,
            flat_indices if signs is None else signs,
        ],
        template=[
            ("TOPK", topk),
            ("K", width),
            ("OUT", out),
            ("EXPERTS", experts),
            ("BLOCK_BYTES", block_bytes),
            ("GRID_BYTES", grid_shape[0] * grid_shape[1] if grid_shape else 0),
        ],
        grid=(32, 2 * ((out + 7) // 8), routes),
        threadgroup=(32, 2, 1),
        output_shapes=[(routes, out)],
        output_dtypes=[mx.float32],
    )
    return output.reshape(tokens, topk, out)


def iq2_xxs_route_qmv(weight, inputs, indices, grid, signs):
    """Forward the original IQ2_XXS pilot call to the shared dispatcher."""
    return iq_route_qmv("IQ2_XXS", weight, inputs, indices, grid, signs)
