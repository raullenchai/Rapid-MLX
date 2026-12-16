"""NumPy row decoders and affine packers for the DeepSeek V4.1 GGUF pilot."""

import numpy as np

_E2M1_DOUBLED = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32
)


def _blocks(packed, size, values):
    if packed.ndim != 2 or packed.dtype != np.uint8 or packed.shape[-1] % size:
        raise ValueError(f"expected a uint8 row matrix of {size}-byte blocks")
    shape = packed.shape[0], packed.shape[1] // size * values
    return np.ascontiguousarray(packed).reshape(-1, size), shape


def _half(blocks, offset):
    return blocks[:, offset : offset + 2].view("<f2").astype(np.float32)


def dequantize_f32(packed):
    blocks, shape = _blocks(packed, 4, 1)
    return blocks.view("<f4").reshape(shape)


def dequantize_bf16(packed):
    blocks, shape = _blocks(packed, 2, 1)
    return (blocks.view("<u2").astype(np.uint32) << 16).view(np.float32).reshape(shape)


def dequantize_q8_0(packed):
    blocks, shape = _blocks(packed, 34, 32)
    return (_half(blocks, 0) * blocks[:, 2:].view(np.int8)).reshape(shape)


def dequantize_mxfp4(packed):
    blocks, shape = _blocks(packed, 17, 32)
    # GGML evaluates the half-scale even at exponent 255.
    exponent = blocks[:, :1].astype(np.int16) - 128
    half_scale = np.ldexp(np.float32(1), exponent)
    qs = blocks[:, 1:]
    codes = np.concatenate((qs & 15, qs >> 4), axis=1)
    with np.errstate(over="ignore"):
        return (half_scale * _E2M1_DOUBLED[codes]).reshape(shape)


def pack_mxfp4(packed):
    """Return MLX uint32 weights and uint8 group-32 scales without requantizing."""
    blocks, shape = _blocks(packed, 17, 32)
    scales = blocks[:, 0].copy()
    if np.any(scales == 255):
        raise ValueError("GGUF MXFP4 exponent 255 has no exact MLX representation")
    # GGUF groups the first 16 codes in low nibbles and the next 16 in
    # high nibbles. MLX puts consecutive codes in each byte, low first.
    qs = blocks[:, 1:]
    words = np.empty((len(blocks), 16), dtype=np.uint8)
    words[:, :8] = (qs[:, ::2] & 15) | (qs[:, 1::2] << 4)
    words[:, 8:] = (qs[:, ::2] >> 4) | (qs[:, 1::2] & 240)
    return words.view("<u4").reshape(shape[0], -1), scales.reshape(shape[0], -1)


def dequantize_q2_k(packed):
    blocks, shape = _blocks(packed, 84, 256)
    scales = blocks[:, :16]
    qs = blocks[:, 16:80].reshape(-1, 2, 1, 32)
    shifts = np.arange(0, 8, 2, dtype=np.uint8)[None, None, :, None]
    values = ((qs >> shifts) & 3).reshape(-1, 16, 16)
    d = _half(blocks, 80) * (scales & 15)
    minimum = _half(blocks, 82) * (scales >> 4)
    return (d[..., None] * values - minimum[..., None]).reshape(shape)


def dequantize_q5_k(packed):
    blocks, shape = _blocks(packed, 176, 256)
    values, d, minimum = _q5_k_components(blocks)
    return (d[..., None] * values - minimum[..., None]).reshape(shape)


def _q5_k_components(blocks):
    # The first eight bytes hold the low six bits of the first four scale
    # and min values. Their upper two bits extend nibbles in the final four.
    first_sc, first_min, last = np.split(blocks[:, 4:16], 3, axis=1)
    scales = np.concatenate(
        (first_sc & 63, (last & 15) | ((first_sc >> 6) << 4)), axis=1
    )
    mins = np.concatenate(
        (first_min & 63, (last >> 4) | ((first_min >> 6) << 4)), axis=1
    )
    low = (
        blocks[:, 48:].reshape(-1, 4, 1, 32)
        >> np.array([0, 4], dtype=np.uint8)[None, None, :, None]
    )
    high = blocks[:, None, 16:48] >> np.arange(8, dtype=np.uint8)[None, :, None]
    values = (low.reshape(-1, 8, 32) & 15) | ((high & 1) << 4)
    d = _half(blocks, 0) * scales
    minimum = _half(blocks, 2) * mins
    return values, d, minimum


def pack_affine_q8_0(packed):
    """Rebase signed codes to unsigned, with FP32 scale and bias per 32 codes.

    Value-exact for finite scales, with no preservation of signed zero or non-finite scales.
    """
    blocks, shape = _blocks(packed, 34, 32)
    words = (blocks[:, 2:] ^ np.uint8(128)).view("<u4")
    scales = _half(blocks, 0).reshape(shape[0], -1)
    # FP32 preserves every FP16 scale and its product with 128, even when
    # the latter exceeds the finite FP16 range.
    return words.reshape(shape[0], -1), scales, -128 * scales


def pack_affine_q5_k(packed):
    """Pack the original 5-bit codes with FP32 coefficients per 32 codes."""
    blocks, shape = _blocks(packed, 176, 256)
    values, scales, minimum = _q5_k_components(blocks)
    # MLX packs a little-endian bit stream: eight codes occupy five bytes
    # and may cross byte and uint32 boundaries.
    codes = values.reshape(-1, 8)
    stream = np.zeros((len(codes), 5), dtype=np.uint8)
    for i in range(8):
        byte, shift = divmod(i * 5, 8)
        stream[:, byte] |= codes[:, i] << shift
        if shift > 3:
            stream[:, byte + 1] |= codes[:, i] >> (8 - shift)
    return (
        stream.reshape(shape[0], -1).view("<u4"),
        scales.reshape(shape[0], -1),
        -minimum.reshape(shape[0], -1),
    )


def dequantize_q6_k(packed):
    blocks, shape = _blocks(packed, 210, 256)
    low = (
        blocks[:, :128].reshape(-1, 2, 1, 64)
        >> np.array([0, 4], dtype=np.uint8)[None, None, :, None]
    )
    high = (
        blocks[:, 128:192].reshape(-1, 2, 1, 32)
        >> np.arange(0, 8, 2, dtype=np.uint8)[None, None, :, None]
    )
    values = (low.reshape(-1, 8, 32) & 15) | ((high.reshape(-1, 8, 32) & 3) << 4)
    values = values.reshape(-1, 16, 16).astype(np.int8) - 32
    d = _half(blocks, 208) * blocks[:, 192:208].view(np.int8)
    return (d[..., None] * values).reshape(shape)


DENSE_DECODERS = {
    "F32": dequantize_f32,
    "BF16": dequantize_bf16,
    "Q8_0": dequantize_q8_0,
    "MXFP4": dequantize_mxfp4,
    "Q2_K": dequantize_q2_k,
    "Q5_K": dequantize_q5_k,
    "Q6_K": dequantize_q6_k,
}
