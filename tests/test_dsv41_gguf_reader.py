"""Model-free checks for local GGUF shards and their packed rows."""

import ctypes
import mmap
import os
import struct
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from rapid_mlx.models.deepseek_v41_native import gguf_quants
from rapid_mlx.models.deepseek_v41_native.gguf import Tensor, open_gguf, release_pages
from rapid_mlx.runtime import ubc_evict


def _string(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def _field(key, fmt, *values):
    return _string(key) + struct.pack("<" + fmt, *values)


def _tensor(name, dims, kind, offset=0):
    return _field(name, "I" + "Q" * len(dims) + "IQ", len(dims), *dims, kind, offset)


def _shard(entries=(), fields=(), data=b"", *, align=32):
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(entries), len(fields))
    header += b"".join((*fields, *entries))
    return header + bytes(-len(header) % align) + data


def _split(index, total=3):
    return (
        _field("split.no", "IH", 2, index),
        _field("split.count", "IH", 2, 2),
        _field("split.tensors.count", "Ii", 5, total),
    )


def test_local_shards_and_selected_rows(tmp_path):
    values = np.arange(6, dtype="<f4")
    packed = _packed("Q5_K", (4, 176))
    floats = [_tensor("a", (3, 2), 0), _tensor("b", (1,), 0, 32)]
    architecture = _field("general.architecture", "I", 8) + _string("deepseek41")
    data = values.tobytes() + bytes(8) + values[1:2].tobytes()
    (tmp_path / "b.gguf").write_bytes(_shard(floats, (*_split(0), architecture), data))
    quantized = [_tensor("per_layer_token_embd.weight", (256, 4), 13)]
    fields = (
        *_split(1),
        _field("general.alignment", "II", 4, 64),
        _field("array", "IIQqq", 9, 11, 2, -11, 37),
        _field("strings", "IIQ", 9, 8, 2) + _string("a") + _string("猫"),
    )
    (tmp_path / "a.gguf").write_bytes(
        _shard(quantized, fields, packed.tobytes(), align=64)
    )
    with open_gguf(tmp_path) as (metadata, tensors):
        assert metadata == {
            "array": [-11, 37],
            "strings": ["a", "猫"],
            "general.architecture": "deepseek41",
            "general.alignment": 64,
        }
        assert set(tensors) == {"a", "b", "per_layer_token_embd.weight"}
        assert tensors["a"].dims == (3, 2)
        assert tensors["a"].type == "F32"
        with tensors["a"].view(1, 1) as view:
            assert view.readonly
            assert bytes(view) == values[3:].tobytes()
        with tensors["b"].view() as view:
            assert bytes(view) == values[1:2].tobytes()
        with tensors["per_layer_token_embd.weight"].view(1, 2) as view:
            assert bytes(view) == packed[1:3].tobytes()
        with pytest.raises(IndexError, match="row range"):
            tensors["a"].view(1, 2)


def _split_file(name, index, total=2, value=1):
    fields = (*_split(index, total), _field("x", "II", 4, value))
    return _shard([_tensor(name, (1,), 0)], fields, bytes(4))


def test_non_power_of_two_alignment(tmp_path):
    fields = [_field("general.alignment", "II", 4, 24)]
    entries = [_tensor("a", (1,), 0, 24)]
    value = struct.pack("<f", 1.25)
    (tmp_path / "a.gguf").write_bytes(
        _shard(entries, fields, bytes(24) + value, align=24)
    )
    with open_gguf(tmp_path) as (_, tensors), tensors["a"].view() as view:
        assert bytes(view) == value


@pytest.mark.parametrize(
    ("shards", "error"),
    [
        ([], "no GGUF shards"),
        ([b"GGUF"], "truncated GGUF header"),
        ([b"junk"], "GGUF v3"),
        ([_shard(fields=[_field("x", "IIQ", 9, 9, 0)])], "nested GGUF metadata"),
        ([_shard(fields=[_field("x", "I", 13)])], "unknown GGUF metadata"),
        ([_shard(fields=[_field("x", "II", 4, 0)] * 2)], "duplicate GGUF metadata"),
        *(
            (
                [_shard(fields=[_field("general.alignment", "II", 4, alignment)])],
                f"invalid GGUF alignment {alignment}",
            )
            for alignment in (0, 1, 3, 4)
        ),
        ([_shard([_tensor("a", (), 0)])], "invalid GGUF tensor rank"),
        ([_shard([_tensor("a", (1,), 255)])], "unsupported GGML type"),
        ([_shard([_tensor("a", (31,), 8)])], "invalid GGUF dimensions or offset"),
        ([_shard([_tensor("a", (1,), 0)] * 2, data=bytes(4))], "duplicate GGUF tensor"),
        (
            [_shard([_tensor(n, (1,), 0) for n in ("a", "b")], data=bytes(4))],
            "overlapping GGUF tensors",
        ),
        ([_shard([_tensor("a", (1,), 0)], data=bytes(3))], "truncated GGUF tensor"),
        ([_split_file("a", 0)], "incomplete"),
        ([_split_file("a", 0), _split_file("a", 1)], "duplicate GGUF tensors"),
        ([_split_file("a", 0), _split_file("b", 0)], "duplicate GGUF shards"),
        ([_split_file("a", 0), _split_file("b", 2)], "shard indices"),
        ([_split_file("a", 0), _split_file("b", 1, total=3)], "total tensor count"),
        (
            [_split_file("a", 0), _split_file("b", 1, value=2)],
            "conflicting GGUF metadata",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_invalid_gguf(tmp_path, shards, error):
    for index, raw in enumerate(shards):
        (tmp_path / f"{index}.gguf").write_bytes(raw)
    with pytest.raises(ValueError, match=error), open_gguf(tmp_path):
        pytest.fail("invalid GGUF opened")


@pytest.mark.skipif(
    not hasattr(mmap, "MADV_DONTNEED"), reason="mmap advice unavailable"
)
@pytest.mark.parametrize("advice_error", [None, OSError("unsupported advice")])
def test_release_pages(monkeypatch, advice_error):
    monkeypatch.setattr(sys, "platform", "linux")
    page = mmap.PAGESIZE
    mapping = Mock(spec=mmap.mmap)
    mapping.madvise.side_effect = advice_error
    tensor = Tensor("F32", (page // 4, 3), page, mapping, page + 4)

    release_pages(tensor)

    mapping.madvise.assert_called_once_with(mmap.MADV_DONTNEED, 2 * page, 2 * page)


@pytest.mark.parametrize("result", [0, -1, OSError("msync failed"), None])
def test_release_pages_darwin_hint(tmp_path, monkeypatch, result):
    class ReadOnlyMapping(mmap.mmap):
        madvise = Mock()

    page = mmap.PAGESIZE
    path = tmp_path / "tensor.bin"
    path.write_bytes(bytes(5 * page))
    msync = Mock(return_value=result)
    if isinstance(result, OSError):
        msync.side_effect = result
    libc = None if result is None else Mock(msync=msync)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(ubc_evict, "_get_libc", lambda: libc)

    with (
        path.open("rb") as file,
        ReadOnlyMapping(file.fileno(), 0, access=mmap.ACCESS_READ) as mapping,
    ):
        addr = np.frombuffer(mapping, dtype=np.uint8).ctypes.data
        release_pages(Tensor("F32", (page // 4, 3), page, mapping, page + 4))
        if result is None:
            msync.assert_not_called()
        else:
            msync.assert_called_once_with(addr + 2 * page, 2 * page, 0x0002)
        if result == 0:
            mapping.madvise.assert_not_called()
        else:
            mapping.madvise.assert_called_once_with(
                mmap.MADV_DONTNEED, 2 * page, 2 * page
            )


def test_release_pages_without_full_page(monkeypatch):
    libc = Mock()
    monkeypatch.setattr(ubc_evict, "_get_libc", lambda: libc)
    mapping = Mock(spec=mmap.mmap)
    release_pages(Tensor("F32", (1,), 4, mapping, 4))
    libc.msync.assert_not_called()
    mapping.madvise.assert_not_called()


@pytest.mark.skipif(sys.platform != "darwin", reason="UBC eviction is macOS-only")
def test_release_pages_evicts_live_mapping(tmp_path):
    page = mmap.PAGESIZE
    size = 4 * 1024**2
    payload = os.urandom(size)
    path = tmp_path / "tensor.bin"
    path.write_bytes(payload)
    libc = ubc_evict._get_libc()
    assert libc is not None
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    libc.mincore.restype = ctypes.c_int
    pages = (ctypes.c_ubyte * (size // page))()

    with (
        path.open("rb") as file,
        mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapping,
    ):
        addr = np.frombuffer(mapping, dtype=np.uint8).ctypes.data
        assert mapping[::page] == payload[::page]
        assert libc.mincore(addr, size, pages) == 0, ctypes.get_errno()
        assert all(state & 1 for state in pages)  # MINCORE_INCORE

        release_pages(Tensor("F32", (size // 4,), size, mapping, 0))

        assert libc.mincore(addr, size, pages) == 0, ctypes.get_errno()
        assert not any(state & 1 for state in pages)
        assert mapping[:] == payload


def test_invalid_packed_rows():
    with pytest.raises(ValueError, match="34-byte blocks"):
        gguf_quants.dequantize_q8_0(np.zeros((1, 33), dtype=np.uint8))


def _packed(kind, shape):
    rng = np.random.default_rng(98)
    packed = rng.integers(0, 256, size=shape, dtype=np.uint8)
    # Keep FP16 scales and plain floats finite, randomize their signs.
    scale_offsets = {"Q8_0": [0], "Q2_K": [80, 82], "Q5_K": [0, 2], "Q6_K": [208]}
    for offset in scale_offsets.get(kind, []):
        packed[..., offset : offset + 2] = (
            rng.uniform(-1, 1, size=(*shape[:-1], 1)).astype("<f2").view(np.uint8)
        )
    if kind == "F32":
        return rng.standard_normal((*shape[:-1], 1), dtype=np.float32).view(np.uint8)
    if kind == "BF16":
        floats = rng.standard_normal((*shape[:-1], 1), dtype=np.float32).view("<u4")
        return (floats >> 16).astype("<u2").view(np.uint8)
    return packed


@pytest.mark.parametrize(
    ("kind", "block_bytes"),
    [("F32", 4), ("BF16", 2), ("Q8_0", 34), ("Q2_K", 84), ("Q5_K", 176), ("Q6_K", 210)],
)
def test_decoders_match_gguf(kind, block_bytes):
    decoder = gguf_quants.DENSE_DECODERS[kind]
    gguf = pytest.importorskip("gguf")
    from gguf.quants import dequantize

    packed = _packed(kind, (7, 3, block_bytes)).reshape(7, -1)
    qtype = gguf.GGMLQuantizationType[kind]
    reference_input = packed.view("<f4") if kind == "F32" else packed
    expected = dequantize(reference_input, qtype)
    actual = decoder(np.asfortranarray(packed))
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)


def test_mxfp4_decoder_all_exponents():
    gguf = pytest.importorskip("gguf")
    from gguf.quants import dequantize

    blocks = _packed("MXFP4", (8, 32, 17))
    blocks[..., 0] = np.arange(256, dtype=np.uint8).reshape(8, 32)
    rows = blocks.reshape(8, -1)
    with np.errstate(over="ignore"):
        expected = dequantize(rows, gguf.GGMLQuantizationType.MXFP4)
    actual = gguf_quants.dequantize_mxfp4(np.asfortranarray(rows))
    np.testing.assert_array_equal(actual.view("u4"), expected.view("u4"))


def test_mxfp4_repack_bits_and_scales():
    codes = np.arange(16, dtype=np.uint8)
    block = np.r_[np.uint8(0), codes | ((15 - codes) << 4)][None]
    words, scales = gguf_quants.pack_mxfp4(block)
    assert words.dtype == np.uint32
    assert scales.dtype == np.uint8
    np.testing.assert_array_equal(scales, [[0]])
    qs = words.view("u1")
    np.testing.assert_array_equal(
        np.stack((qs & 15, qs >> 4), axis=-1).ravel(), np.r_[codes, codes[::-1]]
    )
    block[0, 0] = 255
    with pytest.raises(ValueError, match="exponent 255"):
        gguf_quants.pack_mxfp4(block)


@pytest.fixture(params=[("Q8_0", 34, 8), ("Q5_K", 176, 5)], ids=["q8_0", "q5_k"])
def affine_blocks(request):
    kind, block_bytes, bits = request.param
    packed = _packed(kind, (7, 3, block_bytes))
    packed[0, :, :2] = (
        np.array([0, -65504, 2**-24], dtype="<f2").view("u1").reshape(3, 2)
    )
    if kind == "Q8_0":
        packed[..., 2:4] = [128, 127]  # signed -128, 127
    else:
        packed[0, :, 2:4] = (
            np.array([0, -(2**-24), 65504], dtype="<f2").view("u1").reshape(3, 2)
        )
        packed[..., 16:18] = [0, 255]
        packed[..., 48:50] = [0, 255]  # unsigned 0, 31 in the first two groups
    rows = packed.reshape(7, -1)
    pack = getattr(gguf_quants, f"pack_affine_{kind.lower()}")
    decode = getattr(gguf_quants, f"dequantize_{kind.lower()}")
    return bits, pack(rows), decode(rows)


def test_affine_packed_blocks_numpy(affine_blocks):
    bits, (words, scales, biases), expected = affine_blocks
    assert words.dtype == np.uint32
    assert scales.dtype == biases.dtype == np.float32
    # Unpack using the bit-stream definition, including codes spanning words.
    unpacked = np.unpackbits(words.view("u1"), axis=-1, bitorder="little")
    codes = unpacked.reshape(*scales.shape, 32, bits) @ (1 << np.arange(bits))
    actual = codes.astype(np.float32) * scales[..., None] + biases[..., None]
    np.testing.assert_array_equal(actual.reshape(expected.shape), expected)


@pytest.fixture(scope="module")
def mlx_backend():
    result = subprocess.run(
        [sys.executable, "-c", "import mlx.core"],
        capture_output=True,
        check=False,
    )
    if result.returncode:
        pytest.skip("MLX cannot import on this host, including for CPU streams")
    import mlx.core as mx

    return mx


@pytest.mark.requires_mlx
def test_mxfp4_repack_mlx_cpu(mlx_backend):
    mx = mlx_backend
    blocks = _packed("MXFP4", (2, 4, 17))
    blocks[..., 0] = [[0, 1, 2, 128], [125, 126, 127, 129]]
    rows = blocks.reshape(2, -1)
    words, scales = gguf_quants.pack_mxfp4(rows)
    expected = gguf_quants.dequantize_mxfp4(rows)
    with mx.stream(mx.cpu):
        weight = mx.array(words).reshape(2, 1, -1)
        scale = mx.array(scales).reshape(2, 1, -1)
        actual = mx.dequantize(weight, scale, mode="mxfp4", dtype=mx.float32)
        np.testing.assert_array_equal(np.array(actual).reshape(2, -1), expected)
        output = mx.gather_qmm(
            mx.ones((1, 1, 128)),
            weight,
            scale,
            rhs_indices=mx.array([1, 0]),
            mode="mxfp4",
        )
        np.testing.assert_array_equal(
            np.array(output).ravel(), expected.sum(axis=1)[::-1]
        )


@pytest.mark.requires_mlx
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_affine_packed_blocks_mlx(affine_blocks, mlx_backend, device):
    mx = mlx_backend
    if device == "gpu" and not mx.metal.is_available():
        pytest.skip("MLX GPU backend unavailable")
    bits, arrays, expected = affine_blocks
    with mx.stream(getattr(mx, device)):
        actual = mx.dequantize(*(mx.array(a) for a in arrays), group_size=32, bits=bits)
        np.testing.assert_array_equal(np.asarray(actual), expected)
