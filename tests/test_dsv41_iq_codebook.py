"""Model-free GGUF IQ reference and routed Metal parity tests."""

import numpy as np
import pytest

from rapid_mlx.models.deepseek_v41_native import iq_codebook


@pytest.fixture(scope="module")
def mlx():
    return pytest.importorskip("mlx.core", exc_type=ImportError)


@pytest.fixture(
    scope="module", params=["IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ1_S"]
)
def quant(request):
    pytest.importorskip("gguf")
    from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, quants

    name = request.param
    qtype = GGMLQuantizationType[name]
    cls = getattr(quants, name)
    cls.init_grid()
    grid = cls.grid.reshape(cls.grid_shape).astype(
        np.int8 if name == "IQ1_S" else np.uint8
    )
    signs = (
        None
        if name in ("IQ2_S", "IQ1_S")
        else np.frombuffer(quants.IQ2_XXS.ksigns, dtype=np.uint8)
    )
    return qtype, GGML_QUANT_SIZES[qtype][1], grid, signs


def _packed(rng, experts, out, width, block_bytes):
    blocks = rng.integers(
        0, 256, (experts, out, width // 256, block_bytes), dtype=np.uint8
    )
    # Every payload is valid. Supply finite fp16 scales with both signs.
    blocks[..., :2] = (
        rng.uniform(-1, 1, blocks.shape[:-1] + (1,)).astype("<f2").view(np.uint8)
    )
    return blocks.reshape(experts, out, -1)


def _decode(qtype, packed, grid, signs):
    decoder = getattr(iq_codebook, f"dequantize_{qtype.name.lower()}")
    return decoder(packed, grid) if signs is None else decoder(packed, grid, signs)


def test_dequantize_matches_gguf(quant):
    from gguf.quants import dequantize

    qtype, block_bytes, grid, signs = quant
    packed = _packed(np.random.default_rng(19), 1, 7, 768, block_bytes)[0]
    expected = dequantize(packed, qtype)
    actual = _decode(qtype, np.asfortranarray(packed), grid, signs)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)


def test_dequantize_rejects_partial_blocks(quant):
    qtype, block_bytes, grid, signs = quant
    with pytest.raises(ValueError, match=f"{block_bytes}-byte"):
        _decode(qtype, np.zeros((2, block_bytes - 1), dtype=np.uint8), grid, signs)


@pytest.fixture
def routed_case(quant, width):
    qtype, block_bytes, grid, signs = quant
    rng = np.random.default_rng(21)
    packed = _packed(rng, 3, 9, width, block_bytes)
    inputs = rng.standard_normal((2, width), dtype=np.float32)
    indices = np.array([[2, 0, 2], [1, 3, -1]], dtype=np.int32)
    dense = np.stack([_decode(qtype, w, grid, signs) for w in packed])
    invalid = (indices < 0) | (indices >= len(dense))
    expected = (
        dense[np.where(invalid, 0, indices)] @ inputs[:, None, :, None]
    ).squeeze(-1)
    expected[invalid] = 0
    return (qtype.name, packed, inputs, indices, grid, signs), expected


@pytest.mark.parametrize("width", [256, 1280])
def test_reference_routes(routed_case):
    args, expected = routed_case
    np.testing.assert_allclose(
        iq_codebook._reference_routes(*args), expected, atol=1e-5, rtol=1e-6
    )


@pytest.mark.parametrize("width", [256, 1280])
def test_metal_routes(mlx, routed_case, monkeypatch):
    mx = mlx
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("Metal kernel requires a GPU")
    monkeypatch.setenv("RAPID_MLX_DSV41_FUSED", "1")
    (name, *arrays), expected = routed_case

    def unexpected_reference(*args):
        pytest.fail("Metal test used the reference route")

    monkeypatch.setattr(iq_codebook, "_reference_routes", unexpected_reference)
    actual = iq_codebook.iq_route_qmv(
        name, *(mx.array(a) if a is not None else None for a in arrays)
    )
    assert actual.shape == expected.shape
    assert actual.dtype == mx.float32
    np.testing.assert_allclose(np.asarray(actual), expected, atol=2e-3, rtol=2e-5)


@pytest.mark.parametrize("width", [256])
def test_switch_and_layout(mlx, routed_case, monkeypatch):
    mx = mlx
    monkeypatch.setenv("RAPID_MLX_DSV41_FUSED", "0")
    (name, packed, inputs, indices, grid, signs), expected = routed_case
    packed, inputs, indices, grid = map(mx.array, (packed, inputs, indices, grid))
    signs = mx.array(signs) if signs is not None else None

    def unexpected_kernel(*args):
        pytest.fail("the V4.1 switch disabled the Metal kernel")

    monkeypatch.setattr(iq_codebook, "_kernel", unexpected_kernel)
    route = iq_codebook.iq_route_qmv
    actual = route(name, packed, inputs, indices, grid, signs)
    np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-5, rtol=1e-6)
    if name == "IQ2_XXS":
        legacy = iq_codebook.iq2_xxs_route_qmv(packed, inputs, indices, grid, signs)
        np.testing.assert_array_equal(np.asarray(legacy), np.asarray(actual))
    with pytest.raises(ValueError, match="rank-three"):
        route(name, packed[0], inputs, indices, grid, signs)
    with pytest.raises(ValueError, match=f"unsupported {name}"):
        route(name, packed[..., :-1], inputs, indices, grid, signs)
