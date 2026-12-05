"""The PLE short convolution's decode path matches the grouped convolution."""

import pytest

pytestmark = pytest.mark.requires_mlx

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from rapid_mlx.models import qwen4_exp  # noqa: E402

CHANNELS = 48
KERNEL = 4
DILATION = 3


def _conv():
    mx.random.seed(0)
    conv = nn.Conv1d(
        CHANNELS,
        CHANNELS,
        kernel_size=KERNEL,
        dilation=DILATION,
        groups=CHANNELS,
        bias=False,
    )
    conv.weight = mx.random.normal(conv.weight.shape)
    return conv


@pytest.mark.parametrize("new_rows", [1, 2, 5])
def test_shifted_conv_matches_grouped_conv_float32(new_rows):
    conv = _conv()
    rows = (KERNEL - 1) * DILATION + new_rows
    x = mx.random.normal((2, rows, CHANNELS))
    expected = conv(x)
    actual = qwen4_exp._depthwise_dilated_conv(x, conv.weight, DILATION)
    assert actual.shape == expected.shape
    assert actual.dtype == x.dtype
    assert mx.allclose(actual, expected, atol=1e-5, rtol=1e-5).item()


def test_shifted_conv_matches_grouped_conv_bfloat16():
    conv = _conv()
    conv.weight = conv.weight.astype(mx.bfloat16)
    x = mx.random.normal((1, (KERNEL - 1) * DILATION + 1, CHANNELS)).astype(mx.bfloat16)
    expected = conv(x).astype(mx.float32)
    actual = qwen4_exp._depthwise_dilated_conv(x, conv.weight, DILATION)
    assert actual.dtype == mx.bfloat16
    assert mx.allclose(actual.astype(mx.float32), expected, atol=5e-2).item()


class _Layer:
    """Just the attributes ``PLELayer._short_conv`` reads."""

    def __init__(self, conv):
        self.conv1d = conv
        self.conv_dilation = DILATION
        self.conv_state_len = (KERNEL - 1) * DILATION


def test_short_conv_decode_and_prefill_paths_agree():
    conv = _conv()
    layer = _Layer(conv)
    state = mx.random.normal((1, layer.conv_state_len, CHANNELS))
    short = mx.random.normal((1, 1, CHANNELS))
    long_rows = qwen4_exp._PLE_SHIFTED_CONV_MAX_ROWS + 1
    long = mx.random.normal((1, long_rows, CHANNELS))

    class _Cache(list):
        lengths = None

        def __init__(self):
            super().__init__([None, None, state])

    for x in (short, long):
        cache = _Cache()
        out = qwen4_exp.PLELayer._short_conv(layer, x, cache)
        expected = nn.silu(conv(mx.concatenate([state, x], axis=1)))
        assert out.shape == (1, x.shape[1], CHANNELS)
        assert mx.allclose(out, expected, atol=1e-5, rtol=1e-5).item()
