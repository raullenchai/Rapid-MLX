# SPDX-License-Identifier: Apache-2.0
"""The NumPy resampler against SciPy, whose definitions it follows."""

from __future__ import annotations

import numpy as np
import pytest

from rapid_mlx.audio.resampling import firwin, resample_poly

RATES = [(1, 3), (3, 1), (160, 441), (441, 160), (2, 1), (1, 2), (24_000, 44_100)]


@pytest.mark.parametrize("taps", [21, 1_001])
@pytest.mark.parametrize("cutoff", [0.01, 0.3])
def test_filter_matches_scipy(taps, cutoff) -> None:
    signal = pytest.importorskip("scipy.signal")
    window = ("kaiser", 14.77)

    np.testing.assert_allclose(
        firwin(taps, cutoff, window=window),
        signal.firwin(taps, cutoff, window=window),
        atol=1e-15,
    )


@pytest.mark.parametrize(("up", "down"), RATES)
@pytest.mark.parametrize("padtype", ["constant", "edge"])
@pytest.mark.parametrize("own_filter", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
@pytest.mark.parametrize(
    ("shape", "axis"), [((1,), 0), ((50,), 0), ((3_000, 2), 0), ((2, 777), -1)]
)
def test_resampling_matches_scipy(
    up, down, padtype, own_filter, dtype, shape, axis
) -> None:
    signal = pytest.importorskip("scipy.signal")
    audio = (np.random.default_rng(0).standard_normal(shape) * 1_000).astype(dtype)
    window = ("kaiser", 5.0)
    if own_filter:
        # The long filter that speech recognition resamples its input with.
        longest = max(up, down) // np.gcd(up, down)
        window = signal.firwin(128 * longest + 1, 0.9476 / longest)

    expected = signal.resample_poly(
        audio, up, down, axis=axis, window=window, padtype=padtype
    )
    actual = resample_poly(audio, up, down, axis=axis, window=window, padtype=padtype)

    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, atol=1e-6 * np.abs(audio).max())


def test_a_tone_keeps_its_pitch_and_level() -> None:
    tone = np.sin(2 * np.pi * 440 * np.arange(44_100) / 44_100).astype(np.float32)

    result = resample_poly(tone, 16_000, 44_100)

    expected = np.sin(2 * np.pi * 440 * np.arange(16_000) / 16_000)
    np.testing.assert_allclose(result[200:-200], expected[200:-200], atol=2e-3)


def test_equal_rates_return_a_copy() -> None:
    audio = np.arange(4, dtype=np.float32)

    result = resample_poly(audio, 2, 2)

    assert result is not audio
    np.testing.assert_array_equal(result, audio)


def test_unsupported_options_are_refused() -> None:
    audio = np.zeros(4, dtype=np.float32)

    with pytest.raises(ValueError, match="up and down"):
        resample_poly(audio, 0, 1)
    with pytest.raises(ValueError, match="padtype"):
        resample_poly(audio, 2, 1, padtype="mean")
    with pytest.raises(ValueError, match="window"):
        firwin(5, 0.5, window=("hann", 0.0))
