# SPDX-License-Identifier: Apache-2.0
"""Polyphase audio resampling with NumPy.

The engine needs two functions of ``scipy.signal``. SciPy adds 52 MB to the
desktop app, and importing ``scipy.signal`` costs 55 MB of memory, so the app
ships without it. Both functions follow SciPy's definitions, and the tests
compare them with SciPy.
"""

from __future__ import annotations

import math

import numpy as np

# Input windows are copied in blocks of about this many samples.
_BLOCK_SAMPLES = 1 << 20


def firwin(
    numtaps: int, cutoff: float, *, window: tuple[str, float] = ("kaiser", 5.0)
) -> np.ndarray:
    """Low-pass FIR filter; ``cutoff`` is a fraction of the Nyquist rate."""
    name, beta = window
    if name != "kaiser":
        raise ValueError(f"unsupported window: {name}")
    position = np.arange(numtaps) - (numtaps - 1) / 2
    taps: np.ndarray = np.sinc(cutoff * position) * np.kaiser(numtaps, beta)
    taps /= taps.sum()
    return taps


def resample_poly(
    x: np.ndarray,
    up: int,
    down: int,
    axis: int = 0,
    window: tuple[str, float] | np.ndarray = ("kaiser", 5.0),
    padtype: str = "constant",
) -> np.ndarray:
    """Change the sample rate of ``x`` by ``up / down`` along ``axis``.

    ``window`` is a Kaiser window for the default filter, or the filter taps.
    Beyond its ends the signal is silent (``constant``) or holds its first and
    last values (``edge``).
    """
    if up < 1 or down < 1:
        raise ValueError("up and down must be >= 1")
    if padtype not in ("constant", "edge"):
        raise ValueError(f"unsupported padtype: {padtype}")
    x = np.asarray(x)
    divisor = math.gcd(up, down)
    up, down = up // divisor, down // divisor
    if up == down:
        return x.copy()

    if isinstance(window, tuple):
        max_rate = max(up, down)
        taps = firwin(20 * max_rate + 1, 1 / max_rate, window=window)
        if np.issubdtype(x.dtype, np.floating):
            taps = taps.astype(x.dtype)
    else:
        taps = np.asarray(window)
    dtype = np.result_type(taps, x, np.float32)
    center = (len(taps) - 1) // 2

    # Row r holds the taps that meet input samples when an output sample falls
    # r steps after one, in the order the input samples arrive.
    width = -(-len(taps) // up)
    phases = np.zeros((up, width), dtype)
    phases.T.flat[: len(taps)] = taps * up
    phases = phases[:, ::-1]

    signal = np.moveaxis(x, axis, -1)
    n_in = signal.shape[-1]
    n_out = -(-n_in * up // down)
    last = (center + (n_out - 1) * down) // up
    pad = [(0, 0)] * (signal.ndim - 1) + [(width - 1, max(0, last - n_in + 1))]
    padded = np.pad(signal, pad, mode="edge" if padtype == "edge" else "constant")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width, axis=-1)

    result = np.empty((*signal.shape[:-1], n_out), dtype)
    rows = max(1, _BLOCK_SAMPLES // width)
    for first in range(min(up, n_out)):
        start, phase = divmod(center + first * down, up)
        selected = windows[..., start::down, :]
        target = result[..., first::up]
        for begin in range(0, target.shape[-1], rows):
            end = min(begin + rows, target.shape[-1])
            block = selected[..., begin:end, :].astype(dtype)
            target[..., begin:end] = block @ phases[phase]
    return np.moveaxis(result, -1, axis)
