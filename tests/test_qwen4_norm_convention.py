# SPDX-License-Identifier: Apache-2.0
"""Qwen4 RMSNorm convention detection on real anchor statistics (#6036)."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.requires_mlx

mx = pytest.importorskip("mlx.core")

from rapid_mlx.models.qwen4_norm_convention import (  # noqa: E402
    normalize_qwen4_checkpoint,
)

# Per-layer means of attn_hyper_connection.hc_norm.weight in the public
# Qwen4-35B-A3B weights, zero-centered (4 of 40 anchors exceed 0.5).
QWEN4_35B_ZERO_CENTERED = [
    -0.06, -0.2, -0.135, -0.408, -0.114, -0.092, -0.182, -0.384, -0.121, -0.061,
    -0.174, -0.386, -0.196, -0.146, -0.126, -0.391, 0.042, 0.09, -0.126, -0.324,
    0.101, -0.103, 0.172, -0.186, 0.083, 0.035, 0.362, -0.102, 0.272, 0.464,
    0.524, 0.056, 0.367, 0.683, 0.441, 0.007, 0.567, 0.573, 0.06, 0.028,
]  # fmt: skip


class _Norm:
    def __init__(self):
        self.weight = mx.zeros((8,))


class _Model:
    def __init__(self, n):
        self._modules = [
            (f"model.layers.{i}.attn_hyper_connection.hc_norm", _Norm())
            for i in range(n)
        ]

    def named_modules(self):
        return self._modules


def _detect(means):
    model = _Model(len(means))
    weights = {
        f"{path}.weight": mx.full((8,), mean, dtype=mx.float32)
        for (path, _), mean in zip(model.named_modules(), means)
    }
    return normalize_qwen4_checkpoint(model, weights, _Norm)


def test_qwen4_35b_zero_centered_conversion_is_admitted():
    receipt = _detect(QWEN4_35B_ZERO_CENTERED)
    assert receipt["source_convention"] == "zero_centered"
    assert receipt["direct_gamma_vote"] == pytest.approx(0.1)


def test_qwen4_35b_direct_gamma_conversion_is_admitted():
    receipt = _detect([m + 1 for m in QWEN4_35B_ZERO_CENTERED])
    assert receipt["source_convention"] == "direct_gamma"
    assert receipt["recentered_tensors"] == 40


@pytest.mark.parametrize("shifted", [10, 20, 30])
def test_mixed_conventions_are_rejected(shifted):
    # Re-center only the first `shifted` anchors: a half-converted checkpoint.
    means = [m + 1 if i < shifted else m for i, m in enumerate(QWEN4_35B_ZERO_CENTERED)]
    with pytest.raises(ValueError, match="ambiguous or mixed"):
        _detect(means)
