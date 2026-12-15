# SPDX-License-Identifier: Apache-2.0
"""Direct unit tests for ``_float32_rows`` in the embeddings route.

``tests/test_embeddings_serialization.py`` exercises the same guard through the
HTTP route, but that module is ``requires_mlx`` and is skipped on the no-MLX
Linux leg. These tests call the helper directly and need neither MLX nor a
loaded model, so the non-finite rejection is covered on every platform.
"""

from __future__ import annotations

import numpy as np
import pytest

from rapid_mlx.routes.embeddings import _float32_rows


@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), float("-inf")], ids=["nan", "inf", "-inf"]
)
def test_non_finite_value_raises(bad):
    with pytest.raises(ValueError, match="not JSON compliant"):
        _float32_rows([[0.0, 0.5], [0.25, bad]])


def test_finite_rows_return_float32_array():
    rows = _float32_rows([[0.1, 0.2], [0.3, 0.4]])
    assert rows.dtype == np.float32
    assert rows.shape == (2, 2)
    np.testing.assert_array_equal(
        rows, np.asarray([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    )
