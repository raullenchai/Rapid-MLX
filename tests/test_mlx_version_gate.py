# SPDX-License-Identifier: Apache-2.0
"""MLX version gate for the native gated-delta kernel (no Metal needed)."""

from __future__ import annotations

import sys
import types

import pytest
from packaging.version import Version

from rapid_mlx import _mlx_compat


def _fake_mlx(monkeypatch, version):
    core = types.ModuleType("mlx.core")
    if version is not None:
        core.__version__ = version
    pkg = types.ModuleType("mlx")
    pkg.core = core
    monkeypatch.setitem(sys.modules, "mlx", pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", core)


@pytest.fixture(autouse=True)
def _clear_cache():
    _mlx_compat.mlx_version.cache_clear()
    yield
    _mlx_compat.mlx_version.cache_clear()


@pytest.mark.parametrize(
    ("raw", "expected", "supported"),
    [
        ("0.32.5", Version("0.32.5"), True),
        ("0.33.0", Version("0.33.0"), True),
        ("0.32.4", Version("0.32.4"), False),
        ("", None, False),
        ("not-a-version", None, False),
        (None, None, False),
    ],
)
def test_mlx_version_gate(raw, expected, supported, monkeypatch):
    _fake_mlx(monkeypatch, raw)
    assert _mlx_compat.mlx_version() == expected
    assert _mlx_compat.native_gated_delta_version_supported() is supported


def test_mlx_version_missing_mlx(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    assert _mlx_compat.mlx_version() is None
    assert _mlx_compat.native_gated_delta_version_supported() is False
