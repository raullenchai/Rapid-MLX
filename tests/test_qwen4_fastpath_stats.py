# SPDX-License-Identifier: Apache-2.0
"""Dispatch diagnosis does not evaluate or retain tensors."""

import logging
from types import SimpleNamespace

import pytest

from rapid_mlx import qwen4_fastpath_stats as stats


@pytest.mark.parametrize("enabled", [False, True])
def test_forward_stats_opt_in_and_nested_isolation(monkeypatch, caplog, enabled):
    monkeypatch.setenv("RAPID_MLX_QWEN4_FASTPATH_STATS", str(int(enabled)))
    caplog.set_level(logging.INFO, logger=stats.__name__)
    inputs = SimpleNamespace(shape=(1, 2, 2048))

    @stats.trace_forward("draft")
    def draft(self, x):
        stats.record("affine4", True)
        return x

    @stats.trace_forward("target")
    def target(self, x, **kwargs):
        stats.record("router", True)
        stats.record("affine4", False, "target_verify")
        assert draft(self, x) is x
        stats.record("router", True)
        return x

    assert target(None, inputs, record_rollback=True) is inputs
    assert stats._active.get() is None
    if enabled:
        assert len(caplog.records) == 2
        assert "phase=draft batch=1 width=2" in caplog.records[0].message
        target_log = caplog.records[1].message
        assert "phase=verify batch=1 width=2" in target_log
        assert "'router.hit': 2" in target_log
        assert "'affine4.fallback.target_verify': 1" in target_log
        assert "affine4.hit" not in target_log
    else:
        assert not caplog.records


def test_forward_failure_restores_stats_context(monkeypatch, caplog):
    monkeypatch.setenv("RAPID_MLX_QWEN4_FASTPATH_STATS", "1")
    caplog.set_level(logging.INFO, logger=stats.__name__)

    @stats.trace_forward("target")
    def fail(self, x):
        stats.record("eager", False, "training")
        raise ValueError("forward failed")

    with pytest.raises(ValueError, match="forward failed"):
        fail(None, SimpleNamespace(shape=(1, 1)))
    assert stats._active.get() is None
    assert "eager.fallback.training" in caplog.text
