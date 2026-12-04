# SPDX-License-Identifier: Apache-2.0
"""Opt-in host dispatch counts; never evaluate tensors or log request data."""

import logging
from collections import Counter
from contextvars import ContextVar
from functools import wraps

from ._env import env_truthy

logger = logging.getLogger(__name__)
_active = ContextVar("qwen4_fastpaths", default=None)


def record(path, hit, reason="ineligible"):
    counts = _active.get()
    if counts is not None:
        counts[f"{path}.{'hit' if hit else 'fallback.' + reason}"] += 1


def trace_forward(phase):
    """One line per target/draft call, including parked steps and prefill.

    Counts describe constructed dispatches, not completed GPU work. Enable
    RAPID_MLX_QWEN4_FASTPATH_STATS=1 only for diagnosis: logging every forward
    affects throughput. Context isolation also covers nested/failed calls.
    """

    def decorate(fn):
        @wraps(fn)
        def traced(self, inputs, *args, **kwargs):
            if not env_truthy("RAPID_MLX_QWEN4_FASTPATH_STATS"):
                return fn(self, inputs, *args, **kwargs)
            counts = Counter()
            token = _active.set(counts)
            mode = "verify" if kwargs.get("record_rollback") else phase
            try:
                return fn(self, inputs, *args, **kwargs)
            finally:
                _active.reset(token)
                logger.info(
                    "[qwen4_fastpaths] phase=%s batch=%d width=%d counts=%s",
                    mode,
                    inputs.shape[0],
                    inputs.shape[1],
                    dict(sorted(counts.items())),
                )

        return traced

    return decorate
