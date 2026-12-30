"""Stand-in for the engine module that route tests must not import."""

import sys
import types
from contextvars import ContextVar


def stub_batched_engine(monkeypatch):
    """Let ``_wait_with_disconnect`` run under a stubbed ``rapid_mlx.engine``.

    It reads the admission context from ``rapid_mlx.engine.batched`` when it is
    called. Without this the test passes only if another test loaded the real
    engine earlier in the same process.
    """
    module = types.ModuleType("rapid_mlx.engine.batched")
    module._admission_engine_context = ContextVar("admission_engine", default=None)
    # The shared teardown in conftest.py resets both variables.
    module._admission_token_context = ContextVar("admission_token", default=None)
    monkeypatch.setitem(sys.modules, "rapid_mlx.engine.batched", module)
