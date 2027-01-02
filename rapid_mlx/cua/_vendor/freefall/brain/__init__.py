"""The planner loop: context in, streamed command lines out, dispatched live."""

from .._lazy import lazy_exports

__all__ = [
    "Brain",
    "BrainConfig",
    "Printer",
    "RunResult",
    "timing_table",
    "SYSTEM_PROMPT",
    "build_context",
    "system_prompt",
]

# Loaded on first use (see _lazy): importing one submodule does not load the loop.
__getattr__, __dir__ = lazy_exports(
    __name__,
    globals(),
    {
        **dict.fromkeys(("Brain", "BrainConfig", "Printer", "RunResult", "timing_table"), ".loop"),
        **dict.fromkeys(("SYSTEM_PROMPT", "build_context", "system_prompt"), ".prompt"),
    },
)
