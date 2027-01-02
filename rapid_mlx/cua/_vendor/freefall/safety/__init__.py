"""Safety: allow/deny rules, decider risk scores, confirmations, kill switch."""

from .._lazy import lazy_exports

__all__ = ["SafetyGate", "Verdict", "KillSwitch", "terminal_confirm"]

# Loaded on first use: importing a submodule (acting, egress) does not build
# the gate's rules, so the brain answers its first connection sooner.
__getattr__, __dir__ = lazy_exports(
    __name__,
    globals(),
    {"SafetyGate": ".gate", "Verdict": ".gate", "terminal_confirm": ".gate", "KillSwitch": ".killswitch"},
)
