# SPDX-License-Identifier: Apache-2.0
"""MTP speculative-config wiring.

Coverage for the four surfaces PR-A ships:

1. ``detect_mtp_eligibility(..., has_external_sidecar=True)`` — Gemma 4
   outer checkpoints become eligible only with an explicit assistant sidecar.
   Native-MTP families are unaffected (a sidecar does not manufacture a
   missing head in those targets).

2. ``rapid_mlx.cli`` argparse — the legacy ``--mtp-sidecar`` flag is not
   exposed; MTP sidecars come from ``--speculative-config`` only.

3. ``SchedulerConfig.mtp_sidecar`` — round-trips as expected; default
   is ``None`` so pre-0.9.13 callers keep the old behaviour.

4. Engine dispatch call site — the batched engine's ``_start_llm``
   routes through ``dispatch_mtp_inject`` with the sidecar path when
   config MTP is set. Verified via a monkeypatched dispatch that
   captures the call args (no real model load).

Deliberately out of scope (deferred to PR-B / PR-C):

* Auto-K controller wiring
* Batched residual+bonus verify
* EOS holdout
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

pytestmark = [
    pytest.mark.requires_mlx,
    pytest.mark.usefixtures("preserve_mlx_generation_streams"),
]

# ---------------------------------------------------------------------------
# 1. detect_mtp_eligibility(has_external_sidecar=...) contract
# ---------------------------------------------------------------------------


def test_detect_sidecar_promotes_gemma4_unified_missing_mtp_layers():
    """Gemma 4 unified becomes eligible only with an explicit sidecar."""
    from rapid_mlx.spec_decode.mtp import (
        MTPEligibility,
        detect_mtp_eligibility,
    )

    config = {"model_type": "gemma4_unified"}  # no mtp_num_hidden_layers
    assert detect_mtp_eligibility(config) is MTPEligibility.NONE
    assert (
        detect_mtp_eligibility(config, has_external_sidecar=True)
        is MTPEligibility.CHAIN
    )


def test_detect_sidecar_promotes_gemma4_unified_zero_mtp_layers():
    """The external assistant, not target metadata, supplies Gemma 4 MTP."""
    from rapid_mlx.spec_decode.mtp import (
        MTPEligibility,
        detect_mtp_eligibility,
    )

    config = {"model_type": "gemma4_unified", "mtp_num_hidden_layers": 0}
    assert detect_mtp_eligibility(config) is MTPEligibility.NONE
    assert (
        detect_mtp_eligibility(config, has_external_sidecar=True)
        is MTPEligibility.CHAIN
    )


def test_detect_sidecar_no_effect_on_qwen3_5_missing_mtp():
    """Sidecar mode does not manufacture a Qwen3.5 MTP head.

    Qwen3.5 / Qwen3.6 MTP is baked into the TARGET checkpoint via
    mlx-lm PR #990's sanitize() path. An operator who passes
    ``--mtp-sidecar`` against a Qwen3.5 config with no MTP head still
    needs to re-convert from HF; sidecar mode MUST NOT flip that to
    CHAIN because the assistant-drafter path in ``gemma4_inject.py``
    doesn't know how to graft onto a Qwen3.5 target.
    """
    from rapid_mlx.spec_decode.mtp import (
        MTPEligibility,
        detect_mtp_eligibility,
    )

    config = {"model_type": "qwen3_5", "mtp_num_hidden_layers": 0}
    assert (
        detect_mtp_eligibility(config, has_external_sidecar=True) is MTPEligibility.NONE
    )
    # Same for Qwen3.5 MoE.
    config_moe = {"model_type": "qwen3_5_moe", "mtp_num_hidden_layers": 0}
    assert (
        detect_mtp_eligibility(config_moe, has_external_sidecar=True)
        is MTPEligibility.NONE
    )


def test_detect_sidecar_promotes_gemma4_multimodal_outer_wrapper():
    """The public multimodal Gemma 4 wrapper delegates to its text target."""
    from rapid_mlx.spec_decode.mtp import (
        MTPEligibility,
        detect_mtp_eligibility,
    )

    config = {"model_type": "gemma4", "mtp_num_hidden_layers": 0}
    assert detect_mtp_eligibility(config) is MTPEligibility.NONE
    assert (
        detect_mtp_eligibility(config, has_external_sidecar=True)
        is MTPEligibility.CHAIN
    )


def test_detect_sidecar_refuses_gemma4_shared_kv_target():
    """Shortened producer-only cache layouts are not yet sidecar-safe."""
    from rapid_mlx.spec_decode.mtp import (
        MTPEligibility,
        detect_mtp_eligibility,
    )

    config = {
        "model_type": "gemma4",
        "text_config": {
            "num_hidden_layers": 35,
            "num_kv_shared_layers": 20,
        },
    }
    assert (
        detect_mtp_eligibility(config, has_external_sidecar=True) is MTPEligibility.NONE
    )


def test_detect_sidecar_leaves_qwen3_5_with_mtp_layers_untouched():
    """Qwen3.5 with mtp_num_hidden_layers >= 1 still returns CHAIN
    regardless of the sidecar flag. Sidecar flag is additive — it
    NEVER downgrades an already-eligible model.
    """
    from rapid_mlx.spec_decode.mtp import (
        MTPEligibility,
        detect_mtp_eligibility,
    )

    config = {"model_type": "qwen3_5", "mtp_num_hidden_layers": 1}
    assert (
        detect_mtp_eligibility(config, has_external_sidecar=False)
        is MTPEligibility.CHAIN
    )
    assert (
        detect_mtp_eligibility(config, has_external_sidecar=True)
        is MTPEligibility.CHAIN
    )


def test_detect_sidecar_default_argument_matches_pre_0913_behaviour():
    """The ``has_external_sidecar`` kwarg defaults to False, preserving
    the pre-0.9.13 rejection contract for every non-CLI caller.

    Regression guard against a future refactor that flips the default to
    True — bench scripts, unit tests, and the CLI eligibility gate all
    rely on the None-argument case being identical to the old ``NONE``
    shape when MTP layers are missing.
    """
    from rapid_mlx.spec_decode.mtp import (
        MTPEligibility,
        detect_mtp_eligibility,
    )

    config = {"model_type": "gemma4_unified", "mtp_num_hidden_layers": 0}
    # No kwarg → old behaviour.
    assert detect_mtp_eligibility(config) is MTPEligibility.NONE
    # Explicit False → same as no kwarg.
    assert (
        detect_mtp_eligibility(config, has_external_sidecar=False)
        is MTPEligibility.NONE
    )


# ---------------------------------------------------------------------------
# 2. CLI argparse for --mtp-sidecar
# ---------------------------------------------------------------------------


def _serve_help_stdout() -> str:
    """Run ``python -m rapid_mlx.cli serve --help`` and return stdout.

    Mirrors ``tests/test_dflash_spec_decode.py::_serve_help_stdout`` —
    same pattern lets us pin the flag without importing the giant CLI
    argparse module in-process (which would drag in torch/mlx-vlm).
    """
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "rapid_mlx.cli", "serve", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_cli_serve_help_hides_legacy_mtp_sidecar_flag():
    """MTP sidecars are configured through ``--speculative-config`` only."""
    text = _serve_help_stdout()
    assert "--mtp-sidecar" not in text
    assert "--mtp-max-k" not in text
    assert "--mtp-disable-auto-k" not in text


# ---------------------------------------------------------------------------
# 3. SchedulerConfig.mtp_sidecar field
# ---------------------------------------------------------------------------


def test_scheduler_config_mtp_sidecar_default_none():
    """Default matches the argparse default so pre-0.9.13 callers who
    construct ``SchedulerConfig()`` positionally / with defaults keep
    the old (Qwen3.5-only) MTP behaviour."""
    from rapid_mlx.scheduler import SchedulerConfig

    cfg = SchedulerConfig()
    assert cfg.mtp_sidecar is None


def test_scheduler_config_mtp_sidecar_round_trip():
    """Value passed at construction time is retained verbatim.

    Accepts str; ``None`` is the "no sidecar" sentinel.
    """
    from rapid_mlx.scheduler import SchedulerConfig

    cfg = SchedulerConfig(
        spec_decode="mtp",
        mtp_sidecar="google/gemma-4-12B-it-assistant",
    )
    assert cfg.spec_decode == "mtp"
    assert cfg.mtp_sidecar == "google/gemma-4-12B-it-assistant"


def test_scheduler_config_mtp_sidecar_local_path_round_trip():
    """Accepts a local safetensors directory path too.

    Resolution (HF repo id vs local dir) is deferred to the family
    injector — ``SchedulerConfig`` stores the string as-is.
    """
    from rapid_mlx.scheduler import SchedulerConfig

    cfg = SchedulerConfig(
        spec_decode="mtp",
        mtp_sidecar="/tmp/gemma-4-12B-it-assistant",
    )
    assert cfg.mtp_sidecar == "/tmp/gemma-4-12B-it-assistant"


def test_scheduler_config_mtp_model_type_default_none():
    """Codex round-E blocker #2 regression guard: the new
    ``mtp_model_type`` field defaults to ``None`` so bench-harness /
    direct-SchedulerConfig callers keep the pre-round-E lenient
    behaviour in ``_start_llm``.
    """
    from rapid_mlx.scheduler import SchedulerConfig

    cfg = SchedulerConfig()
    assert cfg.mtp_model_type is None


def test_scheduler_config_mtp_model_type_round_trip():
    """Value passed at construction time is retained verbatim.

    The CLI resolves ``config.json::model_type`` on the asyncio
    thread and threads it through SchedulerConfig so the engine's
    model-load-executor dispatch step does NOT re-read config.json
    (codex round-E fix for the "silent no-op" regression).
    """
    from rapid_mlx.scheduler import SchedulerConfig

    cfg = SchedulerConfig(
        spec_decode="mtp",
        mtp_model_type="gemma4_unified",
    )
    assert cfg.mtp_model_type == "gemma4_unified"


def test_config_vetted_mtp_support_allowlist_matches_runtime_families():
    """Alias-profile false is only bypassed for config-vetted Qwen MTP."""

    from rapid_mlx.scheduler import _config_vetted_mtp_supports_spec_decode

    assert _config_vetted_mtp_supports_spec_decode("qwen3_5") is True
    assert _config_vetted_mtp_supports_spec_decode("qwen3_5_moe") is True
    assert _config_vetted_mtp_supports_spec_decode("qwen4_exp") is True
    assert _config_vetted_mtp_supports_spec_decode("qwen4_moe") is True
    assert _config_vetted_mtp_supports_spec_decode("gemma4") is True
    assert _config_vetted_mtp_supports_spec_decode("gemma4_unified") is True
    assert _config_vetted_mtp_supports_spec_decode(None) is False


def test_qwen4_native_mtp_defaults_to_one_and_bounds_explicit_chain():
    from rapid_mlx.cli import _resolve_mtp_depth_for_model

    assert _resolve_mtp_depth_for_model("qwen4_exp", 3, explicit=False) == 1
    assert _resolve_mtp_depth_for_model("qwen4_moe", 3, explicit=False) == 1
    assert _resolve_mtp_depth_for_model("qwen4_moe", 1, explicit=True) == 1
    with pytest.raises(ValueError, match=r"num_speculative_tokens=1"):
        _resolve_mtp_depth_for_model("qwen4_moe", 2, explicit=True)
    assert _resolve_mtp_depth_for_model("qwen3_5", 3, explicit=True) == 3
    assert _resolve_mtp_depth_for_model("qwen4_exp", 2, explicit=True) == 2
    with pytest.raises(ValueError, match=r"num_speculative_tokens in \[1, 2\]"):
        _resolve_mtp_depth_for_model("qwen4_exp", 3, explicit=True)


# ---------------------------------------------------------------------------
# 4. Engine dispatch call site — dispatch_mtp_inject sees the sidecar path
# ---------------------------------------------------------------------------


def test_run_dispatch_mtp_inject_forwards_sidecar_path(monkeypatch):
    """``_run_dispatch_mtp_inject`` forwards ``mtp_sidecar`` verbatim
    to ``dispatch_mtp_inject`` after resolving ``model_type`` from HF
    config.

    Uses a monkeypatched dispatch so no real model / weight load runs.
    The captured call args pin the wiring contract:

    * ``model`` is the loaded model object (any duck type).
    * ``model_type`` is the string returned by ``_resolve_hf_model_type``.
    * ``mtp_sidecar`` is passed through as-is.
    """
    from rapid_mlx.engine import batched as _batched

    sentinel_model = object()
    captured: dict = {}

    def _fake_dispatch_mtp_inject(model, model_type, *, mtp_sidecar=None, **kwargs):
        captured["model"] = model
        captured["model_type"] = model_type
        captured["mtp_sidecar"] = mtp_sidecar
        return True

    # ``_run_dispatch_mtp_inject`` imports ``dispatch_mtp_inject`` from
    # ``rapid_mlx.spec_decode.mtp`` (the ``__init__`` re-export). Patch
    # THAT symbol so the internal import inside the function picks up
    # the fake.
    import rapid_mlx.spec_decode.mtp as _mtp

    monkeypatch.setattr(_mtp, "dispatch_mtp_inject", _fake_dispatch_mtp_inject)
    # Force ``_resolve_hf_model_type`` to a deterministic value — we
    # don't want this test to depend on what's cached in the local HF
    # cache (which varies between contributors).
    monkeypatch.setattr(
        _batched,
        "_resolve_hf_model_type",
        lambda name: "qwen3_5",
    )

    result = _batched._run_dispatch_mtp_inject(
        sentinel_model,
        "mlx-community/Qwen3.5-4B-4bit",
        None,
    )
    assert result == _batched._DISPATCH_ATTACHED
    assert captured["model"] is sentinel_model
    assert captured["model_type"] == "qwen3_5"
    assert captured["mtp_sidecar"] is None


def test_run_dispatch_mtp_inject_returns_unresolved_when_model_type_missing(
    monkeypatch,
):
    """Codex round-D blocker #1 regression guard: ``_run_dispatch_mtp_inject``
    returns the ``_DISPATCH_UNRESOLVED`` sentinel (NOT ``_DISPATCH_REJECTED``)
    when ``_resolve_hf_model_type`` fails.

    This is the fine-grained routing distinction: ``_DISPATCH_UNRESOLVED``
    means the executor-thread config lookup couldn't find ``config.json``
    (offline HF cache, race with the CLI's asyncio-thread read, hand-
    rolled local path), which is a SOFT-fail; ``_start_llm`` continues
    on plain autoregressive decode. ``_DISPATCH_REJECTED`` — a distinct
    return — is the HARD-fail path.
    """
    import rapid_mlx.spec_decode.mtp as _mtp
    from rapid_mlx.engine import batched as _batched

    called = {"n": 0}

    def _fake_dispatch_mtp_inject(*args, **kwargs):
        called["n"] += 1
        return True

    monkeypatch.setattr(_mtp, "dispatch_mtp_inject", _fake_dispatch_mtp_inject)
    monkeypatch.setattr(_batched, "_resolve_hf_model_type", lambda name: None)

    result = _batched._run_dispatch_mtp_inject(
        object(),
        "some/unresolvable-repo",
        "google/gemma-4-12B-it-assistant",
    )
    assert result == _batched._DISPATCH_UNRESOLVED
    assert result != _batched._DISPATCH_REJECTED, (
        "codex round-D blocker #1 regression: resolution failure MUST NOT "
        "collapse into _DISPATCH_REJECTED — _start_llm hard-raises on "
        "_DISPATCH_REJECTED and that would break offline environments the "
        "CLI already accepted the flag on."
    )
    assert called["n"] == 0, (
        "dispatch_mtp_inject must NOT be called when model_type is "
        "unresolvable — the caller has no way to pick the family "
        "injector."
    )


def test_run_dispatch_mtp_inject_returns_rejected_when_injector_refuses(monkeypatch):
    """Codex round-D blocker #1 regression guard: when the family
    injector is CALLED and returns ``False``, we surface
    ``_DISPATCH_REJECTED`` — the HARD-fail sentinel that
    ``_start_llm`` translates to ``RuntimeError``.

    This is the operator-facing misconfiguration path (bad sidecar,
    wrong assistant model_type, etc.) that MUST not silently fall
    back to plain decode.
    """
    import rapid_mlx.spec_decode.mtp as _mtp
    from rapid_mlx.engine import batched as _batched

    def _fake_dispatch_mtp_inject(*args, **kwargs):
        return False  # family injector rejected

    monkeypatch.setattr(_mtp, "dispatch_mtp_inject", _fake_dispatch_mtp_inject)
    monkeypatch.setattr(_batched, "_resolve_hf_model_type", lambda name: "qwen3_5")

    result = _batched._run_dispatch_mtp_inject(
        object(),
        "mlx-community/Qwen3.5-4B-4bit",
        None,
    )
    assert result == _batched._DISPATCH_REJECTED, (
        "family-injector rejection MUST surface as _DISPATCH_REJECTED so "
        "_start_llm can raise RuntimeError — silent no-op is unacceptable "
        "for an explicit --spec-decode mtp flag."
    )


def test_run_dispatch_mtp_inject_returns_no_inject_for_unregistered_model_type(
    monkeypatch,
):
    """Codex round-D blocker #1 regression guard: when ``model_type``
    resolves but is not in the dispatch table (plumbing skew between
    the CLI gate and the dispatcher registry), return
    ``_DISPATCH_NO_INJECT`` — a distinct SOFT-fail sentinel that
    ``_start_llm`` treats identically to ``_DISPATCH_UNRESOLVED``.

    Also verifies we do NOT call ``dispatch_mtp_inject`` under this
    path: the module-level helper would just return False (via its
    own "unknown model_type" branch) and we'd lose the distinction
    from a family-injector-refused case.
    """
    import rapid_mlx.spec_decode.mtp as _mtp
    from rapid_mlx.engine import batched as _batched

    called = {"n": 0}

    def _fake_dispatch_mtp_inject(*args, **kwargs):
        called["n"] += 1
        return True

    monkeypatch.setattr(_mtp, "dispatch_mtp_inject", _fake_dispatch_mtp_inject)
    monkeypatch.setattr(
        _batched,
        "_resolve_hf_model_type",
        lambda name: "llama",  # not registered
    )

    result = _batched._run_dispatch_mtp_inject(
        object(),
        "meta-llama/Llama-3.1-8B",
        None,
    )
    assert result == _batched._DISPATCH_NO_INJECT
    assert called["n"] == 0, (
        "dispatch_mtp_inject must NOT be called for an unregistered "
        "model_type — the caller pre-filters via the dispatch table so "
        "we can distinguish this soft-skip from a family-injector "
        "rejection."
    )


def test_run_dispatch_mtp_inject_prefers_cli_provided_model_type(monkeypatch):
    """Codex round-E blocker #2 regression guard: when the caller
    passes ``preferred_model_type``, the dispatch step MUST use it
    verbatim and MUST NOT fall back to reading ``config.json`` on the
    executor thread.

    This is the CLI's escape hatch out of the offline-HF-cache race:
    the CLI has already vetted the model_type on the asyncio thread,
    so re-reading on the executor is both wasteful and racy.
    """
    import rapid_mlx.spec_decode.mtp as _mtp
    from rapid_mlx.engine import batched as _batched

    captured: dict = {}
    resolve_calls = {"n": 0}

    def _fake_dispatch_mtp_inject(model, model_type, *, mtp_sidecar=None, **kwargs):
        captured["model_type"] = model_type
        return True

    def _fake_resolve(*args, **kwargs):
        resolve_calls["n"] += 1
        return "SHOULD_NOT_BE_USED"

    monkeypatch.setattr(_mtp, "dispatch_mtp_inject", _fake_dispatch_mtp_inject)
    monkeypatch.setattr(_batched, "_resolve_hf_model_type", _fake_resolve)

    result = _batched._run_dispatch_mtp_inject(
        object(),
        "mlx-community/Qwen3.5-4B-4bit",
        None,
        preferred_model_type="qwen3_5",
    )
    assert result == _batched._DISPATCH_ATTACHED
    assert captured["model_type"] == "qwen3_5"
    assert resolve_calls["n"] == 0, (
        "codex round-E blocker #2 regression: dispatch step re-read "
        "config.json on the executor even though the CLI already "
        "vetted the model_type. This reintroduces the offline-cache "
        "race the round-E fix eliminated."
    )


def test_run_dispatch_mtp_inject_falls_back_when_no_preferred_model_type(monkeypatch):
    """When ``preferred_model_type`` is None (bench-harness path where
    no CLI vetted the config), the dispatch step falls back to
    reading ``config.json`` on the executor thread. This preserves
    pre-round-E behaviour for direct callers.
    """
    import rapid_mlx.spec_decode.mtp as _mtp
    from rapid_mlx.engine import batched as _batched

    captured: dict = {}

    def _fake_dispatch_mtp_inject(model, model_type, *, mtp_sidecar=None, **kwargs):
        captured["model_type"] = model_type
        return True

    monkeypatch.setattr(_mtp, "dispatch_mtp_inject", _fake_dispatch_mtp_inject)
    monkeypatch.setattr(_batched, "_resolve_hf_model_type", lambda name: "qwen3_5")

    result = _batched._run_dispatch_mtp_inject(
        object(),
        "mlx-community/Qwen3.5-4B-4bit",
        None,
        # explicitly None — should fall back to _resolve_hf_model_type
        preferred_model_type=None,
    )
    assert result == _batched._DISPATCH_ATTACHED
    assert captured["model_type"] == "qwen3_5"


def test_run_dispatch_mtp_inject_propagates_none_sidecar(monkeypatch):
    """``mtp_sidecar=None`` (i.e. Qwen3.5 native MTP path — no external
    sidecar) is forwarded through as-is. The family injector
    (``qwen3_5_inject``) then follows its own default (no random init;
    the baked-in MTP head on the target checkpoint is used).
    """
    import rapid_mlx.spec_decode.mtp as _mtp
    from rapid_mlx.engine import batched as _batched

    captured: dict = {}

    def _fake_dispatch_mtp_inject(model, model_type, *, mtp_sidecar=None, **kwargs):
        captured["mtp_sidecar"] = mtp_sidecar
        return True

    monkeypatch.setattr(_mtp, "dispatch_mtp_inject", _fake_dispatch_mtp_inject)
    monkeypatch.setattr(_batched, "_resolve_hf_model_type", lambda name: "qwen3_5")

    result = _batched._run_dispatch_mtp_inject(
        object(),
        "mlx-community/Qwen3.5-4B-4bit",
        None,
    )
    assert result == _batched._DISPATCH_ATTACHED
    assert captured["mtp_sidecar"] is None


# ---------------------------------------------------------------------------
# 4b. Boot-time contract — codex round-D NIT #4: verify that _start_llm
#     interprets the four dispatch return codes correctly.
# ---------------------------------------------------------------------------


def _drive_start_llm_dispatch_gate(dispatch_result, cli_vetted_model_type=None):
    """Exercise the production ``_decide_mtp_dispatch_action`` helper
    that ``_start_llm`` calls after the executor-side dispatch
    completes.

    Codex round-F NIT: earlier revisions of this test suite
    reimplemented the predicate inline, so the tests could pass
    while the production ``_start_llm`` branch silently drifted.
    Fix: import the real production helper and let the tests
    exercise it directly. Now any predicate change in the boot path
    is automatically covered by every test below.

    Returns ``"continued"`` when the helper says the boot should
    proceed on plain autoregressive decode, and raises
    ``RuntimeError`` with the helper's message on the hard-fail
    path — matching what ``_start_llm`` actually does.
    """
    from rapid_mlx.engine import batched as _batched

    action, err_msg = _batched._decide_mtp_dispatch_action(
        dispatch_result,
        cli_vetted_model_type=cli_vetted_model_type,
    )
    if action == "raise":
        raise RuntimeError(err_msg)
    if action == "attached":
        return "attached"
    return "continued"


def test_decide_mtp_dispatch_action_returns_attached_for_attached_result():
    """Codex round-F NIT regression guard: pin the happy-path return
    of the production predicate helper."""
    from rapid_mlx.engine import batched as _batched

    action, msg = _batched._decide_mtp_dispatch_action(
        _batched._DISPATCH_ATTACHED, cli_vetted_model_type=None
    )
    assert action == "attached"
    assert msg is None


def test_decide_mtp_dispatch_action_carries_cli_vetted_model_type_into_error():
    """The hard-fail message includes the CLI-vetted model_type so
    the operator sees exactly which model_type the CLI accepted vs.
    what the dispatcher failed to attach. Pin this in the helper
    directly so a docstring-only refactor can't drop it.
    """
    from rapid_mlx.engine import batched as _batched

    action, msg = _batched._decide_mtp_dispatch_action(
        _batched._DISPATCH_UNRESOLVED,
        cli_vetted_model_type="gemma4_unified",
    )
    assert action == "raise"
    assert msg is not None and "gemma4_unified" in msg


def test_start_llm_raises_runtime_error_on_dispatch_rejected():
    """Codex round-D NIT #4 regression guard: ``_start_llm`` MUST raise
    a startup ``RuntimeError`` when dispatch returns
    ``_DISPATCH_REJECTED`` — the operator's explicit ``--spec-decode
    mtp`` flag was accepted by the CLI and rejected by the family
    injector; silent no-op boot is not an acceptable outcome. The
    hard-fail fires regardless of whether the CLI vetted the
    model_type (round-E) — an active injector rejection is always a
    hard-fail.
    """
    from rapid_mlx.engine import batched as _batched

    for cli_vetted in (None, "gemma4_unified"):
        try:
            _drive_start_llm_dispatch_gate(
                _batched._DISPATCH_REJECTED, cli_vetted_model_type=cli_vetted
            )
        except RuntimeError as e:
            assert "rejected" in str(e).lower()
            continue
        raise AssertionError(
            "codex round-D NIT #4 regression: _start_llm did NOT raise "
            "RuntimeError on _DISPATCH_REJECTED "
            f"(cli_vetted_model_type={cli_vetted!r}) — operator would "
            "boot with MTP silently disabled."
        )


def test_start_llm_continues_on_dispatch_unresolved_when_not_cli_vetted():
    """Codex round-D BLOCKING #1 regression guard (bench-harness path).

    When ``SchedulerConfig.mtp_model_type`` is None — the bench /
    direct-SchedulerConfig caller shape — ``_DISPATCH_UNRESOLVED``
    (executor-thread config lookup missed) MUST fall through to plain
    autoregressive decode. Bench scripts already know the target is
    Qwen3.5 / Gemma 4; they don't want a boot abort on a transient
    HF cache race.

    This preserves the round-D fix for callers that don't set
    ``mtp_model_type``.
    """
    from rapid_mlx.engine import batched as _batched

    result = _drive_start_llm_dispatch_gate(
        _batched._DISPATCH_UNRESOLVED, cli_vetted_model_type=None
    )
    assert result == "continued", (
        "codex round-D BLOCKING #1 regression: _DISPATCH_UNRESOLVED "
        "must NOT abort boot for a caller without mtp_model_type "
        "(bench harness shape)."
    )


def test_start_llm_raises_on_dispatch_unresolved_when_cli_vetted():
    """Codex round-E BLOCKING #2 regression guard.

    When the CLI has populated ``mtp_model_type`` (production
    ``rapid-mlx serve --spec-decode mtp`` path), an executor-thread
    ``_DISPATCH_UNRESOLVED`` return can only be a plumbing bug (the
    executor doesn't even use the fallback config lookup because the
    CLI-vetted value takes precedence). Hard-fail so the operator
    doesn't boot with MTP silently disabled.

    This is the specific behaviour codex round-E BLOCKING #2
    demanded: "unresolved / no-inject cases for explicit MTP" must
    NOT silently continue.
    """
    from rapid_mlx.engine import batched as _batched

    try:
        _drive_start_llm_dispatch_gate(
            _batched._DISPATCH_UNRESOLVED, cli_vetted_model_type="gemma4_unified"
        )
    except RuntimeError as e:
        assert "cli vetted" in str(e).lower() or "vetted model_type" in str(e).lower()
        return
    raise AssertionError(
        "codex round-E BLOCKING #2 regression: _start_llm did NOT raise "
        "RuntimeError on _DISPATCH_UNRESOLVED even though the CLI "
        "vetted model_type. Operator's explicit --spec-decode mtp "
        "would silently boot without MTP."
    )


def test_start_llm_continues_on_dispatch_no_inject_when_not_cli_vetted():
    """Codex round-D + round-E companion: ``_DISPATCH_NO_INJECT``
    without a CLI-vetted model_type is a bench-harness "unknown
    lineage" path. Continue on plain decode; the scheduler's install
    gate also skips.
    """
    from rapid_mlx.engine import batched as _batched

    result = _drive_start_llm_dispatch_gate(
        _batched._DISPATCH_NO_INJECT, cli_vetted_model_type=None
    )
    assert result == "continued"


def test_start_llm_raises_on_dispatch_no_inject_when_cli_vetted():
    """Codex round-E BLOCKING #2 companion: when the CLI vetted
    the model_type, ``_DISPATCH_NO_INJECT`` means the eligibility
    gate and the dispatch table are out of sync — a code bug, not
    an environment issue. Hard-fail so the operator doesn't boot
    with MTP silently disabled.
    """
    from rapid_mlx.engine import batched as _batched

    try:
        _drive_start_llm_dispatch_gate(
            _batched._DISPATCH_NO_INJECT, cli_vetted_model_type="qwen3_5"
        )
    except RuntimeError as e:
        assert "cli vetted" in str(e).lower() or "vetted model_type" in str(e).lower()
        return
    raise AssertionError(
        "codex round-E BLOCKING #2 regression: _start_llm did NOT raise "
        "RuntimeError on _DISPATCH_NO_INJECT even though the CLI "
        "vetted model_type. This is a plumbing skew that operator-"
        "explicit --spec-decode mtp should NOT silently absorb."
    )


class _SyncExecutor:
    """Executor stub that runs submitted callables inline.

    Mirrors just enough of ``concurrent.futures.Executor`` for
    :func:`_apply_mtp_dispatch` to work: ``submit(fn, *args, **kw)``
    returns a completed ``Future`` whose ``.result(timeout=...)``
    yields the return value. Used to exercise the production
    dispatch helper without spinning up a real thread pool.
    """

    def submit(self, fn, /, *args, **kwargs):
        import concurrent.futures as _cf

        f: _cf.Future = _cf.Future()
        try:
            f.set_result(fn(*args, **kwargs))
        except BaseException as e:  # noqa: BLE001
            f.set_exception(e)
        return f


class _TimeoutExecutor:
    """Executor stub whose ``submit(...).result(timeout=T)`` always
    raises ``concurrent.futures.TimeoutError``.

    Used to drive the codex round-G BLOCKING #3 timeout branch in
    :func:`_apply_mtp_dispatch` without a real ``time.sleep``.
    """

    def submit(self, fn, /, *args, **kwargs):
        import concurrent.futures as _cf

        class _NeverFuture:
            @staticmethod
            def result(timeout=None):
                raise _cf.TimeoutError("simulated dispatch hang")

            @staticmethod
            def cancel():
                return True

        return _NeverFuture()


def test_apply_mtp_dispatch_returns_attached_on_happy_path(monkeypatch):
    """Codex round-G NIT #4 regression guard: exercise the production
    :func:`_apply_mtp_dispatch` helper — the exact entry point
    ``_start_llm`` calls — with a fake dispatch that returns
    ``_DISPATCH_ATTACHED``.

    Replaces the earlier ``inspect.getsource()`` string check which
    could pass while runtime behavior drifted.
    """
    from rapid_mlx.engine import batched as _batched
    from rapid_mlx.scheduler import SchedulerConfig

    monkeypatch.setattr(
        _batched,
        "_run_dispatch_mtp_inject",
        lambda *a, **kw: _batched._DISPATCH_ATTACHED,
    )
    sc = SchedulerConfig(spec_decode="mtp", mtp_model_type="gemma4_unified")
    result = _batched._apply_mtp_dispatch(
        model=object(),
        model_name="mlx-community/gemma-4-12B-it-4bit",
        scheduler_config=sc,
        executor=_SyncExecutor(),
    )
    assert result == _batched._DISPATCH_ATTACHED


@pytest.mark.parametrize("model_type", ["qwen4_exp", "qwen4_moe"])
def test_apply_mtp_dispatch_uses_loaded_snapshot_for_qwen4_native_head(
    monkeypatch, model_type
):
    """Flash-Next reads mtp.* from the exact snapshot selected by load."""
    from rapid_mlx.engine import batched as _batched
    from rapid_mlx.scheduler import SchedulerConfig

    captured = {}

    def fake_dispatch(model, model_name, mtp_sidecar, **kwargs):
        captured["model"] = model
        captured["model_name"] = model_name
        captured["mtp_sidecar"] = mtp_sidecar
        captured.update(kwargs)
        return _batched._DISPATCH_ATTACHED

    monkeypatch.setattr(_batched, "_run_dispatch_mtp_inject", fake_dispatch)
    model = object()
    sc = SchedulerConfig(spec_decode="mtp", mtp_model_type=model_type)
    result = _batched._apply_mtp_dispatch(
        model=model,
        model_name="qwen3.8-flash-next-4bit",
        scheduler_config=sc,
        executor=_SyncExecutor(),
        checkpoint_source="/cache/snapshots/immutable-revision",
    )

    assert result == _batched._DISPATCH_ATTACHED
    assert captured == {
        "model": model,
        "model_name": "qwen3.8-flash-next-4bit",
        "mtp_sidecar": "/cache/snapshots/immutable-revision",
        "preferred_model_type": model_type,
    }
    assert sc.mtp_sidecar is None


def test_apply_mtp_dispatch_raises_on_rejected(monkeypatch):
    """Codex round-G NIT #4: end-to-end runtime coverage of the
    hard-fail branch — not a source-string check.

    Behavior: when dispatch returns ``_DISPATCH_REJECTED``,
    :func:`_apply_mtp_dispatch` raises ``RuntimeError`` regardless of
    whether the CLI vetted the model_type.
    """
    from rapid_mlx.engine import batched as _batched
    from rapid_mlx.scheduler import SchedulerConfig

    monkeypatch.setattr(
        _batched,
        "_run_dispatch_mtp_inject",
        lambda *a, **kw: _batched._DISPATCH_REJECTED,
    )
    sc = SchedulerConfig(
        spec_decode="mtp",
        mtp_sidecar="/nonexistent/sidecar",
    )
    try:
        _batched._apply_mtp_dispatch(
            model=object(),
            model_name="mlx-community/gemma-4-12B-it-4bit",
            scheduler_config=sc,
            executor=_SyncExecutor(),
        )
    except RuntimeError as e:
        assert "rejected" in str(e).lower()
        return
    raise AssertionError(
        "codex round-G NIT #4 regression: _apply_mtp_dispatch did NOT "
        "raise RuntimeError on _DISPATCH_REJECTED — the production "
        "hard-fail branch is not being exercised."
    )


def test_apply_mtp_dispatch_raises_when_cli_vetted_and_unresolved(monkeypatch):
    """Codex round-G NIT #4 + round-E cross-check: when the CLI
    vetted the model_type but the executor-side dispatch returns
    ``_DISPATCH_UNRESOLVED``, ``_apply_mtp_dispatch`` must raise —
    this is the exact "silent no-op" regression codex round-E
    demanded be closed.
    """
    from rapid_mlx.engine import batched as _batched
    from rapid_mlx.scheduler import SchedulerConfig

    monkeypatch.setattr(
        _batched,
        "_run_dispatch_mtp_inject",
        lambda *a, **kw: _batched._DISPATCH_UNRESOLVED,
    )
    sc = SchedulerConfig(spec_decode="mtp", mtp_model_type="gemma4_unified")
    try:
        _batched._apply_mtp_dispatch(
            model=object(),
            model_name="mlx-community/gemma-4-12B-it-4bit",
            scheduler_config=sc,
            executor=_SyncExecutor(),
        )
    except RuntimeError as e:
        assert "gemma4_unified" in str(e)
        return
    raise AssertionError(
        "codex round-G NIT #4 regression: _apply_mtp_dispatch did NOT "
        "raise RuntimeError on CLI-vetted _DISPATCH_UNRESOLVED — "
        "operator would boot with MTP silently disabled."
    )


def test_apply_mtp_dispatch_soft_skips_when_not_cli_vetted(monkeypatch):
    """Codex round-G NIT #4 + round-D cross-check: bench-harness path
    (no ``mtp_model_type`` on SchedulerConfig) preserves the round-D
    lenient behaviour — ``_DISPATCH_UNRESOLVED`` continues on plain
    decode instead of aborting boot.
    """
    from rapid_mlx.engine import batched as _batched
    from rapid_mlx.scheduler import SchedulerConfig

    monkeypatch.setattr(
        _batched,
        "_run_dispatch_mtp_inject",
        lambda *a, **kw: _batched._DISPATCH_UNRESOLVED,
    )
    sc = SchedulerConfig(spec_decode="mtp")  # no mtp_model_type — bench shape
    result = _batched._apply_mtp_dispatch(
        model=object(),
        model_name="mlx-community/gemma-4-12B-it-4bit",
        scheduler_config=sc,
        executor=_SyncExecutor(),
    )
    assert result == _batched._DISPATCH_UNRESOLVED


def test_apply_mtp_dispatch_raises_runtime_error_on_timeout(monkeypatch):
    """Codex round-G BLOCKING #3 regression guard.

    A stuck sidecar download / HF hang would previously block server
    startup indefinitely (no timeout on ``future.result()``). Fix:
    ``_apply_mtp_dispatch`` wraps the executor call with a bounded
    timeout and converts a ``TimeoutError`` into a ``RuntimeError``
    with an operator-facing message.

    Codex round-I BLOCKING #1 requires the process-exit hook to fire
    on timeout so any orphan mutation on the mlx-step worker dies
    with the interpreter. Monkeypatch the hook so the test does NOT
    call ``os._exit(1)`` (which would kill the pytest process); the
    hook returning normally lets the ``RuntimeError`` fallback fire,
    which is what this test asserts on.
    """
    from rapid_mlx.engine import batched as _batched
    from rapid_mlx.scheduler import SchedulerConfig

    monkeypatch.setenv("RAPID_MLX_MTP_DISPATCH_TIMEOUT_SEC", "1.0")
    # Codex round-L BLOCKING #1: no more process-exit hook to patch —
    # the timeout branch now raises ``RuntimeError`` directly. The
    # ``_log_mtp_dispatch_timeout`` call is a plain log statement
    # that has no side effects on the pytest process.
    sc = SchedulerConfig(spec_decode="mtp", mtp_model_type="gemma4_unified")
    try:
        _batched._apply_mtp_dispatch(
            model=object(),
            model_name="mlx-community/gemma-4-12B-it-4bit",
            scheduler_config=sc,
            executor=_TimeoutExecutor(),
        )
    except RuntimeError as e:
        assert "timed out" in str(e).lower()
        assert "1s" in str(e).replace(" ", "") or "1.0" in str(e) or "1s" in str(e)
        return
    raise AssertionError(
        "codex round-G BLOCKING #3 regression: _apply_mtp_dispatch did "
        "NOT convert a TimeoutError into a startup RuntimeError. A "
        "stuck HF/DNS load would hang `rapid-mlx serve` indefinitely."
    )


def test_apply_mtp_dispatch_timeout_logs_critical_and_does_not_call_os_exit(
    monkeypatch,
):
    """Codex round-L BLOCKING #1 regression guard.

    The prior implementation shipped a ``_process_exit_on_mtp_
    dispatch_timeout`` hook that called ``os._exit(1)`` to hammer
    orphan-mutation risk. Codex round-L rejected that as hostile
    to embedded callers / pytest sessions / process supervisors.
    The fix is: the timeout branch emits an operator-facing
    CRITICAL log line and raises ``RuntimeError``; NO
    ``os._exit`` call happens anywhere in the timeout path.

    Verify by:
      1. Patching ``os._exit`` to record any calls — must stay
         empty.
      2. Asserting the CRITICAL log line is emitted with the
         effective timeout value so operator-facing observability
         is preserved.
      3. Asserting the ``RuntimeError`` propagates as the sole
         failure signal.
    """
    from rapid_mlx.engine import batched as _batched
    from rapid_mlx.scheduler import SchedulerConfig

    monkeypatch.setenv("RAPID_MLX_MTP_DISPATCH_TIMEOUT_SEC", "1.0")

    exit_codes: list[int] = []

    def _fake_os_exit(code: int) -> None:
        exit_codes.append(code)

    monkeypatch.setattr("os._exit", _fake_os_exit)

    log_calls: list[float] = []
    original_log = _batched._log_mtp_dispatch_timeout

    def _tracking_log(timeout_sec: float) -> None:
        log_calls.append(timeout_sec)
        original_log(timeout_sec)

    monkeypatch.setattr(_batched, "_log_mtp_dispatch_timeout", _tracking_log)

    sc = SchedulerConfig(spec_decode="mtp", mtp_model_type="gemma4_unified")
    raised = None
    try:
        _batched._apply_mtp_dispatch(
            model=object(),
            model_name="mlx-community/gemma-4-12B-it-4bit",
            scheduler_config=sc,
            executor=_TimeoutExecutor(),
        )
    except RuntimeError as e:
        raised = e

    assert raised is not None, (
        "codex round-L BLOCKING #1 regression: _apply_mtp_dispatch did "
        "NOT raise RuntimeError on dispatch timeout — the timeout branch "
        "must convert TimeoutError into a startup RuntimeError so the "
        "CLI (or embedded caller) can surface the failure cleanly."
    )
    assert "timed out" in str(raised).lower()

    assert exit_codes == [], (
        "codex round-L BLOCKING #1 regression: _apply_mtp_dispatch called "
        f"os._exit({exit_codes!r}) on dispatch timeout. Library code MUST "
        "NOT terminate the interpreter — a plain RuntimeError is the "
        "contract."
    )

    assert log_calls == [1.0], (
        "codex round-L BLOCKING #1 regression: the operator-facing "
        "CRITICAL log line was not emitted with the effective timeout. "
        f"log_calls={log_calls!r}."
    )


def test_log_mtp_dispatch_timeout_does_not_call_os_exit(monkeypatch):
    """Codex round-L BLOCKING #1: the log helper is a pure log
    statement — it MUST NOT call ``os._exit`` (regression guard against
    the prior ``_process_exit_on_mtp_dispatch_timeout`` behavior).
    """
    from rapid_mlx.engine import batched as _batched

    exit_codes: list[int] = []

    def _fake_os_exit(code: int) -> None:
        exit_codes.append(code)

    monkeypatch.setattr("os._exit", _fake_os_exit)
    _batched._log_mtp_dispatch_timeout(600.0)
    assert exit_codes == [], (
        "codex round-L BLOCKING #1 regression: _log_mtp_dispatch_timeout "
        f"called os._exit({exit_codes!r}). The helper is a pure log "
        "statement — process termination is not its job."
    )


def test_apply_mtp_dispatch_timeout_does_not_shut_down_shared_executor(monkeypatch):
    """Codex round-J BLOCKING #1 regression guard.

    A prior revision called ``executor.shutdown(wait=False,
    cancel_futures=True)`` in the timeout branch. In embedded
    callers / tests where the RuntimeError is caught, the shutdown
    permanently breaks the shared ``_model_load_executor`` —
    subsequent engine work would fail with ``RuntimeError: cannot
    schedule new futures after shutdown``.

    Codex round-L BLOCKING #1 refactor: the timeout branch no
    longer terminates the process; it emits a CRITICAL log and
    raises ``RuntimeError``. The shared executor MUST stay
    untouched so embedded callers can recover / retry / abort
    their own way. Verify by tracking ``executor.shutdown`` calls
    and asserting the shared executor is left alone.
    """
    from rapid_mlx.engine import batched as _batched
    from rapid_mlx.scheduler import SchedulerConfig

    monkeypatch.setenv("RAPID_MLX_MTP_DISPATCH_TIMEOUT_SEC", "1.0")

    shutdown_calls: list[dict] = []

    class _TrackingTimeoutExecutor(_TimeoutExecutor):
        def shutdown(self, *, wait: bool = True, cancel_futures: bool = False):
            shutdown_calls.append({"wait": wait, "cancel_futures": cancel_futures})

    sc = SchedulerConfig(spec_decode="mtp", mtp_model_type="gemma4_unified")
    try:
        _batched._apply_mtp_dispatch(
            model=object(),
            model_name="mlx-community/gemma-4-12B-it-4bit",
            scheduler_config=sc,
            executor=_TrackingTimeoutExecutor(),
        )
    except RuntimeError:
        pass
    assert not shutdown_calls, (
        "codex round-J BLOCKING #1 regression: _apply_mtp_dispatch "
        "called executor.shutdown() on timeout. The shared "
        "_model_load_executor MUST stay usable in embedded callers / "
        f"tests where the process-exit hook returns (got "
        f"{shutdown_calls!r})."
    )


def test_get_mtp_dispatch_timeout_sec_default(monkeypatch):
    """The dispatch timeout defaults to 600s when the env var is
    unset — long enough for slow 4-16GB assistant downloads on a
    typical residential connection.

    Codex round-H NIT: use ``monkeypatch.delenv`` instead of a
    bare ``del os.environ[...]`` so the env-var cleanup is scoped
    to this test and automatically rolled back on exit — a stray
    ``del`` would leak the un-set state to the next test in the
    session.
    """
    from rapid_mlx.engine import batched as _batched

    monkeypatch.delenv("RAPID_MLX_MTP_DISPATCH_TIMEOUT_SEC", raising=False)
    assert _batched._get_mtp_dispatch_timeout_sec() == 600.0


def test_get_mtp_dispatch_timeout_sec_zero_disables(monkeypatch):
    """An explicit ``0`` in the env var disables the timeout — for
    corp networks where the bounded-wait would false-positive.
    """
    from rapid_mlx.engine import batched as _batched

    monkeypatch.setenv("RAPID_MLX_MTP_DISPATCH_TIMEOUT_SEC", "0")
    assert _batched._get_mtp_dispatch_timeout_sec() is None


def test_get_mtp_dispatch_timeout_sec_malformed_falls_back_to_default(monkeypatch):
    """Bad env var values fall back to the default with a warning
    instead of crashing engine boot.
    """
    from rapid_mlx.engine import batched as _batched

    monkeypatch.setenv("RAPID_MLX_MTP_DISPATCH_TIMEOUT_SEC", "not-a-number")
    assert _batched._get_mtp_dispatch_timeout_sec() == 600.0


def test_start_llm_calls_apply_mtp_dispatch():
    """Codex round-G NIT #4 + round-L NIT: verify that
    ``BatchedEngine._start_llm`` invokes the extracted
    :func:`_apply_mtp_dispatch` helper at runtime.

    Round-G shipped an ``inspect.getsource()`` grep-style check
    here; codex round-L correctly flagged that as a source-string
    assertion that would happily pass for a comment or a dead
    reference (e.g. a docstring-only mention of the helper name).
    Fix: monkey-patch ``_apply_mtp_dispatch`` to a recorder that
    also raises a sentinel to bail out of the rest of ``_start_llm``,
    then actually invoke ``_start_llm`` and assert the recorder
    fired with the expected arguments.

    The MLX-heavy path (Metal warmup, AsyncEngineCore start, etc.)
    lives past the dispatch call so the sentinel-raise pattern
    scopes the test to just the wiring under review.
    """
    import asyncio
    from types import SimpleNamespace

    from rapid_mlx.engine import batched as _batched
    from rapid_mlx.scheduler import SchedulerConfig
    from rapid_mlx.utils import tokenizer as _tokenizer_mod

    # 1. Build a BatchedEngine WITHOUT running its __init__ (which
    #    would probe MLLM registries / do I/O). Setting only the
    #    fields ``_start_llm`` reads keeps the test hermetic.
    engine = object.__new__(_batched.BatchedEngine)
    engine._model_name = "mlx-community/gemma-4-12B-it-4bit"
    engine._trust_remote_code = False
    engine._scheduler_config = SchedulerConfig(
        spec_decode="mtp",
        mtp_model_type="gemma4_unified",
    )
    engine._gpu_memory_utilization = 0.90
    engine._is_mllm = False
    engine._model = None
    engine._tokenizer = None
    engine._engine = None
    engine._loaded = False
    engine._engine_started = False
    engine._model_load_executor = None

    # 2. Stub the model loader so we don't touch HF / MLX weights.
    def _fake_load(model_name, tokenizer_config=None, *, return_source=False):
        # Return a duck-typed model + tokenizer; the real code just
        # stashes them on ``self`` and hands the model to the
        # dispatch helper.
        fake_model = object()
        fake_tokenizer = SimpleNamespace(eos_token_id=0)
        result = (fake_model, fake_tokenizer)
        return (*result, "/fake/immutable-snapshot") if return_source else result

    from rapid_mlx import dense_decode_fusion

    dense_calls = []

    monkeypatch = _MonkeypatchScope()
    try:
        monkeypatch.setattr(_tokenizer_mod, "load_model_with_fallback", _fake_load)
        monkeypatch.setattr(
            dense_decode_fusion,
            "install_dense_decode_fusion",
            lambda model, **kw: dense_calls.append((model, kw)),
        )

        # 3. Monkey-patch _apply_mtp_dispatch on the batched module.
        #    Record args, then raise a sentinel to short-circuit the
        #    rest of _start_llm (Metal limits, AsyncEngineCore, etc.).
        dispatch_calls: list[dict] = []

        class _ScopedTestSentinelError(RuntimeError):
            """Sentinel — signals the test's monkey-patched dispatch
            helper fired. Distinct type so an unrelated RuntimeError
            elsewhere in _start_llm does NOT satisfy the assertion.
            """

        def _recording_apply_mtp_dispatch(
            *, model, model_name, scheduler_config, executor, checkpoint_source=None
        ) -> str:
            dispatch_calls.append(
                {
                    "model": model,
                    "model_name": model_name,
                    "scheduler_config": scheduler_config,
                    "executor": executor,
                    "checkpoint_source": checkpoint_source,
                }
            )
            raise _ScopedTestSentinelError("apply_mtp_dispatch invoked")

        monkeypatch.setattr(
            _batched, "_apply_mtp_dispatch", _recording_apply_mtp_dispatch
        )

        # 4. Drive _start_llm. The sentinel unwinds after the dispatch
        #    fires, avoiding the Metal / AsyncEngineCore setup.
        try:
            asyncio.run(engine._start_llm())
        except _ScopedTestSentinelError as exc:
            from rapid_mlx.telemetry.model_events import serve_failure_subtype

            assert serve_failure_subtype(exc) == "draft_attach"

    finally:
        if engine._model_load_executor is not None:
            engine._model_load_executor.shutdown(wait=True)
        monkeypatch.undo()

    # 5. The recorder MUST have fired exactly once with the fields
    #    the round-G contract pins:
    #      * ``model`` is the object returned by ``load_model_with_fallback``.
    #      * ``model_name`` matches the engine's model_name.
    #      * ``scheduler_config`` is the engine's config (same object).
    #      * ``executor`` is the engine's ``_model_load_executor``.
    assert dense_calls == [(engine._model, {"spec_decode": "mtp"})]
    assert len(dispatch_calls) == 1, (
        "codex round-L NIT: _start_llm did NOT invoke "
        "_apply_mtp_dispatch. The wiring is broken and the behavioral "
        f"tests above are covering dead code (got dispatch_calls={dispatch_calls!r})."
    )
    call = dispatch_calls[0]
    assert call["model_name"] == engine._model_name
    assert call["scheduler_config"] is engine._scheduler_config
    assert call["checkpoint_source"] == "/fake/immutable-snapshot"
    assert call["executor"] is engine._model_load_executor, (
        "codex round-L NIT: dispatch was called with the wrong "
        "executor — must be the same mlx-step worker that loaded "
        "the model (see #170 / round-J BLOCKING #1)."
    )


class _MonkeypatchScope:
    """Micro monkeypatch helper for the standalone round-L NIT test.

    ``pytest.monkeypatch`` is only available as a fixture; this test
    is written procedural-style (no fixture) so it can be reasoned
    about linearly. This tiny helper wraps ``setattr`` + ``undo()``
    to give the same scope guarantee.
    """

    def __init__(self):
        self._undo_stack: list[tuple] = []

    def setattr(self, target, name, value):
        original = getattr(target, name)
        self._undo_stack.append((target, name, original))
        setattr(target, name, value)

    def undo(self):
        while self._undo_stack:
            target, name, original = self._undo_stack.pop()
            setattr(target, name, original)


# ---------------------------------------------------------------------------
# 5. _install_mtp_vendored gate closures (codex round-A findings)
# ---------------------------------------------------------------------------


class _StubBatchGen:
    """Minimum shape of ``BatchGenerator._generation_batch`` needed to
    exercise ``_install_mtp_vendored``'s gate matrix without loading a
    real Qwen3.5 / Gemma 4 checkpoint.

    Codex round-B blocker #3: earlier revision's ``_step`` was a no-op
    stub. That papered over any bug where the wrapper leaked state
    through to the fallthrough — the test wouldn't have caught a
    double-append or missed-sample because the stub didn't model
    mlx-lm's real ``GenerationBatch._step`` bookkeeping.

    This shape now mirrors the pieces of mlx-lm's real ``_step`` the
    wrapper interacts with (see
    ``mlx_lm.generate.GenerationBatch._step`` — cached at
    verification time):

    * Reads ``_next_tokens`` (previously-primed token per uid) and
      appends each element to ``tokens[e]``.
    * Advances ``_next_tokens`` by one — the stub picks the sampled
      value from ``_orig_next_sample`` so tests can inspect what the
      fallthrough emitted.
    * Returns the tokens list + logprobs list, matching the real
      shape ``(List[int], List[mx.array])``.

    The forward pass / model / sampler / cache pieces are elided —
    that's not what these tests validate.
    """

    def __init__(self):
        import mlx.core as mx

        self.uids: list[int] = []
        self.tokens: list[list[int]] = [[]]
        self.logits_processors: list = []
        self.prompt_cache: list = []
        self.max_tokens: list[int] = [4096]
        self._next_tokens = None
        self._next_logprobs: list = []
        self.orig_step_calls = 0
        # What ``_step`` will stash into ``_next_tokens`` after each
        # call — the "next sampled token." Tests can override.
        self._orig_next_sample = mx.array([999], dtype=mx.uint32)
        self._orig_next_logprob = mx.array([0.0])
        self.next_responses: list = []

    def _step(self):
        """Model-side ``mlx_lm.generate.GenerationBatch._step`` mimic.

        Follows the real shape closely enough that any wrapper bug
        involving ``_next_tokens`` reuse or ``tokens`` double-book
        would surface in the observable state.
        """
        import mlx.core as mx

        self.orig_step_calls += 1
        # Real _step reads _next_tokens as the current input, appends
        # each element to tokens[e], samples the next token, and
        # returns the current inputs.
        current = self._next_tokens
        if current is None:
            return [], []
        current_list = [int(current[i].item()) for i in range(current.shape[0])]
        for e, ct in enumerate(current_list):
            self.tokens[e].append(ct)
        # Advance _next_tokens for the next call (matches real
        # _step semantics — asynchronously computed next sample).
        self._next_tokens = self._orig_next_sample
        self._next_logprobs = [self._orig_next_logprob]
        _ = mx.eval  # noqa: F841 — imported to keep parity with real path
        return current_list, self._next_logprobs

    def next(self):
        """Minimal completion boundary used by lifecycle-hook tests."""
        return list(self.next_responses)


class _StubModel:
    """Duck-type ``model`` with the three attributes
    ``_install_mtp_vendored``'s outer gate checks."""

    mtp_forward = object()
    make_mtp_cache = object()
    mtp = object()


def test_install_mtp_vendored_uses_inner_language_model_surface(monkeypatch):
    """Qwen3.5 loads as an outer wrapper whose MTP surfaces live on
    ``model.language_model`` after sidecar injection.

    The server installer must pass that inner object into
    ``mtp_generate_step``. Otherwise the server starts with a successful
    injection banner but disables MTP as a no-op during warmup.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    seen: dict[str, object] = {}

    class _FakeGen:
        def __iter__(self):
            return self

        def __next__(self):
            return (1234, mx.array([0.0]), False)

        def close(self):
            pass

    inner = _StubModel()
    inner.mtp_max_speculative_tokens = 1
    outer = SimpleNamespace(language_model=inner)

    def _recording_mtp_generate_step(*args, **kwargs):
        seen["model"] = kwargs["model"]
        seen["max_k"] = kwargs["max_k"]
        return _FakeGen()

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", _recording_mtp_generate_step)

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [42]
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    request_stub = SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))

    ok = _install_mtp_vendored(
        batch_gen,
        model=outer,
        requests={"req-42": request_stub},
        uid_to_request_id={42: "req-42"},
        max_k=3,
    )
    assert ok is True

    gb._step()
    assert seen["model"] is inner
    assert seen["max_k"] == 1


def _make_batch_gen_with_gb():
    """Return a ``batch_gen`` shell exposing ``_generation_batch`` so
    the install path binds cleanly."""
    from types import SimpleNamespace

    gb = _StubBatchGen()
    return SimpleNamespace(_generation_batch=gb), gb


def test_install_mtp_vendored_gate_fails_closed_on_missing_request_metadata(
    monkeypatch,
):
    """Codex round-A blocker #1 regression guard.

    Prior revision returned ``True`` from ``_is_greedy_for_uid`` when
    ``requests`` / ``uid_to_request_id`` were unresolvable — that
    silently applied greedy sampling to any request whose bookkeeping
    had just been evicted. The fix flips the default to ``False`` so
    the caller falls through to ``_orig_step()`` (which reads the real
    sampler).

    We can't easily exercise the closure directly (it's local to
    ``_install_mtp_vendored``). But we CAN observe the outer contract:
    when ``requests=None`` and there's a single-uid batch, the patched
    ``_step`` MUST fall through to ``_orig_step()`` — not enter the
    MTP construction path — because the gate now returns False.
    """
    from rapid_mlx.scheduler import _install_mtp_vendored

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [42]  # single uid — passes the B==1 gate

    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests=None,
        uid_to_request_id=None,
    )
    assert ok is True

    # Fire the patched _step. With requests=None, _is_greedy_for_uid
    # must return False → fallthrough to _orig_step. Pre-fix the gate
    # returned True and we would have entered the mtp_generate_step
    # construction path.
    gb._step()
    stats = batch_gen._mtp_vendored_stats
    assert stats["fallthrough_steps"] >= 1
    assert stats["ft_non_greedy"] >= 1, (
        "codex round-A blocker #1 regression: gate did not fall closed "
        "when request bookkeeping is unresolvable"
    )
    assert gb.orig_step_calls == 1


@pytest.mark.parametrize(
    "request_stub",
    [
        SimpleNamespace(),
        SimpleNamespace(sampling_params=SimpleNamespace(temperature=None)),
        SimpleNamespace(
            sampling_params=SimpleNamespace(
                temperature=0.7,
                top_p=None,
                top_k=0,
                min_p=0.0,
            )
        ),
        SimpleNamespace(
            sampling_params=SimpleNamespace(
                temperature=0.7,
                top_p=float("nan"),
                top_k=0,
                min_p=0.0,
            )
        ),
    ],
    ids=[
        "missing-sampling-params",
        "unresolved-temperature",
        "invalid-sampling-value",
        "non-finite-sampling-value",
    ],
)
def test_install_mtp_vendored_sampling_metadata_shapes_fail_closed(request_stub):
    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [43]
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    assert _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-43": request_stub},
        uid_to_request_id={43: "req-43"},
    )
    gb._step()

    assert batch_gen._mtp_vendored_stats["ft_non_greedy"] == 1
    assert gb.orig_step_calls == 1


def test_install_mtp_vendored_missing_processor_history_fails_closed():
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored

    penalty = lambda tokens, logits: logits
    request_stub = SimpleNamespace(
        sampling_params=SimpleNamespace(
            temperature=0.7,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            seed=None,
        ),
        _mtp_safe_logits_processors=(penalty,),
    )
    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [44]
    gb.tokens = []
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    def plain_step():
        gb.orig_step_calls += 1
        return [], []

    gb._step = plain_step

    assert _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-44": request_stub},
        uid_to_request_id={44: "req-44"},
        uid_to_request_processors={44: [penalty]},
    )
    gb._step()

    assert batch_gen._mtp_vendored_stats["ft_logits_processors"] == 1
    assert gb.orig_step_calls == 1


def test_install_mtp_vendored_initial_skip_log_is_deduplicated_on_uid_reuse(
    caplog,
):
    import logging
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored

    def seeded_request():
        return SimpleNamespace(
            sampling_params=SimpleNamespace(
                temperature=0.7,
                top_p=0.95,
                top_k=20,
                min_p=0.0,
                seed=7,
            )
        )

    uid_to_request_id = {45: "req-a"}
    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [45]
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    assert _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-a": seeded_request(), "req-b": seeded_request()},
        uid_to_request_id=uid_to_request_id,
    )

    with caplog.at_level(logging.INFO):
        gb._step()
        uid_to_request_id[45] = "req-b"
        gb._step()

    skip_logs = [
        record
        for record in caplog.records
        if "remains on plain decode" in record.getMessage()
    ]
    assert len(skip_logs) == 1
    assert gb.orig_step_calls == 2


def test_install_mtp_vendored_fails_closed_on_batch_size_growth(monkeypatch):
    """A defensive B>1 violation must never emit a stale baseline token."""
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    fake_gen_calls = {"constructed": 0, "closed": 0}

    class _FakeGen:
        def __init__(self):
            fake_gen_calls["constructed"] += 1
            self._n = 0

        def __iter__(self):
            return self

        def __next__(self):
            self._n += 1
            return (self._n + 1000, mx.array([0.0]), False)

        def close(self):
            fake_gen_calls["closed"] += 1

    def _fake_mtp_generate_step(*args, **kwargs):
        return _FakeGen()

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", _fake_mtp_generate_step)

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [7]
    request_stub = SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-7": request_stub},
        uid_to_request_id={7: "req-7"},
    )
    assert ok is True

    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    # First call — construct the fake generator and populate _state[7].
    gb._step()
    assert fake_gen_calls["constructed"] == 1
    assert fake_gen_calls["closed"] == 0

    # Second call in the SAME warm state — draining the queue.
    gb._step()
    assert fake_gen_calls["closed"] == 0

    # Production admission keeps MTP at B=1. Simulate a broken admission
    # boundary and prove the wrapper terminates before _orig_step can consume
    # the last-emitted placeholder as a new model input.
    orig_step_before = gb.orig_step_calls
    gb.uids = [1, 2]
    with pytest.raises(RuntimeError, match="admission invariant violated"):
        gb._step()

    assert gb.orig_step_calls == orig_step_before
    stats = batch_gen._mtp_vendored_stats
    assert stats["ft_batch_size"] >= 1
    assert stats["invariant_violations"] == 1
    assert fake_gen_calls["closed"] == 1


def test_mtp_running_limit_serializes_requests_without_changing_queue_capacity():
    from types import SimpleNamespace

    from rapid_mlx.scheduler import Scheduler, SchedulerConfig

    scheduler = Scheduler.__new__(Scheduler)
    scheduler.config = SchedulerConfig(
        spec_decode="mtp", max_num_seqs=256, max_concurrent_requests=256
    )
    scheduler.spec_decode_runtime_attempted = False
    scheduler.spec_decode_runtime_method = None
    assert scheduler._max_running_sequences() == 1
    assert scheduler.config.max_concurrent_requests == 256

    scheduler.spec_decode_runtime_attempted = True
    scheduler.spec_decode_runtime_method = "mtp"
    assert scheduler._max_running_sequences() == 1

    # A definitive MTP gate miss means this generator is ordinary decode;
    # restore the configured batch width instead of serializing forever.
    scheduler.spec_decode_runtime_method = None
    assert scheduler._max_running_sequences() == 256

    scheduler.config = SimpleNamespace(spec_decode="none", max_num_seqs=17)
    assert scheduler._max_running_sequences() == 17


def test_mtp_running_limit_uses_only_attested_continuous_capacity():
    from types import SimpleNamespace

    from rapid_mlx.scheduler import Scheduler

    scheduler = Scheduler.__new__(Scheduler)
    scheduler.config = SimpleNamespace(
        spec_decode="mtp",
        max_num_seqs=8,
        mtp_continuous_batching=True,
        mtp_allow_dynamic_membership=True,
    )
    scheduler.spec_decode_runtime_attempted = True
    scheduler.spec_decode_runtime_method = "mtp"

    router_config = SimpleNamespace(
        allow_dynamic_membership=True,
        max_lanes=4,
    )
    runtime_capabilities = SimpleNamespace(
        target_return_hidden=True,
        mtp_return_hidden=True,
        confirmed_target_forward=True,
        ragged_rollback=True,
        atomic_cache_commit=True,
        dynamic_membership=True,
    )
    scheduler.batch_generator = SimpleNamespace(
        _continuous_mtp_router=SimpleNamespace(config=router_config),
        _continuous_mtp_runtime=SimpleNamespace(
            capabilities=runtime_capabilities,
        ),
        _continuous_mtp_driver=SimpleNamespace(dynamic_membership=True),
    )
    scheduler.running = {}

    assert scheduler._max_running_sequences() == 4

    # Any missing fixed-core runtime fact fails closed before the legacy
    # verifier can be exposed to a multi-row generation batch.
    runtime_capabilities.atomic_cache_commit = False
    assert scheduler._max_running_sequences() == 1

    runtime_capabilities.atomic_cache_commit = True
    scheduler.batch_generator._continuous_mtp_router.config = None
    assert scheduler._max_running_sequences() == 1

    scheduler.batch_generator._continuous_mtp_router.config = router_config
    scheduler.batch_generator._continuous_mtp_runtime.capabilities = None
    assert scheduler._max_running_sequences() == 1


def test_mtp_fixed_membership_collects_initial_wave_then_freezes_admission():
    from types import SimpleNamespace

    from rapid_mlx.scheduler import Scheduler

    scheduler = Scheduler.__new__(Scheduler)
    scheduler.config = SimpleNamespace(
        spec_decode="mtp",
        max_num_seqs=8,
        mtp_continuous_batching=True,
        mtp_allow_dynamic_membership=False,
    )
    scheduler.spec_decode_runtime_attempted = True
    scheduler.spec_decode_runtime_method = "mtp"
    scheduler.running = {}
    scheduler.batch_generator = SimpleNamespace(
        _continuous_mtp_router=SimpleNamespace(
            config=SimpleNamespace(
                allow_dynamic_membership=False,
                max_lanes=4,
            )
        ),
        _continuous_mtp_runtime=SimpleNamespace(
            capabilities=SimpleNamespace(
                target_return_hidden=True,
                mtp_return_hidden=True,
                confirmed_target_forward=True,
                ragged_rollback=True,
                atomic_cache_commit=True,
                dynamic_membership=False,
            )
        ),
        _continuous_mtp_driver=None,
    )

    # The scheduler can collect a B=2+ initial wave even though later joins
    # are disabled.
    assert scheduler._max_running_sequences() == 4

    scheduler.running = {"req-1": object(), "req-2": object()}
    scheduler.batch_generator._continuous_mtp_driver = SimpleNamespace(
        dynamic_membership=False
    )
    assert scheduler._max_running_sequences() == 2

    # Once the fixed cohort turns over, the next wave may be collected.
    scheduler.batch_generator._continuous_mtp_driver = None
    assert scheduler._max_running_sequences() == 4


def test_mtp_running_limit_clamps_malformed_continuous_capacity_to_one():
    from types import SimpleNamespace

    from rapid_mlx.scheduler import Scheduler

    scheduler = Scheduler.__new__(Scheduler)
    scheduler.config = SimpleNamespace(
        spec_decode="mtp",
        max_num_seqs=8,
        mtp_continuous_batching=True,
        mtp_allow_dynamic_membership=True,
    )
    scheduler.spec_decode_runtime_attempted = True
    scheduler.spec_decode_runtime_method = "mtp"
    scheduler.batch_generator = SimpleNamespace(
        _continuous_mtp_router=SimpleNamespace(
            config=SimpleNamespace(
                allow_dynamic_membership=True,
                max_lanes="invalid",
            )
        ),
        _continuous_mtp_runtime=SimpleNamespace(
            capabilities=SimpleNamespace(
                target_return_hidden=True,
                mtp_return_hidden=True,
                confirmed_target_forward=True,
                ragged_rollback=True,
                atomic_cache_commit=True,
                dynamic_membership=True,
            ),
        ),
        _continuous_mtp_driver=SimpleNamespace(dynamic_membership=True),
    )
    scheduler.running = {}

    assert scheduler._max_running_sequences() == 1


def test_mtp_install_gate_miss_restores_plain_batch_width_in_same_schedule_tick():
    """An unsupported MTP runtime must not serialize ordinary decoding."""
    from unittest.mock import MagicMock

    from rapid_mlx.request import Request, SamplingParams
    from rapid_mlx.scheduler import Scheduler, SchedulerConfig

    tokenizer = MagicMock()
    tokenizer.encode = lambda _text: [1]
    scheduler = Scheduler(
        MagicMock(),
        tokenizer,
        SchedulerConfig(spec_decode="mtp", max_num_seqs=4),
    )
    for index in range(2):
        scheduler.waiting.append(
            Request(
                f"req-{index}",
                "prompt",
                SamplingParams(max_tokens=4),
                prompt_token_ids=[1, 2],
            )
        )

    batch_generator = MagicMock()
    batch_generator.insert.side_effect = [[7], [8]]
    scheduler.batch_generator = batch_generator
    scheduler._get_request_sampler = MagicMock(return_value=MagicMock())
    scheduler._register_uid_processors = MagicMock()

    install_checks = 0

    def ensure_after_failed_install(_sampling_params):
        nonlocal install_checks
        install_checks += 1
        if install_checks == 1:
            scheduler.spec_decode_runtime_attempted = True
            scheduler.spec_decode_runtime_method = None
        return True

    scheduler._ensure_batch_generator = ensure_after_failed_install

    scheduled = scheduler._schedule_waiting()

    assert [request.request_id for request in scheduled] == ["req-0", "req-1"]
    assert list(scheduler.running) == ["req-0", "req-1"]
    assert batch_generator.insert.call_count == 2


def test_install_mtp_vendored_b_gt_1_soft_fallthrough_when_no_state():
    """Codex round-H BLOCKING #1 companion: the B>1 fallthrough
    remains a soft skip when NO uid has in-flight MTP state.

    This is the "batch legitimately started with B>1" case — the
    wrapper never got a chance to prime any generator, so
    ``gb._next_tokens`` is the fresh baseline sample.
    ``_orig_step()`` here is safe.
    """
    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored

    batch_gen, gb = _make_batch_gen_with_gb()
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests=None,
        uid_to_request_id=None,
    )
    assert ok is True

    gb.uids = [1, 2]
    gb._next_tokens = mx.array([100], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    # No state populated; safe soft-fall-through.
    gb._step()
    stats = batch_gen._mtp_vendored_stats
    assert stats["ft_batch_size"] >= 1
    assert gb.orig_step_calls == 1


def test_install_mtp_vendored_defers_new_admission_until_singleton_departs(
    monkeypatch,
):
    """A live singleton verifier owns the generation batch exclusively.

    mlx-lm generates first and admits queued prompts later in the same cycle.
    The first speculative emission must therefore close that cycle's admission
    boundary; otherwise a concurrently queued tool/plain request extends the
    persistent batch and both requests fail closed on the following step.
    """
    from collections import deque
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    class _FakeGen:
        def __iter__(self):
            return self

        def __next__(self):
            return (1001, mx.array([0.0]), False)

        def close(self):
            pass

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", lambda *a, **kw: _FakeGen())

    gb = _StubBatchGen()
    gb.uids = [7]
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    queued = deque([8])

    class _BatchGenerator:
        completion_batch_size = 4
        _generation_batch = gb

        def next(self):
            # Mirrors mlx-lm's generate-first / admit-afterward boundary.
            self._generation_batch._step()
            if len(self._generation_batch.uids) >= self.completion_batch_size:
                return [], []
            if queued:
                self._generation_batch.uids.append(queued.popleft())
            return [], []

        def _find_uids(self, uids):
            return {
                uid: (2, index)
                for index, uid in enumerate(self._generation_batch.uids)
                if uid in set(uids)
            }

        def remove(self, uids, return_prompt_caches=False):
            removed = set(uids)
            self._generation_batch.uids = [
                uid for uid in self._generation_batch.uids if uid not in removed
            ]
            return {} if return_prompt_caches else None

    batch_gen = _BatchGenerator()
    requests = {
        "req-7": SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0)),
        # Request 8 represents a tool/custom-processor request which must stay
        # queued while request 7 owns the vendored singleton transaction.
        "req-8": SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0)),
    }
    assert _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests=requests,
        uid_to_request_id={7: "req-7", 8: "req-8"},
    )

    batch_gen.next()

    assert gb.uids == [7]
    assert list(queued) == [8]
    assert batch_gen.completion_batch_size == 1
    assert batch_gen._mtp_vendored_admission_owner == 7

    # An out-of-band row replacement cannot steal the active transaction.
    gb.uids = [8]
    with pytest.raises(RuntimeError, match="conflicting singleton admission owners"):
        gb._step()
    assert set(gb._mtp_vendored_state) == {7}
    gb.uids = [7]

    batch_gen.remove([7])
    assert batch_gen.completion_batch_size == 4
    assert batch_gen._mtp_vendored_admission_owner is None

    batch_gen.next()
    assert gb.uids == [8]
    assert list(queued) == []


def _boundary_fake_generator(monkeypatch, emissions):
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    stream = iter(emissions)

    class _FakeGen:
        closed = False
        kwargs: dict = {}

        def __iter__(self):
            return self

        def __next__(self):
            return next(stream)

        def close(self):
            _FakeGen.closed = True

    def _make(*args, **kwargs):
        _FakeGen.kwargs = kwargs
        return _FakeGen()

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", _make)
    return _FakeGen


def test_install_mtp_vendored_reports_token_boundaries(monkeypatch):
    """The singleton owner is resumable only between rounds.

    A round yields its accepted drafts first and its target token last; only
    after that last token (or the primed first token) does the target cache
    end exactly before the most recently emitted token.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored

    _boundary_fake_generator(
        monkeypatch,
        [
            (1001, mx.array([0.0]), True),
            (1002, mx.array([0.0]), False),
            (1003, mx.array([0.0]), True),
            (1004, mx.array([0.0]), False),
        ],
    )
    batch_gen, gb = _make_batch_gen_with_gb()
    batch_gen.completion_batch_size = 4
    batch_gen.remove = lambda uids, return_prompt_caches=False: None
    gb.uids = [7]
    assert _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={
            "req-7": SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))
        },
        uid_to_request_id={7: "req-7"},
    )
    at_boundary = batch_gen._mtp_vendored_at_token_boundary
    # Without mlx-lm's prompt queue there is nothing to yield to.
    assert not hasattr(batch_gen, "_mtp_vendored_requeue_owner")
    assert at_boundary(7) is False  # no state yet

    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    gb._step()  # primed first token
    assert at_boundary(7) is True
    assert at_boundary(8) is False  # not the admission owner

    gb._step()  # accepted draft: the cache is ahead of delivery
    assert at_boundary(7) is False
    gb._step()  # the round's target token
    assert at_boundary(7) is True
    gb._step()
    assert at_boundary(7) is False
    gb._step()
    gb._mtp_vendored_terminal_uids[7] = "req-7"
    # A latched terminal uid is never resumable.
    assert at_boundary(7) is False


class _YieldingBatchGenerator:
    """mlx-lm BatchGenerator shell: prompt FIFO, prompt batch, remove."""

    def __init__(self, gb):
        from collections import deque
        from types import SimpleNamespace

        self.completion_batch_size = 4
        self._generation_batch = gb
        self._unprocessed_sequences = deque()
        self._prompt_batch = SimpleNamespace(uids=[])
        self.removed = []
        self.next_calls = 0
        self.remove_error = None

    def next(self):
        self.next_calls += 1
        self._generation_batch._step()
        return [], []

    def _find_uids(self, uids):
        return {
            uid: (2, index)
            for index, uid in enumerate(self._generation_batch.uids)
            if uid in set(uids)
        }

    def remove(self, uids, return_prompt_caches=False):
        if self.remove_error is not None:
            raise self.remove_error
        self.removed.append(tuple(uids))
        self._generation_batch.uids = [
            uid for uid in self._generation_batch.uids if uid not in set(uids)
        ]
        return {} if return_prompt_caches else None


class _Matcher:
    """mlx-lm SequenceStateMachine shape: (state, trie node, states)."""

    root = {}
    states = {}

    def make_state(self):
        return ("normal", self.root, self.states)


def _yielding_setup(monkeypatch, *, emissions=None, prompt_len=10):
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored

    fake = _boundary_fake_generator(
        monkeypatch,
        emissions
        or [
            (1001, mx.array([0.0]), True),
            (1002, mx.array([0.0]), False),
        ],
    )
    gb = _StubBatchGen()
    gb.uids = [7]
    gb.max_tokens = [16]
    gb._num_tokens = [0]
    gb.samplers = ["sampler"]
    gb.logits_processors = [[]]
    gb.state_machines = [_Matcher()]
    gb._matcher_states = [gb.state_machines[0].make_state()]
    gb.tokens = [[]]
    gb.cache = [SimpleNamespace(offset=0)]
    gb.extract_cache = lambda index: gb.cache
    batch_gen = _YieldingBatchGenerator(gb)
    requests = {
        "req-7": SimpleNamespace(
            sampling_params=SimpleNamespace(temperature=0.0),
            prompt_token_ids=list(range(prompt_len)),
            output_token_ids=[],
        )
    }
    batch_gen.request = requests["req-7"]
    assert _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests=requests,
        uid_to_request_id={7: "req-7"},
    )
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    return batch_gen, gb, requests, fake


def _emit(batch_gen, gb):
    """One mlx-lm cycle: generate, then count the emitted token."""
    batch_gen.next()
    gb._num_tokens[0] += 1
    # The scheduler records every emitted token on the request.
    batch_gen.request.output_token_ids.append(gb.tokens[0][-1])


@pytest.mark.parametrize("waiting", ["queued", "prefilling"])
@pytest.mark.parametrize("seeded", [False, True])
def test_singleton_first_call_waits_without_disabling_or_locking(
    monkeypatch, waiting, seeded
):
    from rapid_mlx._seeded_sampler import make_seeded_sampler

    batch_gen, gb, requests, fake = _yielding_setup(monkeypatch)
    lane_rng = None
    if seeded:
        sampler = make_seeded_sampler(seed=1234, temperature=0.7)
        requests["req-7"]._request_sampler = sampler
        requests["req-7"].sampling_params = SimpleNamespace(
            temperature=0.7, seed=1234, top_p=0.0, top_k=0, min_p=0.0
        )
        lane_rng = sampler.lane_rng
        draws = lane_rng.draws
    if waiting == "queued":
        batch_gen._unprocessed_sequences.append(("waiting",))
    else:
        batch_gen._prompt_batch.uids = [8]

    _emit(batch_gen, gb)

    assert gb.orig_step_calls == 1
    assert gb.tokens == [[500]]
    assert int(gb._next_tokens[0].item()) == 999
    assert batch_gen.completion_batch_size == 4
    assert batch_gen._mtp_vendored_admission_owner is None
    assert gb._mtp_vendored_state == {}
    assert gb._mtp_vendored_disabled_uids == {}
    assert gb._mtp_vendored_terminal_uids == {}
    assert fake.kwargs == {}  # no generator construction
    assert batch_gen._mtp_vendored_stats["fallthrough_steps"] == 1
    assert batch_gen._mtp_vendored_stats["ft_others_waiting"] == 1
    if seeded:
        assert lane_rng.draws == draws

    batch_gen._unprocessed_sequences.clear()
    batch_gen._prompt_batch.uids = []
    _emit(batch_gen, gb)

    assert gb.orig_step_calls == 1
    assert gb.tokens == [[500, 999]]  # continue from the plain step's next token
    assert set(gb._mtp_vendored_state) == {7}
    assert batch_gen._mtp_vendored_admission_owner == 7
    assert batch_gen.completion_batch_size == 1
    assert gb._mtp_vendored_disabled_uids == {}
    assert gb._mtp_vendored_terminal_uids == {}
    if seeded:
        assert fake.kwargs["lane_rng"] is lane_rng
        assert lane_rng.draws == draws


def test_singleton_yielded_owner_does_not_relock_while_peer_prefills(monkeypatch):
    import mlx.core as mx

    batch_gen, gb, _requests, fake = _yielding_setup(monkeypatch)
    _emit(batch_gen, gb)
    batch_gen._unprocessed_sequences.append(("waiting",))
    gb.cache = [SimpleNamespace(offset=10)]
    batch_gen.next()  # requeue owner ahead of the waiting prompt
    assert fake.closed
    resumed = batch_gen._unprocessed_sequences.popleft()
    assert resumed[:3] == (7, [[500]], 15)
    batch_gen._unprocessed_sequences.clear()

    # Prompt processing splits the owner's one-token suffix into generation
    # before its peer finishes prefill. The resumed row's count starts at zero.
    gb.uids = [7]
    gb.max_tokens = [resumed[2]]
    gb._num_tokens = [0]
    gb.tokens = [list(resumed[4])]
    gb._next_tokens = mx.array([501], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    batch_gen._prompt_batch.uids = [8]
    for _ in range(2):
        _emit(batch_gen, gb)
        assert batch_gen.completion_batch_size == 4
        assert batch_gen._mtp_vendored_admission_owner is None
        assert gb._mtp_vendored_state == {}
    assert gb.orig_step_calls == 3  # includes the empty step after yielding
    assert gb.tokens == [[501, 999]]

    # The peer can now join generation; both rows use ordinary batched decode.
    batch_gen._prompt_batch.uids = []
    gb.uids.append(8)
    gb.tokens.append([])
    gb._next_tokens = mx.array([999, 600], dtype=mx.uint32)
    tokens, _ = gb._step()
    assert tokens == [999, 600]
    assert batch_gen.completion_batch_size == 4
    assert gb._mtp_vendored_disabled_uids == {}
    assert gb._mtp_vendored_terminal_uids == {}


def test_singleton_yields_at_a_token_boundary_to_a_waiting_request(monkeypatch):
    batch_gen, gb, _requests, fake = _yielding_setup(monkeypatch)
    _emit(batch_gen, gb)  # primed token 500 (boundary)
    assert batch_gen.completion_batch_size == 1
    _emit(batch_gen, gb)  # accepted draft 1001 (mid-round)

    # A second request arrives in mlx-lm's FIFO while the round is open.
    batch_gen._unprocessed_sequences.append(("waiting",))
    gb.cache = [SimpleNamespace(offset=10 + 2 - 1)]
    _emit(batch_gen, gb)  # mid-round: no yield, the round finishes (1002)
    assert batch_gen.removed == []
    assert gb.tokens[0] == [500, 1001, 1002]

    gb.cache = [SimpleNamespace(offset=10 + 3 - 1)]
    batch_gen.next()  # at the boundary: yield before generating

    assert batch_gen.removed == [(7,)]
    assert fake.closed is True
    assert batch_gen.completion_batch_size == 4
    assert batch_gen._mtp_vendored_admission_owner is None
    requeued = batch_gen._unprocessed_sequences[0]
    # prompt + emitted[:-1] is cached; the last emitted token is the only
    # prompt token left, and the budget is what remains of max_tokens.
    assert requeued[:3] == (7, [[1002]], 16 - 3)
    assert requeued[3] is gb.cache
    # Processors resume with the row's history minus the re-fed token.
    assert requeued[4] == [500, 1001]
    assert requeued[5:7] == ("sampler", [])
    assert requeued[7] is gb.state_machines[0]
    assert batch_gen._unprocessed_sequences[1] == ("waiting",)


def test_singleton_yields_again_after_a_resumed_row_restarts_its_count(monkeypatch):
    """A resumed row counts its tokens and budget from zero, while the cache
    and the request keep every token emitted since the original prompt."""
    import mlx.core as mx

    batch_gen, gb, requests, _fake = _yielding_setup(monkeypatch)
    for _ in range(3):
        _emit(batch_gen, gb)  # 500, draft 1001, round target 1002
    batch_gen._unprocessed_sequences.append(("waiting",))
    gb.cache = [SimpleNamespace(offset=10 + 3 - 1)]
    batch_gen.next()  # first yield
    resumed = batch_gen._unprocessed_sequences.popleft()
    assert resumed[:3] == (7, [[1002]], 16 - 3)
    batch_gen._unprocessed_sequences.clear()

    # The resumed row: remaining budget, a zeroed count, the re-fed token back
    # in its history, and alone again so it re-enters the singleton verifier.
    gb.uids = [7]
    gb.max_tokens = [resumed[2]]
    gb._num_tokens = [0]
    gb.tokens = [[*resumed[4], *resumed[1][0]]]
    gb._next_tokens = mx.array([501], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    _emit(batch_gen, gb)  # primed token 501 (boundary); four emitted in total
    assert batch_gen._mtp_vendored_admission_owner == 7
    assert (gb._num_tokens, requests["req-7"].output_token_ids[-1]) == ([1], 501)

    batch_gen._unprocessed_sequences.append(("waiting",))
    # An offset that only covers the tokens since the resume is not the cache
    # this request owns: refuse.
    gb.cache = [SimpleNamespace(offset=10 + 1 - 1)]
    assert batch_gen._mtp_vendored_requeue_owner() is False
    gb.cache = [SimpleNamespace(offset=10 + 4 - 1)]
    assert batch_gen._mtp_vendored_requeue_owner() is True

    again = batch_gen._unprocessed_sequences[0]
    # The budget keeps shrinking across yields: never more than 16 in total.
    assert again[:3] == (7, [[501]], 16 - 4)
    assert again[4] == [500, 1001, 1002]
    assert batch_gen.removed == [(7,), (7,)]


def test_parked_rounds_stop_running_ahead_while_a_request_waits(monkeypatch):
    """A parked round's run-ahead step would put the cache past the token
    boundary the yield above needs, so it is held while anyone waits."""
    batch_gen, gb, _requests, fake = _yielding_setup(monkeypatch)
    _emit(batch_gen, gb)  # primed token: the generator is constructed
    may_run_ahead = fake.kwargs["may_run_ahead"]
    assert may_run_ahead() is True

    batch_gen._unprocessed_sequences.append(("waiting",))
    assert may_run_ahead() is False
    batch_gen._unprocessed_sequences.clear()
    batch_gen._prompt_batch.uids = [8]
    assert may_run_ahead() is False
    batch_gen._prompt_batch.uids = []
    assert may_run_ahead() is True


def test_singleton_yields_to_a_request_already_in_the_prompt_batch(monkeypatch):
    batch_gen, gb, _requests, _fake = _yielding_setup(monkeypatch)
    _emit(batch_gen, gb)
    batch_gen._prompt_batch.uids = [8]
    gb.cache = [SimpleNamespace(offset=10)]

    batch_gen.next()

    assert batch_gen.removed == [(7,)]
    assert batch_gen._unprocessed_sequences[0][:3] == (7, [[500]], 15)


@pytest.mark.parametrize(
    "case",
    [
        "nothing_waiting",
        "offset_mismatch",
        "foreign_batch",
        "remove_fails",
        "extract_fails",
        "no_prompt_ids",
        "no_output_ids",
        "output_ids_missing",
        "budget_exhausted",
        "matcher_mid_sequence",
        "matcher_other_state",
        "matcher_foreign_states",
        "short_attention_layer",
        "non_integer_offset",
        "no_positional_layer",
        "seeded_sampled",
        "missing_bookkeeping",
        "matcher_states_missing",
        "matcher_without_make_state",
    ],
)
def test_singleton_yield_refusals_leave_the_owner_untouched(monkeypatch, case):
    from types import SimpleNamespace

    batch_gen, gb, requests, fake = _yielding_setup(monkeypatch)
    _emit(batch_gen, gb)
    gb.cache = [SimpleNamespace(offset=10)]
    if case != "nothing_waiting":
        batch_gen._unprocessed_sequences.append(("waiting",))
    if case == "offset_mismatch":
        gb.cache = [SimpleNamespace(offset=3)]
    if case == "foreign_batch":
        gb.uids = [7, 8]
    if case == "remove_fails":
        batch_gen.remove_error = RuntimeError("busy")
    if case == "extract_fails":
        gb.extract_cache = lambda _index: (_ for _ in ()).throw(RuntimeError("x"))
    if case == "no_prompt_ids":
        requests["req-7"].prompt_token_ids = []
    if case == "no_output_ids":
        requests["req-7"].output_token_ids = []
    if case == "output_ids_missing":
        del requests["req-7"].output_token_ids
    if case == "budget_exhausted":
        gb.max_tokens = [1]
    if case == "matcher_mid_sequence":
        gb._matcher_states = [("normal", {"partial": True}, _Matcher.states)]
    if case == "matcher_other_state":
        gb._matcher_states = [("reasoning", _Matcher.root, _Matcher.states)]
    if case == "matcher_foreign_states":
        gb._matcher_states = [("normal", _Matcher.root, {"other": {}})]
    if case == "short_attention_layer":
        gb.cache = [SimpleNamespace(offset=10), SimpleNamespace(offset=9)]
    if case == "non_integer_offset":
        gb.cache = [SimpleNamespace(offset=10), SimpleNamespace(offset="10")]
    if case == "no_positional_layer":
        gb.cache = [SimpleNamespace(state="recurrent")]
    if case == "missing_bookkeeping":
        del gb._num_tokens
    if case == "matcher_states_missing":
        # A stop matcher whose live state is unreadable cannot be compared.
        gb._matcher_states = []
    if case == "matcher_without_make_state":
        gb.state_machines = [SimpleNamespace()]
    if case == "seeded_sampled":
        # The verifier consumed RNG keys for drafts it will discard.
        requests["req-7"].sampling_params = SimpleNamespace(temperature=0.7, seed=3)

    if case == "nothing_waiting":
        batch_gen.next()  # the wrapper only offers a yield when one is due
    else:
        assert batch_gen._mtp_vendored_requeue_owner() is False
    assert batch_gen.removed == []
    assert fake.closed is False
    assert batch_gen._mtp_vendored_admission_owner == 7
    assert [seq for seq in batch_gen._unprocessed_sequences if seq[0] == 7] == []


def test_singleton_yield_reads_nested_and_recurrent_cache_layers(monkeypatch):
    from types import SimpleNamespace

    batch_gen, gb, _requests, _fake = _yielding_setup(monkeypatch)
    _emit(batch_gen, gb)
    batch_gen._unprocessed_sequences.append(("waiting",))
    # A CacheList-style layer reports its children's offsets; a recurrent
    # layer carries no offset and is exempt from the boundary check.
    gb.cache = [
        SimpleNamespace(caches=[SimpleNamespace(offset=10)]),
        SimpleNamespace(state="recurrent"),
    ]

    assert batch_gen._mtp_vendored_requeue_owner() is True
    assert batch_gen.removed == [(7,)]


def test_singleton_requeues_when_removal_raises_after_departure(monkeypatch):
    from types import SimpleNamespace

    batch_gen, gb, _requests, _fake = _yielding_setup(monkeypatch)
    _emit(batch_gen, gb)
    gb.cache = [SimpleNamespace(offset=10)]
    original_remove = batch_gen.remove

    def remove_then_raise(uids, return_prompt_caches=False):
        original_remove(uids, return_prompt_caches=return_prompt_caches)
        raise RuntimeError("late failure")

    # Replacing ``remove`` bypasses the installer's reaping wrapper: the row
    # left the batch but nothing released its verifier state.
    batch_gen.remove = remove_then_raise

    assert batch_gen._mtp_vendored_requeue_owner() is True
    # The row is gone, so it must be resumed rather than orphaned, and the
    # yield itself releases the verifier state and admission lock.
    assert batch_gen._unprocessed_sequences[0][:3] == (7, [[500]], 15)
    assert batch_gen._mtp_vendored_admission_owner is None
    assert batch_gen.completion_batch_size == 4
    assert _fake.closed is True


def test_singleton_yield_requires_an_emitted_token_and_an_owner(monkeypatch):
    batch_gen, gb, _requests, _fake = _yielding_setup(monkeypatch)
    batch_gen._unprocessed_sequences.append(("waiting",))
    # Nothing emitted yet: no owner, so the wrapper simply generates.
    assert batch_gen._mtp_vendored_requeue_owner() is False
    batch_gen.next()
    assert batch_gen.removed == []
    assert batch_gen.next_calls == 1


def test_max_running_sequences_opens_full_width_when_the_singleton_yields():
    from types import SimpleNamespace

    from rapid_mlx.scheduler import Scheduler

    scheduler = Scheduler.__new__(Scheduler)
    scheduler.config = SimpleNamespace(spec_decode="mtp", max_num_seqs=6)
    scheduler.spec_decode_runtime_attempted = True
    scheduler.spec_decode_runtime_method = "mtp"
    scheduler.batch_generator = SimpleNamespace()
    assert scheduler._max_running_sequences() == 1

    scheduler.batch_generator._mtp_vendored_requeue_owner = lambda: False
    assert scheduler._max_running_sequences() == 6


def test_resumed_generation_never_masquerades_as_a_prompt_snapshot():
    """A yielded singleton is re-promoted with prompt + output in its cache."""
    from types import SimpleNamespace

    from rapid_mlx.scheduler import Scheduler

    stored = []
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.config = SimpleNamespace(non_trimmable_exact_prefix_reuse=False)
    scheduler.memory_aware_cache = SimpleNamespace(
        store=lambda tokens, cache, **_kw: stored.append((tokens, cache)) or True
    )
    resumed = SimpleNamespace(
        prompt_token_ids=[1, 2, 3], output_token_ids=[9], pflash_metadata=None
    )
    scheduler.uid_to_request_id = {7: "req-7"}
    scheduler.requests = {"req-7": resumed}
    save = scheduler._make_prompt_cache_save_callback()

    save(7, ["cache"])
    assert stored == []

    extracted = []
    scheduler.batch_generator = SimpleNamespace(
        extract_cache=lambda uids: extracted.append(tuple(uids)) or {}
    )
    scheduler._hybrid_checkpoints_enabled = lambda: True
    scheduler._hybrid_checkpoints = {}
    scheduler._record_hybrid_checkpoints(
        [SimpleNamespace(uid=7, end_of_prompt=False, progress=(1, 1))]
    )
    scheduler._snapshot_boundary_segments(
        [
            SimpleNamespace(
                uid=7, end_of_prompt=False, end_of_segment=True, progress=(1, 1)
            )
        ]
    )
    assert extracted == []


@pytest.mark.parametrize("departure", ["finish", "remove"])
def test_install_mtp_vendored_reaps_request_state_on_departure(
    monkeypatch,
    departure,
):
    """Normal completion and cancellation both release generator caches."""
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    closed: list[int] = []

    class _FakeGen:
        def __iter__(self):
            return self

        def __next__(self):
            return (1001, mx.array([0.0]), False)

        def close(self):
            closed.append(7)

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", lambda *a, **kw: _FakeGen())

    batch_gen, gb = _make_batch_gen_with_gb()
    batch_gen.completion_batch_size = 4
    present = {7}
    batch_gen._find_uids = lambda uids: {
        uid: (2, index) for index, uid in enumerate(sorted(present)) if uid in set(uids)
    }

    def remove(uids, return_prompt_caches=False):
        present.difference_update(uids)
        return {} if return_prompt_caches else None

    batch_gen.remove = remove
    gb.uids = [7]
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={
            "req-7": SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))
        },
        uid_to_request_id={7: "req-7"},
    )
    assert ok is True

    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    gb._step()
    assert set(gb._mtp_vendored_state) == {7}
    assert batch_gen.completion_batch_size == 1
    assert batch_gen._mtp_vendored_admission_owner == 7

    if departure == "finish":
        gb.next_responses = [SimpleNamespace(uid=7, finish_reason="stop")]
        gb.next()
    else:
        batch_gen.remove([7])

    assert closed == [7]
    assert gb._mtp_vendored_state == {}
    assert gb._mtp_vendored_disabled_uids == {}
    assert batch_gen.completion_batch_size == 4
    assert batch_gen._mtp_vendored_admission_owner is None


def test_install_mtp_vendored_reaps_plain_fallthrough_log_key_on_finish(
    monkeypatch,
):
    """A logged plain-decode skip must not crash request completion.

    ``set.difference_update(generator_over_same_set)`` mutates the set while
    its generator is live. Tool grammars and other custom processors take this
    ordinary-MTP fallthrough path, so the failure surfaced as request-wide
    503s immediately after a constrained request produced its final token.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    def _unexpected_generator(*args, **kwargs):
        raise AssertionError("custom processor must keep request on plain decode")

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", _unexpected_generator)

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [7]
    gb.tokens = [[101, 102]]
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    custom_processor = lambda tokens, logits: logits
    request = SimpleNamespace(
        sampling_params=SimpleNamespace(
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            seed=None,
        ),
        _mtp_safe_logits_processors=(),
    )

    assert _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-7": request},
        uid_to_request_id={7: "req-7"},
        uid_to_request_processors={7: [custom_processor]},
    )
    gb._step()
    assert gb.orig_step_calls == 1

    response = SimpleNamespace(uid=7, finish_reason="stop", prompt_cache=[object()])
    gb.next_responses = [response]

    assert gb.next() == [response]
    assert response.prompt_cache is not None


def test_install_mtp_vendored_discards_finished_cache_after_partial_round(
    monkeypatch,
):
    """A terminal response cannot publish verifier state past emitted tokens.

    Pulling the first item from the real MTP generator can verify and accept a
    multi-token draft round, advancing the cache through every accepted
    position while only one token reaches ``GenerationBatch.next``.  Model
    that boundary here: the response carries the advanced cache, then finishes
    before the generator's second accepted token can be emitted.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    advanced_cache = [object()]
    closed: list[bool] = []

    class _AcceptedRound:
        def __init__(self):
            self.tokens = iter(
                [
                    (1001, mx.array([0.0]), True),
                    (1002, mx.array([0.0]), True),
                ]
            )

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.tokens)

        def close(self):
            closed.append(True)

    monkeypatch.setattr(
        _gen_mod,
        "mtp_generate_step",
        lambda *args, **kwargs: _AcceptedRound(),
    )

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [7]
    gb.prompt_cache = advanced_cache
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    response = SimpleNamespace(
        uid=7,
        finish_reason="length",
        prompt_cache=advanced_cache,
        all_tokens=[500, 1001],
    )
    gb.next_responses = [response]

    assert _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={
            "req-7": SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))
        },
        uid_to_request_id={7: "req-7"},
    )

    gb._step()
    assert set(gb._mtp_vendored_state) == {7}
    assert gb.next() == [response]

    assert response.prompt_cache is None
    assert closed == [True]
    assert gb._mtp_vendored_state == {}


def test_install_mtp_vendored_preserves_plain_finished_cache():
    """Installing the wrapper must not disable ordinary prefix-cache reuse."""
    from types import SimpleNamespace

    from rapid_mlx.scheduler import _install_mtp_vendored

    plain_cache = [object()]
    response = SimpleNamespace(
        uid=8,
        finish_reason="stop",
        prompt_cache=plain_cache,
    )
    batch_gen, gb = _make_batch_gen_with_gb()
    gb.next_responses = [response]

    assert _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests=None,
        uid_to_request_id=None,
    )
    assert gb.next() == [response]
    assert response.prompt_cache is plain_cache


def test_scheduler_text_stop_retires_mtp_state_before_next_request(monkeypatch):
    """A scheduler-side text stop must free the B=1 MTP slot immediately.

    mlx-lm cannot see user-supplied text stop strings, so its response has no
    finish reason and its GenerationBatch row remains live.  The scheduler
    must remove that row through the same lifecycle hook as cancellation
    before admitting the next queued request; otherwise the next request makes
    the vendored verifier observe B=2 with stale request-local state.
    """
    from unittest.mock import MagicMock

    import mlx.core as mx

    from rapid_mlx.request import Request, RequestStatus, SamplingParams
    from rapid_mlx.scheduler import (
        Scheduler,
        SchedulerConfig,
        _install_mtp_vendored,
    )
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    class _FakeGen:
        def __iter__(self):
            return self

        def __next__(self):
            return (1001, mx.array([0.0]), False)

        def close(self):
            pass

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", lambda *a, **kw: _FakeGen())

    tokenizer = MagicMock()
    tokenizer.encode = lambda _text: [1]
    scheduler = Scheduler(
        MagicMock(),
        tokenizer,
        SchedulerConfig(spec_decode="mtp", max_num_seqs=4),
    )

    batch_gen, gb = _make_batch_gen_with_gb()
    present = {7}
    cache_return_requests: list[bool] = []

    def find_uids(uids):
        return {
            uid: (2, index)
            for index, uid in enumerate(sorted(present))
            if uid in set(uids)
        }

    def remove(uids, return_prompt_caches=False):
        cache_return_requests.append(return_prompt_caches)
        removed = [uid for uid in uids if uid in present]
        present.difference_update(removed)
        gb.uids = [uid for uid in gb.uids if uid in present]
        if return_prompt_caches:
            return {uid: (None, []) for uid in removed}
        return None

    batch_gen._find_uids = find_uids
    batch_gen.remove = remove
    scheduler.batch_generator = batch_gen
    scheduler.spec_decode_runtime_attempted = True
    scheduler.spec_decode_runtime_method = "mtp"

    first = Request(
        "req-7",
        "prompt",
        SamplingParams(max_tokens=100, temperature=0.0, stop=["STOP"]),
    )
    first.status = RequestStatus.RUNNING
    first.num_prompt_tokens = 1
    first.batch_uid = 7
    first._decoder = MagicMock()
    first._decoder.add_token.return_value = " STOP"
    first._decoder.get_full_text.return_value = "prefix STOP"
    first._decoder.prev_text = "prefix "
    scheduler.running[first.request_id] = first
    scheduler.uid_to_request_id[7] = first.request_id
    scheduler.request_id_to_uid[first.request_id] = 7

    gb.uids = [7]
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    assert _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests=scheduler.running,
        uid_to_request_id=scheduler.uid_to_request_id,
    )
    gb._step()
    assert set(gb._mtp_vendored_state) == {7}

    response = SimpleNamespace(
        uid=7,
        token=501,
        finish_reason=None,
        logprobs=None,
    )
    outputs, finished = scheduler._process_batch_responses([response])
    assert outputs[0].finish_reason == "stop"
    assert finished == {first.request_id}
    assert present == set()
    assert gb._mtp_vendored_state == {}
    assert not hasattr(response, "prompt_cache")
    assert cache_return_requests == [False]

    scheduler._cleanup_finished(finished)
    second = Request(
        "req-8",
        "next",
        SamplingParams(max_tokens=100, temperature=0.0),
    )
    second.status = RequestStatus.RUNNING
    second.batch_uid = 8
    scheduler.running[second.request_id] = second
    scheduler.uid_to_request_id[8] = second.request_id
    scheduler.request_id_to_uid[second.request_id] = 8
    present.add(8)
    gb.uids = [8]
    gb.tokens = [[]]
    gb._next_tokens = mx.array([600], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    gb._step()
    assert set(gb._mtp_vendored_state) == {8}


def test_install_mtp_vendored_partial_remove_reaps_only_departed_uid():
    """A failed multi-uid remove must retain state for members still live."""
    from rapid_mlx.scheduler import _install_mtp_vendored

    batch_gen, gb = _make_batch_gen_with_gb()
    present = {7, 8}
    batch_gen._find_uids = lambda uids: {
        uid: (2, index) for index, uid in enumerate(sorted(present)) if uid in set(uids)
    }

    def partial_remove(uids, return_prompt_caches=False):
        present.remove(uids[0])
        raise RuntimeError("simulated partial remove")

    batch_gen.remove = partial_remove
    assert _install_mtp_vendored(batch_gen, model=_StubModel()) is True

    closed: list[int] = []

    class _Closable:
        def __init__(self, uid):
            self.uid = uid

        def close(self):
            closed.append(self.uid)

    gb._mtp_vendored_state.update(
        {
            7: {"gen": _Closable(7), "queue": []},
            8: {"gen": _Closable(8), "queue": []},
        }
    )
    gb._mtp_vendored_disabled_uids.update({7: "req-7", 8: "req-8"})

    with pytest.raises(RuntimeError, match="partial remove"):
        batch_gen.remove([7, 8])

    assert closed == [7]
    assert set(gb._mtp_vendored_state) == {8}
    assert gb._mtp_vendored_disabled_uids == {8: "req-8"}


@pytest.mark.parametrize("finder_shape", ["missing", "raises"])
def test_install_mtp_vendored_partial_remove_keeps_state_when_departure_unknown(
    finder_shape,
):
    """An unobservable partial removal cannot justify reaping live state."""
    from rapid_mlx.scheduler import _install_mtp_vendored

    batch_gen, gb = _make_batch_gen_with_gb()

    def partial_remove(_uids, return_prompt_caches=False):
        raise RuntimeError("simulated partial remove")

    batch_gen.remove = partial_remove
    if finder_shape == "raises":

        def broken_finder(_uids):
            raise RuntimeError("finder unavailable")

        batch_gen._find_uids = broken_finder

    assert _install_mtp_vendored(batch_gen, model=_StubModel()) is True
    gb._mtp_vendored_state[7] = {"gen": None, "queue": []}

    with pytest.raises(RuntimeError, match="partial remove"):
        batch_gen.remove([7])

    assert set(gb._mtp_vendored_state) == {7}


@pytest.mark.parametrize(
    ("returned_caches", "expected_cache"),
    [
        ({}, None),
        ({7: (["cache"], [1, 2])}, (["cache"], [1, 2])),
    ],
)
def test_scheduler_stop_retirement_preserves_only_committed_plain_cache(
    returned_caches,
    expected_cache,
):
    """Plain decode keeps committed cache; a missing cache stays absent."""
    from unittest.mock import MagicMock

    from rapid_mlx.scheduler import Scheduler

    scheduler = Scheduler.__new__(Scheduler)
    scheduler.spec_decode_runtime_method = None
    scheduler.batch_generator = MagicMock()
    scheduler.batch_generator.remove.return_value = returned_caches
    response = SimpleNamespace(uid=7)

    scheduler._retire_scheduler_finished_uid(response)

    scheduler.batch_generator.remove.assert_called_once_with(
        [7], return_prompt_caches=True
    )
    if expected_cache is None:
        assert not hasattr(response, "prompt_cache")
    else:
        assert (response.prompt_cache, response.all_tokens) == expected_cache


def test_scheduler_stop_retirement_requires_live_batch_generator():
    from rapid_mlx.scheduler import Scheduler

    scheduler = Scheduler.__new__(Scheduler)
    scheduler.batch_generator = None

    with pytest.raises(RuntimeError, match="without a BatchGenerator"):
        scheduler._retire_scheduler_finished_uid(SimpleNamespace(uid=7))


def test_scheduler_installs_continuous_router_before_vendored_fallback(monkeypatch):
    import rapid_mlx.scheduler as scheduler_module
    from rapid_mlx.request import SamplingParams

    events = []
    batch_generator = object()
    monkeypatch.setattr(
        scheduler_module, "BatchGenerator", lambda **_kwargs: batch_generator
    )
    monkeypatch.setattr(scheduler_module, "make_sampler", lambda **_kwargs: object())
    monkeypatch.setattr(
        scheduler_module,
        "_install_continuous_mtp_router",
        lambda *_args, **_kwargs: events.append("continuous") or True,
    )
    monkeypatch.setattr(
        scheduler_module,
        "_install_mtp_vendored",
        lambda *_args, **_kwargs: events.append("vendored") or True,
    )
    monkeypatch.setattr(
        scheduler_module, "_install_dense_sampler_fastpath", lambda _bg: None
    )
    monkeypatch.setattr(
        "rapid_mlx.singleton_cache_fastpath.install_singleton_cache_fastpath",
        lambda: None,
    )

    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.model = object()
    scheduler.model_config = SimpleNamespace(
        supports_spec_decode=True,
        name="Qwen3.8-27B",
    )
    scheduler.requests = {}
    scheduler.uid_to_request_id = {}
    scheduler.uid_to_request_processors = {}
    scheduler._get_stop_tokens = lambda: set()
    scheduler._continuous_mtp_free_bytes = lambda: 1
    scheduler.config = SimpleNamespace(
        prefill_batch_size=1,
        completion_batch_size=4,
        prefill_step_size=512,
        kv_cache_quantization=False,
        kv_cache_turboquant=None,
        spec_decode="mtp",
        mtp_model_type="qwen3_5",
        mtp_continuous_batching=True,
        mtp_max_k=3,
        mtp_disable_auto_k=False,
        mtp_sidecar=None,
        enable_suffix_decoding=False,
    )

    created = scheduler._create_batch_generator(SamplingParams(max_tokens=8))

    assert created is batch_generator
    assert events == ["continuous", "vendored"]
    assert scheduler.spec_decode_runtime_method == "mtp"


@pytest.mark.parametrize(
    ("cap", "metal", "resident", "expected"),
    [
        (0, 10, 20, 0),
        (100, 40, 60, 40),
        (100, 140, 60, 0),
    ],
)
def test_scheduler_continuous_mtp_headroom_uses_unified_process_pressure(
    cap,
    metal,
    resident,
    expected,
):
    from rapid_mlx.scheduler import Scheduler

    scheduler = Scheduler.__new__(Scheduler)
    scheduler._resolve_metal_cap_bytes = lambda: cap
    scheduler._current_metal_active_bytes = lambda: metal
    scheduler._current_process_resident_bytes = lambda: resident

    assert scheduler._continuous_mtp_free_bytes() == expected


def test_scheduler_native_stop_promotes_continuous_mtp_detach_state():
    from unittest.mock import MagicMock

    from rapid_mlx.request import Request, RequestStatus, SamplingParams
    from rapid_mlx.scheduler import Scheduler, SchedulerConfig

    tokenizer = MagicMock()
    tokenizer.encode = lambda _text: [1]
    scheduler = Scheduler(MagicMock(), tokenizer, SchedulerConfig(max_num_seqs=4))

    uid = 7
    request = Request(
        "req-7",
        "prompt",
        SamplingParams(max_tokens=8, temperature=0.0),
    )
    request.status = RequestStatus.RUNNING
    request.batch_uid = uid
    request.num_prompt_tokens = 1
    scheduler.running[request.request_id] = request
    scheduler.uid_to_request_id[uid] = request.request_id
    scheduler.request_id_to_uid[request.request_id] = uid

    target_cache = [object()]
    mtp_state = ("draft-cache", "seed-hidden")

    class _Driver:
        def owns_uid(self, candidate):
            return candidate == uid

    class _BatchGenerator:
        _continuous_mtp_driver = _Driver()
        _continuous_mtp_removed_states = {uid: mtp_state}

        def remove(self, uids, *, return_prompt_caches):
            assert uids == [uid]
            assert return_prompt_caches is True
            return {uid: (target_cache, [1, 2, 3])}

    scheduler.batch_generator = _BatchGenerator()
    response = SimpleNamespace(
        uid=uid,
        token=2,
        finish_reason="stop",
        logprobs=None,
    )

    outputs, finished = scheduler._process_batch_responses([response])

    assert outputs[0].finish_reason == "stop"
    assert finished == {request.request_id}
    assert response.prompt_cache is target_cache
    assert response.all_tokens == [1, 2, 3]
    assert response.mtp_state == mtp_state
    assert request._continuous_mtp_state == mtp_state
    assert _BatchGenerator._continuous_mtp_removed_states == {}


def test_scheduler_continuous_mtp_detach_failure_does_not_hide_terminal():
    from unittest.mock import MagicMock

    from rapid_mlx.request import Request, RequestStatus, SamplingParams
    from rapid_mlx.scheduler import Scheduler, SchedulerConfig

    tokenizer = MagicMock()
    tokenizer.encode = lambda _text: [1]
    scheduler = Scheduler(MagicMock(), tokenizer, SchedulerConfig(max_num_seqs=4))
    request = Request("req-9", "prompt", SamplingParams(max_tokens=8))
    request.status = RequestStatus.RUNNING
    request.batch_uid = 9
    scheduler.running[request.request_id] = request
    scheduler.uid_to_request_id[9] = request.request_id

    scheduler.batch_generator = SimpleNamespace(
        _continuous_mtp_driver=SimpleNamespace(owns_uid=lambda _uid: True),
        remove=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("detach failed")
        ),
    )
    outputs, finished = scheduler._process_batch_responses(
        [SimpleNamespace(uid=9, token=2, finish_reason="stop", logprobs=None)]
    )

    assert outputs[0].finish_reason == "stop"
    assert finished == {request.request_id}


def test_install_mtp_vendored_first_call_construction_failure_does_not_double_book(
    monkeypatch,
):
    """Codex round-A blocker #2 regression guard.

    Prior revision appended the first token to ``gb.tokens[0]`` BEFORE
    constructing the generator. When ``mtp_generate_step(...)`` raised
    (missing dep, weight-shape mismatch, etc.), the fallthrough path
    then called ``_orig_step()`` which appends the SAME token again,
    double-booking bookkeeping and duplicating the token in the emitted
    stream.

    Fix: construct the generator first, only mutate ``gb.tokens`` on
    success. On construction failure the fallthrough path calls
    ``_orig_step`` on a clean ``tokens`` list.

    Implementation note: ``mtp_generate_step`` is imported lazily
    inside ``_install_mtp_vendored`` via a ``from … import …`` and is
    then captured by the closure that patches ``_step``. Any patch has
    to be installed on the source module BEFORE the install call runs
    so the from-import picks up the fake; a post-install monkeypatch
    would target the module attribute but not the closure's local
    binding.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    def _raising_generator(*args, **kwargs):
        raise RuntimeError("simulated generator construction failure")

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", _raising_generator)

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [99]

    # Provide a sampling_params.temperature=0.0 stub so the greedy
    # gate passes (we want to reach the first-call construction path).
    request_stub = SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-99": request_stub},
        uid_to_request_id={99: "req-99"},
    )
    assert ok is True

    # Simulate mlx-lm's original _step having primed the first token
    # into ``_next_tokens`` — a 1-D mx.array of length 1 with a real
    # int payload. The realistic stub (_StubBatchGen._step) mirrors
    # mlx-lm's real _step in ``gb.tokens[0].append(int(inputs[0]))``,
    # so the exact double-book bug the codex round-A fix addressed
    # would manifest as a length-2 tokens list with 12345 repeated.
    gb._next_tokens = mx.array([12345], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    gb._step()

    # Fallthrough happened → _orig_step ran exactly once, which does
    # ONE ``tokens[0].append(first_tok)`` per mlx-lm's real shape.
    # Under the round-A pre-fix, our wrapper would ALSO have appended
    # first_tok before construction — leaving gb.tokens[0] == [first,
    # first]. Codex round-B blocker #3: this assertion now runs
    # against the mlx-lm-shaped stub, so it can actually observe the
    # double-book.
    assert gb.orig_step_calls == 1
    assert gb.tokens[0] == [12345], (
        f"codex round-A blocker #2 regression: gb.tokens[0] = "
        f"{gb.tokens[0]!r} (expected [12345] — one append from "
        "_orig_step, none from our wrapper's pre-construction append)."
    )
    stats = batch_gen._mtp_vendored_stats
    assert stats["fallthrough_steps"] >= 1


def test_install_mtp_vendored_first_call_failure_disables_subsequent_calls(monkeypatch):
    """Codex round-D blocker #2 regression guard.

    Under a deterministic first-call construction failure (bad sidecar,
    weight-shape mismatch, etc.), the wrapper's original
    ``state is None`` branch would re-run the failing ``try/except``
    every step — one construction attempt per token, effectively DoSing
    the request while never getting any MTP benefit.

    Fix: track ``_disabled_uids`` and short-circuit to ``_orig_step``
    once construction has failed for a given uid. This test drives
    two ``_step()`` calls under a deterministically-failing generator
    constructor and asserts:

    * The first call attempts construction (raises internally → falls
      through to ``_orig_step``).
    * The second call does NOT re-attempt construction — the
      ``mtp_generate_step`` monkeypatch's counter stays at 1.
    * Both calls advance ``_orig_step`` correctly (no double-book).
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    construction_attempts = {"n": 0}

    def _raising_generator(*args, **kwargs):
        construction_attempts["n"] += 1
        raise RuntimeError("simulated persistent construction failure")

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", _raising_generator)

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [77]
    request_stub = SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-77": request_stub},
        uid_to_request_id={77: "req-77"},
    )
    assert ok is True

    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    gb._orig_next_sample = mx.array([501], dtype=mx.uint32)

    # First call — construction is attempted, fails, fall through.
    gb._step()
    assert construction_attempts["n"] == 1
    stats = batch_gen._mtp_vendored_stats
    assert stats["fallthrough_steps"] >= 1

    # Second call — must short-circuit via the disabled-uid path.
    # No new construction attempt.
    gb._orig_next_sample = mx.array([502], dtype=mx.uint32)
    gb._step()
    assert construction_attempts["n"] == 1, (
        "codex round-D blocker #2 regression: wrapper retried "
        f"construction after a first-call failure "
        f"(attempts={construction_attempts['n']!r}). It must mark the "
        "uid as disabled and delegate directly to _orig_step for the "
        "rest of the request."
    )
    stats = batch_gen._mtp_vendored_stats
    assert stats.get("ft_disabled", 0) >= 1, (
        "codex round-D blocker #2 regression: the second _step call did "
        "not hit the disabled-uid short-circuit — check the "
        "_disabled_uids gate ordering vs. _is_greedy_for_uid."
    )
    # And _orig_step ran twice — once per _step() call.
    assert gb.orig_step_calls == 2


def test_install_mtp_vendored_disabled_uid_cleared_on_uid_reuse(monkeypatch):
    """Codex round-E blocker #1 regression guard.

    mlx-lm reuses uid ints once a request completes. The round-D
    ``_disabled_uids`` fix keyed disable state by uid alone; that
    let a bad-sidecar disable from request N silently apply to
    request N+1, N+2, ... if they happened to draw the same uid,
    permanently disabling MTP after a single bad request.

    Fix: store the request_id at disable time. When the same uid
    shows up with a DIFFERENT request_id, the disable is stale —
    clear it and re-enter the normal MTP path.

    This test:
      1. Drives request A (uid=42, req-A) through a first-call
         construction failure — uid=42 lands in _disabled_uids.
      2. Simulates uid=42 being reused for request B (req-B) with
         a working generator constructor.
      3. Verifies that the wrapper does NOT stay in the disabled
         short-circuit — it re-enters the FIRST-call path and
         successfully seeds a fresh generator for request B.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    class _RecoveringCtor:
        """First construction raises; subsequent calls yield a fake
        generator. Simulates "request A had a bad sidecar path,
        request B was retargeted at a working path."
        """

        def __init__(self):
            self.calls = 0

        def __call__(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("simulated request-A sidecar failure")
            return _FakeGen()

    class _FakeGen:
        def __init__(self):
            self._n = 0

        def __iter__(self):
            return self

        def __next__(self):
            self._n += 1
            return (5000 + self._n, mx.array([0.0]), False)

        def close(self):
            pass

    ctor = _RecoveringCtor()
    monkeypatch.setattr(_gen_mod, "mtp_generate_step", ctor)

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [42]
    uid_to_request_id: dict[int, str] = {42: "req-A"}
    requests: dict = {
        "req-A": SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0)),
    }
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests=requests,
        uid_to_request_id=uid_to_request_id,
    )
    assert ok is True

    gb._next_tokens = mx.array([1], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    # Request A step 1 — construction fails, uid=42 goes into _disabled_uids
    # keyed by req-A.
    gb._step()
    assert ctor.calls == 1
    stats = batch_gen._mtp_vendored_stats
    assert stats["fallthrough_steps"] >= 1

    # Request A step 2 — still req-A, so the disabled short-circuit
    # fires; ctor is NOT called again.
    gb._orig_next_sample = mx.array([2], dtype=mx.uint32)
    gb._step()
    assert ctor.calls == 1
    assert stats.get("ft_disabled", 0) >= 1

    # Now simulate request A completing and uid=42 being reused for
    # request B. mlx-lm would update uid_to_request_id to the new
    # request's ID.
    uid_to_request_id[42] = "req-B"
    requests["req-B"] = SimpleNamespace(
        sampling_params=SimpleNamespace(temperature=0.0)
    )
    gb._next_tokens = mx.array([100], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    # Request B step 1 — request_id changed, disabled state MUST be
    # cleared and the wrapper MUST re-enter the FIRST-call path.
    gb._step()
    assert ctor.calls == 2, (
        "codex round-E blocker #1 regression: uid=42 was reused for "
        f"a new request (req-B), but the wrapper stayed in the "
        "disabled short-circuit and did not attempt fresh MTP "
        f"construction (ctor.calls={ctor.calls!r}). This lets one "
        "bad-sidecar disable permanently downgrade every subsequent "
        "request that draws the same uid."
    )


def test_install_mtp_vendored_cleanup_does_not_clear_disabled_uids(monkeypatch):
    """Codex round-G BLOCKING #1 regression guard.

    Earlier revision's ``_cleanup_uid`` unconditionally popped
    ``_disabled_uids[uid]``, which meant any fallthrough branch (B>1
    transition, non-greedy switch, logits-processors override) that
    called ``_cleanup_uid`` would silently un-disable a uid — the
    next single-uid greedy call would then retry MTP construction
    and hit the same broken path all over again, one construction
    attempt per token.

    Fix: ``_cleanup_uid`` no longer touches ``_disabled_uids``.
    The disable state is a per-REQUEST marker cleared only by
    (a) uid reuse detection with a new request_id, or (b) explicit
    delete in the reuse-gate branch. State (the generator + queue)
    is still cleaned by ``_cleanup_uid`` — that's per-generator
    lifecycle, not per-request.

    This test:
      1. Drives a first-call construction failure → uid=99 lands
         in ``_disabled_uids`` keyed by req-A.
      2. Triggers a B>1 fallthrough (which calls ``_cleanup_uid``
         for stale uids in ``_state``).
      3. Returns to B=1 single-uid and drives another step.
      4. Asserts that MTP construction is NOT retried — the
         disable marker survived the cleanup.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    construction_attempts = {"n": 0}

    def _raising_ctor(*args, **kwargs):
        construction_attempts["n"] += 1
        raise RuntimeError("simulated persistent construction failure")

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", _raising_ctor)

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [99]
    request_stub = SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-99": request_stub},
        uid_to_request_id={99: "req-99"},
    )
    assert ok is True

    gb._next_tokens = mx.array([100], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    # Step 1 — construction fails, uid=99 disabled.
    gb._step()
    assert construction_attempts["n"] == 1

    # Force a B>1 fallthrough — this calls _cleanup_uid for every
    # uid in _state. Under the round-G BLOCKING #1 pre-fix this
    # would ALSO have popped _disabled_uids[99].
    gb.uids = [99, 100]
    gb._step()
    stats = batch_gen._mtp_vendored_stats
    assert stats.get("ft_batch_size", 0) >= 1

    # Return to B=1 same uid; if _cleanup_uid cleared the disable
    # (pre-fix), the wrapper would retry construction here. Post-
    # fix, the disable marker is intact and we short-circuit.
    gb.uids = [99]
    gb._next_tokens = mx.array([200], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    gb._step()
    assert construction_attempts["n"] == 1, (
        "codex round-G BLOCKING #1 regression: _cleanup_uid cleared "
        "_disabled_uids on a B>1 fallthrough. Next single-uid step "
        "retried MTP construction "
        f"(attempts={construction_attempts['n']!r})."
    )


def test_install_mtp_vendored_stop_iteration_latches_terminal_uid(monkeypatch):
    """A broken generator cannot retry through stale plain-decode state."""
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    class _EmptyGen:
        """Yields nothing — first next() call raises StopIteration."""

        def __iter__(self):
            return self

        def __next__(self):
            raise StopIteration

        def close(self):
            pass

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", lambda *a, **kw: _EmptyGen())

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [88]
    request_stub = SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))
    requests = {"req-88": request_stub}
    uid_to_request_id = {88: "req-88"}
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests=requests,
        uid_to_request_id=uid_to_request_id,
    )
    assert ok is True

    gb._next_tokens = mx.array([777], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    # First call — construct + emit first_gen_tok = 777, populates
    # _state[88].
    gb._step()

    # Second call — draining the queue is empty, pulls from _EmptyGen
    # which raises StopIteration. Wrapper must record a terminal marker.
    try:
        gb._step()
    except RuntimeError as e:
        assert (
            "generator exhausted" in str(e).lower()
            or "stopiteration" in str(e).lower()
            or "before mlx-lm hit" in str(e).lower()
        )
        # A retry on the same uid must fail closed again. It may not enter
        # ordinary decode with the last-emitted token as its next input.
        gb._next_tokens = mx.array([500], dtype=mx.uint32)
        gb._next_logprobs = [mx.array([0.0])]
        gb.uids = [88]
        pre_retry_orig_step_calls = gb.orig_step_calls
        with pytest.raises(RuntimeError, match="refusing to retry terminal"):
            gb._step()
        assert gb.orig_step_calls == pre_retry_orig_step_calls
        assert gb._mtp_vendored_terminal_uids == {88: "req-88"}

        # mlx-lm may reuse the integer uid after the failed request is removed.
        # A different authoritative request id proves this is a new owner and
        # clears the terminal latch before constructing its fresh generator.
        uid_to_request_id[88] = "req-89"
        requests["req-89"] = request_stub
        gb._next_tokens = mx.array([600], dtype=mx.uint32)
        gb._next_logprobs = [mx.array([0.0])]
        gb._step()
        assert gb._mtp_vendored_terminal_uids == {}
        return
    raise AssertionError(
        "codex round-G BLOCKING #2 regression: wrapper did NOT raise "
        "RuntimeError on internal generator StopIteration."
    )


def test_install_mtp_vendored_non_greedy_mid_stream_fails_closed(
    monkeypatch,
):
    """A changed sampling contract cannot cross to stale plain state."""
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    fake_gen_calls = {"closed": 0}

    class _FakeGen:
        def __init__(self):
            self._n = 0

        def __iter__(self):
            return self

        def __next__(self):
            self._n += 1
            return (self._n + 1000, mx.array([0.0]), False)

        def close(self):
            fake_gen_calls["closed"] += 1

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", lambda *a, **kw: _FakeGen())

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [55]
    # Start greedy so MTP primes the generator.
    sp = SimpleNamespace(temperature=0.0)
    request_stub = SimpleNamespace(sampling_params=sp)
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-55": request_stub},
        uid_to_request_id={55: "req-55"},
    )
    assert ok is True

    gb._next_tokens = mx.array([300], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    # First call — MTP primed. _state[55] populated.
    gb._step()

    # Mid-stream switch to temp > 0 must terminate before ordinary decode.
    orig_before = gb.orig_step_calls
    sp.temperature = 0.7
    with pytest.raises(RuntimeError, match="sampling parameters changed"):
        gb._step()

    assert gb.orig_step_calls == orig_before
    stats = batch_gen._mtp_vendored_stats
    assert stats["ft_non_greedy"] >= 1
    assert stats["invariant_violations"] == 1
    assert fake_gen_calls["closed"] == 1

    with pytest.raises(RuntimeError, match="refusing to retry terminal"):
        gb._step()
    assert gb.orig_step_calls == orig_before


def test_install_mtp_vendored_logits_processors_mid_stream_fails_closed(
    monkeypatch,
):
    """A newly added stateful processor cannot cross a stale handoff."""
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    fake_gen_calls = {"closed": 0}

    class _FakeGen:
        def __init__(self):
            self._n = 0

        def __iter__(self):
            return self

        def __next__(self):
            self._n += 1
            return (self._n + 1000, mx.array([0.0]), False)

        def close(self):
            fake_gen_calls["closed"] += 1

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", lambda *a, **kw: _FakeGen())

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [33]
    request_stub = SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-33": request_stub},
        uid_to_request_id={33: "req-33"},
    )
    assert ok is True

    gb._next_tokens = mx.array([400], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    # First call — MTP primed.
    gb._step()

    # Mid-stream: install a truthy logits processor and fail before fallback.
    gb.logits_processors = [[lambda tokens, logits: logits]]
    orig_before = gb.orig_step_calls
    with pytest.raises(RuntimeError, match="sampling contract changed"):
        gb._step()

    assert gb.orig_step_calls == orig_before
    stats = batch_gen._mtp_vendored_stats
    assert stats["ft_logits_processors"] >= 1
    assert stats["invariant_violations"] == 1
    assert fake_gen_calls["closed"] == 1

    with pytest.raises(RuntimeError, match="refusing to retry terminal"):
        gb._step()
    assert gb.orig_step_calls == orig_before


def test_install_mtp_vendored_carries_seeded_rng_after_priming(monkeypatch):
    """A seeded request hands its already-advanced key to self-MTP."""
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx._seeded_sampler import make_seeded_sampler
    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    seen = {}

    class _FakeGen:
        def __iter__(self):
            return self

        def __next__(self):
            return (201, mx.array([0.0]), False)

        def close(self):
            pass

    def _recording_generator(*args, **kwargs):
        seen.update(kwargs)
        return _FakeGen()

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", _recording_generator)

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [11]
    sampler = make_seeded_sampler(seed=1234, temperature=0.7)
    # GenerationBatch's priming call already consumed one request-local draw.
    sampler(mx.array([[0.0, -1.0]], dtype=mx.float32))
    draws_after_priming = sampler.lane_rng.draws
    # The first decode step may arrive before mlx-lm has populated this
    # positional row; production carries the sampler on the request.
    gb.samplers = []
    request_stub = SimpleNamespace(
        _request_sampler=sampler,
        sampling_params=SimpleNamespace(
            temperature=0.7,
            top_p=0.0,
            top_k=0,
            min_p=0.0,
            seed=1234,
        ),
    )
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-11": request_stub},
        uid_to_request_id={11: "req-11"},
    )
    assert ok is True

    gb._next_tokens = mx.array([200], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    gb._step()
    assert seen["lane_rng"] is sampler.lane_rng
    assert seen["lane_rng"].draws == draws_after_priming
    assert seen["disable_auto_k"] is True
    assert gb.orig_step_calls == 0


def test_install_mtp_vendored_latches_prompt_lookup_and_complete_history(
    monkeypatch,
):
    """A qualified greedy request carries one immutable PLD decision/history."""
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod
    from rapid_mlx.spec_decode.mtp.prompt_lookup import PromptLookupPolicy

    seen: dict[str, object] = {}

    class _FakeGen:
        def __iter__(self):
            return self

        def __next__(self):
            return (201, mx.array([0.0]), False)

        def close(self):
            pass

    class _QualifiedModel(_StubModel):
        mtp_prompt_lookup_supported = True
        mtp_prompt_lookup_policy = PromptLookupPolicy(enabled_by_default=True)

    def _recording_generator(*args, **kwargs):
        seen.update(kwargs)
        return _FakeGen()

    monkeypatch.delenv("RAPID_MLX_MTP_PROMPT_LOOKUP", raising=False)
    monkeypatch.setenv("RAPID_MLX_MTP_PROMPT_LOOKUP_MIN_NGRAM", "18")
    monkeypatch.setenv("RAPID_MLX_MTP_PROMPT_LOOKUP_MAX_NGRAM", "42")
    monkeypatch.setenv("RAPID_MLX_MTP_PROMPT_LOOKUP_MAX_TOKENS", "6")
    monkeypatch.setattr(_gen_mod, "mtp_generate_step", _recording_generator)

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [31]
    gb.tokens = [[101, 102]]
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    request_stub = SimpleNamespace(
        sampling_params=SimpleNamespace(temperature=0.0),
    )

    assert _install_mtp_vendored(
        batch_gen,
        model=_QualifiedModel(),
        requests={"req-31": request_stub},
        uid_to_request_id={31: "req-31"},
    )
    gb._step()

    assert seen["prompt_lookup_enabled"] is True
    assert seen["prompt_lookup_history"] == [101, 102, 500]
    policy = seen["prompt_lookup_policy"]
    assert isinstance(policy, PromptLookupPolicy)
    assert (policy.min_ngram, policy.max_ngram, policy.max_tokens) == (18, 42, 6)
    assert seen["timing_stats"] is batch_gen._mtp_vendored_stats
    assert batch_gen._mtp_vendored_stats["prompt_lookup_proposals"] == 0.0
    # #3155: the singleton verifier receives a fan-out recorder so its
    # existing process-wide Prometheus accounting and this request's response
    # telemetry advance from the same outcomes, without global delta math.
    seen["accept_counter"].record_round(2, 1)
    assert request_stub._mtp_accept_counter.snapshot().response_metrics() == {
        "verify_calls": 1,
        "correction_tokens": 1,
        "bonus_tokens": 0,
        "drafted_by_depth": [1, 1],
        "accepted_by_depth": [1, 0],
    }
    from rapid_mlx.spec_decode.mtp.accept_counter import (
        reset_global_counter_for_tests,
    )

    reset_global_counter_for_tests()


def test_scheduler_stats_export_vendored_mtp_counters_by_value():
    from unittest.mock import MagicMock

    from rapid_mlx.scheduler import Scheduler, SchedulerConfig

    tokenizer = MagicMock()
    tokenizer.encode = lambda _text: [1]
    scheduler = Scheduler(MagicMock(), tokenizer, SchedulerConfig(max_num_seqs=1))
    counters = {"prompt_lookup_proposals": 3.0}
    scheduler.batch_generator = MagicMock()
    scheduler.batch_generator._mtp_vendored_stats = counters

    stats = scheduler.get_stats()

    assert stats["mtp_vendored"] == counters
    assert stats["mtp_vendored"] is not counters


def test_install_mtp_vendored_does_not_admit_sampled_prompt_lookup(monkeypatch):
    """Non-greedy requests stay on ordinary MTP pending separate qualification.

    The family below declares ``enabled_by_default`` and nothing else, which
    is the greedy-only qualification. Copying at temperature > 0 is a second
    declaration (``enabled_under_sampling``) and this request must not get it
    by accident -- see the sibling test for the qualified case.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod
    from rapid_mlx.spec_decode.mtp.prompt_lookup import PromptLookupPolicy

    seen: dict[str, object] = {}

    class _FakeGen:
        def __iter__(self):
            return self

        def __next__(self):
            return (201, mx.array([0.0]), False)

        def close(self):
            pass

    class _QualifiedModel(_StubModel):
        mtp_prompt_lookup_supported = True
        mtp_prompt_lookup_policy = PromptLookupPolicy(enabled_by_default=True)

    monkeypatch.setattr(
        _gen_mod,
        "mtp_generate_step",
        lambda *args, **kwargs: seen.update(kwargs) or _FakeGen(),
    )
    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [32]
    gb.tokens = [[101, 102]]
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    request_stub = SimpleNamespace(
        sampling_params=SimpleNamespace(
            temperature=0.7,
            top_p=0.9,
            top_k=0,
            min_p=0.0,
            seed=None,
        ),
    )

    assert _install_mtp_vendored(
        batch_gen,
        model=_QualifiedModel(),
        requests={"req-32": request_stub},
        uid_to_request_id={32: "req-32"},
    )
    gb._step()

    assert seen["prompt_lookup_enabled"] is False
    assert seen["prompt_lookup_history"] is None


def test_install_mtp_vendored_admits_sampled_prompt_lookup_once_qualified(
    monkeypatch,
):
    """The served path is where a sampled family's qualification has to land.

    Every desktop chat is this request: the app's persisted default
    temperature is 0.7 and it always sends a value, so a served request is
    non-greedy unless the user goes looking for the slider. Gating copying on
    greedy alone therefore handed the whole speedup to API callers who omit
    ``temperature`` and to nobody else.

    Two things are asserted, and the second is the one that broke in
    development: the wrapper must admit the request, AND the policy it hands
    the generator must still carry ``enabled_under_sampling``.
    ``_effective_prompt_lookup_policy`` rebuilds the policy to fold in the
    operator's ``RAPID_MLX_*`` overrides, and a rebuild that forgets this
    field leaves the generator re-deciding the gate against a default-off
    copy -- which turns the whole feature off again on exactly this path,
    with every unit test of the policy itself still green.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod
    from rapid_mlx.spec_decode.mtp.prompt_lookup import PromptLookupPolicy

    seen: dict[str, object] = {}

    class _FakeGen:
        def __iter__(self):
            return self

        def __next__(self):
            return (201, mx.array([0.0]), False)

        def close(self):
            pass

    class _SampledQualifiedModel(_StubModel):
        mtp_prompt_lookup_supported = True
        mtp_prompt_lookup_policy = PromptLookupPolicy(
            enabled_by_default=True, enabled_under_sampling=True
        )

    monkeypatch.delenv("RAPID_MLX_MTP_PROMPT_LOOKUP", raising=False)
    monkeypatch.delenv("RAPID_MLX_MTP_PROMPT_LOOKUP_SAMPLED", raising=False)
    monkeypatch.setattr(
        _gen_mod,
        "mtp_generate_step",
        lambda *args, **kwargs: seen.update(kwargs) or _FakeGen(),
    )
    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [33]
    gb.tokens = [[101, 102]]
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    request_stub = SimpleNamespace(
        sampling_params=SimpleNamespace(
            temperature=0.7,
            top_p=0.9,
            top_k=0,
            min_p=0.0,
            seed=None,
        ),
    )

    assert _install_mtp_vendored(
        batch_gen,
        model=_SampledQualifiedModel(),
        requests={"req-33": request_stub},
        uid_to_request_id={33: "req-33"},
    )
    gb._step()

    assert seen["prompt_lookup_enabled"] is True
    assert seen["prompt_lookup_history"] == [101, 102, 500]
    assert seen["prompt_lookup_policy"].enabled_under_sampling is True


def test_install_mtp_vendored_indexes_the_prompt_not_the_uncached_tail(
    monkeypatch,
):
    """A prefix-cache hit must not empty out the copy index.

    ``gb.tokens[0]`` is the batch row, and a reused prefix never passes
    through the batch: on a hit the row begins at the unprocessed tail. The
    copy index is the prompt, so reading the row silently indexes a stub
    exactly when the prompt is long enough to be worth copying from -- on an
    M4 Pro the same 236-token rename request proposed 12 copies cold and 0 on
    the byte-identical next request, which for a chat is every turn after the
    first.

    The row here is shaped like that hit: two tokens of tail against a
    six-token prompt the request still knows in full.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod
    from rapid_mlx.spec_decode.mtp.prompt_lookup import PromptLookupPolicy

    seen: dict[str, object] = {}

    class _FakeGen:
        def __iter__(self):
            return self

        def __next__(self):
            return (201, mx.array([0.0]), False)

        def close(self):
            pass

    class _QualifiedModel(_StubModel):
        mtp_prompt_lookup_supported = True
        mtp_prompt_lookup_policy = PromptLookupPolicy(enabled_by_default=True)

    monkeypatch.delenv("RAPID_MLX_MTP_PROMPT_LOOKUP", raising=False)
    monkeypatch.setattr(
        _gen_mod,
        "mtp_generate_step",
        lambda *args, **kwargs: seen.update(kwargs) or _FakeGen(),
    )
    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [36]
    # What mlx-lm exposes after the scheduler reused the first four tokens.
    gb.tokens = [[105, 106]]
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    request_stub = SimpleNamespace(
        sampling_params=SimpleNamespace(temperature=0.0),
        prompt_token_ids=[101, 102, 103, 104, 105, 106],
    )

    assert _install_mtp_vendored(
        batch_gen,
        model=_QualifiedModel(),
        requests={"req-36": request_stub},
        uid_to_request_id={36: "req-36"},
    )
    gb._step()

    assert seen["prompt_lookup_enabled"] is True
    assert seen["prompt_lookup_history"] == [101, 102, 103, 104, 105, 106, 500]


def test_install_mtp_vendored_sampled_prompt_lookup_honours_operator_off(
    monkeypatch,
):
    """An operator can put sampled requests back on the old route alone.

    The kill switch for copying as a whole
    (``RAPID_MLX_MTP_PROMPT_LOOKUP=0``) takes greedy requests down with it,
    which is the wrong instrument for someone bisecting a report that only
    sampled chats look wrong. ``_SAMPLED=0`` leaves the greedy route exactly
    as it was.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod
    from rapid_mlx.spec_decode.mtp.prompt_lookup import PromptLookupPolicy

    seen: dict[str, object] = {}

    class _FakeGen:
        def __iter__(self):
            return self

        def __next__(self):
            return (201, mx.array([0.0]), False)

        def close(self):
            pass

    class _SampledQualifiedModel(_StubModel):
        mtp_prompt_lookup_supported = True
        mtp_prompt_lookup_policy = PromptLookupPolicy(
            enabled_by_default=True, enabled_under_sampling=True
        )

    monkeypatch.setenv("RAPID_MLX_MTP_PROMPT_LOOKUP_SAMPLED", "0")
    monkeypatch.setattr(
        _gen_mod,
        "mtp_generate_step",
        lambda *args, **kwargs: seen.update(kwargs) or _FakeGen(),
    )
    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [34]
    gb.tokens = [[101, 102]]
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    sampled = SimpleNamespace(
        sampling_params=SimpleNamespace(
            temperature=0.7, top_p=0.9, top_k=0, min_p=0.0, seed=None
        ),
    )

    assert _install_mtp_vendored(
        batch_gen,
        model=_SampledQualifiedModel(),
        requests={"req-34": sampled},
        uid_to_request_id={34: "req-34"},
    )
    gb._step()

    assert seen["prompt_lookup_enabled"] is False
    # Greedy on the same build is untouched: this knob is about one request
    # class, not about copying.
    greedy_seen: dict[str, object] = {}
    monkeypatch.setattr(
        _gen_mod,
        "mtp_generate_step",
        lambda *args, **kwargs: greedy_seen.update(kwargs) or _FakeGen(),
    )
    batch_gen2, gb2 = _make_batch_gen_with_gb()
    gb2.uids = [35]
    gb2.tokens = [[101, 102]]
    gb2._next_tokens = mx.array([500], dtype=mx.uint32)
    gb2._next_logprobs = [mx.array([0.0])]
    greedy = SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))

    assert _install_mtp_vendored(
        batch_gen2,
        model=_SampledQualifiedModel(),
        requests={"req-35": greedy},
        uid_to_request_id={35: "req-35"},
    )
    gb2._step()

    assert greedy_seen["prompt_lookup_enabled"] is True


def test_install_mtp_vendored_passes_request_sampling_and_safe_penalty_context(
    monkeypatch,
):
    """Desktop's default sampled + repetition-penalty request engages MTP.

    The processor identity marker is created alongside the scheduler's
    standard penalty list. It is the proof that lets the wrapper forward the
    processor and exact mlx-lm token history without accidentally admitting a
    grammar/tool processor with mutable speculative state.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    seen: dict[str, object] = {}
    penalty = lambda tokens, logits: logits

    class _FakeGen:
        def __iter__(self):
            return self

        def __next__(self):
            return (1234, mx.array([0.0]), False)

        def close(self):
            pass

    def _recording_generator(*args, **kwargs):
        seen.update(kwargs)
        return _FakeGen()

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", _recording_generator)

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [55]
    gb.tokens = [[101, 102]]
    # mlx-lm can expose the persistent uid before the parallel processor row
    # is populated at the prefill -> decode seam. The scheduler's uid-keyed
    # admission state must carry the safe standard penalty through that gap.
    gb.logits_processors = []
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    request_stub = SimpleNamespace(
        sampling_params=SimpleNamespace(
            temperature=0.7,
            top_p=0.95,
            top_k=40,
            min_p=0.05,
            seed=None,
        ),
        _mtp_safe_logits_processors=(penalty,),
    )

    assert _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-55": request_stub},
        uid_to_request_id={55: "req-55"},
        uid_to_request_processors={55: [penalty]},
    )
    gb._step()

    assert seen["temp"] == 0.7
    assert seen["top_p"] == 0.95
    assert seen["top_k"] == 40
    assert seen["min_p"] == 0.05
    assert seen["logits_processors"] == [penalty]
    assert seen["initial_tokens"] == [101, 102]
    assert gb.orig_step_calls == 0


def test_install_mtp_vendored_uid_processor_source_rejects_custom_processor(
    monkeypatch,
):
    """The uid-keyed seam fix must not admit an extra stateful processor."""
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    generator_calls = {"count": 0}

    def _unexpected_generator(*args, **kwargs):
        generator_calls["count"] += 1
        raise AssertionError("custom processor must keep request on plain decode")

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", _unexpected_generator)

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [56]
    gb.tokens = [[101, 102]]
    gb.logits_processors = []
    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]
    penalty = lambda tokens, logits: logits
    custom = lambda tokens, logits: logits
    request_stub = SimpleNamespace(
        sampling_params=SimpleNamespace(
            temperature=0.7,
            top_p=0.95,
            top_k=40,
            min_p=0.05,
            seed=None,
        ),
        _mtp_safe_logits_processors=(penalty,),
    )

    assert _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-56": request_stub},
        uid_to_request_id={56: "req-56"},
        uid_to_request_processors={56: [penalty, custom]},
    )
    gb._step()

    assert generator_calls["count"] == 0
    assert gb.orig_step_calls == 1
    assert batch_gen._mtp_vendored_stats["ft_logits_processors"] == 1


def test_install_mtp_vendored_mid_stream_generator_failure_raises(monkeypatch):
    """Codex round-D blocker #3 regression guard.

    Mid-stream failure of the internal ``mtp_generate_step`` generator
    cannot fall back to plain ``_orig_step`` because the wrapper never
    updates ``gb._next_tokens`` — it still holds ``first_gen_tok`` from
    the priming ``_step``. A silent fallback would emit
    ``first_gen_tok`` AGAIN, corrupting the output stream.

    Fix: re-raise as ``RuntimeError`` so mlx-lm surfaces the failure
    to the caller cleanly.

    This test constructs a generator that yields once (the first
    subsequent-call sample) and then raises on the second ``next()``,
    then asserts the wrapper propagates the failure instead of
    delegating to ``_orig_step``.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    class _MidStreamFailingGen:
        def __init__(self):
            self._n = 0

        def __iter__(self):
            return self

        def __next__(self):
            self._n += 1
            if self._n <= 1:
                return (2001, mx.array([0.0]), False)
            raise RuntimeError("simulated mid-stream generator failure")

        def close(self):
            pass

    def _mid_stream_failing_ctor(*args, **kwargs):
        return _MidStreamFailingGen()

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", _mid_stream_failing_ctor)

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [55]
    request_stub = SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-55": request_stub},
        uid_to_request_id={55: "req-55"},
    )
    assert ok is True

    gb._next_tokens = mx.array([1000], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    # First call — construct, emit first_gen_tok = 1000.
    gb._step()

    # Second call — pulls from generator, yields 2001.
    gb._step()

    # Third call — generator raises. MUST propagate as RuntimeError
    # rather than falling back to _orig_step (which would emit 1000
    # again and duplicate the token stream).
    orig_step_calls_before = gb.orig_step_calls
    try:
        gb._step()
    except RuntimeError as e:
        assert "mid-stream" in str(e).lower() or "generator raised" in str(e).lower()
        # _orig_step must NOT have been called on the failure branch.
        assert gb.orig_step_calls == orig_step_calls_before, (
            "codex round-D blocker #3 regression: wrapper delegated to "
            "_orig_step on mid-stream generator failure, which duplicates "
            f"first_gen_tok in the output stream "
            f"(orig_step_calls: {orig_step_calls_before} -> "
            f"{gb.orig_step_calls})."
        )
        stats = batch_gen._mtp_vendored_stats
        assert stats.get("gen_raised", 0) >= 1
        return
    raise AssertionError(
        "codex round-D blocker #3 regression: wrapper did NOT raise on "
        "mid-stream generator failure. Falling back to _orig_step here "
        "would emit first_gen_tok twice (duplicated) because _next_"
        "tokens is stale relative to what the vendored path already "
        "emitted."
    )


def test_install_mtp_vendored_first_call_syncs_next_tokens(monkeypatch):
    """Codex round-I BLOCKING #2 + round-J BLOCKING #2/#3 regression
    guard (FIRST-call branch).

    Contract: after ``_step`` returns, ``gb._next_tokens`` must hold
    a coherent-shape ``mx.array([tok], dtype=uint32)`` so
    ``.filter(keep)`` slicing / ``.extend(batch)`` concatenation
    don't blow up on the frozen ``first_gen_tok`` from the priming
    step or a torn shape.

    Round-J review: the initial fix drove the MTP generator one
    step ahead (a "prefetch") to publish the NEXT to-be-emitted
    token here, but that advanced ``prompt_cache`` behind
    mlx-lm's bookkeeping. Round-J directed us to avoid the
    prefetch and stash a coherent shape from the JUST-emitted
    token instead. The "stale value" is safe because round-H
    tightened every ``_orig_step()`` fallthrough branch to raise
    terminally once ``_state[uid]`` is populated — no downstream
    reader consumes the placeholder as a model input.

    Verify:
      * ``_next_tokens`` is not None after the emit.
      * Its value equals the just-emitted token (stale placeholder,
        not a prefetched next token).
      * Shape / dtype are (1,) / uint32 as mlx-lm expects.
      * The MTP generator was NOT driven ahead — only ONE
        ``next()`` call happens per wrapper step, and that
        happens in the SUBSEQUENT branch, not here.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    class _CountingGen:
        def __init__(self):
            self._n = 0

        def __iter__(self):
            return self

        def __next__(self):
            self._n += 1
            return (2000 + self._n, mx.array([0.1 * self._n]), False)

        def close(self):
            pass

    counting_gen = _CountingGen()
    monkeypatch.setattr(_gen_mod, "mtp_generate_step", lambda *a, **kw: counting_gen)

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [7]
    request_stub = SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-7": request_stub},
        uid_to_request_id={7: "req-7"},
    )
    assert ok is True

    # Priming step sets _next_tokens = first_gen_tok = 1000.
    gb._next_tokens = mx.array([1000], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    # Step 1 (FIRST-call). Should emit 1000 and update _next_tokens
    # to a coherent placeholder (1000, same as just-emitted). The
    # MTP generator MUST NOT be driven ahead here (round-J BLOCKING
    # #2 — that would advance prompt_cache behind mlx-lm's
    # bookkeeping).
    tokens, logprobs = gb._step()
    assert tokens == [1000]
    assert gb._next_tokens is not None, (
        "codex round-I BLOCKING #2 regression: _next_tokens is None "
        "after successful FIRST-call emission."
    )
    _next_tok_val = int(gb._next_tokens[0].item())
    assert _next_tok_val == 1000, (
        f"codex round-J BLOCKING #2 regression: FIRST-call branch "
        f"published a value ({_next_tok_val}) other than the just-"
        "emitted token. The round-J-approved contract is 'stash the "
        "just-emitted token as a coherent-shape placeholder'; any "
        "other value would imply a prefetch that advances "
        "prompt_cache behind mlx-lm's bookkeeping."
    )
    assert gb._next_tokens.dtype == mx.uint32
    assert gb._next_tokens.shape == (1,)
    assert len(gb._next_logprobs) == 1
    # Round-J BLOCKING #2: verify the generator was NOT driven ahead
    # by the FIRST-call sync. counting_gen.__next__ should not have
    # been invoked yet — the generator's first next() call happens
    # in the SUBSEQUENT branch (Step 2 below).
    assert counting_gen._n == 0, (
        f"codex round-J BLOCKING #2 regression: the wrapper drove "
        f"the MTP generator {counting_gen._n} step(s) ahead in the "
        "FIRST-call branch. This advances prompt_cache behind "
        "GenerationBatch's bookkeeping and was flagged as unsafe."
    )


def test_install_mtp_vendored_subsequent_syncs_next_tokens(monkeypatch):
    """Codex round-I BLOCKING #2 + round-J BLOCKING #2 regression
    guard (SUBSEQUENT branch).

    Same coherent-shape contract as the FIRST-call variant. Verify
    ``_next_tokens`` after each SUBSEQUENT emission holds the
    just-emitted token — not a prefetched next token — and the
    MTP generator advances EXACTLY once per SUBSEQUENT call
    (not once for emit + once for prefetch).
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    class _CountingGen:
        def __init__(self):
            self._n = 0

        def __iter__(self):
            return self

        def __next__(self):
            self._n += 1
            return (3000 + self._n, mx.array([0.1 * self._n]), False)

        def close(self):
            pass

    counting_gen = _CountingGen()
    monkeypatch.setattr(_gen_mod, "mtp_generate_step", lambda *a, **kw: counting_gen)

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [9]
    request_stub = SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-9": request_stub},
        uid_to_request_id={9: "req-9"},
    )
    assert ok is True

    gb._next_tokens = mx.array([500], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    # Step 1 — FIRST-call, emits 500. Generator NOT touched.
    gb._step()
    assert int(gb._next_tokens[0].item()) == 500
    assert counting_gen._n == 0

    # Step 2 — SUBSEQUENT branch. Pulls one from generator (yields
    # 3001), emits 3001, syncs _next_tokens=3001.
    tokens, _ = gb._step()
    assert tokens == [3001]
    _val_after_step2 = int(gb._next_tokens[0].item())
    assert _val_after_step2 == 3001, (
        "codex round-I BLOCKING #2 regression: SUBSEQUENT branch did "
        f"NOT sync _next_tokens with the just-emitted token (got "
        f"{_val_after_step2}, expected 3001)."
    )
    assert counting_gen._n == 1, (
        f"codex round-J BLOCKING #2 regression: SUBSEQUENT branch "
        f"advanced the generator {counting_gen._n} steps ahead of "
        "the emission — a prefetch was reintroduced."
    )

    # Step 3 — SUBSEQUENT branch again. Pulls once, emits 3002.
    tokens, _ = gb._step()
    assert tokens == [3002]
    assert int(gb._next_tokens[0].item()) == 3002
    assert counting_gen._n == 2


def test_install_mtp_vendored_next_tokens_shape_survives_stop_iteration(
    monkeypatch,
):
    """Codex round-I BLOCKING #2 + round-J BLOCKING #3 regression
    guard.

    Round-J correctly flagged that swallowing a generator
    ``StopIteration`` inside a "prefetch" helper delays the
    terminal-raise. The no-prefetch design has no swallow: the
    generator is only consumed inside the SUBSEQUENT branch's
    queue-empty path, and any exception there terminal-raises
    IMMEDIATELY. Between FIRST-call emit and the SUBSEQUENT
    terminal-raise, ``_next_tokens`` must still be shape-coherent.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    class _OneShotGen:
        """Yields nothing — first ``next()`` raises StopIteration."""

        def __iter__(self):
            return self

        def __next__(self):
            raise StopIteration

        def close(self):
            pass

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", lambda *a, **kw: _OneShotGen())

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [13]
    request_stub = SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0))
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests={"req-13": request_stub},
        uid_to_request_id={13: "req-13"},
    )
    assert ok is True

    gb._next_tokens = mx.array([42], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    # Step 1 — FIRST-call, emits 42. No generator prefetch, so no
    # exception surfaces here. _next_tokens is a coherent-shape
    # placeholder (just-emitted token).
    tokens, _ = gb._step()
    assert tokens == [42]
    assert gb._next_tokens is not None
    assert gb._next_tokens.dtype == mx.uint32
    assert gb._next_tokens.shape == (1,)

    # Step 2 — SUBSEQUENT branch. queue empty, generator raises
    # StopIteration IMMEDIATELY. Terminal-raise fires with the
    # real error trace; no swallowing, no delay.
    try:
        gb._step()
    except RuntimeError as e:
        assert (
            "generator exhausted" in str(e).lower()
            or "before mlx-lm hit" in str(e).lower()
        )
        return
    raise AssertionError(
        "codex round-J BLOCKING #3 regression: SUBSEQUENT branch did "
        "NOT terminal-raise on generator StopIteration. Under the "
        "no-prefetch design there is no exception to swallow, and the "
        "raise must fire IMMEDIATELY on the very next _step() call."
    )


def test_apply_mtp_cli_model_type_reconciliation_promotes_eligibility_read():
    """Codex round-I BLOCKING #3 + round-K BLOCKING #2 regression
    guard.

    Reproduces the "CLI-thread config read fails silently, engine
    treats request as non-CLI-vetted, dispatch soft-skips" bug via
    the extracted production helper — NOT via an inline replay in
    the test body (round-K BLOCKING #2 correctly flagged that an
    inline replay lets the test pass even if the production code
    is deleted).

    Contract under test: ``_apply_mtp_cli_model_type_reconciliation``
    promotes the eligibility gate's ``model_type`` into
    ``scheduler_config.mtp_model_type`` when the pre-SchedulerConfig
    best-effort read had returned ``None``.
    """
    from rapid_mlx.cli import _apply_mtp_cli_model_type_reconciliation
    from rapid_mlx.scheduler import SchedulerConfig

    # Simulate the production shape: first read failed →
    # scheduler_config.mtp_model_type is None. Eligibility gate's
    # read succeeded and returned a valid Qwen MTP config.
    sc = SchedulerConfig(
        spec_decode="mtp",
        mtp_sidecar=None,
        mtp_model_type=None,
    )
    hf_cfg_eligibility = {"model_type": "qwen3_5", "mtp_num_hidden_layers": 1}

    _apply_mtp_cli_model_type_reconciliation(
        scheduler_config=sc,
        hf_cfg_eligibility=hf_cfg_eligibility,
        logger=None,
    )

    assert sc.mtp_model_type == "qwen3_5", (
        "codex round-I BLOCKING #3 regression: the reconciliation "
        "helper did NOT promote the eligibility read's model_type "
        f"into SchedulerConfig.mtp_model_type (got {sc.mtp_model_type!r}). "
        "Without this promotion the engine treats an operator's "
        "explicit --spec-decode mtp as non-CLI-vetted and soft-skips "
        "dispatch on any non-attached result."
    )


def test_apply_mtp_cli_model_type_reconciliation_hard_fails_when_model_type_missing(
    capsys,
):
    """Codex round-I BLOCKING #3 defensive branch.

    If ``detect_mtp_eligibility`` ever accepts a config that lacks a
    string ``model_type`` (theoretical, should be unreachable per
    the detector's own gates), the reconciliation helper MUST hard-
    fail rather than silently boot with
    ``scheduler_config.mtp_model_type=None`` — that's the exact
    silent-skip bug the whole reconciliation was designed to
    prevent.
    """
    from rapid_mlx.cli import _apply_mtp_cli_model_type_reconciliation
    from rapid_mlx.scheduler import SchedulerConfig

    sc = SchedulerConfig(spec_decode="mtp", mtp_model_type=None)

    # Config passed the eligibility gate but somehow lacks a string
    # model_type — the defensive branch.
    hf_cfg_broken = {"other_field": "value"}

    try:
        _apply_mtp_cli_model_type_reconciliation(
            scheduler_config=sc,
            hf_cfg_eligibility=hf_cfg_broken,
            logger=None,
        )
    except SystemExit as e:
        assert e.code == 2
        captured = capsys.readouterr()
        assert "eligibility passed" in captured.err
        return
    raise AssertionError(
        "codex round-I BLOCKING #3 defensive branch regression: the "
        "reconciliation helper did NOT sys.exit(2) when eligibility "
        "accepted a config but model_type couldn't be extracted. "
        f"scheduler_config.mtp_model_type={sc.mtp_model_type!r}."
    )


def test_apply_mtp_cli_model_type_reconciliation_prefers_eligibility_on_disagreement():
    """Codex round-I BLOCKING #3: when the earlier CLI-thread read
    disagreed with the eligibility read, the reconciliation MUST
    prefer the eligibility read — the eligibility gate is the
    source of truth for accept/reject decisions.
    """
    from rapid_mlx.cli import _apply_mtp_cli_model_type_reconciliation
    from rapid_mlx.scheduler import SchedulerConfig

    sc = SchedulerConfig(spec_decode="mtp", mtp_model_type="stale_value")
    hf_cfg_eligibility = {"model_type": "qwen3_5", "mtp_num_hidden_layers": 1}

    _apply_mtp_cli_model_type_reconciliation(
        scheduler_config=sc,
        hf_cfg_eligibility=hf_cfg_eligibility,
        logger=None,
    )
    assert sc.mtp_model_type == "qwen3_5", (
        "reconciliation helper did NOT prefer the eligibility read "
        f"on disagreement (kept {sc.mtp_model_type!r}). This regresses "
        "the round-I contract: on skew, the eligibility gate's read "
        "wins because it's what decided the accept/reject."
    )


def test_apply_mtp_cli_reconciliation_caps_qwen4_default_depth():
    from rapid_mlx.cli import _apply_mtp_cli_model_type_reconciliation
    from rapid_mlx.scheduler import SchedulerConfig

    sc = SchedulerConfig(spec_decode="mtp", mtp_max_k=3)
    _apply_mtp_cli_model_type_reconciliation(
        scheduler_config=sc,
        hf_cfg_eligibility={"model_type": "qwen4_exp", "mtp_num_hidden_layers": 1},
        logger=None,
        requested_depth=3,
        explicit_depth=False,
    )

    assert sc.mtp_model_type == "qwen4_exp"
    assert sc.mtp_max_k == 1


def test_apply_mtp_cli_reconciliation_accepts_explicit_qwen4_k2(monkeypatch):
    from rapid_mlx.cli import _apply_mtp_cli_model_type_reconciliation
    from rapid_mlx.scheduler import SchedulerConfig

    monkeypatch.setenv("RAPID_MLX_QSA_INDEXED_SPLITK", "")
    monkeypatch.delenv("RAPID_MLX_QSA_INDEXED_SPLITK", raising=False)
    sc = SchedulerConfig(spec_decode="mtp", mtp_max_k=2)
    _apply_mtp_cli_model_type_reconciliation(
        scheduler_config=sc,
        hf_cfg_eligibility={
            "model_type": "qwen4_exp",
            "mtp_num_hidden_layers": 1,
        },
        logger=None,
        requested_depth=2,
        explicit_depth=True,
    )

    assert sc.mtp_max_k == 2
    assert os.environ["RAPID_MLX_QSA_INDEXED_SPLITK"] == "1"


def test_apply_mtp_cli_reconciliation_preserves_qwen4_k2_kernel_opt_out(
    monkeypatch,
):
    from rapid_mlx.cli import _apply_mtp_cli_model_type_reconciliation
    from rapid_mlx.scheduler import SchedulerConfig

    monkeypatch.setenv("RAPID_MLX_QSA_INDEXED_SPLITK", "0")
    sc = SchedulerConfig(spec_decode="mtp", mtp_max_k=2)
    _apply_mtp_cli_model_type_reconciliation(
        scheduler_config=sc,
        hf_cfg_eligibility={
            "model_type": "qwen4_exp",
            "mtp_num_hidden_layers": 1,
        },
        logger=None,
        requested_depth=2,
        explicit_depth=True,
    )

    assert sc.mtp_max_k == 2
    assert os.environ["RAPID_MLX_QSA_INDEXED_SPLITK"] == "0"


def test_apply_mtp_cli_reconciliation_rejects_explicit_qwen4_k3(capsys):
    from rapid_mlx.cli import _apply_mtp_cli_model_type_reconciliation
    from rapid_mlx.scheduler import SchedulerConfig

    sc = SchedulerConfig(spec_decode="mtp", mtp_max_k=3)
    with pytest.raises(SystemExit, match="2"):
        _apply_mtp_cli_model_type_reconciliation(
            scheduler_config=sc,
            hf_cfg_eligibility={
                "model_type": "qwen4_exp",
                "mtp_num_hidden_layers": 1,
            },
            logger=None,
            requested_depth=3,
            explicit_depth=True,
        )

    assert "num_speculative_tokens in [1, 2]" in capsys.readouterr().err


def test_install_mtp_vendored_uid_reuse_clears_stale_state(monkeypatch):
    """Codex round-K BLOCKING #1 regression guard.

    mlx-lm reuses uid ints when a request completes and a new one
    joins the batch. Pre-round-K the wrapper's ``_state`` map was
    keyed on uid alone with NO request_id validation (unlike
    ``_disabled_uids`` which stores the owning request_id since
    round-E). Under uid reuse, the wrapper would resume the OLD
    request's generator on the NEW request's first _step call —
    a data corruption bug because the SUBSEQUENT branch pulls
    from the STALE generator (built for the old prompt +
    prompt_cache) and appends stale tokens to gb.tokens[0].

    Verify:
      1. Request A drives one FIRST-call emission and populates
         ``_state[uid=X]`` with request_id=req-A.
      2. Under uid reuse (uid=X → req-B without any
         ``_cleanup_uid``), the wrapper's uid-reuse gate MUST fire
         and treat the entry as stale: close the OLD generator,
         drop ``_state[uid=X]``, and re-enter the FIRST-call
         construction path for req-B.
      3. The new construction ATTEMPT happens (visible via ctor
         call count) — proving the reuse gate cleared the state
         rather than resuming the old generator.
    """
    from types import SimpleNamespace

    import mlx.core as mx

    from rapid_mlx.scheduler import _install_mtp_vendored
    from rapid_mlx.spec_decode.mtp import generator as _gen_mod

    class _FakeGen:
        def __init__(self, tag):
            self._n = 0
            self._tag = tag

        def __iter__(self):
            return self

        def __next__(self):
            self._n += 1
            # Encode the tag into the emitted token so the test can
            # tell which generator produced the token.
            return (10_000 + 100 * self._tag + self._n, mx.array([0.0]), False)

        def close(self):
            pass

    generators_built: list[int] = []

    def _tagged_ctor(*args, **kwargs):
        tag = len(generators_built) + 1
        generators_built.append(tag)
        return _FakeGen(tag)

    monkeypatch.setattr(_gen_mod, "mtp_generate_step", _tagged_ctor)

    batch_gen, gb = _make_batch_gen_with_gb()
    gb.uids = [77]
    uid_to_request_id: dict[int, str] = {77: "req-A"}
    requests: dict = {
        "req-A": SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.0)),
    }
    ok = _install_mtp_vendored(
        batch_gen,
        model=_StubModel(),
        requests=requests,
        uid_to_request_id=uid_to_request_id,
    )
    assert ok is True

    gb._next_tokens = mx.array([1000], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    # Step 1 for req-A — FIRST-call construction, generator #1
    # built. State populated with request_id=req-A.
    gb._step()
    assert len(generators_built) == 1, (
        f"expected exactly one generator built for req-A, got {generators_built!r}"
    )

    # Simulate mlx-lm's request completion + uid reuse: same uid,
    # new request_id. No _cleanup_uid call — this exactly mirrors
    # what happens between .filter(keep) removing req-A and
    # .extend(new_batch) adding req-B on the same uid.
    uid_to_request_id[77] = "req-B"
    requests["req-B"] = SimpleNamespace(
        sampling_params=SimpleNamespace(temperature=0.0)
    )
    gb._next_tokens = mx.array([2000], dtype=mx.uint32)
    gb._next_logprobs = [mx.array([0.0])]

    # Step 1 for req-B — the uid-reuse gate MUST fire, close the
    # OLD generator, and re-enter FIRST-call construction. A NEW
    # generator (#2) is built. If the round-K fix regressed, the
    # SUBSEQUENT branch of the wrapper would pull the next token
    # from the OLD generator (tag=1) and emit a stale token.
    tokens, _ = gb._step()
    assert len(generators_built) == 2, (
        "codex round-K BLOCKING #1 regression: uid reuse for a new "
        "request did NOT trigger fresh MTP construction. Generators "
        f"built: {generators_built!r}. The stale OLD generator "
        "would emit tokens from the previous request's context."
    )
    # The FIRST-call emission for req-B is the priming step's
    # sample (2000, which we set on gb._next_tokens above).
    assert tokens == [2000], (
        "req-B's FIRST-call did NOT emit the priming-step sample "
        f"(got {tokens!r}, expected [2000]). This suggests the "
        "wrapper resumed the OLD generator's queue / iteration state."
    )


def test_gather_kv_cache_dtype_inputs_reads_local_dir_config(tmp_path):
    """MTP eligibility must work for a LOCAL model directory served by path.

    Regression for the eligibility gate: ``_gather_kv_cache_dtype_inputs`` only
    resolved HF repo ids via ``try_to_load_from_cache``, so a local
    ``mlx_lm``-converted build (e.g. a freshly quantized ``-rapid`` model) came
    back with ``hf_cfg=None`` and MTP ``--speculative-config`` was rejected with
    "does not qualify". Fails on ``main`` (returns ``None``); passes once the
    local directory's ``config.json`` is read directly.
    """
    import json as _json

    from rapid_mlx.cli import _gather_kv_cache_dtype_inputs
    from rapid_mlx.spec_decode.mtp import MTPEligibility, detect_mtp_eligibility

    (tmp_path / "config.json").write_text(
        _json.dumps(
            {"model_type": "qwen3_5_moe", "text_config": {"mtp_num_hidden_layers": 1}}
        )
    )

    hf_cfg, _alias_meta = _gather_kv_cache_dtype_inputs(str(tmp_path))
    assert hf_cfg is not None, "local model dir config.json should be read directly"
    assert hf_cfg["text_config"]["mtp_num_hidden_layers"] == 1
    # And the resolved config must clear the MTP eligibility gate.
    assert detect_mtp_eligibility(hf_cfg) is not MTPEligibility.NONE


def test_start_llm_disk_stream_preserves_successful_loader_result(monkeypatch):
    """A successful supported disk-stream load crosses the diagnostic seam intact."""
    import asyncio

    from rapid_mlx import engine_core
    from rapid_mlx.engine import batched
    from rapid_mlx.runtime import cache
    from rapid_mlx.telemetry.model_events import serve_failure_subtype

    class StartupSeamReachedError(RuntimeError):
        pass

    loaded_model, loaded_tokenizer = object(), object()
    source = "/fake/immutable-snapshot"
    calls = []

    def load(*args):
        calls.append(args)
        return loaded_model, loaded_tokenizer, source

    def pin(engine, **kwargs):
        assert engine._model is loaded_model
        assert engine._tokenizer is loaded_tokenizer
        assert kwargs["checkpoint_source"] == source
        raise StartupSeamReachedError("post-load persistence identity")

    monkeypatch.setattr(engine_core, "_init_mlx_step_thread", lambda: None)
    monkeypatch.setattr(batched, "_load_lazy_and_install_disk_stream", load)
    monkeypatch.setattr(cache, "pin_prefix_cache_identity", pin)
    engine = object.__new__(batched.BatchedEngine)
    engine._model_name = "test-model"
    engine._trust_remote_code = False
    engine._scheduler_config = SimpleNamespace(spec_decode="none")
    engine._model_load_executor = None
    engine._enable_disk_stream = True
    engine._disk_stream_cache_gb = 1.0
    try:
        with pytest.raises(StartupSeamReachedError) as caught:
            asyncio.run(engine._start_llm())
        # A later startup operation must not inherit a successful load label.
        assert serve_failure_subtype(caught.value) == "runtime_error"
        assert calls == [("test-model", {"trust_remote_code": False}, 1.0, None)]
    finally:
        if engine._model_load_executor is not None:
            engine._model_load_executor.shutdown(wait=True)


@pytest.mark.parametrize("configured", ["mtp", "none"])
def test_scheduler_rejected_mtp_installer_is_ordinary_not_mixed(
    monkeypatch, configured
):
    """Exercise observer installation order through the actual scheduler seam."""
    import pytest

    pytest.importorskip("mlx.core")
    import rapid_mlx.scheduler as module
    from rapid_mlx.execution_reference import LoadReceipt, terminal_reference
    from rapid_mlx.request import SamplingParams

    request = SimpleNamespace()
    gb = SimpleNamespace(uids=[7], _step=lambda: ([11], [0.0]))
    bg = SimpleNamespace(_generation_batch=gb)
    monkeypatch.setattr(module, "BatchGenerator", lambda **kwargs: bg)
    monkeypatch.setattr(module, "make_sampler", lambda **kwargs: object())
    monkeypatch.setattr(module, "_install_mtp_vendored", lambda *a, **kw: False)
    monkeypatch.setattr(module, "_install_dense_sampler_fastpath", lambda bg: None)
    monkeypatch.setattr(
        "rapid_mlx.singleton_cache_fastpath.install_singleton_cache_fastpath",
        lambda: None,
    )
    compiled_calls = []

    def compiled_install(generator, model, *, model_name):
        compiled_calls.append(generator)
        generator._generation_batch._step = lambda: ([99], [0.0])

    monkeypatch.setattr(
        "rapid_mlx.compiled_decode.install_compiled_decode", compiled_install
    )
    scheduler = module.Scheduler.__new__(module.Scheduler)
    scheduler.model = object()
    scheduler.tokenizer = object()
    scheduler._get_stop_tokens = lambda: set()
    scheduler.memory_aware_cache = None
    scheduler.model_config = None
    scheduler.requests = {"request": request}
    scheduler.uid_to_request_id = {7: "request"}
    scheduler.uid_to_request_processors = {}
    scheduler._execution_load_receipt = LoadReceipt(
        "mlx-community/Qwen3.5-35B-A3B-8bit"
    )
    scheduler.config = SimpleNamespace(
        prefill_batch_size=1,
        completion_batch_size=1,
        prefill_step_size=1,
        spec_decode=configured,
        enable_suffix_decoding=False,
        kv_cache_quantization=False,
    )
    assert scheduler._create_batch_generator(SamplingParams(max_tokens=4)) is bg
    assert scheduler.spec_decode_runtime_method is None
    assert gb._step()[0] == ([99] if configured == "none" else [11])
    assert len(compiled_calls) == (1 if configured == "none" else 0)
    reference = terminal_reference(request, 1, runtime_method=None)
    assert reference["status"] == "known"
    assert reference["method"] == "none"
    assert reference["config_key"] == "none"


@pytest.mark.parametrize("cli_vetted_model_type", [None, "qwen3_5"])
def test_start_llm_serves_plain_decode_when_draft_attach_is_rejected(
    monkeypatch, caplog, cli_vetted_model_type
):
    """A rejected draft attach degrades to plain decode (#6098), for the
    direct config and for the CLI-vetted (alias default or explicit) one."""
    import asyncio

    from rapid_mlx import dense_decode_fusion, engine_core, execution_reference
    from rapid_mlx.engine import batched as _batched
    from rapid_mlx.scheduler import SchedulerConfig
    from rapid_mlx.utils import tokenizer as _tokenizer_mod

    requested = SchedulerConfig(
        spec_decode="mtp", mtp_model_type=cli_vetted_model_type, mtp_sidecar="org/draft"
    )
    engine = object.__new__(_batched.BatchedEngine)
    engine._model_name = "org/model"
    engine._scheduler_config = requested
    engine._gpu_memory_utilization = 0.90
    engine._stream_interval = 1
    for name in ("_model", "_tokenizer", "_engine", "_model_load_executor"):
        setattr(engine, name, None)
    for name in ("_profile_name", "_tool_logits_processor_factory"):
        setattr(engine, name, None)
    for name in ("_trust_remote_code", "_is_mllm", "_loaded", "_engine_started"):
        setattr(engine, name, False)
    for name in (
        "_force_hybrid",
        "_no_hybrid",
        "_force_spec_decode",
        "_no_spec_decode",
    ):
        setattr(engine, name, False)
    built = []

    class _FakeAsyncEngineCore:
        def __init__(self, *, model, tokenizer, config):
            built.append(config.scheduler_config)
            self.engine = SimpleNamespace(start=self._start, startup_fallback=None)

        async def _start(self, *, executor):
            return None

    monkeypatch.setattr(
        _tokenizer_mod,
        "load_model_with_fallback",
        lambda name, tokenizer_config=None, *, return_source=False: (
            object(),
            SimpleNamespace(eos_token_id=0),
            "snapshot",
        ),
    )
    monkeypatch.setattr(
        dense_decode_fusion, "install_dense_decode_fusion", lambda model, **kw: None
    )
    monkeypatch.setattr(
        _batched,
        "_run_dispatch_mtp_inject",
        lambda *a, **kw: _batched._DISPATCH_REJECTED,
    )
    monkeypatch.setattr(engine_core, "AsyncEngineCore", _FakeAsyncEngineCore)
    monkeypatch.setattr(
        execution_reference, "freeze_load_receipt", lambda *a, **kw: None
    )
    for name in ("_install_resolved_metal_budget", "_run_metal_admission_preflight"):
        monkeypatch.setattr(_batched.BatchedEngine, name, lambda self: None)
    monkeypatch.setattr(
        _batched.BatchedEngine, "_bind_prompt_host_cache", lambda self, core: None
    )
    assert engine.startup_fallback is None
    try:
        with caplog.at_level("WARNING"):
            asyncio.run(engine._start_llm())
    finally:
        engine._model_load_executor.shutdown(wait=True)

    assert engine._engine_started is True
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "draft was not attached" in warnings[0].getMessage()
    (served,) = built
    assert served is engine._scheduler_config is not requested
    assert (served.spec_decode, served.enable_mtp) == ("none", False)
    assert requested.spec_decode == "mtp"
    assert engine.startup_fallback == "draft_attach"
