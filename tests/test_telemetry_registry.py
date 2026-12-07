# SPDX-License-Identifier: Apache-2.0
"""Strict-validator contract for the telemetry v2 event registry.

Each test here guards ONE strictness rule and is written so that removing
the rule turns it red — that was verified by fault injection before merge,
not assumed. The registry itself is inspected separately in
``test_telemetry_registry_drift.py``.
"""

from __future__ import annotations

import json

import pytest

from rapid_mlx.telemetry import registry as reg


@pytest.fixture(autouse=True)
def _clear_log_ledger():
    """The debug log fires once per key per PROCESS; tests share one."""

    reg._reset_log_state_for_tests()
    yield
    reg._reset_log_state_for_tests()


def _served(**overrides):
    props = {
        "model": "qwen3.5-4b-4bit",
        "model_type": "llm",
        "auto_selected": True,
        "quant": "4bit",
    }
    props.update(overrides)
    return props


def _common(**overrides):
    props = {
        "app_version": "0.15.0",
        "surface": "cli",
        "os": "darwin",
        "os_version": "25.3",
        "arch": "arm64",
        "chip": "m3-max",
        "memory_gb": 64,
        "python_version": "3.12",
        "install_id": "6f1b1d3e-4a2b-4c9d-8e7f-0a1b2c3d4e5f",
        "session_id": "0a1b2c3d-4e5f-6071-8293-a4b5c6d7e8f9",
        "channel": "stable",
        "nth_model_served": 3,
        "days_since_first_run_bucket": "2-6",
    }
    props.update(overrides)
    return props


# ------------------------------------------------------------- packaging


def test_registry_loads_via_importlib_resources():
    """The wheel must carry events.json, not just the source tree."""

    raw = reg.registry_path().read_text(encoding="utf-8")
    parsed = json.loads(raw)
    assert parsed["registry_version"] == reg.registry_version() == 1
    assert parsed["events"]


def test_registry_load_ignores_underscore_prefixed_event_metadata(
    monkeypatch, tmp_path
):
    parsed = json.loads(reg.registry_path().read_text(encoding="utf-8"))
    parsed["events"]["_comment"] = "registry metadata, not an event"
    registry_file = tmp_path / "events.json"
    registry_file.write_text(json.dumps(parsed), encoding="utf-8")

    monkeypatch.setattr(reg, "registry_path", lambda: registry_file)
    reg.load_registry.cache_clear()
    try:
        loaded = reg.load_registry()
        assert loaded["events"]["_comment"] == "registry metadata, not an event"
        assert loaded["events"]["server_start_state"]["props"]["failure_stage"][
            "only_when"
        ] == {"state": ["failed"]}
    finally:
        reg.load_registry.cache_clear()


def test_release_one_event_set_is_present():
    assert reg.event_names() == frozenset(
        {
            "app_opened",
            "active_day",
            "finetune_completed",
            "server_start_state",
            "model_ref_checked",
            "model_pulled",
            "model_pull_failed",
            "model_served",
            "model_serve_failed",
            "model_imported",
            "model_import_failed",
            "capability_rejected",
            "inference_bucket_reached",
            "agent_configured",
            "agent_configure_failed",
            "onboarding_next_step_shown",
            "first_integration",
            "telemetry_opted_out",
            "telemetry_opted_in",
        }
    )


# ------------------------------------------------------------ strictness


def test_valid_event_passes_through_unchanged():
    assert reg.validate("model_served", _served()) == _served()


def test_unknown_event_is_dropped():
    assert reg.validate("model_teleported", {}) is None


def test_unknown_property_drops_the_whole_event():
    """NOT "strip the key and send the rest" — the whole event goes."""

    assert reg.validate("model_served", _served(prompt="hello")) is None


def test_missing_required_property_is_dropped():
    props = _served()
    del props["model_type"]
    assert reg.validate("model_served", props) is None


def test_optional_property_may_be_absent():
    assert reg.validate("model_serve_failed", {"error_class": "corrupt_weights"}) == {
        "error_class": "corrupt_weights"
    }


@pytest.mark.parametrize(
    "error_class",
    [
        "invalid_config",
        "tokenizer_load_failed",
        "incompatible_weights",
        "quantization_mismatch",
        "local_path_missing",
        "invalid_model_ref",
        "backend_load_failed",
        "unsupported_format",
    ],
)
def test_model_serve_failed_accepts_named_engine_start_errors(error_class):
    assert reg.validate("model_serve_failed", {"error_class": error_class}) == {
        "error_class": error_class
    }


def test_model_serve_failed_rejects_unknown_error_class():
    assert (
        reg.validate("model_serve_failed", {"error_class": "future_load_error"}) is None
    )


@pytest.mark.parametrize(
    "outcome",
    [
        "accepted",
        "declined",
        "no_answer",
        "interrupted",
        "non_interactive",
        "assume_yes",
        "no_installer",
        "managed_runtime",
        "broken_runtime",
    ],
)
def test_model_serve_failed_accepts_closed_extra_recovery(outcome):
    props = {
        "error_class": "missing_extra",
        "extra": "vision",
        "extra_recovery": outcome,
    }
    assert reg.validate("model_serve_failed", props) == props


def test_extra_recovery_is_rejected_outside_missing_extra():
    assert (
        reg.validate(
            "model_serve_failed",
            {"error_class": "other", "extra_recovery": "declined"},
        )
        is None
    )


def test_missing_extra_property_is_closed_and_conditional():
    assert reg.validate(
        "model_serve_failed",
        {"error_class": "missing_extra", "extra": "vision"},
    ) == {"error_class": "missing_extra", "extra": "vision"}
    assert (
        reg.validate(
            "model_serve_failed",
            {"error_class": "other", "extra": "vision"},
        )
        is None
    )
    assert (
        reg.validate(
            "model_serve_failed",
            {"error_class": "missing_extra", "extra": "embeddings"},
        )
        is None
    )


@pytest.mark.parametrize("state", ["attempted", "ready"])
def test_conditional_property_rejects_event_when_condition_is_false(state):
    assert (
        reg.validate(
            "server_start_state",
            {"state": state, "failure_stage": "bind"},
        )
        is None
    )


def test_previous_run_unterminated_is_attempted_only():
    assert reg.validate(
        "server_start_state",
        {"state": "attempted", "previous_run_unterminated": True},
    ) == {"state": "attempted", "previous_run_unterminated": True}
    assert (
        reg.validate(
            "server_start_state",
            {"state": "ready", "previous_run_unterminated": True},
        )
        is None
    )


@pytest.mark.parametrize("port_explicit", [False, True])
def test_port_explicit_is_failed_only(port_explicit):
    props = {
        "state": "failed",
        "failure_stage": "bind",
        "port_explicit": port_explicit,
    }
    assert reg.validate("server_start_state", props) == props
    for state in ("attempted", "ready"):
        assert (
            reg.validate(
                "server_start_state",
                {"state": state, "port_explicit": port_explicit},
            )
            is None
        )
    assert (
        reg.validate(
            "server_start_state",
            {
                "state": "failed",
                "failure_stage": "prepare",
                "port_explicit": port_explicit,
            },
        )
        is None
    )


def test_capability_rejected_accepts_closed_model_and_caller_context():
    props = {
        "capability": "image_input_unsupported",
        "model_type": "llm",
        "model": "qwen3.5-4b-4bit",
        "caller": "rapid-desktop",
    }
    assert reg.validate("capability_rejected", props) == props


@pytest.mark.parametrize(
    "capability", ["structured_output_unsupported", "context_length_exceeded"]
)
def test_capability_rejected_accepts_closed_reject_reason(capability):
    props = {
        "capability": capability,
        "model_type": "llm",
        "reject_reason": "other",
    }
    assert reg.validate("capability_rejected", props) == props


def test_capability_rejected_reason_only_when_supported_capability():
    props = {
        "capability": "image_input_unsupported",
        "model_type": "llm",
        "reject_reason": "other",
    }
    assert reg.validate("capability_rejected", props) is None


def test_capability_rejected_reason_is_closed_enum():
    props = {
        "capability": "context_length_exceeded",
        "model_type": "llm",
        "reject_reason": "some free-form reason",
    }
    assert reg.validate("capability_rejected", props) is None


def test_malformed_conditional_property_fails_closed():
    loaded = reg.load_registry()
    assert (
        reg._validate_props(
            {"stage": "bind"},
            {
                "stage": {
                    "kind": "enum",
                    "enum": "failure_stage",
                    "only_when": ["not-a-mapping"],
                }
            },
            loaded,
            "test",
            "test",
        )
        is None
    )


def test_out_of_enum_value_is_dropped():
    assert reg.validate("model_served", _served(model_type="telepathy")) is None


def test_wrong_type_is_dropped():
    assert reg.validate("model_served", _served(auto_selected="true")) is None
    assert reg.validate("model_served", _served(quant=4)) is None


def test_bool_is_not_accepted_where_an_int_is_declared():
    """``isinstance(True, int)`` is True in Python; the validator must not be."""

    assert reg.validate_common(_common(memory_gb=True)) is None


def test_int_range_is_enforced():
    assert reg.validate_common(_common(memory_gb=-1)) is None
    assert reg.validate_common(_common(memory_gb=999_999)) is None
    assert reg.validate_common(_common(memory_gb=0)) is not None


@pytest.mark.parametrize(
    "model",
    [
        "/Users/someone/models/secret",
        "~/models/secret",
        "org/name/extra",
        "my model",
        "a" * 200,
        "",
        "<unknown>",
    ],
)
def test_model_id_pattern_and_cap_are_enforced(model):
    assert reg.validate("model_served", _served(model=model)) is None


@pytest.mark.parametrize(
    "model",
    ["qwen3.5-4b-4bit", "mlx-community/Qwen3.5-4B-MLX-4bit", "<custom>", "<local>"],
)
def test_model_id_accepts_the_four_declared_shapes(model):
    assert reg.validate("model_served", _served(model=model)) is not None


def test_unknown_kind_fails_closed():
    """A malformed registry must reject, not wave the value through.

    ``_check_value`` is exercised directly because the shipped
    ``events.json`` (correctly) declares no such kind — the branch exists
    so that a future bad edit to the registry cannot open a hole.
    """

    loaded = reg.load_registry()
    assert reg._check_value({"kind": "freeform"}, "anything", loaded) is False
    assert reg._check_value({}, "anything", loaded) is False


def test_props_must_be_a_mapping():
    assert reg.validate("app_opened", ["model"]) is None  # type: ignore[arg-type]


def test_validate_never_raises_on_hostile_input():
    for props in ({"model": object()}, {object(): 1}, None):
        assert reg.validate("model_served", props) is None  # type: ignore[arg-type]


def test_count_bucket_values_round_trip():
    for bucket in ("1", "3_4", "1000_plus"):
        assert (
            reg.validate(
                "inference_bucket_reached",
                {
                    "model": "<custom>",
                    "endpoint": "/v1/chat/completions",
                    "caller": "claude-code",
                    "result": "failed",
                    "count_bucket": bucket,
                    "bucket_source": "crossed_now",
                },
            )
            is not None
        )
    assert (
        reg.validate(
            "inference_bucket_reached",
            {
                "model": "<custom>",
                "endpoint": "/v1/chat/completions",
                "caller": "claude-code",
                "result": "failed",
                "count_bucket": "3-4",
                "bucket_source": "crossed_now",
            },
        )
        is None
    )


# ---------------------------------------------------------- common props


def test_common_props_validate():
    assert reg.validate_common(_common()) == _common()


def test_python_version_is_optional_for_the_desktop_surface():
    props = _common(surface="desktop")
    del props["python_version"]
    assert reg.validate_common(props) is not None


def test_cohort_props_are_optional_when_the_store_cannot_answer():
    """The two cohort stamps are optional on purpose: a read-only HOME,
    a locked or corrupt database means the store cannot answer, and
    dropping EVERY event over it would blind telemetry on exactly the
    machines having trouble. Absence must validate — analysts read it
    as "unknown", never as 0 / first day."""

    props = _common()
    del props["nth_model_served"]
    del props["days_since_first_run_bucket"]
    accepted = reg.validate_common(props)
    assert accepted is not None
    assert "nth_model_served" not in accepted
    assert "days_since_first_run_bucket" not in accepted


def test_non_uuid_install_id_is_dropped():
    assert reg.validate_common(_common(install_id="not-a-uuid")) is None


def test_unknown_common_property_drops_the_envelope():
    """``country`` is exactly what design D6 removed; it must not sneak back."""

    assert reg.validate_common(_common(country="US")) is None


def test_bad_version_strings_are_dropped():
    for bad in ("0.15", "0.15.0-dirty", "v0.15.0", "x" * 40):
        assert reg.validate_common(_common(app_version=bad)) is None


# ------------------------------------------------------------- log guard


def test_rejection_logs_at_most_once_per_event_name(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(
        "rapid_mlx.telemetry.debug_log._log", lambda msg: seen.append(msg)
    )
    monkeypatch.setenv("RAPID_MLX_TELEMETRY_DEBUG", "1")
    for _ in range(50):
        assert reg.validate("model_served", _served(model_type="nope")) is None
    assert len(seen) == 1


@pytest.mark.parametrize("value", ("1", "true", "YES"))
def test_v2_debug_log_writes_only_when_enabled(monkeypatch, capsys, value):
    from rapid_mlx.telemetry import debug_log

    monkeypatch.setenv(debug_log.DEBUG_ENV, value)
    assert debug_log.debug_enabled() is True
    debug_log._log("hello")
    assert capsys.readouterr().err == "[telemetry] hello\n"


@pytest.mark.parametrize("value", ("", "0", "false", "no", "off"))
def test_v2_debug_log_is_silent_when_disabled(monkeypatch, capsys, value):
    from rapid_mlx.telemetry import debug_log

    monkeypatch.setenv(debug_log.DEBUG_ENV, value)
    assert debug_log.debug_enabled() is False
    debug_log._log("hello")
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("command", ["chat", "run", "serve", "bare", "help", "other"])
def test_app_opened_accepts_closed_command(command):
    assert reg.validate("app_opened", {"command": command}) == {"command": command}


def test_app_opened_command_is_optional_and_closed():
    assert reg.validate("app_opened", {}) == {}
    assert reg.validate("app_opened", {"command": "chat qwen3.5-4b-4bit"}) is None
    assert reg.validate("app_opened", {"command": "/Users/me/model"}) is None


def test_app_opened_desktop_trigger_is_optional_and_closed():
    assert reg.validate("app_opened", {}) == {}
    assert reg.validate("app_opened", {"command": "serve"}) == {"command": "serve"}
    for trigger in ("launch", "day_rollover"):
        assert reg.validate("app_opened", {"trigger": trigger}) == {"trigger": trigger}
    assert reg.validate("app_opened", {"trigger": "mouse contents"}) is None
    assert reg.validate("app_opened", {"trigger": 1}) is None


@pytest.mark.parametrize("state", ["ready", "not_running", "unchecked"])
def test_agent_configuration_server_state_is_closed(state):
    props = {"agent": "opencode", "server_state": state}
    assert reg.validate("agent_configured", props) == props
    assert (
        reg.validate(
            "agent_configured", {**props, "server_state": "http://private-host"}
        )
        is None
    )


@pytest.mark.parametrize(
    "value", ["https://private.example/org/repo", "private/path", "arbitrary"]
)
def test_pull_failure_subtype_rejects_free_text(value):
    assert (
        reg.validate(
            "model_pull_failed", {"error_class": "other", "failure_subtype": value}
        )
        is None
    )


def test_agent_configuration_accepts_incompatible_config_reason():
    props = {"agent": "opencode", "error_class": "config_incompatible"}
    assert reg.validate("agent_configure_failed", props) == props


def test_pull_failure_subtype_only_when_other():
    assert (
        reg.validate(
            "model_pull_failed",
            {"error_class": "network", "failure_subtype": "unknown"},
        )
        is None
    )
