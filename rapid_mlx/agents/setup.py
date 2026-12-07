# SPDX-License-Identifier: Apache-2.0
"""Safe plan/apply flow for first-class agent integrations."""

from __future__ import annotations

import difflib
import email.message
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rapid_mlx.agents.chat_models import (
    NonChatModelError,
    non_chat_kind,
    preferred_model,
)
from rapid_mlx.agents.config_merge import (
    deep_merge,
    is_id_list,
    merge_by_id,
    merge_patch_layers,
)
from rapid_mlx.agents.server_hint import (
    ServerNotRunningError,
    is_connection_refused,
    is_local_base_url,
)
from rapid_mlx.agents.telemetry import (
    track_agent_configure_failed,
)
from rapid_mlx.launch import _common as launch_common
from rapid_mlx.launch import _ownership as launch_ownership
from rapid_mlx.launch import claude_code, cline, continue_dev

if TYPE_CHECKING:
    from rapid_mlx.agents.server_discovery import Endpoint


# Agents whose ``--setup`` goes through the plan/apply flow below: an exact
# diff preview, consent (or --yes), a timestamped backup of the existing file
# and an atomic write. Every CLI entry point routes on this one set.
FIRST_CLASS_SETUP_AGENTS = frozenset(
    {"claude-code", "cline", "continue", "deepseek-harness", "pi", "qwen-code"}
)


class ServerNoModelsError(RuntimeError):
    """The server answered but has not advertised any model yet."""


class ModelNotAdvertisedError(RuntimeError):
    """The server answered but not with the requested model."""


class ServerReadinessError(RuntimeError):
    """A failed readiness probe with a privacy-safe telemetry cause."""

    def __init__(self, message: str, cause: str = "other") -> None:
        super().__init__(message)
        self.cause = cause


class ServerLoadingError(ServerReadinessError):
    """The startup health probe returned HTTP 503 while loading."""


class ServerAuthenticationError(ServerReadinessError):
    """The endpoint rejected the caller's credentials."""


@dataclass(frozen=True)
class SetupPlan:
    agent: str
    display_name: str
    path: Path
    # A mapping for every JSON/mapping plan; a top-level LIST of Cordis patch
    # layers for the dsh plan (dsh >= 0.2 patch files are lists, #4040).
    before: dict[str, Any] | list[Any]
    after: dict[str, Any] | list[Any]
    base_url: str
    model: str
    format: str = "json"
    credentials_path: Path | None = None
    credentials_before: dict[str, Any] | None = None
    credentials_after: dict[str, Any] | None = None
    # A source file the plan reads but never writes (Continue's config.json
    # when config.yaml is first created from it); re-checked before applying.
    migrated_from: Path | None = None
    migrated_from_before: dict[str, Any] | None = None
    notes: tuple[str, ...] = ()

    @property
    def changed(self) -> bool:
        return self.before != self.after or (
            self.credentials_path is not None
            and self.credentials_before != self.credentials_after
        )

    def diff(self) -> str:
        if self.agent == "continue" and isinstance(self.after, dict):
            # Migrated or patched Continue configs can hold real keys for
            # other providers; the preview hides them like Claude's.
            diff = launch_common.unified_diff(
                _serialize(launch_common.redact_secrets(self.before), "yaml")
                if self.before
                else "",
                _serialize(launch_common.redact_secrets(self.after), "yaml"),
                self.path,
            )
            return "\n".join([diff, *(f"  Note: {note}" for note in self.notes)])
        before_data = self.before
        after_data = self.after
        if self.agent in {"cline", "pi", "qwen-code"}:
            # Preserved provider credentials belong in the file, never in
            # the preview printed before consent or during a dry run.
            before_data = launch_common.redact_secrets(self.before)
            after_data = launch_common.redact_secrets(self.after)
        secret_changed = False
        if (
            self.agent == "claude-code"
            and isinstance(self.before, dict)
            and isinstance(self.after, dict)
        ):
            # A keyed local server needs the real bearer in Claude's settings,
            # but the setup preview must never print it or an existing token.
            def hidden(data: dict[str, Any]) -> dict[str, Any]:
                result = dict(data)
                env = dict(result.get("env", {}))
                visible_fields = {
                    "ANTHROPIC_BASE_URL",
                    "ANTHROPIC_MODEL",
                    "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
                    "CLAUDE_CODE_AUTO_MODE_SERVER",
                }
                for name in env:
                    if name not in visible_fields and env[name]:
                        env[name] = "<redacted>"
                result["env"] = env
                return result

            before_data = hidden(self.before)
            after_data = hidden(self.after)
            secret_changed = any(
                self.before.get("env", {}).get(name)
                != self.after.get("env", {}).get(name)
                for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
            )
        before = _serialize(before_data, self.format)
        after = _serialize(after_data, self.format)
        primary = "\n".join(
            difflib.unified_diff(
                before.splitlines(),
                after.splitlines(),
                fromfile=str(self.path),
                tofile=str(self.path) + " (proposed)",
                lineterm="",
            )
        )
        if secret_changed:
            primary = "\n".join(
                part
                for part in (
                    primary,
                    "  Claude credentials will be updated (values hidden).",
                )
                if part
            )
        if self.credentials_path is None or self.credentials_after is None:
            return primary
        # DSH's credential store may contain real keys for unrelated remote
        # providers.  A setup preview must never echo those secrets.  Show
        # only the presence/absence of the one Rapid-managed key.
        managed_key = "RAPID_MLX_API_KEY"
        credentials_before = (
            {managed_key: "<configured; preserved>"}
            if managed_key in (self.credentials_before or {})
            else {}
        )
        credentials_after = (
            {managed_key: "<configured; preserved>"}
            if managed_key in (self.credentials_before or {})
            else {managed_key: "not-needed"}
        )
        credentials = "\n".join(
            difflib.unified_diff(
                _serialize(credentials_before, "yaml").splitlines(),
                _serialize(credentials_after, "yaml").splitlines(),
                fromfile=str(self.credentials_path),
                tofile=str(self.credentials_path) + " (proposed)",
                lineterm="",
            )
        )
        return "\n".join(part for part in (primary, credentials) if part)


def _serialize(data: dict[str, Any] | list[Any], format: str) -> str:
    if format == "yaml":
        import yaml

        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True).rstrip()
    return json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True)


def _load_yaml_mapping(
    path: Path, agent: str | None = None, *, emit_telemetry: bool = True
) -> dict[str, Any]:
    import yaml

    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        return {}
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        if emit_telemetry:
            track_agent_configure_failed("config_invalid", agent)
        raise
    if not isinstance(value, dict):
        if emit_telemetry:
            track_agent_configure_failed("config_invalid", agent)
        raise ValueError(f"{path} must contain a YAML mapping")
    return value


def _load_patch_layers(
    path: Path, agent: str | None = None, *, emit_telemetry: bool = True
) -> list[Any]:
    """Load a Cordis patch-layer file — a top-level YAML list of ``{id, config}``.

    dsh's own parser rejects anything else ("must be a top-level YAML array of
    loader patch entries"), so a stray mapping is reported as invalid config
    rather than silently swallowed into an empty merge.
    """
    import yaml

    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        return []
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        if emit_telemetry:
            track_agent_configure_failed("config_invalid", agent)
        raise
    if not isinstance(value, list):
        if emit_telemetry:
            track_agent_configure_failed("config_invalid", agent)
        raise ValueError(f"{path} must contain a YAML list of patch layers")
    return value


def _dsh_patch_path() -> Path:
    """dsh's home-level Cordis patch layer: ``$DSH_HOME/cordis.patch.yml``.

    dsh 0.2 composes each profile boot from patch layers: bundle patches, the
    per-profile ``cordis.patch.yml``, the home-level
    ``$DSH_HOME/cordis.patch.yml`` (machine-local preferences that apply to
    every profile, verified in @deepseek-ai/dsh-app-boot's
    ``readProfilePatches``), then ``--patch`` overlays. Writing there means a
    plain ``dsh --profile headless '<task>'`` picks the provider up with no
    extra flags. dsh 0.1.x instead read ``$DSH_HOME/settings.yaml``, which
    0.2.x ignores — that move is exactly what issue #4040 tracks.
    """
    configured = os.environ.get("DSH_HOME", "").strip()
    root = Path(configured).expanduser() if configured else Path.home() / ".dsh"
    return root / "cordis.patch.yml"


def _pi_profile() -> Any:
    from rapid_mlx.agents import get_profile

    profile = get_profile("pi")
    assert profile is not None, "the pi profile ships with rapid-mlx"
    return profile


def _qwen_code_profile() -> Any:
    from rapid_mlx.agents import get_profile

    profile = get_profile("qwen-code")
    assert profile is not None, "the qwen-code profile ships with rapid-mlx"
    return profile


def _qwen_code_settings_path(agent_version: str | None = None) -> Path:
    """Qwen Code's settings file, resolved like the generic setup writer.

    A profile in ``~/.rapid-mlx/agents`` may shadow the shipped one. This flow
    merges a JSON settings file, so a shadowing profile of any other shape is
    refused here rather than crashing further down.
    """
    from rapid_mlx.agents.adapter import _resolve_config_path

    cfg = _qwen_code_profile().get_config_for_version(agent_version)
    if (
        cfg.type != "json"
        or not (isinstance(cfg.path, str) and cfg.path)
        or not (isinstance(cfg.template, str) and cfg.template)
    ):
        raise ValueError(
            "the installed qwen-code profile does not describe a JSON settings "
            "file; fix or remove its override in ~/.rapid-mlx/agents"
        )
    try:
        return _resolve_config_path(cfg).resolve()
    except RuntimeError as exc:  # a symlink loop, before Python 3.13
        raise ValueError(f"cannot resolve the Qwen Code settings path: {exc}") from exc


def _pi_models_path() -> Path:
    """pi's ``<agent-dir>/models.json``, honouring ``PI_CODING_AGENT_DIR``.

    Resolved through the same helper the generic writer uses, so the
    relocation contract lives in one place (the profile's ``home_env``).
    The path is fully resolved: a ``models.json`` symlinked into a dotfiles
    repo is read, backed up and atomically replaced at its real target, so
    the rename never swaps the link itself for a disconnected file (the
    generic writer resolves symlinks the same way).
    """
    from rapid_mlx.agents.adapter import _resolve_config_path

    return _resolve_config_path(_pi_profile().get_config_for_version(None)).resolve()


def _atomic_write_secure_text(path: Path, text: str) -> None:
    """Atomically publish owner-only text beside a potentially secret config."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".new", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def build_setup_plan(
    agent: str,
    base_url: str,
    model: str,
    context_length: int | None = None,
    supports_reasoning: bool | None = None,
    *,
    emit_telemetry: bool = True,
    agent_version: str | None = None,
) -> SetupPlan:
    """Build a side-effect-free setup plan for a supported client."""
    from .context_budget import agent_context_budget, context_fallback

    if context_length is None and agent in {
        "claude",
        "claude-code",
        "dsh",
        "deepseek-harness",
        "pi",
        "qwen-code",
    }:
        context_length = agent_context_budget(agent, base_url, model)
    if agent == "cline":
        path = cline.current_config_path()
        assert path is not None
        path = path.resolve()
        try:
            cline_before = cline.load_providers(path)
        except ValueError:
            if emit_telemetry:
                track_agent_configure_failed("config_invalid", agent)
            raise
        cline_after = cline.patched_config(
            cline_before,
            base_url,
            model,
            api_key=os.environ.get("RAPID_MLX_API_KEY") or "sk-noop",
        )
        return SetupPlan(
            "cline", "Cline", path, cline_before, cline_after, base_url, model
        )
    if agent in {"claude", "claude-code"}:
        path = claude_code.current_config_path()
        assert path is not None
        # The union annotation is the contract: only the dsh plan carries a
        # patch-layer list; every other flow is a mapping.
        loaded: dict[str, Any] = launch_common.load_json_lenient(path)
        before: dict[str, Any] | list[Any] = loaded
        after: dict[str, Any] | list[Any] = claude_code.patched_config(
            loaded,
            base_url,
            model,
            api_key=os.environ.get("RAPID_MLX_API_KEY") or "sk-noop",
            context_length=context_length,
        )
        return SetupPlan(
            "claude-code", "Claude Code", path, before, after, base_url, model
        )
    if agent in {"continue", "continue-dev"}:
        # Continue reads config.yaml (the cn CLI reads nothing else). A plan
        # that creates it from a populated config.json carries the converted
        # JSON settings over and leaves config.json itself untouched.
        try:
            continue_plan = continue_dev.build_plan(
                base_url,
                model,
                api_key=os.environ.get("RAPID_MLX_API_KEY") or "sk-noop",
            )
        except ValueError:
            if emit_telemetry:
                track_agent_configure_failed("config_invalid", "continue")
            raise
        return SetupPlan(
            "continue",
            "Continue.dev",
            continue_plan.path,
            continue_plan.before,
            continue_plan.after,
            base_url,
            model,
            "yaml",
            migrated_from=continue_plan.migrated_from,
            migrated_from_before=continue_plan.migrated_from_before,
            notes=continue_plan.notes,
        )
    if agent in {"deepseek-harness", "dsh"}:
        # Resolve each managed file independently before backup + atomic
        # replace so dotfile-managed symlinks survive.  Keep the logical DSH
        # home for locating credentials: cordis.patch.yml may point into an
        # unrelated repository whose parent is not DSH_HOME.
        logical_path = _dsh_patch_path()
        path = logical_path.resolve()
        before = _load_patch_layers(
            path, "deepseek-harness", emit_telemetry=emit_telemetry
        )
        credentials_path = (logical_path.parent / ".credentials.yaml").resolve()
        credentials_before = _load_yaml_mapping(
            credentials_path,
            "deepseek-harness",
            emit_telemetry=emit_telemetry,
        )
        context = context_length or context_fallback(agent)
        # Report the model's ACTUAL reasoning capability rather than
        # asserting the graded ladder for everything we serve.
        #
        # Harness renders a reasoning-effort control from this block, so a
        # model with no reasoning parser used to get an off/low/medium/high
        # selector that changed nothing the user could observe. pi-ai
        # accepts ``reasoningEfforts: false`` for exactly this case
        # ("set false for a non-reasoning model").
        #
        # Only a definite ``False`` downgrades. ``None`` means we could not
        # find out (server unreachable, model not listed, or a rapid-mlx too
        # old to report the field), and silently deleting a working control
        # on a guess is worse than the cosmetic over-claim this fixes — see
        # ``fetch_reasoning_support`` for why the three states are kept apart.
        reasoning_capable = supports_reasoning is not False
        model_entry: dict[str, Any] = {
            "id": model,
            "name": f"{model} (Rapid-MLX)",
            "contextWindow": context,
            "maxTokens": 8192,
            "reasoningEfforts": (
                {
                    "off": "none",
                    "low": "low",
                    "medium": "medium",
                    "high": "high",
                }
                if reasoning_capable
                else False
            ),
        }
        # Cordis patch layers, in dsh's composition order. The verified dsh
        # 0.2 contract (issues #4040, harness-lab 2026-10-02): the same
        # provider block the old settings.yaml carried, expressed as a
        # top-level patch-layer list — a mapping there fails dsh's parser
        # ("must be a top-level YAML array of loader patch entries").
        patch: list[dict[str, Any]] = [
            {
                "id": "llm-pi-ai",
                "config": {
                    "providers": {
                        "rapid-mlx": {
                            "displayName": "Rapid-MLX Local",
                            "apiKeyEnv": "RAPID_MLX_API_KEY",
                            "api": "openai-completions",
                            "baseURL": base_url.rstrip("/"),
                            "defaultContextWindow": context,
                            "defaultMaxTokens": 8192,
                            "compat": {"supportsReasoningEffort": reasoning_capable},
                            "models": [model_entry],
                        }
                    }
                },
            },
            {
                "id": "agent-default-model",
                "config": {"provider": "rapid-mlx", "model": model},
            },
        ]
        credentials_after = dict(credentials_before)
        credentials_after.setdefault("RAPID_MLX_API_KEY", "not-needed")
        return SetupPlan(
            "deepseek-harness",
            "DeepSeek Harness",
            path,
            before,
            merge_patch_layers(before, patch),
            base_url,
            model,
            "yaml",
            credentials_path,
            credentials_before,
            credentials_after,
        )
    if agent == "pi":
        path = _pi_models_path()
        try:
            loaded_pi = launch_common.load_json_lenient(path)
            if not isinstance(loaded_pi, dict):
                raise ValueError("the root must be a JSON object")
            providers = loaded_pi.get("providers", {})
            if not isinstance(providers, dict):
                raise ValueError("`providers` must be a JSON object")
            provider = providers.get("rapid-mlx", {})
            if not isinstance(provider, dict):
                raise ValueError("`providers.rapid-mlx` must be a JSON object")
            if not isinstance(provider.get("models", []), list):
                raise ValueError("`providers.rapid-mlx.models` must be a JSON array")
        except (ValueError, RecursionError) as exc:
            if emit_telemetry:
                track_agent_configure_failed("config_invalid", "pi")
            raise ValueError(
                f"Cannot merge {path}: {exc}. Correct the indicated entry in "
                "the UTF-8 JSON file and rerun --setup."
            ) from exc
        # Render the shipped profile template so the plan and the profile can
        # never drift; merge so the user's other providers AND their other
        # models under providers.rapid-mlx survive (models merge by ``id``).
        template = json.loads(
            _pi_profile().render_config(base_url, model, context_length=context_length)
        )
        return SetupPlan(
            "pi",
            "Pi Coding Agent",
            path,
            loaded_pi,
            deep_merge(loaded_pi, template),
            base_url,
            model,
        )
    if agent == "qwen-code":
        path = _qwen_code_settings_path(agent_version)
        try:
            loaded_qwen = launch_common.load_json_lenient(path)
        except OSError:
            if emit_telemetry:
                track_agent_configure_failed("other", "qwen-code")
            raise
        except (ValueError, RecursionError) as exc:
            # Undecodable bytes and pathological nesting are refused like any
            # other file we cannot round-trip, never surfaced as a traceback.
            if emit_telemetry:
                track_agent_configure_failed("config_invalid", "qwen-code")
            raise ValueError(f"{path} is not valid JSON: {exc}") from exc
        if not isinstance(loaded_qwen, dict):
            if emit_telemetry:
                track_agent_configure_failed("config_invalid", "qwen-code")
            raise ValueError(f"{path} must contain a JSON object")
        profile = _qwen_code_profile()
        template = json.loads(
            profile.render_config(
                base_url, model, agent_version, context_length=context_length
            )
        )
        incoming_providers = (
            template.get("modelProviders") if isinstance(template, dict) else None
        )
        incoming_openai: Any = (
            incoming_providers.get("openai")
            if isinstance(incoming_providers, dict)
            else None
        )
        if not is_id_list(incoming_openai):
            raise ValueError(
                "the installed qwen-code profile template must define "
                "modelProviders.openai entries with an id"
            )
        after = deep_merge(loaded_qwen, template)

        # ``modelProviders.openai`` is an id-keyed registry shared with the
        # user's other OpenAI-compatible endpoints. Generic setup replaces
        # lists, so preserve existing entries and update only our model id.
        existing_providers = loaded_qwen.get("modelProviders")
        existing_openai = (
            existing_providers.get("openai")
            if isinstance(existing_providers, dict)
            else None
        )
        if isinstance(existing_openai, list):
            after["modelProviders"]["openai"] = merge_by_id(
                existing_openai, incoming_openai
            )
        return SetupPlan(
            "qwen-code",
            "Qwen Code",
            path,
            loaded_qwen,
            after,
            base_url,
            model,
        )
    # Reserved for defensive callers. The CLIs only route
    # FIRST_CLASS_SETUP_AGENTS here, so this outcome is currently unreachable.
    if emit_telemetry:
        track_agent_configure_failed("no_safe_setup_flow", agent)
    raise ValueError(f"{agent} does not have a first-class safe setup flow")


def apply_setup_plan(plan: SetupPlan) -> Path:
    """Apply an owned-adapter plan under its read/compare/write operation lock."""
    if plan.agent in {"cline", "continue", "pi"}:
        # Generated plans already resolve paths; normalize direct callers too.
        plan = replace(plan, path=plan.path.resolve())
        with launch_ownership.locked(plan.path):
            return _apply_setup_plan(plan)
    return _apply_setup_plan(plan)


def _apply_setup_plan(plan: SetupPlan) -> Path:
    """Back up the existing config and atomically apply an unchanged plan."""
    # Re-read to prevent overwriting an edit made between preview and consent.
    # The shape check on ``after`` picks the loader: a patch-layer plan (dsh)
    # re-reads a top-level list, everything else a mapping / JSON object.
    if plan.agent == "continue":
        try:
            current: Any = continue_dev.load_yaml_config(plan.path)
        except ValueError as exc:
            track_agent_configure_failed("config_changed", plan.agent)
            raise RuntimeError(
                f"{plan.path} changed after preview; re-run --setup"
            ) from exc
    elif plan.format == "yaml" and isinstance(plan.after, list):
        current = _load_patch_layers(plan.path, plan.agent)
    elif plan.format == "yaml":
        current = _load_yaml_mapping(plan.path, plan.agent)
    else:
        try:
            current = launch_common.load_json_lenient(plan.path)
        except (ValueError, RecursionError) as exc:
            # The plan was built from a readable file, so one that no longer
            # parses was edited after the preview.
            track_agent_configure_failed("config_changed", plan.agent)
            raise RuntimeError(
                f"{plan.path} changed after preview; re-run --setup"
            ) from exc
    if current != plan.before:
        track_agent_configure_failed("config_changed", plan.agent)
        raise RuntimeError(f"{plan.path} changed after preview; re-run --setup")
    if plan.migrated_from is not None:
        try:
            source_current: Any = continue_dev.load_legacy_config(plan.migrated_from)
        except (OSError, ValueError):
            # Unreadable now (e.g. a half-saved edit): it changed after preview.
            source_current = None
        if source_current != plan.migrated_from_before:
            track_agent_configure_failed("config_changed", plan.agent)
            raise RuntimeError(
                f"{plan.migrated_from} changed after preview; re-run --setup"
            )
    if plan.credentials_path is not None:
        credentials_current = _load_yaml_mapping(plan.credentials_path, plan.agent)
        if credentials_current != (plan.credentials_before or {}):
            track_agent_configure_failed("config_changed", plan.agent)
            raise RuntimeError(
                f"{plan.credentials_path} changed after preview; re-run --setup"
            )
    # SetupPlan.changed includes credential deltas, so independent credential
    # updates still run even when the adapter configuration itself is unchanged.
    if plan.agent in {"cline", "continue", "pi"} and not plan.changed:
        return plan.path
    try:
        if plan.agent in {"continue", "pi"}:
            launch_common.require_config_writable(plan.path)
        launch_common.backup_existing(plan.path)
        if plan.credentials_path is not None and plan.credentials_after is not None:
            launch_common.backup_existing(plan.credentials_path)
            # Publish the harmless loopback sentinel first.  If the later settings
            # write fails, DSH retains its prior provider selection; the reverse
            # order would leave a newly-selected Rapid route unable to authenticate.
            _atomic_write_secure_text(
                plan.credentials_path,
                _serialize(plan.credentials_after, "yaml") + "\n",
            )
        if plan.agent == "cline" or (
            plan.agent == "continue" and plan.format == "yaml"
        ):
            if plan.before != plan.after:
                assert isinstance(plan.after, dict)
                write_owned = (
                    cline.write_owned_config
                    if plan.agent == "cline"
                    else continue_dev.write_owned_config
                )
                write_owned(plan.path, plan.after)
        elif plan.format == "yaml":
            _atomic_write_secure_text(plan.path, _serialize(plan.after, "yaml") + "\n")
        else:
            launch_common.atomic_write_json(plan.path, plan.after)
    except BaseException as exc:
        if isinstance(exc, OSError):
            track_agent_configure_failed("config_write_failed", plan.agent)
        raise
    return plan.path


def verify_server(
    base_url: str,
    expected_model: str,
    timeout: float = 2.0,
    *,
    agent: str,
    track_failure: bool = True,
) -> str:
    """Verify health and model discovery without performing inference.

    Raises :class:`ServerNotRunningError` (a ``RuntimeError``, not tracked here)
    when a local server refuses the connection; every other failure, including
    a refused remote endpoint, is tracked.
    """
    root = base_url.rstrip("/").removesuffix("/v1")
    checking_health = True
    try:
        with urllib.request.urlopen(f"{root}/health", timeout=timeout) as response:
            if response.status != 200:
                raise urllib.error.HTTPError(
                    f"{root}/health",
                    response.status,
                    "health check failed",
                    email.message.Message(),
                    None,
                )
            # /health is liveness and may return 200 before readiness.
            # Older servers omit ready; retain their health+models contract.
            try:
                health = json.loads(response.read())
            except (ValueError, AttributeError):
                health = {}
            if isinstance(health, dict) and health.get("ready") is False:
                if track_failure:
                    track_agent_configure_failed(
                        "server_not_ready", agent, "model_not_loaded"
                    )
                raise ServerLoadingError(
                    f"server is still loading at {root}", "model_not_loaded"
                )
        checking_health = False
        from rapid_mlx.http_auth import model_probe_request

        request = model_probe_request(f"{root}/v1")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        cause = (
            "model_not_loaded"
            if checking_health and exc.code == 503
            else "http_auth"
            if exc.code in (401, 403)
            else "http_error"
        )
        if track_failure:
            track_agent_configure_failed("server_not_ready", agent, cause)
        if checking_health and exc.code == 503:
            raise ServerLoadingError(
                f"health returned HTTP 503 at {root}", cause
            ) from exc
        if exc.code in (401, 403):
            raise ServerAuthenticationError(
                f"server authentication failed at {root}: HTTP {exc.code}; "
                "check RAPID_MLX_API_KEY",
                cause,
            ) from exc
        raise ServerReadinessError(
            f"server is not ready at {root}: HTTP {exc.code}", cause
        ) from exc
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        if is_connection_refused(exc) and is_local_base_url(base_url):
            # Nothing is listening yet. Whether that is a failure depends on
            # the caller (a config saved for a not-yet-started server is a
            # normal first-run order), so the caller owns the telemetry.
            raise ServerNotRunningError(f"no server is running at {root}") from exc
        reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        cause = (
            "remote_unreachable"
            if not is_local_base_url(base_url)
            and isinstance(exc, (urllib.error.URLError, OSError))
            else "startup_timeout"
            if isinstance(reason, TimeoutError)
            else "other"
        )
        if track_failure:
            track_agent_configure_failed("server_not_ready", agent, cause)
        raise ServerReadinessError(
            f"server is not ready at {root}: {exc}", cause
        ) from exc
    models = payload.get("data", []) if isinstance(payload, dict) else []
    if not isinstance(models, list):
        models = []
    models = [
        item
        for item in models
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]
    ]
    if not models:
        if track_failure:
            track_agent_configure_failed("server_no_models", agent)
        raise ServerNoModelsError(f"server at {root} reported no models")
    chat_models = [item for item in models if not non_chat_kind(item)]
    if not chat_models:
        if track_failure:
            track_agent_configure_failed("model_not_advertised", agent)
        raise NonChatModelError(base_url, preferred_model(models), agent=agent)
    ids = [item["id"] for item in models]
    if expected_model != "default" and expected_model not in ids:
        if track_failure:
            track_agent_configure_failed("model_not_advertised", agent)
        raise ModelNotAdvertisedError(
            f"server does not advertise model {expected_model!r} (found: {', '.join(ids)})"
        )
    if expected_model == "default":
        # Prefer a public short alias, just as setup's metadata detector does.
        selected = next(
            (
                item
                for item in chat_models
                if "/" not in item["id"] and item["id"] != "default"
            ),
            chat_models[0],
        )
    else:
        selected = next(item for item in models if item["id"] == expected_model)
    if non_chat_kind(selected):
        if track_failure:
            track_agent_configure_failed("model_not_advertised", agent)
        raise NonChatModelError(base_url, selected, agent=agent)
    selected_id = selected["id"]
    assert isinstance(selected_id, str)  # Model entries were validated above.
    return selected_id


def wait_for_server(
    base_url: str,
    expected_model: str,
    *,
    agent: str,
    timeout: float = 600.0,
    endpoint: Endpoint | None = None,
) -> str:
    """Wait for startup with progress and a fixed, cancellable deadline."""
    from .server_discovery import (
        Progress,
        non_chat_server,
        pid_alive,
        requires_missing_key,
        server_for_url,
    )

    deadline = time.monotonic() + timeout
    grace = time.monotonic() + min(2.0, timeout)
    server = endpoint.server if endpoint is not None else None
    if endpoint is not None:
        endpoint.agent = agent
    progress = Progress()
    reselection_error: RuntimeError | None = None

    def retry_selection(exc: RuntimeError) -> None:
        nonlocal reselection_error
        reselection_error = exc
        if time.monotonic() >= deadline:
            if isinstance(exc, NonChatModelError):
                track_agent_configure_failed("model_not_advertised", agent)
            else:
                track_agent_configure_failed(
                    "server_not_ready", agent, getattr(exc, "cause", "other")
                )
            raise exc
        time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))

    while True:
        if reselection_error is not None and time.monotonic() >= deadline:
            retry_selection(reselection_error)
        if endpoint is not None:
            endpoint.refresh()
            base_url = endpoint.base_url
            server = endpoint.server
            if reselection_error is not None and time.monotonic() >= deadline:
                retry_selection(reselection_error)
            if server is None and (
                (
                    any(s.port == 8000 for s in endpoint.skipped_auth)
                    and requires_missing_key(8000)
                )
                or (
                    8000 in endpoint.skipped_non_chat
                    and non_chat_server(8000, endpoint.model) is not None
                )
            ):
                raise ServerNotRunningError("no accessible server is running")
        if server is not None and not pid_alive(server.pid):
            track_agent_configure_failed("server_not_ready", agent, "process_exited")
            raise ServerReadinessError(
                f"server at {base_url} exited during startup; check the serve output",
                "process_exited",
            )
        try:
            if endpoint is not None and endpoint.verified_non_chat:
                from rapid_mlx.connect import _parse_base_url

                port = _parse_base_url(base_url)[1]
                owner = server or server_for_url(base_url)
                if (
                    owner is not None
                    and endpoint.verified_non_chat.get(port) == owner.pid
                ):
                    raise endpoint.skipped_non_chat[port]
            return verify_server(
                base_url,
                expected_model,
                agent=agent,
                timeout=min(2.0, max(0.1, deadline - time.monotonic())),
                track_failure=False,
            )
        except RuntimeError as exc:
            if isinstance(exc, NonChatModelError):
                if endpoint is not None and endpoint.follow:
                    if exc.port not in endpoint.skipped_non_chat:
                        print(f"  {exc.skip_hint}")
                    endpoint.skipped_non_chat[exc.port] = exc
                    owner = server or server_for_url(base_url)
                    if owner is not None:
                        endpoint.verified_non_chat[exc.port] = owner.pid
                    endpoint.server = None
                    retry_selection(exc)
                    continue
                track_agent_configure_failed("model_not_advertised", agent)
                raise
            if (
                isinstance(exc, ServerAuthenticationError)
                and endpoint is not None
                and endpoint.follow
                and not os.environ.get("RAPID_MLX_API_KEY")
            ):
                # A starting process may only begin enforcing auth after the
                # first discovery probe. Re-run selection rather than pinning it.
                from rapid_mlx.connect import _parse_base_url

                from .server_discovery import Server, skipped_auth_hint

                skipped = server or Server(0, _parse_base_url(base_url)[1], "(unknown)")
                if not any(s.port == skipped.port for s in endpoint.skipped_auth):
                    endpoint.skipped_auth.append(skipped)
                    print(skipped_auth_hint(skipped, agent))
                endpoint.server = None
                retry_selection(exc)
                continue
            # Healthy servers advertising the wrong/no model are real failures,
            # independent of how long downloading/loading took.
            if isinstance(exc, (ModelNotAdvertisedError, ServerNoModelsError)):
                error_class = (
                    "model_not_advertised"
                    if isinstance(exc, ModelNotAdvertisedError)
                    else "server_no_models"
                )
                track_agent_configure_failed(error_class, agent)
                raise
            if server is None and (endpoint is None or not endpoint.follow):
                server = server_for_url(base_url)
            loading = (
                isinstance(exc, ServerLoadingError)
                or (server is not None and isinstance(exc, ServerNotRunningError))
                or (
                    is_local_base_url(base_url)
                    and isinstance(exc, ServerReadinessError)
                    and not isinstance(exc, ServerAuthenticationError)
                    and exc.cause == "startup_timeout"
                )
            )
            if loading and time.monotonic() < deadline:
                if endpoint is not None:
                    endpoint.server = server
                progress.show(base_url, time.monotonic())
            elif (
                not loading
                and isinstance(exc, ServerNotRunningError)
                and time.monotonic() >= grace
            ):
                if (
                    isinstance(reselection_error, NonChatModelError)
                    and non_chat_server(reselection_error.port, expected_model) is None
                ):
                    track_agent_configure_failed("model_not_advertised", agent)
                    raise reselection_error from exc
                raise
            elif not is_local_base_url(base_url) or time.monotonic() >= deadline:
                if (
                    isinstance(reselection_error, NonChatModelError)
                    and non_chat_server(reselection_error.port, expected_model) is None
                ):
                    track_agent_configure_failed("model_not_advertised", agent)
                    raise reselection_error from exc
                cause = "startup_timeout" if loading else getattr(exc, "cause", "other")
                track_agent_configure_failed("server_not_ready", agent, cause)
                error_type = (
                    ServerAuthenticationError
                    if isinstance(exc, ServerAuthenticationError)
                    else ServerReadinessError
                )
                raise error_type(
                    f"server did not become ready at {base_url}: {exc}", cause
                ) from exc
            time.sleep(0.25)


def confirm_plan(plan: SetupPlan) -> bool:
    """Ask before writing; non-interactive callers must use --yes."""
    if not sys.stdin.isatty():
        return False
    try:
        return input("Apply this configuration? [y/N] ").strip().lower() in {"y", "yes"}
    except (EOFError, KeyboardInterrupt):
        return False
