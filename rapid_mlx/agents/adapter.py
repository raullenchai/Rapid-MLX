"""Agent adapter — apply an agent profile to the runtime.

Bridges between the declarative AgentProfile and the server's runtime
components (streaming filters, config files, test generation).
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from .base import AgentProfile
from .config_merge import check_merge_shape, is_id_list, merge_by_id, merge_patch_layers
from .telemetry import track_agent_configure_failed, track_agent_configured

logger = logging.getLogger(__name__)


class _MergeParseError(Exception):
    """Raised when an existing config file cannot be parsed for merging."""


_TOOLSET_ALIASES = {"image": "image_gen"}
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _merge_toolset_list(
    existing: list, configured: list, supported: set[str] | None = None
) -> list:
    """Merge stable profile defaults with user-enabled Hermes toolsets."""
    result = list(configured)
    for item in existing:
        if not isinstance(item, str):
            raise _MergeParseError("platform_toolsets.cli entries must be strings")
        normalized = item
        if item == "image" and supported is not None and "image_gen" in supported:
            normalized = "image_gen"
        if (
            supported is not None
            and normalized in {"image", "image_gen", "computer_use"}
            and normalized not in supported
        ):
            continue
        if normalized not in result:
            result.append(normalized)
    return result


def _hermes_supported_toolsets(
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> set[str] | None:
    """Read the installed Hermes CLI's official built-in toolset registry."""
    binary = shutil.which("hermes")
    if binary is None:
        return None
    try:
        proc = (runner or subprocess.run)(
            [binary, "tools", "list", "--platform", "cli"],
            capture_output=True,
            text=True,
            timeout=5,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    names = set()
    output = _ANSI_ESCAPE_RE.sub("", proc.stdout)
    for line in output.splitlines():
        match = re.match(r"^\s*[✓✗]\s+\w+\s+([a-z][a-z0-9_-]*)\b", line)
        if match:
            names.add(match.group(1))
    return names or None


def _render_hermes_runtime_toolsets(rendered: str, supported: set[str] | None) -> str:
    """Resolve optional Hermes capabilities from its runtime registry."""
    if supported is None:
        return rendered
    import yaml

    config = yaml.safe_load(rendered)
    if not isinstance(config, dict):
        return rendered
    platform = config.get("platform_toolsets")
    if not isinstance(platform, dict) or not isinstance(platform.get("cli"), list):
        return rendered
    configured = [
        _TOOLSET_ALIASES.get(item, item)
        for item in platform["cli"]
        if _TOOLSET_ALIASES.get(item, item) in supported
    ]
    if "computer_use" in supported and "computer_use" not in configured:
        configured.append("computer_use")
    platform["cli"] = configured
    return yaml.safe_dump(config, sort_keys=False)


def _deep_merge(
    base: dict,
    override: dict,
    *,
    _path: tuple[str, ...] = (),
    _supported_toolsets: set[str] | None = None,
) -> dict:
    """Recursively merge *override* into *base*.

    - Dict values are merged recursively (existing keys in *base* that
      are absent from *override* are preserved).
    - An id-keyed ``models`` list merges entry-by-entry on ``id``.
    - All other types in *override* win unconditionally.

    Returns a new dict — neither input is mutated.
    """
    merged = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(
                merged[key],
                val,
                _path=(*_path, key),
                _supported_toolsets=_supported_toolsets,
            )
        elif key == "models" and isinstance(merged.get(key), list) and is_id_list(val):
            # An id-keyed model list (pi's providers.<name>.models) is shared
            # with the user's own entries under the same provider: merge it by
            # ``id`` instead of replacing the whole list.
            merged[key] = merge_by_id(merged[key], val)
        elif (
            (*_path, key) == ("platform_toolsets", "cli")
            and isinstance(merged.get(key), list)
            and isinstance(val, list)
        ):
            # Hermes toolsets are capabilities, not an authoritative preset.
            # Keep user-enabled capabilities while normalizing renamed
            # upstream identifiers. Other lists retain replace semantics.
            merged[key] = _merge_toolset_list(merged[key], val, _supported_toolsets)
        else:
            # Lists and scalars: template value wins unconditionally.
            merged[key] = val
    return merged


def _resolve_config_path(cfg) -> Path:
    """Where ``--setup`` should write this agent's config.

    Normally the profile's own path (``~/.codex/config.toml``). But every
    agent CLI we drive lets the user relocate its config directory with an
    environment variable — ``CODEX_HOME``, ``HERMES_HOME`` — and when the
    profile names that variable and it is set, we write *there* instead.

    That is what lets a test harness point ``--setup`` at a throwaway
    directory. The alternative it replaces — back up the operator's config,
    overwrite it, restore it afterwards — fails in two ways that are hard to
    notice: the restore is skipped entirely on SIGKILL, and once a config has
    been clobbered by any run, every subsequent run faithfully backs up and
    restores the *damaged* file, so the breakage looks freshly caused each
    time while actually dating from the first incident.

    Only the file name is taken from the profile path, so a relocated home
    never inherits the real one's directory layout.
    """
    assert cfg.path
    default = Path(os.path.expanduser(cfg.path))
    if cfg.path == "~/.config/goose/custom_providers/custom_rapid_mlx.json":
        goose_root = os.environ.get("GOOSE_PATH_ROOT", "").strip()
        if goose_root and Path(goose_root).is_absolute():
            return Path(goose_root) / "config/custom_providers/custom_rapid_mlx.json"
        xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()
        if xdg_config:
            return (
                Path(os.path.expanduser(xdg_config))
                / "goose/custom_providers/custom_rapid_mlx.json"
            )
    if (
        cfg.path == "~/.config/crush/crush.json"
        and not os.environ.get("CRUSH_GLOBAL_CONFIG", "").strip()
    ):
        xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()
        if xdg_config:
            return Path(os.path.expanduser(xdg_config)) / "crush/crush.json"
    home_env = getattr(cfg, "home_env", None)
    if not home_env:
        return default
    override = os.environ.get(home_env, "").strip()
    if not override:
        return default
    return Path(os.path.expanduser(override)) / default.name


def _atomic_write(target: Path, content: str) -> bool:
    """Write changed *content* atomically and report whether bytes changed.

    When *target* already exists, its mode bits are copied to the
    replacement file.  When it does not exist, it is created owner-only
    (``0600``): agent configs such as pi's ``models.json`` hold API keys for
    the user's other providers, and a ``write_text`` here used to create them
    ``0644`` — readable by every local account, a mode later rewrites then
    faithfully preserved.  Symlinks are resolved before writing so
    dotfile-managed configs stay connected to their real target.
    """
    import stat
    import tempfile

    resolved = target.resolve()

    if resolved.exists():
        if resolved.read_text(encoding="utf-8") == content:
            return False
        mode = stat.S_IMODE(resolved.stat().st_mode)
    else:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        mode = 0o600

    fd, tmp_path = tempfile.mkstemp(
        dir=str(resolved.parent), prefix=".rapid-mlx-", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, str(resolved))
        return True
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def setup_agent_config(
    profile: AgentProfile,
    base_url: str = "http://localhost:8000/v1",
    model_id: str = "default",
    agent_version: str | None = None,
    *,
    context_length: int | None = None,
    dry_run: bool = False,
    server_state: str | None = None,
    _probe_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> str:
    """Write the agent's config file or print env vars to set up the integration.

    For file-based configs (YAML/JSON/TOML), if the config file already
    exists it is *merged* rather than overwritten — user customizations
    are preserved while connection details are updated.

    When *dry_run* is set, the merge is computed and described but nothing is
    written. ``--dry-run`` used to be accepted and then ignored on this path,
    so asking for a preview silently rewrote the operator's real config —
    the opposite of what the flag promises.

    Returns a human-readable summary of what was done.
    """

    def track_failure(error_class: str) -> None:
        if not dry_run:
            track_agent_configure_failed(error_class, profile.name)

    if profile.name == "opencode" and agent_version is None:
        from .opencode_version import installed_version

        agent_version = (
            installed_version(_probe_runner)
            if _probe_runner is not None
            else installed_version()
        )

    try:
        if profile.name == "codex" and context_length is None:
            from .context_budget import agent_context_budget

            # Reject a malformed root URL before any discovery request.
            profile.normalize_base_url(base_url)

            context_length = agent_context_budget(
                profile.name, base_url, model_id, fallback=32768
            )
        rendered = profile.render_config(
            base_url, model_id, agent_version, context_length=context_length
        )
        cfg = profile.get_config_for_version(agent_version)
    except Exception:
        track_failure("other")
        raise

    hermes_supported_toolsets = None
    if profile.name == "hermes" and isinstance(rendered, str):
        try:
            hermes_supported_toolsets = (
                _hermes_supported_toolsets(_probe_runner)
                if _probe_runner is not None
                else _hermes_supported_toolsets()
            )
            rendered = _render_hermes_runtime_toolsets(
                rendered, hermes_supported_toolsets
            )
        except Exception:
            track_failure("other")
            raise

    if cfg.type == "env":
        lines = []
        for key, val in rendered.items():
            lines.append(f"  export {key}={val}")
        summary = (
            "Run these commands in your shell:\n"
            + "\n".join(lines)
            + "\n\n  (env vars are not persistent — add to your .zshrc/.bashrc for permanent setup)"
        )
        if profile.name == "openhands":
            summary += (
                "\n\n  Then run: openhands --override-with-envs"
                " (required for OpenHands CLI 1.x to use these variables)"
            )
        if not dry_run:
            track_agent_configured(
                profile.name, **({"server_state": server_state} if server_state else {})
            )
        return summary

    if cfg.path:
        opencode_json = profile.name == "opencode" and cfg.type == "json"
        try:
            config_path = _resolve_config_path(cfg)
            if not dry_run and not opencode_json:
                config_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            track_failure("config_write_failed")
            return f"Cannot prepare config path ({exc}). Check file permissions."
        except Exception:
            track_failure("other")
            raise

        if opencode_json and isinstance(rendered, str):
            from rapid_mlx.launch._common import ConfigMergeError

            try:
                summary, changed = _setup_opencode(
                    config_path,
                    rendered,
                    agent_version,
                    dry_run=dry_run,
                    discover=cfg.path == "~/.config/opencode/opencode.json",
                )
            except ConfigMergeError as exc:
                track_failure(exc.error_class)
                return f"Cannot configure OpenCode: {exc}"
            if changed:
                track_agent_configured(
                    profile.name,
                    **({"server_state": server_state} if server_state else {}),
                )
            return summary

        catalog_changed = False
        catalog_path = None
        if profile.name == "codex" and isinstance(rendered, str):
            import json

            from .codex_catalog import build_codex_model_info

            catalog_path = config_path.parent / "rapid-mlx-model-catalog.json"
            rendered = rendered.replace(
                "{model_catalog_path}", str(catalog_path.resolve())
            )
            catalog = {"models": [build_codex_model_info(model_id, context_length)]}
            if not dry_run:
                try:
                    catalog_changed = _atomic_write(
                        catalog_path,
                        json.dumps(catalog, indent=2, ensure_ascii=False) + "\n",
                    )
                except OSError as exc:
                    track_failure("config_write_failed")
                    return (
                        f"Cannot write Codex model catalog to {catalog_path} "
                        f"({exc}). Check file permissions."
                    )

        try:
            merged_text = _merge_file_config(
                config_path,
                rendered,
                cfg.type,
                hermes_supported_toolsets=hermes_supported_toolsets,
                preserve_goose_models=profile.name == "goose",
            )
        except OSError as exc:
            track_failure("other")
            return (
                f"Cannot read existing config at {config_path} ({exc}). "
                "Remove or fix it manually, then re-run --setup."
            )
        except _MergeParseError as exc:
            track_failure("config_invalid")
            return (
                f"Cannot parse existing config at {config_path} ({exc}). "
                "Fix or remove it manually, then re-run --setup."
            )

        if dry_run:
            if merged_text == rendered:
                return f"Would write config to {config_path} (nothing written)"
            return (
                f"Would merge config into {config_path}, preserving custom keys "
                "(nothing written)"
            )

        try:
            config_changed = _atomic_write(config_path, merged_text)
        except OSError as exc:
            track_failure("config_write_failed")
            return (
                f"Cannot write config to {config_path} ({exc}). Check file permissions."
            )

        if not config_changed and not catalog_changed:
            return f"Already configured at {config_path}; no file changes needed"
        if not config_changed and catalog_path is not None:
            return (
                f"Updated Codex model catalog at {catalog_path}; config already current"
            )
        if merged_text == rendered:
            summary = f"Wrote config to {config_path}"
        else:
            summary = f"Merged config into {config_path} (custom keys preserved)"
            if cfg.type == "toml":
                # Say it plainly: the round trip through the parser keeps
                # every key but drops comments, and a user who hand-wrote
                # notes into ~/.codex/config.toml should hear that from us
                # rather than discover it.
                summary += "; comments were not preserved"
        if config_changed or catalog_changed:
            track_agent_configured(
                profile.name, **({"server_state": server_state} if server_state else {})
            )
        return summary

    track_failure("other")
    return "No config to write (template not specified)"


def _setup_opencode(
    path: Path, rendered: str, version: str | None, *, dry_run: bool, discover: bool
) -> tuple[str, bool]:
    import json
    from contextlib import nullcontext

    from rapid_mlx.launch import _common, _ownership

    from .opencode_config import config_path, reconcile

    if discover:
        path = config_path(path)
    try:
        path = path.resolve()
        with nullcontext() if dry_run else _ownership.locked(path):
            raw = _common.read_config_text(path)
            before = _common.parse_jsonc_object(raw, path)
            try:
                template = json.loads(rendered)
                if not isinstance(template, dict):
                    raise ValueError("expected an object")
            except ValueError as exc:
                raise _common.ConfigMergeError(
                    f"{path}: correct the JSON template in the OpenCode agent profile.",
                    "other",
                ) from exc
            if "$schema" in before:
                template.pop("$schema", None)
            try:
                base = (
                    reconcile(dict(before), version)
                    if version and version.startswith("1.")
                    else before
                )
                check_merge_shape(base, template, path)
                after = reconcile(_deep_merge(base, template), version)
            except _common.ConfigMergeError:
                raise
            except ValueError as exc:
                raise _common.ConfigMergeError(
                    f"{path}: {exc}", "config_incompatible"
                ) from exc
            if after == before:
                return f"Already configured at {path}; no file changes needed", False
            if dry_run:
                return f"Would merge config into {path} (nothing written)", False
            _common.backup_existing(path)
            _atomic_write(path, json.dumps(after, indent=2, ensure_ascii=False) + "\n")
    except (OSError, RuntimeError) as exc:
        raise _common.ConfigMergeError(
            f"Cannot write {path}. Check the path and its permissions, then rerun setup.",
            "config_write_failed",
        ) from exc
    action = "Merged config into" if raw else "Wrote config to"
    return f"{action} {path}", True


def _read_codex_config(profile: AgentProfile, agent_version: str | None):
    """Read the same versioned, relocatable config that setup writes."""
    import tomllib

    cfg = profile.get_config_for_version(agent_version)
    path = _resolve_config_path(cfg)
    return path, tomllib.loads(path.read_text(encoding="utf-8"))


def _codex_provider_base_url(config: dict) -> str | None:
    provider_id = config.get("model_provider")
    if not isinstance(provider_id, str):
        return None
    providers = config.get("model_providers", {})
    provider = providers.get(provider_id, {}) if isinstance(providers, dict) else {}
    endpoint = provider.get("base_url") if isinstance(provider, dict) else None
    return endpoint if isinstance(endpoint, str) else None


def saved_codex_base_url(
    profile: AgentProfile, agent_version: str | None = None
) -> str | None:
    """Return the saved provider endpoint, or None for unusable config."""
    try:
        _, config = _read_codex_config(profile, agent_version)
        endpoint = _codex_provider_base_url(config)
        return profile.normalize_base_url(endpoint) if endpoint is not None else None
    except (OSError, ValueError):
        return None


def _redact_endpoint(endpoint: str) -> str:
    """Keep authentication and URL query details out of endpoint notices."""
    from urllib.parse import urlsplit, urlunsplit

    url = urlsplit(endpoint)
    return urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", ""))


def codex_setup_report(profile: AgentProfile, agent_version: str | None = None) -> str:
    """Read back saved defaults, without claiming to resolve every Codex layer."""
    import json

    path, config = _read_codex_config(profile, agent_version)
    model = config.get("model")
    provider_id = config.get("model_provider")
    if not isinstance(model, str) or not isinstance(provider_id, str):
        raise ValueError("saved Codex config has no model or model_provider")
    endpoint = _codex_provider_base_url(config)
    if endpoint is None:
        raise ValueError("saved Codex provider has no base_url")
    safe_endpoint = _redact_endpoint(endpoint)
    lines = [
        f"Saved Codex defaults (read back from {path}):",
        f"  Model: {model}",
        f"  Provider: {provider_id}",
        f"  Endpoint: {safe_endpoint}",
    ]
    catalog_name = config.get("model_catalog_json")
    if isinstance(catalog_name, str):
        catalog_path = Path(catalog_name).expanduser()
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        models = catalog.get("models", []) if isinstance(catalog, dict) else []
        entry = (
            next(
                (
                    item
                    for item in models
                    if isinstance(item, dict) and item.get("slug") == model
                ),
                None,
            )
            if isinstance(models, list)
            else None
        )
        if entry is None:
            raise ValueError(
                f"saved model {model!r} is missing from its Codex model catalog; "
                "rerun agents codex --setup against the running server"
            )
        lines.append(f"  Model catalog: {catalog_path} (model ID matches)")
    else:
        lines.append(
            "  Model catalog: not configured; Codex may use fallback model metadata."
        )
    if config.get("profile"):
        lines.append(
            f"  Default profile: {config['profile']} (preserved; may override these defaults)"
        )
    lines.append(
        "Project settings, profiles and Codex --model/--config flags can override "
        "these defaults. Use the same model ID as the catalog when overriding."
    )
    return "\n  ".join(lines)


def _merge_file_config(
    existing_path: Path,
    rendered: str,
    config_type: str,
    *,
    hermes_supported_toolsets: set[str] | None = None,
    preserve_goose_models: bool = False,
) -> str:
    """Merge *rendered* template into an existing config file.

    Returns *rendered* unchanged when the file does not exist (fresh
    write).  Raises ``OSError`` when the file exists but cannot be read
    (caller should NOT overwrite in that case).
    """
    if not existing_path.exists():
        return rendered

    # Unknown type — overwrite without reading (no merge support).
    if config_type not in ("yaml", "json", "toml"):
        return rendered

    # Let OSError propagate — caller must not silently overwrite an
    # unreadable file.
    existing_text = existing_path.read_text(encoding="utf-8")

    if config_type == "yaml":
        return _merge_yaml(
            existing_text,
            rendered,
            supported_toolsets=hermes_supported_toolsets,
        )
    if config_type == "toml":
        return _merge_toml(existing_text, rendered)
    return _merge_json(
        existing_text, rendered, preserve_goose_models=preserve_goose_models
    )


def _merge_toml(existing_text: str, rendered: str) -> str:
    """Parse both TOML strings, deep-merge, and re-serialize.

    Same error semantics as ``_merge_yaml``.

    Until this existed, ``toml`` fell into the "unknown type" branch above
    and ``--setup`` replaced the file wholesale. Codex is the only TOML
    profile, so one ``rapid-mlx agents codex --setup`` deleted the user's
    ``approval_policy``, every ``[mcp_servers.*]`` block and every
    ``[projects.*]`` trust entry — with no backup, and a summary line that
    said a neutral "Wrote config to …" while the code already knew it had
    overwritten rather than merged (issue #1532).

    Comments do not survive the round trip, which is the same trade the
    JSON and YAML paths have always made. Losing the formatting of a
    hand-tuned config is an annoyance; losing its contents is data loss.
    """
    import tomllib

    import tomli_w

    if not existing_text.strip():
        return rendered
    try:
        existing = tomllib.loads(existing_text)
    except Exception as exc:
        raise _MergeParseError(f"invalid TOML: {exc}") from exc
    try:
        template = tomllib.loads(rendered)
    except Exception as exc:
        raise _MergeParseError(f"rendered template is not valid TOML: {exc}") from exc
    # A fresh Rapid config needs workspace write access to be useful for coding,
    # but an operator's explicit sandbox choice is a security preference rather
    # than endpoint metadata. Keep it authoritative when refreshing the model
    # and provider fields.
    if "sandbox_mode" in existing:
        template["sandbox_mode"] = existing["sandbox_mode"]
    merged = _deep_merge(existing, template)
    rendered_provider = template.get("model_providers", {}).get("rapid-mlx")
    merged_provider = merged.get("model_providers", {}).get("rapid-mlx")
    if (
        isinstance(rendered_provider, dict)
        and isinstance(merged_provider, dict)
        and "env_key" not in rendered_provider
        and merged_provider.get("env_key") == "RAPID_MLX_API_KEY"
    ):
        # This key is generated only for keyed Rapid servers. When setup
        # switches to an unkeyed server, absent template fields alone cannot
        # remove it through deep merge. Keep explicitly custom env keys.
        merged_provider.pop("env_key")
    if merged == existing:
        return existing_text
    return tomli_w.dumps(merged)


def _merge_yaml(
    existing_text: str,
    rendered: str,
    *,
    supported_toolsets: set[str] | None = None,
) -> str:
    """Parse both YAML strings, deep-merge, and re-serialize.

    Raises ``_MergeParseError`` when the existing content is malformed
    or not a mapping — the caller decides how to report the failure.
    Empty existing files are treated as a fresh write (no error).
    """
    import yaml

    if not existing_text.strip():
        return rendered
    try:
        existing = yaml.safe_load(existing_text)
    except Exception as exc:
        raise _MergeParseError(f"invalid YAML: {exc}") from exc
    if existing is None:
        return rendered
    try:
        template = yaml.safe_load(rendered)
    except Exception as exc:
        raise _MergeParseError(f"rendered template is not valid YAML: {exc}") from exc
    if not isinstance(existing, dict):
        if isinstance(existing, list):
            # Cordis patch layers (dsh >= 0.2) are a top-level LIST of
            # ``{id, config}`` entries, not a mapping. Same-id layers are
            # merged in place (their ``config`` recursively — ``llm-pi-ai``
            # also holds the user's other providers), everything else
            # survives untouched. A list existing beside a mapping template
            # (or vice versa) is a real conflict, not a merge.
            if not isinstance(template, list):
                raise _MergeParseError(
                    "existing config is a patch-layer list but the rendered "
                    "template is a YAML mapping"
                )

            merged_layers = merge_patch_layers(existing, template)
            dumped: str = yaml.dump(
                merged_layers, default_flow_style=False, sort_keys=False
            )
            return dumped
        raise _MergeParseError("existing config is not a YAML mapping")
    if not isinstance(template, dict):
        raise _MergeParseError("rendered template is not a YAML mapping")
    merged = _deep_merge(existing, template, _supported_toolsets=supported_toolsets)
    return yaml.dump(merged, default_flow_style=False, sort_keys=False)


def _merge_json(
    existing_text: str, rendered: str, *, preserve_goose_models: bool = False
) -> str:
    """Parse both JSON strings, deep-merge, and re-serialize.

    Same error semantics as ``_merge_yaml``.
    """
    import json

    if not existing_text.strip():
        return rendered
    try:
        existing = json.loads(existing_text)
    except Exception as exc:
        raise _MergeParseError(f"invalid JSON: {exc}") from exc
    if not isinstance(existing, dict):
        raise _MergeParseError("existing config is not a JSON object")
    try:
        template = json.loads(rendered)
    except Exception as exc:
        raise _MergeParseError(f"rendered template is not valid JSON: {exc}") from exc
    if not isinstance(template, dict):
        raise _MergeParseError("rendered template is not a JSON object")
    merged = _deep_merge(existing, template)
    if (
        preserve_goose_models
        and isinstance(existing.get("models"), list)
        and isinstance(template.get("models"), list)
    ):
        # Goose's provider catalog identifies models by name, not id. Refresh
        # only the selected entries, preserving user models and their order.
        # Keep this root-level rule local to Goose; other lists still replace.
        models = list(existing["models"])
        for entry in template["models"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                raise _MergeParseError("rendered Goose model must have a name")
            matched = False
            for index, current in enumerate(models):
                if isinstance(current, dict) and current.get("name") == entry["name"]:
                    models[index] = _deep_merge(current, entry)
                    matched = True
            if not matched:
                models.append(entry)
        merged["models"] = models
    if merged == existing:
        return existing_text
    return json.dumps(merged, indent=2, ensure_ascii=False) + "\n"


def _valid_context_window(value) -> int | None:
    """Return *value* only when it is a positive, non-boolean integer."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _fetch_models(base_url: str, *, api_key: str | None = None) -> list[dict]:
    """Fetch the ``/models`` listing from a running server, or ``[]``.

    Validates that the response ``data`` field is a list of mappings;
    malformed responses collapse to ``[]``.
    """
    import json
    import urllib.request

    from rapid_mlx.http_auth import rapid_mlx_auth_headers

    from .chat_models import has_unsafe_id

    try:
        url = base_url.rstrip("/").removesuffix("/v1") + "/v1/models"
        headers = rapid_mlx_auth_headers()
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=2) as resp:
            body = json.loads(resp.read())
            entries = body.get("data") if isinstance(body, dict) else None
            if not isinstance(entries, list):
                return []
            return [e for e in entries if isinstance(e, dict) and not has_unsafe_id(e)]
    except Exception:
        return []


def _detect_running_model(base_url: str) -> tuple[str | None, int | None]:
    """Try to detect the model and its context window from the server.

    Returns ``(model_id, context_window)`` — either or both may be
    ``None`` when the server is unreachable or doesn't report the field.
    """
    from .chat_models import non_chat_kind

    models = [m for m in _fetch_models(base_url) if not non_chat_kind(m)]
    chosen = None
    # Prefer short alias over full HF path
    for m in models:
        mid = m.get("id")
        if not isinstance(mid, str):
            continue
        if "/" not in mid and mid != "default":
            chosen = m
            break
    if chosen is None and models:
        chosen = models[0]
    if chosen is not None:
        model_id = chosen.get("id")
        if not isinstance(model_id, str) or not model_id:
            model_id = "default"
        ctx = _valid_context_window(chosen.get("context_window"))
        return model_id, ctx
    return None, None


def fetch_reasoning_support(base_url: str, model_id: str) -> bool | None:
    """Whether *model_id* can emit reasoning, as a THREE-state answer.

    ``True``  — the served model advertises a reasoning parser.
    ``False`` — the entry was found and explicitly advertises none.
    ``None``  — unknown: server unreachable, model not listed, or an
                older rapid-mlx whose ``/v1/models`` predates the field.

    The three states are not decoration. A client that is told a model
    supports graded reasoning shows the user a control for it, so
    guessing in either direction has a cost: claim support a model
    doesn't have and the control is a lie, deny support it does have and
    a working feature disappears. Callers are expected to leave their
    current behaviour alone on ``None`` and only act on ``False``.

    Distinguishing ``False`` from ``None`` relies on ``/v1/models``
    serializing nulls — ``routes/models.py`` deliberately does not set
    ``exclude_none`` "so the shape is stable", so a reasoning-less model
    sends ``"reasoning_parser": null`` while a server too old to know
    about the field omits the key entirely. If that ever changes, this
    collapses to ``None`` (unknown) rather than to a wrong answer.
    """

    def _from_entry(entry: dict) -> bool | None:
        if "reasoning_parser" not in entry:
            return None
        parser = entry.get("reasoning_parser")
        return bool(isinstance(parser, str) and parser.strip())

    models = _fetch_models(base_url)
    for m in models:
        if m.get("id") == model_id:
            return _from_entry(m)
    # Same single-model fallback rule as fetch_context_window: a
    # multi-model serve must match exactly rather than describe some
    # other model's capabilities.
    if len(models) == 1:
        return _from_entry(models[0])
    return None


def fetch_context_window(base_url: str, model_id: str) -> int | None:
    """Fetch the served context ceiling for a specific *model_id*.

    Iterates the ``/v1/models`` listing and returns the context window
    for the entry whose ``id`` matches *model_id*.  Only falls back to
    the first entry when exactly one model is served (single-model
    serve); multi-model servers require an exact match to avoid
    advertising the wrong context window.
    """
    from .context_budget import _entry_ceiling

    models = _fetch_models(base_url)
    # Exact match first
    for m in models:
        if m.get("id") == model_id:
            return _entry_ceiling(m)
    # Fallback only for single-model serve
    if len(models) == 1:
        return _entry_ceiling(models[0])
    return None


def get_setup_instructions(
    profile: AgentProfile,
    base_url: str = "http://localhost:8000/v1",
    model_id: str = "default",
    agent_version: str | None = None,
    *,
    context_length: int | None = None,
) -> str:
    """Get human-readable setup instructions for an agent."""
    # Auto-detect running model if not explicitly set
    if model_id == "default":
        detected_model, detected_ctx = _detect_running_model(base_url)
        if detected_model:
            model_id = detected_model

    if profile.name == "opencode" and agent_version is None:
        from .opencode_version import installed_version

        agent_version = installed_version()

    from .context_budget import agent_context_budget

    if context_length is None:
        context_length = agent_context_budget(profile.name, base_url, model_id)

    cfg = profile.get_config_for_version(agent_version)
    rendered = profile.render_config(
        base_url, model_id, agent_version, context_length=context_length
    )
    testing = profile.get_testing_for_version(agent_version)

    lines = [
        f"# {profile.display_name} + Rapid-MLX Setup",
        "",
        "## 1. Start Rapid-MLX",
        "",
    ]

    serve_model = (
        model_id
        if model_id != "default"
        else (
            profile.recommended_models[0] if profile.recommended_models else "<MODEL>"
        )
    )
    if profile.recommended_models:
        lines.append("```bash")
        cmd = f"rapid-mlx serve {serve_model}"
        if len(profile.recommended_models) > 1:
            cmd += "  # or any model below"
        lines.append(cmd)
        lines.append("```")
        if len(profile.recommended_models) > 1:
            lines.append("")
            lines.append("Recommended models:")
            for m in profile.recommended_models:
                lines.append(f"- `{m}`")
    else:
        lines.append("```bash")
        lines.append("rapid-mlx serve <MODEL>")
        lines.append("```")

    lines.append("")
    lines.append(f"## 2. Configure {profile.display_name}")
    lines.append("")

    if cfg.type == "env":
        lines.append("```bash")
        for key, val in rendered.items():
            lines.append(f"export {key}={val}")
        lines.append("```")
        if profile.name == "openhands":
            lines.append("")
            lines.append(
                "Run `openhands --override-with-envs` so the 1.x CLI applies these exports."
            )
    elif cfg.path:
        ext = Path(cfg.path).suffix.lstrip(".")
        lines.append(f"Write to `{cfg.path}`:")
        lines.append(f"```{ext}")
        lines.append(rendered.rstrip())
        lines.append("```")

    if testing and testing.install_cmd:
        install_cmd = testing.install_cmd
        if profile.kind == "framework":
            from rapid_mlx.connect import client_sdk_install_hint

            # Framework profiles describe libraries imported by the user's
            # project; their harness installs are a separate environment.
            parts = shlex.split(install_cmd)
            for prefix in (
                ["pip", "install"],
                ["pip3", "install"],
                ["python", "-m", "pip", "install"],
                ["python3", "-m", "pip", "install"],
            ):
                if parts[: len(prefix)] == prefix and len(parts) > len(prefix):
                    install_cmd = client_sdk_install_hint(*parts[len(prefix) :])
                    break
        lines.append("")
        lines.append(f"## 3. Install {profile.display_name}")
        lines.append("")
        if profile.kind == "framework":
            lines.append("Install in your project's Python environment:")
            lines.append("")
        lines.append("```bash")
        lines.append(install_cmd)
        lines.append("```")

    if profile.known_issues:
        lines.append("")
        lines.append("## Known Issues")
        lines.append("")
        for issue in profile.known_issues:
            lines.append(f"- {issue}")

    return "\n".join(lines)
