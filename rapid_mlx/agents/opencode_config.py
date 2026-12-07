"""Keep the OpenCode provider usable when switching between major versions."""

from __future__ import annotations

import os
from pathlib import Path


def setup_path(default: Path, project_dir: Path | None) -> Path:
    """Choose the highest-priority existing config, or the global default."""
    directories = [default.parent]
    if project_dir is not None:
        if xdg := os.environ.get("XDG_CONFIG_HOME"):
            directories = [Path(xdg).expanduser() / "opencode"]
        ancestors = (project_dir, *project_dir.parents)
        directories = [
            *(path / ".opencode" for path in ancestors),
            *ancestors,
            *directories,
        ]
    for directory in directories:
        for name in ("opencode.jsonc", "opencode.json"):
            path = directory / name
            if path.exists() or path.is_symlink():
                return path.resolve()
    return (directories[-1] / default.name).resolve()


def reconcile(config: dict, version: str | None) -> dict:
    """Reconcile Rapid-MLX's two provider shapes without dropping user config."""
    if version and version.startswith("1."):
        native = config.get("providers")
        if native is None:
            return config
        if not isinstance(native, dict) or any(key != "rapid-mlx" for key in native):
            raise ValueError(
                "OpenCode 1.x cannot read the remaining 2.x `providers` entries. "
                "Use OpenCode 2.x or move your custom providers to the 1.x "
                "`provider` map, then rerun --setup."
            )
        if "rapid-mlx" in native and not _generated_provider(
            native["rapid-mlx"], config
        ):
            raise ValueError(
                "OpenCode 1.x cannot read custom `providers.rapid-mlx` fields. "
                "Use OpenCode 2.x or move those fields to the 1.x "
                "`provider.rapid-mlx` entry, then rerun --setup."
            )
        del config["providers"]
        return config

    legacy = config.get("provider")
    native = config.get("providers")
    if not isinstance(legacy, dict) or not isinstance(native, dict):
        return config
    source = legacy.get("rapid-mlx")
    target = native.get("rapid-mlx")
    if not isinstance(source, dict) or not isinstance(target, dict):
        return config

    options = source.get("options")
    settings = target.get("settings")
    if isinstance(options, dict) and isinstance(settings, dict):
        for key, value in options.items():
            settings.setdefault(key, value)

    old_models = source.get("models")
    new_models = target.get("models")
    if isinstance(old_models, dict) and isinstance(new_models, dict):
        for model_id, old_model in old_models.items():
            if model_id not in new_models:
                new_models[model_id] = _migrate_model(model_id, old_model)
    return config


def _generated_provider(native: object, config: dict) -> bool:
    if not isinstance(native, dict) or native.keys() - {
        "package",
        "name",
        "settings",
        "models",
    }:
        return False
    models, settings = native.get("models"), native.get("settings")
    legacy = config.get("provider", {}).get("rapid-mlx", {})
    return (
        isinstance(models, dict)
        and isinstance(settings, dict)
        and settings.keys() <= legacy.get("options", {}).keys()
        and models.keys() <= legacy.get("models", {}).keys()
        and all(
            isinstance(model, dict)
            and not model.keys() - {"name", "limit", "capabilities"}
            for model in models.values()
        )
    )


def _migrate_model(model_id: str, old_model: object) -> dict:
    if not isinstance(old_model, dict):
        raise ValueError(
            f"Cannot migrate legacy OpenCode model {model_id!r}: replace its "
            "`provider.rapid-mlx.models` entry with a JSON object and rerun --setup."
        )
    supported = {
        "id",
        "name",
        "family",
        "limit",
        "tool_call",
        "modalities",
        "options",
        "headers",
        "status",
    }
    unsupported = old_model.keys() - supported
    if unsupported or old_model.get("status") not in (None, "deprecated"):
        raise ValueError(
            f"Cannot migrate legacy OpenCode model {model_id!r} automatically; "
            "convert its custom fields to the 2.x schema, then re-run --setup."
        )
    result = {
        key: old_model[key]
        for key in ("name", "family", "limit", "headers")
        if key in old_model
    }
    if "id" in old_model:
        result["modelID"] = old_model["id"]
    if "options" in old_model:
        result["settings"] = old_model["options"]
    if old_model.get("status") == "deprecated":
        result["disabled"] = True
    capabilities = {}
    if "tool_call" in old_model:
        capabilities["tools"] = old_model["tool_call"]
    modalities = old_model.get("modalities")
    if isinstance(modalities, dict):
        for key in ("input", "output"):
            if key in modalities:
                capabilities[key] = modalities[key]
    if capabilities:
        result["capabilities"] = capabilities
    return result
