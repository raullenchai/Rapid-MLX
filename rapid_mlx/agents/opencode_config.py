"""Keep the OpenCode provider usable when switching between major versions."""

from __future__ import annotations

import os
from pathlib import Path


def config_path(default: Path) -> Path:
    """Choose the effective global file, keeping project layers untouched."""
    override = os.environ.get("OPENCODE_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    directory = os.environ.get("OPENCODE_CONFIG_DIR", "").strip()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if directory:
        default = Path(directory).expanduser() / default.name
    elif xdg:
        default = Path(xdg).expanduser() / "opencode" / default.name
    jsonc = default.with_suffix(".jsonc")
    return jsonc if jsonc.exists() else default


def reconcile(config: dict, version: str | None) -> dict:
    """Reconcile Rapid-MLX's two provider shapes without dropping user config."""
    if version and version.startswith("1."):
        if "providers" not in config:
            return config
        native = config["providers"]
        if not isinstance(native, dict) or any(key != "rapid-mlx" for key in native):
            raise ValueError(
                "OpenCode 1.x cannot read the remaining 2.x `providers` entries. "
                "Migrate or remove them manually, then re-run --setup."
            )
        if "rapid-mlx" in native:
            if not _has_legacy_copy(config.get("provider"), native["rapid-mlx"]):
                raise ValueError(
                    "OpenCode 1.x cannot read custom 2.x settings in providers.rapid-mlx. "
                    "Move them to the 1.x provider section and remove the 2.x entry."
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


def _has_legacy_copy(providers: object, native: object) -> bool:
    if not isinstance(providers, dict) or not isinstance(native, dict):
        return False
    legacy = providers.get("rapid-mlx")
    if not isinstance(legacy, dict):
        return False
    old_models, new_models = legacy.get("models"), native.get("models")
    if not isinstance(old_models, dict) or not isinstance(new_models, dict):
        return False
    expected = {
        "name": legacy.get("name"),
        "package": "@opencode/ai/providers/openai-compatible",
        "settings": legacy.get("options", {}),
        "models": {},
    }
    for model_id in new_models:
        if model_id not in old_models:
            return False
        expected["models"][model_id] = {
            "name": model_id,
            "capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
            **_migrate_model(model_id, old_models[model_id]),
        }
    return native == expected


def _migrate_model(model_id: str, old_model: object) -> dict:
    if not isinstance(old_model, dict):
        raise ValueError(
            f"Cannot migrate legacy OpenCode model {model_id!r}. "
            "Make its entry a model object and rerun setup."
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
