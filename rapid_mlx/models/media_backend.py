"""Native media backend registration and checkpoint-based dispatch."""

from pathlib import Path

from ..engine_startup_errors import startup_failure_boundary


def native_media_model_type(model_name):
    from ..model_metadata import read_model_metadata

    metadata = read_model_metadata(model_name)
    if metadata is None:
        from ..model_aliases import (
            resolve_hub_model,
            resolve_revision,
            resolve_subfolder,
        )

        resolved = resolve_hub_model(model_name)
        if (
            resolved != model_name
            and resolve_revision(model_name) is None
            and resolve_subfolder(model_name) is None
        ):
            metadata = read_model_metadata(resolved)
    config = getattr(metadata, "config", None)
    model_type = config.get("model_type") if isinstance(config, dict) else None
    return model_type if model_type in {"lfm3_vl"} else None


@startup_failure_boundary("checkpoint_resolve")
def resolve_native_checkpoint(model_name):
    from ..model_aliases import resolve_hub_model, resolve_revision, resolve_subfolder

    local = Path(model_name).expanduser()
    if local.is_dir():
        return local
    revision = resolve_revision(model_name)
    if revision is not None:
        from ..utils.tokenizer import _resolve_subfolder_checkpoint

        return Path(_resolve_subfolder_checkpoint(model_name))
    from ..model_downloads import snapshot_download

    subfolder = resolve_subfolder(model_name)
    prefix = f"{subfolder}/" if subfolder else ""
    patterns = [
        prefix + p
        for p in (
            "*.json",
            "*.jinja",
            "*.txt",
            "*.model",
            "*.tiktoken",
            "*.safetensors",
        )
    ]
    snapshot = Path(
        snapshot_download(resolve_hub_model(model_name), allow_patterns=patterns)
    )
    return snapshot / subfolder if subfolder else snapshot


def load_native_media(model_path, config):
    if config.get("model_type") != "lfm3_vl":
        raise ValueError("Unsupported native media model")
    from mlx_lm.utils import load_model, load_tokenizer
    from transformers import PretrainedConfig

    from ..model_load_errors import load_model_checked
    from .lfm3_vl import Model, ModelArgs
    from .lfm3_vl_processor import LFM3VLProcessor

    path = Path(model_path)
    model, _ = load_model_checked(
        load_model,
        path,
        # The architecture ships with Rapid-MLX, so a checkpoint has no reason to
        # bring its own. mlx-lm runs ``model_file`` before it looks at
        # ``get_model_classes``; clearing it is what keeps repository code out.
        model_config={"model_file": None, "auto_map": None},
        get_model_classes=lambda config: (Model, ModelArgs),
    )
    tokenizer = load_tokenizer(
        path,
        # Preserve checkpoint tokenizer selection without asking HF to load a
        # model config for the native-only lfm3_vl architecture.
        tokenizer_config_extra={
            "config": PretrainedConfig.from_dict(config),
            "trust_remote_code": False,
        },
    )
    return model, LFM3VLProcessor(tokenizer)
