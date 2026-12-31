# SPDX-License-Identifier: Apache-2.0
"""Metadata-only preflight for models that are not in the Rapid-MLX catalog.

``rapid-mlx serve`` and ``rapid-mlx pull`` accept any Hugging Face repo id or
local path. Before this module, a repo that could never load here (GGUF-only,
PyTorch ``.bin``-only, an architecture no installed loader implements, or a
checkpoint bigger than the Mac) was discovered only after the full download.

The preflight reads metadata only — one ``model_info`` call, plus a
``config.json`` fetch into a temporary directory when the summary suggests an
unsupported architecture or an Inkling 2 layout needs checking — and stops
before any weight byte is fetched when it can PROVE the model cannot run.
Every verdict is conservative: anything it cannot establish (network trouble,
gated repo, unusual layout, unknown loader inventory) is "no verdict", and the
existing download/load paths run exactly as before. Uncached catalog text
models receive a local-only memory check.

Telemetry: a rejection is raised as :class:`PreflightRejectedError`, whose closed
``failure_class`` the existing ``model_serve_failed`` / ``model_pull_failed``
classifiers map onto registry enums. No repo name, file name or architecture
string leaves the machine through this module.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import sys
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

# ``failure_class`` values. Each maps onto an existing registry enum value in
# ``rapid_mlx.telemetry.model_events`` — keep the two in sync.
UNSUPPORTED_FORMAT = "unsupported_format"
UNSUPPORTED_ARCHITECTURE = "unsupported_architecture"
INSUFFICIENT_MEMORY = "insufficient_memory"

# Architecture names that positively identify a text-generating checkpoint.
# The architecture verdict is only ever given for these: an encoder, embedding,
# speech or detection model is not something ``serve`` runs as a chat model,
# but it may be a perfectly good ``pull`` target for another lane.
_DECODER_ARCH_SUFFIXES = ("ForCausalLM", "LMHeadModel")
# Encoder-decoder / multimodal names are shared by speech models (Whisper)
# and VLMs; they count only together with a chat template.
_CHAT_ARCH_SUFFIXES = ("ForConditionalGeneration",)

# Model types Rapid-MLX registers into ``mlx_lm.models`` itself (see
# ``rapid_mlx/utils/tokenizer.py::_register_vendored_archs`` and the
# self-registering modules under ``rapid_mlx/models``), plus the natively
# converted DeepSeek V4.1 checkpoint and vendored multimodal architectures.
# ``tests/test_byom_preflight.py`` scans the
# package for registrations so this cannot fall behind.
RAPID_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "bailing_hybrid",
        "cohere2_moe",
        "deepseek_v4",
        "deepseek_v41",
        "dory2",
        "g9v3",
        "flint",
        "gpt_oss_puzzle",
        "hy_v3",
        "hy_v4_flash",
        "raon1_nano",
        "inkling2_loop",
        "k2_horizon",
        "lfm3",
        "lfm3_vl",
        "minicpm5_moe",
        "minicpmv4_7",
        "mistral_large5",
        "muse_glimmer",
        "nemochonk",
        "nemotron_h_puzzle",
        "nemotron_labs_diffusion",
        "qwen4_exp",
        "qwen4_moe",
        "qwen4_moe_text",
    }
)

_GGUF_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])(I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32)(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Hub metadata deadline. A slow Hub must never hold up a model that would have
# worked: on timeout the preflight gives no verdict and the normal path runs.
_HUB_TIMEOUT_SECONDS = 10.0

# Rough served footprint: weights plus KV cache / activations / runtime.
_SERVE_OVERHEAD_FRACTION = 0.2
_SERVE_OVERHEAD_BYTES = 1 << 30
# macOS's default GPU wired limit / Metal recommendedMaxWorkingSetSize is
# about 2/3 of unified memory on smaller Macs and 3/4 on larger ones. These
# fractions are used only when MLX cannot report the real value.
_SMALL_MAC_METAL_FRACTION = 2 / 3
_LARGE_MAC_METAL_FRACTION = 3 / 4
_SMALL_MAC_RAM_LIMIT = 36 * (1 << 30)
# Above this share of unified memory the fit is reported as "tight".
_COMFORTABLE_FRACTION = 0.75

_GIB = float(1 << 30)
_MAX_QUANTS_SHOWN = 4
BYOM_DOCS_URL = "https://rapidmlx.com/docs/byom"


class PreflightRejectedError(Exception):
    """A model was rejected before download; ``failure_class`` is closed."""

    def __init__(self, failure_class: str) -> None:
        super().__init__(failure_class)
        self.failure_class = failure_class


@dataclass(frozen=True)
class Inspection:
    """What the metadata says about one repo or local path."""

    ref: str
    is_local: bool
    files: tuple[str, ...]
    weight_bytes: int = 0
    config: dict[str, Any] = field(default_factory=dict)
    has_chat_template: bool | None = None
    dtype: str | None = None
    revision: str | None = None
    # Hub-only provenance used to look for an MLX build of the same model:
    # parameter count (safetensors or GGUF header), the repos this one is a
    # QUANTIZATION of (``base_model:quantized:<repo>`` tags only — finetunes
    # and merges are different models), its license and content tags.
    params: int | None = None
    quantized_from: tuple[str, ...] = ()
    license: str | None = None
    tags: tuple[str, ...] = ()
    # Anonymously readable (not gated, not private): only such repos may be
    # named in a support request.
    public: bool = False
    download_bytes: int | None = None


@dataclass(frozen=True)
class Verdict:
    """The preflight's conclusion; ``failure`` is ``None`` when it may run."""

    failure: str | None
    format_label: str
    model_type: str | None
    architecture_supported: bool | None
    gguf_quants: tuple[str, ...] = ()
    est_memory_bytes: int | None = None
    ram_bytes: int | None = None
    fit: str = "unknown"


# --------------------------------------------------------------------------
# File-list helpers


def _root_files(files: Iterable[str]) -> list[str]:
    return [name for name in files if "/" not in name]


def is_runtime_weight(name: str) -> bool:
    """A root shard the text loader reads (mlx-lm globs ``model*.safetensors``).

    Adapters, consolidated copies and other side files at the root are not
    loaded, so they never count toward the memory estimate.
    """
    lower = name.lower()
    return (
        "/" not in name and lower.startswith("model") and lower.endswith(".safetensors")
    )


# Folder names that denote another quantization of the same model
# (``4-bit``, ``8bit``, ``mxfp4``, ``q4_k``...). Other nested checkpoints may
# be components the root model needs (the ``mtp/`` head sidecar, encoders),
# so only these are ever skipped.
_VARIANT_DIR = re.compile(
    r"(?i)^(?:\d+(?:\.\d+)?[-_]?bits?|q\d+(?:[-_]\w+)?|mx?fp\d+|nvfp\d+"
    r"|bf16|int\d+|w\d+a\d+|dwq|oq\d+\w*)$"
)


def nested_checkpoint_dirs(files: Iterable[str]) -> tuple[str, ...]:
    """Sibling quantizations shipped next to a root checkpoint.

    Some repos publish a full checkpoint at the root plus one folder per
    alternative quantization (``4-bit/``, ``8-bit/``...). The loader only
    reads the root, so those folders must not be downloaded or priced.
    Empty unless the root itself is a checkpoint.
    """
    names = set(files)
    if "config.json" not in names or not any(is_runtime_weight(n) for n in names):
        return ()
    dirs: set[str] = set()
    for name in names:
        top, sep, rest = name.partition("/")
        if (
            sep
            and _VARIANT_DIR.match(top)
            and f"{top}/config.json" in names
            and rest.lower().endswith(".safetensors")
        ):
            dirs.add(top)
    return tuple(sorted(dirs))


def nested_checkpoint_ignore_patterns(files: Iterable[str]) -> list[str] | None:
    """``ignore_patterns`` that skip :func:`nested_checkpoint_dirs`, or ``None``."""
    dirs = nested_checkpoint_dirs(files)
    return [f"{d}/*" for d in dirs] or None


def in_nested_checkpoint(name: str, dirs: Iterable[str]) -> bool:
    return any(name.startswith(f"{d}/") for d in dirs)


def _has_suffix(files: Iterable[str], suffix: str) -> bool:
    return any(name.lower().endswith(suffix) for name in files)


def gguf_quants(files: Iterable[str]) -> tuple[str, ...]:
    """Quantization labels named by GGUF file names, e.g. ``("Q4_K_M",)``."""
    found: list[str] = []
    for name in files:
        if not name.lower().endswith(".gguf"):
            continue
        stem = name.rsplit("/", 1)[-1][: -len(".gguf")]
        match = _GGUF_QUANT_RE.search(stem)
        label = match.group(1).upper() if match else None
        if label and label not in found:
            found.append(label)
    return tuple(found)


def classify_format(files: Iterable[str]) -> str | None:
    """Return a failure format (``"gguf"`` / ``"pytorch"``) or ``None``.

    Only a repo with NO safetensors anywhere is a format failure: weights in
    subfolders (one folder per quantization) are selected by other paths, and
    ``.npz`` repos belong to the audio lanes.
    """
    files = list(files)
    if _has_suffix(files, ".safetensors") or _has_suffix(files, ".npz"):
        return None
    if _has_suffix(files, ".gguf"):
        return "gguf"
    if any(
        name.lower().endswith(".bin") and "pytorch_model" in name.lower()
        for name in _root_files(files)
    ):
        return "pytorch"
    return None


# --------------------------------------------------------------------------
# Loader inventory


def _dict_literal_keys(source_file: Path, name: str) -> set[str] | None:
    """Keys of a module-level ``name = {...}`` dict literal, or ``None``."""
    try:
        tree = ast.parse(source_file.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        ):
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                return None
            return {str(key) for key in value} if isinstance(value, dict) else None
    return None


def _pyc_dict_keys(compiled_file: Path, name: str) -> set[str] | None:
    """Keys of a module-level ``name = {...}`` str-keyed dict in a ``.pyc``.

    The Desktop bundle ships site-packages sourceless, so the literal is read
    from the module's bytecode (compiled by this same interpreter) instead.
    """
    import dis
    import marshal

    # Tiny evaluator for the opcodes a constant dict literal compiles to;
    # anything unexpected (not bytecode, not a literal) yields ``None``.
    stack: list[Any] = []
    try:
        code = marshal.loads(compiled_file.read_bytes()[16:])
        for ins in dis.get_instructions(code):
            op, arg = ins.opname, ins.arg or 0
            if op in ("EXTENDED_ARG", "NOP", "CACHE"):
                continue
            if op == "LOAD_CONST":
                stack.append(ins.argval)
            elif op == "BUILD_MAP":
                items = stack[len(stack) - 2 * arg :] if arg else []
                del stack[len(stack) - 2 * arg :]
                stack.append(dict(zip(items[::2], items[1::2])))
            elif op == "BUILD_CONST_KEY_MAP":
                keys = stack.pop()
                values = stack[len(stack) - arg :]
                del stack[len(stack) - arg :]
                stack.append(dict(zip(keys, values, strict=True)))
            elif op == "MAP_ADD" and arg == 1:
                value, key = stack.pop(), stack.pop()
                stack[-1][key] = value
            elif op == "DICT_UPDATE" and arg == 1:
                update = stack.pop()
                stack[-1].update(update)
            elif op == "STORE_NAME" and ins.argval == name:
                value = stack[-1] if stack else None
                if isinstance(value, dict) and all(isinstance(k, str) for k in value):
                    return set(value)
                return None
            else:
                stack = []
    except (OSError, EOFError, ValueError, TypeError, AttributeError, IndexError):
        return None
    return None


def _module_names(directory: Path) -> set[str]:
    names: set[str] = set()
    try:
        entries = list(directory.iterdir())
    except OSError:
        return names
    for entry in entries:
        if entry.name.startswith(("_", ".")):
            continue
        # ``.pyc``: sourceless modules in the Desktop bundle.
        if entry.suffix in (".py", ".pyc"):
            names.add(entry.stem)
        elif (entry / "__init__.py").is_file() or (entry / "__init__.pyc").is_file():
            names.add(entry.name)
    return names


def _package_dir(package: str) -> Path | None:
    """Locate an installed package WITHOUT importing it (no MLX import)."""
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        return None
    locations = list(spec.submodule_search_locations or []) if spec else []
    return Path(locations[0]) if locations else None


def _installed_types(package: str, model_dirs: tuple[str, ...]) -> set[str] | None:
    root = _package_dir(package)
    if root is None:
        return None
    if (root / "utils.py").is_file():
        remapped = _dict_literal_keys(root / "utils.py", "MODEL_REMAPPING")
    else:
        remapped = _pyc_dict_keys(root / "utils.pyc", "MODEL_REMAPPING")
    if remapped is None:
        return None
    names: set[str] = set(remapped)
    for sub in model_dirs:
        names |= _module_names(root / sub)
    return names


def chat_model_types() -> frozenset[str] | None:
    """``model_type`` values the text and vision loaders build (no speech).

    ``None`` when the mlx-lm inventory cannot be established.
    """
    text_types = _installed_types("mlx_lm", ("models",))
    if text_types is None:
        return None
    vision_types = _installed_types(
        "mlx_vlm", ("models", os.path.join("speculative", "drafters"))
    )
    if vision_types is None:
        from rapid_mlx.byom._vlm_model_types import MLX_VLM_MODEL_TYPES

        vision_types = set(MLX_VLM_MODEL_TYPES)
    return frozenset(text_types | vision_types | RAPID_MODEL_TYPES)


def supported_model_types() -> frozenset[str] | None:
    """Every ``model_type`` some installed (or installable) loader constructs.

    ``None`` means the inventory cannot be established (mlx-lm missing or its
    layout unreadable); callers must then give no architecture verdict.
    """
    chat_types = chat_model_types()
    if chat_types is None:
        return None
    # Speech runtimes (the optional [audio] extra), when installed. Speech
    # checkpoints are rarely decoder-only, but a TTS built on a causal LM is.
    audio_dirs = (
        os.path.join("stt", "models"),
        os.path.join("tts", "models"),
        os.path.join("sts", "models"),
    )
    audio_root = _package_dir("mlx_audio")
    audio_types: set[str] = set()
    if audio_root is not None:
        for sub in audio_dirs:
            audio_types |= _module_names(audio_root / sub)
    return frozenset(chat_types | audio_types)


def _mlx_lm_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("mlx-lm")
    except Exception:
        return None


def _unsupported_inkling2_layout(config: dict[str, Any]) -> bool:
    if config.get("model_type") != "inkling2_loop":
        return False
    # Per-module quantization records the checkpoint's module paths. The
    # loader accepts model.language_model.* or remaps official model.llm.*;
    # model.embed and model.layers.* are left unchanged and cannot load.
    for key in ("quantization", "quantization_config"):
        quant = config.get(key)
        if isinstance(quant, dict) and any(
            isinstance(path, str)
            and (path == "model.embed" or path.startswith("model.layers."))
            for path in quant
        ):
            return True
    return False


def architecture_supported(
    config: dict[str, Any],
    supported: frozenset[str] | None,
    *,
    chat_template: bool | None = None,
) -> bool | None:
    """``False`` only when the config PROVES no loader here can build it."""
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or not model_type or supported is None:
        return None
    if _unsupported_inkling2_layout(config):
        return False
    if model_type.lower() in supported or model_type in supported:
        return True
    # Repo-supplied model code and speculative-drafter configs are resolved
    # by other mechanisms; never call them unsupported.
    if config.get("model_file") or config.get("dflash_config") is not None:
        return None
    architectures = config.get("architectures") or ()
    if not isinstance(architectures, (list, tuple)):
        return None
    names = [arch for arch in architectures if isinstance(arch, str)]
    if any(arch.endswith(_DECODER_ARCH_SUFFIXES) for arch in names):
        return False
    if chat_template is True and any(
        arch.endswith(_CHAT_ARCH_SUFFIXES) for arch in names
    ):
        return False
    return None


# --------------------------------------------------------------------------
# Inspection


def _quant_bits(config: dict[str, Any]) -> int | None:
    for key in ("quantization", "quantization_config"):
        block = config.get(key)
        if isinstance(block, dict) and isinstance(block.get("bits"), int):
            return int(block["bits"])
    return None


def _call_with_deadline(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    from rapid_mlx._download_gate import call_with_deadline

    return call_with_deadline(fn, _HUB_TIMEOUT_SECONDS, *args, **kwargs)


def _fetch_hub_config(repo_id: str, revision: str | None) -> dict[str, Any] | None:
    """Download ONLY ``config.json`` into a throwaway directory.

    A temp dir (not the HF cache) so a rejected repo leaves no config-only
    "stub" behind for later cache probes to trip over.
    """
    import json
    import shutil

    from huggingface_hub import hf_hub_download

    def _fetch() -> Any:
        # The worker owns its temp dir end to end: on a deadline the caller
        # returns while this thread may still be writing, so cleanup must not
        # happen on the caller's side.
        tmp = tempfile.mkdtemp(prefix="rapid-mlx-preflight-")
        try:
            path = hf_hub_download(
                repo_id, "config.json", revision=revision, local_dir=tmp
            )
            with open(path, encoding="utf-8") as handle:
                return json.load(handle)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    try:
        parsed = _call_with_deadline(_fetch)
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def _hub_dtype(info: Any) -> str | None:
    params = getattr(getattr(info, "safetensors", None), "parameters", None)
    if not isinstance(params, dict) or not params:
        return None
    floats: list[str] = [
        str(key).lower() for key in params if str(key).upper() in {"BF16", "F16", "F32"}
    ]
    if len(floats) == len(params):
        best: str = max(floats, key=lambda key: params[key.upper()])
        return best
    return None


def _hub_params(info: Any) -> int | None:
    """Parameter count from the safetensors index or the GGUF header."""
    total = getattr(getattr(info, "safetensors", None), "total", None)
    if not isinstance(total, int):
        gguf = getattr(info, "gguf", None)
        total = gguf.get("total") if isinstance(gguf, dict) else None
    return total if isinstance(total, int) and total > 0 else None


def _card_get(card: Any, key: str) -> Any:
    try:
        return card.get(key) if card is not None else None
    except Exception:
        return None


def hub_tags(info: Any) -> tuple[str, ...]:
    tags = getattr(info, "tags", None)
    return (
        tuple(t for t in tags if isinstance(t, str)) if isinstance(tags, list) else ()
    )


def quantized_from(tags: tuple[str, ...]) -> tuple[str, ...]:
    """Repos a Hub repo declares itself a quantization of."""
    prefix = "base_model:quantized:"
    return tuple(t[len(prefix) :] for t in tags if t.startswith(prefix) and "/" in t)


def card_license(card: Any) -> str | None:
    value = _card_get(card, "license")
    return value if isinstance(value, str) and value else None


def inspect_hub(repo_id: str, *, raise_errors: bool = False) -> Inspection | None:
    """Metadata for a Hub repo, or ``None`` when it cannot be read."""
    try:
        from huggingface_hub import model_info

        info = _call_with_deadline(model_info, repo_id, files_metadata=True)
    except Exception:
        if raise_errors:
            raise
        return None
    from rapid_mlx.telemetry.model_id import _revoke_proof, note_hub_fetch

    if (
        getattr(info, "private", None) is False
        and getattr(info, "gated", None) is False
    ):
        note_hub_fetch(repo_id)
    elif getattr(info, "private", None) is True or getattr(info, "gated", None):
        _revoke_proof(repo_id)
    siblings = getattr(info, "siblings", None) or []
    files = tuple(
        name
        for name in (getattr(s, "rfilename", None) for s in siblings)
        if isinstance(name, str)
    )
    from rapid_mlx._download_gate import _sibling_size

    nested_dirs = nested_checkpoint_dirs(files)
    weight_bytes = sum(
        _sibling_size(s) for s in siblings if is_runtime_weight(s.rfilename)
    )
    summary = getattr(info, "config", None)
    config = dict(summary) if isinstance(summary, dict) else {}
    tokenizer_config = config.pop("tokenizer_config", None)
    has_template: bool | None = None
    if any(
        name == "chat_template.jinja" or name == "chat_template.json" for name in files
    ):
        has_template = True
    elif isinstance(tokenizer_config, dict):
        has_template = bool(tokenizer_config.get("chat_template"))
    return Inspection(
        ref=repo_id,
        is_local=False,
        files=files,
        weight_bytes=weight_bytes,
        config=config,
        has_chat_template=has_template,
        dtype=_hub_dtype(info),
        revision=getattr(info, "sha", None),
        params=_hub_params(info),
        quantized_from=quantized_from(hub_tags(info)),
        license=card_license(getattr(info, "card_data", None)),
        tags=hub_tags(info),
        download_bytes=sum(
            _sibling_size(s)
            for s in siblings
            if not in_nested_checkpoint(s.rfilename, nested_dirs)
        )
        or None,
        public=getattr(info, "private", None) is False
        and getattr(info, "gated", None) is False,
    )


def inspect_local(path: str) -> Inspection | None:
    """Metadata for a local model directory or a single weight file."""
    target = Path(path)
    try:
        if target.is_file():
            return Inspection(
                ref=path,
                is_local=True,
                files=(target.name,),
                weight_bytes=0,
            )
        if not target.is_dir():
            return None
        files = tuple(sorted(entry.name for entry in target.iterdir()))
        weight_bytes = sum(
            (target / name).stat().st_size for name in files if is_runtime_weight(name)
        )
    except OSError:
        return None
    from rapid_mlx.model_metadata import read_local_model_metadata

    metadata = read_local_model_metadata(path)
    config = dict(metadata.config or {}) if metadata is not None else {}
    has_template = metadata.chat_template is not None if metadata is not None else None
    dtype = config.get("torch_dtype") or config.get("dtype")
    return Inspection(
        ref=path,
        is_local=True,
        files=files,
        weight_bytes=weight_bytes,
        config=config,
        has_chat_template=has_template if config else None,
        dtype=dtype if isinstance(dtype, str) else None,
    )


# --------------------------------------------------------------------------
# Verdict


def _format_label(inspection: Inspection, bad_format: str | None) -> str:
    if bad_format == "gguf":
        return "GGUF"
    if bad_format == "pytorch":
        return "PyTorch .bin"
    bits = _quant_bits(inspection.config)
    if bits is not None:
        return f"MLX · {bits}-bit"
    if inspection.dtype:
        return f"safetensors · {inspection.dtype.lower().replace('bfloat16', 'bf16')}"
    return "safetensors"


def physical_ram_bytes() -> int | None:
    try:
        import psutil

        total = int(psutil.virtual_memory().total)
    except Exception:
        return None
    return total if total > 0 else None


def _mlx_recommended_working_set_bytes() -> int | None:
    try:
        import mlx.core as mx

        value = int(mx.device_info().get("max_recommended_working_set_size", 0))
        return value if value > 0 else None
    except Exception:
        return None


def mlx_recommended_working_set_bytes() -> int | None:
    """Return Metal's reported working-set limit, when available."""
    return _mlx_recommended_working_set_bytes()


def metal_working_set_bytes(ram_bytes: int | None) -> int | None:
    return _working_set_budget(ram_bytes, _mlx_recommended_working_set_bytes())


def _working_set_budget(ram_bytes: int | None, recommended: int | None) -> int | None:
    if recommended is not None:
        return min(recommended, ram_bytes) if ram_bytes is not None else recommended
    if not ram_bytes:
        return None
    fraction = (
        _SMALL_MAC_METAL_FRACTION
        if ram_bytes <= _SMALL_MAC_RAM_LIMIT
        else _LARGE_MAC_METAL_FRACTION
    )
    return int(ram_bytes * fraction)


def evaluate(
    inspection: Inspection,
    *,
    refuse_oversize: bool,
    supported: frozenset[str] | None,
    ram_bytes: int | None,
) -> Verdict:
    """Decide whether ``inspection`` can run; never raises."""
    bad_format = classify_format(inspection.files)
    label = _format_label(inspection, bad_format)
    model_type = inspection.config.get("model_type")
    model_type = model_type if isinstance(model_type, str) else None
    if bad_format is not None:
        return Verdict(
            failure=UNSUPPORTED_FORMAT,
            format_label=label,
            model_type=model_type,
            architecture_supported=None,
            gguf_quants=gguf_quants(inspection.files),
        )
    arch_ok = architecture_supported(
        inspection.config, supported, chat_template=inspection.has_chat_template
    )
    est = None
    fit = "unknown"
    if inspection.weight_bytes > 0 and ram_bytes:
        est = int(
            inspection.weight_bytes * (1 + _SERVE_OVERHEAD_FRACTION)
            + _SERVE_OVERHEAD_BYTES
        )
        if inspection.weight_bytes >= ram_bytes:
            fit = "no"
        elif est <= ram_bytes * _COMFORTABLE_FRACTION:
            fit = "yes"
        else:
            fit = "tight"
    failure = None
    if arch_ok is False:
        failure = UNSUPPORTED_ARCHITECTURE
    elif fit == "no" and refuse_oversize:
        failure = INSUFFICIENT_MEMORY
    return Verdict(
        failure=failure,
        format_label=label,
        model_type=model_type,
        architecture_supported=arch_ok,
        est_memory_bytes=est,
        ram_bytes=ram_bytes,
        fit=fit,
    )


# --------------------------------------------------------------------------
# Rendering


def _gb(num_bytes: int) -> str:
    value = num_bytes / _GIB
    return f"{value:.1f} GB" if value < 10 else f"{value:.0f} GB"


def _hf_search_url(ref: str) -> str:
    from urllib.parse import quote

    name = ref.rstrip("/").rsplit("/", 1)[-1]
    name = re.sub(r"[-_.]?gguf$", "", name, flags=re.IGNORECASE) or name
    return f"https://huggingface.co/models?search={quote(name)}%20mlx"


def _family_size(ref: str) -> tuple[str, str] | None:
    """Match an explicit family and parameter size, without guessing from architecture."""
    name = ref.rstrip("/").rsplit("/", 1)[-1].lower()
    match = re.search(r"^(.+?)[-_](\d+(?:\.\d+)?[bm])(?:[-_]|$)", name)
    if match is None:
        return None
    return re.sub(r"[^a-z0-9]", "", match[1]), match[2]


def _same_family_size_aliases(ref: str) -> list[str]:
    identity = _family_size(ref)
    if identity is None:
        return []
    try:
        from rapid_mlx.model_aliases import (
            draft_only_conflict,
            list_builtin_aliases,
        )

        aliases = list_builtin_aliases()
        return [
            alias
            for alias in aliases
            if _family_size(alias) == identity and draft_only_conflict(alias) is None
        ][:3]
    except Exception:
        return []


def render_architecture_guidance(
    ref: str, config: dict[str, Any], model_type: str | None
) -> list[str]:
    """Local-only help shared by preflight and a later loader failure."""
    if _unsupported_inkling2_layout(config):
        return [
            "✗ This Inkling 2 weight layout is not supported.",
            "  Use the supported build: rapid-mlx serve inkling-2-mini-4bit",
        ]
    architecture = config.get("architectures")
    names = (
        [name for name in architecture if isinstance(name, str)]
        if isinstance(architecture, (list, tuple))
        else []
    )
    identity = model_type or (names[0] if names else "unknown")
    lines = [f"✗ Architecture {identity} is not supported yet."]
    if names:
        lines.append(f"  config architectures: {', '.join(names[:3])}")
    aliases = _same_family_size_aliases(ref)
    if aliases:
        lines.append("  Supported catalog aliases in the same family and size:")
        lines.extend(f"    rapid-mlx serve {alias}" for alias in aliases)
    else:
        lines.append(f"  Bring your own model guide: {BYOM_DOCS_URL}")
    return lines


def render_failure(
    inspection: Inspection, verdict: Verdict, *, search_hint: bool = True
) -> list[str]:
    nothing = "" if inspection.is_local else " Nothing was downloaded."
    shown = inspection.ref
    if verdict.failure == UNSUPPORTED_FORMAT and verdict.format_label == "GGUF":
        shown_quants = list(verdict.gguf_quants[:_MAX_QUANTS_SHOWN])
        if len(verdict.gguf_quants) > _MAX_QUANTS_SHOWN:
            shown_quants.append("…")
        quants = f" ({', '.join(shown_quants)})" if shown_quants else ""
        lines = [
            f"! {shown} only has GGUF files{quants}.",
            f"  Rapid-MLX runs MLX and safetensors weights, not GGUF.{nothing}",
        ]
        if not inspection.is_local and search_hint:
            lines += [
                "  Look for an MLX build of the same model:",
                f"    {_hf_search_url(shown)}",
            ]
        return lines
    if verdict.failure == UNSUPPORTED_FORMAT:
        return [
            f"! {shown} only has PyTorch .bin weights.",
            f"  Rapid-MLX loads safetensors (MLX or Hugging Face format).{nothing}",
            "  Look for a safetensors or MLX build of the same model.",
        ]
    if verdict.failure == UNSUPPORTED_ARCHITECTURE:
        version = _mlx_lm_version()
        runtime = f" (mlx-lm {version})" if version else ""
        lines = render_architecture_guidance(
            shown, inspection.config, verdict.model_type
        )
        lines.insert(
            1, f"  This Rapid-MLX install{runtime} has no loader for it.{nothing}"
        )
        return lines
    assert verdict.est_memory_bytes is not None and verdict.ram_bytes is not None
    return [
        f"✗ {shown} needs ~{_gb(verdict.est_memory_bytes)} of memory; "
        f"this Mac has {_gb(verdict.ram_bytes)}.",
        f"  Its weights alone are {_gb(inspection.weight_bytes)}.{nothing}",
        "  Pick a smaller or more quantized build: rapid-mlx models",
    ]


def render_pass(inspection: Inspection, verdict: Verdict) -> list[str]:
    size = f" · {_gb(inspection.weight_bytes)}" if inspection.weight_bytes else ""
    lines = [
        "✓ Checked before download",
        f"  Format        {verdict.format_label}{size}",
    ]
    if verdict.model_type:
        state = "supported" if verdict.architecture_supported else "not verified"
        lines.append(f"  Architecture  {verdict.model_type} ({state})")
    if inspection.has_chat_template is True:
        lines.append("  Chat template found")
    elif inspection.has_chat_template is False:
        lines.append(
            "  Chat template none — likely a base model; prefer /v1/completions"
        )
    if verdict.fit != "unknown":
        assert verdict.est_memory_bytes is not None and verdict.ram_bytes is not None
        lines.append(
            f"  Fits your Mac {verdict.fit} · "
            f"~{_gb(verdict.est_memory_bytes)} of {_gb(verdict.ram_bytes)}"
        )
    return lines


# --------------------------------------------------------------------------
# CLI hook


def _cli_version() -> str:
    try:
        from importlib.metadata import version

        return version("rapid-mlx")
    except Exception:
        return "dev"


def gguf_format_requested(fmt: object) -> bool:
    return isinstance(fmt, str) and fmt.strip().lower() == "gguf"


GGUF_FORMAT_MESSAGE = (
    "Rapid-MLX cannot run GGUF files, so `--format gguf` is not available. "
    "Pick an MLX variant (e.g. --bits 4) or pull the repo without a selector."
)


def _is_catalog_or_registry_model(name: str) -> bool:
    from rapid_mlx.audio.registry import resolve_audio_alias
    from rapid_mlx.model_aliases import resolve_profile

    return resolve_profile(name) is not None or resolve_audio_alias(name) is not None


def _target_status(args: Any) -> tuple[str | None, tuple[str, bool] | None]:
    """``(unchecked outcome, target)`` for these args.

    ``target`` is ``(ref, is_local)`` when the preflight applies. Otherwise
    the outcome names why a bring-your-own model was NOT checked (a
    ``byom_preflight`` telemetry value: ``skipped`` / ``no_verdict`` /
    ``cached``), or is ``None`` for catalog models and selector pulls.
    """
    command = getattr(args, "command", None)
    model = getattr(args, "model", None)
    if command not in ("serve", "pull") or not isinstance(model, str) or not model:
        return None, None
    skipped = bool(getattr(args, "no_preflight", False))
    if command == "pull" and (
        getattr(args, "bits", None) is not None
        or getattr(args, "format", None) is not None
    ):
        return None, None
    from rapid_mlx.models.deepseek_v41_native.artifacts_1214 import is_flash_1214

    if is_flash_1214(model):
        return None, None
    if os.path.exists(model):
        return ("skipped", None) if skipped else (None, (model, True))
    if "/" not in model or _is_catalog_or_registry_model(model):
        return None, None
    if skipped:
        return "skipped", None
    from rapid_mlx._download_gate import is_repo_cached
    from rapid_mlx.model_metadata import hub_offline_mode_active

    # Offline first, exactly like origin/main: offline mode never probes the
    # cache, so an offline run is "no_verdict" even for a cached repo.
    if hub_offline_mode_active():
        return "no_verdict", None
    if is_repo_cached(model):
        return "cached", None
    return None, (model, False)


def preflight_target(args: Any) -> tuple[str, bool] | None:
    """``(ref, is_local)`` when the preflight applies to these args."""
    return _target_status(args)[1]


def _funnel() -> Any:
    from rapid_mlx.telemetry import byom_funnel

    return byom_funnel


def _suggestion_kind(hints: list[str], found_build: bool) -> str:
    if found_build:
        return "mlx_build"
    return "catalog" if hints else "none"


def _emit_rejection(args: Any, exc: PreflightRejectedError) -> None:
    shown = getattr(args, "_original_alias", None) or args.model
    if args.command == "serve":
        from rapid_mlx.telemetry.model_events import emit_model_serve_failed
        from rapid_mlx.telemetry.server_start import set_failure_stage

        set_failure_stage("preflight")
        emit_model_serve_failed(exc, alias_or_path=shown, failure_stage="preflight")
    elif args.command == "pull":
        # Only ``pull`` is a pull. chat/run/bench rejections used to be
        # recorded as pull failures here; they neither pull nor serve, so
        # they emit no lifecycle failure event.
        from rapid_mlx.telemetry.model_events import emit_model_pull_failed

        emit_model_pull_failed(exc, model_ref=shown)


def _note_uncataloged_serve(args: Any) -> None:
    """Identify local models whose catalog compatibility has not been tested."""
    ref = str(getattr(args, "_original_alias", None) or getattr(args, "model", ""))
    if (
        args.command == "serve"
        and not getattr(args, "_serve_default_selected", False)
        and not _is_catalog_or_registry_model(ref)
    ):
        from rapid_mlx.local_models import serve_startup_note

        serve_startup_note(
            args,
            f"  Note: {ref} is not in the Rapid-MLX catalog, "
            "so it has not been catalog-tested here.",
        )


@dataclass(frozen=True)
class CatalogMemoryFit:
    estimate_bytes: int | None
    estimate_source: str
    budget_bytes: int | None
    ram_bytes: int | None
    fits: bool | None
    fit_basis: str
    floor_gib: float | None


# ``serve --ssd-offload`` sets this switch before any admission check runs.
SSD_OFFLOAD_ENV = "RAPID_MLX_QWEN4_PLE_OFFLOAD"


def ssd_offload_requested() -> bool:
    from rapid_mlx._env import env_truthy

    return env_truthy(SSD_OFFLOAD_ENV)


def effective_memory_profile(profile: Any) -> Any:
    """Return ``profile`` with its SSD-offload floors when the user opted in."""
    ssd_floor = getattr(profile, "ssd_offload_min_memory_gb", None)
    if profile is None or ssd_floor is None or not ssd_offload_requested():
        return profile
    resident = getattr(profile, "ssd_offload_resident_memory_gb", None)
    return replace(
        profile,
        min_memory_gb=ssd_floor,
        resident_memory_gb=resident or profile.resident_memory_gb,
    )


def resident_inspection(
    profile: Any, inspection: Inspection, ram_bytes: int | None
) -> Inspection | None:
    """Size ``inspection`` by what serve keeps in memory for a catalog alias.

    A catalog entry with a qualified resident footprint keeps part of its
    weights on SSD, so the on-disk payload overstates memory. ``None`` means
    serve's enforced memory floor refuses this Mac. Other profiles are
    returned unchanged.
    """
    profile = effective_memory_profile(profile)
    resident = getattr(profile, "resident_memory_gb", None)
    if resident is None:
        return inspection
    if _enforced_memory_floor(profile, ram_bytes):
        return None
    return replace(
        inspection, weight_bytes=min(inspection.weight_bytes, int(resident * _GIB))
    )


def ssd_offload_hint(profile: Any, alias: str, ram_bytes: int | None) -> str | None:
    """Tell a user on a mid-size Mac that ``--ssd-offload`` makes this fit."""
    ssd_floor = getattr(profile, "ssd_offload_min_memory_gb", None)
    if ssd_floor is None or ram_bytes is None or ssd_offload_requested():
        return None
    if ram_bytes < ssd_floor * _GIB:
        return None
    return (
        f"  This Mac can run it in SSD mode (keeps large embedding tables on "
        f"SSD, needs {ssd_floor:g} GB):\n"
        f"    rapid-mlx serve {alias} --ssd-offload"
    )


def _enforced_memory_floor(profile: Any, ram_bytes: int | None) -> bool:
    profile = effective_memory_profile(profile)
    floor = profile.min_memory_gb
    return bool(
        getattr(profile, "enforce_min_memory", False)
        and floor is not None
        and ram_bytes is not None
        and ram_bytes < floor * _GIB
    )


@dataclass(frozen=True)
class MemoryRefusal:
    kind: str
    floor_gb: float | None
    ram_bytes: int | None
    footprint_bytes: int | None
    budget_bytes: int | None


def catalog_memory_fit(
    alias: str, *, ram_bytes: int | None, recommended_working_set_bytes: int | None
) -> CatalogMemoryFit:
    """Estimate catalog memory and apply serve's fit rules without I/O.

    Apply the same memory rules to serve and benchmark. Errors produce an
    unknown result.
    """
    unknown = CatalogMemoryFit(None, "unknown", None, None, None, "unknown", None)
    try:
        from rapid_mlx.model_aliases import resolve_profile
        from rapid_mlx.model_sizes import size_bytes
        from rapid_mlx.recommendations import recommendation_footprint_gb
        from rapid_mlx.runtime.resident_models import measured_image_estimate_bytes

        profile = effective_memory_profile(resolve_profile(alias))
        if profile is None:
            return unknown
        budget = _working_set_budget(ram_bytes, recommended_working_set_bytes)
        try:
            measured = recommendation_footprint_gb(alias)
        except Exception:
            measured = None
        try:
            weights = size_bytes(profile.hf_path)
        except Exception:
            weights = None
        resident = (
            int(profile.resident_memory_gb * _GIB)
            if profile.modality == "text" and profile.resident_memory_gb is not None
            else None
        )
        image_estimate = None
        if profile.modality in ("image", "image-gen", "video-gen"):
            image_estimate = measured_image_estimate_bytes(alias)
            if image_estimate is None:
                image_estimate = measured_image_estimate_bytes(profile.hf_path)
        if image_estimate is not None:
            curated = int(measured * _GIB) if measured is not None else None
            if curated is not None and curated > image_estimate:
                estimate, source = curated, "curated_footprint"
            else:
                estimate, source = image_estimate, "measured_peak"
        elif resident is not None:
            estimate, source = resident, "curated_footprint"
        elif measured is not None:
            estimate, source = int(measured * _GIB), "curated_footprint"
        elif weights is not None:
            estimate = int(
                weights * (1 + _SERVE_OVERHEAD_FRACTION) + _SERVE_OVERHEAD_BYTES
            )
            source = "weights_estimate"
        else:
            estimate, source = None, "unknown"
        floor = profile.min_memory_gb
        fits: bool | None
        if _enforced_memory_floor(profile, ram_bytes):
            fits, basis = False, "memory_floor"
        elif floor is not None and ram_bytes is not None and ram_bytes >= floor * _GIB:
            # The published catalog minimum is the admission contract. Peaks
            # measured on larger hosts and image generation headroom are
            # planning estimates, so they do not refuse a supported Mac. The
            # weights themselves must still fit Metal's working set.
            resident_weights = resident if resident is not None else weights
            fits = not (
                recommended_working_set_bytes is not None
                and resident_weights is not None
                and budget is not None
                and resident_weights > budget
            )
            basis = "memory_floor"
        elif profile.modality != "text" and floor is not None and ram_bytes is not None:
            fits, basis = False, "memory_floor"
        else:
            fits = (
                estimate <= budget
                if estimate is not None and budget is not None
                else None
            )
            basis = "gpu_budget" if fits is not None else "unknown"
        return CatalogMemoryFit(estimate, source, budget, ram_bytes, fits, basis, floor)
    except Exception:
        return unknown


def catalog_memory_refusal(
    alias: str,
    *,
    ram_bytes: int | None,
    recommended_working_set_bytes: int | None,
    cached: bool,
) -> MemoryRefusal | None:
    """Return serve's catalog admission decision, without probing the host."""
    try:
        from rapid_mlx.model_aliases import resolve_profile
        from rapid_mlx.model_sizes import size_bytes

        profile = effective_memory_profile(resolve_profile(alias))
        if profile is None:
            return None
        if _enforced_memory_floor(profile, ram_bytes):
            return MemoryRefusal(
                "memory_floor", profile.min_memory_gb, ram_bytes, None, None
            )
        if cached:
            return None
        result = catalog_memory_fit(
            alias,
            ram_bytes=ram_bytes,
            recommended_working_set_bytes=recommended_working_set_bytes,
        )
        if result.fits is not False:
            return None
        if (
            result.fit_basis == "memory_floor"
            and result.floor_gib is not None
            and ram_bytes is not None
            and ram_bytes < result.floor_gib * _GIB
        ):
            return MemoryRefusal(
                "memory_floor", result.floor_gib, ram_bytes, None, None
            )
        if not ram_bytes or not result.budget_bytes:
            return None
        footprint = (
            (
                int(profile.resident_memory_gb * _GIB)
                if profile.resident_memory_gb is not None
                else size_bytes(profile.hf_path)
            )
            if result.fit_basis == "memory_floor" and profile.modality == "text"
            else result.estimate_bytes
        )
        if footprint is None:
            return None
        return MemoryRefusal(
            "gpu_budget",
            profile.min_memory_gb,
            ram_bytes,
            footprint,
            result.budget_bytes,
        )
    except Exception:
        return None


def _candidate_disk_fit(
    hf_path: str, free_gb: float | None
) -> tuple[bool, bool, int | None]:
    """Return cache status, download disk fit, and known download size."""
    import rapid_mlx.cli as cli_mod
    from rapid_mlx.model_sizes import size_bytes

    try:
        cached = cli_mod._cache_runnability(hf_path) is True
    except Exception:
        cached = False
    size = size_bytes(hf_path)
    disk_fit = cached or (
        free_gb is not None
        and size is not None
        and free_gb * 1e9 >= size * (1 + cli_mod._DOWNLOAD_DISK_HEADROOM)
    )
    return cached, disk_fit, size


def _same_task_fitting_pick(
    alias: str,
    *,
    ram_bytes: int | None,
    recommended_working_set_bytes: int | None,
) -> tuple[str | None, str | None]:
    """Suggest an admitted catalog model for the refused model's primary task.

    Memory-fitting candidates rank by: supports the refused model's operations,
    already cached, fits free disk, then smallest download. Plain text preserves
    recommendation order before download size and falls back when disk is full.
    """
    try:
        from rapid_mlx.api.utils import (
            DESKTOP_HIDDEN_BROKEN_ALIASES,
            _is_sidecar_drafter,
        )
        from rapid_mlx.catalog.legacy import _main_capabilities
        from rapid_mlx.decode_expectations import detected_chip
        from rapid_mlx.model_aliases import (
            draft_only_conflict,
            list_builtin_aliases,
            resolve_profile,
        )
        from rapid_mlx.recommendations import fitting_pick, fitting_picks

        profile = resolve_profile(alias)
        if profile is None:
            return None, None
        caps = _main_capabilities(profile)
        task = caps["task_types"][0]
        ops = set(caps["operation_modes"])
        adapter = caps["runtime_adapter"]
        text_diffusion = adapter == "rapid_mlx/text_diffusion"
        budget = _working_set_budget(ram_bytes, recommended_working_set_bytes)
        plain_text = task == "text_generation" and not text_diffusion
        if plain_text and not (ram_bytes and budget):
            return None, "text"
        chip = detected_chip()
        rec_ranks: dict[str, int] = {}
        if plain_text and ram_bytes and budget:
            for rank, pick in enumerate(
                fitting_picks(ram_bytes / _GIB, budget / _GIB, exclude=alias, chip=chip)
            ):
                rec_ranks.setdefault(pick, rank)

        label = task.replace("_", " ")
        if task == "image_generation" and "text_to_image" not in ops:
            label = "image editing"
        elif text_diffusion or plain_text:
            label = "text"

        import rapid_mlx.cli as cli_mod

        free_gb = cli_mod._recipe_free_disk_gb()
        candidates: list[tuple[bool, bool, bool, int, float, str]] = []
        for candidate in sorted(list_builtin_aliases()):
            candidate_profile = resolve_profile(candidate)
            if (
                candidate_profile is None
                or candidate_profile.experimental
                or candidate_profile.hf_path == profile.hf_path
                or candidate.casefold() == alias.casefold()
                or draft_only_conflict(candidate) is not None
            ):
                continue
            candidate_caps = _main_capabilities(candidate_profile)
            if (
                candidate_caps["task_types"][0] != task
                or (text_diffusion and candidate_caps["runtime_adapter"] != adapter)
                or (
                    plain_text
                    and (
                        candidate_caps["runtime_adapter"] == "rapid_mlx/text_diffusion"
                        or candidate in DESKTOP_HIDDEN_BROKEN_ALIASES
                        or _is_sidecar_drafter(candidate_profile)
                    )
                )
            ):
                continue
            if (
                catalog_memory_refusal(
                    candidate,
                    ram_bytes=ram_bytes,
                    recommended_working_set_bytes=recommended_working_set_bytes,
                    cached=False,
                )
                is not None
            ):
                continue
            fit = catalog_memory_fit(
                candidate,
                ram_bytes=ram_bytes,
                recommended_working_set_bytes=recommended_working_set_bytes,
            )
            if fit.fits is True:
                cached, disk_fit, size = _candidate_disk_fit(
                    candidate_profile.hf_path, free_gb
                )
                candidates.append(
                    (
                        not ops.issubset(candidate_caps["operation_modes"]),
                        not cached,
                        not disk_fit,
                        rec_ranks.get(candidate, 1 << 30) if plain_text else 0,
                        size if size is not None else float("inf"),
                        candidate,
                    )
                )
        candidates.sort()
        for entry in candidates:
            # Plain text suggests the best cached or downloadable candidate.
            not_cached, no_disk_fit = entry[1], entry[2]
            if not plain_text or not (not_cached and no_disk_fit):
                return entry[-1], label
        if (plain_text or text_diffusion) and ram_bytes and budget:
            return fitting_pick(
                ram_bytes / _GIB, budget / _GIB, exclude=alias, chip=chip
            ), label
        return None, label
    except Exception:
        return None, None


_FOOTPRINT_NOTICES_SHOWN: set[str] = set()


def inform_if_footprint_exceeds_memory(
    model_ref: str,
    *,
    original_alias: str | None = None,
    estimated_bytes: int | None = None,
    stream: Any = None,
) -> bool:
    """Print one informational line if estimated footprint exceeds physical RAM.

    Never blocks, raises, or prompts. Printed at most once per model per
    process, so preflight and the pull path cannot repeat it. Returns True
    when a line was printed.
    """
    try:
        shown = original_alias or model_ref
        if shown in _FOOTPRINT_NOTICES_SHOWN:
            return False
        ram = physical_ram_bytes()
        if not ram:
            return False
        est = estimated_bytes
        if est is None:
            lookup = original_alias or model_ref
            fit = catalog_memory_fit(
                lookup, ram_bytes=ram, recommended_working_set_bytes=None
            )
            est = fit.estimate_bytes
            if est is None:
                from rapid_mlx.model_sizes import size_bytes

                weights = size_bytes(model_ref)
                if weights is not None:
                    est = int(
                        weights * (1 + _SERVE_OVERHEAD_FRACTION) + _SERVE_OVERHEAD_BYTES
                    )
        if est is None or est <= ram:
            return False
        from rapid_mlx.recommendations import memory_tier_recommendation

        _FOOTPRINT_NOTICES_SHOWN.add(shown)
        rec = memory_tier_recommendation(
            ram / _GIB, exclude=shown, max_footprint_gb=est / _GIB
        )
        target_stream = stream if stream is not None else sys.stderr
        if rec:
            print(
                f"  Note: {shown} is estimated at ~{_gb(est)} of memory, exceeding "
                f"this Mac's {_gb(ram)}; recommended for this Mac: "
                f"`rapid-mlx serve {rec}` — continuing download.",
                file=target_stream,
            )
        else:
            print(
                f"  Note: {shown} is estimated at ~{_gb(est)} of memory, exceeding "
                f"this Mac's {_gb(ram)} — continuing download.",
                file=target_stream,
            )
        return True
    except Exception:
        return False


def _check_catalog_memory_fit(args: Any) -> None:
    try:
        if (
            args.command not in ("serve", "pull", "chat", "run", "bench")
            or not getattr(args, "model", None)
            or getattr(args, "no_preflight", False)
            or getattr(args, "disk_stream", False)
            or os.path.exists(args.model)
        ):
            return
        from rapid_mlx.cli import _cache_runnability
        from rapid_mlx.model_aliases import resolve_profile
        from rapid_mlx.models.deepseek_v41_native.artifacts_1214 import (
            flash_1214_cache_status,
            is_flash_1214,
        )

        alias = getattr(args, "_original_alias", None) or args.model
        profile = resolve_profile(alias)
        if profile is None:
            return
        cached = (
            flash_1214_cache_status().missing_bytes == 0
            if is_flash_1214(args.model)
            else _cache_runnability(profile.hf_path) is True
        )
        if args.command == "pull" and cached:
            return
        ram = physical_ram_bytes()
        # The public wrapper delegates through the private name for compatibility.
        recommended = mlx_recommended_working_set_bytes()
        result = catalog_memory_refusal(
            alias,
            ram_bytes=ram,
            recommended_working_set_bytes=recommended,
            cached=cached,
        )
        # ``pull`` applies the same admission decision as an uncached
        # ``serve`` (#6222): a Mac that cannot load the alias must not be
        # asked to download it first. ``--no-preflight`` remains the escape
        # hatch for moving files to a bigger Mac.
        if result is None:
            return
        # ``serve`` keeps the full admission decision, GPU-budget rule
        # included. The first-download entry points refuse only below the
        # published floor: a Mac that meets the floor loads the alias once
        # it is cached (cached models skip the budget rule), so refusing
        # the download would remove the only path that works today on such
        # machines (#6222 review). Floor values themselves stay the
        # maintainer's call.
        if args.command != "serve" and result.kind != "memory_floor":
            return
        budget = result.budget_bytes or _working_set_budget(ram, None)
        footprint = result.footprint_bytes
        if ram is None or (
            result.kind != "memory_floor" and (footprint is None or budget is None)
        ):
            return
    except Exception:
        return

    pick, label = _same_task_fitting_pick(
        alias, ram_bytes=ram, recommended_working_set_bytes=recommended
    )

    if result.kind == "memory_floor":
        print(
            f"\n  ✗ {alias} needs a Mac with at least {result.floor_gb:g} GB "
            f"of unified memory; this Mac has {_gb(ram)}.",
            file=sys.stderr,
        )
        if hint := ssd_offload_hint(profile, alias, ram):
            print(hint, file=sys.stderr)
    elif footprint is not None and budget is not None:
        print(
            f"\n  ✗ {alias} needs ~{_gb(footprint)} of GPU memory; "
            f"this Mac's GPU can use about {_gb(budget)} of its {_gb(ram)}.",
            file=sys.stderr,
        )
    if profile.modality == "image-gen":
        print(
            "  The image estimate includes the model, text encoder, VAE "
            "and generation headroom at the default image size.",
            file=sys.stderr,
        )
    print("  Nothing was downloaded.", file=sys.stderr)
    if pick:
        print(
            f"  A model that fits this Mac: rapid-mlx {args.command} {pick}",
            file=sys.stderr,
        )
        try:
            import rapid_mlx.cli as cli_mod

            pick_profile = resolve_profile(pick)
            free_gb = cli_mod._recipe_free_disk_gb()
            if pick_profile is not None:
                cached, disk_fit, size = _candidate_disk_fit(
                    pick_profile.hf_path, free_gb
                )
                if (
                    not cached
                    and not disk_fit
                    and free_gb is not None
                    and size is not None
                ):
                    required = size * (1 + cli_mod._DOWNLOAD_DISK_HEADROOM) / 1e9
                    print(
                        f"  It is not downloaded yet and needs ~{required:.1f} GB "
                        f"of free disk; {free_gb:.1f} GB is free.",
                        file=sys.stderr,
                    )
        except Exception:
            pass
    elif label is not None and label != "text":
        print(f"  No {label} model in the catalog fits this Mac.", file=sys.stderr)
        print("  See every model and its size: rapid-mlx models --all", file=sys.stderr)
    else:
        print(
            "  Pick a smaller or more quantized build: rapid-mlx models",
            file=sys.stderr,
        )
    print(
        "    (To download anyway, for example to move the files to a bigger Mac, "
        "re-run with --no-preflight.)\n"
        if args.command == "pull"
        else "    (Think this is wrong? Re-run with --no-preflight to skip this check.)\n",
        file=sys.stderr,
    )
    _emit_rejection(args, PreflightRejectedError(INSUFFICIENT_MEMORY))
    exc = SystemExit(1)
    from rapid_mlx.telemetry.server_start import set_exit_reason

    set_exit_reason("memory_refused", exc=exc)
    raise exc from PreflightRejectedError(INSUFFICIENT_MEMORY)


def evaluate_inspection(
    inspection: Inspection, *, refuse_oversize: bool
) -> tuple[Inspection, Verdict | None]:
    """Apply the verdict, checking Hub architecture and Inkling 2 layout from config."""
    supported = supported_model_types()
    verdict = evaluate(
        inspection,
        refuse_oversize=refuse_oversize,
        supported=supported,
        ram_bytes=physical_ram_bytes(),
    )
    if not inspection.is_local and (
        verdict.failure == UNSUPPORTED_ARCHITECTURE
        or verdict.model_type == "inkling2_loop"
    ):
        # Only an architecture refusal needs confirming. For the layout check
        # an unavailable config leaves the first verdict (e.g. oversize) as is.
        unconfirmed = None if verdict.failure == UNSUPPORTED_ARCHITECTURE else verdict
        full = _fetch_hub_config(inspection.ref, inspection.revision)
        if full is None:
            return inspection, unconfirmed
        confirmed = architecture_supported(
            full, supported, chat_template=inspection.has_chat_template
        )
        if confirmed is None:
            return inspection, unconfirmed
        inspection = replace(inspection, config=full)
        verdict = evaluate(
            inspection,
            refuse_oversize=refuse_oversize,
            supported=supported,
            ram_bytes=verdict.ram_bytes,
        )
    return inspection, verdict


def run_cli_preflight(args: Any, *, spinner_factory: Callable[[str], Any]) -> None:
    """Run the preflight for ``serve``/``pull`` args; exit 1 on a rejection.

    Cached or offline uncataloged serve targets receive a compatibility note.
    Unreadable local metadata stays silent. On an interactive terminal a passing
    check prints a short summary before the download starts.
    """
    funnel = _funnel()
    funnel.begin(
        (getattr(args, "_original_alias", None), getattr(args, "model", None)),
        ref_form=getattr(args, "_ref_form", None),
    )
    if args.command == "pull" and gguf_format_requested(getattr(args, "format", None)):
        print(f"\n  Error: {GGUF_FORMAT_MESSAGE}", file=sys.stderr)
        _emit_rejection(args, PreflightRejectedError(UNSUPPORTED_FORMAT))
        raise SystemExit(1)
    unchecked, target = _target_status(args)
    if target is None:
        if unchecked in ("cached", "no_verdict"):
            _note_uncataloged_serve(args)
        if unchecked is not None:
            funnel.set_preflight(unchecked)
        _check_catalog_memory_fit(args)
        return
    ref, is_local = target
    # Until a verdict lands, an interrupted or unreadable check is no verdict.
    funnel.set_preflight("no_verdict")
    if is_local:
        inspection = inspect_local(ref)
    else:
        with spinner_factory(f"Checking {ref.split('/')[-1]} …"):
            inspection = inspect_hub(ref)
    if inspection is None:
        return
    if is_local:
        _note_uncataloged_serve(args)
    display_inspection, verdict = evaluate_inspection(
        inspection,
        refuse_oversize=args.command == "serve"
        and not getattr(args, "disk_stream", False),
    )
    if verdict is None:
        return
    if display_inspection is not inspection and verdict.architecture_supported is True:
        # Preserve the existing CLI's silent full-config confirmation path.
        funnel.set_preflight("passed")
        return
    display_verdict = verdict
    if verdict.failure is not None:
        from rapid_mlx.byom.alternatives import suggest

        suggested: list[str] = []
        if verdict.failure != UNSUPPORTED_ARCHITECTURE:
            with spinner_factory("Looking for a model that runs here …"):
                hints, found_build = suggest(
                    inspection,
                    verdict,
                    command=args.command,
                    supported=supported_model_types(),
                    ram_bytes=verdict.ram_bytes or physical_ram_bytes(),
                    targets=suggested,
                )
        else:
            hints, found_build = [], False
        print("", file=sys.stderr)
        lines = render_failure(
            display_inspection, display_verdict, search_hint=not found_build
        )
        for line in lines + hints:
            print(f"  {line}", file=sys.stderr)
        print(
            "    (Think this is wrong? Re-run with --no-preflight to skip this check.)\n",
            file=sys.stderr,
        )
        from rapid_mlx.byom.support_request import offer

        outcome = offer(args, inspection, verdict, _cli_version())
        funnel.note_refusal(
            suggestion=_suggestion_kind(hints, found_build),
            support_request=outcome,
            suggested_refs=suggested,
        )
        _emit_rejection(args, PreflightRejectedError(verdict.failure))
        exc = SystemExit(1)
        if verdict.failure == INSUFFICIENT_MEMORY:
            from rapid_mlx.telemetry.server_start import set_exit_reason

            set_exit_reason("memory_refused", exc=exc)
        raise exc from PreflightRejectedError(verdict.failure)
    funnel.set_preflight("passed")
    if (
        not is_local
        and args.command == "pull"
        and verdict.est_memory_bytes is not None
        and verdict.ram_bytes is not None
        and verdict.est_memory_bytes > verdict.ram_bytes
    ):
        inform_if_footprint_exceeds_memory(
            ref,
            original_alias=getattr(args, "_original_alias", None),
            estimated_bytes=verdict.est_memory_bytes,
        )
    if not is_local and sys.stdout.isatty():
        print()
        for line in render_pass(inspection, verdict):
            print(f"  {line}")
