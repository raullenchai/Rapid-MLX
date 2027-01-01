# SPDX-License-Identifier: Apache-2.0
"""Decode only the image formats Rapid-MLX supports.

Pillow picks a decoder from the file's content, not its name, and ships about
40 of them, several backed by native libraries. No Rapid-MLX feature accepts
most of those formats, so their decoders only add exposure to malformed files.
This module keeps them from being registered.

The limit is process-wide because the model libraries open images themselves.
It applies when Pillow is first imported: a text-only process never pays for
it. Saving is not affected, and decoders from other packages (such as a HEIF
plugin) keep working.
"""

from __future__ import annotations

import sys
from importlib.machinery import PathFinder

ALLOWED_FORMATS = frozenset({"AVIF", "BMP", "GIF", "JPEG", "PNG", "TIFF", "WEBP"})


def _refused(name, factory) -> bool:
    bundled = (factory.__module__ or "").startswith("PIL.")
    return bundled and name.upper() not in ALLOWED_FORMATS


def _restrict(image_module) -> None:
    for name, (factory, _) in list(image_module.OPEN.items()):
        if _refused(name, factory):
            del image_module.OPEN[name]
            image_module.ID.remove(name)

    register = image_module.register_open

    # Pillow's plugins call this when they are imported, which happens lazily
    # and in any order.
    def register_open(id, factory, accept=None) -> None:  # noqa: A002
        if not _refused(id, factory):
            register(id, factory, accept)

    image_module.register_open = register_open


class _PillowFinder:
    """Restrict ``PIL.Image`` as soon as it has been imported."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname != "PIL.Image":
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return None
        execute = spec.loader.exec_module

        def exec_module(module) -> None:
            execute(module)
            _restrict(module)

        spec.loader.exec_module = exec_module
        return spec


def install() -> None:
    """Apply the limit now if Pillow is loaded, otherwise when it is imported."""
    loaded = sys.modules.get("PIL.Image")
    if loaded is not None:
        _restrict(loaded)
    elif _PillowFinder not in sys.meta_path:
        sys.meta_path.insert(0, _PillowFinder)
