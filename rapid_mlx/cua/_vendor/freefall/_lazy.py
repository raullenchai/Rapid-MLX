"""Package exports that load their submodule on first use (PEP 562).

A package's __init__ that imports every submodule makes each import of any
one of them pay for all: importing `freefall.safety.egress` used to build
the safety gate's rules too. With `lazy_exports`, `from pkg import Name` and
`pkg.Name` still work, and load the submodule that defines `Name` only then.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable


def lazy_exports(package: str, namespace: dict, names: dict[str, str]) -> tuple[Callable, Callable]:
    """The module `__getattr__` and `__dir__` for `package`: `names` maps an
    exported name to the relative submodule that defines it. A loaded name is
    stored in `namespace`, so it is looked up only once."""

    def __getattr__(name: str):
        sub = names.get(name)
        if sub is None:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        value = getattr(importlib.import_module(sub, package), name)
        namespace[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted(set(namespace) | set(names))

    return __getattr__, __dir__
