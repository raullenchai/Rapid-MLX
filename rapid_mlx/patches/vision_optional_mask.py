# SPDX-License-Identifier: Apache-2.0
"""Let every mlx-vlm model run without an explicit ``mask`` argument.

About fifteen mlx-vlm families (Mistral 3, Pixtral, LFM2-VL, LLaVA, ...)
declare ``mask`` as a required argument of ``Model.__call__``. The batch
generator never passes one, because each request is read on its own without
padding and the language model builds its causal mask itself. For those
families every request failed with a ``TypeError``.

Most of them ignore the argument, and the others treat ``None`` as "build the
causal mask", so a ``None`` default is all that is missing. Families that
already have a default are left alone.
"""

from __future__ import annotations

from typing import Any


def make_mask_optional(model: Any) -> bool:
    """Give a required ``mask`` parameter of ``model`` the default ``None``."""
    call = getattr(type(model), "__call__", None)
    code = getattr(call, "__code__", None)
    if call is None or code is None:
        return False
    names = code.co_varnames[: code.co_argcount]
    defaults = call.__defaults__ or ()
    required = names[: len(names) - len(defaults)]
    # Only the last required parameter can gain a default on its own.
    if not required or required[-1] != "mask":
        return False
    call.__defaults__ = (None, *defaults)
    return True
