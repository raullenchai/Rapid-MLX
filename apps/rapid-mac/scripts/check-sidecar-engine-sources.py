#!/usr/bin/env python3
"""Check that the engine can read the library sources it depends on.

Some engine features look at the source of mlx-lm, mlx-vlm or MLX while they
run: to confirm that a library still has the code they replace, or to reuse a
kernel helper. The Desktop bundle drops most sources, and those features then
turn themselves off or fail, which no import check notices.

Run with the bundled interpreter after the sources were dropped.
"""

from __future__ import annotations

import importlib
import inspect
import pathlib
import sys


def text_fast_path() -> None:
    from rapid_mlx import batchgen_fastpath

    generate = importlib.import_module("mlx_lm.generate")

    class Idle(generate.BatchGenerator):
        def __del__(self) -> None:
            pass

    # Only the source check matters here, so stop before anything is attached.
    attached = []
    batchgen_fastpath._attach = lambda *args: attached.append(args)
    generate.BatchGenerator = Idle
    batchgen_fastpath.install_batchgen_fastpath(Idle.__new__(Idle))
    if not attached:
        raise RuntimeError("the text batch fast path does not recognise mlx-lm")


def padded_vision_batches() -> None:
    from rapid_mlx.patches import vision_batch_mask

    for family in sorted(vision_batch_mask._CUT_FAMILIES):
        language = importlib.import_module(f"mlx_vlm.models.{family}.language")
        if not vision_batch_mask._patch_early_cut(language):
            raise RuntimeError(f"the padding fix does not recognise {family}")


def vision_wrappers() -> None:
    import mlx_vlm.models as models

    missing = []
    for directory in sorted(pathlib.Path(models.__path__[0]).iterdir()):
        name = directory.name
        if not any((directory / f"{name}{end}").exists() for end in (".py", ".pyc")):
            continue
        try:
            module = importlib.import_module(f"mlx_vlm.models.{name}.{name}")
        except ImportError:  # the bundle leaves out what this model needs (OpenCV)
            continue
        for method in ("__call__", "get_input_embeddings"):
            function = getattr(getattr(module, "Model", None), method, None)
            try:
                if inspect.isfunction(function):
                    inspect.getsource(function)
            except OSError:
                missing.append(f"{name}.{method}")
    if missing:
        raise RuntimeError(f"no source for {', '.join(missing)}")


def kernel_helpers() -> None:
    from rapid_mlx.kernels import one_row_qmv
    from rapid_mlx.models import raon1_nano

    one_row_qmv._kernel(4, 64)
    raon1_nano._mlx_qdot_helpers()


CHECKS = (text_fast_path, padded_vision_batches, vision_wrappers, kernel_helpers)


def main() -> int:
    from rapid_mlx import _mlx_compat

    _mlx_compat.install()
    failed = 0
    for check in CHECKS:
        try:
            check()
        except Exception as error:
            failed += 1
            print(f"ERR: {check.__name__}: {error!r}", file=sys.stderr)
    if not failed:
        print("==> library sources the engine reads: OK")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
