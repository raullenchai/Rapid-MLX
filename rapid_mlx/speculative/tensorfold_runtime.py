# SPDX-License-Identifier: Apache-2.0
"""The one TensorFold runtime every qualified Rapid profile is measured on.

One environment holds one ``tensorfold`` distribution, so every profile pins
the same release and source revision; a profile qualified on another revision
could not be installed beside the others.
"""

from __future__ import annotations

import shlex
import sys

SUPPORTED_VERSION = "0.6.6"
SUPPORTED_REVISION = "cb2ebf0540f42604e2759b2ddef497861e928248"
SUPPORTED_RUNTIME_URL = "https://github.com/ashhart/TensorFold.git"
# Original runtime qualification baseline.
SUPPORTED_MLX_VERSION = "0.32.3"
# Phase B checked greedy token parity for the pinned Qwen27 and Bonsai DFlash
# profiles and Gemma suffix lookup on 0.32.4 and 0.32.5. TensorFold 0.6.6 still
# declares mlx<0.32.4 on Darwin, so install that source separately.
SUPPORTED_MLX_VERSIONS = (SUPPORTED_MLX_VERSION, "0.32.4", "0.32.5")
SUPPORTED_MLX_VERSIONS_TEXT = ", ".join(SUPPORTED_MLX_VERSIONS)
# Keep aligned with the release-tested Desktop sidecar constraints.
SUPPORTED_MLX_AUDIO_VERSION = "0.5.3"
INSTALL_HINT = (
    "Install the qualified TensorFold runtime from its pinned revision with:\n"
    f'    {shlex.quote(sys.executable)} -m pip install "mlx>=0.32.4,<=0.32.5" '
    f'"mlx-audio=={SUPPORTED_MLX_AUDIO_VERSION}"\n'
    f'    {shlex.quote(sys.executable)} -m pip install --no-deps "tensorfold @ '
    f'git+{SUPPORTED_RUNTIME_URL}@{SUPPORTED_REVISION}"'
)
