# SPDX-License-Identifier: Apache-2.0
"""Tokenize a rendered prompt without doubling its beginning-of-sequence token.

Many chat templates write the BOS token into the rendered text themselves.
Encoding that text with the tokenizer's defaults adds a second one, so the
model reads a sequence its reference template never produces. This is the rule
``mlx_lm.generate`` applies: ask for special tokens unless the text already
starts with BOS. Raw completions and templates without BOS keep the defaults.

Every site that encodes a prompt must agree, or prefix-cache boundaries and
token counts drift by one from what the scheduler runs.

Ported from the community fork ``eejd/py-rapid-mlx``.
"""

from __future__ import annotations

from typing import Any


def adds_special_tokens(tokenizer: Any, prompt: str) -> bool:
    """Whether encoding ``prompt`` should let the tokenizer add BOS itself."""
    bos = getattr(tokenizer, "bos_token", None)
    return not (isinstance(bos, str) and bos and prompt.startswith(bos))


def encode_prompt(tokenizer: Any, prompt: str) -> list[int]:
    """Encode ``prompt`` with exactly one BOS when the tokenizer uses one."""
    if adds_special_tokens(tokenizer, prompt):
        return list(tokenizer.encode(prompt))
    return list(tokenizer.encode(prompt, add_special_tokens=False))
