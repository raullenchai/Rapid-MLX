# SPDX-License-Identifier: Apache-2.0
"""The scheduler runs the rendered prompt with exactly one BOS."""

from types import SimpleNamespace

import pytest

from rapid_mlx.prompt_host_cache import PromptHostCache
from rapid_mlx.scheduler import Scheduler


class _Tokenizer:
    bos_token = "<s>"

    def encode(self, text, add_special_tokens=True):
        body = text.removeprefix("<s>")
        ids = [1] if body != text else []
        return [1] * add_special_tokens + ids + [ord(c) for c in body]


@pytest.mark.parametrize("cached", [False, True])
def test_scheduler_does_not_double_the_template_bos(cached):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.tokenizer = _Tokenizer()
    scheduler.config = SimpleNamespace(model_name="m")
    scheduler.prompt_host_cache = (
        PromptHostCache(max_entries=4, max_bytes=1 << 20, enabled=True)
        if cached
        else None
    )
    for _ in range(2):
        assert scheduler._encode_prompt_string("<s>a") == [1, 97]
        assert scheduler._encode_prompt_string("a") == [1, 97]
