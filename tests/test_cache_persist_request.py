# SPDX-License-Identifier: Apache-2.0
"""The persistence extension survives API conversion and shared forwarding."""

import pytest

from rapid_mlx.api.anthropic_adapter import anthropic_to_openai
from rapid_mlx.api.anthropic_models import AnthropicRequest
from rapid_mlx.api.models import ChatCompletionRequest, CompletionRequest
from rapid_mlx.api.responses_adapter import responses_to_openai
from rapid_mlx.api.responses_models import ResponsesRequest
from rapid_mlx.service.helpers import build_extended_sampling_kwargs


@pytest.mark.parametrize("value", [None, False, True])
@pytest.mark.parametrize("surface", ["chat", "completion", "responses", "anthropic"])
def test_cache_persist_request_extension(surface, value):
    fields = {} if value is None else {"cache_persist": value}
    messages = [{"role": "user", "content": "private prompt"}]
    if surface == "chat":
        request = ChatCompletionRequest(messages=messages, **fields)
    elif surface == "completion":
        request = CompletionRequest(prompt="private prompt", **fields)
    elif surface == "responses":
        request = responses_to_openai(
            ResponsesRequest(model="test", input="private prompt", **fields)
        )
    else:
        request = anthropic_to_openai(
            AnthropicRequest(model="test", messages=messages, max_tokens=1, **fields)
        )
    expected = value is not False
    assert request.cache_persist is expected
    assert (
        build_extended_sampling_kwargs(request).get("cache_persist", True) is expected
    )
