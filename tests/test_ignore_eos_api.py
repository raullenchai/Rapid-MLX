# SPDX-License-Identifier: Apache-2.0
"""CPU-only API and scheduler contracts for ignoring model EOS tokens."""

import json
import logging
import sys
import time
from contextvars import ContextVar
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from rapid_mlx.api.models import ChatCompletionRequest, CompletionRequest
from rapid_mlx.engine.base import GenerationOutput
from rapid_mlx.service.helpers import build_extended_sampling_kwargs


@pytest.mark.parametrize("value", [None, False, True])
@pytest.mark.parametrize("chat", [False, True])
def test_request_parsing_and_forwarding(chat, value):
    fields = {} if value is None else {"ignore_eos": value}
    request = (
        ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], **fields)
        if chat
        else CompletionRequest(prompt="hi", **fields)
    )
    assert request.ignore_eos is (value is True)
    kwargs = build_extended_sampling_kwargs(request)
    if value is True:
        assert kwargs["ignore_eos"] is True
    else:
        assert "ignore_eos" not in kwargs


@pytest.mark.parametrize("fields", [{}, {"ignore_eos": False}, {"ignore_eos": True}])
def test_helper_tolerates_missing_field(fields):
    kwargs = build_extended_sampling_kwargs(SimpleNamespace(**fields))
    assert {k: v for k, v in kwargs.items() if k == "ignore_eos"} == (
        {"ignore_eos": True} if fields.get("ignore_eos") else {}
    )


class FakeEngine:
    supports_completion_logprobs = True
    tokenizer = SimpleNamespace(decode=lambda tokens: "x" * len(tokens))

    def __init__(self):
        self.calls = []

    def output(self, method, kwargs):
        self.calls.append((method, kwargs))
        count = kwargs["max_tokens"] if kwargs.get("ignore_eos") is True else 0
        return GenerationOutput(
            text="x" * count,
            new_text="x" * count,
            tokens=[1] * count,
            prompt_tokens=1,
            completion_tokens=count,
            finish_reason="length" if count else "stop",
        )

    async def generate(self, **kwargs):
        return self.output("generate", kwargs)

    async def stream_generate(self, **kwargs):
        yield self.output("stream_generate", kwargs)


@pytest.fixture
def completion_client(monkeypatch):
    from rapid_mlx.config import get_config
    from rapid_mlx.routes import completions

    batched = ModuleType("rapid_mlx.engine.batched")
    batched._admission_engine_context = ContextVar("test_engine", default=None)
    batched._admission_token_context = ContextVar("test_token", default=None)
    monkeypatch.setitem(sys.modules, "rapid_mlx.engine.batched", batched)
    engine = FakeEngine()
    for name, value in dict(
        engine=engine,
        model_name="stub-model",
        model_alias=None,
        model_path=None,
        model_registry=None,
        tool_call_parser=None,
        reasoning_parser=None,
        ready=True,
        api_key=None,
    ).items():
        monkeypatch.setattr(get_config(), name, value)
    monkeypatch.setattr(completions, "get_engine", lambda *a, **kw: engine)
    monkeypatch.setattr(
        completions, "enforce_context_length_for_prompt", lambda *a, **kw: None
    )
    app = FastAPI()
    app.include_router(completions.router)
    with TestClient(app) as client:
        yield client, engine


@pytest.mark.parametrize("value", [None, False, True])
def test_completion_nonstreaming(completion_client, value):
    client, engine = completion_client
    fields = {} if value is None else {"ignore_eos": value}
    response = client.post(
        "/v1/completions",
        json=dict(model="stub-model", prompt="hi", max_tokens=4, **fields),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["choices"][0]["finish_reason"] == (
        "length" if value is True else "stop"
    )
    assert body["choices"][0]["text"] == ("xxxx" if value is True else "")
    assert body["usage"]["completion_tokens"] == (4 if value is True else 0)
    assert len(engine.calls) == 1
    method, kwargs = engine.calls[0]
    assert method == "generate"
    assert (kwargs.get("ignore_eos") is True) is (value is True)
    if value is not True:
        assert "ignore_eos" not in kwargs


@pytest.mark.parametrize("extra", [{"logprobs": 1}, {"stream": True}, {"stop": "END"}])
def test_completion_alternate_paths(completion_client, extra):
    client, engine = completion_client
    response = client.post(
        "/v1/completions",
        json=dict(
            model="stub-model", prompt="hi", max_tokens=4, ignore_eos=True, **extra
        ),
    )
    assert response.status_code == 200, response.text
    assert len(engine.calls) == 1
    method, kwargs = engine.calls[0]
    assert method == (
        "stream_generate" if "logprobs" in extra or extra.get("stream") else "generate"
    )
    assert kwargs["ignore_eos"] is True
    if "stop" in extra:
        assert kwargs["stop"] == ["END"]
    if extra.get("stream"):
        events = [
            line[6:] for line in response.text.splitlines() if line.startswith("data: ")
        ]
        assert events[-1] == "[DONE]"
        chunks = [json.loads(event) for event in events[:-1]]
        assert chunks[-1]["choices"][0]["finish_reason"] == "length"
        assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == "xxxx"
    else:
        assert response.json()["choices"][0]["finish_reason"] == "length"
        assert response.json()["usage"]["completion_tokens"] == 4


@pytest.mark.parametrize(
    "ignore_eos,stop,reason,count,text",
    [
        (False, [], "stop", 0, ""),
        (True, [], "length", 4, "aENDz"),
        (True, ["END"], "stop", 3, "a"),
    ],
)
def test_scheduler_eos_and_user_stop_contract(ignore_eos, stop, reason, count, text):
    from rapid_mlx.request import RequestOutput, RequestStatus, SamplingParams
    from tests.test_mllm_prompt_admission_cpu import _load_function

    # Load the real tensor-free scheduler methods without initializing Metal.
    namespace = dict(
        time=time,
        logger=logging.getLogger(__name__),
        RequestOutput=RequestOutput,
        RequestStatus=RequestStatus,
        detect_repeated_token_suffix=lambda tokens: None,
    )
    path = "rapid_mlx/mllm_scheduler.py"
    _load_function(path, "_find_stop_match_in_new_window", namespace)
    match_stop = _load_function(path, "_match_user_stop", namespace, "MLLMScheduler")
    process = _load_function(
        path, "_process_batch_responses", namespace, "MLLMScheduler"
    )
    assemble_stops = _load_function(
        "rapid_mlx/scheduler.py", "_assemble_stop_tokens", {}
    )
    is_control_stop = _load_function(
        "rapid_mlx/mllm_batch_generator.py", "_is_control_stop_token", {}
    )

    class Detokenizer:
        text = ""
        last_segment = ""

        def add_token(self, token):
            self.last_segment = {0: "", 1: "a", 2: "END", 3: "z"}[token]
            self.text += self.last_segment

        def finalize(self):
            pass

    params = SamplingParams(max_tokens=4, ignore_eos=ignore_eos, stop=stop)
    batch_request = SimpleNamespace(ignore_eos=ignore_eos)
    request = SimpleNamespace(
        sampling_params=params,
        stop=stop,
        output_tokens=[],
        num_prompt_tokens=0,
        cached_tokens=0,
        first_token_time=None,
        output_text="",
        stop_text="",
        stop_text_len=0,
        stop_tail="",
    )
    scheduler = SimpleNamespace(
        processor=object(),
        running={"test": request},
        uid_to_request_id={0: "test"},
        _detokenizer_pool={"test": Detokenizer()},
        _is_harmony_family=False,
        total_prompt_tokens=0,
        total_completion_tokens=0,
        num_requests_processed=0,
        _record_terminal_performance=MagicMock(),
    )
    scheduler._match_user_stop = lambda *a, **kw: match_stop(scheduler, *a, **kw)
    model_stops = {0}
    stop_tokens = assemble_stops(params, model_stops)
    seen = []
    for index, token in enumerate([0, 1, 2, 3]):
        control_stop = is_control_stop(token, model_stops, batch_request)
        assert control_stop == (token in stop_tokens)
        response = SimpleNamespace(
            uid=0,
            request_id="test",
            token=token,
            logprobs=None,
            finish_reason="stop" if control_stop else "length" if index == 3 else None,
            token_is_stop_token=control_stop,
        )
        outputs, finished = process(scheduler, [response])
        seen.extend(outputs)
        if finished:
            assert finished == {"test"}
            break
    assert seen[-1].finished
    assert seen[-1].finish_reason == reason
    assert seen[-1].completion_tokens == count
    assert seen[-1].output_text == text
    assert "".join(output.new_text for output in seen) == text
    if stop:
        assert seen[-1].matched_stop == "END"
