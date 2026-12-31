import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from tokenizers import Tokenizer, decoders
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from rapid_mlx.models.deepseek_v41_native.http_1214 import app_options
from rapid_mlx.speculative.dflash.server import _build_app
from rapid_mlx.utils.deepseek_v41_1214 import (
    ASSISTANT,
    BOS,
    DSML,
    EOS,
    SYSTEM,
    THINK,
    THINK_END,
    USER,
)

MODEL = "deepseek-v41-flash-1214"
PATH = "/v1/chat/completions"


@pytest.fixture
def lane():
    backend = Tokenizer(
        BPE(vocab={c: i for i, c in enumerate(sorted(ByteLevel.alphabet()))}, merges=[])
    )
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens(
        [BOS, EOS, SYSTEM, USER, ASSISTANT, THINK, THINK_END, DSML]
    )
    tokenizer = SimpleNamespace(
        backend_tokenizer=backend, eos_token_id=backend.token_to_id(EOS)
    )
    state = SimpleNamespace(
        output=["scratch", "</thi", "nk>answer"], prompts=[], receipts=[], fail=False
    )

    def stream(_model, _processor, prompt, *, generation_succeeded, **_kwargs):
        assert isinstance(prompt, list)
        state.prompts.append(prompt)
        state.receipts.append(generation_succeeded)
        for i, text in enumerate(state.output, 1):
            yield SimpleNamespace(
                text=text, token=4, prompt_tokens=len(prompt), generation_tokens=i
            )
        if state.fail:
            raise RuntimeError("worker failed")

    def generate(*args, **kwargs):
        chunks = list(stream(*args, **kwargs))
        return SimpleNamespace(
            text="".join(chunk.text for chunk in chunks),
            prompt_tokens=chunks[-1].prompt_tokens,
            generation_tokens=chunks[-1].generation_tokens,
        )

    app = _build_app(
        model=object(),
        processor=tokenizer,
        runtime=SimpleNamespace(algorithm="dspark-k4", kind="dspark"),
        served_model_name=MODEL,
        default_max_tokens=128,
        cors_origins=[],
        reasoning_parser_name="deepseek_v41",
        stream_generate_fn=stream,
        generate_fn=generate,
        generation_kwargs_fn=lambda **kwargs: kwargs,
        confirm_generation=True,
        **app_options("deepseek_v41", "deepseek_v41"),
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        yield client, state, backend


def _payload(**overrides):
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hello"}],
        **overrides,
    }


def _frames(response):
    assert response.text.endswith("data: [DONE]\n\n")
    return [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("thinking", [False, None, True])
def test_thinking_default_and_override(lane, stream, thinking):
    client, state, backend = lane
    payload = _payload(stream=stream)
    if thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": thinking}
    if thinking is False:
        state.output = ["answer"]

    response = client.post(PATH, json=payload)
    assert response.status_code == 200, response.text
    assert state.receipts[-1].is_set()
    assert state.prompts[-1][-1] == backend.token_to_id(
        THINK_END if thinking is False else THINK
    )
    if stream:
        deltas = [frame["choices"][0]["delta"] for frame in _frames(response)]
        reasoning = "".join(delta.get("reasoning_content", "") for delta in deltas)
        content = "".join(delta.get("content", "") for delta in deltas)
    else:
        message = response.json()["choices"][0]["message"]
        reasoning = message.get("reasoning_content") or ""
        content = message["content"]
    assert reasoning == ("" if thinking is False else "scratch")
    assert content == "answer"


@pytest.mark.parametrize("stream", [False, True])
def test_worker_failure_does_not_confirm_generation(lane, stream):
    client, state, _ = lane
    state.fail = True
    response = client.post(PATH, json=_payload(stream=stream))
    assert response.status_code == (200 if stream else 500)
    assert not state.receipts[-1].is_set()


@pytest.mark.parametrize("stream", [False, True])
async def test_response_send_failure_does_not_confirm_generation(lane, stream):
    client, state, _ = lane

    async def app(scope, receive, send):
        async def failing_send(message):
            if message["type"] == "http.response.body" and not message.get("more_body"):
                raise OSError("connection closed")
            await send(message)

        await client.app(scope, receive, failing_send)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as disconnected:
        with pytest.raises((OSError, RuntimeError)):
            await disconnected.post(PATH, json=_payload(stream=stream))
    assert not state.receipts[-1].is_set()


def test_input_limit_uses_exact_ids(lane):
    client, state, _ = lane
    # Each "é" is two byte-level IDs, so characters and IDs differ.
    fits = "é" * 32766

    def post(content):
        return client.post(
            PATH,
            json=_payload(
                messages=[{"role": "user", "content": content}],
                chat_template_kwargs={"enable_thinking": False},
            ),
        )

    response = post(fits + "x")
    assert response.status_code == 400
    assert response.json()["error"]["message"] == (
        "DeepSeek V4.1 Flash 1214 supports at most 65536 input tokens"
    )
    assert not state.prompts
    assert post(fits).status_code == 200
    assert len(state.prompts[-1]) == 65536


TOOL_INPUT = json.loads(
    (
        Path(__file__).parent / "fixtures" / "deepseek_v41_1214" / "inputs.json"
    ).read_text()
)["parallel_reversed_results"]
TOOLS = TOOL_INPUT["tools"]
NAMED_ECHO = {"type": "function", "function": {"name": "echo"}}
OPEN = "<｜DSML｜ calls>"
CLOSE = "</｜DSML｜ calls>"


def _invoke(name, key, value, *, string):
    return (
        f'<｜DSML｜ invoke name="{name}">\n'
        f'<｜DSML｜ parameter name="{key}" string="{string}">{value}'
        "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
    )


ECHO = _invoke("echo", "text", "你好 </think>", string="true")
LOOKUP = _invoke("lookup", "active", "false", string="false")


def _tool_response(response, stream):
    assert response.status_code == 200, response.text
    if not stream:
        choice = response.json()["choices"][0]
        message = choice["message"]
        return (
            message.get("tool_calls") or [],
            choice["finish_reason"],
            message.get("reasoning_content") or "",
        )
    frames = _frames(response)
    assert all("error" not in frame for frame in frames), frames
    choices = [frame["choices"][0] for frame in frames if frame["choices"]]
    calls = {}
    for choice in choices:
        for delta in choice["delta"].get("tool_calls", []):
            call = calls.setdefault(delta["index"], {"function": {"arguments": ""}})
            if name := delta["function"].get("name"):
                call["function"]["name"] = name
                call["type"] = delta["type"]
                call["id"] = delta["id"]
            call["function"]["arguments"] += delta["function"].get("arguments", "")
    assert list(calls) == list(range(len(calls)))
    reasoning = "".join(
        choice["delta"].get("reasoning_content", "") for choice in choices
    )
    return list(calls.values()), choices[-1]["finish_reason"], reasoning


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "choice,parallel,expected",
    [
        (None, True, ["echo", "lookup"]),
        ("auto", False, ["echo"]),
        ("required", True, ["echo", "lookup"]),
        (NAMED_ECHO, True, ["echo"]),
        ("none", True, []),
    ],
)
def test_tool_choice_and_parallel_calls(lane, stream, choice, parallel, expected):
    client, state, backend = lane
    completion = "scratch</think>" + OPEN + "\n" + ECHO + LOOKUP + CLOSE
    state.output = [completion[i : i + 7] for i in range(0, len(completion), 7)]
    response = client.post(
        PATH,
        json=_payload(
            stream=stream, tools=TOOLS, tool_choice=choice, parallel_tool_calls=parallel
        ),
    )
    calls, finish, reasoning = _tool_response(response, stream)
    assert finish == ("tool_calls" if expected else "stop")
    assert reasoning == "scratch"
    assert [call["function"]["name"] for call in calls] == expected
    assert len({call["id"] for call in calls}) == len(expected)
    assert all(call["type"] == "function" for call in calls)
    arguments = {"echo": {"text": "你好 </think>"}, "lookup": {"active": False}}
    for call in calls:
        function = call["function"]
        assert json.loads(function["arguments"]) == arguments[function["name"]]
    prompt = backend.decode(state.prompts[-1], skip_special_tokens=False)
    assert ('"name": "echo"' in prompt) == (choice != "none")
    assert ('"name": "lookup"' in prompt) == (choice not in ("none", NAMED_ECHO))
    if choice in ("required", NAMED_ECHO):
        assert "CRITICAL: You MUST call" in prompt
    if choice == "none":
        assert OPEN not in response.text


@pytest.mark.parametrize("stream", [False, True])
def test_forced_choice_rejects_a_truncated_envelope(lane, stream):
    client, state, _ = lane
    state.output = [OPEN, "\n", ECHO]
    response = client.post(
        PATH,
        json=_payload(
            stream=stream,
            tools=TOOLS,
            tool_choice=NAMED_ECHO,
            chat_template_kwargs={"enable_thinking": False},
        ),
    )
    if stream:
        frames = _frames(response)
        assert frames[-1]["error"]["code"] == "tool_choice_violation"
        assert all(
            not choice["delta"].get("tool_calls")
            for frame in frames[:-1]
            for choice in frame["choices"]
        )
    else:
        assert response.status_code == 422, response.text


def test_named_choice_requires_a_declared_function(lane):
    client, state, _ = lane
    response = client.post(PATH, json=_payload(tools=TOOLS[1:], tool_choice=NAMED_ECHO))
    assert response.status_code == 400
    assert not state.prompts


def test_reversed_tool_result_round_trip(lane):
    client, state, backend = lane
    state.output = ["Use both tools.", OPEN, "\n", ECHO, LOOKUP, CLOSE]
    first = client.post(PATH, json=_payload(tools=TOOLS))
    calls, _, reasoning = _tool_response(first, False)
    assert reasoning == "Use both tools."
    assistant = first.json()["choices"][0]["message"]
    messages = _payload()["messages"] + [
        assistant,
        {"role": "tool", "tool_call_id": calls[1]["id"], "content": "second"},
        {"role": "tool", "tool_call_id": calls[0]["id"], "content": "first </think>"},
    ]
    state.output = ["Combine.", "</think>", "Both results."]
    second = client.post(PATH, json=_payload(messages=messages, tools=TOOLS))
    assert second.status_code == 200, second.text
    assert second.json()["choices"][0]["message"]["content"] == "Both results."
    prompt = backend.decode(state.prompts[-1], skip_special_tokens=False)
    assert "Use both tools.</think>" in prompt
    assert (
        "<tool_result>first </think></tool_result>\n\n<tool_result>second</tool_result>"
        in prompt
    )
    think_end = backend.token_to_id(THINK_END)
    assert state.prompts[-1].count(think_end) == state.prompts[-2].count(think_end) + 1


@pytest.mark.parametrize("stream", [False, True])
def test_auto_can_return_plain_text(lane, stream):
    client, state, _ = lane
    state.output = ["answer"]
    response = client.post(
        PATH,
        json=_payload(
            stream=stream,
            tools=TOOLS,
            tool_choice="auto",
            chat_template_kwargs={"enable_thinking": False},
        ),
    )
    calls, finish, reasoning = _tool_response(response, stream)
    assert (calls, finish, reasoning) == ([], "stop", "")
    assert "answer" in response.text


@pytest.mark.parametrize("stream", [False, True])
def test_named_choice_filters_other_calls_and_caps_duplicates(lane, stream):
    client, state, _ = lane
    state.output = [OPEN, "\n", LOOKUP, ECHO, ECHO, CLOSE]
    response = client.post(
        PATH,
        json=_payload(
            stream=stream,
            tools=TOOLS,
            tool_choice=NAMED_ECHO,
            chat_template_kwargs={"enable_thinking": False},
        ),
    )
    calls, finish, reasoning = _tool_response(response, stream)
    assert finish == "tool_calls"
    assert not reasoning
    assert [call["function"]["name"] for call in calls] == ["echo"]


def test_forced_choice_extends_an_existing_system_message(lane):
    client, state, backend = lane
    state.output = ["", OPEN, "\n", ECHO, CLOSE]
    messages = [{"role": "system", "content": "Be brief."}, *_payload()["messages"]]
    response = client.post(
        PATH, json=_payload(messages=messages, tools=TOOLS, tool_choice="required")
    )
    assert response.status_code == 200, response.text
    prompt = backend.decode(state.prompts[-1], skip_special_tokens=False)
    assert prompt.count(SYSTEM) == 1
    assert "Be brief." in prompt


def _bad_call(function):
    call = {"id": "c1", "type": "function", "function": function}
    return [
        *_payload()["messages"],
        {"role": "assistant", "content": "", "tool_calls": [call]},
    ]


@pytest.mark.parametrize(
    "overrides",
    [
        {"tools": [{"type": "retrieval", "function": TOOLS[0]["function"]}]},
        {
            "tools": [{"type": "retrieval", "function": TOOLS[0]["function"]}],
            "tool_choice": "none",
        },
        {"tools": TOOLS, "tool_choice": {"type": "allowed_tools"}},
        {"tool_choice": "required"},
        {"tools": [], "tool_choice": "required"},
        {"tools": TOOLS, "tool_choice": "any"},
        {"tools": TOOLS, "tool_choice": 7},
        {"tools": [{"type": "function", "function": {"name": "a<b"}}]},
        {"messages": [{"role": "user", "content": "see <｜deepseek_image｜>"}]},
        {"messages": _bad_call({"arguments": "{}"})},
    ],
)
def test_requests_the_template_cannot_express_are_rejected(lane, overrides):
    client, state, _ = lane
    response = client.post(PATH, json=_payload(**overrides))
    assert response.status_code == 400, response.text
    assert not state.prompts


def test_forced_choice_stream_holds_text_back(lane):
    client, state, _ = lane
    state.output = ["I would rather ", "talk."]
    response = client.post(
        PATH,
        json=_payload(
            stream=True,
            tools=TOOLS,
            tool_choice="required",
            chat_template_kwargs={"enable_thinking": False},
        ),
    )
    frames = _frames(response)
    assert frames[-1]["error"]["code"] == "tool_choice_violation"
    assert "talk" not in json.dumps(frames[:-1])


def test_forced_choice_accepts_system_content_blocks(lane):
    client, state, backend = lane
    state.output = ["", OPEN, "\n", ECHO, CLOSE]
    system = {"role": "system", "content": [{"type": "text", "text": "Be brief."}]}
    response = client.post(
        PATH,
        json=_payload(
            messages=[system, *_payload()["messages"]],
            tools=TOOLS,
            tool_choice="required",
        ),
    )
    assert response.status_code == 200, response.text
    prompt = backend.decode(state.prompts[-1], skip_special_tokens=False)
    assert "Be brief." in prompt
    assert "CRITICAL: You MUST call" in prompt


@pytest.mark.parametrize("parallel,status", [(True, 400), (False, 200)])
def test_a_discarded_extra_call_is_not_validated(lane, parallel, status):
    client, state, _ = lane
    wrong = _invoke("lookup", "active", "maybe", string="true")
    state.output = ["", OPEN, "\n", ECHO, wrong, CLOSE]
    response = client.post(
        PATH,
        json=_payload(
            tools=TOOLS,
            parallel_tool_calls=parallel,
            chat_template_kwargs={"enable_thinking": False},
        ),
    )
    assert response.status_code == status, response.text


@pytest.mark.parametrize("stream", [False, True])
def test_a_text_value_mislabelled_as_json_still_makes_the_call(lane, stream):
    client, state, _ = lane
    state.output = [
        f"{OPEN}\n{_invoke('echo', 'text', '{oops', string='false')}{CLOSE}"
    ]
    response = client.post(
        PATH,
        json=_payload(
            stream=stream,
            tools=TOOLS,
            tool_choice="auto",
            chat_template_kwargs={"enable_thinking": False},
        ),
    )
    assert response.status_code == 200, response.text
    calls, finish, _ = _tool_response(response, stream)
    assert finish == "tool_calls"
    assert [json.loads(call["function"]["arguments"]) for call in calls] == [
        {"text": "{oops"}
    ]


@pytest.mark.parametrize(
    "output",
    [
        'Sure. <｜DSML｜ calls>\n<｜DSML｜ invoke name="echo">\n'
        '<｜DSML｜ parameter name="text">hi</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        "To call a tool write <｜DSML｜ calls> and then the invokes.",
    ],
    ids=["rejected-envelope", "prose"],
)
def test_auto_stream_matches_non_stream_when_no_call_is_parsed(lane, output):
    client, state, _ = lane
    contents = []
    for stream in (False, True):
        state.output = [output]
        response = client.post(
            PATH,
            json=_payload(
                stream=stream,
                tools=TOOLS,
                tool_choice="auto",
                chat_template_kwargs={"enable_thinking": False},
            ),
        )
        assert response.status_code == 200, response.text
        calls, finish, _ = _tool_response(response, stream)
        assert (calls, finish) == ([], "stop")
        if stream:
            deltas = [frame["choices"][0]["delta"] for frame in _frames(response)]
            contents.append("".join(delta.get("content") or "" for delta in deltas))
        else:
            contents.append(response.json()["choices"][0]["message"]["content"])
    assert contents == [output, output]
