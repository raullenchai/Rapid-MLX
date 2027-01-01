# SPDX-License-Identifier: Apache-2.0
"""A streamed reply carries the same text as the whole reply, once.

Parsers hold back text that could still become markup. The end of the stream
must release what is held, and nothing that was already sent.
"""

import pytest

from rapid_mlx.config import get_config, reset_config
from rapid_mlx.engine.base import GenerationOutput
from rapid_mlx.reasoning import get_parser, release_held_text
from rapid_mlx.service import postprocessor as postprocessor_module
from rapid_mlx.service.postprocessor import StreamingPostProcessor
from rapid_mlx.tool_parsers import ToolParserManager
from tests.test_no_tool_parse_sanitizer_parity import _payload, _visible_and_calls
from tests.test_tool_call_finish_reason import TOOLS, ReplayEngine, client_for, sse

TEXTS = [
    "Hello there",
    "is 5 <",
    "if a < b",
    "a[0] is 1",
    "[1, 2, 3]",
    '{"name": "Alice", "age": 3}',
]


def _parsers():
    # K2 starts every reply inside reasoning that has no opening marker, so it
    # shows nothing without its reasoning parser. It is covered below.
    unique = {}
    for name in sorted(ToolParserManager.tool_parsers):
        unique.setdefault(ToolParserManager.get_tool_parser(name), name)
    return [name for name in unique.values() if name != "k2_horizon"]


@pytest.fixture(autouse=True)
def _restore_config():
    yield
    reset_config()


def _replay(deltas, parser, separate_finish):
    client = client_for(
        ReplayEngine(list(deltas), "stop", separate_finish=separate_finish)
    )
    get_config().tool_call_parser = parser
    return client


@pytest.mark.parametrize("separate_finish", [True, False])
@pytest.mark.parametrize("parser", _parsers())
def test_chat_reply_with_tools_is_streamed_once(parser, separate_finish):
    for text in TEXTS:
        for deltas in (list(text), [text]):
            client = _replay(deltas, parser, separate_finish)
            events = sse(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": TOOLS,
                        "stream": True,
                    },
                ).text
            )
            streamed = "".join(
                choice["delta"].get("content") or ""
                for event in events
                for choice in event.get("choices", [])
            )
            assert streamed == text, deltas


@pytest.mark.parametrize("route", ["messages", "responses"])
@pytest.mark.parametrize("text", ["Use [this] link", "[1, 2, 3]", "see <function"])
def test_functionary_reply_with_a_bracket_is_complete(route, text):
    client = _replay(text, "functionary", True)
    payload = _payload(route, "auto")
    body = client.post(f"/v1/{route}", json=payload).json()
    events = sse(client.post(f"/v1/{route}", json=payload | {"stream": True}).text)
    whole, streamed = _visible_and_calls(route, body, events)[:2]
    assert streamed == whole == text


def test_functionary_array_call_is_not_released_as_text():
    parser = ToolParserManager.get_tool_parser("functionary")(None)
    text = '[{"name": "echo", "arguments": {"text": "hi"}}]'
    results = [
        parser.extract_tool_calls_streaming(text[:i], text[: i + 1], text[i])
        for i in range(len(text))
    ]
    assert [r for r in results if r][0]["tool_calls"][0]["function"]["name"] == "echo"
    assert parser.flush_held_content(text) == ""


def _run(tool_parser, reasoning_parser, text, step, *, finish_with_text=False):
    config = get_config()
    config.enable_auto_tool_choice = True
    config.tool_call_parser = tool_parser
    config.tool_parser_instance = None
    config.reasoning_parser = (
        get_parser(reasoning_parser)() if reasoning_parser else None
    )
    processor = StreamingPostProcessor(
        config,
        tools_requested=True,
        enable_thinking=True,
        request={"model": "m", "messages": [], "tools": TOOLS},
    )
    processor.reset()
    pieces = [text[i : i + step] for i in range(0, len(text), step)]
    if not finish_with_text:
        pieces.append("")
    events = []
    for i, piece in enumerate(pieces, 1):
        finished = i == len(pieces)
        events += processor.process_chunk(
            GenerationOutput(
                text="",
                new_text=piece,
                prompt_tokens=1,
                completion_tokens=i,
                finished=finished,
                finish_reason="stop" if finished else None,
            )
        )
    events += processor.finalize()
    return (
        "".join(event.content or "" for event in events),
        "".join(event.reasoning or "" for event in events),
        [call for event in events for call in event.tool_calls or []],
    )


MUSE_THOUGHT = (
    "<|start|>assistant to=self<|message|>why<|eom|>"
    "<|start|>assistant to=user<|message|>"
)


@pytest.mark.parametrize("finish_with_text", [True, False])
@pytest.mark.parametrize("step", [1, 4, 999])
@pytest.mark.parametrize(
    ("tool_parser", "reasoning_parser", "thought"),
    [
        ("deepseek_v41", "deepseek_v41", "why</think>"),
        ("deepseek_v4_0731", "deepseek_v4", "why</think>"),
        ("muse", "muse", MUSE_THOUGHT),
        ("k2_horizon", "k2_horizon", "why</ifm|think>"),
        ("qwen3", "qwen3", "why</think>"),
        ("qwen3", "qwen3", "<think>why</think>"),
        ("deepseek_r1", "deepseek_r1", "why</think>"),
        ("hermes", "glm5", "why</think>"),
    ],
)
def test_text_held_by_a_reasoning_parser_is_released_once(
    tool_parser, reasoning_parser, thought, step, finish_with_text
):
    for answer in (
        "Hello there",
        "if a < b",
        "a[0] is 1",
        "say <|",
        "see <",
        "ends <thi",
    ):
        assert _run(
            tool_parser,
            reasoning_parser,
            thought + answer,
            step,
            finish_with_text=finish_with_text,
        ) == (answer, "why", [])


@pytest.mark.parametrize("reasoning_parser", ["deepseek_r1", "qwen3"])
def test_a_partial_tag_after_a_thought_is_not_repeated(reasoning_parser):
    parser = get_parser(reasoning_parser)()
    sent, text = "", ""
    for piece in ("why</think>a <thi", "ng> b"):
        previous, text = text, text + piece
        message = parser.extract_reasoning_streaming(previous, text, piece)
        sent += (message and message.content) or ""
    assert sent == "a <thing> b"
    assert parser.finish_stream() is None


def test_glm4_releases_a_tail_after_whole_think_tags():
    parser = get_parser("glm4")()
    sent, text = "", ""
    for piece in ("<think>", "why", "</think>", "see", " <"):
        previous, text = text, text + piece
        message = parser.extract_reasoning_streaming(previous, text, piece)
        sent += (message and message.content) or ""
    assert sent == "see "
    assert parser.finish_stream().content == "<"


def test_a_thought_ending_in_a_partial_tag_adds_nothing_to_the_answer():
    parser = get_parser("qwen3")()
    text = ""
    for piece in ("<think>", "if a <", "</think>"):
        previous, text = text, text + piece
        parser.extract_reasoning_streaming(previous, text, piece)
    assert parser.finish_stream() is None


@pytest.mark.parametrize("step", [1, 999])
def test_a_reply_cut_inside_a_thought_stays_out_of_the_answer(step):
    assert _run("qwen3", "qwen3", "<think>why </thi", step)[0] == ""


@pytest.mark.parametrize("step", [1, 3, 999])
def test_a_partial_tag_after_a_think_tag_call_stays_dropped(step):
    call = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
    content, _, calls = _run("hermes", "qwen3", "why</think>" + call + " <", step)
    assert (content.strip(), len(calls)) == ("", 1)


CALL = (
    "<｜DSML｜ calls>\n"
    '<｜DSML｜ invoke name="get_weather">\n'
    '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>"
)


@pytest.mark.parametrize("step", [1, 3, 999])
def test_both_parsers_release_a_truncated_call_in_order(step):
    text = "Sure. " + CALL[:-4]
    assert _run("deepseek_v41", "deepseek_v41", "why</think>" + text, step) == (
        text,
        "why",
        [],
    )


@pytest.mark.parametrize("step", [1, 3, 999])
def test_a_held_tail_after_a_call_stays_dropped(step):
    content, _, calls = _run(
        "deepseek_v41", "deepseek_v41", "why</think>" + CALL + " ok <", step
    )
    assert content == ""
    assert [call["function"]["name"] for call in calls] == [
        TOOLS[0]["function"]["name"]
    ]


@pytest.mark.parametrize("reasoning_parser", ["k2_horizon", None])
@pytest.mark.parametrize("step", [1, 3, 999])
def test_k2_text_before_a_rejected_call_is_sent_once(step, reasoning_parser):
    text = "Hello <ifm|tool_calls>junk</ifm|tool_calls> z"
    thought = "why</ifm|think>" if reasoning_parser else ""
    content, _, calls = _run("k2_horizon", reasoning_parser, thought + text, step)
    assert (content, calls) == (text, [])


def test_released_oversized_markup_is_not_sent_again(monkeypatch):
    monkeypatch.setattr(postprocessor_module, "_MAX_TOOL_SUPPRESSION_BYTES", 40)
    text = "Hi <tool_call>" + "z" * 60 + " end"
    assert _run("auto", None, text, 3)[0] == text


ROUTES = ["messages", "responses"]


def _run_route(route, tool_parser, reasoning_parser, text, step, finish="stop"):
    """The visible text and the calls of a whole reply and of a streamed one."""
    deltas = [text[i : i + step] for i in range(0, len(text), step)]
    client = client_for(ReplayEngine(deltas, finish, separate_finish=True))
    config = get_config()
    config.tool_call_parser = tool_parser
    config.reasoning_parser_name = reasoning_parser
    config.reasoning_parser = get_parser(reasoning_parser)()
    payload = _payload(route, "auto")
    body = client.post("/v1/" + route, json=payload).json()
    streamed = client.post("/v1/" + route, json=payload | {"stream": True}).text
    whole, sent, whole_calls, sent_calls = _visible_and_calls(
        route, body, sse(streamed)
    )
    return (whole, len(whole_calls)), (sent, len(sent_calls)), streamed


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("step", [1, 999])
@pytest.mark.parametrize(
    ("parser", "thought"),
    [
        ("inkling", ""),
        ("deepseek_r1_distill", "<think>why</think>"),
        ("glm5", "<think>why</think>"),
        ("deepseek_v41", "<think>why</think>"),
    ],
)
def test_other_routes_keep_the_last_characters(route, step, parser, thought):
    for text in ("if a <", "see <thi", "say <|"):
        whole, sent, _ = _run_route(route, "hermes", parser, thought + text, step)
        assert whole == sent == (text, 0)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("step", [1, 3, 999])
@pytest.mark.parametrize("tail", [" ok <", " <|"])
def test_other_routes_keep_a_call_before_a_held_tail(route, step, tail):
    _, sent, _ = _run_route(route, "deepseek_v41", "deepseek_v41", CALL + tail, step)
    assert sent[1] == 1


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("step", [1, 999])
@pytest.mark.parametrize("parser", ["qwen3", "glm5", "deepseek_v41", "muse"])
def test_other_routes_keep_a_cut_thought_out_of_the_answer(route, step, parser):
    opening = "<think>"
    if parser == "muse":
        opening = "<|start|>assistant to=self<|message|>"
    text = opening + "why a <"
    _, sent, _ = _run_route(route, "hermes", parser, text, step, finish="length")
    assert sent == ("", 0)


@pytest.mark.parametrize("step", [1, 999])
def test_messages_sends_the_end_of_a_cut_thought_as_thinking(step):
    text = "<|start|>assistant to=self<|message|>why a <"
    _, _, streamed = _run_route("messages", "hermes", "muse", text, step, "length")
    deltas = [event.get("delta") or {} for event in sse(streamed)]
    assert "".join(delta.get("thinking", "") for delta in deltas) == "why a <"


@pytest.mark.parametrize("step", [1, 999])
@pytest.mark.parametrize(
    ("parser", "opening"),
    [
        ("muse", "<|start|>assistant to=self<|message|>"),
        ("inkling", "<|content_thinking|>"),
    ],
)
def test_responses_sends_the_end_of_a_cut_thought_as_reasoning(step, parser, opening):
    text = opening + "why a <"
    _, _, streamed = _run_route("responses", "hermes", parser, text, step, "length")
    deltas = [
        event["delta"]
        for event in sse(streamed)
        if "reasoning" in event.get("type", "") and "delta" in event
    ]
    assert "".join(deltas) == "why a <"


def test_a_parser_that_cannot_release_text_does_not_end_the_stream(caplog):
    class Broken:
        def finish_stream(self):
            raise ValueError("broken")

    assert release_held_text(object()) is None
    assert release_held_text(Broken()) is None
    assert "Broken.finish_stream raised" in caplog.text


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("step", [1, 999])
def test_other_routes_hide_the_end_of_a_cut_call(route, step):
    text = '<think>why</think><tool_call>{"name": "get_weather", "arguments": {"city": "a <'
    _, sent, _ = _run_route(route, "hermes", "glm5", text, step, "length")
    assert sent == ("", 0)


@pytest.mark.parametrize("separate_finish", [True, False])
def test_text_before_an_unfinished_call_is_sent_once(separate_finish):
    deltas = ["Hello ", "<function=unfinished"]
    client = _replay(deltas, "auto", separate_finish)
    events = sse(
        client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": TOOLS,
                "stream": True,
            },
        ).text
    )
    streamed = "".join(
        choice["delta"].get("content") or ""
        for event in events
        for choice in event.get("choices", [])
    )
    assert streamed.count("Hello") == 1
