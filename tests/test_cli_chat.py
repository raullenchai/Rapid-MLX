# SPDX-License-Identifier: Apache-2.0
"""Tests for `rapid-mlx chat` (interactive REPL command)."""

from __future__ import annotations

import io
import json
import os
import sys
import threading
from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import pytest

from rapid_mlx import cli


def _sse(events: list[dict]) -> bytes:
    """Build an SSE byte stream from a list of OpenAI-format chunks."""
    out = []
    for ev in events:
        out.append(f"data: {json.dumps(ev)}\n\n")
    out.append("data: [DONE]\n\n")
    return "".join(out).encode("utf-8")


def _delta(content: str | None) -> dict:
    return {"choices": [{"delta": {"content": content} if content else {}}]}


def _tool_call_delta(
    index: int = 0,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
    finish_reason: str | None = None,
) -> dict:
    """One SSE chunk carrying a ``delta.tool_calls`` fragment.

    Mirrors how real servers split a call: ``id``/``name`` land on the first
    fragment, ``arguments`` arrive as JSON text spread over later ones.
    """
    fragment: dict = {"index": index}
    if call_id is not None:
        fragment["id"] = call_id
    function: dict = {}
    if name is not None:
        function["name"] = name
    if arguments is not None:
        function["arguments"] = arguments
    if function:
        fragment["function"] = function
    return {
        "choices": [
            {"delta": {"tool_calls": [fragment]}, "finish_reason": finish_reason}
        ]
    }


class _FakeChatHandler(BaseHTTPRequestHandler):
    """Minimal HTTP server that pretends to be /v1/chat/completions."""

    canned_response: list[dict] = []
    # When non-empty, each POST consumes the next entry — this is what lets a
    # test drive a multi-round agent loop, where round 1 returns tool calls
    # and round 2 returns the final answer.
    canned_rounds: list[list[dict]] = []
    received_payloads: list[dict] = []
    advertised_models: list[str] = ["served-model"]

    def log_message(self, *_args, **_kwargs):  # silence stderr
        pass

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        self.received_payloads.append(json.loads(body))
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        if type(self).canned_rounds:
            chunks = type(self).canned_rounds.pop(0)
        else:
            chunks = self.canned_response
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(_sse(chunks))

    def do_GET(self):  # noqa: N802
        if self.path == "/health/ready":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
        elif self.path == "/v1/models":
            body = json.dumps(
                {"object": "list", "data": [{"id": m} for m in self.advertised_models]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


@contextmanager
def _fake_server(canned: list[dict], rounds: list[list[dict]] | None = None):
    _FakeChatHandler.canned_response = canned
    _FakeChatHandler.canned_rounds = list(rounds or [])
    _FakeChatHandler.received_payloads = []
    server = HTTPServer(("127.0.0.1", 0), _FakeChatHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield port, _FakeChatHandler.received_payloads
    finally:
        server.shutdown()
        server.server_close()


def test_chat_subcommand_registered_in_cli():
    """`rapid-mlx chat --help` exits 0 (subparser is wired)."""
    with (
        patch.object(sys, "argv", ["rapid-mlx", "chat", "--help"]),
        pytest.raises(SystemExit) as exc,
    ):
        cli.main()
    assert exc.value.code == 0


def test_chat_disable_prefix_cache_flag_is_registered():
    captured: list = []
    with (
        patch.object(
            sys,
            "argv",
            ["rapid-mlx", "chat", "qwen3.5-4b-4bit", "--disable-prefix-cache"],
        ),
        patch.object(cli, "chat_command", side_effect=captured.append),
    ):
        cli.main()

    assert captured[0].disable_prefix_cache is True


def test_chat_no_model_defaults_to_first_run_starter(hub_online_env):
    """`rapid-mlx chat` (no model) on a COLD cache routes chat_command with
    the first-run starter (lfm2.5-2.6b-4bit).

    Goes through the real ``cli.main()`` so a parser-wiring regression
    (e.g. dropping ``nargs='?'`` or changing the sentinel default) fails the
    test. The HF cache is forced empty so the starter reports NOT-cached
    deterministically (the "one-time download" notice + interactive TTY path),
    independent of this machine's real cache. ``chat_command`` is patched to
    capture args before the REPL runs.
    """
    captured: list = []
    with (
        patch.object(sys, "argv", ["rapid-mlx", "chat"]),
        # Interactive: exercise the intended cold-cache auto-select path,
        # which prints the "one-time download" notice before the gate. (A
        # non-TTY cold cache prints no notice and falls through to the same
        # download gate silently — that path is covered by the non-TTY tests.)
        patch.object(sys.stdin, "isatty", return_value=True),
        # Cold cache → select_chat_default() falls back to FIRST_RUN_MODEL.
        patch("rapid_mlx.first_run.cached_known_aliases", return_value=[]),
        patch.object(cli, "chat_command", side_effect=captured.append),
    ):
        cli.main()
    assert len(captured) == 1
    args = captured[0]
    # Either the alias name itself or the resolved HF repo path — either
    # signals the starter plumbed through. The canonical alias is the one
    # we documented as the default; confirm via the round-trip name.
    assert (
        args.model == "lfm2.5-2.6b-4bit"
        or getattr(args, "_original_alias", None) == "lfm2.5-2.6b-4bit"
    )
    assert args._model_was_explicit is False


@pytest.mark.parametrize(
    ("argv", "alias_line_expected"),
    [
        (["rapid-mlx", "chat", "--base-url", "http://127.0.0.1:18711"], False),
        (["rapid-mlx", "chat", "--port", "18711"], False),
        (["rapid-mlx", "chat"], True),
        (
            ["rapid-mlx", "chat", "smollm3-3b-4bit", "--port", "18711"],
            True,
        ),
    ],
)
def test_attach_without_model_does_not_announce_starter_alias(
    argv, alias_line_expected, capsys
):
    """Attaching to a running server must not name a model it never uses."""
    with (
        patch.object(sys, "argv", argv),
        patch.object(cli, "chat_command"),
    ):
        cli.main()
    assert ("Alias: " in capsys.readouterr().out) is alias_line_expected


def test_chat_with_alias_overrides_default():
    """`rapid-mlx chat <alias>` uses the user-supplied alias, not the default."""
    captured: list = []
    with (
        patch.object(sys, "argv", ["rapid-mlx", "chat", "smollm3-3b-4bit"]),
        patch.object(cli, "chat_command", side_effect=captured.append),
    ):
        cli.main()
    assert len(captured) == 1
    args = captured[0]
    assert (
        args.model == "smollm3-3b-4bit"
        or getattr(args, "_original_alias", None) == "smollm3-3b-4bit"
    )
    assert args._model_was_explicit is True


def test_chat_mcp_config_flag_is_scoped_to_chat():
    captured: list = []
    with (
        patch.object(
            sys,
            "argv",
            ["rapid-mlx", "chat", "--mcp-config", "/tmp/tools.json"],
        ),
        patch.object(cli, "chat_command", side_effect=captured.append),
    ):
        cli.main()
    assert captured[0].mcp_config == "/tmp/tools.json"


class _FakeMCPRuntime:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "files__read",
                "description": "read a file",
                "parameters": {"type": "object"},
            },
        }
    ]

    def __init__(self):
        self.calls = []

    def execute_tool_calls(self, calls, on_event=None):
        self.calls.append(calls)
        messages = [
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": '{"content":"hello"}',
            }
            for call in calls
        ]
        if on_event is not None:
            from rapid_mlx.chat_mcp import ChatToolEvent

            for call, message in zip(calls, messages, strict=True):
                name = call["function"]["name"]
                on_event(ChatToolEvent("start", call["id"], name))
                on_event(
                    ChatToolEvent(
                        "finish",
                        call["id"],
                        name,
                        elapsed_seconds=0.01,
                        is_error=False,
                        message=message,
                    )
                )
        return messages


def test_complete_chat_with_mcp_runs_standard_tool_loop():
    """Round 1 streams a tool call, round 2 streams the final answer."""
    rounds = [
        [
            _tool_call_delta(call_id="call-1", name="files__read"),
            _tool_call_delta(arguments='{"path":'),
            _tool_call_delta(arguments='"/tmp/a"}', finish_reason="tool_calls"),
        ],
        [_delta("The file says hello."), {"choices": [{"finish_reason": "stop"}]}],
    ]
    runtime = _FakeMCPRuntime()
    tool_events = []
    messages = [{"role": "user", "content": "read it"}]

    with _fake_server([], rounds=rounds) as (port, payloads):
        answer, metrics = cli._complete_chat_with_mcp(
            f"http://127.0.0.1:{port}",
            {"model": "test", "messages": messages},
            runtime,
            timeout_s=10,
            on_tool_event=tool_events.append,
        )

    assert answer == "The file says hello."
    assert metrics["finish_reason"] == "stop"

    # Both rounds streamed — the tool round no longer blocks the terminal.
    assert len(payloads) == 2
    assert payloads[0]["stream"] is True
    assert payloads[1]["stream"] is True
    assert payloads[0]["tools"] == runtime.tools
    assert payloads[0]["tool_choice"] == "auto"

    # The fragmented arguments reassembled into the original JSON.
    assert runtime.calls[0][0]["function"]["arguments"] == '{"path":"/tmp/a"}'
    assert payloads[1]["messages"][-2]["tool_calls"][0]["id"] == "call-1"
    assert payloads[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": '{"content":"hello"}',
    }
    assert [(event.phase, event.name) for event in tool_events] == [
        ("start", "files__read"),
        ("finish", "files__read"),
    ]


def test_complete_chat_with_mcp_preserves_reasoning_for_tool_followup():
    rounds = [
        [
            {"choices": [{"delta": {"reasoning_content": "Need the file."}}]},
            _tool_call_delta(call_id="call-1", name="files__read", arguments="{}"),
        ],
        [_delta("done"), {"choices": [{"finish_reason": "stop"}]}],
    ]
    runtime = _FakeMCPRuntime()

    with _fake_server([], rounds=rounds) as (port, payloads):
        cli._complete_chat_with_mcp(
            f"http://127.0.0.1:{port}",
            {"model": "test", "messages": [{"role": "user", "content": "go"}]},
            runtime,
            timeout_s=10,
        )

    assert payloads[1]["messages"][-2]["reasoning_content"] == "Need the file."


@pytest.mark.parametrize("value", ["0", "-1", "nope"])
def test_mcp_max_rounds_requires_positive_integer(value):
    with pytest.raises(__import__("argparse").ArgumentTypeError):
        cli.positive_int(value)


def test_complete_chat_with_mcp_reassembles_arguments_split_mid_string():
    """Argument JSON split at hostile offsets still reassembles exactly.

    vLLM and the OpenAI API fragment ``function.arguments`` at arbitrary byte
    offsets — inside a key, inside a quoted value, between a colon and its
    number. Only the concatenation is valid JSON, so any accumulator that
    overwrites instead of appending yields a fragment that cannot parse.
    The local MLX server happens to emit each call whole, so nothing else in
    this suite exercises the fragmented shape end to end.
    """
    rounds = [
        [
            _tool_call_delta(call_id="call-frag", name="files__read"),
            _tool_call_delta(arguments='{"pa'),
            _tool_call_delta(arguments='th": "/a'),
            _tool_call_delta(arguments='.txt", "he'),
            _tool_call_delta(arguments='ad": '),
            _tool_call_delta(arguments="20}", finish_reason="tool_calls"),
        ],
        [_delta("done"), {"choices": [{"finish_reason": "stop"}]}],
    ]
    runtime = _FakeMCPRuntime()

    with _fake_server([], rounds=rounds) as (port, _payloads):
        cli._complete_chat_with_mcp(
            f"http://127.0.0.1:{port}",
            {"model": "test", "messages": [{"role": "user", "content": "go"}]},
            runtime,
            timeout_s=10,
        )

    dispatched = runtime.calls[0][0]["function"]["arguments"]
    assert json.loads(dispatched) == {"path": "/a.txt", "head": 20}


def test_complete_chat_with_mcp_assembles_interleaved_parallel_calls():
    """Two calls streamed at once are kept apart by ``index``, not ``id``.

    Only the first fragment of each call carries an ``id``; every later
    fragment identifies itself by ``index`` alone. Keying on anything else
    would splice the two argument streams together.
    """
    rounds = [
        [
            _tool_call_delta(index=0, call_id="a", name="files__read"),
            _tool_call_delta(index=1, call_id="b", name="files__read"),
            _tool_call_delta(index=0, arguments='{"path":"/one"}'),
            _tool_call_delta(index=1, arguments='{"path":"/two"}'),
        ],
        [_delta("read both"), {"choices": [{"finish_reason": "stop"}]}],
    ]
    runtime = _FakeMCPRuntime()

    with _fake_server([], rounds=rounds) as (port, _payloads):
        answer, _metrics = cli._complete_chat_with_mcp(
            f"http://127.0.0.1:{port}",
            {"model": "test", "messages": [{"role": "user", "content": "go"}]},
            runtime,
            timeout_s=10,
        )

    assert answer == "read both"
    dispatched = runtime.calls[0]
    assert [call["id"] for call in dispatched] == ["a", "b"]
    assert [call["function"]["arguments"] for call in dispatched] == [
        '{"path":"/one"}',
        '{"path":"/two"}',
    ]


def test_complete_chat_with_mcp_synthesizes_missing_call_ids():
    """A server that omits ``id`` still yields dispatchable, matched calls."""
    rounds = [
        [_tool_call_delta(name="files__read", arguments="{}")],
        [_delta("done"), {"choices": [{"finish_reason": "stop"}]}],
    ]
    runtime = _FakeMCPRuntime()
    messages = [{"role": "user", "content": "go"}]

    with _fake_server([], rounds=rounds) as (port, _payloads):
        cli._complete_chat_with_mcp(
            f"http://127.0.0.1:{port}",
            {"model": "test", "messages": messages},
            runtime,
            timeout_s=10,
        )

    synthesized = runtime.calls[0][0]["id"]
    assert synthesized
    # The tool result must reference the same id, or the follow-up request is
    # malformed.
    assert messages[-2]["tool_calls"][0]["id"] == synthesized
    assert messages[-1]["tool_call_id"] == synthesized


def test_complete_chat_with_mcp_ignores_tool_call_without_a_name():
    """A fragment that never names a function is not dispatchable."""
    rounds = [
        [
            _tool_call_delta(call_id="ghost", arguments="{}"),
            {"choices": [{"delta": {"content": "never mind"}}]},
            {"choices": [{"finish_reason": "stop"}]},
        ],
    ]
    runtime = _FakeMCPRuntime()

    with _fake_server([], rounds=rounds) as (port, payloads):
        answer, metrics = cli._complete_chat_with_mcp(
            f"http://127.0.0.1:{port}",
            {"model": "test", "messages": [{"role": "user", "content": "go"}]},
            runtime,
            timeout_s=10,
        )

    # Treated as a plain answer: no dispatch, no extra round.
    assert answer == "never mind"
    assert metrics["finish_reason"] == "stop"
    assert runtime.calls == []
    assert len(payloads) == 1


def test_complete_chat_with_mcp_surfaces_model_api_errors():
    """A non-200 from the server is reported, not swallowed."""
    runtime = _FakeMCPRuntime()

    with (
        _fake_server([]) as (port, _payloads),
        pytest.raises(RuntimeError, match="HTTP 404"),
    ):
        cli._complete_chat_with_mcp(
            # Wrong path on a live server → 404 from the fake handler.
            f"http://127.0.0.1:{port}/wrong",
            {"model": "test", "messages": []},
            runtime,
            timeout_s=10,
        )


def test_complete_chat_with_mcp_has_bounded_rounds():
    """Exhausting the budget keeps the work instead of discarding the turn."""
    looping = [
        _tool_call_delta(call_id="loop", name="files__read", arguments="{}"),
        {"choices": [{"delta": {"content": "still working"}}]},
    ]
    runtime = _FakeMCPRuntime()
    messages = [{"role": "user", "content": "loop forever"}]

    with _fake_server(looping) as (port, _payloads):
        answer, metrics = cli._complete_chat_with_mcp(
            f"http://127.0.0.1:{port}",
            {"model": "test", "messages": messages},
            runtime,
            timeout_s=10,
            max_rounds=1,
        )

    assert answer == "still working"
    assert metrics["finish_reason"] == "tool_call_limit"
    assert metrics["tool_rounds_exhausted"] == 1
    assert len(runtime.calls) == 1
    assert messages[-1]["role"] == "tool"
    # No dangling assistant tool_calls without matching results — that would
    # make the next request malformed.
    assert not any(
        message.get("tool_calls")
        and not any(
            other.get("tool_call_id") == message["tool_calls"][0]["id"]
            for other in messages
        )
        for message in messages
        if message.get("role") == "assistant"
    )


def test_complete_chat_with_mcp_preserves_partial_multi_call_results():
    """An interrupt mid-batch still leaves every call answered."""
    rounds = [
        [
            _tool_call_delta(index=0, call_id="completed", name="files__read"),
            _tool_call_delta(index=0, arguments="{}"),
            _tool_call_delta(index=1, call_id="interrupted", name="files__read"),
            _tool_call_delta(index=1, arguments="{}"),
        ],
    ]

    class _Runtime(_FakeMCPRuntime):
        def execute_tool_calls(self, calls, on_event=None):
            from rapid_mlx.chat_mcp import ChatToolEvent

            completed = {
                "role": "tool",
                "tool_call_id": calls[0]["id"],
                "content": '{"content":"hello"}',
            }
            if on_event is not None:
                on_event(
                    ChatToolEvent(
                        "finish",
                        calls[0]["id"],
                        calls[0]["function"]["name"],
                        elapsed_seconds=0.01,
                        is_error=False,
                        message=completed,
                    )
                )
            raise KeyboardInterrupt

    messages = [{"role": "user", "content": "run both"}]
    with (
        _fake_server([], rounds=rounds) as (port, _payloads),
        pytest.raises(KeyboardInterrupt),
    ):
        cli._complete_chat_with_mcp(
            f"http://127.0.0.1:{port}",
            {"model": "test", "messages": messages},
            _Runtime(),
            timeout_s=10,
        )

    assert messages[-2]["tool_call_id"] == "completed"
    assert messages[-1] == {
        "role": "tool",
        "tool_call_id": "interrupted",
        "content": '{"error": "Tool execution interrupted"}',
    }


def test_failed_followup_preserves_completed_tool_side_effects():
    messages = [
        {"role": "user", "content": "send it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call-1", "type": "function", "function": {}}],
        },
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": '{"content":"sent","isError":false}',
        },
    ]

    cli._recover_failed_chat_turn(messages, turn_start=0)

    assert messages[2]["role"] == "tool"
    assert messages[-1] == {
        "role": "assistant",
        "content": "Tool execution completed, but the follow-up response failed.",
    }

    no_side_effect = [{"role": "user", "content": "try"}]
    cli._recover_failed_chat_turn(no_side_effect, turn_start=0)
    assert no_side_effect == []

    rejected = [
        {"role": "user", "content": "run"},
        {
            "role": "tool",
            "tool_call_id": "call-2",
            "content": '{"error":"blocked"}',
        },
    ]
    cli._recover_failed_chat_turn(rejected, turn_start=0)
    assert rejected == []


def test_stream_chat_response_concatenates_deltas():
    """`_stream_chat_response` streams chunks and returns concatenated content."""
    canned = [_delta("Hello"), _delta(", "), _delta("world!")]
    with _fake_server(canned) as (port, _payloads):
        buf = io.StringIO()
        with patch.object(sys, "stdout", buf):
            full = cli._stream_chat_response(
                f"http://127.0.0.1:{port}",
                {"model": "x", "messages": [], "stream": True},
                timeout_s=10,
            )
    assert full == "Hello, world!"
    assert buf.getvalue() == "Hello, world!"


def test_stream_chat_response_skips_empty_deltas():
    """Tool-only / role-only deltas (no content) are ignored."""
    canned = [
        {"choices": [{"delta": {"role": "assistant"}}]},
        _delta("hi"),
        {"choices": [{"delta": {}}]},
    ]
    with (
        _fake_server(canned) as (port, _payloads),
        patch.object(sys, "stdout", io.StringIO()),
    ):
        full = cli._stream_chat_response(
            f"http://127.0.0.1:{port}",
            {"model": "x", "messages": [], "stream": True},
            timeout_s=10,
        )
    assert full == "hi"


def test_stream_chat_response_raises_on_http_error():
    """A non-200 response raises RuntimeError carrying the body."""

    class _ErrHandler(BaseHTTPRequestHandler):
        def log_message(self, *_a, **_kw):
            pass

        def do_POST(self):  # noqa: N802
            self.send_response(500)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"boom")

    server = HTTPServer(("127.0.0.1", 0), _ErrHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with pytest.raises(RuntimeError, match=r"HTTP 500"):
            cli._stream_chat_response(
                f"http://127.0.0.1:{port}",
                {"model": "x", "messages": [], "stream": True},
                timeout_s=5,
            )
    finally:
        server.shutdown()
        server.server_close()


def test_chat_command_repl_multi_turn(monkeypatch, capsys):
    """End-to-end: `chat --base-url ...` accumulates multi-turn history."""
    canned = [_delta("Hi there!")]
    with _fake_server(canned) as (port, payloads):
        inputs = iter(["hello", "/reset", "again", "exit"])
        monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

        ns = type("Args", (), {})()
        ns.base_url = f"http://127.0.0.1:{port}"
        ns.port = None
        ns.system = None
        ns.think = True  # explicit opt-in — enable_thinking: true is sent
        ns.max_tokens = 50
        ns.temperature = 0.0
        ns.ready_timeout = 5
        ns.response_timeout = 5
        ns.model = "qwen3.5-4b-4bit"

        cli.chat_command(ns)

    # Two POSTs — one before /reset, one after — both should ask for the
    # latest user turn only on second request because /reset clears history.
    assert len(payloads) == 2
    # First request: history = [{"role":"user","content":"hello"}]
    assert payloads[0]["messages"] == [{"role": "user", "content": "hello"}]
    # After /reset and "again", history should NOT contain "hello".
    assert payloads[1]["messages"] == [{"role": "user", "content": "again"}]


def test_chat_attach_without_model_discovers_server_model(monkeypatch, capsys):
    with _fake_server([_delta("ok")]) as (port, payloads):
        inputs = iter(["hello", "exit"])
        monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
        ns = _ns_for_chat(port)
        ns._model_was_explicit = False

        cli.chat_command(ns)

    assert payloads[0]["model"] == "served-model"
    assert "Connected model: served-model" in capsys.readouterr().out


def test_chat_attach_with_explicit_model_does_not_override_it(monkeypatch):
    with _fake_server([_delta("ok")]) as (port, payloads):
        inputs = iter(["hello", "exit"])
        monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
        ns = _ns_for_chat(port)
        ns.model = "explicit-model"
        ns._model_was_explicit = True

        cli.chat_command(ns)

    assert payloads[0]["model"] == "explicit-model"


# ----------------------------------------------------------------------
# First-run guide (P0-3): one-time "connect your agent" tip on chat exit
# ----------------------------------------------------------------------
@pytest.mark.parametrize("agents", [[], ["codex", "claude-code"]])
def test_chat_exit_agent_tip_fires_once_after_response(monkeypatch, tmp_path, agents):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("rapid_mlx.onboarding.detected_launch_agents", lambda: agents)
    events = []
    monkeypatch.setattr("rapid_mlx.telemetry.track.track", lambda *a: events.append(a))

    class Terminal(io.StringIO):
        def isatty(self):
            return True

    for attempt in range(2):
        out = Terminal()
        with _fake_server([_delta("Hi there!")]) as (port, _):
            inputs = iter(["hello", "exit"])
            monkeypatch.setattr(
                "builtins.input", lambda _p="", inputs=inputs: next(inputs)
            )
            with patch.object(sys, "stdout", out):
                cli.chat_command(_ns_for_chat(port))
        output = out.getvalue()
        assert ("This tip appears only once" in output) == (attempt == 0)
        if attempt == 0:
            assert output.index("Hi there!") < output.index("Next:")
            if agents:
                assert "rapid-mlx launch codex ; rapid-mlx launch claude-code" in output
            else:
                assert "Start a stable server: rapid-mlx serve <model>" in output
                assert "rapid-mlx agents" in output
    assert events == [("onboarding_next_step_shown", {})]
    assert (tmp_path / "serve_next_tip_shown").exists()


@pytest.mark.parametrize(
    "reason",
    [
        "no_reply",
        "empty",
        "failure",
        "stdout",
        "stdin",
        "ci",
        "github",
        "integrated",
        "serve_seen",
        "legacy_chat_tip_seen",
        "unwritable",
    ],
)
def test_chat_exit_connection_hint_suppressed(monkeypatch, tmp_path, reason):
    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: reason != "stdin")
    monkeypatch.setattr("rapid_mlx.onboarding.detected_launch_agents", lambda: [])
    events = []
    monkeypatch.setattr("rapid_mlx.telemetry.track.track", lambda *a: events.append(a))
    if reason in {"ci", "github"}:
        monkeypatch.setenv("CI" if reason == "ci" else "GITHUB_ACTIONS", "1")
    if reason in {"integrated", "serve_seen"}:
        (
            tmp_path
            / (
                "first_integration_seen"
                if reason == "integrated"
                else "serve_next_tip_shown"
            )
        ).touch()
    if reason == "legacy_chat_tip_seen":
        (tmp_path / "chat_agent_tip_shown").touch()
    if reason == "unwritable":

        def fail():
            raise OSError("unavailable")

        monkeypatch.setattr("rapid_mlx.onboarding.detected_launch_agents", fail)

    class Output(io.StringIO):
        def isatty(self):
            return reason != "stdout"

    out = Output()
    with _fake_server([_delta(None if reason == "empty" else "ok")]) as (port, _):
        inputs = iter(["exit"] if reason == "no_reply" else ["hello", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        if reason == "failure":
            monkeypatch.setattr(
                cli,
                "_stream_chat_response",
                lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("failed")),
            )
        with patch.object(sys, "stdout", out):
            cli.chat_command(_ns_for_chat(port))
    assert "This tip appears only once" not in out.getvalue()
    assert not events
    if reason != "serve_seen":
        assert not (tmp_path / "serve_next_tip_shown").exists()


def test_chat_command_system_prompt_prepended(monkeypatch):
    canned = [_delta("ok")]
    with _fake_server(canned) as (port, payloads):
        inputs = iter(["q1", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        ns = type("Args", (), {})()
        ns.base_url = f"http://127.0.0.1:{port}"
        ns.port = None
        ns.system = "be terse"
        ns.think = True  # server-default thinking behavior
        ns.max_tokens = 50
        ns.temperature = 0.0
        ns.ready_timeout = 5
        ns.response_timeout = 5
        ns.model = "qwen3.5-4b-4bit"
        cli.chat_command(ns)
    assert payloads[0]["messages"][0] == {"role": "system", "content": "be terse"}
    assert payloads[0]["messages"][1] == {"role": "user", "content": "q1"}


def test_chat_command_default_thinking_off_sends_enable_thinking_false(
    monkeypatch, capsys
):
    """Chat REPL defaults to thinking OFF.

    Reasoning models like Qwen3.5 otherwise leak raw chain-of-thought into
    the user-visible REPL output, and on the default qwen3.5-4b-4bit model
    degenerate into infinite repetition until max-tokens — producing zero
    usable output for a brand-new user. Pinning the default here so a
    refactor doesn't silently restore the broken behavior shipped in 0.6.26.
    """
    canned = [
        {"choices": [{"delta": {"reasoning_content": "private reasoning"}}]},
        _delta("ok"),
    ]
    with _fake_server(canned) as (port, payloads):
        inputs = iter(["q", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        ns = type("Args", (), {})()
        ns.base_url = f"http://127.0.0.1:{port}"
        ns.port = None
        ns.system = None
        ns.think = False  # default
        ns.max_tokens = 50
        ns.temperature = 0.0
        ns.ready_timeout = 5
        ns.response_timeout = 5
        ns.model = "qwen3.5-4b-4bit"
        cli.chat_command(ns)
    assert payloads[0].get("enable_thinking") is False
    # The unsupported nested form must NOT be present.
    assert "chat_template_kwargs" not in payloads[0]
    output = capsys.readouterr().out
    assert "private reasoning" not in output
    assert "[thinking]" not in output
    assert "ok" in output


def test_chat_command_explicit_think_sends_enable_thinking_true(monkeypatch):
    """``--think`` opts back into reasoning mode. The request must carry
    an explicit ``enable_thinking: true``: with the field omitted the server
    sees no thinking preference on a plain chat turn and disables reasoning
    itself, which made the flag a no-op."""
    canned = [_delta("ok")]
    with _fake_server(canned) as (port, payloads):
        inputs = iter(["q", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        ns = type("Args", (), {})()
        ns.base_url = f"http://127.0.0.1:{port}"
        ns.port = None
        ns.system = None
        ns.think = True
        ns.max_tokens = 50
        ns.temperature = 0.0
        ns.ready_timeout = 5
        ns.response_timeout = 5
        ns.model = "qwen3.5-4b-4bit"
        cli.chat_command(ns)
    assert payloads[0].get("enable_thinking") is True


def test_chat_subcommand_accepts_legacy_no_think_flag():
    """``--no-think`` is preserved via argparse BooleanOptionalAction so
    users with prior shell history don't break on upgrade. Behavior matches
    the new default (thinking off)."""
    captured: list = []
    with (
        patch.object(sys, "argv", ["rapid-mlx", "chat", "--no-think"]),
        patch.object(cli, "chat_command", side_effect=captured.append),
    ):
        cli.main()
    assert len(captured) == 1
    assert captured[0].think is False


def test_chat_command_survives_connection_failure(monkeypatch, capsys):
    """If the server is unreachable, the REPL must keep running (not crash)
    and roll back the failed user turn so the next request is clean."""
    # Bind a port and immediately release it so connect() will fail.
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    dead_port = s.getsockname()[1]
    s.close()

    inputs = iter(["hello", "exit"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))

    ns = type("Args", (), {})()
    ns.base_url = f"http://127.0.0.1:{dead_port}"
    ns.port = None
    ns.system = None
    ns.think = False
    ns.max_tokens = 50
    ns.temperature = 0.0
    ns.ready_timeout = 1
    ns.response_timeout = 2
    ns.model = "qwen3.5-4b-4bit"
    # Should not raise — REPL prints "Request failed" and continues to "exit".
    cli.chat_command(ns)
    captured = capsys.readouterr()
    assert "Request failed" in captured.out


def test_chat_command_history_unchanged_on_http_error(monkeypatch):
    """A failed turn must not leave a user message in history (would corrupt
    the next turn). The user-side rollback is a contract we test explicitly."""

    class _ErrHandler(BaseHTTPRequestHandler):
        def log_message(self, *_a, **_kw):
            pass

        def do_POST(self):  # noqa: N802
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"boom")

        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), _ErrHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # We can't easily inspect `messages` post-hoc since chat_command
        # holds it locally — but we can confirm the second turn is sent
        # WITHOUT the failed first turn in the history.
        # Wire two failing POSTs but check the second request body.
        recorded = []
        orig = _ErrHandler.do_POST

        def _capture(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
            recorded.append(json.loads(body))
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"boom")

        _ErrHandler.do_POST = _capture  # type: ignore[assignment]

        inputs = iter(["bad1", "bad2", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        ns = type("Args", (), {})()
        ns.base_url = f"http://127.0.0.1:{port}"
        ns.port = None
        ns.system = None
        ns.think = False
        ns.max_tokens = 50
        ns.temperature = 0.0
        ns.ready_timeout = 5
        ns.response_timeout = 5
        ns.model = "qwen3.5-4b-4bit"
        cli.chat_command(ns)

        _ErrHandler.do_POST = orig  # type: ignore[assignment]
    finally:
        server.shutdown()
        server.server_close()

    # Both turns were sent — and the second turn must NOT carry the failed
    # first turn (rollback contract).
    assert len(recorded) == 2
    assert recorded[1]["messages"] == [{"role": "user", "content": "bad2"}]


def _ns_for_chat(port: int, **overrides) -> object:
    """Build a chat_command argparse namespace pointing at a fake server."""
    ns = type("Args", (), {})()
    ns.base_url = f"http://127.0.0.1:{port}"
    ns.port = None
    ns.system = None
    ns.think = False
    ns.max_tokens = 50
    ns.temperature = 0.0
    ns.ready_timeout = 5
    ns.response_timeout = 5
    ns.model = "qwen3.5-4b-4bit"
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


def test_chat_command_owns_mcp_runtime_without_configuring_serve(monkeypatch, capsys):
    created = []
    cleanup_callbacks = []
    loop_payloads = []

    class _Runtime:
        tools = _FakeMCPRuntime.tools
        server_count = 2
        connection_errors = {}
        # Mirror ChatMCPRuntime (chat_mcp.py) — chat_command reads this in
        # the "MCP ready" banner (cli.py). Added when #1191 introduced
        # server_log_path; the hand-rolled double must carry it too.
        server_log_path = None

        def __init__(self, path):
            assert path == "/tmp/chat-mcp.json"
            self.closed = False
            created.append(self)

        def close(self):
            self.closed = True

    def _complete(base_url, payload, runtime, timeout_s, max_rounds, on_tool_event):
        from rapid_mlx.chat_mcp import ChatToolEvent

        loop_payloads.append((base_url, deepcopy(payload), runtime, timeout_s))
        assert max_rounds == 8
        on_tool_event(ChatToolEvent("start", "call-1", "files__read"))
        on_tool_event(ChatToolEvent("start", "call-evil", "\x1b]52;c;payload\x07"))
        on_tool_event(
            ChatToolEvent(
                "finish",
                "call-1",
                "files__read",
                elapsed_seconds=0.25,
                is_error=False,
            )
        )
        return "done", {"completion_tokens": 1, "finish_reason": "stop"}

    monkeypatch.setattr("rapid_mlx.chat_mcp.ChatMCPRuntime", _Runtime)
    monkeypatch.setattr(cli, "_complete_chat_with_mcp", _complete)
    monkeypatch.setattr("atexit.register", cleanup_callbacks.append)
    monkeypatch.setattr("builtins.input", lambda _p="": next(iter_inputs))

    iter_inputs = iter(["use a tool", "exit"])
    with _fake_server([]) as (port, _payloads):
        cli.chat_command(_ns_for_chat(port, mcp_config="/tmp/chat-mcp.json"))

    assert len(created) == 1
    assert len(loop_payloads) == 1
    assert loop_payloads[0][0] == f"http://127.0.0.1:{port}"
    assert loop_payloads[0][1]["messages"] == [
        {"role": "user", "content": "use a tool"}
    ]
    output = capsys.readouterr().out
    assert "using files.read…" in output
    assert "using ]52;c;payload…" in output
    assert "\x1b" not in output
    assert "✓ files.read (0.25s)" in output
    # The answer itself is NOT printed here: each round is rendered by the
    # streaming path inside _complete_chat_with_mcp. This stub returns without
    # streaming, so the absence of "done" is what proves the caller no longer
    # re-renders — re-rendering would print the answer twice in the real path.
    assert "done" not in output
    assert "1 tok" in output

    assert created[0].closed is True
    cleanup_callbacks[0]()
    assert created[0].closed is True


def test_chat_command_closes_mcp_runtime_on_unexpected_error(monkeypatch):
    created = []

    class _Runtime:
        tools = _FakeMCPRuntime.tools
        server_count = 1
        connection_errors = {}
        server_log_path = None  # mirror ChatMCPRuntime (#1191); banner reads it

        def __init__(self, _path):
            self.closed = False
            created.append(self)

        def close(self):
            self.closed = True

    def _explode(*_args, **_kwargs):
        raise ValueError("unexpected")

    monkeypatch.setattr("rapid_mlx.chat_mcp.ChatMCPRuntime", _Runtime)
    monkeypatch.setattr(cli, "_complete_chat_with_mcp", _explode)
    monkeypatch.setattr("builtins.input", lambda _p="": "use a tool")

    with (
        _fake_server([]) as (port, _payloads),
        pytest.raises(ValueError, match="unexpected"),
    ):
        cli.chat_command(_ns_for_chat(port, mcp_config="/tmp/chat-mcp.json"))

    assert created[0].closed is True


def test_chat_command_surfaces_and_retries_mcp_close_failure(monkeypatch):
    cleanup_callbacks = []
    created = []

    class _Runtime:
        tools = _FakeMCPRuntime.tools
        server_count = 1
        connection_errors = {}
        # mirror ChatMCPRuntime (#1191) — without this the banner's
        # server_log_path read raised AttributeError, which was masked by
        # the close-failure RuntimeError this test asserts (right assert,
        # wrong reason). Now the close-failure is the ONLY failure path.
        server_log_path = None

        def __init__(self, _path):
            self.close_calls = 0
            created.append(self)

        def close(self):
            self.close_calls += 1
            if self.close_calls == 1:
                raise RuntimeError("still stopping")

    monkeypatch.setattr("rapid_mlx.chat_mcp.ChatMCPRuntime", _Runtime)
    monkeypatch.setattr("atexit.register", cleanup_callbacks.append)
    monkeypatch.setattr("builtins.input", lambda _p="": "exit")

    with (
        _fake_server([]) as (port, _payloads),
        pytest.raises(RuntimeError, match="Failed to close MCP runtime"),
    ):
        cli.chat_command(_ns_for_chat(port, mcp_config="/tmp/chat-mcp.json"))

    cleanup_callbacks[0]()
    assert created[0].close_calls == 2


def test_chat_command_reports_mcp_startup_failure(monkeypatch, capsys):
    class _BrokenRuntime:
        def __init__(self, _path):
            raise RuntimeError("cannot connect")

    monkeypatch.setattr("rapid_mlx.chat_mcp.ChatMCPRuntime", _BrokenRuntime)
    with (
        _fake_server([]) as (port, _payloads),
        pytest.raises(SystemExit) as exc,
    ):
        cli.chat_command(_ns_for_chat(port, mcp_config="/tmp/bad.json"))
    assert exc.value.code == 1
    assert "Failed to start MCP" in capsys.readouterr().out


def test_stream_chat_response_captures_usage_into_metrics():
    """When the server emits a usage chunk (stream_options.include_usage),
    `_stream_chat_response` populates the metrics dict so the chat REPL
    can print the token-speed line."""
    canned = [
        _delta("Hello"),
        _delta(", world!"),
        # Final usage-only chunk: empty choices, populated usage block.
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 4}},
    ]
    metrics: dict = {}
    with (
        _fake_server(canned) as (port, _payloads),
        patch.object(sys, "stdout", io.StringIO()),
    ):
        full = cli._stream_chat_response(
            f"http://127.0.0.1:{port}",
            {"model": "x", "messages": [], "stream": True},
            timeout_s=10,
            metrics=metrics,
        )
    assert full == "Hello, world!"
    assert metrics["completion_tokens"] == 4
    assert metrics["prompt_tokens"] == 7


def test_chat_command_help_command_prints_help(monkeypatch, capsys):
    """`/help` lists the slash commands and exits to the prompt without
    sending anything to the server."""
    canned = [_delta("ok")]  # never sent — REPL exits before any POST
    with _fake_server(canned) as (port, payloads):
        inputs = iter(["/help", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    out = capsys.readouterr().out
    for needle in ("/help", "/reset", "/model", "/save", "/exit"):
        assert needle in out, f"help output missing {needle!r}"
    assert payloads == [], "help must not send any chat completion request"


def test_chat_command_unknown_slash_command_warns(monkeypatch, capsys):
    """`/foo` produces a friendly hint and does NOT POST to the server."""
    canned = [_delta("ok")]
    with _fake_server(canned) as (port, payloads):
        inputs = iter(["/madeup", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    out = capsys.readouterr().out
    assert "Unknown command" in out
    assert "/help" in out
    assert payloads == []


def test_chat_command_save_writes_markdown_file(monkeypatch, tmp_path, capsys):
    """`/save <path>` serialises history (sans system prompt) to markdown."""
    canned = [_delta("Hi there!")]
    out_path = tmp_path / "convo.md"
    with _fake_server(canned) as (port, _payloads):
        inputs = iter(["hello", f"/save {out_path}", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    body = out_path.read_text(encoding="utf-8")
    assert "# rapid-mlx chat" in body
    assert "## User" in body and "hello" in body
    assert "## Assistant" in body and "Hi there!" in body
    assert "Saved" in capsys.readouterr().out


def test_chat_command_save_without_arg_prints_usage(monkeypatch, capsys):
    """Bare `/save` should not crash — prints a Usage hint."""
    canned = [_delta("ok")]
    with _fake_server(canned) as (port, _payloads):
        inputs = iter(["/save", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    assert "Usage: /save" in capsys.readouterr().out


def test_chat_command_multiline_heredoc_collected_into_one_message(monkeypatch):
    """Triple-quote heredoc collects multiple input lines into a single
    user message. Critical for pasting code blocks."""
    canned = [_delta("noted")]
    with _fake_server(canned) as (port, payloads):
        inputs = iter(['"""', "line one", "line two", '"""', "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    assert len(payloads) == 1
    msg = payloads[0]["messages"][0]
    assert msg["role"] == "user"
    assert msg["content"] == "line one\nline two"


def test_chat_command_sends_stream_options_include_usage(monkeypatch):
    """Chat payload must request usage in the stream so the speed line
    can show real (not estimated) token counts."""
    canned = [_delta("hi"), {"choices": [], "usage": {"completion_tokens": 1}}]
    with _fake_server(canned) as (port, payloads):
        inputs = iter(["q", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    assert payloads[0].get("stream_options") == {"include_usage": True}


def test_chat_command_speed_line_uses_server_token_count(monkeypatch, capsys):
    """When the server reports usage, the speed line shows the real count
    (not an estimate prefixed with `~`)."""
    canned = [
        _delta("hello world"),
        {"choices": [], "usage": {"completion_tokens": 17}},
    ]
    with _fake_server(canned) as (port, _payloads):
        inputs = iter(["q", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    out = capsys.readouterr().out
    assert "17 tok" in out
    assert "tok/s" in out
    assert "~17" not in out


def test_stream_chat_response_renders_atx_headings(monkeypatch):
    """TTY output renders Markdown headings and inline code semantically."""

    class _Tty(io.StringIO):
        def isatty(self):
            return True

    canned = [
        _delta("# Big\n"),
        _delta("## Sub\n"),
        _delta("Body line with `code`.\n"),
        _delta("### Smaller\n"),
        _delta("Tail.\n"),
    ]
    out_buf = _Tty()
    with (
        _fake_server(canned) as (port, _payloads),
        patch.object(sys, "stdout", out_buf),
        patch.dict("os.environ", {"TERM": "xterm-256color"}, clear=False),
    ):
        # Make sure NO_COLOR isn't set in the test env.
        os = __import__("os")
        os.environ.pop("NO_COLOR", None)
        os.environ.pop("CI", None)
        full = cli._stream_chat_response(
            f"http://127.0.0.1:{port}",
            {"model": "x", "messages": [], "stream": True},
            timeout_s=10,
        )
    rendered = out_buf.getvalue()
    final_render = rendered.rsplit("\x1b[2K", 1)[-1]
    # Plain text content survived intact.
    assert full == "# Big\n## Sub\nBody line with `code`.\n### Smaller\nTail.\n"
    assert "# Big" in rendered  # Incremental preview before the final render.
    # Rich terminal output styles content and removes Markdown punctuation.
    assert "\x1b[" in final_render, "expected ANSI escapes on a TTY render"
    assert "Big" in final_render and "Sub" in final_render
    assert "# Big" not in final_render and "## Sub" not in final_render
    assert "`code`" not in final_render
    assert "Body line with " in final_render and "code" in final_render


@pytest.mark.parametrize(
    "environment",
    [
        {"CI": "true", "TERM": "xterm-256color"},
        {"TERM": "dumb"},
    ],
)
def test_stream_chat_response_reasoning_is_plain_on_noninteractive_tty(environment):
    """CI and dumb pseudo-TTYs must not receive direct ANSI reasoning chrome."""

    class _Tty(io.StringIO):
        def isatty(self):
            return True

    canned = [
        {"choices": [{"delta": {"reasoning_content": "working"}}]},
        _delta("answer"),
    ]
    out_buf = _Tty()
    with (
        _fake_server(canned) as (port, _payloads),
        patch.object(sys, "stdout", out_buf),
        patch.dict("os.environ", environment, clear=True),
    ):
        full = cli._stream_chat_response(
            f"http://127.0.0.1:{port}",
            {"model": "x", "messages": [], "stream": True},
            timeout_s=10,
        )

    assert full == "answer"
    assert out_buf.getvalue() == "[thinking] working\nanswer"
    assert "\x1b" not in out_buf.getvalue()


@pytest.mark.parametrize("enable_thinking", [False, True, None])
@pytest.mark.parametrize("is_tty", [False, True])
def test_stream_chat_response_respects_thinking_display_preference(
    monkeypatch, enable_thinking, is_tty
):
    """Always-reasoning responses respect the request's display preference."""
    monkeypatch.setattr("rapid_mlx.chat_render.supports_rich_output", lambda _: is_tty)
    canned = [
        {"choices": [{"delta": {"reasoning_content": "private "}}]},
        # A coalesced reasoning/answer chunk must retain the answer too.
        {"choices": [{"delta": {"reasoning_content": "reasoning", "content": "ok"}}]},
        _delta("!"),
    ]
    payload = {"model": "lfm2.5-2.6b-4bit", "messages": [], "stream": True}
    if enable_thinking is not None:
        payload["enable_thinking"] = enable_thinking
    metrics = {}
    output = io.StringIO()
    with (
        _fake_server(canned) as (port, payloads),
        patch.object(sys, "stdout", output),
    ):
        answer = cli._stream_chat_response(
            f"http://127.0.0.1:{port}", payload, timeout_s=10, metrics=metrics
        )
    assert answer == "ok!"
    assert metrics["reasoning_content"] == "private reasoning"
    assert payloads == [payload]
    if enable_thinking is False:
        assert "private reasoning" not in output.getvalue()
        assert "[thinking]" not in output.getvalue()
        assert "ok!" in output.getvalue()
        if not is_tty:
            assert output.getvalue() == "ok!"
    else:
        assert "[thinking]" in output.getvalue()
        assert "private reasoning" in output.getvalue()


def test_chat_command_heredoc_does_not_trigger_slash_dispatch(monkeypatch):
    """A heredoc body whose first line starts with `/save` (or any
    slash) must reach the model as a regular user message, not get
    silently swallowed by the slash-command dispatcher. Pasted markdown
    docs whose first line is a path (`/path/to/file.py`) was a real
    regression in round-1 review."""
    canned = [_delta("ack")]
    with _fake_server(canned) as (port, payloads):
        # Heredoc body opens with `/save`-looking text — must NOT be
        # dispatched as the /save slash command.
        inputs = iter(['"""', "/save broken.txt", "second line", '"""', "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    assert len(payloads) == 1, "heredoc body must reach the server as a chat turn"
    msg = payloads[0]["messages"][0]
    assert msg["role"] == "user"
    assert msg["content"] == "/save broken.txt\nsecond line"


def test_chat_command_save_refuses_to_overwrite(monkeypatch, tmp_path, capsys):
    """`/save` must NOT silently clobber an existing file — destructive
    and easily triggered by typing the same path twice."""
    canned = [_delta("ok")]
    target = tmp_path / "convo.md"
    target.write_text("PRE-EXISTING CONTENT")
    with _fake_server(canned) as (port, _payloads):
        inputs = iter(["hi", f"/save {target}", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    assert target.read_text() == "PRE-EXISTING CONTENT", "must not overwrite"
    assert "already exists" in capsys.readouterr().out


def test_chat_command_save_creates_parent_directories(monkeypatch, tmp_path):
    """`/save logs/2026/convo.md` should auto-create the parent dirs
    instead of failing with a confusing ENOENT."""
    canned = [_delta("ok")]
    nested = tmp_path / "logs" / "subdir" / "convo.md"
    with _fake_server(canned) as (port, _payloads):
        inputs = iter(["hi", f"/save {nested}", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    assert nested.exists()
    assert "## User" in nested.read_text(encoding="utf-8")


def test_stream_chat_response_no_false_positive_on_repeated_lists(monkeypatch):
    """Legitimate repetitive content (a list of zeros, a markdown table
    separator) used to trip the round-1 guard's `≤2 unique tokens in 30`
    rule. The new guard requires the SAME single token to repeat
    consecutively, so these must stream through cleanly."""
    canned = [_delta("[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]")]
    with (
        _fake_server(canned) as (port, _payloads),
        patch.object(sys, "stdout", io.StringIO()) as buf,
    ):
        full = cli._stream_chat_response(
            f"http://127.0.0.1:{port}",
            {"model": "x", "messages": [], "stream": True},
            timeout_s=10,
        )
    assert full == "[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]"
    assert "repeating" not in buf.getvalue()


def test_has_short_pattern_dominating_suffix_unit():
    """Direct unit tests for the char-level repetition detector.

    The token-level counter (whitespace-split) misses degenerate output
    that has NO whitespace separator. This helper is the safety net.
    """
    # 1. The smoking-gun case: long suffix of one word, no separator.
    assert cli._has_short_pattern_dominating_suffix("Barley" * 200)
    # 2. Same word with a single-char separator also degenerate.
    assert cli._has_short_pattern_dominating_suffix("Barley " * 200)
    # 3. Single-char repetition.
    assert cli._has_short_pattern_dominating_suffix("x" * 800)
    # 4. Pattern partially through the window — still triggers once the
    #    suffix is long enough to dominate.
    prefix = "Here is a poem about hops, malt, and barley:\n\n"
    assert cli._has_short_pattern_dominating_suffix(prefix + "BarleyBarley" * 100)
    # 5. Long-cycle phrase loop (the "Roman Empire" bug found by the
    #    chat-bug-hunt agent). A ~190-char clause repeating 4+ times
    #    must trigger — the window is 600, so we need >2 reps to fill
    #    it. Earlier ``pattern_max_len=30`` was too tight; KMP now
    #    detects periods up to ``max_period=300``.
    long_phrase = (
        "saw the suicide of the last Republic in 44 BCE, "
        "witnessed the rise of the First Triumvirate and the Gallic "
        "Wars of the 1st century BCE, experienced the suicide of the "
        "last Republic in 44 BCE, "
    )
    # The agent observed ~6500 chars of looping; 5 reps (~960 chars)
    # comfortably exceeds the 600-char window.
    assert cli._has_short_pattern_dominating_suffix(long_phrase * 5)
    # 6. NOT triggered: short content (below window threshold).
    assert not cli._has_short_pattern_dominating_suffix("Barley" * 10)
    # 7. NOT triggered: diverse list content.
    diverse = ", ".join(str(i) for i in range(300))  # well > 600 chars
    assert not cli._has_short_pattern_dominating_suffix(diverse)
    # 8. NOT triggered: legit prose at length. (Note: simple repetitions
    #    of the same sentence DO count as periodic and would trigger —
    #    that's correct, since "same sentence 20 times" is itself
    #    degenerate output. We use truly varied prose here.)
    diverse_prose = (
        "Computers were built to free us from drudgery, yet we have "
        "made them slaves of distraction. The pixel does not care "
        "what wakes it; only the human does. To name a thing is to "
        "begin to own it; to share that name is to lose half. Great "
        "engineers prefer boring problems with consequential answers. "
        "Sometimes the simplest tool is the one that survives, not "
        "because it was clever, but because nobody could break it. "
        "Latency is rude; jitter is hostile; both deserve apology. "
        "If a feature ships without an off switch, the off switch "
        "ships next quarter as a P0. Most production incidents begin "
        "with a person who could not say no. The only fearless review "
        "is the one before the merge."
    )
    assert not cli._has_short_pattern_dominating_suffix(diverse_prose)
    # 9. NOT triggered: short identical-element list (15 zeros). This is
    #    the round-1 false-positive case — keep it safe.
    assert not cli._has_short_pattern_dominating_suffix(
        "[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]"
    )
    # 10. NOT triggered: aperiodic content longer than the window. The
    #     KMP detector must not fire on text whose smallest period
    #     exceeds ``max_period`` even when the window is full. We build
    #     a 700-char string with deterministic but non-repeating content
    #     (LCG-style hex digits — irregular enough that no short cycle
    #     dominates).
    import hashlib

    aperiodic = "".join(hashlib.md5(str(i).encode()).hexdigest()[0] for i in range(700))
    assert len(aperiodic) >= 700
    assert not cli._has_short_pattern_dominating_suffix(aperiodic)
    # 11. NOT triggered: a deterministic 400-char block repeated only
    #     1.5x — period (~400) exceeds the 300-char ceiling, so the
    #     detector must let it pass. (Block built from sha256 hex
    #     truncated to a length that has no shorter internal period.)
    long_random = hashlib.sha256(b"seed").hexdigest()  # 64 hex
    long_random = (long_random * 7)[:400]  # 400-char deterministic block
    assert not cli._has_short_pattern_dominating_suffix(long_random + long_random[:200])
    # 12. Custom max_period override works: a 400-char repeating pattern
    #     should trigger when max_period is bumped above its length.
    pattern_400 = (hashlib.sha256(b"x").hexdigest() * 7)[:400]
    assert cli._has_short_pattern_dominating_suffix(
        pattern_400 * 3, window=600, max_period=450
    )
    # 13. ``period == n`` boundary: an aperiodic full-window string
    #     must NOT trigger even when the caller passes
    #     ``max_period >= window``. Without an explicit ``period < n``
    #     guard, KMP returns ``period == n`` and the comparison
    #     ``n <= max_period`` would fire a false positive. Defaults
    #     never hit this (max_period=300 < window=600), but the helper
    #     exposes both knobs so the contract must hold.
    assert not cli._has_short_pattern_dominating_suffix(
        aperiodic, window=300, max_period=300
    )


def test_chat_command_save_refuses_on_empty_conversation(monkeypatch, tmp_path, capsys):
    """``/save`` against a fresh chat (no turns yet) must not create a
    0-message file. Previously the empty file blocked subsequent saves
    to the same path, since exclusive-mode open refuses overwrite."""
    canned = [_delta("ack")]
    target = tmp_path / "early-save.md"
    with _fake_server(canned) as (port, _payloads):
        # Save BEFORE sending any chat turn.
        inputs = iter([f"/save {target}", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    out = capsys.readouterr().out
    assert not target.exists(), "/save on empty conversation must not create a file"
    assert "Nothing to save" in out, f"expected friendly empty-save hint; got {out!r}"


def test_stream_chat_response_aborts_on_no_whitespace_repetition(monkeypatch):
    """The new char-level guard must fire on the qwen3.5-4b-4bit regression
    where the model emits ``BarleyBarleyBarley...`` with NO whitespace
    separator. The whitespace-token guard cannot catch this — a single
    chunk of 6000 chars splits to one token whose count is 1.

    We feed a single delta carrying 1000 ``Barley`` repetitions. With
    only the old guard the whole thing would dump and the abort would
    never fire."""
    canned = [_delta("Barley" * 1000)]
    with (
        _fake_server(canned) as (port, _payloads),
        patch.object(sys, "stdout", io.StringIO()) as buf,
    ):
        full = cli._stream_chat_response(
            f"http://127.0.0.1:{port}",
            {"model": "x", "messages": [], "stream": True},
            timeout_s=10,
        )
    rendered = buf.getvalue()
    # Because the entire run is in one chunk and the char-guard runs
    # AFTER ``full +=``, the chunk has been fully appended before the
    # guard fires — so the abort message is what the user sees right
    # after the dump. ``full`` therefore equals the input but the abort
    # message MUST be present.
    assert "Barley" in full
    assert "repeating" in rendered or "repetition" in rendered, (
        "char-level guard must fire on no-whitespace repetition"
    )


def test_stream_chat_response_token_guard_wins_when_both_eligible(monkeypatch):
    """When a single chunk satisfies BOTH the token-level guard
    (whitespace-separated repetition) AND the char-level guard
    (KMP periodicity), the token-level guard must fire first — the
    char-level guard is a fallback, not a duplicate firing path.

    Two independent assertions pin the contract so a future refactor
    that flips precedence (or makes the char guard slice mid-chunk)
    cannot accidentally pass:

    1. Behavioral: ``"Barley " * 200`` produces a far-shorter ``full``
       than the full 1400-char chunk that the post-emit char guard
       would yield.
    2. Spy: assert ``_has_short_pattern_dominating_suffix`` is NOT
       invoked once the token guard has already set
       ``repetition_aborted`` (the call site short-circuits on the
       ``not repetition_aborted`` precondition).
    """
    canned = [_delta("Barley " * 200)]
    char_guard_calls: list = []
    real_helper = cli._has_short_pattern_dominating_suffix

    def _spy(*args, **kwargs):
        char_guard_calls.append(args)
        return real_helper(*args, **kwargs)

    monkeypatch.setattr(cli, "_has_short_pattern_dominating_suffix", _spy)
    with (
        _fake_server(canned) as (port, _payloads),
        patch.object(sys, "stdout", io.StringIO()) as buf,
    ):
        full = cli._stream_chat_response(
            f"http://127.0.0.1:{port}",
            {"model": "x", "messages": [], "stream": True},
            timeout_s=10,
        )
    # (1) Behavioral: token-level guard wins → mid-chunk slice →
    # ``full`` should be well under the full 200-rep dump (1400 chars).
    # Allow some slack since REPEAT_LIMIT controls the exact cutoff.
    assert "Barley" in full
    assert len(full) < 700, (
        f"token-level guard must slice mid-chunk; got {len(full)} chars "
        "— suspect char-level guard fired on the full chunk"
    )
    assert "repeating" in buf.getvalue() or "repetition" in buf.getvalue()
    # (2) Spy: char-level guard must not run once token guard has
    # already aborted. Single-chunk streams: token guard fires inside
    # the chunk and then ``repetition_aborted`` short-circuits the
    # ``if not repetition_aborted and _has_short_pattern...`` check.
    assert char_guard_calls == [], (
        "char-level guard must not be invoked once token guard has aborted; "
        f"got {len(char_guard_calls)} calls"
    )


def test_stream_chat_response_aborts_on_repetition(monkeypatch):
    """The repetition guard must cut the stream when the model degenerates
    into the same token repeated 30+ times — otherwise the screen fills
    with garbage and the REPL feels broken. We model the real-world
    scenario by feeding the same word as 80 separate chunks (matching how
    a token-streaming server actually delivers degenerate output).
    """
    canned = [_delta("Barley ") for _ in range(80)]
    with (
        _fake_server(canned) as (port, _payloads),
        patch.object(sys, "stdout", io.StringIO()) as buf,
    ):
        full = cli._stream_chat_response(
            f"http://127.0.0.1:{port}",
            {"model": "x", "messages": [], "stream": True},
            timeout_s=10,
        )
    # Guard kicked in well before the 80th chunk.
    assert full.count("Barley") < 80
    assert "repeating" in buf.getvalue() or "repetition" in buf.getvalue()


def test_ensure_model_downloaded_calls_disk_check(monkeypatch, hub_online_env):
    """`_ensure_model_downloaded` must gate on `_check_disk_space` so a
    user without room for a 20 GB model fails fast with a clear error
    instead of a 90 % partial download."""
    # Force the cache-miss path so we reach the download branch.
    monkeypatch.setattr(
        "huggingface_hub.try_to_load_from_cache", lambda *_a, **_kw: None
    )
    # Force a non-existent model_name path.
    monkeypatch.setattr("os.path.exists", lambda _p: False)

    called: list = []

    def _fake_check(name, force=False):
        called.append((name, force))

    monkeypatch.setattr(cli, "_check_disk_space", _fake_check)
    # Make snapshot_download a no-op so we don't hit the network.
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download", lambda *_a, **_kw: "/tmp/fake"
    )
    # Stub model_info too so we don't query the API.
    monkeypatch.setattr(
        "huggingface_hub.model_info",
        lambda *_a, **_kw: type("I", (), {"siblings": []})(),
    )

    cli._ensure_model_downloaded("mlx-community/Fake-Model-1B")
    cli._ensure_model_downloaded("mlx-community/Fake-Model-1B", force_disk_check=True)
    assert called == [
        ("mlx-community/Fake-Model-1B", False),
        ("mlx-community/Fake-Model-1B", True),
    ]


def test_ensure_model_downloaded_aborts_when_the_hub_wont_answer(
    monkeypatch, hub_online_env
):
    """An unreachable Hub must abort the pre-download, not fall through to it.

    ``snapshot_download``'s own revision lookup has no deadline — huggingface_hub
    hands httpx an explicit ``timeout=None``, which disables the client timeout
    rather than inheriting it — so entering it on a blackholed network hangs
    until the desktop's 30-minute stall window. The bounded probe in front of it
    is what turns that hang into an error, and it only helps if we stop here.

    It must also exit rather than raise: the generic handler at the bottom of
    ``_ensure_model_downloaded`` converts any non-404 exception into
    "Pre-download skipped; server will retry" and starts the serve subprocess,
    which walks straight back into the same unbounded lookup.
    """
    from rapid_mlx import _download_gate as gate

    monkeypatch.setattr(
        "huggingface_hub.try_to_load_from_cache", lambda *_a, **_kw: None
    )
    monkeypatch.setattr("os.path.exists", lambda _p: False)
    monkeypatch.setattr(cli, "_check_disk_space", lambda *_a, **_kw: None)
    monkeypatch.setattr(gate, "_HF_RESOLVE_TIMEOUT_SECONDS", 0.2)

    downloaded: list = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda *a, **kw: downloaded.append(a) or "/tmp/fake",
    )
    monkeypatch.setattr(
        "huggingface_hub.model_info", lambda *_a, **_kw: threading.Event().wait()
    )

    with pytest.raises(SystemExit) as excinfo:
        cli._ensure_model_downloaded("mlx-community/Fake-Model-1B")

    assert excinfo.value.code == 1
    assert downloaded == []  # never entered the unbounded download


def test_ensure_model_downloaded_pins_resolved_sha_and_records_main_ref(
    monkeypatch, hub_online_env
):
    """The bounded probe result must replace, not precede, an unbounded lookup."""
    from types import SimpleNamespace

    from rapid_mlx import _download_gate as gate

    monkeypatch.setattr("os.path.exists", lambda _p: False)
    monkeypatch.setattr(cli, "_check_disk_space", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_try_mirror_prefetch", lambda *_a, **_kw: False)
    monkeypatch.setattr(gate, "is_repo_cached", lambda _repo: False)
    monkeypatch.setattr(gate, "mflux_missing_weights", lambda _repo: None)
    sha = "b" * 40
    monkeypatch.setattr(
        "huggingface_hub.model_info",
        lambda *_a, **_kw: SimpleNamespace(sha=sha, siblings=[]),
    )
    downloads = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda *a, **kw: downloads.append((a, kw)) or "/tmp/fake",
    )
    pins = []
    monkeypatch.setattr(gate, "pin_main_ref", lambda *a: pins.append(a))

    cli._ensure_model_downloaded("org/repo")

    assert downloads == [(("org/repo",), {"revision": sha})]
    assert pins == [("org/repo", sha)]


def test_ensure_model_downloaded_uses_strict_cache_probe(monkeypatch):
    """Codex round-3 BLOCKING #2 (sibling fix): the chat REPL's pre-download
    probe used to short-circuit on cached ``config.json`` alone — same
    bypass we closed in ``is_repo_cached``. After the fix it must defer
    to ``is_repo_cached`` (weight-file-required) so a partial cache no
    longer skips the foreground download and re-throws the user back into
    the silent-spawn-then-download trap."""
    # Force not-a-local-path.
    monkeypatch.setattr("os.path.exists", lambda _p: False)

    cache_calls: list = []

    def _fake_is_cached(name: str) -> bool:
        cache_calls.append(name)
        return True

    monkeypatch.setattr("rapid_mlx._download_gate.is_repo_cached", _fake_is_cached)

    # If the strict probe returns True the function must return without
    # touching the disk gate or snapshot_download (cache hit path).
    monkeypatch.setattr(
        cli,
        "_check_disk_space",
        lambda *_a, **_kw: pytest.fail("disk gate must NOT fire on cache hit"),
    )
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda *_a, **_kw: pytest.fail("download must NOT fire on cache hit"),
    )

    cli._ensure_model_downloaded("mlx-community/Cached-Model-1B")
    assert cache_calls == ["mlx-community/Cached-Model-1B"], (
        "cache probe must be invoked exactly once with the repo id"
    )


def test_chat_command_heredoc_preserves_indentation_and_blank_lines(monkeypatch):
    """Heredoc must preserve leading whitespace (Python indentation) and
    trailing blank lines verbatim — calling ``.strip()`` corrupts exactly
    the code-paste workflow the heredoc exists for."""
    canned = [_delta("ack")]
    with _fake_server(canned) as (port, payloads):
        inputs = iter(
            [
                '"""',
                "    def f():",
                "        return 1",
                "",  # blank line in the middle
                "    g()",
                "",  # trailing blank
                '"""',
                "exit",
            ]
        )
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    assert len(payloads) == 1
    msg = payloads[0]["messages"][0]
    expected = "    def f():\n        return 1\n\n    g()\n"
    assert msg["content"] == expected, (
        f"heredoc must preserve leading spaces + trailing blank, "
        f"got: {msg['content']!r}"
    )


def test_chat_command_save_uses_exclusive_mode_no_toctou(monkeypatch, tmp_path):
    """``/save`` must call ``open(path, 'x')`` so the existence check is
    atomic. An ``exists()``-then-``open('w')`` pair is TOCTOU-racy and a
    symlink to an arbitrary path can defeat ``os.path.exists`` on the
    first probe but still get clobbered on the open."""
    canned = [_delta("ok")]
    target = tmp_path / "x.md"
    seen_modes: list[str] = []
    real_open = open

    def _spy_open(path, mode="r", *args, **kwargs):
        if str(path) == str(target):
            seen_modes.append(mode)
        return real_open(path, mode, *args, **kwargs)

    with (
        _fake_server(canned) as (port, _payloads),
        patch("builtins.open", side_effect=_spy_open),
    ):
        inputs = iter(["hi", f"/save {target}", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    assert "x" in seen_modes, (
        f"expected /save to open with exclusive mode 'x' (got modes={seen_modes})"
    )


def test_chat_command_sigterm_handler_installed_before_spawn(monkeypatch):
    """SIGTERM handler MUST be installed before any ``_spawn_chat_server``
    call. A SIGTERM landing in the window between Popen() and
    signal.signal() uses Python's default handler (skips atexit) and
    orphans the spawned server."""
    import signal as _signal

    call_order: list[str] = []

    real_signal = _signal.signal

    def _spy_signal(signum, handler):
        if signum == _signal.SIGTERM:
            call_order.append("signal.SIGTERM")
        return real_signal(signum, handler)

    def _fake_spawn(*_a, **_kw):
        call_order.append("spawn")

        # Return a no-op proc plus a base_url that points at the fake
        # server so the rest of the REPL flow is unaffected.
        class _NoopProc:
            _rapid_mlx_log = None
            _rapid_mlx_log_path = None

            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                pass

            def kill(self):
                pass

        return _NoopProc(), f"http://127.0.0.1:{port}"

    monkeypatch.setattr("signal.signal", _spy_signal)
    monkeypatch.setattr(cli, "_spawn_chat_server", _fake_spawn)
    monkeypatch.setattr(cli, "_ensure_model_downloaded", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_wait_for_chat_server", lambda *_a, **_kw: None)

    canned = [_delta("ok")]
    with _fake_server(canned) as (fake_port, _payloads):
        port = fake_port
        inputs = iter(["hi", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        # Take the spawn path: clear base_url and port so chat_command
        # falls into the "spawn our own" branch.
        ns = _ns_for_chat(fake_port)
        ns.base_url = None
        ns.port = None
        cli.chat_command(ns)
    assert "signal.SIGTERM" in call_order, "SIGTERM handler was never installed"
    assert "spawn" in call_order, "spawn never happened"
    assert call_order.index("signal.SIGTERM") < call_order.index("spawn"), (
        f"SIGTERM handler installed AFTER spawn — orphan window. "
        f"call_order={call_order}"
    )


def test_chat_command_forwards_cache_policies_and_log_target(monkeypatch, capsys):
    spawn_kwargs: dict = {}
    download_kwargs: dict = {}

    class _NoopProc:
        _rapid_mlx_log = None
        _rapid_mlx_log_path = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            pass

        def kill(self):
            pass

    def _fake_spawn(*_a, **kwargs):
        spawn_kwargs.update(kwargs)
        return _NoopProc(), f"http://127.0.0.1:{port}"

    monkeypatch.delenv("RAPID_MLX_LOG_FILE", raising=False)
    monkeypatch.setattr(cli, "_spawn_chat_server", _fake_spawn)
    monkeypatch.setattr(
        cli, "_ensure_model_downloaded", lambda *_a, **kw: download_kwargs.update(kw)
    )
    monkeypatch.setattr(cli, "_wait_for_chat_server", lambda *_a, **_kw: True)

    with _fake_server([_delta("ok")]) as (fake_port, _payloads):
        port = fake_port
        inputs = iter(["exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        ns = _ns_for_chat(fake_port)
        ns.base_url = None
        ns.port = None
        ns.force_disk_check = True
        ns.disable_disk_caches = True
        ns.disable_model_downloads = True
        ns.log_file = "/dev/null"
        cli.chat_command(ns)

    assert download_kwargs["force_disk_check"] is True
    assert spawn_kwargs["force_disk_check"] is True
    assert spawn_kwargs["disable_disk_caches"] is True
    assert spawn_kwargs["disable_model_downloads"] is True
    assert spawn_kwargs["log_target"] == "/dev/null"
    assert "log: discarded (/dev/null)" in capsys.readouterr().out


def test_chat_command_rejects_unusable_log_file(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("RAPID_MLX_LOG_FILE", raising=False)
    monkeypatch.setattr(
        cli, "_spawn_chat_server", lambda *_a, **_kw: pytest.fail("must not spawn")
    )
    ns = _ns_for_chat(0)
    ns.base_url = None
    ns.port = None
    ns.log_file = str(tmp_path / "missing" / "server.log")
    with pytest.raises(SystemExit) as exc:
        cli.chat_command(ns)
    assert exc.value.code == 2
    assert "does not exist" in capsys.readouterr().err


def test_chat_model_switch_refuses_draft_before_download(monkeypatch, capsys):
    """The in-process /model path must run the draft gate before its own
    prefetch and leave the current server alive."""
    spawned: list[object] = []
    downloaded: list[str] = []

    class _FakeProc:
        _rapid_mlx_log = None
        _rapid_mlx_log_path = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    def _fake_spawn(
        model, log_path, served_name=None, *, register_in=None, log_handle=None
    ):
        proc = _FakeProc()
        spawned.append(proc)
        if register_in is not None:
            register_in.append(proc)
        if log_handle is not None:
            log_handle.release()
        return proc, f"http://127.0.0.1:{port}"

    monkeypatch.setattr(cli, "_spawn_chat_server", _fake_spawn)
    monkeypatch.setattr(
        cli,
        "_ensure_model_downloaded",
        lambda model, *, auto_mtp=True: downloaded.append(model),
    )
    monkeypatch.setattr(cli, "_wait_for_chat_server", lambda *_a, **_kw: True)

    with _fake_server([_delta("ack")]) as (fake_port, _payloads):
        port = fake_port
        inputs = iter(["/model qwen3.6-35b-mtp-4bit", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        ns = _ns_for_chat(fake_port, model="mlx-community/Qwen3.5-4B-4bit")
        ns.base_url = None
        ns.port = None
        cli.chat_command(ns)

    output = capsys.readouterr().out
    assert "draft checkpoint" in output
    assert "previous server still running" in output
    assert downloaded == ["mlx-community/Qwen3.5-4B-4bit"]
    assert len(spawned) == 1


def test_chat_model_switch_to_flash_1214_declined_keeps_server(monkeypatch, capsys):
    """Declining the Flash 1214 download inside chat must not download
    anything or replace the running server."""
    spawned: list[object] = []
    downloaded: list[str] = []

    class _FakeProc:
        _rapid_mlx_log = None
        _rapid_mlx_log_path = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    def _fake_spawn(
        model, log_path, served_name=None, *, register_in=None, log_handle=None
    ):
        proc = _FakeProc()
        spawned.append(proc)
        if register_in is not None:
            register_in.append(proc)
        if log_handle is not None:
            log_handle.release()
        return proc, f"http://127.0.0.1:{port}"

    monkeypatch.setattr(cli, "_spawn_chat_server", _fake_spawn)
    monkeypatch.setattr(
        cli,
        "_ensure_model_downloaded",
        lambda model, *, auto_mtp=True: downloaded.append(model),
    )
    monkeypatch.setattr(cli, "_wait_for_chat_server", lambda *_a, **_kw: True)
    monkeypatch.setattr(cli, "_admit_flash_1214_switch", lambda: False)

    with _fake_server([_delta("ack")]) as (fake_port, _payloads):
        port = fake_port
        inputs = iter(["/model deepseek-v41-flash-1214", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        ns = _ns_for_chat(fake_port, model="mlx-community/Qwen3.5-4B-4bit")
        ns.base_url = None
        ns.port = None
        cli.chat_command(ns)

    output = capsys.readouterr().out
    assert "Model switch cancelled" in output
    assert "previous server still running" in output
    assert downloaded == ["mlx-community/Qwen3.5-4B-4bit"]
    assert len(spawned) == 1


def test_chat_command_switch_model_rollback_on_wait_failure(monkeypatch, capsys):
    """When the candidate server fails the readiness wait, ``_switch_model``
    must (1) tear down the candidate proc, (2) keep the old proc as the
    active one, and (3) NOT clear chat history. Round-1 P0 regression test."""

    spawned: list[object] = []

    class _FakeProc:
        def __init__(self, name):
            self.name = name
            self._rapid_mlx_log = None
            self._rapid_mlx_log_path = None
            self._terminated = False

        def poll(self):
            return None if not self._terminated else 0

        def terminate(self):
            self._terminated = True

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self._terminated = True

    def _fake_spawn(
        model, log_path, served_name=None, *, register_in=None, log_handle=None
    ):
        proc = _FakeProc(model)
        spawned.append(proc)
        if register_in is not None:
            register_in.append(proc)
        if log_handle is not None:
            log_handle.release()
        return proc, f"http://127.0.0.1:{port}"

    wait_calls = {"n": 0}

    def _fake_wait(base_url, proc, timeout_s):
        wait_calls["n"] += 1
        # First call (initial spawn) succeeds; second call (the /model
        # candidate) fails.
        if wait_calls["n"] >= 2:
            raise RuntimeError("simulated load failure")

    monkeypatch.setattr(cli, "_spawn_chat_server", _fake_spawn)
    monkeypatch.setattr(cli, "_ensure_model_downloaded", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_wait_for_chat_server", _fake_wait)
    monkeypatch.setattr(
        "rapid_mlx.model_aliases.resolve_model",
        lambda alias, **kwargs: (
            alias if "/" in alias else f"mlx-community/{alias}-resolved"
        ),
    )

    canned = [_delta("ack")]
    with _fake_server(canned) as (fake_port, payloads):
        port = fake_port
        inputs = iter(["first turn", "/model bogus", "second turn", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        ns = _ns_for_chat(fake_port, model="qwen3.5-4b-4bit")
        ns.base_url = None
        ns.port = None
        cli.chat_command(ns)

    out = capsys.readouterr().out
    assert "Failed to start new server" in out, (
        "expected explicit rollback message on candidate failure"
    )
    assert "previous server still running" in out
    # Two user turns: history must NOT be cleared by a failed switch.
    assert len(payloads) == 2, (
        f"expected both turns to land on the original server "
        f"(history preserved); saw {len(payloads)}"
    )
    # Both turns sent the SAME conversation list; the second turn carries
    # the first as history.
    assert any(m["content"] == "first turn" for m in payloads[1]["messages"]), (
        "second-turn payload lost the first turn after the failed /model swap"
    )


def test_chat_switch_download_abort_reports_reason_above(monkeypatch, capsys):
    """When ``/model``'s pre-download aborts via ``sys.exit(1)`` (offline +
    uncached refusal, disk gate, or resolve timeout), the summary must say
    "(reason above)" — NOT re-attribute it as "(disk gate)" — and keep the
    previous server running untouched (#2357)."""
    spawned: list[object] = []

    class _FakeProc:
        def __init__(self, name):
            self.name = name
            self._rapid_mlx_log = None
            self._rapid_mlx_log_path = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    def _fake_spawn(
        model, log_path, served_name=None, *, register_in=None, log_handle=None
    ):
        proc = _FakeProc(model)
        spawned.append(proc)
        if register_in is not None:
            register_in.append(proc)
        if log_handle is not None:
            log_handle.release()
        return proc, f"http://127.0.0.1:{port}"

    download_calls = {"n": 0}

    def _ensure_aborts_on_switch(*_a, **_kw):
        # Initial spawn's pre-download succeeds; the /model switch's
        # pre-download aborts with the offline/disk SystemExit.
        download_calls["n"] += 1
        if download_calls["n"] >= 2:
            raise SystemExit(1)

    monkeypatch.setattr(cli, "_spawn_chat_server", _fake_spawn)
    monkeypatch.setattr(cli, "_ensure_model_downloaded", _ensure_aborts_on_switch)
    monkeypatch.setattr(cli, "_wait_for_chat_server", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        "rapid_mlx.model_aliases.resolve_model",
        lambda alias, **kwargs: (
            alias if "/" in alias else f"mlx-community/{alias}-resolved"
        ),
    )

    canned = [_delta("ack")]
    with _fake_server(canned) as (fake_port, payloads):
        port = fake_port
        inputs = iter(["first turn", "/model bogus", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        ns = _ns_for_chat(fake_port, model="qwen3.5-4b-4bit")
        ns.base_url = None
        ns.port = None
        cli.chat_command(ns)

    out = capsys.readouterr().out
    assert "Model switch aborted" in out
    assert "reason above" in out, "must not mis-attribute the abort to the disk gate"
    assert "disk gate" not in out
    assert "previous server still running" in out


def test_chat_switch_confirm_cancel_keeps_old_server(
    monkeypatch, capsys, hub_online_env
):
    """When the /model switch's confirm prompt is declined (``confirm_or_abort``
    raises SystemExit, i.e. the user said no), chat_command prints "Model
    switch cancelled" and keeps the previous server untouched."""
    spawned: list[object] = []

    class _FakeProc:
        def __init__(self, name):
            self.name = name
            self._rapid_mlx_log = None
            self._rapid_mlx_log_path = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    def _fake_spawn(
        model, log_path, served_name=None, *, register_in=None, log_handle=None
    ):
        proc = _FakeProc(model)
        spawned.append(proc)
        if register_in is not None:
            register_in.append(proc)
        if log_handle is not None:
            log_handle.release()
        return proc, f"http://127.0.0.1:{port}"

    from rapid_mlx import _download_gate as gate

    monkeypatch.setattr(cli, "_spawn_chat_server", _fake_spawn)
    monkeypatch.setattr(cli, "_ensure_model_downloaded", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_wait_for_chat_server", lambda *_a, **_kw: True)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(gate, "is_repo_cached", lambda _repo: False)
    # The switch's uncached-model confirm is declined -> SystemExit.
    monkeypatch.setattr(
        gate,
        "confirm_or_abort",
        lambda *_a, **_kw: (_ for _ in ()).throw(SystemExit(0)),
    )
    monkeypatch.setattr(
        "rapid_mlx.model_aliases.resolve_model",
        lambda alias, **kwargs: (
            alias if "/" in alias else f"mlx-community/{alias}-resolved"
        ),
    )

    canned = [_delta("ack")]
    with _fake_server(canned) as (fake_port, payloads):
        port = fake_port
        inputs = iter(["first turn", "/model bogus", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        ns = _ns_for_chat(fake_port, model="qwen3.5-4b-4bit")
        ns.base_url = None
        ns.port = None
        cli.chat_command(ns)

    out = capsys.readouterr().out
    assert "Model switch cancelled" in out
    assert "previous server still running" in out
    # Only the initial server ever spawned; the cancelled switch spawned nothing.
    assert len(spawned) == 1


def test_chat_switch_refuses_offline_uncached_before_confirm(monkeypatch, capsys):
    """An interactive offline /model to an uncached repo must refuse with the
    one-shot action message BEFORE the confirm/size-estimate gate prints an
    'About to download' notice (codex #2357-P2)."""
    spawned: list[object] = []

    class _FakeProc:
        def __init__(self, name):
            self.name = name
            self._rapid_mlx_log = None
            self._rapid_mlx_log_path = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    def _fake_spawn(
        model, log_path, served_name=None, *, register_in=None, log_handle=None
    ):
        proc = _FakeProc(model)
        spawned.append(proc)
        if register_in is not None:
            register_in.append(proc)
        if log_handle is not None:
            log_handle.release()
        return proc, f"http://127.0.0.1:{port}"

    from rapid_mlx import _download_gate as gate

    monkeypatch.setattr(cli, "_spawn_chat_server", _fake_spawn)
    monkeypatch.setattr(cli, "_ensure_model_downloaded", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_wait_for_chat_server", lambda *_a, **_kw: True)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(gate, "is_repo_cached", lambda _repo: False)
    monkeypatch.setattr(cli, "_cache_entry_is_runnable", lambda _repo: False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("RAPID_MLX_AUTO_PULL", raising=False)
    confirm_calls = []

    def _confirm_never(*_a, **_k):
        confirm_calls.append(_a)
        raise AssertionError("confirm must not run for offline+uncached")

    monkeypatch.setattr(gate, "confirm_or_abort", _confirm_never)
    monkeypatch.setattr(
        "rapid_mlx.model_aliases.resolve_model",
        lambda alias, **kwargs: (
            alias if "/" in alias else f"mlx-community/{alias}-resolved"
        ),
    )

    canned = [_delta("ack")]
    with _fake_server(canned) as (fake_port, payloads):
        port = fake_port
        inputs = iter(["first turn", "/model bogus", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        ns = _ns_for_chat(fake_port, model="qwen3.5-4b-4bit")
        ns.base_url = None
        ns.port = None
        cli.chat_command(ns)

    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert "not cached and the network is unavailable" in out
    assert confirm_calls == []  # refused before the confirm gate
    # Only the initial server spawned; the offline /model spawned nothing.
    assert len(spawned) == 1


def test_chat_command_slash_command_dispatch_uses_exact_match(
    monkeypatch, tmp_path, capsys
):
    """``/savefoo bar`` (typo) must NOT match ``/save``. ``startswith``
    matched the prefix and silently wrote a file from a typo. Exact-token
    parsing now treats the unknown command like any other slash typo and
    surfaces the help."""
    canned = [_delta("ack")]
    target = tmp_path / "should_not_appear.md"
    with _fake_server(canned) as (port, payloads):
        # Three inputs: a typo of /save, a typo of /model, then exit. None
        # of the typos must trigger the corresponding command.
        inputs = iter(
            [
                f"/savefoo {target}",
                "/modelfoo qwen3.5-4b-4bit",
                "exit",
            ]
        )
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    out = capsys.readouterr().out
    assert not target.exists(), "/savefoo must NOT trigger /save"
    assert "Unknown command: /savefoo" in out
    assert "Unknown command: /modelfoo" in out
    # Neither typo should have reached the server as a chat turn either —
    # they're slash-prefixed, so the /-handler swallows them with a hint.
    assert payloads == [], (
        f"slash typos must be swallowed by the dispatcher, "
        f"not forwarded to the server. payloads={payloads}"
    )


def test_chat_command_slash_command_accepts_tab_separator(
    monkeypatch, tmp_path, capsys
):
    """``/save\\tpath.md`` (tab as separator) must work like
    ``/save path.md``. Splitting on a literal space character would treat
    the whole tab-separated form as an unknown command — split() with no
    separator handles all whitespace."""
    canned = [_delta("ok")]
    target = tmp_path / "tabbed.md"
    with _fake_server(canned) as (port, _payloads):
        inputs = iter(["hi", f"/save\t{target}", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    assert target.exists(), (
        f"/save with tab separator should write the file, "
        f"got: {capsys.readouterr().out!r}"
    )
    assert "## User" in target.read_text(encoding="utf-8")


def test_stream_chat_response_repetition_truncates_at_cutoff_in_one_chunk(
    monkeypatch,
):
    """If a single SSE delta coalesces many repeated tokens (servers do
    batch under load), the abort message must land before the user sees
    the full 50-token wall — emit the prefix up to the cutoff, abort,
    then explain. Round-3 codex finding: previously the entire chunk
    was emitted before the rolling counter detected the run."""
    # 60 copies of the same single token in ONE delta — well past the
    # REPEAT_LIMIT=25 threshold.
    big_chunk = (" Barley" * 60).strip() + " "
    canned = [_delta(big_chunk)]
    with (
        _fake_server(canned) as (port, _payloads),
        patch.object(sys, "stdout", io.StringIO()) as buf,
    ):
        full = cli._stream_chat_response(
            f"http://127.0.0.1:{port}",
            {"model": "x", "messages": [], "stream": True},
            timeout_s=10,
        )
    rendered = buf.getvalue()
    # Only the prefix up to the cutoff should land; not all 60 copies.
    barley_count = full.count("Barley")
    assert barley_count < 60, (
        f"emitted full degenerate chunk before abort detected ({barley_count}/60)"
    )
    # And the abort hint did print.
    assert "repeating" in rendered or "repetition" in rendered, (
        "expected the repetition-abort hint to be visible"
    )


# ----------------------------------------------------------------------
# B1 — --think raises max_tokens default + length-cut warning
# ----------------------------------------------------------------------


def test_chat_think_bumps_max_tokens_default_to_4096():
    """``--think`` with no explicit ``--max-tokens`` raises the default
    from 2048 to 4096 so reasoning + final answer fit a small-model
    budget. Round-1 finding: ``chat qwen3.5-4b-4bit --think`` consumed the
    full 2048 budget with reasoning alone and emitted an empty answer
    with ``finish_reason='length'``."""
    captured: list = []
    with (
        patch.object(sys, "argv", ["rapid-mlx", "chat", "qwen3.5-4b-4bit", "--think"]),
        patch.object(cli, "chat_command", side_effect=captured.append),
    ):
        cli.main()
    assert len(captured) == 1
    # argparse layer: default sentinel is None; chat_command resolves.
    # We test the resolved value by invoking chat_command's logic up to
    # the resolution point via _ns_for_chat-style namespace.
    assert captured[0].max_tokens is None, (
        "argparse must leave --max-tokens unresolved so chat_command can "
        "distinguish user-supplied 2048 from the unset sentinel"
    )
    assert captured[0].think is True


def test_chat_think_default_resolution_runtime(monkeypatch, capsys):
    """End-to-end: with ``--think`` and an unset ``--max-tokens``,
    chat_command resolves to 4096 AND prints a one-line note."""
    canned = [_delta("ok")]
    with _fake_server(canned) as (port, payloads):
        inputs = iter(["q", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        ns = _ns_for_chat(port, think=True, max_tokens=None)
        cli.chat_command(ns)
    # Resolved value lands in the payload.
    assert payloads[0]["max_tokens"] == 4096
    out = capsys.readouterr().out
    assert "raised --max-tokens to 4096" in out, (
        f"expected the --think bump notice in output; got: {out!r}"
    )


def test_chat_explicit_max_tokens_with_think_is_not_overridden(monkeypatch, capsys):
    """User-supplied ``--max-tokens=512`` with ``--think`` is honored —
    no silent bump, no banner. (Distinguishes "user passed 2048" from
    "default sentinel".)"""
    canned = [_delta("ok")]
    with _fake_server(canned) as (port, payloads):
        inputs = iter(["q", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        ns = _ns_for_chat(port, think=True, max_tokens=512)
        cli.chat_command(ns)
    assert payloads[0]["max_tokens"] == 512
    assert "raised --max-tokens" not in capsys.readouterr().out


def test_chat_warns_on_length_cut_empty_content(monkeypatch, capsys):
    """When the server emits ``finish_reason='length'`` AND no visible
    content streamed (reasoning consumed the budget), the REPL must
    warn so the user knows to bump --max-tokens."""
    # Reasoning-only stream, length cut on the last chunk.
    canned = [
        {"choices": [{"delta": {"reasoning_content": "thinking ..."}}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
        {"choices": [], "usage": {"completion_tokens": 42}},
    ]
    with _fake_server(canned) as (port, _payloads):
        inputs = iter(["q", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    out = capsys.readouterr().out
    assert "reasoning consumed" in out, f"expected length+empty warning; got: {out!r}"


def test_chat_no_length_warning_when_content_present(monkeypatch, capsys):
    """Length cut WITH visible content (model finished mid-sentence) is
    a legitimate state and must NOT trigger the empty-answer warning."""
    canned = [
        _delta("here is half an answer"),
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
        {"choices": [], "usage": {"completion_tokens": 8}},
    ]
    with _fake_server(canned) as (port, _payloads):
        inputs = iter(["q", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    out = capsys.readouterr().out
    assert "reasoning consumed" not in out, (
        "length cut WITH content must not trigger the empty-answer warning"
    )


def test_stream_chat_response_captures_finish_reason_into_metrics():
    """``_stream_chat_response`` must record ``finish_reason`` in the
    metrics dict so the REPL can decide whether to warn on length-cut."""
    canned = [
        _delta("hi"),
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
    ]
    metrics: dict = {}
    with (
        _fake_server(canned) as (port, _payloads),
        patch.object(sys, "stdout", io.StringIO()),
    ):
        cli._stream_chat_response(
            f"http://127.0.0.1:{port}",
            {"model": "x", "messages": [], "stream": True},
            timeout_s=10,
            metrics=metrics,
        )
    assert metrics.get("finish_reason") == "length"


# ----------------------------------------------------------------------
# B5 — port validator + pre-flight probe
# ----------------------------------------------------------------------


def test_chat_port_out_of_range_rejected_by_argparse(capsys):
    """``--port 99999`` must exit via argparse with a clear message,
    not drop into the REPL."""
    with (
        patch.object(sys, "argv", ["rapid-mlx", "chat", "--port", "99999"]),
        pytest.raises(SystemExit) as exc,
    ):
        cli.main()
    # argparse exits 2 on a type error.
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "port must be between 1 and 65535" in err


def test_chat_port_zero_rejected_by_argparse(capsys):
    """Port 0 (would mean "let kernel pick") is not a valid connect target."""
    with (
        patch.object(sys, "argv", ["rapid-mlx", "chat", "--port", "0"]),
        pytest.raises(SystemExit) as exc,
    ):
        cli.main()
    assert exc.value.code == 2
    assert "port must be between 1 and 65535" in capsys.readouterr().err


def test_chat_port_nonnumeric_rejected_by_argparse(capsys):
    """Non-numeric ``--port`` value is rejected with a friendly error."""
    with (
        patch.object(sys, "argv", ["rapid-mlx", "chat", "--port", "abc"]),
        pytest.raises(SystemExit) as exc,
    ):
        cli.main()
    assert exc.value.code == 2
    assert "port must be an integer" in capsys.readouterr().err


def test_chat_port_unbound_exits_with_friendly_error(capsys, monkeypatch):
    """Valid-range port with nothing listening must surface a one-line
    'no server reachable' error and exit, not drop into the REPL."""
    import socket as _socket

    s = _socket.socket()
    s.bind(("127.0.0.1", 0))
    dead_port = s.getsockname()[1]
    s.close()

    # Make sure we never reach input().
    monkeypatch.setattr("builtins.input", lambda _p="": "exit")

    ns = type("Args", (), {})()
    ns.base_url = None
    ns.port = dead_port
    ns.system = None
    ns.think = False
    ns.max_tokens = 50
    ns.temperature = 0.0
    ns.ready_timeout = 1
    ns.response_timeout = 1
    ns.model = "qwen3.5-4b-4bit"
    with pytest.raises(SystemExit) as exc:
        cli.chat_command(ns)
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "no rapid-mlx server reachable" in out
    assert f"127.0.0.1:{dead_port}" in out


def test_chat_port_bound_builds_loopback_base_url(monkeypatch):
    with _fake_server([]) as (port, _payloads):
        monkeypatch.setattr("builtins.input", lambda _prompt="": "exit")
        ns = _ns_for_chat(port)
        ns.base_url = None
        ns.port = port
        cli.chat_command(ns)


# ----------------------------------------------------------------------
# D1 — `run` alias for chat
# ----------------------------------------------------------------------


def test_run_is_alias_for_chat(monkeypatch):
    """``rapid-mlx run <model>`` must route to ``chat_command`` with the
    same args as ``rapid-mlx chat <model>``."""
    captured: list = []
    with (
        patch.object(sys, "argv", ["rapid-mlx", "run", "qwen3.5-4b-4bit"]),
        patch.object(cli, "chat_command", side_effect=captured.append),
    ):
        cli.main()
    assert len(captured) == 1
    ns = captured[0]
    # All chat-only flags should be present with their defaults.
    assert hasattr(ns, "think")
    assert hasattr(ns, "max_tokens")
    assert hasattr(ns, "port")
    assert hasattr(ns, "base_url")
    assert hasattr(ns, "system")


def test_run_alias_accepts_chat_flags():
    """Flags accepted by ``chat`` must be accepted by the ``run`` alias too."""
    captured: list = []
    with (
        patch.object(
            sys,
            "argv",
            ["rapid-mlx", "run", "qwen3.5-4b-4bit", "--think", "--max-tokens", "1024"],
        ),
        patch.object(cli, "chat_command", side_effect=captured.append),
    ):
        cli.main()
    assert len(captured) == 1
    assert captured[0].think is True
    assert captured[0].max_tokens == 1024


# ----------------------------------------------------------------------
# D3 — /bye and /? slash aliases
# ----------------------------------------------------------------------


def test_chat_command_bye_exits_like_exit(monkeypatch, capsys):
    """``/bye`` must terminate the REPL like ``/exit``.

    DeepSeek round-3 NIT #2: the original assertion only checked
    ``len(payloads) == 1`` and relied on a comment to explain that the
    third input was deliberately never consumed. A future REPL change
    that consumes an extra prompt could pass that count assertion
    while ``/bye`` is broken. Track consumption explicitly via a
    sentinel that raises if reached.
    """
    sentinel = "this would crash if /bye didnt exit"
    consumed: list = []

    def _input(_prompt="") -> str:
        for value in ("hello", "/bye", sentinel):
            if value in consumed:
                continue
            consumed.append(value)
            return value
        raise AssertionError("inputs exhausted — REPL kept asking past /bye")

    canned = [_delta("hi")]
    with _fake_server(canned) as (port, payloads):
        monkeypatch.setattr("builtins.input", _input)
        cli.chat_command(_ns_for_chat(port))

    # /bye terminates the REPL → the sentinel is never asked for.
    assert sentinel not in consumed, (
        f"/bye must stop the input loop before the sentinel; consumed={consumed}"
    )
    assert consumed == ["hello", "/bye"]
    # And the first turn (and only the first) hit the server.
    assert len(payloads) == 1


def test_chat_command_question_mark_lists_help(monkeypatch, capsys):
    """``/?`` must print the help text (alias for ``/help``)."""
    canned = [_delta("ok")]
    with _fake_server(canned) as (port, payloads):
        inputs = iter(["/?", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    out = capsys.readouterr().out
    # Same content as /help — pin a couple of canonical strings.
    assert "/help" in out
    assert "/exit" in out
    assert "/bye" in out
    assert payloads == [], "/? must not POST"


def test_chat_help_text_lists_bye_and_question_mark(monkeypatch, capsys):
    """The ``/help`` body must advertise both alias sets so a user
    skimming for "how do I quit" sees ``/bye`` and the equivalent
    ``/?`` lookup."""
    canned = [_delta("ok")]
    with _fake_server(canned) as (port, _payloads):
        inputs = iter(["/help", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        cli.chat_command(_ns_for_chat(port))
    out = capsys.readouterr().out
    assert "/bye" in out
    assert "/?" in out


# ----------------------------------------------------------------------
# D4 — cross-alias --no-thinking (chat) and --no-think (serve)
# ----------------------------------------------------------------------


def test_chat_accepts_no_thinking_as_alias_for_no_think():
    """``chat --no-thinking`` (serve-style spelling) must land on the
    same ``think=False`` destination as ``chat --no-think``."""
    captured: list = []
    with (
        patch.object(sys, "argv", ["rapid-mlx", "chat", "--no-thinking"]),
        patch.object(cli, "chat_command", side_effect=captured.append),
    ):
        cli.main()
    assert len(captured) == 1
    assert captured[0].think is False


def test_serve_accepts_no_think_as_alias_for_no_thinking():
    """``serve --no-think`` (chat-style spelling) must land on the same
    ``no_thinking=True`` destination as ``serve --no-thinking``."""
    captured: list = []
    with (
        patch.object(
            sys, "argv", ["rapid-mlx", "serve", "qwen3.5-4b-4bit", "--no-think"]
        ),
        patch.object(cli, "serve_command", side_effect=captured.append),
    ):
        cli.main()
    assert len(captured) == 1
    assert captured[0].no_thinking is True


def test_chat_no_thinking_hidden_from_help(capsys):
    """The cross-alias is back-compat-only; it must NOT appear in
    ``chat --help`` (otherwise we double-document the same flag).

    In-process help capture (DeepSeek round-3 NIT #3) — earlier version
    forked ``python -m rapid_mlx.cli`` which is the only test in the
    file that forks a subprocess, adds ~1s overhead, depends on
    PYTHONPATH/install state, and breaks in restricted CI runners.
    """
    with (
        patch.object(sys, "argv", ["rapid-mlx", "chat", "--help"]),
        pytest.raises(SystemExit) as excinfo,
    ):
        cli.main()
    # argparse exits 0 on --help.
    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    help_text = captured.out + captured.err
    assert "--no-thinking" not in help_text, (
        "hidden cross-alias must not appear in chat --help"
    )
    # Sanity check that we actually captured the chat help (not stdlib's).
    assert "--think" in help_text or "--no-think" in help_text


# ----------------------------------------------------------------------
# B3 — log file unlink policy
# ----------------------------------------------------------------------


def test_teardown_unlinks_only_empty_log_files(tmp_path, monkeypatch):
    """``_teardown_proc`` (closed-over inside ``chat_command``) must
    unlink a zero-byte log (no useful info) but PRESERVE a non-empty
    log (post-mortem breadcrumbs).

    Drive teardown via ``/model`` swap: the chat REPL spawns the
    initial server, then ``/model <other>`` replaces it — which calls
    ``_teardown_proc(old_proc)`` synchronously. That fires the unlink
    policy without needing process-level atexit to fire.
    """
    empty_log = tmp_path / "empty.log"
    full_log = tmp_path / "full.log"
    empty_log.write_text("")
    full_log.write_text("some real error trace\n")

    class _FakeProc:
        def __init__(self, log_path):
            self._rapid_mlx_log = open(log_path, "a")
            self._rapid_mlx_log_path = str(log_path)

        def poll(self):
            return 0  # already "exited"

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(cli, "_ensure_model_downloaded", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_wait_for_chat_server", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        "rapid_mlx.model_aliases.resolve_model",
        lambda alias, **kwargs: (
            alias if "/" in alias else f"mlx-community/{alias}-resolved"
        ),
    )

    # --- Case 1: empty log → unlinked on swap ---
    call_n = {"n": 0}

    def _spawn_empty(
        model, log_path, served_name=None, *, register_in=None, log_handle=None
    ):
        # First spawn: backed by empty_log (the one that should be
        # unlinked when swapped out). Second spawn: a noop replacement.
        call_n["n"] += 1
        if call_n["n"] == 1:
            p = _FakeProc(empty_log)
        else:
            tmp = tmp_path / f"new-{call_n['n']}.log"
            tmp.write_text("")
            p = _FakeProc(tmp)
        if register_in is not None:
            register_in.append(p)
        if log_handle is not None:
            log_handle.release()
        return p, f"http://127.0.0.1:{port_e}"

    monkeypatch.setattr(cli, "_spawn_chat_server", _spawn_empty)

    canned = [_delta("ok")]
    with _fake_server(canned) as (fake_port, _payloads):
        port_e = fake_port
        inputs = iter(["/model other-alias", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
        ns = _ns_for_chat(fake_port)
        ns.base_url = None
        ns.port = None
        cli.chat_command(ns)

    assert not empty_log.exists(), (
        "empty log should be unlinked when swapped out (no debugging value)"
    )

    # --- Case 2: full log → preserved on swap ---
    call_n2 = {"n": 0}

    def _spawn_full(
        model, log_path, served_name=None, *, register_in=None, log_handle=None
    ):
        call_n2["n"] += 1
        if call_n2["n"] == 1:
            p = _FakeProc(full_log)
        else:
            tmp = tmp_path / f"new2-{call_n2['n']}.log"
            tmp.write_text("")
            p = _FakeProc(tmp)
        if register_in is not None:
            register_in.append(p)
        if log_handle is not None:
            log_handle.release()
        return p, f"http://127.0.0.1:{port_f}"

    monkeypatch.setattr(cli, "_spawn_chat_server", _spawn_full)

    canned2 = [_delta("ok")]
    with _fake_server(canned2) as (fake_port2, _payloads):
        port_f = fake_port2
        inputs2 = iter(["/model other-alias", "exit"])
        monkeypatch.setattr("builtins.input", lambda _p="": next(inputs2))
        ns = _ns_for_chat(fake_port2)
        ns.base_url = None
        ns.port = None
        cli.chat_command(ns)

    assert full_log.exists(), "full log was unexpectedly removed"
    assert full_log.read_text() == "some real error trace\n"


# ---------------------------------------------------------------------------
# Codex round-1 regression coverage.
# ---------------------------------------------------------------------------


def test_main_skips_download_gate_when_chat_spawn_env_set(monkeypatch):
    """When the chat REPL spawns its own ``serve`` subprocess, the child
    sees ``RAPID_MLX_CHAT_SPAWN=1`` and must NOT re-run the B2 gate. A
    re-run would either (a) re-prompt on a TTY or (b) call the HF API
    needlessly in the child."""
    monkeypatch.setenv("RAPID_MLX_CHAT_SPAWN", "1")
    monkeypatch.delenv("RAPID_MLX_AUTO_PULL", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    calls: list[str] = []

    def _fake_gate(*_a, **_kw):  # pragma: no cover - assertion proves it isn't called
        calls.append("gate")
        return False

    monkeypatch.setattr("rapid_mlx._download_gate.is_repo_cached", _fake_gate)
    monkeypatch.setattr(
        "rapid_mlx._download_gate.estimate_repo_size_bytes", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(
        "rapid_mlx._download_gate.confirm_or_abort",
        lambda *_a, **_kw: calls.append("confirm") or True,
    )

    # Stub out serve_command so main() exits cleanly without booting an engine.
    monkeypatch.setattr(cli, "serve_command", lambda *_a, **_kw: None)

    monkeypatch.setattr(
        sys,
        "argv",
        ["rapid-mlx", "serve", "mlx-community/some-uncached-fake-7b"],
    )
    cli.main()
    assert calls == [], (
        f"Spawn-child env should bypass the download gate entirely; got calls={calls}"
    )


def test_main_does_not_treat_non_one_chat_spawn_value_as_child(monkeypatch):
    monkeypatch.setenv("RAPID_MLX_CHAT_SPAWN", "0")
    monkeypatch.delenv("RAPID_MLX_AUTO_PULL", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    calls = []
    monkeypatch.setattr(
        "rapid_mlx._download_gate.is_repo_cached",
        lambda *_args, **_kwargs: calls.append("cached") or True,
    )
    monkeypatch.setattr(cli, "serve_command", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["rapid-mlx", "serve", "mlx-community/some-uncached-fake-7b"],
    )

    cli.main()

    assert calls == ["cached"]


def test_main_reports_external_cache_probe_timeout_without_traceback(
    monkeypatch, capsys
):
    """Interactive BYOM startup fails fast with the macOS permission remedy."""
    from rapid_mlx import _download_gate as gate

    monkeypatch.delenv("RAPID_MLX_CHAT_SPAWN", raising=False)
    monkeypatch.delenv("RAPID_MLX_AUTO_PULL", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(
        "rapid_mlx.byom.preflight.run_cli_preflight", lambda *_args, **_kwargs: None
    )

    def blocked(_model):
        raise gate.CacheProbeTimeoutError("/Volumes/Models/hf/refs/main", 2)

    monkeypatch.setattr("rapid_mlx._download_gate.require_repo_cache_probe", blocked)
    monkeypatch.setattr(cli, "serve_command", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["rapid-mlx", "serve", "community/model"],
    )

    with pytest.raises(SystemExit) as raised:
        cli.main()

    assert raised.value.code == 2
    stderr = capsys.readouterr().err
    assert "cannot read the Hugging Face cache" in stderr
    assert "Privacy & Security → Files & Folders" in stderr


def test_main_reports_external_cache_permission_failure_without_traceback(
    monkeypatch, capsys
):
    from rapid_mlx import _download_gate as gate

    monkeypatch.delenv("RAPID_MLX_CHAT_SPAWN", raising=False)
    monkeypatch.delenv("RAPID_MLX_AUTO_PULL", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(
        "rapid_mlx.byom.preflight.run_cli_preflight", lambda *_args, **_kwargs: None
    )

    def denied(_model):
        raise gate.CacheProbePermissionError("/Volumes/Models/hf/refs/main")

    monkeypatch.setattr("rapid_mlx._download_gate.require_repo_cache_probe", denied)
    monkeypatch.setattr(cli, "serve_command", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(sys, "argv", ["rapid-mlx", "serve", "community/model"])

    with pytest.raises(SystemExit) as raised:
        cli.main()

    assert raised.value.code == 2
    stderr = capsys.readouterr().err
    assert "cannot read the Hugging Face cache" in stderr
    assert "Privacy & Security → Files & Folders" in stderr
    assert "Traceback" not in stderr


def test_main_skips_size_estimate_in_non_tty_context(monkeypatch):
    """The B2 gate must short-circuit on TTY/env checks BEFORE calling
    ``estimate_repo_size_bytes`` — otherwise every CI run with
    ``RAPID_MLX_AUTO_PULL=1`` pays a 5-second HF metadata round-trip."""
    monkeypatch.delenv("RAPID_MLX_CHAT_SPAWN", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    calls: list[str] = []

    monkeypatch.setattr(
        "rapid_mlx._download_gate.estimate_repo_size_bytes",
        lambda *_a, **_kw: calls.append("estimate") or None,
    )
    monkeypatch.setattr(
        "rapid_mlx._download_gate.is_repo_cached",
        lambda *_a, **_kw: calls.append("cached") or False,
    )
    monkeypatch.setattr(
        "rapid_mlx._download_gate.confirm_or_abort",
        lambda *_a, **_kw: calls.append("confirm") or True,
    )
    monkeypatch.setattr(cli, "serve_command", lambda *_a, **_kw: None)

    monkeypatch.setattr(
        sys,
        "argv",
        ["rapid-mlx", "serve", "mlx-community/some-uncached-fake-7b"],
    )
    cli.main()

    assert calls == [], (
        f"Non-TTY context should never hit the HF metadata API or cache probe; "
        f"got calls={calls}"
    )


def test_main_skips_size_estimate_when_auto_pull_env_set(monkeypatch):
    """``RAPID_MLX_AUTO_PULL=1`` must short-circuit on the env check
    BEFORE ``estimate_repo_size_bytes`` — the env is the documented
    CI/unattended escape hatch and should not pay any network cost."""
    monkeypatch.delenv("RAPID_MLX_CHAT_SPAWN", raising=False)
    monkeypatch.setenv("RAPID_MLX_AUTO_PULL", "1")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    calls: list[str] = []
    monkeypatch.setattr(
        "rapid_mlx._download_gate.estimate_repo_size_bytes",
        lambda *_a, **_kw: calls.append("estimate") or None,
    )
    monkeypatch.setattr(
        "rapid_mlx._download_gate.is_repo_cached",
        lambda *_a, **_kw: calls.append("cached") or False,
    )
    monkeypatch.setattr(cli, "serve_command", lambda *_a, **_kw: None)

    monkeypatch.setattr(
        sys,
        "argv",
        ["rapid-mlx", "serve", "mlx-community/some-uncached-fake-7b"],
    )
    cli.main()

    assert calls == [], (
        f"AUTO_PULL=1 should skip the cache probe and size estimate; got calls={calls}"
    )


@pytest.mark.parametrize("force", [False, True])
def test_spawn_chat_server_sets_chat_spawn_env(monkeypatch, tmp_path, force):
    """``_spawn_chat_server`` must pass ``RAPID_MLX_CHAT_SPAWN=1`` to the
    child so the child main() bypasses the download gate."""
    captured: dict = {}
    monkeypatch.setenv("RAPID_MLX_AUTO_SELECTED", "1")

    class _FakePopen:
        def __init__(
            self,
            cmd,
            *,
            stdout=None,
            stderr=None,
            start_new_session=False,
            env=None,
            preexec_fn=None,
        ):
            captured["env"] = env
            captured["cmd"] = cmd
            captured["preexec_fn"] = preexec_fn

        def poll(self):
            return None

    # Mock socket too so the test doesn't depend on the runner being
    # allowed to bind to 127.0.0.1 (codex sandbox / restricted CI both
    # block this). The port number is captured via captured["cmd"] so
    # the assertion below is what we actually care about.
    class _FakeSocket:
        def __init__(self, *_, **__):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def bind(self, _addr):
            pass

        def getsockname(self):
            return ("127.0.0.1", 54321)

    monkeypatch.setattr("socket.socket", _FakeSocket)
    monkeypatch.setattr("subprocess.Popen", _FakePopen)

    log_path = tmp_path / "fake.log"
    proc, base_url = cli._spawn_chat_server(
        "qwen3.5-4b-4bit", str(log_path), force_disk_check=force
    )
    assert ("--force-disk-check" in captured["cmd"]) is force

    assert captured["env"] is not None
    assert captured["env"].get("RAPID_MLX_CHAT_SPAWN") == "1"
    assert "RAPID_MLX_AUTO_SELECTED" not in captured["env"]
    assert "--mcp-config" not in captured["cmd"]


def test_spawn_chat_server_forwards_auto_selection_separately(monkeypatch, tmp_path):
    captured: dict = {}

    class _FakePopen:
        def __init__(self, _cmd, **kwargs):
            captured.update(kwargs)

        def poll(self):
            return None

    class _FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def bind(self, _addr):
            pass

        def getsockname(self):
            return ("127.0.0.1", 54321)

        def close(self):
            pass

    monkeypatch.setattr("socket.socket", lambda: _FakeSocket())
    monkeypatch.setattr("subprocess.Popen", _FakePopen)
    monkeypatch.setattr(cli, "_telemetry_chat_auto_selected", True)

    cli._spawn_chat_server("qwen3.5-4b-4bit", str(tmp_path / "fake.log"))

    assert captured["env"]["RAPID_MLX_CHAT_SPAWN"] == "1"
    assert captured["env"]["RAPID_MLX_AUTO_SELECTED"] == "1"


def test_spawn_chat_server_forwards_disable_prefix_cache(monkeypatch, tmp_path):
    captured: dict = {}

    class _FakePopen:
        def __init__(self, cmd, **kwargs):
            captured["cmd"] = cmd

        def poll(self):
            return None

    class _FakeSocket:
        def __init__(self, *_, **__):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def bind(self, _addr):
            pass

        def getsockname(self):
            return ("127.0.0.1", 54321)

    monkeypatch.setattr("socket.socket", _FakeSocket)
    monkeypatch.setattr("subprocess.Popen", _FakePopen)

    cli._spawn_chat_server(
        "qwen3.5-4b-4bit",
        str(tmp_path / "fake.log"),
        disable_prefix_cache=True,
    )

    assert captured["cmd"].count("--disable-prefix-cache") == 1


@pytest.mark.parametrize("requested,expected", [(65536, "65536"), (None, None)])
def test_spawn_chat_server_forwards_context_length(
    monkeypatch, tmp_path, requested, expected
):
    captured: dict = {}

    class _FakePopen:
        def __init__(self, cmd, **kwargs):
            captured["cmd"] = cmd

        def poll(self):
            return None

    class _FakeSocket:
        def __init__(self, *_, **__):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def bind(self, _addr):
            pass

        def getsockname(self):
            return ("127.0.0.1", 54321)

    monkeypatch.setattr("socket.socket", _FakeSocket)
    monkeypatch.setattr("subprocess.Popen", _FakePopen)
    monkeypatch.setattr("rapid_mlx.model_metadata.read_model_metadata", lambda _: None)
    cli._spawn_chat_server(
        "ling-3.0-tiny-4bit",
        str(tmp_path / "fake.log"),
        context_length=requested,
    )
    if expected is None:
        assert "--context-length" not in captured["cmd"]
    else:
        index = captured["cmd"].index("--context-length")
        assert captured["cmd"][index + 1] == expected


def test_chat_context_length_rejects_attaching_to_existing_server(capsys):
    with pytest.raises(SystemExit) as excinfo:
        cli.chat_command(_ns_for_chat(8000, context_length=65_536))
    assert excinfo.value.code == 2
    assert "set it on the existing rapid-mlx serve" in capsys.readouterr().err


def test_sigterm_handler_masks_second_sigterm(monkeypatch):
    """A second SIGTERM landing mid-cleanup must be silently dropped via
    ``signal.SIG_IGN``, not re-invoke ``_cleanup`` (which would block on
    a second ``proc.wait()`` for an already-terminating child)."""
    import signal as _signal

    handler_holder: dict = {}
    signal_changes: list = []

    real_signal = _signal.signal

    def _spy_signal(signum, handler):
        if signum == _signal.SIGTERM:
            signal_changes.append(handler)
            handler_holder["last"] = handler
        return real_signal(signum, handler)

    cleanup_calls = {"n": 0}

    class _FakeProc:
        _rapid_mlx_log = None
        _rapid_mlx_log_path = None
        terminate_calls = 0

        def poll(self):
            return None

        def terminate(self):
            type(self).terminate_calls += 1
            cleanup_calls["n"] += 1
            # Simulate the supervisor escalating: second SIGTERM arrives
            # while the first one's _cleanup walk is mid-flight. Invoke
            # the installed handler directly (the real signal would do
            # exactly this).
            current = handler_holder["last"]
            if current is _signal.SIG_IGN:
                return  # masked — correct behaviour
            # If still the original handler, calling it would recurse;
            # capture that so the assertion fires.
            raise AssertionError(
                "Second SIGTERM was NOT masked; the handler is still live "
                "and would recurse into _cleanup."
            )

        def wait(self, timeout=None):
            pass

        def kill(self):
            pass

    def _fake_spawn(*_a, **_kw):
        proc = _FakeProc()
        register_in = _kw.get("register_in")
        if register_in is not None:
            register_in.append(proc)
        return proc, f"http://127.0.0.1:{port}"

    monkeypatch.setattr("signal.signal", _spy_signal)
    monkeypatch.setattr(cli, "_spawn_chat_server", _fake_spawn)
    monkeypatch.setattr(cli, "_ensure_model_downloaded", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_wait_for_chat_server", lambda *_a, **_kw: None)

    canned = [_delta("ok")]
    with _fake_server(canned) as (fake_port, _payloads):
        port = fake_port

        def _trigger_after_input(_p=""):
            # On the first prompt, fire the installed SIGTERM handler in
            # the foreground. Use a SystemExit-suppressing wrapper so the
            # test thread is the one to observe the masking.
            handler = handler_holder["last"]
            try:
                handler(_signal.SIGTERM, None)
            except SystemExit:
                pass
            return "exit"

        monkeypatch.setattr("builtins.input", _trigger_after_input)

        ns = _ns_for_chat(fake_port)
        ns.base_url = None
        ns.port = None
        try:
            cli.chat_command(ns)
        except SystemExit:
            pass

    # The second SIGTERM (delivered inside terminate()) hit SIG_IGN; if
    # it had re-invoked the handler we'd have recursed and the
    # AssertionError above would have surfaced.
    assert _FakeProc.terminate_calls >= 1
    assert _signal.SIG_IGN in signal_changes, (
        f"Cleanup must install SIG_IGN to mask re-entry; "
        f"signal_changes={signal_changes}"
    )


def test_main_pops_chat_spawn_env_so_grandchildren_do_not_inherit(monkeypatch):
    """Codex round-2 BLOCKING #2: ``RAPID_MLX_CHAT_SPAWN=1`` must be
    treated as a single-use marker. If the spawned ``serve`` itself
    forks any subprocess (HF auth helper, doctor self-probe, future
    hub plugin), that grandchild would otherwise inherit the bypass
    and skip its own download gate."""
    monkeypatch.setenv("RAPID_MLX_CHAT_SPAWN", "1")
    monkeypatch.setenv("RAPID_MLX_AUTO_SELECTED", "1")
    captured = []
    monkeypatch.setattr(cli, "serve_command", lambda args: captured.append(args))
    monkeypatch.setattr(
        sys,
        "argv",
        ["rapid-mlx", "serve", "mlx-community/some-fake-7b"],
    )
    cli.main()
    assert "RAPID_MLX_CHAT_SPAWN" not in os.environ, (
        "main() must pop the marker so it does not leak to grandchildren; "
        "this is what makes the 'single-use' contract real."
    )
    assert "RAPID_MLX_AUTO_SELECTED" not in os.environ
    assert captured[0]._telemetry_auto_selected is True


@pytest.mark.parametrize("raw", ["true", "0"])
def test_main_rejects_noncanonical_auto_selected_marker(monkeypatch, raw):
    monkeypatch.setenv("RAPID_MLX_AUTO_SELECTED", raw)
    captured = []
    monkeypatch.setattr(cli, "serve_command", lambda args: captured.append(args))
    monkeypatch.setattr(
        sys,
        "argv",
        ["rapid-mlx", "serve", "mlx-community/some-fake-7b"],
    )

    cli.main()

    assert captured[0]._telemetry_auto_selected is False
    assert "RAPID_MLX_AUTO_SELECTED" not in os.environ


def test_sigterm_handler_exits_even_if_cleanup_raises(monkeypatch):
    """Codex round-2 NIT #3: the SIGTERM handler must call sys.exit(143)
    via try/finally so a _teardown_proc raise (rare — only on
    proc.kill() escalation) doesn't strand the process running. A hung
    handler defeats the entire 'reap before exit' contract."""
    import signal as _signal

    handler_holder: dict = {}
    real_signal = _signal.signal

    def _spy_signal(signum, handler):
        if signum == _signal.SIGTERM:
            handler_holder["last"] = handler
        return real_signal(signum, handler)

    class _RaisingProc:
        _rapid_mlx_log = None
        _rapid_mlx_log_path = None

        def poll(self):
            return None

        def terminate(self):
            raise RuntimeError("simulated _teardown_proc failure")

        def wait(self, timeout=None):
            pass

        def kill(self):
            pass

    def _fake_spawn(*_a, **_kw):
        proc = _RaisingProc()
        register_in = _kw.get("register_in")
        if register_in is not None:
            register_in.append(proc)
        return proc, f"http://127.0.0.1:{port}"

    monkeypatch.setattr("signal.signal", _spy_signal)
    monkeypatch.setattr(cli, "_spawn_chat_server", _fake_spawn)
    monkeypatch.setattr(cli, "_ensure_model_downloaded", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_wait_for_chat_server", lambda *_a, **_kw: None)

    canned = [_delta("ok")]
    with _fake_server(canned) as (fake_port, _payloads):
        port = fake_port
        first = {"sent": False}

        def _input(_p=""):
            if not first["sent"]:
                first["sent"] = True
                handler = handler_holder["last"]
                # The cleanup raise propagates inside the handler — but
                # the try/finally must still hand off to sys.exit(143).
                with pytest.raises(SystemExit) as excinfo:
                    handler(_signal.SIGTERM, None)
                assert excinfo.value.code == 143
            return "exit"

        monkeypatch.setattr("builtins.input", _input)
        ns = _ns_for_chat(fake_port)
        ns.base_url = None
        ns.port = None
        try:
            cli.chat_command(ns)
        except SystemExit:
            pass


def test_cleanup_masks_sigint_so_ctrl_c_cannot_orphan_remaining_procs(monkeypatch):
    """Codex round-3 BLOCKING #1: ``_cleanup`` must mask SIGINT (not only
    SIGTERM) for the duration of its teardown loop. Without the mask, a
    Ctrl-C landing during the walk raises KeyboardInterrupt, unwinds the
    loop, the surrounding try/finally exits, and atexit's later call
    sees the early ``done=True`` flag → procs after the interrupted one
    are orphaned."""
    import signal as _signal

    handler_holder: dict = {}
    sigint_changes: list = []

    real_signal = _signal.signal

    def _spy_signal(signum, handler):
        if signum == _signal.SIGINT:
            sigint_changes.append(handler)
        if signum == _signal.SIGTERM and not isinstance(handler, type(_signal.SIG_IGN)):
            # Capture only the user-installed handler; ignore the
            # SIG_IGN re-mask the cleanup path issues internally.
            handler_holder["last"] = handler
        return real_signal(signum, handler)

    teardown_calls = {"n": 0}

    class _DummyProc:
        _rapid_mlx_log = None
        _rapid_mlx_log_path = None

        def poll(self):
            return None

        def terminate(self):
            teardown_calls["n"] += 1

        def wait(self, timeout=None):
            pass

        def kill(self):
            pass

    procs: list = [_DummyProc(), _DummyProc(), _DummyProc()]

    def _fake_spawn(*_a, **_kw):
        register_in = _kw.get("register_in")
        # Register all three so cleanup has to walk a non-trivial list.
        if register_in is not None:
            for p in procs:
                register_in.append(p)
        return procs[0], f"http://127.0.0.1:{port}"

    monkeypatch.setattr("signal.signal", _spy_signal)
    monkeypatch.setattr(cli, "_spawn_chat_server", _fake_spawn)
    monkeypatch.setattr(cli, "_ensure_model_downloaded", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_wait_for_chat_server", lambda *_a, **_kw: None)

    canned = [_delta("ok")]
    with _fake_server(canned) as (fake_port, _payloads):
        port = fake_port
        first = {"sent": False}

        def _input(_p=""):
            if not first["sent"]:
                first["sent"] = True
                # Fire the user-installed SIGTERM handler, which calls
                # _cleanup. Inside _cleanup, SIGINT must be masked.
                handler = handler_holder["last"]
                try:
                    handler(_signal.SIGTERM, None)
                except SystemExit:
                    pass
            return "exit"

        monkeypatch.setattr("builtins.input", _input)
        ns = _ns_for_chat(fake_port)
        ns.base_url = None
        ns.port = None
        try:
            cli.chat_command(ns)
        except SystemExit:
            pass

    # All three procs must have been torn down (the SIGINT mask would
    # have prevented any Ctrl-C-driven unwind from leaving leftovers).
    assert teardown_calls["n"] == 3, (
        f"Cleanup must walk every proc; got {teardown_calls['n']}/3"
    )
    # SIG_IGN must appear in sigint_changes — proof that _cleanup masked
    # SIGINT (rather than only SIGTERM as it did in round-2).
    assert _signal.SIG_IGN in sigint_changes, (
        f"_cleanup must install SIG_IGN on SIGINT; sigint_changes={sigint_changes}"
    )


def test_chat_allow_abbrev_disabled_rejects_ambiguous_no_thi(capsys):
    """``--no-think`` and ``--no-thinking`` share the prefix ``--no-thi``.
    With ``allow_abbrev=False`` argparse must reject the ambiguous form
    instead of silently resolving it to whichever flag was added first."""
    with (
        patch.object(sys, "argv", ["rapid-mlx", "chat", "qwen3.5-4b-4bit", "--no-thi"]),
        pytest.raises(SystemExit),
    ):
        cli.main()
    err = capsys.readouterr().err
    assert "--no-thi" in err or "unrecognized" in err.lower()


def test_serve_allow_abbrev_disabled_rejects_ambiguous_no_thi(capsys):
    """Same as the chat case — ``serve`` also got the hidden cross-alias
    and the same ambiguity must be reported, not silently resolved."""
    with (
        patch.object(
            sys, "argv", ["rapid-mlx", "serve", "qwen3.5-4b-4bit", "--no-thi"]
        ),
        pytest.raises(SystemExit),
    ):
        cli.main()
    err = capsys.readouterr().err
    assert "--no-thi" in err or "unrecognized" in err.lower()


def test_spawn_chat_server_releases_log_handle_under_signal_mask(monkeypatch, tmp_path):
    """Codex rounds 1 + 5 + pr_validate r2 — the
    register/attribute-set/release handoff AND the ``Popen()`` call
    itself must run with SIGTERM/SIGINT BLOCKED (not ignored).

    Codex round-1 BLOCKING #1: a signal landing between
    ``_active_procs.append`` and the caller's ``handle.release()``
    would let ``_teardown_proc``'s keep-non-empty-log policy be undone
    by the context manager's ``finally``.

    Codex round-5 BLOCKING #1: the mask was installed AFTER ``Popen()``
    returned. A signal landing between ``Popen()`` and the mask going
    up would let ``_cleanup()`` walk an empty ``_active_procs`` and
    ``sys.exit``, orphaning the just-spawned child.

    Pr_validate round-2 BLOCKING: the prior fix used
    ``signal.signal(SIG_IGN)``. Signal *disposition* is inherited by
    forked children — so the spawned server inherited ``SIG_IGN`` and
    refused to honour normal shutdown signals. The fix is
    ``pthread_sigmask(SIG_BLOCK, ...)``, which only affects the
    parent's thread mask and is reset to the default at ``exec``.

    This test asserts (under fake socket/Popen + spy on
    ``pthread_sigmask``):

    1. SIGTERM and SIGINT are in the BLOCKED set BEFORE ``Popen()``
       runs.
    2. ``Popen()`` happens while the signals are blocked.
    3. ``register_in.append`` happens while blocked.
    4. ``handle.release()`` happens while blocked.
    5. The original mask is restored after the critical section.
    6. The installed signal HANDLER (disposition) is never changed —
       so children inherit the parent's default, NOT ``SIG_IGN``.
    """
    import signal as _signal

    from rapid_mlx._tempfile_safe import managed_tempfile_path

    # Track every ``pthread_sigmask`` call. Each milestone reads the
    # CURRENT blocked set so we can assert it includes SIGTERM+SIGINT.
    sigmask_calls: list[tuple[int, set, set]] = []
    real_pthread_sigmask = _signal.pthread_sigmask

    def _spy_pthread_sigmask(how, mask):
        # Capture the mask BEFORE applying.
        prev = real_pthread_sigmask(how, mask)
        sigmask_calls.append((how, set(mask), set(prev)))
        return prev

    # Also spy on signal.signal — for this test it MUST NOT change the
    # SIGTERM/SIGINT disposition.
    signal_disposition_changes: list[tuple[int, object]] = []
    real_signal = _signal.signal

    def _spy_signal(signum, handler):
        signal_disposition_changes.append((signum, handler))
        return real_signal(signum, handler)

    milestones: dict[str, set] = {}

    def _current_blocked() -> set:
        # ``SIG_BLOCK`` with an empty set queries the current mask
        # without changing it.
        return set(real_pthread_sigmask(_signal.SIG_BLOCK, set()))

    class _FakeSocket:
        def __init__(self, *_, **__):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def bind(self, _addr):
            pass

        def getsockname(self):
            return ("127.0.0.1", 54322)

    captured_preexec: dict = {}

    class _FakePopen:
        def __init__(
            self,
            cmd,
            *,
            stdout=None,
            stderr=None,
            start_new_session=False,
            env=None,
            preexec_fn=None,
        ):
            milestones["popen"] = _current_blocked()
            captured_preexec["fn"] = preexec_fn

        def poll(self):
            return None

    class _SpyList(list):
        def append(self, item):
            milestones["append"] = _current_blocked()
            super().append(item)

    from rapid_mlx._tempfile_safe import _TempfileHandle

    class _SpyHandle(_TempfileHandle):
        def release(self):
            milestones["release"] = _current_blocked()
            return super().release()

    monkeypatch.setattr("socket.socket", _FakeSocket)
    monkeypatch.setattr("subprocess.Popen", _FakePopen)
    monkeypatch.setattr(_signal, "pthread_sigmask", _spy_pthread_sigmask)
    monkeypatch.setattr(_signal, "signal", _spy_signal)

    register_in: list = _SpyList()
    with managed_tempfile_path(
        prefix="rapid-mlx-chat-test-", suffix=".log", dir=str(tmp_path)
    ) as real_handle:
        handle = _SpyHandle(real_handle.path)
        assert real_handle.released is False
        proc, _base_url = cli._spawn_chat_server(
            "qwen3.5-4b-4bit",
            handle.path,
            register_in=register_in,
            log_handle=handle,
        )
        assert handle.released is True, (
            "handoff race: handle was not released inside the "
            "spawn's signal-blocked critical section"
        )
        assert proc in register_in
        assert getattr(proc, "_rapid_mlx_log_path", None) == handle.path
        # Clean up the real handle too so the surrounding context
        # exits cleanly.
        real_handle.release()
        import os as _os

        try:
            _os.unlink(real_handle.path)
        except OSError:
            pass

    # Each milestone MUST have had both signals in the blocked set.
    for name in ("popen", "append", "release"):
        assert name in milestones, f"milestone {name!r} never ran"
        blocked = milestones[name]
        assert _signal.SIGTERM in blocked, (
            f"{name}: SIGTERM not blocked; blocked={blocked}"
        )
        assert _signal.SIGINT in blocked, (
            f"{name}: SIGINT not blocked; blocked={blocked}"
        )

    # The mask must have been restored — the LAST sigmask call should
    # be a ``SIG_SETMASK`` to the previous mask. The previous mask did
    # NOT include SIGTERM/SIGINT (the test process didn't block them),
    # so SIGTERM/SIGINT are NOT in the post-critical-section blocked
    # set.
    final_blocked = _current_blocked()
    assert _signal.SIGTERM not in final_blocked, (
        f"SIGTERM still blocked after spawn returned; blocked={final_blocked}"
    )
    assert _signal.SIGINT not in final_blocked, (
        f"SIGINT still blocked after spawn returned; blocked={final_blocked}"
    )

    # Pr_validate round-2 BLOCKING: the disposition for SIGTERM/SIGINT
    # MUST NOT have been touched. If we set SIG_IGN, the just-spawned
    # child would inherit it. ``signal.signal`` is allowed to be called
    # for OTHER signums (e.g. by setup hooks elsewhere); we only care
    # that SIGTERM and SIGINT were never installed as SIG_IGN by the
    # spawn helper itself.
    sig_ign_changes = [
        (s, h)
        for s, h in signal_disposition_changes
        if s in (_signal.SIGTERM, _signal.SIGINT) and h is _signal.SIG_IGN
    ]
    assert not sig_ign_changes, (
        "Pr_validate round-2 BLOCKING regression: spawn used "
        "signal.signal(SIG_IGN) for SIGTERM/SIGINT — child server "
        "would inherit the ignored disposition and refuse normal "
        f"shutdown. changes={sig_ign_changes}"
    )

    # Pr_validate round-3 BLOCKING: a preexec_fn MUST be passed to
    # Popen() AND it must, when called, unblock SIGTERM and SIGINT.
    # Without it the child inherits the blocked mask and refuses to
    # honour normal shutdown signals.
    preexec_fn = captured_preexec.get("fn")
    assert preexec_fn is not None, (
        "Pr_validate round-3 BLOCKING regression: spawn did not pass "
        "preexec_fn to Popen() — the child will inherit the blocked "
        "signal mask and ignore SIGTERM/SIGINT."
    )
    # Simulate the child's post-fork pre-exec moment: block SIGTERM
    # ourselves (as the spawn does in the parent), then call the
    # preexec_fn and observe that the signals are unblocked.
    saved_mask = real_pthread_sigmask(
        _signal.SIG_BLOCK, {_signal.SIGTERM, _signal.SIGINT}
    )
    try:
        # ``preexec_fn`` runs in the child after fork. Calling it here
        # simulates what it would do to the child's mask.
        preexec_fn()
        # After preexec_fn, SIGTERM and SIGINT MUST NOT be in the
        # blocked set.
        after = set(real_pthread_sigmask(_signal.SIG_BLOCK, set()))
        assert _signal.SIGTERM not in after, (
            f"preexec_fn did not unblock SIGTERM; mask after={after}"
        )
        assert _signal.SIGINT not in after, (
            f"preexec_fn did not unblock SIGINT; mask after={after}"
        )
    finally:
        # Restore the simulated parent state.
        real_pthread_sigmask(_signal.SIG_SETMASK, saved_mask)


@pytest.mark.parametrize("requested,expected", [(None, 32768), (65536, 65536)])
@pytest.mark.parametrize("env_enabled", [False, True])
def test_harness_reuses_one_command_server_start_and_cleanup(
    monkeypatch, requested, expected, env_enabled
):
    """The opt-in harness begins only after legacy inference setup is ready."""
    from rapid_mlx import chat_client

    calls = []

    class Process:
        _rapid_mlx_log = None
        _rapid_mlx_log_path = None

        def poll(self):
            return None

        def terminate(self):
            calls.append("stop")

        def wait(self, timeout=None):
            return 0

    process = Process()

    def spawn(model, log_path, **kwargs):
        calls.append("spawn")
        kwargs["register_in"].append(process)
        assert kwargs["context_length"] == expected
        return process, "http://127.0.0.1:18800"

    def run(args, endpoint, model):
        calls.append("harness")
        assert endpoint == "http://127.0.0.1:18800"
        assert model == args.model

    monkeypatch.setattr(
        cli,
        "_ensure_model_downloaded",
        lambda model, *, auto_mtp=True: calls.append("model"),
    )
    monkeypatch.setattr(cli, "_spawn_chat_server", spawn)
    monkeypatch.setattr(
        cli, "_wait_for_chat_server", lambda *args, **kwargs: calls.append("ready")
    )
    monkeypatch.setattr(chat_client, "run_chat", run)
    monkeypatch.setattr("atexit.register", lambda callback: None)
    args = _ns_for_chat(18800)
    args.base_url = None
    args.port = None
    args.harness = not env_enabled
    args.context_length = requested
    monkeypatch.setenv("RAPID_MLX_CHAT_HARNESS", "1" if env_enabled else "0")
    monkeypatch.setattr("rapid_mlx.model_metadata.read_model_metadata", lambda _: None)
    cli.chat_command(args)
    assert calls == ["model", "spawn", "ready", "harness", "stop"]


@pytest.mark.parametrize("env_enabled", [False, True])
@pytest.mark.parametrize("missing", ["pydantic_ai", "prompt_toolkit"])
def test_harness_preflight_fails_before_model_download_or_spawn(
    monkeypatch, capsys, env_enabled, missing
):
    import importlib

    monkeypatch.setenv("RAPID_MLX_CHAT_HARNESS", "1" if env_enabled else "0")
    original_import = importlib.import_module

    def import_module(name, *args, **kwargs):
        if name == missing:
            raise ModuleNotFoundError(name)
        if name in {"pydantic_ai", "prompt_toolkit", "httpx", "openai"}:
            return object()
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", import_module)
    monkeypatch.setattr(
        cli,
        "_ensure_model_downloaded",
        lambda *_, auto_mtp=True: pytest.fail("must not download"),
    )
    monkeypatch.setattr(
        cli, "_spawn_chat_server", lambda *_, **__: pytest.fail("must not spawn")
    )
    with pytest.raises(SystemExit) as error:
        cli.chat_command(_ns_for_chat(0, base_url=None, harness=not env_enabled))
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "pip install rapid-mlx" in message
    assert "chat dependencies" in message


def test_legacy_chat_does_not_load_optional_harness_dependencies(monkeypatch):
    import builtins

    monkeypatch.delenv("RAPID_MLX_CHAT_HARNESS", raising=False)
    original_import = builtins.__import__

    def import_module(name, *args, **kwargs):
        assert not name.startswith(
            ("pydantic_ai", "prompt_toolkit", "rapid_mlx.chat_runtime")
        )
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_module)
    monkeypatch.setattr("builtins.input", lambda _: "/exit")
    with _fake_server([]) as (port, _):
        cli.chat_command(_ns_for_chat(port))
