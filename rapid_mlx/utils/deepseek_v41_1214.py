"""Text prompt encoding for DeepSeek V4.1 Flash 1214.

Adapted from the pinned model's encoding/encoding.py.

Source is DeepSeek-V4.1-Flash-1214, revision 1589ebaad349c28fa53ee02584ff0b48c1728522

MIT License

Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from string import Formatter

BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
SYSTEM = "<｜System｜>"
USER = "<｜User｜>"
ASSISTANT = "<｜Assistant｜>"
THINK = "<think>"
THINK_END = "</think>"
DSML = "｜DSML｜"
IMAGE = "<｜deepseek_image｜>"
GROUNDING = re.compile(r"<｜/?(?:polygon|point|box|ref)｜>")

TOOLS_TEMPLATE = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<{dsml} calls>" block like the following:

<{dsml} calls>
<{dsml} invoke name="$TOOL_NAME">
<{dsml} parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml} parameter>
...
</{dsml} invoke>
<{dsml} invoke name="$TOOL_NAME2">
...
</{dsml} invoke>
</{dsml} calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {think}), you MUST output your complete reasoning inside {think}...{think_end} BEFORE any tool calls or final response.

Otherwise, output directly after {think_end} with tool calls or final response.

### Available Tool Schemas

{schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""


@dataclass(frozen=True)
class Control:
    text: str


# Adjacent text pieces must be encoded together to preserve BPE merges.
Prompt = list[str | Control]


def _assistant_text(text: str) -> Prompt:
    pieces: Prompt = []
    cursor = 0
    for match in GROUNDING.finditer(text):
        pieces.extend((text[cursor : match.start()], Control(match[0])))
        cursor = match.end()
    pieces.append(text[cursor:])
    return pieces


def _attribute(value: str) -> str:
    """Refuse text that would end a quoted DSML attribute or open markup.

    The official encoder interpolates names without escaping and defines no
    escape syntax, so such a name cannot be represented; it is rejected.
    """
    if any(char in value for char in '"<>\r\n'):
        raise ValueError(f"Unsupported character in tool or parameter name: {value!r}")
    return value


def _function_name(name: str, namespace: str | dict | None) -> str:
    if isinstance(namespace, dict):
        namespace = namespace["name"]
    prefix, separator, bare_name = name.partition("::")
    if separator:
        if namespace not in (None, prefix):
            raise ValueError("Conflicting tool namespaces")
        namespace, name = prefix, bare_name
    if "::" in name or (namespace is not None and "::" in namespace):
        raise ValueError("Invalid qualified tool name")
    return _attribute(name if namespace is None else f"{namespace}::{name}")


def _tools(tools: list[dict]) -> Prompt:
    schemas = []
    for tool in tools:
        function = dict(tool["function"])
        namespace = function.pop("namespace", None)
        if tool.get("namespace") is not None:
            namespace = tool["namespace"]
        function["name"] = _function_name(function["name"], namespace)
        if isinstance(namespace, dict) and namespace.get("description"):
            function["description"] = (
                namespace["description"] + "\n" + (function.get("description") or "")
            )
        schemas.append(json.dumps(function, ensure_ascii=False))
    values: dict[str, str | Control] = {
        "dsml": Control(DSML),
        "think": Control(THINK),
        "think_end": Control(THINK_END),
        "schemas": "\n".join(schemas),
    }
    pieces: Prompt = ["\n\n"]
    for text, field, _, _ in Formatter().parse(TOOLS_TEMPLATE):
        pieces.append(text)
        if field is not None:
            pieces.append(values[field])
    return pieces


def _arguments(value) -> dict:
    arguments = value
    for _ in range(2):
        if not isinstance(arguments, str):
            break
        try:
            arguments = json.loads(arguments)
        except ValueError:
            break
    return arguments if isinstance(arguments, dict) else {"arguments": value}


def _tool_calls(calls: list[dict]) -> Prompt:
    dsml = Control(DSML)
    pieces: Prompt = ["\n\n<", dsml, " calls>\n"]
    for call in calls:
        function = call["function"]
        name = _function_name(
            function["name"], call.get("namespace") or function.get("namespace")
        )
        pieces.extend(("<", dsml, f' invoke name="{name}">\n'))
        parameters = _arguments(function["arguments"])
        for index, (key, value) in enumerate(parameters.items()):
            if index:
                pieces.append("\n")
            string = isinstance(value, str)
            pieces.extend(("<", dsml, ' parameter name="'))
            pieces.extend(_assistant_text(_attribute(str(key))))
            pieces.append(f'" string="{str(string).lower()}">')
            pieces.extend(
                _assistant_text(
                    value if string else json.dumps(value, ensure_ascii=False)
                )
            )
            pieces.extend(("</", dsml, " parameter>"))
        pieces.extend(("\n</", dsml, " invoke>\n"))
    pieces.extend(("</", dsml, " calls>"))
    return pieces


def _text_blocks(content: list[dict]) -> list[str]:
    if any(block.get("type") != "text" for block in content):
        raise ValueError("DeepSeek V4.1 Flash 1214 accepts text content only")
    return [block.get("text") or "" for block in content]


def _merge_messages(messages: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for message in messages:
        role = message["role"]
        content = message.get("content")
        texts = _text_blocks(content) if isinstance(content, list) else [content or ""]
        reasoning = message.get("reasoning_content") or ""
        if any(IMAGE in text for text in [reasoning, *texts]):
            raise ValueError(f"Text cannot contain the image placeholder {IMAGE!r}")
        if role not in ("tool", "user"):
            merged.append({**message, "content": "\n\n".join(texts)})
            continue
        if not merged or merged[-1]["role"] != "user":
            merged.append({"role": "user", "blocks": []})
        if role == "tool":
            call_id = message.get("tool_call_id") or ""
            merged[-1]["blocks"].append((call_id, "\n\n".join(texts)))
        else:
            merged[-1]["blocks"].extend((None, text) for text in texts)
    return merged


def _user_content(blocks: list[tuple[str | None, str]], call_order: dict) -> str:
    # Sort just the result slots. Text stays in its original position.
    results = iter(
        sorted(
            (block for block in blocks if block[0] is not None),
            key=lambda block: call_order.get(block[0], 0),
        )
    )
    parts = []
    for call_id, text in blocks:
        if call_id is not None:
            _, result = next(results)
            text = f"<tool_result>{result}</tool_result>"
        parts.append(text)
    return "\n\n".join(parts)


def render_messages(
    messages: list[dict],
    *,
    tools: list[dict] | None = None,
    enable_thinking: bool = True,
) -> Prompt:
    """Render text chat with the official template's default reasoning budget."""
    messages = _merge_messages(messages)
    if tools:
        if messages and messages[0]["role"] == "system":
            messages[0] = {**messages[0], "tools": messages[0].get("tools") or tools}
        else:
            messages.insert(0, {"role": "system", "tools": tools})

    keep_reasoning = any(message.get("tools") for message in messages)
    last_user = max(
        (
            index
            for index, message in enumerate(messages)
            if (message["role"] == "system" and index > 0)
            or (
                message["role"] == "user"
                and (
                    not message["blocks"]
                    or any(call_id is None for call_id, _ in message["blocks"])
                )
            )
        ),
        default=-1,
    )
    pieces: Prompt = [Control(BOS)]
    call_order: dict = {}
    for index, message in enumerate(messages):
        role = message["role"]
        content = message.get("content") or ""
        if role == "system" or (index == 0 and enable_thinking):
            pieces.append(Control(SYSTEM))
        if index == 0 and enable_thinking:
            pieces.append(
                "Reasoning Effort: 75 (range 1-100, the higher the value, "
                "the more thorough the reasoning)\n\n"
            )

        if role == "system":
            pieces.append(content)
            if message.get("tools"):
                pieces.extend(_tools(message["tools"]))
        elif role == "user":
            pieces.extend((Control(USER), _user_content(message["blocks"], call_order)))
        elif role == "assistant":
            if enable_thinking and (keep_reasoning or index > last_user):
                pieces.extend(_assistant_text(message.get("reasoning_content") or ""))
                pieces.append(Control(THINK_END))
            pieces.extend(_assistant_text(content))
            if calls := message.get("tool_calls"):
                call_order = {
                    call.get("id") or call["function"].get("id", ""): i
                    for i, call in enumerate(calls)
                    if call.get("id") or call["function"].get("id")
                }
                pieces.extend(_tool_calls(calls))
            pieces.append(Control(EOS))
        else:
            raise ValueError(f"Unsupported message role: {role}")

        if role == "user" or (role == "system" and index > 0):
            if index + 1 == len(messages) or messages[index + 1]["role"] == "assistant":
                thinking = enable_thinking and (keep_reasoning or index >= last_user)
                pieces.extend(
                    (Control(ASSISTANT), Control(THINK if thinking else THINK_END))
                )
    return pieces


@lru_cache(maxsize=2)
def _literal_tokenizer(backend, _model_size, _added_count):
    # Cache invalidates when the backend vocabulary grows. Batch encode can
    # leave padding/truncation configured, so clear both in the private copy.
    data = json.loads(backend.to_str())
    controls = {token["content"]: token["id"] for token in data["added_tokens"]}
    data.update(added_tokens=[], padding=None, truncation=None)
    return type(backend).from_str(json.dumps(data, ensure_ascii=False)), controls


def tokenize_prompt(prompt: Prompt, tokenizer) -> list[int]:
    """Emit structural IDs and encode all intervening text literally."""
    backend = tokenizer.backend_tokenizer
    literal, controls = _literal_tokenizer(
        backend,
        backend.get_vocab_size(with_added_tokens=False),
        len(backend.get_added_tokens_decoder()),
    )
    ids: list[int] = []
    text: list[str] = []
    for piece in prompt:
        if isinstance(piece, Control):
            if any(text):
                ids.extend(literal.encode("".join(text), add_special_tokens=False).ids)
            text.clear()
            ids.append(controls[piece.text])
        else:
            text.append(piece)
    if any(text):
        ids.extend(literal.encode("".join(text), add_special_tokens=False).ids)
    return ids
