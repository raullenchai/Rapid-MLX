# Tool Calling

rapid-mlx supports OpenAI-compatible tool calling (function calling) with automatic parsing for many popular model families.

## Quick Start

Install Rapid-MLX on an Apple Silicon Mac, restart Terminal, and start a tool-capable model:

```bash
curl -fsSL https://rapidmlx.com/install.sh | bash
# Restart Terminal, then:
rapid-mlx serve qwen3.5-9b-4bit
```

The alias profile selects its tool-call parser. Use `rapid-mlx info qwen3.5-9b-4bit` to inspect its capabilities.

Install the client with `~/.rapid-mlx/bin/python -m pip install openai`, then use tools with the standard OpenAI API:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

response = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "What's the weather in Paris?"}],
    tools=[{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"]
            }
        }
    }]
)

# Check for tool calls
if response.choices[0].message.tool_calls:
    for tc in response.choices[0].message.tool_calls:
        print(f"Function: {tc.function.name}")
        print(f"Arguments: {tc.function.arguments}")
```

## Tool Name Resolution

Exact declared tool names always take precedence. If a parsed name is undeclared,
Rapid-MLX compares it with declared names after replacing `.` and `/` with `_` in
both. A unique match uses the client's declared spelling: for example,
`artifact.get_quest_state` becomes `artifact_get_quest_state` when that is the
only matching declared tool. Rewrites are logged at debug level.

Ambiguous names, names without a match, and calls with no declared tools remain
unchanged. The same resolution applies to streaming and non-streaming responses.

## Supported Parsers

Use `--tool-call-parser` to select a parser for your model family:

| Parser | Aliases | Models | Format |
|--------|---------|--------|--------|
| `auto` | `generic` | Any model | Auto-detects format (tries all parsers) |
| `deepseek` | `deepseek_r1` | DeepSeek V2, R1 distills (non-0528) | Unicode-delimiter token envelope (legacy V2/R1 format) |
| `deepseek_v3` | `deepseek_r1_0528` | DeepSeek V3, R1-0528 distills | Unicode-delimiter token envelope with fenced JSON arguments |
| `deepseek_v31` | | DeepSeek V3.1 | Unicode-delimiter token envelope, inline JSON (thinking channel) |
| `deepseek_v4_0731` | | DeepSeek-V4-Flash-0731 | DSML |
| `deepseek_v4_flash` | | DeepSeek-V4-Flash (2/4/8-bit) | DSML |
| `deepseek_v41` | | DeepSeek-V4.1-Flash-1214 | DSML (V4.1 `calls` envelope) |
| `functionary` | `meetkai` | MeetKai Functionary | Multiple function blocks |
| `gemma4` | `gemma_4` | Gemma 4 | `<\|tool_call>call:name{...}<tool_call\|>` |
| `glm47` | `glm4` | GLM-4.7, GLM-4.7-Flash | `<tool_call>` with `<arg_key>`/`<arg_value>` XML |
| `granite` | `granite3` | IBM Granite 3.x, 4.x | `<\|tool_call\|>` or `<tool_call>` |
| `harmony` | `gpt-oss` | GPT-OSS (Harmony) | Channel tokens: `<\|channel\|>commentary to=functions.name` |
| `hermes` | `nous`, `qwen3_coder` | Hermes, NousResearch, Qwen3-Coder | `<tool_call>` JSON in XML |
| `hy_v3` | `hy3` | Tencent Hunyuan 3 | `<tool_call:opensource>name<tool_sep:opensource>{...}` tokens |
| `hy_v4` | | Hy4 Flash | `<tool_calls:opensource>` with `<arg_key:opensource>`/`<arg_value:opensource>` pairs |
| `inkling` | | Inkling | `<\|content_invoke_tool_json\|>` JSON blocks with `name` and `args` |
| `k2_horizon` | | K2 Horizon | `<ifm|tool_calls>` with JSON, XML, or typed XML arguments |
| `kimi` | `kimi_k2`, `moonshot` | Kimi K2, Moonshot | `<\|tool_call_begin\|>` tokens |
| `lfm` | `liquid` | Liquid LFM | `[func(arg=val)]` pythonic or `[Calling tool:]` |
| `llama` | `llama3`, `llama4` | Llama 3.x, 4.x | `<function=name>` tags |
| `minicpm` | | MiniCPM | `<function name=...><param name=...>` XML |
| `minimax` | `minimax_m2` | MiniMax-M2 | `<minimax:tool_call>` with `<invoke>`/`<parameter>` XML |
| `mistral` | | Mistral, Devstral, NemoChonk (Mistral 5) | `[TOOL_CALLS]` JSON array or `[TOOL_CALLS]name[ARGS]{...}` |
| `muse` | | Muse Glimmer | `<atem:function_calls>` blocks in channel messages |
| `nemotron` | `nemotron3` | NVIDIA Nemotron | `<tool_call><function=...><parameter=...>` |
| `pythonic` | | Gemma 3 12B/27B | Python-list call syntax: `[get_weather(city='Paris')]` |
| `qwen` | `qwen3`, `qwen3_xml` | Qwen, Qwen3 | `<tool_call>` XML or `[Calling tool:]` |
| `qwen3_coder_xml` | | Qwen3-Coder (XML function blocks) | `<function=name><parameter=key>` XML |
| `raon_1` | | Raon-1 | `<tool_call><function=name><parameter=key>` with schema-typed arguments |
| `seed_oss` | `seed`, `gpt_oss` | Seed-OSS, GPT-OSS | `<seed:tool_call><function=name><parameter=key>` |
| `ui_tars` | `ui-tars`, `uitars` | UI-TARS GUI-agent VLMs | `Action: verb(args)` computer-use lines |
| `xlam` | | Salesforce xLAM | JSON with `tool_calls` array |

Tool calling is not supported on the DeepSeek TensorFold lane yet; tool
requests return HTTP 400. The `deepseek-v4-flash-tensorfold` alias retains its
parser metadata for ordinary-engine serving with `--no-spec-decode`. Use
`deepseek-v4-flash-4bit` for tool calling through the ordinary serving lane.

Two easy mix-ups to watch for:

- `deepseek` and `deepseek_v3` are **different parsers**. `deepseek` is the
  legacy parser for DeepSeek V2 / R1 (non-0528) distills; `deepseek_v3`
  handles the DeepSeek V3 wire shape (fenced JSON arguments) and is also
  the right parser for R1-0528 distills. Use `deepseek_v3` for V3 models.
- `gpt-oss` (hyphen) selects the Harmony parser, while `gpt_oss`
  (underscore) selects the Seed-OSS parser. Prefer the primary names
  `harmony` and `seed_oss` to avoid ambiguity.

## Parser selection

A catalog alias can supply its parser. For another checkpoint, inspect its model card and select a parser with `--tool-call-parser` if needed. Run `rapid-mlx serve --help` for the current flags. The [model catalog](https://rapidmlx.com/docs/aliases.html) lists supported aliases.

## Streaming Tool Calls

Tool calls work with streaming. Parsers emit tool-call deltas
incrementally via each parser's `extract_tool_calls_streaming` method --
the function name arrives first, then argument fragments follow as the
model generates them:

```python
stream = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "What's 25 * 17?"}],
    tools=[{
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Calculate math expressions",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"}
                },
                "required": ["expression"]
            }
        }
    }],
    stream=True
)

for chunk in stream:
    if chunk.choices[0].delta.tool_calls:
        for tc in chunk.choices[0].delta.tool_calls:
            print(f"Tool call: {tc.function.name}({tc.function.arguments})")
```

## Handling Tool Results

After receiving a tool call, execute the function and send the result back:

```python
import json

# First request - model decides to call a tool
response = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "What's the weather in Tokyo?"}],
    tools=[weather_tool]
)

# Get the tool call
tool_call = response.choices[0].message.tool_calls[0]
tool_call_id = tool_call.id
function_name = tool_call.function.name
arguments = json.loads(tool_call.function.arguments)

# Execute the function (your implementation)
result = get_weather(**arguments)  # {"temperature": 22, "condition": "sunny"}

# Send result back to model
response = client.chat.completions.create(
    model="default",
    messages=[
        {"role": "user", "content": "What's the weather in Tokyo?"},
        {"role": "assistant", "tool_calls": [tool_call]},
        {"role": "tool", "tool_call_id": tool_call_id, "content": json.dumps(result)}
    ],
    tools=[weather_tool]
)

print(response.choices[0].message.content)
# "The weather in Tokyo is sunny with a temperature of 22C."
```

## Think Tag Handling

Models that produce `<think>...</think>` reasoning tags (like DeepSeek-R1, Qwen3, GLM-4.7) are handled automatically. The parser strips thinking content before extracting tool calls, so reasoning tags never interfere with tool call parsing.

This works even when `<think>` was injected in the prompt (implicit think tags with only a closing `</think>`).

## Calls to Tools the Request Did Not Declare

When tools are enabled, rapid-mlx forwards parsed tool calls even if the model
uses a name absent from the request's tools, such as a misspelled MCP tool name.
The client can return an error tool result and let the model correct its call.
OpenAI responses use `finish_reason: "tool_calls"`; Anthropic responses carry a
`tool_use` block and `stop_reason: "tool_use"`. Streaming and buffered responses
follow the same policy. Tool-call markup is removed from ordinary content.

Explicit `tool_choice` constraints still apply: `none` suppresses calls, and a
named choice permits only the selected tool (or reports a conflicting call).
With `qwen3_coder_xml`, Markdown code examples remain text rather than calls.

## CLI reference

Run `rapid-mlx serve --help` for tool-call flags and [CLI reference](../reference/cli.md) for related server options.

## Model Examples

### Mistral / Devstral

```bash
# Devstral Small (optimized for coding and tool use)
rapid-mlx serve mlx-community/Devstral-Small-2507-4bit \
  --enable-auto-tool-choice --tool-call-parser mistral

# Mistral Instruct
rapid-mlx serve mlx-community/Mistral-7B-Instruct-v0.3-4bit \
  --enable-auto-tool-choice --tool-call-parser mistral
```

### Qwen

```bash
# Qwen3
rapid-mlx serve mlx-community/Qwen3-4B-4bit \
  --enable-auto-tool-choice --tool-call-parser qwen
```

### Llama

```bash
# Llama 3.2
rapid-mlx serve mlx-community/Llama-3.2-3B-Instruct-4bit \
  --enable-auto-tool-choice --tool-call-parser llama
```

### DeepSeek

```bash
# DeepSeek V3 (also DeepSeek-R1-0528 distills)
rapid-mlx serve mlx-community/DeepSeek-V3-0324-4bit \
  --enable-auto-tool-choice --tool-call-parser deepseek_v3
```

### IBM Granite

```bash
# Granite 4.0
rapid-mlx serve mlx-community/granite-4.0-tiny-preview-4bit \
  --enable-auto-tool-choice --tool-call-parser granite
```

### NVIDIA Nemotron

```bash
# Nemotron 3 Nano
rapid-mlx serve mlx-community/NVIDIA-Nemotron-3-Nano-30B-A3B-MLX-6Bit \
  --enable-auto-tool-choice --tool-call-parser nemotron
```

### NVIDIA Nemotron Labs Dory2.0

Rapid-MLX's built-in Dory2.0 decoder serves the 4B affine MLX 4-bit
checkpoint without repository-code consent. [Checkpoint](https://huggingface.co/nativ-community/NVIDIA-Nemotron-Labs-Dory2.0-4B-4bit)

```bash
rapid-mlx serve nativ-community/NVIDIA-Nemotron-Labs-Dory2.0-4B-4bit
```

The Dory2.0 4B LayerFit TCQ 3-bit checkpoint is published by a third party and
brings its own MLX implementation, `dory2_tcq.py`, which runs on your Mac with
your permissions. Its author can change that file at any time. Download one
fixed revision, read the file, and serve that local copy.
[Checkpoint](https://huggingface.co/netprojects/Nemotron-Labs-Dory2.0-4B-LayerFit-TCQ-MLX-3bit)

```bash
hf download netprojects/Nemotron-Labs-Dory2.0-4B-LayerFit-TCQ-MLX-3bit \
  --revision 173487d7bdb18f73ec80e2e9980037b38d3119f9 --local-dir ./dory2-tcq
less ./dory2-tcq/dory2_tcq.py
RAPID_MLX_TRUST_REMOTE_CODE=1 rapid-mlx serve ./dory2-tcq
```

`RAPID_MLX_TRUST_REMOTE_CODE=1` applies to every model that process loads. Set
it for this one command only, not in your shell profile.

Rapid-MLX detects the checkpoint's XML tool-call format and `<think>` reasoning
format from its model profile. To request thinking in OpenAI-compatible chat
completions, pass `"chat_template_kwargs": {"enable_thinking": true}`.

### GLM-4.7

```bash
# GLM-4.7 Flash
rapid-mlx serve lmstudio-community/GLM-4.7-Flash-MLX-8bit \
  --enable-auto-tool-choice --tool-call-parser glm47
```

### Kimi K2

```bash
# Kimi K2
rapid-mlx serve mlx-community/Kimi-K2-Instruct-4bit \
  --enable-auto-tool-choice --tool-call-parser kimi
```

### Salesforce xLAM

```bash
# xLAM
rapid-mlx serve mlx-community/xLAM-2-fc-r-4bit \
  --enable-auto-tool-choice --tool-call-parser xlam
```

## Auto Parser

If you're not sure which parser to use, the `auto` parser tries to detect the format automatically:

```bash
rapid-mlx serve mlx-community/Qwen3-4B-4bit \
  --enable-auto-tool-choice --tool-call-parser auto
```

The auto parser tries formats in this order:
1. Mistral (`[TOOL_CALLS]`)
2. Qwen bracket (`[Calling tool:]`)
3. Nemotron (`<tool_call><function=...><parameter=...>`)
4. Qwen/Hermes XML (`<tool_call>{...}</tool_call>`)
5. Llama (`<function=name>{...}</function>`)
6. LFM pythonic (`[func_name(arg="value")]`)
7. Raw JSON

## Streaming Tool Calls

Tool calls work with streaming. Parsers emit tool-call deltas
incrementally via each parser's `extract_tool_calls_streaming` method --
the function name arrives first, then argument fragments follow as the
model generates them:

```python
stream = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "What's 25 * 17?"}],
    tools=[{
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Calculate math expressions",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"}
                },
                "required": ["expression"]
            }
        }
    }],
    stream=True
)

for chunk in stream:
    if chunk.choices[0].delta.tool_calls:
        for tc in chunk.choices[0].delta.tool_calls:
            print(f"Tool call: {tc.function.name}({tc.function.arguments})")
```

## Handling Tool Results

After receiving a tool call, execute the function and send the result back:

```python
import json

# First request - model decides to call a tool
response = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "What's the weather in Tokyo?"}],
    tools=[weather_tool]
)

# Get the tool call
tool_call = response.choices[0].message.tool_calls[0]
tool_call_id = tool_call.id
function_name = tool_call.function.name
arguments = json.loads(tool_call.function.arguments)

# Execute the function (your implementation)
result = get_weather(**arguments)  # {"temperature": 22, "condition": "sunny"}

# Send result back to model
response = client.chat.completions.create(
    model="default",
    messages=[
        {"role": "user", "content": "What's the weather in Tokyo?"},
        {"role": "assistant", "tool_calls": [tool_call]},
        {"role": "tool", "tool_call_id": tool_call_id, "content": json.dumps(result)}
    ],
    tools=[weather_tool]
)

print(response.choices[0].message.content)
# "The weather in Tokyo is sunny with a temperature of 22C."
```

## Think Tag Handling

Models that produce `<think>...</think>` reasoning tags (like DeepSeek-R1, Qwen3, GLM-4.7) are handled automatically. The parser strips thinking content before extracting tool calls, so reasoning tags never interfere with tool call parsing.

This works even when `<think>` was injected in the prompt (implicit think tags with only a closing `</think>`).

## Calls to Tools the Request Did Not Declare

When tools are enabled, rapid-mlx forwards parsed tool calls even if the model
uses a name absent from the request's tools, such as a misspelled MCP tool name.
The client can return an error tool result and let the model correct its call.
OpenAI responses use `finish_reason: "tool_calls"`; Anthropic responses carry a
`tool_use` block and `stop_reason: "tool_use"`. Streaming and buffered responses
follow the same policy. Tool-call markup is removed from ordinary content.

Explicit `tool_choice` constraints still apply: `none` suppresses calls, and a
named choice permits only the selected tool (or reports a conflicting call).
With `qwen3_coder_xml`, Markdown code examples remain text rather than calls.

## CLI Reference

| Option | Description |
|--------|-------------|
| `--enable-auto-tool-choice` | Enable automatic tool calling |
| `--tool-call-parser` | Select parser (see table above) |

See [CLI Reference](../reference/cli.md) for all options.
