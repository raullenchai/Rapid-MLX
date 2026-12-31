# AI clients

Install Rapid-MLX on an Apple Silicon Mac, restart Terminal, then run an installed coding agent with a local model:

```bash
curl -fsSL https://rapidmlx.com/install.sh | bash
rapid-mlx launch codex
```

Use `claude-code`, `opencode`, `pi`, `hermes`, `crush`, or `goose` in place of `codex`. The command creates a private Rapid profile, starts the server if needed, and opens the agent. Use the same command on later days. `rapid-mlx launch codex --remove` removes Rapid's Codex profile. Run `rapid-mlx launch list` for additional integrations.

The [agent guides](https://rapidmlx.com/docs/agents/) cover each path. Claude Desktop uses its [official in-app Gateway settings](../integrations/claude-desktop.md).

## Connect an app or SDK

Start a local server:

```bash
rapid-mlx serve qwen3.5-4b-4bit --port 8000
```

Wait for the ready address. An OpenAI-compatible client uses `http://localhost:8000/v1`; an Anthropic-compatible client uses `http://localhost:8000`. Set the model to `default` when the client accepts a model ID. A client that requires an API key can use a nonempty placeholder unless server authentication is enabled.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"default","messages":[{"role":"user","content":"Say hello"}]}'
```

## For app developers

If your app talks to local OpenAI-compatible servers, these details let it work with Rapid-MLX without a dedicated integration:

- **No API key.** The server needs no key unless authentication is enabled. Do not require one for a custom local base URL, and do not fall back to a hosted provider's key from the environment.
- **Base URL.** Accept `http://localhost:8000` and `http://localhost:8000/v1`, with or without a trailing slash, without producing `/v1/v1/...` or `//chat/completions`.
- **Context window.** Each loaded model in `GET /v1/models` reports `max_model_len` (the context that fits on this Mac, or the operator's chosen window) and `context_window` (the model's native window). Read `max_model_len` first, then `context_window`.
- **Detection.** Models list `owned_by: "rapid-mlx"`. Use it to tell Rapid-MLX apart from other servers on port 8000.

## Other clients

Apps and frameworks that let you set a local compatible endpoint can use the same server address. [Aider](../agents/aider.md) and [Qwen Code](../agents/qwen-code.md) have short setup guides. Consult the [server guide](server.md) for authentication and network options and the [CLI reference](../reference/cli.md) for flags.

## Troubleshooting

- Run `rapid-mlx doctor` to check the installation.
- If a connection fails, check that the server printed a ready address and use its actual port.
- For an Anthropic SDK client, use the server root. The SDK adds `/v1/messages` itself.
- If a model cannot call tools, choose a tool-capable model with `rapid-mlx recipe` and consult the [tool-calling guide](tool-calling.md).
