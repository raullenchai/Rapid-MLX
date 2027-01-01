# Configuration Reference

Install Rapid-MLX on an Apple Silicon Mac and restart Terminal. Start a server with its defaults:

```bash
curl -fsSL https://rapidmlx.com/install.sh | bash
# Restart Terminal, then:
rapid-mlx serve qwen3.5-4b-4bit
```

Use `rapid-mlx serve --help` for the flags and defaults in your installed version. The [site CLI reference](https://rapidmlx.com/docs/cli.html) explains common choices. Add only the setting your workload needs.

## Server configuration

- **Network:** `--host`, `--port`, and `--api-key` control where the API listens and who can call it. The default host is loopback. See the [server guide](../guides/server.md).
- **Model:** Pass an alias to `serve`; use `rapid-mlx recipe` to pick one that fits this Mac and `rapid-mlx info <alias>` to inspect it.
- **Memory and cache:** Inspect the current `--kv-cache-*`, `--prefix-cache-*`, and `--disable-disk-caches` flags with `rapid-mlx serve --help` before tuning them.
- **Multimodal:** The [image and video guide](../guides/multimodal.md) shows model selection and request formats.

## OpenAI-compatible API parameters

Chat requests accept `chat_template_kwargs` for template variables. To continue
an assistant prefill, set `continue_final_message: true` and
`add_generation_prompt: false`; the final message must have role `assistant`.
Defaults are `false` and `true`, respectively. Responses contain only newly
generated text, in streaming and non-streaming modes.
For multimodal models, continuation and `add_generation_prompt: false` currently
support text-only inputs. Requests containing image, video, or audio content
parts return HTTP 400 before admission because media token counting is not yet
supported in these modes.

Chat, Completions, Responses, and Anthropic Messages accept the top-level
`cache_persist` boolean extension (default `true`; SDK clients can use
`extra_body={"cache_persist": False}`). Set it to `false` to prevent this
request from populating on-disk prefix/KV caches, including checkpoints,
exports, and later spills. Text cache entries may still be reused in RAM;
multimodal exact snapshots are skipped. This does not delete existing disk
entries. `/v1/cache/prefill` also accepts the field; `false` overrides
`persist` and needs no `allow_disk_cache` consent.

## Speculative decoding options

Speculative modes depend on the model and its matching draft checkpoint. Check the alias profile with `rapid-mlx info <alias>` and the current `--speculative-*` options with `rapid-mlx serve --help` before enabling one.

## Environment variables

Use `rapid-mlx serve --help` for settings with environment equivalents. Keep API keys outside scripts and check the [server guide](../guides/server.md) before exposing a server beyond loopback.

### Calls to tools the request did not declare

When the model calls a tool name that is not in the request's `tools`, the
server returns that call in `tool_calls` like any other, streaming or not.
Check the name before you run anything. Answer an unknown name with an
unknown-tool error in the `tool` message, and the model can correct itself.
`tool_choice: "none"` and a named `tool_choice` are still enforced.

### Tool grammar logs

Tool grammar admission logs `armed` or `skipped:<cause>` with a per-request
identifier and model. Causes distinguish operator opt-out, absent tools/parser,
unsupported parser or tokenizer, tool choice, unsafe auto grammar, schema bounds,
native-wire mismatch, missing optional dependencies, builder refusal, compile
failure and saturated/failed offload admission. `armed` means a usable processor
was built; a subsequently cancelled request need not reach generation. `auto`
is already eligible for supported optional-call grammars. Extending that behavior
to additional parser families is a separate decision; diagnostics do not change
which requests receive a grammar.
