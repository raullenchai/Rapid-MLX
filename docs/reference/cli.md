# CLI Reference

Install Rapid-MLX on an Apple Silicon Mac and restart Terminal. Launch an installed coding agent with a local model:

```bash
curl -fsSL https://rapidmlx.com/install.sh | bash
# Restart Terminal, then:
rapid-mlx launch codex
```

Replace `codex` with `claude-code`, `opencode`, `pi`, `hermes`, `crush`, or `goose`. Run `rapid-mlx launch list` for other client integrations. The [site CLI reference](https://rapidmlx.com/docs/cli.html) covers longer workflows. The installed CLI is authoritative for flags and defaults:

```bash
rapid-mlx --help
rapid-mlx <command> --help
```

## Everyday commands

- **Coding agent:** `rapid-mlx launch codex` selects a model, starts a local server if needed, and opens Codex with a private profile. Run it again next time. `rapid-mlx launch codex --remove` removes that profile.
- **Terminal chat:** `rapid-mlx chat` downloads a starter model if needed and opens a chat session.
- **Local API:** `rapid-mlx serve qwen3.5-4b-4bit` prints the server address. Use the printed `/v1` endpoint for compatible clients.
- **LoRA fine-tuning** is available via `rapid-mlx finetune` (alias `rapid-mlx lora`). See [LoRA fine-tuning on your Mac](../guides/finetune.md).
- **Choose a model:** `rapid-mlx recipe` recommends models for this Mac; `rapid-mlx models` shows the picks that fit this Mac (`--all` for every alias); `rapid-mlx info <alias>` shows one model profile.
- **Check installation:** `rapid-mlx doctor` reports environment and dependency checks.

## `rapid-mlx pull --check`

Check an alias, repository ID, or pasted Hugging Face model URL before downloading:

```bash
rapid-mlx pull https://huggingface.co/org/name --check --json
```

`--check` reads metadata and checks memory and download disk fit without
downloading weights or preparing runtimes. Without `--json`, it prints a diagnostic. With `--json`,
stdout contains exactly one object (`schema: 1`):

| Field | Value |
| --- | --- |
| `reference` | Original input |
| `repo`, `alias` | Resolved repository and catalog alias, or `null` |
| `in_catalog`, `cached` | Booleans; cached means a complete runnable snapshot |
| `verdict` | `ok`, `unsupported`, `too_big`, `unknown`, or `invalid_reference` |
| `reason` | Closed reason code, or `null` |
| `message` | The same user-facing diagnostic as the human check |
| `download_bytes`, `required_memory_bytes` | Estimated bytes, or `null` when unknown |
| `format` | Weight format such as `mlx-4bit` or `gguf`, or `null` |
| `capabilities` | Metadata-backed capabilities, such as `chat`, `tools`, or `vision` |
| `fits` | Memory fit only: `true`, `false`, or `null` when unknown |
| `disk_fits` | Download disk fit including 10% working headroom; `null` if size or free space is unknown; `true` for cached models |
| `free_disk_bytes` | Free bytes on the cache filesystem, or `null` if not probed or unavailable |

The check uses the existing metadata deadline and Hub endpoint configuration.
Catalog metadata and complete cached models can be checked offline. An unreadable
or unverified model returns `unknown`; `ok` is a metadata verdict, not a test load.
Memory estimates use the existing serving rules for this Mac. Uncached models
use the same disk admission check as downloads. Insufficient disk produces
`verdict: too_big`, `reason: insufficient_disk`, and exit 1, with download size,
free space, and space to free in the message. `fits` remains memory-only for
schema v1 compatibility; use `verdict` to check overall admission. Cached models
do not require download space. Other completed checks exit 0, including memory
refusals and invalid references. Usage errors exit nonzero.
`--json` requires `--check`; checks cannot be combined with download
selectors, `--request`, or `--no-preflight`. JSON contains no replacement suggestions.

When telemetry is enabled, one `model_ref_checked` event records the closed
preflight outcome, verdict, optional reason and reference form, catalog membership,
and CLI/Desktop surface. Model identity uses the existing privacy classifier:
catalog alias, anonymously proven public repository, or a placeholder. Raw URLs,
messages, and query strings are never sent. Desktop subprocesses reuse
`RAPID_MLX_PROCESS_ROLE=desktop-sidecar` and the shared consent record.

## `rapid-mlx serve`

```bash
rapid-mlx serve qwen3.5-4b-4bit
rapid-mlx serve --help
```

The server listens on loopback by default and prints its selected port. An explicit `--port` does not fall back to another port. See the [server guide](../guides/server.md) for the API and network setup.

After the first interactive chat-server readiness, `serve` shows a three-line,
one-time connection tip: installed coding agents with their launch commands,
or the bound API URL and a Python SDK example. It requires no response and
can be ignored. Quiet, piped, and Desktop output omit the tip. The existing
local state directory remembers dismissal. With telemetry enabled, the tip
records `onboarding_next_step_shown`; the first successful CLI integration (the
agent stays up for 10 seconds or exits cleanly)
within 24 hours of first serve readiness records `first_integration` with only
a closed agent label. Telemetry opt-out suppresses both events.

An interactive `serve` prints a one-time [newsletter pointer](https://rapidmlx.com/newsletter) after its ready banner.

### `serve --adapter PATH`

Apply one mlx-lm LoRA adapter at startup:

```bash
rapid-mlx serve mlx-community/Qwen3-0.6B-4bit --adapter ./adapters --port 8613
```

`PATH` must contain `adapter_config.json` and `adapters.safetensors`; its declared
base model must match the served model. The base recorded in
`rapid_mlx_adapter.json` must also match when that file is present.
Only eager text serving is supported.
Vision/media/diffusion, disk streaming, fp8 repacking, MTP/speculative heads,
lazy loading, idle unloading, and runtime replacement of the adapter primary fail
with a clear error. Automatic speculative decoding is disabled for this mode.

The advertised model ID includes an adapter content hash. In-memory prefix
caches are isolated per engine; persisted KV/prefix caches (including explicit
import/export) and response caches are disabled. No hot swapping, multi-LoRA,
or per-request adapter selection is provided. See [the server guide](../guides/server.md#serving-a-lora-adapter).

### `serve --ssd-offload`

SSD mode keeps a model's large embedding tables on SSD and reads only the rows
each token needs, so the model fits on a smaller Mac:

```bash
rapid-mlx serve qwen4-35b --ssd-offload
```

| Model | Without SSD mode | With `--ssd-offload` |
| --- | --- | --- |
| `qwen4-35b`, `qwen4-35b-a3b-4bit` | 48 GB Mac (~32 GB resident) | 32 GB Mac (~20 GB resident) |

SSD mode is never turned on automatically. On a Mac between the two floors,
`serve` refuses the load without the flag and prints the command to rerun with
it. Models without offloadable tables ignore the flag with a warning. Decode is
slightly slower because embedding rows are read from disk each step.

### TensorFold request lanes

`--tensorfold-lanes {1,2,4,8}` controls concurrent decoding on the qualified
`qwen3.8-27b-tensorfold` and `nemotron-3.5-lightning-tensorfold` profiles.
Standalone serving defaults to **1** (serial). Other profiles reject the option
before downloading or loading weights. Desktop does not expose this option.

```bash
rapid-mlx serve qwen3.8-27b-tensorfold --tensorfold-lanes 4
```

The flag overrides `RAPID_MLX_TENSORFOLD_LANES`, which remains a deprecated
compatibility alias and emits a warning when used. Lane capacity governs HTTP
admission; an excess request receives `503` with `Retry-After: 1`.

The Qwen27 TensorFold pool configuration defaults to four lanes and advertises
four slots. `share --quicksilver ... -- --max-num-seqs 1` selects serial pool
serving; 2 and 4 are also supported. An explicit `--tensorfold-lanes` passthrough
must match that capacity. An older cached registration with a different capacity
requires `--reregister` before starting, so the advertised slots stay aligned.
The 4-bit small-memory fallback retains its existing capacity. These settings
apply on the next operator-started invocation; they do not change running nodes.

### KV cache dtype and quantization

The default BF16 KV cache favors fidelity. `--kv-cache-dtype int8` or `int4` uses less memory and can change output quality or speed. Use `rapid-mlx serve --help` for the current quantization options and defaults; the [performance flags guide](https://rapidmlx.com/docs/perf-flags.html) covers tuning.

### PFlash long-prompt compression

PFlash compresses long prompts before prefill. `--pflash auto` applies it at the configured threshold; `--pflash always` applies it to eligible prompts. It is off by default. Compression discards some prompt content, so validate results on your workload. Use `rapid-mlx serve --help` for its current tuning flags and the [performance flags guide](https://rapidmlx.com/docs/perf-flags.html) for examples.

## `rapid-mlx benchmark`

List compatible models, then run a local benchmark:

```bash
rapid-mlx benchmark catalog
rapid-mlx benchmark run qwen3.5-9b-4bit
```

Text runs use the same default acceleration profile as `serve` and accept its
supported acceleration flags. `--baseline` turns acceleration off for the
original baseline protocol. Saved results record the configuration that ran.

To compare your current Rapid Lattice settings with nearby configurations:

```bash
rapid-mlx benchmark run qwen3.5-9b-4bit --configs 4 --repetitions 3
```

`--configs` defaults to 1; choose 2–16 for a comparison. `--repetitions` is
3–10 (default 3) and applies only to comparisons. Repetitions interleave
configurations and reload the model for each measurement.

Use `rapid-mlx benchmark results` to find a run and
`rapid-mlx benchmark inspect <run-id>` to review it. Runs stay local until you
explicitly upload one with `rapid-mlx benchmark share <run-id>`.
Desktop offers the same workflow from the **Benchmark** sidebar tab.

## `rapid-mlx chat`

```bash
rapid-mlx chat
rapid-mlx chat --help
```

Type `/help` in the chat session for its interactive commands.

## `rapid-mlx launch`

```bash
rapid-mlx launch codex
rapid-mlx launch claude-code
rapid-mlx launch list
rapid-mlx launch --help
```

`launch` uses a private agent profile for supported coding agents. Run the same command after a restart. See the [agent guides](../agents/matrix.md) for each agent's path. Claude Desktop uses its [in-app Gateway](../integrations/claude-desktop.md).

## `rapid-mlx agents` and `rapid-mlx start`

These commands provide explicit agent configuration, connection tests, and foreground server control. Run `rapid-mlx agents --help` or `rapid-mlx start --help` for their current options. For the primary coding agents, use `rapid-mlx launch <agent>`.

## Optional workloads

- **Embeddings:** [embeddings guide](../guides/embeddings.md)
- **Audio:** [audio guide](../guides/audio.md)
- **Video:** [video guide](../guides/video-generation.md)
- **Typed decisions:** [System One guide](../guides/system-one.md)

## Settings and diagnostics

The [configuration reference](configuration.md) gives the setup path for server settings. Run `rapid-mlx doctor --help` and `rapid-mlx telemetry --help` for current diagnostic and privacy controls.

## `rapid-mlx top`

Watch one local `serve` or `service` server with `rapid-mlx top --port 8000`.
The view refreshes every second; press Ctrl-C to exit. `--once` prints a single
plain-text snapshot. Redirected output also takes one snapshot automatically.
Set `RAPID_MLX_API_KEY` when the server requires authentication. Unreachable
servers and authentication failures produce one clear diagnostic line;
`--once` and redirected output exit non-zero, while terminal mode keeps polling
until the server is available. HTTP 401 diagnostics name `RAPID_MLX_API_KEY`.

The monitor only reads `/v1/status`, `/v1/models/residency`, and `/metrics`.
It shows resident models and measured (or explicitly estimated) memory,
request token counts, phase, decode speed and elapsed time, queue depth,
Metal memory, and the primary engine's prefix-cache usage and hit rate.
Requests/min and input/output tokens/s are counter deltas between refreshes;
the first snapshot and counter resets show `-` until a rate is available.
Per-model KV usage, prefill percentage, and client route are unavailable on
the current monitoring endpoints. The request table omits prefill percentage
and client route; per-model KV usage is marked unavailable. Prompts, responses,
request IDs, and local checkpoint paths are never displayed. Unavailable optional
endpoints appear in the view without printing server error bodies.

## Machine-readable server state

`rapid-mlx ps --json` writes one JSON object to stdout, including when no
servers are running (`{"schema_version": 1, "servers": []}`). This is a stable
integration contract. Consumers should ignore additional fields; incompatible
changes require a new `schema_version`.

```json
{"schema_version":1,"servers":[{"pid":123,"bind_host":"192.168.1.4","port":8123,"base_url":"http://192.168.1.4:8123","model_ids":["my-model"],"auth_required":true,"ready":true,"started_at":1795000000.5,"log_path":null}]}
```

| Field | Schema version 1 |
| --- | --- |
| `pid` | Integer process ID of a discovered local CLI `serve` process |
| `bind_host` | String bind address; prefers an observed listener over `--host` (default `127.0.0.1`) |
| `port` | Integer listener port, otherwise the command-line port (default `8000`); `null` for an unresolved OS-assigned port |
| `base_url` | HTTP server root, without `/v1`; wildcard IPv4/IPv6 binds use `127.0.0.1`/`[::1]` and IPv6 literals are bracketed; `null` when the port is unknown |
| `model_ids` | Array of declared model IDs: `--served-model-name`, otherwise the requested model; empty when unknown. Does not enumerate models loaded after startup. |
| `auth_required` | Boolean from the process's `--api-key` or `RAPID_MLX_API_KEY`; `null` if its environment cannot be inspected and no key flag is present, or if serve arguments cannot be parsed completely. Unparseable argv metadata is discarded. The key is never emitted. |
| `ready` | `true` for HTTP 200 from `/health/ready`, `false` for 503, otherwise `null` (unreachable, rejected, or unavailable probe). Each probe times out after 0.25 seconds and sends no credentials, uses no environment proxies, and follows no redirects. |
| `started_at` | Unix timestamp in seconds (number), or `null` when unknown |
| `log_path` | String from `--log-file` or the process's `RAPID_MLX_LOG_FILE`, or `null` when unknown |

Discovery is a snapshot and may race with process startup or shutdown. Servers
whose process information is inaccessible may be absent. Readiness does not
imply that an authenticated inference request will succeed. JSON mode suppresses
the human table and version-staleness notice.

`rapid-mlx ls --json` is equivalent to `rapid-mlx models --cached --json` and
uses that existing cached-model payload.

A rejected HTTP Host returns 400 with the sanitized hostname and guidance to
configure `--trusted-hosts <name>`; the same message is logged at warning level.
Ports and other header content are omitted. Malformed or ambiguous hosts are
shown as `<invalid>`. Add only the intended hostname to the trusted list.
