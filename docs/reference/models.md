# Supported Models

Install Rapid-MLX on an Apple Silicon Mac and restart Terminal. Ask the CLI which models fit this Mac:

```bash
curl -fsSL https://rapidmlx.com/install.sh | bash
# Restart Terminal, then:
rapid-mlx recipe
rapid-mlx models
```

Use `rapid-mlx info <alias>` for one model's memory needs, capabilities, and runtime profile. The [model catalog](https://rapidmlx.com/docs/aliases.html) is the current long-form list. An alias in the installed registry is the source for a runnable model name.

The pinned October 2026 additions are `nanbeige4.3-33b-4bit` (32 GB minimum),
`spark-x2.6-4b-4bit` (16 GB, text input through the `[vision]` runtime),
and `sage-a1.5-4bit` (48 GB, including image input). Each supports chat and
tool calls. The [qualification record](../engineering/performance/2026-10-25-trending-models.md)
lists the immutable revisions, measured memory, and serving checks. MiniMax
M3.1 Flash's available MLX conversions require at least 320 GB by weight
footprint and are not in this catalog.

`ornith-1.5-122b-a10b-4bit` adds the publisher’s pinned 122B hybrid MoE
checkpoint with a 96 GB memory floor and a 69.6 GB download. It uses the
`[vision]` runtime for text serving; image input is not qualified. Chat,
streaming, named XML tools, and thinking on/off use the existing parsers.
The [October 27 qualification record](../engineering/performance/2026-10-27-trending-models.md)
records the serving evidence for that checkpoint.

## Muse Glimmer 1.5

Meta's Apache-2.0 Muse Glimmer 1.5 30B is available in the CLI and Desktop as
`muse-glimmer-1.5-30b-4bit`. The pinned 4-bit checkpoint downloads about
19.5 GB and requires at least 24 GB of unified memory. It supports text chat,
separate reasoning output, and streaming and non-streaming function calls. It
also reads pictures on Macs with 32 GB or more when the `vision` extra is
installed. The picture weights take about 4 GB; smaller Macs start in text mode,
and `--no-mllm` selects text mode anywhere.

```bash
rapid-mlx serve muse-glimmer-1.5-30b-4bit
```

The alias defaults to `low` reasoning effort for quick replies. For harder problems send `reasoning_effort` (`medium`, `high` or `xhigh`) per request, or pass `--default-reasoning-effort` at startup.

To opt in to DFlash, add `--speculative-config '{"method":"dflash"}'`.
The pinned draft model adds about 5.5 GB to the download. A server started this
way accepts text only.

## Text and vision

LFM3 1.7B handles text, and LFM3-VL 2B accepts images as well as text.
Both are available in Desktop with pinned 4-bit and 8-bit checkpoints.
The 4-bit downloads are about 0.99 GB for text and 1.61 GB for vision.
Both have an 8 GB system memory requirement.

```bash
rapid-mlx serve lfm3-1.7b-4bit
# Or, for image understanding:
rapid-mlx serve lfm3-vl-2b-4bit
```

Use `lfm3-1.7b-8bit` or `lfm3-vl-2b-8bit` for the 8-bit checkpoints.
Send images using the [multimodal request format](../guides/multimodal.md).

Ternary Bonsai 2.5 27B (`bonsai2.5-27b-2bit`) is a 2-bit build that accepts
images as well as text and downloads about 8.9 GB. It replaces the weights of
`bonsai2-27b-2bit` and keeps the same named XML tool format, thinking controls
and sampling defaults. The optional draft head published with the model is not
used yet.

```bash
rapid-mlx serve bonsai2.5-27b-2bit
```

### Open an existing checkpoint in Desktop

In **Settings → Models**, choose **Open existing checkpoint…** to select one
existing chat checkpoint directory directly. This is separate from **Models
folder**, which controls managed downloads. Files stay in place: opening and
removing a reference never copies or deletes checkpoint weights.

The installed engine checks the directory offline using its existing completeness
and chat compatibility rules. It needs complete MLX-compatible weights, supported
architecture, tokenizer vocabulary and a chat template. GGUF and unsupported
checkpoint formats are rejected. Inspection reads metadata and file information;
it does not run checkpoint-provided Python or start inference.

Up to 32 canonical directory references are retained. Paths with spaces work;
different directories sharing a basename keep distinct launch identities, and
their complete paths are shown. A checkpoint already discovered by the engine
reuses its existing catalog entry and ownership. Newly opened external checkpoints
are read-only in the model list. **Remove reference** only forgets that reference;
an independently discovered model may remain visible.

References are checked again when the catalog loads. A missing, incomplete or
now-unsupported directory is not offered for chat and never falls back to a Hub
download. Its reference can still be removed. New external directories with links
escaping the selected directory are rejected; existing discovered checkpoints use
the engine's established cache read boundaries. An older engine without inspection
support reports an update requirement instead of adding an unverified model.

For an offline command-line inspection, use:

```bash
rapid-mlx models --inspect-local "/path/to/checkpoint with spaces" --json
```

The opt-in result has `schema: 1` and a `local_checkpoints` array with one result
per requested directory. A rejected result has `ready: false` and a typed `reason`.
The flag may be repeated for up to 32 directories and requires `--json`; it cannot
be combined with `--cached`, `--search` or `--modality`. Ordinary `models --json`
and existing collection-root discovery retain their behavior.

Run `rapid-mlx models --all` to browse current text and vision aliases. Start a recommended text model with `rapid-mlx chat` or `rapid-mlx serve <alias>`. For images in a request, follow the [multimodal guide](../guides/multimodal.md).

## DeepSeek V4.1 Flash 1017

`deepseek-v41-flash-1017` is an experimental text-only model for a 256 GB Apple Silicon Mac. The CLI refuses to load it below 224 GiB unified memory. It serves greedy OpenAI chat with an 8,192-token input limit and a 4,096-token output limit; tool calling is not qualified. The alias uses the current pinned GPTQ weights. Check its requirements before downloading:

```bash
rapid-mlx info deepseek-v41-flash-1017
rapid-mlx serve deepseek-v41-flash-1017
```

The default serves one request at a time. For concurrent requests, pass `--dsv41-lanes 2`, `4`, or `8` to `rapid-mlx serve`; this turns drafting off. `--dsv41-lanes 1` (the default) or `--no-dsv41-lanes` keeps serial drafting. The retired `RAPID_MLX_DSV41_LANES` environment variable now causes a startup error even when set to `1` or an empty value; unset it and use the CLI option. Non-default lane counts are only supported for native DeepSeek V4.1 models; `1` and `--no-dsv41-lanes` are harmless on other serving routes. See the [0.16.6 release notes](../release-notes/v0.16.6.md) for the pinned weights and runtime details.

## DeepSeek V4.1 Flash 1214

`deepseek-v41-flash-1214` serves experimental text-only OpenAI chat on Apple
Silicon. It requires 192 GiB of unified memory and has an estimated resident
footprint of 165 GiB. The default uses serial greedy decoding with DSpark at
depth 2. The input limit is 65,536 tokens and the output limit is 4,096 tokens.
Thinking defaults to on at the official template's high effort (75). Set
`chat_template_kwargs.enable_thinking` to `false` for direct answers.
The lane supports function tools in both streaming and non-streaming chat,
including the OpenAI `tool_choice` modes and `parallel_tool_calls`.
A follow-up request that extends the previous delivered one resumes from the
longest shared prefix (in 32-token steps) instead of processing it again.
A new prompt is read at about 60–70 tokens per second on a 256 GB Mac Studio,
so a 65,536-token prompt takes about 17 minutes the first time. Follow-up turns
in the same conversation start in 1–2 seconds.

```bash
rapid-mlx pull deepseek-v41-flash-1214
rapid-mlx serve deepseek-v41-flash-1214
```

Both commands use the same pinned files: six UD-IQ2_XXS target shards, the
DSpark draft GGUF, and the official tokenizer. A complete verified cache can
serve offline. The 1214 server encodes prompts with the official 1214 text format.

## Optional checkpoint revision

A bundled `aliases.json` profile may declare `"revision": "<40 lowercase hex characters>"`.
Omitting it or using JSON `null` preserves default-branch behavior. A pin applies
to weights, config, tokenizer, cache readiness, pull, serve/chat, and mirror
fallback. Only `snapshots/<revision>` satisfies readiness; another complete
snapshot does not. A missing pin fails without switching revisions. Aliases
sharing a repository (case-insensitive) must agree, including pinned versus
unpinned entries; target qualification pins must also agree on that profile.
Pinned aliases keep their Hub identity instead of selecting an unversioned
external model directory. An explicitly selected local path remains local.
Flash 1214 can reuse a complete set of pinned files for either repository from
the default external model folders or a root listed in `RAPID_MLX_EXTRA_MODEL_ROOTS`,
using `<root>/<publisher>/<repo>/` with GGUF shards in their original subfolder or
directly in the repository folder. Rapid-MLX checks the SHA-256 digests before use
and downloads missing files only for repository groups that still need them.

Catalog and parser ship together in each Python release. Replacing a bundled
catalog with one from a newer release is unsupported: older parsers reject
unknown fields. User aliases remain version-1 string targets and never persist
catalog revision metadata. Desktop's selected-key JSON reader ignores the
optional `models --json` field; unpinned rows omit it. The atomic catalog shadow
remains unresolved and is not the authority for checkpoint selection.

## Flint

`flint-40b-a2.5b-4bit` serves Recursive's Flint (40B total / ~2.5B active MoE)
from the official MLX INT4 checkpoint with `glm47` tool calls and `qwen3`
reasoning. Enforced catalog revision: `RecursiveSI/flint-int4@3b93f9053b530488405ae9fca51d4900d6ce21f0`.
It uses dense and sparse expert layers, sliding-window 513 + full no-RoPE
layers, learned attention sinks, and an 8-bit embedding, BF16 routers, and 4-bit
attention/expert/output projections.
48 GB unified memory is recommended (weights: 22.6 GB); it runs on 36 GB,
but concurrent ~8k prefills are admitted one at a time. KV cache stays bf16:
quantized KV is refused because the quantized attention path does not support sinks.
Speculative decoding and MTP are not enabled for this alias.

For this pinned template, `chat_template_kwargs: {"enable_thinking": false}`
or `rapid-mlx serve flint-40b-a2.5b-4bit --no-thinking` prefills an empty
reasoning block before generation. Thinking-on and default prompts are unchanged.
The compatibility adjustment matches the exact validated template; custom
templates keep their own behavior, and cached tokenizer files are never modified.

Measured single-stream on M5 Max 36 GB (mlx 0.32.4, mlx-lm 0.31.3, greedy, 256 output tokens, streaming, defaults): ~1k TTFT 0.35–0.38 s / 131 tok/s / 23.6 GiB peak; ~8k TTFT 2.17–2.18 s / 118.5 tok/s / 24.9 GiB peak. See the [release notes](../release-notes/unreleased.md#highlights) for the server command and concurrency results.

## Image, video, and audio

The CLI lists these model types separately. Start from the [image-generation guide](https://rapidmlx.com/docs/models/families/image.html), [video guide](../guides/video-generation.md), or [audio guide](../guides/audio.md) for a working request. Check the selected alias with `rapid-mlx info <alias>` before downloading a large model.

## Embeddings and reranking

Use the [embeddings guide](../guides/embeddings.md) or [rerank guide](../guides/rerank.md) for the optional runtime and serving commands.

## TensorFold family profiles

The following aliases are available for qualified hardware and their matching draft paths. Use `rapid-mlx info <alias>` for requirements:

- `bonsai2-27b-tensorfold`
- `nemotron-3.5-lightning-tensorfold`
- `qwen3.8-flash-next-tensorfold`
- `gemma-4-26b-tensorfold`
- `deepseek-v4-flash-tensorfold`

The experimental `qwen3.8-27b-tensorfold` profile requires a separately
installed source runtime. Install the exact qualified revision before selecting
the profile. The commands below use the curl installer’s Python; for pip or
uv tool installs, use the Python that runs `rapid-mlx` (the runtime error prints
the exact command). Homebrew manages its own MLX environment and does not bundle
TensorFold; use a curl or Python install for these profiles. See the
[Share Compute runtime setup](../guides/share-compute.md) for details:

```bash
~/.rapid-mlx/bin/python -m pip install 'mlx>=0.32.4,<=0.32.5' 'mlx-audio==0.5.3'
~/.rapid-mlx/bin/python -m pip install --no-deps \
  'tensorfold @ git+https://github.com/ashhart/TensorFold.git@cb2ebf0540f42604e2759b2ddef497861e928248'
```

Install the pinned runtime after its dependencies. TensorFold 0.6.6 declares
`mlx<0.32.4` on macOS, so the source install uses `--no-deps`.

This dependency remains an explicit opt-in because it is not available as an
indexed wheel. The normal `rapid-mlx` package and its extras do not install it.
