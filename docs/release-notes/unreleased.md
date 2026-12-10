<!-- Draft for the next release. Rename in the version-bump PR. -->

- Fixed a 1.1.6 regression where `qwen4-35b` (Qwen4 35B with MTP speculative decoding) often stopped mid-answer with a 503 `engine_aborted` error. On 1.1.6, set `RAPID_MLX_QWEN4_FUSED_QSA_DECODE=0` before `rapid-mlx serve` to avoid it.
- `rapid-mlx background stop` now returns only after the service has finished unloading, so the port is free and `background status` is accurate as soon as the command exits.
- Typing a model as `name:tag` (for example `qwen3.5:4b` or `mlx-community/Qwen3.5-4B-4bit:latest`) now says that Rapid-MLX model names have no `:tag` part and suggests the corrected spelling, instead of a misleading "local model path does not exist" or an unrelated alias list.
- Anonymous usage counts now say what kind of software called the local API when the caller does not name a product: a browser, an Electron app, a native Apple app, the Vercel AI SDK, or the Bun, Deno or Dart runtime. Before, all of these were counted as "other". Still only one label from a fixed list; the User-Agent text itself never leaves the Mac.
- Telemetry: a failed start whose `failure_subtype` is a startup step (such as `cache_setup`) also reports `failure_exception`, the exception type from the same fixed list. No message, path or model name is read.
- A model alias typed in a different letter case (for example `Qwen4-35B`) now resolves to the alias (`qwen4-35b`) with a one-line note, where it used to stop with an unknown-alias error.
- A memory-floor refusal (for example `qwen4-35b` on a 16 GB Mac) now names a curated model that fits this Mac instead of only pointing at `rapid-mlx models`.
