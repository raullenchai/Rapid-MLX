<!-- Draft for the next release. Rename in the version-bump PR. -->

- `rapid-mlx background stop` now returns only after the service has finished unloading, so the port is free and `background status` is accurate as soon as the command exits.
- Typing a model as `name:tag` (for example `qwen3.5:4b` or `mlx-community/Qwen3.5-4B-4bit:latest`) now says that Rapid-MLX model names have no `:tag` part and suggests the corrected spelling, instead of a misleading "local model path does not exist" or an unrelated alias list.
- Anonymous usage counts now say what kind of software called the local API when the caller does not name a product: a browser, an Electron app, a native Apple app, the Vercel AI SDK, or the Bun, Deno or Dart runtime. Before, all of these were counted as "other". Still only one label from a fixed list; the User-Agent text itself never leaves the Mac.
