<!-- Draft for the next release. Rename in the version-bump PR. -->

- `rapid-mlx background stop` now returns only after the service has finished unloading, so the port is free and `background status` is accurate as soon as the command exits.
- Typing a model as `name:tag` (for example `qwen3.5:4b` or `mlx-community/Qwen3.5-4B-4bit:latest`) now says that Rapid-MLX model names have no `:tag` part and suggests the corrected spelling, instead of a misleading "local model path does not exist" or an unrelated alias list.
