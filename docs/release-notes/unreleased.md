<!-- Scratch space for the next release's notes. Rename to vX.Y.Z.md in the
     version-bump PR. See README.md in this directory. -->

## Engine & Agents

- A memory-floor refusal (for example `qwen4-35b` on a 16 GB Mac) now names a curated model that fits this Mac instead of only pointing at `rapid-mlx models`.
- `rapid-mlx chat --think` now turns thinking on. Before, the flag had no effect and the model answered without thinking.
- When a model cannot use an optional mode you asked for (`--kv-cache-dtype`, `--use-paged-cache` or `--disk-stream`), the failed start now ends with the cause and the flag to remove, instead of a traceback followed by a `rapid-mlx doctor` suggestion.
- Telemetry: a finished video generation now counts as a successful request (endpoint `/v1/videos`), like chat, image and transcription requests already do. Before, an install that only generated video never recorded an active day. No new fields.

## Desktop

<!-- Nothing yet. Delete this section in the version-bump PR if it is still empty. -->
