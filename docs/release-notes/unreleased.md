<!-- Scratch space for the next release's notes. Rename to vX.Y.Z.md in the
     version-bump PR. See README.md in this directory. -->

## Engine & Agents

- Requests served by the speculative-decoding servers (native MTP, DFlash, DDTree) now count toward anonymous active-day telemetry, like the main server.
- A memory-floor refusal (for example `qwen4-35b` on a 16 GB Mac) now names a curated model that fits this Mac instead of only pointing at `rapid-mlx models`.
- `rapid-mlx chat --think` now turns thinking on. Before, the flag had no effect and the model answered without thinking.
- When a model cannot use an optional mode you asked for (`--kv-cache-dtype`, `--use-paged-cache` or `--disk-stream`), the failed start now ends with the cause and the flag to remove, instead of a traceback followed by a `rapid-mlx doctor` suggestion.
- The `Connect:` list printed when `rapid-mlx serve` is ready now starts with `rapid-mlx chat --base-url …`, so you can send a first message to the running server from a second terminal without installing an SDK or an agent.
- Serving a model from a plain local folder now picks the right tool-call and thinking parsers when the folder's `config.json` names a model architecture from the catalog (for example MiniCPM5 MoE), instead of leaving them off. Flags you pass still win, and architectures whose catalog entries disagree are left alone.
- Telemetry: a finished video generation now counts as a successful request (endpoint `/v1/videos`), like chat, image and transcription requests already do. Before, an install that only generated video never recorded an active day. No new fields.
- With telemetry turned off, a start that already explained its own failure (for example a port that is in use) no longer ends with an extra generic "run `rapid-mlx doctor`" line.
- `rapid-mlx chat --base-url …` (or `--port …`) without a model no longer prints an `Alias:` line for the starter model; it only reports the model the running server serves.

## Desktop

<!-- Nothing yet. Delete this section in the version-bump PR if it is still empty. -->
