<!-- Scratch space for the next release's notes. Rename to vX.Y.Z.md in the
     version-bump PR. See README.md in this directory. -->

## Engine & Agents

- **Prefix cache disk tier (opt-in).** `--prefix-cache-disk-gb N` keeps prefix-cache entries that the cache evicts to stay within its memory budget on disk (up to N GiB) and reads them back on the next request for that conversation instead of recomputing the prompt. Entries survive restarts and crashes. It works for text serving only: a model with vision, such as `qwen3.5-4b-4bit`, needs `--no-mllm` as well, and the server warns at startup if the option has no effect. Off by default; `--disable-disk-caches` overrides it.

- **Qwen 4 answers can differ from 1.1.5 at temperature 0.** Two speedups first released in 1.1.6 round differently, so a choice between two almost equally likely tokens can go the other way. Our notes at the time did not say so. On an M3 Ultra with a 4-bit Qwen 4 35B, neither version was measurably closer to a float32 reference, and generation at 4,000 tokens of context rose from 65 to 81 tok/s. The server guide now explains [how to keep answers stable across upgrades](https://github.com/raullenchai/Rapid-MLX/blob/main/docs/guides/server.md#keeping-answers-stable-across-upgrades), including how to turn the two speedups off.

- **Much faster JSON answers from the chat endpoint.** Requests with `response_format` (`json_schema` or `json_object`) and thinking off recomputed the whole prompt every time, ran one at a time and held up other requests. They now use the prefix cache and run alongside other requests. On an M3 Ultra with a 6-bit Qwen 4 35B, requests sharing a 9,000-token system prompt went from 6.0 to 0.6 seconds each once the prompt was cached. JSON answers now stream as they are generated, and an answer cut off by `max_tokens` is returned as `length` without a hidden second attempt. With `strict: true`, a cut-off answer is still retried once and then returns a 422 error instead of a 502; a stream reports `json_schema_violation`. JSON-schema answers contain only the fields your schema declares. When a schema left out `additionalProperties`, a model that had filled every field could keep adding fields of its own until the token limit cut the JSON off. Set `"additionalProperties": true` to allow extra fields.

- **Faster 5-bit, 6-bit, 8-bit and mixed-precision Qwen 35B MoE models.** The fused expert step used to run only when every expert was 4-bit, so other builds of Qwen 3.5, 3.6 and 4 35B-A3B fell back to a slower path without saying so. On an M3 Ultra, 400-token replies from Qwen 3.6 35B 8-bit went from 103 to 122 tok/s, and from a mixed 4/5/8-bit Qwen 4 35B from 99 to 113 tok/s. The step rounds differently, so temperature-0 answers from these builds can change wording; in our check it was closer to a float32 reference than the old path on at least 98% of sampled steps. Uniform 4-bit builds are unchanged. Set `RAPID_MLX_QWEN35_AFFINE4=0` to keep the old path.

## Desktop

<!-- Nothing yet. Delete this section in the version-bump PR if it is still empty. -->

## Fixes

- Desktop web search now blocks redirects so your search provider key stays with the provider you selected.
- Desktop apps built from source and signed locally can now start their own bundled engine.
- On macOS, the desktop app and `rapid-mlx serve` now detect when another service is already using a port on all network interfaces.
- Tool calls from Qwen 3.5, Nemotron and other models that write arguments as XML no longer turn text into numbers. When a tool declares a string and the model writes an all-digit order number, `true` or `1.10`, the tool now gets that exact text. Before, the request failed with a 400, or the streamed call carried the wrong type.
- JSON answers whose whole value is a number, such as a schema of `{"type": "integer"}`, are no longer cut short after the first digit on vision models or when thinking is on.
