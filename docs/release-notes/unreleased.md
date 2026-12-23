<!-- Scratch space for the next release's notes. Rename to vX.Y.Z.md in the
     version-bump PR. See README.md in this directory. -->

## Engine & Agents

- **Prefix cache disk tier (opt-in).** `--prefix-cache-disk-gb N` keeps prefix-cache entries that the cache evicts to stay within its memory budget on disk (up to N GiB) and reads them back on the next request for that conversation instead of recomputing the prompt. Entries survive restarts and crashes. Off by default; `--disable-disk-caches` overrides it.

- **Qwen 4 answers can differ from 1.1.5 at temperature 0.** Two speedups first released in 1.1.6 round differently, so a choice between two almost equally likely tokens can go the other way. Our notes at the time did not say so. On an M3 Ultra with a 4-bit Qwen 4 35B, neither version was measurably closer to a float32 reference, and generation at 4,000 tokens of context rose from 65 to 81 tok/s. The server guide now explains [how to keep answers stable across upgrades](https://github.com/raullenchai/Rapid-MLX/blob/main/docs/guides/server.md#keeping-answers-stable-across-upgrades), including how to turn the two speedups off.

## Desktop

<!-- Nothing yet. Delete this section in the version-bump PR if it is still empty. -->

## Fixes

- Desktop web search now blocks redirects so your search provider key stays with the provider you selected.
- Desktop apps built from source and signed locally can now start their own bundled engine.
- On macOS, the desktop app and `rapid-mlx serve` now detect when another service is already using a port on all network interfaces.
