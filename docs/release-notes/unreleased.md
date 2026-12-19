<!-- Scratch space for the next release's notes. Rename to vX.Y.Z.md in the
     version-bump PR. See README.md in this directory. -->

## Engine & Agents

**Muse Glimmer 1.5 30B** — Use `muse-glimmer-1.5-30b-4bit` in the CLI or Desktop for text chat, reasoning, and tool calls on Macs with at least 24 GB of unified memory.

Muse Glimmer now keeps its thinking out of the answer when using DFlash. To enable DFlash for Glimmer 1.5, add `--speculative-config '{"method":"dflash"}'`.

**Flash 1214 memory use** — The native server keeps at most 2 GiB of spare MLX buffers. Before, this grew with prompt length (43 GiB after a 35k-token prompt on a 256 GB Mac Studio) and was never returned. Prefill speed is unchanged.

**Flash 1214 long prompts** — The input limit is now 65,536 tokens (was 8,192). A prompt that long takes about 17 minutes the first time on a 256 GB Mac Studio; follow-up turns in the same conversation reuse it and start in 1–2 seconds.

**Muse Glimmer 1.5 reasoning effort** — `reasoning_effort` (`low`, `medium`, `high`, `xhigh`) now sets the model's own reasoning level instead of capping reasoning tokens. On a short word problem, `low` used 122 tokens and `high` 513.

## Desktop

<!-- Nothing yet. Delete this section in the version-bump PR if it is still empty. -->
