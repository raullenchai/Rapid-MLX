<!-- Scratch space for the next release's notes. Rename to vX.Y.Z.md in the
     version-bump PR. See README.md in this directory. -->

## Engine & Agents

**Qwen4 prefill on MLX 0.32.4.** MLX 0.32.4's fast prefill kernel gives wrong results, which made Qwen4 answers on long prompts worse in the Desktop app (which ships 0.32.4). Qwen4 now uses the standard prefill on MLX older than 0.32.5, at the same speed; the fast path stays on for 0.32.5 and later.

**Muse Glimmer 1.5 30B** — Use `muse-glimmer-1.5-30b-4bit` in the CLI or Desktop for text chat, reasoning, and tool calls on Macs with at least 24 GB of unified memory.

Muse Glimmer now keeps its thinking out of the answer when using DFlash. To enable DFlash for Glimmer 1.5, add `--speculative-config '{"method":"dflash"}'`.

**Flash 1214 memory use** — The native server keeps at most 2 GiB of spare MLX buffers. Before, this grew with prompt length (43 GiB after a 35k-token prompt on a 256 GB Mac Studio) and was never returned. Prefill speed is unchanged.

**Flash 1214 long prompts** — The input limit is now 65,536 tokens (was 8,192). A prompt that long takes about 17 minutes the first time on a 256 GB Mac Studio; follow-up turns in the same conversation reuse it and start in 1–2 seconds.

**Muse Glimmer 1.5 reasoning effort** — `reasoning_effort` (`low`, `medium`, `high`, `xhigh`) now sets the model's own reasoning level instead of capping reasoning tokens. On a short word problem, `low` used 122 tokens and `high` 513.

**Muse Glimmer 1.5 answers faster by default** — The catalog alias now thinks at `low` instead of the model's maximum. On a Mac Studio a greeting went from 19 s to a few seconds, and a 200-word explanation from over a minute to about 20 s. For harder problems send `reasoning_effort` (`medium`, `high` or `xhigh`) per request, or pass `--default-reasoning-effort` at startup.

## Desktop

<!-- Nothing yet. Delete this section in the version-bump PR if it is still empty. -->
