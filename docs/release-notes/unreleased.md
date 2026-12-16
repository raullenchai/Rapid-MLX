<!-- Scratch space for the next release's notes. Rename to vX.Y.Z.md in the
     version-bump PR. See README.md in this directory. -->

## Engine & Agents

- **Concurrent prompts are no longer held back one at a time after a server has processed a prompt with a short final chunk.** The memory a prompt-processing step needs was priced from the most expensive step seen per token, and a short step costs nearly as much as a full one, so one short step multiplied the price of every later prompt (5.5 GB instead of 3.3 GB for a 2k prompt on a 15B model, and far more on larger ones) for the life of the process. The estimate is now also capped by the largest full step actually measured. (#6167)
- **An option a command does not have now ends with a next step.** `rapid-mlx serve --model <name>` (and `chat`, `run`, `pull`) explains that the model is the first argument; a misspelled option such as `--prt` gets a "Did you mean `--port`?"; and every such error points at that command's own `--help`. Before, the error only repeated the top-level usage line.
- **Long answers on looped hybrid models no longer build up gigabytes of working memory.** While generating, `adaptive-harmonic-inkling-2-mini-4bit` kept about 125 MB per token reachable for up to 64 tokens at a 9k-token context; that memory is now released every few tokens (peak 19.5 GB instead of 26.3 GB in the same run, same generation speed).
- **`qwen4-35b` generates faster by default.** Its multi-token-prediction head is no longer turned on automatically: plain decoding has since become faster than a draft-and-verify round on this model, so the old default was the slower one (M3 Ultra, 400 tokens, greedy: 88 tok/s with the head, 124 tok/s without; the same direction was reported on an M4 Max). `--spec-decode mtp` still turns it on.
- **A quantized KV cache no longer needs far more memory than the default cache while a long prompt is processed.** With `--kv-cache-dtype int8` or `int4`, attention over a prompt chunk built a score table of query heads × chunk length × context length; on models with many query heads this grew to tens of GB (`minicpm5-15b-a2.5b-4bit`, 68k tokens: about 50 GB peak, against 13 GB now) and ran out of memory at 128K on a 96 GB Mac. Long chunks are now attended a slice at a time.
- **A quantized KV cache no longer slows generation down as the conversation grows.** With `--kv-cache-dtype int8` or `int4`, every generated token copied each layer's whole packed history before attention read it, a workaround for an MLX 0.32.1 defect that MLX 0.32.5 no longer has. On MLX 0.32.5 and later the history is read in place once the runtime passes a one-time self-check: at a 33k-token context a 28-layer model generates at 58.8 tok/s instead of 52.3 (the default cache reaches 61.6). Older runtimes keep the copy. (#6118)

## Desktop

<!-- Nothing yet. Delete this section in the version-bump PR if it is still empty. -->
