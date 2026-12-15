<!-- Scratch space for the next release's notes. Rename to vX.Y.Z.md in the
     version-bump PR. See README.md in this directory. -->

## Engine & Agents

- **An option a command does not have now ends with a next step.** `rapid-mlx serve --model <name>` (and `chat`, `run`, `pull`) explains that the model is the first argument; a misspelled option such as `--prt` gets a "Did you mean `--port`?"; and every such error points at that command's own `--help`. Before, the error only repeated the top-level usage line.
- **Long answers on looped hybrid models no longer build up gigabytes of working memory.** While generating, `adaptive-harmonic-inkling-2-mini-4bit` kept about 125 MB per token reachable for up to 64 tokens at a 9k-token context; that memory is now released every few tokens (peak 19.5 GB instead of 26.3 GB in the same run, same generation speed).

## Desktop

<!-- Nothing yet. Delete this section in the version-bump PR if it is still empty. -->
