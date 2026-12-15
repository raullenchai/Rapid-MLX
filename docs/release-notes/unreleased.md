<!-- Scratch space for the next release's notes. Rename to vX.Y.Z.md in the
     version-bump PR. See README.md in this directory. -->

## Engine & Agents

- **One clear first step in the CLI** — until an install has started a model, `rapid-mlx models`, `info`, `recipe`, `doctor`, and `--help` end with a single suggestion: `rapid-mlx chat`, which downloads the small starter model and opens a chat. After a model has run once the suggestion no longer appears, and it never shows in piped or `--json` output. `rapid-mlx pull <alias>` now ends with `Next: rapid-mlx chat <alias>` for chat models.
- **`rapid-mlx models` starts with what fits your Mac** — in a terminal, `rapid-mlx models` now shows the handful of recommended models for this Mac's memory (download size, memory used, and one command to start), the same picks `rapid-mlx recipe` uses. The full catalog table is `rapid-mlx models --all`; `--search`, `--modality`, `--json`, and piped output are unchanged. Error messages that send you to the full list now say `rapid-mlx models --all`.

## Desktop

<!-- Nothing yet. Delete this section in the version-bump PR if it is still empty. -->
