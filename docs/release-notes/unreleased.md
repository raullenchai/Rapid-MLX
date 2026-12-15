<!-- Scratch space for the next release's notes. Rename to vX.Y.Z.md in the
     version-bump PR. See README.md in this directory. -->

## Engine & Agents

- **An option a command does not have now ends with a next step.** `rapid-mlx serve --model <name>` (and `chat`, `run`, `pull`) explains that the model is the first argument; a misspelled option such as `--prt` gets a "Did you mean `--port`?"; and every such error points at that command's own `--help`. Before, the error only repeated the top-level usage line.

## Desktop

<!-- Nothing yet. Delete this section in the version-bump PR if it is still empty. -->
