<!-- Draft for the next release. Rename in the version-bump PR. -->

- `rapid-mlx background stop` now returns only after the service has finished unloading, so the port is free and `background status` is accurate as soon as the command exits.
