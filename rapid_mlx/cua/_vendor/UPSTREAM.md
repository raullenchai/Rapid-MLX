# Vendored Upstream: Freefall

- **Repository:** https://github.com/walidboulanouar/freefall
- **Version:** `0.6.0`
- **Commit:** `fa158a33c32015ba89e0bc81e23e38678ca09824`
- **License:** MIT (see `LICENSE-FREEFALL-MIT`)
- **Python directory:** `rapid_mlx/cua/_vendor/freefall/` (verbatim copy of upstream `src/freefall/`)
- **Swift directory:** `apps/rapid-mac/Vendor/Freefall/` (verbatim copy of upstream `app/Sources/FreefallCore/` and `app/Sources/FreefallClient/`)

## Integration boundary

- Rapid launches the Freefall Brain via `python -m rapid_mlx.cua.freefall_brain`,
  which prepends `rapid_mlx/cua/_vendor` to `sys.path` without colliding with
  any user-installed `freefall` package.
- Rapid connects Freefall's OpenAI-compatible provider to either:
  1. **Rapid Cloud** (`quicksilverpro.io`, ephemeral Bearer credential, e.g. `gpt-6-luna` / `claude-haiku-5-5`)
  2. **Rapid-MLX Local** (`http://127.0.0.1:{port}/v1`, resident MLX VLM such as `qwen3.5-4b-4bit` / `qwen3.5-9b-4bit` / `qwen3.5-27b-4bit`)
- Keep vendored source unmodified so upstream updates sync cleanly.
- Local patch (1): `safety/egress.py` (`_pointer_is_local`) checks `not cfg.pointer`
  before importing optional `..point` (`msgpack`), matching `server/session.py`
  and `cli.py` so `screen_local` reports accurately without `msgpack`.
- Local patch (2): `safety/egress.py` (`is_local`) recognizes `split:<done>|<other>`
  decider specs by checking both sides, so `split:structured:openai-compatible:<local>|local`
  reports `screen_local == True` on loopback MLX servers.
- Local patch (3): `DrawLayer.swift` (`NoteCard` / `AnswerCard`) displays `"Rapid"`
  in the floating desktop answer card header while retaining the MIT license in
  `Contents/Resources/Licenses/Freefall-LICENSE.txt`.
- Local patch (4): `server/session.py` honors `FREEFALL_EARLY_DONE=0` by setting
  `BrainConfig.early_done_threshold = None`. On single-GPU local MLX servers this
  avoids overlapping a second full-image VLM `early_done` call on every
  intermediate action turn (preventing 2× GPU prefill contention and KV prefix
  cache eviction) while keeping final visual `step_done` verification intact.
