# Releasing rapid-mlx

This page documents the **end-to-end release flow** and the **safety nets** that catch the common failure modes.

> **Canonical sources.** The release flow itself is canonically documented in
> [`RELEASE.md`](../../RELEASE.md) at the repo root, and the PR-validation
> pipeline in [`scripts/pr_validate/README.md`](../../scripts/pr_validate/README.md).
> This page adds operational detail; where it disagrees with those files, they win.

For the final gate that validates the exact wheel through real models, agents,
and SDK/framework clients, see [Release artifact acceptance](release-artifact-acceptance.md).

## Quick reference

| Trigger | What happens automatically |
|---|---|
| Merge a bump PR (squash subject `chore: bump version to X.Y.Z`) to `main` | `auto-release.yml` runs `detect` → in parallel, **exact-SHA ordinary CI** (`tests` + `desktop-tests`), **`tier1-agent-gate`**, and the **signed Desktop candidate gate** → **`release-prep`** (prints the exact SHA, live `main` head, and release-blocker evidence) → a **visible approval wait** at the protected `rapid-mac-tag` environment → after a reviewer approves, it tags `vX.Y.Z` + the Desktop tag and creates the GitHub Release, crediting every merged PR author other than the repository owner. No green gate, no release; no reviewer approval, no tag. |
| GitHub Release published | `publish.yml` builds sdist + wheel → PyPI publish (Homebrew follows via homebrew-core autobump — see step 5 below; `publish.yml` itself has no Homebrew step) |
| PR changes the `pyproject.toml` `version` line outside a dedicated bump PR | `version-check.yml` **fails** — version may only change in a PR titled `chore: bump version to X.Y.Z` (the `version-bump` label authorizes the change but still requires that release-shaped title; the `skip-version-bump` label is the escape hatch for corrections) |

## Cutting a release

The full path from "I want to release" to "users on `brew upgrade` see the new version":

1. **Run the clean-room install smoke** (mandatory, ~30s):

   ```bash
   make release-smoke
   ```

   Builds the wheel from the working tree and installs it into a fresh
   venv with only PyPI deps, then imports every module the published
   entrypoints would import (`rapid_mlx`, `rapid_mlx.scheduler`,
   `rapid_mlx.server`, `rapid_mlx.cli`). Catches import failures caused by
   a dependency mismatch between a development environment and
   the published wheel. **Do not push a version bump commit if this fails**.
   Inspect the failing import and dependency versions first.

   Post-tag verification: `python3 scripts/release_smoke.py --version X.Y.Z`
   re-runs the gate against the wheel actually published to PyPI.

2. **Bump `pyproject.toml` in a dedicated bump PR** — change `version = "X.Y.Z"` to `X.Y.(Z+1)` (or minor / major as appropriate). A release candidate uses `X.Y.Z-rcN`, beginning at `rc1`; RCs publish as GitHub/PyPI prereleases and immutable desktop artifacts, but deliberately do not replace the stable desktop updater feed. Never push the bump directly to `main`: `version-check.yml` only accepts a `version`-line change in a PR titled `chore: bump version to X.Y.Z` or `chore: bump version to X.Y.Z-rcN` (see "Safety nets" below), and direct pushes to `main` are against repo convention anyway.

   ```bash
   # Replace X.Y.Z with the release version.
   git checkout -b chore/bump-X.Y.Z main
   # Edit pyproject.toml: set version = "X.Y.Z"
   git add pyproject.toml
   git commit -m "chore: bump version to X.Y.Z"
   git push origin chore/bump-X.Y.Z
   gh pr create --repo raullenchai/Rapid-MLX --base main \
     --title "chore: bump version to X.Y.Z" --body "Release X.Y.Z."
   # Dispatch release-preflight.yml for this PR and its exact head, and wait for green.
   # Put its run URL in the PR body as: Release-Preflight: <url>
   # Run or re-run the version-bump guard; it reads the current PR body live.
   # After CI is green, merge with the exact canonical
   # subject. PF-1 requires the bump-PR title to be exactly "chore: bump version to
   # X.Y.Z" (no suffix); passing --subject keeps the merged commit subject equally
   # clean. The post-merge detect step also accepts GitHub's default "(#NN)"
   # squash suffix.
   gh pr merge <PR#> --repo raullenchai/Rapid-MLX --squash \
     --subject "chore: bump version to X.Y.Z" --delete-branch
   ```

   While you're in this PR, also roll the release notes:
   `git mv docs/release-notes/unreleased.md docs/release-notes/vX.Y.Z.md`,
   tidy the prose, and recreate an empty `unreleased.md`. The versioned notes
   file is required by the release gate. See `docs/release-notes/README.md`.

3. **`auto-release.yml` fires** — the jobs run in this order; automation proceeds automatically up to a visible **approval wait** at the protected `rapid-mac-tag` gate, then resumes after a human approves:

   Approval order and API commands: [Bump PR order](../../RELEASE.md#bump-pr-order-do-these-in-sequence).

   1. **`detect`** (GitHub-hosted, ~2s) — verifies the commit subject matches the bump regex, `pyproject.toml` agrees, and the tag doesn't already exist. Non-bump pushes stop here.
   2. **`release-final-ci`** (GitHub-hosted coordinator, starts in parallel) — waits for the ordinary `ci.yml::tests` and `rapid-mac-ci.yml::desktop-tests` aggregate jobs from the same immutable release SHA. A newer active retry waits; a cancelled duplicate does not hide earlier valid evidence; missing, malformed, red, or cancellation-only evidence fails closed. Force releases do not bypass this gate.
   3. **`tier1-agent-gate`** (self-hosted Apple-Silicon "Studio", ~10min) — builds the exact release source into a fresh venv and runs `tests/integrations/agent_smoke.sh`: boots `rapid-mlx serve` and drives the five Tier-1 agents through a real end-to-end edit, plus the output-coherence golden and a decode-throughput check on the same warm serve. The `release` jobs `needs` this gate — **the release cannot tag or publish until it passes.** See [`RELEASE.md`](../../RELEASE.md) for gate failure triage and the Studio-down break-glass path.
   4. **`desktop-candidate-gate`** (macos-15, runs in parallel with the Tier-1 and final-CI gates) — builds/signs/notarises/DMG-validates the desktop app at the **exact release commit** and produces a Desktop manifest. **A desktop RC tag may only be claimed at this validated candidate SHA** (#2301); it cannot precede the validated artifact commit.
   5. **`release-prep`** (pre-approval evidence, no environment) — resolves the release commit, verifies all three parallel gates and the accepted candidate SHA, verifies the **live `main` head** still equals it, gathers **live release-blocker evidence** against the per-version waiver file, prints all of it, and uploads the evidence. This is the exact identity a reviewer approves.
   6. **`release`** (environment-gated **`rapid-mac-tag`**) — a human approves the exact printed SHA, then it re-queries the live blocker set, live `main` head, and latest ordinary-CI facades at that SHA (TOCTOU) before claiming the desktop tag. `tag_desktop_app.sh` refuses `RELEASE_SHA != ACCEPTED_SHA`.
   7. **Tagged Desktop publish** — the `rapid-mac-v*` tag triggers `rapid-mac-release.yml`, which re-runs the SAME shared `desktop-releasable` validation contract on the tagged commit, re-verifies the tag binding BEFORE uploading, then publishes the DMG + Sparkle appcast/latest.json. The environment-gated release job waits for the exact tagged run to succeed, the canonical non-empty DMG to exist, and the tag to re-resolve to the accepted SHA. A same-SHA tag no-op alone is not publication evidence.
   8. **Engine release** — only after that Desktop publication evidence passes, tags `vX.Y.Z`, builds the release notes via `scripts/build_release_notes.sh` (curated `docs/release-notes/vX.Y.Z.md` if present, plus the commit list for `<nearest ancestor tag>..<release commit>`), adds a linked **Community contributors** entry for every merged PR author other than the repository owner, and creates tag + GitHub Release **at that same commit**. Missing/failed Desktop evidence, timeout, API/auth failure or SHA mismatch fails closed; recover by rerunning/dispatching the exact immutable Desktop tag workflow and rerunning auto-release, never by moving the tag.

4. **`publish.yml` fires on `release: published`** (~3min) — builds sdist + wheel, uploads to PyPI (via the `pypi` deployment environment).

5. **Homebrew (homebrew/core) — post-release check** — `rapid-mlx` is on Homebrew's autobump list. BrewTestBot runs about every 3 hours and opens the `rapid-mlx X.Y.Z` PR, but homebrew/core's 1-day release cooldown means the PR cannot appear until about 24 hours after the PyPI upload. Bottles then build and a maintainer merges the PR. The official installer gets the release immediately; Homebrew users wait for the cooldown, bottling, and review.

   At about **6 hours** after release, confirm the autobump log shows `rapid-mlx` in "release cooldown" or a bump PR exists. If the log reports an error for `rapid-mlx`, note it and use the manual fallback once the release is at least 24 hours old. At about **36 hours**, if the `rapid-mlx X.Y.Z` PR does not exist, check the autobump log for the reason and use the fallback. Track the PR to merge.

   ```sh
   brew info --json=v2 rapid-mlx | jq -r '.formulae[0].versions.stable'
   gh pr list -R Homebrew/homebrew-core --search "rapid-mlx in:title" --state all
   gh run list -R Homebrew/homebrew-core --workflow autobump.yml --limit 3
   gh run view <id> -R Homebrew/homebrew-core --log | grep -A4 rapid-mlx
   ```

   A "release cooldown" log line is expected during the first day. The formula file can also be checked on GitHub. `brew bump-formula-pr` refuses autobumped formulae. Use this fallback when autobump errored or the PR is missing at about 36 hours, and never before the release is 24 hours old: in a homebrew/core checkout, update `url` and `sha256` in `Formula/r/rapid-mlx.rb` to the new PyPI sdist, then run:

   ```sh
   brew update-python-resources rapid-mlx
   HOMEBREW_NO_INSTALL_FROM_API=1 brew install --build-from-source rapid-mlx
   brew test rapid-mlx
   brew audit --strict --online rapid-mlx
   brew style rapid-mlx
   ```

   `brew update-python-resources` refuses a main package uploaded less than a day ago; `--ignore-main-package-cooldown` is rejected for official taps. Open a PR titled `rapid-mlx X.Y.Z` explaining why autobump did not handle it.

6. **Verify**: once the core bump merges, `brew update && brew upgrade rapid-mlx` pulls in the new version.

## Safety nets

### `version-check.yml` — forbid stray version bumps at PR time

The guardrail (G4): change the `pyproject.toml` `version` line only in a dedicated bump PR.

Runs on PRs that modify `pyproject.toml` (so any version-line edit is always checked, whoever makes it). The decision:

- **A non-bump PR that changes the `version` line** → **FAIL** (loud) with the G4 message.
- **A dedicated bump PR that changes the `version` line** → **PASS**, plus a sanity check that the new version is well-formed `X.Y.Z` (no leading-zero components) and strictly greater than base.
- **A PR that does not touch the `version` line** → **PASS** (nothing to guard).

A "bump PR" has the canonical title `chore: bump version to X.Y.Z` or a `version-bump` label. The title's version must match `pyproject.toml`. An increasing release bump also needs the release-subject title so the merged commit starts the publish workflow. Keep the PR title free of a `(#NN)` suffix; only the post-merge detector tolerates that suffix. See "Squash suffix" below.

The `skip-version-bump` escape hatch is validated differently: because it's meant for deliberate corrections (which may be a **rollback**), it only checks that the version is well-formed and actually changed — it does **not** enforce strictly-increasing.

The `skip-version-bump` label allows a maintainer to correct the `version` line outside a titled bump PR, such as a rollback. For a release, title the PR `chore: bump version to X.Y.Z`.

### `_version_check.py` — warn end users on stale local installs

`rapid-mlx models` (and any other entrypoint that calls `print_staleness_warning_if_any()`) prints a one-line warning when:
- the latest GitHub release is newer than the installed version by any amount (patch, minor, or major)
- and stderr is a TTY for ordinary interactive commands (no nag in pipes)
- and `RAPID_MLX_DISABLE_VERSION_CHECK` isn't set
- and the command isn't running with `CI` set

Text and audio `rapid-mlx serve` processes also emit this passive notice to
non-TTY startup logs so launchd and other daemon operators can see that an
update is available. The explicit `RAPID_MLX_DISABLE_VERSION_CHECK` and `CI`
opt-outs still apply. Current or development versions ahead of the latest
release remain silent.

Cache: `~/.cache/rapid-mlx/version_check.json` (24h TTL). Network timeout: 2s. **Fail-silent on every error path** — staleness warnings must never break the CLI. See `tests/test_version_check.py` for the contract.

## Adding a new model

If your PR adds a model alias or profile, it ships **without** a version bump — the version-check guard now *forbids* a stray bump in a non-bump PR. The release is cut later in a dedicated bump PR (batch-then-cut SOP). The flow:

1. Add the entry to `rapid_mlx/aliases.json` and (if it has non-default capabilities) to `rapid_mlx/model_auto_config.py`.
2. Add tests as appropriate.
3. Optional but recommended: run the eligibility bench (see [issue #269](https://github.com/raullenchai/Rapid-MLX/issues/269)) and paste tier classification into the `ModelConfig` entry.
4. Merge the alias PR with **no** version change. When you're ready to release, cut a dedicated `chore: bump version to X.Y.Z` PR (see [Cutting a release](#cutting-a-release)) — that bump commit triggers the auto-release pipeline and ships the batched aliases.

## Manual override paths

Sometimes the auto pipeline isn't right. Escape hatches:

- **Change the version outside a titled bump PR** (rare — e.g. a revert-then-re-bump correction): add the `skip-version-bump` label. This is the escape hatch that lets `version-check.yml` accept a `version` change in a PR whose title isn't `chore: bump version to X.Y.Z`.
- **Disable the staleness warning system-wide**: set `RAPID_MLX_DISABLE_VERSION_CHECK=1` in your shell profile.
- **Re-trigger a release** (e.g. PyPI publish failed mid-pipeline): create the GitHub Release manually from the existing tag — `publish.yml` will re-fire.
- **Skip auto-release entirely** (e.g. you want to change the version but not publish yet): use a non-release commit subject (`chore: prep 0.6.17` instead of `chore: bump version to 0.6.17`) so `auto-release.yml` doesn't fire — **and add the `skip-version-bump` label**, because `version-check.yml` will otherwise reject a version change under a non-release title. (A non-release title without the label is exactly the stray-bump case the guard blocks.)

## Release commit message format

`auto-release.yml` is intentionally strict about the **canonical** subject — the same shape the bump PR is created with:

```
chore: bump version to X.Y.Z
```

— where `X.Y.Z` is three numeric components matching the new `pyproject.toml` version. Anything else (extra words, different prefix, dev suffixes) is silently ignored.

> **Two checks, two strictness levels.** The bump-PR **title** is checked strictly pre-merge by **PF-1** (`release-preflight.yml`, via `scripts/validate_release_subject.py`): it must be exactly `chore: bump version to X.Y.Z[-rcN]`, no `(#NN)` suffix — the canonical subject is kept clean. The **post-merge** detect step in `auto-release.yml` is deliberately **tolerant**: it runs the subject through `release_version.py subject --allow-pr-suffix`, to accept GitHub's default `(#NN)` squash suffix. In short: title stays canonical (PF-1), merged subject tolerates the squash suffix (detect).
>
> To keep the merged subject canonical too, pass `--subject`:
>
> ```bash
> gh pr merge <PR#> --repo raullenchai/Rapid-MLX --squash \
>   --subject "chore: bump version to X.Y.Z" --delete-branch
> ```

## Pre-release validation gauntlet

### One-release frozen source mode (0.16.0 only)

The normal production route remains `main`. For the frozen 0.16.0 release only,
the same full release workflow also accepts the exact
`release/0.16.0` branch when its history descends linearly from
`837d6d6234936f6886caf1edff9f5d01eaee1330` and contains only the reviewed
release-policy and version-metadata paths. The version bump PR must target the
current head of that branch and contain exactly one commit. Preflight and the
production workflow re-read the live branch before the approval boundary and
again immediately before tagging; any drift stops the release.

Before using this route, add an exact `release/0.16.0` branch deployment policy
to the `rapid-mac-tag` protected environment. Keep the existing exact `main`
policy, sole required reviewer, `prevent_self_review=false`, and
`can_admins_bypass=false`. Do not use a wildcard. The checker requires exactly
those two branch policies during this release. Remove the added branch policy
after the published release and rollback checks are complete, restoring the
normal main-only environment contract.

Main preflight, tag claim and post-DMG recovery accept the exact approved
inventory both before and after that cleanup. They do not infer authorization
from arbitrary live branch names; extra policies, wildcard replacements and
weakened reviewer rules still fail. The frozen route itself requires both
policies. This compatibility does not authorize another frozen version.

After the frozen bump PR and `release-preflight.yml` complete successfully,
dispatch `auto-release.yml` from `release/0.16.0` with only
`frozen_release_version=0.16.0`. This mode does not accept `force_version`,
`retry_version`, or `dry_run`, and it retains Tier-1, signed candidate, full CI,
release-evidence, notarization, and protected approval gates.

### The boundary

Every gate falls on one side of a single hard rule: **does the gate require running model inference (`rapid-mlx serve` + a real model load)?**

- **No** → CI runs it automatically (every PR or every bump PR)
- **Yes** → M3 local, manually, before pushing the bump commit

This is the rule. No exceptions. CI doesn't fake-inference with a tiny model on macOS-14's 7GB — the perf numbers would be meaningless and the structural coverage no better than unit tests. M3 doesn't re-run gates CI can run cleanly — those are cheap-and-cheerful in the cloud.

### Gate table

| # | Gate | Side | Where it runs | Catches |
|---|---|---|---|---|
| G0 | Output-coherence gate — manifest-driven family sweep, then the gauntlet model; deterministic golden answers block and the garbage detector is advisory | **M3** | `make release-check-m3` | garbage / coherent-but-wrong generation the perf/import/unit gates all miss (#1234 / #1247) |
| G1 | Build wheel + sdist, then clean-room install + import both | CI | `release-preflight.yml` (macOS-14) | dev mlx symbol drift (#408), incomplete source distribution |
| G2 | Codex review × 2 rounds | local | maintainer machine | every PR-author bug class |
| G3 | CLI ↔ Config fidelity audit | CI | `ci.yml` lint (ubuntu) | silent CLI flag drop (#400) |
| G4 | unit suite (≈16.6k tests) | CI | `ci.yml` test-matrix (linux) + test-apple-silicon (macOS-14) | parser/router regressions |
| G5 | `make stress` — 8 scenarios | **M3** | `make release-check-m3` | concurrent-batching regressions |
| G6 | Live-server fix-path repro | **M3** | `make release-check-m3` | fix doesn't ship to user-visible path |
| G7 | SDK integration (anthropic / pydantic_ai / smolagents) | **M3** | `make release-check-m3` | router-level breakage unit tests miss |
| G7b | Agent harness layer — Part A: `rapid-mlx bench <model> --tier harness` (single command, sweeps codex/opencode/hermes/aider/langchain Chat Completions); Part B: `/v1/responses` curl + SSE probe | **M3** | `make release-check-m3` | live-server harness regressions on Chat Completions (OpenCode tool-call parser, Hermes 62-tool stress, Codex profile shape, Aider streaming/text-edit format, LangChain 6-test suite incl. structured output) + Codex-only `/v1/responses` route regressions (the `AgentTestRunner` only knows Chat Completions, so the shim needs its own probe) |
| G8a | Parser microbench (×10k iters) | CI | `ci.yml` test-apple-silicon (macOS-14; Linux reports only) | >10× parser regression |
| G8b | Decode-throughput perf gate — measures the warm gauntlet server's decode tok/s and enforces the reviewed floor in [`harness/perf_floors.json`](../../harness/perf_floors.json) (advisory until a floor for `MODEL` is committed) | **M3** | `make release-check-m3` | KV-cache / hot-path decode regressions |
| G9 | 10-sequential latency | **M3** | `make release-check-m3` | tok/s stability degradation |
| G10 | MLX upstream cross-chip-family audit | CI | `release-preflight.yml` advisory (macOS-14) | M5-style #404 landmines |
| G11 | Auto-routing escape-hatch registry | CI | `release-preflight.yml` (macOS-14) + ci.yml test-apple-silicon | silent auto-detection failures (#393/#400/#404) |
| PF-1 | Auto-release bump-PR title regex pre-check (canonical subject, no suffix) | CI | `release-preflight.yml` (ubuntu) | a bump PR whose title isn't the clean release subject (the post-merge detect step separately tolerates the `(#NN)` squash suffix) |
| PF-2 | Release workflow secret + var presence | CI | `release-preflight.yml` (ubuntu) | a credential the tag run needs but nobody configured (#1851) |
| PF-3 | `rapid-mac-tag` environment read-back | CI | `release-preflight.yml` (ubuntu) | the production tag approval environment is missing or no longer protected (a workflow reference auto-creates an *unprotected* one — not an approval gate) |
| PF-4 | Live main-head + blocker evidence at candidate time | CI | `auto-release.yml::release-prep` | an RC tag claimed at a validated candidate that is no longer the live `main` head, or with an unresolved/recently-changed release blocker (#2301) |

### CI coverage — what runs without you lifting a finger

**Every PR** → `pr-validate.yml` runs the `pr_validate` pipeline (8 of the 11 steps; `stress_e2e_bench` and `full_unit` skipped because both need MLX/a live server which ubuntu-latest can't provide, and `codex_review` is disabled by the workflow's `PR_VALIDATE_NO_CODEX=1`). The scorecard is posted as a PR comment so contributor + maintainer see the verdict without leaving the PR page. The skipped pair is covered on M3 by `make release-check-m3` at release time.

**Every bump PR** (title matches `chore: bump version to X.Y.Z`) → `release-preflight.yml` adds PF-1, PF-2, G1, G10 (advisory), G11. The `preflight-summary` job aggregates them so the bump PR has a single required check.

PF-2 derives its required set from `rapid-mac-release.yml` itself rather than a list maintained here, so a step that starts needing a new secret extends the gate without anyone remembering to. It is skipped on fork PRs, where Actions withholds secrets by design.

PF-2 then probes the Cloudflare credentials, because presence is not validity — an expired or revoked token is a non-empty string and passes every presence check. Only an authoritative "this token is not active" blocks: every valid token can call `/user/tokens/verify` regardless of its permissions, so that answer cannot false-block. The R2 bucket and zone lookups are advisory, because the release needs R2 *write* and *cache purge* and neither implies the read permission those lookups use — a token scoped to exactly what the release needs can legitimately be denied them. Cache-purge permission itself is left unproven: there is no dry run, and exercising it on every bump PR to prove it works is a worse trade than not knowing. Transport errors and 5xx are advisory everywhere, so a Cloudflare blip cannot block a release.

**Every PR + push to main** → `ci.yml` runs lint (ruff + audit + mandatory
GHA SHA-pin check + parser microbench) + test-matrix (linux curated) +
test-apple-silicon (macOS-14 mlx-importing tests).

### M3 local — one command before pushing the bump commit

```bash
make release-check-m3              # uses MODEL=qwen3.5-9b-4bit (default)
MODEL=qwen3.6-27b-4bit make release-check-m3   # override
```

Wrapped by [`scripts/release_check_m3.sh`](../../scripts/release_check_m3.sh). Before booting a model it audits that every selectable `pr_validate` benchmark candidate has a valid committed baseline and surfaces baselines older than the latest release. It then runs **G0a**, booting each family representative from [`scripts/release_fleet.json`](../../scripts/release_fleet.json) in turn. Next it boots the requested `MODEL` on port 8000 and runs **G0b** against that exact model, followed by G5 (stress), G7 (anthropic + pydantic_ai + smolagents), G7b (agent harness layer: a single `rapid-mlx bench <model> --tier harness` sweep across codex / opencode / hermes / aider / langchain), G6 (parallel-tool-call cap repro), G9 (10-seq latency), G8 (parser microbench), and G8b (decode-throughput perf gate — enforces the reviewed floor in [`harness/perf_floors.json`](../../harness/perf_floors.json) when present, advisory otherwise). Servers are killed between models and on exit.

The G0a fleet covers these architecture classes: small dense (Qwen 3.5 4B), hybrid MoE (Qwen 3.5 35B, and Qwen4 35B with its MTP head), large dense (Qwen 3.6), large MoE (gpt-oss), and multimodal (Gemma 4). If `mlx`, `mlx-lm`, `mlx-vlm`, or `mlx-audio` changed since the previous release tag, the script automatically selects the `toolchain` scope and adds the Ultra-only Hy3 path. This works both before and after the candidate commit is tagged. A shallow checkout with no discoverable tag keeps the normal release scope; pass a base ref explicitly when toolchain comparison is required. To compare against a different release base, set `RELEASE_FLEET_BASE_REF`:

```bash
RELEASE_FLEET_BASE_REF="$(git describe --tags --match 'v[0-9]*' --abbrev=0 HEAD^)" make release-check-m3
```

After the golden answers, the coherence gate asks each model six questions that need an answer of about 120 words, one after another, and blocks unless every one returns HTTP 200 with visible text (for a reasoning-distill family, which may spend the whole budget thinking, only the status counts). Golden answers are a single word, so on their own they finish before a fault in sustained decoding shows: the 1.1.6 Qwen4 MTP regression (#6139) passed all six golden cases while most long answers were cut off with a 503.

A family may set `"reasoning_distill": true` in `scripts/release_fleet.json` (defaults to false) to mark a reasoning-distill family such as DeepSeek-R1. Such families participate in the G0a coherence sweep like any other, but the sweep boots them with `--thinking` (instead of `--no-thinking`) and passes `--reasoning-distill` to the coherence gate, which serves them with a larger token budget and scores the concluded (post-reasoning) answer against the golden token rather than the raw visible text (issue #1323).

For focused diagnosis only, `scripts/coherence_sweep.sh` still accepts explicit aliases, `MODELS`, or `FLEET_SCOPE=release|toolchain`. The manifest-driven sweep is a hard release requirement, not advisory. (Making the serve-path gate *always-on in CI* rather than a local requirement needs a registered self-hosted Apple-Silicon runner — tracked in #1247. The pure predicate + garbage-detector logic is already always-on via `tests/test_coherence.py` on GitHub-hosted CI.)

G7b covers the live-server harness path that `pr-validate`'s unit-level profile tests can't reach. Split in two parts so each is honestly scoped:

- **Part A** — `rapid-mlx agents codex / opencode / hermes / aider / langchain --test`. Smoke-tests `/v1/chat/completions` parser/router behavior for the five first-class harnesses. `AgentTestRunner` (`rapid_mlx/agents/testing.py`) only knows the Chat Completions endpoint today, so this part does **not** exercise `/v1/responses`.
- **Part B** — direct curl probes against `/v1/responses` (one non-stream, one SSE). Verifies the Responses route emits at minimum `response.created` and `response.completed` in the right order. Part B is the only thing in the entire CI + M3 gauntlet that actually touches the Responses route at request time. If you change the route's event sequence, Part B is what catches it.

The remaining seven profiles (`goose`, `openhands`, `cline`, `openclaude`, `pydanticai`, `smolagents`, `generic`) are intentionally not in Part A:

- `goose` needs the Block Goose CLI on PATH — environmentally flaky for a release gate.
- `cline` is a VSCode extension with no CLI mode (`binary` and `query_cmd` both `null`) — `agents cline --test` would false-positive PASS on the API-level default plan without ever exercising the actual Cline workflow.
- `openhands` and `openclaude` are pure-interactive (`query_cmd: null`); same false-positive concern as `cline`.
- `pydanticai` and `smolagents` are already exercised via the G7 SDK block (`tests/integrations/test_pydantic_ai_full.py`, `test_smolagents_full.py`) which calls the libraries directly; running them again via `agents <name> --test` would duplicate coverage.
- `generic` is a fallback OpenAI-compatible config for any agent not covered by a dedicated profile — it doesn't have its own integration semantics to test.

Add a new profile to Part A when (a) the integration is core to a release, (b) `--test` runs without depending on an external CLI binary, and (c) the profile has a real `query_cmd` or `specific_tests` so the run actually exercises the agent workflow (not just the default API plan). Add a new Part-B probe when a new route surface lands that has no `AgentTestRunner` coverage.

Budget: ~15-20 minutes on M3 Ultra with weights warm-cached. Zero $. Default model is `qwen3.5-9b-4bit` — the practical floor for the multi-turn-tool tests (`pydantic_ai 5_multi_turn`, `opencode multi_turn_tool`). Smaller models (e.g. `qwen3.5-4b-4bit`) flake on those tests because the 2048-token per-test cap collides with thinking budget on a 4B model — fast but unreliable. For a higher-confidence release run, `MODEL=qwen3.6-35b-4bit make release-check-m3` matches the codex-CLI workhorse recommendation.

If any sub-gate fails, the script exits non-zero with the failure pinpointed. Don't push the bump commit until it's all green.

### Performance-only PRs

For PRs that are explicitly about perf changes (a kernel rewrite, a new fast path), the perf-side gates aren't optional — but they're also not standard PR-CI material because perf measurements on M1 ubuntu runners are meaningless. Convention: run `make release-check-m3` manually on the perf branch, paste the before/after numbers into the PR description, and link the run log. Maintainer reviews the numbers as part of Step 6 (pr_validate doesn't auto-fail; the human reads them).

### Gates with known pitfalls

| Pitfall | Memory ref | Mitigation |
|---|---|---|
| non-canonical bump-PR title (e.g. a stray `(#NN)` suffix) | `release_squash_subject` | PF-1 keeps the title canonical; post-merge detect tolerates the suffix via `--allow-pr-suffix` |
| `skip-version-bump` escape-hatch label refire | `gotcha_skip_version_bump_label` | Auto-refires — `version-check.yml` subscribes to `labeled`/`unlabeled`/`edited`, so adding/removing the label or re-titling reruns the guard (no close+reopen needed) |
| Mutable GitHub Actions tags as supply-chain vector | `pr_merge_sop` §7 | `scripts/check_gha_pinning.py` (mandatory: every `uses:` is a 40-character SHA) |
| MLX upstream new module-scope calls (M5 #404) | G10 in this release guide | `scripts/check_mlx_upstream_calls.py` in `release-preflight.yml` |
| Codex-skip rationalization on bump PRs ("feels like just a version bump") | `feedback_release_sop_third_offense` | CI/M3 split — most skippable gates are now in CI, not in the human's hands |

### Adding a new gate

Decide first: does the gate require running real inference?

- **No** → CI:
  1. Write a pure-Python script under `scripts/`.
  2. Wire to `release-preflight.yml` (bump-PR-only) or `ci.yml` (every PR).
  3. Add unit tests under `tests/test_<gate>.py`.
  4. Append a row to the gate table above.

- **Yes** → M3:
  1. Add the gate logic to `scripts/release_check_m3.sh`.
  2. Update the gate table above.
  3. If the new gate replaces or subsumes a CI gate, remove the CI entry — duplication causes drift.
