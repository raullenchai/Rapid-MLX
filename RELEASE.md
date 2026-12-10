# Releasing Rapid-MLX

How a release actually happens, what gates it, and what to do when things go
wrong. If you only read one thing: **you cut a release by merging a
`chore: bump version to X.Y.Z` commit to `main`** — automation then does the
work and presents one **reviewer approval** before anything is tagged or
published. Preparation and incident recovery are separate operator steps; the
resumable preparation CLI below automates metadata and preflight coordination.

This file is the **canonical** release-flow reference (as
`scripts/pr_validate/README.md` is for the PR-validation pipeline). The
extended operational guide, `docs/development/releasing.md`, defers to it.

## TL;DR — cut a release

1. Before opening or merging the bump PR, dogfood the candidate source commit
   installed from source on real Macs: chat, the release's headline features,
   and loop/offload flags as applicable. Write evidence JSON with `source_sha`,
   `version`, `checks`, and `recorded_at`; each check needs `machine`, `scenario`,
   and `result: "pass"`, and `recorded_at` must be an ISO8601 UTC timestamp.
   Pass the file with `--dogfood` to `scripts/release_control.py prepare`.
2. Run the non-publishing auto-release dry run on the intended bump parent and
   record its exact green run URL (procedure below).
3. Bump `version` in `pyproject.toml` to `X.Y.Z`.
4. In the same PR, `git mv docs/release-notes/unreleased.md
   docs/release-notes/vX.Y.Z.md` (required — see "Release notes" below).
5. Open a PR whose commit subject is exactly `chore: bump version to X.Y.Z`
   (GitHub's `(#N)` squash suffix is fine).
6. Run the secret/environment pre-flight on that exact bump-PR head (see
   "Release pre-flight" below), wait for the roll-up to be green, and paste the
   successful run's `Release-Preflight:` URL into the PR body. The required
   `version-check.yml` gate verifies that evidence against the live PR head;
   without it the PR cannot merge.
7. Merging starts the pipeline. After the Desktop candidate validates the
   exact commit, the live main head and release-blocker evidence are gathered,
   and the protected `rapid-mac-tag` deployment requests approval, a **reviewer
   inspects the exact SHA / main-head / blocker evidence** shown there and
   approves it. Automation then tags `vX.Y.Z`, publishes a GitHub Release,
   PyPI, and the Desktop DMG/updater feeds. Homebrew's autobump bumps the
   homebrew/core formula after its 1-day cooldown; complete the
   [Homebrew post-release check](docs/development/releasing.md) afterward.

There is **no separate manual tag or publish command** — no button, no
hand-run script. The reviewer's approval at the protected environment gate is
the manual authorization inside the publishing transaction. Preparation,
platform security approvals and incident recovery may still need operator
action; they must not be described as already fully automated.

## Bump PR order (do these in sequence)

1. Before opening or merging the bump PR, dogfood the candidate source commit
   installed from source on real Macs: chat, the release's headline features,
   and loop/offload flags as applicable. Write evidence JSON with `source_sha`,
   `version`, `checks`, and `recorded_at`; each check needs `machine`, `scenario`,
   and `result: "pass"`, and `recorded_at` must be an ISO8601 UTC timestamp.
   Pass the file with `--dogfood` to `scripts/release_control.py prepare`.
2. Run the auto-release dry run on the intended bump parent using the procedure
   below; wait for green.
3. The bump PR must contain exactly **ONE commit**, with subject
   `chore: bump version to X.Y.Z`. Include the `pyproject.toml` version,
   an `apps/rapid-mac/CHANGELOG.md` `## [X.Y.Z]` section with updated
   `[Unreleased]` / `[X.Y.Z]` compare links, and a **non-empty**
   `docs/release-notes/vX.Y.Z.md`. Both release-preflight (PF-1) and
   version-check enforce these through `scripts/check_release_notes.py`.
   Run locally first:

   ```bash
   python3 scripts/check_release_notes.py --version X.Y.Z --changelog apps/rapid-mac/CHANGELOG.md --notes-dir docs/release-notes
   ```

4. Dispatch release-preflight on the **exact bump-PR head** (procedure below);
   wait for green.
5. Paste `Release-Preflight: <run url>` into the PR body. Editing the body fires
   a `pull_request: edited` event that re-runs `version-bump-guard`. A manual
   **Re-run job** also works because the guard reads the PR body live through
   the API. The guard is expected to be red before this step.
6. Any rebase or new head invalidates the evidence: re-dispatch preflight and
   replace the evidence line.
7. Merge (squash). `l1-smoke` runs only on the `main` push, never on the PR;
   its first result for the bump arrives after merge. `release-final-ci` waits
   up to **180 minutes** for exact-SHA main CI.
8. Review release-prep evidence and approve the protected `rapid-mac-tag`
   deployment in the UI or with the API. The API returns HTTP 422 unless a
   `comment` is supplied:

   ```bash
   RUN_ID=<auto-release run id>
   gh api "repos/raullenchai/Rapid-MLX/actions/runs/$RUN_ID/pending_deployments" \
     --jq '.[] | {id: .environment.id, name: .environment.name}'
   ENV_ID=<id of rapid-mac-tag from the line above>
   gh api -X POST "repos/raullenchai/Rapid-MLX/actions/runs/$RUN_ID/pending_deployments" \
     -F "environment_ids[]=$ENV_ID" -f state=approved \
     -f comment="Approve exact SHA <sha> after reviewing release-prep evidence"
   ```

## Pre-bump auto-release dry run (no publication)

`auto-release.yml` has a maintainer-only `workflow_dispatch` dry-run route that
executes its real `detect`, `tier1-agent-gate`, and signed
`desktop-candidate-gate` jobs at the selected branch or tag ref. It then stops:
`release-prep` and `release` are explicitly skipped, the `rapid-mac-tag`
environment is never requested, and no tag, GitHub Release, PyPI event, or
updater pointer is created.

Run it on the exact ref whose head you intend to validate:

```bash
DRY_RUN_REF=main  # or the pushed branch containing an auto-release change
DRY_RUN_SHA="$(gh api \
  "repos/raullenchai/Rapid-MLX/commits/$DRY_RUN_REF" --jq .sha)"
DRY_RUN_DISPATCHED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

gh workflow run auto-release.yml -R raullenchai/Rapid-MLX --ref "$DRY_RUN_REF" -f dry_run=true

DRY_RUN_ID=
for _ in {1..30}; do
  DRY_RUN_ID="$(gh run list -R raullenchai/Rapid-MLX \
    --workflow auto-release.yml --event workflow_dispatch \
    --commit "$DRY_RUN_SHA" --created ">=$DRY_RUN_DISPATCHED_AT" \
    --limit 10 --json databaseId,createdAt \
    --jq 'sort_by(.createdAt) | last | .databaseId // empty')"
  test -z "$DRY_RUN_ID" || break
  sleep 2
done
test -n "$DRY_RUN_ID"
test "$(gh run view "$DRY_RUN_ID" -R raullenchai/Rapid-MLX \
  --json headSha --jq .headSha)" = "$DRY_RUN_SHA"
gh run watch "$DRY_RUN_ID" -R raullenchai/Rapid-MLX --exit-status
gh run view "$DRY_RUN_ID" -R raullenchai/Rapid-MLX
```

The timestamp-bounded lookup ensures `DRY_RUN_ID` belongs to this dispatch,
rather than reusing an older run at the same SHA. The final `dry-run-summary`
job must be green, bind the accepted Desktop SHA to
`DRY_RUN_SHA`, and report that both publication jobs were skipped with no
protected environment or release mutation. A failed or mismatched run is not
evidence; fix the gate or ref selection and run it once on the corrected exact
head.

Every PR that changes `.github/workflows/auto-release.yml` or a script/action
invoked by `tier1-agent-gate` or `desktop-candidate-gate` must link a green
exact-head dry-run URL in its PR body. Before opening the version-bump PR, run
the same dry run on the intended bump parent (`main` at that moment) and include
its URL + full `headSha` in the bump PR evidence. This exercises gate changes
before the bump commit can activate the publishing route.

## Release pre-flight (secret / environment gates, maintainer dispatch)

The secret- and environment-aware release gates (**PF-2** release-secret + var
presence and credential probe, **PF-3** `rapid-mac-tag` environment protection
read-back, plus the macOS **G1** release-smoke and **G11** escape-hatch
registry) do **not** run automatically on every PR. Running them on
`pull_request` would request the privileged Actions context on every bump PR,
leaving each one stuck in `action_required` before any gate could run. Instead
`release-preflight.yml` is an explicit maintainer `workflow_dispatch` bound to
**one exact bump-PR head** (anti-TOCTOU). Because it is an explicit dispatch it
can read secrets and the protected environment read-back without creating a
privileged PR-event context.

To run it, first resolve the exact current bump-PR head **and its branch ref**,
then dispatch with the PR number and that SHA. The `--ref` is essential:
without it the dispatch runs on `main`, and `bind-bump-pr` rejects the
selection immediately ("Stale or wrong pre-flight selection") because the
dispatch SHA won't equal the bump-PR head:

```bash
PR_NUMBER=<bump-pr>
BUMP_BRANCH="$(gh api \
  "repos/raullenchai/Rapid-MLX/pulls/$PR_NUMBER" --jq .head.ref)"
EXPECTED_SHA="$(gh api \
  "repos/raullenchai/Rapid-MLX/pulls/$PR_NUMBER" --jq .head.sha)"

gh workflow run release-preflight.yml -R raullenchai/Rapid-MLX \
  --ref "$BUMP_BRANCH" \
  -f pr_number="$PR_NUMBER" -f expected_sha="$EXPECTED_SHA"
gh run watch "$(gh run list -R raullenchai/Rapid-MLX --workflow release-preflight.yml \
  --branch "$BUMP_BRANCH" --limit 1 \
  --json databaseId --jq '.[0].databaseId')" -R raullenchai/Rapid-MLX --exit-status
```

`--branch "$BUMP_BRANCH" --limit 1` on the run lookup picks the dispatch exactly
on the bump branch (not some other dispatch racing on the same workflow).

The first job, `bind-bump-pr`, resolves the PR through the GitHub API and fails
unless it is **open, targeting `main`, from the same repository**, the given
`expected_sha` equals both the dispatch ref and the PR's live `head.sha`, and
the title is the canonical bump subject. Everything downstream (`pf1-release-
contract`, `pf2-release-secrets`, `pf3-tag-environment`, `g1-release-smoke`,
`g10-upstream-mlx-scan`, `g11-escape-hatch`) `needs: bind-bump-pr`, so a stale
or wrong SHA never reaches the credential or protected-environment gates.

A successful roll-up prints the evidence line the bump PR must carry:

```
Release-Preflight: https://github.com/raullenchai/Rapid-MLX/actions/runs/<run-id>
```

Paste that single line into the bump PR body. The required `version-check.yml`
gate extracts it (via `validate_release_subject.py --pr-body --repository
--print-preflight-run-id`) and verifies live through `gh api` that the run is a
`workflow_dispatch` of `release-preflight.yml`, completed successfully, on
**exactly** the bump PR head. The gate also enforces that the bump PR contain
exactly one commit and that the CHANGELOG `## [X.Y.Z]` section
(`apps/rapid-mac/CHANGELOG.md`) and `docs/release-notes/vX.Y.Z.md` are
synchronized with the new version. A bump PR therefore cannot merge without a
valid green exact-head pre-flight run recorded in its body — while the
pre-flight itself, being a maintainer dispatch, never blocks on a PR-event
approval prompt.

**Keeping the bump PR current is a REBASE, not a merge.** GitHub's "Update
branch" creates a merge commit that trips the gate's exactly-one-commit check,
so keep the bump PR on a single commit by rebasing (`git rebase origin/main`
then force-push your branch — it is a feature branch, not `main`). And because
the pre-flight binds to **one exact head**, any `main` advance after the green
run changes nothing about the run already on the old head — but if you rebase
the bump branch to a new head, the evidence line is now stale: **re-dispatch
the pre-flight on the new exact head** and paste the fresh run URL before
merging. This strictness is intentional (anti-TOCTOU).

## Desktop (Rapid-MLX Desktop) RC tags — validated before claimed

The engine release also drives the Desktop app: a `rapid-mac-vX.Y.Z[-rcN]` tag
is created so `rapid-mac-release.yml` builds/signs/notarises the DMG. Per
[#2301](https://github.com/raullenchai/Rapid-MLX/issues/2301), that immutable
tag is claimed **only at the exact commit whose desktop candidate passed the
signed/notarised/DMG-validated lane, and which is still the live `main` head**:

- `auto-release.yml` runs a `desktop-candidate-gate` (macos-15) that builds and
  validates the exact release commit **before** the tag claim, producing a
  Desktop manifest bound to the source SHA, embedded app versions and DMG digest.
- The tag claim runs inside the **`rapid-mac-tag`** environment (required
  reviewer, `prevent_self_review=false`, deployment-branch inventory exactly
  `main`, or `main` plus the already-authorized retained `release/0.16.0` policy), after the pre-approval `release-prep` job has printed the exact
  validated SHA + live main head + live release-blocker evidence.
- Release-blocker evidence and the live main-head identity are re-queried
  **immediately before** the immutable claim. This is a **freshness/cutoff
  guard, not a transaction** — GitHub exposes no single atomic op across Issues,
  `refs/heads/main`, and the tag POST (the POST is atomic only for tag
  identity). It establishes the release cutoff right before the claim. Changes
  **observed at the cutoff** abort the claim; changes *after* the cutoff are not
  observable before the POST — they are post-cut, handled as a follow-up/next
  RC once detected, and cannot retroactively invalidate the exact validated
  artifact SHA the tag is bound to.
- **Operational freeze:** once `release-prep` evidence is ready, **hold `main`
  merges through environment approval and the tag claim** (sole owning reviewer
  coordinates this). If a blocker change is **detected before** the claim,
  abort and use the normal retry route at the new head; a change after the
  cutoff may be unobservable until post-claim, at which point it is handled as
  a next-RC/release incident.
- An RC needing correction is **superseded by the next RC** on its own validated
  commit; an existing RC tag is never moved, force-pushed, or deleted.

One of the dispatch pre-flight's jobs, PF-3, is a fail-closed read-back that the
`rapid-mac-tag` environment exists and is protected (required reviewer,
`prevent_self_review=false`, deployment policy exactly `main`), so an
unprotected/drifted environment is a NO-GO before any release rather than a
surprise on the day. The **live** blocker evidence and live main-head identity
gates (PF-4) run *after merge*: in `release-prep` before approval and again
immediately pre-tag. Full ordering and the break-glass path:
`docs/development/releasing.md` and `apps/rapid-mac/RELEASING.md`.

## Release notes

`scripts/build_release_notes.sh` builds the GitHub Release body. It reads
**`docs/release-notes/vX.Y.Z.md` out of the commit being tagged**; if that file
exists it becomes the top of the notes verbatim (prose, the `## Engine & Agents` and `## Desktop` sections,
benchmark tables, caveats) and the auto commit list is appended below it under a
collapsed `<details>`. If it's absent the release publishes exactly as before —
a flat commit list. **A release is never blocked on prose.**

Write the prose as you land the work, in `docs/release-notes/unreleased.md`, and
rename it in the version-bump PR. Full guidance and a template:
`docs/release-notes/README.md`.

Two invariants the workflow enforces, so notes can never describe a tree other
than the one being tagged:

- The release commit is resolved **once** (from `github.sha`, asserted equal to
  the checked-out `HEAD`) and that one SHA is used for the notes, the ancestry
  assert, and `--target`.
- The baseline is the nearest **ancestor** tag (`git describe`), not the highest
  version string in the repo — those differ whenever a newer tag exists that the
  release commit does not descend from.
- If the tag already exists at a *different* commit, the job **fails loudly**
  rather than publishing: `gh release create` reuses an existing tag and
  silently ignores `--target`.

Run the offline tests with `./tests/release/test_build_release_notes.sh`.

## The pipeline

`.github/workflows/auto-release.yml` runs on every push to `main`. On a version
bump it fans out, waits for three independent gates, gathers pre-approval
evidence, asks a human to approve the exact SHA, then claims the desktop tag and
creates the engine release:

```
push to main (subject "chore: bump version to X.Y.Z")
   │
   ▼
detect (GitHub-hosted, ~2s): is it a bump? does pyproject agree?
   is the release missing? → outputs should_release / version.
   Non-bump pushes stop here.
   │ should_release == true
   ├───────────────────────────────►  (PARALLEL — independent; need only detect)
   ├─ release-final-ci: wait for ordinary ci.yml::tests and
   │  rapid-mac-ci.yml::desktop-tests at this exact SHA
   ├─ tier1-agent-gate (self-hosted "Studio"): build exact source and run the
   │  five-agent real-model smoke (force-bypassable only on emergency dispatch)
   └─ desktop-candidate-gate (macos-15): build + sign + notarise + DMG-validate
      at the exact source; emit SHA/version/digest manifest (no publication)
   │  ALL THREE must pass (except the documented Tier-1 emergency bypass)
   ▼
release-prep (pre-approval evidence, no env): resolve the exact release SHA,
verify it equals the accepted desktop-candidate SHA, verify the LIVE main head
still equals it, gather LIVE release-blocker evidence vs the waiver file, and
print all of it — this exact SHA is what a reviewer approves.
   │
   ▼
release (environment: rapid-mac-tag — HUMAN APPROVAL on the printed SHA):
   re-verify live rapid-mac-tag protection, re-query live blockers + main head
   + exact-SHA ordinary CI (TOCTOU), then tag the desktop app at the exact
   validated SHA.
   │
   ▼
rapid-mac-v* tag fires rapid-mac-release.yml: re-runs the SAME shared
desktop-releasable validation on the tagged commit and re-verifies the tag
binding before upload. It mirrors the immutable DMG/Sparkle assets (as a
GitHub prerelease for an RC); ONLY a non-RC stable release publishes the
mutable appcast/latest.json updater pointers.
   │ exact tagged run succeeded + published non-empty DMG + tag recheck
   ▼
release creates the engine tag vX.Y.Z + GitHub Release (RELEASE_PAT)
→ publish.yml to PyPI.
```

The three gates run **in parallel** and `release-prep` needs all three, so **a
canonical normal release cannot tag or publish unless all three pass**: the
ordinary engine/Desktop aggregate checks at the exact SHA, the Tier-1 engine
gate, and the signed Desktop candidate at that commit. The coordinator ignores
a newer cancelled duplicate only when another non-cancelled run supplies valid
evidence; API errors, missing evidence, cancellation-only evidence, and red
facades fail closed.

For `workflow_dispatch` with `dry_run=true`, detect intentionally sets the gate
route active with `force=false`; the same two gates run, then
`dry-run-summary` records their exact-SHA result while `release-prep` and
`release` remain skipped. This is pre-release evidence only and cannot request
the production environment or publish.

Exact invariant: canonical normal releases require the Tier-1 gate; the audited
**emergency dispatch may bypass only the Tier-1 gate** (see below); the signed
Desktop candidate, exact-SHA ordinary CI, the exact-SHA binding, the live
release-blocker / main-head gates, and the protected `rapid-mac-tag` environment approval are **never
bypassed by either supported auto-release route** (normal or emergency). (Manual
`rapid-mac-v*` tag creation is separately unsupported — `apps/rapid-mac/RELEASING.md` D2.)

## Why a self-hosted runner

The gate re-verifies that our five **Tier-1 (flagship) agents** — Claude Code,
Codex, Hermes, Aider, DeepSeek Harness (`dsh`) — actually work end-to-end
against a real local model on
Apple Silicon, on the *current* client binaries. GitHub-hosted runners cannot do
this: no Metal, no cached weights (a boot model is ~40–70 GB), and the agent
CLIs aren't installed. So the gate runs on a **self-hosted Apple-Silicon runner
(the "Studio", an M3 Ultra)**.

> **Two meanings of "Tier-1", don't conflate:** *Tier-1 model families*
> (Qwen 3.6 / Gemma 4 / DeepSeek / gpt-oss / Hy3) and *Tier-1 agents* (the 5
> flagship). The gate is about the **agents**. See the agent-tier docs on
> rapidmlx.com/docs/matrix and `tests/integrations/README.md`.

### The runner

- Registered on the Studio as a launchd service
  (`actions.runner.raullenchai-Rapid-MLX.studio-m3-ultra`), labels
  `[self-hosted, macOS, ARM64, rapidmlx-studio]`. It auto-restarts on crash or
  reboot, and maintains an **outbound** long-poll to GitHub (no inbound ports,
  no VPN) — GitHub never connects *into* the Studio; the runner pulls jobs.
- **Security:** the self-hosted job runs only on push to protected `main` /
  maintainer `workflow_dispatch`, never on `pull_request`, and fork-PR workflow
  approval is set to *all external contributors* — so fork code can never reach
  the runner. Never add a `pull_request` trigger to a `rapidmlx-studio` job.
- Check it's online: `gh api repos/raullenchai/Rapid-MLX/actions/runners`.
- Manual / on-demand run of the gate (no release):
  `gh workflow run agent-gate.yml -R raullenchai/Rapid-MLX`.

### Sidecar cache preflight: files exist but could not be read

- **Symptom:** After a host reboot, the release job's sidecar cache preflight
  (`apps/rapid-mac/scripts/check-sidecar-smoke-cache.py`) reports `N file(s) exist
  but could not be read (permission denied or read timed out)`. Older versions
  reported `immutable snapshot(s) missing or unreadable`. The snapshots are
  present; do not re-download them.
- **Cause:** The runner runs as a launchd service without Full Disk Access from
  macOS privacy controls (TCC) to the external volume holding the Hugging Face
  cache. Opening cached files is denied or hangs.
- **Fix:** In System Settings > Privacy & Security > Full Disk Access, add
  `~/actions-runner/bin/Runner.Listener`, `~/actions-runner/bin/Runner.Worker`,
  and `~/actions-runner/externals/node24/bin/node`. Restart the launchd runner
  service with `launchctl kickstart -k` on its service label, or run
  `./svc.sh stop && ./svc.sh start` from `~/actions-runner`, then re-run the job.
- **Temporary workaround:** Stop the service and run `./run.sh` from
  `~/actions-runner` in a terminal app that already has Full Disk Access.
  Restore the service afterwards.

## When the gate fails (a Tier-1 agent regressed)

The `release` job is skipped; the version stays committed-but-unpublished. In
the failed `tier1-agent-gate` job log you'll see which agent (`claude-code` /
`codex-cli` / `hermes` / `aider` / `dsh`) reported `FAIL`.

1. First rule out a *model-strength* artifact — a weak model that fakes success
   is not an integration bug. The gate uses `qwen3.6-35b-8bit` (≥8-bit on
   purpose; never 4-bit, which confounds the two).
2. Localize with a wire replay: proxy the real client once, diff our SSE stream
   against what it expects, and pin the offending event/field.
3. Fix the integration (engine PR), then re-run: `gh run rerun <run-id>` or push
   again. Once green, the release proceeds through the signed Desktop candidate
   and `release-prep` (live main head + blocker evidence), then waits at the
   protected `rapid-mac-tag` gate for the reviewer's approval before anything is
   tagged or published.

## Studio down / emergency release (break-glass)

If the Studio is **offline** when a version bump lands, the `tier1-agent-gate`
job has no runner to run on: it **queues** (up to GitHub's 24 h limit, then
fails), and the release stalls. This is intentional — *no verification, no
release*.

**Normal recovery:** bring the Studio back (it's a launchd service — usually
just power/network), then `gh run rerun <auto-release-run-id>`. Nothing is lost,
only delayed.

**Emergency override** (Studio can't be fixed and the release truly can't wait):
run auto-release manually with the gate bypassed —

```bash
gh workflow run auto-release.yml -R raullenchai/Rapid-MLX \
  -f force_version=X.Y.Z \
  -f reason="Studio offline, security fix must ship"
```

The force bypasses **only the Tier-1 agent gate** (the Studio is what's down).
Every release-safety gate still applies and is mandatory: the Desktop candidate
must still pass the **signed/notarised/DMG-validated lane** at the exact
candidate SHA, the **live `main` head** must still equal the validated
candidate, the **live release-blocker set** must still be zero or explicitly
waived for this version, the **protected `rapid-mac-tag` environment approval**
is still required (and **admin bypass remains forbidden** for it). So a forced
release ships a version whose *agent integrations* were not re-verified at gate
time — the packaging and identity gates are unchanged. The bypass is
**audited**: the actor + reason are logged and stamped into the GitHub Release
notes as an "⚠️ Emergency release" banner. Use it sparingly.

## Normal retry after main drift (no bypass)

A different, everyday stall: the release aborted because `main` advanced past
the validated candidate just before the tag claim (the pre-tag TOCTOU check —
the candidate is no longer the live head). Nothing is broken; the ordering guard
is doing its job. To proceed you want a **normal** re-run of the full chain at
the *current* head — not the emergency bypass.

```bash
gh workflow run auto-release.yml -R raullenchai/Rapid-MLX \
  -f retry_version=X.Y.Z \
  -f reason="main advanced past the validated candidate; re-validating at new head"
```

`retry_version` runs on `main`, must equal `pyproject.toml`, and is **mutually
exclusive with `force_version`**. Unlike the emergency path it bypasses
**nothing**: `should_release=true` with `force=false`, so the Tier-1 gate, the
signed Desktop candidate at the new head, the live blocker/main-head evidence,
and the protected `rapid-mac-tag` approval are all re-required at the current
`main` head.

If the Desktop tag already exists at the accepted SHA, the tag claim is an
idempotent no-op, not publication evidence. The release job waits (bounded) for
an exact successful `rapid-mac-release.yml` run on that tag and a published,
non-empty canonical DMG, then re-resolves the immutable tag before it creates
the engine Release. A missing/failed tagged run, missing artifact, API/auth
failure, timeout, or SHA mismatch stops the engine half. Recover by rerunning
the failed exact tagged workflow (or explicitly dispatching it at
`--ref rapid-mac-vX.Y.Z[-rcN]`) and then rerunning auto-release; never move or
delete the tag.

## Related docs

- [Homebrew post-release check](docs/development/releasing.md) — formula bump verification and fallback.
- `docs/release-notes/README.md` — how curated release notes are written.
- `scripts/build_release_notes.sh` + `tests/release/test_build_release_notes.sh`
  — the notes builder and its offline tests.
- `tests/integrations/agent_smoke.sh` — the gate script (canonical).
- `tests/integrations/README.md` — the full agent × model integration matrix.
- `landing/runbooks/agent-release-verification.md` (rapidmlx.com repo) — the
  operational runbook + the freshness-stamp bump for the website.
- `.github/workflows/publish.yml` — PyPI publish on `release: published`.

## Resumable preparation (operator CLI)

The publication transaction is automated; preparing its PR and collecting the
exact-head evidence used to require separate hand-run commands. Use the operator
below to assemble the metadata and advance those existing workflows:

```bash
python scripts/release_control.py prepare \
  --version X.Y.Z --source <full-live-main-sha> \
  --dogfood /path/to/dogfood-evidence.json \
  --notes /path/to/curated-release-notes.md \
  --highlights /path/to/desktop-highlights.md \
  --worktree /private/tmp/harbor-desk-release-X.Y.Z
python scripts/release_control.py run --version X.Y.Z
python scripts/release_control.py status --version X.Y.Z
```

`prepare` validates the dogfood JSON before any GitHub calls and records
`dogfood_sha256` in the plan. Plans created before this field remain resumable
but cannot be re-prepared.

`prepare` makes one **local** metadata-only commit on `release/prepare-X.Y.Z`.
It does not push or run Actions. It checks existing tag reservations, allocates
an integer Desktop build above every published Desktop baseline (including RCs),
preserves other plist keys/comments, and generates the required comparison
links. When a frozen release has published ahead of main's version metadata,
missing published changelog sections are retained in the next bump.
Curated notes and highlights remain explicit inputs; generated commit subjects
are not a substitute for useful release notes.

`resume` advances at most the next unfinished stage:

1. Find or dispatch the **canonical non-publishing** parent dry run.
2. After its required jobs succeed and publication jobs are skipped, push the
   prepared branch without force and create/reconcile its one bump PR.
3. Find or dispatch exact-head `release-preflight.yml` for that PR.
4. After all required preflight jobs succeed, replace the `Release-Preflight:`
   evidence line while preserving the rest of the PR body.

`run` performs those steps automatically, waiting for ordinary queued/running
jobs between transitions. It requires no agent or repeated `resume` commands.
Run it in a persistent terminal; it is a foreground process, not an installed
service. By default it polls every 30 seconds with a six-hour wait budget:

```bash
python scripts/release_control.py run --version X.Y.Z \
  --poll-seconds 30 --timeout-seconds 21600
```

It emits one JSON line per state transition. Exit code 0 means preparation
completed; 2 means a failed/invalid run or platform approval needs operator
action; 3 means the wait budget expired. Errors (including source drift or a
concurrent active mutation) exit 1; Ctrl-C exits 130. Restart the same `run`
command after interruption to reconcile saved state, rather than starting a new
transaction. A missing dispatch response is only observed while waiting, never
resent. The state lock is released between polls, so `status` and another
operator can inspect/reconcile the transaction without duplicate requests.

Use `resume` for a single advancement, or `status` for run, attempt, failure-job
links and approval-required state. No polling daemon or scheduled agent is
started. Plans and mutation intents are in the common Git
directory, `release-preparation/X.Y.Z.json`, with a per-version file lock.
All worktrees of this checkout share that state. Preserve it across an operator
handoff; another clone does not have its local dispatch receipts.

An ambiguous dispatch/PR-creation response is recorded **before** issuance.
Subsequent calls inspect GitHub instead of issuing it again. If GitHub has no
matching result, the state stays `dispatch-unconfirmed`/creation-unconfirmed:
inspect the actual request outcome before an explicitly diagnosed recovery.
Failed workflows are reported with their jobs; the tool does not automatically
rerun failed tests. It never selects an older successful run over a newer red
run. Skipped required jobs and duplicate job identities are invalid evidence.

This first operator supports the existing **main** release preparation policy.
It pins the source SHA and stops if main advances; it does not silently rebase,
change the release scope, create a frozen-branch authorization or widen protected
environments. The release/0.16.0 exception remains version-specific in the
canonical policy until a separately reviewed generic frozen-release route is
available. A new version does not inherit that exception automatically.

Preparation completion is not merge readiness or publication approval. Required
source/candidate CI, review, actual packaged dogfood, signing/notarization,
protected publication approval and final channel verification still apply. The
operator never merges, queues, tags, approves deployments, changes protection or
publishes. Continue through the canonical pipeline after normal bump-PR merge.

## Merge freeze during release

The opt-in merge-on-green merger automatically freezes during any active
releasing or undetermined `auto-release.yml` run, including manual dispatches.
Non-release pushes freeze only until detection and skipped downstream jobs
are determined. A version-bump main head also freezes merges until a completed
push release run exists for that exact SHA. API errors keep the merger frozen.
This protects exact-SHA CI from superseding main pushes and the release's
requirement that its candidate is still main HEAD. Release gates remain intact.

Before release-sensitive manual work, set an explicit freeze:

```bash
gh variable set RELEASE_FREEZE --body true
# After release validation and recovery are complete:
gh variable delete RELEASE_FREEZE
```

Removing the manual freeze does not bypass an automatic freeze. Inspect the
merger step summary and release run before resuming. The freeze controls this
merger; humans must also avoid unrelated main merges during a release.
The retired integration service has been removed. Authorized green PR heads
merge directly when `MERGE_ON_GREEN_ENABLED=true`; every main push and nightly
run executes the full engine and Desktop gates. Keep the merger disabled during
rollback until the previous integration service is restored.

`RELEASE_PAT` is mandatory for automated merges and revert PR writes; an empty
secret fails closed. Disable the merger at any time with
`gh variable set MERGE_ON_GREEN_ENABLED --body false`.
See [the decision record](docs/engineering/decisions/2026-10-17-merge-on-green.md)
for operations and rollback.
