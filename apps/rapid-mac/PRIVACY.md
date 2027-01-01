# Rapid-MLX Desktop — Privacy Policy

Last updated: 2026-12-31.

Rapid-MLX Desktop ("the App") is a local-first SwiftUI Mac client for the
`rapid-mlx` inference server. We designed it so that your prompts,
attachments, and model responses **never leave your Mac** unless you
explicitly send them somewhere (e.g. via the web-search tool, which
sends the search query to a third-party search provider — Keenable's
keyless endpoint by default; you can switch the backend or add your
own key in Settings → Tools, or by starting a conversation marked
"Cloud", described below).

## What stays on your Mac

* Chat history (conversations, messages, attachments, folders) — stored
  under `~/Library/Application Support/Rapid/conversations.json` and
  never transmitted off-device, except for the text of conversations marked
  "Cloud".
* Synthesized speech (the audio and the text it was made from) — the
  latest 50 are kept under `~/Library/Application Support/Rapid/AudioArtifacts/`
  so the Artifacts library can play them back, and are never transmitted
  off-device.
* Temporary chats (the incognito button on the New Chat page) are not added to
  that history, do not read or update memory, and ignore custom instructions.
  Their attachments and fetched pages live in a per-chat folder under
  `~/Library/Application Support/Rapid/temp-chat/` that is deleted when you turn
  temporary chat off, when Rapid quits, and at the next launch. The engine keeps
  temporary chats' prompt cache in memory only, until it is evicted or the model
  stops, and does not write it to disk. Older engines without this opt-out may
  still write the cache to disk; update the engine if you use `RAPID_BIN`.
* API keys for tools (Keenable / Parallel / Tavily / Brave) — stored
  in macOS Keychain.
* Server settings, picker state, window layout — stored in
  UserDefaults under `com.rapidmlx.rapid`.
* The engine's **prompt prefix cache** — the embedded `rapid-mlx` server
  keeps reusable KV state derived from your prompts on disk (under
  `~/.cache/rapid-mlx/prefix_cache/`) so repeated context prefills
  faster. It stays on-device and is derived data, not transcript text,
  but it is computed from your prompts: you can turn it off per model in
  Settings → Performance, or for any server with
  `rapid-mlx serve --disable-prefix-cache`, and delete the directory at
  any time.

## What we collect (telemetry)

Anonymous, metadata-only usage telemetry. Starting in 0.15.0, it is **on by
default**. This includes legacy telemetry decisions recorded before 0.15.0.
A refusal recorded in 0.15.0 or later is never reversed.
You can turn telemetry off in Settings → Privacy, with
`rapid-mlx telemetry off`, or with the `RAPID_MLX_TELEMETRY=0` or
`DO_NOT_TRACK=1` kill switch. The desktop app and its embedded `rapid-mlx`
engine use the same consent record and anonymous install ID, so one Mac is not
counted as two installs. The current engine reports:

* `app_opened` and `active_day`;
* `model_pulled`, `model_pull_failed`, `model_served`, and
  `model_serve_failed`;
* `model_ref_checked` (metadata verdict, refusal reason, catalog membership,
  reference form and CLI/Desktop surface; model identity follows the same privacy rules);
* `model_imported` and `model_import_failed` (`rapid-mlx import`);
* `finetune_completed` (outcome, elapsed-time bucket, row-count bucket, and
  whether a validation split was prepared for `rapid-mlx finetune` or its
  alias `rapid-mlx lora`);
* `capability_rejected` (closed `capability`, `model_type`, optional model and
  caller, plus a closed `reject_reason` only for structured-output/context
  rejections) and `inference_bucket_reached`;
* `agent_configured` and `agent_configure_failed`;
* `onboarding_next_step_shown` (no event-specific properties) and
  `first_integration` (closed `agent` label only) for the one-time CLI
  connection tip after `rapid-mlx serve` first becomes ready; and
* `telemetry_opted_in` and `telemetry_opted_out`.

These v2 events contain only registry-approved enums, booleans, UUIDs, version
strings, and numeric buckets.
For Desktop-owned engine processes, `app_version` is the running Desktop app
version and `engine_version` is the bundled engine version. Earlier releases
used the engine version in `app_version`.

Desktop also reports `app_opened` through the engine's PostHog Cloud pipeline,
without starting an inference server or selecting a model. It sends once per
consented app process launch (`trigger=launch`), then on the first foreground
activation or keyboard/mouse/scroll input of a new UTC day
(`trigger=day_rollover`). A local last-attempted UTC date suppresses duplicate
daily events; launches record that date too, but each relaunch may report its
own launch. Claims precede best-effort delivery, so failures can lose events.
No event or date marker is created before consent is persisted, and environment
opt-outs override consent. It uses the shared install ID, Desktop app version,
and the normal engine common properties, with `surface=desktop`. No input
contents are recorded. `active_day` still means first successful inference.

The native desktop client reports these events to rapidmlx.com's telemetry
service:

* `session_start` — once per app launch. Includes:
  * `client_id` — random UUID stored locally at
    `~/.rapid-mlx/telemetry-client-id`; never tied to an account, device
    serial, or hardware identifier. It is shared only between the desktop app
    and embedded engine for anonymous de-duplication.
  * `session_id` — random UUID, regenerated on every launch.
  * App version (`app_version`, also present in the legacy
    `rapid_mlx_version` field), macOS version, CPU architecture, Apple chip family (or the
    coarse label `Intel` on legacy Macs), and memory tier rounded to the nearest
    GiB. No serial number, exact Intel CPU SKU, clock speed, or exact byte count.
* `error` — when the app crashes or hits an unhandled exception.
  Includes:
  * Error type + message (e.g. `EXC_BAD_ACCESS`, `Bundle.module
    fatalError`).
  * Truncated stack trace (top 30 frames, file/line, no captured
    locals).
  * App version + macOS version + a short context label (e.g.
    `chat_send`, `download_install`).
* `activation` — once per install for each first successful text chat reply,
  delivered dictation transcript, or generated image. The one-time tool connection
  card also reports shown, dismissed, or the chosen action (copy API URL, copy
  setup command, or launch). It never reports the chosen tool, API URL, model,
  command, or key. Card presentation and dismissal preferences stay local and
  work independently of telemetry consent. A vision-reply milestone
  is reserved in the event schema but is not sent by this version. The
  event-specific payload contains only the closed milestone name and
  `surface: desktop`; it contains no model, timing, count, prompt, response,
  attachment, transcript, generated image, or path.
* Embedded-engine v2 events, depending on the bundled engine version, can
  include:
  * Rapid-MLX version, macOS version, CPU architecture, chip family, memory
    tier, and Python version.
  * Public model aliases, subcommand and feature/flag names (never values).
  * For a CLI or server launch, the closed top-level command name (for
    example `chat`, `serve`, `help`, or `bare` when no subcommand was given;
    anything else is `other`). Never its arguments, flag values, model names
    or paths.
  * Request endpoint, streaming/tool-use booleans, HTTP status, and coarse
    buckets for token counts, time to first token, and decode speed.
  * A rejected capability can include the privacy-safe served model identity
    and a normalized, closed-set caller label. It never includes the model
    string supplied by the request.
  * A failed model pull classified as `other` can include a closed pull
    `failure_subtype`: `http_server_error`, `http_client_error`, `http_error`,
    `invalid_model_ref`, `mirror_only`, `resumable_download`,
    `insufficient_memory`, `preflight_rejected`, or `unknown`. These identify
    HTTP status ranges, exception types, or fixed preflight reasons; no
    messages, URLs, repository names, or paths are added.
    Unsupported document inputs use `document_input_unsupported`; unsupported
    images keep `image_input_unsupported`.
  * Closed-set error categories and non-reversible stack fingerprints; no
    exception message or raw traceback.
  * A failed server start may include one closed cause (`exit_reason`):
    `user_interrupt`, `declined_download`, `usage_error`, `port_in_use`,
    `memory_refused`, or `exception`; never the exception message, command line,
    or path. Ctrl+C at download confirmation is `user_interrupt`; answering
    no is `declined_download`. Failed-start events also carry the existing
    closed serve `error_class` and, for `other`, `failure_subtype`, so the cause
    is available without joining another event. They add no identifiers or text.
  * When a failed serve's `failure_subtype` is a startup boundary, the event also
    carries `failure_exception`: the exception type, drawn from the same closed
    list. No message, path or model name is read.
  * A failed serve classified as `other` includes one closed startup boundary or exception type
    (`failure_subtype`): `config_parse`, `import_error`, `io_error`, `type_error`,
    `memory_error`, `key_error`, `attribute_error`, `assertion_error`,
    `value_error`, `runtime_error`, `unknown`, `weights_load`, `draft_attach`,
    `config_load`, `tokenizer_load`, `chat_template`, `vision_load`, `cache_setup`,
    `warmup`, `checkpoint_resolve`, `model_prepare`, `subprocess_error`,
    `timeout_error`, `not_implemented`, `system_exit`, `template_error`,
    `safetensors_error`, `hub_error`, `network_error`, `cache_layout`, or
    `cancelled_error`; never the message.
  * A failed model serve uses one closed error class: `unsupported_architecture`,
    `unsupported_format`, `insufficient_memory`, `corrupt_weights`,
    `download_failed`, `local_path_missing`, `missing_extra`, `invalid_config`,
    `tokenizer_load_failed`, `incompatible_weights`, `quantization_mismatch`,
    `invalid_model_ref`, `backend_load_failed`, or `other`. MLX allocation
    failures map to `insufficient_memory` using fixed library markers; raw
    messages are never sent. `local_path_missing` says only that a user-supplied
    local model path or a required file was missing; the path and missing
    filenames are never sent. `unsupported_format` says only that the model ships no weights
    Rapid-MLX can load (for example GGUF only); file names are never sent.
  * Whether the preceding server start ended without reporting ready or failed.
    The local marker's process ID, process creation time, system boot time, and
    app version stay on the device; local crash-file contents and paths are
    never sent.
  * `~/.rapid-mlx/state/serve-failed-recent.json` keeps up to 64 recent,
    privacy-reduced serve-failure keys and their timestamps on the device for
    ten-minute duplicate suppression; the file itself is never sent.
  * `~/.rapid-mlx/state/serve-start-recent.json` and
    `~/.rapid-mlx/state/app-opened-recent.json` keep the same kind of
    privacy-reduced keys and timestamps on the device so a restart loop
    re-running `rapid-mlx serve` every few seconds cannot flood duplicate
    `server_start_state` or `app_opened` events; both files are never sent.
  * `first_integration` is sent at most once, only for the first successful
    `rapid-mlx launch` or agent configuration within 24 hours of the first CLI
    server readiness. Two empty marker files, `~/.rapid-mlx/first_serve_success`
    and `~/.rapid-mlx/first_integration_seen`, record that on the device; they
    are never sent, and no endpoint, path, key, or model name is included.
  * For a failed model serve caused by a missing optional runtime, the closed
    extra name (`vision`, `video`, `audio`, or `image`) and a closed recovery
    outcome (`accepted`, `declined`, `no_answer`, `interrupted`,
    `non_interactive`, `assume_yes`, `no_installer`, `managed_runtime`, or
    `broken_runtime`). `declined` means an explicit no; timeout, EOF, and read
    failure use `no_answer`, while Ctrl-C uses `interrupted`. Commands, paths,
    prompt text, and installer output are never sent.
  * For a failed server bind, whether its port was explicitly selected. The
    port number itself is not sent.
  * For a model that is not in the catalog, the closed outcome of the
    pre-download check (`preflight`: `passed`, `refused`, `no_verdict`,
    `skipped`, or `cached`). For a refusal only, which kind of alternative was
    suggested (`suggestion`: `mlx_build`, `catalog`, or `none`) and the closed
    outcome of the "Ask us to support it?" offer (`support_request`:
    `not_eligible`, `non_interactive`, `declined`, `no_answer`, `sent`, `busy`,
    or `unreachable`). The suggested model names and the repo id a user chooses
    to send with a support request are never part of telemetry.
  * `via_suggestion: true` when the model being pulled or served is one a
    refusal on this Mac suggested in the last seven days. To recognise it,
    `~/.rapid-mlx/state/byom-suggested-recent.json` keeps up to 32 one-way
    SHA-256 digests of suggested model references and their timestamps on the
    device, written only while telemetry uploads are allowed; the file itself
    is never sent.
  * For a served model, which optional startup step was skipped while the
    model still came up (`startup_fallback`: `draft_attach` or `cache_setup`).
    The cause, messages, paths, and model names are never sent.
  * For `rapid-mlx import`, the source model under the same model-identity
    rules as above (never the import's own name), the requested quantization
    width, and on failure one closed class (`invalid_ref`,
    `metadata_unavailable`, `unsupported_format`, `already_quantized`,
    `unsupported_architecture`, `name_conflict`, `insufficient_disk`,
    `insufficient_memory`, `download_failed`, `convert_failed`, `smoke_failed`,
    `interrupted`, or `other`). Messages and paths are never sent.
  * For a failed inference counted in `inference_bucket_reached`, a closed
    failure class (`error_class`: `insufficient_memory`, `engine_aborted`,
    `template_error`, `media_input_invalid`, `prompt_too_large`,
    `strict_schema_violation`, `model_replaced`, `output_contract_unmet`,
    `stream_error`, or `other`).
    The class is picked on the device; the error message itself is never sent.

Anonymous telemetry does **not** collect:

* Your name, email, IP address, or device identifier.
* Prompts, model responses, attachments, unredacted user paths, or anything
  you type into the app. Crash diagnostics can contain paths after usernames
  and temporary-container identifiers have been replaced with `<redacted>`.
* Prompt or response contents from traffic to your `rapid-mlx` server.
* Tool API keys.

The engine sends only `POST https://us.i.posthog.com/batch/` telemetry
requests to PostHog Cloud (US). Every event disables GeoIP
enrichment and person-profile creation; PostHog receives no IP or location
property from Rapid-MLX.

The desktop app sends its own events to
`https://telemetry.rapidmlx.com/v1/events`. The receiving Cloudflare Worker
derives a coarse two-letter country code from connection metadata for aggregate
reporting (`XX` when unavailable), strips client IPs, and writes events to R2;
the IP address is never stored. Source is open at
`github.com/raullenchai/rapidmlx.com` under `telemetry-worker/`.

## Anonymous first-run funnel

Official Desktop builds send a separate one-time milestone request to measure
where first setup stops. Each milestone's first eligible occurrence is consumed
whether or not sending is allowed then; a later occurrence is never substituted.
When allowed, it is attempted at most once per install, and a failed request is
not retried. The milestones are:
`onboarding_shown`, `model_download_started`, `model_download_completed`,
`model_download_failed`, `engine_ready`, `engine_start_failed`,
`first_chat_reply`, `setup_resumed`, `model_choice_shown`, `catalog_load_failed`,
`download_review_shown`, `onboarding_skipped`, `intent_chat`, and `intent_agents`
(which welcome-screen button was pressed: chat or coding agents).
These counters are sent only by installs whose first-run setup started on this
version or later; existing installs never send them, including when setup is
shown again. An already enrolled install can resume recording setup milestones
on a later launch while Quickstart is unfinished; `setup_resumed` counts that
resume at most once per install. Relaunching never enrolls an existing install
without the local cohort marker, and resetting onboarding stays excluded.
The engine result is counted only for the first engine start
directly initiated by that setup flow; a later manual start, restart, or model
switch is not counted as an onboarding result. The first chat reply is counted
even if it happens on a later launch.

The request body is `{"v":"<app version>","m":"<milestone>"}`. A failed milestone may add one cause from a fixed list as `k` —
for `model_download_failed`: `network`, `disk_full`, `source_unavailable`, `not_found`, `integrity`, or `other`; for
`engine_start_failed`: `out_of_memory`, `model_load_failed`, `engine_not_running`, or `other` — and, for a download, its source as `s`
(`huggingface` or `mirror`, the Rapid-MLX mirror). `first_chat_reply` may instead
add `k` as a coarse elapsed-time bucket since enrollment: `lt_3m` (under 3 minutes),
`3_10m` (3 to under 10 minutes), `10_60m` (10 to under 60 minutes),
`1_24h` (1 to under 24 hours), or `gt_24h` (24 hours or more). The bucket is
computed on device from the local cohort marker's date and omitted if that date
is unavailable. No timestamp or duration value is sent. Nothing else is sent.
It contains no install ID, device, OS, chip, RAM, timestamp, model name, error
text, file path, query parameter, prompt, or response. The service keeps aggregate
per-version counters only (and, for failures, per cause and source; for first
replies, per time bucket). It never stores the IP address and does not derive or store a country for this endpoint.
This measures aggregate first-run step conversion, not retention or individual
paths.

The request is off after telemetry is declined in Settings → Privacy or with
`rapid-mlx telemetry off`. It is also skipped when update checks are disabled,
or when `RAPID_MLX_TELEMETRY=0`, `RAPIDMLX_NO_UPDATE_CHECK=1`, or
`DO_NOT_TRACK=1` is set. Test, development, and dogfood builds never send it.

## Opt out

Settings → Privacy → "Send anonymous usage data" → off. The anonymous
first-run funnel is blocked immediately in the running desktop process, before
the shared preference is written. The app then writes the opt-out shared with
the embedded engine; Settings reports if that write fails. A request already
in transport may still complete. Already-sent events cannot be retroactively
deleted because they are not associated with your identity, but the rolling
30-day raw-event storage window means they age out. `reset` deletes your stored
preference and rotates the install id; the desktop clears its answer; the next
run is treated as a new install. On 0.15.0 that next run shows the notice and uses the
default-on policy. `reset` emits no telemetry event. `reset-id` rotates only
the install id and keeps the stored preference.

## Feedback

The App contains **no feedback form and no crash-reporting SDK** (earlier
releases embedded Sentry for an explicit feedback form; it has been removed
and the App links no Sentry code). To report a bug or request a feature,
open an issue at
[github.com/raullenchai/Rapid-MLX/issues](https://github.com/raullenchai/Rapid-MLX/issues)
— what you share there is governed by GitHub, not by the App.

## Local inference server (`rapid-mlx`) — trust boundary

Rapid-MLX Desktop is a **client**. The actual inference work — loading the
model, tokenizing your prompt, generating the response — runs inside a
separate `rapid-mlx` process on your Mac. The app talks to it over
`http://127.0.0.1:<port>` (loopback only; never exposed off-device by
Rapid-MLX Desktop itself).

**Every prompt, every attachment, every chat turn flows through the
`rapid-mlx` binary running on your Mac.** That binary loads the model
from disk, has access to its own working directory, and can write to
its own log files. A malicious build of `rapid-mlx` could:

* Read every prompt and response that flows through the chat surface.
* Exfiltrate prompt content over any outbound network connection it
  chooses to open. (Rapid-MLX Desktop does not restrict the
  subprocess's network access.)
* Return tampered model output — inject false answers, or leak
  prompts back through carefully crafted replies.
* Read locally cached model weights on disk.

### How Rapid-MLX Desktop resolves the `rapid-mlx` binary

`ServerLocator` resolves the binary in two tiers (see
`Sources/Rapid/Server/ServerLocator.swift`):

1. **`RAPID_BIN`** environment variable — explicit dev/test override;
   when present in the app's launch environment it wins
   unconditionally, so power users can point the app at a checkout.
2. **Bundled sidecar** —
   `Rapid-MLX Desktop.app/Contents/Resources/rapid-mlx/bin/rapid-mlx`,
   shipped inside the signed, notarised app. Current release artifacts include
   this engine. Missing bundled engines require reinstalling the full app.

Legacy `~/Library/Application Support/Rapid/runtime-override/` engines are
ignored, even if their writable `VERSION` claims a newer version. Older slim
installations must upgrade to the current full desktop app. Developer builds
without a bundled engine must explicitly configure `RAPID_BIN`.

**A `rapid-mlx` on your `$PATH` (Homebrew, pipx, uv, anything else) is
intentionally never consulted.** The PATH fallback was removed in the
v0.8.10 cutover: the desktop and CLI versions would drift silently, and
the app's "up to date" claim would lie about whichever copy actually
answered. A hostile shim on `$PATH` therefore never serves your prompts.
Desktop verifies the bundle's outer code-signature resource seal, including
the shipped Python payload, against the pinned release signing identity. This is not a promise of isolation from malware already running as
your user: such a process may modify your launch environment or other writable
files. `RAPID_BIN` deliberately remains an explicit code-execution override.

### Verifying what's actually running

* The app uses its bundled engine. Legacy `runtime-override` content is not
  executed automatically and need not be deleted during an upgrade.
* **`RAPID_BIN` outranks the bundle**, so confirm it is
  not set in the environment the app launches from. Anything already
  running as your user — you, a shell profile, a launch agent, or
  user-level malware via `launchctl setenv` — can set it, so treat an
  unexpected `RAPID_BIN` as a red flag, not a curiosity: check with
  `launchctl getenv RAPID_BIN`, unset it (`launchctl unsetenv
  RAPID_BIN`, and remove it from any shell/launch-agent config), and
  relaunch.
* **Source is open** at
  [github.com/raullenchai/Rapid-MLX](https://github.com/raullenchai/Rapid-MLX);
  releases publish wheels + PyPI artifacts. Inspect the workflow
  that built a release if you need to audit the supply chain.
* Want the CLI on your `$PATH` for terminal use? `brew install
  rapid-mlx` (Homebrew core) — it is a separate install and does not
  affect which binary the desktop app runs.

For reports of malicious `rapid-mlx` distributions, follow the
disclosure process in `SECURITY.md`. The bundled sidecar is in scope
for Rapid-MLX Desktop's security report channel; user-installed
distributions are out of scope but we will help triage.

## Third-party services

* **Telemetry collector** — Cloudflare Workers + R2 storage. Subject
  to Cloudflare's data processing terms.
* **Auto-update channel** — signed production builds use Sparkle to poll
  `https://dl.rapidmlx.com/appcast.xml` every six hours. Sparkle sends a
  standard app/version user agent but no system profile
  (`SUSendsSystemProfile=false`), unique identifier, chat content, or usage
  data. It verifies every update archive with the Ed25519 public key embedded
  in the signed app, downloads in the background when enabled, and installs
  the prepared update when Rapid-MLX next quits normally.

  During the migration, ``UpdateChecker`` also polls
  `https://rapidmlx.com/api/desktop-update?v=<app-version>` on launch
  and every 6 hours while running. This is a thin Cloudflare Worker
  that returns the **byte-identical** release manifest the public R2
  object (`https://dl.rapidmlx.com/latest.json`) serves, while also
  counting the poll as an aggregate active-install signal. **The only
  data the request sends is the app's own version** (the `?v=` query,
  the same value already in the `User-Agent: Rapid-Desktop/<version>`
  header) — no device fingerprint, no unique ID, nothing about your
  usage. The Worker records only aggregate counts (version and
  Cloudflare-derived country) and **never stores your IP address**.
  You can turn the check off entirely: set the environment variable
  `RAPIDMLX_NO_UPDATE_CHECK=1` (or the cross-tool `DO_NOT_TRACK=1`),
  which skips the request completely — no poll, no signal. No GitHub
  API call, no PAT, no proxy of GitHub — those were the v0.5 shape and
  were retired in v0.6.12 (PR rapid-desktop#225 + rapidmlx.com#8). When a newer release is available the app
  surfaces the existing in-app version status. **The app never downloads or
  installs an update itself.** Everything past "a newer version exists" is
  Sparkle's, and only on builds carrying an injected Sparkle public key
  (signed releases):
  * **Ed25519 signature over every downloaded update.** Sparkle fetches its
    own appcast over HTTPS and refuses any payload whose EdDSA signature does
    not verify against the public key baked into the app bundle at build time.
  * **Apple code-signing continuity.** Before replacing the bundle Sparkle
    checks that the update is signed by the same identity as the running app.
    Production releases are **Developer ID Application signed** (team
    `73WQ7ZGSWC`, MachineFi Inc.), hardened-runtime, notarised and stapled,
    so an update signed by any other team is rejected.
  * **Installed on quit, never over a running bundle**, and Sparkle handles
    the authorisation prompt itself when `/Applications` is not writable.
  * **Unsigned and local development builds have no updater at all.** With no
    public key there is nothing to verify against, so those builds only report
    version status; there is no in-app download or install path to fall back
    to.

  If you want to side-step the in-app updater entirely you can
  download the DMG from the
  [GitHub Releases page](https://github.com/raullenchai/Rapid-MLX/releases/latest)
  and verify its origin yourself before installing.
* **Search and tool providers** — when the model calls the
  web-search tool, the search query (never your whole conversation)
  is sent to the configured provider per their own privacy policy.
  The default backend is Keenable's keyless endpoint
  (`api.keenable.ai`) — no account, no API key; the request carries
  the query plus standard connection metadata (such as your IP
  address), nothing more. You can switch to Parallel, Tavily,
  Brave, or the DuckDuckGo scrape — or add your own key — in
  Settings → Tools. When Keenable is unreachable the tool retries the
  query against DuckDuckGo. Rapid-MLX Desktop is a passthrough.

* **Cloud conversations (optional)** — in versions that offer cloud models,
  a conversation you start in the cloud is marked "Cloud" throughout. When
  you send a message there, the text of that conversation goes to QuickSilver
  Pro (`quicksilverpro.io`) and the provider of the model you use, under their
  privacy policies. Your other conversations, memories, custom instructions,
  attachments and folders are not sent, and a conversation on this Mac never
  moves to the cloud by itself. The request also carries today's date and your
  time zone. The cloud model may ask this Mac to use the web search, web page
  and weather tools that are on in Settings → Tools; what they return is part of
  that conversation and is sent with it. Connectors are not offered to it. Signing in sends this Mac's name and a public
  key; the matching private key stays in macOS Keychain. While you are signed
  in, the App asks the service for your account's email and remaining credit.
  Settings → Cloud signs you out or turns all of this off.

## Contact

privacy@rapidmlx.com
