# The agent harness answers every Desktop chat

- **Status:** Accepted
- **Scope:** Rapid-MLX Desktop, chats about local and cloud models
- **Amends:** [harness choice](2026-10-25-built-in-chat-harness-pydanticai.md),
  [owner topology](2026-10-25-chat-owner-topology.md)

## Why

Desktop had two chat engines: a loop inside the app and the persistent harness,
which was an opt-in. Every feature had to be built twice, and cloud models would
have needed a third path for tools. One engine now answers local, cloud, folder and
temporary chats, with the same tools, approvals, recovery and history.

## Decision

| Chat | Engine |
| --- | --- |
| New, local model | Harness, unless *Use the Previous Chat Engine* is on |
| Begun with the previous engine | Moves to the harness with its next message and brings its visible history along |
| Answered by the harness before | Stays on the harness, whatever the setting |
| Cloud or folder | Always the harness |
| Temporary | The engine in use when it was opened |

The setting lives under **Settings → Experimental** and exists for one purpose: a way
back if the harness cannot run on somebody's Mac. Its preference key is new. Turning
the former experiment off never meant choosing the previous engine, so that old value
is ignored. The previous loop is removed once a release cycle shows nobody needs it.

Cloud chats get web search, web pages and weather only. Custom instructions, memories,
files and folders stay on the Mac.

## What the owner process gained

- **Handover.** An app update must not keep talking to the previous version. A newer
  build asks an idle owner that declares `retire_v1` to exit, then starts its own. No
  process is ever signalled; an owner that is answering is left alone.
- **Temporary chats.** `RAPID_MLX_CHAT_TEMPORARY_FOR=<app pid>` starts an owner that
  keeps its database and attachments in memory, asks the engine not to save prompt
  caches, never creates its own home directory, and lives exactly as long as the app
  process and that directory.
- **Storage** is schema 5. Schema 4, the only other one released, is upgraded in place.

## Verification

The GUI journeys run the real harness beside the scripted model server
(`apps/rapid-mac/scripts/make-fake-engine.sh`); `ChatOwnerRealTests` runs the real
process from Swift. Speed and task gates are those of the harness decision record.

## Going back

Turn the setting on for one Mac. For a release, make `ChatBackendConfig` default to
`.legacy`: chats the harness has answered keep working because they never move back.
