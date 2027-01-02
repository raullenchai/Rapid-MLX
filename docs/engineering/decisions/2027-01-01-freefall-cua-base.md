# Adopt Freefall (MIT) as Rapid-MLX's Visual Computer Use Base

- **Status:** Ready for production PR (rebased on `v1.3.0`)
- **Owner:** Atlas (architecture & integration)
- **Date:** 2027-01-01

## Context

Our earlier live CUA prototype (`atlas/skydive-low-latency-mvp`) relied solely on
macOS Accessibility (`AXUIElement` via `PerceptionSession`) with no screen
capture, no pixel grounding, no drag-and-drop, and no interactive confirmation
gate. Real consumer tasks — shopping, booking flights, ordering food, checking
and sending email, and editing photos or videos — routinely depend on:

1. **Visual perception & pixel grounding** (image tiles, seat maps, calendars,
   canvases, timelines, and custom web/Electron widgets lacking rich AX labels).
2. **Drag-and-drop & pointer manipulation** (sliders, timelines, files).
3. **Non-bypassable local confirmation gates** before paying, buying, sending
   emails/messages, deleting items, or entering credentials.
4. **Strong vision-language brains**: OpenAI Skydive relies on cloud GPT-6
   vision models; Rapid Desktop 1.3 already ships Rapid Cloud (`gpt-6-luna` and
   `claude-haiku-5-5` with $0.05 free starter credit — ~40 tasks at ~$0.0012/task
   per Freefall's benchmarks), while local MLX VLMs (`Qwen3.5-4B/9B/27B/35B`)
   offer a 100% private offline option.

## Decision

Adopt **[walidboulanouar/freefall](https://github.com/walidboulanouar/freefall)**
(`v0.6.0`, commit `fa158a33c32015ba89e0bc81e23e38678ca09824`, **MIT License**) as
Rapid-MLX's visual Computer Use eyes, hands, safety gate, and streaming action
loop, integrated cleanly under Rapid's Skydive Voice UI and 1.3 Cloud/Local
model architecture:

1. **Verbatim vendoring (MIT)**:
   - Python Brain: `rapid_mlx/cua/_vendor/freefall/` + `LICENSE-FREEFALL-MIT`,
     launched via `python -m rapid_mlx.cua.freefall_brain` on loopback
     `127.0.0.1` with mutual HMAC `FREEFALL_OWNER_TOKEN` authentication and
     `FREEFALL_EXIT_WITH_APP=1`. Requires zero additional Python packages beyond
     Rapid's existing bundled runtime.
   - Swift macOS libraries: `apps/rapid-mac/Vendor/Freefall/Sources/{FreefallCore,FreefallClient}`
     + `LICENSE` staged into `Contents/Resources/Licenses/Freefall-LICENSE.txt`
     via `stage-licenses.sh`. Uses pure Apple frameworks (`ScreenCaptureKit`,
     `ApplicationServices`, `Vision`, `AppKit`, `Carbon`) with zero external
     SPM dependencies.
2. **Unified single-app TCC permissions**:
   - `FreefallClient` runs in-process inside `Rapid-MLX Desktop.app`, so the
     user grants Screen Recording, Accessibility, Microphone, and optional Input
     Monitoring to one app (`Rapid-MLX Desktop`), while the Python brain needs
     no macOS permissions.
3. **Cloud-first (1.3 flow) + Local Private MLX VLM switching**:
   - Defaults to Rapid Cloud (`gpt-6-luna` / `claude-haiku-5-5`) reusing Rapid
     1.3's canonical `CloudAccountModel`, `CloudNoticeCard`, `CloudChatError`,
     and `CloudSettingsPanel` sign-in/credit flow directly (no duplicate Cloud
     auth UI), with `FREEFALL_MAX_TOKENS=2648` headroom for default-thinking
     cloud models.
   - One click switches to Local Private mode backed by Rapid-MLX's resident
     MLX VLM (`http://127.0.0.1:{port}/v1`, `FREEFALL_REASONING_EFFORT=none`,
     `FREEFALL_MAX_EDGE=1024`, `FREEFALL_EARLY_DONE=0`, RAM-tier golden picks
     including `gemma-4-26b-4bit`, `qwen3.5-35b-4bit`, `qwen3.5-9b-8bit`, and
     `qwen3.5-4b-8bit`).
   - Uses Freefall's `floor` gate profile (`FREEFALL_GATE_PROFILE=floor`) with
     split verification (`split:structured:<provider>|local`): non-bypassable
     floating `Confirm` pill on payments, sends, deletes, credentials, and
     system dialogs while allowing safe visual/canvas clicks without false nags.
4. **Native Skydive Voice & HUD**:
   - Pairs `FreefallClient.ClientSession` and `OverlayController` with Rapid's
     native `LiveVoiceSession` (`TinyASR` subprocess + `HybridVoiceSpeechEngine`
     for co-loaded local `Qwen3-TTS` with automatic `AVSpeechSynthesizer`
     fallback) and fixed-frame `LiveCUAHUD` (`panel.sharingType = .none` so
     ScreenCaptureKit never captures Rapid's own HUD).

## Consequences

- Supersedes the legacy goal-form Computer Use UI in `ComputerUseView`.
- Requires macOS Screen Recording + Accessibility permissions on first use
  (and optional Input Monitoring for full Drive cursor takeover; gracefully
  falls back to Background mode when Input Monitoring is not yet granted).
- Keeping vendored Freefall source unmodified lets future upstream Freefall
  releases sync cleanly.
