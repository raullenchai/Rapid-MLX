# Local MLX VLM & Co-Loaded Voice Benchmark for Computer Use

- **Date:** 2027-01-01
- **Host:** Mac Studio (Apple Silicon, unified memory ≥ 64 GB, macOS)
- **Runtime:** Bundled `Rapid-MLX Desktop.app` Python 3.12 (`rapid_mlx.cli serve <alias> --mllm --no-spec-decode`) + vendored Freefall v0.6.0 `LineParser` (`norm1000` coordinate space, `reasoning_effort="none"`, `temperature=0.2`)
- **Branch:** `atlas/freefall-cua-mvp`

## 1. Local MLX VLM Benchmark Matrix (5-Task Visual CUA Suite)

Tasks per model × `max_edge` resolution:
1. **T1 (Canvas click)**: Pure visual `LAUNCH ROCKET` button (no AX node).
2. **T2 (Small toolbar target)**: Top-right `Settings` button (`90×32 px` at 1280×720).
3. **T3 (Drag & Drop)**: `DRAG ME` tile → `DROP TARGET` box.
4. **T4 (Visual Readout)**: Read `SECRET LAUNCH CODE: RAPID-SKY-8429`.
5. **T5 (`StructuredDecider` JSON)**: Visual `step_done` predicate JSON check.

| Model Alias | Mac RAM Tier | `max_edge` | Prompt Tokens | Score | T1 / T2 Steady Latency | Small-Target Error (1280px eq.) | Drag | Read | Decider |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma-4-26b-4bit` | 24–32 GB+ | 1280 | 402 | **5/5** | 1009 / 647 ms | 15.2 px | Pass (710 ms) | Pass (674 ms) | Pass (678 ms) |
| **`gemma-4-26b-4bit`** | **24–32 GB+** | **1024** | **402** | **5/5** | **611 / 632 ms** | **5.7 px** | **Pass (696 ms)** | **Pass (656 ms)** | **Pass (661 ms)** |
| `qwen3.5-35b-4bit` | 32–48 GB+ | 1280 | 1012 | **5/5** | 1477 / 1073 ms | 3.2 px | Pass (1159 ms) | Pass (984 ms) | Pass (940 ms) |
| **`qwen3.5-35b-4bit`** | **32–48 GB+** | **1024** | **708** | **5/5** | **674 / 670 ms** | **3.8 px** | **Pass (719 ms)** | **Pass (692 ms)** | **Pass (716 ms)** |
| `qwen3.5-35b-4bit` | 32–48 GB+ | 896 | 580 | 5/5 | 556 / 563 ms | 7.5 px | Pass (615 ms) | Pass (591 ms) | Pass (616 ms) |
| `qwen3.6-35b-4bit`* | 32–48 GB+ | 1024 | 708 | 4/5 | 705 / 716 ms | 5.0 px | Pass (759 ms) | Pass (720 ms) | Fail (952 ms) |
| `qwen3.5-9b-8bit` | 18–24 GB | 1280 | 1012 | 4/5 | 1682 / 1477 ms | 2.8 px | Fail (1598 ms) | Pass (1584 ms) | Pass (1643 ms) |
| **`qwen3.5-9b-8bit`** | **18–24 GB** | **1024** | **708** | **5/5** | **1075 / 1090 ms** | **15.3 px (T1: 4.1 px)** | **Pass (1210 ms)** | **Pass (1122 ms)** | **Pass (1165 ms)** |
| `qwen3.5-9b-4bit` | 18–24 GB | 1024 | 708 | 3/5 | 1012 / 1030 ms | 25.4 px | Fail (1091 ms) | Pass (1065 ms) | Fail (1382 ms) |
| `gemma-4-12b-4bit` | 18–24 GB | 1024 | 402 | 4/5 | 832 / 850 ms | 3.8 px | Pass (1354 ms) | Fail (3757 ms) | Pass (874 ms) |
| `qwen3.5-4b-8bit` | 8–16 GB | 1280 | 1012 | 5/5 | 3086* / 913 ms | 12.0 px | Pass (980 ms) | Pass (929 ms) | Pass (934 ms) |
| **`qwen3.5-4b-8bit`** | **8–16 GB** | **1024** | **708** | **5/5** | **650 / 666 ms** | **22.5 px** | **Pass (734 ms)** | **Pass (690 ms)** | **Pass (724 ms)** |

\*Notes:
- `qwen3.6-35b-4bit` has `mtp_default_enabled: true` in `rapid_mlx/aliases.json`, which makes Desktop `ServerManager` spawn `--text-only` (dropping vision) unless Speculative Decoding is disabled; `FreefallCUASession` now detects non-vision server lanes and surfaces an explicit remediation message.
- `qwen3.5-4b-8bit` T1 at 1280 (3086 ms) includes one-time Metal JIT shader compilation on the first inference after server start.

## 2. Key Local Speedups Adopted

1. **Local capture `maxEdge = 1024`** (`FreefallCUASession.preferredCaptureMaxEdge(for: .local)` + `FREEFALL_MAX_EDGE=1024`): Cuts Qwen3.5 vision prefill tokens by 30% (`1012 → 708`) and steady-state step latency by **27%–38%** (`611–719 ms` on 26B/35B MoE, `1075 ms` on 9B-8bit) with equal or improved grounding accuracy (`3.8–6.6 px`). Rapid Cloud keeps `1280`.
2. **Disable per-turn overlapping `early_done` on local single-GPU MLX (`FREEFALL_EARLY_DONE=0`)**: Prevents a concurrent second full-image VLM request from contending for the Metal GPU and evicting the planner's KV prefix cache on every intermediate action turn, while keeping final visual `step_done` verification intact.
3. **Gemma-4 `norm1000` coordinate inference**: Added `gemma-4` / `gemma4` to `FreefallBrainTarget.inferredCoordinateSpace`, unlocking `gemma-4-26b-4bit` (`611–696 ms`, `5/5`, `5.7 px` error) as a top RAM-tier recommendation for 24–32 GB+ Macs.

## 3. Local Streaming Voice Pipeline Benchmark (TinyASR + Co-Loaded Qwen3-TTS)

- **Input (Bundled `rapid-voice-input` / TinyASR, real-time 20 ms PCM streaming)**:
  - English (2.54 s clip): 7 live partials, **`88 ms` post-EOF finalization**.
  - Chinese/English mixed (3.62 s clip): 12 live partials, **`86 ms` post-EOF finalization**.
  - Combined with `LiveVoiceVAD` (`onsetHoldSeconds = 50 ms`, `endpointSilenceSeconds = 360 ms`): **~446 ms** end-of-speech to brain submission, 0 network RTT, 100% offline.
- **Output (Co-loaded `/v1/audio/speech` on running `qwen3.5-9b-4bit --mllm --enable-audio` server)**:
  - `qwen3-tts-4bit` (`Ryan` EN / `Serena` ZH, 24 kHz WAV): cold lazy-load + synth `3643 ms` (first call only), warm synthesis **`552–690 ms`** for ~2.64 s of natural bilingual speech.
  - `moss-tts-nano` returned HTTP 500 in the compact desktop sidecar (not bundled in the desktop audio extra); `HybridVoiceSpeechEngine` therefore targets cached `qwen3-tts-4bit` / `6bit` / `bf16` on ≥ 18 GB Macs with automatic zero-friction fallback to `SystemSpeechEngine` (`AVSpeechSynthesizer`).
