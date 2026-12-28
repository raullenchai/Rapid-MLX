# rapid-voice-input

Turns one recording into text while it is being spoken, for the microphone button in the chat box.
The language is detected from the audio. Chinese and English are included; for German, French, Japanese,
Cantonese, Korean, Spanish, Italian, Portuguese, Dutch, Swedish, Norwegian and Danish it asks the app for
one more model file the first time.

**License: GPL-3.0-or-later**, unlike the rest of this repository, because it contains
[TinyASR](https://github.com/dkaraush/tinyasr) (`vendor/tinyasr`, unmodified). To keep the two apart:

- the app only starts this program and talks to it over pipes (`Sources/Rapid/Voice/VoiceTranscriber.swift`);
- no code from this directory is copied into the app, and none of the app's code is used here;
- `RAPID_VOICE_INPUT=0 scripts/build.sh` builds the app without it.

The protocol is described at the top of `src/main.rs`. `scripts/build-voice-input.sh` builds the program
and fetches the models it needs; `scripts/smoke-voice-input.sh` speaks a sentence to the result.
