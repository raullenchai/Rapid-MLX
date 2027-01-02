"""Audio: sources (WAV, mic), energy VAD, pluggable STT, voice pipeline."""

from .._lazy import lazy_exports

__all__ = [
    "EnergyVAD",
    "FakeSTT",
    "VoiceEvent",
    "VoicePipeline",
    "make_stt",
    "mic_chunks",
    "read_wav",
    "rms_dbfs",
    "wav_chunks",
    "write_wav",
]

# Loaded on first use (see _lazy): importing one submodule does not load the
# speech-to-text clients and their HTTP library.
__getattr__, __dir__ = lazy_exports(
    __name__,
    globals(),
    {
        **dict.fromkeys(("mic_chunks", "read_wav", "wav_chunks", "write_wav"), ".sources"),
        **dict.fromkeys(("FakeSTT", "make_stt"), ".stt"),
        **dict.fromkeys(("EnergyVAD", "rms_dbfs"), ".vad"),
        **dict.fromkeys(("VoiceEvent", "VoicePipeline"), ".voice"),
    },
)
