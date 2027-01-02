"""Speech-to-text on this computer: a small catalog of open models, run by
ONNX Runtime on the CPU through onnx-asr.

Specs: `parakeet:v3`, `canary:180m-flash`, `whisper:small`, `whisper:turbo`.
A model is fetched once with `freefall speech-model install <spec>`, pinned to
one revision and checked against the hashes below. After that nothing leaves
the machine to transcribe.

Needs the `local-stt` extra (onnx-asr, onnxruntime, numpy). Freefall.dmg's
brain ships with it (hashed in scripts/brain-lock.txt) and install.sh adds it
on Python 3.12 or 3.13. Nothing installs Python packages at runtime: only
the model files are downloaded, each checked against its SHA-256.
"""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable

from .speech_worker import SpeechWorker

if TYPE_CHECKING:
    import httpx

RATE = 16_000
THREADS = 4  # more is slower for Parakeet on the machines measured
CHUNK = 1 << 20


UNSUPPORTED = (
    "On-device speech needs Python 3.12 or 3.13; Freefall runs on "
    f"{sys.version_info[0]}.{sys.version_info[1]} here. Install Python 3.13, delete the .venv folder in the Freefall folder, then run: make app"
)


NO_RUNTIME = (
    "On-device speech is not part of this brain (the local-stt extra). Freefall.dmg includes it; "
    "for a source install with Python 3.12 or 3.13, run in the Freefall folder: make app"
)


class LocalSpeechError(RuntimeError):
    """The local model cannot run. The message is for the user.

    `detail`: the whole reason, for brain.log, when the message is the short
    line push to talk shows (the app's overlay fits 40 characters)."""

    def __init__(self, message: str, detail: str | None = None):
        super().__init__(message)
        self.detail = detail or message


@dataclass(frozen=True)
class LocalModel:
    folder: str
    repo: str
    revision: str
    files: dict[str, tuple[str, int, str]]  # saved name: (name in the repo, bytes, sha256)
    kind: str  # onnx-asr's model type
    variant: str  # the file name suffix onnx-asr looks for
    languages: tuple[str, ...] = ()  # must be told the language, one of these; () detects it
    # Older revisions that also serve some of these exact files, tried in order
    # when `revision` answers 404 or other bytes: upstream repos rewrite their
    # history, and the hashes, not the revision, decide what is installed.
    older: tuple[str, ...] = ()


MODELS = {
    # 0.3.0 pinned 36f28a2, which upstream removed on 17 Dec 2026. 676e7df
    # serves the same four files byte for byte.
    "parakeet:v3": LocalModel(
        "parakeet-tdt-0.6b-v3-int8",
        "istupakov/parakeet-tdt-0.6b-v3-onnx",
        "676e7dfc730a954fba4463b3c03611ab513fa273",
        {
            "config.json": ("config.json", 131, "7bca5613d27a6afbd685bc7fed04a216e75370c5e62db1d14dbd97bbdc8b29cd"),
            "vocab.txt": ("vocab.txt", 93939, "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
            "decoder_joint-model.int8.onnx": (
                "decoder_joint-model.int8.onnx",
                18202004,
                "eea7483ee3d1a30375daedc8ed83e3960c91b098812127a0d99d1c8977667a70",
            ),
            "encoder-model.int8.onnx": (
                "encoder-model.int8.onnx",
                652183999,
                "6139d2fa7e1b086097b277c7149725edbab89cc7c7ae64b23c741be4055aff09",
            ),
        },
        "nemo-conformer-tdt",
        "int8",
        older=(
            "52f237ef8ceb35228717b31a9f689eec2b5d704b",  # config.json and vocab.txt
            "30888a17aa193ffcca9f8c9348bc03cee370bcc5",  # vocab.txt and both weights
        ),
    ),
    # The int8 encoder invents text on CPUs without VNNI (Intel Macs), so this
    # pairs the full-precision encoder with the int8 decoder. 0.3.0 pinned
    # a9b578f, which upstream removed; no revision left serves its weights, so
    # these are a5a8427's re-exported weights (checked by transcribing).
    "canary:180m-flash": LocalModel(
        "canary-180m-flash-mix",
        "istupakov/canary-180m-flash-onnx",
        "a5a8427ca53ed2a2f3e7ef61b7bb5fe9c77b50cb",
        {
            "config.json": ("config.json", 193, "9aaa81c1b2c812b338e9ad4fbe008ce5e8f0dea54adcf7730b5409af0e494734"),
            "vocab.txt": ("vocab.txt", 53555, "2dae6fc7815f9640645e0c765522b278ee0cef49b482d91f6913e334628d3e77"),
            "decoder-model.mix.onnx": (
                "decoder-model.int8.onnx",
                85230868,
                "ee46ef52e0c998483814808e6fac5e7bb004e1356aadd478b237fb15798fc5bd",
            ),
            "encoder-model.mix.onnx": (
                "encoder-model.onnx",
                497185209,
                "26bb3b5d51019dc52ab2896204e39544b1df38612c36a9f653db44380fa37bff",
            ),
        },
        "nemo-conformer-aed",
        "mix",
        ("en", "de", "es", "fr"),
    ),
    "whisper:small": LocalModel(
        "whisper-small-quantized",
        "onnx-community/whisper-small",
        "36050c46d777d46dc4b5f43f6d90574fc38f8732",
        {
            "config.json": ("config.json", 2227, "457854d452f17661e197d74aee12b8e74fb75ba30ebfaa7426d0d61ea1e08a18"),
            "vocab.json": ("vocab.json", 1036584, "50d6a919f0a0601d56a04eb583c780d18553aa388254ba3158eb6a00f13e2c1a"),
            "added_tokens.json": (
                "added_tokens.json",
                34604,
                "9715fd2243b6f06a5858b5e32950d2853f73dd5bc201aafcf76f5082a2d8acd1",
            ),
            "encoder_model_quantized.onnx": (
                "onnx/encoder_model_quantized.onnx",
                92326160,
                "a43a83f3c5361cd591cfa7c36f14b43cf7cb22f47a415cc14a8d557be800fa92",
            ),
            "decoder_model_merged_quantized.onnx": (
                "onnx/decoder_model_merged_quantized.onnx",
                156750845,
                "ec07c3cbb64172c39791e26ee870a65ac22b458c36722bfe2776b3dbf741e0c9",
            ),
        },
        "whisper",
        "quantized",
    ),
    "whisper:turbo": LocalModel(
        "whisper-large-v3-turbo-quantized",
        "onnx-community/whisper-large-v3-turbo",
        "360ebcde2559d60bb474678be3c1de9ef347d01a",
        {
            "config.json": ("config.json", 1332, "35cd83669f75bc2867f3b3a4461850392d5e308cd6ea951c3700539883c28df1"),
            "vocab.json": ("vocab.json", 1036558, "e2aa043ef015641d363d8288e7c241c85e36a5c761fb303598e0710233344387"),
            "added_tokens.json": (
                "added_tokens.json",
                34648,
                "3c51f66c4c21f9e126970078f11ae77a78c74aee8df606ee9daba86e467108e0",
            ),
            "encoder_model_quantized.onnx": (
                "onnx/encoder_model_quantized.onnx",
                644822195,
                "d2f853dc3254fdc0079f55dd4433ea716ac98ec5574d3b475f288f2a77cebba9",
            ),
            "decoder_model_merged_quantized.onnx": (
                "onnx/decoder_model_merged_quantized.onnx",
                439936716,
                "61481bd3be3a445d5a4b9070e8f8b2c6cc4fbbbbdc9f0e7ed048a132b8b84e0d",
            ),
        },
        "whisper",
        "quantized",
    ),
}
DEFAULT = "parakeet:v3"


def is_local(spec: str) -> bool:
    return spec in MODELS


# The loopback Whisper server's vendor name (stt.LocalWhisper).
LOCAL_VENDOR = "whisper-local"


def voice_stays_local(config) -> bool:
    """True when speech-to-text is the loopback Whisper server or a speech
    model the brain runs itself ("Voice stays on this Mac"). Live mode, which
    streams the mic to its model, is refused then. Here, not in stt, so the
    brain can say it in session.created before the speech clients load."""
    from ..config import split_spec

    return split_spec(config.stt)[0] == LOCAL_VENDOR or is_local(config.stt)


def models_root() -> Path:
    root = os.environ.get("FREEFALL_MODELS_DIR")
    if root:
        return Path(root).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Freefall/models"
    return Path.home() / ".freefall/models"


def model_dir(spec: str) -> Path:
    return models_root() / MODELS[spec].folder


def other_copies() -> list[Path]:
    """Model folders of another app that may hold the same files (Handy)."""
    return [Path.home() / "Library/Application Support/com.pais.handy/models"] if sys.platform == "darwin" else []


def python_supported() -> bool:
    """The versions the extra's pins have wheels for (pyproject.toml)."""
    return (3, 12) <= sys.version_info[:2] < (3, 14)


def runtime_available() -> bool:
    """Whether the `local-stt` extra is installed. pip and uv write INSTALLER
    after a package's files, so an interrupted install does not count."""
    try:
        return all(
            importlib.metadata.distribution(d).read_text("INSTALLER") for d in ("onnx-asr", "onnxruntime", "numpy")
        )
    except importlib.metadata.PackageNotFoundError:
        return False


def problem(spec: str) -> str | None:
    """Why this model cannot run now and what to do about it, or None."""
    fix = f"Download it in Settings > Voice, or run: freefall speech-model install {spec}"
    if not python_supported():
        return UNSUPPORTED
    if not runtime_available():
        return NO_RUNTIME
    if not installed(spec):
        return f"The speech model {spec} is not downloaded. {fix}"
    return None


# Parakeet detects these languages itself and takes no language option.
# https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3
_PARAKEET_V3_LANGUAGES = frozenset("en es fr de bg hr cs da nl et fi el hu it lv lt mt pl pt ro sk sl sv ru uk".split())


def _whisper_languages(spec: str) -> set[str]:
    """The codes a Whisper export knows: one <|xx|> token per language (Turbo
    adds <|yue|>)."""
    tokens = json.loads((model_dir(spec) / "added_tokens.json").read_text(encoding="utf-8"))
    if not isinstance(tokens, dict):
        raise ValueError("invalid Whisper token table")
    return {t[2:-2] for t in tokens if re.fullmatch(r"<\|[a-z]{2,3}\|>", t)}


def _knows(spec: str, code: str) -> bool:
    model = MODELS[spec]
    if code in model.languages or (spec == "parakeet:v3" and code in _PARAKEET_V3_LANGUAGES):
        return True
    if model.kind != "whisper":
        return False
    try:
        return code in _whisper_languages(spec)
    except (OSError, ValueError):
        return False  # not downloaded, being removed, or unreadable: no match


def _by_language(language_hint: str) -> list[str]:
    """The catalog with the models that know the spoken language first. Ties,
    automatic detection and a language no model knows keep catalog order."""
    from .languages import normalize_language

    try:
        code = normalize_language(language_hint)
    except ValueError:
        code = ""  # a bad setting must not replace the configured speech's error
    return sorted(MODELS, key=lambda spec: not _knows(spec, code)) if code else list(MODELS)


def downloaded(exclude: str | set[str] = "", *, language_hint: str = "") -> str | None:
    """A speech model on this computer that can run now, other than `exclude`:
    push to talk's fallback when the configured speech-to-text cannot work.
    One that knows `language_hint` comes before one that does not."""
    skipped = {exclude} if isinstance(exclude, str) else exclude
    for spec in _by_language(language_hint):
        if spec not in skipped and problem(spec) is None:
            return spec
    return None


def installed(spec: str) -> bool:
    """Sizes only: the hashes were checked when the files were written."""
    folder = model_dir(spec)
    for name, (_, size, _) in MODELS[spec].files.items():
        # A concurrent removal can race separate checks for type and size.
        try:
            info = (folder / name).stat()
        except OSError:
            return False
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            return False
    return True


def _verified_file(path: Path, size: int, sha: str) -> bool:
    """A previous install may already have the right file, even after a cancellation."""
    try:
        if not path.is_file() or path.stat().st_size != size:
            return False
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == sha
    except OSError as exc:
        raise LocalSpeechError(f"Cannot read the speech model: {exc.strerror or exc}") from exc


# Windows: another installer or a virus scan can briefly hold the destination
# open; retry only the rename, never the download (same pattern as catalog.py).
SHARING_RETRY_S = (0.001, 0.004, 0.016, 0.032, 0.064)


def _replace_file(src: Path, dst: Path) -> None:
    for delay in SHARING_RETRY_S:
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32):
                raise
            time.sleep(delay)
    os.replace(src, dst)


def ca_problem() -> str | None:
    """httpx loads SSL_CERT_FILE, or else SSL_CERT_DIR, when it builds a
    client, so a path that is not there fails every download. One line that
    names the variable and the path, or None."""
    for var, exists in (("SSL_CERT_FILE", os.path.isfile), ("SSL_CERT_DIR", os.path.isdir)):
        path = os.environ.get(var)
        if path:
            if exists(path):
                return None
            return (
                f"{var} names {path}, which does not exist. "
                f"Point {var} at your CA certificates or unset it, then try again."
            )
    return None


def _mb_hint(size: int) -> str:
    """Add a decimal estimate for large files alongside the exact byte count."""
    return f" ({size / 1_000_000:.1f} MB)" if size >= 1_000_000 else ""


def _check_install_space(folder: Path, model: LocalModel) -> None:
    """Reject a definite shortfall before copying or requesting the first file."""
    try:
        free = shutil.disk_usage(folder).free
        # Count only absent files. Existing files may be reusable or need
        # replacing, and the actual writes still handle changes in free space.
        needed = sum(size for name, (_, size, _) in model.files.items() if not (folder / name).exists())
    except OSError:
        return
    if free < needed:
        shortfall = needed - free
        raise LocalSpeechError(
            f"Not enough disk space for the speech model. Missing files need {needed} bytes{_mb_hint(needed)}, "
            f"{free} bytes{_mb_hint(free)} are free. Free at least {shortfall} more bytes{_mb_hint(shortfall)} "
            "and try again."
        )


def install(
    spec: str,
    progress: Callable[[float], None] = lambda _: None,
    *,
    copies: Iterable[Path] | None = None,
    http: httpx.Client | None = None,
) -> Path:
    """Copy or download the model. A file appears under its name only after
    its hash matched, so a stopped download never looks installed."""
    import httpx  # only a download needs it; the brain imports this module at start

    model = MODELS[spec]
    folder = model_dir(spec)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise LocalSpeechError(f"Cannot create the speech model folder: {exc.strerror or exc}") from exc
    _check_install_space(folder, model)
    total = sum(size for _, size, _ in model.files.values())
    done = 0
    client = http

    def connect() -> httpx.Client:
        # Built only when a file needs a download: an install from local
        # copies never reads the CA settings or touches the network.
        nonlocal client
        if client is None:
            if why := ca_problem():
                raise LocalSpeechError(why)
            try:
                client = httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0))
            except OSError as exc:  # ssl.SSLError too: a CA file it cannot read
                raise LocalSpeechError(
                    f"Cannot load the CA certificates for the download ({type(exc).__name__}). "
                    "Check SSL_CERT_FILE and SSL_CERT_DIR, then try again."
                ) from exc
            except (ValueError, ImportError, httpx.InvalidURL) as exc:  # proxy settings, SOCKS without socksio
                raise LocalSpeechError(
                    f"Cannot start the download ({type(exc).__name__}). Check your proxy settings, then try again."
                ) from exc
        return client

    if copies is not None:
        copies = tuple(copies)  # read for every file, so a one-shot iterator must not run out
    try:
        for name, (remote, size, sha) in model.files.items():
            target = folder / name

            # The helper runs within this iteration with these file values.
            def save(chunks: Iterable[bytes], target=target, size=size, sha=sha, done=done) -> bool:
                digest, got = hashlib.sha256(), 0
                fd, temp_path = tempfile.mkstemp(prefix=f"{target.name}.", suffix=".part", dir=folder)
                part = Path(temp_path)
                try:
                    with os.fdopen(fd, "wb") as f:
                        for chunk in chunks:
                            got += len(chunk)
                            if got > size:
                                return False
                            f.write(chunk)
                            digest.update(chunk)
                            progress(min(1.0, (done + got) / total))
                    if digest.hexdigest() != sha:
                        return False
                    _replace_file(part, target)
                    return True
                finally:
                    part.unlink(missing_ok=True)

            def read(path: Path) -> Iterable[bytes]:
                with path.open("rb") as f:
                    while chunk := f.read(CHUNK):
                        yield chunk

            # Do not copy a verified file onto itself. It may be open in a
            # running recognizer and a second copy can need hundreds of MB.
            if _verified_file(target, size, sha):
                done += size
                progress(done / total)
                continue

            sources = (d / model.folder / remote for d in (other_copies() if copies is None else copies))
            gone = 0
            revisions = (model.revision, *model.older)
            try:
                ok = any(p.is_file() and p.stat().st_size == size and save(read(p)) for p in sources)
                for revision in () if ok else revisions:
                    with connect().stream(
                        "GET", f"https://huggingface.co/{model.repo}/resolve/{revision}/{remote}"
                    ) as resp:
                        if resp.status_code == 404:
                            gone += 1
                            continue
                        resp.raise_for_status()
                        if ok := save(resp.iter_bytes(CHUNK)):
                            break
            except httpx.HTTPError as exc:
                raise LocalSpeechError(
                    f"Download failed ({type(exc).__name__}). Check your connection and try again."
                ) from exc
            if not ok and gone == len(revisions):
                raise LocalSpeechError(
                    f"The file {name} of {spec} is no longer where this version of Freefall downloads it from "
                    "(the model's publisher moved it). Update Freefall, or pick another speech model."
                )
            if not ok:
                raise LocalSpeechError(f"The downloaded file {name} is not the expected one. Try again.")
            done += size
    except OSError as exc:
        raise LocalSpeechError(f"Cannot save the speech model: {exc.strerror or exc}") from exc
    finally:
        if http is None and client is not None:
            client.close()
    return folder


def remove(spec: str) -> None:
    folder = model_dir(spec)
    try:
        shutil.rmtree(folder)
    except OSError as exc:
        if isinstance(exc, FileNotFoundError) and not folder.exists():
            return
        raise LocalSpeechError(f"Cannot remove the speech model: {exc.strerror or exc}") from exc


def language(supported: tuple[str, ...]) -> str:
    """The user's first preferred language the model knows, else its first."""
    wanted = [os.environ.get("FREEFALL_SPEECH_LANGUAGE", "")]
    if sys.platform == "darwin":
        try:
            from Foundation import NSLocale

            wanted += list(NSLocale.preferredLanguages())
        except ImportError:
            pass
    wanted.append(os.environ.get("LC_ALL") or os.environ.get("LC_MESSAGES") or os.environ.get("LANG", ""))
    for tag in wanted:
        locale_tag = tag.partition(".")[0].partition("@")[0]
        code = locale_tag.replace("_", "-").split("-")[0].lower()
        if code in supported:
            return code
    return supported[0]


class Model:
    def __init__(self, spec: str):
        import numpy as np
        import onnx_asr
        import onnxruntime as ort

        m = MODELS[spec]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(THREADS, os.cpu_count() or 1)
        opts.log_severity_level = 3
        self.np, self.spec = np, spec
        self.options = {"language": language(m.languages)} if m.languages else {}
        # The codes a per-utterance language hint may name. Whisper exports
        # carry one <|xx|> token per language they know (Turbo adds <|yue|>);
        # onnx-asr refuses a code without one, so any other hint detects.
        self.hint_languages = set(m.languages)
        if m.kind == "whisper":
            self.hint_languages = _whisper_languages(spec)
        self.asr = onnx_asr.load_model(
            m.kind, str(model_dir(spec)), quantization=m.variant, sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def transcribe(self, pcm: bytes, rate: int, language_hint: str = "") -> str:
        np = self.np
        wave = np.frombuffer(pcm[: len(pcm) // 2 * 2], np.int16).astype(np.float32) / 32768
        if rate != RATE and len(wave):
            at = np.arange(int(len(wave) * RATE / rate)) * rate / RATE
            wave = np.interp(at, np.arange(len(wave)), wave).astype(np.float32)
        if len(wave) < RATE // 10:
            return ""
        # The loaded model is shared. Override its default only for this utterance.
        options = {"language": language_hint} if language_hint in self.hint_languages else self.options
        return str(self.asr.recognize(wave, sample_rate=RATE, **options)).strip()


_model: Model | SpeechWorker | None = None
_lock = threading.Lock()  # one load, and one utterance at a time
_isolate = False  # set by preload: only the long-lived server needs the helper
WORKER_FAILED = "On-device speech stopped. Please repeat."


def language_fallback(spec: str, hint: str) -> str | None:
    """The language Canary-style models use instead of an unsupported or
    automatic hint: a code, "" when the speech helper holds it, or None when
    the hint is used as given or the model detects the language itself."""
    from .languages import normalize_language

    model = MODELS.get(spec)
    if model is None or not model.languages:
        return None
    if normalize_language(hint) in model.languages:
        return None
    # A warm model keeps the default it picked at load time, even after the
    # user's language preferences change.
    loaded = _model
    if loaded is not None and loaded.spec == spec:
        # The helper process keeps its decoder options; this one cannot read them.
        return loaded.options["language"] if isinstance(loaded, Model) else ""
    return language(model.languages)


def wants_worker() -> bool:
    """The Mac server loads its model in a helper process (speech_worker).
    Windows cannot pass the helper its socket; a frozen build has no -m."""
    return sys.platform == "darwin" and not getattr(sys, "frozen", False)


def _unload() -> None:
    global _model
    old, _model = _model, None
    if isinstance(old, SpeechWorker):
        old.close()


def _load(spec: str):
    if _isolate:
        try:
            return SpeechWorker(spec, models_root())
        except (OSError, EOFError, ValueError) as exc:
            # The in-process model then works, or raises the reason it cannot.
            print(f"note: speech helper did not start ({type(exc).__name__}), loading {spec} here", file=sys.stderr)
    return Model(spec)


def _run(spec: str, pcm: bytes | None, rate: int = RATE, language_hint: str = "") -> str:
    global _model
    with _lock:
        if _model is None or _model.spec != spec:
            if why := problem(spec):
                raise LocalSpeechError(why)
            _unload()  # free the other one first
            _model = _load(spec)
        if pcm is None:
            return ""
        if isinstance(_model, SpeechWorker):
            try:
                return _model.transcribe(pcm, rate, language_hint)
            except (OSError, EOFError, ValueError):
                _unload()  # never read this request's late reply as the next one's
                raise LocalSpeechError(WORKER_FAILED) from None
        return _model.transcribe(pcm, rate, language_hint)


def preload(spec: str) -> None:
    """Load the model in the background, so the first request does not wait."""
    global _isolate
    if problem(spec) is None:
        if not _isolate and wants_worker():
            _isolate = True
            atexit.register(_unload)
        threading.Thread(target=_run, args=(spec, None), name="speech-model", daemon=True).start()


class LocalTranscription:
    def __init__(self, spec: str, language_hint: str = ""):
        self.name = spec
        self.language_hint = language_hint
        self.last_ms = 0.0

    async def warm(self) -> None:
        """Load the model now (seconds), so the first request does not wait."""
        await asyncio.to_thread(_run, self.name, None)

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        t0 = time.perf_counter()
        text = await asyncio.to_thread(_run, self.name, pcm, rate, self.language_hint)
        self.last_ms = (time.perf_counter() - t0) * 1000
        return text
