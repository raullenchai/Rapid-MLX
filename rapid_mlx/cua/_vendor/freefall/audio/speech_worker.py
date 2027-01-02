"""One on-device speech model in a helper process, for the long-lived server.

Building the ONNX Runtime sessions holds the Python interpreter lock for
seconds, even on a background thread, so the server's WebSocket loop stopped
answering connection checks and Stop while a model loaded (public #3435).
The helper does that work in its own interpreter; the server thread only
waits on a socket, which releases the lock.

An anonymous socket pair carries length-prefixed bytes, never pickles. Only
one request is in flight (local_speech._lock). The helper gets no provider
keys or owner token, and exits when its socket closes.
"""

from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import sys
from pathlib import Path

# Loading a large model on a slow Mac and one long utterance both fit in this.
TIMEOUT_S = 300
# What the helper needs: language() reads the locale and FREEFALL_SPEECH_LANGUAGE.
KEEP_ENV = ("HOME", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "LC_MESSAGES", "FREEFALL_SPEECH_LANGUAGE")
MAX_REQUEST = 4096
MAX_AUDIO = 16 << 20
MAX_TEXT = 1 << 20


def _read(sock: socket.socket, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        part = sock.recv(min(65536, size - len(data)))
        if not part:
            raise EOFError
        data.extend(part)
    return bytes(data)


def _send(sock: socket.socket, data: bytes) -> None:
    sock.sendall(struct.pack("!I", len(data)) + data)


def _receive(sock: socket.socket, limit: int) -> bytes:
    (length,) = struct.unpack("!I", _read(sock, 4))
    if length > limit:
        raise ValueError("Invalid speech worker packet")
    return _read(sock, length)


def interpreter_flags() -> list[str]:
    """The server's own isolation, so the helper imports the same packages.
    Freefall.dmg runs its brain with -I -B: -B keeps bytecode out of the
    signed bundle, -I keeps the user's Python out."""
    flags = ["-I"] if sys.flags.isolated else ["-E", "-s"]
    if sys.dont_write_bytecode:
        flags.append("-B")
    return flags


def command(spec: str, fd: int) -> list[str]:
    return [sys.executable, *interpreter_flags(), "-m", __spec__.name, spec, str(fd)]


class SpeechWorker:
    def __init__(self, spec: str, root: Path):
        self.spec = spec
        self.process: subprocess.Popen | None = None
        self.sock, child = socket.socketpair()
        env = {k: os.environ[k] for k in KEEP_ENV if k in os.environ}
        env["FREEFALL_MODELS_DIR"] = str(root.resolve())
        self.sock.settimeout(TIMEOUT_S)
        try:
            with child:
                self.process = subprocess.Popen(
                    command(spec, child.fileno()),
                    cwd=Path(__file__).resolve().parents[2],  # the folder that holds the package
                    env=env,
                    pass_fds=(child.fileno(),),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            if _read(self.sock, 1) != b"R":
                raise ValueError("Invalid speech worker response")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self.sock.close()
        if self.process is not None:
            try:
                self.process.wait(timeout=0.4)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def transcribe(self, pcm: bytes, rate: int, language_hint: str = "") -> str:
        _send(self.sock, json.dumps([rate, language_hint]).encode())
        _send(self.sock, pcm)
        return _receive(self.sock, MAX_TEXT).decode()


def serve(sock: socket.socket, model) -> None:
    sock.sendall(b"R")
    while True:
        try:
            rate, language = json.loads(_receive(sock, MAX_REQUEST))
            pcm = _receive(sock, MAX_AUDIO)
        except EOFError:
            return
        _send(sock, model.transcribe(pcm, rate, language).encode())


if __name__ == "__main__":
    from .local_speech import Model

    with socket.socket(fileno=int(sys.argv[2])) as channel:
        serve(channel, Model(sys.argv[1]))
