"""Decrypt PDF files with the encryption built into macOS.

pypdf asks a provider module for AES and RC4. The desktop app points it here
(see ``build-sidecar.sh``), so it does not ship a separate cryptography library.
The names and behaviour match pypdf's own providers.
"""

from __future__ import annotations

import ctypes
import secrets

from pypdf._crypt_providers._base import CryptBase
from pypdf.errors import PdfStreamError

crypt_provider = ("CommonCrypto", "macOS")

_ENCRYPT, _DECRYPT = 0, 1
_AES, _RC4 = 0, 4
_CBC, _ECB = 0, 2
_BLOCK = 16

_cccrypt = ctypes.CDLL("/usr/lib/libSystem.B.dylib").CCCrypt
_cccrypt.restype = ctypes.c_int32
_cccrypt.argtypes = [
    ctypes.c_uint32,  # operation
    ctypes.c_uint32,  # algorithm
    ctypes.c_uint32,  # options
    ctypes.c_char_p,  # key
    ctypes.c_size_t,
    ctypes.c_char_p,  # initialization vector
    ctypes.c_char_p,  # input
    ctypes.c_size_t,
    ctypes.c_void_p,  # output
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
]


def _crypt(
    operation: int,
    algorithm: int,
    options: int,
    key: bytes,
    iv: bytes | None,
    data: bytes,
) -> bytes:
    if iv is not None and len(iv) != _BLOCK:
        raise ValueError("the initialization vector must be 16 bytes")
    output = ctypes.create_string_buffer(len(data) + _BLOCK)
    written = ctypes.c_size_t()
    status = _cccrypt(
        operation,
        algorithm,
        options,
        key,
        len(key),
        iv,
        data,
        len(data),
        output,
        len(output),
        ctypes.byref(written),
    )
    if status:
        raise ValueError(f"CommonCrypto refused the data (status {status})")
    return output.raw[: written.value]


def _pad(data: bytes) -> bytes:
    size = _BLOCK - len(data) % _BLOCK
    return data + bytes([size]) * size


def rc4_encrypt(key: bytes, data: bytes) -> bytes:
    return _crypt(_ENCRYPT, _RC4, 0, key, None, data)


def rc4_decrypt(key: bytes, data: bytes) -> bytes:
    return _crypt(_DECRYPT, _RC4, 0, key, None, data)


def aes_ecb_encrypt(key: bytes, data: bytes) -> bytes:
    return _crypt(_ENCRYPT, _AES, _ECB, key, None, data)


def aes_ecb_decrypt(key: bytes, data: bytes) -> bytes:
    return _crypt(_DECRYPT, _AES, _ECB, key, None, data)


def aes_cbc_encrypt(key: bytes, iv: bytes, data: bytes) -> bytes:
    return _crypt(_ENCRYPT, _AES, _CBC, key, iv, data)


def aes_cbc_decrypt(key: bytes, iv: bytes, data: bytes) -> bytes:
    return _crypt(_DECRYPT, _AES, _CBC, key, iv, data)


class CryptRC4(CryptBase):
    def __init__(self, key: bytes) -> None:
        self._key = key

    def encrypt(self, data: bytes) -> bytes:
        return rc4_encrypt(self._key, data)

    def decrypt(self, data: bytes, *, strict: bool = True) -> bytes:
        return rc4_decrypt(self._key, data)


class CryptAES(CryptBase):
    def __init__(self, key: bytes) -> None:
        self._key = key

    def encrypt(self, data: bytes) -> bytes:
        iv = secrets.token_bytes(_BLOCK)
        return iv + aes_cbc_encrypt(self._key, iv, _pad(data))

    def decrypt(self, data: bytes, *, strict: bool = True) -> bytes:
        iv, data = data[:_BLOCK], data[_BLOCK:]
        if not data:
            return data
        if not strict and len(data) % _BLOCK:
            data = _pad(data)
        try:
            padded = aes_cbc_decrypt(self._key, iv, data)
        except ValueError as exception:
            raise PdfStreamError(exception) from exception
        size = padded[-1]
        if strict and not (
            1 <= size <= _BLOCK and padded.endswith(bytes([size]) * size)
        ):
            raise PdfStreamError("Invalid padding bytes.")
        return padded[:-size]
