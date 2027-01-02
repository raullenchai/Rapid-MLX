"""PDF decryption through macOS must match pypdf's own cipher provider."""

import io
import random
import sys

import pytest

if sys.platform != "darwin":
    pytest.skip("uses the encryption built into macOS", allow_module_level=True)

from pypdf import PdfReader, PdfWriter, _encryption
from pypdf._crypt_providers import _cryptography as reference
from pypdf.errors import PdfStreamError

from rapid_mlx.local_search import pdf_crypto

PROVIDED = [
    name
    for name in vars(_encryption)
    if name.startswith(("aes_", "rc4_", "CryptAES", "CryptRC4"))
]


def test_ciphers_match_the_reference() -> None:
    rng = random.Random(5)
    for size in (0, 1, 16, 17, 64, 4096):
        for key_size in (16, 32):
            key, iv = rng.randbytes(key_size), rng.randbytes(16)
            data = rng.randbytes(size)
            blocks = data[: size // 16 * 16]
            for name in ("rc4_encrypt", "rc4_decrypt"):
                expected = getattr(reference, name)(key, data)
                assert getattr(pdf_crypto, name)(key, data) == expected
            for name in ("aes_ecb_encrypt", "aes_ecb_decrypt"):
                expected = getattr(reference, name)(key, blocks)
                assert getattr(pdf_crypto, name)(key, blocks) == expected
            for name in ("aes_cbc_encrypt", "aes_cbc_decrypt"):
                expected = getattr(reference, name)(key, iv, blocks)
                assert getattr(pdf_crypto, name)(key, iv, blocks) == expected


@pytest.mark.parametrize("kind", ["CryptAES", "CryptRC4"])
def test_streams_open_across_providers(kind: str) -> None:
    ours = getattr(pdf_crypto, kind)(b"k" * 16)
    theirs = getattr(reference, kind)(b"k" * 16)
    for data in (b"", b"text", b"x" * 32):
        assert ours.decrypt(theirs.encrypt(data)) == data
        assert theirs.decrypt(ours.encrypt(data)) == data


@pytest.mark.parametrize("strict", [True, False])
def test_damaged_streams_behave_like_the_reference(strict: bool) -> None:
    rng = random.Random(7)
    key = b"k" * 32
    for size in [0, 5, 16, 20, 32, 47, 48, *[64] * 40]:
        data = rng.randbytes(size)
        try:
            expected = reference.CryptAES(key).decrypt(data, strict=strict)
        except (PdfStreamError, ValueError) as error:
            with pytest.raises(type(error)):
                pdf_crypto.CryptAES(key).decrypt(data, strict=strict)
        else:
            assert pdf_crypto.CryptAES(key).decrypt(data, strict=strict) == expected


def test_wrong_sizes_are_refused() -> None:
    with pytest.raises(ValueError, match="16 bytes"):
        pdf_crypto.aes_cbc_decrypt(b"k" * 16, b"short", b"x" * 16)
    with pytest.raises(ValueError, match="refused"):
        pdf_crypto.aes_ecb_decrypt(b"k" * 16, b"x" * 15)


@pytest.mark.parametrize("algorithm", ["RC4-40", "RC4-128", "AES-128", "AES-256"])
def test_whole_files_open(monkeypatch, algorithm: str) -> None:
    writer = PdfWriter()
    writer.add_blank_page(9, 9)
    writer.add_metadata({"/Title": "Quarterly report"})
    writer.encrypt("", "owner", algorithm=algorithm)
    data = io.BytesIO()
    writer.write(data)
    assert len(PROVIDED) == 8
    for name in PROVIDED:
        monkeypatch.setattr(_encryption, name, getattr(pdf_crypto, name))
    reader = PdfReader(data)
    assert reader.is_encrypted and reader.decrypt("")
    assert reader.metadata.title == "Quarterly report"
