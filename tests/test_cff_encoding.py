"""The small CFF encoding reader used for text in PDF files."""

import struct

import pytest

from rapid_mlx.local_search.cff_encoding import NOTDEF, read_encoding


def _index(items: list[bytes]) -> bytes:
    if not items:
        return b"\0\0"
    offsets = [1]
    for item in items:
        offsets.append(offsets[-1] + len(item))
    table = b"".join(offset.to_bytes(2, "big") for offset in offsets)
    return struct.pack(">HB", len(items), 2) + table + b"".join(items)


def _number(value: int) -> bytes:
    return b"\x1d" + struct.pack(">i", value)


def _sids(*numbers: int) -> bytes:
    return struct.pack(f">{len(numbers)}H", *numbers)


def _font(
    encoding: bytes | int,
    charset: bytes | int,
    glyphs: int = 4,
    names: tuple[bytes, ...] = (),
    extra: bytes = b"",
) -> bytes:
    """Lay out a font; an ``int`` is a predefined table, ``bytes`` an own one."""

    def head(charset_at: int, encoding_at: int, glyphs_at: int) -> bytes:
        top = extra + _number(charset_at) + b"\x0f"
        top += _number(encoding_at) + b"\x10" + _number(glyphs_at) + b"\x11"
        return b"\1\0\4\2" + _index([b"F"]) + _index([top]) + _index([*names]) + b"\0\0"

    start = len(head(0, 0, 0))
    glyph_data = _index([b"\x0e"] * glyphs)
    charset_data = charset if isinstance(charset, bytes) else b""
    encoding_data = encoding if isinstance(encoding, bytes) else b""
    charset_at = charset if isinstance(charset, int) else start + len(glyph_data)
    encoding_at = (
        encoding
        if isinstance(encoding, int)
        else start + len(glyph_data) + len(charset_data)
    )
    return (
        head(charset_at, encoding_at, start) + glyph_data + charset_data + encoding_data
    )


def _codes(encoding: list[str] | None) -> dict[int, str]:
    assert encoding is not None and len(encoding) == 256
    return {code: name for code, name in enumerate(encoding) if name != NOTDEF}


@pytest.mark.parametrize("predefined", [0, 1])
def test_predefined_encodings_have_no_table(predefined: int) -> None:
    assert read_encoding(_font(predefined, 0)) is None


@pytest.mark.parametrize(
    ("charset", "names"),
    [
        (b"\0" + _sids(34, 391, 36), {65: "A", 66: "f_f", 200: "C"}),
        (b"\1" + _sids(34) + b"\2", {65: "A", 66: "B", 200: "C"}),
        (b"\2" + _sids(34, 0) + _sids(390, 1), {65: "A", 66: "Semibold", 200: "f_f"}),
        (0, {65: "space", 66: "exclam", 200: "quotedbl"}),
        (1, {65: "space", 66: "exclamsmall", 200: "Hungarumlautsmall"}),
        (2, {65: "space", 66: "dollaroldstyle", 200: "dollarsuperior"}),
    ],
)
def test_codes_are_named_through_every_kind_of_charset(charset, names) -> None:
    font = _font(b"\0\3" + bytes([65, 66, 200]), charset, names=(b"f_f",))
    assert _codes(read_encoding(font)) == names


def test_code_ranges_and_additional_codes() -> None:
    ranges = b"\x81\2" + bytes([65, 1, 90, 0])
    additional = b"\2" + bytes([10]) + _sids(391) + bytes([65]) + _sids(1)
    font = _font(ranges + additional, b"\0" + _sids(34, 35, 36), names=(b"alpha",))
    assert _codes(read_encoding(font)) == {
        10: "alpha",
        65: "space",
        66: "B",
        90: "C",
    }


def test_other_dictionary_entries_are_skipped() -> None:
    # One operand of every stored size, and a real number, before the offsets.
    extra = (
        b"\x1c\xff\xfe\x00"  # two bytes
        b"\xf7\x00\x01"  # positive, one extra byte
        b"\xfb\x00\x02"  # negative, one extra byte
        b"\x1e\xe2\xa2\x5f\x0c\x03"  # real number, two-byte operator
        b"\x8b\x04"  # single byte
    )
    font = _font(b"\0\1A", b"\0" + _sids(34, 35, 36), extra=extra)
    assert _codes(read_encoding(font)) == {65: "A"}


@pytest.mark.parametrize(
    "font",
    [
        b"",
        b"\1\0\4\1\0\1\7\0\0",
        _font(b"\5\0", 0),
        _font(b"\0\1A", b"\7"),
        _font(b"\0\1A", 0, extra=b"\xff"),
        _font(b"\0\1A", 0, extra=b"\x8b\x8b\x8b\x0c\x1e"),
        _font(-5, 0),
        _font(b"\0\1A", b"\0" + _sids(500, 1, 2)),
        _font(b"\0\x09" + bytes(range(65, 74)), b"\0" + _sids(34, 35, 36)),
    ],
    ids=[
        "empty",
        "index",
        "encoding-format",
        "charset-format",
        "dictionary",
        "cid-font",
        "negative-offset",
        "unknown-name",
        "too-many-codes",
    ],
)
def test_damaged_or_unsupported_fonts_are_refused(font: bytes) -> None:
    with pytest.raises((ValueError, IndexError)):
        read_encoding(font)
