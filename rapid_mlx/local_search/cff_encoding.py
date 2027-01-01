"""Read the character encoding stored in a CFF font.

PDF files embed compact (Type1C) fonts, and some of them keep the meaning of
each character code only inside the font. The PDF reader needs that one table,
so this module reads it directly instead of through a complete font library.

Format: Adobe Technical Note #5176, "The Compact Font Format Specification".
"""

from __future__ import annotations

from collections.abc import Iterable

NOTDEF = ".notdef"

# Appendix A: the strings every font shares, by string number.
_STANDARD_STRINGS = """
.notdef space exclam quotedbl numbersign dollar percent ampersand quoteright
parenleft parenright asterisk plus comma hyphen period slash zero one two three four
five six seven eight nine colon semicolon less equal greater question at A B C D E F
G H I J K L M N O P Q R S T U V W X Y Z bracketleft backslash bracketright
asciicircum underscore quoteleft a b c d e f g h i j k l m n o p q r s t u v w x y z
braceleft bar braceright asciitilde exclamdown cent sterling fraction yen florin
section currency quotesingle quotedblleft guillemotleft guilsinglleft guilsinglright
fi fl endash dagger daggerdbl periodcentered paragraph bullet quotesinglbase
quotedblbase quotedblright guillemotright ellipsis perthousand questiondown grave
acute circumflex tilde macron breve dotaccent dieresis ring cedilla hungarumlaut
ogonek caron emdash AE ordfeminine Lslash Oslash OE ordmasculine ae dotlessi lslash
oslash oe germandbls onesuperior logicalnot mu trademark Eth onehalf plusminus Thorn
onequarter divide brokenbar degree thorn threequarters twosuperior registered minus
eth multiply threesuperior copyright Aacute Acircumflex Adieresis Agrave Aring
Atilde Ccedilla Eacute Ecircumflex Edieresis Egrave Iacute Icircumflex Idieresis
Igrave Ntilde Oacute Ocircumflex Odieresis Ograve Otilde Scaron Uacute Ucircumflex
Udieresis Ugrave Yacute Ydieresis Zcaron aacute acircumflex adieresis agrave aring
atilde ccedilla eacute ecircumflex edieresis egrave iacute icircumflex idieresis
igrave ntilde oacute ocircumflex odieresis ograve otilde scaron uacute ucircumflex
udieresis ugrave yacute ydieresis zcaron exclamsmall Hungarumlautsmall
dollaroldstyle dollarsuperior ampersandsmall Acutesmall parenleftsuperior
parenrightsuperior twodotenleader onedotenleader zerooldstyle oneoldstyle
twooldstyle threeoldstyle fouroldstyle fiveoldstyle sixoldstyle sevenoldstyle
eightoldstyle nineoldstyle commasuperior threequartersemdash periodsuperior
questionsmall asuperior bsuperior centsuperior dsuperior esuperior isuperior
lsuperior msuperior nsuperior osuperior rsuperior ssuperior tsuperior ff ffi ffl
parenleftinferior parenrightinferior Circumflexsmall hyphensuperior Gravesmall
Asmall Bsmall Csmall Dsmall Esmall Fsmall Gsmall Hsmall Ismall Jsmall Ksmall Lsmall
Msmall Nsmall Osmall Psmall Qsmall Rsmall Ssmall Tsmall Usmall Vsmall Wsmall Xsmall
Ysmall Zsmall colonmonetary onefitted rupiah Tildesmall exclamdownsmall centoldstyle
Lslashsmall Scaronsmall Zcaronsmall Dieresissmall Brevesmall Caronsmall
Dotaccentsmall Macronsmall figuredash hypheninferior Ogoneksmall Ringsmall
Cedillasmall questiondownsmall oneeighth threeeighths fiveeighths seveneighths
onethird twothirds zerosuperior foursuperior fivesuperior sixsuperior sevensuperior
eightsuperior ninesuperior zeroinferior oneinferior twoinferior threeinferior
fourinferior fiveinferior sixinferior seveninferior eightinferior nineinferior
centinferior dollarinferior periodinferior commainferior Agravesmall Aacutesmall
Acircumflexsmall Atildesmall Adieresissmall Aringsmall AEsmall Ccedillasmall
Egravesmall Eacutesmall Ecircumflexsmall Edieresissmall Igravesmall Iacutesmall
Icircumflexsmall Idieresissmall Ethsmall Ntildesmall Ogravesmall Oacutesmall
Ocircumflexsmall Otildesmall Odieresissmall OEsmall Oslashsmall Ugravesmall
Uacutesmall Ucircumflexsmall Udieresissmall Yacutesmall Thornsmall Ydieresissmall
001.000 001.001 001.002 001.003 Black Bold Book Light Medium Regular Roman Semibold
""".split()  # noqa: SIM905 — 391 names read better as text

# Appendix C: predefined character sets, as inclusive ranges of string numbers.
_PREDEFINED_CHARSETS: tuple[tuple[tuple[int, int], ...], ...] = (
    ((0, 228),),
    (
        (0, 1),
        (229, 238),
        (13, 15),
        (99, 99),
        (239, 248),
        (27, 28),
        (249, 266),
        (109, 110),
        (267, 318),
        (158, 158),
        (155, 155),
        (163, 163),
        (319, 326),
        (150, 150),
        (164, 164),
        (169, 169),
        (327, 378),
    ),
    (
        (0, 1),
        (231, 232),
        (235, 238),
        (13, 15),
        (99, 99),
        (239, 248),
        (27, 28),
        (249, 251),
        (253, 266),
        (109, 110),
        (267, 270),
        (272, 272),
        (300, 302),
        (305, 305),
        (314, 315),
        (158, 158),
        (155, 155),
        (163, 163),
        (320, 326),
        (150, 150),
        (164, 164),
        (169, 169),
        (327, 346),
    ),
)

_CHARSET, _ENCODING, _CHAR_STRINGS, _ROS = 15, 16, 17, (12 << 8) | 30


def _card16(data: bytes, at: int) -> int:
    return data[at] << 8 | data[at + 1]


def _read_index(data: bytes, at: int) -> tuple[list[bytes], int]:
    """Return the items of the INDEX at ``at`` and the offset after it."""
    count = _card16(data, at)
    if count == 0:
        return [], at + 2
    size = data[at + 2]
    table = at + 3
    end = table + (count + 1) * size
    if size not in (1, 2, 3, 4) or end > len(data):
        raise ValueError("damaged CFF index")
    offsets = [
        int.from_bytes(data[i : i + size], "big") + end - 1
        for i in range(table, end, size)
    ]
    return [data[a:b] for a, b in zip(offsets, offsets[1:], strict=False)], offsets[-1]


def _read_dict(data: bytes) -> dict[int, int]:
    """Return the last operand of each operator; real numbers read as 0."""
    values: dict[int, int] = {}
    operand = at = 0
    while at < len(data):
        byte = data[at]
        at += 1
        if byte <= 21:
            if byte == 12:
                byte = byte << 8 | data[at]
                at += 1
            values[byte] = operand
            operand = 0
        elif byte == 28:
            operand = int.from_bytes(data[at : at + 2], "big", signed=True)
            at += 2
        elif byte == 29:
            operand = int.from_bytes(data[at : at + 4], "big", signed=True)
            at += 4
        elif byte == 30:
            operand = 0
            while data[at] & 0x0F != 0x0F:
                at += 1
            at += 1
        elif 32 <= byte <= 246:
            operand = byte - 139
        elif 247 <= byte <= 250:
            operand = (byte - 247) * 256 + data[at] + 108
            at += 1
        elif 251 <= byte <= 254:
            operand = -(byte - 251) * 256 - data[at] - 108
            at += 1
        else:
            raise ValueError("damaged CFF dictionary")
    return values


def _charset_numbers(data: bytes, at: int, glyphs: int) -> Iterable[int]:
    """Yield the string number of every glyph after ``.notdef``."""
    kind = data[at]
    at += 1
    if kind == 0:
        for glyph in range(glyphs - 1):
            yield _card16(data, at + 2 * glyph)
    elif kind in (1, 2):
        found = 1
        while found < glyphs:
            first = _card16(data, at)
            left = data[at + 2] if kind == 1 else _card16(data, at + 2)
            at += 2 + kind
            yield from range(first, first + left + 1)
            found += left + 1
    else:
        raise ValueError("unknown CFF charset format")


def read_encoding(data: bytes) -> list[str] | None:
    """Return the glyph name of each of the 256 character codes.

    ``None`` means the font uses a predefined encoding and has no table of its
    own. Raises ``ValueError`` or ``IndexError`` for damaged data.
    """
    _, at = _read_index(data, data[2])
    top_dicts, at = _read_index(data, at)
    strings, _ = _read_index(data, at)
    top = _read_dict(top_dicts[0])
    offset = top.get(_ENCODING, 0)
    if offset in (0, 1):
        return None
    if offset < 0 or _ROS in top:
        raise ValueError("not a simple CFF font")

    def name(number: int) -> str:
        if number < len(_STANDARD_STRINGS):
            return _STANDARD_STRINGS[number]
        return strings[number - len(_STANDARD_STRINGS)].decode("latin-1")

    charset = top.get(_CHARSET, 0)
    if charset > 2:
        glyphs = _card16(data, top[_CHAR_STRINGS])
        numbers = [0, *_charset_numbers(data, charset, glyphs)]
    else:
        numbers = [
            number
            for first, last in _PREDEFINED_CHARSETS[charset]
            for number in range(first, last + 1)
        ]

    encoding = [NOTDEF] * 256
    kind = data[offset] & 0x7F
    count = data[offset + 1]
    at = offset + 2
    if kind == 0:
        for glyph, code in enumerate(data[at : at + count], 1):
            if code:
                encoding[code] = name(numbers[glyph])
        at += count
    elif kind == 1:
        glyph = 1
        for _ in range(count):
            first, left = data[at], data[at + 1]
            at += 2
            for code in range(first, first + left + 1):
                encoding[code] = name(numbers[glyph])
                glyph += 1
    else:
        raise ValueError("unknown CFF encoding format")
    if data[offset] & 0x80:
        for entry in range(at + 1, at + 1 + 3 * data[at], 3):
            encoding[data[entry]] = name(_card16(data, entry + 1))
    return encoding
