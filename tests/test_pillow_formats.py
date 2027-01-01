# SPDX-License-Identifier: Apache-2.0
"""Only the image formats we support may reach a decoder."""

import importlib.util
import io
import subprocess
import sys
from types import SimpleNamespace

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image, UnidentifiedImageError, features

import rapid_mlx  # noqa: F401 - importing it applies the limit
from rapid_mlx import _pillow_formats


def _encoded(fmt: str) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 30, 30)).save(buffer, format=fmt)
    return buffer.getvalue()


def _run(code: str) -> str:
    return subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "GIF", "BMP", "TIFF", "WEBP"])
def test_supported_formats_still_decode(fmt):
    with Image.open(io.BytesIO(_encoded(fmt))) as image:
        image.load()
        assert image.size == (32, 32)


def test_multi_picture_phone_photos_still_decode():
    # Phones save these as .jpg. Pillow reads them through its JPEG decoder.
    frame = Image.new("RGB", (32, 32))
    buffer = io.BytesIO()
    frame.save(buffer, format="MPO", save_all=True, append_images=[frame])
    with Image.open(io.BytesIO(buffer.getvalue())) as image:
        image.load()
        assert image.size == (32, 32)


@pytest.mark.parametrize("fmt", ["JPEG2000", "ICNS", "PPM", "TGA", "PCX"])
def test_other_formats_are_not_recognised(fmt):
    if fmt in {"JPEG2000", "ICNS"} and not features.check("jpg_2000"):
        pytest.skip("this Pillow build has no JPEG 2000 library")
    with pytest.raises(UnidentifiedImageError):
        Image.open(io.BytesIO(_encoded(fmt)))


def test_only_allowed_decoders_are_registered():
    Image.init()
    assert set(Image.OPEN) & {"JPEG2000", "FPX", "EPS", "PSD"} == set()
    assert {"PNG", "JPEG", "WEBP"} <= set(Image.OPEN)


@pytest.mark.parametrize(
    "imports",
    [
        "import rapid_mlx; from PIL import Image",
        "from PIL import Image; import rapid_mlx",
    ],
)
def test_limit_does_not_depend_on_import_order(imports):
    names = _run(f"{imports}; Image.init(); print(' '.join(Image.OPEN))").split()
    assert "PNG" in names
    assert set(names) <= _pillow_formats.ALLOWED_FORMATS


@pytest.mark.parametrize(
    "first", ["ImageFile", "JpegImagePlugin", "BmpImagePlugin", "Jpeg2KImagePlugin"]
)
def test_any_pillow_module_can_be_imported_first(first):
    names = _run(
        f"import rapid_mlx; from PIL import {first}; from PIL import Image;"
        "Image.init(); print(' '.join(Image.OPEN))"
    ).split()
    assert "JPEG" in names
    assert set(names) <= _pillow_formats.ALLOWED_FORMATS


def test_saving_to_other_formats_still_works():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="PDF")
    assert buffer.getvalue().startswith(b"%PDF")


def test_importing_the_package_does_not_import_pillow():
    assert _run("import rapid_mlx, sys; print('PIL' in sys.modules)") == "False"


def test_a_decoder_registered_later_keeps_working():
    code = (
        "import rapid_mlx; from PIL import Image;"
        "Image.register_open('HEIF', object, lambda head: False);"
        "print('HEIF' in Image.OPEN and 'HEIF' in Image.ID)"
    )
    assert _run(code) == "True"


def test_finder_ignores_other_modules_and_a_missing_pillow():
    assert _pillow_formats._PillowFinder.find_spec("json") is None
    assert _pillow_formats._PillowFinder.find_spec("PIL.Image", []) is None


def test_finder_limits_the_module_it_loads(monkeypatch):
    limited = []
    monkeypatch.setattr(_pillow_formats, "_restrict", limited.append)
    spec = _pillow_formats._PillowFinder.find_spec("PIL.Image", PIL.__path__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert limited == [module]
    assert module.new("RGB", (1, 1)).size == (1, 1)


def test_formats_registered_before_us_are_removed():
    def bundled():
        """Stands in for a decoder that ships with Pillow."""

    bundled.__module__ = "PIL.PsdImagePlugin"
    image_module = SimpleNamespace(
        ID=["PSD", "PNG", "HEIF"],
        OPEN={
            "PSD": (bundled, None),
            "PNG": (bundled, None),
            "HEIF": (_run, None),
        },
        register_open=None,
    )
    _pillow_formats._restrict(image_module)
    assert image_module.ID == ["PNG", "HEIF"] == list(image_module.OPEN)


def test_install_is_idempotent(monkeypatch):
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.delitem(sys.modules, "PIL.Image")
    _pillow_formats.install()
    _pillow_formats.install()
    assert sys.meta_path.count(_pillow_formats._PillowFinder) == 1
