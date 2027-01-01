# SPDX-License-Identifier: Apache-2.0
"""A video from a request must not make the reader open other local files."""

from __future__ import annotations

import base64
import os
import sys
from types import SimpleNamespace

import pytest

from rapid_mlx.models import mllm
from rapid_mlx.video_capture import _FORMAT_OPTION, _OPTIONS_ENV, open_video


@pytest.mark.parametrize(
    "before,after",
    [
        (None, _FORMAT_OPTION),
        (_FORMAT_OPTION, _FORMAT_OPTION),
        ("threads;2", f"threads;2|{_FORMAT_OPTION}"),
        ("format_whitelist;hls|threads;2", f"threads;2|{_FORMAT_OPTION}"),
    ],
)
def test_the_format_list_always_applies(before, after, monkeypatch) -> None:
    monkeypatch.setenv(_OPTIONS_ENV, before or "")
    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(VideoCapture=lambda *args: args, CAP_FFMPEG=1900),
    )

    assert open_video("clip.mp4") == ("clip.mp4", 1900)
    assert os.environ[_OPTIONS_ENV] == after


@pytest.fixture
def clip(tmp_path):
    cv2 = pytest.importorskip("cv2")
    numpy = pytest.importorskip("numpy")
    path = tmp_path / "private.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for _ in range(20):
        writer.write(numpy.full((64, 64, 3), 200, numpy.uint8))
    writer.release()
    return path


def _hls(path) -> bytes:
    return (
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:2\n"
        f"#EXTINF:2.0,\nfile://{path}\n#EXT-X-ENDLIST\n"
    ).encode()


def _dash(path) -> bytes:
    return (
        '<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" '
        'profiles="urn:mpeg:dash:profile:isoff-on-demand:2011" '
        'mediaPresentationDuration="PT2S" minBufferTime="PT1S"><Period>'
        '<AdaptationSet contentType="video"><Representation id="1" '
        'mimeType="video/mp4" codecs="avc1" bandwidth="1" width="64" height="64">'
        f"<BaseURL>file://{path}</BaseURL></Representation></AdaptationSet>"
        "</Period></MPD>"
    ).encode()


def _atom(kind: bytes, content: bytes) -> bytes:
    return (len(content) + 8).to_bytes(4, "big") + kind + content


def _quicktime_reference(path) -> bytes:
    url = path.as_uri().encode() + b"\0"
    target = _atom(b"rdrf", b"\0\0\0\0url " + len(url).to_bytes(4, "big") + url)
    return _atom(b"ftyp", b"qt  \0\0\0\0qt  ") + _atom(
        b"moov", _atom(b"rmra", _atom(b"rmda", target))
    )


@pytest.mark.parametrize("subtype", ["mp4", "m3u8", "quicktime"])
@pytest.mark.parametrize("playlist", [_hls, _dash, _quicktime_reference])
def test_playlist_in_a_request_reads_no_local_video(clip, playlist, subtype) -> None:
    payload = base64.b64encode(playlist(clip)).decode()
    saved = mllm.process_video_input(f"data:video/{subtype};base64,{payload}")

    with pytest.raises(ValueError, match="Cannot open video"):
        mllm.extract_video_frames_smart(saved)


def test_ordinary_video_still_opens(clip) -> None:
    payload = base64.b64encode(clip.read_bytes()).decode()
    saved = mllm.process_video_input(f"data:video/mp4;base64,{payload}")

    assert len(mllm.extract_video_frames_smart(saved)) > 0


def test_benchmark_reads_an_ordinary_video(clip) -> None:
    benchmark = pytest.importorskip("rapid_mlx.benchmark")

    assert benchmark.get_video_info(str(clip))["width"] == 64


@pytest.mark.parametrize(
    "address,blocked",
    [
        ("100.64.0.1", True),
        ("100.127.255.255", True),
        ("100.63.255.255", False),
        ("10.0.0.1", True),
        ("224.0.0.1", True),
        ("8.8.8.8", False),
        ("2606:4700:4700::1111", False),
        ("not an address", True),
    ],
)
def test_shared_addresses_are_not_fetched(address, blocked) -> None:
    assert mllm._is_blocked_address(address) is blocked
