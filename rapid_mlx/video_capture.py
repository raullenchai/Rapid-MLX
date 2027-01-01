# SPDX-License-Identifier: Apache-2.0
"""Open video files for frame extraction.

OpenCV's FFmpeg reader picks a format from the file's content, whatever the
file is called. Some formats are playlists: short text files that name other
files to read. A playlist sent as a video would therefore make the reader open
any video on this Mac that the playlist names. Only formats that carry the
video themselves are accepted, and only by the FFmpeg reader: the system reader
that OpenCV would try next follows QuickTime reference movies.
"""

from __future__ import annotations

import os
from typing import Any

_OPTIONS_ENV = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
# FFmpeg demuxer names. Playlist and network formats (hls, dash, concat, sdp,
# rtsp, ...) are left out on purpose.
_FORMAT_OPTION = (
    "format_whitelist;mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpeg,mpegts,"
    "mpegvideo,m4v,h264,hevc,flv,asf,ogg,gif,mxf,dv,mjpeg,apng,ivf,nut,"
    "yuv4mpegpipe"
)


def open_video(path: str) -> Any:
    """Return an OpenCV capture that reads only self-contained video files."""
    import cv2

    # OpenCV reads the variable on every open. It is the only way to hand
    # FFmpeg options to the reader; the format list always wins over one that
    # was already set, other options are kept.
    options = [
        option
        for option in os.environ.get(_OPTIONS_ENV, "").split("|")
        if option and not option.startswith("format_whitelist;")
    ]
    wanted = "|".join([*options, _FORMAT_OPTION])
    if os.environ.get(_OPTIONS_ENV) != wanted:
        os.environ[_OPTIONS_ENV] = wanted
    return cv2.VideoCapture(path, cv2.CAP_FFMPEG)
