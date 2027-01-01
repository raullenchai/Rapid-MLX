"""Server shutdown in one test must not close the video lane for the next."""

from __future__ import annotations

import asyncio

from rapid_mlx.routes import video


def test_a_shutdown_closes_the_lane() -> None:
    asyncio.run(video.shutdown_video_jobs(timeout=1))
    assert video._accepting_jobs is False


def test_the_next_test_finds_it_open() -> None:
    assert video._accepting_jobs is True
