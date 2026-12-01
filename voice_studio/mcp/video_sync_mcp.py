"""Expose read-only two-camera audio alignment over the local MCP connection."""

import json
from math import isfinite
from pathlib import Path
import subprocess

from voice_studio.core.mcp_lanes import AsyncWorkLane
from voice_studio.vision.video_revolver import VISION, run_worker


def sync_source(file_path):
    """Restrict the recording to an existing local file."""
    path = Path(file_path).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise ValueError("Укажи абсолютный путь к существующему локальному видео.")
    return path.resolve()


def run_video_sync(reference_path, candidate_path, reference_start, candidate_start, seconds, max_offset_seconds):
    """Validate two search windows and invoke the bounded local audio correlation worker."""
    reference, candidate = sync_source(reference_path), sync_source(candidate_path)
    for value in (reference_start, candidate_start):
        if not isfinite(value) or not 0 <= value <= 24 * 3600:
            raise ValueError("Начало участка должно быть от 0 до 86 400 секунд.")
    if not isfinite(seconds) or not 5 <= seconds <= 180:
        raise ValueError("Длина участка должна быть от 5 до 180 секунд.")
    if not isfinite(max_offset_seconds) or not .1 <= max_offset_seconds <= seconds - 3:
        raise ValueError("Допустимый сдвиг должен оставлять хотя бы 3 секунды для сравнения.")
    options = {"reference_start": reference_start, "candidate_start": candidate_start,
               "seconds": seconds, "max_offset_seconds": max_offset_seconds}
    try:
        result = run_worker("voice_studio.vision.video_sync", [reference, candidate, json.dumps(options)],
                            [VISION], timeout=75)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise ValueError("Не удалось сравнить аудиодорожки двух видео.") from exc
    return {**result, "method": "audio-correlation", "referenceStartSeconds": reference_start,
            "candidateStartSeconds": candidate_start, "searchSeconds": seconds,
            "maxOffsetFromWindowsSeconds": max_offset_seconds}


def register_video_sync(mcp):
    """Register the sync estimate with its own bounded worker lane."""
    lane = AsyncWorkLane("video-sync")

    @mcp.tool()
    async def video_sync_estimate(reference_path: str, candidate_path: str, reference_start: float = 0,
                                  candidate_start: float = 0, seconds: float = 60,
                                  max_offset_seconds: float = 20) -> dict:
        """Estimate the relative start of two local camera recordings from their common audio.
        Add candidateOffsetMs to a candidate timecode to obtain the reference timecode.
        Set reference_start and candidate_start (seconds) to scan a representative overlapping excerpt.
        Ambiguous or silent audio returns a status without a shift. The tool does not modify or mux video.
        """
        return await lane.run(run_video_sync, reference_path, candidate_path, reference_start,
                              candidate_start, seconds, max_offset_seconds)

    return lane
