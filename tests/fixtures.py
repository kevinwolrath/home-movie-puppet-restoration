"""Synthetic media fixture generators using FFmpeg for deterministic tests.

All generated media lives inside pytest temporary directories and is never committed.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def generate_synthetic_video(
    output_path: Path,
    *,
    duration_seconds: float,
    width: int = 320,
    height: int = 180,
    fps: str = "24000/1001",
    audio_sample_rate: int = 48000,
    audio_channels: int = 2,
    audio_freq_hz: int = 440,
    pattern: str = "testsrc2",
) -> Path:
    """Create a real synthetic MP4 video+audio file using FFmpeg."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    video_input = f"{pattern}=size={width}x{height}:rate={fps}:duration={duration_seconds}"
    audio_input = (
        f"sine=frequency={audio_freq_hz}:sample_rate={audio_sample_rate}:duration={duration_seconds}"
    )
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        video_input,
        "-f",
        "lavfi",
        "-i",
        audio_input,
        "-ac",
        str(audio_channels),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    return output_path


def generate_video_with_black_gaps(
    output_path: Path,
    *,
    total_duration: float = 60.0,
    gaps: list[tuple[float, float]] | None = None,
    width: int = 320,
    height: int = 180,
    fps: int = 24,
    audio_freq_hz: int = 520,
) -> Path:
    """Create a synthetic video containing exact black-frame missing intervals with live audio."""
    if gaps is None:
        gaps = [(10.0, 14.0), (30.0, 34.0)]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build a drawbox expression that blacks out the entire frame during gap intervals.
    conditions = "+".join(f"between(t,{start},{end})" for start, end in gaps)
    vf = f"drawbox=x=0:y=0:w=iw:h=ih:color=black@1.0:t=fill:enable='gt({conditions},0)'"

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={width}x{height}:rate={fps}:duration={total_duration}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={audio_freq_hz}:sample_rate=48000:duration={total_duration}",
        "-vf",
        vf,
        "-ac",
        "2",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    return output_path
