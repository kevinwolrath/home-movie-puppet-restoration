"""Non-destructive media probing, hashing, bounded extraction, and verification utilities.

All FFmpeg/FFprobe invocations use explicit subprocess argument arrays (never shell strings),
record tool versions and commands, and validate that outputs never overwrite source files.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2

FORBIDDEN_GIT_PREFIXES = ("projects/", "models/", "media/", "outputs/", "renders/", "work/", "cache/")
FORBIDDEN_GIT_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".m4v",
    ".webm",
    ".wav",
    ".flac",
    ".mp3",
    ".aac",
    ".pth",
    ".safetensors",
    ".gguf",
    ".ckpt",
    ".bin",
}


@dataclass(frozen=True)
class VideoStreamInfo:
    index: int
    codec_name: str
    width: int
    height: int
    pix_fmt: str
    avg_frame_rate: str
    r_frame_rate: str
    time_base: str
    start_pts: int
    start_time: float
    duration_seconds: float
    nb_frames: int | None
    field_order: str


@dataclass(frozen=True)
class AudioStreamInfo:
    index: int
    codec_name: str
    sample_rate: int
    channels: int
    channel_layout: str
    time_base: str
    start_pts: int
    start_time: float
    duration_seconds: float


@dataclass(frozen=True)
class MediaProbeInfo:
    path: str
    size_bytes: int
    format_name: str
    duration_seconds: float
    video: VideoStreamInfo | None
    audio: AudioStreamInfo | None
    audio_streams: list[AudioStreamInfo]
    ffprobe_version: str


def get_tool_version(tool: str) -> str:
    """Return the first line of `tool -version`."""
    res = subprocess.run([tool, "-version"], capture_output=True, text=True, check=True)
    first_line = res.stdout.splitlines()[0].strip() if res.stdout else ""
    return first_line


def compute_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Stream SHA-256 digest of a file without modifying it."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_output_path_not_source(output_path: Path, source_paths: list[Path]) -> None:
    """Prevent accidental overwrite of any immutable source file."""
    resolved_out = output_path.resolve()
    for src in source_paths:
        if resolved_out == src.resolve():
            raise ValueError(
                f"Refusing to overwrite immutable source path: {resolved_out}"
            )


def probe_media(path: Path) -> MediaProbeInfo:
    """Probe media streams, rational timebases, and PTS using ffprobe."""
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Media file not found: {resolved}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(resolved),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    payload = json.loads(res.stdout)
    fmt = payload.get("format", {})
    streams = payload.get("streams", [])

    video_info: VideoStreamInfo | None = None
    audio_streams: list[AudioStreamInfo] = []

    for st in streams:
        ctype = st.get("codec_type")
        if ctype == "video" and video_info is None:
            nb_raw = st.get("nb_frames")
            nb_frames = int(nb_raw) if nb_raw is not None and str(nb_raw).isdigit() else None
            dur_raw = st.get("duration") or fmt.get("duration") or 0.0
            video_info = VideoStreamInfo(
                index=int(st.get("index", 0)),
                codec_name=str(st.get("codec_name", "unknown")),
                width=int(st.get("width", 0)),
                height=int(st.get("height", 0)),
                pix_fmt=str(st.get("pix_fmt", "unknown")),
                avg_frame_rate=str(st.get("avg_frame_rate", "0/1")),
                r_frame_rate=str(st.get("r_frame_rate", "0/1")),
                time_base=str(st.get("time_base", "1/1")),
                start_pts=int(st.get("start_pts", 0)),
                start_time=float(st.get("start_time", 0.0)),
                duration_seconds=float(dur_raw),
                nb_frames=nb_frames,
                field_order=str(st.get("field_order", "unknown")),
            )
        elif ctype == "audio":
            dur_raw = st.get("duration") or fmt.get("duration") or 0.0
            audio_streams.append(
                AudioStreamInfo(
                    index=int(st.get("index", 0)),
                    codec_name=str(st.get("codec_name", "unknown")),
                    sample_rate=int(st.get("sample_rate", 0)),
                    channels=int(st.get("channels", 0)),
                    channel_layout=str(st.get("channel_layout", "unknown")),
                    time_base=str(st.get("time_base", "1/1")),
                    start_pts=int(st.get("start_pts", 0)),
                    start_time=float(st.get("start_time", 0.0)),
                    duration_seconds=float(dur_raw),
                )
            )

    return MediaProbeInfo(
        path=str(resolved),
        size_bytes=resolved.stat().st_size,
        format_name=str(fmt.get("format_name", "unknown")),
        duration_seconds=float(fmt.get("duration", 0.0)),
        video=video_info,
        audio=audio_streams[0] if audio_streams else None,
        audio_streams=audio_streams,
        ffprobe_version=get_tool_version("ffprobe"),
    )


def count_video_frames_ffprobe(path: Path) -> int:
    """Count exact video frames in a media file using ffprobe packet counting."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        "stream=nb_read_packets",
        "-of",
        "csv=p=0",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return int(res.stdout.strip())


def seconds_to_pts(seconds: float, time_base: str) -> int:
    """Convert a timestamp in seconds to integer PTS using rational stream timebase."""
    tb = Fraction(time_base)
    if tb <= 0:
        raise ValueError(f"Invalid stream timebase: {time_base}")
    return round(Fraction(str(seconds)) / tb)


def extract_bounded_cfr_clip(
    *,
    source_path: Path,
    output_path: Path,
    start_seconds: float,
    duration_seconds: float,
    target_fps: int = 24,
    audio_sample_rate: int = 48000,
    audio_channels: int = 2,
    crf: int = 16,
    preset: str = "medium",
) -> dict[str, Any]:
    """Extract a bounded range via direct `-ss` seeking at exact CFR and audio duration."""
    validate_output_path_not_source(output_path, [source_path])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    expected_frames = round(duration_seconds * target_fps)
    expected_samples = round(duration_seconds * audio_sample_rate)

    # Use input-side fast seek slightly before target when start >= 3s for frame accuracy
    # without decoding the entire file.
    pre_seek = max(0.0, start_seconds - 2.0) if start_seconds >= 3.0 else 0.0
    fine_seek = start_seconds - pre_seek

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
    ]
    if pre_seek > 0.0:
        cmd.extend(["-ss", f"{pre_seek:.6f}"])
    cmd.extend(["-i", str(source_path)])
    if fine_seek > 0.0:
        cmd.extend(["-ss", f"{fine_seek:.6f}"])
    cmd.extend(
        [
            "-t",
            f"{duration_seconds:.6f}",
            "-vf",
            f"fps={target_fps}",
            "-frames:v",
            str(expected_frames),
            "-af",
            (
                f"aresample={audio_sample_rate}:async=1:first_pts=0,"
                f"apad=whole_len={expected_samples},"
                f"atrim=0:{expected_samples}s"
            ),
            "-ac",
            str(audio_channels),
            "-ar",
            str(audio_sample_rate),
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-fps_mode",
            "cfr",
            "-r",
            str(target_fps),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    subprocess.run(cmd, check=True)

    return {
        "source_path": str(source_path.resolve()),
        "output_path": str(output_path.resolve()),
        "start_seconds": start_seconds,
        "duration_seconds": duration_seconds,
        "target_fps": target_fps,
        "expected_frames": expected_frames,
        "bounded_seek": True,
        "command": cmd,
        "ffmpeg_version": get_tool_version("ffmpeg"),
    }


def extract_reference_frames(
    *,
    source_path: Path,
    timestamps_seconds: list[float],
    output_dir: Path,
    prefix: str,
) -> list[dict[str, Any]]:
    """Extract individual PNG reference frames via bounded direct `-ss` seeking."""
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for idx, ts in enumerate(timestamps_seconds):
        out_png = output_dir / f"{prefix}_{idx:02d}_{ts:.2f}s.png"
        validate_output_path_not_source(out_png, [source_path])
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            f"{ts:.6f}",
            "-i",
            str(source_path),
            "-frames:v",
            "1",
            str(out_png),
        ]
        subprocess.run(cmd, check=True)
        records.append(
            {
                "path": str(out_png.resolve()),
                "source_path": str(source_path.resolve()),
                "timestamp_seconds": ts,
                "sha256": compute_sha256(out_png),
                "command": cmd,
            }
        )
    return records


def detect_black_intervals(
    source_path: Path,
    *,
    start_seconds: float,
    duration_seconds: float,
    luma_threshold: float = 3.0,
    min_gap_seconds: float = 1.0,
) -> list[dict[str, Any]]:
    """Scan ONLY the bounded [start_seconds, start_seconds + duration_seconds] window for black gaps."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_clip = Path(tmpdir) / "bounded_scan.mp4"
        pre_seek = max(0.0, start_seconds - 2.0) if start_seconds >= 3.0 else 0.0
        fine_seek = start_seconds - pre_seek
        cmd = ["ffmpeg", "-v", "error", "-y"]
        if pre_seek > 0.0:
            cmd.extend(["-ss", f"{pre_seek:.6f}"])
        cmd.extend(["-i", str(source_path)])
        if fine_seek > 0.0:
            cmd.extend(["-ss", f"{fine_seek:.6f}"])
        cmd.extend(
            [
                "-t",
                f"{duration_seconds:.6f}",
                "-vf",
                "scale=160:-2",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "18",
                str(tmp_clip),
            ]
        )
        subprocess.run(cmd, check=True)

        cap = cv2.VideoCapture(str(tmp_clip))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        means: list[tuple[int, float]] = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            means.append((idx, float(frame.mean())))
            idx += 1
        cap.release()

    intervals: list[dict[str, Any]] = []
    in_black = False
    seg_start_idx = 0

    for i, luma in means:
        if luma < luma_threshold and not in_black:
            in_black = True
            seg_start_idx = i
        elif luma >= luma_threshold and in_black:
            in_black = False
            dur = (i - seg_start_idx) / fps
            if dur >= min_gap_seconds:
                t0 = seg_start_idx / fps
                t1 = i / fps
                intervals.append(
                    {
                        "id": f"gap_{len(intervals) + 1:02d}",
                        "start_frame": seg_start_idx,
                        "end_frame": i - 1,
                        "start_offset_seconds": round(t0, 4),
                        "end_offset_seconds": round(t1, 4),
                        "source_start_seconds": round(start_seconds + t0, 4),
                        "source_end_seconds": round(start_seconds + t1, 4),
                        "duration_seconds": round(dur, 4),
                        "reason": "verified_black_missing_visual_interval",
                    }
                )
    if in_black:
        i = len(means)
        dur = (i - seg_start_idx) / fps
        if dur >= min_gap_seconds:
            t0 = seg_start_idx / fps
            t1 = i / fps
            intervals.append(
                {
                    "id": f"gap_{len(intervals) + 1:02d}",
                    "start_frame": seg_start_idx,
                    "end_frame": i - 1,
                    "start_offset_seconds": round(t0, 4),
                    "end_offset_seconds": round(t1, 4),
                    "source_start_seconds": round(start_seconds + t0, 4),
                    "source_end_seconds": round(start_seconds + t1, 4),
                    "duration_seconds": round(dur, 4),
                    "reason": "verified_black_missing_visual_interval",
                }
            )
    return intervals


def detect_interlacing(
    source_path: Path,
    *,
    start_seconds: float,
    duration_seconds: float,
) -> dict[str, Any]:
    """Run bounded FFmpeg idet filter to verify whether deinterlacing is required."""
    cmd = [
        "ffmpeg",
        "-v",
        "info",
        "-ss",
        f"{start_seconds:.6f}",
        "-t",
        f"{duration_seconds:.6f}",
        "-i",
        str(source_path),
        "-vf",
        "idet",
        "-an",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    tff = bff = progressive = undetermined = 0
    for line in res.stderr.splitlines():
        if "Multi frame detection:" in line:
            parts = line.split("Multi frame detection:")[1].split()
            kv = {}
            for j in range(0, len(parts) - 1, 2):
                key = parts[j].rstrip(":")
                if parts[j + 1].isdigit():
                    kv[key] = int(parts[j + 1])
            tff = kv.get("TFF", 0)
            bff = kv.get("BFF", 0)
            progressive = kv.get("Progressive", 0)
            undetermined = kv.get("Undetermined", 0)
    info = probe_media(source_path)
    field_order = info.video.field_order if info.video else "unknown"
    interlaced_frames = tff + bff
    classified = progressive + interlaced_frames
    interlaced_ratio = interlaced_frames / max(1, classified)
    # Real interlaced footage exhibits a consistent dominant field parity (either TFF or BFF),
    # whereas high-frequency temporal noise on progressive frames splits roughly 50/50.
    field_dominance = abs(tff - bff) / max(1, interlaced_frames)
    consistent_parity = field_dominance >= 0.55
    if field_order in {"tt", "bb", "tb", "bt"}:
        is_interlaced = interlaced_ratio > 0.10 or interlaced_frames > 10
    elif field_order == "progressive":
        is_interlaced = consistent_parity and interlaced_frames > 20 and interlaced_ratio > 0.50
    else:
        is_interlaced = consistent_parity and interlaced_frames > 15 and interlaced_ratio > 0.35
    return {
        "field_order": field_order,
        "tff": tff,
        "bff": bff,
        "progressive": progressive,
        "undetermined": undetermined,
        "interlaced_ratio": round(interlaced_ratio, 4),
        "field_dominance": round(field_dominance, 4),
        "is_interlaced": is_interlaced,
        "command": cmd,
    }


def verify_exact_cfr_output(
    path: Path,
    *,
    expected_duration_seconds: float,
    expected_fps: int = 24,
    audio_tolerance_seconds: float = 0.05,
    video_tolerance_seconds: float = 0.05,
) -> dict[str, Any]:
    """Verify exact frame count, CFR, and video/audio durations via ffprobe (SMK-01)."""
    info = probe_media(path)
    if info.video is None or info.audio is None:
        raise ValueError(f"Expected both video and audio streams in {path}")

    frame_count = count_video_frames_ffprobe(path)
    expected_frames = round(expected_duration_seconds * expected_fps)
    avg_fps = Fraction(info.video.avg_frame_rate)
    fps_ok = abs(float(avg_fps) - float(expected_fps)) < 0.01
    frames_ok = frame_count == expected_frames
    vid_dur_ok = abs(info.video.duration_seconds - expected_duration_seconds) <= video_tolerance_seconds
    aud_dur_ok = abs(info.audio.duration_seconds - expected_duration_seconds) <= audio_tolerance_seconds

    return {
        "path": str(path.resolve()),
        "passed": bool(fps_ok and frames_ok and vid_dur_ok and aud_dur_ok),
        "video_frames": frame_count,
        "expected_frames": expected_frames,
        "avg_frame_rate": info.video.avg_frame_rate,
        "video_duration_seconds": info.video.duration_seconds,
        "audio_duration_seconds": info.audio.duration_seconds,
        "audio_sample_rate": info.audio.sample_rate,
        "audio_channels": info.audio.channels,
        "checks": {
            "fps_ok": fps_ok,
            "frames_ok": frames_ok,
            "video_duration_ok": vid_dur_ok,
            "audio_duration_ok": aud_dur_ok,
        },
    }


def verify_source_hashes(sources_dict: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Re-hash source files and verify every SHA-256 matches recorded manifest (SMK-02)."""
    entries: dict[str, dict[str, Any]] = {}
    all_unchanged = True
    for label, meta in sources_dict.items():
        src_path = Path(meta["path"])
        expected = str(meta["sha256"])
        actual = compute_sha256(src_path)
        matches = actual == expected
        if not matches:
            all_unchanged = False
        entries[label] = {
            "path": str(src_path),
            "expected_sha256": expected,
            "actual_sha256": actual,
            "matches": matches,
        }
    return {"all_unchanged": all_unchanged, "entries": entries}


def check_git_hygiene(repo_root: Path) -> dict[str, Any]:
    """Verify no media files, model weights, or ignored project paths are tracked in Git (SMK-02)."""
    res = subprocess.run(
        ["git", "ls-files"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line.strip().replace("\\", "/") for line in res.stdout.splitlines() if line.strip()]
    violations: list[str] = []
    for rel in tracked:
        if any(rel.startswith(prefix) for prefix in FORBIDDEN_GIT_PREFIXES):
            violations.append(rel)
            continue
        if Path(rel).suffix.lower() in FORBIDDEN_GIT_EXTENSIONS:
            violations.append(rel)
    return {"clean": len(violations) == 0, "tracked_count": len(tracked), "violations": violations}


def probe_to_dict(info: MediaProbeInfo) -> dict[str, Any]:
    """Serialize MediaProbeInfo into a plain JSON-friendly dictionary."""
    return asdict(info)
