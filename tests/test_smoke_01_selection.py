"""Frozen acceptance tests for Smoke 01 (SMK-01 and SMK-02).

SMOKE_TEST.md acceptance contract:
- SMK-01: two outputs each exactly 60 seconds at chosen CFR, total 120 seconds;
  verify frame counts and audio duration with ffprobe. No processing of other
  film sections beyond bounded reference extraction.
- SMK-02: source SHA-256 unchanged; no media or model weights committed, no
  external uploads.
"""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

from tests.fixtures import generate_synthetic_video, generate_video_with_black_gaps


def test_smk01_probe_records_rational_timebase_pts_and_streams(tmp_path: Path) -> None:
    """SMK-01: ffprobe ingestion records rational frame rate, timebase, PTS, and audio streams."""
    from puppet_restore.media import probe_media

    workprint = generate_synthetic_video(
        tmp_path / "workprint.mp4",
        duration_seconds=8.0,
        width=320,
        height=180,
        fps="24000/1001",
        audio_sample_rate=44100,
        audio_channels=2,
    )
    info = probe_media(workprint)

    assert info.video is not None
    assert info.audio is not None
    assert info.video.width == 320
    assert info.video.height == 180
    assert Fraction(info.video.avg_frame_rate) == Fraction(24000, 1001)
    assert Fraction(info.video.time_base) > 0
    assert info.video.start_pts >= 0
    assert info.audio.sample_rate == 44100
    assert info.audio.channels == 2
    assert abs(info.duration_seconds - 8.0) < 0.2


def test_smk01_exact_60s_cfr_extraction_and_bounded_log(tmp_path: Path) -> None:
    """SMK-01: bounded direct-seek extraction produces exact 60s CFR video/audio and logs bounds."""
    from puppet_restore.media import extract_bounded_cfr_clip, verify_exact_cfr_output

    source = generate_synthetic_video(
        tmp_path / "long_workprint.mp4",
        duration_seconds=75.0,
        width=320,
        height=180,
        fps="24000/1001",
    )
    out_clip = tmp_path / "clip_a_60s.mp4"

    record = extract_bounded_cfr_clip(
        source_path=source,
        output_path=out_clip,
        start_seconds=5.0,
        duration_seconds=60.0,
        target_fps=24,
        audio_sample_rate=48000,
    )

    assert record["start_seconds"] == 5.0
    assert record["duration_seconds"] == 60.0
    assert record["bounded_seek"] is True
    assert "-ss" in record["command"]

    verification = verify_exact_cfr_output(
        out_clip,
        expected_duration_seconds=60.0,
        expected_fps=24,
        audio_tolerance_seconds=0.05,
    )
    assert verification["passed"] is True
    assert verification["video_frames"] == 1440
    assert abs(verification["video_duration_seconds"] - 60.0) <= 0.05
    assert abs(verification["audio_duration_seconds"] - 60.0) <= 0.05


def test_smk01_manifest_locks_two_60s_ranges_and_detects_missing_gaps(tmp_path: Path) -> None:
    """SMK-01: smoke manifest locks exact 60s A/B ranges, rational PTS, and detected black gaps."""
    from puppet_restore.media import detect_black_intervals
    from puppet_restore.smoke_manifest import (
        RangeLock,
        SmokeManifest,
        build_smoke_manifest,
        load_smoke_manifest,
        save_smoke_manifest,
    )

    workprint = generate_video_with_black_gaps(
        tmp_path / "workprint.mp4",
        total_duration=130.0,
        gaps=[(75.0, 80.0), (92.0, 96.0)],
        fps=24,
    )
    master = generate_synthetic_video(
        tmp_path / "master.mp4",
        duration_seconds=120.0,
        width=640,
        height=360,
        fps="24/1",
    )

    gaps = detect_black_intervals(
        workprint,
        start_seconds=65.0,
        duration_seconds=60.0,
        luma_threshold=5.0,
        min_gap_seconds=1.0,
    )
    assert len(gaps) == 2
    assert abs(gaps[0]["start_offset_seconds"] - 10.0) < 0.25
    assert abs(gaps[0]["duration_seconds"] - 5.0) < 0.25
    assert abs(gaps[1]["start_offset_seconds"] - 27.0) < 0.25
    assert abs(gaps[1]["duration_seconds"] - 4.0) < 0.25

    manifest = build_smoke_manifest(
        project_id="synthetic-smoke",
        workprint_path=workprint,
        master_path=master,
        target_cfr="24/1",
        sequence_a=RangeLock(
            label="A",
            start_seconds=2.0,
            duration_seconds=60.0,
            rationale="Synthetic degraded surviving workprint range",
        ),
        sequence_b=RangeLock(
            label="B",
            start_seconds=65.0,
            duration_seconds=60.0,
            rationale="Synthetic workprint range with verified missing black intervals",
            missing_intervals=gaps,
        ),
    )

    manifest_path = tmp_path / "manifests" / "smoke-manifest.json"
    save_smoke_manifest(manifest, manifest_path)
    reloaded = load_smoke_manifest(manifest_path)

    assert isinstance(reloaded, SmokeManifest)
    assert reloaded.sequence_a.duration_seconds == 60.0
    assert reloaded.sequence_b.duration_seconds == 60.0
    assert reloaded.total_duration_seconds == 120.0
    assert reloaded.target_cfr == "24/1"
    assert reloaded.sequence_a.start_pts is not None
    assert reloaded.sequence_b.start_pts is not None
    assert len(reloaded.sequence_b.missing_intervals) == 2

    raw_json = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert raw_json["schema_version"] == "1.0"
    assert len(raw_json["sources"]["workprint"]["sha256"]) == 64
    assert len(raw_json["sources"]["master"]["sha256"]) == 64


def test_smk02_source_sha256_unchanged_and_overwrite_prevented(tmp_path: Path) -> None:
    """SMK-02: source SHA-256 hashes remain identical and output paths cannot overwrite inputs."""
    from puppet_restore.media import (
        compute_sha256,
        extract_bounded_cfr_clip,
        validate_output_path_not_source,
        verify_source_hashes,
    )

    source = generate_synthetic_video(
        tmp_path / "immutable_source.mp4",
        duration_seconds=6.0,
        fps="24/1",
    )
    hash_before = compute_sha256(source)

    with pytest.raises(ValueError, match="overwrite"):
        validate_output_path_not_source(source, [source])

    extract_bounded_cfr_clip(
        source_path=source,
        output_path=tmp_path / "safe_copy.mp4",
        start_seconds=0.0,
        duration_seconds=4.0,
        target_fps=24,
    )

    report = verify_source_hashes({"workprint": {"path": str(source), "sha256": hash_before}})
    assert report["all_unchanged"] is True
    assert report["entries"]["workprint"]["matches"] is True


def test_smk02_git_tracked_files_contain_no_media_or_model_weights() -> None:
    """SMK-02: repository tracked files never include media files, model weights, or projects/."""
    from puppet_restore.media import check_git_hygiene

    repo_root = Path(__file__).resolve().parents[1]
    result = check_git_hygiene(repo_root)
    assert result["clean"] is True, f"Forbidden tracked files found: {result['violations']}"

    # Also double-check directly via git ls-files.
    ls = subprocess.run(
        ["git", "ls-files"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line.strip() for line in ls.stdout.splitlines() if line.strip()]
    forbidden_exts = {".mp4", ".mkv", ".mov", ".avi", ".wav", ".pth", ".safetensors", ".gguf", ".ckpt"}
    for rel in tracked:
        assert not rel.startswith("projects/"), f"projects/ path tracked in git: {rel}"
        assert not rel.startswith("models/"), f"models/ path tracked in git: {rel}"
        assert Path(rel).suffix.lower() not in forbidden_exts, f"Binary asset tracked: {rel}"
