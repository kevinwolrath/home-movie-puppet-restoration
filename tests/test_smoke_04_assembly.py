"""Frozen acceptance tests for Smoke 04 (SMK-06).

SMOKE_TEST.md acceptance contract:
- SMK-06: output playable A-restored.mp4, B-reconstructed.mp4 and combined
  120-second preview; separate original/after comparisons, provenance manifest
  and concise review report. Comparison files are not part of the 120-second
  final preview. Human visual approval required before expanding scope.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2

from tests.fixtures import generate_synthetic_video


def test_smk06_assembles_exact_120s_cfr_preview_with_provenance_and_review_report(
    tmp_path: Path,
) -> None:
    """SMK-06: assemble exactly 120s CFR preview from A+B, verify hashes, provenance, and report."""
    from puppet_restore.assemble import AssemblyConfig, assemble_two_minute_preview

    from puppet_restore.media import verify_exact_cfr_output
    from puppet_restore.smoke_manifest import RangeLock, build_smoke_manifest, save_smoke_manifest

    wp = generate_synthetic_video(tmp_path / "workprint.mp4", duration_seconds=6.0, fps="24/1")
    ms = generate_synthetic_video(tmp_path / "master.mp4", duration_seconds=6.0, fps="24/1")
    manifest = build_smoke_manifest(
        project_id="synthetic-assembly",
        workprint_path=wp,
        master_path=ms,
        target_cfr="24/1",
        sequence_a=RangeLock(label="A", start_seconds=0.0, duration_seconds=60.0, rationale="test A"),
        sequence_b=RangeLock(label="B", start_seconds=0.0, duration_seconds=60.0, rationale="test B"),
    )
    manifest_path = tmp_path / "smoke-manifest.json"
    save_smoke_manifest(manifest, manifest_path)

    clip_a = generate_synthetic_video(
        tmp_path / "A-restored.mp4",
        duration_seconds=60.0,
        width=320,
        height=180,
        fps="24/1",
        audio_sample_rate=48000,
        audio_freq_hz=440,
    )
    clip_b = generate_synthetic_video(
        tmp_path / "B-reconstructed.mp4",
        duration_seconds=60.0,
        width=320,
        height=180,
        fps="24/1",
        audio_sample_rate=48000,
        audio_freq_hz=660,
    )
    cmp_a = generate_synthetic_video(
        tmp_path / "A-before-after.mp4",
        duration_seconds=4.0,
        width=640,
        height=180,
        fps="24/1",
    )
    cmp_b = generate_synthetic_video(
        tmp_path / "B-before-after.mp4",
        duration_seconds=4.0,
        width=640,
        height=180,
        fps="24/1",
    )

    out_dir = tmp_path / "final_smoke"
    cfg = AssemblyConfig(
        manifest_path=manifest_path,
        clip_a_path=clip_a,
        clip_b_path=clip_b,
        output_dir=out_dir,
        comparison_paths=[cmp_a, cmp_b],
        target_fps=24,
        expected_a_seconds=60.0,
        expected_b_seconds=60.0,
    )
    result = assemble_two_minute_preview(cfg)

    preview_path = Path(result["artifacts"]["combined_preview_120s"])
    provenance_path = Path(result["artifacts"]["provenance_manifest"])
    report_path = Path(result["artifacts"]["review_report"])

    assert preview_path.exists()
    assert provenance_path.exists()
    assert report_path.exists()

    # Exact 120 seconds, 2880 frames at 24 fps, exact audio duration.
    cfr = verify_exact_cfr_output(
        preview_path,
        expected_duration_seconds=120.0,
        expected_fps=24,
        audio_tolerance_seconds=0.05,
    )
    assert cfr["passed"] is True
    assert cfr["video_frames"] == 2880
    assert abs(cfr["video_duration_seconds"] - 120.0) <= 0.05
    assert abs(cfr["audio_duration_seconds"] - 120.0) <= 0.05

    # Preview must match single-frame width (comparison side-by-side files are NOT inside preview).
    cap = cv2.VideoCapture(str(preview_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    assert (w, h) == (320, 180)

    # Provenance and unchanged source hashes.
    prov = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert prov["source_hash_verification"]["all_unchanged"] is True
    assert prov["smk_checks"]["SMK-01"]["passed"] is True
    assert prov["smk_checks"]["SMK-02"]["passed"] is True
    assert prov["smk_checks"]["SMK-06"]["passed"] is True
    assert len(prov["separate_comparisons"]) == 2
    assert prov["human_visual_approval_required"] is True

    # Review report mentions visual approval gate.
    report_md = report_path.read_text(encoding="utf-8")
    assert "visual approval" in report_md.lower()
    assert "SMK-01" in report_md
    assert "SMK-06" in report_md
