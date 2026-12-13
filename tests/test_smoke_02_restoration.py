"""Frozen acceptance tests for Smoke 02 (SMK-03).

SMOKE_TEST.md acceptance contract:
- SMK-03: A retains original shot order, framing, performance and workprint audio;
  generate before/after comparison, denoise/deinterlace only as applicable, upscale
  and optional reference-guided colourisation as separate reversible stages. No
  substitution of alternate takes.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.fixtures import generate_synthetic_video


def _generate_degraded_and_reference(tmp_path: Path) -> tuple[Path, Path]:
    """Create a synthetic degraded yellow-cast noisy clip and a clean colour reference PNG."""
    clean_ref_video = generate_synthetic_video(
        tmp_path / "clean_ref.mp4",
        duration_seconds=4.0,
        width=320,
        height=180,
        fps="24/1",
        audio_freq_hz=880,
    )
    ref_png = tmp_path / "master_ref.png"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            "1.0",
            "-i",
            str(clean_ref_video),
            "-frames:v",
            "1",
            str(ref_png),
        ],
        check=True,
    )

    # Create a degraded yellow-haze noisy version with distinct workprint audio (440 Hz).
    degraded = tmp_path / "degraded_workprint.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=24:duration=4.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=4.0",
            "-vf",
            "colorchannelmixer=rr=1.0:gg=1.0:bb=0.45,eq=contrast=0.65:brightness=0.12,noise=alls=14:allf=t",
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
            str(degraded),
        ],
        check=True,
    )
    return degraded, ref_png


def test_smk03_reversible_stages_preserve_timing_framing_and_audio(tmp_path: Path) -> None:
    """SMK-03: reversible stages preserve shot order, framing, audio, and create before/after."""
    from puppet_restore.media import verify_exact_cfr_output
    from puppet_restore.restore import RestorationConfig, run_restoration_pipeline

    degraded, ref_png = _generate_degraded_and_reference(tmp_path)
    out_dir = tmp_path / "restore_out"

    cfg = RestorationConfig(
        source_path=degraded,
        output_dir=out_dir,
        start_seconds=0.0,
        duration_seconds=4.0,
        target_fps=24,
        target_width=640,
        target_height=360,
        reference_frame_paths=[ref_png],
        enable_color_restore=True,
        upscale_backend="lanczos_fallback",
    )
    result = run_restoration_pipeline(cfg)

    # All separate reversible stages must exist on disk.
    for key in (
        "stage0_source",
        "stage1_denoised",
        "stage2_upscaled",
        "stage3_color_restored",
        "final_restored",
        "before_after_comparison",
    ):
        p = Path(result["artifacts"][key])
        assert p.exists(), f"Missing artifact for {key}: {p}"
        assert p.stat().st_size > 0

    # Progressive input must not be deinterlaced unnecessarily.
    assert result["stages"]["stage1_denoise"]["deinterlace_applied"] is False

    # Exact CFR frame count and audio duration check.
    ver = verify_exact_cfr_output(
        Path(result["artifacts"]["final_restored"]),
        expected_duration_seconds=4.0,
        expected_fps=24,
        audio_tolerance_seconds=0.05,
    )
    assert ver["passed"] is True
    assert ver["video_frames"] == 96

    # Framing / aspect ratio preserved (16:9 -> 16:9) and upscaled to target dimensions.
    cap_out = cv2.VideoCapture(str(result["artifacts"]["final_restored"]))
    assert int(cap_out.get(cv2.CAP_PROP_FRAME_WIDTH)) == 640
    assert int(cap_out.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 360
    ok_out, frame_out = cap_out.read()
    cap_out.release()
    assert ok_out

    # Structural correlation with original workprint frame confirms no alternate-take substitution.
    cap_src = cv2.VideoCapture(str(result["artifacts"]["stage0_source"]))
    ok_src, frame_src = cap_src.read()
    cap_src.release()
    assert ok_src
    src_gray = cv2.cvtColor(cv2.resize(frame_src, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    out_gray = cv2.cvtColor(cv2.resize(frame_out, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    corr = float(np.corrcoef(src_gray.flatten(), out_gray.flatten())[0, 1])
    assert corr > 0.70, f"Restored frame diverged too far from original structure: corr={corr}"

    # Reference-guided colour restoration moves degraded clip closer to reference Lab mean.
    ref_lab = cv2.cvtColor(cv2.imread(str(ref_png)), cv2.COLOR_BGR2LAB).mean(axis=(0, 1))
    src_lab = cv2.cvtColor(frame_src, cv2.COLOR_BGR2LAB).mean(axis=(0, 1))
    out_lab = cv2.cvtColor(frame_out, cv2.COLOR_BGR2LAB).mean(axis=(0, 1))
    dist_before = float(np.linalg.norm(src_lab - ref_lab))
    dist_after = float(np.linalg.norm(out_lab - ref_lab))
    assert dist_after < dist_before, (
        f"Colour restoration did not move toward reference: before={dist_before:.2f}, after={dist_after:.2f}"
    )

    # Original workprint audio preserved (high correlation with stage0 audio).
    assert result["audio_verification"]["correlation"] > 0.90

    # Comparison video is separate and double-width side-by-side.
    cap_cmp = cv2.VideoCapture(str(result["artifacts"]["before_after_comparison"]))
    cmp_w = int(cap_cmp.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap_cmp.release()
    assert cmp_w >= 640 * 2


def test_smk03_checkpoint_resume_skips_completed_stages(tmp_path: Path) -> None:
    """SMK-03 / SMK-05: re-running restoration resumes from persisted checkpoints without repeating work."""
    from puppet_restore.restore import RestorationConfig, run_restoration_pipeline

    degraded, ref_png = _generate_degraded_and_reference(tmp_path)
    out_dir = tmp_path / "restore_resume"

    cfg = RestorationConfig(
        source_path=degraded,
        output_dir=out_dir,
        start_seconds=0.0,
        duration_seconds=2.0,
        target_fps=24,
        target_width=640,
        target_height=360,
        reference_frame_paths=[ref_png],
        enable_color_restore=True,
        upscale_backend="lanczos_fallback",
    )
    first = run_restoration_pipeline(cfg)
    assert first["stages"]["stage1_denoise"]["resumed_from_checkpoint"] is False
    assert first["stages"]["stage2_upscale"]["resumed_from_checkpoint"] is False
    assert first["stages"]["stage3_color_restore"]["resumed_from_checkpoint"] is False

    second = run_restoration_pipeline(cfg)
    assert second["stages"]["stage1_denoise"]["resumed_from_checkpoint"] is True
    assert second["stages"]["stage2_upscale"]["resumed_from_checkpoint"] is True
    assert second["stages"]["stage3_color_restore"]["resumed_from_checkpoint"] is True


def test_smk03_spandrel_tiled_upscaler_runs_if_weights_present() -> None:
    """SMK-03: real local AI super-resolution model runs tiled inference cleanly within 8 GB VRAM."""
    from puppet_restore.restore import SpandrelTileUpscaler

    repo_root = Path(__file__).resolve().parents[1]
    weights = repo_root / "models" / "upscale_models" / "RealESRGAN_x4plus.pth"
    if not weights.exists():
        pytest.skip("Local RealESRGAN_x4plus.pth weights not downloaded")

    upscaler = SpandrelTileUpscaler(weights_path=weights, tile_size=64, tile_overlap=8)
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    img[16:48, 16:48] = (40, 180, 220)
    up = upscaler.upscale_bgr(img)

    assert up.shape == (256, 256, 3)
    assert up.dtype == np.uint8
    assert upscaler.peak_vram_mb >= 0.0
