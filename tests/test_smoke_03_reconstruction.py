"""Frozen acceptance tests for Smoke 03 (SMK-04 and SMK-05).

SMOKE_TEST.md acceptance contract:
- SMK-04: B contains actual newly generated moving imagery in missing intervals,
  using local reference-conditioned model; no still-image pan, unrelated footage,
  fake generation or placeholder presented as result. Preserve existing
  footage/audio wherever usable; do not invent dialogue. Record generated ranges
  and references.
- SMK-05: run on Windows NVIDIA 8 GB VRAM with quantisation/offload/tiling as
  supported; benchmark first short shot, log peak memory and runtime, checkpoint
  per shot and resume without repeating completed work. If model fails, report
  actual failure and keep A usable.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tests.fixtures import generate_video_with_black_gaps


def _create_animated_moving_shot(
    output_path: Path,
    *,
    width: int,
    height: int,
    num_frames: int,
    fps: int = 24,
    seed: int = 1,
) -> Path:
    """Create a real multi-frame animated clip with non-rigid local motion (not a still pan)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    rng = np.random.default_rng(seed)
    base_bg = rng.integers(35, 75, size=(height, width, 3), dtype=np.uint8)
    for i in range(num_frames):
        frame = base_bg.copy()
        # Multiple independently moving & deforming shapes -> non-rigid motion.
        cx1 = int(width * 0.25 + 40 * np.sin(i * 0.25))
        cy1 = int(height * 0.50 + 25 * np.cos(i * 0.18))
        r1 = int(20 + 6 * np.sin(i * 0.3))
        cv2.circle(frame, (cx1, cy1), r1, (50, 140, 230), -1)

        cx2 = int(width * 0.72 + 30 * np.cos(i * 0.31))
        cy2 = int(height * 0.48 - 20 * np.sin(i * 0.22))
        cv2.ellipse(frame, (cx2, cy2), (28, 16), i * 9.0, 0, 360, (190, 90, 60), -1)

        # Flickering lantern glow.
        glow = int(120 + 70 * np.sin(i * 0.45))
        cv2.circle(frame, (width // 2, int(height * 0.22)), 14, (40, glow, 240), -1)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return output_path


def _create_still_pan_clip(output_path: Path, width: int = 320, height: int = 180, num_frames: int = 48) -> Path:
    """Create a synthetic still-image pan (rigid translation of one static image) that SMK-04 must reject."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    big = rng.integers(30, 220, size=(height, width + num_frames + 10, 3), dtype=np.uint8)
    cv2.rectangle(big, (60, 40), (200, 140), (80, 180, 220), -1)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        "24",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for i in range(num_frames):
        crop = big[:, i : i + width]
        proc.stdin.write(crop.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return output_path


def test_smk04_rejects_still_image_pan_or_static_placeholder(tmp_path: Path) -> None:
    """SMK-04: motion validator rejects static frames and rigid still-image pans, accepts real motion."""
    from puppet_restore.reconstruct import validate_generated_moving_imagery

    # 1. Static black placeholder -> rejected
    black = tmp_path / "black.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:r=24:d=2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(black),
        ],
        check=True,
    )
    res_black = validate_generated_moving_imagery(black)
    assert res_black["passed"] is False

    # 2. Rigid still-image pan -> rejected
    pan = _create_still_pan_clip(tmp_path / "still_pan.mp4")
    res_pan = validate_generated_moving_imagery(pan)
    assert res_pan["passed"] is False
    assert res_pan["is_still_pan"] is True

    # 3. Genuine non-rigid moving imagery -> accepted
    real_motion = _create_animated_moving_shot(
        tmp_path / "real_motion.mp4",
        width=320,
        height=180,
        num_frames=48,
    )
    res_real = validate_generated_moving_imagery(real_motion)
    assert res_real["passed"] is True
    assert res_real["is_still_pan"] is False
    assert res_real["mean_luma"] > 15.0


def test_smk04_reconstructs_only_missing_intervals_and_preserves_usable_footage_and_audio(
    tmp_path: Path,
) -> None:
    """SMK-04: B replaces ONLY missing intervals with moving imagery and preserves usable footage/audio."""
    from puppet_restore.media import detect_black_intervals, verify_exact_cfr_output
    from puppet_restore.reconstruct import (
        ReconstructionConfig,
        ShotSpec,
        run_reconstruction_pipeline,
    )

    workprint = generate_video_with_black_gaps(
        tmp_path / "workprint_b.mp4",
        total_duration=10.0,
        gaps=[(3.0, 6.0)],
        width=320,
        height=180,
        fps=24,
        audio_freq_hz=520,
    )
    gaps = detect_black_intervals(
        workprint,
        start_seconds=0.0,
        duration_seconds=10.0,
        luma_threshold=5.0,
        min_gap_seconds=1.0,
    )
    assert len(gaps) == 1

    ref_png = tmp_path / "ref_start.png"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", "1.0", "-i", str(workprint), "-frames:v", "1", str(ref_png)],
        check=True,
    )

    def local_test_generator(shot: ShotSpec, out_mp4: Path) -> dict[str, Any]:
        _create_animated_moving_shot(
            out_mp4,
            width=shot.gen_width,
            height=shot.gen_height,
            num_frames=shot.num_frames,
            fps=shot.fps,
            seed=shot.seed,
        )
        return {
            "backend": "local_synthetic_test_generator",
            "peak_vram_mb": 128.0,
            "runtime_seconds": 0.25,
        }

    cfg = ReconstructionConfig(
        source_path=workprint,
        output_dir=tmp_path / "recon_out",
        start_seconds=0.0,
        duration_seconds=10.0,
        target_fps=24,
        target_width=320,
        target_height=180,
        missing_intervals=gaps,
        reference_frame_paths=[ref_png],
        gen_width=320,
        gen_height=192,
        max_shot_seconds=3.5,
    )

    report = run_reconstruction_pipeline(cfg, shot_generator=local_test_generator)
    final_mp4 = Path(report["artifacts"]["final_reconstructed"])
    assert final_mp4.exists()

    cfr = verify_exact_cfr_output(final_mp4, expected_duration_seconds=10.0, expected_fps=24)
    assert cfr["passed"] is True
    assert cfr["video_frames"] == 240
    assert report["audio_verification"]["correlation"] > 0.90

    # Verify usable frame (frame 24 = 1.0s) matches original, while missing frame (frame 108 = 4.5s) is populated.
    cap_src = cv2.VideoCapture(str(report["artifacts"]["stage0_source"]))
    cap_out = cv2.VideoCapture(str(final_mp4))
    cap_src.set(cv2.CAP_PROP_POS_FRAMES, 24)
    cap_out.set(cv2.CAP_PROP_POS_FRAMES, 24)
    ok1, f_src_u = cap_src.read()
    ok2, f_out_u = cap_out.read()
    assert ok1 and ok2
    usable_corr = float(
        np.corrcoef(f_src_u.astype(np.float32).flatten(), f_out_u.astype(np.float32).flatten())[0, 1]
    )
    assert usable_corr > 0.90, f"Usable footage was altered: corr={usable_corr}"

    cap_src.set(cv2.CAP_PROP_POS_FRAMES, 108)
    cap_out.set(cv2.CAP_PROP_POS_FRAMES, 108)
    ok3, f_src_g = cap_src.read()
    ok4, f_out_g = cap_out.read()
    cap_src.release()
    cap_out.release()
    assert ok3 and ok4
    assert float(f_src_g.mean()) < 5.0
    assert float(f_out_g.mean()) > 15.0

    # Provenance must record generated ranges and reference hashes.
    assert len(report["generated_shots"]) >= 1
    assert len(report["reference_hashes"]) >= 1
    assert Path(report["artifacts"]["before_after_comparison"]).exists()


def test_smk05_shot_checkpoint_resume_and_telemetry_logging(tmp_path: Path) -> None:
    """SMK-05: per-shot checkpointing resumes without re-running completed shots and logs telemetry."""
    from puppet_restore.media import detect_black_intervals
    from puppet_restore.reconstruct import (
        ReconstructionConfig,
        ShotSpec,
        run_reconstruction_pipeline,
    )

    workprint = generate_video_with_black_gaps(
        tmp_path / "workprint_resume.mp4",
        total_duration=12.0,
        gaps=[(2.0, 5.0), (7.0, 9.5)],
        width=320,
        height=180,
        fps=24,
    )
    gaps = detect_black_intervals(
        workprint,
        start_seconds=0.0,
        duration_seconds=12.0,
        luma_threshold=5.0,
        min_gap_seconds=1.0,
    )
    ref_png = tmp_path / "ref.png"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", "0.5", "-i", str(workprint), "-frames:v", "1", str(ref_png)],
        check=True,
    )

    call_count = 0

    def counting_generator(shot: ShotSpec, out_mp4: Path) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        _create_animated_moving_shot(
            out_mp4,
            width=shot.gen_width,
            height=shot.gen_height,
            num_frames=shot.num_frames,
            fps=shot.fps,
            seed=shot.seed,
        )
        return {
            "backend": "counting_test_gen",
            "peak_vram_mb": 2048.5,
            "runtime_seconds": 1.25,
        }

    cfg = ReconstructionConfig(
        source_path=workprint,
        output_dir=tmp_path / "recon_resume",
        start_seconds=0.0,
        duration_seconds=12.0,
        target_fps=24,
        target_width=320,
        target_height=180,
        missing_intervals=gaps,
        reference_frame_paths=[ref_png],
        gen_width=320,
        gen_height=192,
        max_shot_seconds=3.5,
    )

    first = run_reconstruction_pipeline(cfg, shot_generator=counting_generator)
    first_calls = call_count
    assert first_calls >= 2
    assert all(not s["resumed_from_checkpoint"] for s in first["generated_shots"])
    assert all(s["peak_vram_mb"] > 0 for s in first["generated_shots"])
    assert all(s["runtime_seconds"] >= 0 for s in first["generated_shots"])

    second = run_reconstruction_pipeline(cfg, shot_generator=counting_generator)
    assert call_count == first_calls, "Completed shots were regenerated instead of resumed!"
    assert all(s["resumed_from_checkpoint"] for s in second["generated_shots"])


def test_smk05_comfyui_wan22_workflow_builder_valid_schema() -> None:
    """SMK-05: ComfyUI Wan2.2-TI2V-5B GGUF workflow uses 8 GB VRAM-safe quantization and tiled VAE."""
    from puppet_restore.reconstruct import build_wan22_comfyui_workflow

    wf = build_wan22_comfyui_workflow(
        unet_name="Wan2.2-TI2V-5B-Q5_K_M.gguf",
        clip_name="umt5-xxl-encoder-Q5_K_M.gguf",
        vae_name="wan2.2_vae.safetensors",
        start_image_name="ref_01.png",
        positive_prompt="Practical 1980s puppets dancing in warm candlelit earthen tavern",
        negative_prompt="blurry, modern cgi, text, watermark, static image",
        width=768,
        height=320,
        length_frames=61,
        steps=18,
        cfg=5.0,
        seed=42,
        filename_prefix="smoke_b_shot_01",
    )

    class_types = {node["class_type"] for node in wf.values()}
    assert "UnetLoaderGGUF" in class_types
    assert "CLIPLoaderGGUF" in class_types
    assert "VAELoader" in class_types
    assert "Wan22ImageToVideoLatent" in class_types
    assert "KSampler" in class_types
    assert "VAEDecodeTiled" in class_types
    assert "SaveImage" in class_types

    wan_node = next(n for n in wf.values() if n["class_type"] == "Wan22ImageToVideoLatent")
    assert wan_node["inputs"]["width"] % 32 == 0
    assert wan_node["inputs"]["height"] % 32 == 0
    assert (wan_node["inputs"]["length"] - 1) % 4 == 0
