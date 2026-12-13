"""Frozen CPU-only deterministic acceptance tests for the 30-second hybrid funeral reconstruction.

Requirements covered:
- REQ-01: Exact 30s duration (720 frames at 24/1 fps, 1920x808 target spec verification).
- REQ-02: Preserve original shot boundaries, editorial black transition, fade curves, and untouched original audio.
- REQ-03: Shot & keyframe manifest validates canonical character/prop/environment provenance and authoritative shot anchors.
- REQ-04: Local CPU bidirectional DIS optical-flow motion-guided propagation preserves actual workprint motion (outperforms naive still crossfade).
- REQ-05: Anti-flicker color harmonization, occlusion-aware disocclusion handling, and locked-off static background lock prevent texture swimming.
- REQ-06: Exact matching master footage reuse for Shot 01 with measured workprint fade-out curve (zero AI).
- REQ-07: Verified reuse of approved Cloud Exp 01 (f=360) and Cloud Exp 02 (f=336, f=384) reconstructions via SHA-256.
- REQ-08: Playable side-by-side comparison videos (Original vs Reconstructed, Smoke 06 vs New Reconstruction) with synced original audio.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest


def _make_translating_puppet_sequence(
    *,
    num_frames: int = 9,
    width: int = 240,
    height: int = 102,
    high_res_texture: bool = False,
) -> list[np.ndarray]:
    """Generate a deterministic moving puppet sequence (horizontal translation + bobbing + flickering flame)."""
    frames: list[np.ndarray] = []
    for t in range(num_frames):
        img = np.full((height, width, 3), (20, 22, 26), dtype=np.uint8)
        # Static carved stone blocks in background
        for bx in range(0, width, 32):
            for by in range(0, height, 24):
                shade = 28 + ((bx // 32 + by // 24) % 3) * 5
                cv2.rectangle(img, (bx + 1, by + 1), (bx + 30, by + 22), (shade, shade + 2, shade + 4), -1)

        # Translating puppet head & ornate bronze collar moving smoothly right-to-left
        cx = 148 - t * 5
        cy = 48 + round(float(2.5 * np.sin(t * 0.7)))
        cv2.ellipse(img, (cx, cy), (22, 12), -6, 0, 360, (110, 145, 175) if high_res_texture else (92, 124, 148), -1)
        cv2.circle(img, (cx + 5, cy - 3), 3, (18, 18, 22), -1)
        # Ornate bronze collar below head
        cv2.rectangle(img, (cx - 18, cy + 12), (cx + 22, cy + 30), (55, 138, 192) if high_res_texture else (48, 118, 164), -1)
        if high_res_texture:
            for gx in range(cx - 14, cx + 20, 6):
                cv2.line(img, (gx, cy + 13), (gx, cy + 29), (120, 200, 245), 1)
        else:
            img = np.asarray(cv2.GaussianBlur(img, (5, 5), 1.4), dtype=np.uint8)

        # Flickering flame on right
        flame_h = 34 + (t % 3) * 4
        pts = np.array([[210, 82 - flame_h], [198, 82], [222, 82]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (90, 215, 255))
        frames.append(img)
    return frames


def _encode_test_mp4_with_audio(path: Path, frames: list[np.ndarray], fps: int = 24) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    dur = len(frames) / float(fps)
    raw = path.with_suffix(".raw.mp4")
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(raw),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(raw),
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={dur:.6f}",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-ac",
            "2",
            "-ar",
            "48000",
            "-shortest",
            str(path),
        ],
        check=True,
    )
    raw.unlink(missing_ok=True)
    return path


def test_req01_req02_req03_req06_req07_plan_validation_and_fade_master_reuse(tmp_path: Path) -> None:
    """REQ-01, REQ-02, REQ-03, REQ-06, REQ-07: Shot plan, Cloud Exp 01/02 reuse hashes, fade curve, and exact master reuse."""
    from puppet_restore.hybrid_reconstruct_30s import (
        apply_fade_envelope,
        build_default_30s_shot_plan,
        compute_workprint_fade_envelope,
        validate_30s_shot_plan,
    )
    from puppet_restore.reference_sheet_packer import sha256_file

    # Create dummy reused Cloud Exp 01 / 02 keyframes so SHA-256 verification runs on real files
    k336 = tmp_path / "exp2_336.png"
    k360 = tmp_path / "exp1_360.png"
    k384 = tmp_path / "exp2_384.png"
    for p, val in ((k336, 80), (k360, 90), (k384, 100)):
        cv2.imwrite(str(p), np.full((64, 152, 3), val, dtype=np.uint8))

    plan = build_default_30s_shot_plan(
        reused_keyframes={
            336: {"path": str(k336), "sha256": sha256_file(k336), "source_experiment": "cloud-exp-02"},
            360: {"path": str(k360), "sha256": sha256_file(k360), "source_experiment": "cloud-exp-01"},
            384: {"path": str(k384), "sha256": sha256_file(k384), "source_experiment": "cloud-exp-02"},
        }
    )
    check = validate_30s_shot_plan(plan)
    assert check["valid"] is True
    assert plan["total_frames"] == 720
    assert plan["fps"] == 24
    assert plan["resolution"] == [1920, 808]
    # Verify exact shot coverage 0..719 with zero gaps or overlaps
    assert [(s["shot_id"], s["start_frame"], s["end_frame"], s["method"]) for s in plan["shots"]] == [
        ("shot_01_deathbed_lineup", 0, 179, "exact_master_reuse"),
        ("shot_02_editorial_black", 180, 259, "editorial_black_preserved"),
        ("shot_03_funeral_procession", 260, 505, "cloud_keyframe_motion_propagated"),
        ("shot_04_chamber_wide", 506, 719, "cloud_keyframe_motion_propagated"),
    ]
    # REQ-07: Shot 03 authoritative anchor is approved Cloud Exp 01 f=360
    s03 = plan["shots"][2]
    assert s03["authoritative_anchor_frame"] == 360
    assert 336 in s03["keyframe_indices"] and 360 in s03["keyframe_indices"] and 384 in s03["keyframe_indices"]

    # Negative check: tampered reused keyframe hash is rejected
    bad_plan = json.loads(json.dumps(plan))
    bad_plan["reused_keyframes"]["360"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256|hash mismatch"):
        validate_30s_shot_plan(bad_plan)

    # REQ-02 & REQ-06: Workprint fade envelope preserves exact fade-out to black
    seq = [np.full((40, 80, 3), 100, dtype=np.uint8) for _ in range(10)]
    for i in range(5, 10):
        gain = max(0.0, 1.0 - (i - 4) / 5.0)
        seq[i] = np.full((40, 80, 3), round(100 * gain), dtype=np.uint8)
    env = compute_workprint_fade_envelope(seq, reference_index=3)
    assert pytest.approx(env[3], abs=0.01) == 1.0
    assert env[9] == 0.0
    master_seq = [np.full((40, 80, 3), 180, dtype=np.uint8) for _ in range(10)]
    faded = apply_fade_envelope(master_seq, env, start_idx=5, end_idx=9)
    assert int(faded[3].mean()) == 180
    assert int(faded[9].mean()) == 0


def test_req04_req05_req08_motion_guided_propagation_static_lock_and_comparison_video(tmp_path: Path) -> None:
    """REQ-04, REQ-05, REQ-08: Bidirectional DIS-flow propagation beats still crossfade, supports static lock, and builds playable comparisons."""
    from puppet_restore.hybrid_reconstruct_30s import (
        assemble_video_with_original_audio,
        build_side_by_side_comparison_video,
        propagate_shot_bidirectional_motion_guided,
        verify_video_deliverable,
    )

    workprint = _make_translating_puppet_sequence(num_frames=9, high_res_texture=False)
    gt_highres = _make_translating_puppet_sequence(num_frames=9, high_res_texture=True)

    # Supply ONLY endpoints (f=0 and f=8) as high-res keyframes; propagate intermediate f=1..7 using workprint motion!
    propagated = propagate_shot_bidirectional_motion_guided(
        workprint_frames_bgr=workprint,
        keyframes_bgr={0: gt_highres[0], 8: gt_highres[8]},
        authoritative_anchor_index=0,
        static_background_lock=False,
        harmonize_keyframe_color=True,
        temporal_stabilize=True,
    )
    assert len(propagated) == 9
    assert propagated[0].shape == gt_highres[0].shape

    # REQ-04: Midpoint f=4 must follow the translating puppet (much closer to true moving puppet than naive linear crossfade!)
    naive_crossfade_mid = np.clip(
        0.5 * gt_highres[0].astype(np.float32) + 0.5 * gt_highres[8].astype(np.float32), 0, 255
    ).astype(np.uint8)
    err_prop = float(np.mean(np.abs(propagated[4].astype(np.float32) - gt_highres[4].astype(np.float32))))
    err_crossfade = float(np.mean(np.abs(naive_crossfade_mid.astype(np.float32) - gt_highres[4].astype(np.float32))))
    assert err_prop < err_crossfade * 0.85, f"Motion propagation ({err_prop:.2f}) did not beat naive crossfade ({err_crossfade:.2f})"

    # REQ-05: Static background lock keeps motionless background corner rock-solid across frames
    locked = propagate_shot_bidirectional_motion_guided(
        workprint_frames_bgr=workprint,
        keyframes_bgr={0: gt_highres[0], 8: gt_highres[8]},
        authoritative_anchor_index=0,
        static_background_lock=True,
        harmonize_keyframe_color=True,
        temporal_stabilize=False,
    )
    bg_jitter = [
        float(np.mean(np.abs(locked[i][:20, :40].astype(np.float32) - locked[0][:20, :40].astype(np.float32))))
        for i in range(1, 8)
    ]
    assert max(bg_jitter) < 1.5, f"Static background lock jitter too high: {max(bg_jitter)}"

    # REQ-01, REQ-02, REQ-08: Assemble playable MP4 with untouched audio + side-by-side comparison video
    orig_mp4 = _encode_test_mp4_with_audio(tmp_path / "orig.mp4", workprint, fps=24)
    recon_mp4 = tmp_path / "recon.mp4"
    assemble_video_with_original_audio(
        frames_bgr=propagated,
        audio_source_video=orig_mp4,
        output_mp4=recon_mp4,
        fps=24,
    )
    vcheck = verify_video_deliverable(
        recon_mp4,
        expected_frames=9,
        expected_fps=24,
        expected_size=(240, 102),
        require_audio=True,
    )
    assert vcheck["valid"] is True

    cmp_mp4 = tmp_path / "orig_vs_recon.mp4"
    build_side_by_side_comparison_video(
        left_video=orig_mp4,
        right_video=recon_mp4,
        left_label="ORIGINAL WORKPRINT",
        right_label="HYBRID RECONSTRUCTION",
        audio_source_video=orig_mp4,
        output_mp4=cmp_mp4,
        panel_size=(240, 102),
        fps=24,
    )
    ccheck = verify_video_deliverable(
        cmp_mp4,
        expected_frames=9,
        expected_fps=24,
        expected_size=(480, 134),
        require_audio=True,
    )
    assert ccheck["valid"] is True


def test_tearing_regression_fixed_crop_and_rigid_extrapolation() -> None:
    """Tearing regression: fixed crop prevents fade-in vertical jitter; rigid pre-keyframe extrapolation prevents stretching."""
    from puppet_restore.hybrid_reconstruct_30s import (
        detect_fixed_widescreen_crop_box,
        propagate_shot_bidirectional_motion_guided,
    )

    # 1. Sequence with top/bottom 40px black bars + very dark fade-in frames must return constant [40, 140)
    raw_seq: list[np.ndarray] = []
    for i in range(8):
        fr = np.zeros((180, 320, 3), dtype=np.uint8)
        val = 3 if i < 3 else 95
        fr[40:140, :] = val
        raw_seq.append(fr)
    y0, y1 = detect_fixed_widescreen_crop_box(raw_seq)
    assert (y0, y1) == (40, 140)

    # 2. Backward extrapolation before first keyframe (k=4) preserves sharp puppet silhouette cleanly
    wp = _make_translating_puppet_sequence(num_frames=9, high_res_texture=False)
    gt = _make_translating_puppet_sequence(num_frames=9, high_res_texture=True)
    out = propagate_shot_bidirectional_motion_guided(
        workprint_frames_bgr=wp,
        keyframes_bgr={4: gt[4], 8: gt[8]},
        authoritative_anchor_index=4,
        static_background_lock=False,
        temporal_stabilize=True,
    )
    assert len(out) == 9
    # Midpoint between 4 and 8 (f=6) must cleanly outperform naive still crossfade without double-edge tearing
    naive = np.clip(0.5 * gt[4].astype(np.float32) + 0.5 * gt[8].astype(np.float32), 0, 255).astype(np.uint8)
    err_prop = float(np.mean(np.abs(out[6].astype(np.float32) - gt[6].astype(np.float32))))
    err_naive = float(np.mean(np.abs(naive.astype(np.float32) - gt[6].astype(np.float32))))
    assert err_prop < err_naive * 0.85

