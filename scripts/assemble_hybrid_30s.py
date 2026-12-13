#!/usr/bin/env python
"""Reusable CPU assembly CLI for the 30-second hybrid funeral reconstruction (REQ-01..REQ-08).

Assembles:
  - Shot 01 (f=0..179): exact 1080p master footage reuse + measured workprint fade-out curve
  - Shot 02 (f=180..259): preserved pure-black editorial transition
  - Shot 03 (f=260..505): bidirectional DIS-flow motion-guided propagation between approved/generated keyframes + fade-in
  - Shot 04 (f=506..719): locked-off static-architecture lock + bidirectional foreground/flame propagation
  - Original untouched audio muxing + playable Original vs Reconstructed and Smoke 06 vs New comparison videos.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from puppet_restore.hybrid_reconstruct_30s import (
    apply_fade_envelope,
    assemble_video_with_original_audio,
    build_side_by_side_comparison_video,
    compute_workprint_fade_envelope,
    detect_fixed_widescreen_crop_box,
    propagate_shot_bidirectional_motion_guided,
    validate_30s_shot_plan,
    verify_video_deliverable,
)
from puppet_restore.reference_sheet_packer import sha256_file


def _decode_all_workprint_frames(workprint_mp4: Path, target_wh: tuple[int, int]) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(workprint_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Failed opening workprint: {workprint_mp4}")
    raw_frames: list[np.ndarray] = []
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            raw_frames.append(f)
    finally:
        cap.release()
    y0, y1 = detect_fixed_widescreen_crop_box(raw_frames)
    tw, th = target_wh
    return [cv2.resize(f[y0:y1, :], (tw, th), interpolation=cv2.INTER_LANCZOS4) for f in raw_frames]


def _decode_master_range(master_mp4: Path, start_frame: int, count: int, target_wh: tuple[int, int]) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(master_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Failed opening master video: {master_mp4}")
    tw, th = target_wh
    frames: list[np.ndarray] = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        for _ in range(count):
            ok, f = cap.read()
            if not ok:
                raise RuntimeError(f"Master ended unexpectedly after {len(frames)} frames from {start_frame}")
            if (f.shape[1], f.shape[0]) != (tw, th):
                f = cv2.resize(f, (tw, th), interpolation=cv2.INTER_LANCZOS4)
            frames.append(f)
    finally:
        cap.release()
    return frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assemble 30-second hybrid reconstruction video (CPU-only)")
    parser.add_argument("--plan", type=Path, required=True, help="Path to 30s shot & keyframe manifest JSON")
    parser.add_argument("--workprint-30s", type=Path, required=True, help="Original 30s workprint MP4")
    parser.add_argument("--master-video", type=Path, required=True, help="High-quality 1080p master MP4")
    parser.add_argument("--smoke06-30s", type=Path, required=True, help="Previous Smoke 06 30s comparison MP4")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for assembled videos and reports")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    validate_30s_shot_plan(plan)

    tw, th = int(plan["resolution"][0]), int(plan["resolution"][1])
    fps = int(plan["fps"])
    total_frames = int(plan["total_frames"])
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    workprint_frames = _decode_all_workprint_frames(args.workprint_30s, (tw, th))
    if len(workprint_frames) != total_frames:
        raise RuntimeError(f"Expected {total_frames} workprint frames, decoded {len(workprint_frames)}")

    # Build a clean 1920x808 cropped original MP4 for apples-to-apples comparison
    final_frames: list[np.ndarray] = [np.zeros((th, tw, 3), dtype=np.uint8) for _ in range(total_frames)]
    shot_telemetry: list[dict[str, Any]] = []

    for shot in plan["shots"]:
        st0 = time.perf_counter()
        sid = shot["shot_id"]
        s0, s1 = int(shot["start_frame"]), int(shot["end_frame"])
        count = s1 - s0 + 1
        method = shot["method"]

        if method == "exact_master_reuse":
            master_frames = _decode_master_range(args.master_video, int(shot["master_start_frame"]), count, (tw, th))
            wp_slice = workprint_frames[s0 : s1 + 1]
            fade_s = int(shot.get("fade_out_start_frame", s1 + 1)) - s0
            fade_e = int(shot.get("fade_out_end_frame", s1)) - s0
            if 0 <= fade_s <= fade_e < count:
                env = compute_workprint_fade_envelope(wp_slice, reference_index=max(0, fade_s - 5))
                master_frames = apply_fade_envelope(master_frames, env, start_idx=fade_s, end_idx=fade_e)
            for i in range(count):
                final_frames[s0 + i] = master_frames[i]

        elif method == "editorial_black_preserved":
            black = np.zeros((th, tw, 3), dtype=np.uint8)
            for i in range(count):
                final_frames[s0 + i] = black.copy()

        elif method == "cloud_keyframe_motion_propagated":
            wp_slice = workprint_frames[s0 : s1 + 1]
            kf_paths: dict[str, str] = shot.get("keyframe_paths", {})
            kfs_local: dict[int, np.ndarray] = {}
            for gidx in shot["keyframe_indices"]:
                kp = Path(kf_paths[str(gidx)])
                if not kp.exists():
                    raise FileNotFoundError(f"Keyframe f={gidx} missing for shot '{sid}': {kp}")
                im = cv2.imread(str(kp))
                if im is None:
                    raise RuntimeError(f"Failed reading keyframe f={gidx}: {kp}")
                kfs_local[int(gidx) - s0] = im

            anchor_local = int(shot["authoritative_anchor_frame"]) - s0
            prop = propagate_shot_bidirectional_motion_guided(
                workprint_frames_bgr=wp_slice,
                keyframes_bgr=kfs_local,
                authoritative_anchor_index=anchor_local,
                static_background_lock=bool(shot.get("static_background_lock", False)),
                harmonize_keyframe_color=True,
                temporal_stabilize=True,
            )

            # Apply exact fade-in envelope if shot fades in from editorial black
            if "fade_in_start_frame" in shot and "fade_in_end_frame" in shot:
                fi_s = int(shot["fade_in_start_frame"]) - s0
                fi_e = int(shot["fade_in_end_frame"]) - s0
                if 0 <= fi_s <= fi_e < count:
                    env = compute_workprint_fade_envelope(wp_slice, reference_index=min(count - 1, fi_e + 5))
                    prop = apply_fade_envelope(prop, env, start_idx=fi_s, end_idx=fi_e)

            for i in range(count):
                final_frames[s0 + i] = prop[i]
        else:
            raise ValueError(f"Unsupported shot method: {method}")

        shot_telemetry.append(
            {
                "shot_id": sid,
                "method": method,
                "frame_range": [s0, s1],
                "frame_count": count,
                "runtime_s": round(time.perf_counter() - st0, 2),
            }
        )
        print(f"[DONE] {sid} ({method}, {count}f) in {shot_telemetry[-1]['runtime_s']}s", flush=True)

    # 1. Assemble final 1920x808 24fps 30s video with untouched original audio
    recon_mp4 = out_dir / "funeral_reconstructed_30s_1920x808.mp4"
    assemble_video_with_original_audio(
        frames_bgr=final_frames,
        audio_source_video=args.workprint_30s,
        output_mp4=recon_mp4,
        fps=fps,
        crf=15,
    )
    recon_check = verify_video_deliverable(
        recon_mp4,
        expected_frames=total_frames,
        expected_fps=fps,
        expected_size=(tw, th),
        require_audio=True,
    )

    # 2. Build Original vs Reconstructed side-by-side playable comparison video
    orig_vs_recon_mp4 = out_dir / "comparison_original_vs_reconstructed_30s.mp4"
    build_side_by_side_comparison_video(
        left_video=args.workprint_30s,
        right_video=recon_mp4,
        left_label="ORIGINAL WORKPRINT (00:11:53 - 00:12:23)",
        right_label="HYBRID NANO BANANA + CPU MOTION PROPAGATION",
        audio_source_video=args.workprint_30s,
        output_mp4=orig_vs_recon_mp4,
        panel_size=(960, 404),
        fps=fps,
        crop_left_active=True,
        crop_right_active=False,
    )
    orig_cmp_check = verify_video_deliverable(
        orig_vs_recon_mp4,
        expected_frames=total_frames,
        expected_fps=fps,
        expected_size=(1920, 436),
        require_audio=True,
    )

    # 3. Build Smoke 06 vs New Hybrid Reconstruction side-by-side playable comparison video
    s06_vs_new_mp4 = out_dir / "comparison_smoke06_vs_hybrid_30s.mp4"
    build_side_by_side_comparison_video(
        left_video=args.smoke06_30s,
        right_video=recon_mp4,
        left_label="PREVIOUS SMOKE 06 (Local Wan2.2)",
        right_label="NEW HYBRID RECONSTRUCTION (Master + Nano Banana + Flow)",
        audio_source_video=args.workprint_30s,
        output_mp4=s06_vs_new_mp4,
        panel_size=(960, 404),
        fps=fps,
        crop_left_active=False,
        crop_right_active=False,
    )
    s06_cmp_check = verify_video_deliverable(
        s06_vs_new_mp4,
        expected_frames=total_frames,
        expected_fps=fps,
        expected_size=(1920, 436),
        require_audio=True,
    )

    report: dict[str, Any] = {
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "total_runtime_s": round(time.perf_counter() - t0, 2),
        "uses_local_gpu": False,
        "plan_path": str(args.plan.resolve()),
        "plan_sha256": sha256_file(args.plan),
        "shot_telemetry": shot_telemetry,
        "deliverables": {
            "reconstructed_30s": recon_check,
            "original_vs_reconstructed": orig_cmp_check,
            "smoke06_vs_hybrid": s06_cmp_check,
        },
    }
    report_path = out_dir / "assembly_report_30s.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "SUCCESS", "report": str(report_path), "runtime_s": report["total_runtime_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
