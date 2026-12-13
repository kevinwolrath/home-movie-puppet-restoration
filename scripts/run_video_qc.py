"""Calibrated automated video QC runner & blind diagnostic sheet generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from puppet_restore.hybrid_reconstruct_30s import detect_fixed_widescreen_crop_box
from puppet_restore.video_qc_engine import (
    calibrate_qc_baselines,
    render_qc_diagnostic_sheets,
    run_video_qc,
    score_against_calibration,
)

# Authoritative ROIs (1920x808 active 2.38:1 coordinates)
SHOT01_FG_ROIS = {
    "skeksis_left": (180, 120, 740, 760),
    "skeksis_center": (720, 120, 1260, 760),
    "skeksis_right": (1240, 120, 1780, 760),
}
SHOT01_BG_ROIS = {
    "chamber_upper_wall": (240, 16, 1680, 120),
}

SHOT03_FG_ROIS = {
    "skekzok_and_bier": (180, 80, 1260, 790),
    "rear_and_gourmand": (1080, 120, 1880, 790),
}
SHOT03_BG_ROIS = {
    "stone_corridor_upper": (200, 16, 1720, 130),
}
SHOT03_ZOOM_ROI = (180, 70, 1760, 790)

SHOT04_FG_ROIS = {
    "front_pallbearers": (720, 380, 1230, 690),
    "rear_pallbearers": (430, 390, 740, 670),
    "trailing_attendant": (260, 410, 460, 660),
    "brazier_left": (110, 290, 260, 470),
}
SHOT04_BG_ROIS = {
    "static_bg_wall": (620, 50, 1280, 240),
}
SHOT04_ZOOM_ROI = (100, 270, 1340, 720)


def read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    out: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append(frame)
    cap.release()
    return out


def align_orig_30s(orig_video: Path) -> list[np.ndarray]:
    raw = read_frames(orig_video)
    y0, y1 = detect_fixed_widescreen_crop_box(raw)
    return [cv2.resize(f[y0:y1, :], (1920, 808), interpolation=cv2.INTER_CUBIC) for f in raw]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run calibrated Dark Crystal video QC & generate blind review sheets.")
    parser.add_argument(
        "--original-30s",
        type=Path,
        default=Path("projects/puppet-theatre/outputs/smoke-06-funeral/original-30s.mp4"),
    )
    parser.add_argument(
        "--v2-30s",
        type=Path,
        default=Path("projects/puppet-theatre/outputs/cloud-exp-04-funeral-30s/funeral_reconstructed_30s_1920x808.mp4"),
    )
    parser.add_argument(
        "--shot04-cand",
        type=Path,
        default=Path("projects/puppet-theatre/outputs/cloud-exp-05-motion-wide-5s/wide_5s_ebsynth_reconstructed.mp4"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("projects/puppet-theatre/outputs/qc-calibration-and-reviews"),
    )
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading original 30s workprint and v2 30s baseline...")
    orig_all = align_orig_30s(args.original_30s)
    v2_all = [cv2.resize(f, (1920, 808), interpolation=cv2.INTER_CUBIC) for f in read_frames(args.v2_30s)]
    s04_cand = [cv2.resize(f, (1920, 808), interpolation=cv2.INTER_CUBIC) for f in read_frames(args.shot04_cand)]

    # 1. Known-good calibration baseline: Shot 01 exact 1080p master reuse (f=0..135)
    print("Evaluating known-good baseline: Shot 01 exact master reuse (f=0..135)...")
    good_s01 = run_video_qc(
        orig_frames=orig_all[0:136],
        cand_frames=v2_all[0:136],
        foreground_rois=SHOT01_FG_ROIS,
        background_rois=SHOT01_BG_ROIS,
        start_frame_index=0,
    )

    # 2. Previously rejected baselines from v2
    print("Evaluating rejected v2 baselines (Shot 03 10.8-14s gliding, Shot 03 14-21s morphing, Shot 04 24-29s wide)...")
    rej_s03_glide = run_video_qc(
        orig_frames=orig_all[275:337],
        cand_frames=v2_all[275:337],
        foreground_rois=SHOT03_FG_ROIS,
        background_rois=SHOT03_BG_ROIS,
        keyframe_indices=[336],
        start_frame_index=275,
    )
    rej_s03_morph = run_video_qc(
        orig_frames=orig_all[336:506],
        cand_frames=v2_all[336:506],
        foreground_rois=SHOT03_FG_ROIS,
        background_rois=SHOT03_BG_ROIS,
        keyframe_indices=[336, 360, 384, 420, 456, 480, 505],
        start_frame_index=336,
    )
    rej_s04_wide = run_video_qc(
        orig_frames=orig_all[576:696],
        cand_frames=v2_all[576:696],
        foreground_rois=SHOT04_FG_ROIS,
        background_rois=SHOT04_BG_ROIS,
        keyframe_indices=[612, 666],
        start_frame_index=576,
    )

    cal = calibrate_qc_baselines(
        good_reports={"shot01_exact_master_1982": good_s01},
        rejected_reports={
            "v2_shot03_108_14s_gliding": rej_s03_glide,
            "v2_shot03_14_21s_morphing": rej_s03_morph,
            "v2_shot04_24_29s_wide": rej_s04_wide,
        },
    )

    # 3. Evaluate Shot 04 5s candidate under blind review
    print("Evaluating Shot 04 5s candidate...")
    cand_s04_qc = run_video_qc(
        orig_frames=orig_all[576:696],
        cand_frames=s04_cand,
        foreground_rois=SHOT04_FG_ROIS,
        background_rois=SHOT04_BG_ROIS,
        keyframe_indices=[612, 666],
        start_frame_index=576,
    )
    cand_s04_score = score_against_calibration(cand_s04_qc, cal)
    rej_s04_score = score_against_calibration(rej_s04_wide, cal)

    # Render BLIND diagnostic sheets (Candidate Alpha = v2, Candidate Beta = EbSynth — neutral names!)
    sheets_alpha = render_qc_diagnostic_sheets(
        orig_frames=orig_all[576:696],
        cand_frames=v2_all[576:696],
        qc_report=rej_s04_wide,
        output_dir=out_dir / "blind_review_shot04_round1" / "candidate_alpha",
        candidate_label="Candidate Alpha",
        zoom_roi=SHOT04_ZOOM_ROI,
        keyframe_indices=[612, 666],
    )
    sheets_beta = render_qc_diagnostic_sheets(
        orig_frames=orig_all[576:696],
        cand_frames=s04_cand,
        qc_report=cand_s04_qc,
        output_dir=out_dir / "blind_review_shot04_round1" / "candidate_beta",
        candidate_label="Candidate Beta",
        zoom_roi=SHOT04_ZOOM_ROI,
        keyframe_indices=[612, 666],
    )

    # Also render Shot 03 diagnostic sheets for our own diagnosis of 10.8-14s & 14-21s
    render_qc_diagnostic_sheets(
        orig_frames=orig_all[275:337],
        cand_frames=v2_all[275:337],
        qc_report=rej_s03_glide,
        output_dir=out_dir / "diag_shot03_v2_108_14s",
        candidate_label="v2 Shot03 Early",
        zoom_roi=SHOT03_ZOOM_ROI,
        keyframe_indices=[336],
    )
    render_qc_diagnostic_sheets(
        orig_frames=orig_all[336:506],
        cand_frames=v2_all[336:506],
        qc_report=rej_s03_morph,
        output_dir=out_dir / "diag_shot03_v2_14_21s",
        candidate_label="v2 Shot03 Mid",
        zoom_roi=SHOT03_ZOOM_ROI,
        keyframe_indices=[360, 384, 420, 456, 480],
    )

    payload: dict[str, Any] = {
        "calibration": cal,
        "good_shot01_headline": good_s01["headline"],
        "rejected_v2_shot03_early_headline": rej_s03_glide["headline"],
        "rejected_v2_shot03_mid_headline": rej_s03_morph["headline"],
        "rejected_v2_shot04_headline": rej_s04_wide["headline"],
        "candidate_beta_shot04_headline": cand_s04_qc["headline"],
        "candidate_alpha_score": rej_s04_score,
        "candidate_beta_score": cand_s04_score,
        "candidate_alpha_full": rej_s04_wide,
        "candidate_beta_full": cand_s04_qc,
        "sheets_alpha": sheets_alpha,
        "sheets_beta": sheets_beta,
    }
    report_path = out_dir / "qc_calibration_and_shot04_round1.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== EMPIRICAL QC CALIBRATION SUMMARY ===")
    for k, m in cal["metrics"].items():
        a_val = rej_s04_wide["headline"][k]
        b_val = cand_s04_qc["headline"][k]
        print(
            f"{k:30s} | good_master={m['good_mean']:7.3f} | rej_mean={m['rejected_mean']:7.3f} | "
            f"Alpha(v2)={a_val:7.3f} | Beta(EbSynth)={b_val:7.3f}"
        )
    print(f"\nShot 03 v2 Early (10.8-14s) rigid_gliding={rej_s03_glide['fg_bg_separation']['rigid_gliding_suspected']} "
          f"non_rigid={rej_s03_glide['fg_bg_separation']['non_rigid_articulation_ratio']:.3f} "
          f"parallax={rej_s03_glide['fg_bg_separation']['parallax_ratio']:.3f}")
    print(f"Shot 03 v2 Mid   (14-21s)   max_kf_jump={rej_s03_morph['keyframe_discontinuity']['max_jump_ratio']:.3f} "
          f"fg_cos={rej_s03_morph['headline']['fg_mean_flow_cosine']:.3f} "
          f"max_lag={rej_s03_morph['headline']['trajectory_max_lag_px']:.2f} "
          f"edge_f1={rej_s03_morph['headline']['fg_mean_edge_f1']:.3f}")
    print(f"\nSaved full calibrated QC report: {report_path}")


if __name__ == "__main__":
    main()
