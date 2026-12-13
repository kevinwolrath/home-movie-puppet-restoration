"""Frozen deterministic acceptance tests for the automated video quality-control engine.

Verifies that all 9 mandated defect detectors genuinely distinguish clean source-aligned footage
from synthetic regressions:
  1. Frozen/stationary-frame runs where original moves.
  2. Rigid-translation gliding when original has articulated non-rigid puppet motion.
  3. Keyframe boundary discontinuities (abrupt snap/pop at keyframe k).
  4. Temporal texture swimming / background shimmer.
  5. Disappearing / misplaced silhouette objects.
  6. Calibrated baseline comparison (good vs rejected) & blind diagnostic visual sheet rendering.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from puppet_restore.video_qc_engine import (
    calibrate_qc_baselines,
    render_qc_diagnostic_sheets,
    run_video_qc,
)


def _make_articulated_reference_clip(
    num_frames: int = 20,
    width: int = 240,
    height: int = 104,
) -> tuple[list[np.ndarray], dict[str, tuple[int, int, int, int]]]:
    """Create a synthetic articulated puppet scene (moving body + independent head bob + static wall)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    wall = np.zeros((height, width, 3), dtype=np.float32)
    pat = 10.0 * np.sin(xx * 0.22) * np.cos(yy * 0.19) + 6.0 * np.sin((xx + yy) * 0.11)
    wall[:, :, 0] = 42.0 + pat
    wall[:, :, 1] = 38.0 + pat
    wall[:, :, 2] = 44.0 + pat

    frames: list[np.ndarray] = []
    for t in range(num_frames):
        img = wall.copy()
        # Body moves right steadily while head bobs strongly & robe hem sways independently
        bx = 72.0 + t * 2.5
        by = 62.0
        head_x = bx + 5.0 * np.sin(t * 0.9)
        head_y = by - 18.0 + 4.5 * np.cos(t * 1.1)
        robe_x = bx - 6.0 * np.sin(t * 0.7)

        cv2.ellipse(img, (round(robe_x), round(by + 10)), (15, 13), 0, 0, 360, (125, 60, 145), -1)
        cv2.ellipse(img, (round(bx), round(by)), (12, 16), 0, 0, 360, (145, 75, 165), -1)
        cv2.circle(img, (round(head_x), round(head_y)), 8, (185, 195, 215), -1)
        cv2.circle(img, (round(head_x + 3), round(head_y - 1)), 2, (250, 250, 255), -1)
        # Small prop pedestal that stays visible
        cv2.rectangle(img, (185, 56), (201, 86), (95, 110, 135), -1)
        frames.append(np.clip(img, 0, 255).astype(np.uint8))

    rois = {
        "puppet_fg": (50, 28, 165, 94),
        "prop_pedestal": (176, 48, 212, 92),
        "static_bg_wall": (20, 4, 220, 24),
    }
    return frames, rois


def test_qc_detects_freezing_runs_and_keyframe_pops() -> None:
    """QC must flag stationary-frame runs and sharp keyframe boundary jumps on a frozen-then-snapping candidate."""
    orig, rois = _make_articulated_reference_clip(num_frames=20)
    # Candidate freezes on frame 0 for f=0..9, then abruptly snaps to orig[10] at keyframe k=10!
    cand = [orig[0].copy() for _ in range(10)] + [f.copy() for f in orig[10:]]

    clean_qc = run_video_qc(
        orig_frames=orig,
        cand_frames=orig,
        foreground_rois={"puppet_fg": rois["puppet_fg"], "prop_pedestal": rois["prop_pedestal"]},
        background_rois={"static_bg_wall": rois["static_bg_wall"]},
        keyframe_indices=[0, 10, 19],
        eval_width=240,
    )
    frozen_qc = run_video_qc(
        orig_frames=orig,
        cand_frames=cand,
        foreground_rois={"puppet_fg": rois["puppet_fg"], "prop_pedestal": rois["prop_pedestal"]},
        background_rois={"static_bg_wall": rois["static_bg_wall"]},
        keyframe_indices=[0, 10, 19],
        eval_width=240,
    )

    assert clean_qc["stationary_runs"]["max_run_frames"] == 0
    assert frozen_qc["stationary_runs"]["max_run_frames"] >= 6
    assert frozen_qc["keyframe_discontinuity"]["max_jump_ratio"] > clean_qc["keyframe_discontinuity"]["max_jump_ratio"] * 2.5
    assert frozen_qc["trajectory"]["puppet_fg"]["max_lag_px"] > 10.0


def test_qc_detects_rigid_gliding_and_background_shimmer_and_missing_object() -> None:
    """QC must separately catch rigid gliding (missing articulation), texture flicker, and disappearing objects."""
    orig, rois = _make_articulated_reference_clip(num_frames=20)
    rng = np.random.default_rng(7)

    # 1. Rigidly translating candidate: shifts frame 0 globally (gliding puppet + dragging background!)
    gliding: list[np.ndarray] = []
    for t in range(len(orig)):
        m = np.array([[1.0, 0.0, t * 2.5], [0.0, 1.0, 0.0]], dtype=np.float32)
        shifted = cv2.warpAffine(orig[0], m, (240, 104), borderMode=cv2.BORDER_REPLICATE)
        gliding.append(shifted)

    # 2. Shimmering + missing-object candidate: erases prop pedestal and adds strong per-frame texture flicker
    flicker_missing: list[np.ndarray] = []
    for t, f in enumerate(orig):
        bad = f.copy()
        # Erase pedestal
        cv2.rectangle(bad, (182, 52), (205, 90), (42, 38, 44), -1)
        # Add heavy texture shimmer on static wall and body
        jitter = rng.normal(0.0, 16.0, size=bad.shape).astype(np.float32)
        if t % 2 == 1:
            jitter += 10.0
        bad = np.clip(bad.astype(np.float32) + jitter, 0, 255).astype(np.uint8)
        flicker_missing.append(bad)

    clean_qc = run_video_qc(
        orig_frames=orig,
        cand_frames=orig,
        foreground_rois={"puppet_fg": rois["puppet_fg"], "prop_pedestal": rois["prop_pedestal"]},
        background_rois={"static_bg_wall": rois["static_bg_wall"]},
        eval_width=240,
    )
    glide_qc = run_video_qc(
        orig_frames=orig,
        cand_frames=gliding,
        foreground_rois={"puppet_fg": rois["puppet_fg"], "prop_pedestal": rois["prop_pedestal"]},
        background_rois={"static_bg_wall": rois["static_bg_wall"]},
        eval_width=240,
    )
    shimmer_qc = run_video_qc(
        orig_frames=orig,
        cand_frames=flicker_missing,
        foreground_rois={"puppet_fg": rois["puppet_fg"], "prop_pedestal": rois["prop_pedestal"]},
        background_rois={"static_bg_wall": rois["static_bg_wall"]},
        eval_width=240,
    )

    # Gliding breaks foreground/background separation & loses internal non-rigid articulation
    assert glide_qc["fg_bg_separation"]["rigid_gliding_suspected"] is True
    assert glide_qc["fg_bg_separation"]["non_rigid_articulation_ratio"] < 0.65

    # Shimmer spikes temporal texture error & static wall flicker; missing object drops silhouette edge F1
    assert shimmer_qc["temporal_texture"]["flow_warped_photometric_err"] > clean_qc["temporal_texture"]["flow_warped_photometric_err"] + 8.0
    assert shimmer_qc["temporal_texture"]["static_bg_mean_d1"] > clean_qc["temporal_texture"]["static_bg_mean_d1"] + 8.0
    assert shimmer_qc["silhouette_stability"]["prop_pedestal"]["mean_edge_f1"] < clean_qc["silhouette_stability"]["prop_pedestal"]["mean_edge_f1"] - 0.30


def test_calibration_and_blind_diagnostic_sheets(tmp_path: Path) -> None:
    """Calibration builds anchored bands from good vs rejected reports, and diagnostic sheets render cleanly."""
    orig, rois = _make_articulated_reference_clip(num_frames=16)
    rejected = [orig[0].copy() for _ in range(8)] + [f.copy() for f in orig[8:]]

    good_qc = run_video_qc(
        orig_frames=orig,
        cand_frames=orig,
        foreground_rois={"puppet_fg": rois["puppet_fg"]},
        background_rois={"static_bg_wall": rois["static_bg_wall"]},
        keyframe_indices=[0, 8, 15],
        eval_width=240,
    )
    bad_qc = run_video_qc(
        orig_frames=orig,
        cand_frames=rejected,
        foreground_rois={"puppet_fg": rois["puppet_fg"]},
        background_rois={"static_bg_wall": rois["static_bg_wall"]},
        keyframe_indices=[0, 8, 15],
        eval_width=240,
    )

    cal = calibrate_qc_baselines(
        good_reports={"synthetic_good": good_qc},
        rejected_reports={"synthetic_frozen": bad_qc},
    )
    assert "metrics" in cal
    assert "fg_mean_flow_cosine" in cal["metrics"]
    assert cal["metrics"]["fg_mean_flow_cosine"]["good_mean"] > cal["metrics"]["fg_mean_flow_cosine"]["rejected_mean"]

    sheets = render_qc_diagnostic_sheets(
        orig_frames=orig,
        cand_frames=rejected,
        qc_report=bad_qc,
        output_dir=tmp_path / "qc_sheets",
        candidate_label="Candidate A",
        zoom_roi=rois["puppet_fg"],
        keyframe_indices=[8],
    )
    assert Path(sheets["consecutive_filmstrip_png"]).exists()
    assert Path(sheets["alignment_and_flicker_png"]).exists()
