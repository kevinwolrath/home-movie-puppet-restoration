"""Frozen deterministic acceptance tests for Issue #19 — 5-Second Jen Animation Proof of Concept.

Frozen BEFORE implementation. Do not weaken thresholds or stub outputs.
Maps REQ-01 through REQ-06 directly to executable assertions over the actual 120-frame 24 fps
1920x808 video, independent RGBA layers, and preserved experimental still baselines.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "docs/issue19-jen-5s-animation-poc-frozen-acceptance.json"
ANIM_DIR = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_jen_5s_anim_poc"
STANDALONE_MP4 = ANIM_DIR / "issue19_jen_5s_anim_reconstructed_1920x808.mp4"
COMPARISON_MP4 = ANIM_DIR / "issue19_jen_5s_anim_comparison_orig_vs_rec.mp4"
REPORT_JSON = ANIM_DIR / "jen_5s_poc_report.json"


def _load() -> dict:
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_req01_preserved_still_baselines_and_frozen_contract() -> None:
    """Both approved still baselines must remain preserved untouched with verified SHA-256 hashes."""
    c = _load()
    assert c["frozen_before_implementation"] is True
    iv = c["interval"]
    assert iv["frame_count"] == 120 and iv["fps"] == 24 and iv["duration_seconds"] == 5.0
    assert iv["width"] == 1920 and iv["height"] == 808
    for key, rec in c["preserved_still_baselines"].items():
        p = ROOT / rec["path"]
        assert p.exists(), f"Missing preserved still baseline {key}: {p}"
        assert _sha256(p) == rec["sha256"], f"Baseline hash altered for {key}!"


@pytest.mark.skipif(not STANDALONE_MP4.exists(), reason="5s Jen animation POC not yet generated")
def test_req01_video_format_exact_5s_24fps_1920x808_and_audio() -> None:
    c = _load()
    tol = c["thresholds"]["req01_duration_tolerance_sec"]
    for mp4, exp_w, exp_h in [(STANDALONE_MP4, 1920, 808), (COMPARISON_MP4, 1920, None)]:
        assert mp4.exists(), f"Missing deliverable MP4: {mp4}"
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe", "-v", "error", "-count_frames",
                    "-show_entries", "stream=codec_type,width,height,r_frame_rate,nb_read_frames,duration",
                    "-show_entries", "format=duration",
                    "-of", "json", str(mp4),
                ],
                text=True,
            )
        )
        vstreams = [s for s in probe["streams"] if s["codec_type"] == "video"]
        astreams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
        assert len(vstreams) == 1 and len(astreams) == 1, f"Expected 1 video + 1 audio stream in {mp4}"
        vs = vstreams[0]
        assert int(vs["width"]) == exp_w
        if exp_h is not None:
            assert int(vs["height"]) == exp_h
        assert vs["r_frame_rate"] == "24/1", f"Expected exact 24/1 fps, got {vs['r_frame_rate']}"
        assert int(vs["nb_read_frames"]) == 120, f"Expected 120 frames, got {vs['nb_read_frames']}"
        dur = float(probe["format"]["duration"])
        assert abs(dur - 5.0) <= tol, f"Duration {dur}s outside 5.0 +/- {tol}s"


@pytest.mark.skipif(not REPORT_JSON.exists(), reason="5s Jen animation POC report not yet generated")
def test_req02_req03_req04_req05_req06_animation_quality_and_layer_integrity() -> None:
    c = _load()
    th = c["thresholds"]
    rep = json.loads(REPORT_JSON.read_text(encoding="utf-8"))

    # REQ-02: Anchor facial identity & consistent warm-neutral skin (no green contamination)
    r2 = rep["req02_identity_and_color"]
    assert r2["anchor_f5803_face_ncc"] >= th["req02_anchor_face_min_ncc"]
    assert r2["anchor_f5803_skin_lab_delta"] <= th["req02_anchor_skin_max_lab_delta"]
    assert r2["active_jen_mean_lab_a"] >= th["req02_skin_min_lab_a"]
    assert r2["active_jen_mean_green_minus_red"] <= th["req02_skin_max_green_minus_red"]
    assert r2["active_jen_temporal_std_lab_a"] <= th["req02_skin_max_temporal_std_a"]
    assert r2["active_jen_temporal_std_lab_b"] <= th["req02_skin_max_temporal_std_b"]

    # REQ-03: Workprint performance, timing, editorial cut, and Shot 1 artifact removal
    r3 = rep["req03_performance_and_timing"]
    assert r3["editorial_cut_mad_idx28_to_29"] >= th["req03_editorial_cut_min_mad"]
    assert r3["shot2_jen_vertical_centroid_corr"] >= th["req03_jen_vertical_centroid_min_corr"]
    assert r3["shot2_motion_corr_vs_workprint"] >= th["req03_shot2_min_motion_corr"]
    assert r3["shot2_max_frozen_frame_run"] <= th["req03_max_frozen_frame_run"]
    assert r3["shot1_artifact_upper_residual"] <= th["req03_shot1_artifact_max_upper_residual"]
    assert r3["shot1_wake_motion_mad"] >= th["req03_shot1_min_wake_motion_mad"]
    assert r3["shot1_swaying_plant_motion_mad"] >= th["req03_shot1_min_plant_motion_mad"]

    # REQ-04: Independent reconstructed RGBA layers exist and maintain real alpha separation
    r4 = rep["req04_independent_layers"]
    for rel_path in r4["required_layer_paths"]:
        assert (ROOT / rel_path).exists(), f"Missing independent layer artifact: {rel_path}"
    assert r4["shot2_l2_jen_frame_count"] == 91
    assert r4["shot2_l1_water_frame_count"] == 91
    assert r4["shot2_l2_active_min_transparent_fraction"] >= th["req04_l2_min_transparent_fraction"]
    assert r4["shot2_l2_pre_emergence_max_alpha"] == 0

    # REQ-05: Natural water movement, authentic color (no neon cyan), and Jen water reflection
    r5 = rep["req05_water_and_reflections"]
    assert r5["water_roi_mean_temporal_mad"] >= th["req05_water_roi_min_temporal_mad"]
    assert r5["water_roi_mean_blue_minus_green"] <= th["req05_water_max_blue_minus_green"]
    assert r5["reflection_presence_verified"] is True

    # REQ-06: No flickering, no green bleed, no VHS sharpness regression, representative full-res frames exist
    r6 = rep["req06_visual_integrity"]
    assert r6["shot1_luma_flicker_rms"] <= th["req06_max_shot_luma_flicker_rms"]
    assert r6["shot2_luma_flicker_rms"] <= th["req06_max_shot_luma_flicker_rms"]
    assert r6["face_sharpness_ratio_vs_workprint"] >= th["req06_min_face_sharpness_ratio_vs_workprint"]
    assert r6["max_green_dominant_pixel_ratio_in_jen"] <= th["req06_max_green_dominant_pixel_ratio_in_jen"]

    rep_dir = ANIM_DIR / "representative_frames_1920x808"
    for f in c["required_representative_frames"]:
        fp = rep_dir / f"f_{f:04d}_1920x808.png"
        assert fp.exists(), f"Missing representative full-res frame: {fp}"
        im = cv2.imread(str(fp))
        assert im is not None and im.shape == (808, 1920, 3)
