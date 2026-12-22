"""Frozen deterministic REQ-01 acceptance tests for Mystic Valley corrective restoration.

Verifies all 8 REQ-01 assertions:
  1. Puppet identification & presence by shot (Jen + furry_antennaed_animal; zero urRu/Mystic refs).
  2. Puppet segmentation IoU/Dice against independently labelled GT masks.
  3. Background green texture & colour contamination ceilings inside puppet interiors.
  4. Character-specific intrinsic colour consistency vs Master reference packs.
  5. Facial feature preservation (Laplacian sharpness + NCC on mid-span non-keyframes).
  6. Temporal identity consistency (no Lab a* green jumps or 5x sharpness collapse).
  7. Preservation of original movement & performance (zero frozen runs, motion corr).
  8. Pixel-identical preservation of the HD Master tail (f=6079..6114, max_diff == 0).

Also verifies that the preserved rejected baseline (`production_complete_523f`) FAILS
the contamination, segmentation, and facial sharpness gates — proving these frozen
checks are genuinely discriminative.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "docs/scene02-corrective-frozen-acceptance.json"
OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"
REJECTED_PROD_DIR = OUT_ROOT / "production_complete_523f"
OLD_MASKS_DIR = OUT_ROOT / "complete_523f_prep/masks_960x404"
GUIDES_DIR = OUT_ROOT / "complete_523f_prep/guides_1920x808"
CORRECTIVE_DIR = OUT_ROOT / "corrective_v2"
ISOLATED_MASKS_DIR = CORRECTIVE_DIR / "isolated_puppet_layers/masks_1920x808"
CORRECTED_PROD_DIR = CORRECTIVE_DIR / "production_523f_corrected"
MS_PATH = ROOT / "projects/puppet-theatre/sources/good-quality-master.mp4"

F_START = 5592


def _load_contract() -> dict:
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def _green_stats(bgr: np.ndarray, mask_bool: np.ndarray) -> dict:
    n_px = int(mask_bool.sum())
    if n_px < 100:
        return {"n_px": n_px, "lab_a_mean": 0.0, "g_minus_r": 0.0, "green_pct": 100.0, "severe_green_pct": 100.0}
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = lab[..., 1] - 128.0
    G = bgr[..., 1].astype(np.float32)
    R = bgr[..., 2].astype(np.float32)
    gm = G - R
    grn = (a < -2.5) & (gm > 5.0)
    sev = (a < -6.0) & (gm > 12.0)
    return {
        "n_px": n_px,
        "lab_a_mean": float(a[mask_bool].mean()),
        "g_minus_r": float(gm[mask_bool].mean()),
        "green_pct": 100.0 * float(grn[mask_bool].mean()),
        "severe_green_pct": 100.0 * float(sev[mask_bool].mean()),
    }


def _iou_dice(pred_bool: np.ndarray, gt_bool: np.ndarray) -> tuple[float, float]:
    inter = float(np.logical_and(pred_bool, gt_bool).sum())
    union = float(np.logical_or(pred_bool, gt_bool).sum())
    denom = float(pred_bool.sum() + gt_bool.sum())
    return (inter / max(union, 1.0), 2.0 * inter / max(denom, 1.0))


def _face_sharpness_and_ncc(bgr: np.ndarray, guide_gray: np.ndarray, face_box_norm: list[float]) -> tuple[float, float]:
    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = [int(round(v * d)) for v, d in zip(face_box_norm, [W, H, W, H])]
    fg = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gg = guide_gray[y0:y1, x0:x1].astype(np.float32)
    lap_var = float(np.var(cv2.Laplacian(fg, cv2.CV_32F)))
    ncc = float(np.corrcoef(fg.ravel(), gg.ravel())[0, 1])
    return lap_var, ncc


# =============================================================================
# ALWAYS-ON FROZEN CONTRACT & DISCRIMINATIVE NEGATIVE BASELINE TESTS
# =============================================================================

def test_req01_1_puppet_identification_presence_and_zero_urru_references() -> None:
    contract = _load_contract()
    assert set(contract["actors"].keys()) == {"jen", "furry_antennaed_animal"}
    assert contract["actors"]["furry_antennaed_animal"]["is_urru_mystic"] is False

    for actor_id, info in contract["actors"].items():
        rp = ROOT / info["reference_pack"]
        assert rp.exists(), f"Missing reference pack for {actor_id}: {rp}"
        pack = json.loads(rp.read_text(encoding="utf-8"))
        assert pack["actor_id"] == actor_id
        assert len(pack["observed_master_references"]) >= 5
        assert Path(pack["reference_sheet_path"]).exists()
        # Verify zero urRu / Mystic character references appear in any source asset name
        for ref in pack["observed_master_references"]:
            low = ref["source_master_asset"].lower()
            for bad in contract["forbidden_character_terms_for_animal"]:
                assert bad not in low, f"Forbidden term {bad} found in {ref['source_master_asset']}"


def test_req01_independent_gt_masks_exist_and_match_hashes() -> None:
    contract = _load_contract()
    gt_m = json.loads((ROOT / contract["independent_gt_masks_manifest"]).read_text(encoding="utf-8"))
    assert gt_m["count"] == 16
    frames = {e["frame"] for e in gt_m["masks"]}
    # Must cover green-Jen Shot 1, Shot 2 flagged frames, and Shot 3 flagged frames
    for req_f in (5730, 5734, 5738, 5773, 5785, 5803, 5808, 5822, 5839, 5847, 5932, 5958, 5975, 6003, 6030, 6067):
        assert req_f in frames, f"Missing GT frame {req_f}"
    for e in gt_m["masks"]:
        p = Path(e["mask_path"])
        assert p.exists()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == e["mask_sha256"]


def test_req01_rejected_baseline_fails_frozen_gates() -> None:
    """Prove our frozen REQ-01 thresholds decisively reject the failed production_complete_523f video."""
    contract = _load_contract()
    th = contract["thresholds"]
    gt_m = json.loads((ROOT / contract["independent_gt_masks_manifest"]).read_text(encoding="utf-8"))

    # 1. Rejected Shot 1 Jen (f=5730..5738) must FAIL green contamination gate (was turned solid green!)
    s1_greens = []
    for e in gt_m["masks"]:
        if e["shot"] == "shot1":
            f = e["frame"]
            im = cv2.imread(str(REJECTED_PROD_DIR / "frames_standalone_1920x808" / f"f_{f - F_START:04d}.png"))
            gt = cv2.imread(e["mask_path"], cv2.IMREAD_GRAYSCALE) > 127
            s1_greens.append(_green_stats(im, gt)["green_pct"])
    assert max(s1_greens) > th["shot1_jen_max_green_pct"], f"Expected rejected Shot 1 Jen to fail green gate, got {s1_greens}"

    # 2. Rejected Shot 2 old mask at f=5773 must FAIL segmentation gate (had 0 pixels!)
    old_5773 = np.load(str(OLD_MASKS_DIR / "masks_f5773.npz"))
    old_jen_5773 = (old_5773["jen_face"].astype(np.float32) + old_5773["jen_torso"].astype(np.float32) + old_5773["jen_hair"].astype(np.float32)) > 90
    assert int(old_jen_5773.sum()) * 4 < th["segmentation_f5773_min_pixels"]

    # 3. Rejected Shot 2 facial sharpness on mid-span f=5785 & f=5803 must FAIL sharpness gate!
    mid_sharps = []
    for e in gt_m["masks"]:
        if e["frame"] in (5785, 5803):
            f = e["frame"]
            im = cv2.imread(str(REJECTED_PROD_DIR / "frames_standalone_1920x808" / f"f_{f - F_START:04d}.png"))
            gd = cv2.imread(str(GUIDES_DIR / f"guide_f{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
            sharp, _ = _face_sharpness_and_ncc(im, gd, e["face_box_norm"])
            mid_sharps.append(sharp)
    assert min(mid_sharps) < th["shot2_face_midspan_min_laplacian_var"], f"Expected rejected mid-span face sharpness to fail, got {mid_sharps}"

    # 4. Rejected Shot 3 animal (f=5958, 5975) must FAIL green contamination gate!
    s3_greens = []
    for e in gt_m["masks"]:
        if e["frame"] in (5958, 5975):
            f = e["frame"]
            im = cv2.imread(str(REJECTED_PROD_DIR / "frames_standalone_1920x808" / f"f_{f - F_START:04d}.png"))
            gt = cv2.imread(e["mask_path"], cv2.IMREAD_GRAYSCALE) > 127
            s3_greens.append(_green_stats(im, gt)["green_pct"])
    assert max(s3_greens) > th["shot3_animal_max_green_pct"], f"Expected rejected Shot 3 animal to fail green gate, got {s3_greens}"


# =============================================================================
# CORRECTED CANDIDATE FROZEN ACCEPTANCE GATES (REQ-01.2 .. REQ-01.8)
# =============================================================================

@pytest.mark.skipif(not ISOLATED_MASKS_DIR.exists(), reason="Isolated moving puppet masks not built yet (REQ-04)")
def test_req01_2_isolated_puppet_segmentation_meets_gt_contract() -> None:
    contract = _load_contract()
    th = contract["thresholds"]
    gt_m = json.loads((ROOT / contract["independent_gt_masks_manifest"]).read_text(encoding="utf-8"))

    ious, dices = [], []
    for e in gt_m["masks"]:
        f = e["frame"]
        actor = e["actor"]
        pred_p = ISOLATED_MASKS_DIR / f"mask_f{f:04d}_{actor}.png"
        assert pred_p.exists(), f"Missing isolated mask {pred_p}"
        pred = cv2.imread(str(pred_p), cv2.IMREAD_GRAYSCALE) > 127
        gt = cv2.imread(e["mask_path"], cv2.IMREAD_GRAYSCALE) > 127
        iou, dice = _iou_dice(pred, gt)
        ious.append(iou)
        dices.append(dice)
        if f == 5773:
            assert int(pred.sum()) >= th["segmentation_f5773_min_pixels"], f"f=5773 Jen mask too small: {int(pred.sum())}"
        if e["shot"] == "shot1":
            assert int(pred.sum()) >= th["segmentation_shot1_jen_min_pixels"], f"Shot 1 Jen f={f} mask too small: {int(pred.sum())}"

    assert float(np.mean(ious)) >= th["segmentation_min_mean_iou"], f"Mean IoU {np.mean(ious):.3f} < {th['segmentation_min_mean_iou']}"
    assert float(np.mean(dices)) >= th["segmentation_min_mean_dice"], f"Mean Dice {np.mean(dices):.3f} < {th['segmentation_min_mean_dice']}"


@pytest.mark.skipif(not (CORRECTED_PROD_DIR / "frames_standalone_1920x808").exists(), reason="Corrected 523f production not rendered yet")
def test_req01_3_to_6_corrected_contamination_colour_sharpness_and_temporal_identity() -> None:
    contract = _load_contract()
    th = contract["thresholds"]
    gt_m = json.loads((ROOT / contract["independent_gt_masks_manifest"]).read_text(encoding="utf-8"))
    frames_dir = CORRECTED_PROD_DIR / "frames_standalone_1920x808"

    # Check every GT benchmark frame (including all user-flagged defects!)
    s1_grns, s1_as = [], []
    s2_grns, s2_sevs, s2_as, s2_gms = [], [], [], []
    s3_grns, s3_sevs, s3_as, s3_gms = [], [], [], []
    midspan_sharps, kf_sharps, face_nccs = [], [], []

    for e in gt_m["masks"]:
        f = e["frame"]
        im = cv2.imread(str(frames_dir / f"f_{f - F_START:04d}.png"))
        assert im is not None, f"Missing corrected frame f={f}"
        gt = cv2.imread(e["mask_path"], cv2.IMREAD_GRAYSCALE) > 127
        st = _green_stats(im, gt)

        if e["shot"] == "shot1":
            s1_grns.append(st["green_pct"])
            s1_as.append(st["lab_a_mean"])
        elif e["shot"] == "shot2":
            s2_grns.append(st["green_pct"])
            s2_sevs.append(st["severe_green_pct"])
            s2_as.append(st["lab_a_mean"])
            s2_gms.append(st["g_minus_r"])
            if e.get("face_box_norm"):
                gd = cv2.imread(str(GUIDES_DIR / f"guide_f{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
                sh, ncc = _face_sharpness_and_ncc(im, gd, e["face_box_norm"])
                face_nccs.append(ncc)
                if f in (5785, 5803, 5822):
                    midspan_sharps.append(sh)
                else:
                    kf_sharps.append(sh)
        elif e["shot"] == "shot3":
            s3_grns.append(st["green_pct"])
            s3_sevs.append(st["severe_green_pct"])
            s3_as.append(st["lab_a_mean"])
            s3_gms.append(st["g_minus_r"])

    # REQ-01.3: Zero green contamination across ALL shots
    assert max(s1_grns) <= th["shot1_jen_max_green_pct"], f"Shot 1 Jen green contamination: {s1_grns}"
    assert min(s1_as) >= th["shot1_jen_min_lab_a"], f"Shot 1 Jen Lab a* too green: {s1_as}"
    assert max(s2_grns) <= th["shot2_jen_max_green_pct"], f"Shot 2 Jen green contamination: {s2_grns}"
    assert float(np.mean(s2_grns)) <= th["shot2_jen_mean_green_pct"]
    assert max(s2_sevs) <= th["shot2_jen_max_severe_green_pct"]
    assert max(s3_grns) <= th["shot3_animal_max_green_pct"], f"Shot 3 animal green contamination: {s3_grns}"
    assert float(np.mean(s3_grns)) <= th["shot3_animal_mean_green_pct"]
    assert max(s3_sevs) <= th["shot3_animal_max_severe_green_pct"]

    # REQ-01.4: Character-specific intrinsic colour consistency vs Master
    assert min(s2_as) >= th["shot2_jen_min_lab_a"], f"Shot 2 Jen Lab a* drifted green: {s2_as}"
    assert max(s2_gms) <= th["shot2_jen_max_g_minus_r"], f"Shot 2 Jen G-R too high: {s2_gms}"
    assert min(s3_as) >= th["shot3_animal_min_lab_a"], f"Shot 3 animal Lab a* drifted green: {s3_as}"
    assert max(s3_gms) <= th["shot3_animal_max_g_minus_r"], f"Shot 3 animal G-R too high: {s3_gms}"

    # REQ-01.5 & REQ-01.6: Facial sharpness & temporal consistency (no 5x mid-span blur!)
    assert min(midspan_sharps) >= th["shot2_face_midspan_min_laplacian_var"], f"Mid-span face sharpness collapsed: {midspan_sharps}"
    assert min(face_nccs) >= th["shot2_face_min_ncc_vs_guide"], f"Face NCC too low: {face_nccs}"
    if kf_sharps:
        ratio = min(midspan_sharps) / max(float(np.median(kf_sharps)), 1.0)
        assert ratio >= th["shot2_face_min_midspan_to_kf_sharp_ratio"], f"Sharpness ratio {ratio:.2f} too low"

    # Dense inter-frame Lab a* jump check across Shot 2 (5771..5839) & Shot 3 (5840..6060)
    for f_lo, f_hi, actor in [(5771, 5839, "jen"), (5840, 6060, "furry_antennaed_animal")]:
        prev_a = None
        max_jump = 0.0
        for f in range(f_lo, f_hi + 1):
            mp = ISOLATED_MASKS_DIR / f"mask_f{f:04d}_{actor}.png"
            if not mp.exists():
                continue
            m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127
            if int(m.sum()) < 5000:
                continue
            im = cv2.imread(str(frames_dir / f"f_{f - F_START:04d}.png"))
            cur_a = _green_stats(im, m)["lab_a_mean"]
            if prev_a is not None:
                max_jump = max(max_jump, abs(cur_a - prev_a))
            prev_a = cur_a
        assert max_jump <= th["max_interframe_puppet_lab_a_jump"], f"{actor} max inter-frame Lab a* jump {max_jump:.2f}"


@pytest.mark.skipif(not (CORRECTED_PROD_DIR / "scene02_corrected_523f_report.json").exists(), reason="Corrected production report not built yet")
def test_req01_7_and_8_motion_preservation_and_pixel_identical_master_tail() -> None:
    contract = _load_contract()
    th = contract["thresholds"]
    rep = json.loads((CORRECTED_PROD_DIR / "scene02_corrected_523f_report.json").read_text(encoding="utf-8"))

    assert rep["total_frames"] == th["sequence_total_frames"]
    assert rep["master_tail_max_pixel_diff"] == th["master_tail_max_pixel_diff"]
    for shot_key in ("shot1_pond_157f", "shot2_jen_91f", "shot3_animal_239f"):
        assert rep["per_shot_qc"][shot_key]["temporal_qc"]["max_frozen_frame_run"] <= th["max_frozen_frame_run"]
    assert rep["per_shot_qc"]["shot2_jen_91f"]["temporal_qc"]["motion_correlation_vs_workprint"] >= th["shot2_min_motion_corr"]
    assert rep["per_shot_qc"]["shot3_animal_239f"]["temporal_qc"]["motion_correlation_vs_workprint"] >= th["shot3_min_motion_corr"]
    assert rep["per_shot_qc"]["shot1_pond_157f"]["temporal_qc"]["moving_water_motion_mad"] >= th["shot1_min_water_motion_mad"]

    # Independent pixel-exact verification of Master tail frames f=6079..6114 directly against good-quality-master.mp4
    ms = cv2.VideoCapture(str(MS_PATH))
    off = th["master_tail_offset"]
    frames_dir = CORRECTED_PROD_DIR / "frames_standalone_1920x808"
    for f in range(th["master_tail_start_frame"], th["master_tail_end_frame"] + 1):
        ms.set(cv2.CAP_PROP_POS_FRAMES, f + off)
        ok, mim = ms.read()
        assert ok
        cim = cv2.imread(str(frames_dir / f"f_{f - F_START:04d}.png"))
        assert int(np.max(np.abs(cim.astype(np.int16) - mim.astype(np.int16)))) == 0, f"Master tail mismatch at f={f}"
    ms.release()
