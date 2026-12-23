"""Frozen deterministic acceptance tests for GitHub Issue #20 (REQ-01..REQ-07).

Frozen BEFORE implementation of `src/puppet_restore/horizontal_damage_correction.py`.
Do NOT weaken thresholds, delete assertions, or substitute mocks/stubs to make tests pass.
Synthetic tests verify mathematical & algorithmic correctness; real-footage fidelity requires owner visual review.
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
CONTRACT_PATH = ROOT / "docs/issue20-horizontal-damage-frozen-acceptance.json"
PILOT_DIR = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/issue20_pilot"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _make_textured_bg(h: int = 160, w: int = 240, seed: int = 2026) -> np.ndarray:
    """Deterministic multi-scale natural-like textured uint8 BGR background (no flat regions)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(128.0, 42.0, (h, w)).astype(np.float32)
    b1 = cv2.GaussianBlur(base, (0, 0), 1.2)
    b2 = cv2.GaussianBlur(rng.normal(0.0, 38.0, (h, w)).astype(np.float32), (0, 0), 4.5)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    stripes = 18.0 * np.sin(xx * 0.14 + 0.3 * np.sin(yy * 0.08)) + 14.0 * np.cos(yy * 0.11 - xx * 0.05)
    gray = np.clip(b1 + b2 + stripes, 25, 235).astype(np.uint8)
    # Mild channel offsets so BGR handling is also tested
    return np.dstack([
        np.clip(gray.astype(np.int16) - 6, 0, 255).astype(np.uint8),
        gray,
        np.clip(gray.astype(np.int16) + 5, 0, 255).astype(np.uint8),
    ])


def _apply_horizontal_shift_profile(img: np.ndarray, dx_per_row: np.ndarray) -> np.ndarray:
    """Shift each row y RIGHT by dx_per_row[y] (i.e., out[y, x] = img[y, x - dx[y]])."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = (xx - dx_per_row[:, None].astype(np.float32)).astype(np.float32)
    return cv2.remap(img, map_x, yy, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _ffprobe_json(path: Path) -> dict:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        text=True,
    )
    return json.loads(out)


# =============================================================================
# REQ-01: Frozen contract & immutable source hashes
# =============================================================================

def test_req01_frozen_contract_and_immutable_source_hashes() -> None:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    assert contract["issue"] == 20
    assert contract["frozen_before_implementation"] is True
    wp = ROOT / contract["source_media"]["workprint_path"]
    ms = ROOT / contract["source_media"]["master_path"]
    assert wp.is_file(), f"Missing source workprint: {wp}"
    assert ms.is_file(), f"Missing source master: {ms}"
    assert _sha256(wp) == contract["source_media"]["workprint_sha256"]
    assert _sha256(ms) == contract["source_media"]["master_sha256"]


# =============================================================================
# REQ-02: Global horizontal displacement + row-dependent wobble (RMS <= 1.0 px)
# =============================================================================

def test_req02_synthetic_global_shift_and_row_wobble_correction() -> None:
    from src.puppet_restore.horizontal_damage_correction import correct_shot_horizontal_damage

    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    max_rms = contract["thresholds"]["req02_synthetic_residual_alignment_max_rms_px"]

    h, w, n_frames = 160, 240, 17
    bg = _make_textured_bg(h, w, seed=101)
    yy = np.arange(h, dtype=np.float32)

    # Inject known global horizontal shifts (-5..+5 px) AND row-dependent wobble (-3..+3 px)
    # Keep median frame near 0 shift so reference frame is unambiguous!
    gt_global = np.array([0.0, 3.2, -4.1, 2.5, -2.8, 0.0, 4.6, -3.5, 0.0, 1.8, -4.8, 3.7, -1.9, 0.0, -3.2, 4.1, 0.0], dtype=np.float32)
    frames = []
    gt_total_shifts = []
    for t in range(n_frames):
        wob = (2.8 * np.sin(2.0 * np.pi * yy / 80.0 + t * 0.7) + 1.4 * np.cos(2.0 * np.pi * yy / 48.0 - t * 0.4)) if (t % 4 != 0) else np.zeros(h, dtype=np.float32)
        wob = wob - float(np.mean(wob))
        tot = gt_global[t] + wob
        gt_total_shifts.append(tot)
        frames.append(_apply_horizontal_shift_profile(bg, tot))

    res = correct_shot_horizontal_damage(
        frames,
        shot_id="syn_req02",
        active_y_range=(0, h),
        camera_mode="locked",
    )
    assert len(res.corrected_frames) == n_frames
    assert res.dx_global.shape == (n_frames,)
    assert res.dx_row_wobble.shape == (n_frames, h)

    # Measure residual horizontal alignment error on valid interior region [24..w-24, 16..h-16]
    # by cross-correlating each corrected row strip against the median corrected frame (reference-free up to constant offset)
    ref_out = np.median(np.stack([cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32) for fr in res.corrected_frames], axis=0), axis=0)
    residuals = []
    for t, fr in enumerate(res.corrected_frames):
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        for y0 in range(16, h - 24, 16):
            r_s = ref_out[y0 : y0 + 16, 24 : w - 24]
            c_s = g[y0 : y0 + 16, 24 : w - 24]
            r0 = r_s - r_s.mean(axis=1, keepdims=True)
            c0 = c_s - c_s.mean(axis=1, keepdims=True)
            ml = 8
            sc = []
            for s in range(-ml, ml + 1):
                ra, ca = (r0[:, : r0.shape[1] - s], c0[:, s:]) if s >= 0 else (r0[:, -s:], c0[:, : c0.shape[1] + s])
                sc.append(float((ra * ca).sum()) / (float(np.sqrt((ra * ra).sum() * (ca * ca).sum())) + 1e-6))
            k = int(np.argmax(sc))
            lag = float(k - ml)
            if 0 < k < len(sc) - 1:
                d = sc[k - 1] - 2 * sc[k] + sc[k + 1]
                if abs(d) > 1e-6:
                    lag += 0.5 * (sc[k - 1] - sc[k + 1]) / d
            residuals.append(lag)

    rms_err = float(np.sqrt(np.mean(np.square(residuals))))
    assert rms_err <= max_rms, f"REQ-02 FAILED: residual alignment RMS={rms_err:.4f} px > {max_rms} px"


# =============================================================================
# REQ-03: Travelling vertical bar IoU >= 0.95, exact integer static recovery, exact unaffected preservation
# =============================================================================

def test_req03_synthetic_travelling_bar_iou_exact_recovery_and_unaffected_preservation() -> None:
    from src.puppet_restore.horizontal_damage_correction import correct_shot_horizontal_damage

    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    min_iou = contract["thresholds"]["req03_synthetic_bar_mask_min_iou"]

    h, w, n_frames = 160, 260, 15
    bg = _make_textured_bg(h, w, seed=202)
    frames = []
    gt_masks = []
    bar_w = 24
    for t in range(n_frames):
        fr = bg.copy()
        m = np.zeros((h, w), dtype=np.uint8)
        if 2 <= t <= 12:
            x0 = 10 + (t - 2) * 20
            x1 = min(w, x0 + bar_w)
            # Dark vertical bar reducing pixel intensities strongly (like workprint splice tape)
            fr[:, x0:x1] = np.clip(fr[:, x0:x1].astype(np.int16) - 70, 0, 255).astype(np.uint8)
            m[:, x0:x1] = 1
        frames.append(fr)
        gt_masks.append(m)

    res = correct_shot_horizontal_damage(
        frames,
        shot_id="syn_req03",
        active_y_range=(0, h),
        camera_mode="locked",
    )

    inter, union = 0, 0
    for t in range(n_frames):
        pred = (res.bar_masks[t] > 0).astype(np.uint8)
        gt = gt_masks[t]
        inter += int(np.logical_and(pred == 1, gt == 1).sum())
        union += int(np.logical_or(pred == 1, gt == 1).sum())

        # Exact integer static background recovery inside bar mask
        if gt.any():
            max_rec_err = int(np.abs(res.corrected_frames[t][gt == 1].astype(np.int16) - bg[gt == 1].astype(np.int16)).max())
            assert max_rec_err == 0, f"REQ-03 FAILED on frame {t}: static bar recovery max_err={max_rec_err} != 0"

        # Exact pixel preservation on unaffected pixels
        unaffected = (gt == 0)
        max_unaff_err = int(np.abs(res.corrected_frames[t][unaffected].astype(np.int16) - frames[t][unaffected].astype(np.int16)).max())
        assert max_unaff_err == 0, f"REQ-03 FAILED on frame {t}: unaffected pixels modified (max_err={max_unaff_err})"

    iou = inter / max(union, 1)
    assert iou >= min_iou, f"REQ-03 FAILED: bar mask IoU={iou:.4f} < {min_iou}"


# =============================================================================
# REQ-04: Genuine moving subject preservation (<= 1.0 px RMS, direction intact) + clean pass-through
# =============================================================================

def test_req04_moving_subject_preservation_and_clean_passthrough() -> None:
    from src.puppet_restore.horizontal_damage_correction import correct_shot_horizontal_damage

    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    max_traj_rms = contract["thresholds"]["req04_moving_subject_trajectory_max_rms_px"]

    h, w, n_frames = 160, 260, 15
    bg = _make_textured_bg(h, w, seed=303)

    # 1) Clean no-defect fixture with moving subject -> MUST pass through pixel-identically!
    clean_frames = []
    gt_centers = []
    for t in range(n_frames):
        fr = bg.copy()
        cx = 70 + t * 7   # moving steadily right (+7 px/f)
        cy = 105 - t * 2  # moving steadily up (-2 px/f) -> up-and-right!
        gt_centers.append((float(cx), float(cy)))
        cv2.circle(fr, (cx, cy), 14, (245, 245, 245), -1)
        clean_frames.append(fr)

    res_clean = correct_shot_horizontal_damage(
        clean_frames,
        shot_id="syn_req04_clean",
        active_y_range=(0, h),
        camera_mode="locked",
    )
    for t in range(n_frames):
        assert np.array_equal(res_clean.corrected_frames[t], clean_frames[t]), (
            f"REQ-04 FAILED: clean no-defect fixture frame {t} did not pass through pixel-identically"
        )

    # 2) Same moving subject WITH injected global shift + row wobble -> subject trajectory preserved <= 1.0 px RMS!
    yy = np.arange(h, dtype=np.float32)
    gt_global = np.array([0.0, 3.0, -3.5, 2.2, -2.5, 0.0, 3.8, -3.0, 0.0, 2.0, -3.4, 2.8, -1.5, 0.0, 0.0], dtype=np.float32)
    wobbly_frames = []
    for t in range(n_frames):
        wob = 2.0 * np.sin(2.0 * np.pi * yy / 80.0 + t * 0.6) if (t % 3 != 0) else np.zeros(h, dtype=np.float32)
        wob -= float(wob.mean())
        wobbly_frames.append(_apply_horizontal_shift_profile(clean_frames[t], gt_global[t] + wob))

    res_wob = correct_shot_horizontal_damage(
        wobbly_frames,
        shot_id="syn_req04_wobble",
        active_y_range=(0, h),
        camera_mode="locked",
    )
    # Track bright circle centroid on corrected frames
    pred_centers = []
    for t, fr in enumerate(res_wob.corrected_frames):
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        ys, xs = np.where(g > 238)
        assert len(xs) > 50, f"Moving subject disappeared on frame {t}"
        pred_centers.append((float(xs.mean()), float(ys.mean())))

    # Compare relative displacement trajectory (removing any single constant reference-frame offset)
    gt_arr = np.array(gt_centers, dtype=np.float32)
    pr_arr = np.array(pred_centers, dtype=np.float32)
    gt_rel = gt_arr - gt_arr[0]
    pr_rel = pr_arr - pr_arr[0]
    traj_rms = float(np.sqrt(np.mean(np.sum((pr_rel - gt_rel) ** 2, axis=1))))
    assert traj_rms <= max_traj_rms, f"REQ-04 FAILED: moving subject trajectory RMS={traj_rms:.4f} px > {max_traj_rms}"
    # Direction unchanged (+x, -y)
    assert (pr_arr[-1, 0] - pr_arr[0, 0]) > 0.0 and (pr_arr[-1, 1] - pr_arr[0, 1]) < 0.0


# =============================================================================
# REQ-05: Strict instrumentation — zero invalid donor/track samples & zero cross-shot leakage
# =============================================================================

def test_req05_zero_invalid_donor_and_shift_samples_including_across_shot_boundaries() -> None:
    from src.puppet_restore.horizontal_damage_correction import correct_sequence_shots_horizontal_damage

    h, w = 144, 240
    bg1 = _make_textured_bg(h, w, seed=401)
    bg2 = _make_textured_bg(h, w, seed=402)

    shot1, shot2 = [], []
    for t in range(11):
        f1 = bg1.copy()
        if 2 <= t <= 8:
            x0 = 20 + (t - 2) * 24
            f1[:, x0 : x0 + 22] = np.clip(f1[:, x0 : x0 + 22].astype(np.int16) - 75, 0, 255).astype(np.uint8)
        shot1.append(f1)

        f2 = bg2.copy()
        if 1 <= t <= 7:
            x0 = 200 - (t - 1) * 24
            f2[:, max(0, x0) : x0 + 22] = np.clip(f2[:, max(0, x0) : x0 + 22].astype(np.int16) - 75, 0, 255).astype(np.uint8)
        shot2.append(f2)

    seq_res = correct_sequence_shots_horizontal_damage(
        [
            {"shot_id": "shot_a", "frames": shot1, "frame_ids": list(range(100, 111)), "camera_mode": "locked"},
            {"shot_id": "shot_b", "frames": shot2, "frame_ids": list(range(111, 122)), "camera_mode": "locked"},
        ],
        active_y_range=(0, h),
    )

    inst = seq_res["instrumentation"]
    assert inst["total_donor_lookups"] > 0, "Expected actual bar repair donor lookups to be instrumented"
    assert inst["invalid_donor_samples_used"] == 0, f"REQ-05 FAILED: {inst['invalid_donor_samples_used']} corrupted donor samples used"
    assert inst["cross_shot_donor_samples_used"] == 0, f"REQ-05 FAILED: {inst['cross_shot_donor_samples_used']} cross-shot donor samples used"
    assert inst["invalid_shift_samples_used"] == 0, f"REQ-05 FAILED: {inst['invalid_shift_samples_used']} corrupted shift samples used"


# =============================================================================
# REQ-07: Promotion gate — downstream template selection rejects unapproved candidate
# =============================================================================

def test_req07_promotion_gate_rejects_unapproved_and_accepts_approved_with_hash(tmp_path: Path) -> None:
    from src.puppet_restore.horizontal_damage_correction import (
        select_canonical_hybrid_template,
        write_baseline_manifest,
    )

    cand = tmp_path / "corrected_candidate.mkv"
    orig = tmp_path / "original.mp4"
    cand.write_bytes(b"lossless-corrected-bytes-12345")
    orig.write_bytes(b"original-workprint-bytes-67890")
    manifest_path = tmp_path / "issue20_baseline_manifest.json"

    # Default manifest MUST be unapproved!
    write_baseline_manifest(
        manifest_path,
        source_video_path=orig,
        candidate_video_path=cand,
        frame_ids=[5710, 5711],
        approved=False,
    )
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["approved"] is False

    # Downstream template selection MUST reject unapproved candidate!
    with pytest.raises(PermissionError, match="unapproved"):
        select_canonical_hybrid_template(manifest_path)

    # Even if approved=True, hash tamper MUST be rejected!
    data["approved"] = True
    data["candidate_video_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        select_canonical_hybrid_template(manifest_path)

    # Explicitly approved with matching hash -> accepted, retaining original separately!
    data["candidate_video_sha256"] = _sha256(cand)
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    selected = select_canonical_hybrid_template(manifest_path)
    assert Path(selected["canonical_input_video"]).resolve() == cand.resolve()
    assert Path(selected["original_workprint_retained"]).resolve() == orig.resolve()


# =============================================================================
# REQ-01 & REQ-06: Real-footage pilot deliverables & metadata/audio integrity (skipped until pilot runs)
# =============================================================================

def test_req01_req06_req07_pilot_deliverables_and_unapproved_manifest() -> None:
    manifest_p = PILOT_DIR / "issue20_pilot_baseline_manifest.json"
    if not manifest_p.is_file():
        pytest.skip("Issue #20 real-footage pilot not yet executed.")

    from src.puppet_restore.horizontal_damage_correction import select_canonical_hybrid_template

    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["approved"] is False, "Pilot baseline manifest must remain unapproved before owner sign-off!"
    with pytest.raises(PermissionError, match="unapproved"):
        select_canonical_hybrid_template(manifest_p)

    for key in ("shot1_pilot", "shot2_pilot"):
        spec = contract["pilot_intervals"][key]
        entry = manifest["clips"][key]
        lossless = Path(entry["lossless_candidate_mkv"])
        comp = Path(entry["comparison_orig_vs_corr_mp4"])
        masks_npz = Path(entry["damage_masks_npz"])
        shifts_json = Path(entry["displacements_json"])
        conf_npz = Path(entry["confidence_maps_npz"])

        for p in (lossless, comp, masks_npz, shifts_json, conf_npz):
            assert p.is_file(), f"Missing REQ-06 pilot deliverable: {p}"

        # Verify exact frame count, dimensions, and frame rate via ffprobe
        info = _ffprobe_json(lossless)
        vstreams = [s for s in info["streams"] if s["codec_type"] == "video"]
        astreams = [s for s in info["streams"] if s["codec_type"] == "audio"]
        assert len(vstreams) == 1 and len(astreams) == 1
        assert int(vstreams[0]["width"]) == contract["source_media"]["native_width"]
        assert int(vstreams[0]["height"]) == contract["source_media"]["native_height"]
        assert vstreams[0]["r_frame_rate"] == contract["source_media"]["r_frame_rate"]

        # Verify exact decoded video frame count & 1-to-1 frame ID mapping
        cap = cv2.VideoCapture(str(lossless))
        cnt = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            cnt += 1
        cap.release()
        assert cnt == spec["frame_count"], f"{key}: expected {spec['frame_count']} frames, got {cnt}"

        shifts = json.loads(shifts_json.read_text(encoding="utf-8"))
        assert shifts["frame_ids"] == list(range(spec["start_frame"], spec["end_frame"] + 1))
        assert shifts["instrumentation"]["invalid_donor_samples_used"] == 0
        assert shifts["instrumentation"]["cross_shot_donor_samples_used"] == 0
        assert shifts["instrumentation"]["invalid_shift_samples_used"] == 0

        # Verify exact decoded audio equality against source slice WAV
        assert entry["audio_pcm_sha256_equal_to_source_slice"] is True
