"""Build Complete Defect-Corrected Workprint Guides (all 373 B&W frames, Shots 1-3),
Separate Semantic Motion Masks (water, foliage, Jen, creature fur, antennae), and
Per-Mask Motion-Adaptive Keyframe Schedules for Scene 02 (Mystic Valley, 00:03:58-00:04:13.5).

Uses the benchmark-winning temporal film restoration stack ($0.00 local CUDA):
  1. Shot-specific physical transfer cleanup (Shot 2 f=5817..5839 splice bar via clean flanking RAFT;
     automated 3-frame RAFT outlier infill for 1-frame scratches/hairs/glitches across all 3 shots).
  2. Background-ROI sub-pixel ECC high-pass gate-weave stabilization (preserves camera motion & puppet articulation).
  3. Background-gated rolling-median deflicker (preserves genuine lighting shifts & f=6060..6078 dissolve).
  4. Per-shot calibrated 2D FFT anisotropic vertical-needle suppression + gentle horizontal Wiener
     deconvolution + motion-gated temporal denoising (preserving water ripples & rapid puppet motion).
  5. Temporally tracked separate motion masks (RAFT propagation + edge-snapping Guided Filter +
     thin-curve morphological top-hat isolation for Shot 3's curved antennae).
  6. Motion-adaptive keyframe schedules weighted by per-mask optical flow energy.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_temporal_film_restoration import (
    deflicker_bg_gated,
    measure_flicker,
    measure_gate_weave,
    remove_1frame_dirt_and_scratches_raft,
    stabilize_gate_weave_ecc,
)
from puppet_restore.source_defect_qc import measure_source_defect_metrics
from run_scene02_zero_ai_master_restore import (
    F_DISSOLVE_END,
    F_DISSOLVE_START,
    F_SHOT1_END,
    F_SHOT2_END,
    F_SHOT2_START,
    F_SHOT3_START,
    F_START,
    OUT_H,
    OUT_ROOT,
    OUT_W,
    WP_PATH,
    WORK_H,
    WORK_W,
    RaftEngine,
    clean_shot2_splice_bar,
    compute_shot_flows_and_denoise,
    guided_filter_gray,
    propagate_masks_temporally,
    soft_ellipse,
)


GUIDES_DIR = OUT_ROOT / "defect_corrected_guides_373f"
MASKS_DIR = OUT_ROOT / "separate_motion_masks_373f"


def apply_calibrated_anisotropic_fft_correction(
    gray_960: np.ndarray,
    *,
    att_strength: float,
    vert_cutoff: float,
    wiener_boost: float,
    vert_blur_sigma: float,
) -> np.ndarray:
    """Per-shot calibrated 2D FFT vertical-needle attenuation + mild horizontal Wiener deconvolution.
    Preserves macro structure and sharp vertical/puppet features while dissolving horizontal VHS stripes."""
    g = gray_960.astype(np.float32)
    g0 = g - g.mean()
    F = np.fft.fftshift(np.fft.fft2(g0))
    H, W = g0.shape
    fy = np.linspace(-0.5, 0.5, H, dtype=np.float32)[:, None]
    fx = np.linspace(-0.5, 0.5, W, dtype=np.float32)[None, :]
    r_y, r_x = np.abs(fy), np.abs(fx)

    stripe_wedge = np.clip((r_y / (r_x + 0.015) - 1.0) / 1.4, 0.0, 1.0)
    vert_rolloff = np.exp(-((np.maximum(0.0, r_y - vert_cutoff) / 0.045) ** 2))
    att_vert = 1.0 - stripe_wedge * (1.0 - vert_rolloff) * att_strength

    psf_h = np.exp(-2.0 * (np.pi * r_x * 2.4) ** 2)
    wiener_h = psf_h / (psf_h ** 2 + 0.30)
    h_gate = np.exp(-((r_x / 0.095) ** 4)) * np.exp(-((r_y / 0.110) ** 4))
    boost_h = 1.0 + (wiener_h - 1.0) * h_gate * wiener_boost

    spatial = np.real(np.fft.ifft2(np.fft.ifftshift(F * att_vert * boost_h))) + g.mean()
    sp_u8 = np.clip(spatial, 0, 255).astype(np.uint8)

    if vert_blur_sigma > 0.3:
        iso = cv2.GaussianBlur(sp_u8.astype(np.float32), (0, 0), sigmaX=0.45, sigmaY=vert_blur_sigma)
        # Protect crisp horizontal/vertical real puppet edges (eyes, mouth, stalk, antennae)
        gx_abs = np.abs(cv2.Sobel(sp_u8.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
        edge_prot = np.clip((gx_abs - 15.0) / 30.0, 0.0, 0.80)
        out = iso * (1.0 - edge_prot) + sp_u8.astype(np.float32) * edge_prot
        return np.clip(out, 0, 255).astype(np.uint8)
    return sp_u8


def extract_antennae_mask_shot3(clean_gray: np.ndarray, head_crest_env: np.ndarray) -> np.ndarray:
    """Isolate the two delicate curved leaf-tipped antennae above the creature's head using
    morphological top-hat/black-hat thin-curve response inside the tracked head-crest envelope."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    th = cv2.morphologyEx(clean_gray, cv2.MORPH_TOPHAT, k).astype(np.float32)
    bh = cv2.morphologyEx(clean_gray, cv2.MORPH_BLACKHAT, k).astype(np.float32)
    thin = np.maximum(th, bh)
    thin_n = np.clip((thin - 8.0) / 22.0, 0.0, 1.0) * head_crest_env
    thin_n = cv2.dilate(thin_n, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return cv2.GaussianBlur(thin_n, (7, 7), 0)


def compute_weighted_adaptive_schedule(
    f_list: list[int],
    flows: dict[tuple[int, int], np.ndarray],
    priority_masks: dict[int, np.ndarray],
    *,
    anchor_frames: list[int],
    target_count: int,
    min_gap: int = 8,
) -> dict:
    """Compute motion-adaptive keyframe indices weighted strictly by foreground puppet/subject
    optical-flow displacement (ignoring static background noise)."""
    energies = [0.0]
    for i in range(1, len(f_list)):
        fa, fb = f_list[i - 1], f_list[i]
        fl = flows[(fa, fb)]
        mag = np.linalg.norm(fl, axis=-1)
        m = priority_masks[fb]
        w = 0.25 + 1.75 * m
        energies.append(float(np.sum(mag * w) / max(float(np.sum(w)), 1.0)))

    cum = np.cumsum(energies)
    tot = float(cum[-1]) if cum[-1] > 1e-6 else 1.0
    chosen = set(anchor_frames)
    chosen.add(f_list[0])
    chosen.add(f_list[-1])

    for q in np.linspace(0.0, tot, max(2, target_count)):
        idx = int(np.argmin(np.abs(cum - q)))
        cand_f = f_list[idx]
        if all(abs(cand_f - ef) >= min_gap for ef in chosen):
            chosen.add(cand_f)

    return {
        "frame_range": [f_list[0], f_list[-1]],
        "total_frames": len(f_list),
        "mean_weighted_flow_px": round(float(np.mean(energies[1:])), 3),
        "max_weighted_flow_px": round(float(np.max(energies[1:])), 3),
        "peak_motion_frame": f_list[int(np.argmax(energies))],
        "keyframes": sorted(chosen),
        "num_keyframes": len(chosen),
    }


def save_mask_rgb_preview(gray: np.ndarray, masks: dict[str, np.ndarray], palette: dict[str, tuple[int, int, int]], label: str) -> np.ndarray:
    """Render clean translucent colour-coded semantic motion mask overlay for visual QC."""
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32)
    overlay = np.zeros_like(base)
    for name, col in palette.items():
        if name in masks:
            m = masks[name][..., None]
            overlay += m * np.array(col, dtype=np.float32)[None, None, :]
    vis = np.clip(base * 0.55 + overlay * 0.45, 0, 255).astype(np.uint8)
    vis = cv2.resize(vis, (640, 269), interpolation=cv2.INTER_AREA)
    cv2.rectangle(vis, (0, 0), (640, 24), (15, 15, 15), -1)
    cv2.putText(vis, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1, cv2.LINE_AA)
    return vis


def main() -> None:
    t0 = time.time()
    GUIDES_DIR.mkdir(parents=True, exist_ok=True)
    MASKS_DIR.mkdir(parents=True, exist_ok=True)
    (GUIDES_DIR / "frames_1920x808").mkdir(exist_ok=True)

    cap = cv2.VideoCapture(str(WP_PATH))
    raft = RaftEngine()

    print("1. Loading all 373 B&W Mystic Valley workprint frames (f=5706..6078)...", flush=True)
    raw_960: dict[int, np.ndarray] = {}
    for f in range(F_START, F_DISSOLVE_END + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        assert ok, f"Failed reading frame {f}"
        raw_960[f] = cv2.resize(cv2.cvtColor(im[40:680], cv2.COLOR_BGR2GRAY), (WORK_W, WORK_H), interpolation=cv2.INTER_CUBIC)
    cap.release()

    cleaned_guides_960: dict[int, np.ndarray] = {}
    shot_reports: dict[str, dict] = {}
    schedules: dict[str, dict] = {}
    mask_audit_tiles: list[np.ndarray] = []
    guide_audit_rows: list[np.ndarray] = []

    # =========================================================================
    # SHOT 1 (f=5706..5748, 43f): Locked-off Pond & Vegetation
    # =========================================================================
    print("2. Building Shot 1 Defect-Corrected Guides & Separate Masks (43 frames)...", flush=True)
    s1_list = list(range(F_START, F_SHOT1_END + 1))
    s1_raw = [raw_960[f] for f in s1_list]
    s1_roi = (650, 20, 940, 220)
    s1_bg_mask = np.zeros((WORK_H, WORK_W), dtype=bool)
    s1_bg_mask[20:220, 650:940] = True

    s1_stab = stabilize_gate_weave_ecc(s1_raw, s1_roi)
    s1_defl = deflicker_bg_gated(s1_stab, bg_mask=s1_bg_mask, window=9)
    s1_nodirt, s1_dirt_det = remove_1frame_dirt_and_scratches_raft(s1_defl, raft, outlier_thresh=36.0)
    # Also fix last frame f=5748 VHS horizontal glitch using f=5746..5747 if needed
    diff_last = np.abs(s1_nodirt[-1].astype(np.float32) - s1_nodirt[-2].astype(np.float32))
    glitch_m = cv2.GaussianBlur((diff_last > 26.0).astype(np.float32), (9, 9), 0)
    s1_nodirt[-1] = np.clip(s1_nodirt[-1].astype(np.float32) * (1.0 - glitch_m) + s1_nodirt[-2].astype(np.float32) * glitch_m, 0, 255).astype(np.uint8)

    s1_dict = {f: im for f, im in zip(s1_list, s1_nodirt)}
    s1_den, s1_flows = compute_shot_flows_and_denoise(s1_dict, s1_list, raft)
    for f in s1_list:
        cleaned_guides_960[f] = apply_calibrated_anisotropic_fft_correction(
            s1_den[f], att_strength=0.92, vert_cutoff=0.024, wiener_boost=0.45, vert_blur_sigma=1.9
        )

    # Separate Shot 1 motion masks: water, foliage_moving_stalk, static_rock_foliage
    s1_stack = np.stack([cleaned_guides_960[f].astype(np.float32) for f in s1_list], axis=0)
    s1_tstd = np.std(s1_stack, axis=0)
    s1_keys = {}
    for kf in (F_START, 5718, F_SHOT1_END):
        g01 = cleaned_guides_960[kf].astype(np.float32) / 255.0
        water_m = np.clip(
            soft_ellipse(WORK_H, WORK_W, 0.49, 0.72, 0.19, 0.26, 0.30) * np.clip((g01 - 0.30) / 0.25, 0, 1)
            + soft_ellipse(WORK_H, WORK_W, 0.12, 0.37, 0.06, 0.14, 0.30) * np.clip((g01 - 0.38) / 0.22, 0, 1),
            0, 1,
        )
        stalk_m = np.clip(
            soft_ellipse(WORK_H, WORK_W, 0.34, 0.50, 0.14, 0.48, 0.28) * np.clip((s1_tstd - 5.0) / 14.0, 0.25, 1.0) * (1.0 - water_m),
            0, 1,
        )
        static_m = np.clip(1.0 - water_m - stalk_m, 0, 1)
        s1_keys[kf] = {"water": water_m, "foliage_moving_stalk": stalk_m, "static_rock_foliage": static_m}
    s1_masks = propagate_masks_temporally(s1_keys, s1_list, s1_flows, cleaned_guides_960, guided_r=14)
    schedules["shot1_pond_vegetation"] = {
        "frame_range": [F_START, F_SHOT1_END],
        "total_frames": len(s1_list),
        "keyframes": [5718],
        "num_keyframes": 1,
        "rationale": "Locked-off camera; single defect-free single-camera keyframe f=5718 + live water propagation already passed 2s temporal test.",
    }
    shot_reports["shot1"] = {
        "raw_f5718_qc": measure_source_defect_metrics(cv2.resize(raw_960[5718], (OUT_W, OUT_H))),
        "guide_f5718_qc": measure_source_defect_metrics(cv2.resize(cleaned_guides_960[5718], (OUT_W, OUT_H)), reference_for_macro_structure=cv2.resize(raw_960[5718], (OUT_W, OUT_H))),
        "weave_before": {k: v for k, v in measure_gate_weave(s1_raw, s1_roi).items() if k != "shifts"},
        "weave_after": {k: v for k, v in measure_gate_weave(s1_stab, s1_roi).items() if k != "shifts"},
        "dirt_repaired_frames": len(s1_dirt_det) + 1,
    }
    mask_audit_tiles.append(save_mask_rgb_preview(cleaned_guides_960[5718], s1_masks[5718], {"water": (255, 180, 0), "foliage_moving_stalk": (60, 255, 60), "static_rock_foliage": (140, 80, 200)}, "SHOT 1 f=5718 MASKS: Cyan=Water, Green=Stalk, Purple=Static"))

    # =========================================================================
    # SHOT 2 (f=5749..5839, 91f): Bare-Chested Jen Rising from Pond
    # =========================================================================
    print("3. Building Shot 2 Defect-Corrected Guides & Separate Masks (91 frames)...", flush=True)
    s2_list = list(range(F_SHOT2_START, F_SHOT2_END + 1))
    s2_raw_dict = {f: raw_960[f] for f in s2_list}
    s2_debar_dict, debar_stats = clean_shot2_splice_bar(s2_raw_dict, raft)
    s2_seq = [s2_debar_dict[f] for f in s2_list]

    s2_roi = (700, 80, 940, 360)  # Static mossy right rock bank
    s2_bg_mask = np.zeros((WORK_H, WORK_W), dtype=bool)
    s2_bg_mask[80:360, 700:940] = True
    s2_stab = stabilize_gate_weave_ecc(s2_seq, s2_roi)
    s2_defl = deflicker_bg_gated(s2_stab, bg_mask=s2_bg_mask, window=9)
    s2_nodirt, s2_dirt_det = remove_1frame_dirt_and_scratches_raft(s2_defl, raft, outlier_thresh=36.0)

    s2_clean_dict = {f: im for f, im in zip(s2_list, s2_nodirt)}
    s2_den, s2_flows = compute_shot_flows_and_denoise(s2_clean_dict, s2_list, raft)
    for f in s2_list:
        # Moderate anisotropic correction (Shot 2 native Gy/Gx=1.82 -> preserve crisp Jen eyes/lips!)
        cleaned_guides_960[f] = apply_calibrated_anisotropic_fft_correction(
            s2_den[f], att_strength=0.68, vert_cutoff=0.032, wiener_boost=0.35, vert_blur_sigma=1.15
        )

    # Separate Shot 2 masks: jen_face, jen_hair, jen_torso, water, rock_foliage
    rock_right = np.repeat(np.clip((np.linspace(0, 1, WORK_W, dtype=np.float32)[None, :] - 0.69) / 0.10, 0, 1), WORK_H, axis=0)
    bank_top = np.repeat(np.clip((0.20 - np.linspace(0, 1, WORK_H, dtype=np.float32)[:, None]) / 0.12, 0, 1), WORK_W, axis=1)
    s2_keys = {}
    for kf in (5749, 5770):
        z = np.zeros((WORK_H, WORK_W), dtype=np.float32)
        rm = np.clip(rock_right + 0.72 * bank_top, 0, 1)
        s2_keys[kf] = {"jen_face": z, "jen_hair": z, "jen_torso": z, "rock_foliage": rm, "water": np.clip(1.0 - rm, 0, 1)}
    jen_anchors = {
        5780: dict(fx=0.255, fy=0.45, frx=0.075, fry=0.22, tx=0.27, ty=0.82, trx=0.12, try_=0.18, hx=0.255, hy=0.42, hrx=0.125, hry=0.35),
        5790: dict(fx=0.260, fy=0.33, frx=0.075, fry=0.22, tx=0.31, ty=0.82, trx=0.14, try_=0.24, hx=0.265, hy=0.38, hrx=0.145, hry=0.42),
        5808: dict(fx=0.272, fy=0.31, frx=0.078, fry=0.22, tx=0.32, ty=0.80, trx=0.145, try_=0.26, hx=0.278, hy=0.36, hrx=0.150, hry=0.42),
        5835: dict(fx=0.285, fy=0.30, frx=0.078, fry=0.23, tx=0.32, ty=0.80, trx=0.150, try_=0.26, hx=0.285, hy=0.36, hrx=0.155, hry=0.43),
    }
    for kf, p in jen_anchors.items():
        g01 = cleaned_guides_960[kf].astype(np.float32) / 255.0
        bright = np.clip((g01 - 0.34) / 0.16, 0, 1)
        face_m = soft_ellipse(WORK_H, WORK_W, p["fx"], p["fy"], p["frx"], p["fry"], 0.22) * bright
        torso_m = soft_ellipse(WORK_H, WORK_W, p["tx"], p["ty"], p["trx"], p["try_"], 0.22) * bright * (1.0 - face_m)
        hair_m = soft_ellipse(WORK_H, WORK_W, p["hx"], p["hy"], p["hrx"], p["hry"], 0.25) * (1.0 - bright)
        jen_tot = np.clip(face_m + torso_m + hair_m, 0, 1)
        rm = np.clip((rock_right + 0.72 * bank_top) * (1.0 - jen_tot), 0, 1)
        wm = np.clip(1.0 - jen_tot - rm, 0, 1)
        s2_keys[kf] = {"jen_face": face_m, "jen_hair": hair_m, "jen_torso": torso_m, "rock_foliage": rm, "water": wm}

    s2_masks = propagate_masks_temporally(s2_keys, s2_list, s2_flows, cleaned_guides_960, guided_r=12)
    s2_prio = {f: np.clip(s2_masks[f]["jen_face"] * 1.5 + s2_masks[f]["jen_torso"], 0, 1) for f in s2_list}
    schedules["shot2_jen_in_pond"] = compute_weighted_adaptive_schedule(
        s2_list, s2_flows, s2_prio, anchor_frames=[5749, 5776, 5808], target_count=7, min_gap=10
    )
    shot_reports["shot2"] = {
        "raw_f5808_qc": measure_source_defect_metrics(cv2.resize(raw_960[5808], (OUT_W, OUT_H))),
        "guide_f5808_qc": measure_source_defect_metrics(cv2.resize(cleaned_guides_960[5808], (OUT_W, OUT_H)), reference_for_macro_structure=cv2.resize(raw_960[5808], (OUT_W, OUT_H))),
        "splice_bar_cleaned_frames": len(debar_stats),
        "weave_before": {k: v for k, v in measure_gate_weave(s2_seq, s2_roi).items() if k != "shifts"},
        "weave_after": {k: v for k, v in measure_gate_weave(s2_stab, s2_roi).items() if k != "shifts"},
        "flicker_before": measure_flicker(s2_stab, s2_bg_mask),
        "flicker_after": measure_flicker(s2_defl, s2_bg_mask),
        "dirt_repaired_frames": len(s2_dirt_det),
    }
    mask_audit_tiles.append(save_mask_rgb_preview(cleaned_guides_960[5808], s2_masks[5808], {"jen_face": (80, 160, 255), "jen_torso": (40, 220, 255), "jen_hair": (220, 80, 220), "water": (255, 180, 0), "rock_foliage": (60, 220, 60)}, "SHOT 2 f=5808 MASKS: Orange=Face, Yellow=Torso, Purple=Hair, Cyan=Water"))

    # =========================================================================
    # SHOT 3 (f=5840..6078, 239f): Furry Antennaed Creature in Ferns
    # =========================================================================
    print("4. Building Shot 3 Defect-Corrected Guides & Separate Masks (239 frames)...", flush=True)
    s3_list = list(range(F_SHOT3_START, F_DISSOLVE_END + 1))
    s3_pre_dissolve = [raw_960[f] for f in range(F_SHOT3_START, F_DISSOLVE_START)]
    s3_dissolve_tail = [raw_960[f] for f in range(F_DISSOLVE_START, F_DISSOLVE_END + 1)]

    s3_roi = (40, 10, 420, 120)  # Upper-left fern canopy
    s3_bg_mask = np.zeros((WORK_H, WORK_W), dtype=bool)
    s3_bg_mask[10:120, 40:420] = True
    s3_stab_pre = stabilize_gate_weave_ecc(s3_pre_dissolve, s3_roi)
    s3_defl_pre = deflicker_bg_gated(s3_stab_pre, bg_mask=s3_bg_mask, window=9)
    # Keep dissolve frames (6060..6078) untouched by deflicker so optical fade curve stays exact!
    s3_combined = s3_defl_pre + s3_dissolve_tail
    s3_nodirt, s3_dirt_det = remove_1frame_dirt_and_scratches_raft(s3_combined, raft, outlier_thresh=36.0)

    s3_clean_dict = {f: im for f, im in zip(s3_list, s3_nodirt)}
    s3_den, s3_flows = compute_shot_flows_and_denoise(s3_clean_dict, s3_list, raft)
    for f in s3_list:
        # Mild anisotropic correction (Shot 3 native Gy/Gx=1.54 -> preserve fur, eyes, curved antennae & mouth!)
        cleaned_guides_960[f] = apply_calibrated_anisotropic_fft_correction(
            s3_den[f], att_strength=0.60, vert_cutoff=0.036, wiener_boost=0.30, vert_blur_sigma=0.90
        )

    # Separate Shot 3 masks: creature_fur_body, creature_head_mouth, antennae, foliage_ferns
    s3_keys = {}
    cr_anchors = {
        5840: (0.76, 0.84, 0.24, 0.24, None, None),
        5885: (0.74, 0.82, 0.26, 0.26, None, None),
        5922: (0.72, 0.78, 0.29, 0.30, None, None),
        5958: (0.65, 0.62, 0.32, 0.42, (0.58, 0.56, 0.16, 0.22), (0.56, 0.32, 0.18, 0.18)),
        5992: (0.50, 0.68, 0.35, 0.42, (0.36, 0.56, 0.16, 0.24), (0.39, 0.28, 0.16, 0.18)),
        6012: (0.49, 0.67, 0.36, 0.43, (0.37, 0.56, 0.16, 0.26), (0.40, 0.26, 0.15, 0.18)),
        6030: (0.49, 0.66, 0.36, 0.44, (0.38, 0.58, 0.15, 0.28), (0.40, 0.25, 0.14, 0.17)),
        6058: (0.48, 0.67, 0.35, 0.43, (0.38, 0.58, 0.15, 0.26), (0.40, 0.25, 0.14, 0.17)),
        6078: (0.48, 0.67, 0.35, 0.43, (0.38, 0.58, 0.15, 0.26), (0.40, 0.25, 0.14, 0.17)),
    }
    top_fern = np.clip((0.18 - np.linspace(0, 1, WORK_H, dtype=np.float32)[:, None]) / 0.12, 0, 1)
    for kf, (cx, cy, rx, ry, head_box, ant_box) in cr_anchors.items():
        cr_env = np.clip(soft_ellipse(WORK_H, WORK_W, cx, cy, rx, ry, 0.28) * (1.0 - 0.72 * top_fern), 0, 1)
        head_m = soft_ellipse(WORK_H, WORK_W, *head_box, 0.25) if head_box else np.zeros((WORK_H, WORK_W), dtype=np.float32)
        ant_env = soft_ellipse(WORK_H, WORK_W, *ant_box, 0.25) if ant_box else np.zeros((WORK_H, WORK_W), dtype=np.float32)
        ant_m = extract_antennae_mask_shot3(cleaned_guides_960[kf], ant_env) * (1.0 - np.clip(head_m * 1.4, 0, 1)) if ant_box else np.zeros((WORK_H, WORK_W), dtype=np.float32)
        fur_m = np.clip(cr_env * (1.0 - head_m), 0, 1)
        ferns_m = np.clip(1.0 - np.clip(fur_m + head_m + ant_m, 0, 1), 0, 1)
        s3_keys[kf] = {"creature_fur_body": fur_m, "creature_head_mouth": head_m, "antennae": ant_m, "foliage_ferns": ferns_m}

    s3_masks = propagate_masks_temporally(s3_keys, s3_list, s3_flows, cleaned_guides_960, guided_r=14)
    # Re-sharpen thin antennae mask per frame from clean guide morphological thin-curve response!
    for f in s3_list:
        if f >= 5950:
            ant_env = cv2.dilate(s3_masks[f]["antennae"], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
            s3_masks[f]["antennae"] = np.clip(np.maximum(s3_masks[f]["antennae"] * 0.6, extract_antennae_mask_shot3(cleaned_guides_960[f], ant_env)) * (1.0 - np.clip(s3_masks[f]["creature_head_mouth"] * 1.4, 0, 1)), 0, 1)

    s3_prio = {
        f: np.clip(s3_masks[f]["creature_head_mouth"] * 2.0 + s3_masks[f]["antennae"] * 2.0 + s3_masks[f]["creature_fur_body"], 0, 1)
        for f in s3_list
    }
    schedules["shot3_furry_creature"] = compute_weighted_adaptive_schedule(
        s3_list, s3_flows, s3_prio, anchor_frames=[5840, 5925, 5958, 5992, 6030, 6058], target_count=12, min_gap=10
    )
    shot_reports["shot3"] = {
        "raw_f6030_qc": measure_source_defect_metrics(cv2.resize(raw_960[6030], (OUT_W, OUT_H))),
        "guide_f6030_qc": measure_source_defect_metrics(cv2.resize(cleaned_guides_960[6030], (OUT_W, OUT_H)), reference_for_macro_structure=cv2.resize(raw_960[6030], (OUT_W, OUT_H))),
        "weave_before": {k: v for k, v in measure_gate_weave(s3_pre_dissolve, s3_roi).items() if k != "shifts"},
        "weave_after": {k: v for k, v in measure_gate_weave(s3_stab_pre, s3_roi).items() if k != "shifts"},
        "flicker_before": measure_flicker(s3_stab_pre, s3_bg_mask),
        "flicker_after": measure_flicker(s3_defl_pre, s3_bg_mask),
        "dirt_and_scratch_repaired_frames": len(s3_dirt_det),
        "f6009_automatically_detected": any((F_SHOT3_START + d["local_idx"]) == 6009 for d in s3_dirt_det),
    }
    mask_audit_tiles.append(save_mask_rgb_preview(cleaned_guides_960[6030], s3_masks[6030], {"creature_head_mouth": (80, 160, 255), "creature_fur_body": (40, 220, 255), "antennae": (0, 0, 255), "foliage_ferns": (60, 220, 60)}, "SHOT 3 f=6030 MASKS: Red=Antennae, Orange=Head/Mouth, Yellow=Fur, Green=Ferns"))

    # Save all 373 1920x808 lossless PNG guides + packed per-frame separate motion masks!
    print("5. Writing all 373 1920x808 Defect-Corrected Guides & Separate Motion Masks...", flush=True)
    all_masks_by_shot = {**s1_masks, **s2_masks, **s3_masks}
    for f in range(F_START, F_DISSOLVE_END + 1):
        g_1920 = cv2.resize(cleaned_guides_960[f], (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(str(GUIDES_DIR / "frames_1920x808" / f"guide_f{f:04d}.png"), g_1920)
        # Save compact per-frame mask bundle (each separate channel 0..255 in NPZ for instant CUDA loading!)
        m_dict = {k: np.clip(v * 255.0, 0, 255).astype(np.uint8) for k, v in all_masks_by_shot[f].items()}
        np.savez_compressed(str(MASKS_DIR / f"masks_f{f:04d}.npz"), **m_dict)

    # Save before/after visual audit sheet across Shots 1, 2 (incl. f=5822 de-barred), and 3 (incl. f=6009 de-scratched!)
    for f, desc in [
        (5718, "SHOT 1 f=5718: 4x Horz-Smear Corrected"),
        (5748, "SHOT 1 f=5748: VHS Horizontal Glitch Cleaned"),
        (5808, "SHOT 2 f=5808: Jen Face Crisp + Banding Reduced"),
        (5822, "SHOT 2 f=5822: Physical Splice Tape Removed"),
        (6009, "SHOT 3 f=6009: 1-Frame Film Hair Automatically Removed"),
        (6030, "SHOT 3 f=6030: Creature Fur/Antennae/Mouth Preserved"),
    ]:
        a = cv2.cvtColor(cv2.resize(raw_960[f], (640, 269)), cv2.COLOR_GRAY2BGR)
        b = cv2.cvtColor(cv2.resize(cleaned_guides_960[f], (640, 269)), cv2.COLOR_GRAY2BGR)
        cv2.putText(a, f"RAW WORKPRINT f={f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
        cv2.putText(b, desc, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (100, 255, 100), 2)
        guide_audit_rows.append(np.hstack([a, b]))

    guide_sheet_p = GUIDES_DIR / "scene02_all_shots_defect_corrected_guides_audit.png"
    cv2.imwrite(str(guide_sheet_p), np.vstack(guide_audit_rows))
    mask_sheet_p = MASKS_DIR / "scene02_separate_motion_masks_audit.png"
    cv2.imwrite(str(mask_sheet_p), np.vstack(mask_audit_tiles))

    summary = {
        "runtime_seconds": round(time.time() - t0, 1),
        "total_guides_built": F_DISSOLVE_END - F_START + 1,
        "cloud_cost_usd": 0.0,
        "nano_banana_calls": 0,
        "shot_reports": shot_reports,
        "motion_adaptive_keyframe_schedules": schedules,
        "outputs": {
            "guides_dir": str((GUIDES_DIR / "frames_1920x808").resolve()),
            "masks_dir": str(MASKS_DIR.resolve()),
            "guides_audit_png": str(guide_sheet_p.resolve()),
            "masks_audit_png": str(mask_sheet_p.resolve()),
        },
    }
    (GUIDES_DIR / "scene02_guides_and_masks_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_ROOT / "scene02_motion_adaptive_keyframe_schedule.json").write_text(json.dumps(schedules, indent=2), encoding="utf-8")
    print(f"\nDONE in {summary['runtime_seconds']}s! All 373 guides & separate masks saved.", flush=True)
    print("Motion-adaptive keyframe schedules:", json.dumps({k: v["keyframes"] for k, v in schedules.items()}), flush=True)


if __name__ == "__main__":
    main()
