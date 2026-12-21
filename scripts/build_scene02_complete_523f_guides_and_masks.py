"""Build complete 523-frame (f=5592..6114) Mystic Valley guides, separate masks, seamless f=5822 splice fix & adaptive schedule.

Resolves:
  1. Complete opening Shot 1 from exact hard-cut boundary f=5592..5748 (157 frames).
  2. Seamless Shot 2 splice-tape removal (f=5817..5839) eliminating the f=5822 cheek-boundary seam
     using genuinely bar-free flanking frames + 4-level Laplacian pyramid seamless blending.
  3. Reuses verified Shot 3 guides & eye-excluded antennae masks (f=5840..6078, 239 frames).
  4. Recalculates the complete motion-adaptive keyframe schedule across all 487 workprint frames
     (+ 36 untouched pixel-identical HD Master tail frames f=6079..6114).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.build_scene02_defect_corrected_guides_and_masks import (
    compute_shot_flows_and_denoise,
    compute_weighted_adaptive_schedule,
    propagate_masks_temporally,
    save_mask_rgb_preview,
    soft_ellipse,
)
from scripts.run_scene02_zero_ai_master_restore import RaftEngine
from src.puppet_restore.source_defect_qc import measure_source_defect_metrics
from src.puppet_restore.temporal_film_wash import (
    InitialTemporalWashConfig,
    apply_initial_temporal_wash,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WP_PATH = REPO_ROOT / "projects" / "puppet-theatre" / "sources" / "original-workprint.mp4"
OUT_ROOT = REPO_ROOT / "projects" / "puppet-theatre" / "outputs" / "scene-02-0358-0413"
OLD_GUIDES_DIR = OUT_ROOT / "defect_corrected_guides_373f" / "frames_1920x808"
OLD_MASKS_DIR = OUT_ROOT / "separate_motion_masks_373f"

PREP_DIR = OUT_ROOT / "complete_523f_prep"
GUIDES_1920_DIR = PREP_DIR / "guides_1920x808"
MASKS_960_DIR = PREP_DIR / "masks_960x404"

WORK_W, WORK_H = 960, 404
OUT_W, OUT_H = 1920, 808

F_SCENE_START = 5592   # Verified hard cut into Shot 1 (diff=62.2 vs f=5591)
F_SHOT1_END = 5748     # 157 frames (6.55s)
F_SHOT2_START = 5749
F_SHOT2_END = 5839     # 91 frames (3.80s)
F_SHOT3_START = 5840
F_DISSOLVE_START = 6060
F_DISSOLVE_END = 6078  # 239 frames (9.97s)
F_MASTER_START = 6079
F_MASTER_END = 6114    # 36 untouched HD Master frames (1.50s) -> Total = 523 frames (21.81s)


def laplacian_pyramid_blend(base: np.ndarray, patch: np.ndarray, mask: np.ndarray, levels: int = 4) -> np.ndarray:
    """Multi-band Laplacian pyramid seamless blending to eliminate visible boundary steps across cheek/hair edges."""
    H, W = base.shape
    pad_h = (16 - (H % 16)) % 16
    pad_w = (16 - (W % 16)) % 16
    b = cv2.copyMakeBorder(base.astype(np.float32), 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    p = cv2.copyMakeBorder(patch.astype(np.float32), 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    m = cv2.copyMakeBorder(mask.astype(np.float32), 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)

    gp_b, gp_p, gp_m = [b], [p], [m]
    for _ in range(levels):
        gp_b.append(cv2.pyrDown(gp_b[-1]))
        gp_p.append(cv2.pyrDown(gp_p[-1]))
        gp_m.append(cv2.pyrDown(gp_m[-1]))

    lp_b, lp_p = [gp_b[-1]], [gp_p[-1]]
    for i in range(levels - 1, -1, -1):
        up_b = cv2.pyrUp(gp_b[i + 1], dstsize=(gp_b[i].shape[1], gp_b[i].shape[0]))
        up_p = cv2.pyrUp(gp_p[i + 1], dstsize=(gp_p[i].shape[1], gp_p[i].shape[0]))
        lp_b.append(gp_b[i] - up_b)
        lp_p.append(gp_p[i] - up_p)

    # Blend each frequency band with matching Gaussian-pyramid mask
    blended = lp_b[0] * (1.0 - gp_m[-1]) + lp_p[0] * gp_m[-1]
    for idx in range(1, levels + 1):
        gm = gp_m[levels - idx]
        up = cv2.pyrUp(blended, dstsize=(lp_b[idx].shape[1], lp_b[idx].shape[0]))
        blended = up + lp_b[idx] * (1.0 - gm) + lp_p[idx] * gm

    return np.clip(blended[:H, :W], 0, 255).astype(np.uint8)


def _bidi_interp_raft(img_a: np.ndarray, img_b: np.ndarray, alpha: float, raft: RaftEngine) -> np.ndarray:
    H, W = img_a.shape
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    fl_ab = raft.flow(img_a, img_b)
    fl_ba = raft.flow(img_b, img_a)

    ux, uy = -alpha * fl_ab[..., 0], -alpha * fl_ab[..., 1]
    for _ in range(5):
        sx, sy = np.clip(gx + ux, 0, W - 1), np.clip(gy + uy, 0, H - 1)
        ux = -alpha * cv2.remap(fl_ab[..., 0], sx, sy, cv2.INTER_LINEAR)
        uy = -alpha * cv2.remap(fl_ab[..., 1], sx, sy, cv2.INTER_LINEAR)
    pa = cv2.remap(img_a.astype(np.float32), gx + ux, gy + uy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    vx, vy = -(1.0 - alpha) * fl_ba[..., 0], -(1.0 - alpha) * fl_ba[..., 1]
    for _ in range(5):
        sx, sy = np.clip(gx + vx, 0, W - 1), np.clip(gy + vy, 0, H - 1)
        vx = -(1.0 - alpha) * cv2.remap(fl_ba[..., 0], sx, sy, cv2.INTER_LINEAR)
        vy = -(1.0 - alpha) * cv2.remap(fl_ba[..., 1], sx, sy, cv2.INTER_LINEAR)
    pb = cv2.remap(img_b.astype(np.float32), gx + vx, gy + vy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return (1.0 - alpha) * pa + alpha * pb


def clean_shot2_splice_bar_seamless(frames_gray: dict[int, np.ndarray], raft: RaftEngine) -> tuple[dict[int, np.ndarray], dict]:
    """Seamless Shot 2 splice-tape removal (f=5817..5839) fixing the f=5822 cheek-boundary seam.

    Uses genuinely bar-free flanking anchors per frame (f=5815 before splice reaches Jen's face,
    f=5831 after splice completely clears Jen's face/torso, and f=5824/5839 on right water/rock)
    combined with 4-level Laplacian pyramid seamless blending and wider cheek-edge feathering.
    """
    out = {k: v.copy() for k, v in frames_gray.items()}
    H, W = next(iter(frames_gray.values())).shape
    stats = {}

    for f in range(5817, 5840):
        cur = frames_gray[f].astype(np.float32)
        if f <= 5829:
            # Bar crosses left bank & Jen (x=0..50%): f=5815 (pre-bar) and f=5831 (bar past Jen) are BOTH bar-free on Jen!
            fp, fn = 5815, 5831
            alpha = (f - fp) / float(fn - fp)
            clean_ref = _bidi_interp_raft(frames_gray[fp], frames_gray[fn], alpha, raft)
        else:
            # Bar is on far right water/rock (x=55..100%): f=5824 is bar-free on right, and f=5839 is post-bar
            fp = 5824
            if f <= 5836:
                fn = 5839
                alpha = (f - fp) / float(fn - fp)
                clean_ref = _bidi_interp_raft(frames_gray[fp], frames_gray[fn], alpha, raft)
            else:
                # Bar leaving right edge: warp from clean f=5830
                fl = raft.flow(frames_gray[f], frames_gray[5826])
                gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
                clean_ref = cv2.remap(frames_gray[5826].astype(np.float32), gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        diff = clean_ref - cur
        col_score = np.percentile(diff, 75, axis=0)
        col_smooth = cv2.blur(col_score[None, :], (51, 1))[0]
        peak_x = int(np.argmax(col_smooth))
        peak_val = float(col_smooth[peak_x])

        if peak_val > 6.5:
            band = np.zeros_like(cur)
            x0, x1 = max(0, peak_x - 130), min(W, peak_x + 135)
            band[:, x0:x1] = 1.0
            core_cols = (col_score > max(4.5, 0.22 * peak_val)).astype(np.float32)[None, :]
            anom = (diff > 5.5).astype(np.float32) * band
            mask = np.maximum(anom, np.repeat(core_cols, H, axis=0) * band)
            # Wider close + dilation + soft feather so the vertical edge NEVER cuts across Jen's cheek boundary!
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
            mask_soft = cv2.GaussianBlur(mask, (35, 35), 0)

            # Match local luminance around outer ring before multi-band blending
            ring = np.clip(
                cv2.dilate((mask > 0.2).astype(np.float32), np.ones((31, 31), np.float32)) - (mask > 0.2).astype(np.float32),
                0.0,
                1.0,
            )
            if ring.sum() > 50:
                shift = float(np.sum((cur - clean_ref) * ring) / np.sum(ring))
                clean_ref = np.clip(clean_ref + np.clip(shift, -12.0, 12.0), 0.0, 255.0)

            out[f] = laplacian_pyramid_blend(cur, clean_ref, mask_soft, levels=4)
            stats[f] = {"peak_x": peak_x, "peak_val": round(peak_val, 1), "mask_pct": round(100.0 * float(mask_soft.mean()), 2)}

    return out, stats


def main() -> None:
    t0 = time.time()
    GUIDES_1920_DIR.mkdir(parents=True, exist_ok=True)
    MASKS_960_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(WP_PATH))
    raft = RaftEngine()

    print(f"1. Loading Shot 1 (f={F_SCENE_START}..{F_SHOT1_END}, 157f) & Shot 2 (f={F_SHOT2_START}..{F_SHOT2_END}, 91f)...", flush=True)
    raw_960: dict[int, np.ndarray] = {}
    cap.set(cv2.CAP_PROP_POS_FRAMES, F_SCENE_START)
    for f in range(F_SCENE_START, F_SHOT2_END + 1):
        ok, im = cap.read()
        assert ok, f"Failed reading f={f}"
        raw_960[f] = cv2.resize(cv2.cvtColor(im[40:680], cv2.COLOR_BGR2GRAY), (WORK_W, WORK_H), interpolation=cv2.INTER_CUBIC)
    cap.release()

    # =========================================================================
    # SHOT 1 COMPLETE (f=5592..5748, 157 frames) via reusable InitialTemporalWash
    # =========================================================================
    print("2. Running Initial Temporal Wash & Separate Masks for COMPLETE Shot 1 (157 frames)...", flush=True)
    s1_list = list(range(F_SCENE_START, F_SHOT1_END + 1))
    s1_raw = [raw_960[f] for f in s1_list]
    s1_roi = (650, 20, 940, 220)
    s1_bg_mask = np.zeros((WORK_H, WORK_W), dtype=bool)
    s1_bg_mask[20:220, 650:940] = True

    s1_wash_cfg = InitialTemporalWashConfig(
        weave_roi=s1_roi,
        deflicker_window=9,
        dirt_outlier_thresh=36.0,
        dirt_neighbor_agree_tol=11.0,
        dirt_max_flow_px=6.5,
        enable_anisotropic_fft=False,  # Apply after motion-comp temporal denoise
    )
    s1_washed, s1_wash_stats = apply_initial_temporal_wash(s1_raw, raft.flow, s1_wash_cfg, bg_mask=s1_bg_mask)
    # Clean last frame f=5748 VHS horizontal dropout glitch
    diff_last = np.abs(s1_washed[-1].astype(np.float32) - s1_washed[-2].astype(np.float32))
    glitch_m = cv2.GaussianBlur((diff_last > 26.0).astype(np.float32), (9, 9), 0)
    s1_washed[-1] = np.clip(s1_washed[-1].astype(np.float32) * (1.0 - glitch_m) + s1_washed[-2].astype(np.float32) * glitch_m, 0, 255).astype(np.uint8)

    s1_dict = {f: im for f, im in zip(s1_list, s1_washed)}
    s1_den, s1_flows = compute_shot_flows_and_denoise(s1_dict, s1_list, raft)
    from src.puppet_restore.temporal_film_wash import apply_anisotropic_fft_correction

    s1_guides = {
        f: apply_anisotropic_fft_correction(s1_den[f], att_strength=0.92, vert_cutoff=0.024, wiener_boost=0.45, vert_blur_sigma=1.9)
        for f in s1_list
    }

    # Shot 1 separate motion masks across all 157 frames
    s1_stack = np.stack([s1_guides[f].astype(np.float32) for f in s1_list], axis=0)
    s1_tstd = np.std(s1_stack, axis=0)
    s1_keys = {}
    for kf in (F_SCENE_START, 5630, 5670, 5718, F_SHOT1_END):
        g01 = s1_guides[kf].astype(np.float32) / 255.0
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
    s1_masks = propagate_masks_temporally(s1_keys, s1_list, s1_flows, s1_guides, guided_r=14)

    # Compute motion-adaptive schedule for COMPLETE 157f Shot 1 (anchored on approved f=5718!)
    s1_prio = {f: np.clip(s1_masks[f]["water"] + s1_masks[f]["foliage_moving_stalk"], 0, 1) for f in s1_list}
    s1_sched = compute_weighted_adaptive_schedule(
        s1_list, s1_flows, s1_prio, anchor_frames=[5640, 5718], target_count=2, min_gap=40
    )

    # =========================================================================
    # SHOT 2 (f=5749..5839, 91 frames) with SEAMLESS f=5822 splice-tape fix
    # =========================================================================
    print("3. Rebuilding Shot 2 with Seamless Laplacian Splice Fix (f=5822 cheek fix)...", flush=True)
    s2_list = list(range(F_SHOT2_START, F_SHOT2_END + 1))
    s2_raw_dict = {f: raw_960[f] for f in s2_list}
    s2_debar_dict, debar_stats = clean_shot2_splice_bar_seamless(s2_raw_dict, raft)
    s2_seq = [s2_debar_dict[f] for f in s2_list]

    s2_roi = (700, 80, 940, 360)
    s2_bg_mask = np.zeros((WORK_H, WORK_W), dtype=bool)
    s2_bg_mask[80:360, 700:940] = True
    s2_wash_cfg = InitialTemporalWashConfig(
        weave_roi=s2_roi,
        deflicker_window=9,
        dirt_outlier_thresh=36.0,
        dirt_neighbor_agree_tol=11.0,
        dirt_max_flow_px=6.5,
        enable_anisotropic_fft=False,
    )
    s2_washed, s2_wash_stats = apply_initial_temporal_wash(s2_seq, raft.flow, s2_wash_cfg, bg_mask=s2_bg_mask)
    s2_clean_dict = {f: im for f, im in zip(s2_list, s2_washed)}
    s2_den, s2_flows = compute_shot_flows_and_denoise(s2_clean_dict, s2_list, raft)
    s2_guides = {
        f: apply_anisotropic_fft_correction(s2_den[f], att_strength=0.68, vert_cutoff=0.032, wiener_boost=0.35, vert_blur_sigma=1.15)
        for f in s2_list
    }

    # Shot 2 separate motion masks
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
        g01 = s2_guides[kf].astype(np.float32) / 255.0
        bright = np.clip((g01 - 0.34) / 0.16, 0, 1)
        face_m = soft_ellipse(WORK_H, WORK_W, p["fx"], p["fy"], p["frx"], p["fry"], 0.22) * bright
        torso_m = soft_ellipse(WORK_H, WORK_W, p["tx"], p["ty"], p["trx"], p["try_"], 0.22) * bright * (1.0 - face_m)
        hair_m = soft_ellipse(WORK_H, WORK_W, p["hx"], p["hy"], p["hrx"], p["hry"], 0.25) * (1.0 - bright)
        jen_tot = np.clip(face_m + torso_m + hair_m, 0, 1)
        rm = np.clip((rock_right + 0.72 * bank_top) * (1.0 - jen_tot), 0, 1)
        wm = np.clip(1.0 - jen_tot - rm, 0, 1)
        s2_keys[kf] = {"jen_face": face_m, "jen_hair": hair_m, "jen_torso": torso_m, "rock_foliage": rm, "water": wm}
    s2_masks = propagate_masks_temporally(s2_keys, s2_list, s2_flows, s2_guides, guided_r=12)
    s2_prio = {f: np.clip(s2_masks[f]["jen_face"] * 1.5 + s2_masks[f]["jen_torso"], 0, 1) for f in s2_list}
    s2_sched = compute_weighted_adaptive_schedule(
        s2_list, s2_flows, s2_prio, anchor_frames=[5749, 5776, 5808], target_count=6, min_gap=10
    )

    # Save 1:1 visual audit comparing RAW f=5822 | OLD SEAM f=5822 | NEW SEAMLESS f=5822
    old_5822 = cv2.resize(cv2.imread(str(OLD_GUIDES_DIR / "guide_f5822.png"), cv2.IMREAD_GRAYSCALE), (WORK_W, WORK_H))
    new_5822 = s2_guides[5822]
    raw_5822 = raw_960[5822]
    # Zoom onto Jen's face/cheek/shoulder [y=10..390, x=80..500]
    y0, y1, x0, x1 = 10, 390, 80, 500
    t_raw = cv2.cvtColor(raw_5822[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    t_old = cv2.cvtColor(old_5822[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    t_new = cv2.cvtColor(new_5822[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    cv2.putText(t_raw, "RAW WORKPRINT f=5822 (Splice Bar)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
    cv2.putText(t_old, "OLD GUIDE f=5822 (Cheek Seam)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 180, 255), 2)
    cv2.putText(t_new, "NEW SEAMLESS f=5822 (Laplacian Fix)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 255, 100), 2)
    seam_audit_p = PREP_DIR / "f5822_cheek_seam_fix_audit.png"
    cv2.imwrite(str(seam_audit_p), np.hstack([t_raw, t_old, t_new]))

    # =========================================================================
    # WRITE ALL 487 GUIDES & MASKS (copy verified Shot 3 f=5840..6078 cleanly!)
    # =========================================================================
    print("4. Writing all 487 1920x808 guides & 487 separate motion mask bundles (f=5592..6078)...", flush=True)
    for f in s1_list:
        cv2.imwrite(str(GUIDES_1920_DIR / f"guide_f{f:04d}.png"), cv2.resize(s1_guides[f], (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4))
        np.savez_compressed(str(MASKS_960_DIR / f"masks_f{f:04d}.npz"), **{k: np.clip(v * 255.0, 0, 255).astype(np.uint8) for k, v in s1_masks[f].items()})
    for f in s2_list:
        cv2.imwrite(str(GUIDES_1920_DIR / f"guide_f{f:04d}.png"), cv2.resize(s2_guides[f], (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4))
        np.savez_compressed(str(MASKS_960_DIR / f"masks_f{f:04d}.npz"), **{k: np.clip(v * 255.0, 0, 255).astype(np.uint8) for k, v in s2_masks[f].items()})
    for f in range(F_SHOT3_START, F_DISSOLVE_END + 1):
        shutil.copy2(OLD_GUIDES_DIR / f"guide_f{f:04d}.png", GUIDES_1920_DIR / f"guide_f{f:04d}.png")
        shutil.copy2(OLD_MASKS_DIR / f"masks_f{f:04d}.npz", MASKS_960_DIR / f"masks_f{f:04d}.npz")

    # Load verified Shot 3 adaptive schedule & build complete 523-frame schedule
    old_sched = json.loads((OUT_ROOT / "scene02_motion_adaptive_keyframe_schedule.json").read_text(encoding="utf-8"))
    complete_schedule = {
        "sequence_range": [F_SCENE_START, F_MASTER_END],
        "total_frames": F_MASTER_END - F_SCENE_START + 1,
        "duration_sec": round((F_MASTER_END - F_SCENE_START + 1) / 23.976, 3),
        "workprint_frames": [F_SCENE_START, F_DISSOLVE_END],
        "untouched_master_tail_frames": [F_MASTER_START, F_MASTER_END],
        "master_offset": 1719,
        "shots": {
            "shot1_pond_vegetation": {
                **s1_sched,
                "existing_approved_keyframes": [5718],
                "new_keyframes_to_generate": [kf for kf in s1_sched["keyframes"] if kf != 5718],
            },
            "shot2_jen_in_pond": {
                **s2_sched,
                "existing_approved_keyframes": [5808],
                "new_keyframes_to_generate": [kf for kf in s2_sched["keyframes"] if kf != 5808],
            },
            "shot3_furry_creature": {
                **old_sched["shot3_furry_creature"],
                "existing_approved_keyframes": [6030],
                "new_keyframes_to_generate": [kf for kf in old_sched["shot3_furry_creature"]["keyframes"] if kf != 6030],
            },
        },
    }
    sched_p = PREP_DIR / "scene02_complete_523f_keyframe_schedule.json"
    sched_p.write_text(json.dumps(complete_schedule, indent=2), encoding="utf-8")

    report = {
        "runtime_seconds": round(time.time() - t0, 1),
        "total_workprint_guides": F_DISSOLVE_END - F_SCENE_START + 1,
        "total_sequence_frames": F_MASTER_END - F_SCENE_START + 1,
        "shot1_wash_stats": s1_wash_stats,
        "shot1_f5592_qc": measure_source_defect_metrics(cv2.resize(s1_guides[5592], (OUT_W, OUT_H)), reference_for_macro_structure=cv2.resize(raw_960[5592], (OUT_W, OUT_H))),
        "shot2_wash_stats": s2_wash_stats,
        "shot2_splice_stats_count": len(debar_stats),
        "seam_audit_png": str(seam_audit_p.resolve()),
        "schedule_json": str(sched_p.resolve()),
    }
    (PREP_DIR / "complete_523f_prep_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDONE in {report['runtime_seconds']}s! All 487 guides & masks ready.", flush=True)
    for k, v in complete_schedule["shots"].items():
        print(f"  {k}: keyframes={v['keyframes']} (new={v['new_keyframes_to_generate']})", flush=True)


if __name__ == "__main__":
    main()
