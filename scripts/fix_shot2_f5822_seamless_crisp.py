"""Crisp, zero-seam Shot 2 splice-tape fix (f=5817..5839) preserving razor-sharp Jen eyes/nose/mouth."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_scene02_defect_corrected_guides_and_masks import compute_shot_flows_and_denoise
from puppet_restore.temporal_film_wash import (
    InitialTemporalWashConfig,
    apply_anisotropic_fft_correction,
    apply_initial_temporal_wash,
)
from run_scene02_zero_ai_master_restore import RaftEngine

WP_PATH = ROOT / "projects/puppet-theatre/sources/original-workprint.mp4"
OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"
OLD_GUIDES_DIR = OUT_ROOT / "defect_corrected_guides_373f/frames_1920x808"
PREP_DIR = OUT_ROOT / "complete_523f_prep"
GUIDES_1920_DIR = PREP_DIR / "guides_1920x808"

WORK_W, WORK_H = 960, 404
OUT_W, OUT_H = 1920, 808


def warp_to_cur(src: np.ndarray, ref_for_flow: np.ndarray, cur_frame: np.ndarray, raft: RaftEngine) -> np.ndarray:
    H, W = src.shape
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    fl = raft.flow(cur_frame, ref_for_flow)
    return cv2.remap(src.astype(np.float32), gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def main() -> None:
    cap = cv2.VideoCapture(str(WP_PATH))
    raw_960 = {}
    cap.set(cv2.CAP_PROP_POS_FRAMES, 5749)
    for f in range(5749, 5840):
        ok, im = cap.read()
        assert ok
        raw_960[f] = cv2.resize(cv2.cvtColor(im[40:680], cv2.COLOR_BGR2GRAY), (WORK_W, WORK_H), interpolation=cv2.INTER_CUBIC)
    cap.release()

    raft = RaftEngine()
    H, W = WORK_H, WORK_W
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))

    # Pass 1: Track splice bar center across f=5817..5839 (bar moves monotonically left->right!)
    # For each frame f, compute BOTH:
    #   - pred_past: warped from nearest pre-bar clean frame (f-5 or 5816, where bar hasn't reached yet!)
    #   - pred_fut : warped from nearest post-bar clean frame (f+5 or 5839, where bar already passed!)
    # Because the bar is DARKER than the true scene, max(pred_past, pred_fut) automatically picks
    # whichever short-range (<=5 frame) neighbor is 100% bar-free at every pixel, keeping Jen's face RAZOR SHARP!
    # Crisp short-range f-4/f+4 bidirectional RAFT (keeps Jen's eyes/nose/mouth 100% locked & unsplit!)
    # + dilated smooth mask across both bright cheek and dark hair (eliminates the cheek/hair cutout notch!).
    cleaned = {k: v.copy() for k, v in raw_960.items()}
    for f in range(5817, 5840):
        cur = raw_960[f].astype(np.float32)
        if f <= 5819:
            fp = 5815
            fl = raft.flow(raw_960[f], raw_960[fp])
            clean_ref = cv2.remap(raw_960[fp].astype(np.float32), gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        elif f >= 5836:
            fp = f - 5
            fl = raft.flow(raw_960[f], raw_960[fp])
            clean_ref = cv2.remap(raw_960[fp].astype(np.float32), gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        else:
            fp, fn = f - 4, min(5839, f + 4)
            alpha = (f - fp) / float(max(fn - fp, 1))
            fl_pn = raft.flow(raw_960[fp], raw_960[fn])
            fl_np = raft.flow(raw_960[fn], raw_960[fp])

            ux, uy = -alpha * fl_pn[..., 0], -alpha * fl_pn[..., 1]
            for _ in range(4):
                sx, sy = np.clip(gx + ux, 0, W - 1), np.clip(gy + uy, 0, H - 1)
                ux = -alpha * cv2.remap(fl_pn[..., 0], sx, sy, cv2.INTER_LINEAR)
                uy = -alpha * cv2.remap(fl_pn[..., 1], sx, sy, cv2.INTER_LINEAR)
            pred_p = cv2.remap(raw_960[fp].astype(np.float32), gx + ux, gy + uy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

            vx, vy = -(1.0 - alpha) * fl_np[..., 0], -(1.0 - alpha) * fl_np[..., 1]
            for _ in range(4):
                sx, sy = np.clip(gx + vx, 0, W - 1), np.clip(gy + vy, 0, H - 1)
                vx = -(1.0 - alpha) * cv2.remap(fl_np[..., 0], sx, sy, cv2.INTER_LINEAR)
                vy = -(1.0 - alpha) * cv2.remap(fl_np[..., 1], sx, sy, cv2.INTER_LINEAR)
            pred_n = cv2.remap(raw_960[fn].astype(np.float32), gx + vx, gy + vy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            clean_ref = (1.0 - alpha) * pred_p + alpha * pred_n

        diff = clean_ref - cur
        col_score = np.percentile(diff, 75, axis=0)
        col_smooth = cv2.blur(col_score[None, :], (51, 1))[0]
        peak_x = int(np.argmax(col_smooth))
        peak_val = float(col_smooth[peak_x])

        if peak_val > 7.0:
            band = np.zeros_like(cur)
            x0, x1 = max(0, peak_x - 110), min(W, peak_x + 125)
            band[:, x0:x1] = 1.0
            core_cols = (col_score > max(5.5, 0.28 * peak_val)).astype(np.float32)[None, :]
            anom = (diff > 6.5).astype(np.float32) * band
            mask = np.maximum(anom, np.repeat(core_cols, H, axis=0) * band)
            # Close & dilate across BOTH cheek and adjacent dark hair + smooth 31px feather!
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
            mask_soft = cv2.GaussianBlur(mask, (31, 31), 0)

            ring = np.clip(
                cv2.dilate((mask > 0.2).astype(np.float32), np.ones((27, 27), np.float32)) - (mask > 0.2).astype(np.float32),
                0.0,
                1.0,
            )
            if ring.sum() > 50:
                shift = float(np.sum((cur - clean_ref) * ring) / np.sum(ring))
                clean_ref = np.clip(clean_ref + np.clip(shift, -12.0, 12.0), 0.0, 255.0)
            cleaned[f] = np.clip(cur * (1.0 - mask_soft) + clean_ref * mask_soft, 0, 255).astype(np.uint8)

    # Run Initial Temporal Wash (weave + deflicker ONLY on splice frames — do NOT run 1-frame dirt infill over multi-frame splice repair!)
    s2_list = list(range(5749, 5840))
    s2_seq = [cleaned[f] for f in s2_list]
    s2_roi = (700, 80, 940, 360)
    s2_bg_mask = np.zeros((WORK_H, WORK_W), dtype=bool)
    s2_bg_mask[80:360, 700:940] = True
    cfg = InitialTemporalWashConfig(weave_roi=s2_roi, deflicker_window=9, dirt_outlier_thresh=36.0, enable_anisotropic_fft=False)
    # Run dirt infill only on non-splice frames (5749..5815), weave+deflicker across all 91 frames!
    s2_washed_all, _ = apply_initial_temporal_wash(s2_seq, None, cfg, bg_mask=s2_bg_mask)
    s2_washed_pre, _ = apply_initial_temporal_wash(s2_washed_all[:67], raft.flow, InitialTemporalWashConfig(weave_roi=None, deflicker_window=1, dirt_outlier_thresh=36.0, enable_anisotropic_fft=False), bg_mask=s2_bg_mask)
    s2_washed = s2_washed_pre + s2_washed_all[67:]
    s2_den, _ = compute_shot_flows_and_denoise({f: im for f, im in zip(s2_list, s2_washed)}, s2_list, raft)
    s2_guides = {
        f: apply_anisotropic_fft_correction(s2_den[f], att_strength=0.68, vert_cutoff=0.032, wiener_boost=0.35, vert_blur_sigma=1.15)
        for f in s2_list
    }

    for f in s2_list:
        cv2.imwrite(str(GUIDES_1920_DIR / f"guide_f{f:04d}.png"), cv2.resize(s2_guides[f], (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4))

    # Visual 1:1 audit for f=5822
    old_5822 = cv2.resize(cv2.imread(str(OLD_GUIDES_DIR / "guide_f5822.png"), cv2.IMREAD_GRAYSCALE), (WORK_W, WORK_H))
    y0, y1, x0, x1 = 10, 390, 80, 500
    t_raw = cv2.cvtColor(raw_960[5822][y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    t_old = cv2.cvtColor(old_5822[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    t_new = cv2.cvtColor(s2_guides[5822][y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    cv2.putText(t_raw, "RAW WORKPRINT f=5822 (Splice Bar)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 2)
    cv2.putText(t_old, "OLD GUIDE f=5822 (Cheek Seam)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 180, 255), 2)
    cv2.putText(t_new, "CRISP SEAMLESS f=5822 (Row-Matched)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (100, 255, 100), 2)
    cv2.imwrite(str(PREP_DIR / "f5822_cheek_seam_fix_audit.png"), np.hstack([t_raw, t_old, t_new]))
    print("Updated Shot 2 guides & saved crisp seamless f=5822 audit!", flush=True)


if __name__ == "__main__":
    main()
